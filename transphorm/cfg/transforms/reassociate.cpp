#include <transphorm/cfg/transforms/reassociate.h>

#include <inphorm/instr_table.h>   // latencyOf, kAluLatency
#include <inphorm/x64_regs.h>

#include <transphorm/cfg_pass_timer.h>           // CFG_PASS_TIME : the per-chain phases
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>              // mayClobberMemory
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>              // kReassocInvHoist

#include <transphorm/cfg/analyses/scev.h>                 // the PHORM_VERIFY value check
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>          // vregDefCounts
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cc_lowering.h>              // NarrowParam (the value check's SCEV takes none)
#include <transphorm/cfg/transforms/cfg_edit.h>                 // insertPosBeforeTerminators (preheader emit)
#include <transphorm/cfg/verify.h>

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>                    // INT32_MIN / INT32_MAX (the LEA disp range)
#include <algorithm>

// A chain link is a sum: InstrAccess::isIntAddLink (`+ imm`, `+ reg`, `- imm`),
// InstrAccess::isIntAddLeaLink (the same sum as one LEA), or the load-fused add below.

// `rd = rs1 + [rs2 + rs3*scale + disp]` -- the load-fused add foldLoadIntoAlu
// produces. The accumulator is rs1, exactly as for ADD_RR; the addend is the
// memory operand, which has NO VREG and so cannot go in the term histogram.
//
// Absorbing one MOVES A LOAD, which is why it is not simply folded into
// isIntAddLink: every other link this pass touches is pure register arithmetic
// whose reordering is justified by integer associativity alone. See
// chainHasMemoryBarrier for the condition that makes the move sound.
static bool isIntAddMemLink(const Instruction& in) {
    if (in.op != Op::ADD_RM) return false;
    if (in.isRdFP() || in.isRsFP() || in.isResultFP()) return false;
    return true;
}

// Anything between `lo` and `hi` (inclusive) that could change what a load in
// that span reads, or that must not be crossed at all.
//
// The pass has no alias analysis, so this is deliberately a BARRIER test rather
// than a dependence test: if the span contains anything that may write memory
// (mayClobberMemory), no memory addend may be reordered within it. Coarse, cheap,
// and it cannot be wrong in the dangerous direction: a read moved past a write
// (an aggregate op such as MEM_COPY included) silently reads another value.
static bool chainHasMemoryBarrier(const InstrVec& ins, size_t lo, size_t hi) {
    // NORMALISE the range. The caller passes the load's original slot and the
    // slot range it may be emitted into, and a memory addend can move EITHER
    // WAY -- the rewrite emits into the chain's TRAILING slots, so a load that
    // started at the head of a long chain moves FORWARD, not backward.
    // Unswapped, a forward move gives lo > hi, the loop below never runs, and
    // "no barrier" lets the load cross the stores between. Swapping here means
    // a caller cannot get the order wrong.
    if (lo > hi) { const size_t t = lo; lo = hi; hi = t; }
    if (ins.empty()) return false;
    if (hi >= ins.size()) hi = ins.size() - 1;
    for (size_t i = lo; i <= hi; ++i)
        if (mayClobberMemory(ins[i].op)) return true;
    return false;
}

// The constant a `+ imm` / `- imm` link contributes to the chain's running sum.
static int64_t addLinkImm(const Instruction& in) {
    return in.op == Op::SUB_RI ? -in.imm : in.imm;
}

// An addend after linearization: the register that actually carries the value,
// and the constant displacement peeled off on the way down to it. The two are
// counted separately -- the register into the term histogram, the constant into
// the chain's running sum.
struct ResolvedAddend {
    VReg reg;
    int64_t delta;
};

// The multiplicity an absorbed LEA's index term contributes. Unset `scale` is
// x1 (InstrAccess::isIntAddLeaLink), and a term counted zero times would silently vanish.
static int64_t leaIndexScale(const RegAddr& r) {
    return r.scale <= 0 ? 1 : static_cast<int64_t>(r.scale);
}

static bool isPow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

static int log2Of(int64_t v) {
    int n = 0;
    while ((int64_t{1} << n) < v) ++n;
    return n;
}

// Render the collected register terms as `v12 x64, v9 x1` for the trace.
static std::string renderTerms(const std::vector<std::pair<VReg, int64_t>>& terms) {
    std::string s;
    for (size_t i = 0; i < terms.size(); ++i) {
        if (i) s += ", ";
        s += "v" + std::to_string(static_cast<int>(terms[i].first.num()));
        s += " x" + std::to_string(static_cast<long long>(terms[i].second));
    }
    return s.empty() ? std::string("-") : s;
}

// A value not reachable from the chain's own result: no loop-carried
// dependence on it at all, so it can be summed as early as we like.
const int kCarriedFree = 1 << 20;

// Distance, in loop-carried PHI STEPS, from a chain's own result to every value
// in its loop. One phi step is one ITERATION of slack: a value that reaches an
// addend through k phis was finalised k iterations ago and is therefore ready
// that much earlier.
//
// This is GCC's phi rank (tree-ssa-reassoc.cc): phi_rank biases an accumulator
// phi, get_rank STRIPS the bias as it propagates "so that dependent operations
// are not also biased", and the highest rank becomes the outermost operand --
// "the artificial rank causes it to be added last, providing the desired
// independence". LLVM's Reassociate is NOT a model here: it sorts highest-rank
// FIRST to group constants for folding (`4 + (x + 5) -> x + (4 + 5)`), which
// puts the deepest value at the head of the chain.
//
// Unlike GCC, no single-use restriction: phi_rank gives up on a phi with more
// than one in-loop use (SHA-1's `a` has two, `rol(a,5)` and `b = a`) and leaves
// the chain linear. Measuring distance from the chain result ranks it anyway.
//
// Distances are minima over both edge kinds, so a value reachable by several
// paths gets its TIGHTEST one -- the binding constraint.
// Latency-weighted depth of each value WITHIN one iteration: cycles from the
// loop header's phis (which hold values computed in an earlier iteration, so
// they are available at iteration start, depth 0) to the value.
//
// Depth is the other half of GCC's rank (`1 + max(operand ranks)`). Distance
// alone says how many ITERATIONS of slack a value has but not how late in the
// iteration it is produced: a value five phi steps back but computed by a long
// chain this iteration is not ready early at all.
//
// Latencies come from inphorm's latencyOf, the one latency model.
// A loop's non-phi instructions: the edges every per-loop walk here propagates over.
static std::vector<const Instruction*> loopNonPhiBody(LoopInfo* L) {
    std::vector<const Instruction*> body;
    for (CFGBlock* b : L->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            if (in.op != OpRegistry::PHI) body.push_back(&in);
    }
    return body;
}

// The bounded fixpoint those walks run: rounds over `body` until one changes nothing, each
// instruction with a def visited as visit(instr, def, uses) -> changed. Phis break every
// cycle, so within one iteration the values are a DAG and it settles; the cap, reported as
// `what`, is against a malformed loop.
template <typename Visit>
static void fixpointOverBody(const std::vector<const Instruction*>& body, const char* what,
                             const char* fnName, Visit&& visit) {
    VRegList uses;
    const int kMaxRounds = 64;
    int round = 0;
    for (; round < kMaxRounds; ++round) {
        bool changed = false;
        for (const Instruction* in : body) {
            const VReg d = InstrAccess::getDef(*in);
            if (d == NO_REG) continue;
            uses.clear();
            InstrAccess::getUses(*in, uses);
            changed = visit(*in, d, uses) || changed;
        }
        if (!changed) break;
    }
    if (round == kMaxRounds) cfgReportCapExhausted(what, fnName, round, kMaxRounds);
}

static void computeIterationDepth(LoopInfo* L, const char* fnName,
                           std::unordered_map<VReg, int>& depth) {
    depth.clear();
    if (!L) return;
    for (CFGBlock* b : L->blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions)
            // A header phi is last iteration's value: ready at cycle 0.
            if (in.op == OpRegistry::PHI && in.rd != NO_REG) depth[in.rd] = 0;
    }
    // The longest-path fixpoint.
    fixpointOverBody(loopNonPhiBody(L), "Reassociate::IterDepth", fnName,
                     [&](const Instruction& in, VReg d, const VRegList& uses) {
        int operandReady = 0;
        for (VReg u : uses) {
            auto it = depth.find(u);
            // A value with no depth is defined OUTSIDE the loop: invariant,
            // hence available at iteration start.
            if (it != depth.end() && it->second > operandReady)
                operandReady = it->second;
        }
        const int nd = operandReady + static_cast<int>(latencyOf(in.op));
        auto cur = depth.find(d);
        if (cur == depth.end() || nd > cur->second) { depth[d] = nd; return true; }
        return false;
    });
}

static int iterationDepthOf(const std::unordered_map<VReg, int>& depth, VReg v) {
    auto it = depth.find(v);
    return it == depth.end() ? 0 : it->second;   // outside the loop: ready at 0
}

// The CARRIED DISTANCE of an addend: the fewest header-phi crossings (back edges) on any
// path from the chain's result to it, through the loop's non-phi instructions within an
// iteration -- how many iterations of slack it has. kCarriedFree when no path reaches it.
//
// Every chain of one loop is answered from one build. A path alternates stretches within one
// iteration with crossings of a header phi (+1 each), so with the stretches collapsed into
// per-value phi sets --
//   feeds(v): the header phis whose incoming value v reaches within an iteration
//   anc(v):   the header phis whose result reaches v within an iteration
// -- an addend t is at 1 + the shortest path, in the graph of phis q -> q' for q' in
// feeds(q's result), from a phi in feeds(result) to one in anc(t), and free when there is
// none. A chain is then a breadth-first walk over the phis. It was a fixpoint over the whole
// loop per chain, propagating the distance itself: chains x loop, 197 ms and growth exponent
// 2.02 on a generated program of one long loop body. An addend is never reached with no
// crossing: it feeds the chain, and within an iteration the values form a DAG.
struct CarriedPhiGraph {
    size_t phis = 0;
    size_t words = 0;
    std::vector<VReg> result;                                    // by phi number
    std::unordered_map<VReg, std::vector<uint64_t>> feeds, anc;  // phi sets, `words` each

    static bool test(const std::vector<uint64_t>& s, size_t i) { return (s[i / 64] >> (i % 64)) & 1; }
    const std::vector<uint64_t>* setOf(const std::unordered_map<VReg, std::vector<uint64_t>>& m,
                                       VReg v) const {
        auto it = m.find(v);
        return it == m.end() ? nullptr : &it->second;
    }

    void build(LoopInfo* L, const char* fnName) {
        if (!L || !L->header || !L->header->irBlock) return;
        std::vector<std::vector<VReg>> incoming;
        for (const Instruction& in : L->header->irBlock->instructions) {
            if (in.op != OpRegistry::PHI || in.rd == NO_REG) continue;
            result.push_back(in.rd);
            incoming.emplace_back();
            for (VReg a : in.callArgs) if (a != NO_REG) incoming.back().push_back(a);
        }
        phis = result.size();
        words = (phis + 63) / 64;
        if (phis == 0) return;
        auto bits = [&](std::unordered_map<VReg, std::vector<uint64_t>>& m, VReg v) -> std::vector<uint64_t>& {
            auto [it, fresh] = m.try_emplace(v);
            if (fresh) it->second.assign(words, 0);
            return it->second;
        };
        auto orInto = [&](std::vector<uint64_t>& to, const std::vector<uint64_t>& from) {
            bool grew = false;
            for (size_t w = 0; w < words; ++w) {
                const uint64_t n = to[w] | from[w];
                if (n != to[w]) { to[w] = n; grew = true; }
            }
            return grew;
        };
        for (size_t i = 0; i < phis; ++i) {
            bits(anc, result[i])[i / 64] |= uint64_t(1) << (i % 64);
            for (VReg a : incoming[i]) bits(feeds, a)[i / 64] |= uint64_t(1) << (i % 64);
        }
        // Forward for anc (a def gets its operands' phis), backward for feeds (an operand
        // gets its def's). Copies, since `bits` may rehash the map a set was read from.
        fixpointOverBody(loopNonPhiBody(L), "Reassociate::CarriedPhiGraph", fnName,
                         [&](const Instruction&, VReg d, const VRegList& uses) {
            bool changed = false;
            for (VReg u : uses)
                if (const std::vector<uint64_t>* a = setOf(anc, u)) {
                    const std::vector<uint64_t> copy = *a;
                    changed = orInto(bits(anc, d), copy) || changed;
                }
            if (const std::vector<uint64_t>* f = setOf(feeds, d)) {
                const std::vector<uint64_t> copy = *f;
                for (VReg u : uses) if (u != NO_REG) changed = orInto(bits(feeds, u), copy) || changed;
            }
            return changed;
        });
    }

    // Each phi's distance from `chainResult` (1 for a phi it feeds directly), -1 when
    // unreachable; empty when the result feeds no header phi at all.
    std::vector<int> fromResult(VReg chainResult) const {
        std::vector<int> d;
        const std::vector<uint64_t>* start = setOf(feeds, chainResult);
        if (!start) return d;
        d.assign(phis, -1);
        std::vector<size_t> frontier;
        for (size_t i = 0; i < phis; ++i)
            if (test(*start, i)) { d[i] = 1; frontier.push_back(i); }
        for (size_t k = 0; k < frontier.size(); ++k) {
            const size_t q = frontier[k];
            const std::vector<uint64_t>* next = setOf(feeds, result[q]);
            if (!next) continue;
            for (size_t i = 0; i < phis; ++i)
                if (d[i] < 0 && test(*next, i)) { d[i] = d[q] + 1; frontier.push_back(i); }
        }
        return d;
    }

    // An addend's distance under `fromResult`'s answer, kCarriedFree when no path reaches it.
    int distanceOf(const std::vector<int>& phiDist, VReg v) const {
        const std::vector<uint64_t>* a = setOf(anc, v);
        int best = kCarriedFree;
        if (!a || phiDist.empty()) return best;
        for (size_t i = 0; i < phis; ++i)
            if (phiDist[i] > 0 && test(*a, i) && phiDist[i] < best) best = phiDist[i];
        return best;
    }
};


// The chain's RECURRENCE COST: the tightest lower bound this add chain places
// on cycles-per-iteration, scaled by 1000 so the rational compare needs no
// floating point.
//
// For a loop-carried operand v that reaches the chain result through `after`
// adds and returns to itself across `d` back edges, the cycle
//     v -> ... -> result -> (d phis) -> v
// costs `depth(v) + after * ALU` cycles and repeats every `d` iterations, so it
// forces II >= (depth(v) + after) / d. The chain's cost is the worst such
// bound over its operands. This is RecMII from modulo scheduling, restricted to
// the one chain we are about to rewrite, which is what makes it cheap.
//
// LLVM's MachineCombiner instead gates on trace metrics whose traces "begin at
// the loop entry block and end at a back edge", i.e. the ACYCLIC path through
// the block. For a latency-bound loop the recurrence is the binding constraint
// and the acyclic path is not.
//
// Operands that are not loop-carried (distance kCarriedFree) close no cycle and
// are skipped -- they constrain nothing, which is exactly why moving them early
// is free.
// An operand's readiness, independent of which KIND of term carries it: a
// register addend, or the memory operand of an ADD_RM (whose readiness is that
// of its address plus the load's own latency).
struct TermRank {
    int dist;    // loop-carried phi distance; kCarriedFree == not carried
    int depth;   // latency-weighted cycles from the header phis
};

// One addend in the emission order, naming which list it lives in. The two
// kinds cannot share a list -- a register term is (vreg, multiplicity) and a
// memory term is a whole instruction -- but they must be ORDERED TOGETHER, or a
// loaded addend cannot be moved off the critical path.
struct PlanItem {
    bool   isMem;
    size_t idx;
    bool operator==(const PlanItem& o) const {
        return isMem == o.isMem && idx == o.idx;
    }
    bool operator!=(const PlanItem& o) const { return !(*this == o); }
};

static int64_t chainRecurrenceCost(const TermRank& base,
                            const std::vector<TermRank>& ordered) {
    const size_t n = ordered.size();
    int64_t worst = 0;
    auto consider = [&](const TermRank& t, size_t addsAfter) {
        if (t.dist >= kCarriedFree || t.dist <= 0) return;  // closes no cycle
        const int64_t path = t.depth + static_cast<int64_t>(addsAfter) * kAluLatency;
        const int64_t scaled = path * 1000 / t.dist;
        if (scaled > worst) worst = scaled;
    };
    // `acc = base` then one add per term, so the base is followed by every add
    // and term k by the adds from its own onward.
    consider(base, n);
    for (size_t k = 0; k < n; ++k) consider(ordered[k], n - k);
    return worst;
}

// Root placement's rewrites: the instructions to insert before each root.
struct ReassocRootInsert { size_t at; std::vector<Instruction> seq; };

// latencyReorder's per-loop facts, built at a loop's first chain and shared by the rest.
// `carried` holds across rewrites: a rewrite keeps its chain's final name and every addend
// (a link adds a register, an immediate or an LEA's terms, so no multiplicity reaches zero
// and no addend drops out), and the links it replaces fed only the next link -- so what
// reaches a phi, and from which phis, is unchanged for every value that existed. `depth`
// changes with the new order, so a rewrite in a loop drops it for that loop and every loop
// around it.
struct ReassocLoopCache {
    std::unordered_map<LoopInfo*, CarriedPhiGraph> carried;
    std::unordered_map<LoopInfo*, std::unordered_map<VReg, int>> depth;
};

// One chain of reassociateAddChains, from its END link at `pos`: what the walk collected,
// the plan, the verdict, and the rewrite. The function's and the block's state are
// reference members under the names the phases use.
struct ReassocChain {
    // The function's.
    Function* fn;
    const bool invariantHoist, latencyOrder, memAddends, leaLinks, trace;
    const char* fname;
    std::unordered_map<VReg, int>& useCount;
    VRegMinter& minter;
    size_t& rewritten;
    size_t& saved;
    // The block's.
    CFGBlock* blk;
    InstrVec& ins;
    const char* blabel;
    std::unordered_map<VReg, size_t>& defIdx;
    std::vector<bool>& consumed;
    std::vector<ReassocRootInsert>& rootInserts;
    std::unordered_set<VReg>& loopDefs;
    bool& loopDefsBuilt;
    // The chain's.
    const size_t pos;
    const VReg finalDef;
    const uint8_t size;
    // A sized op's result is narrowed by its width AND signedness: a signed 4-byte add is
    // held sign-extended, an unsigned one zero-extended (canonicalizeNarrowValue). Both are
    // the root's, and every instruction the rewrite writes carries both (stampWidth).
    const bool signedResult;
    std::vector<size_t> chain;                       // indices, END first
    // Slots already visited by THIS walk. The walk follows operands, and
    // nothing guarantees that path is acyclic: the inline-asm marshal
    // emits copy CYCLES to seat pinned physregs (the "marshal
    // cycle-break" in ir_access.cpp), and following one unbounded spins
    // forever. Revisiting
    // a slot ends the walk; declining a rewrite is always safe.
    //
    // The BLOCK's buffer, with the slots this walk set listed in `seenSet` so the next
    // candidate starts from a clear buffer by resetting only those. One buffer per candidate
    // was a block-sized allocation per add: candidates x block, 201 ms and growth exponent 2.01
    // on a generated program of one long loop body, where the body is one block.
    std::vector<bool>& seen;
    std::vector<size_t>& seenSet;
    ReassocLoopCache& loopCache;   // the function's
    int64_t constSum = 0;
    // Memory addends, kept as the ORIGINAL instruction so the emitter can
    // reproduce the operand verbatim (base, index, scale, disp, size) --
    // there is no vreg to record, which is the whole reason they cannot
    // live in regTerms. `slot` is where the load sat, for the barrier
    // check. Multiplicity is always 1: two loads of the same address are
    // not provably the same value without alias analysis.
    struct MemTerm { Instruction insn; size_t slot; };
    std::vector<MemTerm> memTerms{};
    std::vector<std::pair<VReg, int64_t>> regTerms{};  // insertion-ordered
    VReg base = NO_REG;
    const char* stop = "end-of-chain";
    size_t need = 0;
    bool useLea = false;
    std::vector<PlanItem> plan{};
    bool reordered = false;
    const char* verdict = nullptr;
    bool rootMode = false;
    size_t rootSlot = 0;

    bool claim(size_t i);
    void addRegTerm(VReg r, int64_t n);
    bool absorbable(VReg v, bool isEnd);
    ResolvedAddend resolveAddend(VReg v);
    VReg skipCopies(VReg v);
    VReg absorbCommutative(VReg a1, VReg a2);
    void buildLoopDefs(LoopInfo* L);
    bool collect();
    void planEmission();
    void latencyReorder();
    void decideVerdict();
    void traceChain();
    // The chain in program order, threaded once from its base: per link, whether rs1 carries
    // the value threaded from the base (else rs2 of a commutative add does) and, for an
    // ADD_RR, the addend beside it. `threads` is false when some link carries nothing -- the
    // `lea` an `x * 3` lowers to reads the multiplicand, not the base's value, so it is no add
    // OF the chain: re-chained off a hoisted sum, `a = 3a + x` unrolled would come
    // out `lea [2x + a*2]`. A rewrite that re-chains a link writes the carrier named here.
    struct Carriers {
        std::vector<size_t> ord;
        std::vector<VReg> termOf;
        std::vector<char> carrierRs1;
        bool threads = true;
    };
    Carriers carriers() const;
    void stampWidth(Instruction& in) const;
    bool hoistInvariants();
    bool constantsOnly();
    const char* parallelSplit(std::vector<size_t>& chainA, std::vector<size_t>& chainB);
    void rewrite();
};

// PHORM_VERIFY's check on this pass. Every rewrite keeps its chain's FINAL name, so that
// root's value, read by SCEV as local algebra (setTranslationCheck), must intern to the same
// node after the pass as before it. Taken for every def a chain can end at BEFORE anything
// moves: a root-placed rewrite leaves its fresh names undefined until the block's inserts
// land, so a value read mid-pass is not the input's.
struct ReassocValueCheck {
    ScalarEvolution sev;
    std::unordered_map<VReg, const Scev*> before;
    std::vector<VReg> roots;

    explicit ReassocValueCheck(CFG& cfg);
    void verify(CFG& cfg);
};

// No parameter facts: they feed the guard proofs, and the check reads values as local
// algebra, the same before and after.
ReassocValueCheck::ReassocValueCheck(CFG& cfg) : sev(cfg, std::vector<NarrowParam>{}) {
    sev.setTranslationCheck(true);
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            if (!InstrAccess::isIntAddLink(in) && !isIntAddMemLink(in) &&
                !InstrAccess::isIntAddLeaLink(in)) continue;
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG && x64::isVirtualReg(d)) before.emplace(d, sev.getSCEV(d));
        }
    }
}

// Where two values part: the outermost node pair that differs in a field the interning key
// reads, found by descending while the shapes agree. Two renderings can match exactly --
// `str` does not print a sum's typed width or signedness -- so the finding names the field.
std::string firstScevDifference(const ScalarEvolution& sev, const Scev* a, const Scev* b) {
    auto fields = [&](const Scev* s) {
        return "kind " + std::to_string(int(s->kind)) + " width " + std::to_string(s->width) +
               " typed " + std::to_string(s->typeWidth) + (s->typeSigned ? "s" : "u") +
               " ops " + std::to_string(s->operands.size()) + ": " + sev.str(s);
    };
    while (a != b) {
        const bool sameShape = a->kind == b->kind && a->width == b->width &&
                               a->typeWidth == b->typeWidth && a->typeSigned == b->typeSigned &&
                               a->constVal == b->constVal && a->unknownReg == b->unknownReg &&
                               a->slot == b->slot && a->loop == b->loop &&
                               a->operands.size() == b->operands.size() && a->step == b->step;
        if (!sameShape) return "{" + fields(a) + "} vs {" + fields(b) + "}";
        size_t i = 0;
        while (i < a->operands.size() && a->operands[i] == b->operands[i]) ++i;
        if (i == a->operands.size()) return "{" + fields(a) + "} vs {" + fields(b) + "} (same fields)";
        a = a->operands[i];
        b = b->operands[i];
    }
    return "none";
}

void ReassocValueCheck::verify(CFG& cfg) {
    sev.forgetAll();
    const char* fname = cfg.function->name.c_str();
    // A sum past SCEV's flattening caps keeps an inner Add opaque, and two associations of
    // one value can then intern differently. Far below them no cap fires, so a difference
    // is the value's; above, the root is reported unchecked, never as a finding.
    constexpr uint32_t kCheckedSize = kScevMaxAddOps;
    for (const VReg root : roots) {
        auto pre = before.find(root);
        if (pre == before.end()) continue;   // a name this pass minted: checked through its reader
        const Scev* post = sev.getSCEV(root);
        if (post == pre->second) continue;
        if (pre->second->size >= kCheckedSize || post->size >= kCheckedSize) {
            CFG_DEBUG_PRINT("Reassoc", "%s: value check skipped v%d (sizes %u / %u)\n", fname,
                            (int)root.num(), pre->second->size, post->size);
            continue;
        }
        std::string where = "?";
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            const auto& ins = blk->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i)
                if (InstrAccess::getDef(ins[i]) == root)
                    where = blockId(blk.get()) + "[" + std::to_string(i) + "]";
        }
        phorm_verify::record("Reassoc", fname, where, "reassoc-value",
                             "v" + std::to_string(root.num()) + " was " + sev.str(pre->second) +
                                 ", is " + sev.str(post) + "; first difference: " +
                                 firstScevDifference(sev, pre->second, post));
    }
}

size_t reassociateAddChains(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return 0;
    std::optional<ReassocValueCheck> check;
    if (phorm_verify::enabled()) check.emplace(cfg);
    static const bool invariantHoist = kReassocInvHoist.asBool();
    // Default ON: triangular_nest 4187 -> 988 us (its inner
    // `s = s + i*8 + j + t` recurrence drops from four dependent adds to
    // one), with no kernel measured slower.
    static const bool latencyOrder = kReassocLatency.asBool();
    // Absorbing an ADD_RM rides on the SAME flag. It exists solely so a loaded
    // addend can be ordered off the critical path, and moving a load is only
    // justified by that payoff -- with the flag off the pass never touches one
    // and stays pure register arithmetic.
    const bool memAddends = latencyOrder;
    // Read an LEA back as a chain link -- see isIntAddLeaLink. Its own flag
    // rather than riding on another: this one changes what the pass can see on
    // its SECOND fixpoint iteration, which is a different question from what a
    // single pass over pure adds does.
    //
    // Default ON: nested_rt 3208 -> 1150 us, its body going from a 7-deep LEA
    // cascade to clang's additive-IV shape.
    static const bool leaLinks = kReassocLeaLinks.asBool();
    const bool trace = cfgDebugActive();
    const char* fname = fn->name.c_str();

    // Function-wide use counts. A chain link may only be absorbed when its
    // definition feeds nothing but the next link.
    std::unordered_map<VReg, int> useCount;
    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getUses(in, uses);
            for (VReg u : uses)
                if (u != NO_REG) ++useCount[u];
        }
    }

    size_t rewritten = 0;
    size_t saved = 0;
    size_t candidates = 0, declined = 0;

    // ONE minter for the pass, seeded once. The invariant-hoist below is the only
    // minting site, and it sits inside a per-chain loop -- constructing a minter
    // there would rescan the whole IR per chain to learn what this one already
    // knows. It also owns the clamp to `kFirstVirtualReg` and the high-water
    // publish (vreg_minter.h).
    VRegMinter minter(cfg);
    ReassocLoopCache loopCache;

    if (trace) {
        size_t adds = 0, total = 0, nblk = 0;
        for (auto& blk : cfg.blocks) {
            if (!blk->irBlock) continue;
            ++nblk;
            for (const Instruction& in : blk->irBlock->instructions) {
                ++total;
                if (InstrAccess::isIntAddLink(in)) ++adds;
            }
        }
        CFG_DEBUG_PRINT("Reassoc",
            "%s: entry -- %zu block(s), %zu instr(s), %zu int-add link(s)\n",
            fname, nblk, total, adds);
    }

    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        const std::string blabelS = blockId(blk.get());   // bind: returns by value
        const char* blabel = blabelS.c_str();

        // Inline asm is a bespoke MULTI-OUTPUT op: its results are seated
        // through a side payload rather than the single `rd` the generic
        // accessors report, so a value it defines IN this block is invisible to
        // the defIdx map below. The availability check would then treat such a
        // value as "defined elsewhere, therefore already live" and hoist
        // its read ABOVE the asm block -- reading the output before it is
        // produced. Inline asm is rare and hand-tuned; skipping its block
        // costs nothing real and keeps the availability rule honest.
        bool hasAsm = false;
        for (const Instruction& in : ins)
            if (in.op == Op::ASM_BLOCK) { hasAsm = true; break; }
        if (hasAsm) {
            if (trace)
                CFG_DEBUG_PRINT("Reassoc", "  %s @%s: skipped (contains ASM_BLOCK)\n",
                                fname, blabel);
            continue;
        }

        // Map def -> index, for this block only. A chain must live in one
        // block: an operand defined elsewhere still dominates and can serve as
        // the chain BASE, but a link we intend to DELETE has to be one we own.
        std::unordered_map<VReg, size_t> defIdx;
        for (size_t i = 0; i < ins.size(); ++i) {
            VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG) defIdx[d] = i;
        }

        std::vector<bool> consumed(ins.size(), false);
        std::vector<bool> seen(ins.size(), false);   // each candidate's walk; see ReassocChain::seen
        std::vector<size_t> seenSet;
        std::vector<ReassocRootInsert> rootInserts;

        // For the invariant hoist: every vreg defined ANYWHERE in this block's
        // loop (ReassocChain::buildLoopDefs). Built lazily: most blocks never
        // reach the hoist path.
        std::unordered_set<VReg> loopDefs;
        bool loopDefsBuilt = false;

        // Walk backwards so each chain is discovered from its END -- the link
        // whose value is actually read downstream.
        for (size_t pos = ins.size(); pos-- > 0; ) {
            if (consumed[pos]) continue;
            // A chain's LAST link is very often the load-fused add -- `acc +
            // w[i]` is the natural way a sum ends -- so the entry filter has to
            // admit ADD_RM too, not just `absorbable` further down. Without this
            // the walk only ever finds the chain ending at the previous ADD_RR
            // and the loaded addend is stranded after it, which is exactly the
            // operand we most want to move off the critical path.
            // An LEA link may also END a chain -- it is the form this pass
            // itself emits, so a chain built on an earlier iteration's output
            // has one at its head.
            if (!InstrAccess::isIntAddLink(ins[pos]) &&
                !(memAddends && isIntAddMemLink(ins[pos])) &&
                !(leaLinks && InstrAccess::isIntAddLeaLink(ins[pos]))) continue;

            const VReg finalDef = InstrAccess::getDef(ins[pos]);
            if (finalDef == NO_REG) continue;

            for (size_t i : seenSet) seen[i] = false;   // the previous candidate's walk
            seenSet.clear();
            ReassocChain c{fn, invariantHoist, latencyOrder, memAddends, leaLinks, trace, fname,
                           useCount, minter, rewritten, saved,
                           blk.get(), ins, blabel, defIdx, consumed, rootInserts,
                           loopDefs, loopDefsBuilt,
                           pos, finalDef, ins[pos].size, ins[pos].hasFlag(FLAG_SIGNED), {},
                           seen, seenSet, loopCache};
            bool collected;
            { CFG_PASS_TIME("Reassoc::Collect"); collected = c.collect(); }
            if (!collected) continue;   // a lone add is not a chain
            ++candidates;
            { CFG_PASS_TIME("Reassoc::Plan"); c.planEmission(); }
            { CFG_PASS_TIME("Reassoc::Latency"); c.latencyReorder(); }
            { CFG_PASS_TIME("Reassoc::Verdict"); c.decideVerdict(); }
            if (trace) c.traceChain();
            const size_t wasRewritten = rewritten;
            bool hoisted;
            { CFG_PASS_TIME("Reassoc::Hoist"); hoisted = invariantHoist && c.hoistInvariants(); }
            if (hoisted) {
            } else if (c.constantsOnly()) {
            } else if (c.verdict) {
                ++declined;
            } else {
                CFG_PASS_TIME("Reassoc::Rewrite");
                c.rewrite();
            }
            if (rewritten != wasRewritten)
                for (LoopInfo* L = blk->loop; L; L = L->parent) loopCache.depth.erase(L);
            if (check && rewritten != wasRewritten) check->roots.push_back(finalDef);
        }

        // Root-placed rewrites, inserted now that no index this scan held can move.
        // Descending, so each insertion leaves the earlier roots where they were.
        CFG_PASS_TIME("Reassoc::RootInserts");
        std::sort(rootInserts.begin(), rootInserts.end(),
                  [](const ReassocRootInsert& a, const ReassocRootInsert& b) { return a.at > b.at; });
        for (const ReassocRootInsert& r : rootInserts)
            ins.insert(ins.begin() + static_cast<long>(r.at), r.seq.begin(), r.seq.end());
    }

    if (trace)
        CFG_DEBUG_PRINT("Reassoc",
            "%s: %zu candidate(s), %zu rewritten, %zu declined, %zu instr(s) saved\n",
            fname, candidates, rewritten, declined, saved);
    if (check) check->verify(cfg);
    return rewritten;
}

bool ReassocChain::claim(size_t i) {
                if (seen[i]) return false;
                seen[i] = true;
                seenSet.push_back(i);
                chain.push_back(i);
                return true;
}

// `n` is the multiplicity this occurrence contributes: 1 for a plain
// addend, the SIB scale for an absorbed LEA's index term.
void ReassocChain::addRegTerm(VReg r, int64_t n) {
                for (auto& t : regTerms)
                    if (t.first == r) { t.second += n; return; }
                regTerms.push_back({ r, n });
}

// Every vreg defined ANYWHERE in this block's loop. A chain addend absent from this set is
// loop-invariant, which is the real query -- the block-local `defIdx` is not, because a term
// can be defined in a sibling block of the same loop (the latch) and still vary.
void ReassocChain::buildLoopDefs(LoopInfo* L) {
            if (loopDefsBuilt) return;
            loopDefsBuilt = true;
            for (CFGBlock* lb : L->blocks) {
                if (!lb->irBlock) continue;
                for (const Instruction& li : lb->irBlock->instructions) {
                    VReg d = InstrAccess::getDef(li);
                    if (d != NO_REG) loopDefs.insert(d);
                }
            }
}

// Is `v` a link we may absorb (in-block int add of the right width,
// not already claimed, and -- past the chain end -- single-use)?
bool ReassocChain::absorbable(VReg v, bool isEnd) {
                if (v == NO_REG) return false;
                auto it = defIdx.find(v);
                if (it == defIdx.end()) return false;
                if (consumed[it->second]) return false;
                const Instruction& l = ins[it->second];
                const bool memLink = memAddends && isIntAddMemLink(l);
                // An absorbed LEA's slot may be REWRITTEN as an add, and add
                // sets the flags lea does not. Same question the `useLea`
                // emission asks at the other end, asked with the same helper.
                const bool leaLink = leaLinks && InstrAccess::isIntAddLeaLink(l) &&
                                     InstrAccess::flagsDeadAfterInBlock(ins, it->second, *fn);
                if (!InstrAccess::isIntAddLink(l) && !memLink && !leaLink) return false;
                if (l.size != size) return false;
                if (isEnd) return true;
                auto uc = useCount.find(v);
                return uc != useCount.end() && uc->second == 1;
}

            // Resolve an ADDEND back through copies before counting it.
            // `mov a, b` means a == b, so recording b is always value-correct,
            // and b is defined EARLIER than a so availability only improves.
            //
            // This is what makes the repeated-operand-to-multiply case fire on
            // unrolled code. The unroller emits one `shl v262,3` and then a
            // chain of `mov v333,v262` / `mov v404,v333` / ..., so the SAME
            // value arrives at each add wearing a different vreg. Counted raw
            // that is N terms x1 (no improvement, `need` == chain length);
            // resolved it is 1 term xN, collapsed to a single shift.
            //
            // Unlike skipCopies below this must NOT claim slots: a copy feeding
            // an addend is not part of the accumulator spine and may have other
            // readers. Bounded by a visited set -- the operand graph is not
            // guaranteed acyclic (see the cycle note below).
            // The `+ const` hop is the SAME linearization the spine walk does,
            // applied to an addend instead of the accumulator. An addend that is
            // itself `x + c` contributes `x` and `c` SEPARATELY, so a partially
            // unrolled body adding i, i+1, i+2, i+3 counts ONE term x4 plus a
            // constant 6 -- not four unrelated terms x1, which cannot be
            // grouped and, defined progressively through the block, fail the
            // availability rule.
            //
            // Availability only improves here too: `cp.rs1` is defined EARLIER
            // than the addend it replaces, which moves such terms from
            // "defined mid-block" to "defined at entry".
            //
            // Claims nothing, so no single-use requirement -- and it does not
            // need to refuse a `consumed` slot: `absorbable` admits a non-end
            // link only when it is single-use, so any consumed slot still
            // REACHABLE as an addend is some chain's surviving end.
ResolvedAddend ReassocChain::resolveAddend(VReg v) {
                int64_t delta = 0;
                std::vector<bool> hop(ins.size(), false);
                for (;;) {
                    auto it = defIdx.find(v);
                    if (it == defIdx.end()) return { v, delta };
                    const size_t ci = it->second;
                    if (hop[ci]) return { v, delta };      // cycle
                    hop[ci] = true;
                    const Instruction& cp = ins[ci];
                    if (cp.rs1 == NO_REG) return { v, delta };
                    // Into a virtual register only: a machine register is no one value, and
                    // an addend rebuilt on RDX read it past where a pair return left it.
                    if (isRegToRegMove(cp.op) && !cp.isRdFP() && !cp.isRsFP() &&
                        x64::isVirtualReg(cp.rs1)) {
                        v = cp.rs1;
                        continue;
                    }
                    // Width is load-bearing, same as in the cancelling walk:
                    // `(x + c)` at 4 bytes and `- c` at 8 are not the same term.
                    if (InstrAccess::isIntAddLink(cp) && cp.op != Op::ADD_RR && cp.size == size) {
                        delta += addLinkImm(cp);
                        v = cp.rs1;
                        continue;
                    }
                    return { v, delta };
                }
}

            // See THROUGH value-transparent register moves while walking the
            // accumulator SPINE. The unroller leaves one `mov vN, vM` between
            // consecutive copies, and a copy does not change the value --
            // treating it as a chain terminator would cap every chain at
            // length 2. The copy's slot joins the chain so it is reclaimed
            // with the rest, which is why this one requires single-use (its
            // sole reader must be the link we came from) where resolveAddend
            // above, which claims nothing, does not.
VReg ReassocChain::skipCopies(VReg v) {
                for (;;) {
                    auto it = defIdx.find(v);
                    if (it == defIdx.end()) return v;
                    const size_t ci = it->second;
                    if (consumed[ci]) return v;
                    const Instruction& cp = ins[ci];
                    if (!isRegToRegMove(cp.op) || cp.isRdFP() || cp.isRsFP()) return v;
                    if (!x64::isVirtualReg(cp.rs1)) return v;   // as resolveAddend's
                    auto uc = useCount.find(v);
                    if (uc == useCount.end() || uc->second != 1) return v;
                    if (!claim(ci)) return v;   // cycle: stop here
                    v = cp.rs1;
                }
}

            // Pick which operand of a COMMUTATIVE two-register link carries the
            // chain, record the other as an addend, and return the value to
            // continue from. Walking rs1 unconditionally would stop every
            // chain at length 2 -- at each `s + k` the walk would descend
            // into `k` instead of `s`. This is the linearization step LLVM/GCC
            // do over the whole expression tree rather than a fixed spine.
            //
            // Shared by ADD_RR and by an LEA at scale 1, which computes the
            // same sum with the same symmetry -- and where the operand order is
            // if anything less predictable, because this pass's own `useLea`
            // emission puts the chain's BASE in rs1 and its ADDEND in rs2.
VReg ReassocChain::absorbCommutative(VReg a1, VReg a2) {
                const size_t mark = chain.size();
                const VReg left = skipCopies(a1);
                if (absorbable(left, false)) {
                    const ResolvedAddend a = resolveAddend(a2);
                    addRegTerm(a.reg, 1);
                    constSum += a.delta;
                    return left;
                }
                // Undo any copy slots claimed probing the left side, then try
                // the right one.
                chain.resize(mark);
                const VReg right = skipCopies(a2);
                if (absorbable(right, false)) {
                    const ResolvedAddend a = resolveAddend(a1);
                    addRegTerm(a.reg, 1);
                    constSum += a.delta;
                    return right;
                }
                chain.resize(mark);
                const ResolvedAddend a = resolveAddend(a2);
                addRegTerm(a.reg, 1);
                constSum += a.delta;
                return a1;                 // neither continues: a1 is the base
}

// The walk from the chain's END back along the accumulator spine, collecting its terms.
// False when what it found is a lone add, not a chain.
bool ReassocChain::collect() {
            VReg cur = finalDef;
            bool first = true;
            while (true) {
                if (!absorbable(cur, first)) {
                    base = cur;
                    // Classify for the trace: why did the walk stop here?
                    if (cur == NO_REG)                       stop = "no-operand";
                    else if (!defIdx.count(cur))             stop = "def-outside-block";
                    else if (consumed[defIdx[cur]])          stop = "already-consumed";
                    else {
                        const size_t si = defIdx[cur];
                        const Instruction& sl = ins[si];
                        const bool leaShaped = InstrAccess::isIntAddLeaLink(sl);
                        if (!InstrAccess::isIntAddLink(sl) && !leaShaped &&
                            !(memAddends && isIntAddMemLink(sl)))
                                                             stop = "not-an-int-add";
                        else if (sl.size != size)            stop = "size-mismatch";
                        else if (leaShaped && !leaLinks)     stop = "lea-links-off";
                        else if (leaShaped &&
                                 !InstrAccess::flagsDeadAfterInBlock(ins, si, *fn))
                                                             stop = "lea-flags-live";
                        else                                 stop = "multi-use";
                    }
                    break;
                }
                first = false;
                const size_t idx = defIdx[cur];
                if (!claim(idx)) { base = cur; stop = "cycle"; break; }
                const Instruction& link = ins[idx];

                if (isIntAddMemLink(link)) {
                    // The addend IS the memory operand; the accumulator is rs1,
                    // exactly as for ADD_RR. Keep the instruction whole -- the
                    // emitter re-stamps only rd and rs1.
                    memTerms.push_back({ link, idx });
                    cur = skipCopies(link.rs1);
                    continue;
                }
                if (link.op == Op::ADD_RI || link.op == Op::SUB_RI) {
                    constSum += addLinkImm(link);
                    cur = skipCopies(link.rs1);
                    continue;
                }
                if (link.op == Op::LEA_R) {
                    // `rd = rs1 + rs2*scale + disp` linearizes into exactly the
                    // three things the walk already collects: one operand
                    // carries the chain, the other is an addend, and the disp
                    // joins the running sum.
                    const RegAddr la = std::get<RegAddr>(memOperand(link));
                    constSum += la.disp;
                    if (la.index == NO_REG) {           // `[base + disp]`
                        cur = skipCopies(la.base);
                        continue;
                    }
                    const int64_t sc = leaIndexScale(la);
                    if (sc == 1) {
                        cur = absorbCommutative(la.base, la.index);
                        continue;
                    }
                    // A SCALED index is not symmetric -- it is multiplied -- so
                    // only the base can be the spine.
                    const ResolvedAddend a = resolveAddend(la.index);
                    addRegTerm(a.reg, sc);
                    // The peeled constant is inside the scaled term, so it is
                    // scaled too: `[b + (x+3)*4]` is `b + x*4 + 12`.
                    constSum += a.delta * sc;
                    cur = skipCopies(la.base);
                    continue;
                }
                cur = absorbCommutative(link.rs1, link.rs2);   // ADD_RR
            }
            return chain.size() >= 2;
}

// The slots the rewrite needs, whether one LEA does it, and the emission plan.
void ReassocChain::planEmission() {
            need = 0;
            for (auto& t : regTerms) need += (t.second == 1) ? 1 : 2;
            need += memTerms.size();          // one ADD_RM slot each
            if (constSum != 0) need += 1;

            // ONE term plus a constant is an ADDRESSING MODE, not three
            // instructions. `base + t*s + c` for s in {1,2,4,8} and c in int32
            // is precisely what `lea rd, [base + t*s + c]` computes in a single
            // instruction, where shl + add + add spends three.
            //
            // LEA DOES NOT SET FLAGS and the adds it replaces do, so the chain's
            // final slot must not be one a later Jcc reads flags from. That is
            // the hazard `foldCancellingAddChains` has with a MOV_RR replacing
            // an ADD_RI, so it asks the same question with the same helper.
            const size_t finalSlot = chain.front();   // chain is END-first
            const bool leaShape =
                regTerms.size() == 1 && memTerms.empty() &&
                InstrAccess::isLeaScale(regTerms[0].second) &&
                constSum >= INT32_MIN && constSum <= INT32_MAX &&
                InstrAccess::flagsDeadAfterInBlock(ins, finalSlot, *fn);
            // Only worth it if it actually shortens the emission; at `need` 1
            // it never lengthens it, but the guard keeps the intent explicit.
            useLea = leaShape && need > 1;
            if (useLea) need = 1;

            // LATENCY ORDER, decided BEFORE the size verdict because it is the
            // one rewrite that is worth doing at EQUAL size. `emit` chains
            // acc = acc + t in list order, so the last entry is added last;
            // sorting by carried distance descending puts the loop-free and
            // slack-carrying terms first (they sum while the recurrence is
            // still resolving) and the tightest loop-carried operand last,
            // where it costs one add on the critical path instead of sitting at
            // the head with the whole chain queued behind it.
            //
            // This is GCC's "the artificial rank causes it to be added last,
            // providing the desired independence", with its single-use
            // accumulator restriction lifted -- see computeCarriedDistance.
            //
            // Safe against the availability rule below: that rule requires
            // EVERY addend to be defined before the first slot written, so any
            // permutation of them reads only values already defined. The sort
            // is stable, so equal distances keep their order and this is inert
            // wherever nothing is loop-carried.
            // EMISSION PLAN: the order the addends are chained onto the
            // accumulator, spanning BOTH term kinds. Default is the order they
            // were discovered in.
            for (size_t i = 0; i < regTerms.size(); ++i) plan.push_back({ false, i });
            for (size_t i = 0; i < memTerms.size(); ++i) plan.push_back({ true, i });
}

// The latency order (see planEmission's note), taken only where it shortens the recurrence.
void ReassocChain::latencyReorder() {
            if (latencyOrder && plan.size() > 1 && blk->loop) {
                const VReg chainResult = InstrAccess::getDef(ins[chain.front()]);
                const char* fnName = fn ? fn->name.c_str() : nullptr;
                auto [graphIt, freshGraph] = loopCache.carried.try_emplace(blk->loop);
                if (freshGraph) graphIt->second.build(blk->loop, fnName);
                const CarriedPhiGraph& graph = graphIt->second;
                const std::vector<int> phiDist = graph.fromResult(chainResult);
                // Uncarried: no addend can be loop-carried, both costs are 0, and the reorder
                // would be refused and restored.
                if (phiDist.empty()) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "    latency: v%d feeds no header phi -- decline\n",
                                        (int)chainResult.num());
                    return;
                }
                auto [depthIt, freshDepth] = loopCache.depth.try_emplace(blk->loop);
                if (freshDepth) computeIterationDepth(blk->loop, fnName, depthIt->second);
                const std::unordered_map<VReg, int>& depth = depthIt->second;

                // READINESS as a pair, which is GCC's combined rank: how many
                // ITERATIONS of slack the value has (distance), then how late in
                // the iteration it is produced (latency-weighted depth).
                // Distance dominates -- a value from four iterations ago is
                // ready however deep its producer was -- and depth breaks ties
                // among values at the same distance.
                auto rankOfReg = [&](VReg v) -> TermRank {
                    return { graph.distanceOf(phiDist, v), iterationDepthOf(depth, v) };
                };
                // A memory addend is ready when its ADDRESS is ready, plus the
                // load's own latency. Its distance is the TIGHTEST of the two
                // address halves: if either is loop-carried the load cannot
                // issue before that value arrives.
                auto rankOfMem = [&](const Instruction& m) -> TermRank {
                    TermRank r{ kCarriedFree, 0 };
                    const VReg b = memBaseReg(m);
                    const VReg x = memIndexReg(m);
                    for (VReg v : { b, x }) {
                        if (v == NO_REG) continue;
                        r.dist = std::min(r.dist, graph.distanceOf(phiDist, v));
                        r.depth = std::max(r.depth, iterationDepthOf(depth, v));
                    }
                    r.depth += static_cast<int>(latencyOf(Op::MOV_RM));
                    return r;
                };
                auto rankOf = [&](const PlanItem& p) -> TermRank {
                    return p.isMem ? rankOfMem(memTerms[p.idx].insn)
                                   : rankOfReg(regTerms[p.idx].first);
                };
                auto readier = [&](const TermRank& a, const TermRank& b) {
                    if (a.dist != b.dist) return a.dist > b.dist;
                    return a.depth < b.depth;
                };

                // Snapshot EVERYTHING the reorder can mutate. The base swap
                // writes through `regTerms[i].first`, so restoring only `base`
                // and `plan` leaves the swapped-in value sitting in the term
                // list: the base is then duplicated and the term it displaced is
                // LOST -- on the DECLINE path only, where nothing else shows it.
                const VReg baseOrig = base;
                const std::vector<PlanItem> planOrig = plan;
                const std::vector<std::pair<VReg, int64_t>> termsOrig = regTerms;
                std::vector<TermRank> before;
                for (const auto& p : plan) before.push_back(rankOf(p));
                const int64_t costBefore =
                    chainRecurrenceCost(rankOfReg(base), before);

                // The BASE is operand 0 of the emitted chain -- added FIRST --
                // and is not a plan entry, so sorting the plan alone cannot move
                // it. On sha1's round loop the base IS the value that must go
                // last: a copy of rol(a,5), whose phi's latch-incoming is the
                // chain's own result. Let it compete.
                //
                // Only a multiplicity-1 REGISTER term may take its place: a
                // repeated term becomes a shl/imul into a fresh temp, and a
                // memory term is a load, neither of which is a value the chain
                // can START from.
                if (base != NO_REG) {
                    int bestIdx = -1;
                    for (size_t i = 0; i < regTerms.size(); ++i) {
                        if (regTerms[i].second != 1) continue;
                        const TermRank cand = rankOfReg(regTerms[i].first);
                        const TermRank bestRank = bestIdx < 0
                            ? rankOfReg(base)
                            : rankOfReg(regTerms[bestIdx].first);
                        if (readier(cand, bestRank)) bestIdx = static_cast<int>(i);
                    }
                    if (bestIdx >= 0) std::swap(base, regTerms[bestIdx].first);
                }
                std::stable_sort(plan.begin(), plan.end(),
                    [&](const PlanItem& x, const PlanItem& y) {
                        return readier(rankOf(x), rankOf(y));
                    });

                // PROFITABILITY GATE. A reorder saves no instructions, so it is
                // only worth an equal-size rewrite if it actually shortens the
                // binding recurrence. If it does not, restore the chain exactly
                // so the pass stays a no-op rather than churning the IR.
                std::vector<TermRank> after;
                for (const auto& p : plan) after.push_back(rankOf(p));
                const int64_t costAfter =
                    chainRecurrenceCost(rankOfReg(base), after);
                if (costAfter < costBefore) {
                    reordered = (plan != planOrig) || (base != baseOrig)
                             || (regTerms != termsOrig);
                } else {
                    base = baseOrig;
                    plan = planOrig;
                    regTerms = termsOrig;
                    reordered = false;
                }

                // Trace EVERY attempt, take or decline: the most common outcome
                // is a reorder that leaves the recurrence untouched and is
                // refused, which is what shows whether the gate does anything.
                if (trace) {
                    std::string o;
                    for (const auto& p : plan) {
                        const TermRank r = rankOf(p);
                        o += p.isMem ? " [mem]@" : (" v" + std::to_string(
                                 (int)regTerms[p.idx].first.num()) + "@");
                        o += (r.dist >= kCarriedFree) ? std::string("free")
                                                      : std::to_string(r.dist);
                        o += "/d" + std::to_string(r.depth);
                    }
                    CFG_DEBUG_PRINT("Reassoc",
                        "    latency: recMII %lld -> %lld (x1000) %s base=v%d order:%s\n",
                        (long long)costBefore, (long long)costAfter,
                        reordered ? "TAKE" : "decline",
                        (int)base.num(), o.c_str());
                }
            }
}

// Why the slot rewrite cannot be done (null when it can): size, availability, and the
// root-placement fallback where only availability refused.
void ReassocChain::decideVerdict() {
            // Two links are worth rewriting only as ONE lea: deque's `lea r,[i+k]; add r,first`
            // per unrolled copy is `lea r,[first+i+k]`. Any other two-link rewrite is the same size.
            static const bool twoLinkLea = kReassocTwoLinkLea.asBool();
            // Every form below carries the constants as ONE immediate (an add's, an lea's
            // disp), which a 64-bit op sign-extends from 32 bits: `x + 6 - (-2^31)` sums to
            // 2^31 + 6, which no instruction encodes.
            if (constSum < INT32_MIN || constSum > INT32_MAX) verdict = "constant-out-of-imm32";
            else if (chain.size() < 3 && !(useLea && twoLinkLea)) verdict = "too-short";
            else if (base == NO_REG)       verdict = "no-base";
            else if (need == 0)            verdict = "degenerate-base-plus-zero";
            // A pure REORDER saves no instructions, so the size rule would
            // reject it. It still pays when the chain is a loop recurrence:
            // the win is chain HEIGHT, not code size.
            else if (need > chain.size())  verdict = "no-improvement";
            else if (need == chain.size() && !reordered) verdict = "no-improvement";

            // Every operand the rewritten form reads must already be DEFINED at
            // the earliest slot we write into. The chain's slots are scattered
            // through the block, and collapsing it moves each operand's read
            // EARLIER -- to the first of the trailing `need` slots. An addend
            // defined after that point would be read before it is defined.
            if (!verdict) {
                const std::vector<size_t> order(chain.rbegin(), chain.rend());
                const size_t firstSlot = order[order.size() - need];
                auto definedBefore = [&](VReg v) {
                    auto it = defIdx.find(v);
                    return it == defIdx.end() || it->second < firstSlot;
                };
                if (!definedBefore(base)) verdict = "base-not-available";
                else
                    for (auto& t : regTerms)
                        if (!definedBefore(t.first)) { verdict = "operand-not-available"; break; }
                // A memory addend needs BOTH halves of its address available at
                // the target slot, and needs the span it may move within to be
                // free of anything that could change what it reads. The span
                // starts at firstSlot because that is the earliest position the
                // rewrite can place it.
                if (!verdict) {
                    for (const auto& m : memTerms) {
                        const VReg b = memBaseReg(m.insn);
                        const VReg x = memIndexReg(m.insn);
                        if ((b != NO_REG && !definedBefore(b)) ||
                            (x != NO_REG && !definedBefore(x))) {
                            verdict = "mem-address-not-available";
                            break;
                        }
                        // The load may land ANYWHERE in the trailing `need`
                        // slots, so the span it could cross runs from its own
                        // slot to whichever end of that window is further away.
                        // Checking only as far as `firstSlot` misses the whole
                        // forward direction.
                        const size_t lastSlot = order.back();
                        const size_t spanLo = m.slot < firstSlot ? m.slot : firstSlot;
                        const size_t spanHi = m.slot > lastSlot  ? m.slot : lastSlot;
                        if (chainHasMemoryBarrier(ins, spanLo, spanHi)) {
                            verdict = "mem-barrier-in-span";
                            break;
                        }
                    }
                }
            }

            // ROOT PLACEMENT, where the slot placement cannot hold. Writing into the
            // chain's own trailing slots reads each operand EARLIER than the chain
            // did, so an addend defined late in the block refuses the rewrite -- and
            // in an UNROLLED body that is every chain, because each copy's element is
            // loaded just before it is added. The latency order then asks for the
            // last-loaded element as the base and is always refused.
            //
            // LLVM's Reassociate rebuilds the tree AT THE ROOT, where every leaf is
            // defined by construction: the root transitively reads them all. So the
            // rewrite is emitted immediately before the chain's final link, with fresh
            // names for the intermediates, and inserted once the block's scan is done
            // so no index this scan holds moves. Only as a fallback: where the slots
            // do work, the measured placement stands.
            static const bool rootPlacement = kReassocRootPlacement.asBool();
            rootSlot = chain.front();
            if (rootPlacement && verdict && !useLea &&
                (std::strcmp(verdict, "base-not-available") == 0 ||
                 std::strcmp(verdict, "operand-not-available") == 0 ||
                 std::strcmp(verdict, "mem-address-not-available") == 0) &&
                rootSlot > 0 && InstrAccess::flagsDeadAfterInBlock(ins, rootSlot - 1, *fn)) {
                // A load-fused addend moves to the root: nothing between may change
                // what it reads.
                bool memOk = true;
                for (const auto& m : memTerms)
                    if (chainHasMemoryBarrier(ins, m.slot, rootSlot)) { memOk = false; break; }
                if (memOk) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "    root placement (slots refused: %s)\n",
                                        verdict);
                    verdict = nullptr;
                    rootMode = true;
                }
            }
}

void ReassocChain::traceChain() {
            {
                // Memory addends belong in this line too, or a chain reads as
                // having fewer addends than it has.
                std::string memStr;
                for (const auto& m : memTerms)
                    memStr += " `" + renderInstr(m.insn) + "`@" + std::to_string(m.slot);
                CFG_DEBUG_PRINT("Reassoc",
                    "  %s @%s:%zu len=%zu const=%lld terms=[%s] mem=%zu[%s] base=v%d stop=%s -> %s\n",
                    fname, blabel, pos, chain.size(), (long long)constSum,
                    renderTerms(regTerms).c_str(), memTerms.size(),
                    memStr.empty() ? "-" : memStr.c_str(),
                    (int)base.num(), stop, verdict ? verdict : "REWRITE");
                // The chain's actual LINKS, end-first. A summary of terms cannot
                // show whether the walk followed the accumulator spine or wandered
                // onto some other value, which is the question when an addend
                // goes missing.
                for (size_t ci = 0; ci < chain.size(); ++ci)
                    CFG_DEBUG_PRINT("Reassoc", "      link[%zu] @%zu %s\n",
                                    ci, chain[ci], renderInstr(ins[chain[ci]]).c_str());
                // WHERE every operand the emission will READ is defined, and
                // whether that def still EXISTS. `resolveAddend` walks an addend
                // back through copies, so a term need not belong to any link
                // above -- and its def may already have been NOP'd by an EARLIER
                // chain's rewrite in this same pass. The emission then strands
                // it and the function dies at RegRewrite with "uncolored virtual
                // register". Neither the terms line nor the links can show that.
                std::string defStr;
                auto noteDef = [&](const char* what, VReg v) {
                    if (v == NO_REG) return;
                    defStr += std::string(" ") + what + "=v" + std::to_string((int)v.num());
                    auto dit = defIdx.find(v);
                    if (dit == defIdx.end()) { defStr += "@outside-block"; return; }
                    defStr += "@" + std::to_string(dit->second);
                    if (InstrAccess::getDef(ins[dit->second]) != v)
                        defStr += ":ERASED[" + renderInstr(ins[dit->second]) + "]";
                };
                noteDef("base", base);
                for (auto& t : regTerms) noteDef("term", t.first);
                for (auto& mt : memTerms) {
                    noteDef("memb", mt.insn.rs1);
                    noteDef("memx", mt.insn.rs2);
                }
                CFG_DEBUG_PRINT("Reassoc", "      defs:%s\n", defStr.c_str());
            }
}

void ReassocChain::stampWidth(Instruction& in) const {
    in.size = size;
    if (signedResult) in.setFlag(FLAG_SIGNED);
    else              in.clearFlag(FLAG_SIGNED);
}

ReassocChain::Carriers ReassocChain::carriers() const {
    Carriers cc;
    cc.ord.assign(chain.rbegin(), chain.rend());
    cc.termOf.assign(cc.ord.size(), NO_REG);
    cc.carrierRs1.assign(cc.ord.size(), 1);
    VReg walk = base;
    for (size_t k = 0; k < cc.ord.size(); ++k) {
        const Instruction& l = ins[cc.ord[k]];
        if (l.rs1 != walk && !(l.op == Op::ADD_RR && l.rs2 == walk)) cc.threads = false;
        if (l.op == Op::ADD_RR) {
            if (l.rs1 == walk)      { cc.termOf[k] = l.rs2; cc.carrierRs1[k] = 1; }
            else if (l.rs2 == walk) { cc.termOf[k] = l.rs1; cc.carrierRs1[k] = 0; }
        }
        walk = InstrAccess::getDef(l);
    }
    return cc;
}

// Hoist the sum of LOOP-INVARIANT addends.
//
// `s = s + i*8 + j + t` inside a j-loop adds two INVARIANTS (`i*8`, `t`) and one
// varying term straight into the accumulator, so the loop-carried chain runs
// three dependent adds where it needs one. Grouping the invariants into a single
// value computed in the PREHEADER takes it to two, the shape LLVM settles for.
//
// The availability rule of the in-place rewrite does not apply: the sum is
// emitted in the preheader, where every invariant is already defined by the
// definition of invariance, so no read inside the loop moves earlier.
// True when it rewrote the chain.
bool ReassocChain::hoistInvariants() {
            {
                // Chains live in the HEADER (that is where the accumulator phi
                // is), and the preheader must be the loop's single entry so the
                // sum computed there dominates every use and runs once.
                LoopInfo* L = blk->loop;
                CFGBlock* preheader = nullptr;
                if (L && L->header == blk) {
                    buildLoopDefs(L);
                    for (CFGBlock* p : blk->predecessors)
                        if (!L->contains(p)) {
                            if (preheader) { preheader = nullptr; break; }   // not unique
                            preheader = p;
                        }
                }
                // Report only the INFORMATIVE decline: a loop header whose entry
                // is not unique, so the hoist has nowhere to put the sum. The
                // ordinary "this block is not a loop header" case is most of the
                // function and would drown the trace.
                if (trace && L && L->header == blk && !preheader)
                    CFG_DEBUG_PRINT("Reassoc",
                        "    inv-hoist: loop@%s has no unique preheader "
                        "(%zu block(s)) -- skipped\n",
                        blabel, L->blocks.size());
                if (preheader && preheader->irBlock) {
                    // Learned from the ORIGINAL chain, so the rewrite below never
                    // reads an operand it already overwrote.
                    const Carriers cc = carriers();
                    const std::vector<size_t>& ord = cc.ord;
                    const std::vector<VReg>& termOf = cc.termOf;
                    const std::vector<char>& carrierRs1 = cc.carrierRs1;
                    const bool threads = cc.threads;
                    // Invariant == not defined anywhere in the loop. The block-local
                    // defIdx is the wrong question: a term defined in a sibling loop
                    // block (the latch) is absent from it and still varies per iteration.
                    std::vector<size_t> invSlots;
                    for (size_t k = 0; k < ord.size(); ++k)
                        if (termOf[k] != NO_REG && !loopDefs.count(termOf[k])) invSlots.push_back(k);

                    // The chain's BASE is an addend like any other: when it is
                    // defined outside the loop it joins the hoisted sum. Counting
                    // only the slots misses `sext(i) + b + j` with base `sext(i)`
                    // and b invariant: one invariant slot, so `sext(i) + b` would
                    // be recomputed every iteration.
                    static const bool hoistBase = kReassocInvHoistBase.asBool();
                    const bool baseInv = hoistBase && base != NO_REG && !loopDefs.count(base);
                    if (!threads && trace)
                        CFG_DEBUG_PRINT("Reassoc",
                            "    inv-hoist: a link does not carry the chain from its base -- skipped\n");
                    if (threads && invSlots.size() + (baseInv ? 1 : 0) >= 2) {
                        // ADD_RR SETS FLAGS, so the preheader insert point has
                        // to clear the compare a two-way preheader's Jcc reads.
                        // That is what insertPosBeforeTerminators is for.
                        auto& pins = preheader->irBlock->instructions;
                        size_t at = insertPosBeforeTerminators(pins);
                        VReg isum = baseInv ? base : termOf[invSlots[0]];
                        for (size_t q = baseInv ? 0 : 1; q < invSlots.size(); ++q) {
                            VReg d = minter.mintLike(isum);
                            Instruction s2 = Instr::add_rr(d, isum, termOf[invSlots[q]]);
                            stampWidth(s2);
                            pins.insert(pins.begin() + static_cast<long>(at++), s2);
                            isum = d;
                        }

                        if (!baseInv) {
                            // Keep the LAST invariant link and drop the earlier
                            // ones, so if the chain's final slot is an invariant
                            // link it still survives to define the value read
                            // downstream.
                            const size_t keep = invSlots.back();
                            VReg cur2 = base;
                            for (size_t k = 0; k < ord.size(); ++k) {
                                Instruction& l = ins[ord[k]];
                                const bool isInv =
                                    std::find(invSlots.begin(), invSlots.end(), k) != invSlots.end();
                                if (isInv && k != keep) { l = Instr::nop(); continue; }
                                if (k == keep) {
                                    l.op = Op::ADD_RR;
                                    l.rs1 = cur2; l.rs2 = isum; stampWidth(l);
                                } else if (termOf[k] != NO_REG && !carrierRs1[k]) {
                                    l.rs2 = cur2;
                                } else {
                                    l.rs1 = cur2;
                                }
                                cur2 = InstrAccess::getDef(l);
                            }
                        } else {
                            // The base is in the sum, so the chain restarts from it:
                            // every invariant link goes, the varying ones re-chain
                            // off the hoisted value. The final slot defines the value
                            // read downstream, so a final invariant link becomes a
                            // copy of the chain rather than vanishing.
                            VReg cur2 = isum;
                            for (size_t k = 0; k < ord.size(); ++k) {
                                Instruction& l = ins[ord[k]];
                                const bool isInv =
                                    std::find(invSlots.begin(), invSlots.end(), k) != invSlots.end();
                                if (isInv) {
                                    if (k + 1 == ord.size())
                                        l = Instr::mov_rr(InstrAccess::getDef(l), cur2);
                                    else
                                        l = Instr::nop();
                                    continue;
                                }
                                if (termOf[k] != NO_REG && !carrierRs1[k]) l.rs2 = cur2;
                                else                                      l.rs1 = cur2;
                                cur2 = InstrAccess::getDef(l);
                            }
                        }
                        for (size_t idx : chain) consumed[idx] = true;
                        ++rewritten;
                        saved += invSlots.size() + (baseInv ? 1 : 0) - 1;
                        if (trace)
                            CFG_DEBUG_PRINT("Reassoc",
                                "    invariant-hoist: %zu invariant term(s)%s -> 1 "
                                "(sum hoisted to %s)\n",
                                invSlots.size() + (baseInv ? 1 : 0),
                                baseInv ? " incl. the base" : "", blockId(preheader).c_str());
                        return true;
                    }
                }
            }
            return false;
}

            // Constants-only fallback. The full rewrite needs every register
            // addend live at the first slot it emits into; in a long unrolled
            // chain the terms are DEFINED progressively through the block, so
            // that never holds and the whole chain is declined.
            //
            // The constant half has no such constraint: an immediate is always
            // available. So when only availability blocks us, still do LLVM
            // OptimizeExpression's half -- sum every constant addend into ONE
            // add and pass the other links through. Sound for the same reason
            // the full rewrite is: every link between them is an add, and
            // integer add here is defined-wrap associative, so moving constants
            // along the chain is exact. Each collapsed link is deleted and the
            // next surviving link is pointed at the value that flowed into it
            // (see REWIRE below), so no COPY is left behind.
            // True when it rewrote the chain.
bool ReassocChain::constantsOnly() {
            const bool availabilityOnly =
                verdict && (std::strcmp(verdict, "operand-not-available") == 0 ||
                            std::strcmp(verdict, "base-not-available") == 0);
            if (availabilityOnly && constSum != 0) {
                std::vector<size_t> riSlots;
                // SUB_RI counts as an RI link here exactly as it does in the
                // walk above. Leaving it out would be a MISCOMPILE, not a missed
                // optimization: constSum already carries its negated immediate,
                // and a surviving SUB_RI would subtract it a second time.
                for (size_t idx : chain)
                    if (ins[idx].op == Op::ADD_RI || ins[idx].op == Op::SUB_RI)
                        riSlots.push_back(idx);
                std::sort(riSlots.begin(), riSlots.end());
                if (riSlots.size() >= 2) {
                    // REWIRE rather than leave copies behind. Turning each
                    // collapsed link into `COPY rd, rs1` is correct but not
                    // free: the copies are not always coalesced away (+3.8% on
                    // call_overhead). Deleting the link and pointing the next survivor at the
                    // value that flowed into it leaves nothing to clean up.
                    //
                    // The chain's FINAL slot must survive: it defines the value
                    // read downstream. The constant lands on the last ADD_RI,
                    // which is that final slot whenever the chain ends in one.
                    // A survivor is re-pointed through the operand that CARRIES the
                    // chain. Writing rs1 regardless would turn a commutative add
                    // carried in rs2, `add v997, v684, v936`, into `v936 + v936`.
                    const Carriers cc = carriers();
                    if (!cc.threads) return false;
                    const std::vector<size_t>& order = cc.ord;
                    const size_t constSlot = riSlots.back();
                    const size_t lastSlot  = order.back();
                    VReg chainReg = base;
                    for (size_t k = 0; k < order.size(); ++k) {
                        const size_t idx = order[k];
                        Instruction& l = ins[idx];
                        const bool isRiLink = (l.op == Op::ADD_RI || l.op == Op::SUB_RI);
                        const bool survivor =
                            (idx == constSlot) || (idx == lastSlot) ||
                            (!isRiLink && !isRegToRegMove(l.op));
                        if (!survivor) { l = Instr::nop(); continue; }
                        if (cc.carrierRs1[k]) l.rs1 = chainReg;
                        else                  l.rs2 = chainReg;
                        // An LEA link's DISP is already inside constSum -- the
                        // walk peeled it off exactly as it peels an ADD_RI's
                        // immediate. Leaving it in place would add it a second
                        // time, the same miscompile the SUB_RI note above
                        // describes. Its scaled index is untouched: only
                        // CONSTANTS move in this fallback.
                        if (l.op == Op::LEA_R) {
                            RegAddr la = std::get<RegAddr>(memOperand(l));
                            la.disp = 0;
                            setMemOperand(l, la);
                        }
                        if (idx == constSlot) { l.op = Op::ADD_RI; l.imm = constSum; }
                        stampWidth(l);
                        chainReg = InstrAccess::getDef(l);
                    }
                    for (size_t idx : chain) consumed[idx] = true;
                    ++rewritten;
                    saved += riSlots.size() - 1;
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc",
                            "    constants-only: %zu const add(s) -> 1 (sum=%lld)\n",
                            riSlots.size(), (long long)constSum);
                    return true;
                }
            }
            return false;
}

// The rewrite the plan and the verdict chose: one LEA, two partial sums joined, or a spine.
void ReassocChain::rewrite() {
            // `chain` is END-first; program order is its reverse.
            std::vector<size_t> slots(chain.rbegin(), chain.rend());

            // Emit into the TRAILING slots so the chain's final vreg keeps its
            // definition and position -- every downstream use is untouched.
            // Earlier slots become NOP; their defs were single-use within the
            // chain and now have no readers at all.
            const size_t firstOut = slots.size() - need;

            // Root mode emits into `rootSeq` instead: intermediates under fresh
            // names, the last under the root's own name so every downstream use is
            // untouched. Every chain link but the root is retired.
            std::vector<Instruction> rootSeq;
            std::vector<VReg> rootDefs;
            if (rootMode) {
                const VReg rootDef = InstrAccess::getDef(ins[rootSlot]);
                rootSeq.assign(need, Instr::nop());
                for (size_t k = 0; k + 1 < need; ++k) rootDefs.push_back(minter.mintLike(rootDef));
                rootDefs.push_back(rootDef);
                for (size_t k = 0; k + 1 < slots.size(); ++k) ins[slots[k]] = Instr::nop();
            } else {
                for (size_t k = 0; k < firstOut; ++k)
                    ins[slots[k]] = Instr::nop();
            }
            // The k-th emission target and the name it defines.
            auto target = [&](size_t k) -> Instruction& {
                return rootMode ? rootSeq[k - firstOut] : ins[slots[k]];
            };
            auto targetDef = [&](size_t k) -> VReg {
                return rootMode ? rootDefs[k - firstOut] : InstrAccess::getDef(ins[slots[k]]);
            };

            size_t out = firstOut;
            VReg acc = base;
            auto emit = [&](const Instruction& insn) {
                const size_t k = out++;
                const size_t at = rootMode ? rootSlot : slots[k];
                const VReg d = targetDef(k);
                Instruction& dst = target(k);
                dst = insn;
                dst.rd = d;
                stampWidth(dst);
                acc = d;
                // KEEP `useCount` HONEST. It is built once, before any rewriting,
                // and `absorbable` reads it to decide a non-end link is
                // single-use and therefore safe to NOP. An emission creates NEW
                // uses -- `resolveAddend` can even make it read a vreg the
                // original chain never mentioned -- so a LATER chain in this same
                // pass asks about a value whose count predates those uses,
                // concludes nothing else reads it, and erases the def this
                // instruction depends on. A def-less use is unrepairable
                // downstream: it survives every later pass and fails the compile
                // at RegRewrite with "uncolored virtual register ... use of an
                // undefined value".
                //
                // Counting up only: the NOP'd links' operands lose uses that are
                // not decremented here, which can only make `absorbable` refuse
                // more chains. Declining a rewrite is always safe; stranding a
                // use is not.
                VRegList emittedUses;
                InstrAccess::getUses(dst, emittedUses);
                for (VReg u : emittedUses)
                    if (x64::isVirtualReg(u)) ++useCount[u];
                // What actually LANDS in each slot. The candidate line above
                // shows the chain going in and the verdict; without this there
                // is no record of what came out, which is the half you need when
                // an addend is emitted twice.
                if (trace)
                    CFG_DEBUG_PRINT("Reassoc", "      emit @%zu%s %s\n",
                                    at, rootMode ? "(root)" : "", renderInstr(dst).c_str());
            };
            // Root mode's tail: the last emission takes the root's slot and name, the
            // rest wait for insertion before it. `need` is exactly what every emission
            // path spends, so a mismatch means the root's name would be lost.
            auto finishRoot = [&](size_t emittedEnd) {
                if (!rootMode) return;
                if (emittedEnd - firstOut != need)
                    throw std::runtime_error("reassociate: root placement emitted " +
                                             std::to_string(emittedEnd - firstOut) +
                                             " instruction(s), planned " + std::to_string(need));
                ins[rootSlot] = rootSeq.back();
                rootInserts.push_back({rootSlot, std::vector<Instruction>(rootSeq.begin(),
                                                                          rootSeq.end() - 1)});
            };

            if (useLea) {
                // The whole chain in one instruction. `emit` stamps rd from the
                // slot it lands in, so the final vreg keeps its definition and
                // every downstream use is untouched, exactly as in the general
                // path below.
                emit(Instr::lea_r_indexed(NO_REG, base, regTerms[0].first,
                                          static_cast<int8_t>(regTerms[0].second),
                                          static_cast<int32_t>(constSum)));
                if (trace)
                    CFG_DEBUG_PRINT("Reassoc",
                        "    lea v%d, [v%d + v%d*%lld + %lld]\n",
                        (int)acc.num(), (int)base.num(), (int)regTerms[0].first.num(),
                        (long long)regTerms[0].second, (long long)constSum);
                for (size_t idx : slots) consumed[idx] = true;
                ++rewritten;
                saved += slots.size() - need;
                return;
            }

            // --- Parallel shape: two partial sums instead of one spine -------
            //
            // Ordering alone leaves a LINEAR chain. On sha1's round the ordered
            // spine is `k +f +w[i] +e +rotl(a,5)`: the loop-carried operand is
            // last, but the chain is four adds deep with the LOAD-FUSED add
            // INSIDE it, so the whole chain waits on one accumulator. Computing
            // `e+k+w[i]` and `rotl(a,5)+f` as INDEPENDENT chains and joining them
            // once is 9% faster at the same instruction count: the two bodies
            // differ only in dependency shape.
            //
            // COSTS NO INSTRUCTIONS: |A| + (|B|-1) + 1 join + 1 carried = n adds,
            // exactly what the spine emits, so the slot budget already computed
            // still fits. It costs one more value live at once.
            //
            // This is GCC's `rewrite_expr_tree_parallel` (tree-ssa-reassoc.cc):
            //   - "Just keep loop-carried ops in a separate chain", because
            //     otherwise "the whole chain will have dependencies across the
            //     loop iteration". Our ordering already parks the carried
            //     operand last and we keep it there, joining BEFORE it.
            //   - width is capped at ops/2, "since we can not create more
            //     parallel dependency chains that exceeds such value". With 5
            //     addends that is 2, which is all we emit.
            //   - it wants >= 4 remaining ops, "the smallest ops length we can
            //     break the dependency".
            //   - `get_reassociation_width` searches for the smallest width
            //     still achieving the best cycle count, "to reduce registers
            //     usage" -- 2-wide-only is that rule's answer at our chain
            //     lengths.
            //
            // Unlike GCC, not gated on `ix86_reassociation_width`, which for
            // SCALAR INTEGER is 1 on Intel big cores, or on its uniform
            // single-cycle op model (`get_required_cycles`): this chain has a
            // LOAD in it, and moving that off the recurrence is what a
            // uniform-latency model cannot see.
            // ONE addend emitter, shared by the spine below and the split above,
            // so the two paths cannot disagree about what an addend lowers to.
            // `a` is the accumulator to add onto; the multiplicity > 1 arm burns
            // an extra slot for its shl/imul temp, which is why the split
            // requires unit-cost items (the slot budget was sized for the spine).
            auto emitAddend = [&](const PlanItem& p, VReg a) {
                if (p.isMem) {
                    // Re-emit the load-fused add verbatim except for its
                    // accumulator and destination: base, index, scale, disp and
                    // width are the operand we are moving, and must survive
                    // unchanged. `emit` stamps rd from the slot it lands in.
                    Instruction m = memTerms[p.idx].insn;
                    m.rs1 = a;
                    emit(m);
                    return;
                }
                auto& t = regTerms[p.idx];
                if (t.second == 1) {
                    emit(Instr::add_rr(NO_REG, a, t.first));
                    return;
                }
                // N copies of X summed == X*N -- LLVM OptimizeAdd's "factor"
                // multiply, GCC's transform_add_to_multiply.
                const size_t k = out++;
                const VReg tmp = targetDef(k);
                const bool pow2 = isPow2(t.second);
                Instruction& dst = target(k);
                dst = pow2
                    ? Instr::shl_ri(tmp, t.first,
                                    static_cast<uint8_t>(log2Of(t.second)))
                    : Instr::imul_ri(tmp, t.first, t.second);
                stampWidth(dst);
                if (trace)
                    CFG_DEBUG_PRINT("Reassoc",
                        "    v%d x%lld -> %s v%d\n", (int)t.first.num(),
                        (long long)t.second, pow2 ? "shl" : "imul", (int)tmp.num());
                emit(Instr::add_rr(NO_REG, a, tmp));
            };

            const size_t nonRec = plan.size() - 1;   // items before the carried one
            std::vector<size_t> chainA, chainB;      // indices into `plan`
            const char* noSplit = parallelSplit(chainA, chainB);   // why the spine was kept

            if (trace && !noSplit)
                CFG_DEBUG_PRINT("Reassoc",
                    "    parallel: chains %zu+%zu of %zu addends, join, then the "
                    "carried operand\n",
                    chainA.size(), chainB.size(), plan.size());
            else if (trace)
                CFG_DEBUG_PRINT("Reassoc",
                    "    parallel: declined (%s), %zu addend(s)\n",
                    noSplit, plan.size());

            if (!noSplit) {
                for (size_t i : chainA) emitAddend(plan[i], acc);
                if (constSum != 0) emit(Instr::add_ri(NO_REG, acc, constSum));
                const VReg accA = acc;
                // Chain B starts AT its seed's register, independent of A.
                VReg accB = regTerms[plan[chainB[0]].idx].first;
                for (size_t k = 1; k < chainB.size(); ++k) {
                    emitAddend(plan[chainB[k]], accB);
                    accB = acc;                     // `emit` parked the new def
                }
                emit(Instr::add_rr(NO_REG, accA, accB));   // join
                emitAddend(plan[nonRec], acc);             // carried operand LAST
                finishRoot(out);
                for (size_t idx : slots) consumed[idx] = true;
                ++rewritten;
                saved += slots.size() - need;
                return;
            }

            for (const PlanItem& p : plan) emitAddend(p, acc);
            if (constSum != 0) emit(Instr::add_ri(NO_REG, acc, constSum));
            finishRoot(out);

            for (size_t idx : slots) consumed[idx] = true;
            ++rewritten;
            saved += slots.size() - need;
}

// The parallel shape's partition of the plan (see rewrite): chain A, chain B, then the
// carried operand. Null when it applies; otherwise why the spine is kept.
const char* ReassocChain::parallelSplit(std::vector<size_t>& chainA, std::vector<size_t>& chainB) {
            static const bool parallelShape = kReassocParallel.asBool();
            const size_t nonRec = plan.size() - 1;   // items before the carried one
            const char* noSplit = nullptr;

            if (!parallelShape)          noSplit = "flag-off";
            else if (!blk->loop)         noSplit = "not-in-loop";
            else if (plan.size() < 4)    noSplit = "too-few-addends";
            else {
                // Every item must cost exactly ONE slot -- see emitAddend.
                bool unitCost = true;
                for (const PlanItem& p : plan)
                    if (!p.isMem && regTerms[p.idx].second != 1) { unitCost = false; break; }
                if (!unitCost) noSplit = "repeated-term";
                else {
                    // WHICH items go to chain B, not merely where to cut. A
                    // positional cut fails: chain B must START from a register
                    // term (a mem item is `acc + [mem]` and has no accumulator of
                    // its own), and on sha1 the mem addend sits at plan[1] --
                    // exactly where a midpoint cut wants to begin.
                    //
                    // Partition by KIND, which is also the property that matters:
                    // the LOAD-FUSED addends go to the side chain. A load in the
                    // spine gates every later add on it, and the split exists to
                    // get it off the path the carried operand joins.
                    size_t mems = 0;
                    for (size_t i = 0; i < nonRec; ++i) if (plan[i].isMem) ++mems;
                    const size_t regs = nonRec - mems;
                    if (mems > 0 && regs >= 2) {
                        // Seed B with the LAST non-carried register term: the
                        // latency order puts the readiest operands first, so the
                        // last is the one whose wait best overlaps the load.
                        size_t seed = nonRec;
                        for (size_t i = nonRec; i-- > 0; )
                            if (!plan[i].isMem) { seed = i; break; }
                        chainB.push_back(seed);
                        for (size_t i = 0; i < nonRec; ++i) {
                            if (i == seed) continue;
                            (plan[i].isMem ? chainB : chainA).push_back(i);
                        }
                    } else if (mems == 0 && nonRec >= 3) {
                        // No load to isolate: positional cut, A taking the first
                        // half. A needs >= 1 item (at 0 it is the bare base and
                        // the join re-serializes everything) and B >= 2 (a
                        // one-item B does no add of its own, so the join
                        // degenerates into the step it replaced).
                        const size_t at = nonRec / 2;
                        for (size_t i = 0; i < at; ++i)      chainA.push_back(i);
                        for (size_t i = at; i < nonRec; ++i) chainB.push_back(i);
                    }
                    if (chainA.empty() || chainB.size() < 2) {
                        chainA.clear(); chainB.clear();
                        noSplit = mems ? "no-register-seed" : "unsplittable-width";
                    }
                }
            }
            return noSplit;
}

// A value followed back through copies and constant links (`+ imm`, `- imm`) of width `size`:
// the register the chain starts from and the links' constants summed. Only at the chain's
// width (a narrower link or copy truncates). A register's def is followed when it is the
// function's only one (the fold runs on strict SSA, where that def dominates every read, so the
// value is the same wherever it is read), or when it is in the subtraction's own block before
// the read it feeds (the def map holds a block's LAST def, so one at or after the read is a
// later value). `local`: the walk stayed in that block, `readAt` the root's read there.
struct ChainRoot {
    VReg reg;
    int64_t sum;
    size_t readAt;
    bool local;
};
ChainRoot chainRootOf(const InstrVec& ins, const std::unordered_map<VReg, size_t>& defIdx,
                      const std::unordered_map<VReg, const Instruction*>& onlyDef, VReg v, size_t readAt,
                      uint8_t size) {
    const uint8_t width = size == 0 ? 8 : size;
    ChainRoot c{v, 0, readAt, true};
    for (int guard = 0; guard < 16; ++guard) {
        auto here = defIdx.find(c.reg);
        const bool before = c.local && here != defIdx.end() && here->second < c.readAt;
        auto one = onlyDef.find(c.reg);
        const Instruction* prev = before ? &ins[here->second] : one != onlyDef.end() ? one->second : nullptr;
        if (!prev) break;
        // A copy of a machine register is a root: a CALL clobbers RAX/RDX without a def of
        // them, so "no def between the two reads" says nothing about a physreg.
        const bool copy = prev->op == Op::MOV_RR && (prev->size == 0 ? 8 : prev->size) >= width &&
                          x64::isVirtualReg(prev->rs1);
        const bool link = InstrAccess::isIntAddLink(*prev) && prev->op != Op::ADD_RR && prev->size == size;
        if (!copy && !link) break;
        if (link) c.sum += addLinkImm(*prev);
        c.reg = prev->rs1;
        if (before) c.readAt = here->second;
        else c.local = false;
    }
    return c;
}

size_t foldCancellingAddChains(CFG& cfg) {
    Function* fn = cfg.function;
    if (!fn) return 0;
    const bool trace = cfgDebugActive();
    size_t folded = 0;

    // Each virtual defined once in the function, and that def: what a chain difference walks
    // across blocks. The fold rewrites instructions in place and never inserts or erases one,
    // so the pointers stay valid.
    const std::unordered_map<VReg, int> defCounts = vregDefCounts(cfg);
    std::unordered_map<VReg, const Instruction*> onlyDef;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            auto c = defCounts.find(d);
            if (c != defCounts.end() && c->second == 1) onlyDef[d] = &in;
        }
    }

    for (auto& blk : cfg.blocks) {
        if (!blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;

        // Inline asm seats results through a side payload, so a value it defines
        // is invisible to this def map and would look "defined elsewhere". The
        // reassociation pass above skips such blocks for the same reason.
        bool hasAsm = false;
        for (const Instruction& in : ins)
            if (in.op == Op::ASM_BLOCK) { hasAsm = true; break; }
        if (hasAsm) continue;

        std::unordered_map<VReg, size_t> defIdx;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG) defIdx[d] = i;
        }

        for (size_t i = 0; i < ins.size(); ++i) {
            Instruction& tail = ins[i];
            const bool difference = tail.op == Op::SUB_RR && !tail.isRdFP() && !tail.isRsFP();
            if (!difference && (!InstrAccess::isIntAddLink(tail) || tail.op == Op::ADD_RR)) continue;
            const VReg d = InstrAccess::getDef(tail);
            if (d == NO_REG) continue;
            // VIRTUAL registers only. The entry block's `sub rsp, 0` is a
            // PLACEHOLDER that frame finalization later patches to the real
            // frame size; it reads and writes RSP with a zero immediate, so a
            // naive "the constants sum to zero" test would rewrite the prologue
            // into `mov rsp, rsp` and the program would die on return.
            if (x64::isPhysicalIndex(d)) continue;
            // ADD_RI/SUB_RI SET FLAGS and MOV_RR does not, so folding one away
            // where a later Jcc still reads them drops the condition. Asked across the
            // block's end: a framed epilogue (`mov rsp, rbp ; pop rbp ; ret`)
            // writes no flag, and in-block that read as live at the return.
            if (!flagsDeadAfter(*blk, i, *fn)) {
                if (trace)
                    CFG_DEBUG_PRINT("Reassoc", "  %s: cancel decline v%d: flags live\n",
                                    fn->name.c_str(), (int)d.num());
                continue;
            }

            // `a - b` with a and b on one chain: the difference of their constants. `(i + 1) - i`
            // is a block operator's one-unknown block length, and left as a subtraction it makes
            // every such block's loops run on a runtime trip count. Both reads of the root must
            // see one value: no def of it at or after the earlier read.
            if (difference) {
                VRegList uses;
                InstrAccess::getUses(tail, uses);
                if (uses.size() != 2) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "  %s: difference decline v%d: %zu use(s), not 2\n",
                                        fn->name.c_str(), (int)d.num(), uses.size());
                    continue;
                }
                const ChainRoot a = chainRootOf(ins, defIdx, onlyDef, uses[0], i, tail.size);
                const ChainRoot b = chainRootOf(ins, defIdx, onlyDef, uses[1], i, tail.size);
                if (a.reg != b.reg || a.reg == NO_REG) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "  %s: difference decline v%d: roots v%d (+%lld) and v%d (+%lld) differ\n",
                                        fn->name.c_str(), (int)d.num(), (int)a.reg.num(), (long long)a.sum, (int)b.reg.num(),
                                        (long long)b.sum);
                    continue;
                }
                // One value at both reads: a virtual defined at most once in the function (SSA;
                // none is a parameter), or both reads in this block with no def of it between.
                // Either way not defined here at or after the earlier read.
                auto cnt = defCounts.find(a.reg);
                const bool oneDef = x64::isVirtualReg(a.reg) && (cnt == defCounts.end() || cnt->second == 1);
                auto rd = defIdx.find(a.reg);
                const size_t first = std::min(a.local ? a.readAt : i, b.local ? b.readAt : i);
                if ((!oneDef && !(a.local && b.local)) || (rd != defIdx.end() && rd->second >= first)) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "  %s: difference decline v%d: v%d redefined between its reads\n",
                                        fn->name.c_str(), (int)d.num(), (int)a.reg.num());
                    continue;
                }
                const int64_t k = InstrAccess::wrapToWidth(static_cast<uint64_t>(a.sum - b.sum), tail.size);
                if (k < INT32_MIN || k > INT32_MAX) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc", "  %s: difference decline v%d: %lld has no imm32\n",
                                        fn->name.c_str(), (int)d.num(), (long long)k);
                    continue;
                }
                if (trace)
                    CFG_DEBUG_PRINT("Reassoc", "  %s: fold v%d = (v%d + %lld) - (v%d + %lld) = %lld\n",
                                    fn->name.c_str(), (int)d.num(), (int)a.reg.num(), (long long)a.sum, (int)a.reg.num(),
                                    (long long)b.sum, (long long)k);
                const uint8_t sz = tail.size;
                tail = Instr::mov_ri(d, k);
                tail.size = sz;
                ++folded;
                continue;
            }

            // Walk back through constant links only, summing as we go. Every
            // link must share the tail's width: a narrower link TRUNCATES, so
            // `(x + c)` at 4 bytes and `- c` at 8 do not cancel.
            int64_t sum = addLinkImm(tail);
            VReg cur = tail.rs1;
            int links = 0;      // predecessor links actually consumed
            for (int guard = 0; guard < 8 && cur != NO_REG; ++guard) {
                // `links > 0` is required: a lone `x + 0` also sums to zero, and
                // rewriting it to a copy is DCE's job, not this fold's. It also
                // keeps the fold away from placeholder instructions that carry a
                // zero immediate precisely because something patches it later.
                if (links > 0 && cur != d) {
                    // At the chain's width (4-byte links wrap), and a sum no imm32 holds
                    // at 8 bytes -- `(x + 2^31 - 1) + 3` -- keeps its chain.
                    sum = InstrAccess::wrapToWidth(static_cast<uint64_t>(sum), tail.size);
                    if (sum < INT32_MIN || sum > INT32_MAX) {
                        if (trace)
                            CFG_DEBUG_PRINT("Reassoc", "  %s: cancel decline v%d: sum %lld has no imm32\n",
                                            fn->name.c_str(), (int)d.num(), (long long)sum);
                        break;
                    }
                    // The chain collapses to `cur + sum`, whatever sum is. Zero
                    // gives a copy; anything else gives ONE add against the value
                    // the chain started from.
                    //
                    // The non-zero case matters as much as the cancelling one:
                    // an unrolled copy k reads `(i+k)-1`, which is `i+(k-1)` --
                    // the very expression copy k-1 used for its STORE. Folding
                    // both to the same shape is what lets CSE give them one vreg,
                    // and only then can a MustAlias proof see the load and the
                    // store as the same address.
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc",
                            "  %s: fold v%d = v%d + %lld (%d link(s))\n",
                            fn->name.c_str(), (int)d.num(), (int)cur.num(),
                            (long long)sum, links);
                    const uint8_t sz = tail.size;
                    if (sum == 0) {
                        tail = Instr::mov_rr(d, cur);
                    } else {
                        tail = Instr::add_ri(d, cur, sum);
                    }
                    tail.size = sz;
                    ++folded;
                    break;
                }
                auto it = defIdx.find(cur);
                if (it == defIdx.end()) break;          // defined outside: stop
                const Instruction& prev = ins[it->second];
                if (isRegToRegMove(prev.op)) { cur = prev.rs1; continue; }
                if (!InstrAccess::isIntAddLink(prev) || prev.op == Op::ADD_RR) {
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc",
                            "  %s: cancel stop v%d at v%d: not-a-const-link\n",
                            fn->name.c_str(), (int)d.num(), (int)cur.num());
                    break;
                }
                if (prev.size != tail.size) {           // width change: not a fold
                    if (trace)
                        CFG_DEBUG_PRINT("Reassoc",
                            "  %s: cancel stop v%d at v%d: width %d vs %d\n",
                            fn->name.c_str(), (int)d.num(), (int)cur.num(),
                            (int)prev.size, (int)tail.size);
                    break;
                }
                sum += addLinkImm(prev);
                cur = prev.rs1;
                ++links;
            }
        }
    }

    if (folded && trace)
        CFG_DEBUG_PRINT("Reassoc", "%s: %zu cancelling chain(s) folded\n",
                        fn->name.c_str(), folded);
    return folded;
}
