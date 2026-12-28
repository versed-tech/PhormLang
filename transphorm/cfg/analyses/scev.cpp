#include <transphorm/cfg/analyses/scev.h>

#include <inphorm/x64_regs.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>  // Ssa::Scev::Build scope (the build is LAZY, see getSCEVIter)
#include <transphorm/fast_hash.h>       // hash_mix64: a node's place in the operand order
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>
#include <transphorm/phorm_flags.h>           // kScevExtAddRec

#include <transphorm/cfg/analyses/affine_iv.h>
#include <transphorm/cfg/analyses/dominance.h>    // isLoopInvariant: header dominance
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>         // cfgPhiArgFrom
#include <transphorm/cfg/cfg_debug.h>          // cfgDebugActive, CFG_DEBUG_PRINT (getCountedExitValue trace)
// Pure dominator-walk queries that live with their transform users; boundAtMostByGuard
// asks one of them.
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/transforms/cc_lowering.h>           // NarrowParam, narrowParamExtensions
#include <transphorm/cfg/transforms/dominating_condition.h>
#include <transphorm/cfg/transforms/loop_invariance.h>

#include <algorithm>
#include <bit>          // countr_zero: the congruence a bound's trailing zeros give
#include <cstdint>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

// OrderedCmp (Lt/Le/Gt/Ge for cmpKind) is declared in affine_iv.h.

Flag kScevMergeRange{"scev-merge-range", FlagTier::Internal, CacheImpact::ModuleOutput, true, "SCEV: an opaque value that is a phi has the hull of its inputs' ranges. Default ON"};
// RuntimeOnly on purpose: the modules must come out the same bytes with it on and off.
static Flag kScevPerturb{"scev-perturb", FlagTier::Debug, CacheImpact::RuntimeOnly, false, "SCEV: every value asked for as the analysis is built, so output that depends on which pass asks first differs from a normal compile. Default OFF"};

// ============================================================================
// ScalarEvolutionAnalysis (the AnalysisManager wrapper)
// ============================================================================

std::vector<DependencyRunner> ScalarEvolutionAnalysis::dependencies() {
    // LoopAnalysis populates block->loop / LoopInfo (headers, back edges,
    // members) that the phi->addrec recognition reads. It in turn pulls in
    // Reachability + Dominance.
    return { CFG2_ANALYSIS_DEP(LoopAnalysis) };
}

std::shared_ptr<ScalarEvolution>
ScalarEvolutionAnalysis::runAnalysis(CFG& cfg, AnalysisManager& am) {
    // Deps already ran; the recognizer reads block->loop directly. The parameters that
    // arrive extended are for its guard proofs (buildGuardMaps).
    auto sev = std::make_shared<ScalarEvolution>(
        cfg, cfg.function ? narrowParamExtensions(*cfg.function, am.getTypeRegistry()) : std::vector<NarrowParam>{});
    static const bool perturb = kScevPerturb.asBool();
    if (perturb)
        for (auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions)
                if (const VReg d = InstrAccess::getDef(in); d != NO_REG) (void)sev->getSCEV(d);
        }
    return sev;
}

// ============================================================================
// Def-site index (single def per vreg in strict SSA)
// ============================================================================

void ScalarEvolution::buildDefSites() {
    for (auto& blk : cfg_.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        const auto& ins = blk->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            VReg d = InstrAccess::getDef(ins[i]);
            if (d == NO_REG) continue;
            // Strict SSA: one def per vreg. If a value is (re)defined we keep the
            // first; SCEV stays defensive rather than trusting a broken invariant.
            DefSite& site = defSite_.slot(d);
            if (!site) site = { blk.get(), static_cast<int>(i) };
        }
    }
}

const Instruction* ScalarEvolution::defOf(VReg v, CFGBlock*& blk, int& idx) const {
    auto it = defSite_.find(v);
    if (it == defSite_.end()) { blk = nullptr; idx = -1; return nullptr; }
    blk = it->second.blk; idx = it->second.idx;
    return &blk->irBlock->instructions[idx];
}

// ============================================================================
// Interning + canonicalizing factories
// ============================================================================

static std::string ptrKey(const Scev* p) {
    return std::to_string(reinterpret_cast<uintptr_t>(p));
}

// A distinct, stable interning-key tag per kind (NOT arithmetic on the enum
// value). Add vs Mul must differ so `a+b` and `a*b` never share a key.
static char kindTag(ScevKind k) {
    switch (k) {
        case ScevKind::Constant: return 'C';
        case ScevKind::Unknown:  return 'U';
        case ScevKind::Add:      return '+';
        case ScevKind::Mul:      return '*';
        case ScevKind::AddRec:   return 'R';
        case ScevKind::SExt:     return 'S';
        case ScevKind::ZExt:     return 'Z';
        case ScevKind::Trunc:    return 'T';
        case ScevKind::UDiv:     return '/';
        case ScevKind::And:      return '&';
        case ScevKind::Xor:      return '^';
        case ScevKind::Sar:      return '>';
        case ScevKind::Load:     return 'L';
    }
    throw std::runtime_error("scev kindTag: unhandled ScevKind");
}

std::string ScalarEvolution::key(const Scev& n) const {
    std::string k(1, kindTag(n.kind));
    switch (n.kind) {
        case ScevKind::Constant: k += std::to_string(n.constVal); break;
        case ScevKind::Unknown:  k += std::to_string(n.unknownReg.num()); break;
        case ScevKind::AddRec:
            k += ptrKey(n.operands.empty() ? nullptr : n.operands[0]) +
                 "," + ptrKey(n.step) +
                 "," + std::to_string(reinterpret_cast<uintptr_t>(n.loop));
            // WIDTH IS PART OF THE VALUE, exactly as it is for Add/Mul below: a
            // recurrence of width 4 evolves mod 2^32 and one of width 8 mod
            // 2^64, and over the same (start, step, loop) those are different
            // sequences the moment the narrow one wraps.
            //
            // Leaving it out is a MISCOMPILE, not a missed optimization: getExt's
            // sub-word-ext-of-a-recurrence rule builds the narrow wrapping form
            // (`sext.4({2016,+,64})` -> `{2016,+,64}` at width 4), and a width-8
            // `{2016,+,64}` for the same loop already interned would be handed
            // back instead, so the extension vanishes and a wrapping int32 series
            // is summed with the 64-bit triangular closed form.
            k += "w"; k += std::to_string(n.width);
            break;
        case ScevKind::SExt: case ScevKind::ZExt: case ScevKind::Trunc:
            k += std::to_string(n.width) + "," +
                 ptrKey(n.operands.empty() ? nullptr : n.operands[0]);
            break;
        case ScevKind::UDiv:   // num, den (ordered — division is not commutative)
        case ScevKind::And:    // getAnd/getXor canonicalize the constant to
        case ScevKind::Xor:    // operands[1], so a fixed order is canonical
        case ScevKind::Sar:    // Sar is ordered by nature (value, shift)
            k += ptrKey(n.operands.size() > 0 ? n.operands[0] : nullptr) + "," +
                 ptrKey(n.operands.size() > 1 ? n.operands[1] : nullptr);
            break;
        case ScevKind::Load:   // what is read, and how much of it
            k += std::to_string(n.width) + ",";
            if (n.slot) k += "s" + std::to_string(n.slot) + "+" + std::to_string(n.constVal);
            else        k += ptrKey(n.operands.empty() ? nullptr : n.operands[0]);
            break;
        case ScevKind::Add: case ScevKind::Mul:   // operands already canonical
            for (const Scev* o : n.operands) { k += ptrKey(o); k += ","; }
            // A sum/product's produced value depends on its truncation width +
            // signedness: an int32 `a+b` (wraps at 2^32) is a DIFFERENT value from
            // an i64 `a+b` over the same operand SCEVs, so they must not share a
            // node. (Also keeps getRange's per-node type clamp coherent.)
            k += "w"; k += std::to_string(n.typeWidth); k += n.typeSigned ? 's' : 'u';
            break;
    }
    return k;
}

// Stamp `n`'s place in the canonical order (Scev::loopDepth, lastReg, shape) from its own
// fields and its operands' stamps. Every field the intern key reads, so two nodes differ in
// one of them unless the hash collides. `defLoop` is the loop an Unknown is defined in.
static void stampOrder(Scev& n, const LoopInfo* defLoop) {
    uint64_t h = hash_mix64(static_cast<uint64_t>(n.kind) + 1, static_cast<uint64_t>(n.width) + 1);
    auto mix = [&h](uint64_t x) { h = hash_mix64(h ^ x, kHashP1); };
    auto take = [&](const Scev* o) {
        mix(o ? o->shape : 0);
        if (!o) return;
        n.loopDepth = std::max(n.loopDepth, o->loopDepth);
        n.lastReg = std::max(n.lastReg, o->lastReg);
    };
    mix(static_cast<uint64_t>(n.constVal));
    mix((static_cast<uint64_t>(n.typeWidth) << 1) | (n.typeSigned ? 1u : 0u));
    mix(n.slot);
    if (n.kind == ScevKind::Unknown) {
        n.lastReg = n.unknownReg.num();
        mix(n.lastReg);
    }
    if (n.loop) mix(n.loop->header->id + 1);
    if (const LoopInfo* varies = n.loop ? n.loop : defLoop) n.loopDepth = static_cast<uint32_t>(varies->depth());
    for (const Scev* o : n.operands) take(o);
    if (n.step) take(n.step);
    n.shape = h;
}

const Scev* ScalarEvolution::intern(Scev&& n) {
    std::string k = key(n);
    auto it = interned_.find(k);
    if (it != interned_.end()) {
        // The same value: what each maker proved of it holds, so the node carries all of it.
        Scev& known = *it->second;
        known.noWrap = known.noWrap || n.noWrap;
        known.sign = std::max(known.sign, n.sign);   // ScevSign is ordered weakest to strongest
        known.nonNeg = known.sign == ScevSign::NonNegativeInt;
        return &known;
    }
    // Expression size, stamped before the node is published so every consumer
    // (and every later intern that takes this node as an operand) sees it. Summed
    // over operands + step, SATURATING: the counter is a guard input, and a node
    // big enough to overflow it is one the guards must reject anyway.
    {
        uint64_t sz = 1;
        for (const Scev* o : n.operands) sz += (o ? o->size : 1u);
        if (n.step) sz += n.step->size;
        n.size = (sz > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(sz);
    }
    CFGBlock* defBlock = nullptr;
    int defIdx = -1;
    if (n.kind == ScevKind::Unknown) defOf(n.unknownReg, defBlock, defIdx);
    stampOrder(n, defBlock ? defBlock->loop : nullptr);
    n.id = nextScevId_++;
    pool_.push_back(std::move(n));
    Scev* p = &pool_.back();
    interned_[std::move(k)] = p;
    return p;
}

const Scev* ScalarEvolution::getConstant(int64_t c) {
    Scev n; n.kind = ScevKind::Constant; n.constVal = c;
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getUnknown(VReg v) {
    Scev n; n.kind = ScevKind::Unknown; n.unknownReg = v;
    return intern(std::move(n));
}

// An address computation `lea rd, [base + index*scale + disp]` over registers. Not the slot
// form, whose displacement is a packed frame-slot ID rather than a number (see getSCEV).
static bool isRegLea(const Instruction& in) {
    if (in.op != Op::LEA_R) return false;
    const MemOperand addr = memOperand(in);
    return std::get_if<RegAddr>(&addr) != nullptr;
}

bool scevBefore(const Scev* a, const Scev* b) {
    if (a->loopDepth != b->loopDepth) return a->loopDepth < b->loopDepth;
    if (a->lastReg != b->lastReg) return a->lastReg < b->lastReg;
    if (a->shape != b->shape) return a->shape < b->shape;
    return a->id < b->id;
}

// The operand order of a sum or product: non-constants first, the lone constant term last,
// so a sum reads `(v3 + 3)`, not `(3 + v3)`. ScevExpander emits its add/imul chain in it.
static bool constLast(const Scev* a, const Scev* b) {
    bool ac = a->kind == ScevKind::Constant, bc = b->kind == ScevKind::Constant;
    if (ac != bc) return !ac;
    return scevBefore(a, b);
}

// The value a typed (1-4 byte) node folds to when every operand is a constant: the
// sum or product TRUNCATED to the type and extended back, as the sized op computes
// it. Returning `c` unwrapped makes a 16-bit `8192 * 4` the constant 32768, and the
// address folder then puts +32768 into a displacement the program reads at -32768
// (typed_sum_index_wrap_selftest "i16 i*4 wraps"). getExt narrows constants for the
// same reason; the arithmetic is the one shared definition in encoder_instruction.h.
static int64_t typedConstantValue(int64_t c, int typeWidth, bool typeSigned) {
    if (typeWidth < 1 || typeWidth > 4) return c;
    return typeSigned ? narrowSigned(c, uint8_t(typeWidth)) : narrowUnsigned(c, uint8_t(typeWidth));
}

const Scev* ScalarEvolution::getAdd(std::vector<const Scev*> ops, int typeWidth, bool typeSigned) {
    std::vector<const Scev*> flat;
    int64_t c = 0;
    for (const Scev* o : ops) {
        // Flatten only a SAME-WIDTH inner sum: truncation is modular, so
        // trunc_W(trunc_W(a+b)+c) == trunc_W(a+b+c) and flattening is sound; but
        // trunc_W2(trunc_W1(a+b)+c) with W1 != W2 is NOT, so a differently-typed
        // inner Add stays an opaque operand (its own truncation is preserved).
        // SIZE-GUARDED: flattening is what makes a sum's operand count grow, and
        // unbounded it is exponential in reassignment depth (see Scev::size). Past
        // the cap the inner Add stays an OPAQUE operand -- a valid, smaller
        // representation of the same value, costing only reach on an expression
        // already far larger than anything a consumer reasons about.
        if (o->kind == ScevKind::Add && o->typeWidth == typeWidth &&
            flat.size() + o->operands.size() <= kScevMaxAddOps &&
            o->size < kScevHugeExprSize) {
            for (const Scev* i : o->operands) {
                if (i->kind == ScevKind::Constant) c += i->constVal;
                else flat.push_back(i);
            }
        } else if (o->kind == ScevKind::Constant) {
            c += o->constVal;
        } else {
            flat.push_back(o);
        }
    }
    // Collect LIKE TERMS: `c1*X + c2*X` -> `(c1+c2)*X`, `X + X` -> `2*X` (LLVM getAddExpr's
    // duplicate-operand fold and CollectAddOperandsWithScales). Without it `h = (h << 1) + h`
    // keeps `2h + h` as two terms, so a chain of n such links is a sum of 2^n terms -- grown
    // until the size caps stop it, and paid for in every analysis that builds it. Exact under wrap: scales add modulo 2^64, and the
    // rebuilt Mul carries this sum's width, so a typed sum keeps its truncation.
    static const bool likeTerms = kScevLikeTerms.asBool();
    if (likeTerms && flat.size() > 1) {
        std::vector<std::pair<const Scev*, uint64_t>> terms;   // key, scale; first-seen order
        FlatMap<const Scev*, size_t> termOf;
        bool repeated = false;
        for (const Scev* o : flat) {
            const Scev* key = o;
            uint64_t scale = 1;
            if (o->kind == ScevKind::Mul && o->typeWidth == typeWidth &&
                o->operands.back()->kind == ScevKind::Constant) {   // constLast: the scale
                scale = static_cast<uint64_t>(o->operands.back()->constVal);
                std::vector<const Scev*> rest(o->operands.begin(), o->operands.end() - 1);
                key = rest.size() == 1 ? rest[0] : getMul(std::move(rest), typeWidth, typeSigned);
            }
            auto [it, fresh] = termOf.try_emplace(key, terms.size());
            if (fresh) terms.push_back({key, scale});
            else { terms[it->second].second += scale; repeated = true; }
        }
        if (repeated) {
            flat.clear();
            for (const auto& [key, scale] : terms) {
                const int64_t k = typedConstantValue(static_cast<int64_t>(scale), typeWidth, typeSigned);
                if (k == 0) continue;
                const Scev* t = k == 1 ? key : getMul({ getConstant(k), key }, typeWidth, typeSigned);
                // A scale distributed over a sum comes back as one: keep this sum flat.
                if (t->kind == ScevKind::Add && t->typeWidth == typeWidth) {
                    for (const Scev* i : t->operands) {
                        if (i->kind == ScevKind::Constant) c += i->constVal;
                        else flat.push_back(i);
                    }
                } else if (t->kind == ScevKind::Constant) {
                    c += t->constVal;
                } else {
                    flat.push_back(t);
                }
            }
        }
    }
    // Merge recurrences of the SAME loop and width:
    //   {a,+,s}<L> + {b,+,t}<L>  ==  {a+b,+,s+t}<L>
    // the Add counterpart of getMul's constant-over-AddRec distribution below.
    // Without it a sum of two recurrences stays an opaque Add{AddRec,AddRec} and
    // every consumer that asks "is this affine in L" answers no -- after
    // reassociation an accumulator `7k + 57k + 2016` has each piece recognised but
    // not their SUM, so the LEAF value operator strength reduction would reduce
    // never exists as a candidate.
    //
    // Exact under defined wrap: adding componentwise is congruent mod 2^w when
    // both recurrences share the width. noWrap/nonNeg are DROPPED, as in the
    // getMul distribution: a sum may wrap where neither addend does.
    for (size_t i = 0; i + 1 < flat.size(); ++i) {
        if (flat[i]->kind != ScevKind::AddRec) continue;
        for (size_t j = i + 1; j < flat.size(); ++j) {
            if (flat[j]->kind != ScevKind::AddRec) continue;
            if (flat[j]->loop != flat[i]->loop) continue;
            if (flat[j]->width != flat[i]->width) continue;
            const Scev* merged = getAddRec(
                getAdd({ flat[i]->operands[0], flat[j]->operands[0] }, typeWidth, typeSigned),
                getAdd({ flat[i]->step,        flat[j]->step        }, typeWidth, typeSigned),
                flat[i]->loop, flat[i]->width, /*noWrap*/false, ScevSign::Unknown);
            flat[i] = merged;
            flat.erase(flat.begin() + j);
            --j;
        }
    }

    if (flat.empty()) return getConstant(typedConstantValue(c, typeWidth, typeSigned));
    if (c != 0) flat.push_back(getConstant(c));
    std::sort(flat.begin(), flat.end(), constLast);
    if (flat.size() == 1) return flat[0];
    Scev n; n.kind = ScevKind::Add; n.operands = std::move(flat);
    n.typeWidth = typeWidth; n.typeSigned = typeSigned;
    return intern(std::move(n));
}

// Two-operand entry points. The vector the general form takes by value is built
// HERE rather than in the caller's frame -- see the header for why that matters
// to `build`'s stack depth.
const Scev* ScalarEvolution::getAdd2(const Scev* a, const Scev* b,
                                     int typeWidth, bool typeSigned) {
    return getAdd({ a, b }, typeWidth, typeSigned);
}

const Scev* ScalarEvolution::getMul2(const Scev* a, const Scev* b,
                                     int typeWidth, bool typeSigned) {
    return getMul({ a, b }, typeWidth, typeSigned);
}

const Scev* ScalarEvolution::getMul(std::vector<const Scev*> ops, int typeWidth, bool typeSigned) {
    std::vector<const Scev*> flat;
    int64_t c = 1;
    for (const Scev* o : ops) {
        if (o->kind == ScevKind::Mul && o->typeWidth == typeWidth) {   // same-width only (see getAdd)
            for (const Scev* i : o->operands) {
                if (i->kind == ScevKind::Constant) c *= i->constVal;
                else flat.push_back(i);
            }
        } else if (o->kind == ScevKind::Constant) {
            c *= o->constVal;
        } else {
            flat.push_back(o);
        }
    }
    if (c == 0) return getConstant(0);
    // Distribute a constant scale over a SUM or RECURRENCE:
    //   c * (a + b)     -> c*a + c*b
    //   c * {a,+,s}<L>  -> {c*a,+,c*s}<L>
    // so a scaled index/address (`i*4`, `(i+1)*4`) canonicalizes to an AddRec (or a
    // sum of them) instead of an opaque `Mul{const, AddRec}` -- LSR and the
    // dependence test then see the affine form directly. GATED on typeWidth == 0
    // (64-bit): distribution is value-exact modulo 2^w only when all sub-products
    // share the width, and a sub-word `Mul`/`Add` carries a truncation clamp
    // (getRange) that the distributed form would compute at a different granularity;
    // the 64-bit case has no clamp to lose. No-wrap/non-neg on the distributed
    // AddRec is dropped (a scaled recurrence may wrap even if the original did not).
    if (c != 1 && flat.size() == 1) {
        const Scev* f = flat[0];
        // Sub-word distribution (typeWidth != 0) is value-exact when the products are
        // computed at the SAME width W: trunc_W(c*(a+k*s)) == (trunc_W(c*a) +
        // k*trunc_W(c*s)) mod 2^W, since a W-bit multiply wraps mod 2^W identically.
        // The resulting recurrence is
        // WRAPPING (noWrap/nonNeg dropped) and carries the op's width W, so range
        // consumers get the conservative full range while width-W consumers (operator
        // strength reduction) see the affine form -- this makes a same-width `int`
        // body recurrence (`2i+7`) visible as an AddRec. 64-bit (typeWidth == 0) is the
        // no-clamp case: distribute at 64-bit and keep the source AddRec's width.
        const int subW  = typeWidth;                        // 0 => 64-bit, else W
        const bool subS = (typeWidth == 0) ? false : typeSigned;
        const int recW  = (typeWidth == 0) ? f->width : typeWidth;
        if (f->kind == ScevKind::AddRec) {
            return getAddRec(getMul({ getConstant(c), f->operands[0] }, subW, subS),
                             getMul({ getConstant(c), f->step }, subW, subS),
                             f->loop, recW, /*noWrap*/false, ScevSign::Unknown);
        }
        // SIZE-GUARDED, for the same reason as getAdd's flattening: distributing a
        // constant across an n-ary sum multiplies the work by n, and paired with
        // that flattening it doubles the operand count per level of arithmetic
        // depth. Past the cap the product stays an opaque Mul{const, Add} -- the
        // same value, and nothing useful comes of the affine form of a 500-term sum.
        //
        // The SUM's own type must agree too, as in getAdd's flattening: a typed
        // (narrower) Add that may wrap is its operands' sum WRAPPED into that type, and
        // scaling the operands at this width drops the wrap -- `4 * sext.4(lo + len)`
        // would become `4*lo + 4*len` over the raw 32-bit `lo`, an LSR exit bound 2^34
        // bytes out for a negative lo (unroll_countdown_selftest). One that cannot
        // wrap IS its operands' plain sum, the value the expander builds for it.
        if (f->kind == ScevKind::Add &&
            (f->typeWidth == typeWidth || cannotWrap(f)) &&
            f->operands.size() <= kScevMaxDistOps &&
            f->size < kScevHugeExprSize) {
            std::vector<const Scev*> dist;
            dist.reserve(f->operands.size());
            for (const Scev* op : f->operands)
                dist.push_back(getMul({ getConstant(c), op }, subW, subS));
            return getAdd(dist, subW, subS);
        }
    }
    if (flat.empty()) return getConstant(typedConstantValue(c, typeWidth, typeSigned));
    if (c != 1) flat.push_back(getConstant(c));
    std::sort(flat.begin(), flat.end(), constLast);
    if (flat.size() == 1) return flat[0];
    Scev n; n.kind = ScevKind::Mul; n.operands = std::move(flat);
    n.typeWidth = typeWidth; n.typeSigned = typeSigned;
    return intern(std::move(n));
}

const Scev* ScalarEvolution::affineAddRec(const Scev* s, LoopInfo* L) {
    // Fold an affine-in-L value into a SINGLE recurrence {start,+,step}<L>, absorbing
    // every loop-invariant term -- constant or symbolic -- into the start:
    // `2i+7` -> {7,+,2}, `i*n + j` (inner loop j) -> {i*n,+,1}. On-demand only (does
    // NOT change getSCEV's default output, so the address LSR's decomposeAffine sees
    // the same Add{AddRec,...} shape); operator strength reduction uses this to
    // materialize the value as ONE additive IV. The decomposition is affineInLoop's.
    //
    // A typed (1-4 byte) Add or Mul that may wrap is its operands' exact result
    // WRAPPED into its type, and the wrap commutes with the recurrence:
    // wrap_W(start + k*step) is the W-bit recurrence {start,+,step}. So it folds to a
    // recurrence at ITS width, exact in the low W bytes only -- a consumer may read no
    // more (IVUsers stops at the sext of such a value the same way).
    if (!s || !L) return nullptr;
    if (s->kind == ScevKind::AddRec) return (s->loop == L) ? s : nullptr;
    if (!mentionsLoop(s, L)) return nullptr;
    const bool wraps = (s->kind == ScevKind::Add || s->kind == ScevKind::Mul) &&
                       s->typeWidth >= 1 && s->typeWidth <= 4 && !cannotWrap(s);
    const Scev* exact = !wraps ? s
                      : s->kind == ScevKind::Add ? getAdd(s->operands, /*w*/0, /*sg*/false)
                                                 : getMul(s->operands, /*w*/0, /*sg*/false);
    int64_t step = 0;
    const Scev* start = nullptr;
    if (!affineInLoop(exact, L, step, start) || step == 0) return nullptr;
    // What is left must hold still while L runs. affineInLoop keeps only L's own recurrence
    // out of it: a recurrence of a loop INSIDE L, or a value L computes, passes there
    // (`k * 24 + i`, with i what an inner loop counted this trip), and is no start -- the
    // value steps by 24 a trip only if that count never changes.
    if (!isLoopInvariant(start, L)) return nullptr;
    // An exact value keeps its recurrence's width.
    int width = 8;
    if (wraps) {
        width = s->typeWidth;
    } else {
        // The first recurrence of L in operand order. A node searched once without a
        // find holds none, so it is not searched again: without that, a deep invariant
        // DAG (`h = (h << 1) + h` from a parameter, 40 links) is searched once per path.
        FlatSet<const Scev*> searched;
        std::function<const Scev*(const Scev*)> recOf = [&](const Scev* t) -> const Scev* {
            if (t->kind == ScevKind::AddRec) return t->loop == L ? t : nullptr;
            if (!searched.insert(t).second) return nullptr;
            for (const Scev* o : t->operands)
                if (const Scev* r = recOf(o)) return r;
            return nullptr;
        };
        if (const Scev* r = recOf(s)) width = r->width;
    }
    return getAddRec(start, getConstant(step), L, width, /*noWrap*/false, ScevSign::Unknown);
}

const Scev* ScalarEvolution::getAddRec(const Scev* start, const Scev* step, LoopInfo* loop,
                                       int widthBytes, bool noWrap, ScevSign sign) {
    // WIDTH enters the interning key (see `key`): it is part of the VALUE, and
    // omitting it would let a narrow wrapping recurrence alias a wide one.
    //
    // noWrap + the sign stay out deliberately: they are FACTS ABOUT a value, not the value, so
    // the one node carries every proof made of it (see intern) -- a caller that did
    // not bother to prove no-wrap gets a node that carries the proof someone
    // else did, which is sound, while the reverse (keying on them) would mint
    // two nodes for one value and break the pointer-equality every consumer
    // uses to recognise them as the same. buildProvenCounters makes those proofs
    // before anything else in the loop reads the node.
    //
    // A ZERO STEP is no recurrence: `{x,+,0}` is x on every iteration, and LLVM's
    // getAddRecExpr folds it the same way. Left standing, a merge that cancels the steps
    // (`k*3 - k*2`) keeps a `{0,+,0}` term in a sum, which then reads as no single AddRec
    // and is not reduced. Only where x already IS the value at this width: a constant
    // it represents exactly, or an expression of that width; otherwise the AddRec
    // carries a truncation x does not.
    if (step && start && step->kind == ScevKind::Constant && step->constVal == 0) {
        const bool exact = start->kind == ScevKind::Constant
            ? widthBytes >= 8 || narrowSigned(start->constVal, uint8_t(widthBytes)) == start->constVal
            : start->width == widthBytes;
        if (exact) return start;
    }
    Scev n; n.kind = ScevKind::AddRec; n.operands = { start }; n.step = step;
    n.loop = loop; n.width = widthBytes; n.noWrap = noWrap;
    n.sign = sign; n.nonNeg = sign == ScevSign::NonNegativeInt;
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getExt(ScevKind kind, const Scev* op, int width) {
    // A CONSTANT MUST BE EXTENDED, not passed through. A constant off by a
    // truncation still bounds the same loop, but `Ssa::LoopExitValues`
    // MATERIALIZES a SCEV as a `MOV_RI`: there the constant IS the emitted code,
    // so handing back the untruncated value emits the wrong number.
    //
    //     int acc = 0; int v = -1234567;
    //     for 0..4 : k { acc = acc + u8(v); v = v + 1; }
    //     // must fold to 490 (the sum of v's low bytes), not -4938262 (the sum of v).
    if (op->kind == ScevKind::Constant) {
        if (width < 1 || width > 4) return op;      // 8 bytes: nothing to drop
        // `narrowSigned` / `narrowUnsigned` (inphorm/encoder_instruction.h) are the ONE
        // definition of this arithmetic, shared with the interpreter's canonicalization
        // and const_prop's folds. They take the width in BYTES, which is what `width`
        // already is. Spelling it out again here is how a fold ends up disagreeing
        // with the runtime about the same value.
        const int64_t c = op->constVal;
        if (kind == ScevKind::SExt) return getConstant(narrowSigned(c, uint8_t(width)));
        if (kind == ScevKind::ZExt) return getConstant(narrowUnsigned(c, uint8_t(width)));
        return op;                                  // not an extension kind
    }
    // Identity fold: `ext(x, from=width)` reproduces x
    // exactly when x's PROVEN range already fits the from-width -- the truncate to
    // `width` the extend implies drops no bits, and the fill matches x's own high
    // bits. SExt needs x in [-2^(bits-1), 2^(bits-1)); ZExt needs x in [0, 2^bits).
    // This cancels the `sext(trunc(wide_iv))` round-trip that `int(size_t_iv)`
    // array indexing builds (`buf[int(i)*8+int(j)]`), collapsing the index to a
    // clean wide AddRec so LSR can materialize `[base + i*8 + j]` in i64. SOUND:
    // when the fit holds, getRange(op) == getRange(ext(op)) (getRange for a from-
    // `width` ext returns exactly that window), so no consumer's range changes;
    // fires only on a range PROVEN sub-window (never widens what SCEV can prove).
    if ((kind == ScevKind::SExt || kind == ScevKind::ZExt) &&
        width >= 1 && width <= 4) {
        ScevRange r = getRange(op);
        if (!r.full) {
            const int bits = 8 * width;
            int64_t lo, hi;
            if (kind == ScevKind::SExt) {
                lo = -(int64_t(1) << (bits - 1));
                hi =  (int64_t(1) << (bits - 1)) - 1;
            } else {
                lo = 0;
                hi = (int64_t(1) << bits) - 1;
            }
            if (r.lo >= lo && r.hi <= hi) {             // extend is a no-op on op
                static const bool trExt = kUnrollRecognize.asBool();
                if (trExt && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
                    std::printf("[SCEV-EXT %s] %s.%d dropped, its operand's range [%lld,%lld] fits: %s "
                                "[type w%d, cannotWrap=%d]\n",
                                cfg_.function ? cfg_.function->name.c_str() : "?",
                                kind == ScevKind::SExt ? "sext" : "zext", width, (long long)r.lo,
                                (long long)r.hi, str(op).c_str(), op->typeWidth, (int)cannotWrap(op));
                return op;
            }
        }
    }

    // SUB-WORD EXTENSION OF A RECURRENCE IS A RECURRENCE AT THAT WIDTH.
    // `ext_W(x)` is zext/sext of x's low W bytes, and truncation distributes
    // over an affine recurrence exactly:
    //
    //     trunc_W(a + k*s)  ==  (trunc_W(a) + k*trunc_W(s))  mod 2^(8W)
    //
    // -- the same identity getMul relies on to distribute a constant over a
    // sub-word AddRec ("a W-bit multiply wraps mod 2^W identically"). The result
    // is a WRAPPING recurrence: noWrap and nonNeg are dropped and its width is W,
    // so getRange still answers fullRange for it and no range consumer gains a
    // fact it has not proven.
    //
    // Without this an UNSIGNED IV's arithmetic never reaches affine form. A
    // `size_t` range-for counter narrowed by `u32(k)` builds `k*31` as
    //     ((zext.4 {0,+,1}) * 32) + ((zext.4 {0,+,1}) * -1)
    // and getMul cannot distribute, because its operand is an EXT WRAPPING an
    // AddRec rather than an AddRec -- so the two products never merge into
    // {0,+,31}. Worse, `governingAddRec` then sees through to the inner {0,+,1}
    // and reports STEP 1, so operator strength reduction skips the value as
    // "already an add" when it is really 31*k recomputed every iteration. gcc
    // carries it as an additive IV and pays nothing.
    //
    // The identity fold above is the STRONGER rule and runs first: where the
    // operand's proven range already fits the width the extension vanishes
    // outright and the WIDE recurrence survives with its no-wrap facts intact.
    // This is the fallback for when no such range is provable.
    if ((kind == ScevKind::SExt || kind == ScevKind::ZExt) &&
        width >= 1 && width <= 4 && op->kind == ScevKind::AddRec &&
        !op->operands.empty() && op->step) {
        static const bool distribute = kScevExtAddRec.asBool();
        if (distribute) {
            return getAddRec(getExt(kind, op->operands[0], width),
                             getExt(kind, op->step, width),
                             op->loop, width, /*noWrap*/false, ScevSign::Unknown);
        }
    }

    Scev n; n.kind = kind; n.operands = { op }; n.width = width;
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getUDiv(const Scev* num, const Scev* den) {
    if (den->kind == ScevKind::Constant) {
        if (den->constVal == 1) return num;                 // x /u 1 == x
        if (num->kind == ScevKind::Constant && den->constVal != 0)
            return getConstant(static_cast<int64_t>(
                static_cast<uint64_t>(num->constVal) /
                static_cast<uint64_t>(den->constVal)));     // fold constant /u constant
    }
    // Never fold `/u 0` (that is the program's UB, not ours to invent a value
    // for) -- keep it symbolic; the expander declines to materialize it.
    Scev n; n.kind = ScevKind::UDiv; n.operands = { num, den };
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getAnd(const Scev* a, const Scev* b) {
    if (!a || !b) return nullptr;
    if (a->kind == ScevKind::Constant && b->kind == ScevKind::Constant)
        return getConstant(a->constVal & b->constVal);
    // Canonicalize the constant into operands[1] so `x & C` interns to one node
    // however the IR ordered it (AND is commutative). Without this the same
    // expression from AND_RI and a commuted AND_RR would be two nodes.
    if (a->kind == ScevKind::Constant) std::swap(a, b);
    Scev n; n.kind = ScevKind::And; n.operands = { a, b };
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getXor(const Scev* a, const Scev* b) {
    if (!a || !b) return nullptr;
    if (a->kind == ScevKind::Constant && b->kind == ScevKind::Constant)
        return getConstant(a->constVal ^ b->constVal);
    if (a->kind == ScevKind::Constant) std::swap(a, b);   // constant -> operands[1]
    Scev n; n.kind = ScevKind::Xor; n.operands = { a, b };
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getSar(const Scev* a, const Scev* shift) {
    if (!a || !shift) return nullptr;
    // Only a CONSTANT, in-range shift is modelled; a variable shift amount tells
    // us nothing useful and x86 masks it to 6 bits, which is a trap not worth
    // encoding here.
    if (shift->kind != ScevKind::Constant ||
        shift->constVal < 0 || shift->constVal > 63)
        return getUnknown(NO_REG);
    if (a->kind == ScevKind::Constant)
        return getConstant(a->constVal >> shift->constVal);
    Scev n; n.kind = ScevKind::Sar; n.operands = { a, shift };
    return intern(std::move(n));
}

const Scev* ScalarEvolution::getLoad(const Scev* addr, uint32_t slot, int64_t offset, int width) {
    Scev n; n.kind = ScevKind::Load; n.width = width; n.slot = slot;
    if (slot) n.constVal = offset;
    else      n.operands = { addr };
    return intern(std::move(n));
}

const Scev* ScalarEvolution::addressScev(const RegAddr& r, int aw, bool asg) {
    const Scev* s = (r.base != NO_REG) ? getSCEV(r.base) : getConstant(0);
    if (r.index != NO_REG) {
        const Scev* idxScev = getSCEV(r.index);
        int sc = r.scale ? r.scale : 1;
        if (sc != 1) idxScev = getMul2(idxScev, getConstant(sc), aw, asg);
        s = getAdd2(s, idxScev, aw, asg);
    }
    if (r.disp != 0) s = getAdd2(s, getConstant(r.disp), aw, asg);
    return s;
}

const Scev* ScalarEvolution::memAddendScev(const Instruction& def) {
    if (!translationCheck_) return nullptr;
    const MemOperand addr = memOperand(def);
    if (const SlotAddr* s = std::get_if<SlotAddr>(&addr))
        return getLoad(nullptr, s->slot.raw, s->offset, def.size);
    if (const RegAddr* r = std::get_if<RegAddr>(&addr)) {
        // A segment-relative address names different memory than the same bits without one.
        if (r->seg != 0) return nullptr;
        // An ADDRESS is 64-bit arithmetic whatever width the load is.
        return getLoad(addressScev(*r, 0, false), 0, 0, def.size);
    }
    return nullptr;
}

// ============================================================================
// getSCEV — recursive construction over SSA defs
// ============================================================================

// The registers `build` will call getSCEV on for `v`. Mirrors build's switch;
// see the header for why a mismatch is safe (it costs depth, not correctness).
// PHI is deliberately absent: those stay recursive.
void ScalarEvolution::buildOperands(VReg v, VReg* out, int& n) {
    n = 0;
    if (!x64::isVirtualReg(v)) return;
    CFGBlock* blk = nullptr; int idx = -1;
    const Instruction* def = defOf(v, blk, idx);
    if (!def) return;                       // entry-live: no operands
    switch (def->op) {
        case Op::MOV_RR:
        case Op::COPY:
        case Op::MOVX_RR:
        case Op::ADD_RI:
        case Op::SUB_RI:
        case Op::XOR_RI:
        case Op::SAR_RI:
        case Op::AND_RI:
        case Op::IMUL_RI:
        case Op::SHL_RI:
            if (def->rs1 != NO_REG) out[n++] = def->rs1;
            return;
        case Op::ADD_RR:
        case Op::SUB_RR:
        case Op::XOR_RR:
        case Op::AND_RR:
        case Op::IMUL_RR:
            if (def->rs1 != NO_REG) out[n++] = def->rs1;
            if (def->rs2 != NO_REG) out[n++] = def->rs2;
            return;
        case Op::LEA_R: {
            // Slot-form LEA is an opaque address, not arithmetic -- build reads
            // no operands from it (see the slot-form note in build).
            const MemOperand addr = memOperand(*def);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r) return;
            if (r->base != NO_REG) out[n++] = r->base;
            if (r->index != NO_REG) out[n++] = r->index;
            return;
        }
        case Op::ADD_RM:
            // rs1 only: build reads the address registers through memAddendScev,
            // which the explicit stack does not mirror (a miss costs depth only).
            if (translationCheck_ && def->rs1 != NO_REG) out[n++] = def->rs1;
            return;
        default:
            // MOV_RI / MOVX_RM / PHI / everything else: no register operands
            // that build recurses through.
            return;
    }
}

// Under PHORM_COMPILE_TIMINGS, adds its lifetime to `<what><-<the pass scope running when it
// began>`: SCEV is constructed and built lazily, by whichever pass asks first after an
// invalidation, so its total says nothing about which pass keeps paying for it.
struct ScevTimeByConsumer {
    const char* what;
    const char* consumer;
    uint64_t start;
    explicit ScevTimeByConsumer(const char* w)
        : what(w), consumer(cfg_pass_timer::currentScope()),
          start(cfg_pass_timer::g_accum ? cfg_pass_timer::now_ns() : 0) {}
    ~ScevTimeByConsumer() {
        if (!cfg_pass_timer::g_accum || start == 0) return;
        (*cfg_pass_timer::g_accum)[std::string(what) + "<-" + consumer] += cfg_pass_timer::now_ns() - start;
    }
    ScevTimeByConsumer(const ScevTimeByConsumer&) = delete;
    ScevTimeByConsumer& operator=(const ScevTimeByConsumer&) = delete;
};

const Scev* ScalarEvolution::getSCEVIter(VReg root) {
    // Attribute the SCEV build to SCEV, not to whichever pass happened to ask for
    // it first. `ScalarEvolutionAnalysis::runAnalysis` only CONSTRUCTS the object;
    // every expression is built lazily from here, so without this scope the whole
    // cost lands on the first consumer and the per-pass table names a pass that is
    // not doing the work (on a loop-free function whose expression size blows up,
    // IndVarWiden or LoopStrengthReduce would be charged seconds they did not spend).
    //
    // DEPTH-GUARDED because the timer records INCLUSIVE time per name and
    // same-name self-nesting would double-count: `build()` below can re-enter
    // `getSCEV` for a value that is neither memoised nor currently visiting, and
    // that lands back here. Only the outermost build is timed.
    static thread_local int scevBuildDepth = 0;
    struct DepthGuard {
        int& d;
        explicit DepthGuard(int& dd) : d(dd) { ++d; }
        ~DepthGuard() { --d; }
    } depthGuard(scevBuildDepth);
    std::optional<ScevTimeByConsumer> buildFor;
    if (scevBuildDepth == 1) buildFor.emplace("Scev::Build");
    std::optional<cfg_pass_timer::Scope> buildTimer;
    if (scevBuildDepth == 1) buildTimer.emplace("Ssa::Scev::Build");

    struct Frame { VReg v; bool expanded; };
    std::vector<Frame> stack;
    stack.push_back({ root, false });

    while (!stack.empty()) {
        // Index, not a reference: push_back below can reallocate.
        const size_t top = stack.size() - 1;
        const VReg v = stack[top].v;

        if (memo_.find(v) != memo_.end()) { stack.pop_back(); continue; }

        if (!stack[top].expanded) {
            stack[top].expanded = true;
            visiting_.insert(v);
            VReg ops[2] = { NO_REG, NO_REG };
            int n = 0;
            buildOperands(v, ops, n);
            // Reverse, so they pop in the order the recursion visited them.
            for (int i = n; i-- > 0; ) {
                const VReg c = ops[i];
                if (c == NO_REG) continue;
                if (memo_.find(c) != memo_.end()) continue;   // already known
                if (visiting_.count(c)) continue;             // back edge: build sees Unknown
                stack.push_back({ c, false });
            }
            continue;
        }

        // Every operand is memoized now, so build does not recurse.
        const Scev* s = build(v);
        visiting_.erase(v);
        memo_[v] = s;
        stack.pop_back();
    }

    auto it = memo_.find(root);
    return it != memo_.end() ? it->second : getUnknown(root);
}

// Builds the counters of L whose exit test proves something of them, before the recurrence of any
// other counter of L is made. Two counters of one start and step are one node, and only the
// tested one has a proof: built first, its facts are there whichever value of the loop a pass
// asks for first. Such a test's bound does not change in L, so building it reads no value of L
// still being built.
void ScalarEvolution::buildProvenCounters(LoopInfo* L) {
    if (!countersBuilt_.insert(L).second) return;
    if (const AffineIV* civ = countedIVFor(L)) getSCEV(civ->ivPhiResult);
    for (const LoopIV& iv : loopIVs(L))
        if (iv.hasBound && iv.boundSignedInt) getSCEV(iv.phiResult);
}

const Scev* ScalarEvolution::getSCEV(VReg v) {
    if (v == NO_REG) return getUnknown(v);
    auto m = memo_.find(v);
    if (m != memo_.end()) return m->second;
    // Re-entry from a build() below us: the value is still being constructed, so
    // it is an opaque leaf.
    if (visiting_.count(v)) return getUnknown(v);
    return getSCEVIter(v);
}

const Scev* ScalarEvolution::build(VReg v) {
    // SCEV models SSA VALUES, and a PHYSICAL register is not one: it has many
    // defs, and things that define it are invisible here. `defOf` answers with
    // one def anyway, so following a physreg silently reads through whatever
    // clobbered it.
    //
    // An `#asm` block is where that bites. Its outputs are physregs written by
    // the block itself, which getDef does not report (getDef(ASM_BLOCK) is
    // rd == NO_REG; the outputs live in the payload's outputMask), and the
    // marshalling around it is
    //     COPY rax, v_in ; ASM_BLOCK ... ; COPY v_out, rax
    // so the COPY rule walks v_out -> rax -> BACK PAST the block -> v_in and
    // reports the block's result as its own input (`atomic_fetch_add_at`'s
    // `out(rax, old_), in(rax, old_)` would read its pre-add value as the
    // constant `delta`). The same read-through applies to a CALL's return register.
    if (!x64::isVirtualReg(v)) return getUnknown(v);
    CFGBlock* blk = nullptr; int idx = -1;
    const Instruction* def = defOf(v, blk, idx);
    // A value READ from a physreg is opaque too, and the leaf is the value's own vreg, never
    // the physreg: `Unknown(rax)` would name every read of RAX at once, so two `mov v, rax`
    // after two calls would be one value, and LSR's expander could rebuild an address as
    // `[rax + i]` inside a loop where RAX holds something else.
    if (def && ((def->rs1 != NO_REG && x64::isPhysicalIndex(def->rs1)) ||
                (def->rs2 != NO_REG && x64::isPhysicalIndex(def->rs2))))
        return getUnknown(v);
    if (!def) {
        // A vreg with no def is a PARAMETER or other entry-live value. It has no
        // instruction to read a width off, but it does have a recorded one:
        // Function::vregClass is the natural-width side table IRGen stamps at
        // creation and every rename inherits (it is LLVM's register class / gcc's
        // pseudo natural mode), and its contract is that the upper bytes hold an
        // extension of the low `bytes`. So an `int` parameter is a sext.4 of
        // something opaque, exactly like MOVX_RM's load, and getRange reads an
        // ext's range from the KIND and WIDTH alone -- giving [INT32_MIN,
        // INT32_MAX] where a bare Unknown gives nothing.
        //
        // Without this, EVERY loop bounded by an int parameter is unbounded to
        // SCEV: for `for 0..n : k` the IV proof's type-range-bound path asks for
        // the bound's range, gets `full` because the bound is the parameter `n`,
        // and declines -- so the counter's AddRec carries neither noWrap nor
        // nonNeg.
        static const bool refine = kScevRangeRefine.asBool();
        if (refine && cfg_.function) {
            const Function::VRegType t = cfg_.function->typeOf(v);
            if (t.known && t.bytes >= 1 && t.bytes <= 4) {
                return getExt(t.isSigned ? ScevKind::SExt : ScevKind::ZExt,
                              getUnknown(v), t.bytes);
            }
        }
        return getUnknown(v);
    }

    // Typed leaf: a sized-arithmetic result's integer type -- width
    // (1/2/4; 0 = 64-bit or unknown) + signedness — read straight off the def
    // (applySizedTrunc stamps instr.size + FLAG_SIGNED). getRange clamps the
    // node to its type range; getAdd/getMul use the width to gate flattening.
    int  aw = (def->size >= 1 && def->size <= 4) ? int(def->size) : 0;
    bool asg = def->hasFlag(FLAG_SIGNED);

    switch (def->op) {
        case Op::MOV_RI:
            return getConstant(def->imm);
        case Op::MOV_RR:
        case Op::COPY:
            return def->rs1 != NO_REG ? getSCEV(def->rs1) : getUnknown(v);
        case Op::MOVX_RR: {
            if (def->rs1 == NO_REG) return getUnknown(v);
            ScevKind ek = def->hasFlag(FLAG_SIGNED) ? ScevKind::SExt : ScevKind::ZExt;
            return getExt(ek, getSCEV(def->rs1), def->size);
        }
        case Op::MOVX_RM: {
            // The EXTENDING load (`movsxd rax, dword [...]` / movzx). The value
            // it loads is opaque -- there is no source vreg to recurse into --
            // but the extension itself is a real machine fact, and getRange
            // reads an SExt/ZExt's range from the KIND and SOURCE WIDTH alone,
            // never from the operand. So the opaque leaf costs nothing and the
            // node still says what the instruction guarantees: a 4-byte signed
            // load lands in [INT32_MIN, INT32_MAX].
            //
            // Left as a bare Unknown, an int parameter spilled to the stack and
            // reloaded -- which is EVERY by-value int arg on this ABI -- carries
            // no width at all, and a loop bounded by it gets a counter AddRec
            // with no bound. (Only 1/2/4 are extending
            // widths; an 8-byte load needs no extension and is MOV_RM.)
            static const bool refineLoad = kScevRangeRefine.asBool();
            if (!refineLoad || def->size < 1 || def->size > 4) return getUnknown(v);
            ScevKind ek = def->hasFlag(FLAG_SIGNED) ? ScevKind::SExt : ScevKind::ZExt;
            return getExt(ek, getUnknown(v), def->size);
        }
        case Op::ADD_RI:
            return getAdd2(getSCEV(def->rs1), getConstant(def->imm), aw, asg);
        case Op::SUB_RI:
            return getAdd2(getSCEV(def->rs1), getConstant(-def->imm), aw, asg);
        case Op::ADD_RR:
            return getAdd2(getSCEV(def->rs1), getSCEV(def->rs2), aw, asg);
        case Op::SUB_RR:
            return getAdd2(getSCEV(def->rs1),
                           getMul2(getConstant(-1), getSCEV(def->rs2), aw, asg), aw, asg);
        case Op::XOR_RI:
            return getXor(getSCEV(def->rs1), getConstant(def->imm));
        case Op::XOR_RR:
            return getXor(getSCEV(def->rs1), getSCEV(def->rs2));
        case Op::SAR_RI:
            // Arithmetic (sign-preserving) shift right. SHR_RI is the LOGICAL
            // shift and is deliberately not modelled: on a negative value it
            // produces a large positive, so it carries no sign fact.
            return getSar(getSCEV(def->rs1), getConstant(def->imm));
        case Op::AND_RI:
            // Carried for the RANGE only: `x & C` with C >= 0 is in
            // [0, C], which proves a masked value non-negative. No expander case
            // -- nothing needs to MATERIALIZE an And, only to reason about it.
            return getAnd(getSCEV(def->rs1), getConstant(def->imm));
        case Op::AND_RR:
            return getAnd(getSCEV(def->rs1), getSCEV(def->rs2));
        case Op::IMUL_RI:
            return getMul2(getSCEV(def->rs1), getConstant(def->imm), aw, asg);
        case Op::IMUL_RR:
            return getMul2(getSCEV(def->rs1), getSCEV(def->rs2), aw, asg);
        case Op::SHL_RI:
            return getMul2(getSCEV(def->rs1), getConstant(int64_t(1) << def->imm), aw, asg);
        case Op::LEA_R: {
            // lea rd, [rs1 + rs2*scale + disp]  ==  rs1 + scale*rs2 + disp. Address
            // arithmetic (not a memory access) that foldAddressModes / unrolling
            // leave computing an index (`lea esi,[r10+rdi]`), so getSCEV MUST model
            // it or LSR can't see those uses.
            //
            // UNLESS the LEA is in SLOT FORM. A slot is not a displacement at all:
            // it is a packed frame-slot ID (frame_slot.h -- a
            // 4-bit kind in the high nibble over a 28-bit index), and the base reg is
            // NO_REG until FrameFinalize substitutes RBP/RSP. Reading it as a number
            // yields `getConstant(0) + getConstant(slotID)` -- a CONSTANT whose value
            // IS the ID. Anything downstream that may legally fold a constant into an
            // address then bakes the ID in as an absolute displacement, and
            // FrameFinalize never repairs it, because the value no longer sits on a
            // flagged instruction: wrong code, a store through the slot ID as though
            // it were an address (`mov byte [rbx + r12 + 0x2000008D], al`).
            //
            // The value here IS an opaque runtime address, so model it as one. An
            // Unknown still composes -- `slotLea + i` stays a recognizable AddRec
            // over an opaque base -- it just can no longer masquerade as a constant.
            const MemOperand addr = memOperand(*def);
            const RegAddr* r = std::get_if<RegAddr>(&addr);
            if (!r) return getUnknown(v);
            return addressScev(*r, aw, asg);
        }
        case Op::ADD_RM: {
            // rd = rs1 + [addr]. Without setTranslationCheck the read is not a value
            // SCEV can name, so the whole result stays opaque.
            const Scev* m = memAddendScev(*def);
            if (!m || def->rs1 == NO_REG) return getUnknown(v);
            return getAdd2(getSCEV(def->rs1), m, aw, asg);
        }
        default:
            break;
    }

    // A header phi may be an affine IV -> {init,+,step}<loop>.
    if (def->op == OpRegistry::PHI && !translationCheck_) {
        const bool isHdr = blk->loop && blk->loop->header == blk;
        static const bool trPhi = kUnrollRecognize.asBool();
        if (trPhi && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?")) {
            const std::string bl = blockId(blk);
            const std::string hl = (blk->loop && blk->loop->header)
                                   ? blockId(blk->loop->header) : std::string("(none)");
            std::printf("[SCEV-PHI %s v%u] blk=%s loopHdr=%s isHeaderPhi=%d\n",
                cfg_.function ? cfg_.function->name.c_str() : "?", v.num(),
                bl.c_str(), hl.c_str(), (int)isHdr);
        }
        if (isHdr) {
            if (const Scev* rec = tryAddRecForPhi(blk, idx)) return rec;
            // A header phi that is a loop-INVARIANT CARRY -- `p = phi(init, ext(p))`,
            // an outer value re-extended each inner iteration -- evolves as its
            // carried value, not Unknown. Give it getSCEV(init) so an outer IV
            // threaded through an inner loop stays a recognizable AddRec (unblocks
            // LSR base-hoist of `buf + i*step` across the inner loop).
            VReg carrySrc = NO_REG;
            if (phiIsInvariantCarry(blk->loop, blk, idx, carrySrc)) {
                if (trPhi && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
                    std::printf("[SCEV-PHI %s v%u] invariant-carry -> getSCEV(v%u)\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?", v.num(), carrySrc.num());
                return getSCEV(carrySrc);
            }
            if (trPhi && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
                std::printf("[SCEV-PHI %s v%u] tryAddRecForPhi -> nullptr\n",
                    cfg_.function ? cfg_.function->name.c_str() : "?", v.num());
        } else {
            // A merge whose every input is one expression IS that expression (LLVM
            // simplifyPHINode). Jump threading's copy of a loop exit merges two
            // `mov v, 16` under different names; interned, they are one Scev.
            const Scev* same = nullptr;
            for (VReg a : def->callArgs) {
                if (a == v) continue;
                const Scev* s = getSCEV(a);
                if (same && s != same) { same = nullptr; break; }
                same = s;
            }
            if (same) return same;
        }
    }
    return getUnknown(v);
}

// Degree-2 recurrence: an ACCUMULATOR whose step is itself an induction
// variable, `acc = phi(init, acc + iv)`. `classifyAffinePhi` cannot express this
// -- its AffineStep carries an int64 step, and it is the shared recognizer that
// unroll and LSR rely on being a constant-step matcher, so the knowledge lives
// here instead. This mirrors where LLVM and GCC keep it: a multi-operand
// SCEVAddRecExpr / a chrec of degree 2.
//
// The Scev node already supports it -- `step` is a `const Scev*`, not a scalar --
// so the result is the ordinary AddRec {init,+,{iv_init,+,iv_step}}. What it
// unlocks is the exit value: summing a linear IV over the trip count is the
// triangular closed form, which is how clang turns a `sum += i` loop into
// arithmetic instead of iteration.
//
// Returns null unless the step resolves to an AddRec OF THIS LOOP. A step that
// is loop-invariant would already have been a plain affine IV; a step from an
// enclosing loop is invariant here and likewise not this shape.
const Scev* ScalarEvolution::tryPolyAddRecForPhi(CFGBlock* header, int idx,
                                                 CFGBlock* preheader,
                                                 CFGBlock* latch) {
    LoopInfo* L = header->loop;
    const Instruction& phi = header->irBlock->instructions[static_cast<size_t>(idx)];
    if (phi.op != OpRegistry::PHI || phi.rd == NO_REG) return nullptr;

    // Trace EVERY decline: otherwise "the accumulator is not a recurrence" is the
    // only thing a caller learns -- a verdict with no cause. Same rule the sibling
    // passes follow.
    static const bool trBail = kUnrollRecognize.asBool();
    auto bail = [&](const char* why) -> const Scev* {
        if (trBail && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-POLY %s v%u] DECLINE: %s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        phi.rd.num(), why);
        return nullptr;
    };
    // Each rewrite of the step on its way to a recurrence, with the facts it was decided on.
    auto note = [&](const std::string& what) {
        if (trBail && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-POLY %s v%u] %s\n", cfg_.function ? cfg_.function->name.c_str() : "?",
                        phi.rd.num(), what.c_str());
    };
    // A node with the type its arithmetic wraps into, which str() leaves out.
    auto typed = [&](const Scev* s) {
        return str(s) + " [type w" + std::to_string(s->typeWidth) + (s->typeSigned ? "s" : "u") +
               ", cannotWrap=" + (cannotWrap(s) ? "1" : "0") + "]";
    };

    // Split the phi's incoming values by edge.
    const VReg fromPre = cfgPhiArgFrom(phi, header, preheader);
    const VReg fromLatch = cfgPhiArgFrom(phi, header, latch);
    if (fromPre == NO_REG || fromLatch == NO_REG) return nullptr;

    // The back-edge value must be `phi + X` computed inside the loop.
    VReg steppedSrc = resolveCopy(L, fromLatch);
    CFGBlock* advBlk = nullptr; int advIdx = -1;
    const Instruction* stepDef = defOf(steppedSrc, advBlk, advIdx);
    if (!stepDef || !advBlk || !L->contains(advBlk))
        return bail("back-edge value has no in-loop def");
    const Instruction& stepIn = *stepDef;
    if (stepIn.op != Op::ADD_RR && !isRegLea(stepIn))
        return bail(renderInstr(stepIn).c_str());

    // Width from the accumulating op, as the affine path does.
    const int widthBytes = stepIn.operandBytes();

    // Which operand is the phi, and which is the step? The back-edge value is
    // not always ONE add: `acc = acc + a + b` lowers to a CHAIN
    // (`t = acc + a ; acc' = t + b`), so the phi is not an operand of the
    // outermost add at all. Walk the chain back to the phi and collect every
    // other addend; the step is their sum. Requiring a single add would leave
    // `acc += <const nest> + k` unrecognisable as a recurrence.
    std::vector<const Scev*> addends;
    VReg other = NO_REG;
    {
        VReg cur = steppedSrc;
        bool reachedPhi = false;
        for (int guard = 0; guard < 16 && !reachedPhi; ++guard) {
            CFGBlock* b = nullptr; int i = -1;
            const Instruction* d = defOf(cur, b, i);
            if (!d || !b || !L->contains(b)) break;
            if (d->op == Op::ADD_RI) {
                addends.push_back(getConstant(d->imm));
                cur = resolveCopy(L, d->rs1);
                continue;
            }
            // Is `v` itself an in-loop link of this chain (one the walk can descend)?
            auto isChainLink = [&](VReg v) {
                CFGBlock* vb = nullptr; int vi = -1;
                const Instruction* vd = defOf(v, vb, vi);
                return vd && vb && L->contains(vb) &&
                       (vd->op == Op::ADD_RR || vd->op == Op::ADD_RI || isRegLea(*vd));
            };
            // `lea rd, [base + index*scale + disp]` is `base + scale*index + disp`. Reassociation
            // emits exactly this for an add chain, so without it the accumulator of a
            // reassociated loop (`lea acc, [acc + k + 2016]`) is no recurrence.
            if (isRegLea(*d)) {
                const RegAddr ra = std::get<RegAddr>(memOperand(*d));
                const int sc = ra.scale ? ra.scale : 1;
                const VReg base = ra.base != NO_REG ? resolveCopy(L, ra.base) : NO_REG;
                const VReg index = ra.index != NO_REG ? resolveCopy(L, ra.index) : NO_REG;
                auto scaledIndex = [&]() {
                    const Scev* s = getSCEV(ra.index);
                    return sc == 1 ? s : getMul2(s, getConstant(sc), 0, true);
                };
                if (ra.disp != 0) addends.push_back(getConstant(ra.disp));
                if (base != NO_REG && base == phi.rd) {
                    if (index != NO_REG) { other = ra.index; addends.push_back(scaledIndex()); }
                    reachedPhi = true;
                    break;
                }
                if (index != NO_REG && index == phi.rd && sc == 1) {
                    if (base != NO_REG) { other = ra.base; addends.push_back(getSCEV(ra.base)); }
                    reachedPhi = true;
                    break;
                }
                if (base != NO_REG && isChainLink(base)) {
                    if (index != NO_REG) addends.push_back(scaledIndex());
                    cur = base;
                    continue;
                }
                if (index != NO_REG && sc == 1 && isChainLink(index)) {
                    if (base != NO_REG) addends.push_back(getSCEV(ra.base));
                    cur = index;
                    continue;
                }
                break;
            }
            if (d->op != Op::ADD_RR) break;
            const VReg l = resolveCopy(L, d->rs1), r = resolveCopy(L, d->rs2);
            if (l == phi.rd)      { other = d->rs2; addends.push_back(getSCEV(d->rs2)); reachedPhi = true; break; }
            if (r == phi.rd)      { other = d->rs1; addends.push_back(getSCEV(d->rs1)); reachedPhi = true; break; }
            // Neither side is the phi yet: descend the side that is itself an
            // in-loop link and treat the other as an addend.
            if (isChainLink(l)) { addends.push_back(getSCEV(d->rs2)); cur = l; }
            else                { addends.push_back(getSCEV(d->rs1)); cur = r; }
        }
        if (!reachedPhi || addends.empty())
            return bail(reachedPhi ? "no addends collected"
                                   : "add chain never reaches the phi");
        if (other == NO_REG) other = phi.rd;      // trace label only
    }

    // The step must itself evolve in THIS loop, or this is not a degree-2 form.
    const Scev* stepScev = (addends.size() == 1)
        ? addends[0]
        : getAdd(addends, /*typeWidth*/0, /*typeSigned*/true);
    for (const Scev* a : addends) note("step addend: " + typed(a));
    note("step as read (" + std::to_string(addends.size()) + " addend(s), accumulating width " +
         std::to_string(widthBytes) + "): " + typed(stepScev));
    // A summed step lands as Add{AddRec, Constant}: getAdd keeps the constant a
    // separate operand rather than folding it into the recurrence's start. Do
    // that fold HERE rather than in getAdd -- as a global canonicalization it
    // costs badly (nested_rt +136%, call_overhead +60%), whereas locally it only
    // decides whether THIS step is affine, which is exactly the question being
    // asked.
    if (!isAddRec(stepScev) && stepScev && stepScev->kind == ScevKind::Add) {
        const Scev* ar = nullptr; int64_t k = 0; bool ok = true;
        // Addends that are LOOP-INVARIANT in L and so belong in the recurrence's
        // START rather than disqualifying it. An AddRec of an ENCLOSING loop is
        // exactly that: an outer IV does not change while the inner loop runs.
        //
        // An inner accumulator `s += i*8 + j + t` has only `j` of THIS loop;
        // `i*8` and `t` are enclosing, hence invariant here, and the step is the
        // plain affine `invariant + {0,+,1}`. Refusing them would leave the
        // degree-2 form unrecognisable and lose the triangular closed form.
        //
        // Only ENCLOSING is admitted, never a sibling or inner loop, and never a
        // bare Unknown: an opaque value defined inside L varies in L, and there
        // is nothing here that proves otherwise.
        std::vector<const Scev*> inv;
        for (const Scev* o : stepScev->operands) {
            if (o->kind == ScevKind::Constant) { k += o->constVal; }
            else if (isAddRec(o) && o->loop == L && !ar) { ar = o; }
            else if (isAddRec(o) && o->loop && o->loop != L && L->header &&
                     o->loop->contains(L->header)) { inv.push_back(o); }
            else { ok = false; break; }
        }
        if (ok && ar) {
            // Build at the ACCUMULATING width when the recurrence was proven to
            // fit its narrow type (nonNeg): the sext that brought it here was an
            // identity, so the narrow and widened sequences agree term by term.
            // A NON-NEGATIVE constant keeps that proof -- the sum is bounded by
            // INT32_MAX + k, which cannot overflow the wider type -- so nonNeg
            // carries; a negative one could cross zero, so it does not.
            //
            // All of that is about a sum formed at the accumulating width. A TYPED sum
            // (`int s = k + c`, read here through a sign extension its clamped range
            // dropped) is its operands' sum wrapped into its type, and equals the wider
            // sum only where it provably fits (cannotWrap): `k + 2147483000` is negative
            // from k = 648. One that can wrap is a wrapping recurrence at its own width,
            // which the accumulator's closed form then declines as an extension in between.
            const bool exact = cannotWrap(stepScev);
            const bool widen = exact && ar->nonNeg && widthBytes > ar->width;
            const int  w     = widen ? widthBytes : exact ? ar->width : stepScev->typeWidth;
            // An invariant addend of unknown sign kills the non-negativity
            // proof, so it is dropped whenever one is folded in.
            const bool nn    = exact && ar->nonNeg && k >= 0 && inv.empty();
            // Within an int only where the sum is formed at an int's width (and fits it,
            // `exact`) or adds nothing: at the wider width it reaches INT32_MAX + k.
            const ScevSign sum = !nn ? ScevSign::Unknown
                               : (w <= 4 || k == 0) ? ScevSign::NonNegativeInt : ScevSign::NonNegative;
            if (!inv.empty()) {
                // start := ar.start + k + sum(invariants). The recurrence keeps
                // ar's STEP -- an invariant contributes nothing per iteration.
                std::vector<const Scev*> parts;
                parts.push_back(ar->operands[0]);
                if (k != 0) parts.push_back(getConstant(k));
                for (const Scev* iv2 : inv) parts.push_back(iv2);
                stepScev = getAddRec(getAdd(parts, 0, true), ar->step, L, w,
                                     /*noWrap*/false, sum);
            } else
            stepScev = (k != 0)
                ? getAddRec(getAdd({ ar->operands[0], getConstant(k) }, 0, true),
                            ar->step, L, w, /*noWrap*/false, sum)
                : (widen ? getAddRec(ar->operands[0], ar->step, L, w, ar->noWrap, ar->sign)
                         : ar);
            note("step fold: " + str(ar) + " + constant " + std::to_string(k) + " + " +
                 std::to_string(inv.size()) + " invariant(s), sum exact=" + (exact ? "1" : "0") +
                 " widen=" + (widen ? "1" : "0") + " (recurrence nonNeg=" + (ar->nonNeg ? "1" : "0") +
                 " w" + std::to_string(ar->width) + ") -> " + str(stepScev));
        } else {
            note(std::string("step fold declined: ") + (ok ? "no recurrence of this loop among the operands"
                                                           : "an operand that is no constant, recurrence or enclosing recurrence"));
        }
    }
    if (!isAddRec(stepScev) || stepScev->loop != L)
        return bail(("step is not an AddRec of this loop: " + str(stepScev) +
                     " (this loop is " + blockId(L->header) +
                     ", accumulating width " + std::to_string(widthBytes) + ")").c_str());

    // Re-tag the step at the ACCUMULATING op's width when it arrived narrower.
    // The adds here are performed at the accumulator's width -- `acc + i64(s) +
    // i64(k)` is 64-bit arithmetic -- but a sext whose operand getRange PROVED
    // fits its narrow type elides to the narrow AddRec, so the step carries
    // width 4 while the arithmetic is width 8. getAccumulatorExitValue then
    // rejects the pair as "different widths (extension in between)", which is
    // the right call for a genuinely narrow computation that is extended, and
    // the wrong one here: nothing is truncated between the two.
    //
    // GATED on nonNeg, which is exactly the proof that made the extension an
    // identity in the first place: the narrow sequence and its widening agree
    // at every iteration, so summing at the wider width is the same sum. Without
    // that proof the widths genuinely differ in meaning and the guard must stand.
    if (stepScev->width != widthBytes && stepScev->nonNeg && widthBytes > stepScev->width) {
        const Scev* narrow = stepScev;
        stepScev = getAddRec(stepScev->operands[0], stepScev->step, L, widthBytes,
                             stepScev->noWrap, stepScev->sign);
        note("step re-tagged at the accumulating width: " + str(narrow) + " -> " + str(stepScev));
    }

    const Scev* start = getSCEV(fromPre);
    if (!start) return nullptr;

    // noWrap/nonNeg are NOT claimed: proving a triangular sum stays in range
    // needs a bound on trip^2, which nothing here establishes. Consumers that
    // require those proofs (IV widening) therefore leave this alone, which is
    // the conservative and correct outcome.
    const Scev* rec = getAddRec(start, stepScev, L, widthBytes,
                                /*noWrap=*/false, ScevSign::Unknown);
    static const bool trPoly = kUnrollRecognize.asBool();
    if (trPoly && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
        std::printf("[SCEV-PHI %s v%u] degree-2 AddRec: step v%u is an AddRec of this loop\n",
                    cfg_.function ? cfg_.function->name.c_str() : "?",
                    phi.rd.num(), other.num());
    return rec;
}

// The low bits every value of `s` has clear: `s` is a multiple of 2^result (LLVM's
// GetMinTrailingZeros). 63 stands for "zero". Memoized (a SCEV is a DAG, and a tree walk
// over one is exponential) and depth-capped; past the cap the answer is 0, which claims
// nothing.
static int scevMinTrailingZeros(const Scev* s, FlatMap<const Scev*, int>& memo, int depth) {
    if (!s || depth > 32) return 0;
    if (auto it = memo.find(s); it != memo.end()) return it->second;
    int tz = 0;
    switch (s->kind) {
        case ScevKind::Constant: {
            const uint64_t c = static_cast<uint64_t>(s->constVal);
            tz = c == 0 ? 63 : std::countr_zero(c);
            break;
        }
        case ScevKind::Add:
            tz = 63;
            for (const Scev* o : s->operands) tz = std::min(tz, scevMinTrailingZeros(o, memo, depth + 1));
            break;
        case ScevKind::Mul:
            for (const Scev* o : s->operands) tz += scevMinTrailingZeros(o, memo, depth + 1);
            tz = std::min(tz, 63);
            break;
        case ScevKind::AddRec:
            tz = std::min(scevMinTrailingZeros(s->operands[0], memo, depth + 1),
                          scevMinTrailingZeros(s->step, memo, depth + 1));
            break;
        case ScevKind::SExt: case ScevKind::ZExt: case ScevKind::Trunc:
            // An extension or truncation keeps the low bits it carries.
            tz = scevMinTrailingZeros(s->operands[0], memo, depth + 1);
            break;
        case ScevKind::And:
            tz = std::max(scevMinTrailingZeros(s->operands[0], memo, depth + 1),
                          scevMinTrailingZeros(s->operands[1], memo, depth + 1));
            break;
        case ScevKind::Unknown: case ScevKind::UDiv: case ScevKind::Xor: case ScevKind::Sar:
        case ScevKind::Load:
            tz = 0;
            break;
    }
    memo.emplace(s, tz);
    return tz;
}

// The same for `e - start`, which is what congruence with an IV's start needs: `start`
// cancels where `e` adds it, through any extension (each keeps the low bits) -- the
// vectorizer's `vend = init + (trip & -VF)`, then unrolled to `sext(vend) - (U-1)*VF`.
static int scevDiffTrailingZeros(const Scev* e, const Scev* start,
                                 FlatMap<const Scev*, int>& memo, int depth) {
    if (!e || depth > 32) return 0;
    if (e == start) return 63;
    switch (e->kind) {
        case ScevKind::SExt: case ScevKind::ZExt: case ScevKind::Trunc:
            return scevDiffTrailingZeros(e->operands[0], start, memo, depth + 1);
        case ScevKind::Add: {
            // One operand carries `start` (its difference), the rest are plain.
            int best = 0;
            for (size_t k = 0; k < e->operands.size(); ++k) {
                int tz = scevDiffTrailingZeros(e->operands[k], start, memo, depth + 1);
                for (size_t i = 0; i < e->operands.size(); ++i)
                    if (i != k) tz = std::min(tz, scevMinTrailingZeros(e->operands[i], memo, depth + 1));
                best = std::max(best, tz);
            }
            return best;
        }
        default:
            return std::min(scevMinTrailingZeros(e, memo, depth + 1),
                            scevMinTrailingZeros(start, memo, depth + 1));
    }
}

const Scev* ScalarEvolution::tryAddRecForPhi(CFGBlock* header, int idx) {
    LoopInfo* L = header->loop;
    if (!L || L->backEdgeSources.size() != 1) return nullptr;   // need rotated form
    CFGBlock* latch = L->backEdgeSources[0];
    if (!latch) return nullptr;
    if (header->predecessors.size() != 2) return nullptr;
    CFGBlock* preheader = nullptr;
    for (CFGBlock* pred : header->predecessors) {
        if (pred == latch) continue;
        if (preheader) return nullptr;   // no single preheader
        preheader = pred;
    }
    if (!preheader || preheader == latch) return nullptr;

    AffineStep as;
    const char* fnName = cfg_.function ? cfg_.function->name.c_str() : "?";
    if (!classifyAffinePhi(L, header, preheader, latch, idx, /*threadExt=*/true, fnName, as))
        return tryPolyAddRecForPhi(header, idx, preheader, latch);
    buildProvenCounters(L);
    // No-wrap: read the loop's exit bound (via the shared affine-IV
    // collector) and prove — conservatively — that the narrow IV cannot wrap its
    // type within the loop. Defined-wrap: the proof is a RANGE proof, never
    // signedness. Width comes from the bound compare (an int-typed compare marks
    // a 4-byte IV); a symbolic/absent bound leaves noWrap=false.
    VReg phiResult = header->irBlock->instructions[idx].rd;
    // The IV's own width = the step instruction's operand width (int32 => 4).
    int widthBytes = (as.advance && as.advance->irBlock)
        ? as.advance->irBlock->instructions[as.advanceIdx].size : 8;
    // Exit bound from the latch-centric counted-IV recognizer (CONTINUE-polarity
    // cmpKind, already const-resolved incl. a MOV_RI-defined CMP_RR bound), used
    // only when it is THIS phi's IV; else the bound is unknown and noWrap stays
    // false. analyzeAffineIV also enforces step-sign/cmp-direction consistency.
    bool boundKnown = false; int64_t boundConst = 0; int cmpKind = 0;
    const AffineIV* civ = countedIVFor(L);
    if (civ && civ->ivPhiResult == phiResult && civ->boundResolvesToConst) {
        boundKnown = true; boundConst = civ->boundResolvedConst; cmpKind = civ->cmpKind;
    }
    bool noWrap = proveNoWrap(widthBytes, as.step, boundKnown, boundConst, cmpKind);

    // Fetched here, not at the use, so the trace below can report WHICH input
    // was missing. `path=none` on its own cannot separate "no bound was found
    // at all" from "a bound was found but in the wrong shape" -- and those two
    // have entirely different fixes (teach a recognizer a loop shape, vs widen
    // which bound shapes the proof accepts).
    const LoopIV* livTrace = loopIVFor(L, phiResult);

    static const bool trAffine = kUnrollRecognize.asBool();
    const Scev* start = getSCEV(as.init);
    ScevRange ir = getRange(start);
    bool initNonNeg = !ir.full && ir.lo >= 0;

    // Non-negativity: the IV provably stays in [0, INT_MAX] -- a stronger fact
    // than no-wrap that the widening consumer needs so BOTH sext and zext of the
    // value are identity.
    bool nonNeg = false;
    // ... and whether that is within an int ([0, INT32_MAX], ScevSign::NonNegativeInt) or
    // only within the IV's own width: a 4-byte IV's is the same thing, and a 64-bit one
    // needs a bound that is itself an int's. The proofs below that take the IV's own type
    // maximum give a 64-bit counter nothing of the kind, and getRange answering
    // [0, INT32_MAX] for it made `int(i)` past 2^31 the counter itself.
    bool intBounded = widthBytes <= 4;
    const char* nnPath = "none";
    if (noWrap && boundKnown) {
        if      (as.step > 0 && initNonNeg)        { nonNeg = true; nnPath = "const-bound-ascending"; }
        else if (as.step < 0 && boundConst >= 0)   { nonNeg = true; nnPath = "const-bound-descending"; }
    }
    // Symbolic-int-bound path: an int-TYPED (<= INT_MAX) exit bound -- even
    // SYMBOLIC — with a UNIT ascending step bounds the IV above by `bound`, so it
    // cannot wrap regardless of the bound's runtime value; add a non-negative init
    // and it stays in [0, INT_MAX]. The two conclusions are proven SEPARATELY (the
    // init's sign gates only the second). This is strfind's `while (j < nlen)`
    // (nlen symbolic), which the constant-bound margin proof cannot reach. Uses the
    // phi-centric collector (analyzeAffineIV misses the data-dependent-exit search
    // loop). Ascending unit step only — a descending symbolic bound could be
    // negative (value would go below 0), so it is intentionally NOT proven here.
    if (!nonNeg && as.step == 1) {
        // UNIT ascending step + an int-typed STRICT-`<` exit bound (symbolic ok)
        // caps the IV at `bound` (≤ INT_MAX, int-typed) at ANY IV width, so the
        // recurrence cannot wrap; with a non-negative init it is additionally
        // confined to [0, bound) ⊆ [0, INT_MAX].
        // `<=` is EXCLUDED (its max is bound+1, which could overflow).
        // From either recognizer: the phi-centric collector reports the exit test
        // (exit `>=`, cmpKind 3 = continue `<`; strfind's inner `j < nlen`); the
        // latch-centric one reports the continue test (cmpKind 0 = `<`).
        const LoopIV* liv = loopIVFor(L, phiResult);
        bool strictIntBound =
            (liv && liv->hasBound && liv->boundSignedInt &&
                 static_cast<OrderedCmp>(liv->boundCmpKind) == OrderedCmp::Ge) ||  // exit i>=bound == continue i<bound
            (civ && civ->ivPhiResult == phiResult && civ->boundSignedInt &&
                 static_cast<OrderedCmp>(civ->cmpKind) == OrderedCmp::Lt);          // continue i<bound
        if (strictIntBound) {
            // NO-WRAP does not depend on the init's sign, so it is proven on its
            // own: the max post-increment value is `bound` (int-typed, <=
            // INT_MAX) whatever the start, and an init BELOW zero only begins
            // the ascent FURTHER from the positive overflow edge. This is the
            // `for lo..hi` shape of a recursive partition, where `lo` is an
            // unconstrained parameter -- provably wrap-free, and provably NOT
            // non-negative. Bundling the two behind one init test would withhold
            // the provable fact because the unprovable one shares its gate.
            noWrap = true;
            // NON-NEGATIVITY is the strictly stronger claim and does need a
            // non-negative start.
            if (initNonNeg) { nonNeg = true; intBounded = true; nnPath = "symbolic-int-bound"; }
            else if (nnPath[0] == 'n') nnPath = "symbolic-int-bound(noWrap only, init not >=0)";
        }
    }
    // Type-aware range path: an ascending unit-step IV whose exit bound (continue
    // `<`) has a SCEV RANGE that fits the IV's type cannot wrap -- even for a
    // 64-bit compare whose bound derives from int32 arithmetic (`for 0..last+1`,
    // last an int: the bound reg's SCEV is a sext.4, range [INT32_MIN,
    // INT32_MAX]). Needs analyzeAffineIV to have matched THIS IV (continue
    // polarity). A negative bound just means the loop runs 0 times, so only the
    // range's HI matters. As above, NO-WRAP is independent of the init's sign:
    // rotation guarantees the entry test runs before any increment, so the IV is
    // incremented only from a value BELOW the bound and its post-increment
    // maximum is the bound itself. Adding a non-negative init upgrades that to
    // the [0, typeMax] confinement.
    // A NON-UNIT ascending step is proven here too, which the symbolic path above
    // cannot do. The last value satisfying `iv < bound` is at most bound-1, so
    // the post-increment maximum is `bound - 1 + step`. At step 1 that is exactly
    // `bound`, which is why the symbolic path -- where all that is known is
    // bound <= INT_MAX -- works only there: it has no headroom. Here the bound's
    // actual RANGE is known, so the same argument carries any ascending stride
    // provided the range leaves room for it.
    // An INCLUSIVE `<=` is the same argument with one more unit of headroom: the
    // last value continuing is `bound` itself, so the maximum is `bound + step`.
    // The ranges are SIGNED, so an unsigned compare is taken only when the bound
    // cannot be negative -- read unsigned, a negative bound is a huge one and the
    // IV runs on past the signed maximum.
    // When the bound's own range leaves no room (`i <= deg` with deg any int, the
    // one failing value being INT_MAX), a guard dominating the loop can still
    // supply it: LLVM's canProveNUW asks the same question of applyLoopGuards(RHS).
    const OrderedCmp civCmp = civ ? static_cast<OrderedCmp>(civ->cmpKind) : OrderedCmp::Gt;
    if (!nonNeg && as.step > 0 &&
        civ && civ->ivPhiResult == phiResult &&
        (civCmp == OrderedCmp::Lt || civCmp == OrderedCmp::Le)) {
        const Scev* boundS = (civ->boundReg != NO_REG) ? getSCEV(civ->boundReg)
                                                       : getConstant(civ->boundResolvedConst);
        ScevRange br = getRange(boundS);
        int64_t typeHiMax = (widthBytes >= 8) ? INT64_MAX
                                              : ((int64_t(1) << (8 * widthBytes - 1)) - 1);
        // Headroom, computed so the CHECK itself cannot overflow: subtract the
        // stride from the type ceiling rather than adding it to the bound.
        const bool inclusive = civCmp == OrderedCmp::Le;
        // Congruence: when `bound - start` is a multiple of g (a power of two dividing
        // the step), every IV value is congruent to the bound mod g, so the last one
        // below a strict bound is at most bound - g, not bound - 1, and the
        // post-increment maximum is bound + step - g. The vectorizer's loops land on
        // their bound exactly (g == step); unrolled, `sext(vend) - (U-1)*VF` keeps g.
        FlatMap<const Scev*, int> tzMemo;
        const int stepTz = std::countr_zero(static_cast<uint64_t>(as.step));
        const int congTz = std::min(stepTz, scevDiffTrailingZeros(boundS, start, tzMemo, 0));
        const int64_t g = int64_t(1) << congTz;
        const int64_t headroom = inclusive ? as.step : as.step - g;
        const int64_t maxAllowedBound =
            (headroom <= typeHiMax) ? (typeHiMax - headroom) : INT64_MIN;
        const bool signedReading = civ->cmpSigned || (!br.full && br.lo >= 0);
        const bool readExact = boundFitsCompare(*civ, br, L);
        const char* path = nullptr;
        if (readExact && signedReading && !br.full && br.hi <= maxAllowedBound)
            path = "type-range-bound";
        else if (readExact && civ->cmpSigned && maxAllowedBound != INT64_MIN &&
                 boundAtMostByGuard(boundS, maxAllowedBound, L))
            path = "guarded-bound";
        // No headroom at all: the IV lands on the bound, which the signed compare reads
        // at the IV's own width -- so it is at most the type's maximum whatever its range.
        else if (!inclusive && headroom == 0 && civ->cmpSigned && civ->cmpWidth == widthBytes)
            path = "exact-landing-bound";
        if (trAffine && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-IV-RANGE %s v%u] step=%lld g=%lld bound=%s range=%s[%lld,%lld] "
                        "maxAllowed=%lld readExact=%d signedReading=%d -> %s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        phiResult.num(), (long long)as.step, (long long)g, str(boundS).c_str(),
                        br.full ? "full" : "", (long long)br.lo, (long long)br.hi,
                        (long long)maxAllowedBound, (int)readExact, (int)signedReading,
                        path ? path : "no proof");
        if (path) {
            noWrap = true;
            if (initNonNeg) {
                nonNeg = true;
                nnPath = path;
                // The largest value it takes is `bound + headroom`: an int's only where
                // the bound's own range says so.
                if (!br.full && br.hi <= INT32_MAX - headroom) intBounded = true;
            }
            else if (nnPath[0] == 'n') nnPath = path[0] == 't'
                ? "type-range-bound(noWrap only, init not >=0)"
                : "guarded-bound(noWrap only, init not >=0)";
        }
    }
    // The same argument descending (`iv > bound` / `iv >= bound`, a negative step): the
    // last value continuing is at least `bound + g` (strict) or `bound`, so the
    // post-decrement minimum is that plus the step, which must not fall below the type's
    // minimum. A descending vector loop lands on its bound exactly (`vend = init - vtrip`,
    // g == |step|), and an IV that only reaches values at or above a representable bound
    // cannot wrap (without this, a countdown loop's windows re-extend the IV every vector).
    if (!noWrap && as.step < 0 && civ && civ->ivPhiResult == phiResult &&
        (civCmp == OrderedCmp::Gt || civCmp == OrderedCmp::Ge)) {
        const Scev* boundS = (civ->boundReg != NO_REG) ? getSCEV(civ->boundReg)
                                                       : getConstant(civ->boundResolvedConst);
        ScevRange br = getRange(boundS);
        const int64_t typeLoMin = (widthBytes >= 8) ? INT64_MIN : -(int64_t(1) << (8 * widthBytes - 1));
        const bool inclusive = civCmp == OrderedCmp::Ge;
        const int64_t mag = -as.step;
        FlatMap<const Scev*, int> tzMemo;
        const int congTz = std::min(std::countr_zero(static_cast<uint64_t>(mag)),
                                    scevDiffTrailingZeros(start, boundS, tzMemo, 0));
        const int64_t g = int64_t(1) << congTz;
        const int64_t headroom = inclusive ? mag : mag - g;
        const int64_t minAllowedBound = typeLoMin + headroom;   // headroom >= 0: no overflow
        const bool readExact = boundFitsCompare(*civ, br, L);
        const char* path = nullptr;
        if (readExact && civ->cmpSigned && !br.full && br.lo >= minAllowedBound)
            path = "type-range-bound-descending";
        else if (!inclusive && headroom == 0 && civ->cmpSigned && civ->cmpWidth == widthBytes)
            path = "exact-landing-bound-descending";
        if (path) {
            noWrap = true;
            // Every value, the exit one too, is at least `bound - headroom`.
            if (!nonNeg && !br.full && br.lo >= headroom) {
                nonNeg = true;
                nnPath = path;
                // Descending, its largest value is its start.
                if (!ir.full && ir.hi <= INT32_MAX) intBounded = true;
            }
        }
    }
    const ScevSign sign = !nonNeg ? ScevSign::Unknown
                        : intBounded ? ScevSign::NonNegativeInt : ScevSign::NonNegative;

    // start = the preheader (loop-invariant) input; step = the constant stride.
    // Report the DERIVED FACTS, not just the shape: noWrap/nonNeg are what every
    // widening consumer keys on (getRange -> the sext/zext elision in getExt),
    // and when one is missing the reason is the whole diagnosis. Without this the
    // only visible symptom is a downstream pass declining for a reason that says
    // nothing about which proof failed here.
    if (trAffine && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
        std::printf("[SCEV-IV %s v%u] {start,+,%lld} w=%d noWrap=%d nonNeg=%d within-int=%d"
                    " (init>=0:%d boundKnown:%d) liv(has=%d signed=%d cmp=%d)"
                    " civ(match=%d signed=%d cmp=%d) path=%s\n",
                    cfg_.function ? cfg_.function->name.c_str() : "?",
                    phiResult.num(), (long long)as.step, widthBytes,
                    (int)noWrap, (int)nonNeg, (int)(nonNeg && intBounded), (int)initNonNeg, (int)boundKnown,
                    (int)(livTrace && livTrace->hasBound),
                    (int)(livTrace && livTrace->boundSignedInt),
                    livTrace ? livTrace->boundCmpKind : -1,
                    (int)(civ && civ->ivPhiResult == phiResult),
                    (int)(civ && civ->boundSignedInt),
                    civ ? civ->cmpKind : -1,
                    nnPath);
    return getAddRec(start, getConstant(as.step), L, widthBytes, noWrap, sign);
}

const AffineIV* ScalarEvolution::countedIVFor(LoopInfo* L) {
    auto it = countedIVCache_.find(L);
    if (it == countedIVCache_.end()) {
        CountedIV c;
        if (!constDefs_) constDefs_ = std::make_unique<ConstDefIndex>(cfg_);
        c.ok = analyzeAffineIV(cfg_, L, c.iv, *constDefs_);
        it = countedIVCache_.emplace(L, std::move(c)).first;
    }
    return it->second.ok ? &it->second.iv : nullptr;
}

const std::vector<LoopIV>& ScalarEvolution::loopIVs(LoopInfo* L) {
    auto it = collectCache_.find(L);
    if (it == collectCache_.end()) {
        std::vector<LoopIV> ivs;
        collectAffineIVs(cfg_, L, ivs);
        it = collectCache_.emplace(L, std::move(ivs)).first;
    }
    return it->second;
}

const LoopIV* ScalarEvolution::loopIVFor(LoopInfo* L, VReg phiResult) {
    for (const LoopIV& iv : loopIVs(L))
        if (iv.phiResult == phiResult) return &iv;
    return nullptr;
}

// AffineIV::cmpKind encoding for a loop CONTINUE test (see affine_iv.h): the
// loop iterates while `iv <cmp> bound`.
enum class ContinueCmp : int { Lt = 0, Le = 1, Gt = 2, Ge = 3 };

bool ScalarEvolution::proveNoWrap(int widthBytes, int64_t step,
                                  bool boundKnown, int64_t bound, int cmpKind) {
    constexpr int kInt32Bytes = 4;
    // Only int32 IVs need (and get) a wrap proof; a 64-bit IV is already native
    // (widening is moot) so we do not assert a fact no consumer needs.
    if (widthBytes != kInt32Bytes) return false;
    if (step == 0 || !boundKnown) return false;   // symbolic bound => unproven

    const int64_t IMAX = INT32_MAX, IMIN = INT32_MIN;
    int64_t absStep = step < 0 ? -step : step;
    auto cmp = static_cast<OrderedCmp>(cmpKind);
    // The continue direction must match the step sign, else the loop does not
    // converge on the bound (wraps / never terminates) — do not prove no-wrap.
    bool ascending  = (cmp == OrderedCmp::Lt || cmp == OrderedCmp::Le);  // i </<= bound
    bool descending = (cmp == OrderedCmp::Gt || cmp == OrderedCmp::Ge);  // i >/>= bound
    // A 2*|step| margin absorbs the </<= and pre/post-increment off-by-ones
    // (which shift the extreme reached value by up to one step) -- deliberately
    // conservative rather than exact at the edges.
    if (step > 0 && ascending)  return bound <= IMAX - 2 * absStep;   // max reached < bound + margin
    if (step < 0 && descending) return bound >= IMIN + 2 * absStep;
    return false;
}

// ============================================================================
// Ranges, predicates, max-backedge-count
// ============================================================================

// Saturating signed helpers: return true on overflow (result unspecified).
static bool sAdd(int64_t a, int64_t b, int64_t& out) {
    if (b > 0 && a > INT64_MAX - b) return true;
    if (b < 0 && a < INT64_MIN - b) return true;
    out = a + b; return false;
}
static bool sMul(int64_t a, int64_t b, int64_t& out) {
    if (a == 0 || b == 0) { out = 0; return false; }
    if (a == -1 && b == INT64_MIN) return true;
    if (b == -1 && a == INT64_MIN) return true;
    int64_t r = a * b;
    if (r / a != b) return true;
    out = r; return false;
}

// The guard half of LLVM's applyLoopGuards, for the one question the IV proofs ask:
// is `bound` at most `limit` wherever L's header runs? `bound` must be `x + k` or
// `sext(x) + k` with x opaque and the sum exact (an Add carrying a narrow type wraps,
// so it is not x + k); a sign extension keeps x's value at its width. The fact comes
// from a compare on x whose edge dominates the header (provenSignedHeadroom) -- the
// partial unroller's guard for an inclusive test is the case that needs it.
bool ScalarEvolution::boundAtMostByGuard(const Scev* bound, int64_t limit, LoopInfo* L) {
    if (!cfg_.function || !L || !L->header) return false;
    int64_t k = 0;
    const Scev* x = bound;
    if (x->kind == ScevKind::Add) {
        if (x->typeWidth != 0 || x->operands.size() != 2) return false;
        const int ci = isConstant(x->operands[0]) ? 0 : isConstant(x->operands[1]) ? 1 : -1;
        if (ci < 0) return false;
        k = x->operands[ci]->constVal;
        x = x->operands[1 - ci];
    }
    uint8_t size = 8;
    if (x->kind == ScevKind::SExt) {
        size = static_cast<uint8_t>(x->width);
        x = x->operands[0];
    }
    if (x->kind != ScevKind::Unknown || !x64::isVirtualReg(x->unknownReg)) return false;
    // x <= limit - k, which must be strictly below x's own maximum to need a guard.
    int64_t xLimit = 0;
    if (k == INT64_MIN || sAdd(limit, -k, xLimit)) return false;
    const int64_t typeHi = size >= 8 ? INT64_MAX : (int64_t(1) << (8 * size - 1)) - 1;
    if (xLimit >= typeHi) return true;
    buildGuardMaps();
    return provenSignedHeadroom(*cfg_.function, L->header, x->unknownReg, size, typeHi - xLimit,
                                guardDefIns_, guardDefBlk_, *guardIndex_);
}

// buildDefInstrMap's map, over copies (see guardDefCopies_): the answers then come from the IR
// as it stood at the first guard query, like the rest of the memo, and nothing can dangle.
void ScalarEvolution::buildGuardMaps() {
    if (guardMapsBuilt_) return;
    size_t defs = 0;
    for (auto& blk : cfg_.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions)
            if (InstrAccess::getDef(in) != NO_REG) ++defs;
    }
    guardDefCopies_.reserve(defs);   // filled below without reallocating
    for (auto& blk : cfg_.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const Instruction& in : blk->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            guardDefCopies_.push_back(in);
            guardDefIns_.set(d, &guardDefCopies_.back());
        }
    }
    guardDefBlk_ = buildDefBlockMap(cfg_);
    guardIndex_ = std::make_unique<SignedGuardIndex>(
        buildSignedGuardIndex(*cfg_.function, cfg_, guardDefIns_, narrowParams_));
    guardMapsBuilt_ = true;
}

ScalarEvolution::ScalarEvolution(CFG& cfg, std::vector<NarrowParam> narrowParams)
    : cfg_(cfg), narrowParams_(std::move(narrowParams)) {
    ScevTimeByConsumer construct("Scev::Construct");
    buildDefSites();
}
ScalarEvolution::~ScalarEvolution() = default;

void ScalarEvolution::forgetAll() {
    if (!visiting_.empty())
        throw std::logic_error("ScalarEvolution::forgetAll: called while a value is being built");
    ScevTimeByConsumer forget("Scev::ForgetAll");
    memo_.clear();
    defSite_.clear();
    buildDefSites();
    countersBuilt_.clear();
    countedIVCache_.clear();
    constDefs_.reset();
    collectCache_.clear();
    guardDefCopies_.clear();
    guardDefIns_.clear();
    guardDefBlk_.clear();
    guardIndex_.reset();
    guardMapsBuilt_ = false;
    mergeRanges_.clear();
    mergeScratch_.clear();
}

// The latch reads its bound at the COMPARE's width. A bound wider than that whose value
// lies below the compare type's minimum truncates to a large positive one and lets the IV
// run to the type's top, so the bound's range is only the bound the loop sees when its low
// end fits the compare. Only the partial unroller makes such a compare (a 32-bit IV against
// its 64-bit nmain), and its guard `init <= nmain` is what keeps nmain in range: that guard
// is what this asks for when the range alone does not settle it.
bool ScalarEvolution::boundFitsCompare(const AffineIV& civ, const ScevRange& br, LoopInfo* L) {
    const uint8_t w = civ.cmpWidth;
    if (w < 1 || w >= 8 || civ.boundReg == NO_REG) return true;
    // An unrecorded width reads as 8 (VRegType's default), the conservative answer.
    const uint8_t boundBytes = cfg_.function ? cfg_.function->typeOf(civ.boundReg).bytes : uint8_t(8);
    if (boundBytes <= w) return true;
    const int64_t cmpMin = -(int64_t(1) << (8 * w - 1));
    if (!br.full && br.lo >= cmpMin) return true;
    if (!cfg_.function || !L || !L->header) return false;
    buildGuardMaps();
    return provenSignedAtLeast(*cfg_.function, L->header, civ.boundReg, 8, cmpMin, guardDefIns_,
                               guardDefBlk_, *guardIndex_);
}

static ScevRange rAdd(const ScevRange& x, const ScevRange& y) {
    if (x.full || y.full) return ScevRange::fullRange();
    int64_t lo, hi;
    if (sAdd(x.lo, y.lo, lo) || sAdd(x.hi, y.hi, hi)) return ScevRange::fullRange();
    return ScevRange{ lo, hi, false };
}
// Two sound bounds on ONE value: their intersection. Disjoint would mean one of them
// is wrong -- a broken invariant, not a value to pick between.
static ScevRange rIntersect(const ScevRange& x, const ScevRange& y) {
    if (x.full) return y;
    if (y.full) return x;
    const int64_t lo = std::max(x.lo, y.lo), hi = std::min(x.hi, y.hi);
    if (lo > hi)
        throw std::runtime_error("SCEV: two sound ranges of one value are disjoint: [" +
                                 std::to_string(x.lo) + "," + std::to_string(x.hi) + "] and [" +
                                 std::to_string(y.lo) + "," + std::to_string(y.hi) + "]");
    return ScevRange{ lo, hi, false };
}
static ScevRange rScale(const ScevRange& x, int64_t c) {
    if (x.full) return ScevRange::fullRange();
    if (c == 0) return ScevRange::point(0);
    int64_t a, b;
    if (sMul(x.lo, c, a) || sMul(x.hi, c, b)) return ScevRange::fullRange();
    return c > 0 ? ScevRange{ a, b, false } : ScevRange{ b, a, false };
}

// Clamp a sized-arithmetic node's structural range to its integer TYPE range.
// A width-W op truncates+extends its result into [typeMin, typeMax], so
// that is ALWAYS a sound bound — even when the structural range is `full` (opaque
// operands, e.g. `hlen - nlen + 1` over params). When the structural range
// already fits within the type range, no wrap occurred, so it is exact and
// tighter — keep it. width in {1,2,4}; 0 / >=8 means 64-bit or unknown -> no clamp.
// The value window of a `width`-byte int; width 0 or 8 is untyped (full).
static ScevRange typeWindow(int width, bool sgn) {
    if (width < 1 || width > 4) return ScevRange::fullRange();
    int64_t tlo = sgn ? -(int64_t(1) << (8 * width - 1)) : 0;
    int64_t thi = sgn ? (int64_t(1) << (8 * width - 1)) - 1
                      : static_cast<int64_t>(lowBytesMask(width));
    return ScevRange{ tlo, thi, false };
}

// Does the exact (unwrapped) range `r` lie inside the type -- i.e. can the sized
// operation not have wrapped?
static bool fitsType(const ScevRange& r, int width, bool sgn) {
    if (width < 1 || width > 4) return true;
    const ScevRange t = typeWindow(width, sgn);
    return !r.full && r.lo >= t.lo && r.hi <= t.hi;
}

static ScevRange clampToType(const ScevRange& r, int width, bool sgn) {
    if (width < 1 || width > 4) return r;
    if (fitsType(r, width, sgn)) return r;   // structural fits -> no wrap
    return typeWindow(width, sgn);
}

// The "later refinement" the AddRec arm of getRange promises: bound the IV by
// the loop's OWN EXIT TEST rather than by its type. For {init,+,step} running a
// backedge count N, every value the recurrence takes lies between `init` and
// `init + step*N`, so the hull of those two endpoints is a range -- and it is
// the only way to bound a 64-bit IV, which neither the nonNeg nor the
// noWrap-int32 arm above can reach.
//
// `for 0..n : k` is {0,+,1} at width 8, so both arms above decline and the
// counter's range is `full`; with the bound it becomes [0, INT32_MAX] (N = n,
// whose SCEV is sext.4 of a parameter, so N <= INT32_MAX) and elimRedundantExt
// can see that `movx k, k32` is an identity (see the range rule in
// ssa_pipeline.cpp).
//
// SOUNDNESS, two conditions, both required:
//
//  * WRAPPING. An AddRec's value is `init + step*i` only while that expression
//    does not wrap its own width; if it wraps, the closed form is not the value.
//    We do not need a separate no-wrap fact, because the computed hull PROVES
//    it: if the un-wrapped endpoints already fit the AddRec's declared type,
//    the recurrence cannot have left the type, so it cannot have wrapped. When
//    they do not fit we return `full` rather than a range we cannot justify.
//    (clampToType would be WRONG here -- it hands back the type range on a
//    miss, which is the very assumption this cannot make.)
//
//  * ENTRY. getBackedgeTakenCount is documented as the count ASSUMING THE LOOP
//    IS ENTERED, and a not-entered ascending loop's raw `bound - init` is
//    negative. An AddRec only has a value while its loop is executing, so the
//    entered case is the only one this range describes -- but a negative N must
//    still not invert the interval, so the count is floored at 0 and the result
//    is the hull, which then degenerates to the single point `init`.
ScevRange ScalarEvolution::addRecBoundRange(const Scev* s) {
    // Trace EVERY exit, not just the success: this refinement has six separate
    // ways to decline, and "the range came back full" alone does not say which.
    const bool trace = cfgDebugActive();
#define ARB_BAIL(why)                                                          \
    do {                                                                       \
        if (trace) CFG_DEBUG_PRINT("ScevBound", "  %s -- no bound: %s\n",       \
                                   str(s).c_str(), why);                       \
        return ScevRange::fullRange();                                         \
    } while (0)
    static const bool refineBound = kScevRangeRefine.asBool();
    if (!refineBound) return ScevRange::fullRange();
    if (inAddRecBound_) ARB_BAIL("re-entrant");
    if (!s->loop || s->operands.empty() || !s->step) ARB_BAIL("no loop/start/step");
    // Only a constant step gives a monotone recurrence whose endpoints are the
    // extremes; a symbolic step could change sign between iterations.
    if (s->step->kind != ScevKind::Constant || s->step->constVal == 0)
        ARB_BAIL("step is not a nonzero constant");
    inAddRecBound_ = true;
    struct Guard { bool* f; ~Guard() { *f = false; } } guard{ &inAddRecBound_ };
    const ScevRange st = getRange(s->operands[0]);
    if (st.full) ARB_BAIL("start has no range");
    const Scev* btc = getBackedgeTakenCount(s->loop);
    if (!btc) ARB_BAIL("no symbolic backedge count for the loop");
    ScevRange n = getRange(btc);
    if (n.full) {
        if (trace) {
            // Name the INSTRUCTION behind an opaque count. "v20 has no range" is
            // a dead end; "v20 is defined by <op>" says which op to model next.
            std::string src = "?";
            if (btc->kind == ScevKind::Unknown && btc->unknownReg != NO_REG) {
                CFGBlock* db = nullptr; int di = 0;
                const Instruction* d = defOf(btc->unknownReg, db, di);
                src = d ? renderInstr(*d) : "<no def: entry-live>";
            }
            CFG_DEBUG_PRINT("ScevBound",
                "  %s -- no bound: backedge count %s has no range (def: %s)\n",
                str(s).c_str(), str(btc).c_str(), src.c_str());
        }
        return ScevRange::fullRange();
    }
    if (n.hi < 0) n.hi = 0;                       // not entered: the hull is `init`
    if (n.lo < 0) n.lo = 0;
    // Endpoint at the last iteration. rScale/rAdd saturate to `full` on int64
    // overflow, so a count that cannot be multiplied out simply gives up.
    const ScevRange last = rAdd(st, rScale(n, s->step->constVal));
    if (last.full) ARB_BAIL("endpoint overflowed int64");
    ScevRange hull{ std::min(st.lo, last.lo), std::max(st.hi, last.hi), false };
    // The no-wrap proof: the hull must fit the recurrence's own type. Width 0 or
    // >= 8 is a 64-bit IV, which the int64 hull fits by construction.
    if (s->width >= 1 && s->width <= 4) {
        const int64_t tlo = s->typeSigned ? -(int64_t(1) << (8 * s->width - 1)) : 0;
        const int64_t thi = s->typeSigned ? (int64_t(1) << (8 * s->width - 1)) - 1
                                          : (int64_t(1) << (8 * s->width)) - 1;
        if (hull.lo < tlo || hull.hi > thi) ARB_BAIL("hull leaves the IV's own type (may wrap)");
    }
    if (trace) CFG_DEBUG_PRINT("ScevBound",
        "  %s -- BOUND [%lld,%lld] from count %s in [%lld,%lld]\n",
        str(s).c_str(), static_cast<long long>(hull.lo),
        static_cast<long long>(hull.hi), str(btc).c_str(),
        static_cast<long long>(n.lo), static_cast<long long>(n.hi));
    return hull;
#undef ARB_BAIL
}

// The range of an Add or Mul computed EXACTLY, before its typed wrap: the sum or
// product of the operand ranges. A Mul is handled only when a constant factor
// scales the rest (the common IV*stride shape); otherwise it is full.
ScevRange ScalarEvolution::exactArithRange(const Scev* s) {
    if (s->kind == ScevKind::Add) {
        ScevRange acc = ScevRange::point(0);
        for (const Scev* o : s->operands) {
            acc = rAdd(acc, getRange(o));
            if (acc.full) break;
        }
        return acc;
    }
    ScevRange acc = ScevRange::point(1);
    for (const Scev* o : s->operands) {
        ScevRange ro = getRange(o);
        if (acc.lo == acc.hi && !acc.full)      acc = rScale(ro, acc.lo);
        else if (ro.lo == ro.hi && !ro.full)    acc = rScale(acc, ro.lo);
        else                                    return ScevRange::fullRange();
        if (acc.full) return acc;
    }
    return acc;
}

// An AddRec's range from its TYPE proofs alone (getRange intersects it with the
// loop's exit-test bound). Full when there is no proof.
ScevRange ScalarEvolution::addRecTypeRange(const Scev* s) {
    if (s->nonNeg)
        return ScevRange{ 0, INT32_MAX, false };
    // Never negative, and nothing says it is an int's: the width's own non-negative half.
    if (s->sign == ScevSign::NonNegative) {
        const int64_t top = s->width >= 8 ? INT64_MAX : (int64_t(1) << (8 * s->width - 1)) - 1;
        return ScevRange{ 0, top, false };
    }
    if (s->noWrap && s->width == 4) {
        // NO-WRAP + non-negative START + positive STEP => non-negative.
        // A recurrence that provably never wraps its type is monotone,
        // so from a non-negative start it can only climb toward INT_MAX.
        // Wrapping is the ONLY way it could drop below its start, and
        // that is exactly what noWrap excludes.
        //
        // A hash chain bottoms out here: `k * 31` is the AddRec
        // {0,+,31}, and without this its range is the whole int32 type,
        // which poisons the `>>` / `^` / `&` chain above and loses the
        // `h >= 0` proof gcc's evrp gets.
        const ScevRange st = s->operands.empty()
                ? ScevRange::fullRange() : getRange(s->operands[0]);
        const bool stepPos = s->step && s->step->kind == ScevKind::Constant &&
                             s->step->constVal > 0;
        if (!st.full && st.lo >= 0 && stepPos)
            return ScevRange{ st.lo, INT32_MAX, false };
        return ScevRange{ INT32_MIN, INT32_MAX, false };
    }
    return ScevRange::fullRange();
}

bool ScalarEvolution::cannotWrap(const Scev* s) {
    if (!s || (s->kind != ScevKind::Add && s->kind != ScevKind::Mul)) return true;
    if (s->typeWidth < 1 || s->typeWidth > 4) return true;
    const ScevRange r = exactArithRange(s);
    if (fitsType(r, s->typeWidth, s->typeSigned)) return true;
    // A "may wrap" answer is what stops every consumer that would otherwise split
    // or fold the node, so name the range that failed and each operand's.
    if (cfgDebugActive()) {
        std::string ops;
        for (const Scev* o : s->operands) {
            const ScevRange ro = getRange(o);
            ops += " " + str(o) + (ro.full ? "=full"
                   : "=[" + std::to_string(ro.lo) + "," + std::to_string(ro.hi) + "]");
        }
        const std::string exact = r.full ? std::string("full")
            : "[" + std::to_string(r.lo) + "," + std::to_string(r.hi) + "]";
        CFG_DEBUG_PRINT("Scev", "  may wrap: %s w%d%s exact=%s ops:%s\n", str(s).c_str(),
                        s->typeWidth, s->typeSigned ? "s" : "u", exact.c_str(), ops.c_str());
    }
    return false;
}

const Scev* ScalarEvolution::rangeBaseOf(const Scev* s) {
    if (!s || s->kind != ScevKind::Add) return s;
    std::vector<const Scev*> rest;
    for (const Scev* o : s->operands)
        if (o->kind != ScevKind::Constant) rest.push_back(o);
    if (rest.size() == s->operands.size()) return s;
    if (rest.size() == 1) return rest[0];
    return getAdd(rest, s->typeWidth, s->typeSigned);
}

int64_t ScalarEvolution::constOffsetOf(const Scev* s) {
    if (!s || s->kind != ScevKind::Add) return 0;
    int64_t c = 0;
    for (const Scev* o : s->operands)
        if (o->kind == ScevKind::Constant) c += o->constVal;
    return c;
}

bool ScalarEvolution::valueFits(const Scev* s, int width, bool sgn) {
    if (!s) return false;
    const ScevRange r = s->kind == ScevKind::Add || s->kind == ScevKind::Mul ? exactArithRange(s) : getRange(s);
    return fitsType(r, width, sgn);
}

// An opaque value that is a PHI takes one of its inputs' values, so its range is the hull of
// theirs. A remainder loop's counter starts at such a merge (the literal start, or the main
// loop's exit value): with no range for it the counter was neither bounded below nor known
// non-negative, and `a[i - 1]` there kept its own sign extension, which is what stops the
// carried-load pass seeing one index (prefix_sum, 45.7 -> 237 us without this).
// A phi SCEV made no recurrence of reads itself through its back edge: the guard answers
// `full` there, and a hull over an assumption of `full` is still a superset.
//
// EVERY result is kept, or a chain of merges is walked again from each merge above it (a
// program's `main` with one `if` per kernel: backend 923 -> 3,697 ms). One that met no guard
// does not depend on where it was asked from, and neither does the outermost's: both for
// good. One that met a guard is the answer under the phis then open, kept for the query
// in progress only, so an answer never depends on what was asked before it.
ScevRange ScalarEvolution::mergeRange(const Scev* s) {
    static const bool on = kScevMergeRange.asBool();
    const VReg v = s->unknownReg;
    if (!on || v == NO_REG) return ScevRange::fullRange();
    if (auto it = mergeRanges_.find(v); it != mergeRanges_.end()) return it->second;
    if (auto it = mergeScratch_.find(v); it != mergeScratch_.end()) return it->second;
    CFGBlock* blk = nullptr;
    int idx = -1;
    const Instruction* d = defOf(v, blk, idx);
    if (!d || d->op != OpRegistry::PHI || d->callArgs.empty()) return ScevRange::fullRange();
    if (!inMergeRange_.insert(v).second) {
        ++mergeGuardHits_;
        return ScevRange::fullRange();
    }
    const bool outermost = inMergeRange_.size() == 1;
    const uint64_t hitsBefore = mergeGuardHits_;
    ScevRange hull = ScevRange::fullRange();
    bool first = true;
    for (VReg a : d->callArgs) {
        const ScevRange r = a == NO_REG ? ScevRange::fullRange() : getRange(getSCEV(a));
        if (r.full) { hull = ScevRange::fullRange(); break; }
        if (first) { hull = r; first = false; continue; }
        hull.lo = std::min(hull.lo, r.lo);
        hull.hi = std::max(hull.hi, r.hi);
    }
    inMergeRange_.erase(v);
    if (outermost || mergeGuardHits_ == hitsBefore) mergeRanges_[v] = hull;
    else mergeScratch_[v] = hull;
    if (outermost) mergeScratch_.clear();
    static const bool trace = kUnrollRecognize.asBool();
    if (trace && !hull.full && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
        std::printf("[SCEV-MERGE %s v%u] %s -> [%lld,%lld]\n", cfg_.function ? cfg_.function->name.c_str() : "?",
                    v.num(), renderInstr(*d).c_str(), (long long)hull.lo, (long long)hull.hi);
    return hull;
}

ScevRange ScalarEvolution::getRange(const Scev* s) {
    if (!s) return ScevRange::fullRange();
    switch (s->kind) {
        case ScevKind::Constant: return ScevRange::point(s->constVal);
        case ScevKind::Unknown:  return mergeRange(s);
        case ScevKind::Load:     return ScevRange::fullRange();
        case ScevKind::Add:
            // Clamp to the sum's own int type: a width-4 `hlen-nlen+1` over opaque
            // params has a `full` structural range but is provably in [INT32_MIN,
            // INT32_MAX] (it wraps into int32). See clampToType.
        case ScevKind::Mul:
            // Even a `full` non-constant product is bounded by the result type
            // (it truncates into [typeMin, typeMax]) -- clamp rather than give up.
            return clampToType(exactArithRange(s), s->typeWidth, s->typeSigned);
        case ScevKind::SExt: {
            // The range is determined by the extend KIND + SOURCE width ALONE —
            // NOT the operand's range: the ext reinterprets the low `width` bytes,
            // so the operand's signed-int64 range does not carry over (sext of a
            // zext.4 value can be negative). A value SIGN-extended from `width`
            // bytes provably lies in [-2^(bits-1), 2^(bits-1)-1]. (>= 8 bytes = no
            // narrowing; the operand is already full-width.)
            if (s->width <= 0 || s->width >= 8) return getRange(s->operands[0]);
            int64_t half = int64_t(1) << (8 * s->width - 1);
            return ScevRange{ -half, half - 1, false };
        }
        case ScevKind::ZExt: {
            // Zero-extended from `width` bytes -> [0, 2^bits - 1], non-negative,
            // independent of the operand's range (same reasoning as SExt).
            if (s->width <= 0 || s->width >= 8) {
                ScevRange r = getRange(s->operands[0]);
                return (!r.full && r.lo >= 0) ? r : ScevRange::fullRange();
            }
            return ScevRange{ 0, (int64_t(1) << (8 * s->width)) - 1, false };
        }
        case ScevKind::Trunc: return ScevRange::fullRange();     // may change value
        case ScevKind::AddRec: {
            // A proven-non-negative IV stays in [0, INT_MAX] (at any width — the
            // proof bounds it by an int); a proven-no-wrap int32 IV stays in the
            // int32 type; without a proof we know nothing. Each is then
            // INTERSECTED with the loop's own exit-test bound: both are sound, and
            // the type proof alone would call `i + 1` over a 1000-trip IV a
            // possible int wrap, since [0, INT_MAX] + 1 leaves the type.
            const ScevRange typeProof = addRecTypeRange(s);
            return rIntersect(typeProof, addRecBoundRange(s));
        }
        case ScevKind::And: {
            // `x & C` with C >= 0 clears the sign bit, so the result is in
            // [0, C] WHATEVER x is -- no fact about x is needed, which is what
            // makes this worth carrying. This is the proof that kills a
            // `if (h < 0)` guard on a masked value, as gcc does (a constant-mask
            // guard compiles byte-identical to the guardless source).
            //
            // A NEGATIVE constant mask preserves the sign bit, so it proves
            // nothing; and a non-constant mask is unknown-signed. Both fall
            // through to the operand-range attempt below.
            if (s->operands.size() == 2 &&
                s->operands[1]->kind == ScevKind::Constant &&
                s->operands[1]->constVal >= 0)
                return ScevRange{ 0, s->operands[1]->constVal, false };
            // Otherwise: masking can only clear bits, so a non-negative operand
            // keeps the result in that operand's window.
            for (const Scev* op : s->operands) {
                ScevRange r = getRange(op);
                if (!r.full && r.lo >= 0) return ScevRange{ 0, r.hi, false };
            }
            return ScevRange::fullRange();
        }
        case ScevKind::Xor: {
            // XOR of two NON-NEGATIVE values is non-negative: the sign bit is
            // 0 ^ 0. The magnitude bound is the next power of two above the
            // larger operand, since XOR can set any bit either side has.
            if (s->operands.size() != 2) return ScevRange::fullRange();
            ScevRange ra = getRange(s->operands[0]);
            ScevRange rb = getRange(s->operands[1]);
            if (ra.full || rb.full || ra.lo < 0 || rb.lo < 0)
                return ScevRange::fullRange();
            int64_t hi = ra.hi > rb.hi ? ra.hi : rb.hi;
            // Round up to 2^k - 1 so the bound covers every bit XOR can set.
            int64_t bound = 0;
            while (bound < hi && bound < INT64_MAX / 2) bound = bound * 2 + 1;
            return ScevRange{ 0, bound, false };
        }
        case ScevKind::Sar: {
            // Arithmetic shift right preserves the sign and shrinks magnitude,
            // so a non-negative operand stays non-negative. This is the link
            // that carries "sign bit clear" through a hash mix's `h >> 13`.
            if (s->operands.size() != 2 ||
                s->operands[1]->kind != ScevKind::Constant)
                return ScevRange::fullRange();
            ScevRange r = getRange(s->operands[0]);
            if (r.full) return ScevRange::fullRange();
            const int64_t sh = s->operands[1]->constVal;
            return ScevRange{ r.lo >> sh, r.hi >> sh, false };
        }
        case ScevKind::UDiv:
            // Unsigned quotient: a non-negative numerator over a positive constant
            // divisor stays in [0, hi/den]; otherwise unknown (a large unsigned
            // dividend can read as a negative signed value).
            if (s->operands.size() == 2 &&
                s->operands[1]->kind == ScevKind::Constant &&
                s->operands[1]->constVal > 0) {
                ScevRange r = getRange(s->operands[0]);
                if (!r.full && r.lo >= 0)
                    return ScevRange{ 0, r.hi / s->operands[1]->constVal, false };
            }
            return ScevRange::fullRange();
    }
    return ScevRange::fullRange();
}

bool ScalarEvolution::isKnownNonNegative(const Scev* s) {
    ScevRange r = getRange(s);
    return !r.full && r.lo >= 0;
}

// Look through a sign extension FROM at least `w` bytes: it is congruent to its
// operand mod 2^(8w), which is all the symbolic predicate below relies on. A
// narrower source is not (sext.4 of a 64-bit value keeps only its low half).
static const Scev* stripSExtFrom(const Scev* s, int w) {
    while (s && s->kind == ScevKind::SExt && !s->operands.empty() && s->width >= w)
        s = s->operands[0];
    return s;
}

// `s` as `base + c`: a two-operand Add with a constant term splits, anything
// else is its own base with c = 0.
static const Scev* splitConstantOffset(const Scev* s, int64_t& c) {
    c = 0;
    if (s && s->kind == ScevKind::Add && s->operands.size() == 2)
        for (int i = 0; i < 2; ++i)
            if (s->operands[i]->kind == ScevKind::Constant) {
                c = s->operands[i]->constVal;
                return s->operands[1 - i];
            }
    return s;
}

bool ScalarEvolution::isKnownPredicate(ScevPred pred, const Scev* a, const Scev* b) {
    // One interned node on both sides decides every predicate that is true or false at
    // equality, whatever the value (LLVM's `LHS == RHS` -> isTrueWhenEqual): a range test
    // cannot, an unknown's range being full -- `n >= n` for a stride against its own trip.
    if (a && a == b) {
        switch (pred) {
            case ScevPred::SLE: case ScevPred::SGE: case ScevPred::EQ: case ScevPred::ULE: case ScevPred::UGE:
                return true;
            case ScevPred::SLT: case ScevPred::SGT: case ScevPred::NE: case ScevPred::ULT: case ScevPred::UGT:
                return false;
        }
    }
    // Symbolic: an ascending
    // non-negative add-rec A is STRICTLY below its loop's counted-exit bound Bnd
    // when the exit tests the STEPPED value (`A + step < Bnd` continue), so
    // `A < Bnd` holds throughout AND on every exit edge, even for a SYMBOLIC bound
    // the numeric range below cannot reach (strfind's inner `j` vs `nlen`). Sound
    // regardless of other (data-dependent) exits: the counted exit caps the IV.
    // A phi-value bound (`A < Bnd` directly) only gives SLE and is not matched.
    //
    // Offsets carry it further, which is what an unrolled copy needs: copy k of an
    // early-exit loop unrolled by U tests `A + k` against `n`, where A's own bound
    // is `n - (U-1)`. With `b = Bnd + e` and `0 <= d <= e`, `A + d < Bnd + d <= b`,
    // so `A + d != b`. `a` must hold A + d in at least its low 32 bits. Two ways
    // the loop's own `A < Bnd` can be read, by the width of its compare:
    //   4 bytes -- mod 2^32: A + d == b forces A == Bnd + (e - d) mod 2^32, which
    //     is >= Bnd or negative -- never A, even if `Bnd = b - e` wrapped.
    //   8 bytes -- exactly, when Bnd and b share an int32-ranged base and small
    //     offsets (nothing overflows). `a` is then A + d, or it wrapped negative
    //     past INT32_MAX < b; unequal either way.
    // SLT keeps only the exact case: b IS the bound and d == 0.
    if (pred == ScevPred::SLT || pred == ScevPred::NE) {
        int64_t d = 0;
        const Scev* aIn = (a && a->kind == ScevKind::SExt && !a->operands.empty())
                              ? a->operands[0] : a;
        const Scev* aRec = splitConstantOffset(aIn, d);
        const bool trace = cfgDebugActive() &&
                           cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?");
        if (trace && isAddRec(aRec))
            CFG_DEBUG_PRINT("ScevPred", "%s: a=%s b=%s rec=%s d=%lld nonNeg=%d widths a=%d in=%d rec=%d\n",
                pred == ScevPred::NE ? "NE" : "SLT", str(a).c_str(), str(b).c_str(),
                str(aRec).c_str(), (long long)d, (int)aRec->nonNeg, a->width, aIn->width, aRec->width);
        if (d >= 0 && isAddRec(aRec) && aRec->loop && aRec->nonNeg &&
            isConstant(aRec->step) && aRec->step->constVal > 0 &&
            a->width >= 4 && aIn->width >= 4) {
            std::vector<LoopIV> ivs;
            if (collectAffineIVs(cfg_, aRec->loop, ivs)) {
                for (const LoopIV& iv : ivs) {
                    if (getSCEV(iv.phiResult) != aRec) continue;          // this IV is `aRec`
                    if (trace)
                        CFG_DEBUG_PRINT("ScevPred", "  iv v%d hasBound=%d signed=%d cmpSize=%d onStepped=%d cmp=%d bound=%s\n",
                            (int)iv.phiResult.num(), (int)iv.hasBound, (int)iv.boundSigned,
                            iv.boundCmpSize, (int)iv.boundOnStepped, iv.boundCmpKind,
                            iv.boundReg != NO_REG ? str(getSCEV(iv.boundReg)).c_str() : "const");
                    if (!iv.hasBound || !iv.boundSigned || !iv.boundOnStepped) continue;
                    if (static_cast<OrderedCmp>(iv.boundCmpKind) != OrderedCmp::Ge) continue; // exit >= == continue <
                    const Scev* boundS = (iv.boundReg != NO_REG) ? getSCEV(iv.boundReg)
                                                                 : getConstant(iv.boundConst);
                    if (iv.boundSignedInt && d == 0 && boundS == b) return true;   // iv < bound
                    if (pred == ScevPred::SLT) continue;
                    int64_t bOff = 0, bndOff = 0;
                    if (iv.boundSignedInt && aRec->width == 4) {
                        const Scev* bB = stripSExtFrom(splitConstantOffset(stripSExtFrom(b, 4), bOff), 4);
                        const Scev* nB = stripSExtFrom(splitConstantOffset(stripSExtFrom(boundS, 4), bndOff), 4);
                        const int64_t e = bOff - bndOff;                  // b - Bnd
                        if (bB == nB && e >= d && e <= INT32_MAX) return true;
                    } else if (iv.boundCmpSize == 8) {
                        const Scev* bB = splitConstantOffset(b, bOff);
                        const Scev* nB = splitConstantOffset(boundS, bndOff);
                        ScevRange r = getRange(nB);
                        const int64_t e = bOff - bndOff;
                        if (bB == nB && !r.full && r.lo >= INT32_MIN && r.hi <= INT32_MAX &&
                            bOff >= -INT32_MAX && bOff <= INT32_MAX &&
                            bndOff >= -INT32_MAX && bndOff <= INT32_MAX && e >= d)
                            return true;
                    }
                }
            }
        }
    }
    ScevRange ra = getRange(a), rb = getRange(b);
    if (ra.full || rb.full) return false;   // unprovable -> conservatively no
    // Two non-negative values order the same way read signed or unsigned.
    const bool bothNonNeg = ra.lo >= 0 && rb.lo >= 0;
    switch (pred) {
        case ScevPred::SLT: return ra.hi <  rb.lo;
        case ScevPred::SLE: return ra.hi <= rb.lo;
        case ScevPred::SGT: return ra.lo >  rb.hi;
        case ScevPred::SGE: return ra.lo >= rb.hi;
        case ScevPred::EQ:  return ra.lo == ra.hi && rb.lo == rb.hi && ra.lo == rb.lo;
        case ScevPred::NE:  return ra.hi < rb.lo || ra.lo > rb.hi;   // disjoint
        case ScevPred::ULT: return bothNonNeg && ra.hi <  rb.lo;
        case ScevPred::ULE: return bothNonNeg && ra.hi <= rb.lo;
        case ScevPred::UGT: return bothNonNeg && ra.lo >  rb.hi;
        case ScevPred::UGE: return bothNonNeg && ra.lo >= rb.hi;
    }
    return false;
}

int64_t ScalarEvolution::maxBackedgeCount(const Scev* addrec, bool& known) {
    known = false;
    if (!isAddRec(addrec) || addrec->width != 4) return 0;
    const Scev* start = addrec->operands.empty() ? nullptr : addrec->operands[0];
    const Scev* step  = addrec->step;
    if (!isConstant(start) || !isConstant(step)) return 0;
    int64_t c = start->constVal, s = step->constVal;
    if (s == 0) return 0;
    // Steps before the IV would overflow its type FROM its start value — a bound
    // that needs no no-wrap flag. The exact trip count (from the exit bound,
    // getTripCount) refines this.
    known = true;
    return s > 0 ? (int64_t(INT32_MAX) - c) / s
                 : (c - int64_t(INT32_MIN)) / (-s);
}

// Floor / ceil division with a POSITIVE divisor (correct for negative dividends).
static int64_t fdiv(int64_t a, int64_t b) {
    int64_t q = a / b, r = a % b;
    if (r != 0 && r < 0) --q;   // b > 0, so a round-toward-zero on a<0 over-counts
    return q;
}
static int64_t cdiv(int64_t a, int64_t b) { return -fdiv(-a, b); }

// Shared structural gate for getTripCount / getExitValue / isProvablyEntered:
// the loop must have exactly one exit EDGE (a break / early return is a second
// exit that would invalidate the affine trip reasoning).
static bool singleExitEdge(LoopInfo* L) {
    int exitEdges = 0;
    for (CFGBlock* b : L->blocks) {
        if (!b) continue;
        for (CFGBlock* s : b->successors)
            if (!L->contains(s)) { if (++exitEdges > 1) return false; }
    }
    return exitEdges == 1;
}

ScevTripCount ScalarEvolution::getTripCount(LoopInfo* L) {
    // Exactly one exit EDGE. A `break` / early return is a second exit, so the
    // affine trip count would over-count — bail to Unknown.
    if (!L || !singleExitEdge(L)) return ScevTripCount{};
    return countedExitTrip(L);
}

ScevTripCount ScalarEvolution::getMaxTripCount(LoopInfo* L) {
    if (!L) return ScevTripCount{};
    ScevTripCount r = countedExitTrip(L);
    if (r.kind == ScevTripCount::Exact && !singleExitEdge(L)) r.kind = ScevTripCount::UpperBound;
    return r;
}

ScevTripCount ScalarEvolution::countedExitTrip(LoopInfo* L) {
    ScevTripCount r;   // Unknown by default
    const AffineIV* iv = countedIVFor(L);
    if (!iv) return r;                                // non-affine
    // The bound: analyzeAffineIV's constant, else a register whose SCEV folds to one (a vector
    // loop's end, `init + vtrip`, both constants: arithmetic analyzeAffineIV does not follow).
    int64_t bound = 0;
    if (iv->boundResolvesToConst) {
        bound = iv->boundResolvedConst;
    } else {
        const Scev* boundS = iv->boundReg != NO_REG ? getSCEV(iv->boundReg) : nullptr;
        if (!boundS || !isConstant(boundS)) return r;  // symbolic bound
        bound = boundS->constVal;
    }
    // init: fold through copies (analyzeAffineIV's initConst only sees a direct
    // MOV_RI; the rotated preheader init is a copy/fold of the constant).
    const Scev* initS = getSCEV(iv->ivInit);
    if (!isConstant(initS)) return r;                 // symbolic init
    int64_t i0 = initS->constVal, s = iv->step;
    if (s == 0) return r;

    // analyzeAffineIV's latch CMP is on the POST-increment value (cmpLhs ==
    // stepped == i + step): the loop continues while (i + s) <cmp> bound. Body
    // runs N times:
    //   ascending  <  : N = ceil((bound - i0) / s)
    //   ascending  <= : N = floor((bound - i0) / s) + 1
    //   descending >  : N = ceil((i0 - bound) / |s|)
    //   descending >= : N = floor((i0 - bound) / |s|) + 1
    int64_t n = 0;
    auto cmp = static_cast<ContinueCmp>(iv->cmpKind);
    if (s > 0) {
        int64_t d = bound - i0;
        if      (cmp == ContinueCmp::Lt) n = cdiv(d, s);
        else if (cmp == ContinueCmp::Le) n = fdiv(d, s) + 1;
        else return r;                              // direction mismatch
    } else {
        int64_t a = -s, d = i0 - bound;
        if      (cmp == ContinueCmp::Gt) n = cdiv(d, a);
        else if (cmp == ContinueCmp::Ge) n = fdiv(d, a) + 1;
        else return r;
    }
    if (!iv->boundResolvesToConst)
        CFG_DEBUG_PRINT("SCEV", "[SCEV-TRIP] %s loop@%s: bound v%u folds to %lld (getSCEV; not an AffineIV constant), "
                        "init %lld, step %lld: trip %lld\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?", blockId(L->header).c_str(),
                        static_cast<unsigned>(iv->boundReg.num()), static_cast<long long>(bound),
                        static_cast<long long>(i0), static_cast<long long>(s), static_cast<long long>(n));
    // Entered, the loop's body runs at least once: a trip under one from a register bound is a
    // loop its guard never enters (a vector loop whose vtrip is 0, unroll_countdown's
    // `init -5 > bound 3`). An exact 0 there would be a fact about code that never runs, which
    // the ranges built on it contradict: no trip.
    if (!iv->boundResolvesToConst && n < 1) return r;
    if (n < 0) n = 0;
    r.kind = ScevTripCount::Exact;
    r.trip = n;
    return r;
}

// `s += c` with c not changing in the loop is closed as A + T*c. Off: only the counter and a
// sum of the counter have a closed form, and such a loop runs.
Flag kScevLinearExitValue{"scev-linear-exit-value", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "close an accumulator whose addend does not change in its loop (`s += c`) as start + trips * c"};

// A header phi the loop only adds to, by a value that does not change in the loop:
// p = phi(init, p + S) at the full register width. classifyAffinePhi takes a constant step
// and builds an AddRec; for any other step no AddRec exists, so this reads the shape off
// the phi's latch value, whose SCEV is then a full-width Add of the phi itself, once, and of
// operands invariant in L (a subtracted one arrives as a product with -1).
bool ScalarEvolution::invariantStepRecurrence(LoopInfo* L, VReg phi, const Scev*& start,
                                              const Scev*& step) {
    if (!L || !L->header || !L->header->irBlock || L->backEdgeSources.size() != 1) return false;
    CFGBlock* header = L->header;
    CFGBlock* latch = L->backEdgeSources[0];
    if (!latch || header->predecessors.size() != 2) return false;
    const Instruction* def = nullptr;
    for (const Instruction& in : header->irBlock->instructions) {
        if (in.op != OpRegistry::PHI) break;
        if (in.rd == phi) { def = &in; break; }
    }
    if (!def || def->callArgs.size() != 2) return false;
    const size_t latchAt = header->predecessors[0] == latch ? 0 : 1;
    if (header->predecessors[latchAt] != latch || header->predecessors[1 - latchAt] == latch) return false;
    const VReg next = def->callArgs[latchAt];
    const VReg init = def->callArgs[1 - latchAt];
    if (next == NO_REG || init == NO_REG) return false;
    const Scev* self = getSCEV(phi);
    const Scev* nextS = getSCEV(next);
    if (!self || !nextS || self->kind != ScevKind::Unknown) return false;
    if (nextS->kind != ScevKind::Add || nextS->typeWidth != 0) return false;
    std::vector<const Scev*> rest;
    size_t selfCount = 0;
    for (const Scev* op : nextS->operands) {
        if (op == self) { ++selfCount; continue; }
        if (!isLoopInvariant(op, L)) return false;
        rest.push_back(op);
    }
    if (selfCount != 1 || rest.empty()) return false;
    start = getSCEV(init);
    step = rest.size() == 1 ? rest[0] : getAdd(rest, 0, true);
    return start != nullptr && step != nullptr;
}

const Scev* ScalarEvolution::getAccumulatorExitValue(LoopInfo* L, VReg accPhi,
                                                     bool enteredOnly, bool& ofLatchValue) {
    ofLatchValue = false;
    static const bool trAcc = kUnrollRecognize.asBool();
    auto note = [&](const char* verdict) -> const Scev* {
        if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-ACC %s v%u] %s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        accPhi.num(), verdict);
        return nullptr;
    };

    if (!L || accPhi == NO_REG) return nullptr;
    if (!singleExitEdge(L)) return note("multi-exit loop");

    const Scev* rec = getSCEV(accPhi);
    // A LINEAR accumulator (`s += c`, c not changing in the loop) has the closed form
    // A + T*S: `linStart` / `linStep` when this phi is one (scev-linear-exit-value). Only at
    // the full register width, where the sum is exact mod 2^64; a narrower one would also
    // have to be wrapped to its type and extended as its register is.
    static const bool linearOn = kScevLinearExitValue.asBool();
    const Scev* linStart = nullptr;
    const Scev* linStep = nullptr;
    const Scev* inner = nullptr;
    // Not quiet: a phi that LOOKS like an accumulator
    // in the source but whose SCEV is not an AddRec of this loop is exactly the
    // case a caller needs to distinguish from "reducible but wrong CFG shape",
    // and a silent null is indistinguishable from "not asked".
    if (!isAddRec(rec)) {
        // No AddRec is built for a step that is not a constant, so that shape is read off
        // the phi's latch value here.
        if (!linearOn || !invariantStepRecurrence(L, accPhi, linStart, linStep))
            return note("accumulator SCEV is not an AddRec (not recognised as a recurrence)");
        if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-ACC %s v%u] linear by its latch value: start=%s step=%s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        accPhi.num(), str(linStart).c_str(), str(linStep).c_str());
    } else {
        if (rec->loop != L)
            return note("accumulator AddRec belongs to a different loop");
        if (rec->operands.empty())
            return note("accumulator AddRec has no start operand");
        inner = rec->step;
        if (!isAddRec(inner) || inner->loop != L || inner->operands.empty()) {
            // Naming the STEP is the whole diagnostic. "degree 1" is a verdict; what
            // a caller needs is the expression that failed to be a recurrence, since
            // that is what says whether the addend was never affine or merely lost
            // its shape upstream.
            if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
                std::printf("[SCEV-ACC %s v%u] step=%s (acc=%s)\n",
                            cfg_.function ? cfg_.function->name.c_str() : "?",
                            accPhi.num(), str(inner).c_str(), str(rec).c_str());
            if (!linearOn) return note("step is not an AddRec of this loop (degree 1)");
            if (rec->width != 8)
                return note("degree 1 at a width below the register's (its closed form would need wrapping to its type)");
            if (!inner || !isLoopInvariant(inner, L))
                return note("degree 1 with a step that changes in the loop");
            linStart = rec->operands[0];
            linStep = inner;
        }
    }

    const Scev* C = nullptr;
    if (!linStep) {
        // The accumulator and the added value must live in the SAME ring, i.e. the
        // step AddRec models the added value at exactly the accumulator's width with
        // no extension in between. Then the identity
        //     sum_{j<T} (B + C*j) = T*B + C*T*(T-1)/2
        // holds mod 2^W like any commutative ring, and Phorm's defined wrap makes
        // that the language semantics rather than an approximation.
        //
        // The MIXED-width case is the unsound one and is rejected here: a u64
        // accumulator fed by an int32 counter adds sext(n-j), and sext(n-j) is NOT
        // sext(n)-j once the counter wraps past INT32_MIN, so the smooth AddRec the
        // formula sums is not the sequence the loop actually adds.
        if (rec->width != inner->width)
            return note("accumulator and step live in different widths (extension in between)");

        // The inner step must be a CONSTANT: a degree-3 recurrence needs the cubic
        // term, which this formula does not carry.
        C = inner->step;
        if (!isConstant(C)) return note("degree-3 (inner step is not constant)");
    }

    // NOTE deliberately NO noWrap requirement on the step. Once the widths match
    // above, a wrapping counter is not a hazard: an AddRec of width W means the
    // value evolves as B + C*j in the W-bit ring, which under Phorm's defined
    // wrap is exactly what the loop computes. `tre_sum(int n, int acc)` with
    // n < 0 runs the counter down past INT32_MIN and around, and both the
    // iteration and the closed form agree mod 2^32.
    //
    // The exactness that DOES matter is the halving: T*(T-1) is built at full
    // width (typeWidth 0 below) and T < 2^32 comes from howFarToZero's zext, so
    // the product cannot overflow 64 bits and `/u 2` is exact before the result
    // is reduced back into the accumulator's width at the use.

    const Scev* T = getBackedgeTakenCount(L);
    if (!T) return note("no closed-form backedge-taken count");

    // The count must be valid on the not-entered path too, since the caller
    // replaces post-loop uses unconditionally. Three ways to have that:
    //   - an exact constant trip (getTripCount clamps to 0 when not entered);
    //   - a TOP-tested equality-exit count (entry-independent: init == K gives 0);
    //   - otherwise the ordered SYMBOLIC count, which is assuming-entered and so
    //     needs the entry proof.
    // A BOTTOM-tested equality count is NOT in the second group: it is exact only
    // because the preheader guard rules out init == K, which says nothing about
    // what the count would be on a path that skipped the loop. Treating it as
    // entry-independent would hand a not-entered path the entered value.
    const bool eqPath = (countedIVFor(L) == nullptr);
    bool eqOnStepped = false;
    if (eqPath) howFarToZeroInfo(L, eqOnStepped);
    const bool entryIndependent =
        getTripCount(L).kind == ScevTripCount::Exact || (eqPath && !eqOnStepped);
    // WHICH REGISTER the value below is the value of. T counts the steps the TESTED value
    // takes to its exit, so the closed form is the accumulator as it stands beside that
    // value: beside the counter's stepped value (the ordered latch test, or an equality
    // test on the stepped value) it is the accumulator after this iteration's update, the
    // phi's latch-side input; beside the counter's phi (an equality test on the phi, at
    // the top of the loop or, for an inclusive range, at its bottom ahead of the step) it
    // is the header phi itself, one update behind what is live after an inclusive loop.
    ofLatchValue = !eqPath || eqOnStepped;
    if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?")) {
        ScevTripCount tc = getTripCount(L);
        // The two WIDTHS alone cannot show why they matched: the question is
        // always "what value is the step, and did an extension get folded away
        // on the way here", which only the rendered expressions answer: a bare
        // `accW=8 stepW=8` can make a real mixed-width miscompile look like a
        // passing guard.
        std::printf("[SCEV-ACC %s v%u] state: T=%s tripKind=%d countedIV=%s"
                    " entryIndependent=%d accW=%d stepW=%d acc=%s step=%s\n",
                    cfg_.function ? cfg_.function->name.c_str() : "?",
                    accPhi.num(), str(T).c_str(), (int)tc.kind,
                    countedIVFor(L) ? "yes" : "no", (int)entryIndependent,
                    rec->width, linStep ? 8 : inner->width,
                    str(rec).c_str(), str(linStep ? linStep : inner).c_str());
    }
    if (!entryIndependent && !enteredOnly && !isProvablyEntered(L))
        return note("assuming-entered count on a loop not provably entered");

    if (linStep) {
        // A + T*S, the triangular form below with nothing growing: S added T times.
        const Scev* lin = getAdd({linStart, getMul({T, linStep}, 0, true)}, 0, true);
        if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-ACC %s v%u] linear exit value = %s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        accPhi.num(), str(lin).c_str());
        return lin;
    }

    const Scev* A = rec->operands[0];     // accumulator init
    const Scev* B = inner->operands[0];   // step's init, i.e. the IV's first value

    // A + T*B + C * (T*(T-1)/2). Width 0 = evaluate at full width, no clamp.
    const Scev* tb   = getMul({T, B}, 0, true);
    const Scev* tm1  = getAdd({T, getConstant(-1)}, 0, true);
    const Scev* tri  = getUDiv(getMul({T, tm1}, 0, true), getConstant(2));
    if (!tri) return note("triangular term not expressible");
    const Scev* val  = getAdd({A, tb, getMul({C, tri}, 0, true)}, 0, true);

    if (trAcc && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
        std::printf("[SCEV-ACC %s v%u] exit value = %s\n",
                    cfg_.function ? cfg_.function->name.c_str() : "?",
                    accPhi.num(), str(val).c_str());
    return val;
}

ScalarEvolution::ScevExitValue ScalarEvolution::getExitValue(LoopInfo* L) {
    ScevExitValue r;
    if (!L || !singleExitEdge(L)) return r;
    const AffineIV* iv = countedIVFor(L);
    if (!iv || iv->step == 0) return r;
    // The value observed after the loop is the final POST-increment value
    // ivStepped == init + step*trip (the vreg live-out of the loop; the header
    // phi's pre-increment value is only live INSIDE the body).
    const VReg exitVReg = iv->ivStepped;

    // Constant-trip case: exit value = init + step*N. Sound REGARDLESS of entry
    // (N clamps to 0 when not entered, so init + step*0 = init). getTripCount
    // already requires a constant init, so getSCEV(ivInit) is a Constant here.
    ScevTripCount tc = getTripCount(L);
    if (tc.kind == ScevTripCount::Exact) {
        const Scev* initS = getSCEV(iv->ivInit);
        if (isConstant(initS)) {
            r.iv = exitVReg;
            r.value = getConstant(initS->constVal + iv->step * tc.trip);
            return r;
        }
    }

    // Symbolic unit-step case (SIGNED only -- isProvablyEntered reasons with
    // signed predicates, and the bound-derived value is only entry-valid). The
    // latch tests the POST-increment value against `bound`; the first value that
    // FAILS the continue test is the exit value:
    //   step=+1  <  : bound        step=+1  <= : bound + 1
    //   step=-1  >  : bound        step=-1  >= : bound - 1
    if ((iv->step == 1 || iv->step == -1) && iv->boundSignedInt) {
        const Scev* boundS =
            iv->boundResolvesToConst ? getConstant(iv->boundResolvedConst)
            : (iv->boundReg != NO_REG ? getSCEV(iv->boundReg) : nullptr);
        if (!boundS) return r;
        auto cmp = static_cast<ContinueCmp>(iv->cmpKind);
        int64_t adj;
        if (iv->step == 1) {
            if      (cmp == ContinueCmp::Lt) adj = 0;
            else if (cmp == ContinueCmp::Le) adj = 1;
            else return r;                              // direction mismatch
        } else {
            if      (cmp == ContinueCmp::Gt) adj = 0;
            else if (cmp == ContinueCmp::Ge) adj = -1;
            else return r;
        }
        r.iv = exitVReg;
        r.value = adj == 0 ? boundS
                           : getAdd({ boundS, getConstant(adj) }, /*typeWidth*/0,
                                    /*typeSigned*/false);
        return r;
    }
    return r;   // non-unit / unsigned symbolic step: no sound closed form
}

ScalarEvolution::ScevExitValue ScalarEvolution::getCountedExitValue(LoopInfo* L) {
    ScevExitValue r;   // Unknown by default
    if (!L) return r;
    const bool DBG = cfgDebugActive();
    const char* fn = cfg_.function ? cfg_.function->name.c_str() : "?";
    // NO single-exit gate: the value an IV holds WHEN THE LOOP LEAVES VIA THIS
    // counted test is a fact conditioned on that exit being the one taken --
    // independent of any data-dependent early exit. Use the phi-centric collector;
    // analyzeAffineIV (latch-centric) misses the data-dependent-exit search loop.
    std::vector<LoopIV> ivs;
    if (!collectAffineIVs(cfg_, L, ivs)) {
        if (DBG) CFG_DEBUG_PRINT("CountedExit", "%s: no affine IV in loop\n", fn);
        return r;
    }
    for (const LoopIV& iv : ivs) {
        // Sound subset (matches the non-negativity proof above):
        // ascending UNIT step + non-negative init + exit `iv >= bound` (i.e. the
        // loop continues while `iv < bound`) over an int-typed bound, AND a proven
        // `init < bound` (checked below). Then the IV ascends by 1 from >= 0 and
        // first satisfies the exit at exactly `bound`. The `init < bound` clause is
        // load-bearing, not a formality: it is what rules out the zero-trip path,
        // where the loop exits immediately carrying `init`.
        const char* why = nullptr;
        if      (!iv.hasBound)                                             why = "no bound";
        else if (!iv.boundSignedInt)                                      why = "bound not int-typed";
        else if (iv.step != 1)                                            why = "step != +1";
        else if (static_cast<OrderedCmp>(iv.boundCmpKind) != OrderedCmp::Ge) why = "exit not `>=` (continue not `<`)";
        if (why) {
            if (DBG) CFG_DEBUG_PRINT("CountedExit", "%s: v%d SKIP(%s)\n", fn, (int)iv.phiResult.num(), why);
            continue;
        }
        const Scev* initS = getSCEV(iv.init);
        ScevRange ir = getRange(initS);
        if (ir.full || ir.lo < 0) {                          // need a non-negative init
            if (DBG) CFG_DEBUG_PRINT("CountedExit", "%s: v%d SKIP(init not proven >= 0)\n", fn, (int)iv.phiResult.num());
            continue;
        }
        const Scev* boundS = (iv.boundReg != NO_REG) ? getSCEV(iv.boundReg)
                                                     : getConstant(iv.boundConst);
        if (!boundS) {
            if (DBG) CFG_DEBUG_PRINT("CountedExit", "%s: v%d SKIP(no bound SCEV)\n", fn, (int)iv.phiResult.num());
            continue;
        }
        // The IV "first satisfies the exit at exactly `bound`" ONLY IF it starts
        // BELOW the bound. If `init >= bound` the very first test already exits, on
        // the ZERO-TRIP path, and the value carried out is `init` -- not `bound`.
        // Without this the exit value is a lie whenever the loop can be skipped:
        // strfind's `while (j < nlen ...)` with a NEGATIVE nlen leaves with j == 0,
        // and claiming `nlen` would make the exit-value rewrite turn the downstream
        // `j == nlen` trivially true.
        // A guarded/rotated loop supplies this fact via its preheader test, but
        // that is control flow this analysis does not see -- so require a real
        // proof and stay Unknown otherwise.
        if (!isKnownPredicate(ScevPred::SLT, initS, boundS)) {
            if (DBG) CFG_DEBUG_PRINT("CountedExit",
                "%s: v%d SKIP(init < bound not proven -- loop may be zero-trip, "
                "exit value would be init not bound)\n", fn, (int)iv.phiResult.num());
            continue;
        }
        // The value the loop LEFT with (the vreg the exit test compares) == bound.
        r.iv           = iv.boundOnStepped ? iv.stepped : iv.phiResult;
        r.value        = boundS;
        r.exitingBlock = iv.exitingBlock;   // the counted exit's block (the rewrite targets its edge)
        if (DBG) CFG_DEBUG_PRINT("CountedExit", "%s: v%d -> exit value = %s (of v%d) via %s\n",
                                 fn, (int)iv.phiResult.num(), str(boundS).c_str(), (int)r.iv.num(),
                                 blockId(r.exitingBlock).c_str());
        return r;
    }
    return r;
}

bool ScalarEvolution::isProvablyEntered(LoopInfo* L) {
    // Every exit reports. An entry proof is a precondition of several closed-form
    // rewrites, and "not provably entered" alone never says which of the four
    // independent requirements was missing.
    static const bool trEnt = kUnrollRecognize.asBool();
    auto ent = [&](bool r, const char* why) {
        if (trEnt && cfgDebugFnMatches(cfg_.function ? cfg_.function->name.c_str() : "?"))
            std::printf("[SCEV-ENTERED %s loop@%s] %s -- %s\n",
                        cfg_.function ? cfg_.function->name.c_str() : "?",
                        blockId(L ? L->header : nullptr).c_str(),
                        r ? "YES" : "NO", why);
        return r;
    };
    if (!L || !singleExitEdge(L)) return ent(false, "no single exit edge");
    const AffineIV* iv = countedIVFor(L);
    if (!iv || iv->step == 0) return ent(false, "no counted IV with a nonzero step");
    // Constant trip >= 1 => definitely entered.
    ScevTripCount tc = getTripCount(L);
    if (tc.kind == ScevTripCount::Exact)
        return ent(tc.trip >= 1, "exact constant trip count");
    // Symbolic: entered iff the CONTINUE test holds on the INITIAL value,
    // init <cmp> bound (the same ordered relation as the latch, applied to the
    // pre-increment init). isKnownPredicate is signed + conservative, so this is
    // sound only for a signed counted loop; false when unproven.
    if (!iv->boundSignedInt) return ent(false, "bound is not a signed int (symbolic path needs it)");
    const Scev* initS  = getSCEV(iv->ivInit);
    const Scev* boundS =
        iv->boundResolvesToConst ? getConstant(iv->boundResolvedConst)
        : (iv->boundReg != NO_REG ? getSCEV(iv->boundReg) : nullptr);
    if (!boundS) return ent(false, "no SCEV for the bound");
    ScevPred p;
    switch (static_cast<ContinueCmp>(iv->cmpKind)) {
        case ContinueCmp::Lt: p = ScevPred::SLT; break;
        case ContinueCmp::Le: p = ScevPred::SLE; break;
        case ContinueCmp::Gt: p = ScevPred::SGT; break;
        case ContinueCmp::Ge: p = ScevPred::SGE; break;
        default: return ent(false, "unrecognised continue-compare kind");
    }
    return ent(isKnownPredicate(p, initS, boundS),
               "isKnownPredicate(init <cmp> bound) on the initial value");
}

bool ScalarEvolution::isCountedLoop(LoopInfo* L) {
    if (!L || !singleExitEdge(L)) return false;
    const AffineIV* iv = countedIVFor(L);
    if (iv && iv->step != 0) return true;
    // An EQUALITY-exit loop is counted too, and the termination argument is the
    // one howFarToZero already makes: a unit step visits every value of the
    // type, so it always reaches K under defined wrap. Without this the ordered
    // model alone answers "not counted" for the shape TRE produces
    // (`while (n != 0)`), and a loop whose exit value SCEV just collapsed to a
    // closed form is kept alive and still iterates -- the result unused.
    return howFarToZero(L) != nullptr;
}

bool ScalarEvolution::entryProvesNotEqual(LoopInfo* L, const LoopIV& iv) {
    if (!L || !L->header) return false;
    CFGBlock* pre = nullptr;
    for (CFGBlock* p : L->header->predecessors) {
        if (L->contains(p)) continue;          // a back edge, not the entry
        if (pre) return false;                 // two entries: no single guard
        pre = p;
    }
    if (!pre) return false;
    EqualityBranch g;
    if (!findEqualityBranch(pre, g)) return false;
    // The loop must be reachable ONLY through the not-equal answer. (A guard that
    // enters on `==` is the opposite test and proves nothing about the exit.)
    if (g.notEqualTarget != L->header) return false;
    // Same width: a guard that compares a different number of bytes is testing a
    // different value, however similar the operands read.
    if (g.cmpSize != iv.eqCmpSize) return false;
    // Same K and same tested value, compared through SCEV rather than by vreg, so
    // a copy or an extension between the guard and the loop does not hide the
    // match. Interned nodes give this by pointer equality.
    const Scev* kLoop  = (iv.eqBoundReg != NO_REG) ? getSCEV(iv.eqBoundReg)
                                                   : getConstant(iv.eqBoundConst);
    const Scev* kGuard = (g.rhsReg != NO_REG) ? getSCEV(g.rhsReg)
                                              : getConstant(g.rhsConst);
    if (!kLoop || kLoop != kGuard) return false;
    const Scev* initS = getSCEV(iv.init);
    const Scev* lhsS  = getSCEV(g.lhs);
    return initS && lhsS && initS == lhsS;
}

const Scev* ScalarEvolution::howFarToZero(LoopInfo* L) {
    bool onStepped = false;
    return howFarToZeroInfo(L, onStepped);
}

const Scev* ScalarEvolution::howFarToZeroInfo(LoopInfo* L, bool& outOnStepped) {
    static const bool trHz = kUnrollRecognize.asBool();
    const char* fn = cfg_.function ? cfg_.function->name.c_str() : "?";
    outOnStepped = false;
    auto note = [&](const char* verdict) -> const Scev* {
        if (trHz && cfgDebugFnMatches(fn))
            std::printf("[SCEV-HFZ %s loop@%s] %s\n", fn,
                        blockId(L ? L->header : nullptr).c_str(), verdict);
        return nullptr;
    };
    if (!L || !singleExitEdge(L)) return nullptr;

    std::vector<LoopIV> ivs;
    if (!collectAffineIVs(cfg_, L, ivs)) return note("no affine IV");

    for (const LoopIV& iv : ivs) {
        if (!iv.hasEqExit) continue;
        // A BOTTOM-tested equality exit counts with the SAME formula (see
        // howFarToZero's header), but only for a loop that cannot be entered with
        // init == K -- the one input where the two shapes disagree, and where the
        // bottom-tested loop runs a full wrap of the type. The rotation guard in
        // the preheader is that proof; without it the shape stays Unknown.
        if (iv.eqOnStepped && !entryProvesNotEqual(L, iv)) {
            note("bottom-tested equality exit with no preheader guard proving init != K");
            continue;
        }
        if (iv.step != 1 && iv.step != -1) { note("non-unit step"); continue; }

        const Scev* initS = getSCEV(iv.init);
        const Scev* kS = (iv.eqBoundReg != NO_REG) ? getSCEV(iv.eqBoundReg)
                                                   : getConstant(iv.eqBoundConst);
        if (!initS || !kS) { note("init or K has no SCEV"); continue; }
        // A symbolic K must be loop-invariant or the "distance to K" is meaningless.
        if (iv.eqBoundReg != NO_REG && mentionsLoop(kS, L)) {
            note("K is loop-variant"); continue;
        }

        auto minus = [&](const Scev* a, const Scev* b) {
            return getAdd({ a, getMul({ getConstant(-1), b }, 0, false) }, 0, false);
        };
        // step -1 counts down to K (init - K); step +1 counts up to K (K - init).
        const Scev* diff = (iv.step < 0) ? minus(initS, kS) : minus(kS, initS);

        // Read the difference UNSIGNED in the IV's width -- see the header. A
        // 64-bit IV needs no zext (the value already IS the unsigned count).
        const int w = iv.eqCmpSize;
        const Scev* cnt = (w > 0 && w < 8) ? getExt(ScevKind::ZExt, diff, w) : diff;
        if (!cnt) { note("count not expressible"); continue; }

        outOnStepped = iv.eqOnStepped;
        if (trHz && cfgDebugFnMatches(fn))
            std::printf("[SCEV-HFZ %s loop@%s] v%u step=%lld K=%s width=%d %s -> %s\n",
                        fn, blockId(L->header).c_str(),
                        iv.phiResult.num(), (long long)iv.step,
                        str(kS).c_str(), w,
                        iv.eqOnStepped ? "bottom-tested (guard-proven)" : "top-tested",
                        str(cnt).c_str());
        return cnt;
    }
    return note("no unit-step IV with an equality exit");
}

const Scev* ScalarEvolution::getBackedgeTakenCount(LoopInfo* L) {
    if (!L || !singleExitEdge(L)) return nullptr;
    const AffineIV* iv = countedIVFor(L);
    // Not ordered-counted: it may still be an equality-exit loop, which has an
    // exact count of its own. Tried only as a FALLBACK so an ordered loop's
    // answer is unaffected by this path.
    if (!iv || iv->step == 0) return howFarToZero(L);
    // A compile-time-constant trip is exact AND entry-clamped (getTripCount
    // returns 0 when the loop is not entered) -- use it directly. The symbolic
    // closed forms below are the ASSUMING-ENTERED count (a not-entered ascending
    // loop's raw `bound-init` is negative), so a raw formula would mis-count a
    // constant not-entered loop; getTripCount does not.
    ScevTripCount tc = getTripCount(L);
    if (tc.kind == ScevTripCount::Exact) return getConstant(tc.trip);

    const Scev* initS = getSCEV(iv->ivInit);
    const Scev* boundS =
        iv->boundResolvesToConst ? getConstant(iv->boundResolvedConst)
        : (iv->boundReg != NO_REG ? getSCEV(iv->boundReg) : nullptr);
    if (!boundS) return nullptr;
    // minus(a, b) = a + (-1)*b, via the canonicalizing Add/Mul factories.
    auto minus = [&](const Scev* a, const Scev* b) {
        return getAdd({ a, getMul({ getConstant(-1), b }, /*w*/0, /*sg*/false) }, 0, false);
    };
    auto plus1 = [&](const Scev* x) { return getAdd({ x, getConstant(1) }, 0, false); };
    const int64_t s = iv->step;
    const auto cmp = static_cast<ContinueCmp>(iv->cmpKind);
    // `span` is the (assuming-entered) distance from init to bound in the step's
    // direction; the count is span/|s| with the per-compare rounding:
    //   `<`/`>`  (strict) : ceil(span/|s|)  = (span + |s|-1) /u |s|
    //   `<=`/`>=`         : floor(span/|s|) + 1
    const Scev* span = (s > 0) ? minus(boundS, initS)    // ascending: bound - init
                               : minus(initS, boundS);   // descending: init - bound
    const bool strict = (cmp == ContinueCmp::Lt || cmp == ContinueCmp::Gt);
    const bool inclusive = (cmp == ContinueCmp::Le || cmp == ContinueCmp::Ge);
    // Direction must match the step sign (analyzeAffineIV enforces it, but guard).
    if (s > 0 && !(cmp == ContinueCmp::Lt || cmp == ContinueCmp::Le)) return nullptr;
    if (s < 0 && !(cmp == ContinueCmp::Gt || cmp == ContinueCmp::Ge)) return nullptr;
    const int64_t a = (s > 0) ? s : -s;
    if (a == 1)                                    // unit step: no division
        return strict ? span : plus1(span);
    // Non-unit stride: unsigned divide (ScevKind::UDiv).
    if (strict)   return getUDiv(getAdd({ span, getConstant(a - 1) }, 0, false), getConstant(a));
    if (inclusive) return plus1(getUDiv(span, getConstant(a)));
    return nullptr;
}

// ============================================================================
// Dependence test
// ============================================================================

bool ScalarEvolution::mentionsLoop(const Scev* s, LoopInfo* L) {
    if (!L) return false;
    return scevExprContains(s, [L](const Scev* n) {
        return n->kind == ScevKind::AddRec && n->loop == L;
    });
}

bool ScalarEvolution::isLoopInvariant(const Scev* s, LoopInfo* L) const {
    if (!s || !L) return true;
    // Each node's answer once (it depends on the node alone): on a DAG that shares
    // operands an invariant expression is otherwise searched once per PATH -- every
    // node has to be visited to answer true, so a deep invariant chain would be 2^depth.
    FlatMap<const Scev*, bool> memo;
    std::function<bool(const Scev*)> inv = [&](const Scev* t) -> bool {
        if (auto it = memo.find(t); it != memo.end()) return it->second;
        auto node = [&]() -> bool {
            switch (t->kind) {
                case ScevKind::Constant:
                    return true;
                case ScevKind::Unknown: {
                    CFGBlock* blk = nullptr;
                    int idx = -1;
                    defOf(t->unknownReg, blk, idx);
                    return !blk || !L->contains(blk);   // a param / entry value is defined before any loop
                }
                case ScevKind::AddRec: {
                    if (t->loop == L) return false;
                    // Not defined at L's entry: a recurrence of a loop inside L (or later in L).
                    if (t->loop && L->header && t->loop->header &&
                        DominanceAnalysis::dominates(L->header, t->loop->header))
                        return false;
                    // A recurrence of a loop containing L is one value per iteration of L.
                    if (t->loop && t->loop->contains(L->header)) return true;
                    break;
                }
                default:
                    break;
            }
            if (t->step && !inv(t->step)) return false;
            for (const Scev* op : t->operands)
                if (!inv(op)) return false;
            return true;
        };
        const bool r = node();
        memo[t] = r;
        return r;
    };
    return inv(s);
}

bool ScalarEvolution::affineInLoop(const Scev* s, LoopInfo* L,
                                   int64_t& outStep, const Scev*& outStart) {
    if (!s || !L) return false;
    // Gather the top-level addends (an Add flattens; anything else is a single
    // term). Each term is either the loop's affine part (an AddRec of L with a
    // constant step) or a loop-invariant term (no mention of L). Any other shape
    // -- an AddRec of L with a non-constant step, an AddRec whose start still
    // mentions L, or L buried inside a Mul/ext -- is not decidable affine here.
    // Decompose `c * t` into the affine form, distributing the scale `c` recursively
    // over sums and products. getMul/getAdd do NOT distribute constants (they leave
    // `Mul{c, Add{...}}` / `Mul{c, AddRec}`), so an index like `(i+1)*4` stays
    // `Mul{Add{{0,+,1},1}, 4}` -- the affine structure is buried under one constant
    // multiply. This walk pushes the scale down to the leaves:
    //   c*{a,+,s}<L>  -> step += c*s, start term c*a        (the loop's affine part)
    //   c*Add{...}    -> recurse on each addend, still scaled by c
    //   c*Mul{k, X}   -> recurse on X scaled by c*k          (fold the inner const)
    //   c*(invariant) -> a scaled invariant start term
    // Any leaf that mentions L in a non-affine position (an AddRec of a DIFFERENT
    // loop, or L inside a non-constant product) aborts -> not decidable affine.
    //
    // MEMOIZED PER NODE, as a linear form: a shared subterm is reached once per PATH
    // and must count once per path (`h + h` is 2h), so a visited-once walk would be
    // wrong -- but recomputing it per path is 2^depth for a chain of `(h << 1) + h`
    // links (a 50-link loop index hangs the compile). So each node's form, the
    // step and the start as (term, coefficient) pairs, is computed once and scaled at
    // each use, a term reached twice folding into one coefficient. For a tree, which is
    // ordinary code, every term occurs once.
    struct Lin { bool ok = false; int64_t step = 0; int64_t konst = 0;
                 std::vector<std::pair<const Scev*, int64_t>> terms; };
    FlatMap<const Scev*, Lin> linOf;
    auto addScaled = [](Lin& dst, const Lin& src, int64_t c) {
        dst.step += c * src.step;
        dst.konst += c * src.konst;
        for (const auto& [term, k] : src.terms) {
            auto it = std::find_if(dst.terms.begin(), dst.terms.end(),
                                   [&](const auto& e) { return e.first == term; });
            if (it == dst.terms.end()) dst.terms.push_back({ term, c * k });
            else it->second += c * k;
        }
    };
    std::function<bool(const Scev*, Lin&)> linNode;
    std::function<const Lin&(const Scev*)> lin = [&](const Scev* t) -> const Lin& {
        if (auto it = linOf.find(t); it != linOf.end()) return it->second;
        Lin r;
        r.ok = linNode(t, r);
        return linOf.emplace(t, std::move(r)).first->second;
    };
    // One node's form `r` from its operands' forms; false = not decidable affine.
    linNode = [&](const Scev* t, Lin& r) -> bool {
        // A typed (1-4 byte) Add or Mul that may wrap is its result wrapped into its
        // type, not the exact sum or product of its operands. Invariant in L, it is
        // one opaque term. Varying with L, it is affine only when every varying
        // operand is a recurrence of L AT THE SAME WIDTH: then the node IS that
        // width's recurrence ({0,+,1}/w4 + 1 == {1,+,1}/w4), and its wrap is the
        // recurrence's own, which this function already accepts for the bare IV
        // (the dependence test at -O0, where no trip count bounds `i`). Over a
        // WIDER recurrence the type truncates what the recurrence does not model --
        // matmul's `int` sum of a 64-bit IV -- and that is not affine as exact math.
        if ((t->kind == ScevKind::Add || t->kind == ScevKind::Mul) &&
            t->typeWidth >= 1 && t->typeWidth <= 4 && !cannotWrap(t)) {
            if (!mentionsLoop(t, L)) { r.terms.push_back({ t, 1 }); return true; }
            for (const Scev* o : t->operands)
                if (mentionsLoop(o, L) &&
                    !(o->kind == ScevKind::AddRec && o->loop == L && o->width == t->typeWidth))
                    return false;
            // Same-width recurrence plus invariants: decompose as below.
        }
        if (t->kind == ScevKind::AddRec && t->loop == L) {
            if (!isConstant(t->step)) return false;          // non-constant stride
            if (mentionsLoop(t->operands[0], L)) return false; // MIV: L in the start
            r.step = t->step->constVal;
            r.terms.push_back({ t->operands[0], 1 });
            return true;
        }
        if (t->kind == ScevKind::Add) {
            for (const Scev* sub : t->operands) {
                const Lin& ls = lin(sub);
                if (!ls.ok) return false;
                addScaled(r, ls, 1);
            }
            return true;
        }
        if (t->kind == ScevKind::Mul) {
            int64_t cf = 1;
            const Scev* nonConst = nullptr;
            int nonConstCount = 0;
            for (const Scev* f : t->operands) {
                if (f->kind == ScevKind::Constant) cf *= f->constVal;
                else { nonConst = f; ++nonConstCount; }
            }
            if (nonConstCount == 0) { r.konst = cf; return true; }
            if (nonConstCount == 1) {
                const Lin& ln = lin(nonConst);
                if (!ln.ok) return false;
                addScaled(r, ln, cf);
                return true;
            }
            // >= 2 non-constant factors: a product that mentions L is non-affine.
            if (mentionsLoop(t, L)) return false;
        }
        if (mentionsLoop(t, L)) return false;                // L nested non-affinely
        r.terms.push_back({ t, 1 });
        return true;                                          // an invariant term
    };
    const Lin& top = lin(s);
    if (!top.ok) return false;
    // The start: one addend per term (scaled unless its
    // coefficient is 1), the constants after them.
    std::vector<const Scev*> startTerms;
    for (const auto& [term, k] : top.terms) {
        if (k == 0) continue;
        startTerms.push_back(k == 1 ? term : getMul({ getConstant(k), term }, /*w*/0, /*sg*/false));
    }
    if (top.konst != 0) startTerms.push_back(getConstant(top.konst));
    outStep  = top.step;
    outStart = startTerms.empty() ? getConstant(0)
             : (startTerms.size() == 1 ? startTerms[0]
                                       : getAdd(startTerms, /*w*/0, /*sg*/false));
    return true;
}

bool ScalarEvolution::strideInLoop(const Scev* s, LoopInfo* L, int64_t& outStride) {
    if (!s || !L) return false;
    // Each node's stride in L, unscaled, computed ONCE and scaled at each use: a shared
    // subterm counts once per path to it (affineInLoop's reason), and a walk that
    // recomputed it per path would be 2^depth on a chain of `(h << 1) + h` links. A
    // constant scale is pushed down to the leaves, as affineInLoop does (getMul does not
    // distribute constants). The recursion is bounded by the expression's depth, which
    // is capped at 64.
    FlatMap<const Scev*, std::optional<int64_t>> strideOf;
    std::function<std::optional<int64_t>(const Scev*, int)> walk =
        [&](const Scev* e, int depth) -> std::optional<int64_t> {
        if (!e || depth > 64) return std::nullopt;
        if (auto it = strideOf.find(e); it != strideOf.end()) return it->second;
        auto node = [&]() -> std::optional<int64_t> {
            if (!mentionsLoop(e, L)) return int64_t{0};
            switch (e->kind) {
                case ScevKind::AddRec: {
                    if (e->loop == L) {
                        if (!isConstant(e->step) || mentionsLoop(e->operands[0], L)) return std::nullopt;
                        return e->step->constVal;
                    }
                    // A recurrence of a loop nested in L: its start may move with L, its step may not.
                    if (!e->loop || !e->loop->header || !L->contains(e->loop->header)) return std::nullopt;
                    if (mentionsLoop(e->step, L)) return std::nullopt;
                    return walk(e->operands[0], depth + 1);
                }
                case ScevKind::Add: {
                    // A narrow Add that may wrap is its wrapped value, not the sum of its parts.
                    if (e->typeWidth >= 1 && e->typeWidth <= 4 && !cannotWrap(e)) return std::nullopt;
                    int64_t sum = 0;
                    for (const Scev* o : e->operands) {
                        const std::optional<int64_t> so = walk(o, depth + 1);
                        if (!so) return std::nullopt;
                        sum += *so;
                    }
                    return sum;
                }
                case ScevKind::Mul: {
                    if (e->typeWidth >= 1 && e->typeWidth <= 4 && !cannotWrap(e)) return std::nullopt;
                    int64_t k = 1;
                    const Scev* varying = nullptr;
                    for (const Scev* o : e->operands) {
                        if (isConstant(o)) { k *= o->constVal; continue; }
                        if (varying || !mentionsLoop(o, L)) return std::nullopt;   // a symbolic coefficient
                        varying = o;
                    }
                    if (!varying) return std::nullopt;
                    const std::optional<int64_t> sv = walk(varying, depth + 1);
                    if (!sv) return std::nullopt;
                    return k * *sv;
                }
                case ScevKind::SExt: case ScevKind::ZExt:
                    // An extension is the identity on a value that cannot wrap its narrow type.
                    if (!cannotWrap(e->operands[0])) return std::nullopt;
                    return walk(e->operands[0], depth + 1);
                case ScevKind::Constant: case ScevKind::Unknown: case ScevKind::Trunc:
                case ScevKind::UDiv: case ScevKind::And: case ScevKind::Xor: case ScevKind::Sar:
                case ScevKind::Load:
                    return std::nullopt;
            }
            return std::nullopt;
        };
        const std::optional<int64_t> r = node();
        strideOf[e] = r;
        return r;
    };
    const std::optional<int64_t> stride = walk(s, 0);
    if (!stride) return false;
    outStride = *stride;
    return true;
}

bool ScalarEvolution::isLinearIn(const Scev* s, LoopInfo* X) {
    if (isLoopInvariant(s, X)) return true;
    switch (s->kind) {
    case ScevKind::Add:
        if (s->typeWidth != 0) return false;
        for (const Scev* o : s->operands)
            if (!isLinearIn(o, X)) return false;
        return true;
    case ScevKind::Mul: {
        if (s->typeWidth != 0) return false;
        int varying = 0;
        for (const Scev* o : s->operands) {
            if (isLoopInvariant(o, X)) continue;
            if (++varying > 1 || !isLinearIn(o, X)) return false;
        }
        return true;
    }
    case ScevKind::AddRec: {
        if (s->width != 8 || !isLoopInvariant(s->operands[0], X) || !isLoopInvariant(s->step, X)) return false;
        if (s->loop == X) return true;
        // A loop nested in X, restarting from the same start each X iteration: at a given
        // iteration of its own it has one value whatever X's, so it adds nothing to the step in X.
        for (const LoopInfo* Y = s->loop ? s->loop->parent : nullptr; Y; Y = Y->parent)
            if (Y == X) return true;
        return false;
    }
    default:
        return false;
    }
}

const Scev* ScalarEvolution::getMinus(const Scev* a, const Scev* b) {
    return getAdd2(a, getMul2(getConstant(-1), b, 0, false), 0, false);
}

const Scev* ScalarEvolution::stepIn(const Scev* s, LoopInfo* X) {
    if (!isLinearIn(s, X)) return nullptr;
    const Scev* s0 = atIteration(s, X, getConstant(0));
    const Scev* s1 = s0 ? atIteration(s, X, getConstant(1)) : nullptr;
    return s1 ? getMinus(s1, s0) : nullptr;
}

const Scev* ScalarEvolution::atIteration(const Scev* s, LoopInfo* X, const Scev* t) {
    return rebuild(s, [&](const Scev* e) { return mentionsLoop(e, X); },
                   [&](const Scev* e, const ScevSelf& self) -> std::optional<const Scev*> {
                       if (e->kind != ScevKind::AddRec || e->loop != X) return std::nullopt;
                       const Scev* a = self(e->operands[0]);
                       const Scev* st = self(e->step);
                       if (!a || !st) return nullptr;
                       const int w = e->width < 8 ? e->width : 0;
                       return getAdd({a, getMul({st, t}, w, true)}, w, true);
                   });
}

const Scev* ScalarEvolution::substituteUnknown(const Scev* s, VReg v, int64_t c) {
    return substituteUnknown(s, v, getConstant(c));
}

const Scev* ScalarEvolution::substituteUnknown(const Scev* s, VReg v, const Scev* with) {
    auto isV = [v](const Scev* n) { return n->kind == ScevKind::Unknown && n->unknownReg == v; };
    return rebuild(s, [&](const Scev* e) { return scevExprContains(e, isV); },
                   [&](const Scev* e, const ScevSelf&) -> std::optional<const Scev*> {
                       if (isV(e)) return with;
                       return std::nullopt;
                   });
}

const Scev* ScalarEvolution::rebuild(const Scev* s, const std::function<bool(const Scev*)>& touched,
                                     const std::function<std::optional<const Scev*>(const Scev*, const ScevSelf&)>& leaf) {
    FlatMap<const Scev*, const Scev*> memo;
    std::function<const Scev*(const Scev*, int)> sub = [&](const Scev* e, int depth) -> const Scev* {
        if (!e || depth > 64) return nullptr;
        if (!touched(e)) return e;
        if (auto it = memo.find(e); it != memo.end()) return it->second;
        const ScevSelf self = [&](const Scev* o) { return sub(o, depth + 1); };
        if (const std::optional<const Scev*> rep = leaf(e, self)) {
            memo.emplace(e, *rep);
            return *rep;
        }
        const Scev* r = nullptr;
        switch (e->kind) {
            case ScevKind::AddRec: {
                const Scev* a = sub(e->operands[0], depth + 1);
                const Scev* st = sub(e->step, depth + 1);
                if (!a || !st) return nullptr;
                r = getAddRec(a, st, e->loop, e->width, e->noWrap, e->sign);
                break;
            }
            case ScevKind::Add: case ScevKind::Mul: {
                std::vector<const Scev*> ops;
                for (const Scev* o : e->operands) {
                    const Scev* so = sub(o, depth + 1);
                    if (!so) return nullptr;
                    ops.push_back(so);
                }
                r = e->kind == ScevKind::Add ? getAdd(ops, e->typeWidth, e->typeSigned)
                                             : getMul(ops, e->typeWidth, e->typeSigned);
                break;
            }
            case ScevKind::SExt: case ScevKind::ZExt: case ScevKind::Trunc: {
                const Scev* so = sub(e->operands[0], depth + 1);
                if (!so) return nullptr;
                r = getExt(e->kind, so, e->width);
                break;
            }
            case ScevKind::UDiv: case ScevKind::And: case ScevKind::Xor: case ScevKind::Sar: {
                const Scev* a = sub(e->operands[0], depth + 1);
                const Scev* b = sub(e->operands[1], depth + 1);
                if (!a || !b) return nullptr;
                r = e->kind == ScevKind::UDiv ? getUDiv(a, b)
                  : e->kind == ScevKind::And  ? getAnd(a, b)
                  : e->kind == ScevKind::Xor  ? getXor(a, b)
                                              : getSar(a, b);
                break;
            }
            case ScevKind::Constant: case ScevKind::Unknown:
                r = e;
                break;
            case ScevKind::Load:
                // A load at a moved address reads some other memory: no value to give.
                return nullptr;
        }
        memo.emplace(e, r);
        return r;
    };
    return sub(s, 0);
}

ScalarEvolution::ScevDependence
ScalarEvolution::testDependence(const Scev* addrA, const Scev* addrB, LoopInfo* L) {
    ScevDependence r;   // default { Unknown, false, 0 }
    if (!addrA || !addrB || !L) return r;

    int64_t stepA = 0, stepB = 0;
    const Scev *startA = nullptr, *startB = nullptr;
    if (!affineInLoop(addrA, L, stepA, startA)) return r;   // non-affine -> Unknown
    if (!affineInLoop(addrB, L, stepB, startB)) return r;

    // The collision equation is startA + stepA*i == startB + stepB*i' for integers
    // 0 <= i,i' < N. It is decidable here only when the START difference is a
    // compile-time constant. getAdd combines constants but does NOT collect like
    // terms, so `startB - startA` would leave `base + (-1)*base` uncancelled;
    // instead split each start into (const, symbolic-rest) and require the symbolic
    // remainders to be the SAME interned node (provably-equal base). Different
    // remainders => the bases may or may not alias => Unknown (unsafe).
    auto splitConst = [&](const Scev* s, int64_t& c, const Scev*& rest) {
        c = 0;
        if (s->kind == ScevKind::Constant) { c = s->constVal; rest = getConstant(0); return; }
        if (s->kind == ScevKind::Add) {
            std::vector<const Scev*> nonConst;
            for (const Scev* op : s->operands) {
                if (op->kind == ScevKind::Constant) c += op->constVal;
                else nonConst.push_back(op);
            }
            rest = nonConst.empty() ? getConstant(0)
                 : (nonConst.size() == 1 ? nonConst[0]
                                         : getAdd(nonConst, /*w*/0, /*sg*/false));
            return;
        }
        rest = s;
    };
    int64_t cA = 0, cB = 0;
    const Scev *restA = nullptr, *restB = nullptr;
    splitConst(startA, cA, restA);
    splitConst(startB, cB, restB);
    if (restA != restB) return r;          // bases not provably equal -> Unknown
    const int64_t delta = cB - cA;         // startB - startA (a compile-time const)

    // ZIV: both accesses loop-invariant in L. They alias iff delta == 0 (the same
    // fixed address every iteration -- a loop-independent dependence).
    if (stepA == 0 && stepB == 0) {
        r.distanceKnown = true; r.distance = 0;
        r.kind = (delta != 0) ? ScevDepKind::Independent : ScevDepKind::LoopCarried;
        return r;
    }

    // Strong SIV: equal (nonzero) step. s*(i - i') == delta, so a solution exists
    // iff s | delta; the dependence distance is |delta/s| iterations.
    if (stepA == stepB) {
        const int64_t s = stepA;           // != 0 here
        if (delta % s != 0) { r.kind = ScevDepKind::Independent; return r; }
        const int64_t d = delta / s;
        r.kind = ScevDepKind::LoopCarried; // d==0 = loop-independent (same iteration)
        r.distanceKnown = true; r.distance = (d < 0) ? -d : d;
        return r;
    }

    // Weak SIV (different nonzero steps): the GCD test. stepA*i - stepB*i' == delta
    // has an integer solution iff gcd(|stepA|,|stepB|) divides delta. If not, the
    // accesses are independent; if so, a real but variable-distance dependence.
    const int64_t ga = stepA < 0 ? -stepA : stepA;
    const int64_t gb = stepB < 0 ? -stepB : stepB;
    int64_t x = ga, y = gb;
    while (y != 0) { int64_t t = x % y; x = y; y = t; }   // gcd(ga, gb)
    const int64_t g = x;
    if (g != 0 && (delta % g != 0)) { r.kind = ScevDepKind::Independent; return r; }
    r.kind = ScevDepKind::LoopCarried;    // divisible: dependent, distance not fixed
    r.distanceKnown = false;
    return r;
}

ScalarEvolution::ScevVecSafety
ScalarEvolution::dependenceSafeToVectorize(LoopInfo* L, int vf) {
    ScevVecSafety res;
    if (!L || vf < 2) { res.safe = (vf < 2); return res; }  // vf<2 = scalar (trivially safe)

    // Gather every memory access in the loop with its address SCEV + store flag.
    struct Access { const Scev* addr; bool isStore; std::string label; };
    std::vector<Access> accs;
    for (CFGBlock* B : L->blocks) {
        if (!B || !B->reachable || !B->irBlock) continue;
        for (const Instruction& in : B->irBlock->instructions) {
            // accessesMemory, not `isMemLoad || isMemStore` -- see getAccessAddr.
            // A fused load-op (`add eax, [mem]`, base in rs2) reads memory while
            // answering false to both. Omitting it is a SOUNDNESS gap, not a missed
            // optimization: the hazard loop below only inspects pairs involving a
            // store, so an invisible READ paired with a visible store would never be
            // tested, and the loop could be declared safe to vectorize.
            const bool st = isMemStore(in.op);
            const bool ld = !st && accessesMemory(in.op);
            if (!ld && !st) continue;
            const Scev* a = getAccessAddr(in);
            accs.push_back({ a, st, (st ? "store " : "load ") + str(a) });
        }
    }

    // Every pair that involves at least one STORE is a potential hazard (read/read
    // pairs never conflict). Unsafe if any such pair is undecidable, or carries a
    // dependence at distance in [1, vf-1] (it would cross a vector group).
    for (size_t i = 0; i < accs.size(); ++i) {
        for (size_t j = i; j < accs.size(); ++j) {
            if (i == j) {                                   // self-pair: only a store
                if (!accs[i].isStore) continue;             //   read-vs-itself: no hazard
            } else if (!accs[i].isStore && !accs[j].isStore) {
                continue;                                    // two distinct reads: no hazard
            }
            ScevDependence d = testDependence(accs[i].addr, accs[j].addr, L);
            bool ok;
            if (d.kind == ScevDepKind::Independent)      ok = true;
            else if (d.kind == ScevDepKind::LoopCarried) ok = d.distanceKnown && (d.distance == 0 || d.distance >= vf);
            else                                          ok = false;   // Unknown -> unsafe
            if (!ok) {
                res.safe = false;
                res.offender = accs[i].label + " vs " + accs[j].label;
                return res;
            }
        }
    }
    res.safe = true;
    return res;
}

const Scev* ScalarEvolution::getAccessAddr(const Instruction& mem) {
    // accessesMemory, NOT `isMemLoad || isMemStore`. Those two cover base
    // positions Rs1 and Rd; the ARITH_RM read-modify-write family keeps its base
    // in rs2 and answers false to both, so a FUSED LOAD-OP would return null --
    // while the body below reads base and index through InstrAccess and handles
    // them correctly. LSR collects its uses by this predicate, so a load that
    // foldLoadIntoAlu fused into its consumer would go invisible to strength
    // reduction.
    if (!accessesMemory(mem.op))
        return nullptr;
    // A SLOT-FORM access carries a packed frame-slot ID in `disp`, not a
    // displacement, and has no base register until FrameFinalize (frame_slot.h).
    // Its address is therefore not expressible here -- there is no VReg to hang an
    // Unknown on for the slot base -- and pretending the ID is a displacement is
    // how the ID would end up baked into a rewritten address. Report it unmodelled and
    // let the caller skip the access; every caller already handles null (LSR's
    // collectLsrUses drops the use). Same contract as the LEA_R case in build().
    const MemOperand addr = memOperand(mem);
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (!r) return nullptr;
    // base + scale*index + disp, as a 64-bit address expression (no type clamp).
    // Mirrors the LEA_R case in build(), and never touches the loaded/stored value.
    const Scev* s = (r->base != NO_REG) ? getSCEV(r->base) : getConstant(0);
    if (r->index != NO_REG) {
        const Scev* idx = getSCEV(r->index);
        const int sc = r->scale ? r->scale : 1;
        if (sc != 1) idx = getMul({ idx, getConstant(sc) }, /*w*/0, /*sg*/false);
        s = getAdd({ s, idx }, /*w*/0, /*sg*/false);
    }
    if (r->disp != 0) s = getAdd({ s, getConstant(r->disp) }, /*w*/0, /*sg*/false);
    return s;
}

// ============================================================================
// Printing
// ============================================================================

std::string ScalarEvolution::str(const Scev* s) const {
    if (!s) return "<null>";
    switch (s->kind) {
        case ScevKind::Constant: return std::to_string(s->constVal);
        case ScevKind::Unknown:  return "v" + std::to_string(s->unknownReg.num());
        case ScevKind::Add: {
            std::string r = "(";
            for (size_t i = 0; i < s->operands.size(); ++i)
                r += (i ? " + " : "") + str(s->operands[i]);
            return r + ")";
        }
        case ScevKind::Mul: {
            std::string r = "(";
            for (size_t i = 0; i < s->operands.size(); ++i)
                r += (i ? " * " : "") + str(s->operands[i]);
            return r + ")";
        }
        case ScevKind::AddRec: {
            // `blockId` (cfg.h), not a bare label -- see the hazard documented
            // there. WIDTH too: getAdd's same-loop merge refuses on a width
            // mismatch, so a sum can look mergeable while the merge was declined
            // for a reason the rendering does not show.
            const std::string h = (s->loop && s->loop->header)
                                  ? blockId(s->loop->header) : std::string("?");
            // Order is load-bearing: the no-wrap marker stays adjacent to the
            // loop it qualifies (`<hdr#4>nw`), width last. test_scev anchors on
            // ">nw", and it is the right anchor -- a flag about the recurrence
            // belongs beside the recurrence, not after an unrelated width.
            return "{" + str(s->operands.empty() ? nullptr : s->operands[0]) +
                   ",+," + str(s->step) + "}<" + h + ">" +
                   (s->noWrap ? "nw" : "") + "/w" + std::to_string(s->width);
        }
        case ScevKind::SExt:
            return "(sext." + std::to_string(s->width) + " " + str(s->operands[0]) + ")";
        case ScevKind::ZExt:
            return "(zext." + std::to_string(s->width) + " " + str(s->operands[0]) + ")";
        case ScevKind::Trunc:
            return "(trunc." + std::to_string(s->width) + " " + str(s->operands[0]) + ")";
        case ScevKind::UDiv:
            return "(" + str(s->operands.size() > 0 ? s->operands[0] : nullptr) + " /u " +
                   str(s->operands.size() > 1 ? s->operands[1] : nullptr) + ")";
        case ScevKind::And:
            return "(" + str(s->operands.size() > 0 ? s->operands[0] : nullptr) + " & " +
                   str(s->operands.size() > 1 ? s->operands[1] : nullptr) + ")";
        case ScevKind::Xor:
            return "(" + str(s->operands.size() > 0 ? s->operands[0] : nullptr) + " ^ " +
                   str(s->operands.size() > 1 ? s->operands[1] : nullptr) + ")";
        case ScevKind::Sar:
            return "(" + str(s->operands.size() > 0 ? s->operands[0] : nullptr) + " >> " +
                   str(s->operands.size() > 1 ? s->operands[1] : nullptr) + ")";
        case ScevKind::Load:
            return "load." + std::to_string(s->width) + "[" +
                   (s->slot ? "slot" + std::to_string(s->slot) + " + " + std::to_string(s->constVal)
                            : str(s->operands.empty() ? nullptr : s->operands[0])) + "]";
    }
    return "?";
}

void ScalarEvolution::dump(std::string& out) {
    std::ostringstream os;
    for (auto& blk : cfg_.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (const auto& in : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            const Scev* s = getSCEV(d);
            if (s->kind == ScevKind::Unknown) continue;   // only interesting ones
            os << "  v" << d.num() << " = " << str(s) << "\n";
        }
    }
    out += os.str();
}
