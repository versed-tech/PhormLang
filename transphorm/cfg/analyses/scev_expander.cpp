#include <transphorm/cfg/analyses/scev_expander.h>

#include <inphorm/vreg_map.h>

#include <transphorm/ir_access.h>                 // InstrAccess::getDef
#include <transphorm/ir_instruction.h>         // Instr::*, FLAG_SIGNED
#include <transphorm/op_registry.h>            // OpRegistry::PHI
#include <transphorm/phorm_flags.h>            // kScevRematRoots

#include <transphorm/cfg/analyses/dominance.h>                    // DominanceAnalysis::dominates
#include <transphorm/cfg/analyses/loops.h>                        // LoopInfo
#include <transphorm/cfg/cfg_debug.h>                 // CFG_DEBUG_PRINT
#include <transphorm/cfg/transforms/loop_invariance.h> // loopEntryPred
#include <transphorm/cfg/transforms/remat.h>          // isRematRootInstr

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

extern Flag kScevReuseFullExt;    // phorm_flags.cpp; read only here
extern Flag kScevMulSplitConst;   // phorm_flags.cpp; read only here

ScevExpander::ScevExpander(CFG& cfg, ScalarEvolution& sev, AnalysisManager& am)
    : cfg_(cfg), sev_(sev), am_(am), minter_(cfg) {
    am_.getResult<DominanceAnalysis>(cfg_);   // populate block dominance for reuse

    // Reuse map + def-block map over every existing def (strict SSA: one def each).
    for (auto& blk : cfg_.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (auto& I : blk->irBlock->instructions) {
            VReg d = InstrAccess::getDef(I);
            if (d == NO_REG) continue;
            defBlk_[d] = blk.get();
            if (isRematRootInstr(I)) rematRoots_.emplace(d, I);
            const Scev* s = sev_.getSCEV(d);
            // Unknown is the vreg itself (handled directly); no reuse entry needed.
            // Nor a typed (1-4 byte) Add/Mul: its def is the sized op itself, whose
            // register holds the value in its low bytes only (a 32-bit add zeroes the
            // rest), while the node denotes the value extended from its type. Reused
            // as one, a `lo + len` becomes an LSR exit bound 2^34 bytes out for a
            // negative lo (unroll_countdown_selftest); expand builds and wraps it.
            //
            // EXCEPT an extension into a full 8-byte register: getExt hands back the typed
            // node itself only when its proven range already fits the source width (the
            // identity fold), so the register holds exactly the node's value, extended.
            // Refusing it re-derived `n*i` (imul + movsxd) in each preheader of a loop where
            // LoopVersion had already widened it (tiled_unroll4: two imuls a k step, each
            // destroying an input the k latch then reloads).
            static const bool reuseFullExt = kScevReuseFullExt.asBool();
            const bool fullWidthExt = reuseFullExt && I.op == Op::MOVX_RR && d.bytes() == 8;
            const bool narrowDef = s && (s->kind == ScevKind::Add || s->kind == ScevKind::Mul) &&
                                   s->typeWidth >= 1 && s->typeWidth <= 4 && !fullWidthExt;
            if (s && s->kind != ScevKind::Unknown && !narrowDef)
                existing_[s].push_back({ d, blk.get() });
        }
    }
}

// Records class 8 EXPLICITLY rather than leaving the entry absent. Every value
// this expander materializes is built by an ADD_RI / ADD_RR / IMUL_RR / MOV_RI
// emitted with no `size` field, i.e. at the full 64-bit width, so the value
// really does occupy the whole register. Inheriting a narrow class from, say, a
// 4-byte induction variable would be actively WRONG: the recurrence this builds
// is 8-byte arithmetic regardless of the IV it was derived from.
//
// Stamping it explicitly (instead of relying on absent-means-8 in SpillLower)
// is what makes "vreg has no class" mean "a pass forgot to carry one" and
// nothing else -- the SpillClass probe's miss counter is then a real regression
// signal rather than one drowned out by SCEV's mints.
VReg ScevExpander::mint() {
    const VReg v = minter_.mint(8, /*isSigned=*/false);
    ++emitted_;
    return v;
}

VReg ScevExpander::mintVector(uint8_t bytes) {
    const VReg v = minter_.mintVector(bytes);
    ++emitted_;
    return v;
}

VReg ScevExpander::mintMask() {
    const VReg v = minter_.mintMask();
    ++emitted_;
    return v;
}

VReg ScevExpander::mintLike(VReg src) {
    const VReg v = minter_.mintLike(src);
    ++emitted_;
    return v;
}

// Insert `insn` just before `blk`'s terminator run, and before any flag-setting
// CMP/TEST that feeds a trailing Jcc (so an emitted ADD never clobbers the flags
// the Jcc reads). Successive emits into one block stack in order (each new insn
// lands just before the terminators, after the previously inserted one).
bool ScevExpander::canExpand(const Scev* s, CFGBlock* at) {
    dryRun_ = true;
    dryMemo_.clear();
    const VReg r = expand(s, at);
    dryRun_ = false;
    dryMemo_.clear();
    return r != NO_REG;
}

void ScevExpander::emit(CFGBlock* blk, const Instruction& insn) {
    if (dryRun_) return;
    auto& ins = blk->irBlock->instructions;
    // The EARLIEST terminator, not the trailing run: a latch whose tail is
    // `Jcc header ; <drops> ; jmp exit` leaves control at the Jcc, so a step
    // inserted after it never runs on the back edge and the IV stops advancing
    // (an array cursor's `add rax, 16` past the back edge makes the second
    // iteration re-read the first element).
    size_t p = InstrAccess::firstTerminatorPos(ins);
    // Skip back over the whole trailing compare run, via the shared predicate
    // rather than a hand-listed set, which would miss the memory-operand form:
    // a loop bounded by a module global compares `cmp i, [global]` (CMP_RM), and
    // a step landing between that and the Jcc clobbers CF. `while`, not `if`, because
    // inserting EARLIER is always flag-safe here -- a compare defines no
    // register, so skipping one can never move us above a value we depend on.
    while (p > 0 && isBranchCompare(ins[p - 1].op)) --p;
    ins.insert(ins.begin() + p, insn);
    noteConsumerWrite(blk, insn);
}

void ScevExpander::noteConsumerWrite(CFGBlock* blk, const Instruction& insn) {
    noteWritten(blk);
    // Recorded, or availableAt reads the new def as a param that dominates all.
    const VReg d = InstrAccess::getDef(insn);
    if (d != NO_REG) defBlk_[d] = blk;
}

CFGBlock* ScevExpander::defBlockOf(VReg v) const {
    auto it = defBlk_.find(v);
    return it == defBlk_.end() ? nullptr : it->second;
}

CFGBlock* ScevExpander::latchOf(LoopInfo* L) const {
    if (!L || L->backEdgeSources.size() != 1) return nullptr;   // rotated form only
    return L->backEdgeSources[0];
}

VReg ScevExpander::reuseFor(const Scev* s, CFGBlock* at) const {
    return reuseIn(s, at, InsertedReuse::None);
}

VReg ScevExpander::reuseIn(const Scev* s, CFGBlock* at, InsertedReuse inserted) const {
    auto pick = [&](const std::vector<DefLoc>& locs, bool dominating) -> VReg {
        for (const DefLoc& d : locs)
            if (d.blk == at || (dominating && DominanceAnalysis::dominates(d.blk, at) && !inPassedLoop(d.blk, at)))
                return d.v;
        return NO_REG;
    };
    if (auto it = existing_.find(s); it != existing_.end())
        if (VReg r = pick(it->second, true); r != NO_REG) return r;
    if (inserted == InsertedReuse::None) return NO_REG;
    if (auto it = inserted_.find(s); it != inserted_.end())
        return pick(it->second, inserted == InsertedReuse::Dominating);
    return NO_REG;
}

void ScevExpander::forget(const VRegSet& dead) {
    if (dead.empty()) return;
    for (auto* defs : { &existing_, &inserted_ })
        for (auto& [s, locs] : *defs)
            std::erase_if(locs, [&](const DefLoc& d) { return dead.count(d.v) != 0; });
    eraseIf(madeRec_, [&](const auto& e) { return dead.count(e.second) != 0; });
    for (VReg v : dead) defBlk_[v] = nullptr;   // defined nowhere now: available nowhere
}

void ScevExpander::reuseNothingFromPassedLoops() {
    passedLoops_ = true;
    for (const auto& L : cfg_.loops)
        for (const CFGBlock* b : L->blocks) {
            const LoopInfo*& in = innermost_[b];
            if (!in || L->blocks.size() < in->blocks.size()) in = L.get();
        }
}

// Whether `def` is in a loop that `at` is outside of: its innermost loop then is one.
bool ScevExpander::inPassedLoop(const CFGBlock* def, CFGBlock* at) const {
    if (!passedLoops_) return false;
    const auto it = innermost_.find(def);
    return it != innermost_.end() && !it->second->contains(at);
}

// See the header for why operator strength reduction cannot use expand's rule.
VReg ScevExpander::expandRecurrenceFresh(const Scev* s, CFGBlock* at, LoopInfo* L) {
    if (!s || s->kind != ScevKind::AddRec) return expand(s, at);

    // A recurrence THIS expander already built is a genuine phi + latch add.
    if (auto it = madeRec_.find(s); it != madeRec_.end()) return it->second;

    auto ex = existing_.find(s);
    if (ex != existing_.end()) {
        for (const DefLoc& d : ex->second) {
            if (!(d.blk == at || DominanceAnalysis::dominates(d.blk, at))) continue;
            // Outside the loop: computed once, so using it costs nothing here.
            if (!L || !L->contains(d.blk)) return d.v;
            // Inside the loop only an existing PHI is free -- it is already an
            // induction variable. Any other in-loop def is the per-iteration
            // computation this transform exists to remove.
            if (!d.blk->irBlock) continue;
            for (const auto& I : d.blk->irBlock->instructions) {
                if (InstrAccess::getDef(I) != d.v) continue;
                if (I.op == OpRegistry::PHI) return d.v;
                break;                      // found its def, and it is not a phi
            }
        }
    }
    ++depth_;   // its start and step are parts of this request, not requests of their own
    const VReg r = expandAddRec(s, at);
    --depth_;
    return r;
}

bool ScevExpander::availableAt(VReg v, CFGBlock* at) const {
    if (v == NO_REG || !at) return false;
    if (!x64::isVirtualReg(v)) return true;              // physreg: not SSA-tracked here
    auto it = defBlk_.find(v);
    if (it == defBlk_.end()) return true;           // param / entry value: dominates all
    return it->second && (it->second == at || DominanceAnalysis::dominates(it->second, at));
}

// x86 ADD/SUB/IMUL take a SIGN-EXTENDED imm32: a wider constant goes in a register (the
// encoder refuses it): an IV of step 2^32 emitted as `add r13, 4294967296` encodes as
// `add r13, 0`. `-c` is taken only where it fits too -- INT32_MIN negates to 2^31.
VReg ScevExpander::emitAddConst(CFGBlock* blk, VReg base, int64_t c) {
    if (c == 0) return base;
    VReg r = mint();
    if (c > 0 && fitsSigned(c, 4)) {
        emit(blk, Instr::add_ri(r, base, c));
    } else if (c < 0 && c != INT64_MIN && fitsSigned(-c, 4)) {
        emit(blk, Instr::sub_ri(r, base, -c));
    } else {
        VReg k = mint();
        emit(blk, Instr::mov_ri(k, c));
        emit(blk, Instr::add_rr(r, base, k));
    }
    return r;
}

// A Mul whose constant factor is negative: `(-42 * v)`. LLVM's
// SCEV::isNonConstantNegative, with the factor taken over every constant operand.
// INT64_MIN is excluded: it negates to itself.
static bool isNonConstantNegative(const Scev* s) {
    if (!s || s->kind != ScevKind::Mul) return false;
    int64_t c = 1;
    bool any = false;
    for (const Scev* op : s->operands)
        if (op->kind == ScevKind::Constant) { c *= op->constVal; any = true; }
    return any && c < 0 && c != INT64_MIN;
}

// `r` extended from its low `width` bytes: movsx / movzx.
VReg ScevExpander::emitExtend(CFGBlock* at, VReg r, int width, bool sgn) {
    VReg m = mint();
    Instruction i{Op::MOVX_RR};
    i.rd = m; i.rs1 = r; i.size = static_cast<uint8_t>(width);
    if (sgn) i.setFlag(FLAG_SIGNED);
    emit(at, i);
    return m;
}

// A typed (1-4 byte) Add or Mul denotes its result wrapped into its type; the
// arithmetic above is 64-bit, so a node that may wrap gets the type's extension.
VReg ScevExpander::wrapToType(const Scev* s, CFGBlock* at, VReg r) {
    if (r == NO_REG || sev_.cannotWrap(s)) return r;
    CFG_DEBUG_PRINT("ScevMat", "  wrap v%d to its type: %s w=%d %s\n", (int)r.num(),
                    sev_.str(s).c_str(), s->typeWidth, s->typeSigned ? "signed" : "unsigned");
    return emitExtend(at, r, s->typeWidth, s->typeSigned);
}

VReg ScevExpander::expand(const Scev* s, CFGBlock* at) {
    if (!s || !at || !at->irBlock) return NO_REG;

    // Reuse a dominating computation, existing or expanded earlier (the cost gate).
    // A value this expander emitted is reused in the SAME block (LLVM keys
    // InsertedExpressions by expression and insertion point): that is what keeps a
    // DAG's shared subterms from being expanded once per path. Reused from a
    // dominating block, it would stretch a value computed outside a loop across it --
    // one more value live there, which at full pressure is a reload per iteration
    // (matmul tiled's per-(i,k) setup: +9.5%). Only LSR's formula requests reuse by
    // dominance, the sharing that path is built on.
    const InsertedReuse reuse = depth_ == 0 && shared_ ? InsertedReuse::Dominating
                                                       : InsertedReuse::SameBlock;
    if (VReg r = reuseIn(s, at, reuse); r != NO_REG) return r;
    if (dryRun_) {
        const auto key = std::make_pair(s, at);
        if (auto it = dryMemo_.find(key); it != dryMemo_.end()) return it->second;
        ++depth_;
        const VReg r = expandNode(s, at);
        --depth_;
        dryMemo_[key] = r;
        return r;
    }
    ++depth_;
    const VReg r = expandNode(s, at);
    --depth_;
    // An Unknown is its own vreg and a recurrence is in madeRec_: neither is emitted here.
    if (r != NO_REG && s->kind != ScevKind::Unknown && s->kind != ScevKind::AddRec) {
        auto& sites = inserted_[s];
        sites.push_back({ r, at });
        // Two expansions of one value are visible only by printing what was built
        // where. The node pointer and width are printed, not just the text: two
        // nodes can print alike and still differ (an Add's typeWidth is part of its
        // key but not of its rendering), and then reuse cannot match them.
        CFG_DEBUG_PRINT("ScevExpander", "  expand v%d = %s  w=%d node=%p at %s\n", (int)r.num(),
                        sev_.str(s).c_str(), s->typeWidth, (const void*)s, blockId(at).c_str());
        if (sites.size() > 1)
            for (const DefLoc& d : sites)
                CFG_DEBUG_PRINT("ScevExpander", "      also expanded as v%d in %s (dominates here: %s)\n",
                                (int)d.v.num(), blockId(d.blk).c_str(),
                                DominanceAnalysis::dominates(d.blk, at) ? "yes" : "NO");
    }
    return r;
}

VReg ScevExpander::expandShared(const Scev* s, CFGBlock* at) {
    shared_ = true;
    const VReg r = expand(s, at);
    shared_ = false;
    return r;
}

VReg ScevExpander::expandNode(const Scev* s, CFGBlock* at) {
    switch (s->kind) {
        case ScevKind::Constant: {
            VReg r = mint();
            emit(at, Instr::mov_ri(r, s->constVal));
            return r;
        }
        case ScevKind::Unknown: {
            VReg v = s->unknownReg;
            if (v == NO_REG) return NO_REG;
            auto it = defBlk_.find(v);
            if (it == defBlk_.end()) return v;                 // param / entry: dominates all
            if (it->second && (it->second == at || DominanceAnalysis::dominates(it->second, at)))
                return v;
            static const bool remat = kScevRematRoots.asBool();
            auto g = rematRoots_.find(v);
            if (!remat || g == rematRoots_.end()) return NO_REG;
            VReg r = mint();
            Instruction copy = g->second;
            copy.rd = r;
            emit(at, copy);
            return r;
        }
        case ScevKind::Add: {
            // A negative-coefficient operand is subtracted after the others, as its
            // negation -- LLVM's visitAddExpr. Expanded in place it costs a
            // multiply by the negative constant and an add (`imul r, r, -1 ; add`).
            VReg acc = NO_REG; int64_t c = 0;
            std::vector<const Scev*> negatives;
            for (const Scev* op : s->operands) {
                if (op->kind == ScevKind::Constant) { c += op->constVal; continue; }
                // Negating is exact only for an operand that cannot wrap: a wrapped
                // -2^31 negates to +2^31 at 64 bits, not back into its type.
                if (isNonConstantNegative(op) && sev_.cannotWrap(op)) {
                    negatives.push_back(op);
                    continue;
                }
                VReg r = expand(op, at);
                if (r == NO_REG) return NO_REG;
                if (acc == NO_REG) acc = r;
                else { VReg m = mint(); emit(at, Instr::add_rr(m, acc, r)); acc = m; }
            }
            for (const Scev* op : negatives) {
                if (acc == NO_REG) {
                    acc = expand(op, at);
                    if (acc == NO_REG) return NO_REG;
                    continue;
                }
                const Scev* pos = sev_.getMul({ sev_.getConstant(-1), op }, op->typeWidth, op->typeSigned);
                VReg r = expand(pos, at);
                if (r == NO_REG) return NO_REG;
                VReg m = mint(); emit(at, Instr::sub_rr(m, acc, r)); acc = m;
            }
            if (acc == NO_REG) { VReg r = mint(); emit(at, Instr::mov_ri(r, c)); return r; }
            return wrapToType(s, at, emitAddConst(at, acc, c));
        }
        case ScevKind::Mul: {
            VReg acc = NO_REG; int64_t c = 1;
            std::vector<const Scev*> factors;
            for (const Scev* op : s->operands) {
                if (op->kind == ScevKind::Constant) c *= op->constVal;
                else factors.push_back(op);
            }
            static const bool splitConst = kScevMulSplitConst.asBool();
            if (splitConst && c != 1 && factors.size() >= 2) {
                // The product WITHOUT its constant as a node of its own, so expand's reuse
                // finds it: an address request is the flattened `n*k*8`, which has no `n*k`
                // operand to match the `n*k` already computed (tiled_unroll4: LoopVersion's
                // in the same preheader, recomputed beside it every k step). Same type as the
                // whole: wrapToType below re-wraps the product, and a modulus commutes with it.
                acc = expand(sev_.getMul(factors, s->typeWidth, s->typeSigned), at);
                if (acc == NO_REG) return NO_REG;
            } else {
                for (const Scev* op : factors) {
                    VReg r = expand(op, at);
                    if (r == NO_REG) return NO_REG;
                    if (acc == NO_REG) acc = r;
                    else { VReg m = mint(); emit(at, Instr::imul_rr(m, acc, r)); acc = m; }
                }
            }
            if (acc == NO_REG) { VReg r = mint(); emit(at, Instr::mov_ri(r, c)); return r; }
            if (c != 1) {
                VReg m = mint();
                bool pow2 = c > 0 && (c & (c - 1)) == 0;
                if (pow2) { int sh = 0; for (int64_t t = c; t > 1; t >>= 1) ++sh;
                            emit(at, Instr::shl_ri(m, acc, static_cast<uint8_t>(sh))); }
                else if (c == -1) emit(at, Instr::neg_r(m, acc));   // LLVM visitMulExpr
                else if (fitsSigned(c, 4)) emit(at, Instr::imul_ri(m, acc, c));
                else {    // a sign-extended imm32 cannot hold it (see emitAddConst)
                    VReg k = mint();
                    emit(at, Instr::mov_ri(k, c));
                    emit(at, Instr::imul_rr(m, acc, k));
                }
                acc = m;
            }
            return wrapToType(s, at, acc);
        }
        case ScevKind::SExt:
        case ScevKind::ZExt: {
            if (s->operands.empty() || s->width <= 0 || s->width >= 8) return NO_REG;
            VReg r = expand(s->operands[0], at);
            if (r == NO_REG) return NO_REG;
            return emitExtend(at, r, s->width, s->kind == ScevKind::SExt);
        }
        case ScevKind::AddRec:
            return expandAddRec(s, at);
        case ScevKind::Trunc:
            return NO_REG;   // value-changing narrow: not materialized (rare)
        case ScevKind::UDiv: {
            // Unsigned quotient (backedge counts): rd = num /u den. Fails safe
            // to NO_REG if either operand can't be materialized -- the consumer
            // (exit-value replacement) then declines, never miscompiles.
            if (s->operands.size() != 2) return NO_REG;
            // A POWER-OF-TWO divisor is a SHIFT, and emitting it as a division
            // here is not a missed peephole -- it is the difference between a
            // closed form that pays and one that does not. The triangular sum
            // closes to `(n * (n-1)) /u 2`, and the exit rewrite can materialize
            // that inside an ENCLOSING loop, where a 64-bit DIV costs ~30-90
            // cycles per iteration against one for `shr` (clang emits `shrq` for
            // this same expression).
            //
            // Exact with no rounding fixup precisely BECAUSE this node is
            // UNSIGNED division (what the `/u` means); the signed
            // shift-and-correct sequence is a different lowering and is not what
            // this node asks for.
            const Scev* denS = s->operands[1];
            VReg num = expand(s->operands[0], at);
            if (num == NO_REG) return NO_REG;
            if (denS->kind == ScevKind::Constant && denS->constVal > 0 &&
                (denS->constVal & (denS->constVal - 1)) == 0) {
                int sh = 0;
                while ((int64_t{1} << sh) < denS->constVal) ++sh;
                VReg q = mint();
                emit(at, Instr::shr_ri(q, num, static_cast<uint8_t>(sh)));
                return q;
            }
            VReg den = expand(denS, at);
            if (den == NO_REG) return NO_REG;
            VReg m = mint();
            emit(at, Instr::udiv_rr(m, num, den));
            return m;
        }
        case ScevKind::And:
        case ScevKind::Xor:
        case ScevKind::Sar:
            // Deliberately NOT materialized. An And node is carried purely so
            // getRange can prove `x & C` non-negative; nothing
            // needs to rebuild one as IR. Declining is the same fail-safe the
            // Trunc and UDiv arms already use.
            return NO_REG;
        case ScevKind::Load:
            // Names a value by where it was read; re-reading is not the value.
            return NO_REG;
    }
    return NO_REG;
}

VReg ScevExpander::expandAddRec(const Scev* s, CFGBlock* at) {
    if (auto it = madeRec_.find(s); it != madeRec_.end()) return it->second;

    LoopInfo* L = s->loop;
    if (!L || !L->header || !L->header->irBlock) return NO_REG;
    // `at` is an ANCHOR for a recurrence, not a use point: expanding at the preheader
    // builds the IV whose phi the caller then uses inside the loop. Anchored anywhere
    // else outside the loop it is a misplaced term (a base carrying a nested loop's IV
    // hoisted past the loop where it varies), and the fresh IV duplicates one the loop
    // already has. Traced with the existing defs of the same SCEV.
    if (cfgDebugActive() && at && L->header && !L->contains(at) && at != loopEntryPred(L)) {
        std::string cands;
        if (auto ex = existing_.find(s); ex != existing_.end())
            for (const DefLoc& d : ex->second)
                cands += " v" + std::to_string(static_cast<int>(d.v.num())) + "@" + blockId(d.blk);
        CFG_DEBUG_PRINT("ScevExpander", "recurrence %s of loop %s anchored at %s, outside the loop "
                        "and not its preheader; existing defs:%s\n",
                        sev_.str(s).c_str(), blockId(L->header).c_str(), blockId(at).c_str(),
                        cands.empty() ? " none" : cands.c_str());
    }
    CFGBlock* ph = loopEntryPred(L);
    CFGBlock* latch = latchOf(L);
    if (!ph || !ph->irBlock || !latch || !latch->irBlock) return NO_REG;
    if (s->operands.empty() || !s->step) return NO_REG;
    // The recurrence is a phi in L's header, so it has a value only where that header has
    // run: in the loop and after it. Anchored at the preheader it is the IV being built;
    // at any other block the header does not dominate there is nothing to name.
    if (at && at != ph && !DominanceAnalysis::dominates(L->header, at)) return NO_REG;
    // A fresh IV beside one the loop already has for the same value is a duplicate
    // recurrence carried for nothing: name the loop's existing ones, node and all.
    if (cfgDebugActive()) {
        std::string have;
        for (const auto& [es, defs] : existing_)
            if (es->kind == ScevKind::AddRec && es->loop == L)
                for (const DefLoc& d : defs)
                    have += "\n    v" + std::to_string(static_cast<int>(d.v.num())) + " = " + sev_.str(es) +
                            " node=" + std::to_string(reinterpret_cast<uintptr_t>(es));
        CFG_DEBUG_PRINT("ScevExpander", "mint recurrence %s node=%llu of loop %s; the loop's existing:%s\n",
                        sev_.str(s).c_str(), (unsigned long long)reinterpret_cast<uintptr_t>(s),
                        blockId(L->header).c_str(), have.empty() ? " none" : have.c_str());
    }

    // Validate the header's predecessor set BEFORE emitting anything. The phi we
    // build (below) has one arg per predecessor and can only model the {preheader,
    // latch} shape; an extra entry/back edge means we must decline. Checking it up
    // front keeps expandAddRec transactional -- otherwise the start compute and the
    // latch increment (which references phiReg) are emitted first and left orphaned
    // when the predecessor loop rejects, producing a use of an undefined phi (a
    // silent SSA break in whatever function we were speculatively probed on).
    for (CFGBlock* pred : L->header->predecessors)
        if (pred != ph && pred != latch) return NO_REG;

    // start: materialized in the preheader (loop-invariant by construction).
    VReg startReg = expand(s->operands[0], ph);
    if (startReg == NO_REG) return NO_REG;

    VReg phiReg = mint();

    // stepped = phi + step, the add in the latch. Constant step -> ADD_RI; otherwise
    // ADD_RR of the step value. An invariant step is expanded ONCE in the preheader
    // beside the start -- in the latch it would be rebuilt every iteration (`mov r14, n ;
    // shl r14, 3` per step); a degree-2 step varies, so it stays there.
    VReg steppedReg;
    if (s->step->kind == ScevKind::Constant) {
        steppedReg = emitAddConst(latch, phiReg, s->step->constVal);
        if (steppedReg == phiReg) {           // zero step: no real recurrence
            steppedReg = mint();
            emit(latch, Instr::add_ri(steppedReg, phiReg, 0));
        }
    } else {
        VReg stepReg = expand(s->step, sev_.isLoopInvariant(s->step, L) ? ph : latch);
        if (stepReg == NO_REG) return NO_REG;
        steppedReg = mint();
        emit(latch, Instr::add_rr(steppedReg, phiReg, stepReg));
    }

    // phi in the header: callArgs positional to header->predecessors.
    std::vector<VReg> args;
    args.reserve(L->header->predecessors.size());
    for (CFGBlock* pred : L->header->predecessors) {
        if (pred == ph)         args.push_back(startReg);
        else if (pred == latch) args.push_back(steppedReg);
        else return NO_REG;     // an extra entry/back edge we don't model
    }
    if (dryRun_) return phiReg;
    auto& hins = L->header->irBlock->instructions;
    size_t at0 = 0;
    while (at0 < hins.size() && hins[at0].op == OpRegistry::PHI) ++at0;   // after existing phis
    hins.insert(hins.begin() + at0, Instr::phi(phiReg, std::move(args)));
    noteWritten(L->header);
    defBlk_[phiReg] = L->header;

    madeRec_[s] = phiReg;
    return phiReg;
}
