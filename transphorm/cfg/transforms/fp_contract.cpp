#include <transphorm/cfg/transforms/fp_contract.h>

#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>       // isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>   // memOperand, RegAddr -- the memory-carried chains
#include <transphorm/op_registry.h>   // OpRegistry::PHI
#include <transphorm/phorm_flags.h>   // kFpContract

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/scev.h>   // a buffer index's trip count
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // buildSsaDefUse
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/loop_invariance.h>   // constantBits, DefInstrMap

#include <algorithm>   // find_if
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>     // pair
#include <variant>     // get_if
#include <vector>

extern Flag kFpContractMemoryChains;   // phorm_flags.cpp; read only here

bool fmaShapeOf(Op op, FmaShape& s) {
    switch (op) {
        case Op::ADDSD_RR: s = {Op::MULSD_RR, true,  Op::FMA_SD_RRR, false}; return true;
        case Op::SUBSD_RR: s = {Op::MULSD_RR, false, Op::FMS_SD_RRR, false}; return true;
        case Op::ADDSS_RR: s = {Op::MULSS_RR, true,  Op::FMA_SS_RRR, false}; return true;
        case Op::SUBSS_RR: s = {Op::MULSS_RR, false, Op::FMS_SS_RRR, false}; return true;
        case Op::VADDPD_RR: s = {Op::VMULPD_RR, true,  Op::FMA_PD_RRR, true}; return true;
        case Op::VSUBPD_RR: s = {Op::VMULPD_RR, false, Op::FMS_PD_RRR, true}; return true;
        case Op::VADDPS_RR: s = {Op::VMULPS_RR, true,  Op::FMA_PS_RRR, true}; return true;
        case Op::VSUBPS_RR: s = {Op::VMULPS_RR, false, Op::FMS_PS_RRR, true}; return true;
        default: return false;
    }
}

// An FMS pseudo's FNMA twin (-(a*b) + c for a*b - c's operands).
Op fnmaOf(Op fms) {
    switch (fms) {
        case Op::FMS_SD_RRR: return Op::FNMA_SD_RRR;
        case Op::FMS_SS_RRR: return Op::FNMA_SS_RRR;
        case Op::FMS_PD_RRR: return Op::FNMA_PD_RRR;
        case Op::FMS_PS_RRR: return Op::FNMA_PS_RRR;
        default: throw std::logic_error(std::string("fnmaOf: not an FMS pseudo: ") + opToString(fms));
    }
}

size_t markUnfusedFpRecurrences(CFG& cfg, AnalysisManager& am) {
    static const bool on = kFpContract.asBool();
    if (!on || !cfg.function) return 0;
    const Function& fn = *cfg.function;
    am.getResult<LoopAnalysis>(cfg);
    const SsaDefUse du = buildSsaDefUse(cfg, [](Instruction&, CFGBlock&) {});

    // The adds on a loop-carried FP accumulator (`acc = acc + a*b`, or an unrolled
    // chain of them back into the header phi). An FMA there puts its own latency on
    // the recurrence where the add's was: measured 2x on dot (88 -> 175 us, P-core add
    // 2 cycles, FMA 4). gcc's convert_mult_to_fma defers these chains
    // (fma_deferring_state, a -mtune heuristic). Found by walking back from each header
    // phi's back-edge value through FP copies and adds until the phi comes round again.
    //
    // Deferred only when the loop carries too FEW chains to hide that latency: FMA
    // latency x FMA ports = 4 x 2 = 8 in flight. Measured on the P-core with an
    // n-accumulator microkernel (`c_j += ak * b[r + j]`, same work at every n), fused
    // against unfused: n=2 2.0x slower, 4 1.34x, 6 1.12x, 8 6% FASTER. Unfused gains from
    // the separate FP adders (ports 1 and 5), so its throughput is not the two FMA ports'
    // -- the crossover sits at the latency x ports product, not lower.
    // `fp-contract-min-chains` is that crossover.
    static const size_t minChains = static_cast<size_t>(kFpContractMinChains.asInt());
    // A loop's chains: how many, and the adds on them.
    struct Chains {
        size_t count = 0;
        std::vector<Instruction*> adds;
    };
    std::unordered_map<const LoopInfo*, Chains> chainsOf;
    auto addChains = [&](const LoopInfo* L, size_t n, const std::vector<Instruction*>& adds) {
        Chains& c = chainsOf[L];
        c.count += n;
        c.adds.insert(c.adds.end(), adds.begin(), adds.end());
    };
    // An add's accumulator side: the operand that is not a product.
    auto accumulatorOf = [&](const Instruction& add, const FmaShape& sh) {
        auto isProduct = [&](VReg r) {
            std::vector<Instruction*> unused;
            Instruction* pd = singleUseDefThroughFpCopies(du, fn, r, unused);
            return pd && pd->op == sh.mul;
        };
        return isProduct(add.rs1) ? add.rs2 : add.rs1;
    };
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || !blk->isLoopHeader) continue;
        const auto& preds = blk->predecessors;
        for (const Instruction& phi : blk->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) break;
            if (!fn.typeOf(phi.rd).xmm) continue;
            for (size_t p = 0; p < preds.size() && p < phi.callArgs.size(); ++p) {
                if (!blk->loop || !blk->loop->contains(preds[p])) continue;   // the back edge
                std::vector<Instruction*> path;
                VReg v = phi.callArgs[p];
                for (int hops = 0; hops < 64 && v != NO_REG; ++hops) {
                    if (v == phi.rd) {
                        if (!path.empty()) addChains(blk->loop, 1, path);
                        break;
                    }
                    auto d = du.defOf.find(v);
                    if (d == du.defOf.end()) break;
                    Instruction* def = d->second;
                    const VReg src = InstrAccess::fpCopySource(fn, *def);
                    if (src != NO_REG) { v = src; continue; }
                    FmaShape sh;
                    if (!fmaShapeOf(def->op, sh)) break;
                    path.push_back(def);
                    v = accumulatorOf(*def, sh);
                }
            }
        }
    }

    // Recurrences through MEMORY, which the phi walk cannot see: an add whose accumulator is
    // a load of an address the loop stores the add's result back to, the address invariant
    // in the loop -- gesummv's `tmp[i] = A[i*n + j] * x[j] + tmp[i]` with i fixed in the j
    // loop. Aliasing keeps the value in memory, so the recurrence is load -> add -> store ->
    // the next iteration's load, with the add's latency on it as on a phi-carried one: fused,
    // the loop ran 1.11x behind clang's unfused mulsd + addsd. One
    // chain per address, so an unrolled loop's copies of the add are one chain, not several.
    auto findDef = [&](VReg v) -> Instruction* {
        auto it = du.defOf.find(v);
        return it == du.defOf.end() ? nullptr : it->second;
    };
    auto rootDef = [&](VReg v) { return findDef(InstrAccess::traceSsaFpOrigin(fn, v, findDef)); };
    // The load and the store each compute `&t[i]`, so the two are different vregs naming one
    // address: compared by traceAddrOrigin (same base value, index value, scale, offset), the
    // identity LoadCSE uses, and invariant when that base and index are.
    //
    // A BUFFER of partial sums is the same recurrence over several addresses: `for 0..4 : k {
    // s[k] += x[i + k] * y[i + k]; }` in a loop over i stores each s[k] back where the next
    // outer iteration loads it. The address is not invariant in the k loop, but the k loop's
    // exact trip count T gives the addresses the outer loop revisits: T chains of the outer
    // loop, as four accumulators written out would be (full unrolling and SRA make them that
    // later, after this decision).
    static const bool memoryChains = kFpContractMemoryChains.asBool();
    const DefBlockMap defBlk = buildDefBlockMap(cfg);
    ScalarEvolution* se = nullptr;
    // The trip count of `L` when `index` steps through it by a constant from a constant start,
    // or 0.
    auto periodicTrip = [&](VReg index, LoopInfo* L) -> int64_t {
        if (index == NO_REG || !L->parent) return 0;
        if (!se) se = am.getResult<ScalarEvolutionAnalysis>(cfg).get();
        const Scev* s = se->getSCEV(index);
        while (s && (s->kind == ScevKind::SExt || s->kind == ScevKind::ZExt)) s = s->operands[0];
        if (!s || s->kind != ScevKind::AddRec || s->loop != L || !ScalarEvolution::isConstant(s->operands[0]) ||
            !ScalarEvolution::isConstant(s->step) || s->step->constVal == 0)
            return 0;
        const ScevTripCount t = se->getTripCount(L);
        return t.kind == ScevTripCount::Exact ? t.trip : 0;
    };
    for (auto& blk : cfg.blocks) {
        if (!memoryChains) break;
        if (!blk->reachable || !blk->irBlock || !blk->loop) continue;
        LoopInfo* L = blk->loop;
        struct AddrChains {
            InstrAccess::AddrOrigin addr;
            const LoopInfo* carrier;   // the loop the recurrence goes round
            size_t chains;             // the addresses it revisits
            std::vector<Instruction*> adds;
        };
        std::vector<AddrChains> byAddr;
        for (const Instruction& st : blk->irBlock->instructions) {
            if (st.op != Op::MOVSD_MR && st.op != Op::MOVSS_MR) continue;
            const MemOperand sm = memOperand(st);
            if (!std::get_if<RegAddr>(&sm)) continue;
            const InstrAccess::AddrOrigin sa = InstrAccess::traceAddrOrigin(st, findDef);
            const LoopInfo* carrier = L;
            size_t chains = 1;
            if (!vregInvariantInLoop(sa.base.origin, L, defBlk) || !vregInvariantInLoop(sa.index.origin, L, defBlk)) {
                const int64_t trip = L->parent && vregInvariantInLoop(sa.base.origin, L->parent, defBlk)
                                         ? periodicTrip(sa.index.origin, L) : 0;
                if (trip <= 0) continue;
                carrier = L->parent;
                chains = static_cast<size_t>(trip);
            }
            VRegList vals;
            InstrAccess::getXmmUses(st, vals);
            if (vals.size() != 1) continue;
            Instruction* add = rootDef(vals[0]);
            FmaShape sh;
            if (!add || !fmaShapeOf(add->op, sh)) continue;
            const Instruction* ld = rootDef(accumulatorOf(*add, sh));
            if (!ld || ld->op != (st.op == Op::MOVSD_MR ? Op::MOVSD_RM : Op::MOVSS_RM)) continue;
            if (!(InstrAccess::traceAddrOrigin(*ld, findDef) == sa)) continue;
            auto it = std::find_if(byAddr.begin(), byAddr.end(), [&](const AddrChains& e) { return e.addr == sa; });
            if (it == byAddr.end()) byAddr.push_back({sa, carrier, chains, {add}});
            else it->adds.push_back(add);
        }
        for (const AddrChains& a : byAddr) addChains(a.carrier, a.chains, a.adds);
    }
    size_t marked = 0;
    for (const auto& [L, chains] : chainsOf) {
        const bool hidden = chains.count >= minChains;
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FpRecurrenceMark", "%s: loop@%s carries %zu FP chain(s) -- %s\n",
                            fn.name.c_str(), L && L->header ? blockId(L->header).c_str() : "?",
                            chains.count, hidden ? "enough to hide FMA latency, fused"
                                                 : "too few, the adds on them stay unfused");
        if (hidden) continue;
        for (Instruction* a : chains.adds) {
            if (a->flags & FLAG_FP_UNFUSED) continue;
            a->flags |= FLAG_FP_UNFUSED;
            ++marked;
        }
    }
    return marked;
}

size_t contractFpMulAdd(CFG& cfg) {
    static const bool on = kFpContract.asBool();
    if (!on || !cfg.function) return 0;
    const Function& fn = *cfg.function;

    // Each instruction's block, so the multiply and its reader can be held to one.
    std::unordered_map<const Instruction*, const CFGBlock*> blockOf;
    const SsaDefUse du = buildSsaDefUse(cfg, [&](Instruction& in, CFGBlock& blk) {
        blockOf[&in] = &blk;
    });

    // A product contracts into EVERY reader or into none, LLVM's aggressive FMA fusion (x86
    // with FMA): each reader becomes an FMA of the product's multiplicands, and the multiply
    // and its copies die. One reader is the common case; several came with CSE seeing through
    // FP copies, which merges `x * y` written once per accumulator into one value (the
    // eight-chain microkernel). A reader that cannot fuse -- `c - a*b` under fp-contract-fnma=0, an add on a deferred
    // recurrence, another block -- keeps the product, so none is fused: fusing the rest would
    // compute it twice.
    struct Reader {
        Instruction* in;
        Instruction* mul;
        VReg addend;
        FmaShape sh;
        Op fused;                          // sh.fused, or its FNMA for `c - a*b`
        std::vector<Instruction*> path;   // the copies from the reader's operand up to the product
    };
    static const bool fnma = kFpContractFnma.asBool();
    std::vector<Reader> readers;
    // Per product: the vregs of its value tree (its result and the copies on a reader's path),
    // and the uses its fusible readers account for -- a reader's read, and each copy's read of
    // its source. The tree fuses when those are all of its vregs' uses.
    struct Tree { std::unordered_map<VReg, bool> vregs; std::unordered_map<const Instruction*, size_t> edges; };
    std::unordered_map<const Instruction*, Tree> trees;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            FmaShape sh;
            if (!fmaShapeOf(in.op, sh)) continue;
            if (in.flags & FLAG_FP_UNFUSED) {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("FpContract", "%s: %s -- not contracted: marked on a "
                                    "loop-carried FP chain\n", fn.name.c_str(), renderInstr(in).c_str());
                continue;
            }
            auto decline = [&](const char* why, const Instruction* d) -> Instruction* {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("FpContract", "%s: %s -- not contracted: %s%s%s\n",
                                    fn.name.c_str(), renderInstr(in).c_str(), why,
                                    d ? " -- " : "", d ? renderInstr(*d).c_str() : "");
                return nullptr;
            };
            // The product feeding `operand` through FP copies, in this block, or null.
            std::vector<Instruction*> path;
            auto productOf = [&](VReg operand) -> Instruction* {
                path.clear();
                VReg v = operand;
                for (int hops = 0; hops <= 8; ++hops) {
                    if (!x64::isVirtualReg(v)) return nullptr;
                    auto it = du.defOf.find(v);
                    if (it == du.defOf.end()) return nullptr;
                    const VReg src = InstrAccess::fpCopySource(fn, *it->second);
                    if (src == NO_REG) {
                        Instruction* d = it->second;
                        if (d->op != sh.mul) return nullptr;   // not a product: nothing to say
                        auto b = blockOf.find(d);
                        if (b == blockOf.end() || b->second != blk.get())
                            return decline("the product is in another block", d);
                        return d;
                    }
                    path.push_back(it->second);
                    v = src;
                }
                return nullptr;
            };
            Instruction* mul = nullptr;
            VReg addend = NO_REG;
            Op fused = sh.fused;
            if ((mul = productOf(in.rs2)) != nullptr) {
                if (!sh.isAdd) {                     // c - a*b: -(a*b) + c, an FNMA
                    if (!fnma) continue;
                    fused = fnmaOf(sh.fused);
                }
                addend = in.rs1;
            } else if ((mul = productOf(in.rs1)) != nullptr) {
                addend = in.rs2;                     // a*b + c, a*b - c
            } else {
                continue;
            }
            if (sh.packed && mul->size != in.size)
                throw std::logic_error("contractFpMulAdd: a packed product of another width: " +
                                       renderInstr(*mul) + " feeding " + renderInstr(in));
            Tree& t = trees[mul];
            t.vregs[mul->rd] = true;
            ++t.edges[&in];
            for (Instruction* cp : path) {
                t.vregs[cp->rd] = true;
                t.edges[cp] = 1;   // a copy reads its source once, whichever readers share it
            }
            readers.push_back({&in, mul, addend, sh, fused, path});
        }
    }
    std::unordered_map<const Instruction*, bool> fusible;
    for (const auto& [mul, t] : trees) {
        size_t uses = 0, edges = 0;
        for (const auto& [v, member] : t.vregs) { (void)member; uses += du.uses(v); }
        for (const auto& [r, n] : t.edges) edges += n;
        fusible[mul] = uses == edges;
        if (uses != edges && cfgDebugActive())
            CFG_DEBUG_PRINT("FpContract", "%s: %s -- not contracted: %zu of its %zu uses fuse\n",
                            fn.name.c_str(), renderInstr(*mul).c_str(), edges, uses);
    }

    // The multiplicands from the root of their FP copy chains. A copy was there for the
    // multiply, whose first source is tied to its result (MULSD's two-address form): `ak *
    // b[r]` copied `ak` once per product. The FMA ties only its addend, so a copy would only
    // cost a move per use (eight-accumulator microkernel: seven `movapd` an iteration); dead
    // now, DCE takes them.
    auto copyRoot = [&](VReg v) {
        for (int hops = 0; hops < 16; ++hops) {
            auto d = du.defOf.find(v);
            if (d == du.defOf.end()) break;
            const VReg s = InstrAccess::fpCopySource(fn, *d->second);
            if (s == NO_REG) break;
            v = s;
        }
        return v;
    };
    size_t contracted = 0;
    std::vector<Instruction*> dead;
    for (const Reader& r : readers) {
        if (!fusible[r.mul]) continue;
        const VReg a = copyRoot(r.mul->rs1), b = copyRoot(r.mul->rs2);
        if (cfgDebugActive())
            CFG_DEBUG_PRINT("FpContract", "%s: %s + %s -> %s\n", fn.name.c_str(),
                            renderInstr(*r.mul).c_str(), renderInstr(*r.in).c_str(), opToString(r.fused));
        opshape::requireXmmRdRs1(r.fused, "FpContract");
        Instruction fma{r.fused};
        fma.rd = r.in->rd;
        fma.rs1 = r.addend;
        fma.rs2 = a;
        fma.rs3 = b;
        fma.size = r.sh.packed ? r.in->size : 8;   // a packed op's width is its size (VEX.L)
        *r.in = fma;
        dead.push_back(r.mul);
        dead.insert(dead.end(), r.path.begin(), r.path.end());
        ++contracted;
    }
    // After every rewrite: a reader's multiplicands are read from the product, alive until then.
    for (Instruction* d : dead) *d = Instr::nop();
    return contracted;
}

bool fmaNegationFlip(Op op, Op& flipped, bool& wide, bool& packed) {
    switch (op) {
        case Op::FMA_SD_RRR: flipped = Op::FMS_SD_RRR; wide = true;  packed = false; return true;
        case Op::FMS_SD_RRR: flipped = Op::FMA_SD_RRR; wide = true;  packed = false; return true;
        case Op::FMA_SS_RRR: flipped = Op::FMS_SS_RRR; wide = false; packed = false; return true;
        case Op::FMS_SS_RRR: flipped = Op::FMA_SS_RRR; wide = false; packed = false; return true;
        case Op::FMA_PD_RRR: flipped = Op::FMS_PD_RRR; wide = true;  packed = true;  return true;
        case Op::FMS_PD_RRR: flipped = Op::FMA_PD_RRR; wide = true;  packed = true;  return true;
        case Op::FMA_PS_RRR: flipped = Op::FMS_PS_RRR; wide = false; packed = true;  return true;
        case Op::FMS_PS_RRR: flipped = Op::FMA_PS_RRR; wide = false; packed = true;  return true;
        default: return false;
    }
}

bool fmaMulNegationFlip(Op op, Op& flipped, bool& wide, bool& packed) {
    switch (op) {
        case Op::FMA_SD_RRR:  flipped = Op::FNMA_SD_RRR; wide = true;  packed = false; return true;
        case Op::FNMA_SD_RRR: flipped = Op::FMA_SD_RRR;  wide = true;  packed = false; return true;
        case Op::FMA_SS_RRR:  flipped = Op::FNMA_SS_RRR; wide = false; packed = false; return true;
        case Op::FNMA_SS_RRR: flipped = Op::FMA_SS_RRR;  wide = false; packed = false; return true;
        case Op::FMA_PD_RRR:  flipped = Op::FNMA_PD_RRR; wide = true;  packed = true;  return true;
        case Op::FNMA_PD_RRR: flipped = Op::FMA_PD_RRR;  wide = true;  packed = true;  return true;
        case Op::FMA_PS_RRR:  flipped = Op::FNMA_PS_RRR; wide = false; packed = true;  return true;
        case Op::FNMA_PS_RRR: flipped = Op::FMA_PS_RRR;  wide = false; packed = true;  return true;
        default: return false;
    }
}

// Whether `v` is the sign mask in every lane: a scalar constant, or (packed) a broadcast of one.
bool isSignMask(VReg v, const DefInstrMap& defIns, const Function& fn, bool wide, bool packed) {
    const int64_t sign = wide ? int64_t(0x8000000000000000ULL) : int64_t(0x80000000);
    int64_t bits = 0;
    if (!packed) return constantBits(v, defIns, wide, bits) && bits == sign;
    const Instruction* d = defInstrOf(defIns, v);
    for (int hops = 0; d && hops < 16; ++hops) {
        const VReg s = InstrAccess::fpCopySource(fn, *d);
        if (s == NO_REG) break;
        d = defInstrOf(defIns, s);
    }
    if (!d || d->op != (wide ? Op::VBROADCASTSD_RR : Op::VBROADCASTSS_RR)) return false;
    // A float lane is the constant's low dword (the vectorizer's splat sign-extends a 32-bit lane).
    return constantBits(d->rs1, defIns, wide, bits) && (wide ? bits : int64_t(uint32_t(bits))) == sign;
}

VReg negationSource(VReg v, const DefInstrMap& defIns, const Function& fn, bool wide, bool packed) {
    const Instruction* d = nullptr;
    for (int hops = 0; hops < 16; ++hops) {
        d = defInstrOf(defIns, v);
        if (!d) break;
        const VReg s = InstrAccess::fpCopySource(fn, *d);
        if (s == NO_REG) break;
        v = s;
    }
    const bool isXor = d && (packed ? d->op == Op::VXORPD_RR || d->op == Op::VXORPS_RR : d->op == Op::XORPD_RR);
    if (!isXor) return NO_REG;
    if (isSignMask(d->rs2, defIns, fn, wide, packed)) return d->rs1;
    if (isSignMask(d->rs1, defIns, fn, wide, packed)) return d->rs2;
    if (cfgDebugActive()) {
        const Instruction* m1 = defInstrOf(defIns, d->rs1);
        const Instruction* m2 = defInstrOf(defIns, d->rs2);
        CFG_DEBUG_PRINT("FpContract", "%s: %s, no sign mask: rs1 %s, rs2 %s\n", fn.name.c_str(),
                        renderInstr(*d).c_str(), m1 ? renderInstr(*m1).c_str() : "-",
                        m2 ? renderInstr(*m2).c_str() : "-");
    }
    return NO_REG;
}

size_t foldNegatedFmaAddends(CFG& cfg) {
    static const bool on = kFpFmaNegFold.asBool();
    if (!on || !cfg.function) return 0;
    const Function& fn = *cfg.function;
    const SsaDefUse du = buildSsaDefUse(cfg, [](Instruction&, CFGBlock&) {});
    const DefInstrMap defIns(du.defOf.begin(), du.defOf.end());
    size_t folded = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        for (Instruction& in : blk->irBlock->instructions) {
            Op flipped;
            bool wide;
            bool packed;
            auto flip = [&](VReg& operand, VReg x) {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("FpContract", "%s: %s reads a negation of v%d -- %s of its operand\n",
                                    fn.name.c_str(), renderInstr(in).c_str(), static_cast<int>(x.num()), opToString(flipped));
                in.op = flipped;
                operand = x;
                ++folded;
            };
            if (fmaNegationFlip(in.op, flipped, wide, packed))
                if (const VReg x = negationSource(in.rs1, defIns, fn, wide, packed); x != NO_REG)
                    flip(in.rs1, x);
            // A negated multiplicand: fma(-a, b, c) is -(a*b) + c, an FNMA (and the reverse) --
            // exact, the product's sign the negation's. FMS has no negated-product form here.
            static const bool negMul = kFpFmaNegMulFold.asBool();
            if (!negMul) continue;
            for (VReg* mul : {&in.rs2, &in.rs3}) {
                if (!fmaMulNegationFlip(in.op, flipped, wide, packed)) break;
                if (const VReg x = negationSource(*mul, defIns, fn, wide, packed); x != NO_REG)
                    flip(*mul, x);
            }
        }
    }
    return folded;
}
