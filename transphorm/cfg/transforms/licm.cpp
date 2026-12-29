#include <transphorm/cfg/transforms/licm.h>

#include <inphorm/instr_table.h>   // rflag
#include <inphorm/ir_ops.h>        // isGprIntAluOp
#include <inphorm/mem_access.h>    // isMemStore -- the promotion rounds' bound
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>
#include <platphorm/flat_map.h>

#include <transphorm/callable_registry.h>
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_operand_shape.h>  // opshape::operandShape -- a vector destination
#include <transphorm/mem_operand.h>       // setMemOperand: a promoted vector's preload and write-back
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/available_exprs.h>     // exprKey -- the one "same computation" key
#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/interference_rules.h>  // ifrules::CopyValues: the gate's seat roots
#include <transphorm/cfg/analyses/kept_liveness.h>        // KeptLiveness: the pressure gate's rows
#include <transphorm/cfg/analyses/liveness.h>
#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/mention_index.h>       // LicmDefs: who defines a vreg, without a whole-function scan
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/regional_liveness.h>   // RegionalLivenessResult
#include <transphorm/cfg/analyses/register_pressure.h>   // computePressure (the shared pressure model)
#include <transphorm/cfg/analyses/ssa_liveness.h>        // SsaLivenessAnalysis, regionalIfEnabled
#include <transphorm/cfg/bitvector.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>                        // insertPosBeforeTerminators (shared hoist point)
#include <transphorm/cfg/transforms/loop_invariance.h>                 // loopDedicatedPreheader
#include <transphorm/cfg/transforms/reg_budget.h>                    // allocatableGprCount -- the allocator's k
#include <transphorm/cfg/transforms/remat.h>
#include <transphorm/cfg/transforms/ssa_rename.h>
#include <transphorm/cfg/vreg_minter.h>                 // the one way to mint a fresh vreg
#include <transphorm/cfg/ymm_legacy.h>                  // firstStayingLegacyInYmm: the vector speculation gate

#include <algorithm>
#include <functional>                         // std::function (union-find root walk)
#include <map>                                // std::map -- deterministic group order
#include <memory>                             // std::shared_ptr (the run's MemorySSA)
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstdio>

extern Flag kLicmGatePeak;   // phorm_flags.cpp; read only here

// PHORM_PROMOTE_TRACE : trace-first debugging of the store-promotion recognizer
// -- why each candidate is accepted or rejected (recognizer + per-class gate +
// doPromote bails). Read once.
// kPromoteTrace is the phorm_flags.h Flag (PHORM_PROMOTE_TRACE / --flag promote-trace).
#define PROMO_TRACE(...) \
    do { if (kPromoteTrace) std::fprintf(stderr, "[promote] " __VA_ARGS__); } while (0)


// Load-hoist memory safety is answered by MemorySSA (cfg/analyses/memory_ssa.h):
// a candidate load's nearest may-aliasing clobber -- clobberFor(), the phi-aware
// ClobberWalker over the (escape/distinct-alloc/underlying-object) alias proofs
// -- either dominates the preheader (the value is loop-invariant -> hoistable)
// or lives inside the loop (a store/CALL overwrites it -> not).

std::vector<DependencyRunner> LoopInvariantCodeMotion::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
        CFG2_ANALYSIS_DEP(DominanceAnalysis),
        CFG2_ANALYSIS_DEP(LoopAnalysis)
    };
}

// Don't hoist trivially-rematerializable values (constant- / baked-address-
// rooted chains: MOV_RI, RODATA_ADDR, GLOBAL_ADDR, FUNC_ADDR, threaded through
// register copies -- see remat.h). Recomputing such a value at its use is a
// single cheap instruction, no cheaper than a register move, so hoisting it
// saves nothing -- and it actively HURTS: the value gets pinned in a register
// across the whole loop (one more live range for the allocator) AND can no
// longer fold into its consumer's address operand (`lea rd,[rip+k]; mov rax,[rd]`
// -> `mov rax,[rip+k]`). A loop body holding many such constants (e.g. ast.phorm
// _read_node's giant switch: ~60 per-arm RODATA address LEAs, all loop-invariant
// in the one enclosing loop) would otherwise hoist them ALL into the single
// preheader, manufacturing a >k-wide pressure cliff at the loop head that forces
// the spiller into full machinery (peak GPR pressure 64 -> 13 with this gate).
// LLVM's MachineLICM does the opposite -- it always hoists them, "providing the
// register allocator can just pull them down again" (IsProfitableToHoist) -- so
// this gate is ours: the pressure-aware hoist later (hoistRematChains) decides
// instead. The rematerializability test (remat.h) covers the whole
// constant-address chain -- the RIP-relative root LEA and the based field-offset
// LEAs hanging off it -- so each is declined directly. `skip-licm-remat-gate`
// hoists them all.
// kSkipLicmRematGate is declared extern in phorm_flags.h and defined in
// phorm_flags.cpp.

// A "copy, then modify in place" chain: `mov v, x ; sub v, 1`
// is two defs of v, so the multiDef guard rejects both even when x is invariant, though
// the WHOLE chain is invariant. One entry per multiDef vreg, `no` null when v is such a
// chain: every in-loop def in one block, the first a pure non-self-reading def, the rest
// pure in-place updates, every other input invariant, v read in the loop only after the
// chain (in blocks the chain's block dominates). Shared by the census and the rewrite.
struct InPlaceChain {
    VReg v;
    CFGBlock* blk;
    std::vector<size_t> sites;   // v's defs in blk, in order
    size_t readers;              // in-loop reads of v after the chain
    const char* no;              // why it is not a chain; null when it is
};

Flag kLicmVectorMemory{"licm-vector-memory", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                       "hoist a loop-invariant vector load, and keep a vector a loop loads and stores at one address in a register, as scalar ones are"};

Flag kLicmPromoteAlone{"licm-promote-alone", FlagTier::Internal, CacheImpact::ModuleOutput, true,
                       "try store promotion in a loop LICM found nothing to hoist from; =0 only after a hoist candidate"};

// The load of the same bytes as the unmasked full-width vector store `store`; NOP for any other op.
static Op vectorLoadOf(Op store) {
    if (store == Op::VMOVUPD_MR) return Op::VMOVUPD_RM;
    if (store == Op::VMOVUPS_MR) return Op::VMOVUPS_RM;
    if (store == Op::VMOVDQU_MR) return Op::VMOVDQU_RM;
    return OpRegistry::NOP;
}

static bool isPlainVectorStore(const Instruction& in) {
    return in.mask == NO_REG && vectorLoadOf(in.op) != OpRegistry::NOP;
}

static bool isPlainVectorLoad(const Instruction& in) {
    return in.mask == NO_REG &&
           (in.op == Op::VMOVUPD_RM || in.op == Op::VMOVUPS_RM || in.op == Op::VMOVDQU_RM);
}

static std::vector<InPlaceChain> findInPlaceChains(LoopInfo* loop, const VRegSet& loopDefs,
                                                   const VRegSet& multiDefs,
                                                   const VRegSet& invariantDefSet) {
    std::vector<InPlaceChain> out;
    auto invariantInput = [&](VReg u) {
        return u == NO_REG || !loopDefs.count(u) || invariantDefSet.count(u);
    };
    for (VReg v : multiDefs) {
        CFGBlock* chainBlk = nullptr;
        std::vector<size_t> sites;
        const char* no = nullptr;
        for (CFGBlock* b : loop->blocks) {
            if (!b || !b->reachable || !b->irBlock) continue;
            const auto& ins = b->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                if (InstrAccess::getDef(ins[i]) != v) continue;
                if (chainBlk && chainBlk != b) no = "defs in two blocks";
                chainBlk = b;
                sites.push_back(i);
            }
        }
        if (!chainBlk) continue;
        const auto& ins = chainBlk->irBlock->instructions;
        size_t readers = 0;
        if (!no) {
            for (size_t s = 0; s < sites.size() && !no; ++s) {
                const Instruction& d = ins[sites[s]];
                if (!InstrAccess::isPure(d.op)) { no = "impure def"; break; }
                VRegList uses;
                InstrAccess::getUses(d, uses);
                bool readsSelf = false;
                for (VReg u : uses) {
                    if (u == v) readsSelf = true;
                    else if (!invariantInput(u)) no = "variant input";
                }
                if (s == 0 && readsSelf) no = "first def reads itself (loop-carried)";
                if (s > 0 && !readsSelf) no = "later def does not update in place";
            }
        }
        if (!no) {
            const size_t first = sites.front(), last = sites.back();
            for (CFGBlock* b : loop->blocks) {
                if (!b || !b->reachable || !b->irBlock) continue;
                const auto& bi = b->irBlock->instructions;
                for (size_t i = 0; i < bi.size() && !no; ++i) {
                    VRegList uses;
                    InstrAccess::getUses(bi[i], uses);
                    if (std::find(uses.begin(), uses.end(), v) == uses.end()) continue;
                    if (b == chainBlk) {
                        if (i < first) no = "read before the chain";
                        else if (i <= last &&
                                 std::find(sites.begin(), sites.end(), i) == sites.end())
                            no = "read inside the chain";
                        else if (i > last) ++readers;
                    } else if (!DominanceAnalysis::dominates(chainBlk, b)) {
                        no = "reader not dominated by the chain";
                    } else {
                        ++readers;
                    }
                }
            }
        }
        out.push_back({v, chainBlk, std::move(sites), readers, no});
    }
    return out;
}

// licm-chain-census: print every multiDef vreg's verdict. Changes nothing.
static void censusInPlaceChains(CFG& cfg, LoopInfo* loop, const VRegSet& loopDefs,
                                const VRegSet& multiDefs,
                                const VRegSet& invariantDefSet) {
    for (const InPlaceChain& c : findInPlaceChains(loop, loopDefs, multiDefs, invariantDefSet))
        std::fprintf(stderr, "[LICM-CHAIN] fn=%s loop=%s depth=%zu v%d len=%zu readers=%zu %s%s\n",
                     cfg.function->name.c_str(), blockId(loop->header).c_str(), loop->depth(),
                     (int)c.v.num(), c.sites.size(), c.readers, c.no ? "NO: " : "CHAIN",
                     c.no ? c.no : "");
}

// licm-hoist-inplace-chains: move each qualifying chain WHOLE into the preheader, onto a
// fresh name, and leave `mov v, fresh` where it was. v then has one in-loop def -- a copy
// of an invariant -- so the ordinary fixpoint takes its readers, and `licm-hoist-copies`
// clones the copy for any hoisted reader. Stricter than the census: inputs defined
// OUTSIDE the loop (an in-loop invariant is not hoisted yet and would be read before its
// def), a first def that copies a virtual register (never a constant -- see the MOV_RI
// exclusion in isSpeculativeHoistOp), later ops from the speculative tier (the chain's
// block need not dominate the exits), GPR only. Runs before any per-loop analysis, so the
// index-keyed MemorySSA and `defOf` are built on the rewritten IR.

// The same computation by AvailableExprs' value-numbering key: op, operands, imm, disp,
// scale, size and value flags all equal, and both pure, register-defining, flag-free.
// exprKey refuses copies (no compute to save), but a chain STARTS with one, so a copy
// is compared here directly: same source, width and flags.
bool dedicateVectorLoopExits(CFG& cfg, AnalysisManager& am, const FlatSet<const BasicBlock*>& headers) {
    static const bool on = kLicmVectorMemory.asBool();
    if (!on) return false;
    auto storesVector = [](const LoopInfo& L) {
        for (const CFGBlock* b : L.blocks)
            if (b->irBlock)
                for (const Instruction& in : b->irBlock->instructions)
                    if (isPlainVectorStore(in)) return true;
        return false;
    };
    struct Edge { CFGBlock* from; CFGBlock* exit; };
    std::vector<Edge> edges;        // each once: one out of nested loops is met in each of them
    std::vector<CFGBlock*> exits;   // each once: its phis are recorded before any edge moves
    auto listed = [&](const CFGBlock* from, const CFGBlock* exit) {
        return std::any_of(edges.begin(), edges.end(),
                           [&](const Edge& e) { return e.from == from && e.exit == exit; });
    };
    am.getResult<LoopAnalysis>(cfg);
    for (const LoopInfo* L : LoopAnalysis::loopsInnermostFirst(cfg)) {
        if (!L->header || !headers.count(L->header->irBlock) || !storesVector(*L)) continue;
        for (CFGBlock* X : L->exitBlocks) {
            bool shared = false;
            for (const CFGBlock* p : X->predecessors) shared |= !L->contains(p);
            if (!shared || !X->irBlock) continue;
            for (CFGBlock* p : X->predecessors)
                if (L->contains(p) && !listed(p, X)) edges.push_back({p, X});
            if (std::find(exits.begin(), exits.end(), X) == exits.end()) exits.push_back(X);
        }
    }
    if (edges.empty()) return false;
    std::vector<PhiFixup> fixups;
    recordPhiFixups(exits, "vector-loop-exit", fixups);
    for (const Edge& e : edges) {
        BasicBlock* own = cfgMakeBlock(cfg, "vec.loop.exit").ir;
        own->instructions.push_back(Instr::jmp(e.exit->irBlock));
        if (cfgRetargetEdges(*e.from->irBlock, e.exit->irBlock, own) == 0)
            throw std::logic_error("dedicateVectorLoopExits: " + blockId(e.from) + " reaches " + blockId(e.exit) +
                                   " through no branch");
        for (PhiFixup& f : fixups)
            if (f.block == e.exit->irBlock)
                for (auto& edge : f.edges)
                    if (edge.first == e.from->irBlock) edge.first = own;
    }
    cfg.rebuildEdges();
    applyPhiFixups(fixups);
    return true;
}

static bool sameComputation(const Instruction& a, const Instruction& b, const Function& fn) {
    if (a.op == Op::MOV_RR || b.op == Op::MOV_RR)
        return a.op == b.op && a.rs1 == b.rs1 && a.rs2 == NO_REG && b.rs2 == NO_REG &&
               a.size == b.size && a.flags == b.flags;
    Op ao, bo; VReg al, ar, bl, br; int64_t ai, ad, bi, bd; int8_t as, bs;
    uint8_t az, bz; uint32_t af, bf;
    return AvailableExprsAnalysis::exprKey(a, fn, ao, al, ar, ai, ad, as, az, af) &&
           AvailableExprsAnalysis::exprKey(b, fn, bo, bl, br, bi, bd, bs, bz, bf) &&
           ao == bo && al == bl && ar == br && ai == bi && ad == bd && as == bs &&
           az == bz && af == bf;
}

// licm-chain-reuse -- MachineLICM's EliminateCSE: before hoisting a duplicate, look the
// candidate up in the preheader. Here that is a vreg w whose LAST defs in `pre` are the
// chain's steps over the same inputs (w read as v), with none of those inputs redefined
// later in `pre`, the real v never read by them, and w undefined in the loop and of v's
// class -- so w holds the chain's value everywhere in the loop. NO_REG if there is none.
static VReg findEqualPreheaderChain(const Function* fn, CFGBlock* pre, const VRegSet& loopDefs,
                                    const std::vector<Instruction>& chain, VReg v) {
    const auto& pins = pre->irBlock->instructions;
    const Function::VRegType vc = fn->typeOf(v);
    if (!vc.known) return NO_REG;
    VRegSet tried;
    for (size_t j = pins.size(); j-- > 0;) {
        const VReg w = InstrAccess::getDef(pins[j]);
        if (!x64::isVirtualReg(w) || w == v || !tried.insert(w).second) continue;
        if (loopDefs.count(w)) continue;
        const Function::VRegType wc = fn->typeOf(w);
        if (!wc.known || wc.bytes != vc.bytes || wc.isSigned != vc.isSigned)
            continue;
        std::vector<size_t> at;   // w's last chain.size() defs in pre, in order
        for (size_t k = j + 1; k-- > 0 && at.size() < chain.size();)
            if (InstrAccess::getDef(pins[k]) == w) at.insert(at.begin(), k);
        if (at.size() != chain.size()) continue;
        const VRegMap<VReg> asV{{w, v}};
        bool same = true;
        for (size_t k = 0; same && k < chain.size(); ++k) {
            VRegList uses;
            InstrAccess::getUses(pins[at[k]], uses);
            for (VReg u : uses) {
                if (u == v) { same = false; break; }
                if (u == w || u == NO_REG) continue;
                for (size_t q = at[k] + 1; same && q < pins.size(); ++q)
                    if (InstrAccess::getDef(pins[q]) == u) same = false;
            }
            if (same) same = sameComputation(cfgCloneRemap(pins[at[k]], asV), chain[k], *fn);
        }
        if (same) return w;
    }
    return NO_REG;
}

size_t LoopInvariantCodeMotion::rewriteInPlaceChains(CFG& cfg) {
    static const bool on = kLicmHoistInplaceChains.asBool();
    static const bool reuse = kLicmChainReuse.asBool();
    if (!on) return 0;
    Function* fn = cfg.function;
    VRegMinter& minter = *minter_;
    const VRegSet noInvariants;
    size_t rewritten = 0;
    for (auto& lp : cfg.loops) {
        LoopInfo* loop = lp.get();
        if (!loop || !loop->header) continue;
        CFGBlock* pre = loopDedicatedPreheader(loop);
        if (!pre) continue;
        // One chain per round: a rewrite erases instructions, so the other chains'
        // recorded indices in the same block are stale.
        for (bool again = true; again;) {
            again = false;
            VRegSet defs, multi, selfWiden;
            collectLoopDefinitions(loop, defs, multi, selfWiden);
            for (const InPlaceChain& c : findInPlaceChains(loop, defs, multi, noInvariants)) {
                if (c.no) continue;
                auto& ins = c.blk->irBlock->instructions;
                const Instruction& first = ins[c.sites.front()];
                const char* why = nullptr;
                if (InstrAccess::isXmmVirtual(c.v, fn)) why = "not GPR";
                else if (first.op != Op::MOV_RR || !x64::isVirtualReg(first.rs1))
                    why = "first def is not a copy of a virtual register";
                for (size_t s = 1; !why && s < c.sites.size(); ++s)
                    if (!isSpeculativeHoistOp(ins[c.sites[s]].op)) why = "op not speculatable";
                for (size_t s = 0; !why && s < c.sites.size(); ++s) {
                    VRegList uses;
                    InstrAccess::getUses(ins[c.sites[s]], uses);
                    for (VReg u : uses)
                        if (u != NO_REG && u != c.v && !x64::isVirtualReg(u)) why = "physical input";
                }
                if (why) {
                    CFG_DEBUG_PRINT("LICM", "  chain v%d @%s: DECLINE (%s)\n",
                                    (int)c.v.num(), blockId(c.blk).c_str(), why);
                    continue;
                }
                std::vector<Instruction> chain;
                for (size_t site : c.sites) chain.push_back(ins[site]);
                VReg fresh = reuse ? findEqualPreheaderChain(fn, pre, defs, chain, c.v) : NO_REG;
                if (fresh != NO_REG) {
                    CFG_DEBUG_PRINT("LICM", "  chain v%d @%s: REUSE v%d already in %s\n",
                                    (int)c.v.num(), blockId(c.blk).c_str(), (int)fresh.num(),
                                    blockId(pre).c_str());
                } else {
                    if (cfgDebugActive()) {
                        for (const Instruction& step : chain)
                            CFG_DEBUG_PRINT("LICM", "    chain step: %s\n", renderInstr(step).c_str());
                        for (const Instruction& p : pre->irBlock->instructions)
                            CFG_DEBUG_PRINT("LICM", "    preheader %s: %s\n", blockId(pre).c_str(),
                                            renderInstr(p).c_str());
                    }
                    fresh = minter.mintLike(c.v);
                    const VRegMap<VReg> toFresh{{c.v, fresh}};
                    std::vector<Instruction> hoisted;
                    for (const Instruction& step : chain) hoisted.push_back(cfgCloneRemap(step, toFresh));
                    auto& pins = pre->irBlock->instructions;
                    pins.insert(pins.begin() + static_cast<std::ptrdiff_t>(insertPosBeforeTerminators(pins)),
                                hoisted.begin(), hoisted.end());
                }
                Instruction copy = first;   // `mov v, fresh`, the first def's width and flags
                copy.rs1 = fresh;
                ins[c.sites.back()] = copy;
                for (size_t k = c.sites.size() - 1; k-- > 0;)
                    ins.erase(ins.begin() + static_cast<std::ptrdiff_t>(c.sites[k]));
                CFG_DEBUG_PRINT("LICM", "  chain v%d @%s: HOIST %zu instr(s) to %s as v%d\n",
                                (int)c.v.num(), blockId(c.blk).c_str(), c.sites.size(),
                                blockId(pre).c_str(), (int)fresh.num());
                ++rewritten;
                again = true;
                break;
            }
        }
    }
    return rewritten;
}

LicmDefs::Facts LicmDefs::of(VReg v) {
    auto it = memo.find(v);
    if (it != memo.end()) return it->second;
    Facts f;
    const std::vector<MentionIndex::Def> all = mentions.defs(v);
    if (!all.empty()) { f.first = all.front().in; f.count = static_cast<int>(all.size()); }
    static const bool verify = kVerify.asBool();
    if (verify) {
        CFG_PASS_TIME("Verify::LicmDefFacts");
        if (!oracleBuilt) {
            oracleFirst.clear();
            oracleCount.clear();
            for (auto& blkPtr : cfg.blocks) {
                CFGBlock* blk = blkPtr.get();
                if (!blk || !blk->reachable || !blk->irBlock) continue;
                for (const Instruction& instr : blk->irBlock->instructions) {
                    const VReg def = InstrAccess::getDef(instr);
                    if (def == NO_REG) continue;
                    oracleFirst.emplace(def, &instr);
                    ++oracleCount[def];
                }
            }
            oracleBuilt = true;
        }
        auto fi = oracleFirst.find(v);
        auto ci = oracleCount.find(v);
        if ((fi == oracleFirst.end() ? nullptr : fi->second) != f.first ||
            (ci == oracleCount.end() ? 0 : ci->second) != f.count)
            throw std::logic_error("LICM: the indexed defs of v" + std::to_string(v.num()) +
                                   " disagree with a whole-function scan");
    }
    return memo.emplace(v, f).first->second;
}

void LicmDefs::afterModifiedLoop(LoopInfo* loop) {
    // LICM keeps the CFG's shape and edits only the loop, its preheader (a
    // predecessor of the header) and its exits (successors of loop blocks).
    FlatSet<CFGBlock*> touched;
    for (CFGBlock* b : loop->blocks) {
        touched.insert(b);
        for (CFGBlock* p : b->predecessors) touched.insert(p);
        for (CFGBlock* s : b->successors) touched.insert(s);
    }
    for (CFGBlock* b : touched) mentions.noteBlock(b);
    memo.clear();
    oracleBuilt = false;
    static const bool verify = kVerify.asBool();
    if (verify) mentions.checkCovers(cfg, "LICM");
}

bool LoopInvariantCodeMotion::run(CFG& cfg, AnalysisManager& am) {
    CFG_DEBUG_PRINT("LICM", "%s: starting\n", cfg.function->name.c_str());

    bool modified = false;
    hoistedCount_ = 0;
    gateLive_ = LicmGateLiveness{};
    speculateVectorOps_ = !firstStayingLegacyInYmm(cfg);
    static const bool vectorMemory = kLicmVectorMemory.asBool();
    vectorMemory_ = vectorMemory && speculateVectorOps_;
    std::optional<VRegMinter> runMinter;
    { CFG_PASS_TIME("LICM::Minter"); runMinter.emplace(cfg); }
    minter_ = &*runMinter;

    if (rewriteInPlaceChains(cfg)) {
        am.invalidate(ChangeKind::Instrs);   // instructions moved; CFG and loops did not
        modified = true;
    }

    // vreg -> its defining instruction and def count, for the remat gate and
    // isStackSpeculatableLoad's single-def rule: asked of a few vregs per loop, so
    // answered from a MentionIndex (LicmDefs) instead of whole-function maps.
    std::optional<MentionIndex> mentionsBuilt;
    { CFG_PASS_TIME("LICM::DefMaps"); mentionsBuilt.emplace(cfg); }
    mentions_ = &*mentionsBuilt;
    std::optional<std::vector<std::pair<int64_t, int64_t>>> runCleanupObjects;
    cleanupObjects_ = &runCleanupObjects;
    LicmDefs defs(*mentionsBuilt, cfg);

    // Process each loop. Each processLoop leaves the cached analyses valid for the
    // IR it leaves behind (see its promotion block), so the next loop reuses them.
    for (auto& loop : cfg.loops) {
        bool m = processLoop(cfg, loop.get(), am, defs);
        if (m) { CFG_PASS_TIME("LICM::DefMaps"); defs.afterModifiedLoop(loop.get()); }
        modified |= m;
    }

    CFG_DEBUG_PRINT("LICM", "  %zu loops, %zu instructions hoisted\n",
                    cfg.loops.size(), hoistedCount_);
    return modified;
}

// Defined below, next to the store-promotion gate that also uses it: peak
// virtual-register pressure of one class across the loop body, from the shared
// pressure model. Forward-declared because the HOIST gate needs it too and runs first.
// `onPoint` (null: none) observes every counted point, its live lists collected.
static PressureResult loopPressure(CFG& cfg, LoopInfo* loop, AnalysisManager& am,
                                   LicmGateLiveness& gate, const VRegMinter& minter,
                                   std::function<void(const PressurePoint&)> onPoint);
static const KeptLiveness* licmKeptLiveness(CFG& cfg, AnalysisManager& am, LicmGateLiveness& gate,
                                            const VRegMinter& minter);
// Defined beside isSafeToHoist, whose speculation tiers it extends.
static bool isStackSpeculatableLoad(const Instruction& in, LicmDefs& defs);

// One processLoop: the loop, what the invariance fixpoint found, and the hoist decisions,
// under the names the phases use.
struct LicmLoopRun {
    LoopInvariantCodeMotion& licm;
    CFG& cfg;
    LoopInfo* loop;
    AnalysisManager& am;
    LicmDefs& defs;
    // vreg -> defining instruction, for the remat gate. Reads `defs`, which run() keeps
    // across loops; see LicmDefs.
    const DefLookup defOf;
    CFGBlock* preheader = nullptr;
    VRegSet loopDefs{};
    VRegSet multiDefs{};
    VRegSet selfWidenOnly{};
    std::shared_ptr<const MemorySSAResult> mssaPtr{};
    std::vector<std::pair<CFGBlock*, size_t>> invariantInstrs{};
    FlatSet<uint64_t> markedSet{};
    VRegSet invariantDefSet{};
    VRegMap<std::pair<const CFGBlock*, size_t>> invariantDefSite{};
    size_t insertPos = 0;
    VRegMap<std::vector<size_t>> invariantDefIdx{};
    std::vector<bool> willHoist{};
    std::vector<bool> rematDeclined{};
    // hoisted candidate -> operand defs that must be CLONED into the preheader
    // because they cannot be moved there.
    FlatMap<size_t, std::vector<size_t>> rematForUser{};
    VRegMap<int> useInLoop{};
    PhysRegSet loopWrittenAny{};   // every register the loop writes
    std::vector<size_t> emitOrder{};
    std::vector<std::vector<MemorySSAResult::HoistEdit::Item>> hoistSegments{};
    VRegSet clonedDefs{};   // in-loop defs a hoisted instruction now reads through a clone
    bool modified = false;

    // The pressure gate's register budget and running count.
    struct HoistBudget { int gprBudget; int xmmBudget; int curGpr; int curXmm; int declined; };

    // The loop's points near its pressure peak, so gateByGroup prices a group by what hoisting
    // it does to the PEAK: a hoisted value is live at every point of the loop, so it raises the
    // peak only where it is not seated already (the j loop's bound, computed in the k loop, is
    // live at the k loop's peak inside the j loop). A point is kept while its count is within
    // kPeakWindow of the running peak; `below*` is the largest count of a point not kept.
    static constexpr uint32_t kPeakWindow = 8;
    struct PeakPoint { uint32_t gpr, xmm; std::vector<VReg> gprLive, xmmLive; };
    struct GatePoints {
        std::vector<PeakPoint> points;
        uint32_t peakGpr = 0, peakXmm = 0, belowGpr = 0, belowXmm = 0;
        const ifrules::CopyValues* values = nullptr;   // the seats' copy roots; null: a vreg each
    };

    static uint64_t packKey(size_t blockId, size_t idx) {
        return (static_cast<uint64_t>(blockId) << 32) | static_cast<uint32_t>(idx);
    }
    // Candidate `j`'s instruction, or null when its index no longer names one.
    const Instruction* candInstr(size_t j) const {
        CFGBlock* b = invariantInstrs[j].first;
        const size_t k = invariantInstrs[j].second;
        if (!b->irBlock || k >= b->irBlock->instructions.size()) return nullptr;
        return &b->irBlock->instructions[k];
    }
    bool setUp();
    void findInvariants();
    void prepareHoist();
    bool decideHoists();
    bool anyToHoist() const;
    void declineLiveIntoHeader();
    void pressureGate();
    void gateEachInstr(HoistBudget& budget, VRegMap<int>& useByAccepted);
    void gateByGroup(HoistBudget& budget, const GatePoints& near);
    bool rematChainRec(size_t j, std::vector<size_t>& out, FlatSet<size_t>& seen,
                       int depth);
    bool rematChain(size_t j, std::vector<size_t>& out);
    void pruneClosure();
    void traceNotHoisted();
    void computeEmitOrder();
    void emitHoists();
    bool locationsPredateClones(const MemorySSAResult& mssa) const;
    void settleAnalyses();
    bool promote();
};

bool LoopInvariantCodeMotion::processLoop(CFG& cfg, LoopInfo* loop, AnalysisManager& am, LicmDefs& defs) {
    if (!loop || !loop->header) return false;
    LicmLoopRun r{*this, cfg, loop, am, defs, [&defs](VReg v) { return defs.first(v); }};
    if (!r.setUp()) return false;
    r.findInvariants();

    static const bool chainCensus = kLicmChainCensus.asBool();
    if (chainCensus)
        censusInPlaceChains(cfg, loop, r.loopDefs, r.multiDefs, r.invariantDefSet);
    if (r.invariantInstrs.empty()) {   // nothing to hoist, but the loop may still accumulate in memory
        static const bool promoteAlone = kLicmPromoteAlone.asBool();
        return promoteAlone && r.promote();
    }

    r.prepareHoist();
    CFG_PASS_TIME("LICM::Hoist");
    const bool anyLeft = [&]{ CFG_PASS_TIME("LICM::Decide");
                              return r.decideHoists(); }();
    if (!anyLeft) {   // the steps up to the promotion act only for a candidate to hoist
        if (cfgDebugActive()) r.traceNotHoisted();
        return r.promote();
    }
    static const bool licmPressureGate = kLicmPressureGate.asBool();
    if (licmPressureGate) { CFG_PASS_TIME("LICM::Gate");
                            r.pressureGate(); }
    { CFG_PASS_TIME("LICM::Prune");
      r.pruneClosure(); }
    if (cfgDebugActive()) r.traceNotHoisted();
    { CFG_PASS_TIME("LICM::EmitOrder");
      r.computeEmitOrder(); }
    { CFG_PASS_TIME("LICM::Emit");
      r.emitHoists(); }
    if (r.modified) { CFG_PASS_TIME("LICM::Settle");
                      r.settleAnalyses(); }
    const bool promoted = r.promote();

    // No invalidation here: the promotion block already invalidated after the hoist
    // and after each promotion, and whatever it rebuilt since (the last, failed
    // round) was built on the IR as it now stands. Invalidating again would make the
    // next loop rebuild MemorySSA, ReachingDefs and escape over unchanged IR -- once
    // per hoisting loop, the bulk of LICM's time on a function with many loops.
    return r.modified || promoted;
}

// The preheader, the loop's definitions and MemorySSA. False when the loop has no
// dedicated preheader to hoist into.
bool LicmLoopRun::setUp() {
    // Find preheader early — we need it for the use-dominates-preheader
    // safety check in isLoopInvariant, not just at hoist time. DEDICATED: a rotated
    // loop's guard also branches to the exit, so a hoist into it would run on the
    // path that skips the loop.
    preheader = [&]{ CFG_PASS_TIME("LICM::Preheader");
                     return loopDedicatedPreheader(loop); }();
    if (!preheader) return false;

    // Collect all VRegs defined in the loop, and those with multiple defs
    { CFG_PASS_TIME("LICM::LoopDefs");
      licm.collectLoopDefinitions(loop, loopDefs, multiDefs, selfWidenOnly); }

    // Identify WHICH loop every verdict below belongs to. Block LABELS are not
    // unique -- a nest emits several blocks all called `while.body`, so a
    // "def-site @while.body[10]" cannot be attributed to a loop by label alone.
    // Every block name in this pass therefore goes through `blockId`, which
    // appends the unique id. The MEMBER-ID SET here is the part that helper
    // cannot supply, and it is what distinguishes "this instruction is
    // genuinely variant here" from "this loop's block set wrongly contains an
    // enclosing block".
    if (cfgDebugActive()) {
        std::string ids;
        for (CFGBlock* b : loop->blocks) {
            if (!b) continue;
            if (!ids.empty()) ids += ",";
            ids += std::to_string(b->id);
        }
        CFG_DEBUG_PRINT("LICM", "  loop@%s preheader=%s blocks={%s}\n",
            blockId(loop->header).c_str(), blockId(preheader).c_str(), ids.c_str());
    }

    // MemorySSA drives load-hoist safety: a load is hoistable iff its nearest
    // may-aliasing clobber lives OUTSIDE the loop (dominates the preheader).
    // Cached by the AnalysisManager + reused across every isLoopInvariant query
    // below; rebuilt only when a prior loop's hoist invalidated it.
    mssaPtr = [&]{ CFG_PASS_TIME("LICM::MSSA");
                   return am.getResult<MemorySSAAnalysis>(cfg); }();
    return true;
}

// The loop-invariant instructions, iterated to convergence.
void LicmLoopRun::findInvariants() {
    const MemorySSAResult& mssa = *mssaPtr;

    // PROMOTION RUNS AFTER THE HOIST, AT THE END OF processLoop. Run first and
    // returning on success, it would forfeit this loop's hoisting for the round on
    // the argument that the pipeline re-runs LICM with fresh analysis -- wrong when
    // the re-run does not come, and the forfeited hoist can be a loop-invariant
    // pure CALL whose hoist removes the whole loop body.
    //
    // BOTH REFERENCE COMPILERS ORDER IT THIS WAY, and say why:
    //
    //   * LLVM's LICM (llvm/lib/Transforms/Scalar/LICM.cpp) runs
    //     `sinkRegion` then `hoistRegion` and only then promotion, commented
    //     "Now that all loop invariants have been removed from the loop, promote
    //     any memory references to scalars that we can." Promotion there also
    //     iterates INTERNALLY -- `do { ... } while (LocalPromoted)` -- because
    //     "Promoting one set of accesses may make the pointers for another set
    //     loop invariant", rather than depending on an outer re-run.
    //   * gcc's LIM (gcc/tree-ssa-loop-im.cc) splits analysis from transform:
    //     `compute_invariantness`, then `do_store_motion` ("Force the necessary
    //     invariants to be moved out of the loops as well"), then
    //     `move_computations_worker`. Its `force_move_till` is literal -- store
    //     motion ADDS to the move set instead of invalidating it.
    //
    // So a promotion must never cost a hoist. Hoisting first also delivers gcc's
    // refinement for free on the common shape: an address computed in the loop but
    // invariant is in the preheader by the time promotion looks, so such a candidate
    // does not die on "address defined in loop (not invariant)".

    // Find loop-invariant instructions (iterative until convergence). Two O(1)
    // side structures track membership so the fixpoint stays linear per round on
    // big functions (ast.phorm _read_node: ~6400 instrs): `markedSet` (packed
    // block-id:instr-idx) replaces a per-instruction linear scan of
    // invariantInstrs for the already-marked test, and `invariantDefSet` (the
    // vregs DEFINED by a marked instruction) lets isLoopInvariant test a use's
    // invariance in O(1) instead of scanning invariantInstrs per use. Both grow
    // in lockstep with invariantInstrs.
    bool changed = true;

    { CFG_PASS_TIME("LICM::Fixpoint");
    while (changed) {
        changed = false;

        for (CFGBlock* block : loop->blocks) {
            if (!block->reachable) continue;

            size_t instrIdx = 0;
            for (const Instruction& instr : block->irBlock->instructions) {
                // Skip if already marked
                if (markedSet.count(packKey(block->id, instrIdx))) {
                    ++instrIdx;
                    continue;
                }

                if (licm.isLoopInvariant(instr, *cfg.function, loop, loopDefs,
                                    multiDefs, selfWidenOnly, invariantDefSet, invariantDefSite,
                                    preheader, mssa,
                                    block, instrIdx)) {
                    invariantInstrs.push_back({block, instrIdx});
                    markedSet.insert(packKey(block->id, instrIdx));
                    VReg d = InstrAccess::getDef(instr);
                    if (d != NO_REG) {
                        invariantDefSet.insert(d);
                        invariantDefSite[d] = {block, instrIdx};
                    }
                    changed = true;
                }
                ++instrIdx;
            }
        }
    }
    }
}

// Dependency order, the preheader insertion point, and every candidate def of each vreg.
void LicmLoopRun::prepareHoist() {
    // Sort by block ID and instruction index to maintain dependency order
    std::sort(invariantInstrs.begin(), invariantInstrs.end(),
        [](const auto& a, const auto& b) {
            if (a.first->id != b.first->id) return a.first->id < b.first->id;
            return a.second < b.second;
        });

    // Pin the insertion position ONCE at the original end of the preheader
    // (before any existing terminator). Every hoisted instruction is inserted
    // at this same position. Because we iterate invariantInstrs in REVERSE
    // (required to keep the erase indices in each source block stable), a
    // fixed insertPos preserves the original forward order in the preheader
    // after all insertions complete:
    //
    //     iter 1 (last inv): insert at pos N   → [..., last, JMP]
    //     iter 2          :  insert at pos N   → [..., 2nd-last, last, JMP]
    //     iter k          :  insert at pos N   → [..., 1st, 2nd, ..., last, JMP]
    //
    // Recomputing insertPos = size-1 per insert would land later inserts to
    // the RIGHT of earlier ones -- the iteration order, which under reverse
    // iteration is the REVERSE of the original loop order -- and break data
    // dependencies between hoisted producer/consumer pairs (a MOV_RI loading
    // a constant into a GPR after the MOVQ_XR that moves the GPR into an XMM).
    insertPos = insertPosBeforeTerminators(preheader->irBlock->instructions);

    // Forward pre-pass: decide which candidates we'll actually hoist.
    // `isLoopInvariant` may have judged an instruction invariant on the
    // strength of its uses being defined by OTHER invariant instructions in
    // the loop. But `isSafeToHoist` (called per-instruction below) can
    // independently reject any of those producer instructions — e.g. a
    // MOV_RI whose original block doesn't dominate every loop exit and
    // whose op isn't in the speculative-hoist allow-list. If we then hoist
    // a consumer (say SUB_RR) without its producer (MOV_RI), the consumer
    // ends up at the preheader reading a vreg that has no definition there
    // -- the producer was erased from the body but never re-inserted at the
    // preheader.
    //
    // Compute a `willHoist[i]` bit per candidate by iterating to fixed
    // point: a candidate is hoist-able iff (a) it passes `isSafeToHoist`
    // AND (b) every one of its uses is either defined outside the loop or
    // by ANOTHER candidate that's also hoist-able. Then the reverse hoist
    // pass below only acts on the survivors.
    // EVERY candidate def of a vreg, not just one: a single entry per vreg keeps
    // one def of a vreg defined TWICE among the candidates, and the other is
    // invisible to the closure below.
    //
    // That is reachable because this IR is NOT SSA and because `multiDefs` does
    // not catch it: `collectLoopDefinitions` deliberately excludes an IN-PLACE
    // SELF-WIDEN (`movx vX, vX`) from `realDefs`, so the pair "assign vX ; widen
    // vX in place" counts as ONE real def and never reaches `multiDefs` -- while
    // still being two entries here.
    //
    // A self-widen is also its own producer, so a single entry naming it would
    // point the self-widen AT ITSELF: the closure asks "is my operand's def
    // hoisted", finds the self-widen, sees it is, and keeps it -- while the
    // assignment that actually produces the value stays in the loop, and the
    // preheader reads a vreg nothing defined there (`movx v36, v36` hoisted,
    // `mov v36, v40` left behind).
    //
    // Not the def tallies `collectLoopDefinitions` already keeps (`realDefs`,
    // `selfWidenDefs`): "this vreg is assigned and also widened in place" is a
    // COARSER question, and rejecting on it would also refuse a pair whose
    // assignment is itself hoistable and could travel with it. Asking instead
    // "did any def of this use actually stay behind" declines exactly the unsafe
    // cases and keeps the rest, and the closure needs the candidate INDEX anyway
    // to reach the promote/remat paths.
    //
    // `InstrAccess::getDef` and the pass's own `defOf` are both single-def by
    // construction (the latter `emplace`s, so it keeps the FIRST), so neither
    // could answer this without the same widening.
    for (size_t i = 0; i < invariantInstrs.size(); ++i) {
        if (const Instruction* in = candInstr(i)) {
            VReg d = InstrAccess::getDef(*in);
            if (d != NO_REG) invariantDefIdx[d].push_back(i);
        }
    }
}

// The first `willHoist` verdict per candidate: safe to hoist, and worth it. False when no
// candidate is left.
bool LicmLoopRun::decideHoists() {
    const bool rematGate = !kSkipLicmRematGate;
    static const bool speculateStackLoads = kLicmSpeculateStackLoads.asBool();
    willHoist.assign(invariantInstrs.size(), false);
    rematDeclined.assign(invariantInstrs.size(), false);

    // In-loop use counts. Built HERE, not inside the pressure gate below, because
    // the remat gate in the very next loop asks the same question -- one map, two
    // consumers. The gate's `useByAccepted` companion stays down there because it
    // depends on `willHoist`, which nothing has decided yet at this point.
    for (CFGBlock* LB : loop->blocks) {
        if (!LB->reachable || !LB->irBlock) continue;
        for (const Instruction& ins : LB->irBlock->instructions) {
            VRegList uses;
            InstrAccess::getAllUses(ins, uses);
            for (VReg u : uses)
                if (u != NO_REG) ++useInLoop[u];
        }
    }

    for (size_t i = 0; i < invariantInstrs.size(); ++i) {
        CFGBlock* b = invariantInstrs[i].first;
        size_t k = invariantInstrs[i].second;
        if (k >= b->irBlock->instructions.size()) continue;
        const Instruction& cand = b->irBlock->instructions[k];
        // Decline trivially-rematerializable candidates (see kSkipLicmRematGate):
        // recompute-at-use is as cheap as the hoist and avoids pinning a register
        // / blocking address-mode folding. The closure pass below then drops any
        // derived candidate left depending on a non-hoisted root.
        //
        // ONLY WHEN THE VALUE IS READ INSIDE THE LOOP. Both reasons above are
        // about the loop's interior -- there must be an in-loop use to recompute
        // at, and an in-loop address-mode fold to keep available -- and neither
        // exists when no instruction in the loop reads the value. Such a value is
        // live from its def to the loop exit either way, so declining pins exactly
        // the same register and buys nothing; all it does is re-execute the
        // materialization once per iteration (a bounds-checked `at()` loop's
        // `_bounds_fail` message pointer, a RODATA_ADDR in the header read only by
        // the phi in the cold failure block, would stay there and be duplicated by
        // the unroller once per copy).
        //
        // LLVM hoists a trivially-rematerializable instruction unconditionally,
        // "providing the register allocator can just pull them down again when
        // needed" (MachineLICM IsProfitableToHoist), and declines a cheap one only
        // on HasLoopPHIUse -- a phi use INSIDE the loop, needing a copy once the
        // live range is extended. A phi in a block outside the loop is not that.
        if (rematGate) {
            VReg d = InstrAccess::getDef(cand);
            if (d != NO_REG && useInLoop.count(d) != 0 &&
                isRematerializable(d, defOf, /*argSlots=*/nullptr, 0)) {
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("LICM",
                                    "      DECLINE %s : rematerializable root (%d in-loop use(s))\n",
                                    renderInstr(cand).c_str(), useInLoop[d]);
                // Remember WHY it was declined. The decline is about this
                // candidate not being worth hoisting on its own; it says nothing
                // about whether it is SAFE to hoist, and the closure below needs
                // that distinction to avoid punishing whatever depends on it.
                rematDeclined[i] = true;
                continue;
            }
        }
        CFGBlock* undominatedExit = nullptr;
        const HoistSafety safety = licm.hoistSafety(b, loop, cand, undominatedExit);
        if (hoistSafetyAllows(safety) ||
            (speculateStackLoads && isStackSpeculatableLoad(cand, defs))) {
            willHoist[i] = true;
        } else if (cfgDebugActive()) {
            // The rule that refused it, and the block's place: "not safe" alone is a dead end.
            CFG_DEBUG_PRINT("LICM",
                "      DECLINE %s : not safe to hoist: %s (in %s, header=%s%s%s%s)\n",
                renderInstr(cand).c_str(), hoistSafetyName(safety),
                blockId(b).c_str(), blockId(loop->header).c_str(),
                b == loop->header ? "" : " -- NOT the header",
                undominatedExit ? ", does not dominate exiting " : "",
                undominatedExit ? blockId(undominatedExit).c_str() : "");
        }
    }

    // Asked last, and only with a candidate left: it brings the kept liveness up to date.
    if (!anyToHoist()) return false;
    declineLiveIntoHeader();
    return anyToHoist();
}

bool LicmLoopRun::anyToHoist() const {
    return std::find(willHoist.begin(), willHoist.end(), true) != willHoist.end();
}

// WHAT IS LIVE INTO THE HEADER cannot be hoisted's destination. This IR is not SSA: a
// def writes a register that may already hold a value. Hoisting moves the write to
// before the loop's first instruction, so a register whose value from before the loop
// is still read -- inside the loop before the def, or after it along a path that skips
// the def -- would read the hoisted value instead. Both tiers of isSafeToHoist argue
// about whether the def may RUN early (it cannot trap; its block dominates the exits),
// neither about what it OVERWRITES; for a fresh value that question does not arise,
// which is why speculation is sound for LLVM's SSA and was not here (`a = 0.92` under
// a branch that never runs, hoisted over the `a = 0.0` the return read).
void LicmLoopRun::declineLiveIntoHeader() {
    const KeptLiveness* kept = licmKeptLiveness(cfg, am, licm.gateLive_, *licm.minter_);
    const BitVector headerLiveIn = kept ? kept->liveInOf(*loop->header) : BitVector{};
    for (size_t i = 0; i < invariantInstrs.size(); ++i) {
        const Instruction* cand = candInstr(i);
        if (!cand) continue;
        // EXCEPT AN IN-PLACE WIDEN (`movsxd v21, v21`, an outer IV widened to index the
        // inner loop): it writes its register's own value back, only wider, so running it
        // once before the loop leaves every reader the value it read -- and its register is
        // live in by construction, the widen reading it. (collectLoopDefinitions draws the
        // same line: a self-widen is not an assignment.)
        const VReg d = InstrAccess::getDef(*cand);
        const bool selfWiden = cand->op == Op::MOVX_RR && cand->rd == cand->rs1;
        if (!kept || (!selfWiden && d != NO_REG && static_cast<size_t>(d.num()) < headerLiveIn.size() &&
                      headerLiveIn.test(static_cast<size_t>(d.num())))) {
            if (cfgDebugActive())
                CFG_DEBUG_PRINT("LICM", "      DECLINE %s : %s\n", renderInstr(*cand).c_str(),
                                kept ? "its destination is live into the loop" : "no liveness");
            // A remat decline goes too: it lets the closure take the def along for a hoisted
            // user, and this one may not move for anyone.
            willHoist[i] = false;
            rematDeclined[i] = false;
        }
    }
}

    // ------------------------------------------------------------------
    // PRESSURE GATE (kLicmPressureGate). Hoisting pins the hoisted value in a
    // register across the WHOLE loop, so hoisting without a budget manufactures
    // a pressure cliff at the loop head that the spiller then has to undo. The
    // remat gate above declines a CATEGORY (constant/address-rooted chains, whose
    // recompute is as cheap as the move) but says nothing about QUANTITY; this
    // bounds every other shape -- many invariant loads, invariant arithmetic --
    // as store promotion is bounded.
    //
    // The per-candidate delta, LLVM MachineLICM's shape (RegPressureDelta over
    // the candidate's def and operands) rather than a flat +1:
    //
    //   inc  = 1 if the def still has an in-loop use once this set is hoisted
    //          (an accepted candidate's def that only feeds OTHER accepted
    //          candidates lives entirely in the preheader and costs nothing).
    //   dec  = operands that are loop-invariant AND used exactly once in the
    //          loop -- by this instruction. Hoisting it takes their last in-loop
    //          use with it, so they stop needing a register across the loop.
    //
    // dec matters: `t = a + b` on invariant a,b is inc=1 dec=2, a net RELIEF of
    // one register. A flat +1 model would decline it, which is worse than having
    // no gate. Operands used more than once score dec=0 (their other uses may or
    // may not be hoisted, and the order-dependence is not worth resolving) --
    // that understates the saving, so the gate errs toward declining.
    //
    // A declined candidate is fed through the SAME willHoist closure the remat
    // gate uses, so any consumer left depending on it is dropped too -- the
    // correctness mechanism is shared, not re-implemented here.
void LicmLoopRun::pressureGate() {
    {
        // Candidate index by (block, idx), so the accepted-test below is a hash
        // lookup rather than a scan of invariantInstrs per instruction.
        FlatMap<uint64_t, size_t> candAt;
        candAt.reserve(invariantInstrs.size() * 2);
        for (size_t j = 0; j < invariantInstrs.size(); ++j)
            candAt[packKey(invariantInstrs[j].first->id, invariantInstrs[j].second)] = j;

        // Which uses belong to still-accepted candidates. The plain in-loop use
        // count lives above the remat gate, which reads it too; only this half
        // needs `willHoist`.
        VRegMap<int> useByAccepted;
        for (CFGBlock* LB : loop->blocks) {
            if (!LB->reachable || !LB->irBlock) continue;
            for (size_t k = 0; k < LB->irBlock->instructions.size(); ++k) {
                const Instruction& ins = LB->irBlock->instructions[k];
                auto cit = candAt.find(packKey(LB->id, k));
                if (cit == candAt.end() || !willHoist[cit->second]) continue;
                VRegList uses;
                InstrAccess::getAllUses(ins, uses);
                for (VReg u : uses)
                    if (u != NO_REG) ++useByAccepted[u];
            }
        }

        // Default is the allocator's own k less one for margin, not a literal
        // 14: that number is only "16 - RSP - 1" under frame-pointer OMISSION.
        // Framed, RBP is reserved too and k is 14, so a literal 14 would be k
        // exactly, with no margin. allocatableGprCount is the same call the
        // colorer is built with.
        // (The XMM default stays 15 = 16 - 1: no frame policy touches XMM.)
        static const int gprBudgetFlag = kLicmHoistGprBudget.asInt();
        static const int xmmBudgetFlag = kLicmHoistXmmBudget.asInt();
        const int gprBudget = gprBudgetFlag >= 0
                                  ? gprBudgetFlag
                                  : static_cast<int>(allocatableGprCount(
                                        cfg.function && cfg.function->useRspAddressing)) - 1;
        const int xmmBudget = xmmBudgetFlag >= 0 ? xmmBudgetFlag : 15;
        // Traced: WHERE the GPR peak is and what is live there, the first point reaching it,
        // so a gate decline can be checked against the IR rather than taken on its number.
        struct PeakAt { CFGBlock* block = nullptr; size_t idx = 0; uint32_t gpr = 0; std::vector<VReg> live; };
        PeakAt peakAt;
        const bool tracing = cfgDebugActive();
        GatePoints near;
        uint32_t runGpr = 0, runXmm = 0;
        auto observe = [&](const PressurePoint& p) {
            if (tracing && (p.gpr > peakAt.gpr || !peakAt.block)) peakAt = {p.block, p.idx, p.gpr, p.gprLive};
            runGpr = std::max(runGpr, p.gpr);
            runXmm = std::max(runXmm, p.xmm);
            if ((runGpr && p.gpr + kPeakWindow >= runGpr) || (runXmm && p.xmm + kPeakWindow >= runXmm)) {
                near.points.push_back({p.gpr, p.xmm, p.gprLive, p.xmmLive});
            } else {
                near.belowGpr = std::max(near.belowGpr, p.gpr);
                near.belowXmm = std::max(near.belowXmm, p.xmm);
            }
        };
        const PressureResult loopPeak = loopPressure(cfg, loop, am, licm.gateLive_, *licm.minter_, observe);
        // A point kept before the running peak rose may have fallen out of the window: it then
        // only bounds what the points not kept can reach.
        near.peakGpr = loopPeak.peakGpr;
        near.peakXmm = loopPeak.peakXmm;
        {
            std::vector<PeakPoint> kept;
            for (PeakPoint& pt : near.points) {
                if ((near.peakGpr && pt.gpr + kPeakWindow >= near.peakGpr) ||
                    (near.peakXmm && pt.xmm + kPeakWindow >= near.peakXmm)) {
                    kept.push_back(std::move(pt));
                } else {
                    near.belowGpr = std::max(near.belowGpr, pt.gpr);
                    near.belowXmm = std::max(near.belowXmm, pt.xmm);
                }
            }
            near.points = std::move(kept);
        }
        if (pressureSeatsCopyValues() && licm.gateLive_.kept)
            near.values = licm.gateLive_.kept->seatValues.get();
        if (cfgDebugActive() && peakAt.block) {
            std::string live;
            for (VReg v : peakAt.live) live += " v" + std::to_string(v.num());
            const auto& ins = peakAt.block->irBlock->instructions;
            CFG_DEBUG_PRINT("LICM", "    gate: loop@%s GPR peak %u at %s[%zu] (%s), live:%s\n",
                            blockId(loop->header).c_str(), peakAt.gpr, blockId(peakAt.block).c_str(),
                            peakAt.idx, peakAt.idx < ins.size() ? renderInstr(ins[peakAt.idx]).c_str() : "block end",
                            live.c_str());
        }
        HoistBudget budget{gprBudget, xmmBudget, static_cast<int>(loopPeak.peakGpr),
                           static_cast<int>(loopPeak.peakXmm), 0};
        const int baseGpr = budget.curGpr, baseXmm = budget.curXmm;

        // PRICE A DEPENDENCY CHAIN AS ONE ITEM, not instruction by instruction.
        //
        // A per-instruction gate walks candidates in dependency order, so it
        // meets every PRODUCER before the CONSUMER that justifies it. Each
        // producer costs +1 (its def pins a register across the loop) while the
        // consumer is usually cheap or free (hoisting it takes its operands'
        // last in-loop uses with it, so `dec` cancels `inc`). At the budget it
        // accepts the whole cheap prefix and refuses exactly the one instruction
        // worth moving -- strictly worse than declining the lot: the registers
        // are spent and no per-iteration work is removed.
        //
        // binary_search is the case: `keys[k]`'s widen + two shifts + address
        // add + load are 8 candidates, and taking 6 while refusing the address
        // add and THE LOAD leaves three new long-lived values and the load still
        // in the innermost loop. gcc hoists the LOAD and holds one register with
        // the VALUE; address arithmetic has no worth apart from the load it
        // feeds, and a per-instruction gate cannot express that.
        //
        // A group is a connected component of the candidate def-use graph. Its
        // net delta is far below the sum of its prefixes because the intermediate
        // values die in the preheader and never reach the loop at all. The
        // accounting is the SAME inc/dec rule, generalised from one instruction
        // to a set.
        //
        // `=0` is the per-instruction gate (gateEachInstr), and it has to be:
        // collapsing groups to singletons is NOT the same thing. Its `inc` asks
        // whether d's readers are among ALL accepted candidates
        // (`useByAccepted`); a singleton group can only see its own uses, so it
        // would charge +1 for a def whose every reader is leaving too --
        // strictly fewer hoists.
        static const bool gateChain = kLicmGateChain.asBool();
        if (gateChain) { CFG_PASS_TIME("LICM::Gate.Group"); gateByGroup(budget, near); }
        else           gateEachInstr(budget, useByAccepted);
        if (budget.declined && cfgDebugActive())
            CFG_DEBUG_PRINT("LICM",
                "  %s: pressure gate declined %d/%zu hoist(s) "
                "(gpr %d->%d/%d, xmm %d->%d/%d)\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                budget.declined, invariantInstrs.size(),
                baseGpr, budget.curGpr, gprBudget, baseXmm, budget.curXmm, xmmBudget);
    }
}

// The per-instruction gate (licm-gate-chain=0): each candidate priced alone.
void LicmLoopRun::gateEachInstr(HoistBudget& budget, VRegMap<int>& useByAccepted) {
            auto& [gprBudget, xmmBudget, curGpr, curXmm, declined] = budget;
            for (size_t i = 0; i < invariantInstrs.size(); ++i) {
                if (!willHoist[i]) continue;
                CFGBlock* b2 = invariantInstrs[i].first;
                size_t k2 = invariantInstrs[i].second;
                if (k2 >= b2->irBlock->instructions.size()) continue;
                const Instruction& I = b2->irBlock->instructions[k2];
                VReg d = InstrAccess::getDef(I);
                // Class of the register this hoist would pin: the def's. A
                // def-less candidate cannot pin one, so it is charged to neither.
                const bool isXmm = d != NO_REG &&
                                   InstrAccess::isXmmVirtual(d, cfg.function);
                int inc = 0;
                if (d != NO_REG) {
                    // Uses of d inside the loop that will NOT leave with it.
                    auto tot = useInLoop.find(d);
                    auto acc = useByAccepted.find(d);
                    const int totalUses = tot == useInLoop.end() ? 0 : tot->second;
                    const int movedUses = acc == useByAccepted.end() ? 0 : acc->second;
                    if (totalUses > movedUses) inc = 1;
                }
                int dec = 0;
                VRegList uses;
                InstrAccess::getAllUses(I, uses);
                for (VReg u : uses) {
                    if (u == NO_REG || loopDefs.count(u)) continue;   // not invariant
                    auto it2 = useInLoop.find(u);
                    if (it2 != useInLoop.end() && it2->second == 1) ++dec;
                }
                const int delta = inc - dec;
                int& cur = isXmm ? curXmm : curGpr;
                const int bud = isXmm ? xmmBudget : gprBudget;
                if (delta > 0 && cur + delta > bud) {
                    willHoist[i] = false;
                    ++declined;
                    // This candidate stays in the loop, so its operands keep
                    // their in-loop uses -- undo its contribution to the moved-
                    // use counts or a later candidate's `inc` reads as free.
                    for (VReg u : uses)
                        if (u != NO_REG) {
                            auto a2 = useByAccepted.find(u);
                            if (a2 != useByAccepted.end() && a2->second > 0) --a2->second;
                        }
                    continue;
                }
                cur += delta;
            }
}

// The chain-aware gate: each connected component of the candidate def-use graph priced
// as one item (see pressureGate).
void LicmLoopRun::gateByGroup(HoistBudget& budget, const GatePoints& near) {
        auto& [gprBudget, xmmBudget, curGpr, curXmm, declined] = budget;
        // Candidate index that DEFINES each vreg, for the def-use edges.
        VRegMap<size_t> defCand;
        for (size_t j = 0; j < invariantInstrs.size(); ++j) {
            const Instruction* Ij = candInstr(j);
            if (!Ij) continue;
            VReg dj = InstrAccess::getDef(*Ij);
            if (dj != NO_REG) defCand[dj] = j;
        }

        // Union-find over candidate indices.
        std::vector<size_t> parent(invariantInstrs.size());
        for (size_t j = 0; j < parent.size(); ++j) parent[j] = j;
        std::function<size_t(size_t)> findRoot = [&](size_t x) -> size_t {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        auto unite = [&](size_t a, size_t b) {
            size_t ra = findRoot(a), rb = findRoot(b);
            if (ra != rb) parent[rb] = ra;
        };
        {
            for (size_t j = 0; j < invariantInstrs.size(); ++j) {
                const Instruction* Ij = candInstr(j);
                if (!Ij) continue;
                VRegList uses;
                InstrAccess::getAllUses(*Ij, uses);
                for (VReg u : uses) {
                    if (u == NO_REG) continue;
                    auto dc = defCand.find(u);
                    if (dc != defCand.end()) unite(j, dc->second);
                }
            }
        }

        // Members per group, in candidate order so the decision is deterministic.
        std::map<size_t, std::vector<size_t>> groups;
        for (size_t j = 0; j < invariantInstrs.size(); ++j) {
            if (!willHoist[j] || !candInstr(j)) continue;
            groups[findRoot(j)].push_back(j);
        }

        // PRICE EVERY GROUP FIRST, THEN CHOOSE. Taking groups in index order and
        // stopping at the budget spends it on whichever happened to come first,
        // which is the same positional accident the per-instruction pass made one
        // level up. With every price in hand the budget can go to the groups that
        // remove the most work per register, and the ones that cost NOTHING can be
        // taken unconditionally instead of being crowded out by an expensive
        // neighbour that merely sorted earlier.
        // `charged`: defs still read in the loop (each pins a register across it); `credited`:
        // invariant operands whose last in-loop use leaves with the group. Kept for the trace.
        // `internal`: defs read only by fellow members, whose in-loop ranges vanish with it.
        // `model`: how the deltas were priced, for the trace.
        struct GroupCost { std::vector<size_t> members; int dGpr; int dXmm;
                           std::vector<VReg> charged, credited, internal; const char* model;
                           int incDecGpr, incDecXmm; };

        // The group's deltas AT THE PEAK, replacing inc - dec where the kept points allow: after
        // the hoist a charged def is live at every point (seated once with its copies), and the
        // credited operands and internal defs are gone from the loop. A point not kept rises by
        // at most the charged count. inc - dec stays when a group charges more than the window
        // covers, or when recounting a point's seats from its live list disagrees with the walk.
        static const bool byPeak = kLicmGatePeak.asBool();
        auto rootOf = [&](VReg v) { return near.values ? near.values->rootOf(v) : v; };
        // EACH POINT SUMMARISED ONCE, not once per group: its live values (sorted), how many of
        // them share each seat (copy root), and its seat count. Rebuilding a hash set of the
        // point's live values for every group made the gate groups x points x live -- 171M
        // insertions and 2.7 s of a cold server_demo compile, 1.3 s in ws_connection alone
        // (689 groups, ~5900 kept points). With the summary a group's price at a point costs
        // only the values the group moves, and the answer is the same set count.
        struct PointSeats {
            std::vector<VReg> live;                              // sorted, unique
            std::vector<std::pair<VReg, uint32_t>> perSeat;      // root -> live values on it, sorted
            uint32_t seats = 0;
        };
        auto summarise = [&](const std::vector<VReg>& liveIn) {
            PointSeats s;
            s.live = liveIn;
            std::sort(s.live.begin(), s.live.end());
            s.live.erase(std::unique(s.live.begin(), s.live.end()), s.live.end());
            std::vector<VReg> roots;
            roots.reserve(s.live.size());
            for (VReg v : s.live) roots.push_back(rootOf(v));
            std::sort(roots.begin(), roots.end());
            for (VReg r : roots) {
                if (!s.perSeat.empty() && s.perSeat.back().first == r) ++s.perSeat.back().second;
                else s.perSeat.push_back({r, 1});
            }
            s.seats = static_cast<uint32_t>(s.perSeat.size());
            return s;
        };
        // Built at the first group the peak model prices. `pointsAgree`: every point's seat
        // count equals the walk's -- independent of the group, so asked once.
        std::vector<PointSeats> seatsG, seatsX;
        bool summarised = false, pointsAgree = true;
        auto ensureSummaries = [&] {
            if (summarised) return;
            summarised = true;
            seatsG.reserve(near.points.size());
            seatsX.reserve(near.points.size());
            for (const PeakPoint& p : near.points) {
                seatsG.push_back(summarise(p.gprLive));
                seatsX.push_back(summarise(p.xmmLive));
                if (seatsG.back().seats != p.gpr || seatsX.back().seats != p.xmm) pointsAgree = false;
            }
        };
        // The point's seats once `leaving` is gone from it and `add` is live at it: the size of
        // { root(v) : v live, v not leaving } u { root(c) : c in add }.
        std::vector<std::pair<VReg, uint32_t>> dropped;   // root -> live values leaving it
        std::vector<VReg> added;
        auto seatsAfter = [&](const PointSeats& s, const VRegSet& leaving,
                              const std::vector<VReg>& leavingList, const std::vector<VReg>& add) {
            dropped.clear();
            auto drop = [&](VReg v) {
                const VReg r = rootOf(v);
                for (auto& d : dropped) if (d.first == r) { ++d.second; return; }
                dropped.push_back({r, 1});
            };
            // Whichever side is smaller is walked; both name the same values.
            if (leavingList.size() < s.live.size()) {
                for (VReg v : leavingList)
                    if (std::binary_search(s.live.begin(), s.live.end(), v)) drop(v);
            } else {
                for (VReg v : s.live) if (leaving.count(v)) drop(v);
            }
            auto onSeat = [&](VReg r) -> uint32_t {
                auto it = std::lower_bound(s.perSeat.begin(), s.perSeat.end(), r,
                                           [](const std::pair<VReg, uint32_t>& e, VReg k) { return e.first < k; });
                return it != s.perSeat.end() && it->first == r ? it->second : 0;
            };
            auto droppedOf = [&](VReg r) -> uint32_t {
                for (const auto& d : dropped) if (d.first == r) return d.second;
                return 0;
            };
            uint32_t n = s.seats;
            for (const auto& d : dropped) if (d.second == onSeat(d.first)) --n;
            added.clear();
            for (VReg c : add) {
                const VReg r = rootOf(c);
                if (onSeat(r) > droppedOf(r)) continue;                              // still held
                if (std::find(added.begin(), added.end(), r) != added.end()) continue;
                added.push_back(r);
                ++n;
            }
            return n;
        };
        auto peakDeltas = [&](GroupCost& G) {
            if (!byPeak || near.points.empty()) return;
            std::vector<VReg> leavingList(G.credited.begin(), G.credited.end());
            leavingList.insert(leavingList.end(), G.internal.begin(), G.internal.end());
            VRegSet leaving(leavingList.begin(), leavingList.end());
            leavingList.assign(leaving.begin(), leaving.end());
            std::vector<VReg> addG, addX;
            for (VReg c : G.charged) (InstrAccess::isXmmVirtual(c, cfg.function) ? addX : addG).push_back(c);
            if (addG.size() > kPeakWindow || addX.size() > kPeakWindow) {
                G.model = "inc-dec (more charged defs than the peak window)";
                return;
            }
            ensureSummaries();
            uint32_t newG = near.belowGpr + static_cast<uint32_t>(addG.size());
            uint32_t newX = near.belowXmm + static_cast<uint32_t>(addX.size());
            for (size_t i = 0; i < near.points.size(); ++i) {
                newG = std::max(newG, seatsAfter(seatsG[i], leaving, leavingList, addG));
                newX = std::max(newX, seatsAfter(seatsX[i], leaving, leavingList, addX));
            }
            if (!pointsAgree) {
                G.model = "inc-dec (a point's recount disagrees with the walk)";
                return;
            }
            G.dGpr = static_cast<int>(newG) - static_cast<int>(near.peakGpr);
            G.dXmm = static_cast<int>(newX) - static_cast<int>(near.peakXmm);
            G.model = "peak";
        };
        std::vector<GroupCost> priced;
        priced.reserve(groups.size());

        for (auto& g : groups) {
            const std::vector<size_t>& members = g.second;
            // Uses of each vreg made BY THIS GROUP -- what would leave with it.
            VRegMap<int> usesByGroup;
            for (size_t j : members) {
                const Instruction* Ij = candInstr(j);
                if (!Ij) continue;
                VRegList uses;
                InstrAccess::getAllUses(*Ij, uses);
                for (VReg u : uses) if (u != NO_REG) ++usesByGroup[u];
            }

            int incGpr = 0, incXmm = 0, decGpr = 0, decXmm = 0;
            std::vector<VReg> charged, credited, internal;
            for (size_t j : members) {
                const Instruction* Ij = candInstr(j);
                if (!Ij) continue;
                VReg d = InstrAccess::getDef(*Ij);
                if (d == NO_REG) continue;      // pins nothing, charged to neither
                auto tot = useInLoop.find(d);
                const int totalUses = tot == useInLoop.end() ? 0 : tot->second;
                auto mv = usesByGroup.find(d);
                const int movedUses = mv == usesByGroup.end() ? 0 : mv->second;
                // A def read only by fellow members leaves entirely: its value
                // never exists inside the loop, so it pins nothing.
                if (totalUses > movedUses) {
                    if (InstrAccess::isXmmVirtual(d, cfg.function)) ++incXmm; else ++incGpr;
                    charged.push_back(d);
                } else {
                    internal.push_back(d);
                }
            }
            for (const auto& uc : usesByGroup) {
                const VReg u = uc.first;
                if (loopDefs.count(u)) continue;              // not invariant
                if (defCand.count(u)) continue;               // internal to the group
                auto it2 = useInLoop.find(u);
                // Its LAST in-loop use leaves with the group.
                if (it2 != useInLoop.end() && it2->second == uc.second) {
                    if (InstrAccess::isXmmVirtual(u, cfg.function)) ++decXmm; else ++decGpr;
                    credited.push_back(u);
                }
            }

            GroupCost G{ members, incGpr - decGpr, incXmm - decXmm, std::move(charged),
                         std::move(credited), std::move(internal), "inc-dec",
                         incGpr - decGpr, incXmm - decXmm };
            peakDeltas(G);
            priced.push_back(std::move(G));
        }

        // Free groups first (they cost no register, so no ordering can regret
        // them), then most instructions removed per register spent. The
        // cross-multiply is benefitA/costA > benefitB/costB without the division.
        std::vector<size_t> order(priced.size());
        for (size_t j = 0; j < order.size(); ++j) order[j] = j;
        auto costOf = [](const GroupCost& G) {
            return (G.dGpr > 0 ? G.dGpr : 0) + (G.dXmm > 0 ? G.dXmm : 0);
        };
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const int ca = costOf(priced[a]), cb = costOf(priced[b]);
            if ((ca == 0) != (cb == 0)) return ca == 0;
            if (ca == 0) return false;                  // both free: keep order
            return static_cast<long long>(priced[a].members.size()) * cb >
                   static_cast<long long>(priced[b].members.size()) * ca;
        });

        // A group's members, then what it was charged and credited, for the trace.
        auto describe = [&](const GroupCost& G) {
            std::string s;
            for (size_t j : G.members)
                if (const Instruction* Ij = candInstr(j)) s += "\n        member " + renderInstr(*Ij);
            s += "\n        charged:";
            for (VReg v : G.charged) s += " v" + std::to_string(v.num());
            s += "  credited:";
            for (VReg v : G.credited) s += " v" + std::to_string(v.num());
            s += "  internal:";
            for (VReg v : G.internal) s += " v" + std::to_string(v.num());
            s += "\n        priced by " + std::string(G.model) + "; inc-dec would be gpr " +
                 std::to_string(G.incDecGpr) + ", xmm " + std::to_string(G.incDecXmm);
            return s;
        };
        for (size_t oi : order) {
            const GroupCost& G = priced[oi];
            if ((G.dGpr > 0 && curGpr + G.dGpr > gprBudget) ||
                (G.dXmm > 0 && curXmm + G.dXmm > xmmBudget)) {
                for (size_t j : G.members) { willHoist[j] = false; ++declined; }
                if (cfgDebugActive())
                    CFG_DEBUG_PRINT("LICM",
                        "      gate: DECLINE group of %zu (gpr %+d -> %d/%d, xmm %+d)%s\n",
                        G.members.size(), G.dGpr, curGpr, gprBudget, G.dXmm, describe(G).c_str());
                continue;
            }
            curGpr += G.dGpr;
            curXmm += G.dXmm;
            if (G.members.size() > 1 && cfgDebugActive())
                CFG_DEBUG_PRINT("LICM",
                    "      gate: ACCEPT group of %zu (gpr %+d -> %d/%d, xmm %+d)%s\n",
                    G.members.size(), G.dGpr, curGpr, gprBudget, G.dXmm, describe(G).c_str());
        }
}

    // Can invariant `j` be CLONED into the preheader, and what has to be cloned
    // ahead of it? Appends the clones to `out` in DEPENDENCY ORDER (roots first,
    // `j` last) and returns false if any operand cannot be made available.
    //
    // An operand is available when it has no in-loop invariant def -- the
    // invariance check already guarantees every use of an invariant instruction is
    // itself invariant, so "no invariant def in this loop" means "defined outside
    // it", i.e. live into the preheader. Otherwise its single def must travel there:
    // either it is already being hoisted, or it is cloneable in turn.
    //
    // A def with MORE THAN ONE in-loop def is refused for the same reason the
    // caller refuses it -- two instructions building one value cannot be
    // reproduced by cloning one of them.
    //
    // `seen` is both the cycle guard and the dedup: a diamond would otherwise
    // clone a shared root twice, and while that is merely wasteful for a pure
    // root, the recursion on a phi cycle would not terminate at all. Depth is
    // capped because the payoff decays with chain length while the pressure cost
    // does not.
    //
    // PHYSREGS WRITTEN ANYWHERE IN THE LOOP. The availability rule below reads "no
    // in-loop invariant def means defined outside the loop", which is sound for a
    // VREG -- the invariance analysis tracks those -- and FALSE for a physical
    // register, whose writers it never enters into `invariantDefIdx` at all. So a
    // clone reading a physreg would pass as "available in the preheader" no matter
    // who wrote it inside the loop: an `#asm` block's marshal-in `mov rcx, rax`, RAX
    // being the block's own out() reg, cloned ABOVE the ASM_BLOCK reads RAX
    // undefined.
    //
    // Via the shared `writtenPhysRegs`, so this asks the same four questions
    // pipeline.cpp's function clobber-summary asks -- rd, XMM def, the table's
    // implicit defs, and an ASM_BLOCK's outputs+clobbers -- covering a CALL's
    // return register and every implicit-def op as well as ASM_BLOCKs.
    // (`loopWrittenAny`, computed by pruneClosure.)
bool LicmLoopRun::rematChainRec(size_t j, std::vector<size_t>& out,
                                FlatSet<size_t>& seen, int depth) {
        static const bool chainOn = kLicmRematChain.asBool();
        static const int kMaxRematChain = 4;
        // =0 is the READS-NOTHING rule: depth 0 may still be
        // cloned, but no operand may be satisfied by cloning its def, so the loop
        // below refuses anything with an in-loop invariant operand.
        if (depth > (chainOn ? kMaxRematChain : 0)) return false;
        if (seen.count(j)) return true;             // already scheduled
        const Instruction* jdp = candInstr(j);
        if (!jdp) return false;
        const Instruction& jd = *jdp;
        if (InstrAccess::getDef(jd) != jd.rd || jd.rd == NO_REG) return false;
        // An rd-USE reads its own destination, so a clone would need the in-loop
        // value of rd -- which is exactly what is not available up here.
        if (InstrAccess::isRdUse(jd.op)) return false;
        seen.insert(j);
        VRegList uses;
        InstrAccess::getUses(jd, uses);
        for (VReg u : uses) {
            if (u == NO_REG) continue;
            // A PHYSREG the loop writes is not available in the preheader, and
            // `invariantDefIdx` cannot tell us so -- it holds vreg defs only. Test it
            // BEFORE the absence-of-a-def rule, which would otherwise read the miss as
            // "defined outside the loop".
            if (x64::isPhysicalIndex(u)) {
                if (loopWrittenAny.contains(u)) return false;
                continue;                                // written only outside: available
            }
            auto du = invariantDefIdx.find(u);
            if (du == invariantDefIdx.end()) continue;   // defined outside the loop
            if (du->second.size() != 1) return false;
            const size_t d = du->second[0];
            if (willHoist[d]) continue;                  // travels on its own
            if (!rematChainRec(d, out, seen, depth + 1)) return false;
        }
        out.push_back(j);                                 // after its operands
        return true;
}

bool LicmLoopRun::rematChain(size_t j, std::vector<size_t>& out) {
        FlatSet<size_t> seen;
        std::vector<size_t> tmp;
        if (!rematChainRec(j, tmp, seen, 0)) return false;
        out = std::move(tmp);
        return !out.empty();
}

// The willHoist closure, to a fixpoint: a hoisted candidate whose operand's def stays
// behind either takes that def along, clones it into the preheader, or is pruned.
void LicmLoopRun::pruneClosure() {
    PhysRegSet loopWritten;
    for (CFGBlock* LB : loop->blocks) {
        if (!LB || !LB->irBlock) continue;
        for (const Instruction& in : LB->irBlock->instructions)
            loopWritten |= InstrAccess::writtenPhysRegs(in, *cfg.function);
    }
    loopWrittenAny = loopWritten;
    static const bool promoteRematOperands = kLicmPromoteRematOperands.asBool();

    bool prunedAny = true;
    while (prunedAny) {
        prunedAny = false;
        for (size_t i = 0; i < invariantInstrs.size(); ++i) {
            if (!willHoist[i]) continue;
            CFGBlock* b = invariantInstrs[i].first;
            size_t k = invariantInstrs[i].second;
            const Instruction& instr = b->irBlock->instructions[k];
            VRegList uses;
            InstrAccess::getUses(instr, uses);
            for (VReg u : uses) {
                if (u == NO_REG) continue;
                auto it = invariantDefIdx.find(u);
                if (it == invariantDefIdx.end()) continue;

                // ANY def of this use that stays behind blocks the hoist, so the
                // whole list is consulted rather than one entry.
                size_t blockers = 0;
                size_t blocker = 0;
                for (size_t d : it->second) {
                    if (!willHoist[d]) { ++blockers; blocker = d; }
                }
                if (blockers == 0) continue;   // every def travels with it

                // MORE THAN ONE DEF: prune, and do not attempt remat. The remat
                // path below CLONES a single self-contained def into the
                // preheader; it cannot reproduce a value two instructions in the
                // loop build between them, and cloning one of a pair would put a
                // half-built value in the preheader -- a wrong answer where the
                // prune is merely a missed optimisation.
                if (it->second.size() > 1) {
                    // Unless every def left behind is an in-place self-widen: those
                    // are idempotent, so moving ALL of them builds no half value and
                    // their order does not matter. (binary_search's `keys[k]` widens
                    // k once per use; pruning here would pin the load in the loop.)
                    bool allSelfWidens = promoteRematOperands;
                    for (size_t d : it->second) {
                        if (!allSelfWidens) break;
                        if (willHoist[d]) continue;
                        CFGBlock* db = invariantInstrs[d].first;
                        const size_t dk = invariantInstrs[d].second;
                        const Instruction& di = db->irBlock->instructions[dk];
                        allSelfWidens = di.op == Op::MOVX_RR && di.rd == di.rs1 &&
                                        licm.isSafeToHoist(db, loop, di);
                    }
                    if (allSelfWidens) {
                        for (size_t d : it->second) {
                            if (willHoist[d]) continue;
                            if (cfgDebugActive())
                                CFG_DEBUG_PRINT("LICM",
                                    "      PROMOTE %s : self-widen needed by a hoisted user\n",
                                    renderInstr(invariantInstrs[d].first->irBlock
                                                    ->instructions[invariantInstrs[d].second]).c_str());
                            willHoist[d] = true;
                            rematDeclined[d] = false;
                        }
                        prunedAny = true;
                        continue;
                    }
                    if (cfgDebugActive())
                        CFG_DEBUG_PRINT("LICM",
                            "      PRUNE %s : operand v%d has %zu defs here and %zu "
                            "stay behind\n",
                            renderInstr(instr).c_str(), (int)u.num(),
                            it->second.size(), blockers);
                    willHoist[i] = false;
                    prunedAny = true;
                    break;
                }

                // Exactly one def, and it is staying behind. Everything below is
                // the single-def path: promote it if it is safe on its
                // own, else clone it, else prune.
                {
                    // A REMAT-GATE DECLINE MUST NOT CASCADE. That gate says the
                    // operand is not worth hoisting BY ITSELF -- recomputing a
                    // constant is as cheap -- and it is evaluated before the
                    // operand ever gets a safety verdict. Letting it prune the
                    // dependent turns "not worth moving alone" into "nothing
                    // above it may move": a hoistable pure call would die on its
                    // literal argument (`mov v32, 2` declined as rematerializable,
                    // the call pruned for using it).
                    //
                    // LLVM never meets this because a literal is a Constant, not
                    // an instruction -- there is no def to hoist or prune. The
                    // nearest thing we can do is take the operand along, once
                    // something that IS worth hoisting needs it, and only if it
                    // passes the same safety test as anything else.
                    const size_t j = blocker;
                    // An invariant register COPY blocks its user the same way a
                    // remat-declined root does: isSafeToHoist refuses MOV_RR/COPY by
                    // opcode, so without this the user is PRUNEd. Hoisting every such
                    // copy on its own is the wrong trade -- a lone hoisted copy buys
                    // nothing and keeps another name alive across the loop (stack
                    // refs 34 -> 91 on a tiled matmul). Cloning it for a user that IS
                    // hoisted costs one preheader copy and frees that user: an
                    // invariant mask `cap - 1` reached through a copy otherwise stays
                    // in the loop and is rebuilt every iteration.
                    static const bool cloneCopies = kLicmHoistCopies.asBool();
                    bool copyBlocker = false;
                    if (cloneCopies) {
                        if (const Instruction* cj = candInstr(j))
                            copyBlocker = InstrAccess::copySource(*cj) != NO_REG;
                    }
                    if (promoteRematOperands && (rematDeclined[j] || copyBlocker)) {
                        const Instruction* jd = candInstr(j);
                        // Preferred: the operand is safe to hoist on its own, so
                        // just take it along.
                        if (jd && licm.isSafeToHoist(invariantInstrs[j].first, loop, *jd)) {
                            if (cfgDebugActive())
                                CFG_DEBUG_PRINT("LICM",
                                    "      PROMOTE %s : needed by a hoisted user\n",
                                    renderInstr(*jd).c_str());
                            willHoist[j] = true;
                            rematDeclined[j] = false;
                            prunedAny = true;      // re-run: this may free others
                            continue;              // `instr` keeps its candidacy
                        }
                        // Otherwise REMATERIALIZE it: emit a COPY of the def in
                        // the preheader under a fresh name and leave the original
                        // where it is. MOV_RI is the case that matters and it is
                        // deliberately un-HOISTABLE (see the codegen-hoist
                        // exclusions) -- but that exclusion is about relocating
                        // the def, not about the value being unavailable. A second,
                        // private def cannot strand the in-loop users the exclusion
                        // exists to protect. (In LLVM a literal is a Constant and
                        // needs no def at all, so nothing upstream of it can ever
                        // be blocked.)
                        //
                        // THE CLONE MUST BE SELF-CONTAINED. Hoisting MOVES an
                        // instruction and its operands travel with the dependence
                        // closure; cloning does not. A "rematerializable root" can
                        // still have register operands -- `lea vX, [vY + 0]` is one
                        // -- and with vY defined INSIDE the loop a copy of it in the
                        // preheader reads an undefined register. Reading nothing is
                        // the SUFFICIENT case, not the necessary one. What
                        // the clone actually needs is that every register it reads
                        // is AVAILABLE IN THE PREHEADER, which holds in three ways:
                        // the operand is defined outside the loop (nothing to do);
                        // its single in-loop invariant def is itself travelling to
                        // the preheader; or that def is itself cloneable, in which
                        // case it is cloned FIRST and this clone reads the clone's
                        // name. `rematChain` decides that, returning the clones in
                        // dependency order.
                        //
                        // The bounds-check shape needs exactly the third case:
                        // `data`'s argument arrives as `lea vA, [rip + slot]` then
                        // `mov vB, vA`, and the copy is unhoistable by the MOV_RR
                        // exclusion above. Under a reads-nothing test the copy is
                        // not cloneable either, so the pure call would be PRUNEd and
                        // the whole address computation stay in the loop -- one
                        // call PER ELEMENT. The `lea` reads nothing, so the chain
                        // terminates one step up.
                        std::vector<size_t> chain;
                        if (jd && rematChain(j, chain)) {
                            for (size_t c : chain) rematForUser[i].push_back(c);
                            if (cfgDebugActive())
                                CFG_DEBUG_PRINT("LICM",
                                    "      REMAT %s : cloned into preheader for a hoisted user"
                                    " (chain of %zu)\n",
                                    renderInstr(*jd).c_str(), chain.size());
                            continue;              // `instr` keeps its candidacy
                        }
                    }
                    // This use's defining invariant won't be hoisted →
                    // hoisting `instr` would leave its rs* dangling.
                    if (cfgDebugActive())
                        CFG_DEBUG_PRINT("LICM",
                            "      PRUNE %s : operand v%d's def is not hoisted\n",
                            renderInstr(instr).c_str(), (int)u.num());
                    willHoist[i] = false;
                    prunedAny = true;
                    break;
                }
            }
        }
    }
}

    // Nothing that reached `invariantInstrs` may vanish SILENTLY. The pass
    // printed INVARIANT for each of these, so a run that then reports
    // "0 instructions hoisted" has to say which ones it dropped.
void LicmLoopRun::traceNotHoisted() {
        for (size_t i = 0; i < invariantInstrs.size(); ++i) {
            if (willHoist[i]) continue;
            const Instruction* in = candInstr(i);
            if (!in) continue;
            CFG_DEBUG_PRINT("LICM", "      NOT-HOISTED %s  @%s[%zu]\n",
                            renderInstr(*in).c_str(),
                            blockId(invariantInstrs[i].first).c_str(), invariantInstrs[i].second);
        }
}

    // EMISSION ORDER IS A DEPENDENCY ORDER, not `invariantInstrs` order.
    //
    // Inserting at a fixed `insertPos` while walking a list backwards reproduces
    // that list's FORWARD order in the preheader (see the note at insertPos), so
    // the scheme is correct only while the list itself puts operands before users.
    // `invariantInstrs` does not guarantee that: it is built by walking the loop's
    // blocks, and a def in a block visited LATER can still dominate a use in a
    // block visited earlier. `licm-promote-remat-operands` adds an operand to the
    // set AFTER its user was already accepted (`willHoist[j] = true` above), and
    // that operand's index can sort after the user's -- a use-before-def in the
    // preheader.
    //
    // So compute the order rather than assume it: a DFS over def->use edges inside
    // the hoisted set, seeded in forward order so the result is stable and stays as
    // close to program order as the dependencies allow.
void LicmLoopRun::computeEmitOrder() {
    {
        // vreg -> the hoisted indices defining it, ascending. MORE THAN ONE before SSA: a
        // value widened in place (`movx vY, vY`) is redefined by each widen, which reads
        // the def before it. Keeping only the last def would send the first widen's read
        // to the second widen and emit the pair reversed.
        VRegMap<std::vector<size_t>> defOwners;
        for (size_t i = 0; i < invariantInstrs.size(); ++i) {
            if (!willHoist[i]) continue;
            if (const Instruction* in = candInstr(i)) {
                const VReg d = InstrAccess::getDef(*in);
                if (x64::isVirtualReg(d)) defOwners[d].push_back(i);
            }
        }
        // The hoisted def a read at candidate `i` takes. A single def is it wherever it
        // sorts (a def in a block visited later can still dominate the read). Of several,
        // the latest one before `i` in candidate order, which is sorted by block, then
        // index: program order within ONE block, which is where an in-place widen sits
        // with its def. None before `i` means the read is of a value from outside.
        //
        // Across blocks that order says nothing. The one such set that is safe to emit in
        // any order is the same in-place widen in several blocks (`movsxd v17, v17` in
        // two arms, its def outside the loop) -- a widen of an already
        // widened value is the value -- so those impose no order. Any other set throws.
        auto sameInPlaceWiden = [&](const std::vector<size_t>& ds) {
            const Instruction* first = candInstr(ds[0]);
            for (size_t d : ds) {
                const Instruction* in = candInstr(d);
                if (!in || !first || in->op != Op::MOVX_RR || in->rd != in->rs1 ||
                    in->op != first->op || in->size != first->size ||
                    in->hasFlag(FLAG_SIGNED) != first->hasFlag(FLAG_SIGNED))
                    return false;
            }
            return true;
        };
        auto ownerOf = [&](VReg u, size_t i) -> size_t {
            auto o = defOwners.find(u);
            if (o == defOwners.end()) return SIZE_MAX;
            const std::vector<size_t>& ds = o->second;
            if (ds.size() == 1) return ds[0];
            for (size_t d : ds) {
                if (invariantInstrs[d].first == invariantInstrs[ds[0]].first) continue;
                if (sameInPlaceWiden(ds)) return SIZE_MAX;
                std::string defs;
                for (size_t e : ds)
                    if (const Instruction* in = candInstr(e))
                        defs += "\n    " + blockId(invariantInstrs[e].first) + "[" +
                                std::to_string(invariantInstrs[e].second) + "] " + renderInstr(*in);
                const Instruction* reader = candInstr(i);
                throw std::logic_error(std::string("LICM: ") +
                    (cfg.function ? cfg.function->name.c_str() : "?") + ": loop@" +
                    blockId(loop->header) + ": v" + std::to_string(u.num()) +
                    " has hoisted defs in more than one block, so which one the read at " +
                    blockId(invariantInstrs[i].first) + "[" +
                    std::to_string(invariantInstrs[i].second) + "] " +
                    (reader ? renderInstr(*reader) : std::string("?")) +
                    " takes cannot be ordered by position; its defs:" + defs);
            }
            auto it = std::lower_bound(ds.begin(), ds.end(), i);
            return it == ds.begin() ? SIZE_MAX : *(it - 1);
        };
        // 0 = unvisited, 1 = on the stack, 2 = emitted. The `== 0` guard on the
        // recursive step breaks a cycle instead of recursing forever: a cycle
        // cannot arise in SSA, and if one ever did the order would degrade rather
        // than the compiler hanging.
        std::vector<uint8_t> state(invariantInstrs.size(), 0);
        std::function<void(size_t)> visit = [&](size_t i) {
            if (state[i] != 0) return;
            state[i] = 1;
            // The instruction's own operands, AND those of the remat clones emitted
            // just ahead of it: a clone can read a value hoisted under its original
            // name (rematChain's "travels on its own"), and it lands before its user,
            // so that value's def must precede the pair, or a cloned COPY of a
            // hoisted load would read the load's name before its def.
            auto follow = [&](const Instruction& in) {
                VRegList us;
                InstrAccess::getUses(in, us);
                for (VReg u : us) {
                    const size_t o = ownerOf(u, i);
                    if (o != SIZE_MAX && o != i && state[o] == 0) visit(o);
                }
            };
            if (const Instruction* in = candInstr(i)) follow(*in);
            auto ru = rematForUser.find(i);
            if (ru != rematForUser.end())
                for (size_t j : ru->second)
                    if (const Instruction* cj = candInstr(j)) follow(*cj);
            state[i] = 2;
            emitOrder.push_back(i);
        };
        for (size_t i = 0; i < invariantInstrs.size(); ++i)
            if (willHoist[i]) visit(i);
    }
}

// Move the hoisted instructions into the preheader, then erase the originals.
void LicmLoopRun::emitHoists() {
    // Remat names come from the minter, which seeds above the physreg boundary and
    // publishes the high-water mark; hand-rolled as `frameMaxValueId + 1` a name can
    // land on a physreg (`mov rsp, 4096`). See vreg_minter.h. The run's one minter.
    VRegMinter& minter = *licm.minter_;
    auto& preInstrs = preheader->irBlock->instructions;

    // Insert in REVERSE of that dependency order, so the preheader holds it
    // forwards. Originals are erased in a second pass below, because erasing here
    // would shift the source-block indices this loop is still reading.
    //
    // Each iteration's segment lands ABOVE the previous one's (every insert is at
    // insertPos), so `hoistSegments`, kept in iteration order, reads bottom-up.
    for (auto oi = emitOrder.rbegin(); oi != emitOrder.rend(); ++oi) {
        const size_t i = *oi;
        CFGBlock* block = invariantInstrs[i].first;
        size_t instrIdx = invariantInstrs[i].second;

        if (instrIdx < block->irBlock->instructions.size()) {
            Instruction instr = block->irBlock->instructions[instrIdx];

            // Clone any operand def that could not be moved here, renaming the
            // clone so the in-loop original keeps serving its own users. Built
            // BEFORE the insert so `instr` carries the new names.
            std::vector<Instruction> remats;
            std::vector<MemorySSAResult::HoistEdit::Item> segment;   // for MemorySSA's update
            bool renamed = false;
            auto ru = rematForUser.find(i);
            if (ru != rematForUser.end()) {
                // One rename list for the WHOLE chain, applied through the shared
                // `replaceVRegUse`. The chain arrives roots-first, so by the time a
                // clone is built every operand it reads has either already been cloned
                // (and appears here under its new name) or was never cloned at all
                // (defined outside the loop, or hoisted under its original name) --
                // in both of those cases the operand is left exactly as it is.
                //
                // `replaceVRegUse` rather than a local walk: it is the USE-only
                // sibling of `cfgCloneRemap` and already answers the one question a
                // hand-rolled version gets wrong, which is whether `rd` counts as a
                // use (`isRdUse` -- a store's rd is its base pointer).
                std::vector<std::pair<VReg, VReg>> chainRenames;
                for (size_t j : ru->second) {
                    CFGBlock* jb = invariantInstrs[j].first;
                    const size_t jk = invariantInstrs[j].second;
                    if (jk >= jb->irBlock->instructions.size()) continue;
                    Instruction clone = jb->irBlock->instructions[jk];
                    const VReg oldDef = clone.rd;
                    if (oldDef == NO_REG) continue;
                    // Operands FIRST, so a clone reads its predecessor's clone rather
                    // than the in-loop original.
                    for (const auto& pr : chainRenames)
                        replaceVRegUse(clone, pr.first, pr.second);
                    // `mintLike`: the clone computes the SAME value as `oldDef`, so the
                    // fresh name inherits its class (a classless name would spill a
                    // full qword whatever the value's width).
                    const VReg newDef = minter.mintLike(oldDef);
                    clone.rd = newDef;
                    chainRenames.emplace_back(oldDef, newDef);
                    remats.push_back(clone);
                    segment.push_back({jb, jk, /*isClone=*/true, /*operandsRenamed=*/false});
                    CFG_DEBUG_PRINT("LICM", "      REMAT-EMIT %s -> v%d\n",
                                    renderInstr(clone).c_str(), (int)newDef.num());
                }
                for (const auto& pr : chainRenames) {
                    replaceVRegUse(instr, pr.first, pr.second);
                    clonedDefs.insert(pr.first);
                }
                renamed = !chainRenames.empty();
            }

            CFG_DEBUG_PRINT("LICM", "      HOIST %s  from %s[%zu]\n",
                            renderInstr(instr).c_str(),
                            blockId(block).c_str(), instrIdx);
            // In the preheader this segment reads: the clones, then `instr`.
            segment.push_back({block, instrIdx, /*isClone=*/false, renamed});
            hoistSegments.push_back(std::move(segment));
            preInstrs.insert(preInstrs.begin() + insertPos, instr);
            // Inserted AFTER `instr` at the same position, so each lands BEFORE
            // it -- the clones must dominate the use they were made for.
            //
            // REVERSE, because every insert goes to the same index and so pushes the
            // previous one later: walking `remats` forwards would land the chain
            // back-to-front and a clone would read its successor's name before it was
            // defined.
            for (auto rm = remats.rbegin(); rm != remats.rend(); ++rm)
                preInstrs.insert(preInstrs.begin() + insertPos, *rm);
            modified = true;
            ++licm.hoistedCount_;
        }
    }

    // Erase the originals only now that every copy has been taken. REVERSE over
    // invariantInstrs, which is what keeps each source block's indices stable:
    // within one block the higher index goes first, so erasing it cannot move the
    // lower one. (The insertion loop above runs in dependency order, which is NOT
    // safe to erase in -- that is why the two passes are separate.)
    for (auto it = invariantInstrs.rbegin(); it != invariantInstrs.rend(); ++it) {
        const size_t i = std::distance(invariantInstrs.begin(), it.base()) - 1;
        if (!willHoist[i]) continue;
        CFGBlock* block = it->first;
        const size_t instrIdx = it->second;
        if (instrIdx < block->irBlock->instructions.size())
            block->irBlock->instructions.erase(
                block->irBlock->instructions.begin() + instrIdx);
    }
}

// Whether resolving `L` ended at one of `names`.
static bool locationNamesAny(const MemoryLocation& L, const VRegSet& names) {
    return names.count(L.root) || names.count(L.index) || names.count(L.loadedFromRoot);
}

// Whether some access's location ends at a def that was cloned. When a hoisted instruction
// computes that access's address, it now computes it from the clone, and resolved again the
// location would end there. Same value, but the old name is defined inside the loop, which
// refuses the location to promotion. An access that reads the def directly keeps its name; it
// is not told apart, and costs a rebuild.
bool LicmLoopRun::locationsPredateClones(const MemorySSAResult& mssa) const {
    return !clonedDefs.empty() &&
           std::any_of(mssa.accesses.begin(), mssa.accesses.end(), [&](const auto& a) {
               return locationNamesAny(a->loc, clonedDefs) ||
                      (a->hasWriteLoc && locationNamesAny(a->writeLoc, clonedDefs));
           });
}

// The hoist staled every index-keyed analysis. MemorySSA is renumbered in place
// (LLVM's MemorySSAUpdater::moveToPlace) rather than rebuilt for the next loop:
// rebuilding it -- with ReachingDefs and escape under it -- once per hoisting
// loop would be most of LICM's time on a function with many loops. Everything else
// is dropped. An edit applyHoist cannot express falls back to dropping it too.
void LicmLoopRun::settleAnalyses() {
    {
        static const bool updateMssa = kLicmUpdateMssa.asBool();
        static const bool verifyUpdate = kVerifyLicmUpdates.asBool();
        MemorySSAResult::HoistEdit edit;
        edit.preheader = preheader;
        edit.insertPos = insertPos;
        for (auto s = hoistSegments.rbegin(); s != hoistSegments.rend(); ++s)
            edit.inserted.insert(edit.inserted.end(), s->begin(), s->end());
        // Only the graph the manager still caches is worth updating: if anything
        // replaced it since this loop fetched `mssaPtr`, keeping it would keep that.
        const bool cachedIsOurs = am.isCached<MemorySSAAnalysis>() &&
                                  am.getResult<MemorySSAAnalysis>(cfg) == mssaPtr;
        // The pressure gate's kept liveness changed here and nowhere else.
        for (CFGBlock* b : loop->blocks)
            if (b) licm.gateLive_.dirty.insert(b->id);
        licm.gateLive_.dirty.insert(preheader->id);
        const bool updated = updateMssa && cachedIsOurs && updatableMemorySSA(mssaPtr).applyHoist(edit);
        if (updated && !locationsPredateClones(*mssaPtr)) {
            am.invalidateExcept<MemorySSAAnalysis>(ChangeKind::Instrs);
            if (verifyUpdate) verifyMemorySSAAgainstRebuild(cfg, am, *mssaPtr, edit);
        } else {
            CFG_DEBUG_PRINT("LicmMssa", "%s: loop@%s: MemorySSA dropped after a hoist of %zu: %s\n",
                            cfg.function ? cfg.function->name.c_str() : "?", blockId(loop->header).c_str(),
                            edit.inserted.size(), updated ? "a location ends at a cloned def"
                                                          : "not updated in place");
            am.invalidate(ChangeKind::Instrs);
        }
    }
}

    // ---- PROMOTION, after the hoist. See the note in findInvariants. ----
    //
    // ITERATED TO FIXPOINT HERE rather than left to the pipeline, which is the other
    // half of LLVM's shape: `promoteLoopStores` promotes at most ONE location per
    // call, and promoting one can make another viable, so a single call leaves value
    // on the table exactly when there is most of it. Bounded by the candidate count
    // -- each round either promotes one location or stops -- and the guard below
    // makes the bound explicit rather than trusting that.
    //
    // Each round needs FRESH analysis: a promotion rewrites loads/stores and mints
    // vregs, so `mssa` and `loopDefs` are stale afterwards. Invalidate, then
    // re-acquire. (The hoist's own change was settled right after it.)
bool LicmLoopRun::promote() {
    if (!licm.allowStorePromotion) return false;
    bool promoted = false;
    {
        CFG_PASS_TIME("LICM::Promote");
        // Every promotion turns at least one of the loop's stores into a register copy,
        // so the loop's stores bound the rounds; the ceiling exists so a bug in the "did
        // I promote" answer cannot spin here. NOT the loop's block count, which has
        // nothing to do with how many locations it writes (a 6-block loop filling a
        // `double<16>` of lane maxima would stop after 7 lanes).
        size_t maxRounds = 1;
        for (CFGBlock* B : loop->blocks)
            if (B->irBlock)
                for (const Instruction& in : B->irBlock->instructions)
                    if (isMemStore(in.op)) ++maxRounds;
        for (size_t round = 0; round < maxRounds; ++round) {
            auto mssaNow = am.getResult<MemorySSAAnalysis>(cfg);
            VRegSet ldefs, mdefs, selfWiden;
            licm.collectLoopDefinitions(loop, ldefs, mdefs, selfWiden);
            if (!licm.promoteLoopStores(cfg, loop, ldefs, *mssaNow, am)) break;
            promoted = true;
            // A promotion rewrote memory, minted names and stored at the loop's
            // exits, so the next round must see all of it -- nothing here is an
            // update MemorySSA or the pressure gate's kept liveness can absorb.
            am.invalidate(ChangeKind::Instrs);
            licm.gateLive_ = LicmGateLiveness{};
        }
    }
    return promoted;
}

// Max virtual-register pressure (each class's peak) across the loop body -- a
// pre-coloring proxy for how close the loop already is to saturating the
// allocatable registers of that class. Gates store promotion: each promotion pins
// one more register of the value's class across the whole loop, so promoting into
// a loop already at the budget just forces the allocator to spill (futile /
// harmful).
//
// The SHARED per-point SSA-liveness peak (analyses/register_pressure.h) -- the
// SAME model belady/unroll use -- so LICM's gate is consistent with the pressure
// the allocator actually sees. LICM runs on SSA IR, so the precise SSA liveness
// is valid, and it is already built + cached by the time LICM runs.
//
// THE LIVENESS IS KEPT ACROSS HOISTS, as gcc computes every loop's pressure once per
// pass (loop-invariant.cc, calculate_loop_reg_pressure) rather than after each move.
// A hoist out of loop L changes liveness only at L's blocks and L's preheader: the moved
// value is now live from the preheader, its operands die there, and a remat clone is a
// fresh value used in L. What is live into the preheader and out of L's exits does not
// change. So the kept rows (KeptLiveness) of exactly those blocks are re-solved from the
// rows around them, and every other block keeps the analysis's row.
//
// Rebuilding the whole function's liveness whenever a loop touches a changed block --
// which an enclosing loop always does, and the promotion gate right after the hoist
// does too -- would be most of LICM's time on a many-loop function. (`gate.dirty` holds the changed blocks; a promotion, which also writes exit blocks,
// drops the kept rows instead.)
// The kept liveness, current for the IR as it now stands: built at the first question,
// its changed blocks re-solved before any later one. Null when the function has none.
static const KeptLiveness* licmKeptLiveness(CFG& cfg, AnalysisManager& am, LicmGateLiveness& gate,
                                            const VRegMinter& minter) {
    if (!gate.kept) {
        auto kept = std::make_shared<KeptLiveness>();
        if (!kept->build(cfg, am)) return nullptr;
        gate.kept = std::move(kept);
        gate.dirty.clear();
    } else if (!gate.dirty.empty()) {
        CFG_PASS_TIME("LICM::Pressure.Resolve");
        std::vector<CFGBlock*> region;
        region.reserve(gate.dirty.size());
        for (size_t id : gate.dirty) region.push_back(cfg.getBlock(id));
        std::sort(region.begin(), region.end(),
                  [](const CFGBlock* a, const CFGBlock* b) { return a->id < b->id; });
        gate.kept->widen(static_cast<size_t>(minter.peek()));
        gate.kept->recomputeRegion(cfg, region);
        gate.dirty.clear();
    }
    return gate.kept.get();
}

static PressureResult loopPressure(CFG& cfg, LoopInfo* loop, AnalysisManager& am,
                                   LicmGateLiveness& gate, const VRegMinter& minter,
                                   std::function<void(const PressurePoint&)> onPoint) {
    CFG_PASS_TIME("LICM::Pressure");
    if (!licmKeptLiveness(cfg, am, gate, minter)) return PressureResult{};
    // THE TRANSIT DISCOUNT, the rule unroll's gate already applies: values live
    // across the loop and untouched in it (an enclosing caller's state, in a loop
    // inlined into it) are ones the allocator spills around the loop at no cost
    // inside it, so they do not count against the budget.
    static const bool discountTransit = !kPromoteNoTransitDiscount.asBool();
    VRegSet regionDefs, regionUses;
    PressurePolicy pol;   // loopPeakPressure's: liveBefore only, virtual registers only
    pol.region = &loop->blocks;
    pol.addDefAtPoint = false;
    if (discountTransit)
        pol.include = transitDiscountInclude(loop->blocks, cfg.function, regionDefs, regionUses);
    pol.onPoint = std::move(onPoint);
    const PressureResult pr = computePressureKept(cfg, cfg.function, *gate.kept,
                                                  PressureBudget{}, pol);
    static const bool verify = kVerifyLicmUpdates.asBool();
    if (verify) {
        auto fresh = am.getResult<SsaLivenessAnalysis>(cfg);
        const RegionalLivenessResult* freshRegional =
            fresh ? fresh->regionalIfEnabled(cfg, am) : nullptr;
        const PressureResult want = loopPeakPressure(cfg, loop->blocks, fresh.get(), freshRegional,
                                                     discountTransit, /*countPhysical=*/false);
        if (want.peakGpr != pr.peakGpr || want.peakXmm != pr.peakXmm)
            throw std::logic_error(std::string("verify-licm-updates: ") +
                (cfg.function ? cfg.function->name.c_str() : "?") + ": loop@" +
                blockId(loop->header) + " pressure from kept liveness gpr=" +
                std::to_string(pr.peakGpr) + " xmm=" + std::to_string(pr.peakXmm) +
                ", from a rebuild gpr=" + std::to_string(want.peakGpr) +
                " xmm=" + std::to_string(want.peakXmm));
    }
    return pr;
}

// Recognizer. Identify a loop-invariant memory location whose every in-loop
// access must-aliases it (no ambiguous partial overlap, no call that may touch
// it) and that is stored at least once -- the promotion candidate. PRESSURE-GATED:
// only promotes while the loop has free GPR headroom, and among eligible
// candidates promotes the one with the most in-loop accesses first (within one
// loop the loop-weight term is constant, so benefit ranking reduces to the access
// count; registers are reused across loops, so each loop's budget is independent).
// Promotes at most one location per call: the transform invalidates mssa, so
// further candidates are caught on LicmLoopRun::promote's next round -- which
// re-measures pressure, so the gate tightens as earlier promotions consume registers.
static bool loopAccessesExclusive(const MemoryLocation& p, LoopInfo* loop,
                                  const std::vector<const MemoryAccess*>& accs,
                                  const MemorySSAResult& mssa, int& accesses, bool& isXmm);

// Whether a load of `p` in the loop can read what an earlier iteration (or the code before the
// loop) stored: one with no must-alias store of `p` before it in its own iteration -- earlier in
// its block, or in a block dominating its block. A store dominating the load is on every path
// from the header to it, since the first iteration's path from the entry is one of them.
static bool loopCarries(const MemoryLocation& p, const std::vector<const MemoryAccess*>& accs,
                        const EscapeInfo& esc) {
    std::vector<const MemoryAccess*> stores, loads;
    for (const MemoryAccess* a : accs)
        if (alias(a->loc, p, &esc) == AliasResult::MustAlias)
            (a->kind == MemoryAccessKind::Def ? stores : loads).push_back(a);
    for (const MemoryAccess* l : loads) {
        const bool covered = std::any_of(stores.begin(), stores.end(), [&](const MemoryAccess* s) {
            return s->block == l->block ? s->instrIndex < l->instrIndex
                                        : DominanceAnalysis::dominates(s->block, l->block);
        });
        if (!covered) return true;
    }
    return false;
}

bool LoopInvariantCodeMotion::promoteLoopStores(CFG& cfg, LoopInfo* loop,
                                                const VRegSet& loopDefs,
                                                const MemorySSAResult& mssa,
                                                AnalysisManager& am) {
    // Default ON; PHORM_STORE_PROMOTE=0 disables. A short-circuit loop condition
    // (scripts/unroll_tests/store_promote_sc.phorm) needs the preheader load at the
    // nearest dominator OUTSIDE the loop (promotionPreloadBlock).
    static const bool kEnabled = kStorePromote.asBool();
    if (!kEnabled) return false;

    const EscapeInfo& esc = mssa.escInfo;

    // BANNER, so every decline below can be attributed: a promotion that happens is
    // self-evident in the code, while a decline is invisible. One line per (function, loop) rather than a name on each decline -- the lines that
    // follow belong to this banner until the next one.
    PROMO_TRACE("== %s loop@%s == (escape info: slots=%d escaped=%zu sret-only=%zu)\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                blockId(loop->header).c_str(), esc.haveFrameSlotInfo ? 1 : 0,
                esc.escapedFrameSlots.size(), esc.sretOnlySlots.size());

    // Every in-loop memory access (precise Use/Def, plus wildcard call Defs --
    // the exclusivity test must see calls).
    std::vector<const MemoryAccess*> accs;
    for (CFGBlock* B : loop->blocks) {
        if (!B->irBlock) continue;
        for (int i = 0; i < static_cast<int>(B->irBlock->instructions.size()); ++i) {
            const MemoryAccess* a = mssa.accessFor(B, i);
            // WHICH in-loop instructions carry a memory access, and which carry none.
            // The exclusivity test can only refuse a promotion for an access it is
            // handed, so an instruction that reads the candidate but produces NO
            // access is invisible to it -- and that absence is exactly what a
            // "cand ... accesses=1" line cannot distinguish from real exclusivity.
            PROMO_TRACE("    acc-scan %s[%d] %s -> %s%s\n", blockId(B).c_str(), i,
                        renderInstr(B->irBlock->instructions[i]).c_str(),
                        a == nullptr ? "NO ACCESS"
                                     : (a->kind == MemoryAccessKind::Def ? "Def "
                                        : a->kind == MemoryAccessKind::Use ? "Use "
                                                                           : "other "),
                        a == nullptr ? "" : describeMemoryLocation(a->loc).c_str());
            if (a && (a->kind == MemoryAccessKind::Def ||
                      a->kind == MemoryAccessKind::Use))
                accs.push_back(a);
        }
    }

    // STACK OBJECTS A DESTRUCTOR WILL LATER READ.
    //
    // This LICM runs BEFORE drop elaboration -- the loop body still carries
    // SCOPE_BEGIN / STACK_ALLOC / CONSUME_SLOT / SCOPE_END, which that pass strips at
    // its end -- so the destructor call that reads such an object DOES NOT EXIST IN
    // THE IR YET. No aliasing or escape refinement can see it: MemorySSA is being
    // asked about instructions that are not there. The markers are the only evidence,
    // which is why the test has to be made here and cannot be pushed into alias().
    //
    // Without it the object's field looks WRITE-ONLY inside the loop (`accesses=1
    // stores=1`, `loads=0`), so promotion would sink the single store to the loop exit
    // and every in-loop destructor read an unwritten slot (`for 0..3 : i { DtorOnly t =
    // DtorOnly{i}; }`; ctor_dtor_selftest's "dtor in for loop" checks it).
    //
    // Whole function, not just the loop: the object may be declared outside and
    // destroyed at a scope end the loop sits inside.
    // Built once for the RUN (cleanupObjects_), LAZILY on its first local-slot
    // candidate: the scan is over the WHOLE function, and a loop with no frame-slot
    // candidate (every BASED location, the common case) must not pay for it. The scan
    // itself is shared with SRA (memory_location.h, collectCleanupObjects).
    TypeRegistry& types = am.getTypeRegistry();
    static const bool verifyCleanup = kVerify.asBool();
    bool cleanupChecked = false;   // this call's VERIFY recount, at most once
    auto readByDestructor = [&](const MemoryLocation& L) {
        if (!isLocalSlot(L)) return false;
        std::optional<std::vector<std::pair<int64_t, int64_t>>>& objects = *cleanupObjects_;
        if (!objects) {
            objects = collectCleanupObjects(cfg, types);
            for (const auto& [begin, end] : *objects)
                PROMO_TRACE("  cleanup object [%lld,%lld)\n", (long long)begin, (long long)end);
        } else if (verifyCleanup && !cleanupChecked) {
            cleanupChecked = true;
            if (collectCleanupObjects(cfg, types) != *objects)
                throw std::logic_error("LICM: the run's cleanup objects changed under " +
                                       blockId(loop->header) + "'s promotion: kept for the run, "
                                       "they must not");
        }
        return insideCleanupObject(L, *objects);
    };

    // Budgets per register class: each promotion pins +1 register of the value's
    // class across the loop, so promoting past a class's allocatable headroom just
    // forces a spill. XMM has no RSP/RBP reserve (all 16 allocatable) so a slightly
    // higher budget. Both tunable for A/B.
    //
    // THE GPR DEFAULT IS THE ALLOCATOR'S OWN k LESS A MARGIN, NOT A LITERAL 14 -- as for
    // the hoist budget above: 14 is "16 - RSP - 1" only under frame-pointer OMISSION. On
    // a FRAMED function RBP is reserved too, `allocatableGprCount` is 14, and a literal 14
    // would be k EXACTLY, with no margin.
    //
    // AND IT CANNOT BE `static`: `useRspAddressing` is a per-FUNCTION property, so a
    // function-scope static would compute the budget once for the whole process from
    // whichever function happened to be compiled first, and then apply it to every
    // other one. The flag override stays static (a flag is process-wide); the derived
    // default is computed per call, exactly as the hoist budget does it.
    static const int gprBudgetFlag = kPromoteGprBudget.asInt();
    static const int xmmBudgetFlag = kPromoteXmmBudget.asInt();
    const int kGprBudget = gprBudgetFlag >= 0
                               ? gprBudgetFlag
                               : static_cast<int>(allocatableGprCount(
                                     cfg.function && cfg.function->useRspAddressing)) - 1;
    const int kXmmBudget = xmmBudgetFlag >= 0 ? xmmBudgetFlag : 15;  // 16 - 1 margin

    // Collect eligible candidates with their in-loop access count + register class
    // (from the must-alias access ops: GPR MOV_* vs scalar-FP MOVSD/MOVSS).
    struct Cand { MemoryLocation p; int accesses; bool isXmm; };
    std::vector<Cand> cands;
    FlatSet<uint64_t> processed;
    int seedDefs = 0;
    for (const MemoryAccess* s : accs) {
        if (s->kind != MemoryAccessKind::Def) continue;
        ++seedDefs;
        const MemoryLocation& p = s->loc;
        if (p.wildcard || p.imprecise || p.size == 0 || !hasKnownBase(p)) {
            PROMO_TRACE("skip seed %s: imprecise loc (wild=%d imp=%d sz=%d)\n",
                        describeMemoryLocation(p).c_str(), p.wildcard ? 1 : 0,
                        p.imprecise ? 1 : 0, (int)p.size);
            continue;
        }
        // A destructor that drop elaboration has not inserted yet will read this
        // object, and it reads it through MEMORY -- so the store must stay in the
        // loop. See the marker scan above for why this cannot be an alias question.
        if (readByDestructor(p)) {
            PROMO_TRACE("skip %s: inside a stack object a destructor will read\n",
                        describeMemoryLocation(p).c_str());
            continue;
        }
        // A frame slot's address is loop-invariant by construction (it is the
        // frame, not a computed pointer), and its root is NO_REG, so this test
        // correctly never fires for one.
        if (loopDefs.count(p.root)) {
            PROMO_TRACE("skip %s: address defined in loop (not invariant)\n",
                        describeMemoryLocation(p).c_str());
            continue;
        }
        // Base identity (shared with DSE's bucketing) plus the offset: a
        // root-only key would collapse every frame slot together, since they
        // all carry root == NO_REG.
        uint64_t key = memoryBaseKey(p) ^ (static_cast<uint64_t>(p.offset) << 8);
        if (!processed.insert(key).second) continue;

        int accesses = 0;
        bool isXmm = false;
        if (!loopAccessesExclusive(p, loop, accs, mssa, accesses, isXmm)) continue;
        // NOTHING CARRIED: every in-loop load of a local nothing else can reach reads a store
        // earlier in its own iteration, so no value crosses the back edge. Promoting it still
        // preloads (an uninitialised read, where nothing wrote it before the loop) and writes
        // back at exits the zero-trip path shares, a web of the slot's own value round the
        // loop that keeps SRA off it and is the loop's live-out. Within an iteration it is
        // SRA's, over the whole function and with phis only where values flow (float sin /
        // cos's `t.q` in rng's float normal fill, whose loop that live-out kept scalar).
        static const bool skipUncarried = kLicmSkipUncarriedLocals.asBool();
        if (skipUncarried && isLocalSlot(p) && !esc.frameSlotEscapes(p.frameSlot) && !loopCarries(p, accs, esc)) {
            PROMO_TRACE("skip %s: no load reads an earlier iteration's store (a local: SRA's)\n",
                        describeMemoryLocation(p).c_str());
            continue;
        }
        cands.push_back({p, accesses, isXmm});
    }
    if (cands.empty()) {
        PROMO_TRACE("no candidates (%d store-seed(s) scanned)\n", seedDefs);
        return false;
    }

    // Per-class pressure gate: keep only candidates whose class still has free
    // headroom, then promote the highest-access (= highest-benefit) one first.
    const PressureResult loopPeak = loopPressure(cfg, loop, am, gateLive_, *minter_, nullptr);
    const int gprP = static_cast<int>(loopPeak.peakGpr);
    const int xmmP = static_cast<int>(loopPeak.peakXmm);
    PROMO_TRACE("loop pressure gpr=%d xmm=%d (budget gpr=%d xmm=%d), %zu candidate(s)\n",
                gprP, xmmP, kGprBudget, kXmmBudget, cands.size());
    std::vector<Cand> eligible;
    for (const Cand& c : cands) {
        const int pres   = c.isXmm ? xmmP : gprP;
        const int budget = c.isXmm ? kXmmBudget : kGprBudget;
        if (pres + 1 <= budget) eligible.push_back(c);
        else PROMO_TRACE("gate-skip root=%d: %s pressure %d + 1 > budget %d\n",
                         (int)c.p.root.num(), c.isXmm ? "XMM" : "GPR", pres, budget);
    }
    std::sort(eligible.begin(), eligible.end(),
              [](const Cand& a, const Cand& b) { return a.accesses > b.accesses; });
    // doPromote's declines read the function (the root's def, the stores before the
    // header) before any edit, so one index, built at the first question, serves every
    // candidate tried here; a promotion ends the call.
    std::optional<MentionIndex> mentions;
    for (const Cand& c : eligible)
        if (doPromote(cfg, loop, c.p, accs, mssa, mentions))
            return true;     // one promotion per call (mssa now stale)
    PROMO_TRACE("no eligible candidate promoted (%zu tried)\n", eligible.size());
    return false;
}

// Do the loop's own accesses allow promoting `p`: no may-alias access once calls that
// cannot reach it and pointers that cannot name it are set aside, at least one must-alias
// store, and one access family. Counts the must-alias accesses and picks the class.
static bool loopAccessesExclusive(const MemoryLocation& p, LoopInfo* loop,
                                  const std::vector<const MemoryAccess*>& accs,
                                  const MemorySSAResult& mssa, int& accesses, bool& isXmm) {
        const EscapeInfo& esc = mssa.escInfo;
        // CAN A POINTER IN *THIS LOOP* NAME `p`? For an sret-only slot the answer is
        // no, and that is a fact `alias()` cannot express because it has no program
        // point. Such a slot's address leaves the function ONLY as one call's hidden
        // return destination; that call writes it, and no other pointer to it exists.
        // So if the sret writer is not in this loop, no pointer-rooted access in the
        // loop can reach the slot.
        //
        // This precision cannot live in `alias()` itself: applied function-wide it
        // proves NoAlias against the sret call's own write (an iterator's `begin()`),
        // letting promotion preload before the iterator is initialised. Asked HERE,
        // with the loop in hand, the unsound case is exactly the one excluded.
        const bool pSretOnly = p.frameSlot >= 0 &&
                               mssa.sretOnlySlots.count(p.frameSlot) != 0;
        bool sretWriterInLoop = false;
        if (pSretOnly) {
            auto wit = mssa.sretWriters.find(p.frameSlot);
            if (wit == mssa.sretWriters.end()) {
                sretWriterInLoop = true;          // unknown writer -> conservative
            } else {
                for (CFGBlock* B : loop->blocks) {
                    if (!B->irBlock) continue;
                    for (int i = 0; i < static_cast<int>(B->irBlock->instructions.size()); ++i)
                        if (wit->second.count(MemorySSAResult::key(B, i)) != 0) {
                            sretWriterInLoop = true;
                            break;
                        }
                    if (sretWriterInLoop) break;
                }
            }
        }
        const bool sretPointerProof = pSretOnly && !sretWriterInLoop;

        bool ok = true;
        int stores = 0, fpVotes = 0, gprVotes = 0;
        for (const MemoryAccess* b : accs) {
            AliasResult ar = alias(b->loc, p, &esc);
            // A WILDCARD CALL THAT CANNOT REACH `p` IS NOT A BLOCKER. `alias()` answers
            // MayAlias for ANY wildcard -- it is a location-vs-location test and a
            // wildcard names no location -- so without this every call in the loop body
            // refuses every candidate. The refinement already exists and is already
            // trusted: `callCanReach` bounds a call's reach by the escaped-slot set, it
            // is what `mssa-slot-modref` (default ON) exists for, and the clobber walk
            // applies exactly this condition to decide whether to stop at a wildcard Def.
            // Asking it here is the same question from the other direction, so the two
            // cannot disagree about what a call can touch.
            if (ar == AliasResult::MayAlias && b->loc.wildcard && accessIsCall(b) &&
                !mssa.callCanReach(p, b)) {
                PROMO_TRACE("  past call (cannot reach %s): %s\n",
                            describeMemoryLocation(p).c_str(), blockId(b->block).c_str());
                continue;
            }
            // A POINTER-ROOTED ACCESS CANNOT NAME AN SRET-ONLY SLOT whose writing call
            // is outside this loop -- see the proof assembled above. Restricted to a
            // genuinely pointer-rooted access: a slot-form one is compared by the
            // distinct-slot and range rules, which are exact and already ran.
            if (ar == AliasResult::MayAlias && sretPointerProof &&
                !b->loc.wildcard && b->loc.frameSlot < 0 && b->loc.root != NO_REG) {
                PROMO_TRACE("  past pointer (sret-only slot %s, writer outside loop): %s at %s\n",
                            describeMemoryLocation(p).c_str(),
                            describeMemoryLocation(b->loc).c_str(),
                            blockId(b->block).c_str());
                continue;
            }
            if (ar == AliasResult::MayAlias) {
                // NAME THE ACCESS THAT BLOCKED IT. "not exclusive" on its own says a
                // may-alias exists somewhere in the loop, which is the one thing not
                // in question -- what decides the next move is WHICH access, and
                // whether it is a real overlap or an unbounded one.
                PROMO_TRACE("  blocker for %s: %s at %s\n",
                            describeMemoryLocation(p).c_str(),
                            describeMemoryLocation(b->loc).c_str(),
                            b->block ? blockId(b->block).c_str() : "?");
                ok = false;
                break;
            }
            if (ar == AliasResult::MustAlias) {
                ++accesses;
                if (b->kind == MemoryAccessKind::Def) ++stores;
                const Instruction& at = b->block->irBlock->instructions[b->instrIndex];
                const Op o = at.op;
                if (o == Op::MOV_RM || o == Op::MOVX_RM || o == Op::MOV_MR) ++gprVotes;
                else if (o == Op::MOVSD_RM || o == Op::MOVSD_MR ||
                         o == Op::MOVSS_RM || o == Op::MOVSS_MR ||
                         isPlainVectorLoad(at) || isPlainVectorStore(at)) ++fpVotes;
            }
        }
        if (!ok) {
            PROMO_TRACE("skip %s: may-alias in loop (not exclusive)\n",
                        describeMemoryLocation(p).c_str());
            return false;
        }
        if (stores < 1) {
            PROMO_TRACE("skip %s: no must-alias store\n", describeMemoryLocation(p).c_str());
            return false;
        }
        if (fpVotes != 0 && gprVotes != 0) {
            PROMO_TRACE("skip %s: mixed GPR/FP access family\n",
                        describeMemoryLocation(p).c_str());
            return false;
        }
        PROMO_TRACE("cand %s: accesses=%d stores=%d class=%s\n",
                    describeMemoryLocation(p).c_str(), accesses, stores,
                    fpVotes > 0 ? "XMM" : "GPR");
        isXmm = fpVotes > 0;
        return true;
}

// Where the promoted scalar's preload goes: a block outside the loop dominating the header
// and every exit, where `p`'s address is available and nothing between it and the loop
// writes `p`. Null, traced, when there is none.
static CFGBlock* promotionPreloadBlock(CFG& cfg, LoopInfo* loop, const MemoryLocation& p,
                                       const MemorySSAResult& mssa,
                                       std::optional<MentionIndex>& mentions) {
    const EscapeInfo& esc = mssa.escInfo;
    CFGBlock* header = loop->header;
    // EVERY DECLINE BELOW IS TRACED. `promoteLoopStores` reports only "no eligible
    // candidate promoted (N tried)", which says N candidates passed pressure and then
    // all of them failed HERE for reasons it cannot see -- and each of the three has a
    // different fix.
    if (loop->exitBlocks.empty()) {
        PROMO_TRACE("  doPromote %s: loop has no exit blocks\n",
                    describeMemoryLocation(p).c_str());
        return nullptr;
    }

    // The scalar's initial value must be loaded at a point that dominates the
    // header AND every exit -- otherwise a 0-iteration path that skips the loop
    // (guard -> exit) reaches the exit STORE with `s` undefined and clobbers `p`
    // with garbage. That point is NCD(header, exits) -- the loop guard for a
    // rotated loop.
    CFGBlock* loadBlock = header;
    for (CFGBlock* X : loop->exitBlocks)
        loadBlock = DominanceAnalysis::nearestCommonDominator(cfg, loadBlock, X);
    // NCD can land INSIDE the loop -- a bottom-test loop's header dominates its
    // own exit, so NCD(header, exit) == header. The load must run ONCE before the
    // loop, so walk up to the nearest dominator OUTSIDE the loop (it still
    // dominates the header and every exit, by transitivity).
    while (loadBlock && loop->contains(loadBlock))
        loadBlock = loadBlock->idom;
    if (!loadBlock || !loadBlock->irBlock) {
        PROMO_TRACE("  doPromote %s: no dominator outside the loop to preload in\n",
                    describeMemoryLocation(p).c_str());
        return nullptr;
    }

    // THE ADDRESS MUST BE AVAILABLE AT THE PRELOAD SITE, which dominating the header and
    // every exit does NOT establish. `loadBlock` is the NCD of the header and the exits --
    // the guard, for a rotated loop -- and the guard runs BEFORE the preheader. When the
    // loop's whole condition was cloned into the guard (loop_rotation's `||` shape), the
    // latch's copy of the pointer is defined in the PREHEADER, so preloading in the guard
    // reads a register nothing has defined on that path: the verifier reports
    // `strict-ssa-nonstrict` and coloring then overlays two live values on one register.
    //
    // A root with no def in the function is a parameter -- available everywhere, so it is
    // not a reason to decline. Same-block is fine: the preload is appended, after the def.
    if (p.root != NO_REG) {
        if (!mentions) mentions.emplace(cfg);
        const std::vector<MentionIndex::Def> rootDefs = mentions->defs(p.root);
        CFGBlock* rootDefBlk = rootDefs.empty() ? nullptr : rootDefs.front().block;
        if (rootDefBlk && !DominanceAnalysis::dominates(rootDefBlk, loadBlock)) {
            PROMO_TRACE("  doPromote %s: root v%d is defined in %s, which does not dominate"
                        " the preload site %s\n", describeMemoryLocation(p).c_str(),
                        (int)p.root.num(), blockId(rootDefBlk).c_str(), blockId(loadBlock).c_str());
            return nullptr;
        }
    }

    // Hazard: a write to `p` between loadBlock and the loop would make the
    // preloaded value stale. Bail if any may-aliasing store sits OUTSIDE the loop
    // on the loadBlock->header path (loadBlock dominates it, it dominates header).
    // Those blocks are exactly the header's dominator-tree ancestors up to loadBlock,
    // so they are read off the idom chain rather than a scan of the function.
    std::vector<CFGBlock*> between;
    for (CFGBlock* B = header->idom; B != loadBlock; B = B->idom) {
        if (!B)
            throw std::logic_error("LICM promotion: preload block " + blockId(loadBlock) +
                                   " does not dominate header " + blockId(header));
        between.push_back(B);
    }
    for (CFGBlock* B : between) {
        if (!B->reachable || !B->irBlock || loop->contains(B)) continue;
        // THE PRELOAD BLOCK ITSELF IS NOT A HAZARD. The preload is APPENDED to
        // `loadBlock` (before its terminator), so every access already in that block
        // runs BEFORE it and cannot leave it stale -- the value it reads is the one
        // those writes produced. Scanning it anyway would make the block-level test
        // answer a question about ordering it cannot see, refusing candidates for a write
        // such as `begin()` initialising the very object being promoted. A hazard needs a block strictly BETWEEN the preload and the header.
        if (B == loadBlock) continue;
        if (!DominanceAnalysis::dominates(loadBlock, B) ||
            !DominanceAnalysis::dominates(B, header)) continue;
        for (int i = 0; i < static_cast<int>(B->irBlock->instructions.size()); ++i) {
            const MemoryAccess* a = mssa.accessFor(B, i);
            if (a && a->kind == MemoryAccessKind::Def &&
                alias(a->loc, p, &esc) != AliasResult::NoAlias) {
                PROMO_TRACE("  doPromote %s: preload would be stale -- %s at %s[%d]"
                            " writes it between preload block %s and header %s\n",
                            describeMemoryLocation(p).c_str(),
                            describeMemoryLocation(a->loc).c_str(),
                            blockId(B).c_str(), i, blockId(loadBlock).c_str(),
                            blockId(header).c_str());
                return nullptr;
            }
        }
    }

    // THE WRITE-BACK RUNS ON EVERY WAY INTO AN EXIT. From the loop, `s` is the loop's value.
    // From the preload block or a block between it and the header (scanned above), it is the
    // preload's, still what memory holds -- a rotated loop's zero-trip guard. From anywhere
    // else memory may have moved on, and the write-back would store a stale copy over it
    // (several unswitched loops leaving into one `for.end`, each writing its own back
    // there). LLVM promotes only through dedicated exits
    // (Loop::hasDedicatedExits); this keeps the guard's edge, which needs no split.
    {
        FlatSet<const CFGBlock*> current(between.begin(), between.end());
        current.insert(loadBlock);
        for (CFGBlock* X : loop->exitBlocks)
            for (CFGBlock* P : X->predecessors)
                if (!loop->contains(P) && !current.count(P)) {
                    PROMO_TRACE("  doPromote %s: exit %s is also entered from %s, around the loop past the"
                                " preload block %s\n", describeMemoryLocation(p).c_str(), blockId(X).c_str(),
                                blockId(P).c_str(), blockId(loadBlock).c_str());
                    return nullptr;
                }
    }

    // A FRAME-SLOT LOCATION HAS NO BASE REGISTER, so it is promoted through the
    // base-register-free pair -- `load_rm_slot_at` for the preload below,
    // `mov_mr_slot_at` for the writeback -- and NOT through `load_rm` / `mov_mr`, which
    // take a base. Passing `root == NO_REG` to the based builders does not fail; it
    // silently builds a RIP-RELATIVE access (`mov v802, dword [rip + 0]`), which is not
    // the slot being promoted.
    //
    // Synthesising a base with `lea` instead is the other wrong answer: the allocator
    // may colour that base into a register the access is about to read.
    //
    // What is still refused here is the case with no encoding at all: a slot with no id
    // to encode. An FP location goes through the FP pair, `fp_rm_slot_at` /
    // `fp_mr_slot_at`.
    if (p.root == NO_REG && (p.frameSlot < 0 || !kLicmPromoteSlots.asBool())) {
        PROMO_TRACE("  doPromote %s: DECLINED -- %s\n",
                    describeMemoryLocation(p).c_str(),
                    p.frameSlot < 0 ? "no base register and no frame slot to encode"
                                    : "slot-form promotion is off (licm-promote-slots)");
        return nullptr;
    }
    return loadBlock;
}

// A promoted location's access family: one per location.
enum class PromoteCls { GPR, DBL, FLT, VEC };

// Collect the MustAlias load/store sites + classify the access op family.
// Handles GPR (MOV_RM/MOV_MR) and scalar FP (MOVSD_RM/MOVSD_MR for double,
// MOVSS_RM/MOVSS_MR for float), and with `vectors` the unmasked vector moves, whose register
// holds the same bytes whichever of them reads it. A location has one type, so all sites must
// share a family; bail on anything else (a fused / indexed / converting form).
//
// THE ACCESS, not a (block, index) pair. A site is chosen solely by
// `alias(site, p) == MustAlias`, so the site's OWN location is what makes that
// decision auditable -- and a parallel vector to carry it would be a second list
// to keep in step with this one.
static bool promotionSites(CFG& cfg, const MemoryLocation& p,
                           const std::vector<const MemoryAccess*>& accs,
                           const MemorySSAResult& mssa, bool vectors,
                           std::vector<const MemoryAccess*>& loadSites,
                           std::vector<const MemoryAccess*>& storeSites,
                           PromoteCls& cls, bool& promotedSigned) {
    using Cls = PromoteCls;
    const EscapeInfo& esc = mssa.escInfo;
    bool clsSet = false;
    auto noteCls = [&](Cls c) -> bool {
        if (clsSet && c != cls) return false;   // mixed family on one location
        cls = c; clsSet = true; return true;
    };
    for (const MemoryAccess* b : accs) {
        if (alias(b->loc, p, &esc) != AliasResult::MustAlias) continue;
        Instruction& in = b->block->irBlock->instructions[b->instrIndex];
        if (b->kind == MemoryAccessKind::Use) {
            Cls c;
            if      (in.op == Op::MOV_RM ||
                     in.op == Op::MOVX_RM)  c = Cls::GPR;
            else if (in.op == Op::MOVSD_RM) c = Cls::DBL;
            else if (in.op == Op::MOVSS_RM) c = Cls::FLT;
            else if (vectors && isPlainVectorLoad(in)) c = Cls::VEC;
            else return false;
            if (!noteCls(c)) return false;
            loadSites.push_back(b);
        } else {
            Cls c;
            if      (in.op == Op::MOV_MR)   c = Cls::GPR;
            else if (in.op == Op::MOVSD_MR) c = Cls::DBL;
            else if (in.op == Op::MOVSS_MR) c = Cls::FLT;
            else if (vectors && isPlainVectorStore(in)) c = Cls::VEC;
            else return false;
            if (!noteCls(c)) return false;
            storeSites.push_back(b);
        }
    }
    if (storeSites.empty()) return false;
    const bool isFP = (cls != Cls::GPR);
    // The promoted scalar is the OBJECT's value, so it takes the type its accesses agree
    // on: LLVM promotes only when every access has the same type (AccessTy, LICM.cpp
    // promoteLoopAccessesToScalars), gcc's store motion types its temporary as the
    // reference (create_tmp_reg (TREE_TYPE (ref))). Here that is signedness: every load's
    // result and every stored value whose type is known at the object's width votes.
    // Minting it unsigned regardless would turn each signed load into an `i4 <- u4` COPY
    // -- a class change copy propagation must keep -- and that copy hides the state from
    // FSM threading. Disagreement declines, as LLVM's
    // type mismatch does; no vote keeps the unsigned default.
    promotedSigned = false;
    if (!isFP) {
        int signedVotes = 0, unsignedVotes = 0;
        auto vote = [&](VReg v) {
            if (v == NO_REG) return;
            const Function::VRegType t = cfg.function->typeOf(v);
            if (!t.known || t.bytes != p.size) return;
            (t.isSigned ? signedVotes : unsignedVotes)++;
        };
        for (const MemoryAccess* b : loadSites)
            vote(b->block->irBlock->instructions[b->instrIndex].rd);
        for (const MemoryAccess* b : storeSites)
            vote(b->block->irBlock->instructions[b->instrIndex].rs1);
        if (signedVotes && unsignedVotes) {
            PROMO_TRACE("  doPromote %s: DECLINED -- accesses disagree on signedness"
                        " (%d signed, %d unsigned)\n", describeMemoryLocation(p).c_str(),
                        signedVotes, unsignedVotes);
            return false;
        }
        promotedSigned = signedVotes > 0;
    }
    return true;
}

// Promote location `p`. Rewrite the in-loop load(s)/store(s) of `p` into a fresh
// scalar `s` (load -> `t = COPY s`, store -> `s = COPY value`), read `p` once in
// the preheader and write it back at every exit, then reconstruct SSA for `s`
// alone via the shared updater. The updater (placePhisAtIDF +
// renameDominatorTree) handles phi placement, the dom-tree value-stack rename,
// phi-input wiring, and XMM-class inheritance; `isParticipating == (v==s)` scopes
// it to `s`, exactly as BeladyRename scopes to spilled vregs.
bool LoopInvariantCodeMotion::doPromote(CFG& cfg, LoopInfo* loop,
                                        const MemoryLocation& p,
                                        const std::vector<const MemoryAccess*>& accs,
                                        const MemorySSAResult& mssa,
                                        std::optional<MentionIndex>& mentions) {
    using Cls = PromoteCls;
    CFGBlock* loadBlock = promotionPreloadBlock(cfg, loop, p, mssa, mentions);
    if (!loadBlock) return false;
    std::vector<const MemoryAccess*> loadSites, storeSites;
    Cls cls = Cls::GPR;
    bool promotedSigned = false;
    if (!promotionSites(cfg, p, accs, mssa, vectorMemory_, loadSites, storeSites, cls, promotedSigned))
        return false;
    const bool isFP = (cls != Cls::GPR);

    const VReg root = p.root;
    const int32_t off = static_cast<int32_t>(p.offset);
    // A promoted location is one register's load or store; a wider one here would have
    // its width truncated into the promoted scalar.
    if (p.size > 64)
        throw std::runtime_error("LICM promote: a " + std::to_string(p.size) + "-byte location is no register's width");
    const uint8_t sz = static_cast<uint8_t>(p.size);

    // The promoted scalar's WIDTH is exactly the promoted memory object's: the seed
    // load below reads sz bytes, extended as the object's agreed signedness says
    // (promotedSigned above), and the exit stores write the same sz bytes back. A hot
    // promoted int scalar is precisely the value worth spilling as a dword rather than
    // a qword. So this is a mint of sz and not `mintLike`: the width comes from the
    // OBJECT, not from any one source vreg. Its file is decided by `isFP` (a double or
    // a float, MOVSD / MOVSS), and the SSA-reconstruction rename below carries both to
    // s's phis.
    VRegMinter& minter = *minter_;
    const VReg s = cls == Cls::VEC ? minter.mintVector(sz)
                 : isFP            ? minter.mintXmm(sz)
                                   : minter.mint(sz, promotedSigned);
    // A vector's write-back is one of the loop's own stores at the invariant address, and its
    // preload that store's load: they keep the store's alias tags.
    std::optional<Instruction> vecStore;
    if (cls == Cls::VEC) {
        vecStore = storeSites.front()->block->irBlock->instructions[storeSites.front()->instrIndex];
        if (root == NO_REG) setMemOperand(*vecStore, SlotAddr{FrameSlotId{static_cast<uint32_t>(p.frameSlot)}, off});
        else setMemOperand(*vecStore, RegAddr{root, NO_REG, 0, off, 0});
        vecStore->rs1 = s;
    }

    // Rewrite in place (no index shift): load `t = <mov> [p]` -> `t = COPY s`;
    // store `<mov> [p], val` -> `s = COPY val` (the *_MR value is rs1). isFP
    // selects the FP COPY for an XMM scalar.
    //
    // EVERY REWRITTEN SITE IS TRACED WITH ITS OWN LOCATION. Substituting `s` for a
    // load is only correct if that load really named `p`, and the whole of that
    // judgement is one `alias()` answer. When it is wrong the promoted scalar arrives
    // where a DIFFERENT object was expected -- a small integer used as a base pointer,
    // faulting thousands of instructions from this decision, with nothing in between
    // naming the substitution. Printing the site's location next to the instruction
    // being destroyed is what turns that into a readable finding: the promoted
    // location and the rewritten location are both on the line, so a mismatch is the
    // answer rather than the start of a search.
    PROMO_TRACE("  promoting %s into v%d: %zu load(s), %zu store(s)\n",
                describeMemoryLocation(p).c_str(), static_cast<int>(s.num()),
                loadSites.size(), storeSites.size());
    for (const MemoryAccess* b : loadSites) {
        Instruction& in = b->block->irBlock->instructions[b->instrIndex];
        PROMO_TRACE("  rewrite load  %s[%d] loc=%s <- %s\n",
                    blockId(b->block).c_str(), b->instrIndex,
                    describeMemoryLocation(b->loc).c_str(), renderInstr(in).c_str());
        in = Instr::copy(in.rd, s);
    }
    for (const MemoryAccess* b : storeSites) {
        Instruction& in = b->block->irBlock->instructions[b->instrIndex];
        PROMO_TRACE("  rewrite store %s[%d] loc=%s <- %s\n",
                    blockId(b->block).c_str(), b->instrIndex,
                    describeMemoryLocation(b->loc).c_str(), renderInstr(in).c_str());
        in = Instr::copy(s, in.rs1);
    }

    // LOAD `p` into `s` at loadBlock, built from the INVARIANT root+offset (the
    // in-loop instruction's base may be a loop-local re-materialized temp). Insert
    // before the WHOLE trailing terminator run, not just the last instruction: a
    // guard block ends with `CMP; Jcc -> exit; JMP -> body`, and the load must run
    // ahead of the Jcc so it executes on the 0-iteration (Jcc-taken) path too. A
    // MOV load sets no flags, so sitting between the CMP and the Jcc is safe.
    {
        Instruction ld;
        // SLOT-FORM PRELOAD when the location has no base register. `load_rm_slot_at`
        // is the mirror of the `mov_mr_slot_at` the writeback uses below, and the pair
        // is what makes a frame-slot field promotable at all -- synthesising a base
        // with `lea` here is the hazard the decline above documents, because the
        // allocator may colour that base into a register this access is about to read.
        if (vecStore) {
            ld = *vecStore;
            ld.op = vectorLoadOf(vecStore->op);
            ld.rs1 = NO_REG;
            ld.rd = s;
            setMemOperand(ld, memOperand(*vecStore));
        }
        else if (p.root == NO_REG && isFP)
            ld = Instr::fp_rm_slot_at(s, FrameSlotId{static_cast<uint32_t>(p.frameSlot)}, sz, off);
        else if (p.root == NO_REG)
            ld = Instr::load_rm_slot_at(s, FrameSlotId{static_cast<uint32_t>(p.frameSlot)},
                                        sz, promotedSigned, off);
        else if (cls == Cls::DBL) ld = Instr::movsd_rm(s, root, off);
        else if (cls == Cls::FLT) ld = Instr::movss_rm(s, root, off);
        // load_rm extends a sub-quad seed the way the scalar's class says (MOVX_RM
        // movsx/movzx), so the promoted register holds the canonical 64-bit form of its
        // type, as the loads it replaces did. A raw 3-arg mov_rm + .size override would
        // be a plain partial load.
        else { ld = Instr::load_rm(s, root, off, sz, promotedSigned); }
        // `firstTerminatorPos`, matching the hoist site above: a backward
        // run-scan stops at a drop placed between the Jcc and the jmp and lands
        // on the fall-through edge only.
        // Mark it as the promotion preload. It has to dominate the EXITS, not just
        // the header, so it runs even when nothing wrote the location before the
        // loop -- a legitimate read of an uninitialised frame slot, which the
        // uninit-slot verifier would otherwise report. See FLAG_PROMO_PRELOAD.
        ld.setFlag(FLAG_PROMO_PRELOAD);
        auto& li = loadBlock->irBlock->instructions;
        const size_t at = InstrAccess::firstTerminatorPos(li);
        li.insert(li.begin() + at, ld);
        // The preload is the definition every promoted PHI reads on the entry edge, so
        // trace it AT THE INSERT: a promotion that builds the PHIs and loses this load
        // leaves a name with no def anywhere, which surfaces thousands of instructions
        // later as `strict-ssa-undef` naming a pass that merely carried it.
        PROMO_TRACE("  preload into %s at %zu/%zu: %s\n",
                    blockId(loadBlock).c_str(), at, li.size(),
                    renderInstr(li[at]).c_str());
    }

    // STORE `s` back to `p` at the head of every exit (after any leading phis).
    for (CFGBlock* X : loop->exitBlocks) {
        if (!X->irBlock) continue;
        Instruction st;
        // Slot-form writeback, paired with the slot-form preload above.
        if      (vecStore) st = *vecStore;
        else if (p.root == NO_REG && isFP)
            st = Instr::fp_mr_slot_at(FrameSlotId{static_cast<uint32_t>(p.frameSlot)}, s, sz, off);
        else if (p.root == NO_REG)
            st = Instr::mov_mr_slot_at(FrameSlotId{static_cast<uint32_t>(p.frameSlot)},
                                       s, sz, off);
        else if (cls == Cls::DBL) st = Instr::movsd_mr(root, off, s);
        else if (cls == Cls::FLT) st = Instr::movss_mr(root, off, s);
        else { st = Instr::mov_mr(root, off, s); st.size = sz; }
        auto& xi = X->irBlock->instructions;
        xi.insert(xi.begin() + cfgAfterPhis(*X->irBlock), st);
    }

    // SSA-reconstruct `s`: its defs are the loadBlock LOAD + each rewritten store.
    std::vector<BitVector> defBlocks(static_cast<size_t>(s.num()) + 1);
    defBlocks[s.num()].resize(cfg.numBlocks());
    defBlocks[s.num()].set(loadBlock->id);
    for (const MemoryAccess* b : storeSites) defBlocks[s.num()].set(b->block->id);

    // PLACE ONLY INSIDE `loadBlock`'s DOMINANCE SUBTREE. The preload is the scalar's
    // sole entry definition, so a block the preload does not dominate is reachable by a
    // path along which `s` was never defined -- and the IDF contains such blocks BY
    // CONSTRUCTION, a dominance frontier being precisely where a def stops dominating.
    // Minimal SSA (`return true`) would place promoted phis outside the region, and
    // `renameDominatorTree` -- passed no implicit-def seeds, which is correct, the scalar
    // arriving from no ABI register -- would fill those edges with a name defined
    // nowhere (`strict-ssa-undef`, and later RegRewrite refusing an uncolored vreg).
    //
    // The restriction loses nothing: every access this promotion rewrites is either
    // inside the loop (dominated by the header, hence by `loadBlock`) or a writeback at
    // an exit, and `loadBlock` is chosen as a dominator of the header AND every exit.
    // STRICT dominance: `b != loadBlock`. A block dominates ITSELF, but the preload is
    // inserted at `firstTerminatorPos(loadBlock)` -- near that block's END -- so a phi at
    // its TOP would read a value defined later in the same block: a def-less arg on every
    // edge into loadBlock (which can be an enclosing loop's body).
    //
    // Excluding it loses nothing. The preload RE-READS the location from memory every
    // time loadBlock executes, so a phi merging predecessor values there would be
    // overwritten immediately anyway; memory stays the source of truth across outer
    // iterations, and the writeback at the promoted loop's exits maintains it.
    auto shouldPlace = [loadBlock](VReg, const CFGBlock* b) {
        return b != loadBlock && DominanceAnalysis::dominates(loadBlock, b);
    };
    PhiPlacement pp = placePhisAtIDF(cfg, defBlocks, shouldPlace);
    // Trace the blocks the restriction KEPT OUT, not merely that it ran.
    if (kPromoteTrace) {
        for (auto& blkPtr : cfg.blocks) {
            CFGBlock* B = blkPtr.get();
            if (!B || !B->reachable) continue;
            if (DominanceAnalysis::dominates(loadBlock, B)) continue;
            PROMO_TRACE("  no-phi %s: outside preload block %s dominance subtree\n",
                        blockId(B).c_str(), blockId(loadBlock).c_str());
        }
    }

    auto isParticipating = [s](VReg v) { return v == s; };
    std::vector<ImplicitDefSeed> noImplicitDefs;
    // `renameDominatorTree` MINTS TOO, and it takes THIS pass's minter -- so its
    // names are clamped, classed and published on exactly the same terms as the
    // ones minted above, and there is no second counter to keep in step.
    // RECORD THE RENAME MAPPING. The promoted scalar `s` does not survive this call: every
    // def of it is given a fresh SSA name, so `s` is the name of a value that exists only
    // BEFORE this line. Any later question about the promoted value -- above all "did the
    // allocator spill it?" -- has to be asked about the fresh names (a trace keyed on `s`
    // reads "never spilled" when the name is merely gone).
    // What the promotion wrote, for the run's MentionIndex: the preload, the writebacks,
    // the rewritten accesses and the placed phis all name `s`, and the rename puts each
    // fresh name only where `s` was.
    mentions_->noteBlock(loadBlock);
    for (CFGBlock* X : loop->exitBlocks) mentions_->noteBlock(X);
    for (const MemoryAccess* b : loadSites) mentions_->noteBlock(b->block);
    for (const MemoryAccess* b : storeSites) mentions_->noteBlock(b->block);
    for (const auto& kv : pp.origVars) mentions_->noteBlock(kv.first);
    auto onFreshName = [&](VReg orig, VReg fresh) {
        PROMO_TRACE("  rename %s: v%d -> v%d\n",
                    cfg.function ? cfg.function->name.c_str() : "?", (int)orig.num(), (int)fresh.num());
        mentions_->alias(fresh, orig);
    };
    renameDominatorTree(cfg, pp, minter, isParticipating, onFreshName, noImplicitDefs);

    PROMO_TRACE("PROMOTED %s: s=%d root=%d off=%d cls=%s loadBlock=%s loads=%zu stores=%zu exits=%zu\n",
                cfg.function ? cfg.function->name.c_str() : "?",
                (int)s.num(), (int)root.num(), off,
                cls == Cls::DBL ? "DBL" : cls == Cls::FLT ? "FLT" : cls == Cls::VEC ? "VEC" : "GPR",
                blockId(loadBlock).c_str(),
                loadSites.size(), storeSites.size(), loop->exitBlocks.size());
    // The LOCATION, not just `root`/`off`: a slot-form location has no base register,
    // so `root=-1 off=0` names nothing a reader can match against the candidate list.
    CFG_DEBUG_PRINT("LICM", "  PROMOTED %s (loads=%zu stores=%zu exits=%zu, preload in %s)\n",
                    describeMemoryLocation(p).c_str(), loadSites.size(),
                    storeSites.size(), loop->exitBlocks.size(),
                    blockId(loadBlock).c_str());
    return true;
}

void LoopInvariantCodeMotion::collectLoopDefinitions(LoopInfo* loop,
    VRegSet& defs, VRegSet& multiDefs, VRegSet& selfWidenOnly) {
    static const bool ignoreSelfWiden = kLicmIgnoreSelfWiden.asBool();
    // Defs that are real assignments, i.e. everything but an in-place widen.
    // A vreg is multi-def on the strength of these, not of the raw def count.
    VRegMap<int> realDefs;
    // Per-vreg tally of the self-widens, so a vreg that has one and NO real def
    // in this loop can be recognised. That is the half `ignoreSelfWiden` alone
    // does not deliver: it stops the widen counting as a second ASSIGNMENT, but
    // the vreg stays in `defs`, so every USE of it still reads as variant --
    // including the widen's use of ITSELF, which is a deadlock no other
    // instruction can break.
    VRegMap<int> selfWidenDefs;
    for (CFGBlock* block : loop->blocks) {
        for (const Instruction& instr : block->irBlock->instructions) {
            // An IN-PLACE SELF-WIDEN (`movx vX, vX`) is not a second assignment.
            // It is the narrow-int return canonicalization, applied to the value
            // it already names, so the pair "def vX ; widen vX in place" is one
            // logical definition -- and counting it as two would make every
            // call returning a sub-8-byte int multi-def, hence unhoistable.
            //
            // The guard exists for a genuinely different shape: `MOV_RR v=seed`
            // followed by `SUB_RI v-=1`, where the first RESETS the value each
            // iteration so hoisting it would run the reset once. A self-widen
            // resets nothing; it rewrites the same value in place, and it is
            // loop-invariant exactly when its operand is.
            //
            // This is destructive two-address form showing through. LLVM and gcc
            // never see it because their equivalent is `%2 = sext i32 %1`, a
            // fresh SSA name, which is also why neither has a multi-def guard.
            VReg def = InstrAccess::getDef(instr);
            if (def == NO_REG) continue;
            // IT IS STILL A DEF IN THE LOOP -- only not a SECOND one. Skipping
            // the `defs` insert too would be wrong: where a self-widen is a
            // vreg's only def here, dropping it makes the vreg look
            // loop-INVARIANT, so LICM would hoist it and every in-loop reader
            // see iteration 0's value (and the affine-IV recognizer would lose
            // the widen it needs).
            defs.insert(def);
            const bool selfWiden = ignoreSelfWiden && instr.op == Op::MOVX_RR &&
                                   instr.rd == instr.rs1;
            if (selfWiden) ++selfWidenDefs[def];
            if (!selfWiden && ++realDefs[def] > 1) {
                multiDefs.insert(def);
            }
        }
    }
    // A vreg widened in place here and never really assigned here is INVARIANT
    // in this loop: its value comes from outside, and `sext(sext(x)) == sext(x)`
    // makes the widen idempotent, so hoisting it leaves every in-loop reader the
    // value it already saw. `realDefs` is the right test and a PHI is covered by
    // it -- a loop-carried value's phi IS a real def, so a genuinely varying
    // vreg never lands here.
    //
    // DEFAULT ON as an ANALYSIS fix, not a perf one: without it a self-widen is
    // its OWN variant use, so the value looks loop-variant purely because of the
    // widen, and nothing downstream of it can ever hoist. That deadlock is
    // unreachable by any other rule. In binary_search it pins `keys[k]`'s entire
    // address chain and its load inside the innermost loop; with it the loop
    // holds `keys[k]` in a register.
    // REQUIRES the chain gate, and enforces it here rather than trusting the
    // defaults to stay in step. Alone it is ACTIVELY HARMFUL: it adds hoist
    // candidates, and the per-instruction gate then takes each cheap PRODUCER
    // and refuses the CONSUMER that justified them, leaving new long-lived
    // values and no work removed -- which spills (binary_search: self-widen
    // alone 76.69 us, off 49.17, self-widen WITH the chain gate 49.26). So the
    // harmful combination is made unreachable instead of merely documented.
    //
    // The chain gate is not substitutable by giving the loop a spare register
    // (`remat-hoist-reserve`, which stops hoistRematChains spending the loop's
    // last register on a constant): self-widen without the chain gate still
    // spills, identically at reserve 1 to 4, because the hoist itself
    // manufactures the loop-live values. The `&&` stays.
    static const bool hoistSelfWiden =
        kLicmHoistSelfWiden.asBool() && kLicmGateChain.asBool();
    if (hoistSelfWiden) {
        for (const auto& kv : selfWidenDefs)
            if (!realDefs.count(kv.first)) selfWidenOnly.insert(kv.first);
    }
}

// A pure call whose callee may never return hoists from where it is the first thing the loop
// can be seen doing. Off: such a call stays in the loop, as before.
Flag kLicmFirstPureCalls{"licm-first-pure-calls", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "hoist a loop-invariant pure call whose callee may not terminate when nothing observable precedes it in the loop"};

// Whether the instruction at `idx` of `block` runs before anything the loop can be seen
// doing: the block is the header, the preheader leads nowhere but into it, and all that
// precedes the instruction there is a phi, a scope marker, register work that cannot trap, or
// another pure call. A callee that never returns then hangs at the same point of the program
// whether its call sits there or at the preheader's end: on entering the loop, after
// everything before the loop and before any effect of the first iteration.
static bool runsFirstInLoop(const LoopInfo* loop, const CFGBlock* preheader, const CFGBlock* block,
                            size_t idx) {
    if (!loop || !preheader || block != loop->header || !block->irBlock) return false;
    if (preheader->successors.size() != 1 || preheader->successors[0] != loop->header) return false;
    const auto& ins = block->irBlock->instructions;
    for (size_t k = 0; k < idx && k < ins.size(); ++k) {
        const Instruction& before = ins[k];
        const Op op = before.op;
        if (op == OpRegistry::PHI || op == OpRegistry::SCOPE_BEGIN || op == OpRegistry::SCOPE_END ||
            op == OpRegistry::NOP)
            continue;
        if (op == Op::COPY || op == Op::MOV_RR || op == Op::MOV_RI || op == Op::LEA_R) continue;
        if (isSpeculativeHoistOp(op) || isTrapFreeXmmOp(op)) continue;
        if (op == OpRegistry::CALL && before.callTarget() &&
            before.callTarget()->purity != CallableInfo::Purity::NEITHER)
            continue;
        return false;
    }
    return true;
}

bool LoopInvariantCodeMotion::isLoopInvariant(
    const Instruction& instr,
    const Function& fn,
    LoopInfo* loop,
    const VRegSet& loopDefs,
    const VRegSet& multiDefs,
    const VRegSet& selfWidenOnly,
    const VRegSet& invariantDefSet,
    const VRegMap<std::pair<const CFGBlock*, size_t>>& invariantDefSite,
    CFGBlock* preheader,
    const MemorySSAResult& mssa,
    const CFGBlock* useBlock, size_t useIdx)
{
    // Must be a pure computation (no side effects, no memory access).
    // EXCEPTION : MOV_RM (memory load) is impure under InstrAccess's
    // bookkeeping because a load can be invalidated by a concurrent
    // store. But it's still hoistable if (a) the address is loop-
    // invariant -- enforced by the per-use uses-loop walk below, since
    // the base/index registers are operands -- AND (b) no in-loop store
    // could alias the load -- enforced by the MemorySSA clobber check
    // before returning true. The narrow exception unlocks the canonical
    // "load arr.data once per loop, store through it" pattern that
    // every Array<T> hot loop hits, costing one extra MOV_RM per
    // iteration without the hoist (conphorm/test_cfg_licm.cpp's
    // "loop-invariant member load IS hoisted" test checks it).
    // A scalar FP load too (`licm-fp-loads`): the clobber question below is the same for
    // either class -- a polynomial's coefficient from a const global, read beside the loop's
    // stores, would otherwise be reloaded every iteration.
    static const bool fpLoads = kLicmFpLoads.asBool();
    const bool isHoistableLoad = InstrAccess::isGprMemLoad(instr.op) ||
        (fpLoads && (instr.op == Op::MOVSD_RM || instr.op == Op::MOVSS_RM)) ||
        (vectorMemory_ && isPlainVectorLoad(instr));

    // A loop-invariant PURE CALL is hoistable on the same terms as a load.
    // The opcode table has to call every CALL impure because an opcode
    // cannot see who is being called; the per-callee fact is what lifts that,
    // exactly as it does for DCE.
    //
    // TERMINATION IS REQUIRED, not optional. Hoisting a call that may never
    // return moves the hang to the preheader -- it is the same reason DCE will
    // not delete such a call, and the reason the lattice keeps the two facts
    // apart.
    //
    // EXCEPT where the hang does not move: a call that is the first thing the loop
    // can be seen doing (runsFirstInLoop) hangs on entering the loop either way, so
    // a callee with a loop of its own -- a search, a length -- hoists from there
    // without the termination fact (`licm-first-pure-calls`). It is the call gcc
    // hoists as "always executed".
    //
    // NOT added to the speculative allow-list below, deliberately: that tier is
    // for trap-free arithmetic whose evaluation is free, and a call is neither.
    // It falls to the dominance-required tier, so it hoists only from a block
    // that dominates every exiting block -- if the loop runs, the call ran.
    static const bool licmPureCalls = kLicmPureCalls.asBool();
    static const bool firstPureCalls = kLicmFirstPureCalls.asBool();
    const bool pureCallee =
        licmPureCalls && instr.op == OpRegistry::CALL && instr.callTarget() &&
        instr.callTarget()->purity != CallableInfo::Purity::NEITHER;
    const bool runsFirst = pureCallee && !instr.callTarget()->alwaysTerminates && firstPureCalls &&
                           runsFirstInLoop(loop, preheader, useBlock, useIdx);
    const bool isPureCall = pureCallee && (instr.callTarget()->alwaysTerminates || runsFirst);
    // Only a PURE callee reads memory; a CONST one reads nothing, so no store
    // in the loop can change its answer and the clobber walk below is moot.
    const bool pureCallReadsMemory =
        isPureCall && instr.callTarget()->purity == CallableInfo::Purity::PURE;

    // Trace the CALL decision at the point it is made. The candidate line at the
    // end of this function only prints once every later gate has passed, so a
    // call rejected here would produce no output at all -- indistinguishable from
    // one LICM never looked at.
    if (instr.op == OpRegistry::CALL && cfgDebugActive()) {
        const CallableInfo* c = instr.callTarget();
        CFG_DEBUG_PRINT("LICM", "      call '%s' purity=%s terminates=%d first-in-loop=%d -> %s\n",
                        c ? c->mangledName.c_str() : "(no target)",
                        !c ? "?"
                           : c->purity == CallableInfo::Purity::CONSTANT ? "CONST"
                           : c->purity == CallableInfo::Purity::PURE     ? "PURE" : "NEITHER",
                        c ? (int)c->alwaysTerminates : -1, runsFirst ? 1 : 0,
                        isPureCall ? "eligible" : "rejected");
    }

    if (!isHoistableLoad && !isPureCall && !InstrAccess::isPure(instr.op)) {
        return false;
    }
    // A flag READER (CMOVcc, SETcc, ADC...) has an input no register names: the flags,
    // set by an instruction in the loop. Constant operands do not make it invariant --
    // `cmovne v216, 1, 0` selecting `n % 2 == 0 ? 1 : 0`, hoisted into the preheader,
    // would read whatever flags the preheader left and give every iteration one answer.
    if (InstrAccess::readsFlag(instr, fn, rflag::ALL)) {
        CFG_DEBUG_PRINT("LICM", "      REJECT %s : reads flags\n", renderInstr(instr).c_str());
        return false;
    }

    // Must define a register
    VReg def = InstrAccess::getDef(instr);
    if (def == NO_REG) {
        return false;
    }

    // Never hoist instructions that define physical registers (0-15).
    // IRGen emits prologue/epilogue with physical registers (RBP, RSP, RAX)
    // before CC Lowering. These are not tracked by dataflow analyses.
    if (x64::isPhysicalIndex(def)) {
        return false;
    }

    CFG_DEBUG_PRINT("LICM", "    invcheck @%s[%zu] %s\n",
                    blockId(useBlock).c_str(), useIdx,
                    renderInstr(instr).c_str());

    // Post-3-address: RMW ops have explicit rs1/rs2 sources. Loop-varying
    // accumulator patterns are detected by the multiDefs check below
    // (rd defined multiple times in the loop).

    // If this register is defined multiple times in the loop, don't hoist.
    // E.g., MOV_RR v28=v24 followed by SUB_RI v28-=1: the MOV resets v28
    // each iteration. Hoisting it would only execute the reset once.
    if (multiDefs.count(def)) {
        CFG_DEBUG_PRINT("LICM", "      REJECT %s : multiDef\n", renderInstr(instr).c_str());
        // "multiDef" alone is a verdict, not evidence: the two def sites decide
        // WHICH bug this is (a destructive two-address chain that is really one
        // assignment, vs. clones of one value in an unroller's main/rem copies,
        // vs. a genuine loop-carried accumulator). Name them.
        if (loop && cfgDebugActive()) {
            for (CFGBlock* b : loop->blocks) {
                if (!b || !b->irBlock) continue;
                for (size_t i = 0; i < b->irBlock->instructions.size(); ++i) {
                    const Instruction& d = b->irBlock->instructions[i];
                    if (InstrAccess::getDef(d) != def) continue;
                    CFG_DEBUG_PRINT("LICM", "        def-site v%d @%s[%zu]: %s\n",
                                    (int)def.num(), blockId(b).c_str(), i,
                                    renderInstr(d).c_str());
                }
            }
        }
        return false;
    }

    // Check all uses — each must be loop-invariant
    VRegList uses;
    InstrAccess::getUses(instr, uses);

    for (VReg use : uses) {
        if (use == NO_REG) continue;

        // If defined in the loop, it's invariant only if its def is itself a
        // known-invariant instruction (O(1) via invariantDefSet, which holds the
        // vregs defined by already-marked invariant instructions).
        // A vreg whose only in-loop defs are IN-PLACE SELF-WIDENS is invariant
        // here (see collectLoopDefinitions), so reading it does not make this
        // instruction variant. Without this the self-widen is its own variant
        // use and nothing downstream of it can ever hoist.
        if (selfWidenOnly.count(use)) continue;
        if (loopDefs.count(use) && !invariantDefSet.count(use)) {
            CFG_DEBUG_PRINT("LICM", "      REJECT %s : variant-use=v%d\n",
                            renderInstr(instr).c_str(), (int)use.num());
            // Same reasoning as the multiDef evidence above: "v30 is variant"
            // is a verdict. WHERE v30 is defined is what says whether this loop
            // legitimately contains its def, or whether the loop's block set
            // reaches outside itself and is claiming an enclosing block's value.
            if (loop && cfgDebugActive()) {
                for (CFGBlock* b : loop->blocks) {
                    if (!b || !b->irBlock) continue;
                    for (size_t i = 0; i < b->irBlock->instructions.size(); ++i) {
                        const Instruction& d = b->irBlock->instructions[i];
                        if (InstrAccess::getDef(d) != use) continue;
                        CFG_DEBUG_PRINT("LICM", "        use-def v%d @%s[%zu]: %s\n",
                                        (int)use.num(), blockId(b).c_str(),
                                        i, renderInstr(d).c_str());
                    }
                }
            }
            return false;  // Uses a loop-variant value
        }
        // Defined in the loop by an invariant instruction: that value reaches this read
        // only where its def DOMINATES the read. This IR is not SSA, so a vreg the loop
        // sets late (`lo = 0x80` at the end of utf8_decode's byte loop) may also be set
        // before the loop, and that value reaches the first iteration's earlier read --
        // a read hoisted as invariant would take the in-loop constant for every iteration.
        if (auto site = invariantDefSite.find(use); site != invariantDefSite.end()) {
            const auto [db, di] = site->second;
            const bool dominates = db == useBlock ? di < useIdx
                                                  : DominanceAnalysis::dominates(db, useBlock);
            if (!dominates) {
                CFG_DEBUG_PRINT("LICM", "      REJECT %s : v%d's in-loop def @%s[%zu] does not dominate it\n",
                                renderInstr(instr).c_str(), (int)use.num(), blockId(db).c_str(), di);
                return false;
            }
        }
        // Use is defined outside the loop -> invariant w.r.t. this loop.
        // No "one of the use's defs dominates the preheader" check: the
        // hoist-pruning pre-pass in processLoop plus the per-instruction
        // multi-def guard above suffice, and that check rejects legitimate
        // hoists where the use reaches the preheader via a non-dominating
        // but well-formed dataflow path.
    }

    // Loads need a final memory-safety check: the address is invariant (uses
    // passed above) but an in-loop store/CALL could overwrite the loaded value.
    // Hoistable iff the load's nearest may-aliasing clobber lives OUTSIDE the
    // loop (dominates the preheader). A clobber inside the loop -- an aliasing
    // store/CALL the phi-aware walk could not see through -- means the value
    // changes across iterations.
    // A PURE call asks the identical question a load does -- its answer depends
    // on memory, so an in-loop store could change it between iterations -- and
    // gets the identical check. A CONST call reads nothing and skips it.
    if (isHoistableLoad || pureCallReadsMemory) {
        MemoryAccess* useAcc = mssa.accessFor(useBlock, static_cast<int>(useIdx));
        MemoryAccess* clob = useAcc ? mssa.clobberFor(useAcc) : nullptr;
        const bool clobberOutsideLoop = clob &&
            (clob->kind == MemoryAccessKind::LiveOnEntry ||
             (clob->block && DominanceAnalysis::dominates(clob->block, preheader)));
        if (!clobberOutsideLoop) {
            // NAME THE LOCATION, not just the instruction. Two loads in one loop can
            // read different objects through identically-shaped addresses -- in the
            // `oset` walk the iterator and the end sentinel are both `[vN + 0]` -- and
            // only the resolved location says which was rejected.
            CFG_DEBUG_PRINT("LICM",
                            "      REJECT %s : %s of %s clobbered inside loop, by %s\n",
                            renderInstr(instr).c_str(),
                            isHoistableLoad ? "load" : "pure call",
                            useAcc ? describeMemoryLocation(useAcc->loc).c_str()
                                   : "<no access>",
                            (clob && clob->block) ? blockId(clob->block).c_str()
                                                  : "<entry>");
            return false;
        }
    }
    if (isPureCall)
        CFG_DEBUG_PRINT("LICM", "      pure-call hoist candidate '%s' (%s)\n",
                        instr.callTarget()->mangledName.c_str(),
                        pureCallReadsMemory ? "PURE" : "CONST");

    CFG_DEBUG_PRINT("LICM", "      INVARIANT %s\n", renderInstr(instr).c_str());
    return true;
}


// Can this load be executed speculatively? Only when its address is inside a stack
// object: LLVM's isSafeToSpeculativelyExecute admits a load whose pointer is
// dereferenceable, and an alloca is. Ours is the frame slot -- a slot-form access
// (an OpndSlot operand), or one whose base is, through copies and constant-offset LEAs,
// a slot-form LEA. A stack read cannot fault, so running it once in the preheader
// when the loop body might have skipped it is harmless; INVARIANCE is decided
// elsewhere (MemorySSA), this only answers SAFETY.
//
// Every link must have exactly ONE definition in the function: this pass also runs
// on pre-SSA IR, where a vreg can be reassigned and `defOf` keeps only the first
// def, so a multiply-defined base could name a different value than the load reads.
// No index register: an unbounded index could leave the frame.
//
// The shape: a bitset's `find_next` reads `b.bias` from the stack in a block after
// the words-length check, so tier 2 refuses it ("NOT the header") although nothing in
// the loop writes the bitset.
static bool isStackSpeculatableLoad(const Instruction& in, LicmDefs& defs) {
    if (!isMemLoad(in.op)) return false;
    const MemOperand addr = memOperand(in);
    if (std::holds_alternative<SlotAddr>(addr)) return true;
    const RegAddr& r = std::get<RegAddr>(addr);
    if (r.index != NO_REG) return false;
    VReg b = r.base;
    for (int guard = 0; guard < 8 && b != NO_REG; ++guard) {
        if (x64::isPhysicalIndex(b)) return false;   // physical base
        const LicmDefs::Facts f = defs.of(b);
        if (f.count != 1 || !f.first) return false;
        const Instruction& d = *f.first;
        if (d.op == Op::LEA_R) {
            const MemOperand la = memOperand(d);
            if (std::holds_alternative<SlotAddr>(la)) return true;
            const RegAddr& lr = std::get<RegAddr>(la);
            if (lr.index != NO_REG) return false;                    // indexed LEA
            b = lr.base;
            continue;
        }
        if (VReg s = InstrAccess::virtualCopySource(d); s != NO_REG) { b = s; continue; }
        return false;
    }
    return false;
}

// The speculative tier of isSafeToHoist: pure, trap-free ops, safe to evaluate in the
// preheader even when the loop body would not have. Shared with rewriteInPlaceChains,
// which hoists a whole chain from a block that need not dominate the exits.
// A register-only op writing a vector register: no XMM form traps (FP exceptions are
// masked, and there is no vector integer divide), as LLVM's isSafeToSpeculativelyExecute
// also holds for FP. The vectorizer's splats, lane offsets and zeroed accumulators are
// these, built in a preheader that for a nested loop lies inside the enclosing loop.
// Speculated only where nothing stays legacy-SSE (speculateVectorOps_): a hoisted 32-byte
// value is live across the code between, and legacy FP code there runs against its dirty
// upper halves (a test's fill splats, hoisted out of a loop over maxsd checks).
bool isTrapFreeXmmOp(Op op) {
    return InstrAccess::isPure(op) && opshape::operandShape(op).rd.cls == opshape::Cls::Xmm;
}

bool isSpeculativeHoistOp(Op op) {
    if (isGprIntAluOp(op)) return true;
    switch (op) {
        // MOVX_RR (sign/zero-extend a register) is pure and cannot trap, so it
        // belongs in this tier on the same terms as the arithmetic above. The
        // MOV_RR / MOV_RI / COPY exclusion below is specific to a hoisted
        // CONSTANT, and a widen carries no constant to inline.
        case Op::MOVX_RR:
            return true;
        // The following ops are intentionally NOT in the speculative-
        // hoist allowance -- each exposes a JIT codegen bug downstream:
        //
        //   LEA_R              -- hoisted stack-address LEAs interact with
        //                        sized-narrowing copies downstream, producing
        //                        a low-32-bit-only pointer (seen as a realloc
        //                        size argument of 0x100000010). Interpreter
        //                        agrees with non-hoist; JIT corrupts.
        //   MOV_RR / MOV_RI /  -- hoisting a MOV_RI constant lets a later
        //   COPY                 pass inline the constant into its uses
        //                        (rewriting `MOV_RR x, hoisted_const` into
        //                        `MOV_RI x, value`); the original hoisted
        //                        MOV_RI then sits dead in the IR but still
        //                        counts toward colour pressure, forces a
        //                        graceful spill, and the SpilledPhiLower-
        //                        derived JIT codegen mis-routes a slot --
        //                        a crash at runtime, clean under the
        //                        interpreter.
        //
        // Both are JIT-codegen bugs exposed (not caused) by LICM:
        // semantically the hoists are correct (the interpreter agrees in
        // every configuration).
        default:
            return false;
    }
}

struct HoistSafetyRow { HoistSafety s; const char* name; bool allows; };
static const HoistSafetyRow kHoistSafetyRows[] = {
    {HoistSafety::ValueAddressLea, "address LEA over virtual registers", true},
    {HoistSafety::Speculative,     "speculative (pure, cannot trap)",    true},
    {HoistSafety::TrapFreeVector,  "trap-free vector op",                true},
    {HoistSafety::PureCall,        "pure always-terminating call",       true},
    {HoistSafety::InHeader,        "in the header",                      true},
    {HoistSafety::DominatesExits,  "dominates every exit",               true},
    {HoistSafety::FrameLea,        "frame/stack address LEA (codegen exclusion)", false},
    {HoistSafety::Move,            "move/copy/constant (codegen exclusion)",      false},
    {HoistSafety::MissesAnExit,    "not speculatable and misses an exit",         false},
};

static const HoistSafetyRow& hoistSafetyRow(HoistSafety s) {
    for (const HoistSafetyRow& r : kHoistSafetyRows)
        if (r.s == s) return r;
    throw std::logic_error("hoistSafetyRow: a HoistSafety with no row");
}

const char* hoistSafetyName(HoistSafety s) { return hoistSafetyRow(s).name; }
bool hoistSafetyAllows(HoistSafety s) { return hoistSafetyRow(s).allows; }

bool LoopInvariantCodeMotion::isSafeToHoist(CFGBlock* block, LoopInfo* loop, const Instruction& instr) {
    CFGBlock* undominatedExit = nullptr;
    return hoistSafetyAllows(hoistSafety(block, loop, instr, undominatedExit));
}

HoistSafety LoopInvariantCodeMotion::hoistSafety(CFGBlock* block, LoopInfo* loop, const Instruction& instr,
                                                 CFGBlock*& undominatedExit) {
    undominatedExit = nullptr;
    // Codegen-hoist exclusion -- orthogonal to the speculative/dominance tiers
    // below. These movers are semantically fine to hoist, but doing so surfaces
    // downstream regalloc/JIT-codegen bugs (see the per-op notes in the
    // speculative switch). They were excluded from the speculative tier by
    // omission, but the `block == loop->header` dominance shortcut further down
    // does NOT re-check op kind. In a NON-rotated loop the header is the cond
    // block, so body movers never reach that shortcut; in a ROTATED loop the
    // header IS the loop body, so a body LEA_R/MOV_RI would slip through it and
    // be hoisted (call-arg setup hoisted into a preheader is then clobbered by
    // the in-loop CALL's caller-saved regs, and the 2nd iteration runs on
    // garbage). Exclude here so both tiers agree, matching the non-rotated
    // behaviour.
    switch (instr.op) {
        case Op::LEA_R: {
            // A constant-offset address LEA -- `lea rd, [base + disp]`, no
            // variable index -- is loop-invariant whenever `base` is, for ANY
            // field offset (this is what makes `obj.field` in a hot loop
            // hoistable regardless of which field; offset 0 is not special).
            //
            // EXCLUDE frame/stack-address LEAs (`lea [rbp/rsp + disp]`): hoisting
            // those exposes the pointer-narrowing JIT bug noted in
            // isSpeculativeHoistOp. The distinguisher works in BOTH
            // framed and frameless modes WITHOUT a mode flag: LICM runs
            // pre-regalloc, where a real field address has a VREG base while a
            // frame address has a PHYSICAL base reg (RBP in framed, RSP under
            // useRspAddressing). The RBP->RSP frameless rewrite is post-LICM, so
            // RBP is never a general field base here -- a physical-base test
            // rejects exactly the frame LEAs and admits the pointer LEAs. (Note:
            // in frameless mode RBP becomes a general allocatable register, but
            // only after this pass, so we never wrongly reject an RBP-based
            // field LEA -- there are none at this stage.)
            //
            // An INDEX is admitted on the same terms: a virtual index register makes
            // the LEA plain arithmetic over values (`lea v32, [v31 + v31*2]`, the
            // `3 * q` of a modulus by 3), which is no more a frame address than the
            // index-free form. Refused, it would pin `t % 3`'s finishing ops and the
            // conversion that reads them inside every loop computing `double(t % 3)`.
            static const bool indexed = kLicmHoistIndexedLea.asBool();
            bool baseIsVReg = (instr.rs1 == NO_REG || x64::isVirtualReg(instr.rs1));
            bool indexIsVRegOrNone = (instr.rs2 == NO_REG) ||
                                     (indexed && x64::isVirtualReg(instr.rs2));
            return baseIsVReg && indexIsVRegOrNone ? HoistSafety::ValueAddressLea : HoistSafety::FrameLea;
        }
        case Op::MOV_RR:
        case Op::MOV_RI:
        case Op::COPY:
            return HoistSafety::Move;
        default:
            break;
    }

    // Two-tier safety check.
    //
    // 1. Speculatively safe — the instruction is pure and cannot trap, so
    //    executing it once in the preheader is harmless even if the loop
    //    body would otherwise have skipped it (loop runs zero times,
    //    instruction is in a never-taken branch, etc.). All side-effect-
    //    free arithmetic / move ops fall in this bucket; what's EXCLUDED is
    //    divide/modulo (could trap on /0) and anything else whose evaluation
    //    has visible cost — flag-setting compares, sized stores, etc. —
    //    isPure already filters the latter out before this point. The
    //    arithmetic gate below is conservative; expand it as new opcodes
    //    that are demonstrably trap-free are added.
    //
    //    Without this branch, an IMUL of two loop-invariant values inside a
    //    `for 0..n : j` body cannot be hoisted: the body never dominates
    //    the header (which is also the exiting block), so the strict
    //    dominance check below rejects it. That's exactly LLVM
    //    MachineLICM's speculative hoist allowance, and is the bulk of what
    //    pre-RA LICM is for.
    if (isSpeculativeHoistOp(instr.op)) return HoistSafety::Speculative;
    if (speculateVectorOps_ && isTrapFreeXmmOp(instr.op)) return HoistSafety::TrapFreeVector;

    // 1b. A PURE, ALWAYS-TERMINATING call is speculatable on the same terms,
    //     behind kLicmSpeculatePureCalls. Both halves of tier 1's requirement
    //     hold: the callee has no side effects to duplicate and it finishes, so
    //     evaluating it once in the preheader is observationally identical to not
    //     evaluating it. What it is NOT is FREE, which is why this is a separate
    //     opt-in rather than another case in the switch above -- the trade is one
    //     call on a loop that runs zero times against N calls on one that does.
    //
    //     The shape is the BOUNDS CHECK: `at`'s `data` / `len` land after the
    //     check, whose failing arm exits to `panic`, so neither dominates every exit
    //     and tier 2 below refuses them -- one call PER ELEMENT, where the unchecked
    //     `[]` has no branch, sits in the header and hoists.
    //
    //     `data`'s argument arrives via `lea ; mov rd, rs`, and the MOV_RR/COPY
    //     exclusion at the top of this function keeps that copy from hoisting or
    //     being PROMOTEd, which would make the closure pass drop the call for
    //     depending on a non-hoisted root. pruneClosure instead clones the copy and
    //     the `lea` it reads into the preheader for a hoisted user (rematChain, under
    //     kLicmHoistCopies), so the call keeps its candidacy. Default OFF.
    //
    //     Purity and termination are the per-callee facts the pure-call gate earlier
    //     in this file already established; this only decides whether to act on them
    //     where dominance fails.
    static const bool speculatePureCalls = kLicmSpeculatePureCalls.asBool();
    if (speculatePureCalls && instr.op == OpRegistry::CALL && instr.callTarget() &&
        instr.callTarget()->purity != CallableInfo::Purity::NEITHER &&
        instr.callTarget()->alwaysTerminates) {
        return HoistSafety::PureCall;
    }

    // 2. Dominance-required fallback for instructions whose execution we
    //    can't speculate — they must execute on every iteration that
    //    reaches a loop exit, which we enforce by requiring B to dominate
    //    all exiting blocks of L.
    //
    // The loop header trivially dominates all blocks in a natural loop, so
    // instructions in the header are always safe to hoist.
    if (block == loop->header) return HoistSafety::InHeader;

    for (CFGBlock* lb : loop->blocks) {
        // Check whether lb is an exiting block
        bool isExiting = false;
        for (CFGBlock* succ : lb->successors) {
            if (!loop->contains(succ) && succ != loop->header) {
                isExiting = true;
                break;
            }
        }
        // Also check header exits
        if (!isExiting && lb == loop->header) {
            for (CFGBlock* succ : lb->successors) {
                if (!loop->contains(succ)) {
                    isExiting = true;
                    break;
                }
            }
        }
        if (isExiting && !DominanceAnalysis::dominates(block, lb)) {
            undominatedExit = lb;
            return HoistSafety::MissesAnExit;
        }
    }

    return HoistSafety::DominatesExits;
}

