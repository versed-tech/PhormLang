#include <transphorm/cfg/analyses/available_exprs.h>

#include <inphorm/instr_table.h>   // rflag::ALL (implicit-flag-use mask)
#include <inphorm/phys_reg_set.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>   // OpRegistry::GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/gen_kill.h>   // solveForwardGenKill
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <string>


Flag kCseCheapEndsAtCall{"cse-cheap-ends-at-call", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "CSE recomputes a cheap value of one register after a call instead of holding it across. Default ON"};

bool isCheapAsAMove(const Instruction& in) {
    switch (in.op) {
        case Op::ADD_RR: case Op::SUB_RR: case Op::AND_RR: case Op::OR_RR: case Op::XOR_RR:
        case Op::ADD_RI: case Op::SUB_RI: case Op::AND_RI: case Op::OR_RI: case Op::XOR_RI:
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
        case Op::LEA_R: case Op::MOVX_RR:
            return !in.isRdFP() && !in.isRsFP();
        default:
            return false;
    }
}

std::vector<DependencyRunner> AvailableExprsAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

void AvailableExprsAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_PRINT("AvailableExprs", "%s: starting\n", cfg.function->name.c_str());
    // Recorded before anything can read the kill rule: killsExpr needs it to resolve an ASM_BLOCK's
    // payload, and CSE calls killsExpr directly on this same analysis object.
    fn_ = cfg.function;

    // First pass: collect all expressions
    { CFG_PASS_TIME("Avail::Collect"); collectExpressions(cfg); }

    size_t numExprs = allExprs_.size();
    if (numExprs == 0) return;

    // After collectExpressions (allExprs_ is final from here) and before the first
    // computeGenKill, which reads it.
    buildOperandIndex();

    // CSE::Avail split by phase: the dense sets (Init, Solve) grow as blocks x expressions,
    // GenKill and Collect with the instructions.
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("Avail::Init");
    // Initialize availIn, availOut for each block
    for (auto& block : cfg.blocks) {
        block->availIn.resize(numExprs);
        block->availOut.resize(numExprs);

        if (block.get() == cfg.entry) {
            block->availIn.clearAll();
        } else {
            // Start with all set (for intersection)
            block->availIn.setAll();
        }
        block->availOut.clearAll();
    }

    // Compute gen and kill for each block
    std::vector<BitVector> gen(cfg.numBlocks(), BitVector(numExprs));
    std::vector<BitVector> kill(cfg.numBlocks(), BitVector(numExprs));

    phase.emplace("Avail::GenKill");
    for (auto& block : cfg.blocks) {
        if (block->reachable) {
            computeGenKill(*block, gen[block->id], kill[block->id], numExprs);
        }
    }
    phase.emplace("Avail::Solve");

    // Forward dataflow with intersection, through the shared solver (gen_kill.h): it commits
    // availIn on every visit -- committed only when availOut changes, a block keeps its
    // all-set seed and CSE reuses i0+B_size past a rotated loop-guard skip edge -- and
    // checks the result before returning. The sets live on the blocks; the solver works on
    // vectors indexed by block id, so they are MOVED there and back: a copy, and a fresh
    // blocks x expressions set for each side, would be most of the phase. `out` starts as the cleared availOut, the solver's all-zero start.
    {
        std::vector<BitVector> in(cfg.numBlocks());
        std::vector<BitVector> out(cfg.numBlocks());
        for (auto& block : cfg.blocks) {
            in[block->id] = std::move(block->availIn);
            out[block->id] = std::move(block->availOut);
        }
        { CFG_PASS_TIME("Avail::Solver");
        solveForwardGenKill(cfg, numExprs, GenKillMeet::Intersect, "AvailableExprs", gen, kill,
                            in, out); }
        for (auto& block : cfg.blocks) {
            block->availIn = std::move(in[block->id]);
            block->availOut = std::move(out[block->id]);
        }
    }

    // Generalized diagnostic: expression table + per-block gen/kill/in/out,
    // block-id annotated. Drives CSE-reuse soundness debugging: an
    // expression marked availIn at a block whose generating def does NOT
    // dominate it is an unsound reuse candidate.
    // Nothing to say when the function has no candidate expressions: the table
    // is empty and so is every gen/kill/in/out below it, so the whole dump is
    // one long restatement of "no data". Most functions are this case, which is
    // how a capture reaches millions of lines.
    if (cfgDebugActive() && numExprs > 0) {
        for (size_t i = 0; i < numExprs; ++i) {
            const Expression& e = allExprs_[i];
            CFG_DEBUG_PRINT("AvailExprDump",
                "  expr%zu: %s v%d,v%d (first-result v%d @ %s)\n",
                i, opToString(e.op), (int)e.leftOperand.num(), (int)e.rightOperand.num(),
                (int)e.resultReg.num(), e.block ? blockId(e.block).c_str() : "?");
        }
        for (auto& block : cfg.blocks) {
            if (!block->reachable) continue;
            std::string preds;
            for (CFGBlock* p : block->predecessors) {
                preds += "b" + std::to_string(p->id) + " ";
            }
            CFG_DEBUG_PRINT("AvailExprDump", "  %s preds=[%s]\n",
                blockId(block.get()).c_str(), preds.c_str());
            CFG_DEBUG_BITVEC("AvailExprDump", "    gen", gen[block->id], numExprs);
            CFG_DEBUG_BITVEC("AvailExprDump", "    kill", kill[block->id], numExprs);
            CFG_DEBUG_BITVEC("AvailExprDump", "    in", block->availIn, numExprs);
            CFG_DEBUG_BITVEC("AvailExprDump", "    out", block->availOut, numExprs);
        }
    }
}

// Canonical value-numbering key: pure, defines a register, arity in {0,1,2}.
// Unary/nullary ops carry NO_REG in the empty operand slots; imm/disp key the
// immediate and displacement so `SHL_RI v,2` vs `,3` and `LEA [A]` vs `[B]`
// stay distinct. See the header for why every arity is admitted (post-unroll
// per-copy CVTSI2SD / LEA invariants are unary / nullary).
bool AvailableExprsAnalysis::exprKey(const Instruction& instr, const Function& fn, Op& op,
                                     VReg& left, VReg& right,
                                     int64_t& imm, int64_t& disp, int8_t& scale,
                                     uint8_t& size, uint32_t& flags) {
    if (!InstrAccess::isPure(instr.op)) return false;
    if (InstrAccess::getDef(instr) == NO_REG) return false;
    // Module-address materialization ops (GLOBAL_ADDR / RODATA_ADDR / FUNC_ADDR)
    // are runtime-registered rip-relative address defs OWNED by the dedicated
    // cseNullaryImmDefs pass, which keys them soundly (op + disp + funcName,
    // block-local, NOP+rename on strict SSA). They are `isPure`, and a
    // zero-offset GLOBAL_ADDR (`[sentinel 0]`) or ANY FUNC_ADDR carries
    // disp==0, so the `disp != 0` guard below does NOT catch them. This
    // generalized key omits `funcName` and the module identity, so two distinct
    // addresses with the same (op, disp) collide -> CSE merges them into a wrong
    // address (FUNC_ADDR: two different functions; GLOBAL_ADDR: two modules'
    // bases), and cross-block reuse drags the materialized address across
    // intervening calls. Leave them to cseNullaryImmDefs, per the note below.
    if (instr.op == OpRegistry::GLOBAL_ADDR ||
        instr.op == OpRegistry::RODATA_ADDR ||
        instr.op == OpRegistry::FUNC_ADDR) return false;
    // Ops that READ implicit CPU flags (CMOVcc, ADC, SBB, RCL/RCR) have a hidden
    // input -- the flags set by a prior compare/arith -- that this key cannot
    // represent. There is no flag-generation term here, and computeGenKill only
    // kills on register redefinition, not on a flag clobber, so two consumers of
    // DIFFERENT flag states would be value-numbered identically and merged.
    // LLVM/GCC model the flags register as an explicit operand/dependency; lacking
    // that, exclude any flag reader. Flag WRITERS (INC/DEC/ADD/...) are fine --
    // they read no flags and their value is fully keyed by their operands.
    if (InstrAccess::readsFlag(instr, fn, rflag::ALL)) return false;
    // Address-materialization ops carry a SYMBOLIC address -- a frame slot
    // (OpndSlot, resolved late by FrameFinalize) or a rip-relative module address.
    //
    // The ONE exception is a frame-slot LEA (`lea rd, [frame-slot]`): an
    // identical slot yields an identical address, so it IS safe to value-number.
    // An unrolled loop re-materializes the same stack-buffer base once per copy
    // (8x `lea rdx, [buf]`); collapsing them to one keeps the base in a single
    // register instead of recomputing it, and removes the per-copy address
    // dependency the loads would otherwise carry. The FIRST lea keeps its slot
    // and is resolved to a concrete `[rsp+off]` by FrameFinalize; each duplicate
    // becomes a COPY of that resolved register, and the COPY rewrite drops the
    // memory operand (dropMemOperand) so FrameFinalize skips it (a COPY carrying
    // a slot aborts FrameFinalize with "slot kind Invalid").
    //
    // Every OTHER address op stays excluded: a rip-relative address goes to
    // cseNullaryImmDefs, and a frame-slot load/store/ARITH_RM is not `isPure`
    // anyway (memory effect), so only the LEA reaches this carve-out.
    const OpndSlot* slot = std::get_if<OpndSlot>(&instr.operand);
    const OpndAddr* addr = std::get_if<OpndAddr>(&instr.operand);
    const bool frameSlotLea = (instr.op == Op::LEA_R && slot);
    if (!frameSlotLea && (!addr || addr->disp != 0)) return false;
    // Trivial copies / immediate loads are NOT worth value-numbering: CSE'ing a
    // register-copy or a `mov r, imm` yields no compute saving (copy-propagation
    // and coalescing already handle them) and only lengthens live ranges. LLVM's
    // EarlyCSE likewise skips bitcasts/copies. Excluded here so CSE targets real
    // redundant COMPUTATION (CVTSI2SD of the IV, ALU) only.
    if (instr.op == Op::MOV_RR || instr.op == Op::MOV_RI || instr.op == Op::COPY)
        return false;
    // Same rationale for the SSE/AVX register-to-register FP copies
    // (movss/movsd/movaps/movapd + VEX forms): they are copies, not
    // computation. Value-numbering them lets the colourer coalesce two distinct
    // FP values onto one register, miscompiling FP polynomials (e.g. an
    // `addss xmm0, xmm0` that doubles `poly` instead of adding the next Horner
    // constant).
    if (isFpRegMove(instr.op)) return false;
    VRegList uses;
    InstrAccess::getUses(instr, uses);
    if (uses.size() > 2) return false;
    for (VReg u : uses) if (u == NO_REG) return false;   // partial operand -> skip
    op    = instr.op;
    left  = uses.size() >= 1 ? uses[0] : NO_REG;
    right = uses.size() >= 2 ? uses[1] : NO_REG;
    imm   = instr.imm;
    // A slot LEA is keyed by its slot: the same slot is the same address.
    disp  = frameSlotLea ? static_cast<int32_t>(slot->slot.raw) : addr->disp;
    scale = frameSlotLea ? 0 : addr->scale;
    size  = instr.size;
    flags = static_cast<uint32_t>(instr.flags);
    return true;
}

void AvailableExprsAnalysis::collectExpressions(CFG& cfg) {
    allExprs_.clear();
    exprToId_.clear();
    callKilled_.clear();
    isCallKilled_.clear();

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        size_t instrIdx = 0;
        for (const Instruction& instr : block->irBlock->instructions) {
            Op op; VReg left, right; int64_t imm, disp; int8_t scale; uint8_t size; uint32_t flags;
            if (exprKey(instr, *fn_, op, left, right, imm, disp, scale, size, flags)) {
                Expression expr{
                    allExprs_.size(),
                    op, left, right, imm, disp, scale, size, flags,
                    block.get(),
                    instrIdx,
                    InstrAccess::getDef(instr)
                };
                auto it = exprToId_.find(expr);
                if (it == exprToId_.end()) {
                    const bool frameSlotLea =
                        instr.op == Op::LEA_R && std::get_if<OpndSlot>(&instr.operand) != nullptr;
                    static const bool cheapEnds = kCseCheapEndsAtCall.asBool();
                    const bool callEnds =
                        frameSlotLea || (cheapEnds && right == NO_REG && isCheapAsAMove(instr));
                    if (callEnds) callKilled_.push_back(static_cast<uint32_t>(allExprs_.size()));
                    isCallKilled_.push_back(callEnds);
                    exprToId_[expr] = allExprs_.size();
                    allExprs_.push_back(expr);
                }
            }
            ++instrIdx;
        }
    }
}

// An ASM_BLOCK writes a SET of physical registers -- its out() operands plus its clobber() list --
// and `getDef` can name only one register, so the def-based rule below is structurally unable to
// see any of them. Every expression whose operand is one of those physregs must die at the block.
//
// Without this, `#asm out(dl, r)` followed by `MOVX rd, dl` reads as a pure expression over DL, and
// two successive calls to the same one-statement wrapper around the block CSE to ONE marshal: the
// second call reuses the first call's result. The same hole applies to any ALU expression over a
// physreg near an #asm block, which is why this belongs in the kill rule and not at one site.
//
// asmWrittenRegs is the shared answer to "what does this block write" (pipeline, loop_unroll,
// peephole and reg_alloc all ask it); a second local copy of that question would drift apart.
// A register's number names its file, so an operand is killed only by a write of that register.
bool AvailableExprsAnalysis::killsExpr(const Instruction& instr, size_t exprId) const {
    if (exprId >= allExprs_.size()) return true;   // unknown expression: assume the worst
    const Expression& e = allExprs_[exprId];
    if (instr.op == Op::ASM_BLOCK && fn_) {
        const PhysRegSet written = InstrAccess::asmWrittenRegs(instr, *fn_);
        if (!written.empty()) {
            auto hit = [&written](VReg v) { return written.holds(v); };
            if (hit(e.leftOperand) || hit(e.rightOperand)) return true;
        }
    }
    if (isCallOp(instr.op) && isCallKilled_[exprId]) return true;   // see exprsKilledByCall
    const VReg def = InstrAccess::getDef(instr);
    if (def == NO_REG) return false;
    return e.leftOperand == def || e.rightOperand == def;
}

// One pass over the expression table so a def can be answered from the vregs it
// actually names, instead of by interrogating every expression (see the member's
// comment).
void AvailableExprsAnalysis::buildOperandIndex() {
    exprsByOperand_.clear();
    for (size_t i = 0; i < allExprs_.size(); ++i) {
        const Expression& e = allExprs_[i];
        const uint32_t id = static_cast<uint32_t>(i);
        if (e.leftOperand != NO_REG) exprsByOperand_[e.leftOperand].push_back(id);
        // Skip a right slot equal to the left one: listing the expression twice is
        // harmless (kill.set is idempotent) but doubles the candidate work on every
        // op that repeats an operand.
        if (e.rightOperand != NO_REG && e.rightOperand != e.leftOperand)
            exprsByOperand_[e.rightOperand].push_back(id);
    }
}

void AvailableExprsAnalysis::computeGenKill(CFGBlock& block, BitVector& gen, BitVector& kill, size_t numExprs) {
    gen.clearAll();
    kill.clearAll();
    (void)numExprs;   // the operand index bounds the kill scan, not the table size

    // ONE WALK OF EACH DEFINED REGISTER'S EXPRESSIONS PER BLOCK, not one per def. Before
    // SSA a variable has a def per assignment and the expressions naming it grow with the
    // block too, so walking its list at every def is quadratic in a long block (CSE::Avail
    // x5.5 for x4 the statements). An expression is killed if any def in the
    // block kills it, and generated if its LAST computation is no earlier than the last def
    // of either operand: a def and a computation in one instruction leave it generated, the
    // kill being applied before the gen there.
    //
    // `killsExpr` is STILL the verdict -- so CSE's occurrence-level question and these
    // block sets can never answer it differently -- asked of each register's last def about
    // the expressions that NAME it, the only case in which it can answer yes. An ASM_BLOCK
    // has no single def and writes a set of physregs instead, so each one it writes counts
    // as a def of that register (see killsExpr).
    const auto& instrs = block.irBlock->instructions;
    std::unordered_map<VReg, int> lastDef;          // register -> last index writing it
    std::unordered_map<uint32_t, int> lastGen;      // expression -> last index computing it
    int lastCall = -1;                              // the last call, which kills exprsKilledByCall
    for (int k = 0; k < static_cast<int>(instrs.size()); ++k) {
        const Instruction& instr = instrs[static_cast<size_t>(k)];
        if (isCallOp(instr.op)) lastCall = k;
        const VReg def = InstrAccess::getDef(instr);
        if (def != NO_REG) lastDef[def] = k;
        if (instr.op == Op::ASM_BLOCK && fn_) {
            InstrAccess::asmWrittenRegs(instr, *fn_).forEach([&](VReg r) { lastDef[r] = k; });
        }
        // Check if this instruction generates an expression (any arity 0/1/2).
        Op op; VReg left, right; int64_t imm, disp; int8_t scale; uint8_t size; uint32_t flags;
        if (exprKey(instr, *fn_, op, left, right, imm, disp, scale, size, flags)) {
            Expression key{0, op, left, right, imm, disp, scale, size, flags, nullptr, 0, NO_REG};
            auto it = exprToId_.find(key);
            if (it != exprToId_.end()) lastGen[static_cast<uint32_t>(it->second)] = k;
        }
    }
    // The last index killing each expression the block kills.
    std::unordered_map<uint32_t, int> lastKill;
    for (const auto& [reg, k] : lastDef) {
        auto it = exprsByOperand_.find(reg);
        if (it == exprsByOperand_.end()) continue;
        const Instruction& writer = instrs[static_cast<size_t>(k)];
        for (uint32_t i : it->second) {
            // Asking only the LAST writer is exact while every writer of a register kills
            // every expression naming it, which is what killsExpr says. A rule that
            // could spare one would leave an earlier def's kill unrecorded here.
            if (!killsExpr(writer, i))
                throw std::logic_error("AvailableExprs: killsExpr spares expression " +
                                       std::to_string(i) + " at a write of v" +
                                       std::to_string(static_cast<int>(reg.num())) +
                                       ": the per-register kill walk assumes it never does");
            kill.set(i);
            auto [at, fresh] = lastKill.try_emplace(i, k);
            if (!fresh && k > at->second) at->second = k;
        }
    }
    if (lastCall >= 0) {
        const Instruction& call = instrs[static_cast<size_t>(lastCall)];
        for (uint32_t i : callKilled_) {
            if (!killsExpr(call, i))
                throw std::logic_error("AvailableExprs: killsExpr spares call-killed expression " +
                                       std::to_string(i));
            kill.set(i);
            auto [at, fresh] = lastKill.try_emplace(i, lastCall);
            if (!fresh && lastCall > at->second) at->second = lastCall;
        }
    }
    for (const auto& [i, k] : lastGen) {
        auto killedAt = lastKill.find(i);
        if (killedAt == lastKill.end() || killedAt->second <= k) gen.set(i);
    }
}

