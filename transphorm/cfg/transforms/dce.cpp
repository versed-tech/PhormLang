#include <transphorm/cfg/transforms/dce.h>

#include <inphorm/instr_table.h>   // rflag
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_lists.h>
#include <inphorm/x64_regs.h>

#include <transphorm/callable_registry.h>   // CallableInfo::purity / alwaysTerminates
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>             // AsmBlockPayload
#include <transphorm/ir_instruction.h>      // eraseMarked
#include <transphorm/op_registry.h>         // OpRegistry::CALL, isBranchCompare
#include <transphorm/phorm_flags.h>               // kDcePureCalls, kDceDeadPhiWebs

#include <transphorm/cfg/analyses/liveness.h>       // computeLiveOwnDefs
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>

#include <algorithm>
#include <vector>


std::vector<DependencyRunner> DeadCodeElimination::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

bool DceLiveSet::test(VReg v) const {
    return static_cast<size_t>(v.num()) < stamp.size() && stamp[v.num()] == epoch;
}
void DceLiveSet::set(VReg v) {
    if (static_cast<size_t>(v.num()) < stamp.size()) stamp[v.num()] = epoch;
}
void DceLiveSet::clear(VReg v) {
    if (static_cast<size_t>(v.num()) < stamp.size()) stamp[v.num()] = 0;
}

bool DeadCodeElimination::run(CFG& cfg, AnalysisManager& am) {
    bool modified = false;
    static const bool deadPhiWebs = kDceDeadPhiWebs.asBool();
    if (deadPhiWebs && removeDeadWebs(cfg)) {
        modified = true;
        am.invalidate();
    }

    { CFG_PASS_TIME("DCE::Reach"); am.getResult<ReachabilityAnalysis>(cfg); }
    // Only the defs' liveness: canEliminate tests a def, and the walk's starting set
    // matters for nothing else.
    const LiveOwnDefs liveOut = computeLiveOwnDefs(cfg, am);
    static const bool verify = kVerify.asBool();
    if (verify) { CFG_PASS_TIME("Verify::DceLiveOwnDefs"); checkLiveOwnDefs(cfg, am, liveOut); }

    size_t numVars = cfg.numVars();
    size_t eliminated = 0;

    CFG_DEBUG_PRINT("DCE", "%s: numVars=%zu\n", cfg.function->name.c_str(), numVars);

    DceLiveSet live(liveOut.numVars);
    CFG_PASS_TIME("DCE::Walk");
    // Process each reachable block
    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;

        // Start from liveOut and work backwards
        live.startBlock();
        for (VReg v : liveOut.byBlock[block->id]) live.set(v);

        // Collect indices of instructions to remove
        std::vector<size_t> toRemove;
        // Indexed membership of the same set, for the forward scans the asm rule makes.
        std::vector<char> removed(block->irBlock->instructions.size(), 0);
        // Input GPRs of a dead `#asm` block found below, whose marshal-in COPY (walking
        // back) is dead with it: the physreg's only reader is gone, and the rule below
        // never retires a physreg def because liveness does not track physregs.
        static const bool deadAsmInputs = kDceDeadAsmInputs.asBool();
        uint32_t deadAsmIn = 0;

        // Walk instructions in reverse order
        auto& instructions = block->irBlock->instructions;
        for (size_t i = instructions.size(); i > 0; --i) {
            size_t idx = i - 1;
            const Instruction& instr = instructions[idx];

            if (deadAsmIn != 0) {
                const VReg d = InstrAccess::getDef(instr);
                const bool marshal = (instr.op == Op::COPY || instr.op == Op::MOV_RR) &&
                    x64::isPhysicalIndex(d) &&
                    (deadAsmIn & (1u << hwIndex(d)));
                if (marshal) {
                    deadAsmIn &= ~(1u << hwIndex(d));
                    toRemove.push_back(idx);
                    removed[idx] = 1;
                    modified = true;
                    CFG_DEBUG_PRINT("DCE", "  eliminating [%zu] marshal-in of dead asm (phys%u) in %s: %s\n",
                        idx, d.num(), blockId(block.get()).c_str(), renderInstr(instr).c_str());
                    continue;
                }
                // Anything else that reads or writes a pending input register between its
                // marshal and the dead block ends the claim on it.
                VRegList u;
                InstrAccess::getUses(instr, u);
                for (VReg r : u)
                    if (x64::isPhysicalIndex(r)) deadAsmIn &= ~(1u << hwIndex(r));
                if (cfg.function)
                    deadAsmIn &= ~InstrAccess::writtenPhysRegs(instr, *cfg.function).fileMask(RegCls::Gpr);
            }

            // A COMPARE WHOSE FLAGS NOTHING READS. It defines no register, so the
            // liveness rule below can never retire it -- and a branch folded to a
            // constant direction leaves exactly that behind: deque's
            // `_deque_block_cap<T>()` tests `sizeof<T>() >= 256` and `per < 16`, both
            // decided at compile time, and every unrolled copy of the checked walk keeps
            // `cmp rdi, 256 ; cmp rsi, 16` plus the constants feeding them. A memory
            // form only reads, and a dead load is removable, so it goes too. Flags
            // reaching the block's end are dead when every successor overwrites them
            // before reading: a branch folded to its common destination leaves its
            // compare above a `jmp` to a block that recompares first. An FP compare too:
            // if-converting a branch on `ucomisd ; setcc` leaves the UCOMISD unread.
            static const bool deadCompares = kDceDeadCompares.asBool();
            const bool deadCompare = deadCompares && isBranchCompare(instr.op) &&
                InstrAccess::getDef(instr) == NO_REG &&
                flagsDeadAfter(*block, idx, *cfg.function);

            // AN `#asm` BLOCK OF PURE REGISTER ARITHMETIC WHOSE OUTPUTS ARE ALL DEAD.
            // The opcode is side-effecting so DCE never takes an asm block wholesale;
            // one that touches no memory and runs only pure instructions has no effect
            // but its outputs, so with those dead it is dead -- the rule GCC applies to
            // a non-volatile asm. `bits.ilog2` of a constant is the case: the fold
            // turns its RESULT into a constant downstream and leaves the block itself
            // (`lzcnt ; xor`) computing it again every iteration of stable_array's walk.
            static const bool deadPureAsm = kDceDeadPureAsm.asBool();
            bool deadAsm = false;
            const AsmBlockPayload* asmPl =
                cfg.function ? cfg.function->asmPayloadOf(instr) : nullptr;
            if (deadPureAsm && asmPl) {
                const AsmBlockPayload& pl = *asmPl;
                // The result leaves through the output PHYSREGS, read by the marshal-out
                // copies after the block -- the output VREG is defined by that copy, so
                // its liveness here says nothing. Dead means no surviving instruction
                // after the block reads an output physreg before it is redefined; one
                // still unread at the block's end counts as live. GPR outputs only.
                const char* impure = nullptr;
                const bool pure = InstrAccess::asmBlockIsPure(pl, &impure);
                const bool xmmOut = pl.outputs.fileMask(RegCls::Vec) != 0 || !pl.outputVregsXMM.empty();
                if (!pure || xmmOut)
                    CFG_DEBUG_PRINT("DCE", "  keep asm [%zu] in %s: %s\n", idx,
                                    blockId(block.get()).c_str(),
                                    !pure ? impure : "XMM output");
                if (pure && !xmmOut) {
                    deadAsm = true;
                    // 1 read, 0 redefined first, -1 ran off the end. `skip` marks
                    // instructions already found dead in THIS block.
                    // Redefinition is `writtenPhysRegs`, not `getDef`: a second asm block
                    // writes its outputs through the payload, which `getDef` never shows.
                    const Function& fn = *cfg.function;
                    auto scan = [&fn](const InstrVec& ins, size_t from, VReg phys,
                                      const std::vector<char>* skip) -> int {
                        for (size_t j = from; j < ins.size(); ++j) {
                            if (skip && (*skip)[j]) continue;
                            VRegList u;
                            InstrAccess::getUses(ins[j], u);
                            if (std::find(u.begin(), u.end(), phys) != u.end()) return 1;
                            if (InstrAccess::writtenPhysRegs(ins[j], fn).contains(phys)) return 0;
                        }
                        return -1;
                    };
                    for (uint8_t p : pl.outputPhysGPR) {
                        const VReg phys = physGpr(p);
                        int r = scan(instructions, idx + 1, phys, &removed);
                        // Off the block's end: each successor's own start decides, and
                        // one that also runs off its end keeps the block.
                        if (r < 0) {
                            r = 0;
                            for (CFGBlock* s : block->successors) {
                                const int rs = (s && s->irBlock)
                                    ? scan(s->irBlock->instructions, 0, phys, nullptr) : -1;
                                if (rs != 0) { r = 1; break; }
                            }
                            if (block->successors.empty()) r = 1;
                        }
                        if (r != 0) {
                            CFG_DEBUG_PRINT("DCE", "  keep asm [%zu] in %s: output phys%u %s\n",
                                            idx, blockId(block.get()).c_str(), (unsigned)p,
                                            scan(instructions, idx + 1, phys, &removed) > 0
                                                ? "read later in the block"
                                                : "live past the block's end");
                            deadAsm = false;
                            break;
                        }
                    }
                }
            }

            if (deadAsm && deadAsmInputs)
                for (uint8_t p : asmPl->inputPhysGPR) deadAsmIn |= 1u << p;

            // Check if this instruction can be eliminated
            if (deadCompare || deadAsm || canEliminate(instr, live, numVars)) {
                toRemove.push_back(idx);
                removed[idx] = 1;
                modified = true;
                CFG_DEBUG_PRINT("DCE", "  eliminating [%zu] %s rd=%u in block %s\n",
                    idx, opToString(instr.op), instr.rd.num(),
                    blockId(block.get()).c_str());
            } else {
                // Update liveness: remove def, add uses
                updateLiveness(instr, live, numVars);
            }
        }

        if (!toRemove.empty()) eraseMarked(instructions, removed);
        eliminated += toRemove.size();
    }

    CFG_DEBUG_PRINT("DCE", "  %zu dead instructions eliminated\n", eliminated);
    return modified;
}

// A DEAD WEB. Liveness carries a loop phi's value around its own back edge, so values
// that feed only each other keep one another live and the rule in `run` never retires
// them. Mark-sweep instead (gcc's and LLVM's aggressive DCE): a value is live when an
// instruction `run` keeps however dead its def -- a store, a branch, a call -- reads
// it, or a live value's definition does. Two shapes reach it: pre-SSA LICM's slot
// promotion once the slot's stores are gone, whose preload and per-exit values stay
// threaded through every loop header and merge (phis alone); and a pointer whose loads
// all died, whose induction cycle -- the phi and the `add` stepping it -- survives and
// may even be split into partial sums by ParallelAcc (blas's `reduce` over a one-operand
// term walks its second pointer for nothing).
// By vreg, not by def: before SSA a vreg may have several defs, and one live use keeps
// them all.
bool DeadCodeElimination::removeDeadWebs(CFG& cfg) const {
    // Removable once its value is dead -- and only when no branch reads the FLAGS it writes:
    // a counter lowered to `sub v, 1 ; jne` is read by nothing but its own next iteration,
    // so it is a dead cycle by value, and deleting it left the `jne` on stale flags forever.
    std::vector<char> candidates;   // per instruction, in the order of the walk below
    VRegLists<const Instruction*> defsOf;
    std::vector<char> live;         // by register number
    std::vector<VReg> work;
    auto markUses = [&](const Instruction& in) {
        VRegList uses;
        InstrAccess::getUses(in, uses);
        for (VReg u : uses) {
            if (!x64::isVirtualReg(u)) continue;
            if (u.num() >= live.size()) live.resize(static_cast<size_t>(u.num()) + 1, 0);
            if (live[u.num()]) continue;
            live[u.num()] = 1;
            work.push_back(u);
        }
    };
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        const InstrVec& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const Instruction& in = ins[i];
            const bool removable = in.op == OpRegistry::PHI
                ? x64::isVirtualReg(in.rd)
                : removableWhenDead(in) &&
                      (!InstrAccess::writesFlag(in, *cfg.function, rflag::ALL) ||
                       flagsDeadAfter(*bp, i, *cfg.function));
            candidates.push_back(removable ? 1 : 0);
            if (removable)
                defsOf.push(InstrAccess::getDef(in), &in);
            else
                markUses(in);
        }
    }
    while (!work.empty()) {
        const VReg v = work.back();
        work.pop_back();
        for (const Instruction* d : defsOf.of(v)) markUses(*d);
    }

    size_t removed = 0, at = 0;
    std::vector<char> dead;   // the block's marks
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        auto& ins = bp->irBlock->instructions;
        const size_t before = removed;
        dead.assign(ins.size(), 0);
        for (size_t i = 0; i < ins.size(); ++i) {
            if (!candidates[at++]) continue;
            const uint32_t def = InstrAccess::getDef(ins[i]).num();
            if (def < live.size() && live[def]) continue;
            dead[i] = 1;
            ++removed;
        }
        if (removed != before) eraseMarked(ins, dead);
    }
    CFG_DEBUG_PRINT("DCE", "%s: %zu instruction(s) in dead webs removed\n", cfg.function->name.c_str(),
                    removed);
    return removed != 0;
}

bool DeadCodeElimination::canEliminate(const Instruction& instr, const DceLiveSet& live, size_t numVars) const {
    const VReg def = InstrAccess::getDef(instr);
    // Check if the defined register is live
    if (def != NO_REG && static_cast<size_t>(def.num()) < numVars && live.test(def)) {
        return false;  // Result is used, cannot eliminate
    }
    if (!removableWhenDead(instr)) return false;
    if (instr.op == OpRegistry::CALL && cfgDebugActive())
        CFG_DEBUG_PRINT("DCE", "  drop unused %s call '%s'\n",
                        instr.callTarget()->purity == CallableInfo::Purity::CONSTANT
                            ? "CONST" : "PURE",
                        instr.callTarget()->mangledName.c_str());
    return true;
}

bool DeadCodeElimination::removableWhenDead(const Instruction& instr) const {
    // Instructions without a def cannot be eliminated based on liveness
    VReg def = InstrAccess::getDef(instr);
    if (def == NO_REG) {
        return false;
    }

    // Never eliminate instructions that define physical registers (0-15).
    // IRGen emits prologue/epilogue with physical registers (RBP, RSP, RAX)
    // before CC Lowering. Liveness analysis only tracks virtual registers,
    // so it incorrectly marks physical reg defs as dead.
    if (x64::isPhysicalIndex(def)) {
        return false;
    }

    // A CALL whose result is unused, to a callee that neither writes memory nor
    // can fail to return, is removable. The opcode table has to call every CALL
    // side-effecting because an opcode cannot see WHO is being called; the
    // per-callee fact is what lifts that.
    //
    // BOTH CONDITIONS, and termination is the one that looks droppable and is
    // not. For a pure TERMINATING callee with an unused result gcc and clang
    // both delete the call outright, while for a pure callee that might loop
    // forever both delete the dead arithmetic and KEEP THE LOOP --
    // non-termination is observable. Reusing such a call's RESULT stays legal, which is why the
    // lattice carries the two facts separately instead of one removable bit.
    static const bool dcePureCalls = kDcePureCalls.asBool();
    if (dcePureCalls && instr.op == OpRegistry::CALL && instr.callTarget() &&
        instr.callTarget()->purity != CallableInfo::Purity::NEITHER &&
        instr.callTarget()->alwaysTerminates) {
        return true;
    }

    // Check if instruction has side effects
    if (InstrAccess::hasSideEffects(instr.op)) {
        return false;
    }

    return true;  // Dead and no side effects — can eliminate
}

void DeadCodeElimination::updateLiveness(const Instruction& instr, DceLiveSet& live, size_t numVars) const {
    // Remove definition from live set
    VReg def = InstrAccess::getDef(instr);
    if (def != NO_REG && static_cast<size_t>(def.num()) < numVars) {
        live.clear(def);
    }

    // Add uses to live set
    VRegList uses;
    InstrAccess::getUses(instr, uses);
    for (VReg use : uses) {
        if (use != NO_REG && static_cast<size_t>(use.num()) < numVars) {
            live.set(use);
        }
    }
}

