#include <transphorm/cfg/transforms/copy_elim_ssa.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/transforms/remat.h>   // isRematRootInstr: a cycle broken by a constant
#include <transphorm/cfg/verify.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ===========================================================================
// Parallel moves.
//
// A run of COPYs that read the values from before any of them executes (a call's
// argument marshal, a parameter-home shuffle, SSA destruction's edge copies) is a
// parallel move, and emitting it in sequence needs ordering and, for a cycle, a
// scratch.
//
// A REGISTER IS (INDEX, CLASS). After the vreg -> physreg rewrite GPRs and XMMs
// share the index space 0..15 (RAX and xmm0 are both 0), so every comparison
// takes the class too. Without it a GPR move and an XMM move read as one
// register: a false conflict, and a cycle break that redirects the XMM reader to
// the GPR scratch's index (a lost copy).
// ===========================================================================

// A constant the group overwrites, defined in the block by an instruction reading no
// register and read by nothing since, is re-defined into each move's destination
// (pmRematSource) before the group is ordered, not only when it is chosen to break a
// cycle: `broadcast r ; mov d, r` becomes `broadcast d`, and a cycle whose members are
// such constants shrinks to the moves of the values that are not.
Flag kPmRematConstants{"pm-remat-constants", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "a parallel move re-defines every constant it overwrites at its readers, not only one per cycle break"};

struct ParallelMove {
    VReg src;
    VReg dst;
    bool isXmm;
    bool emitted = false;
    // >= 0 once a memory cycle break redirected this move to read the saved value
    // from a spill slot; it then reads no register (`src` is NO_REG).
    int32_t reloadSlot = -1;
    // Set once a cycle break found `src` holding a constant its block defined before the group
    // (pmRematSource): the move re-emits that definition into `dst` and reads no register.
    // `rematOf` is the register it stands for, which the transfer check reads it as.
    bool remat = false;
    Instruction rematDef{};
    VReg rematOf = NO_REG;
};

// Whether `m`, not yet emitted, still reads register (`reg`, `isXmm`).
bool pmReads(const ParallelMove& m, VReg reg, bool isXmm) {
    return !m.emitted && m.reloadSlot < 0 && !m.remat && m.src == reg && m.isXmm == isXmm;
}

// Whether emitting the moves IN ORDER would overwrite a register a later move
// reads -- the test for "this group needs resolving at all".
bool pmNeedsOrdering(const std::vector<ParallelMove>& moves) {
    for (size_t i = 0; i < moves.size(); ++i)
        for (size_t j = i + 1; j < moves.size(); ++j)
            if (pmReads(moves[j], moves[i].dst, moves[i].isXmm)) return true;
    return false;
}

// The first unemitted move whose destination no other unemitted move reads, or
// -1 when every remaining move is on a cycle.
int pmNextSafe(const std::vector<ParallelMove>& moves) {
    for (size_t i = 0; i < moves.size(); ++i) {
        const ParallelMove& m = moves[i];
        if (m.emitted) continue;
        bool dstIsRead = false;
        for (size_t j = 0; j < moves.size() && !dstIsRead; ++j)
            if (j != i && pmReads(moves[j], m.dst, m.isXmm)) dstIsRead = true;
        if (!dstIsRead) return static_cast<int>(i);
    }
    return -1;
}

// After `m` is emitted with its old destination saved in `scratch`: every
// unemitted reader of that destination reads `scratch` instead.
void pmRedirectReaders(std::vector<ParallelMove>& moves, const ParallelMove& m, VReg scratch) {
    for (auto& other : moves)
        if (pmReads(other, m.dst, m.isXmm)) other.src = scratch;
}

// After `m` is emitted as `xchg m.dst, m.src`: the two registers traded
// contents, so every unemitted reader of one reads the other. A move this
// turns into a self-move has nothing left to do; it is retired here and
// counted in `emittedCount`.
void pmSwapReaders(std::vector<ParallelMove>& moves, const ParallelMove& m, size_t& emittedCount) {
    for (auto& other : moves) {
        if (pmReads(other, m.dst, m.isXmm)) other.src = m.src;
        else if (pmReads(other, m.src, m.isXmm)) other.src = m.dst;
        else continue;
        if (other.src == other.dst) {
            other.emitted = true;
            emittedCount++;
        }
    }
}

// The same after a save to spill `slot`: every unemitted reader of `m`'s
// destination reloads it.
void pmRedirectReadersToSlot(std::vector<ParallelMove>& moves, const ParallelMove& m,
                             int32_t slot) {
    for (auto& other : moves) {
        if (pmReads(other, m.dst, m.isXmm)) {
            other.reloadSlot = slot;
            other.src = NO_REG;
        }
    }
}

// Defined beside breakMoveCycle, its first user.
bool pmRematSource(std::vector<ParallelMove>& moves, const InstrVec& output, size_t runStart, bool needDead,
                   size_t& deadDef);

// ===========================================================================
// Copy-group transfer verification (PHORM_VERIFY).
//
// This pass REORDERS copies, so no verifier downstream of it can tell what it
// was supposed to produce: recon_equiv and RegisterValueFlow both need the
// vreg-level, pre-RegRewrite IR, and by here every operand is a physical
// register. The check therefore has to live at the rewrite itself.
//
// It works by simulating the group twice over abstract values and comparing:
//
//   intended -- the input group under its members' PROVENANCE. A member
//               carrying FLAG_PARALLEL_COPY reads the state at the START of its
//               set, because a parallel copy's sources are all pre-copy values;
//               a set ends at its FLAG_PM_LAST terminator or at a repeated
//               destination. Every other COPY is an ordinary instruction and
//               reads the state at its own position.
//   actual   -- the emitted sequence, simulated straightforwardly in order.
//
// Deriving `intended` from provenance rather than from the pass's own
// classification makes the check independent of the code it is checking. A pass
// that decides some copy is parallel when its flags say otherwise diverges here
// -- e.g. two ordinary chained copies coloured into parameter registers and
// resolved with read-the-old-value semantics, which inverts the chain.
//
// Abstract values: each (class, register) starts holding a unique symbol for
// its own initial contents, and each spill slot likewise, so "did this register
// end up with the right value" is symbol equality and needs no real dataflow.
// ===========================================================================

// A register or slot's abstract contents. Distinct initial symbols per class,
// register and slot; nothing else ever manufactures a value, so any divergence
// is a real difference in what the group delivers.
using CopySym = int;

// Registers are keyed by NUMBER: each file has its own numbers, so
// the number alone names a GPR, a vector register or a mask register.
CopySym initialRegSym(int regNum) { return regNum; }
CopySym initialSlotSym(int32_t slot) { return 1024 + slot; }

struct CopySimState {
    std::map<int, CopySym> reg;
    std::map<int32_t, CopySym> slot;

    CopySym regVal(VReg r) { return regValNum(static_cast<int>(r.num())); }
    CopySym regValNum(int n) {
        auto it = reg.find(n);
        if (it != reg.end()) return it->second;
        return reg[n] = initialRegSym(n);
    }
    CopySym slotVal(int32_t s) {
        auto it = slot.find(s);
        if (it != slot.end()) return it->second;
        return slot[s] = initialSlotSym(s);
    }
};

// Apply one emitted instruction to `st`. Reads are taken from `src` so a
// parallel run can read a frozen pre-run state while writing into `st`.
// Anything that is not a move/spill/reload writes no register here (a marshal
// home store touches memory only), so it is recorded as a READ for comparison
// and otherwise ignored.
void copySimApply(const Instruction& in, CopySimState& st, CopySimState& src,
                  std::vector<std::pair<const Instruction*, CopySym>>* readsOut) {
    auto key = [](VReg r) { return static_cast<int>(r.num()); };
    if (isRegToRegMove(in.op) || in.op == Op::KMOVQ_KK) {
        st.reg[key(in.rd)] = src.regVal(in.rs1);
        return;
    }
    if (in.op == Op::XCHG_RR) {
        const CopySym a = src.regVal(in.rd);
        const CopySym b = src.regVal(in.rs1);
        st.reg[key(in.rd)] = b;
        st.reg[key(in.rs1)] = a;
        return;
    }
    if (in.op == OpRegistry::SPILL) {
        st.slot[in.spillSlot()] = src.regVal(in.rs1);
        return;
    }
    if (in.op == OpRegistry::RELOAD) {
        st.reg[key(in.rd)] = src.slotVal(in.spillSlot());
        return;
    }
    // A store (the param-marshal home store) delivers a register to memory.
    // Its VALUE matters even though no register changes, so record what it read.
    if (readsOut && in.rs1 != NO_REG)
        readsOut->push_back({&in, src.regVal(in.rs1)});
}

// True for members whose sources are pre-set values. Every producer marks
// each MEMBER: SSA destruction and CSSA isolation with FLAG_PARALLEL_COPY, CC
// lowering and the #asm marshal with FLAG_PM_MEMBER (which carries no
// interference meaning). So this is a lookup, not a guess. FLAG_PM_LAST is read
// separately, as the set's terminator.
//
// FLAG_PM_STORE counts too: CC lowering stamps it on a spilled parameter's home
// store to route that store into the entry marshal's parallel group -- it is a
// SINK member, reading its parameter's arrival register as a pre-set value.
// Modelled sequentially, the store would read its arrival register AFTER an
// in-group copy recoloured it, a false violation whenever a later parameter's
// home register is an earlier one's destination (on SysV, the ordinary
// four-argument shape: parameter 3 arrives in RCX, which the colourer is free
// to hand to parameter 2's value).
std::vector<bool> classifyByProvenance(const InstrVec& group) {
    std::vector<bool> parallel(group.size(), false);
    for (size_t i = 0; i < group.size(); ++i)
        parallel[i] = group[i].hasFlag(FLAG_PARALLEL_COPY) ||
                      group[i].hasFlag(FLAG_PM_MEMBER) ||
                      group[i].hasFlag(FLAG_PM_STORE);
    return parallel;
}

void physLiveOutSets(const CFG& cfg, std::vector<PhysRegFlags>& gpr,
                     std::vector<PhysRegFlags>& xmm, bool killAtCalls);

// Each physreg whose value at instruction `from` of `block` (its size: the block's end) is read
// before being redefined, in the rest of the block or -- not redefined there -- through the block's
// live-out sets: what a scratch written just before `from` must not hold. The live-across-call scan
// and the scratch-clobber check share it; `killAtCalls` as physLiveOutSets'. Defined after
// physAccessOf.
struct PhysReads {
    PhysRegFlags gpr{}, xmm{};
};
PhysReads physReadsFrom(const CFGBlock* block, size_t from, const PhysRegFlags* liveOutGpr,
                        const PhysRegFlags* liveOutXmm, bool killAtCalls);
// `in`'s index among `block`'s instructions, SIZE_MAX when it is not one of them.
size_t instrIndexIn(const CFGBlock* block, const Instruction* in);
// Where register r's value at instruction `from` of `block` is first read before a redefinition,
// following successors breadth first: "<block>[<index>] <instruction>", or "" when no path reads
// it. Names a scratch-clobber finding's read. Defined after physAccessOf.
std::string firstPhysRead(const CFGBlock* block, size_t from, bool isXmm, int r);

bool CopyEliminationSsa::run(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_FUNC("CopyElimSsa", cfg.function->name.c_str());

    // Stash the function for pickScratch's gprCsr query. The borrow
    // set (`frameBuilder.gprCsrBorrowedByCopyElim`) lives on the function ;
    // ssa_pipeline clears it once per function before the inner copy_elim
    // run so previous-function state can't leak.
    fn_ = cfg.function;
    // Without the pipeline's live-out sets, compute them from the physical IR for the
    // live-across-call scan (a successor's read); see physLiveOutSets.
    postLiveOutGpr_.clear();
    postLiveOutXmm_.clear();
    if (!liveOutGpr_) {
        CFG_PASS_TIME("CopyElimSsa::PhysLiveOut");
        physLiveOutSets(cfg, postLiveOutGpr_, postLiveOutXmm_, /*killAtCalls=*/false);
    }
    verifyLiveOutGpr_.clear();
    verifyLiveOutXmm_.clear();
    if (phorm_verify::enabled()) {
        CFG_PASS_TIME("Verify::CopyScratchLiveOut");
        physLiveOutSets(cfg, verifyLiveOutGpr_, verifyLiveOutXmm_, /*killAtCalls=*/true);
    }

    bool modified = false;
    size_t eliminated = 0;

    // Seed the cycle-break spill-slot id beyond every slot the spiller
    // already allocated, so a memory cycle-break (high-pressure back-edge,
    // no free register) gets a fresh, non-overlapping slot. We run BEFORE
    // SpillLower (see ssa_pipeline), so these SPILL/RELOAD are still
    // abstract slot ids here — colorSpillSlots overlays them and SpillLower
    // lowers them into the frame uniformly with every other spill.
    {
        int32_t maxSlot = -1;
        for (auto& block : cfg.blocks) {
            if (!block->reachable) continue;
            for (auto& in : block->irBlock->instructions) {
                if ((in.op == OpRegistry::SPILL || in.op == OpRegistry::RELOAD) &&
                    in.spillSlot() > maxSlot)
                    maxSlot = in.spillSlot();
            }
        }
        nextSpillSlot_ = maxSlot + 1;
    }

    for (auto& block : cfg.blocks) {
        if (!block->reachable) continue;
        traceBlock_ = block.get();   // tracing only; see the member's note

        auto& instrs = block->irBlock->instructions;
        // Only a copy not yet placed opens a group; a block without one stays as it is.
        if (std::none_of(instrs.begin(), instrs.end(), [](const Instruction& in) {
                return in.op == Op::COPY && !in.hasFlag(FLAG_PM_DONE);
            }))
            continue;
        // The instructions move out of `instrs` as they are passed: resolveAndEmit reads the
        // block only from the group's successor on.
        InstrVec newInstrs;
        newInstrs.reserve(instrs.size());

        // Collect consecutive COPY groups for parallel move resolution
        InstrVec copyGroup;

        for (size_t i = 0; i < instrs.size(); ++i) {
            auto& instr = instrs[i];

            if (instr.op == Op::COPY) {
                // A copy an earlier run already placed in its final
                // sequential position (FLAG_PM_DONE) must NOT be re-collected
                // into a fresh parallel group — flush any pending group and
                // emit it as-is. (Its XMM-param-reg dest would otherwise be
                // mistaken for a CC arg-marshal and re-broken.)
                if (instr.hasFlag(FLAG_PM_DONE)) {
                    if (!copyGroup.empty()) {
                        size_t elim = resolveAndEmit(copyGroup, newInstrs, &instr, block.get());
                        eliminated += elim;
                        modified = true;
                        copyGroup.clear();
                    }
                    newInstrs.push_back(std::move(instr));
                    continue;
                }
                copyGroup.push_back(std::move(instr));
                continue;
            }

            // A param-marshal home store (FLAG_PM_STORE) is a SINK member of the
            // entry marshal's parallel copy — it reads an arrival register and
            // writes memory. Keep it IN the group (don't flush) so resolveAndEmit
            // emits it ahead of any in-group COPY that overwrites its arrival
            // register. Only collect it when a
            // group is already open (a marshal store always follows at least the
            // group it belongs to); a stray PM_STORE with no open group is emitted
            // normally.
            if (instr.hasFlag(FLAG_PM_STORE) && !copyGroup.empty()) {
                copyGroup.push_back(std::move(instr));
                continue;
            }

            // Non-COPY instruction: flush any pending copy group. `instr`
            // (the non-COPY that ended the group) is the move group's
            // successor — passed down so the cycle-break scratch picker
            // can avoid e.g. a CALL_INDIRECT target the marshal is feeding.
            if (!copyGroup.empty()) {
                size_t elim = resolveAndEmit(copyGroup, newInstrs, &instr, block.get());
                eliminated += elim;
                if (elim > 0 || copyGroup.size() > 0) modified = true;
                copyGroup.clear();
            }

            newInstrs.push_back(std::move(instr));
        }

        // Flush final group (nothing follows it in the block)
        if (!copyGroup.empty()) {
            size_t elim = resolveAndEmit(copyGroup, newInstrs, nullptr, block.get());
            eliminated += elim;
            if (elim > 0 || copyGroup.size() > 0) modified = true;
            copyGroup.clear();
        }

        instrs = std::move(newInstrs);
    }

    CFG_DEBUG_PRINT("CopyElimSsa", "Eliminated %zu copies\n", eliminated);

    return modified;
}

bool CopyEliminationSsa::isParallelCopy(const Instruction& c) {
    // PROVENANCE, never the destination's colour. Whether a copy belongs to a
    // parallel set is a fact about how it was CREATED: phi destruction and CSSA
    // isolation stamp FLAG_PARALLEL_COPY, CC lowering and the #asm input marshal
    // stamp FLAG_PM_MEMBER. It cannot be recovered from the registers, because
    // the two readings are indistinguishable once coloured.
    // Resolved as a parallel set, `{r8 <- rdx, r9 <- r8}` deliberately gives r9
    // the OLD r8; as a sequential chain, r9 must receive what r8 was just given.
    // So "destination is a parameter register" is no test: an ordinary chain the
    // allocator colours into r8 and r9 would be re-ordered into
    // `mov r9, r8; mov r8, rdx`, and r9 would read r8 before its value arrived.
    return c.hasFlag(FLAG_PARALLEL_COPY) || c.hasFlag(FLAG_PM_MEMBER);
}

size_t CopyEliminationSsa::resolveAndEmit(InstrVec& copies,
                                           InstrVec& output,
                                           const Instruction* nextInstr,
                                           const CFGBlock* block) {
    rematMoves_.clear();
    deadRematDefs_.clear();
    if (!phorm_verify::enabled()) {
        const size_t eliminated = resolveAndEmitImpl(copies, output, nextInstr, block);
        dropDeadRematDefs(output);
        return eliminated;
    }

    // `copies` is consumed by the implementation (swapped, drained), so the
    // group has to be snapshotted before it runs.
    const InstrVec group = copies;
    const size_t outStart = output.size();
    const size_t eliminated = resolveAndEmitImpl(copies, output, nextInstr, block);
    CFG_PASS_TIME("Verify::CopySequenceSim");

    // INTENDED: walk the input under each member's provenance. A maximal run of
    // parallel members reads one frozen state and lands its writes together.
    const std::vector<bool> parallel = classifyByProvenance(group);
    CopySimState intended;
    std::vector<std::pair<const Instruction*, CopySym>> intendedReads;
    for (size_t i = 0; i < group.size();) {
        if (!parallel[i]) {
            copySimApply(group[i], intended, intended, &intendedReads);
            ++i;
            continue;
        }
        // Extend one parallel SET. Adjacent sets must not be merged: a
        // FLAG_PM_LAST member ENDS its set (the next marshal is a separate
        // simultaneous group that observes this one's results), and so does a
        // repeated destination, which is the sequence point the pass itself
        // breaks runs on. Merging them would have the second set reading
        // pre-first-set values -- the entry marshal `{r3<-r1, r7<-r2,LAST}`
        // followed by `{r1<-r3,LAST}` reads r3 AFTER the first set wrote it.
        size_t j = i;
        std::vector<uint32_t> dests;   // register numbers: each file has its own
        while (j < group.size() && parallel[j]) {
            // Only register-writing members take part in the repeated-
            // destination sequence point. A home store writes memory and
            // leaves every register alone (`copySimApply` models it as a pure
            // read), so it can neither collide with another member's
            // destination nor end the set -- and two spilled parameters would
            // otherwise look like a duplicate destination through their shared
            // (register-less) memory base.
            if (isRegToRegMove(group[j].op) || group[j].op == OpRegistry::RELOAD) {
                const uint32_t key = group[j].rd.num();
                bool dup = false;
                for (const auto& d : dests)
                    if (d == key) { dup = true; break; }
                if (dup) break;
                dests.push_back(key);
            }
            const bool endsSet = group[j].hasFlag(FLAG_PM_LAST);
            ++j;
            if (endsSet) {
                // Absorb home stores that trail the terminator. CC lowering
                // parks FLAG_PM_LAST on the last register COPY (it has to --
                // the resolver breaks runs on copies, and a marker on a store
                // is never acted on), so a spilled parameter later in the
                // signature leaves its store past the marker. It is still a
                // SINK member of THIS set, reading its arrival register as a
                // pre-copy value. Starting a new set at it would model that
                // read after an in-group copy recoloured the register, a
                // false violation on the ordinary SysV four-argument entry
                // (parameter 3 arrives in RCX, which the colourer is free to
                // give parameter 2's value).
                while (j < group.size() && parallel[j] &&
                       group[j].hasFlag(FLAG_PM_STORE)) ++j;
                break;
            }
        }
        CopySimState frozen = intended;          // every source is a pre-set value
        for (size_t k = i; k < j; ++k)
            copySimApply(group[k], intended, frozen, &intendedReads);
        i = j;
    }

    // ACTUAL: the emitted sequence means exactly what it says, in order. A constant a cycle
    // break re-emitted (pmRematSource) delivers what its source register held when the group
    // began: the definition it copies was that register's last before the group.
    CopySimState actual;
    std::vector<std::pair<const Instruction*, CopySym>> actualReads;
    for (size_t i = outStart; i < output.size(); ++i) {
        auto re = std::find_if(rematMoves_.begin(), rematMoves_.end(),
                               [&](const std::pair<size_t, VReg>& r) { return r.first == i; });
        if (re != rematMoves_.end()) {
            actual.reg[static_cast<int>(output[i].rd.num())] = initialRegSym(static_cast<int>(re->second.num()));
            continue;
        }
        copySimApply(output[i], actual, actual, &actualReads);
    }

    // Render the group with each member's provenance flags, so a violation says
    // what the classifier was working from rather than only what came out.
    auto renderGroup = [&]() {
        std::ostringstream g;
        for (size_t i = 0; i < group.size(); ++i) {
            const Instruction& c = group[i];
            g << (i ? " | " : "") << "op" << (int)c.op << " "
              << (c.isRdFP() ? "xmm" : "r") << static_cast<int>(hwIndex(c.rd)) << "<-"
              << (c.isRsFP() ? "xmm" : "r") << static_cast<int>(hwIndex(c.rs1));
            if (c.hasFlag(FLAG_PARALLEL_COPY)) g << ",PAR";
            if (c.hasFlag(FLAG_PM_LAST))       g << ",LAST";
            if (c.hasFlag(FLAG_PM_STORE))      g << ",STORE";
            if (c.hasFlag(FLAG_PM_DONE))       g << ",DONE";
            g << (parallel[i] ? " [parallel]" : " [seq]");
        }
        return g.str();
    };
    auto report = [&](const std::string& detail) {
        std::ostringstream loc;
        loc << blockId(block) << " copy-group[" << group.size() << "]";
        phorm_verify::record(
            "post-copy_elim_ssa",
            fn_ ? std::string(fn_->name.c_str()) : std::string("?"),
            loc.str(),
            "copy-group-transfer",
            detail);
    };

    // Every register the group was supposed to write must end up holding the
    // value it was supposed to receive.
    // A register's name by its number, for a report.
    auto regText = [](int n) {
        const VReg p = physByNumber(static_cast<uint32_t>(n));
        return std::string(p.cls == RegCls::Vec ? "xmm" : p.cls == RegCls::Mask ? "k" : "r") +
               std::to_string(hwIndex(p));
    };
    for (const auto& kv : intended.reg) {
        const int n = kv.first;
        if (kv.second == initialRegSym(n)) continue;   // unchanged
        const CopySym got = actual.regValNum(n);
        if (got == kv.second) continue;
        std::ostringstream d;
        d << regText(n) << " should hold value#" << kv.second
          << " but the emitted sequence leaves value#" << got
          << " (a copy group was resolved with the wrong read semantics:"
             " check that every member's parallel/sequential status matches its"
             " FLAG_PARALLEL_COPY / FLAG_PM_LAST provenance) group: "
          << renderGroup();
        report(d.str());
    }
    // A store's value matters even though it writes no register.
    if (intendedReads.size() == actualReads.size()) {
        for (size_t i = 0; i < intendedReads.size(); ++i) {
            if (intendedReads[i].second == actualReads[i].second) continue;
            std::ostringstream d;
            d << "store #" << i << " should write value#" << intendedReads[i].second
              << " but reads value#" << actualReads[i].second
              << " group: " << renderGroup();
            report(d.str());
        }
    }
    // A register the emitted sequence changed that the group was not meant to write -- a
    // cycle-break scratch, or a temporary -- must hold nothing read later: no read from the
    // group's successor on (inclusive) before a redefinition, and not live out of the block. The
    // checks above compare only the intended destinations, so they cannot see this; and the
    // live-out here is computed from the physical IR, not the picker's sets.
    const bool inBlock = block && block->id < verifyLiveOutGpr_.size();
    // with no successor in the block (SIZE_MAX), only the live-out counts
    const PhysReads after = physReadsFrom(block, instrIndexIn(block, nextInstr),
                                          inBlock ? &verifyLiveOutGpr_[block->id] : nullptr,
                                          inBlock ? &verifyLiveOutXmm_[block->id] : nullptr,
                                          /*killAtCalls=*/true);
    for (const auto& kv : actual.reg) {
        const int n = kv.first;
        if (n < 0 || static_cast<uint32_t>(n) >= kFirstVirtualNum || kv.second == initialRegSym(n)) continue;
        // The read tables cover the GPR and vector files; a mask scratch is a memory break's.
        const VReg p = physByNumber(static_cast<uint32_t>(n));
        if (p.cls == RegCls::Mask) continue;
        const bool isXmm = p.cls == RegCls::Vec;
        const int r = static_cast<int>(hwIndex(p));
        const auto meant = intended.reg.find(n);
        if (meant != intended.reg.end() && meant->second != initialRegSym(n)) continue;
        if (!(isXmm ? after.xmm : after.gpr)[static_cast<size_t>(r)]) continue;
        std::ostringstream loc, d;
        loc << blockId(block) << " copy-group[" << group.size() << "]";
        const std::string read = firstPhysRead(block, instrIndexIn(block, nextInstr), isXmm, r);
        d << regText(n) << " is changed by the emitted sequence (not one of the group's"
             " destinations: a cycle-break scratch or temporary) but its old value is read later, first at "
          << (read.empty() ? std::string("(a live-out no walk reached)") : read) << "; group: " << renderGroup();
        phorm_verify::record("post-copy_elim_ssa", fn_ ? std::string(fn_->name.c_str()) : std::string("?"), loc.str(),
                             "copy-group-scratch-clobber", d.str());
    }
    dropDeadRematDefs(output);
    return eliminated;
}

// The definitions a cycle break re-emitted into every reader (pmRematSource) and nothing else
// reads: removed once the group is checked, which is why they are only collected until then.
void CopyEliminationSsa::dropDeadRematDefs(InstrVec& output) {
    std::sort(deadRematDefs_.begin(), deadRematDefs_.end(), std::greater<size_t>());
    for (size_t i : deadRematDefs_) {
        CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: dropped %s (re-emitted at its readers)\n",
                        renderInstr(output[i]).c_str());
        output.erase(output.begin() + static_cast<std::ptrdiff_t>(i));
    }
    deadRematDefs_.clear();
}

size_t CopyEliminationSsa::resolveAndEmitImpl(InstrVec& copies,
                                              InstrVec& output,
                                              const Instruction* nextInstr,
                                              const CFGBlock* block) {
    size_t eliminated = 0;

    // Param-marshal home stores (FLAG_PM_STORE) are SINK members of this
    // parallel copy: each reads an arrival register and writes memory. Emit
    // them FIRST — before any register COPY in the group — so a COPY whose
    // colour lands on an arrival register can't clobber it before its store
    // reads it. A store writes only memory, so it is never a source for any
    // copy and never part of a register cycle: ordering all stores ahead of the
    // copies is always safe. The remaining register COPYs are resolved below.
    bool hasPmStore = false;
    for (const auto& c : copies)
        if (c.hasFlag(FLAG_PM_STORE)) { hasPmStore = true; break; }
    if (hasPmStore) {
        InstrVec realCopies;
        realCopies.reserve(copies.size());
        for (auto& c : copies) {
            if (c.hasFlag(FLAG_PM_STORE)) output.push_back(c);
            else realCopies.push_back(c);
        }
        copies.swap(realCopies);
        if (copies.empty()) return eliminated;
    }

    size_t i = 0;
    while (i < copies.size()) {
        auto& copy = copies[i];

        // Self-copy: always eliminate
        if (copy.rd == copy.rs1) {
            if (copy.isRdFP()) {
                CFG_DEBUG_PRINT("CopyElimSsa", "Eliminating COPY xmm%d = xmm%d\n",
                               static_cast<int>(hwIndex(copy.rd)), static_cast<int>(hwIndex(copy.rs1)));
            } else {
                CFG_DEBUG_PRINT("CopyElimSsa", "Eliminating COPY %s = %s\n",
                               x64::gprName(static_cast<int8_t>(hwIndex(copy.rd))),
                               x64::gprName(static_cast<int8_t>(hwIndex(copy.rs1))));
            }
            eliminated++;
            i++;
            continue;
        }

        // A CC-lowering marshal (param homing / arg setup) is a
        // contiguous COPY block terminated by FLAG_PM_LAST and is ONE
        // parallel move — it must be resolved together regardless of
        // each member's destination register class. isParallelCopy()
        // only recognises FLAG_PARALLEL_COPY or a param-reg dest, so a
        // marshal whose FLAG_PM_LAST terminator was homed into a
        // callee-saved reg fails that test, is torn out of the group,
        // and gets emitted sequentially after an in-run copy already
        // clobbered its source. Detect the PM_LAST group by looking
        // ahead over the contiguous collectible run.
        // Gated on THIS copy being a member. The scan below looks FORWARD for a
        // FLAG_PM_LAST terminator, which says where a group ends, not where one
        // begins: unguarded, it would swallow ordinary copies sitting in front
        // of a group and resolve them with the group's read-the-old-value
        // semantics, inverting their chain. Every producer stamps
        // FLAG_PARALLEL_COPY on each member, so the start is read, not inferred.
        bool startsParallelRun = false;
        if (isParallelCopy(copy)) {
            // (rd, isXmm) pairs: a dup dest is a same-CLASS repeat. GPR and
            // XMM share the 0..15 index space, so comparing rd alone would
            // treat e.g. the GPR counter's dest and an XMM accumulator's
            // dest as the same register and falsely cut the run short.
            std::vector<std::pair<VReg, bool>> seen;
            for (size_t k = i; k < copies.size(); ++k) {
                const auto& ck = copies[k];
                if (ck.rd == ck.rs1) {
                    // A self-copy carrying the group terminator still ends a
                    // parallel-marshal group: the colourer homed this param/arg
                    // into its own incoming register, but EARLIER members of the
                    // same group can still form a permutation that must be
                    // resolved together — otherwise they emit in clobbering
                    // order. Recognise the run instead of falling through as
                    // "not parallel".
                    if (ck.hasFlag(FLAG_PM_LAST)) { startsParallelRun = true; break; }
                    continue;
                }
                bool d = false;
                for (auto& s : seen)
                    if (s.first == ck.rd && s.second == ck.isRdFP()) { d = true; break; }
                if (d) break;  // dup dest = sequence point before any PM_LAST
                seen.push_back({ck.rd, ck.isRdFP()});
                if (ck.hasFlag(FLAG_PM_LAST)) { startsParallelRun = true; break; }
            }
        }

        if (!startsParallelRun && !isParallelCopy(copy)) {
            // Plain sequential copy (IRGen output): emit directly.
            emitCopy(copy, output);
            i++;
            continue;
        }

        // Collect a run of parallel-copy members and resolve it as a
        // parallel move (find a safe order; break register cycles with a
        // scratch). A parallel move has distinct destinations: the moment
        // a destination is written twice we hit a *sequence point* — the
        // first parallel copy must complete before the second begins, so
        // we stop the run there. (Without this, CC-lowering's "home the
        // params" shuffle and the immediately following "set up the call
        // args" shuffle merge into one ill-formed group like {RDX←RCX,
        // RCX←RDX, RCX←RDX, RDX←RCX} that the resolver mangles.) Self-
        // copies inside the run are no-ops and get dropped.
        //
        // Why this matters for SSA destruction: after the vreg→physreg
        // rewrite, two independent CSSA isolation copies `c1 = s1` and
        // `c2 = s2` can collapse onto `R12 = R14` and `R14 = R12` — a
        // register swap. Emitted sequentially that destroys one value;
        // parallel-resolved it becomes `Rscratch = R12; R12 = R14;
        // R14 = Rscratch`.
        InstrVec run;
        std::vector<std::pair<VReg, bool>> runDests;  // (reg, isXmm) — class-aware
        // Destinations of self-copies eliminated from THIS group. A `xmmN =
        // xmmN` member means xmmN already holds its marshalled value (a live
        // call arg / homed param) and drops out of `run` — but the register is
        // still live, so the cycle-break scratch picker must avoid it. Without
        // this, a 2-swap left after dropping such a self-copy grabs the
        // self-copy's register as scratch and destroys the live argument.
        std::vector<std::pair<VReg, bool>> runReserved;
        while (i < copies.size()) {
            auto& c = copies[i];
            if (c.rd == c.rs1) {
                if (c.isRdFP()) {
                    CFG_DEBUG_PRINT("CopyElimSsa", "Eliminating COPY xmm%d = xmm%d\n",
                                   static_cast<int>(hwIndex(c.rd)), static_cast<int>(hwIndex(c.rs1)));
                } else {
                    CFG_DEBUG_PRINT("CopyElimSsa", "Eliminating COPY %s = %s\n",
                                   x64::gprName(static_cast<int8_t>(hwIndex(c.rd))),
                                   x64::gprName(static_cast<int8_t>(hwIndex(c.rs1))));
                }
                runReserved.push_back({c.rd, c.isRdFP()});
                eliminated++;
                // The eliminated self-copy may have been the LAST member
                // of its PM group (regalloc collapsed it because src and
                // dst landed on the same physreg). The PM_LAST marker
                // must still terminate the current run — otherwise it
                // continues into the next group's copies and re-creates
                // the fake-cycle bug FLAG_PM_LAST was meant to prevent.
                bool wasPmLast = c.hasFlag(FLAG_PM_LAST);
                i++;
                if (wasPmLast) break;
                continue;
            }
            // Inside a FLAG_PM_LAST marshal group, members homed into a
            // callee-saved reg stay in the run (the group ends at
            // FLAG_PM_LAST / a dup dest / end, not at the first
            // non-parallel-looking copy). Outside such a group, preserve
            // the original isParallelCopy boundary.
            if (!startsParallelRun && !isParallelCopy(c)) break;
            bool dup = false;
            for (auto& d : runDests)
                if (d.first == c.rd && d.second == c.isRdFP()) { dup = true; break; }
            if (dup) break;
            run.push_back(c);
            runDests.push_back({c.rd, c.isRdFP()});
            i++;
            // FLAG_PM_LAST marks the end of an emission-site's parallel-
            // copy group. Without this, distinct adjacent groups (e.g.
            // CC-lowering's param-marshal at entry IMMEDIATELY followed by
            // arg-marshal before a CALL) merge into one run and the cycle-
            // resolver invents a fake cycle that mangles register values.
            if (c.hasFlag(FLAG_PM_LAST)) break;
        }

        if (!run.empty()) {
            // For all but the last run in the group, the "next instr" is
            // the following COPY (start of the next sub-run); for the last
            // run it's the group's successor from the caller (a CALL/etc).
            const Instruction* nextForRun =
                (i < copies.size()) ? &copies[i] : nextInstr;
            const InstrSpan later(copies.data() + i, copies.size() - i);
            eliminated += resolveParallelMoves(run, output, nextForRun, later, nextInstr, block,
                                               runReserved);
        }
    }

    return eliminated;
}

// What a cycle-break scratch register must avoid at one parallel-move group, and the pick.
// See CopyEliminationSsa::makeScratchPicker for the rules.
struct PmScratchPicker {
    const PhysRegFlags* liveOutGpr = nullptr;
    const PhysRegFlags* liveOutXmm = nullptr;
    bool canMemSpillGpr = false;
    bool canMemSpillXmm = false;
    PhysRegFlags callOpGpr{}, callOpXmm{};
    // Read after the group: across its following call, or later in the block.
    PhysRegFlags liveAcrossGpr{}, liveAcrossXmm{};
    int8_t nextRegs[3] = { -1, -1, -1 };
    const std::vector<std::pair<VReg, bool>>* reserved = nullptr;
    Function* fn = nullptr;

    bool usable(int8_t c, bool isXmm, const std::vector<ParallelMove>& moves) const;
    VReg pick(bool isXmm, const std::vector<ParallelMove>& moves);
};

// CFG_DEBUG: dump the input parallel-move group (pre-resolution) with the
// block it sits in. A back-edge group whose emission order reads a clobbered
// source is the classic wrong-epoch hazard.
void dumpParallelMoveGroup(const std::vector<ParallelMove>& moves, const CFGBlock* block) {
    std::ostringstream o;
    o << "parallel-move @" << blockId(block)
      << "  " << moves.size() << " moves:";
    for (auto& m : moves)
        o << "  " << (m.isXmm ? "xmm" : "r") << static_cast<int>(hwIndex(m.dst))
          << "<-" << (m.isXmm ? "xmm" : "r") << static_cast<int>(hwIndex(m.src));
    CFG_DEBUG_PRINT("CopyElimSsa", "%s\n", o.str().c_str());
}

// CFG_DEBUG: dump the RESOLVED sequence (the emitted ops for this group) so
// a wrong cycle-break / clobbered-source read is visible.
void dumpResolvedMoves(const InstrVec& output, size_t outStart) {
    std::ostringstream o;
    o << "  resolved -> " << (output.size() - outStart) << " ops:";
    for (size_t k = outStart; k < output.size(); ++k) o << "  " << renderInstr(output[k]);
    CFG_DEBUG_PRINT("CopyElimSsa", "%s\n", o.str().c_str());
}

// The imminent CALL's parameter registers hold live argument values -- and
// crucially, some are loaded OUTSIDE this reg-reg move group (an arg homed
// from the stack/overflow area or loaded from memory directly into XMM0/1
// before the swap group runs). Those registers are NOT in `moves` yet are
// live at the call, so the scratch picker must avoid every call operand,
// not merely the move group's own destinations.
//
// One post-allocation instruction's physical register reads and writes, split by class (GPR and
// XMM share the 0..15 index space post-RA): a CALL's arguments by its xmmArgMask, any other read
// by InstrAccess. What both the live-across-call scan and the live-out computation below read.
// A call's clobbers are `clobGpr` / `clobXmm`: written after its reads, like `def*`, so a value
// in one of them does not survive the call (the callee's computed masks under ipa-clobber, else
// the ABI's caller-saved sets: InstrAccess::callClobbers*Reg).
struct PhysAccess {
    PhysRegFlags useGpr{}, useXmm{};
    VReg defGpr = NO_REG;
    VReg defXmm = NO_REG;
    PhysRegFlags clobGpr{}, clobXmm{};
};
PhysAccess physAccessOf(const Instruction& in, VRegList& scratch) {
    PhysAccess a;
    scratch.clear();
    InstrAccess::getXmmUses(in, scratch);
    PhysRegFlags isXmmUse{};
    for (VReg u : scratch)
        if (x64::isPhysicalIndex(u)) isXmmUse[hwIndex(u)] = true;
    const bool call = isCallOp(in.op);
    PhysRegFlags isGprArg{}, isXmmArg{};
    if (call) {
        for (size_t k = 0; k < in.callArgs.size(); ++k) {
            const VReg r = in.callArgs[k];
            if (!x64::isPhysicalIndex(r)) continue;
            const bool xmmArg = ((in.xmmArgMask >> k) & 1u) != 0;
            (xmmArg ? a.useXmm : a.useGpr)[hwIndex(r)] = true;
            (xmmArg ? isXmmArg : isGprArg)[hwIndex(r)] = true;
        }
        for (size_t r = 0; r < kFileSpan; ++r) {
            a.clobGpr[r] = InstrAccess::callClobbersGprReg(in, physGpr(static_cast<int>(r)));
            a.clobXmm[r] = InstrAccess::callClobbersXmmReg(in, physVec(static_cast<int>(r)));
        }
    }
    scratch.clear();
    InstrAccess::getUses(in, scratch);
    for (VReg u : scratch) {
        if (!x64::isPhysicalIndex(u)) continue;
        // A call's arguments came by their mask above. An XMM one is not in getXmmUses' list,
        // and read again here it was a GPR read of its index (xmm10 as r10); a call's only other
        // GPR read is an indirect target, which keeps its read even at an XMM argument's index.
        if (call && (isGprArg[hwIndex(u)] || (isXmmArg[hwIndex(u)] && !(in.op == OpRegistry::CALL_INDIRECT && in.rs1 == u)))) continue;
        if (isXmmUse[hwIndex(u)]) {
            if (!call) a.useXmm[hwIndex(u)] = true;
        } else {
            a.useGpr[hwIndex(u)] = true;  // a CALL_INDIRECT target, or any other GPR read
        }
    }
    const VReg gd = InstrAccess::getGprDef(in);
    if (x64::isPhysicalIndex(gd)) a.defGpr = gd;
    const VReg xd = InstrAccess::getXmmDef(in);
    if (x64::isPhysicalIndex(xd)) a.defXmm = xd;
    return a;
}

// Whether `a` ends register r's value (of the XMM file if isXmm): its def, or with killAtCalls a
// call's clobber. Read after the instruction's uses, which see the old value.
static bool physKills(const PhysAccess& a, bool isXmm, size_t r, bool killAtCalls) {
    const VReg d = isXmm ? a.defXmm : a.defGpr;
    if (x64::isPhysicalIndex(d) && hwIndex(d) == r) return true;
    return killAtCalls && (isXmm ? a.clobXmm : a.clobGpr)[r];
}

// Per-block live-out PHYSREG sets of post-allocation IR, by the usual backward fixpoint over
// upward-exposed reads and writes: the run that has no live-out sets from the pipeline (the
// post-pipeline one, which sequences CC marshals) needs them to see a value live across a
// call whose next read is in a successor. For the scratch picker, over-approximate where in
// doubt (a call's clobbers are not modelled as writes), which only removes scratch candidates;
// with `killAtCalls` (the verifier, which must not report a value no call lets survive) a call's
// clobbers end the values they overwrite.
//
// A WORKLIST, not sweeps of cfg.blocks until nothing changes: after inlining that order is far
// from a reverse topological one, so the sweeps grew with the function (36 ms of a 23k-
// instruction function, growth exponent 1.85 on a generated program of container calls).
// A block is revisited only when a successor's live-in grew; the same least fixpoint. The
// reverse edges are built from `successors`, the edges the sweep read.
void physLiveOutSets(const CFG& cfg, std::vector<PhysRegFlags>& gpr,
                     std::vector<PhysRegFlags>& xmm, bool killAtCalls) {
    const size_t nb = cfg.blocks.size();
    gpr.assign(nb, {});
    xmm.assign(nb, {});
    static_assert(kFileSpan <= 32, "a file's registers as uint32_t bits");
    std::vector<uint32_t> ueG(nb, 0), ueX(nb, 0), defG(nb, 0), defX(nb, 0), outG(nb, 0), outX(nb, 0);
    auto live = [](const CFGBlock* b) { return b && b->reachable; };
    VRegList scratch;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock || blk->id >= nb) continue;
        const size_t id = blk->id;
        for (const Instruction& in : blk->irBlock->instructions) {
            const PhysAccess a = physAccessOf(in, scratch);
            for (size_t r = 0; r < kFileSpan; ++r) {
                const uint32_t bit = 1u << r;
                if (a.useGpr[r] && !(defG[id] & bit)) ueG[id] |= bit;
                if (a.useXmm[r] && !(defX[id] & bit)) ueX[id] |= bit;
            }
            for (size_t r = 0; r < kFileSpan; ++r) {
                const uint32_t bit = 1u << r;
                if (physKills(a, false, r, killAtCalls)) defG[id] |= bit;
                if (physKills(a, true, r, killAtCalls)) defX[id] |= bit;
            }
        }
    }
    std::vector<std::vector<const CFGBlock*>> preds(nb);
    for (auto& blk : cfg.blocks) {
        if (!live(blk.get()) || blk->id >= nb) continue;
        for (const CFGBlock* s : blk->successors)
            if (live(s) && s->id < nb) preds[s->id].push_back(blk.get());
    }
    std::vector<const CFGBlock*> work;
    std::vector<char> queued(nb, 0);
    for (size_t bi = 0; bi < nb; ++bi) {   // popped from the back: the sweep's reverse order first
        const CFGBlock* blk = cfg.blocks[bi].get();
        if (!live(blk) || blk->id >= nb) continue;
        work.push_back(blk);
        queued[blk->id] = 1;
    }
    while (!work.empty()) {
        const CFGBlock* blk = work.back();
        work.pop_back();
        queued[blk->id] = 0;
        uint32_t g = outG[blk->id], x = outX[blk->id];
        for (const CFGBlock* s : blk->successors) {
            if (!live(s) || s->id >= nb) continue;
            g |= ueG[s->id] | (outG[s->id] & ~defG[s->id]);
            x |= ueX[s->id] | (outX[s->id] & ~defX[s->id]);
        }
        if (g == outG[blk->id] && x == outX[blk->id]) continue;
        outG[blk->id] = g;
        outX[blk->id] = x;
        for (const CFGBlock* p : preds[blk->id])
            if (!queued[p->id]) { queued[p->id] = 1; work.push_back(p); }
    }
    for (size_t b = 0; b < nb; ++b)
        for (size_t r = 0; r < kFileSpan; ++r) {
            gpr[b][r] = (outG[b] >> r) & 1;
            xmm[b][r] = (outX[b] >> r) & 1;
        }
}

// Physregs holding a value LIVE ACROSS the following CALL: read after the call before being
// redefined, in the rest of this block or -- through `liveOutGpr` / `liveOutXmm`, the block's
// live-out sets -- in a successor. Only positive reads count (not "unresolved"): over-excluding
// pushes pickScratch to NO_REG, and the post-pipeline run cannot spill to memory. Both reads
// matter: a value in R11 read again on one successor path is as live as one read in this block.
size_t instrIndexIn(const CFGBlock* block, const Instruction* in) {
    if (!block || !block->irBlock || !in) return SIZE_MAX;
    const auto& bins = block->irBlock->instructions;
    const Instruction* base = bins.empty() ? nullptr : bins.data();
    if (!base || in < base || in >= base + bins.size()) return SIZE_MAX;
    return static_cast<size_t>(in - base);
}

PhysReads physReadsFrom(const CFGBlock* block, size_t from, const PhysRegFlags* liveOutGpr,
                        const PhysRegFlags* liveOutXmm, bool killAtCalls) {
    PhysReads reads;
    PhysRegFlags killedGpr{}, killedXmm{};
    if (block && block->irBlock) {
        const auto& bins = block->irBlock->instructions;
        VRegList scratch;
        for (size_t i = from; i < bins.size(); ++i) {
            const PhysAccess a = physAccessOf(bins[i], scratch);
            for (size_t r = 0; r < kFileSpan; ++r) {
                if (a.useGpr[r] && !killedGpr[r]) reads.gpr[r] = true;
                if (a.useXmm[r] && !killedXmm[r]) reads.xmm[r] = true;
                if (physKills(a, false, r, killAtCalls)) killedGpr[r] = true;
                if (physKills(a, true, r, killAtCalls)) killedXmm[r] = true;
            }
        }
    }
    for (size_t r = 0; r < kFileSpan; ++r) {
        if (liveOutGpr && (*liveOutGpr)[r] && !killedGpr[r]) reads.gpr[r] = true;
        if (liveOutXmm && (*liveOutXmm)[r] && !killedXmm[r]) reads.xmm[r] = true;
    }
    return reads;
}

std::string firstPhysRead(const CFGBlock* block, size_t from, bool isXmm, int r) {
    std::vector<std::pair<const CFGBlock*, size_t>> work{{block, from}};
    FlatSet<const CFGBlock*> seen{block};
    VRegList scratch;
    for (size_t w = 0; w < work.size(); ++w) {
        const CFGBlock* b = work[w].first;
        if (!b || !b->irBlock) continue;
        const auto& bins = b->irBlock->instructions;
        bool killed = false;
        for (size_t i = work[w].second; i < bins.size(); ++i) {
            const PhysAccess a = physAccessOf(bins[i], scratch);
            if ((isXmm ? a.useXmm : a.useGpr)[static_cast<size_t>(r)])
                return blockId(b) + "[" + std::to_string(i) + "] " + renderInstr(bins[i]);
            if (physKills(a, isXmm, static_cast<size_t>(r), /*killAtCalls=*/true)) { killed = true; break; }
        }
        if (killed) continue;
        for (const CFGBlock* s : b->successors)
            if (seen.insert(s).second) work.push_back({s, 0});
    }
    return "";
}

void collectCallOperandLiveness(const Instruction* nextInstr, const CFGBlock* block,
                                const PhysRegFlags* liveOutGpr,
                                const PhysRegFlags* liveOutXmm, PmScratchPicker& p) {
    CFG_PASS_TIME("CopyElimSsa::CallLiveness");
    for (size_t a = 0; a < nextInstr->callArgs.size(); ++a) {
        VReg r = nextInstr->callArgs[a];
        if (!x64::isPhysicalIndex(r)) continue;
        (((nextInstr->xmmArgMask >> a) & 1u) ? p.callOpXmm : p.callOpGpr)[hwIndex(r)] = true;
    }
    const size_t callIdx = instrIndexIn(block, nextInstr);
    if (callIdx == SIZE_MAX) return;
    const PhysReads after = physReadsFrom(block, callIdx + 1, liveOutGpr, liveOutXmm, /*killAtCalls=*/false);
    for (size_t r = 0; r < kFileSpan; ++r) {
        if (after.gpr[r]) p.liveAcrossGpr[r] = true;
        if (after.xmm[r]) p.liveAcrossXmm[r] = true;
    }
}

// Every register read after a parallel-copy run before being redefined: by the group's copies
// still to come (`later`), then in the block from the group's successor on, then through the
// block's live-out. Marked as liveAcross: a scratch written there would be read. A call ends the
// values it clobbers (killAtCalls), which is what lets the allocator keep a value in a register a
// callee preserves. The run before a call keeps collectCallOperandLiveness.
void collectReadsAfterGroup(const InstrSpan later, const Instruction* groupNext,
                            const CFGBlock* block, const PhysRegFlags* liveOutGpr,
                            const PhysRegFlags* liveOutXmm, PmScratchPicker& p) {
    CFG_PASS_TIME("CopyElimSsa::ReadsAfterGroup");
    PhysRegFlags killedGpr{}, killedXmm{};
    VRegList scratch;
    for (const Instruction& c : later) {
        const PhysAccess a = physAccessOf(c, scratch);
        for (size_t r = 0; r < kFileSpan; ++r) {
            if (a.useGpr[r] && !killedGpr[r]) p.liveAcrossGpr[r] = true;
            if (a.useXmm[r] && !killedXmm[r]) p.liveAcrossXmm[r] = true;
            if (physKills(a, false, r, /*killAtCalls=*/true)) killedGpr[r] = true;
            if (physKills(a, true, r, /*killAtCalls=*/true)) killedXmm[r] = true;
        }
    }
    // SIZE_MAX (no successor in the block): only the live-out counts
    const PhysReads after = physReadsFrom(block, instrIndexIn(block, groupNext), liveOutGpr,
                                          liveOutXmm, /*killAtCalls=*/true);
    for (size_t r = 0; r < kFileSpan; ++r) {
        if (after.gpr[r] && !killedGpr[r]) p.liveAcrossGpr[r] = true;
        if (after.xmm[r] && !killedXmm[r]) p.liveAcrossXmm[r] = true;
    }
}

size_t CopyEliminationSsa::resolveParallelMoves(InstrVec& copies,
                                                 InstrVec& output,
                                                 const Instruction* nextInstr,
                                                 const InstrSpan later,
                                                 const Instruction* groupNext,
                                                 const CFGBlock* block,
                                                 const std::vector<std::pair<VReg, bool>>& reserved) {
    if (copies.empty()) return 0;

    // Single copy: just emit
    if (copies.size() == 1) {
        emitCopy(copies[0], output);
        return 0;
    }

    // A move redirected by a memory cycle break emits as a RELOAD (ParallelMove::reloadSlot).
    std::vector<ParallelMove> moves;
    for (auto& copy : copies) {
        moves.push_back({copy.rs1, copy.rd, copy.isRdFP()});
    }

    if (cfgDebugActive()) dumpParallelMoveGroup(moves, block);
    const size_t outStart_ = output.size();   // this run's output start: the trace, and what a remat break may not reach into

    // Register identity is (index, class), in every comparison: see ParallelMove.
    if (!pmNeedsOrdering(moves)) {
        for (auto& m : moves) {
            emitMoveInstr(m.src, m.dst, m.isXmm, output);
        }
        return 0;
    }

    CFG_DEBUG_PRINT("CopyElimSsa", "Resolving parallel move conflict in %zu copies\n", moves.size());

    PmScratchPicker picker = makeScratchPicker(nextInstr, later, groupNext, block, reserved);

    // Every dead constant source first (kPmRematConstants): erfc_f64's back edge is the 4-cycle
    // c1 <- c24 <- c14 <- c17 <- c1 with three of its sources broadcasts made in the block, which
    // one cycle break left as three moves where one is the loop value's.
    static const bool rematConstants = kPmRematConstants.asBool();
    if (rematConstants) {
        size_t deadDef = SIZE_MAX;
        while (pmRematSource(moves, output, outStart_, /*needDead=*/true, deadDef)) {
            CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: re-emitting %s at its readers\n",
                            renderInstr(output[deadDef]).c_str());
            deadRematDefs_.push_back(deadDef);
        }
    }

    // Parallel move resolution (Hack et al.):
    // 1. Emit moves whose dst is not a source of any remaining move
    // 2. Break cycles with a scratch register
    size_t totalMoves = moves.size();
    size_t emittedCount = 0;

    while (emittedCount < totalMoves) {
        // A move whose destination no unemitted move reads is safe to emit.
        int safe = pmNextSafe(moves);
        if (safe >= 0) {
            ParallelMove& m = moves[static_cast<size_t>(safe)];
            if (m.reloadSlot >= 0) {
                // A memory cycle-break redirected this move: reload the
                // saved value from its slot instead of a register.
                CFG_DEBUG_PRINT("CopyElimSsa",
                    "  parallel move: reg%d = [slot %d] (reload)\n",
                    static_cast<int>(hwIndex(m.dst)), m.reloadSlot);
                output.push_back(Instr::reload(m.dst, m.reloadSlot));
            } else if (m.remat) {
                // A cycle break found its source holding a constant: define it here instead.
                Instruction r = m.rematDef;
                r.rd = m.dst;
                CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: %s (remat of xmm%d)\n",
                                renderInstr(r).c_str(), static_cast<int>(hwIndex(m.rematOf)));
                rematMoves_.push_back({output.size(), m.rematOf});
                output.push_back(r);
            } else {
                const size_t at = output.size();
                emitMoveInstr(m.src, m.dst, m.isXmm, output);
                for (size_t k = at; k < output.size(); ++k)
                    CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: %s (safe)\n", renderInstr(output[k]).c_str());
            }
            m.emitted = true;
            emittedCount++;
            continue;  // Rescan: dependencies may have changed
        }
        // No move is safe: every remaining one is on a cycle.
        breakMoveCycle(moves, picker, output, outStart_, emittedCount);
    }

    if (cfgDebugActive()) dumpResolvedMoves(output, outStart_);
    return 0;
}

// Cycle-break scratch selection.
//
// A register scratch is sound only if the chosen register is DEAD where
// the cycle is broken -- otherwise saving the cycle's pivot into it
// clobbers a live value. A caller-saved register is a candidate (the
// callee owns caller-saved regs, so clobbering one transiently never
// violates the ABI); it is FREE iff it is neither touched by this move
// group nor live out of the block (the live-out physreg set computed in
// ssa_pipeline). "Not in the move group" alone is NOT enough -- at a
// high-pressure back-edge a loop-carried accumulator that stays in its
// register has no copy here (RegRewrite deleted its self-move), so it is
// absent from the move group yet still live; grabbing it loses a value.
//
// When no caller-saved register is free (the saturated back-edge: all 16
// XMM hold live accumulators) -- or when no live-out info is available
// (the shared post-pipeline run) -- pickScratch returns NO_REG and the
// caller breaks the cycle through a fresh spill slot (LLVM emergency-
// spill style), which is sound regardless of liveness.
PmScratchPicker CopyEliminationSsa::makeScratchPicker(
        const Instruction* nextInstr, const InstrSpan later, const Instruction* groupNext,
        const CFGBlock* block, const std::vector<std::pair<VReg, bool>>& reserved) {
    PmScratchPicker p;
    p.reserved = &reserved;
    p.fn = fn_;
    const bool nextIsCall = nextInstr &&
        isCallOp(nextInstr->op);

    // Register operands of a following CALL -- most importantly a
    // CALL_INDIRECT's target. The colourer forbids that target the param-
    // register colours, so it lands on a non-param caller-saved reg
    // (R10/R11/RAX), exactly the front of the GPR scratch candidate list -- a
    // cycle-break that grabs it would clobber the call target before the call
    // reads it. Only relevant for the GPR scratch.
    if (nextIsCall) {
        auto take = [](VReg v) -> int8_t {
            return x64::isPhysicalIndex(v) ? static_cast<int8_t>(hwIndex(v)) : -1;
        };
        p.nextRegs[0] = take(nextInstr->rs1);
        p.nextRegs[1] = take(nextInstr->rs2);
        p.nextRegs[2] = take(nextInstr->rd);
    }
    p.liveOutGpr =
        (liveOutGpr_ && block && block->id < liveOutGpr_->size())
            ? &(*liveOutGpr_)[block->id] : nullptr;
    p.liveOutXmm =
        (liveOutXmm_ && block && block->id < liveOutXmm_->size())
            ? &(*liveOutXmm_)[block->id] : nullptr;
    // A memory cycle-break (SPILL/RELOAD) is only legal when this run is the
    // in-pipeline step 7b, where SpillLower (step 8) still runs afterwards to
    // lower the slot into the frame. The signal is that ssa_pipeline handed
    // us the live-out sets. The shared POST-pipeline run (pipeline.cpp) runs
    // AFTER SpillLower -- a SPILL/RELOAD emitted there would never be lowered
    // and would reach the module serializer. That run is the one that
    // sequentialises CC-lowering marshals: on the SSA path, CCLowering runs
    // AFTER ssa_pipeline's inner CopyElim and emits those parallel copies. A
    // caller-saved register is NOT "provably dead" there, since R10/R11 are
    // allocatable to body vregs live across a call; liveAcross* below
    // excludes them.
    // Memory cycle-breaks stay gated off (no live-out sets => canMemSpill false).
    p.canMemSpillGpr = (liveOutGpr_ != nullptr);
    p.canMemSpillXmm = (liveOutXmm_ != nullptr);
    // The block's live-out: the pipeline's sets when this is the in-pipeline run, else
    // the ones `run` computed from the physical IR.
    const bool own = !liveOutGpr_ && block && block->id < postLiveOutGpr_.size();
    const PhysRegFlags* lg = p.liveOutGpr ? p.liveOutGpr : (own ? &postLiveOutGpr_[block->id] : nullptr);
    const PhysRegFlags* lx = p.liveOutXmm ? p.liveOutXmm : (own ? &postLiveOutXmm_[block->id] : nullptr);
    if (nextIsCall) collectCallOperandLiveness(nextInstr, block, lg, lx, p);
    // A group anywhere else -- an #asm marshal, phi copies at a successor's head, a call
    // marshal's earlier sub-run -- had nothing refusing a register read later in the block and
    // dead at its end.
    else collectReadsAfterGroup(later, groupNext, block, lg, lx, p);
    return p;
}

// Shared per-candidate safety check. Returns true if the physreg
// can be used as scratch at this program point (passes liveOut,
// liveAcross-call, call-arg, move-set, reserved, nextRegs filters).
bool PmScratchPicker::usable(int8_t c, bool isXmm, const std::vector<ParallelMove>& moves) const {
    const PhysRegFlags* liveOut = isXmm ? liveOutXmm : liveOutGpr;
    const auto& callOp = isXmm ? callOpXmm : callOpGpr;
    const auto& liveAcross = isXmm ? liveAcrossXmm : liveAcrossGpr;
    if (liveOut && (*liveOut)[c]) return false;
    if (liveAcross[c]) return false;
    if (callOp[c]) return false;
    for (auto& m : moves) {
        if (m.isXmm != isXmm) continue;
        // `c` is an int8_t physreg id and m.dst/m.src are VReg
        // (unsigned); widen the physreg rather than narrow the VReg.
        // Every physical id is small and non-negative so the widening is
        // exact, whereas narrowing a VReg would alias a large virtual
        // register onto a physical one. Explicit because clang treats
        // the mixed-sign compare as an error under -Werror.
        if (hwIndex(m.dst) == static_cast<uint32_t>(c)) return false;
        if (!m.emitted && hwIndex(m.src) == static_cast<uint32_t>(c)) return false;
    }
    for (auto& r : *reserved)
        if (r.second == isXmm && hwIndex(r.first) == static_cast<uint32_t>(c)) return false;
    if (!isXmm)
        for (int8_t nr : nextRegs) if (nr == c) return false;
    return true;
}

// Cycle-break scratch picker, evaluated LAZILY at each break (it inspects
// the CURRENT emitted/unemitted move state). A caller-saved candidate is a
// sound scratch iff it is:
//   - not live-out of the block (when that set is known: the 7b run),
//   - not read after the group before a redefinition: across the following CALL
//     (positive post-call read), or, for any other group, by its remaining copies
//     or in the rest of the block (collectReadsAfterGroup),
//   - not a call-argument register (holds a live arg, in- or out-of-group),
//   - not a DESTINATION of any move (an emitted dst holds a live moved
//     value; a pending dst will be overwritten by its own move, losing the
//     save),
//   - not a SOURCE of any UNEMITTED move (its value is still needed -- this
//     also protects a scratch chosen by an earlier break, which becomes the
//     patched source of the moves still waiting to read it),
//   - not reserved by an eliminated self-copy, nor an operand of a
//     following indirect CALL (its target reg, GPR only).
// Returns NO_REG when nothing qualifies; the caller then breaks via memory
// (sound whenever SpillLower still runs, i.e. canMemSpill), or for a GPR with
// no memory break, via XCHG. A CC marshal usually has a register: the
// caller-saved candidate set exceeds the ABI's param-register count. Not
// always -- SysV's 6 GPR param registers leave one surplus of 7 candidates,
// and a fully coloured function can leave none of the surplus free.
// The candidate sets come from the ABI tables, not from one platform's
// numbers -- Win64 has 4 GPR / 4 XMM param registers against 7 / 6
// candidates, SysV has 6 / 8 against 7 / 16.
VReg PmScratchPicker::pick(bool isXmm, const std::vector<ParallelMove>& moves) {
    const PhysRegFlags* liveOut = isXmm ? liveOutXmm : liveOutGpr;
    const bool canMemSpill = isXmm ? canMemSpillXmm : canMemSpillGpr;
    if (canMemSpill && !liveOut) return NO_REG;
    static const int8_t gprCands[] = { x64::R10, x64::R11, x64::RAX,
                                       x64::RCX, x64::RDX, x64::R8, x64::R9 };
    // Caller-saved XMM, straight off the ABI table: Win64 XMM0-XMM5,
    // SysV all sixteen (it has no callee-saved XMM at all). A hardcoded
    // six-wide list would break the "a register usually qualifies for a CC
    // marshal" claim above on SysV, which passes EIGHT FP arguments in
    // registers: a call with six or more FP arguments consumes the whole
    // list as param destinations.
    const int8_t* const xmmCands = x64::XMM_CALLER_SAVED;
    const size_t xmmCandN = x64::NUM_XMM_CALLER_SAVED;
    // Callee-saved fallback candidates per file. Tried AFTER all
    // caller-saved are excluded (every primary candidate was a live-out /
    // call-arg / move dst / unemitted-move src), and ONLY if the physreg
    // isn't already in the function's CSR set (i.e. the colorer didn't pick
    // it for any vreg, so its save here can't conflict with the colorer's
    // allocation).
    //
    // GPR: order matches `calleeSavedOrderGpr` in ssa_pipeline.cpp
    // (RBX/RSI/RDI before R12-R15) -- those low CSR slots are most likely
    // to be unused if pressure was low. Saved via PUSH_R / POP_R.
    //
    // XMM: order matches `calleeSavedOrderXmm` in ssa_pipeline.cpp
    // (XMM6..XMM13). x86-64 has no `push xmm`, so it is saved via MOVSD_MR
    // to a slot allocated by emitCalleeSavedSaveRestore. Both files are
    // handled the same here: mark the physreg in the side channel, and the
    // prologue/epilogue insert happens later in the same ssa_pipeline pass.
    static const int8_t gprCalleeCands[] = {
        x64::RBX, x64::RSI, x64::RDI,
        x64::R12, x64::R13, x64::R14, x64::R15,
    };
    static const int8_t xmmCalleeCands[] = {
        x64::XMM6,  x64::XMM7,  x64::XMM8,  x64::XMM9,
        x64::XMM10, x64::XMM11, x64::XMM12, x64::XMM13,
    };
    const int8_t* cands = isXmm ? xmmCands : gprCands;
    size_t n = isXmm ? xmmCandN
                     : (sizeof(gprCands) / sizeof(gprCands[0]));
    for (size_t k = 0; k < n; ++k) {
        int8_t c = cands[k];
        if (usable(c, isXmm, moves)) return isXmm ? physVec(c) : physGpr(c);
    }
    // Primary (caller-saved) candidates exhausted. Fall back to a
    // callee-saved the colorer didn't claim -- borrow it for this
    // cycle break + record on `frameBuilder.{gpr,xmm}CsrBorrowedByCopyElim`
    // (side channels) so `emitCalleeSavedSaveRestore` (later in
    // ssa_pipeline) emits the save/restore uniformly with every
    // other CSR : PUSH_R/POP_R for GPR, MOVSD_MR/RM at a frame slot
    // for XMM (allocated by the same cursor walk). Gated on the
    // inner-pass signal (liveOut info present, i.e. canMemSpill) : the shared post-
    // pipeline run has no live-out info; liveAcross* covers its CC-marshal
    // case so caller-saved usually still qualifies there.
    if (fn && canMemSpill) {
        // The colorer-reserved set : both already-published CSRs
        // (gprCsr / xmmCsr, though they're empty at this point in
        // the inner-pass ordering) and ones borrowed by an earlier
        // cycle-break in this same run (so two cycles in the same
        // function don't both grab the same scratch and clobber
        // each other).
        PhysRegFlags reservedCsr{};
        if (isXmm) {
            for (auto& p : fn->frameBuilder.xmmCsr) {
                if (p.first >= 0 && p.first < static_cast<int>(kFileSpan)) reservedCsr[p.first] = true;
            }
            for (int8_t r : fn->frameBuilder.xmmCsrBorrowedByCopyElim) {
                if (r >= 0 && r < static_cast<int>(kFileSpan)) reservedCsr[r] = true;
            }
        } else {
            for (int8_t r : fn->frameBuilder.gprCsr) {
                if (r >= 0 && r < static_cast<int>(kFileSpan)) reservedCsr[r] = true;
            }
            for (int8_t r : fn->frameBuilder.gprCsrBorrowedByCopyElim) {
                if (r >= 0 && r < static_cast<int>(kFileSpan)) reservedCsr[r] = true;
            }
        }
        const int8_t* calleeCands = isXmm ? xmmCalleeCands : gprCalleeCands;
        // SysV has no callee-saved XMM to borrow (and needs none -- its
        // caller-saved list above is all sixteen), so the XMM fallback
        // is empty there. Borrowing one anyway would emit a save/restore
        // pair for a register the ABI never asked us to preserve.
        size_t calleeN = isXmm ? (x64::NUM_XMM_CALLEE_SAVED == 0
                                      ? 0
                                      : sizeof(xmmCalleeCands) / sizeof(xmmCalleeCands[0]))
                               : (sizeof(gprCalleeCands) / sizeof(gprCalleeCands[0]));
        for (size_t k = 0; k < calleeN; ++k) {
            int8_t c = calleeCands[k];
            if (reservedCsr[c]) continue;            // colorer uses it
            if (!usable(c, isXmm, moves)) continue;  // local check
            if (isXmm) fn->frameBuilder.xmmCsrBorrowedByCopyElim.insert(c);
            else       fn->frameBuilder.gprCsrBorrowedByCopyElim.insert(c);
            return isXmm ? physVec(c) : physGpr(c);
        }
    }
    return NO_REG;  // none free -> caller breaks via memory (canMemSpill)
}

// All remaining moves form cycles. Break one cycle.
// A cycle with a vector register holding a constant: the block defined it before this run by a
// definition reading no register (isRematRootInstr), and the run overwrites the register itself
// (it is some move's destination), so its old value has no reader after the run but this run's
// moves. Each unemitted move reading it re-emits the definition into its own destination instead
// (ParallelMove::remat): it then reads no register, and the cycle is broken with no scratch and no
// memory. With `needDead`, only where nothing since the definition read the register -- the
// definition is then dead (`deadDef` its index in `output`); else `deadDef` is SIZE_MAX when
// something did. Vector moves only: a GPR root (`mov r, 0`) may be emitted as `xor`, which writes
// the flags a group's neighbours can be reading.
bool pmRematSource(std::vector<ParallelMove>& moves, const InstrVec& output, size_t runStart, bool needDead,
                   size_t& deadDef) {
    VRegList scratch;
    for (const ParallelMove& m : moves) {
        if (!pmReads(m, m.src, m.isXmm) || !m.isXmm || m.src.cls != RegCls::Vec) continue;
        const VReg r = m.src;
        const bool overwritten = std::any_of(moves.begin(), moves.end(), [&](const ParallelMove& o) {
            return o.isXmm && o.dst == r;
        });
        if (!overwritten) continue;
        const uint32_t hw = hwIndex(r);
        bool readSince = false;
        size_t def = SIZE_MAX;
        for (size_t k = output.size(); k-- > 0;) {
            const PhysAccess a = physAccessOf(output[k], scratch);
            if (x64::isPhysicalIndex(a.defXmm) && hwIndex(a.defXmm) == hw) { def = k; break; }
            if (a.clobXmm[hw]) break;
            if (a.useXmm[hw]) readSince = true;
        }
        if (def == SIZE_MAX || def >= runStart || !isRematRootInstr(output[def])) continue;
        if (needDead && readSince) continue;
        for (ParallelMove& o : moves) {
            if (!pmReads(o, r, true)) continue;
            o.remat = true;
            o.rematDef = output[def];
            o.rematOf = r;
            o.src = NO_REG;
        }
        deadDef = readSince ? SIZE_MAX : def;
        return true;
    }
    return false;
}

void CopyEliminationSsa::breakMoveCycle(std::vector<ParallelMove>& moves, PmScratchPicker& picker,
                                        InstrVec& output, size_t runStart, size_t& emittedCount) {
    // A constant in the cycle whose definition then dies costs nothing: before a scratch.
    size_t deadDef = SIZE_MAX;
    if (pmRematSource(moves, output, runStart, /*needDead=*/true, deadDef)) {
        CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: cycle broken by re-emitting %s at its readers\n",
                        renderInstr(output[deadDef]).c_str());
        deadRematDefs_.push_back(deadDef);
        return;
    }
    for (auto& m : moves) {
        if (m.emitted) continue;
        // A reload-redirected move reads memory, not a register, so
        // it can't be part of a register cycle -- skip it as a break
        // candidate (it becomes emittable once its dest is free).
        if (m.reloadSlot >= 0) continue;

        // Pick the scratch LAZILY against the current move state (see
        // PmScratchPicker::pick): a register freed by an already-emitted move, or
        // one outside the call's live operands, becomes available here
        // even if it was unavailable at the start of resolution.
        // A mask cycle has no register scratch here (the picker knows GPRs and XMMs) and no
        // XCHG: it breaks through memory, which SpillLower lowers with KMOVQ.
        const bool maskMove = m.dst.cls == RegCls::Mask;
        if (maskMove && !picker.canMemSpillGpr)
            throw std::runtime_error(std::string("CopyEliminationSsa: a mask copy cycle in '") +
                                     (fn_ ? fn_->name.c_str() : "<unknown>") +
                                     "' and this run cannot break it through memory");
        VReg scratch = maskMove ? NO_REG : picker.pick(m.isXmm, moves);

        if (scratch == NO_REG && !maskMove && !m.isXmm && !picker.canMemSpillGpr) {
            // No free GPR and no memory break (the post-pipeline run, which
            // sequentialises CC marshals after SpillLower): swap. `xchg dst,
            // src` delivers the move and leaves dst's old value in src, so the
            // cycle shrinks by one with no scratch and no memory. Reached with
            // every GPR coloured and the cycle among SysV's six argument
            // registers. Only here: where a memory break exists it stays the
            // choice (XCHG_RR's row in instr_table.cpp says why).
            CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: xchg %s, %s (cycle break)\n",
                           x64::gprName(static_cast<int8_t>(hwIndex(m.dst))),
                           x64::gprName(static_cast<int8_t>(hwIndex(m.src))));
            Instruction x{Op::XCHG_RR};
            x.rd = m.dst;
            x.rs1 = m.src;
            x.size = 8;
            output.push_back(x);
            m.emitted = true;
            emittedCount++;
            pmSwapReaders(moves, m, emittedCount);
            return;
        }

        // No free register, and a constant in the cycle still read since its definition: one
        // load at its readers beats a store and a reload.
        size_t keptDef = SIZE_MAX;
        if (scratch == NO_REG && pmRematSource(moves, output, runStart, /*needDead=*/false, keptDef)) {
            CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: cycle broken by re-emitting a constant at its readers\n");
            return;
        }

        if (scratch == NO_REG) {
            // No free register (full-pressure back-edge): break the
            // cycle through a fresh spill slot. Save the about-to-be-
            // overwritten dest to memory, do the move, and redirect
            // every remaining reader of that dest to RELOAD the saved
            // value. SpillLower (running after us) turns these into
            // RBP-relative loads/stores; colorSpillSlots overlays the
            // tiny live range with any non-interfering slot.
            //
            // That "running after us" only holds for the in-pipeline
            // run (ssa_pipeline step 7b), which is the one that hands
            // us live-out physregs. The shared post-pipeline run has
            // none, and SpillLower is already behind it -- an abstract
            // SPILL/RELOAD emitted there reaches the interpreter and
            // the emitter as a skip-op, silently degrading the cycle
            // break into a plain overwrite that gives two destinations
            // the same value. Refuse rather than miscompile.
            if (!(m.isXmm ? picker.canMemSpillXmm : picker.canMemSpillGpr)) {
                throw std::runtime_error(
                    std::string("CopyEliminationSsa: no scratch register to break an XMM copy cycle in '")
                    + (fn_ ? fn_->name.c_str() : "<unknown>")
                    + "', and this run cannot break through memory "
                      "(it has no live-out info, so SpillLower has "
                      "already run and would not lower the spill)");
            }
            int32_t slot = nextSpillSlot_++;
            CFG_DEBUG_PRINT("CopyElimSsa",
                "  parallel move: breaking cycle via memory, [slot %d] = reg%d (save)\n",
                slot, static_cast<int>(hwIndex(m.dst)));
            output.push_back(Instr::spill(m.dst, slot));

            CFG_DEBUG_PRINT("CopyElimSsa",
                "  parallel move: reg%d = reg%d (cycle break, mem)\n",
                static_cast<int>(hwIndex(m.dst)), static_cast<int>(hwIndex(m.src)));
            emitMoveInstr(m.src, m.dst, m.isXmm, output);
            m.emitted = true;
            emittedCount++;

            pmRedirectReadersToSlot(moves, m, slot);
            return;  // Restart loop -- the redirect broke the cycle
        }

        // A free register exists: break the cycle with it (cheaper
        // than memory). Save the dest (someone else's source) to the
        // scratch reg, do the move, patch readers to read scratch.
        CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: breaking cycle, %s = %s (save)\n",
                       x64::gprName(static_cast<int8_t>(hwIndex(scratch))),
                       x64::gprName(static_cast<int8_t>(hwIndex(m.dst))));

        // Save: scratch = dst (the value that will be overwritten)
        emitMoveInstr(m.dst, scratch, m.isXmm, output);

        // Emit the move: dst = src
        CFG_DEBUG_PRINT("CopyElimSsa", "  parallel move: %s = %s (cycle break)\n",
                       x64::gprName(static_cast<int8_t>(hwIndex(m.dst))),
                       x64::gprName(static_cast<int8_t>(hwIndex(m.src))));
        emitMoveInstr(m.src, m.dst, m.isXmm, output);
        m.emitted = true;
        emittedCount++;

        // Patch remaining moves that read from dst to read from scratch
        pmRedirectReaders(moves, m, scratch);

        return;  // Restart loop - the patch may have broken the cycle
    }
}

void CopyEliminationSsa::emitCopy(Instruction& copy, InstrVec& output) {
    // Where, what, and why it survived: this is the pass's only report on a move it KEEPS.
    // A `COPY Rx = Ry` between DISTINCT registers has no elimination rule here at all (this
    // pass resolves parallel-move groups and removes self-copies), so its presence points
    // UPSTREAM -- at the assignment that made the two registers different. The flags
    // separate a CC arg-marshal member from an ordinary sequential copy, which a reader has
    // to know before deciding whether the copy is required.
    const bool selfCopy = (copy.rd == copy.rs1);
    CFG_DEBUG_PRINT("CopyElimSsa",
        "  keep in %s: %s  [%s%s%s%s%s] -- %s\n",
        traceBlock_ ? blockId(traceBlock_).c_str() : "?",
        renderInstr(copy).c_str(),
        copy.hasFlag(FLAG_PARALLEL_COPY) ? "PARALLEL " : "",
        copy.hasFlag(FLAG_PM_LAST)  ? "PM_LAST "  : "",
        copy.hasFlag(FLAG_PM_DONE)  ? "PM_DONE "  : "",
        copy.hasFlag(FLAG_PM_STORE) ? "PM_STORE " : "",
        copy.isRdFP() ? "XMM" : "GPR",
        selfCopy ? "SELF-copy reached emit (resolution artifact)"
                 : "distinct registers: no rule in this pass -- the assignment upstream"
                   " chose two registers");
    if (copy.rd.cls == RegCls::Mask) {
        copy.op = Op::KMOVQ_KK;   // a mask moves with KMOVQ; never re-collected (only COPY is)
    } else if (copy.isRdFP()) {
        // Keep as COPY for XMM - interpreter handles it by its registers' file. Mark it
        // final so a later CopyEliminationSsa run won't re-collect it (see
        // FLAG_PM_DONE) — and clear the parallel-group markers, which no
        // longer apply now that the copy is in its final sequential spot.
        copy.clearFlag(FLAG_PARALLEL_COPY);
        copy.clearFlag(FLAG_PM_LAST);
        copy.setFlag(FLAG_PM_DONE);
    } else {
        copy.op = Op::MOV_RR;  // MOV_RR is never re-collected (only COPY is)
    }
    output.push_back(copy);
}

void CopyEliminationSsa::emitMoveInstr(VReg src, VReg dst, bool isXmm,
                                        InstrVec& output) {
    if (dst.cls == RegCls::Mask) {   // a mask register's file is its own (KMOVQ k, k)
        output.push_back(Instr::kmovq_kk(dst, src));
        return;
    }
    Instruction instr = Instr::reg_move(dst, src, isXmm);
    // Final sequential position -- don't let a later run re-collect it.
    if (isXmm) instr.setFlag(FLAG_PM_DONE);
    output.push_back(instr);
}

