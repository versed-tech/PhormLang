#include <transphorm/cfg/analyses/memory_ssa.h>

#include <inphorm/instr_table.h>   // desc(op)/MemBasePos for #asm payload inspection

#include <transphorm/callable_registry.h>        // CallableInfo::purity -- a non-writing call is a Use
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_access.h>          // isMemLoad / isMemStore
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>        // isAggregateCopy, aggregateExtent
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>                    // kMssaPureCallUse
#include <transphorm/type_info.h>                      // collectBufferFields: a slot type's buffers

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_access.h>
#include <transphorm/cfg/cfg_debug.h>   // the MssaWalk trace
#include <transphorm/cfg/transforms/stack_staged_args.h>   // a call argument its callee never receives

#include <algorithm>
#include <atomic>                           // per-invocation trace id (see runAnalysis)
#include <climits>                          // INT_MAX: walkClobber's no-outer-phi depth
#include <cstdint>                          // UINT32_MAX: setLocExtent's bound; INT64_MAX
#include <cstdio>
#include <set>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <utility>

Flag kMssaCopyDestination{"mssa-copy-destination", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "MemorySSA: the clobber walk steps past a MEM_COPY whose destination provably misses the location queried. Default ON"};
Flag kMssaCycleThroughPhi{"mssa-cycle-through-phi", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "MemorySSA: a phi whose operands all reach a phi further up the clobber walk answers with that phi, not itself. Default ON"};

std::vector<DependencyRunner> MemorySSAAnalysis::dependencies() {
    // Dominance gives the IDF + dom tree; Reachability is its prerequisite and
    // also gates which blocks we walk. ReachingDefs (root resolution) and Escape
    // (alias proofs) are fetched lazily in runAnalysis via getResult.
    return { CFG2_ANALYSIS_DEP(DominanceAnalysis) };
}

// The clobber-all test (an opaque memory write) is InstrAccess::entersOtherCode,
// not isCallOp.
//
// A DROP IS ONE. It runs a user destructor over the object at its address -- arbitrary
// code reading and writing that object -- and at this point in the pipeline it is still
// a DROP opcode, not yet a lowered CALL. A predicate naming only CALL/CALL_INDIRECT
// would give a DROP NO MemoryAccess at all, so a loop whose only reader of a location
// is the destructor would look WRITE-ONLY to store promotion: it would sink the single
// store to the loop exit and leave every in-loop destructor reading an unwritten slot
// (`for 0..3 : i { DtorOnly t = DtorOnly{i}; }` in ctor_dtor_selftest).
//
// A DROP is excusable on the same terms as a CALL, which is why this is the right
// predicate rather than a separate blunter one: `callCanReach` bounds reach by the
// ESCAPED-SLOT set, and the escape scan below already records a DROP's address operand
// as an escape ("address used as a value"). So every slot a destructor can name is
// escaped by construction -- those stop the walk, and slots it cannot name are
// correctly walked past.
//
// A CORO_YIELD is one too: while the coroutine is suspended its resumer runs and may
// write anything it can reach. Missing it lets StoreToLoad forward a store across a
// yield, load CSE merge loads on either side of one, and LICM hoist a load out of a
// loop that yields (yield_across_selftest).

// Declared in memory_ssa.h -- see there for why only a call-like op is excusable.
bool accessIsCall(const MemoryAccess* a) {
    if (!a || !a->block || !a->block->irBlock || a->instrIndex < 0) return false;
    const auto& instrs = a->block->irBlock->instructions;
    if (static_cast<size_t>(a->instrIndex) >= instrs.size()) return false;
    return InstrAccess::entersOtherCode(instrs[a->instrIndex].op);
}

// Set `loc`'s extent from a byte count.
//
// An extent that is not a positive count `size` can hold -- a runtime-length fill
// passes 0 -- falls back to `imprecise`: "may touch any offset of this root", which
// KEEPS the base identity (a different root still proves NoAlias) while forcing
// MayAlias on every overlap question about the same one.
//
// One definition because the answer must not drift between the sites that need it.
static void setLocExtent(MemoryLocation& loc, int64_t byteCount) {
    if (byteCount < 1 || byteCount > static_cast<int64_t>(UINT32_MAX)) {
        loc.size = 0;
        loc.imprecise = true;
    } else {
        loc.size = static_cast<uint32_t>(byteCount);
    }
}

// ASM_BLOCK's inner payload can contain arbitrary memory reads/writes (e.g.
// `MOV [rcx], eax` inside a `#asm` body). The outer classification
// (isMemStoreOp / isMemLoadOp / entersOtherCode) doesn't see those because
// ASM_BLOCK carries its payload out-of-band, so ASM_BLOCK gets its own arm in
// collect(), which classifies the payload's memory effect.
static bool isAsmBlockOpaque(Op op) {
    return op == Op::ASM_BLOCK;
}

// Mark an access imprecise when it is indexed, and record the index when that is
// the ONLY reason it is imprecise. Shared by the store and load paths because
// they must agree exactly: the whole value of `loc.index` is that a store and a
// later load can be compared, and two copies of this rule would eventually
// disagree about which accesses qualify.
//
// `imprecise` is still set, so a consumer ignoring the index is unaffected; the
// index is additional information for one that asks (alias()'s MustAlias rule).
// The link `in` is in an address's derivation, or a Stop step: InstrAccess::addrStep,
// the step the MemoryLocation walk takes too, so a pointer tracked here as derived from
// a slot is one that walk resolves to the slot. The slot propagation and the escape
// classifier read the same step, so they agree on it exactly: a link tracked by one but
// not the other escapes the slot the propagation just tracked. An ADD_RR is a link only
// when `kMssaAddRrDerive` is on.
static InstrAccess::AddrStep derivationStep(const Instruction& in, const CFGBlock* b,
                                            size_t i, const ReachingDefsResult& rd) {
    static const bool addRrDerive = kMssaAddRrDerive.asBool();
    if (in.op == Op::ADD_RR && !addRrDerive) return {};
    const InstrAccess::AddrStep s = InstrAccess::addrStep(
        {&in, b, i},
        [&](VReg v, const InstrAccess::AddrDef& user) { return reachingAddrDef(v, user, rd); });
    if (s.kind != InstrAccess::AddrStep::Kind::Through &&
        s.kind != InstrAccess::AddrStep::Kind::Indexed) return {};
    return s;
}

static void noteIndexedAccess(MemoryLocation& loc, const Instruction& in,
                              const CFGBlock* b, size_t idx,
                              const ReachingDefsResult& rd) {
    const MemOperand addr = accessOperand(in);
    const RegAddr* r = std::get_if<RegAddr>(&addr);
    if (!r || r->index == NO_REG) return;         // not indexed: nothing to note
    const bool impreciseBefore = loc.imprecise;   // from resolveAddr's own trace
    loc.imprecise = true;
    if (impreciseBefore) return;                  // imprecise for another reason too
    // Canonicalized, so two accesses that reach one index value by different
    // copy paths compare equal -- the base half already traces through defs, and
    // an index that does not makes a store and the immediately following load of
    // the same element look like different locations.
    // INDEX AND SCALE TOGETHER. Strength reduction can move the element scale
    // out of the SIB byte into a `shl` feeding the index, so a store and the
    // load of the same element arrive as (off,1) and (i,4). Canonicalizing only
    // the vreg leaves those unequal and alias() answers MayAlias.
    // INDEX, SCALE AND EXTENSION SIGNATURE together, for the same reason: an
    // index reached through a widen is the same index only as one reached through
    // the SAME widen, and the signature is what lets the walk cross one at all.
    loc.index = r->index;
    loc.indexScale = r->scale;
    canonicalizeIndexScale(loc.index, loc.indexScale, loc.indexExtSig, b, idx, rd);
}

// The frame-slot escape answer runAnalysis builds (see the note there): which slot each
// derived address vreg carries, and the uses that let one out.
struct SlotEscapeRun {
    CFG& cfg;
    const ReachingDefsResult& rd;
    MemorySSAResult* result;
    const uint32_t runId;
    TypeRegistry& types;   // stackStagedArgMask: which call arguments the callee never receives
    std::unordered_map<VReg, int32_t> slotOfAddr{};   // derived vreg -> its slot
    // WHICH use escaped a slot, not merely that one did: "escaped" does not
    // distinguish a call argument from a stored address from an op this does not
    // model -- three different fixes. Keyed by slot, first reason wins.
    std::unordered_map<int32_t, std::string> escapeWhy{};
    std::vector<std::pair<const Instruction*, InstrAccess::AddrStep>> links{};
    std::unordered_map<const Instruction*, VReg> linkBase{};
    // Every phi. A PHI IS A DERIVATION STEP with several bases: its result holds whichever
    // input the edge brings, so an input that is a slot's address makes the result one
    // (two slots meeting escape both, as in a link). It is not a leak -- nothing outside the
    // function receives the value -- and the result's own uses are classified like any
    // other tracked address. An input from elsewhere does not let the slot out either: the
    // result is in `slotDerivedAddrs`, so alias() keeps an access through it MayAlias with
    // the slot (pointerMayReachSlot) unless the MemoryLocation walk resolves the phi to the
    // slot itself (resolveAddr's stepPhi, only when EVERY input is its address).
    std::vector<const Instruction*> phis{};
    // Slots seen ONLY as an sret destination so far. Promoted to
    // `result->sretOnlySlots` after the walk, minus anything that also escaped.
    std::unordered_set<int32_t> sretOnlyCandidate{};

    void markEscaped(int32_t slot, const char* why, const Instruction* in);
    void seed();
    void seedFrom(const Instruction& in);
    bool track(const Instruction& in, int32_t slot);
    void propagate();
    static bool isSretDestArg(const Instruction& in, VReg u);
    void classifyUses();
    void escapeObjectMates();
    void publish();
};

// The MemoryDefs / Uses, their phis and the rename that links them.
struct MssaBuild {
    CFG& cfg;
    const ReachingDefsResult& rd;
    const EscapeInfo& esc;
    MemorySSAResult* result;
    uint32_t nextId = 0;
    CFGBlock* entry = nullptr;
    size_t numBlocks = 0;
    BitVector defBlocks{};

    MemoryAccess* mkAccess(MemoryAccessKind kind, CFGBlock* b, int idx);
    void collect();
    void placePhis();
    void rename();
};

std::shared_ptr<const MemorySSAResult>
MemorySSAAnalysis::runAnalysis(CFG& cfg, AnalysisManager& am) {
    auto result = std::make_shared<MemorySSAResult>();

    // ONE ID PER INVOCATION, STAMPED ON EVERY TRACE THIS PASS EMITS. MemorySSA runs
    // many times per compile -- once per function, and repeatedly for the same
    // function as the pipeline re-runs LICM -- and each run builds its own escape set.
    // Without an id the lines from different runs interleave in one log and CANNOT be
    // correlated: an escape recorded by one run reads as contradicting a flag value
    // printed by another. Atomic because Loop A fans functions out across the compile
    // pool.
    static std::atomic<uint32_t> s_runSeq{0};
    const uint32_t runId = ++s_runSeq;

    // THE OBJECT LAYOUT, BEFORE ANYTHING ASKS FOR IT. `boundInObject` needs it
    // to bound an indexed access to the sub-object it indexes, and it is consumed
    // HERE -- during the SSA pipeline -- before drop elaboration, which runs later
    // and publishes it too. Idempotent, so drop elaboration's own call
    // costs nothing once this has run.
    { cfg_pass_timer::Scope _layout("MSSA::Layout");
      publishSlotLayout(cfg); }

    am.getResult<DominanceAnalysis>(cfg);           // dom tree + frontiers
    auto rdPtr = am.getResult<ReachingDefsAnalysis>(cfg);
    const ReachingDefsResult& rd = *rdPtr;
    EscapeInfo esc = am.getResult<EscapeAnalysis>(cfg);  // held for alias proofs
    result->escInfo = esc;                               // for post-build clobberFor()

    static const bool slotModRef = kMssaSlotModRef.asBool();
    result->slotModRef = slotModRef;

    // Re-key the escape answer by FRAME SLOT so `callCanReach` can separate a
    // stack object no callee can name from one whose address got out. Every
    // frame address is materialized by a slot-form lea whose result is an
    // ordinary vreg -- exactly what EscapeInfo tracks. Built once, here, because
    // several consumers want it and each would otherwise rebuild it.
    // A slot's address does not stay in the lea that made it: it is COPIED and
    // OFFSET, and it is a DERIVED vreg that reaches a call. So this tracks the
    // whole derivation and asks about every vreg in it.
    //
    // `esc.escapes(leaResult)` alone is NOT sound here: in a buffer initializer
    // the IR reads
    //     lea v37,[slot] ; mov v40,v37 ; ... ; mov v48,v40 ; call memcpy(_,v48,_)
    // and escape analysis answers NoEscape for v37 -- it does not carry the
    // address through those copies to the argument. Trusting it would delete the
    // buffer's initializing stores.
    //
    // DEFAULT IS ESCAPED. A derived vreg is only accepted when every one of its
    // uses is an address operand of a load/store or another derivation step;
    // anything else at all -- a call argument, a stored VALUE, a return, an op
    // this does not model -- escapes the slot. Soundness must not depend on
    // enumerating every leak, only on recognising the few safe uses.
    {
        cfg_pass_timer::Scope _slotEscape("MSSA::SlotEscape");
        SlotEscapeRun s{cfg, rd, result.get(), runId, am.getTypeRegistry()};
        s.seed();
        s.propagate();
        s.classifyUses();
        s.escapeObjectMates();
        s.publish();
    }

    MssaBuild m{cfg, rd, esc, result.get()};
    m.collect();
    m.placePhis();
    m.rename();

    // PHORM_MSSA_TRACE: one line per MemorySSA build (rebuild-count diagnostic;
    // the MSSA::Collect/IDF/Rename cfg_pass_timer scopes decompose the cost).
    static const bool mssaTrace = kMssaTrace.asBool();
    if (mssaTrace)
        fprintf(stderr, "[MSSA] %-32s blocks=%zu\n",
                cfg.function ? cfg.function->name.c_str() : "?", m.numBlocks);

    return result;
}

void SlotEscapeRun::markEscaped(int32_t slot, const char* why, const Instruction* in) {
            const bool firstTime = result->escapedFrameSlots.insert(slot).second;
            // REPORTED INDEPENDENTLY OF cfg-debug: the cause is the whole question when
            // a single escaped slot blocks every promotion in the loop.
            if (firstTime && kPromoteTrace)
                std::fprintf(stderr, "[promote] r%u escape slot#%d (%s): %s [fn %s]\n",
                             runId, slot, why, in ? renderInstr(*in).c_str() : "-",
                             cfg.function ? cfg.function->name.c_str() : "?");
            // THE REASON IS RECORDED UNCONDITIONALLY, not under `cfgDebugActive()`: a
            // slot that escaped with tracing off would print later as a bare "ESCAPED"
            // with no cause. The cost is one short string per ESCAPED SLOT, not per
            // instruction.
            if (escapeWhy.count(slot)) return;
            std::string s = why;
            if (in) s += ": " + renderInstr(*in);
            escapeWhy.emplace(slot, s);
}

// Every slot-form lea's result is a tracked address of its slot.
void SlotEscapeRun::seed() {
        // A stack-passed aggregate parameter's vreg is its slot's address from entry, as
        // though the LEA cc_lowering gives it later were already there.
        if (cfg.function)
            for (const auto& [v, slot] : cfg.function->stackAggParams)
                slotOfAddr[v] = static_cast<int32_t>(slot.raw);
        for (auto& b : cfg.blocks)
            if (b->reachable && b->irBlock)
                for (const Instruction& in : b->irBlock->instructions) seedFrom(in);
}

void SlotEscapeRun::seedFrom(const Instruction& in) {
            if (in.op != Op::LEA_R) return;
            const MemOperand addr = memOperand(in);
            const SlotAddr* s = std::get_if<SlotAddr>(&addr);
            if (!s) return;
            const int32_t slot = static_cast<int32_t>(s->slot.raw);
            const VReg d = InstrAccess::getDef(in);
            // A PHYSREG destination cannot be tracked and must not be trusted.
            // Its contents are rewritten all over the function and every other
            // use of that register would read as a use of this address -- the
            // map is keyed by register number, and a physreg's number says
            // nothing about what it currently holds (e.g. `slot#N via v0`, i.e.
            // RAX, on an operator[] returning a pointer).
            if (d == NO_REG || !x64::isVirtualReg(d)) {
                markEscaped(slot, "lea into a physreg", &in);
                return;
            }
            slotOfAddr[d] = slot;
}

void SlotEscapeRun::propagate() {
        // Propagate to a fixpoint through every link of an address's derivation, the
        // same links the MemoryLocation walk follows (derivationStep). An INDEXED link
        // is one: excluding `base + idx*8` would escape every slot indexed that way,
        // losing the slot outright rather than an offset.
        // An add whose pointer side is ambiguous is no link, and the classifier below
        // escapes the slot it consumes.
        for (auto& b : cfg.blocks) {
            if (!b->reachable || !b->irBlock) continue;
            const auto& ins = b->irBlock->instructions;
            for (size_t i = 0; i < ins.size(); ++i) {
                if (ins[i].op == OpRegistry::PHI) {
                    phis.push_back(&ins[i]);
                    continue;
                }
                const InstrAccess::AddrStep s = derivationStep(ins[i], b.get(), i, rd);
                if (s.kind == InstrAccess::AddrStep::Kind::Stop) continue;
                links.push_back({&ins[i], s});
                linkBase.emplace(&ins[i], s.next);
            }
        }
        { cfg_pass_timer::Scope _fixpoint("MSSA::SlotEscape.Fixpoint");
        bool grew = true;
        while (grew) {
            grew = false;
            for (const auto& [inp, st] : links) {
                auto it = slotOfAddr.find(st.next);
                if (it != slotOfAddr.end() && track(*inp, it->second)) grew = true;
            }
            for (const Instruction* phi : phis)
                for (VReg a : phi->callArgs) {
                    auto it = slotOfAddr.find(a);
                    if (it != slotOfAddr.end() && track(*phi, it->second)) grew = true;
                }
        }
        }   // MSSA::SlotEscape.Fixpoint
}

// `in`'s result is an address of `slot`, derived from one; true when that is news.
bool SlotEscapeRun::track(const Instruction& in, int32_t slot) {
    const VReg d = InstrAccess::getDef(in);
    // Same physreg rule as the seed: a derivation landing in a physical register
    // leaves the map unable to say anything about it, so the slot escapes.
    if (d == NO_REG || !x64::isVirtualReg(d)) {
        markEscaped(slot, "derived into a physreg", &in);
        return false;
    }
    auto ins = slotOfAddr.emplace(d, slot);
    if (ins.second) return true;
    if (ins.first->second != slot) {      // two slots meet
        markEscaped(slot, "two slots meet in one vreg", &in);
        markEscaped(ins.first->second, "two slots meet in one vreg", &in);
    }
    return false;
}

// True when `u` is THIS call's hidden return destination: callArgs[0] of a
// callee that returns by address -- the question IRGen itself asks when it
// inserts the pointer at the front of the args.
bool SlotEscapeRun::isSretDestArg(const Instruction& in, VReg u) {
            if (!InstrAccess::entersOtherCode(in.op)) return false;
            if (in.callArgs.empty() || in.callArgs[0] != u) return false;
            if (!in.callTarget) return false;
            TypeInfo::ConstPointer rt = in.callTarget->returnType();
            return rt && rt->returnByAddress();
}

// Classify every USE of a tracked address.
void SlotEscapeRun::classifyUses() {
        VRegList uses;
        for (auto& b : cfg.blocks) {
            if (!b->reachable || !b->irBlock) continue;
            for (size_t inIdx = 0; inIdx < b->irBlock->instructions.size(); ++inIdx) {
                const Instruction& in = b->irBlock->instructions[inIdx];
                if (in.op == OpRegistry::PHI) continue;   // a derivation step (see `phis`)
                const auto link = linkBase.find(&in);
                const VReg linkFrom = link == linkBase.end() ? NO_REG : link->second;
                const bool memOp = isMemStore(in.op) || isMemLoad(in.op);
                // A pointer to an object the call takes by value in the outgoing area: the
                // callee never receives it (stackStagedArgMask), so it is not a leak. Only
                // when EVERY position holding `u` is one; the same address also passed as an
                // ordinary argument does reach the callee.
                const uint64_t staged = isCallOp(in.op) ? stackStagedArgMask(in, types) : 0;
                auto onlyStaged = [&](VReg u) {
                    if (staged == 0) return false;
                    bool any = false;
                    for (size_t ai = 0; ai < in.callArgs.size(); ++ai) {
                        if (in.callArgs[ai] != u) continue;
                        if (((staged >> ai) & 1u) == 0) return false;
                        any = true;
                    }
                    return any;
                };
                uses.clear();
                InstrAccess::getUses(in, uses);
                for (VReg u : uses) {
                    auto it = slotOfAddr.find(u);
                    if (it == slotOfAddr.end()) continue;
                    // A load/store using it as the ADDRESS is fine; a store using
                    // it as the stored VALUE puts the address in memory. rs1 is
                    // the value operand on a store, the base is rd.
                    if (memOp && !(isMemStore(in.op) && in.rs1 == u)) continue;
                    // An AGGREGATE memory op dereferences its address operands IN
                    // PLACE: it fills or copies the bytes AT the address and never
                    // hands the address to anything that could retain it. So `rs1`
                    // (destination) and `rs2` (MEM_COPY's source) are address uses
                    // exactly as a load's base is, and neither escapes the slot. These
                    // ops answer false to every table-derived memory predicate above,
                    // so without this they fall through to the leak case.
                    // rs2 is an address only for a copy: a fill's rs2 is a count.
                    if (isAggregateMemOp(in.op) &&
                        (u == in.rs1 || (isAggregateCopy(in.op) && u == in.rs2)))
                        continue;
                    // ANY INSTRUCTION'S MEMORY BASE IS AN ADDRESS USE, not a leak, and
                    // the encoder table already says which operand that is. The two
                    // hand-written exemptions above cover loads, stores and the
                    // aggregate pseudo-ops; everything ELSE with a memory operand (a
                    // loop's own end test `cmp v69, qword [v59 + 0]`, which reads
                    // through the address and cannot retain it) is covered by asking
                    // the table rather than extending a list one opcode at a time.
                    {
                        const InstrDesc& d = desc(in.op);
                        const bool uIsBase =
                            (d.mem_base_pos == MemBasePos::Rd  && u == in.rd)  ||
                            (d.mem_base_pos == MemBasePos::Rs1 && u == in.rs1) ||
                            (d.mem_base_pos == MemBasePos::Rs2 && u == in.rs2);
                        if (uIsBase) continue;
                    }
                    if (u == linkFrom) continue;                 // the next link's base
                    // A NULL TEST IS NOT A LEAK: only the flags leave, never the address
                    // (LLVM CaptureTracking: a comparison against null does not capture).
                    // expandDropsToCalls guards every drop with `test rd, rd`; counted as a
                    // leak, every dropped local would escape through its own guard, and
                    // neither SRA nor DSE could touch a temporary a spliced destructor made dead.
                    if ((in.op == Op::TEST_RR && in.rs1 == u && in.rs2 == u) ||
                        (in.op == Op::CMP_RI && in.rs1 == u && in.imm == 0)) continue;
                    // A HIDDEN RETURN DESTINATION IS A WRITE, NOT A LEAK. IRGen puts
                    // the destination address at callArgs[0] for a callee returning
                    // more than 8 bytes (irgen_exprs.cpp, `args.insert(args.begin(),
                    // hiddenRetPtrReg)`). The callee writes the return value through
                    // it and cannot retain it -- it is compiler-generated and not a
                    // named parameter -- so this use makes the slot writable by THIS
                    // call and invisible to every other one. Recorded rather than
                    // escaped; if the slot has any other leaking use, the ordinary
                    // path below still escapes it and this record is then ignored.
                    if (isSretDestArg(in, u)) {
                        result->sretWriters[it->second].insert(
                            MemorySSAResult::key(b.get(), static_cast<int>(inIdx)));
                        sretOnlyCandidate.insert(it->second);
                        continue;
                    }
                    if (onlyStaged(u)) continue;
                    markEscaped(it->second, "address used as a value", &in);
                }
                // Call arguments are not always in getUses post-lowering.
                for (VReg a : in.callArgs) {
                    auto it = slotOfAddr.find(a);
                    if (it == slotOfAddr.end()) continue;
                    // Same exemption as above, and it has to be repeated here rather
                    // than fall through: this loop is the one that fires when the
                    // address reaches the call only through `callArgs`, and escaping
                    // the slot here would undo the record made above.
                    if (isSretDestArg(in, a)) {
                        result->sretWriters[it->second].insert(
                            MemorySSAResult::key(b.get(), static_cast<int>(inIdx)));
                        sretOnlyCandidate.insert(it->second);
                        continue;
                    }
                    if (onlyStaged(a)) continue;
                    markEscaped(it->second, "passed as a call argument", &in);
                }
            }
        }
}

        // ESCAPE IS A PROPERTY OF THE STACK OBJECT, not of one slot id. A `Local` id is a
        // byte address, so one object is reached through several ids -- `lea` of a
        // DirEntry for the copy constructor's hidden pointer, `lea` of its `name` field
        // for the inlined destructor -- and the escape walk above marks only the id whose
        // address left. SRA would then see a 32-byte MEM_ZERO as the only write to the
        // `name` id, rewrite the spliced destructor's heap-pointer load to zero, and leak
        // the string the copy constructor stored there (specstore_selftest). So every
        // other Local id inside an object holding an escaped -- or sret-written, whose
        // writers are keyed by id too -- id escapes as well. Objects come from the
        // published STACK_ALLOC layout.
void SlotEscapeRun::escapeObjectMates() {
        if (cfg.function && !cfg.function->slotLayout.empty()) {
            auto byteOf = [](int32_t id) {
                MemoryLocation L;
                L.frameSlot = id;
                return comparisonOffset(L);
            };
            auto isLocal = [](int32_t id) {
                MemoryLocation L;
                L.frameSlot = id;
                return isLocalSlot(L);
            };
            std::vector<std::pair<int64_t, int64_t>> objects;   // [begin, end)
            for (const auto& [off, t] : cfg.function->slotLayout)
                if (t && t->size > 0) objects.push_back({off, off + static_cast<int64_t>(t->size)});
            // The FIRST object containing an id's byte. Disjoint objects (the normal
            // layout) hold each byte in at most one, so a binary search over the objects
            // sorted by start finds it; overlapping ones keep the linear scan.
            std::vector<size_t> byBegin(objects.size());
            for (size_t k = 0; k < byBegin.size(); ++k) byBegin[k] = k;
            std::sort(byBegin.begin(), byBegin.end(),
                      [&](size_t x, size_t y) { return objects[x].first < objects[y].first; });
            bool disjoint = true;
            for (size_t k = 0; k + 1 < byBegin.size(); ++k)
                if (objects[byBegin[k]].second > objects[byBegin[k + 1]].first) disjoint = false;
            auto objectOf = [&](int32_t id) -> int {
                const int64_t byte = byteOf(id);
                if (!disjoint) {
                    for (size_t k = 0; k < objects.size(); ++k)
                        if (byte >= objects[k].first && byte < objects[k].second) return static_cast<int>(k);
                    return -1;
                }
                auto at = std::upper_bound(byBegin.begin(), byBegin.end(), byte,
                    [&](int64_t b, size_t k) { return b < objects[k].first; });
                if (at == byBegin.begin()) return -1;
                const size_t k = *(at - 1);
                return byte < objects[k].second ? static_cast<int>(k) : -1;
            };
            std::set<int32_t> ids;   // every Local id the function names
            for (const auto& kv : slotOfAddr) if (isLocal(kv.second)) ids.insert(kv.second);
            for (auto& b : cfg.blocks) {
                if (!b->reachable || !b->irBlock) continue;
                for (const Instruction& in : b->irBlock->instructions) {
                    if (!hasMemOperand(in.op)) continue;
                    const MemOperand addr = memOperand(in);
                    if (const SlotAddr* s = std::get_if<SlotAddr>(&addr)) {
                        const int32_t id = static_cast<int32_t>(s->slot.raw);
                        if (isLocal(id)) ids.insert(id);
                    }
                }
            }
            std::vector<int32_t> roots;
            for (int32_t s : result->escapedFrameSlots) if (isLocal(s)) roots.push_back(s);
            for (int32_t s : sretOnlyCandidate) if (isLocal(s)) roots.push_back(s);
            // Each id's object ONCE, grouped. objectOf(id) for every (root, id) pair
            // would be roots x ids x objects, all three growing with the function:
            // cubic. Lists keep `ids` order, so the marks land in `ids` order.
            std::unordered_map<int, std::vector<int32_t>> idsOfObject;
            for (int32_t id : ids) {
                const int obj = objectOf(id);
                if (obj >= 0) idsOfObject[obj].push_back(id);
            }
            for (int32_t root : roots) {
                const int obj = objectOf(root);
                if (obj < 0) continue;
                auto members = idsOfObject.find(obj);
                if (members == idsOfObject.end()) continue;
                for (int32_t id : members->second)
                    if (id != root)
                        markEscaped(id, "shares a stack object with an escaped or sret slot", nullptr);
            }
        }
}

void SlotEscapeRun::publish() {
        // A slot is sret-only when it was seen as a hidden return destination and
        // never escaped by anything else. The subtraction is the load-bearing part:
        // an iterator that is BOTH written by `begin()` and passed to some other
        // function stays escaped, and its sret record is then never consulted.
        // CACHED-AT-FIRST-CALL vs READ-NOW. A `static const bool` initialises on the
        // first execution of this function, and if that happens before the flag
        // registry has taken its env/CLI values the process caches the wrong answer
        // for its whole life -- a default-ON flag that is silently off everywhere,
        // which no flag listing can reveal because `--list-flags-hidden` prints the
        // REGISTRY, not what this pass actually bound. Trace both so the two can be
        // compared rather than assumed equal.
        static const bool sretPrecise = kMssaSretDest.asBool();
        // PER CALL, not once per process. A one-shot report answers for whichever
        // invocation reached it first, which need not be the one whose result is being
        // investigated.
        if (kPromoteTrace)
            std::fprintf(stderr,
                "[promote] r%u sret branch %s: sretPrecise=%d read-now=%d candidates=%zu\n",
                runId, cfg.function ? cfg.function->name.c_str() : "?",
                sretPrecise ? 1 : 0, kMssaSretDest.asBool() ? 1 : 0,
                sretOnlyCandidate.size());
        // BRACES ARE LOAD-BEARING HERE. Without them the `else` binds to the INNER
        // `if (!count(s))` -- the innermost unmatched `if` -- not to `if (sretPrecise)`:
        // for each candidate, if it is not already escaped record it as sret-only,
        // OTHERWISE escape EVERY candidate. One candidate that escaped for an unrelated
        // reason would drag all the others out with it, silently defeating
        // `mssa-sret-dest` in precisely the functions it exists for.
        if (sretPrecise) {
            for (int32_t s : sretOnlyCandidate)
                if (!result->escapedFrameSlots.count(s)) result->sretOnlySlots.insert(s);
        } else
            for (int32_t s : sretOnlyCandidate)
                // THROUGH `markEscaped`, NOT a bare insert, so every member of the set
                // has a recorded reason: a set whose membership has an unexplainable
                // subset cannot answer "why does this slot escape", which is the ONE
                // question every consumer of it eventually asks.
                markEscaped(s, "sret destination, with mssa-sret-dest off", nullptr);

        // PUBLISH INTO `escInfo`, which is the object `alias()` actually receives.
        // MemorySSA's own clobber walk passes `&escInfo` and LICM's store promotion
        // reads `mssa.escInfo`, so this assignment is what lets a pointer-vs-local
        // proof use the slot set at all -- held only on the result, it would be
        // invisible to every alias query. Done AFTER the sret adjustment above so the
        // published set is the final one.
        // WHAT IS ACTUALLY PUBLISHED, counted at the publish rather than inferred from
        // the marking trace: this is what tells "marked and published" apart from
        // "published without being marked".
        if (kPromoteTrace)
            std::fprintf(stderr, "[promote] r%u publish %s: %zu escaped, %zu sret-only\n",
                         runId, cfg.function ? cfg.function->name.c_str() : "?",
                         result->escapedFrameSlots.size(), result->sretOnlySlots.size());
        result->escInfo.escapedFrameSlots = result->escapedFrameSlots;
        // THE SRET SET TRAVELS WITH IT. `alias()` gets an `EscapeInfo*` and nothing
        // else, so a rule that must distinguish "no pointer can name this slot" from
        // "only the sret call writes it" cannot do so unless this is published too.
        // Assigned after the sret adjustment above, so it is the final set.
        result->escInfo.sretOnlySlots = result->sretOnlySlots;
        result->escInfo.slotDerivedAddrs = slotOfAddr;
        result->escInfo.haveFrameSlotInfo = true;

        // Which slots are callee-visible. A silent set here is indistinguishable
        // from an empty one, and a slot wrongly kept local is a miscompile.
        if (cfgDebugActive())
            for (const auto& kv : slotOfAddr) {
                const bool escaped = result->escapedFrameSlots.count(kv.second) != 0;
                auto wit = escapeWhy.find(kv.second);
                const bool haveWhy = escaped && wit != escapeWhy.end();
                CFG_DEBUG_PRINT("MSSA-slot", "%s slot#%d via v%d -> %s%s%s\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    (int)kv.second, (int)kv.first.num(),
                    escaped ? "ESCAPED" : "local",
                    haveWhy ? " -- " : "",
                    haveWhy ? wit->second.c_str() : "");
            }
}

MemoryAccess* MssaBuild::mkAccess(MemoryAccessKind kind, CFGBlock* b, int idx) {
        auto node = std::make_unique<MemoryAccess>();
        node->kind = kind; node->id = nextId++; node->block = b; node->instrIndex = idx;
        MemoryAccess* raw = node.get();
        result->accesses.push_back(std::move(node));
        return raw;
}

void MssaBuild::collect() {
    // LiveOnEntry: the synthetic root memory state.
    entry = cfg.blocks.empty() ? nullptr : cfg.blocks.front().get();
    result->liveOnEntry = mkAccess(MemoryAccessKind::LiveOnEntry, entry, -1);

    // -- Step 1: one MemoryDef/Use per memory-touching instruction + def-blocks.
    numBlocks = cfg.blocks.size();
    defBlocks = BitVector(numBlocks);
    { cfg_pass_timer::Scope _collect("MSSA::Collect");
    for (const auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (!b->reachable || !b->irBlock) continue;
        int idx = 0;
        for (const Instruction& in : b->irBlock->instructions) {
            MemoryAccess* acc = nullptr;
            if (isMemStore(in.op)) {
                // STORE-SHAPED IS NOT "WRITES". `isMemStore` is a SHAPE test --
                // it asks only whether the base sits in `rd` -- and CMP_MR /
                // BT_MR put it there while writing nothing but FLAGS. Such an
                // instruction READS the location, so it is a Use, by exactly the
                // reasoning the readonly-call arm below applies to a pure call.
                //
                // Two consumers go wrong if this is a Def. DSE treats a MustAlias
                // Def as an overwrite, so `*p = x; ... cmp [p], y` could delete the
                // very store the compare reads. StoreToLoad takes the clobber's rs1
                // as "the stored value", which on a CMP_MR is the OTHER compare
                // operand: in `_qsort` it would forward the PIVOT in place of
                // `a[j]`, and the Lomuto swap would write the pivot over an element.
                //
                // `isNoDef` is the existing predicate for this (ssa_pipeline.cpp
                // already pairs the two), and the per-op `is_no_def` column in
                // kInstrTable is its authority, so nothing here enumerates
                // opcodes and a future flag-only memory op is classified right
                // by construction.
                const bool writesMem = writesMemory(in.op);
                acc = mkAccess(writesMem ? MemoryAccessKind::Def
                                         : MemoryAccessKind::Use, b, idx);
                acc->loc = accessLoc(in, b, idx, rd, cfg.function, in.size);
                if (writesMem) defBlocks.set(b->id);
            } else if (InstrAccess::entersOtherCode(in.op)) {
                // A call that cannot WRITE memory is a Use, not a Def. This is
                // the classification LLVM's MemorySSA makes from
                // AA.getModRefInfo, where a readonly call becomes a MemoryUse
                // rather than a MemoryDef, and it is what makes any query about
                // memory across a call meaningful: with every call an opaque
                // clobber-all, a pure call clobbers ITSELF, and no load can be
                // hoisted past a call either.
                //
                // The location stays wildcard in both cases -- purity says the
                // callee writes nothing, not what it reads.
                static const bool pureCallsAreUses = kMssaPureCallUse.asBool();
                const bool writesMemory =
                    !pureCallsAreUses || !in.callTarget ||
                    in.callTarget->purity == CallableInfo::Purity::NEITHER;
                // A callee of this function's own module whose purity inferPurity has not
                // published yet reads NEITHER. An import's facts are final before any
                // backend starts (from its image, or ModuleLoader::applyImportedFacts), and
                // an import never has `purityComputed` set, so it is not asked here.
                static const bool purityReport = kPurityReport.asBool();
                if (purityReport && in.callTarget && !in.callTarget->purityComputed &&
                    cfg.function && cfg.function->callable &&
                    in.callTarget->module == cfg.function->callable->module)
                    std::fprintf(stderr, "[mssa-unpublished] %s calls %s.%s\n",
                                 cfg.function ? cfg.function->name.c_str() : "?",
                                 in.callTarget->module.c_str(), in.callTarget->mangledName.c_str());
                acc = mkAccess(writesMemory ? MemoryAccessKind::Def
                                            : MemoryAccessKind::Use, b, idx);
                acc->loc.wildcard = true;
                if (writesMemory) defBlocks.set(b->id);
            } else if (isAsmBlockOpaque(in.op)) {
                // Classify the block's memory effect. Payload
                // mnemonics tell us what memory access shape the inner
                // instructions actually have -- a register-only block
                // (every existing math_fast / regex_native consumer)
                // produces zero MemoryAccess entries, freeing DSE / Load-
                // CSE / MSSA to reorder around it. A payload with any
                // store-form mnemonic gets a Def ; load-only gets a Use.
                // Precision comes from user-declared memread / memwrite
                // ranges -- analysis alone can't reach IR-level vregs
                // from the payload's phys-reg operands, so those cases
                // fall back to wildcard on the Def / Use loc.
                Function* fn = cfg.function;
                const AsmBlockPayload* pl = fn ? fn->asmPayloadOf(in) : nullptr;
                // `clobber(memory)` -- an ordered atomic -- reads and writes everything, which
                // the arm below makes a wildcard Def: no access moves, merges or forwards
                // across it, whatever the body's own access is.
                const bool everything = pl && pl->clobbersMemory;
                bool hasWrite = everything || (pl && !pl->memWriteRanges.empty());
                bool hasRead  = everything || (pl && !pl->memReadRanges.empty());
                if (pl && !hasWrite && !hasRead) {
                    // Derive from the payload's mnemonic shapes. `mem_base_pos`
                    // is set on the per-row InstrDesc : Rd on stores, Rs1 on
                    // loads + LEA, Rs2 on ARITH_RM (load-fused). LEA doesn't
                    // touch memory ; strip it out. ASM_LABEL_DEF and other
                    // pseudo-ops carry MemBasePos::None so drop through.
                    for (const auto& insn : pl->instructions) {
                        const InstrDesc& d = desc(insn.op);
                        if (insn.op == Op::LEA_R) continue;
                        if (d.mem_base_pos == MemBasePos::Rd)          hasWrite = true;
                        else if (d.mem_base_pos == MemBasePos::Rs1 ||
                                 d.mem_base_pos == MemBasePos::Rs2)    hasRead  = true;
                    }
                }
                if (hasWrite) {
                    acc = mkAccess(MemoryAccessKind::Def, b, idx);
                    if (pl && pl->memWriteRanges.size() == 1 && !hasRead) {
                        const auto& r = pl->memWriteRanges[0];
                        acc->loc = rangeLoc(cfg.function->regOf(VRegId{static_cast<uint32_t>(r.baseVreg)}), b, idx, rd,
                                            r.byteCount, cfg.function);
                    } else {
                        acc->loc.wildcard = true;
                    }
                    defBlocks.set(b->id);
                } else if (hasRead) {
                    acc = mkAccess(MemoryAccessKind::Use, b, idx);
                    if (pl && pl->memReadRanges.size() == 1) {
                        const auto& r = pl->memReadRanges[0];
                        acc->loc = rangeLoc(cfg.function->regOf(VRegId{static_cast<uint32_t>(r.baseVreg)}), b, idx, rd,
                                            r.byteCount, cfg.function);
                    } else {
                        acc->loc.wildcard = true;
                    }
                }
                // else : payload does no memory access -- emit no MemoryAccess.
            } else if (isAggregateMemOp(in.op)) {
                // AGGREGATE memory ops. MEM_COPY both WRITES its destination and
                // READS its source; MEM_ZERO writes its destination. Neither is
                // an `isMemStore` opcode -- they are runtime-registered
                // OpRegistry ops -- so without this branch they would match NO
                // case here, produce no MemoryAccess at all, and every consumer
                // would walk straight past them.
                //
                // That is unsound rather than merely imprecise: DSE skips any
                // instruction with no access (`if (!acc) continue;`), so a
                // MEM_COPY reading a buffer would not keep that buffer's stores
                // alive -- `A[0] = 10` between `B = A` and a later `A[0] = 0`
                // would be deleted (buffers_selftest).
                //
                // Precision is taken one op at a time rather than for the pair,
                // because only ONE of them is safe in a single-location access node.
                acc = mkAccess(MemoryAccessKind::Def, b, idx);
                if (isAggregateFill(in.op)) {
                    // MEM_ZERO WRITES ITS DESTINATION AND READS NOTHING, so one
                    // access node describes it completely and there is no second
                    // location to lose. `rs1` is that destination;
                    // resolveAccessAddr handles both stack address spellings.
                    //
                    // An exact byte range of the slot, so a store to a different
                    // slot or to bytes outside it proves NoAlias, and SRA can show
                    // the fill covers each partition it promotes.
                    // The WIDTH is `in.imm`, not the opcode's size field: an
                    // aggregate fill/copy is wider than the opcode's field encodes.
                    // MEM_FILL is the same access with a RUNTIME extent (its count is
                    // a register), so it has no width and is always imprecise.
                    acc->loc = accessLoc(in, b, idx, rd, cfg.function, aggregateExtent(in));
                } else {
                    // MEM_COPY STAYS WILDCARD. It writes `rs1` and READS `rs2`,
                    // and one access node carries one location, so naming only the
                    // destination would hide the source read and let DSE delete a
                    // store the copy reads -- exactly the hazard above. The `#asm`
                    // arm makes the same call for the same reason: a payload that
                    // both reads and writes falls back to wildcard.
                    acc->loc.wildcard = true;
                    // What it WRITES is still exact, and that is the only question
                    // the clobber walk asks of a Def (walkClobber). MEM_COPY_N's
                    // extent is a register: its write is imprecise on the same root.
                    acc->writeLoc = accessLoc(in, b, idx, rd, cfg.function, aggregateExtent(in));
                    acc->hasWriteLoc = true;
                }
                defBlocks.set(b->id);
            } else if (isMemLoad(in.op)) {
                acc = mkAccess(MemoryAccessKind::Use, b, idx);
                acc->loc = accessLoc(in, b, idx, rd, cfg.function, in.size);
            } else if (accessesMemory(in.op)) {
                // The rs2-base family (ARITH_RM, `rd = rs1 OP [mem]`, and the fused SSE
                // loads): a READ that neither shape test above sees. With no access a
                // store it reads is dead to DSE -- unreachable while DSE runs before
                // foldLoadIntoAlu creates these forms, unsound the moment one runs after.
                acc = mkAccess(MemoryAccessKind::Use, b, idx);
                acc->loc = accessLoc(in, b, idx, rd, cfg.function, in.size);
            }
            if (acc) result->instrToAccess[MemorySSAResult::key(b, idx)] = acc;
            ++idx;
        }
    }
    }  // end MSSA::Collect
}

// -- Step 2: place MemoryPhis at the IDF of the def-blocks.
void MssaBuild::placePhis() {
    BitVector phiBlocks = [&]{ cfg_pass_timer::Scope _idf("MSSA::IDF");
        return DominanceAnalysis::iteratedDominanceFrontier(cfg, defBlocks); }();
    for (const auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (!b->reachable || !phiBlocks.test(b->id)) continue;
        MemoryAccess* phi = mkAccess(MemoryAccessKind::Phi, b, -1);
        phi->phiOperands.assign(b->predecessors.size(), nullptr);
        result->blockPhi[b->id] = phi;
    }
}

// -- Step 3: Cytron dominator-tree rename, threading the single current
// memory state. Explicit stack (deep dom trees would overflow recursion).
// currentDef is passed per dom-tree edge -- no per-variable stack needed in
// the single-partition model.
void MssaBuild::rename() {
    std::vector<std::vector<CFGBlock*>> domChildren(numBlocks);
    for (const auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (b->idom) domChildren[b->idom->id].push_back(b);
    }


    struct Frame { CFGBlock* block; MemoryAccess* incoming; };
    { cfg_pass_timer::Scope _rename("MSSA::Rename");
    std::vector<Frame> stack;
    if (entry) stack.push_back({ entry, result->liveOnEntry });
    while (!stack.empty()) {
        Frame f = stack.back(); stack.pop_back();
        CFGBlock* b = f.block;
        MemoryAccess* cur = f.incoming;
        if (MemoryAccess* phi = result->phiFor(b)) cur = phi;

        if (b->reachable && b->irBlock) {
            int idx = 0;
            for (const Instruction& in : b->irBlock->instructions) {
                (void)in;
                if (MemoryAccess* acc = result->accessFor(b, idx)) {
                    if (acc->kind == MemoryAccessKind::Use) {
                        acc->definingAccess = MemorySSAResult::refineUse(cur, acc->loc, &esc);
                    } else if (acc->kind == MemoryAccessKind::Def) {
                        acc->linkDef(cur);
                        cur = acc;                // this def is now the live state
                    }
                }
                ++idx;
            }
        }

        // Fill each CFG successor's MemoryPhi operand for the edge from `b`.
        for (CFGBlock* s : b->successors) {
            MemoryAccess* phi = result->phiFor(s);
            if (!phi) continue;
            for (size_t p = 0; p < s->predecessors.size(); ++p) {
                if (s->predecessors[p] == b) { phi->phiOperands[p] = cur; break; }
            }
        }

        for (CFGBlock* c : domChildren[b->id]) stack.push_back({ c, cur });
    }
    }  // end MSSA::Rename
}

static std::string mssaAccessStr(const MemoryAccess* a);

MemoryAccess* MemorySSAResult::refineUse(MemoryAccess* cur, const MemoryLocation& useLoc,
                                         const EscapeInfo* esc) {
    const StackSpan span = stackSpanOf(useLoc);
    auto walk = [&](MemoryAccess* at, bool skips) {
        int steps = 0;
        while (at && at->kind == MemoryAccessKind::Def) {
            ++steps;
            if (skips && at->skipWrites.misses(span)) { at = at->skip; continue; }
            if (alias(useLoc, at->loc, esc) != AliasResult::NoAlias) break;
            at = at->definingAccess;  // this def can't be the source; skip up
        }
        if (skips && steps > 1000)
            CFG_DEBUG_PRINT("MssaWalk", "a read of %s took %d steps\n", describeMemoryLocation(useLoc).c_str(), steps);
        return at;
    };
    MemoryAccess* const def = walk(cur, true);
    static const bool verify = kVerify.asBool();
    if (verify && walk(cur, false) != def)
        throw std::logic_error("MemorySSA: the skip walk for " + describeMemoryLocation(useLoc) +
                               " stopped at " + mssaAccessStr(def) + ", not the nearest clobber");
    return def;
}

StackSpan stackSpanOf(const MemoryLocation& L) {
    StackSpan s;
    uint32_t n = 0;
    if (L.frameSlot < 0 || !boundedSpan(L, s.lo, n)) return s;
    s.known = true;
    s.base = memoryBaseClass(L);
    s.hi = s.lo + n;
    return s;
}

void StackWrites::add(const StackSpan& s) {
    if (opaque) return;
    if (!s.known) { opaque = true; return; }
    // Into the nearest part of its object when it touches one or none is free, else its own.
    StackSpan* near = nullptr;
    int64_t gap = INT64_MAX;
    for (int i = 0; i < n; ++i) {
        if (!(parts[i].base == s.base)) continue;
        const int64_t g = std::max({int64_t{0}, s.lo - parts[i].hi, parts[i].lo - s.hi});
        if (g < gap) { gap = g; near = &parts[i]; }
    }
    if (near && (gap == 0 || n == kParts)) {
        near->lo = std::min(near->lo, s.lo);
        near->hi = std::max(near->hi, s.hi);
    } else if (n < kParts) {
        parts[n++] = s;
    } else {
        opaque = true;
    }
}

void StackWrites::add(const StackWrites& o) {
    if (o.opaque) opaque = true;
    for (int i = 0; i < o.n && !opaque; ++i) add(o.parts[i]);
}

bool StackWrites::misses(const StackSpan& s) const {
    if (opaque || n == 0 || !s.known) return false;
    for (int i = 0; i < n; ++i)
        if (parts[i].base == s.base && parts[i].lo < s.hi && s.lo < parts[i].hi) return false;
    return true;
}

void MemoryAccess::linkDef(MemoryAccess* defining) {
    definingAccess = defining;
    skipWrites.add(stackSpanOf(loc));
    skip = defining;
    chainDepth = defining->chainDepth + 1;   // a phi or the entry state, where a chain starts, is at 0
    if (defining->kind != MemoryAccessKind::Def) return;
    const MemoryAccess* mid = defining->skip;
    if (mid->kind != MemoryAccessKind::Def) return;
    if (defining->chainDepth - mid->chainDepth != mid->chainDepth - mid->skip->chainDepth) return;
    skip = mid->skip;
    skipWrites.add(defining->skipWrites);
    skipWrites.add(mid->skipWrites);
}

bool MemorySSAResult::applyHoist(const HoistEdit& e) {
    const size_t numInserted = e.inserted.size();
    if (!e.preheader || numInserted == 0)
        throw std::logic_error("MemorySSAResult::applyHoist: an edit with no preheader or no instructions");

    // Expressible? Only a moved Use whose address is unchanged, and instructions
    // that touch no memory at all.
    for (const HoistEdit::Item& it : e.inserted) {
        const MemoryAccess* a = accessFor(it.block, static_cast<int>(it.index));
        if (!a) continue;
        if (it.isClone || a->kind != MemoryAccessKind::Use || it.operandsRenamed) return false;
        if (it.block == e.preheader)
            throw std::logic_error("MemorySSAResult::applyHoist: a hoist out of its own preheader");
    }

    // The memory state live at preheader[insertPos], in the pre-edit numbering: the
    // block's last Def above that point, else its phi, else the state leaving its
    // immediate dominator (a block with no phi inherits exactly that).
    std::unordered_map<size_t, MemoryAccess*> lastDef;   // block id -> its last Def
    MemoryAccess* reach = nullptr;
    for (const auto& up : accesses) {
        MemoryAccess* a = up.get();
        if (a->kind != MemoryAccessKind::Def) continue;
        MemoryAccess*& last = lastDef[a->block->id];
        if (!last || last->instrIndex < a->instrIndex) last = a;
        if (a->block == e.preheader && a->instrIndex < static_cast<int>(e.insertPos) &&
            (!reach || reach->instrIndex < a->instrIndex))
            reach = a;
    }
    if (!reach) reach = phiFor(e.preheader);
    for (CFGBlock* b = e.preheader->idom; !reach && b; b = b->idom) {
        auto d = lastDef.find(b->id);
        reach = (d != lastDef.end()) ? d->second : phiFor(b);
    }
    if (!reach) reach = liveOnEntry;

    // Link each moved Use BEFORE renumbering anything: the walk's alias proofs
    // compare allocSite keys, which must all be in one numbering. The builder links
    // with the escape result before the frame-slot sets are published into
    // `escInfo`, so the walk runs with them withheld (both readers of those sets
    // answer "may escape" without haveFrameSlotInfo).
    std::unordered_map<uint64_t, size_t> movedTo;          // pre-edit key -> preheader index
    std::unordered_map<size_t, std::vector<size_t>> erased; // block id -> erased indices
    for (size_t j = 0; j < numInserted; ++j) {
        const HoistEdit::Item& it = e.inserted[j];
        if (it.isClone) continue;
        erased[it.block->id].push_back(it.index);
        movedTo[instrKey(it.block, it.index)] = e.insertPos + j;
    }
    for (auto& [bid, v] : erased) std::sort(v.begin(), v.end());
    {
        const bool published = escInfo.haveFrameSlotInfo;
        escInfo.haveFrameSlotInfo = false;
        for (const auto& [k, idx] : movedTo) {
            auto f = instrToAccess.find(k);
            if (f == instrToAccess.end()) continue;
            f->second->definingAccess = refineUse(reach, f->second->loc, &escInfo);
        }
        escInfo.haveFrameSlotInfo = published;
    }

    // Renumber a position that did not move: the preheader gained `numInserted`
    // instructions at insertPos, and each source block lost its moved originals.
    auto renumber = [&](uint64_t k) -> uint64_t {
        const size_t bid = static_cast<size_t>(k >> 32);
        const size_t idx = static_cast<uint32_t>(k);
        if (bid == e.preheader->id) return idx >= e.insertPos ? k + numInserted : k;
        auto er = erased.find(bid);
        if (er == erased.end()) return k;
        return k - static_cast<uint64_t>(
            std::lower_bound(er->second.begin(), er->second.end(), idx) - er->second.begin());
    };

    std::unordered_map<uint64_t, MemoryAccess*> rekeyed;
    rekeyed.reserve(instrToAccess.size());
    for (const auto& [k, a] : instrToAccess) {
        auto mv = movedTo.find(k);
        if (mv != movedTo.end()) {
            a->block = e.preheader;
            a->instrIndex = static_cast<int>(mv->second);
        } else {
            a->instrIndex = static_cast<int>(static_cast<uint32_t>(renumber(k)));
        }
        rekeyed.emplace(key(a->block, a->instrIndex), a);
    }
    instrToAccess.swap(rekeyed);
    // An allocation site is a CALL, a Def, so it never moves; it can only shift.
    for (const auto& up : accesses) {
        if (up->loc.allocSite != kNoAllocSite) up->loc.allocSite = renumber(up->loc.allocSite);
        if (up->hasWriteLoc && up->writeLoc.allocSite != kNoAllocSite)
            up->writeLoc.allocSite = renumber(up->writeLoc.allocSite);
    }
    for (auto& [slot, writers] : sretWriters) {
        std::unordered_set<uint64_t> shifted;
        for (uint64_t w : writers) shifted.insert(renumber(w));
        writers.swap(shifted);
    }
    return true;
}

MemorySSAResult& updatableMemorySSA(const std::shared_ptr<const MemorySSAResult>& cached) {
    if (!cached) throw std::logic_error("updatableMemorySSA: no cached MemorySSA");
    // Built by make_shared<MemorySSAResult> (non-const) and only cached behind a const
    // pointer, so writing through it is defined.
    return *std::const_pointer_cast<MemorySSAResult>(cached);
}

// One line per access, keyed by position rather than by pointer or id, so two
// independently built graphs of the same IR print identically.
static std::string describeAccessRef(const MemoryAccess* a) {
    if (!a) return "null";
    switch (a->kind) {
        case MemoryAccessKind::LiveOnEntry: return "LOE";
        case MemoryAccessKind::Phi: return "phi@b" + std::to_string(a->block->id);
        case MemoryAccessKind::Def:
        case MemoryAccessKind::Use:
            return std::string(a->kind == MemoryAccessKind::Def ? "D@b" : "U@b") +
                   std::to_string(a->block->id) + "[" + std::to_string(a->instrIndex) + "]";
    }
    throw std::logic_error("describeAccessRef: unknown MemoryAccessKind");
}

// One access as the canonical form prints it: its link and its whole location.
// Every field of a location, for canonicalAccessLine.
static std::string canonicalLoc(const MemoryLocation& L) {
    return "{root=" + std::to_string(L.root.num()) + " off=" + std::to_string(L.offset) +
        " size=" + std::to_string(L.size) + " imp=" + std::to_string(L.imprecise) +
        " wild=" + std::to_string(L.wildcard) + " alloc=" + std::to_string(L.allocSite) +
        " from=" + std::to_string(L.loadedFromRoot.num()) + "+" + std::to_string(L.loadedFromOffset) +
        " max=" + std::to_string(L.maxSize) + " obj=" + std::to_string(L.objectSize) +
        " idx=" + std::to_string(L.index.num()) + "*" +
        std::to_string(L.indexScale) + "/" + std::to_string(L.indexExtSig) +
        " slot=" + std::to_string(L.frameSlot) + "}";
}

static std::string canonicalAccessLine(const MemorySSAResult& r, const MemoryAccess* a) {
    std::string s = describeAccessRef(a) + " <- " + describeAccessRef(a->definingAccess) +
        " loc" + canonicalLoc(a->loc);
    if (a->hasWriteLoc) s += " write" + canonicalLoc(a->writeLoc);
    for (const MemoryAccess* op : a->phiOperands) s += " op=" + describeAccessRef(op);
    if (a->kind == MemoryAccessKind::Def || a->kind == MemoryAccessKind::Use) {
        if (r.accessFor(a->block, a->instrIndex) != a) s += " NOT-INDEXED";
    }
    return s;
}

static std::vector<std::string> canonicalMemorySSA(const MemorySSAResult& r) {
    std::vector<std::string> lines;
    for (const auto& up : r.accesses) lines.push_back(canonicalAccessLine(r, up.get()));
    for (const auto& [slot, writers] : r.sretWriters) {
        std::vector<uint64_t> w(writers.begin(), writers.end());
        std::sort(w.begin(), w.end());
        std::string s = "sret slot " + std::to_string(slot) + ":";
        for (uint64_t k : w) s += " " + std::to_string(k);
        lines.push_back(std::move(s));
    }
    std::sort(lines.begin(), lines.end());
    return lines;
}

// The reaching-definition chain of `index` -- the index the access's location recorded,
// which the address walk may have found through the base -- from the access (b, i), as
// canonicalizeIndexScale walks it over `rd`: each link's position and instruction,
// HOISTED where `hoisted` holds it, and every reaching def where the walk stops at a merge.
static std::string describeIndexChain(const CFGBlock* b, size_t i, VReg index,
                                      const ReachingDefsResult& rd,
                                      const std::unordered_set<uint64_t>& hoisted) {
    if (index == NO_REG) return " (no index)";
    std::string s;
    VReg v = index;
    const CFGBlock* ub = b;
    size_t ui = i;
    for (int step = 0; step < 8 && v != NO_REG; ++step) {
        const std::vector<const Definition*> defs = rd.getDefsReachingUse(ub, ui, v);
        s += " v" + std::to_string(v.num()) + " <-";
        if (defs.empty()) { s += " none"; break; }
        if (defs.size() > 1 || defs[0]->isEntryDef()) {
            for (const Definition* d : defs)
                s += d->isEntryDef() ? std::string(" entry")
                                     : " " + blockId(d->block) + "[" + std::to_string(d->instrIndex) + "]";
            if (defs.size() > 1) s += " (merged: the walk stops)";
            break;
        }
        const Definition* d = defs[0];
        const Instruction& di = d->block->irBlock->instructions[d->instrIndex];
        s += " " + blockId(d->block) + "[" + std::to_string(d->instrIndex) + "]" +
             (hoisted.count(instrKey(d->block, d->instrIndex)) ? " HOISTED" : "") +
             " `" + renderInstr(di) + "`;";
        v = di.rs1;
        ub = d->block;
        ui = d->instrIndex;
    }
    return s;
}

void verifyMemorySSAAgainstRebuild(CFG& cfg, AnalysisManager& am, const MemorySSAResult& updated,
                                   const MemorySSAResult::HoistEdit& edit) {
    MemorySSAAnalysis builder;
    const std::shared_ptr<const MemorySSAResult> fresh = builder.runAnalysis(cfg, am);
    const std::vector<std::string> want = canonicalMemorySSA(*fresh);
    const std::vector<std::string> got = canonicalMemorySSA(updated);
    if (want == got) return;
    const std::string fnName = cfg.function ? cfg.function->name.c_str() : "?";

    // WHICH access, and why: compare position by position, and for the first that differs
    // name its instruction, the index chain the rebuild walked, and what the hoist moved.
    std::unordered_map<uint64_t, const MemoryAccess*> updatedAt;
    for (const auto& up : updated.accesses)
        if (up->kind == MemoryAccessKind::Def || up->kind == MemoryAccessKind::Use)
            updatedAt[MemorySSAResult::key(up->block, up->instrIndex)] = up.get();
    std::unordered_set<uint64_t> hoisted;
    std::string moved;
    for (size_t j = 0; j < edit.inserted.size(); ++j) {
        const size_t at = edit.insertPos + j;
        hoisted.insert(instrKey(edit.preheader, at));
        moved += "\n    " + blockId(edit.preheader) + "[" + std::to_string(at) + "] from " +
                 blockId(edit.inserted[j].block) + "[" + std::to_string(edit.inserted[j].index) +
                 "]" + (edit.inserted[j].isClone ? " (clone)" : "") + ": `" +
                 renderInstr(edit.preheader->irBlock->instructions[at]) + "`";
    }
    for (const auto& up : fresh->accesses) {
        const MemoryAccess* a = up.get();
        if (a->kind != MemoryAccessKind::Def && a->kind != MemoryAccessKind::Use) continue;
        auto u = updatedAt.find(MemorySSAResult::key(a->block, a->instrIndex));
        const std::string wantLine = canonicalAccessLine(*fresh, a);
        const std::string gotLine = u == updatedAt.end() ? std::string("<no access>")
                                                         : canonicalAccessLine(updated, u->second);
        if (wantLine == gotLine) continue;
        const auto rd = am.getResult<ReachingDefsAnalysis>(cfg);
        throw std::logic_error("verify-licm-updates: " + fnName +
            ": the updated MemorySSA differs from a rebuild at " + blockId(a->block) + "[" +
            std::to_string(a->instrIndex) + "] `" +
            renderInstr(a->block->irBlock->instructions[a->instrIndex]) + "`\n  rebuild: " +
            wantLine + "\n  updated: " + gotLine + "\n  index chain now:" +
            describeIndexChain(a->block, static_cast<size_t>(a->instrIndex), a->loc.index, *rd,
                               hoisted) +
            "\n  the hoist into " + blockId(edit.preheader) + ":" + moved);
    }
    size_t i = 0;
    while (i < want.size() && i < got.size() && want[i] == got[i]) ++i;
    throw std::logic_error(std::string("verify-licm-updates: ") +
        (cfg.function ? cfg.function->name.c_str() : "?") +
        ": the updated MemorySSA differs from a rebuild (" + std::to_string(want.size()) +
        " vs " + std::to_string(got.size()) + " lines); rebuild has '" +
        (i < want.size() ? want[i] : std::string("<end>")) + "', updated has '" +
        (i < got.size() ? got[i] : std::string("<end>")) + "'");
}

// Phi-aware upward clobber walk (LLVM MemorySSA's ClobberWalker). `ClobberWalk::depth`
// holds the MemoryPhis currently on the recursion stack so a loop back-edge
// that walks back to a phi is recognised and treated as a no-new-clobber self
// reference (the optimistic loop assumption).
// BOUND AN ACCESS OF UNKNOWN OFFSET BY THE OBJECT'S PUBLISHED LAYOUT -- gcc's `max_size`.
//
// An indexed access carries no extent of its own, so `alias()` has to treat it as
// able to touch any offset of its base and every fixed field of the same object
// may-aliases it. That is what stops LICM promoting `oset`'s `node` / `pos` /
// `depth` out of the loop: `it.stack[d]` and `it.indices[d]` index the SAME slot.
//
// `Function::slotLayout` maps a composite local's frame offset to its TYPE. That bounds a
// local that is ITSELF a buffer -- the whole object, under in-bounds indexing as gcc's
// `max_size` assumes. In a struct the address's constant offset does not say which field is
// indexed once a constant has been folded out of the index; the indexing site marks the
// access as inside a buffer (FLAG_IN_BUFFER), and the span is every buffer field it can fit.
//
// The byte ranges `[start, end)` from `t`'s start of every buffer among its fields, a nested
// struct's included. A buffer's own elements are not entered: the buffer already spans them.
static void collectBufferFields(TypeInfo::ConstPointer t, int64_t base,
                                std::vector<std::pair<int64_t, int64_t>>& out) {
    const TypeInfo* u = t->unwrap();
    for (size_t i = 0; i < u->fields.types.size(); ++i) {
        TypeInfo::ConstPointer ft = u->fields.types[i];
        if (!ft) continue;
        const int64_t at = base + static_cast<int64_t>(u->fields.offsets[i]);
        if (ft->isBuffer()) {
            out.emplace_back(at, at + static_cast<int64_t>(ft->unwrap()->size));
        } else if (ft->unwrap()->isStruct()) {
            collectBufferFields(ft, at, out);
        }
    }
}

static void boundInObject(MemoryLocation& loc, const Function* fn) {
    // EVERY DECLINE IS TRACED. This runs on every access and answers silently
    // otherwise, so a bound that never fires is indistinguishable from one that
    // fires and does not help -- and those want opposite next moves.
    if (!fn || loc.maxSize != 0) return;          // already exact, or nothing to add
    if (loc.wildcard || loc.frameSlot < 0) {
        CFG_DEBUG_PRINT("MSSA-extent", "  no bound for %s: %s\n",
                        describeMemoryLocation(loc).c_str(),
                        loc.wildcard ? "wildcard" : "not a frame slot");
        return;
    }
    const FrameSlotId id{static_cast<uint32_t>(loc.frameSlot)};
    if (frameSlotKind(id) != FrameSlotKind::Local) {
        CFG_DEBUG_PRINT("MSSA-extent", "  no bound for %s: slot is not Local\n",
                        describeMemoryLocation(loc).c_str());
        return;
    }
    const TypeInfo* t = localObjectType(loc, fn);
    if (!t) {
        CFG_DEBUG_PRINT("MSSA-extent",
                        "  no bound for %s: no layout published for its slot"
                        " (%zu slots known)\n",
                        describeMemoryLocation(loc).c_str(), fn->slotLayout.size());
        return;
    }
    // Imprecise with no index: the walk reached this object by a path whose offset it could not
    // keep (a pointer stepping through the buffer, `q = phi(lea [w], q + 48)`; two indexes; a
    // masked access). `offset` is then not the access's, but the object is still its object: an
    // address derived from a local reaches no other local, so the whole object bounds it.
    if (loc.index == NO_REG) {
        loc.objectSize = static_cast<uint32_t>(t->size);
        CFG_DEBUG_PRINT("MSSA-extent", "  object bound for %s: no index\n",
                        describeMemoryLocation(loc).c_str());
        return;
    }
    if (loc.offset < 0 || static_cast<uint64_t>(loc.offset) >= t->size) {
        CFG_DEBUG_PRINT("MSSA-extent",
                        "  no bound for %s: offset outside %s (size %zu)\n",
                        describeMemoryLocation(loc).c_str(), t->name.c_str(),
                        (size_t)t->size);
        return;
    }
    // Whatever it indexes, the access stays in the object: that separates it from every
    // other local, if not from the object's own fields.
    loc.objectSize = static_cast<uint32_t>(t->size);

    // A BUFFER is the array itself, with no fields: the whole object is the span -- from
    // its START, and `maxSize` only reaches upward from `offset`. So only an offset of 0 is
    // bounded: a nonzero one may be a constant folded out of the index (`buf[i+1]` reads
    // `[i*8 + 8]`), which moves `offset` without moving the access.
    if (t->fields.size() == 0) {
        if (loc.offset != 0) {
            CFG_DEBUG_PRINT("MSSA-extent", "  no bound for %s: offset %lld into %s may be a "
                            "folded index constant\n", describeMemoryLocation(loc).c_str(),
                            (long long)loc.offset, t->name.c_str());
            return;
        }
        loc.maxSize = static_cast<uint32_t>(t->size);
        return;
    }
    // A STRUCT: the constant offset does not say which field the index walks. Address-mode
    // folding moves constants from the index into it -- `stack[d-1]` in OSetIter (stack at
    // +16, pos at +8) reaches here as `[d*8 + 8]` -- so "the field containing the offset"
    // would name `pos`, an 8-byte bound, and DSE would delete the stores to `stack[0]` the
    // walk reads back. What the indexing site does say is that the access is inside SOME buffer
    // (FLAG_IN_BUFFER: an index outside `[0, N)` is undefined behaviour), so the span is
    // every buffer field the address's shape `offset + scale*i`, `size` bytes, fits wholly
    // inside for some integer i -- `stack` and `indices` both, for that access -- which
    // leaves out the fields no buffer covers.
    if (!loc.inBuffer || loc.indexScale == 0) {
        CFG_DEBUG_PRINT("MSSA-extent", "  object bound for %s: %s\n",
                        describeMemoryLocation(loc).c_str(),
                        loc.inBuffer ? "no index scale" : "not marked inside a buffer");
        return;
    }
    std::vector<std::pair<int64_t, int64_t>> buffers;
    collectBufferFields(t, 0, buffers);
    const int64_t scale = loc.indexScale;
    auto floorDiv = [](int64_t a, int64_t b) { return a / b - ((a % b != 0) && ((a < 0) != (b < 0))); };
    auto ceilDiv = [&](int64_t a, int64_t b) { return -floorDiv(-a, b); };
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (const auto& [s, e] : buffers) {
        // Some integer i with s <= offset + scale*i and offset + scale*i + size <= e.
        if (ceilDiv(s - loc.offset, scale) > floorDiv(e - loc.size - loc.offset, scale)) continue;
        lo = std::min(lo, s);
        hi = std::max(hi, e);
    }
    if (lo >= hi) {
        CFG_DEBUG_PRINT("MSSA-extent", "  object bound for %s: no buffer field of %s fits it\n",
                        describeMemoryLocation(loc).c_str(), t->name.c_str());
        return;
    }
    loc.spanStart = static_cast<uint32_t>(lo);
    loc.objectSize = static_cast<uint32_t>(hi - lo);
    CFG_DEBUG_PRINT("MSSA-extent", "  buffer bound for %s: [%lld, %lld) of %s\n",
                    describeMemoryLocation(loc).c_str(), (long long)lo, (long long)hi,
                    t->name.c_str());
}

// FINALISE A FRESHLY RESOLVED LOCATION -- one ordered sequence, one definition.
//
// Three steps that MUST happen in this order: `setLocExtent` can invalidate `size`
// (an extent it cannot hold degrades to size 0 + imprecise), `maxSize` is derived
// FROM that adjusted size, and only then can the indexed bound refine it. Deriving
// `maxSize` first leaves the two disagreeing about the same access.
static void finalizeLoc(MemoryLocation& loc, int64_t byteCount, const Function* fn) {
    // An address rooted at a stack-passed aggregate parameter is its StackParam slot
    // (Function::stackAggParams), first, so the steps below see the frame object.
    if (fn && !loc.wildcard && loc.root != NO_REG && loc.frameSlot < 0) {
        for (const auto& [v, slot] : fn->stackAggParams) {
            if (v != loc.root) continue;
            loc.frameSlot = static_cast<int32_t>(slot.raw);
            loc.root = NO_REG;
            break;
        }
    }
    setLocExtent(loc, byteCount);
    // AN INDEXED ACCESS IS NEVER EXACT, and `imprecise` alone does not say so: a
    // location can carry `index` while `imprecise` is false. Deriving `maxSize` from `size` for those would assert the
    // access touches exactly `size` bytes at `offset` when the index moves it
    // elsewhere -- an UNSOUND extent handed to `alias()`, not merely a missing one.
    // Only `boundInObject` may give an indexed location an extent, and only
    // from the sub-object it indexes.
    loc.maxSize = (loc.imprecise || loc.index != NO_REG) ? 0 : loc.size;
    // TRACE EVERY FINALISATION, not just the ones that reach a decline inside
    // `boundInObject`. Its first guard returns SILENTLY, so without this there
    // is no way to distinguish "called and skipped" from "never called" -- and those
    // want opposite fixes. Counting calls here is what tells them apart.
    CFG_DEBUG_PRINT("MSSA-extent", "finalize %s: size=%u maxSize=%u imprecise=%d index=%s\n",
                    describeMemoryLocation(loc).c_str(), (unsigned)loc.size,
                    loc.maxSize, loc.imprecise ? 1 : 0,
                    loc.index == NO_REG ? "no" : "yes");
    boundInObject(loc, fn);
}

// Declared in memory_ssa.h -- see there for why resolving and bounding are one step.
MemoryLocation accessLoc(const Instruction& in, const CFGBlock* b,
                         size_t idx, const ReachingDefsResult& rd,
                         const Function* fn, int64_t byteCount) {
    // Its own row: root resolution asks ReachingDefs, whose cost lands in MSSA::Collect.
    cfg_pass_timer::Scope locTimer("MSSA::AccessLoc");
    MemoryLocation loc = resolveAccessAddr(in, b, idx, rd);
    // THE INDEX MUST BE NOTED BEFORE THE EXTENT IS DERIVED, and that ordering is the
    // reason this call belongs in here rather than at the call sites: noted after,
    // `finalizeLoc` would run while `index` is still NO_REG and finalise every
    // index-form location as though it were exact.
    noteIndexedAccess(loc, in, b, idx, rd);
    finalizeLoc(loc, byteCount, fn);
    return loc;
}

// Declared in memory_ssa.h. The `#asm`-payload form: the address is a bare base
// vreg and the width comes from the declared range rather than from an opcode.
MemoryLocation rangeLoc(VReg base, const CFGBlock* b, size_t idx,
                        const ReachingDefsResult& rd, int64_t byteCount,
                        const Function* fn) {
    MemoryLocation loc = resolveAddr(base, 0, b, idx, rd);
    finalizeLoc(loc, byteCount, fn);
    return loc;
}

// WHICH access stopped the walk, and on what instruction. Every consumer of
// `clobberFor` can only report THAT a load was clobbered (LICM's
// `REJECT mov v49, qword [v47 + 0] : load clobbered inside loop`), not whether the
// blocker was an aliasing store, a CALL whose reach could not be disproved, or a
// phi merge -- three different fixes. Tracing the walk names the culprit, not
// just the victim.
static std::string mssaAccessStr(const MemoryAccess* a) {
    if (!a) return "<null>";
    const char* kind = a->kind == MemoryAccessKind::Def ? "Def"
                     : a->kind == MemoryAccessKind::Phi ? "Phi"
                     : a->kind == MemoryAccessKind::Use ? "Use" : "LiveOnEntry";
    std::string s = std::string(kind) + "#" + std::to_string(a->id);
    if (a->block) s += " in " + blockId(a->block);
    if (a->block && a->block->irBlock && a->instrIndex >= 0 &&
        a->instrIndex < static_cast<int>(a->block->irBlock->instructions.size())) {
        s += ": " + renderInstr(a->block->irBlock->instructions[a->instrIndex]);
    }
    if (a->loc.wildcard) s += " [wildcard]";
    // THE LOCATION, because "MayAlias" between two frame objects is almost always a
    // location that failed to resolve to a slot rather than a real overlap: the
    // distinct-slot rule in `alias()` proves NoAlias whenever BOTH sides carry a
    // frameSlot, so a surviving MayAlias means one of them does not.
    else s += " {" + describeMemoryLocation(a->loc) + "}";
    return s;
}

// `memo` CACHES ONE QUERY'S ANSWERS, and without it this walk is exponential rather
// than merely deep. Each NoAlias answer makes the loop CONTINUE past an access, so the
// more precise `alias()` becomes the further every query walks -- and a memory phi
// re-walks each of its operands independently, so a diamond is re-explored once per
// path through it. The stack (`depth`) stops infinite cycles; it does nothing about repeated
// work (under the pointer-vs-local rule one `walkoset` compile takes 19.9 million
// clobber steps without it, and does not finish).
//
// Keyed by access alone, which is sound because `loc` is fixed for the whole of one
// `clobberFor` query -- the map is created there and dies with it. This is what LLVM's
// ClobberWalker caches for the same reason.
//
// AN ANSWER CAN HOLD ONLY WHILE A PHI IS ON THE STACK. A phi that skipped an operand
// because it cycled to a phi still being walked answered on the assumption that the
// cycle adds no clobber of its own -- true inside that phi's walk, not after it. Cached
// past it, the answer reaches a phi walked later and is read as a real clobber: two loads
// either side of a store in an inner loop resolve alike and load CSE merges them. So each
// answer carries `deps`, the depths of every stack phi it relied on, and is dropped when
// the DEEPEST of them leaves the stack -- the first to go, since all of them are on the
// stack together. Dropping it any later lets it outlive a phi it relied on; any earlier
// throws away an answer still good, and a phi reached from two parents is then re-walked
// once per path, exponential in a run of nested ifs.
struct ClobberWalk {
    struct Memo { MemoryAccess* answer; std::vector<int> deps; };
    std::unordered_map<MemoryAccess*, int> depth;            // phis on the stack
    std::unordered_map<MemoryAccess*, Memo> memo;
    std::vector<std::vector<MemoryAccess*>> dependents;      // [d]: dropped when depth d pops
};

// `deps` is set to the depths of the stack phis the answer relied on, ascending (empty
// when it relies on none).
static MemoryAccess* walkClobber(MemoryAccess* start, const MemoryLocation& loc,
                                 const EscapeInfo* esc,
                                 const MemorySSAResult* res,
                                 ClobberWalk& walk, std::vector<int>& deps) {
    deps.clear();
    MemoryAccess* cur = start;
    // Skip Defs that provably don't alias `loc`; stop at the first that may.
    static const bool copyDestination = kMssaCopyDestination.asBool();
    const StackSpan span = stackSpanOf(loc);
    for (int guard = 0; cur && cur->kind == MemoryAccessKind::Def && guard < 1000000; ++guard) {
        if (cur->skipWrites.misses(span)) { cur = cur->skip; continue; }
        // A COPY CLOBBERS ONLY ITS DESTINATION. Its `loc` is wildcard because it also reads
        // its source, but reading changes nothing a later load sees. Without this a struct
        // copy between two locals -- an inlined callee's struct argument or result --
        // stops every walk through it, and LICM leaves an Array's data pointer in a loop
        // that calls one (`y[i] = exp(x[i])`), which the loop vectorizer then declines.
        // Only a NoAlias answer steps past it: any other stops here as before, so a
        // consumer reading the clobber's instruction never meets a copy it did not before.
        if (copyDestination && cur->hasWriteLoc &&
            alias(loc, cur->writeLoc, esc) == AliasResult::NoAlias) {
            CFG_DEBUG_PRINT("MSSA-clobber",
                            "  walk past a copy whose destination {%s} misses it: %s\n",
                            describeMemoryLocation(cur->writeLoc).c_str(),
                            mssaAccessStr(cur).c_str());
            cur = cur->definingAccess;
            continue;
        }
        if (alias(loc, cur->loc, esc) != AliasResult::NoAlias) {
            // A WILDCARD CALL IS NOT AUTOMATICALLY A CLOBBER. `alias()` answers
            // MayAlias for any wildcard, but a callee cannot NAME a frame slot
            // whose address never left the function, so such a call does not
            // clobber it and the walk continues past it exactly as it does past a
            // NoAlias Def. Without this every consumer of this walk stops at the
            // first call in the function: LICM cannot hoist a loop-invariant load
            // of a local past any call in the body, nor store-to-load forward one.
            //
            // This is the `mssa-slot-modref` refinement DSE applies to its own
            // wildcard Defs, here so every consumer gets it. Only a CALL qualifies
            // -- accessIsCall says why.
            // The ASKING call matters: an sret-only slot is reachable by the call
            // that writes it through the hidden pointer and by no other.
            if (res && cur->loc.wildcard && accessIsCall(cur) &&
                !res->callCanReach(loc, cur)) {
                CFG_DEBUG_PRINT("MSSA-clobber",
                                "  walk past CALL (cannot reach this location): %s\n",
                                mssaAccessStr(cur).c_str());
                cur = cur->definingAccess;
                continue;
            }
            // THE STOP, and the reason it is a stop. A wildcard CALL reaching here
            // means `callCanReach` said the callee COULD name this location, which
            // for a frame slot means its address escaped -- the actionable case, and
            // otherwise indistinguishable in every consumer's output from a genuine
            // aliasing store.
            CFG_DEBUG_PRINT("MSSA-clobber",
                            "  STOP %s <- %s%s\n",
                            mssaAccessStr(cur).c_str(),
                            (cur->loc.wildcard && accessIsCall(cur))
                                ? "wildcard CALL whose reach could NOT be disproved"
                                : "aliasing Def",
                            alias(loc, cur->loc, esc) == AliasResult::MustAlias
                                ? " (MustAlias)" : " (MayAlias)");
            return cur;  // real clobber
        }
        cur = cur->definingAccess;
    }
    if (!cur || cur->kind != MemoryAccessKind::Phi) return cur;   // LiveOnEntry / null

    // Phi: transparent iff every non-back-edge operand resolves to the same
    // clobber; disagreement makes the phi itself the clobber (the merge is where
    // the memory state becomes ambiguous).
    {
        auto on = walk.depth.find(cur);                          // cycle -> self reference
        if (on != walk.depth.end()) { deps.push_back(on->second); return cur; }
    }
    // ALREADY RESOLVED IN THIS QUERY. Checked here rather than at function entry
    // because only the phi case recurses, and a cached answer must not pre-empt the
    // cycle test above -- a phi on the stack has no answer yet, it has a placeholder.
    {
        auto m = walk.memo.find(cur);
        if (m != walk.memo.end()) { deps = m->second.deps; return m->second.answer; }
    }
    const int d = static_cast<int>(walk.depth.size());
    walk.depth.emplace(cur, d);
    if (walk.dependents.size() <= static_cast<size_t>(d)) walk.dependents.resize(d + 1);
    MemoryAccess* agreed = nullptr;
    MemoryAccess* cycleOuter = nullptr;   // the outermost stack phi an operand cycled to
    int outerDepth = INT_MAX;
    std::vector<int> relied;              // depths of the stack phis this answer relies on
    std::vector<int> opDeps;
    bool disagree = false;
    // WHAT EACH EDGE RESOLVED TO, not merely that they differed. "operands disagree"
    // names the merge and not the dissenting edge, and the fix is always on the edge:
    // when every rejection lands on one header phi, the useful question is which
    // incoming state is the odd one. Collected only while tracing is on.
    // KEEP THE EARLY EXIT EVEN WHILE TRACING. Exploring every operand to build a
    // complete report makes each extra operand a full recursive walk, so the report
    // is quadratic in a structure that is already deep (24.7 million trace lines on
    // one `walkoset` compile). The first disagreeing PAIR names the dissenting edge.
    const bool traceOn = cfgDebugActive();
    std::string why;
    for (size_t i = 0; i < cur->phiOperands.size(); ++i) {
        MemoryAccess* op = cur->phiOperands[i];
        if (!op) {                                               // unfilled (shouldn't happen)
            disagree = true;
            if (traceOn) why += "\n      operand " + std::to_string(i) + " -> <unfilled>";
            break;
        }
        MemoryAccess* c = walkClobber(op, loc, esc, res, walk, opDeps);
        for (int od : opDeps)
            if (od < d) relied.push_back(od);                    // this phi itself is no dependency
        // A CYCLE MEMBER IS NOT A CLOBBER, AND `c == cur` IS TOO NARROW A TEST FOR
        // THAT. A phi still on the walk stack was reached by going round the loop, so
        // it carries no clobber of its own -- the real clobbers on that path are the
        // Defs, and those were all examined. Comparing only against `cur` misses the
        // case of TWO phis in one cycle: on `oset`'s walk, the header phi's back edge
        // resolves to the fast/slow merge phi, whose own walk reaches the header phi
        // and -- not being ITS `cur` -- would count it as a distinct clobber, so the
        // inner phi would report disagreement, the outer phi inherit it, and every
        // loop-invariant sentinel load become unhoistable. Treating any
        // access on the stack as a self-reference is the optimistic assumption LLVM's
        // MemorySSA makes, and it is sound here for the same reason: a location is
        // unclobbered in a cycle when every operand resolves either to one agreed Def
        // or to the cycle itself.
        static const bool cyclePhi = kMssaCyclePhi.asBool();
        const auto onStack = c ? walk.depth.find(c) : walk.depth.end();
        const bool cycleRef = (c == cur) || (cyclePhi && onStack != walk.depth.end());
        if (traceOn) {
            why += "\n      operand " + std::to_string(i) + " -> " +
                   (cycleRef ? "<cycle: " + mssaAccessStr(c) + ">" : mssaAccessStr(c));
        }
        if (cycleRef) {                                          // cycle member -> no info
            if (c != cur) {
                relied.push_back(onStack->second);
                if (onStack->second < outerDepth) { cycleOuter = c; outerDepth = onStack->second; }
            }
            continue;
        }
        if (!agreed) agreed = c;
        else if (agreed != c) { disagree = true; break; }
    }
    walk.depth.erase(cur);
    // Answers that relied on this phi being on the stack no longer hold.
    for (MemoryAccess* k : walk.dependents[d]) walk.memo.erase(k);
    walk.dependents[d].clear();
    if (disagree) {
        // The merge itself is the clobber, which reads to a consumer exactly like an
        // aliasing store and is a different problem: the operands disagreed, so the
        // fix is upstream on whichever edge dissents, not at this location.
        CFG_DEBUG_PRINT("MSSA-clobber",
                        "  STOP %s <- phi operands disagree (%zu operands)%s\n",
                        mssaAccessStr(cur).c_str(), cur->phiOperands.size(),
                        why.c_str());
        // A phi answering itself stops every consumer, whatever is on the stack.
        walk.memo.emplace(cur, ClobberWalk::Memo{cur, {}});
        return cur;
    }
    // EVERY OPERAND WENT ROUND TO A PHI STILL BEING WALKED: this phi's state, for this
    // location, is the outermost such phi's, so it answers with that phi, which sees it as
    // the cycle it is. Answering with itself, as an all-self-reference phi does, hands its
    // caller a phi no longer on the stack, a distinct clobber: a loop's header phi then
    // "disagrees" with its entry edge (the merge inside an inlined `exp` call, where both
    // arms return to the header) and no load in the loop hoists. The answer names a stack
    // phi, so it holds only while that phi is there (`deps`, above).
    static const bool cycleThroughPhi = kMssaCycleThroughPhi.asBool();
    MemoryAccess* answer = agreed ? agreed
                         : (cycleThroughPhi && cycleOuter) ? cycleOuter
                         : cur;                                  // transparent (or all self-ref)
    // A phi answering itself relies on nothing (it stops every consumer, whatever is on
    // the stack).
    if (answer != cur) {
        std::sort(relied.begin(), relied.end());
        relied.erase(std::unique(relied.begin(), relied.end()), relied.end());
        deps = relied;
    }
    walk.memo.emplace(cur, ClobberWalk::Memo{answer, deps});
    if (!deps.empty()) walk.dependents[deps.back()].push_back(cur);   // the deepest
    return answer;
}

MemoryAccess* MemorySSAResult::clobberFor(const MemoryAccess* use) const {
    if (!use || use->definingAccess == nullptr) return nullptr;
    // HEAD THE WALK WITH ITS QUERY. Every line the walk prints is indented under
    // this one, because consecutive STOPs belong to DIFFERENT queries and reading
    // them as one chain is a real trap -- a clobber reported for the iterator sits
    // directly above one reported for the sentinel, and they look like two steps of
    // the same resolution. Naming the queried location here makes each walk a
    // self-contained block.
    CFG_DEBUG_PRINT("MSSA-clobber", "clobberFor %s from %s\n",
                    describeMemoryLocation(use->loc).c_str(),
                    mssaAccessStr(use).c_str());
    // Created per query and discarded with it, which is what makes keying the memo by
    // access alone sound: `use->loc` is constant for the whole walk below.
    ClobberWalk walk;
    std::vector<int> deps;
    MemoryAccess* res = walkClobber(use->definingAccess, use->loc, &escInfo, this, walk, deps);
    CFG_DEBUG_PRINT("MSSA-clobber", "  -> %s\n", mssaAccessStr(res).c_str());
    return res;
}
