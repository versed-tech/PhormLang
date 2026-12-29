#include <transphorm/purity_analysis.h>

#include <inphorm/instr_table.h>
#include <inphorm/mem_access.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>

#include <transphorm/callable_registry.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>
#include <transphorm/sysv_abi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using Purity = CallableInfo::Purity;

// The lattice meet: two effects combined give the weaker of the two. Ordered
// NEITHER(0) < PURE(1) < CONST(2) precisely so this is a min, and so that the
// zero-is-conservative encoding the field documents falls out of the ordering
// rather than being a second convention to keep in sync.
static Purity meet(Purity a, Purity b) {
    return (static_cast<uint8_t>(a) < static_cast<uint8_t>(b)) ? a : b;
}

// Is this memory access to our OWN FRAME rather than to anything a caller can
// observe? This single question decides the whole analysis, and it is a
// REGISTER question, which is why the inference belongs at IR level.
//
// Every function spills, and every function with a local writes memory; if
// frame traffic counted, nothing above a leaf would ever be better than
// NEITHER. A store based at RSP/RBP writes the frame this call owns and is gone
// when it returns. A store through ANY other base may reach a global, the heap
// or a caller's object, so it is unobservable-until-proven and the answer is
// NEITHER -- we have no alias analysis to say otherwise, which is why this
// uses gcc's flat lattice rather than LLVM's location-partitioned
// MemoryEffects.
//
// A FRAME SLOT is our own frame too, and it is how the early run sees every local:
// IRGen addresses a local as a slot operand (no base register), or through a register
// holding a slot's address (`lea v, [slot]` for an aggregate). Asking only for an
// RSP/RBP base would read a store to a local as a store a caller can see. `findDef` answers
// only for a register with ONE known definition, so an unknown base stays non-frame.
// `heldFrame(r)`: whether allocated register r holds a frame address HERE, on every path in
// (foldBody's frame-register dataflow) -- the case findDef has no single definition for, a
// register set by a different `lea r, [rsp + d]` on each path into a join.
template <class FindDef, class HeldFrame>
static bool accessesOwnFrame(const Instruction& in, FindDef&& findDef, HeldFrame&& heldFrame) {
    const InstrAccess::AddrOrigin o = InstrAccess::traceAddrOrigin(in, findDef);
    if (o.frameSlot >= 0) return true;
    // Where the trace ends, not only the instruction's own base: allocated code reaches a
    // local array through `lea r9, [rsp + 152]`, and its stores name r9.
    auto frameReg = [](VReg r) { return r == physGpr(x64::RSP) || r == physGpr(x64::RBP); };
    return frameReg(memBaseReg(in)) || frameReg(o.baseReg) || heldFrame(memBaseReg(in));
}

// Whether the address register `v` points into our own frame: RSP / RBP, a register holding a
// frame address here on every path (`heldFrame`), or a register derived (through offsets and
// indexing, addrStep's links) from a frame slot's address. A block op (MEM_ZERO / MEM_FILL /
// MEM_COPY) names its memory only by such a register, never a memory operand, so
// accessesOwnFrame cannot see that zeroing a local buffer is frame traffic.
template <class FindDef, class HeldFrame>
static bool pointsIntoOwnFrame(VReg v, FindDef&& findDef, HeldFrame&& heldFrame) {
    if (heldFrame(v)) return true;
    auto lookup = [&](VReg r, const InstrAccess::AddrDef&) { return InstrAccess::AddrDef{findDef(r)}; };
    for (int depth = 0; depth < 8 && v != NO_REG; ++depth) {
        if (v == physGpr(x64::RSP) || v == physGpr(x64::RBP)) return true;
        const Instruction* d = findDef(v);
        if (!d) return false;
        const InstrAccess::AddrStep st = InstrAccess::addrStep(InstrAccess::AddrDef{d}, lookup);
        if (st.kind == InstrAccess::AddrStep::Kind::Slot) return true;
        if (st.kind == InstrAccess::AddrStep::Kind::Stop) return false;
        v = st.next;
    }
    return false;
}

// Keep a pipelined body's summary on its Function. Off, every inference reads every body again:
// the same answers, and the arm an A/B of the compile time runs against.
Flag kPuritySummaryKeep{"purity-summary-keep", FlagTier::Internal, CacheImpact::RuntimeOnly, true,
    "keep each pipelined body's purity summary on its Function instead of reading the body again per inference"};

// What a body's purity depends on IN THE BODY: the effect of its own instructions and the
// callables it calls. Solving a call graph needs nothing else of a body, and the rest of an
// answer (each callee's fact) is read when the graph is solved, so it is never part of this.
struct PurityBodySummary {
    // Every instruction but the direct calls: memory traffic, runtime ops, drops, `#asm`, and
    // a call with no known target (NEITHER).
    Purity ownEffect = Purity::CONSTANT;
    // No cycle in the CFG, no drop, no call with an unknown target.
    bool   ownTerminates = true;
    // No direct call still waits for its target (a charging stub, until the link binds it).
    bool   complete = true;
    // The direct call targets, each once, in the order first called.
    std::vector<const CallableInfo*> callees;
    // The instruction that put ownEffect where it is, rendered; and the back edge.
    std::string demotedBy;
    std::string loopReason;
};

// PurityNode, not Node: `Node` is the AST node, reachable from here through the
// callable registry, and an anonymous-namespace type of the same name is
// AMBIGUOUS at global scope rather than shadowing.
namespace {

struct PurityNode {
    Function*    fn = nullptr;
    // What the body does on its own, ignoring who it calls.
    Purity       localEffect     = Purity::CONSTANT;
    bool         localTerminates = true;
    // Callees with a body in this IR: resolved as graph edges.
    std::vector<int> callees;
    // Everything else a call can reach -- indirect calls, extern/FFI,
    // intrinsics, DROP destructors, and imported callables with no body here.
    // Already folded into `localEffect` / `localTerminates`, since they are
    // leaves whose fact is whatever they arrived with.
    Purity       result     = Purity::CONSTANT;
    bool         terminates = true;

    // The instruction that first demoted this body below CONST, rendered. The
    // report is useless without it: the actionable question is WHICH
    // instruction did it.
    std::string demotedBy;
    // Why this body may not terminate: the back edge, or the recursion.
    std::string loopReason;

    // Tarjan
    int  index   = -1;
    int  lowlink = 0;
    bool onStack = false;
    int  scc     = -1;
};

}  // namespace

// Fold one instruction's own effect into the node. Calls are NOT handled here:
// they become edges (or leaf facts) in buildGraph.
// Every opcode that reached the "not modelled" branch, by mnemonic. A census,
// not a cache: it exists so the conservative branch can be READ off a real
// corpus rather than guessed at, and it is printed with the report.
static std::set<std::string>& unmodelledCensus() {
    static std::set<std::string> census;
    return census;
}

// Overwrite `demotedBy` on every drop, so it always explains the CURRENT level
// rather than the first one lost. Keeping only the first reason would report a
// load on a function that a later store had already pushed to NEITHER -- true,
// and the wrong instruction to go look at.
static void demote(PurityBodySummary& n, Purity to, const Instruction& in, const char* why) {
    const Purity was = n.ownEffect;
    n.ownEffect = meet(n.ownEffect, to);
    if (n.ownEffect != was) {
        n.demotedBy = std::string(why) + ": " + renderInstr(in);
    }
}

// What the reader of a body knows of its caller. A purity inference knows nothing (the
// default-constructed value); a compile-time call (whyNotConfined) knows the memory it hands
// the body and that its inputs are fixed.
struct BodyCaller {
    // The registers that hold, at entry, the address of memory the caller hands over for this
    // call alone: an access through one is the body's own traffic, as its frame's is.
    PhysRegSet handedOver;
    // Nothing writes the arguments while the call runs, those on the stack included.
    bool argumentsFixed = false;
    // Every callee is pipelined, so a call destroys what its clobber mask says and the body
    // keeps values in the registers it leaves alone. A summary, which can be made before its
    // callees are final, takes the ABI's answer.
    bool calleesFinal = false;
};

template <class FindDef, class HeldFrame>
static void foldLocalEffect(const Instruction& in, PurityBodySummary& n, FindDef&& findDef, HeldFrame&& heldFrame) {
    const Op op = in.op;

    // The frame first: it writes memory and hasSideEffects agrees, but none of
    // it is observable to a caller. Without this every function above a leaf is
    // NEITHER on its prologue alone.
    if (InstrAccess::isFrameManagement(in)) return;

    // A constant from the pool is a memory operand to the encoder and an immediate here.
    if (readsConstantPool(op)) return;

    // MEMORY, asked through the SHARED base accessor. `memBaseReg` knows all
    // three base positions -- rs1 for loads, rd for stores, and rs2 for the
    // ARITH_RM fused read-modify family that `isMemLoad` and `isMemStore` BOTH
    // answer false for. Reading rd/rs1 by hand instead misses that family:
    // `add eax, eax, [rcx+4]` reads memory.
    if (accessesMemory(op)) {
        if (accessesOwnFrame(in, findDef, heldFrame)) return;

        // STORE-SHAPED IS NOT THE SAME AS WRITING. `isMemStore` only says the
        // memory base sits in `rd`, which is a operand-layout fact -- and
        // CMP_MR / BT_MR share that layout while writing nothing at all but
        // flags (the instruction table calls the row NODEF and says so: "reads
        // memory + writes flags ... NOTHING is written here, neither a register
        // nor the memory the address points at"). `is_no_def` is what separates
        // them from the real memory-destination family (MOV_MR, ADD_MR, the
        // atomic RMWs), which do write.
        //
        // Without this, `cmp qword [rcx+0], rdx` makes `len@const string`
        // NEITHER, and the wrong answer propagates to every caller of `len`.
        //
        // ARITH_RM reads memory into a REGISTER, so like a plain load it is a
        // read, not a write.
        const bool writesMemory = isMemStore(op) && !InstrAccess::isNoDef(op);
        if (writesMemory) demote(n, Purity::NEITHER, in, "store");
        else              demote(n, Purity::PURE,    in, "load");
        return;
    }

    // NOT `hasSideEffects` from here. That predicate means "cannot be eliminated
    // when its result is unused" and by its own documentation covers flag
    // writes, branches and frame ops -- none observable to a caller, all dead at
    // the return. Using it would make EVERY function NEITHER, blamed on `ret`
    // and `cmp`.
    //
    // The line that separates them is the table's own: a STATIC opcode that
    // touches no memory can only move registers, set flags, or branch, and none
    // of that survives the return. A RUNTIME opcode is a consumer concept the
    // encoder does not model -- MEM_COPY, MEM_ZERO, the actor and coroutine ops
    // -- and is opaque by construction. ASM_BLOCK is a STATIC op and never gets
    // here; foldBody classifies it from its payload.
    //
    // This leaves the default on the CONSERVATIVE side: a
    // newly registered runtime op is NEITHER until someone teaches this function
    // about it, rather than silently pure.
    if (!isRuntimeOp(op)) return;

    // The runtime ops this analysis does model:
    //
    //  - NOP does nothing.
    //  - GLOBAL_ADDR / RODATA_ADDR COMPUTE AN ADDRESS and do not dereference it,
    //    exactly as LEA_R does -- and LEA is already classified pure for that
    //    reason. Taking a global's address is not reading the global; the load
    //    that follows is the read, and it is classified on its own.
    //  - MEM_COPY and MEM_ZERO write memory through a pointer operand. They
    //    carry no MemBasePos, so the memory test above cannot see them, and
    //    NEITHER is the right answer rather than a fallthrough accident.
    if (op == OpRegistry::NOP) return;
    // PHI selects between values already computed on the incoming edges. It is
    // the purest thing in the IR and reaches nothing. Only visible to a local
    // (mid-pipeline) run, since the interprocedural one sees post-SSA IR where
    // phis are gone.
    if (op == OpRegistry::PHI) return;
    if (op == OpRegistry::GLOBAL_ADDR || op == OpRegistry::RODATA_ADDR) return;
    // SWITCH_BR is a terminator -- control flow, like the jumps in the static
    // range, and equally invisible to a caller.
    if (op == OpRegistry::SWITCH_BR) return;
    // SCOPE markers are RAII bookkeeping that DropElaboration consumes; they
    // emit nothing themselves.
    //
    // This is only safe because the OWNERSHIP is accounted for elsewhere, and it
    // has to be, since a pre-elaboration body has its cleanup represented by
    // nothing BUT these markers. Every way a function can come to own something
    // is already NEITHER by the time we get here: it allocated it (ALLOC /
    // STACK_ALLOC / CLOSURE_CREATE are runtime ops), it was handed one (the
    // parameter check in localBodyPurity), or it hands one back (the return
    // check). Treating the markers as effects instead would make every function
    // with a scope NEITHER, which is every function.
    if (op == OpRegistry::SCOPE_BEGIN || op == OpRegistry::SCOPE_END) return;
    // CONSUME_SLOT is the same kind of marker: an owned temp slot's contents were taken (drop
    // elaboration then skips that slot). The temp's owner was created by an op or a callee
    // already NEITHER, or owns nothing -- a struct returned through a slot and passed on.
    if (op == OpRegistry::CONSUME_SLOT) return;
    if (isAggregateMemOp(op)) {
        // The destination is rs1 (a copy's source rs2): into our own frame (a local's zeroing
        // or copy), no write a caller sees; a copy from outside it still reads memory.
        if (!pointsIntoOwnFrame(in.rs1, findDef, heldFrame)) {
            demote(n, Purity::NEITHER, in, "block memory write");
            return;
        }
        if (isAggregateCopy(op) && !pointsIntoOwnFrame(in.rs2, findDef, heldFrame))
            demote(n, Purity::PURE, in, "block memory read");
        return;
    }

    unmodelledCensus().insert(desc(op).mnemonic);
    demote(n, Purity::NEITHER, in, "runtime op");
}

// A back edge means the function may loop, and we cannot show it terminates.
// Being wrong here is not a missed optimization: the consumers DELETE a pure
// call (DCE) or hoist it out of a loop (LICM), so a function wrongly called
// terminating is one whose infinite loop gets deleted, or run even when the
// loop it sat in would have iterated zero times.
//
// Does the CFG contain a CYCLE? `why` names the back edge, so the report says
// which one rather than only that the answer was "may-loop".
//
// A real cycle test, by DFS colouring -- an edge to a GREY block (one still on
// the current DFS path) is a back edge. Comparing block INDICES instead would
// call an ordinary if/else may-loop whenever its join block is laid out
// earlier: nothing requires block order to be topological, and inlining
// reorders freely.
//
// Iterative, not recursive: the block count is the program's, and this runs on
// the 1 MB main-thread stack.
static bool mayLoop(const Function& fn, std::string& why) {
    // A jump inside an `#asm` block targets one of its labels and is no CFG edge,
    // so the walk below cannot see a loop there. A block that defines a label may
    // jump back to it.
    for (const auto& bb : fn.blocks) {
        if (!bb) continue;
        for (const Instruction& in : bb->instructions) {
            const AsmBlockPayload* pl = fn.asmPayloadOf(in);
            if (!pl) continue;
            for (const EncoderInstruction& e : pl->instructions)
                if (e.op == Op::ASM_LABEL_DEF) {
                    why = std::string("#asm label in ") + bb->label.c_str();
                    return true;
                }
        }
    }

    enum class Colour : uint8_t { White, Grey, Black };
    FlatMap<const BasicBlock*, Colour> colour;
    colour.reserve(fn.blocks.size());
    for (const auto& bb : fn.blocks) colour[bb.get()] = Colour::White;

    struct Frame { const BasicBlock* b; size_t next; };
    std::vector<Frame> stack;

    for (const auto& root : fn.blocks) {
        if (colour[root.get()] != Colour::White) continue;
        stack.push_back({root.get(), 0});
        colour[root.get()] = Colour::Grey;
        while (!stack.empty()) {
            Frame& f = stack.back();
            if (f.next < f.b->successors.size()) {
                const BasicBlock* s = f.b->successors[f.next++];
                auto it = colour.find(s);
                if (it == colour.end()) continue;          // successor outside this function
                if (it->second == Colour::Grey) {
                    why = std::string("back edge ") + f.b->label.c_str()
                        + " -> " + s->label.c_str();
                    return true;
                }
                if (it->second == Colour::White) {
                    it->second = Colour::Grey;
                    stack.push_back({s, 0});
                }
                continue;
            }
            colour[f.b] = Colour::Black;
            stack.pop_back();
        }
    }
    return false;
}

// The fact a callee contributes when it is NOT a node in this graph: an
// extern, an intrinsic, or an imported function whose body
// was never materialized here. The imported case is the one that matters --
// it is where the pmod round-trip pays off, because the callable carries the
// purity its own module inferred and we can use it without its body.
//
// The reason is replaced on every drop, as `demote` replaces it, so it explains the level the
// node is at: a body's own reasons are folded before its callees', and a load would otherwise
// be blamed for a NEITHER that a callee caused.
static void foldLeafCallee(const CallableInfo* ci, PurityNode& n) {
    const Purity was = n.localEffect;
    n.localEffect = meet(n.localEffect, ci->purity);
    if (n.localEffect != was) n.demotedBy = std::string("leaf callee ") + ci->mangledName.c_str();
    if (!ci->alwaysTerminates) n.localTerminates = false;
}

// A call whose target is not known: an indirect call, a coroutine yield, a CALL nothing linked.
static void noteUnknownCallee(PurityBodySummary& n) {
    n.ownEffect     = Purity::NEITHER;
    n.ownTerminates = false;
    if (n.demotedBy.empty()) n.demotedBy = "indirect call";
}

// Fold one body's instructions into `n`: its own effect, and the list of what it calls.
// Shared by the interprocedural walk and by localBodyPurity, so the two cannot
// disagree about what an instruction does -- the whole soundness argument for
// using a local answer inside the pipeline is that it is the SAME analysis with
// a different treatment of the call graph.
static void foldBody(const Function& fn, const BodyCaller& caller, PurityBodySummary& n) {
    // A STRUCT TAKEN BY VALUE ON THE STACK IS THE CALLER'S MEMORY. SysV passes an aggregate
    // over 16 bytes (or a register pair whose registers ran out) in the caller's outgoing
    // argument area, and the callee reads it at [rsp + frame + d] -- an RSP-based address, so
    // the frame test below takes it for this function's own frame and the read counts for
    // nothing. The body then reads no memory and comes out CONST, and a CONST call is one LICM
    // may hoist without asking whether anything in the loop writes what it reads. But at the
    // call site that argument is a POINTER TO THE SOURCE, staged into the outgoing area by
    // IRGen: the pointer is loop-invariant (a local's address) while the struct changes every
    // iteration. blas's gemm_need(GemmProblem, k), hoisted out of a loop over the transposes,
    // answered every iteration with the struct as it stood before the first
    // (blas_concurrency_numtest, "lwork below the work size", 2026-12-10). Such a body reads
    // memory: at best PURE, which gets LICM's clobber walk. Conservative on the pair case (an
    // aggregate of 9-16 bytes usually travels in registers), which costs only a CONST.
    // Windows passes an aggregate over 8 bytes by pointer to a caller-made copy: a read through
    // that pointer is not frame-based and is a load already.
#ifndef _WIN32
    for (const auto& p : fn.params) {
        const TypeInfo::ConstPointer t = p.second;
        if (!sysv::isAggregate(t)) continue;
        const TypeInfo::ConstPointer base = (t->isConst() && t->base) ? t->base : t;
        if (base->kind == TypeInfo::Kind::BUFFER || base->size <= 8) continue;
        if (caller.argumentsFixed) break;
        if (meet(n.ownEffect, Purity::PURE) != n.ownEffect) {
            n.ownEffect = Purity::PURE;
            n.demotedBy = std::string("a struct parameter read from the caller's stack: ") + p.first.c_str();
        }
        break;
    }
#endif
    FlatSet<const CallableInfo*> called;
    // Each register's ONE definition, for tracing a memory base back to a frame slot's
    // address. A register defined more than once has none, and neither does an `#asm`
    // block's output, which `getDef` does not report -- both the conservative answer (the
    // access stays non-frame). Only the outputs: every other register keeps its definition,
    // or an inlined `#asm` block would make a function's zeroing of its own locals a write a
    // caller sees.
    VRegMap<const Instruction*> onlyDef;
    // Register NUMBERS: this also runs over a stored (allocated) body, which keeps no
    // register types, and only identity is asked here.
    std::unordered_set<VRegId> redefined;
    for (const auto& bb : fn.blocks) {
        if (!bb) continue;
        for (const Instruction& in : bb->instructions) {
            if (in.op == Op::ASM_BLOCK) {
                const AsmBlockPayload* pl = fn.asmPayloadOf(in);
                if (!pl) throw std::runtime_error("purity: ASM_BLOCK without a payload in " + std::string(fn.name.c_str()));
                for (int v : pl->outputVregsGPR) redefined.insert(VRegId{static_cast<uint32_t>(v)});
                for (int v : pl->outputVregsXMM) redefined.insert(VRegId{static_cast<uint32_t>(v)});
            }
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG) continue;
            if (!onlyDef.emplace(d, &in).second) redefined.insert(d.vid());
        }
    }
    // A physical register's definition reaching the current instruction in its block: the
    // last explicit def there, dropped by anything else that writes the register (implicit
    // defs, a call's clobbers, an `#asm` block's outputs: writtenPhysRegs). The run on
    // allocated code needs it: `lea r9, [rbp - 80] ; mem_zero [r9]` zeroes a local, but r9 is
    // defined many times in the function, so `onlyDef` has nothing for it.
    VRegMap<const Instruction*> blockDef;
    // Each instruction's GPR writes (writtenPhysRegs) and its explicit def, once: the
    // dataflow below steps every block per iteration, and the final walk once more.
    struct InstrWrites { PhysRegSet gpr; VReg def; };
    FlatMap<const BasicBlock*, size_t> blockIx;
    std::vector<const BasicBlock*> order;
    std::vector<std::vector<InstrWrites>> writes;
    bool anySwitch = false;
    for (const auto& bb : fn.blocks) {
        if (!bb) continue;
        blockIx.emplace(bb.get(), order.size());
        order.push_back(bb.get());
        std::vector<InstrWrites>& w = writes.emplace_back();
        w.reserve(bb->instructions.size());
        for (const Instruction& in : bb->instructions) {
            if (in.op == OpRegistry::SWITCH_BR) anySwitch = true;
            const PhysRegSet written = caller.calleesFinal ? InstrAccess::siteWrittenPhysRegs(in, fn)
                                                           : InstrAccess::writtenPhysRegs(in, fn);
            w.push_back({written.onlyFile(RegCls::Gpr), InstrAccess::getDef(in)});
        }
    }
    auto findDef = [&](VReg v) -> const Instruction* {
        if (!x64::isVirtualReg(v)) {
            auto bd = blockDef.find(v);
            if (bd != blockDef.end()) return bd->second;
        }
        if (redefined.count(v.vid())) return nullptr;
        auto it = onlyDef.find(v);
        return it == onlyDef.end() ? nullptr : it->second;
    };
    auto noteWrites = [&](const Instruction& in, const InstrWrites& iw) {
        iw.gpr.forEach([&](VReg r) { blockDef.erase(r); });
        // Recorded only as a GPR the set says this writes: an xmm0 def is no def of RAX.
        const VReg d = iw.def;
        if (iw.gpr.holds(d)) blockDef[d] = &in;
    };

    // Which definition of each GPR reaches each block's entry, where every path agrees on one
    // (a forward dataflow over the GPRs; kUnknown where paths disagree or none defines it):
    // a local array's address set in the entry block and stored through in a loop's body is
    // the same `lea r9, [rbp - 80]` on every path there. Edges are the successor lists and the
    // jumps' own targets; a function with a SWITCH_BR keeps no fact across blocks.
    using RegDefs = std::array<const Instruction*, regFileSize(RegCls::Gpr)>;
    const Instruction* const kUnknown = reinterpret_cast<const Instruction*>(uintptr_t(1));
    std::vector<RegDefs> entryDefs(order.size());
    std::vector<bool> reached(order.size(), false);
    for (RegDefs& d : entryDefs) d.fill(kUnknown);
    // And which GPRs hold a frame address at each block's entry on EVERY path in: set by
    // `lea r, [rsp / rbp / such a register + d]` (no index) or a copy of such a register, cleared
    // by any other write -- the frame address a join's paths each set by a different `lea`, which
    // entryDefs calls unknown.
    std::vector<PhysRegSet> entryFrame(order.size());
    auto frameStep = [&](PhysRegSet m, const Instruction& in, const InstrWrites& iw) -> PhysRegSet {
        auto held = [&](VReg r) {
            return r == physGpr(x64::RSP) || r == physGpr(x64::RBP) ||
                   m.holds(r);
        };
        const VReg d = iw.def;
        bool frame = false;
        if (iw.gpr.holds(d)) {
            if (in.op == Op::LEA_R) {
                const MemOperand mo = memOperand(in);
                const RegAddr* ra = std::get_if<RegAddr>(&mo);
                frame = ra && ra->index == NO_REG && ra->seg == 0 && held(ra->base);
            } else if (in.op == Op::MOV_RR && in.size == 8) {
                frame = held(in.rs1);
            }
        }
        m -= iw.gpr;
        if (frame) m.add(d);
        return m;
    };
    if (!order.empty() && !anySwitch) {
        std::vector<std::vector<size_t>> succs(order.size());
        for (size_t b = 0; b < order.size(); ++b) {
            auto add = [&](const BasicBlock* s) {
                auto it = blockIx.find(s);
                if (it != blockIx.end() &&
                    std::find(succs[b].begin(), succs[b].end(), it->second) == succs[b].end())
                    succs[b].push_back(it->second);
            };
            for (const BasicBlock* s : order[b]->successors) add(s);
            for (const Instruction& in : order[b]->instructions)
                if (in.targetBlock() && isBlockTerminator(in.op)) add(in.targetBlock());
        }
        reached[0] = true;   // the entry: nothing defined yet, every register unknown
        entryFrame[0] = caller.handedOver;
        auto transfer = [&](RegDefs d, size_t b) {
            const auto& instrs = order[b]->instructions;
            for (size_t i = 0; i < instrs.size(); ++i) {
                const PhysRegSet gpr = writes[b][i].gpr;
                gpr.forEach([&](VReg r) { d[static_cast<size_t>(hwIndex(r))] = kUnknown; });
                const VReg def = writes[b][i].def;
                if (gpr.holds(def))
                    d[static_cast<size_t>(hwIndex(def))] = &instrs[i];
            }
            return d;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t b = 0; b < order.size(); ++b) {
                if (!reached[b]) continue;
                const RegDefs out = transfer(entryDefs[b], b);
                PhysRegSet frameOut = entryFrame[b];
                const auto& instrs = order[b]->instructions;
                for (size_t i = 0; i < instrs.size(); ++i) frameOut = frameStep(frameOut, instrs[i], writes[b][i]);
                for (size_t s : succs[b]) {
                    if (!reached[s]) {
                        reached[s] = true;
                        entryDefs[s] = out;
                        entryFrame[s] = frameOut;
                        changed = true;
                        continue;
                    }
                    for (size_t r = 0; r < out.size(); ++r)
                        if (entryDefs[s][r] != out[r] && entryDefs[s][r] != kUnknown) {
                            entryDefs[s][r] = kUnknown;
                            changed = true;
                        }
                    const PhysRegSet met = entryFrame[s] & frameOut;
                    if (met != entryFrame[s]) {
                        entryFrame[s] = met;
                        changed = true;
                    }
                }
            }
        }
    }

    // The frame registers at the instruction in hand (entryFrame, stepped through its block).
    PhysRegSet curFrame;
    auto heldFrame = [&](VReg r) { return curFrame.holds(r); };
    auto afterInstr = [&](const Instruction& in, const InstrWrites& iw) {
        noteWrites(in, iw);
        curFrame = frameStep(curFrame, in, iw);
    };
    for (size_t b = 0; b < order.size(); ++b) {
        const BasicBlock* bb = order[b];
        blockDef.clear();
        curFrame = PhysRegSet{};
        if (reached[b]) {
            for (size_t r = 0; r < entryDefs[b].size(); ++r)
                if (entryDefs[b][r] != kUnknown)
                    blockDef[physGpr(static_cast<int>(r))] = entryDefs[b][r];
            curFrame = entryFrame[b];
        }
        size_t ix = 0;
        for (const Instruction& in : bb->instructions) {
            // The writes are noted after this instruction is folded, on every path the body
            // below leaves by (it `continue`s from five places).
            struct NoteAfter {
                decltype(afterInstr)& note;
                const Instruction& in;
                const InstrWrites& iw;
                ~NoteAfter() { note(in, iw); }
            } after{afterInstr, in, writes[b][ix++]};
            // TAIL_JMP is a CALL, not a branch -- the sibcall the tail-call pass
            // leaves behind. Treating it as control flow reports every
            // tail-calling function's callee effects as nothing.
            if (in.op == OpRegistry::CALL || in.op == OpRegistry::TAIL_JMP) {
                if (!in.callTarget()) { noteUnknownCallee(n); n.complete = false; }
                else if (called.insert(in.callTarget()).second) n.callees.push_back(in.callTarget());
                continue;
            }
            if (in.op == OpRegistry::CALL_INDIRECT || in.op == OpRegistry::CORO_YIELD) {
                noteUnknownCallee(n);
                continue;
            }
            if (in.op == Op::ASM_BLOCK) {
                // A static op, so the per-op path below would read it as register
                // arithmetic: an `#asm` scan of `[p + i]` would come out CONST and its
                // calls be CSE'd across a store into the buffer it reads. Pure only
                // as the predicate DCE and const-prop share says; otherwise opaque.
                const AsmBlockPayload* pl = fn.asmPayloadOf(in);
                if (!pl) throw std::runtime_error("purity: ASM_BLOCK without a payload in " +
                                                  std::string(fn.name.c_str()));
                const char* impure = nullptr;
                if (!InstrAccess::asmBlockIsPure(*pl, &impure))
                    demote(n, Purity::NEITHER, in, impure);
                continue;
            }
            if (in.op == OpRegistry::DROP) {
                // A destructor releases something. Even a trivial one is reached
                // through `type->destructor_`, which this has no reason to
                // re-resolve: a function that drops anything is doing observable
                // cleanup.
                n.ownEffect     = Purity::NEITHER;
                n.ownTerminates = false;
                if (n.demotedBy.empty()) n.demotedBy = "DROP";
                continue;
            }
            foldLocalEffect(in, n, findDef, heldFrame);
        }
    }
}

static const char* purityName(Purity p) {
    switch (p) {
        case Purity::CONSTANT: return "CONST";
        case Purity::PURE:     return "PURE";
        case Purity::NEITHER:  return "NEITHER";
    }
    throw std::runtime_error("purity: unhandled Purity value");
}

static PurityBodySummary summarizeBody(const Function& fn) {
    PurityBodySummary s;
    { PROFILE("purity::mayLoop");
      s.ownTerminates = !mayLoop(fn, s.loopReason); }
    PROFILE("purity::foldBody");
    foldBody(fn, BodyCaller{}, s);
    return s;
}

std::string whyNotConfined(const Function& fn, PhysRegSet handedOver, const CallableInfo* mayCall) {
    PurityBodySummary s;
    if (mayLoop(fn, s.loopReason)) return "it may loop: " + s.loopReason;
    foldBody(fn, BodyCaller{handedOver, true, true}, s);
    if (s.ownEffect != Purity::CONSTANT) return s.demotedBy;
    for (const CallableInfo* callee : s.callees)
        if (callee != mayCall) return std::string("it calls ") + callee->mangledName.c_str();
    for (const auto& bb : fn.blocks) {
        if (!bb) continue;
        for (const Instruction& in : bb->instructions)
            if (desc(in.op).may_trap) return "it can fault: " + renderInstr(in);
    }
    return std::string();
}

// How many summaries an inference read from its Functions, made and kept, and made for a body
// not yet pipelined (the report's header line).
struct PuritySummaryUse {
    size_t kept = 0;
    size_t made = 0;
    size_t unpipelined = 0;
};

// `fn`'s summary: the one its Function keeps where the body is pipelined, made (and kept) on the
// first request. A body still in the pipeline changes under every pass, so its summary is made
// per request and kept nowhere, and so is that of a body with a call not yet bound, which the
// link still changes. Under PHORM_VERIFY a kept summary is checked against the body it
// was made from, which is how a pass that rewrites a pipelined body shows up here.
static std::shared_ptr<const PurityBodySummary> bodySummary(Function& fn, PuritySummaryUse& use) {
    static const bool keep   = kPuritySummaryKeep.asBool();
    static const bool verify = kVerify.asBool();
    if (!keep || !fn.isPipelined()) {
        ++use.unpipelined;
        return std::make_shared<const PurityBodySummary>(summarizeBody(fn));
    }
    std::shared_ptr<const PurityBodySummary> kept = fn.puritySummary.load();
    if (!kept) {
        ++use.made;
        kept = std::make_shared<const PurityBodySummary>(summarizeBody(fn));
        if (kept->complete) fn.puritySummary.store(kept);
        return kept;
    }
    ++use.kept;
    if (verify) {
        const PurityBodySummary now = summarizeBody(fn);
        if (now.ownEffect != kept->ownEffect || now.ownTerminates != kept->ownTerminates ||
            now.callees != kept->callees) {
            auto show = [](const PurityBodySummary& s) {
                std::string out = std::string(purityName(s.ownEffect)) +
                                  (s.ownTerminates ? " terminates" : " may-loop") + ", calls";
                for (const CallableInfo* c : s.callees) out += std::string(" ") + c->mangledName.c_str();
                if (!s.demotedBy.empty()) out += "; demoted by " + s.demotedBy;
                return out;
            };
            throw std::runtime_error("purity: the kept summary of " + std::string(fn.name.c_str()) +
                                     " no longer describes its body, which changed after it was pipelined."
                                     " Kept: " + show(*kept) + ". Now: " + show(now));
        }
    }
    return kept;
}

CallableInfo::Purity localBodyPurity(const Function& fn, const CallableInfo* self) {
    // DROPS DO NOT EXIST YET HERE, and that is the one thing this has to
    // compensate for. `DropElaboration` runs AFTER the optimization loop, so a
    // mid-pipeline body has scope markers where its cleanup will later be, and
    // the DROP case in foldBody sees nothing. The interprocedural run has no
    // such gap -- it happens at the end of the backend, with the drops in place.
    //
    // Most of the exposure closes itself: anything that will need a drop had to
    // create an owning value first, and ALLOC / STACK_ALLOC / CLOSURE_CREATE all
    // land on NEITHER already. What does NOT close itself is ownership the
    // function was HANDED or hands BACK -- a parameter taken by value, or an
    // owning return -- neither of which allocates anything here, so nothing in
    // the body marks them. Both get dropped, and collapsing two such calls into
    // one would drop once where the program drops twice.
    // `destructor_` is the exact predicate, because it is what a drop's expanded
    // CALL calls -- "would a DROP of this type call something" and
    // "does this type have cleanup" are then the same question, asked of the
    // same field.
    auto ownsCleanup = [](TypeInfo::ConstPointer t) {
        return t && t->unwrap() && t->unwrap()->destructor_ != nullptr;
    };
    for (const auto& p : fn.params) {
        if (ownsCleanup(p.second)) return Purity::NEITHER;
    }
    if (ownsCleanup(fn.returnType)) return Purity::NEITHER;

    // A body in the pipeline: read as it stands, kept nowhere.
    PurityBodySummary own;
    foldBody(fn, BodyCaller{}, own);
    PurityNode n;
    n.localEffect = own.ownEffect;
    n.demotedBy   = own.demotedBy;
    // Optimistic on the recursion, a leaf on everything else.
    for (const CallableInfo* callee : own.callees)
        if (!self || callee != self) foldLeafCallee(callee, n);
    static const bool report = kPurityReport.asBool();
    if (report) {
        std::fprintf(stderr, "[purity-local] %s -> %s%s%s\n",
                     fn.name.c_str(), purityName(n.localEffect),
                     n.demotedBy.empty() ? "" : "  demoted-by: ",
                     n.demotedBy.c_str());
    }
    return n.localEffect;
}

void inferPurityOverFunctions(const std::vector<Function*>& fns, bool replace, const IR* ir);

void inferPurity(IR& ir) {
    std::vector<Function*> fns;
    for (auto& fp : ir.functions) fns.push_back(fp.get());
    inferPurityOverFunctions(fns, /*replace=*/false, &ir);
}

void inferComponentPurity(const std::vector<Function*>& fns) {
    inferPurityOverFunctions(fns, /*replace=*/true, nullptr);
}

// inferPurity and inferComponentPurity: the nodes are `fns`, every other callee a leaf at its
// current fact. `replace` writes the result over the facts (a component's final bodies); otherwise
// it is met with them, monotonically. `ir` names the report; null for a component.
void inferPurityOverFunctions(const std::vector<Function*>& fns, bool replace, const IR* ir) {
    PROFILE("purity::infer");
    std::vector<PurityNode> nodes;
    FlatMap<const CallableInfo*, int> nodeOf;

    // ---- Pass 1: one node per function with a body ------------------------
    for (Function* fn : fns) {
        if (!fn || !fn->callable || fn->blocks.empty()) continue;
        // A callable can front more than one Function across a compile (module
        // and program copies of the same body). First wins; they are the same
        // source, so their local effects agree.
        if (nodeOf.count(fn->callable)) continue;
        nodeOf[fn->callable] = static_cast<int>(nodes.size());
        PurityNode n;
        n.fn = fn;
        nodes.push_back(std::move(n));
    }

    // ---- Pass 2: local effects + edges ------------------------------------
    PuritySummaryUse use;
    for (PurityNode& n : nodes) {
        const std::shared_ptr<const PurityBodySummary> own = bodySummary(*n.fn, use);
        n.localEffect     = own->ownEffect;
        n.localTerminates = own->ownTerminates;
        n.demotedBy       = own->demotedBy;
        n.loopReason      = own->loopReason;

        // A callee WITH a node here becomes a graph edge, refined by the SCC
        // propagation below; everything else folds in as a leaf. That is the
        // only thing this differs from localBodyPurity in.
        for (const CallableInfo* callee : own->callees) {
            auto it = nodeOf.find(callee);
            if (it == nodeOf.end()) foldLeafCallee(callee, n);
            else                    n.callees.push_back(it->second);
        }
    }

    // ---- Pass 3: SCCs, iterative Tarjan -----------------------------------
    // Iterative rather than recursive because the call graph's depth is the
    // program's, and this runs on the 1 MB main-thread stack.
    std::vector<std::vector<int>> sccs;
    {
        PROFILE("purity::sccs");
        int nextIndex = 0;
        std::vector<int> stack;
        struct Frame { int v; size_t next; };
        std::vector<Frame> work;

        for (int root = 0; root < static_cast<int>(nodes.size()); ++root) {
            if (nodes[root].index != -1) continue;
            work.push_back({root, 0});
            while (!work.empty()) {
                Frame& f = work.back();
                PurityNode& v = nodes[f.v];
                if (f.next == 0) {
                    v.index = v.lowlink = nextIndex++;
                    stack.push_back(f.v);
                    v.onStack = true;
                }
                if (f.next < v.callees.size()) {
                    const int w = v.callees[f.next++];
                    if (nodes[w].index == -1) work.push_back({w, 0});
                    else if (nodes[w].onStack)
                        v.lowlink = std::min(v.lowlink, nodes[w].index);
                    continue;
                }
                if (v.lowlink == v.index) {
                    std::vector<int> comp;
                    for (;;) {
                        const int w = stack.back();
                        stack.pop_back();
                        nodes[w].onStack = false;
                        nodes[w].scc = static_cast<int>(sccs.size());
                        comp.push_back(w);
                        if (w == f.v) break;
                    }
                    sccs.push_back(std::move(comp));
                }
                const int done = f.v;
                work.pop_back();
                if (!work.empty()) {
                    PurityNode& p = nodes[work.back().v];
                    p.lowlink = std::min(p.lowlink, nodes[done].lowlink);
                }
            }
        }
    }

    // ---- Pass 4: propagate bottom-up over the SCC DAG ---------------------
    // Tarjan emits components in REVERSE topological order, so every callee
    // outside the current SCC is already final by the time we get here.
    //
    // Within an SCC the members are assumed OPTIMISTIC (CONST, terminating) and
    // refined to a fixpoint -- gcc's approach, and the only one that gives a
    // useful answer for mutual recursion, where a pessimistic seed makes every
    // member NEITHER by circular reasoning.
    PROFILE("purity::propagateAndPublish");
    for (const auto& comp : sccs) {
        // RECURSION IS NOT TERMINATION. A self-recursive or mutually recursive
        // function has no bound this analysis can establish, so it may not
        // terminate however pure it is -- gcc's `looping` says the same. Purity
        // is unaffected: `tre_fp` is a recursive function that is genuinely
        // CONST.
        const bool recursive =
            comp.size() > 1 ||
            [&] {
                const PurityNode& n = nodes[comp[0]];
                for (int c : n.callees) if (c == comp[0]) return true;
                return false;
            }();

        for (int v : comp) {
            nodes[v].result     = nodes[v].localEffect;
            nodes[v].terminates = nodes[v].localTerminates && !recursive;
            if (recursive && nodes[v].loopReason.empty())
                nodes[v].loopReason = comp.size() > 1 ? "mutual recursion" : "self-recursion";
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (int v : comp) {
                PurityNode& n = nodes[v];
                Purity eff  = n.localEffect;
                bool   term = n.localTerminates && !recursive;
                for (int c : n.callees) {
                    const Purity was = eff;
                    eff = meet(eff, nodes[c].result);
                    if (eff != was && n.demotedBy.empty()) {
                        n.demotedBy = std::string("callee ")
                                    + nodes[c].fn->callable->mangledName.c_str();
                    }
                    if (!nodes[c].terminates) {
                        term = false;
                        if (n.loopReason.empty())
                            n.loopReason = std::string("callee ")
                                         + nodes[c].fn->callable->mangledName.c_str();
                    }
                }
                if (eff != n.result || term != n.terminates) {
                    n.result     = eff;
                    n.terminates = term;
                    changed      = true;
                }
            }
        }
    }

    // ---- Pass 5: publish, MONOTONICALLY -----------------------------------
    //
    // This runs TWICE per IR: once before the per-function flood, because the
    // Ssa::CsePureCalls consumer is a pipeline pass and needs the fact to exist
    // by then, and once at the end of the backend, because that is where the
    // .pmod is written and where the IR is final.
    //
    // The early run sees PRE-DROP-ELABORATION IR, and drop elaboration inserts
    // DROPs -- which are NEITHER. So the early answer can in principle be PURER
    // than the truth, and that is the one direction that miscompiles rather than
    // merely missing an optimization.
    //
    // Publishing monotonically closes that: a re-run may only WEAKEN a fact,
    // never strengthen one. Any consumer that already acted on the early answer
    // acted on something at least as conservative as the final one, and the late
    // run still tightens the value the .pmod records. `regressions` counts where
    // the two actually disagreed, so the assumption is measured on every compile
    // rather than argued.
    size_t regressions = 0;
    for (PurityNode& n : nodes) {
        CallableInfo* ci = n.fn->callable;
        if (replace) {
            // A weaker answer than an earlier run's means a consumer inside this component may
            // have acted on the stronger one: counted, as the monotonic path counts it.
            if (ci->purityComputed &&
                (meet(ci->purity, n.result) != ci->purity || (ci->alwaysTerminates && !n.terminates)))
                ++regressions;
            ci->purity           = n.result;
            ci->alwaysTerminates = n.terminates;
            ci->purityComputed   = true;
            continue;
        }
        if (!ci->purityComputed) {
            ci->purity           = n.result;
            ci->alwaysTerminates = n.terminates;
            ci->purityComputed   = true;
            continue;
        }
        const Purity now = meet(ci->purity, n.result);
        if (now != ci->purity || (ci->alwaysTerminates && !n.terminates)) ++regressions;
        ci->purity           = now;
        ci->alwaysTerminates = ci->alwaysTerminates && n.terminates;
    }

    static const bool report = kPurityReport.asBool();
    if (report) {
        auto name = purityName;
        // Name the IR this report is for. There is one inferPurity run per IR
        // compiled -- each module, then the program -- and without saying which,
        // "only one report appeared" is unattributable: it could mean modules
        // skip the pass, or that they were served from cache and never compiled.
        ISymbol owner;
        for (const PurityNode& n : nodes)
            if (!n.fn->callable->module.empty()) { owner = n.fn->callable->module; break; }
        std::fprintf(stderr,
                     "[purity] %s=%p first-module=%s : %zu function(s), %zu SCC(s),"
                     " %zu weakened-on-rerun; summaries: %zu kept, %zu made, %zu of a body not pipelined\n",
                     ir ? "ir" : "component", ir ? (const void*)ir : (const void*)(nodes.empty() ? nullptr : nodes[0].fn),
                     owner.empty() ? "(script)" : owner.c_str(),
                     nodes.size(), sccs.size(), regressions, use.kept, use.made, use.unpipelined);
        {
            std::string ops;
            for (const std::string& m : unmodelledCensus()) {
                if (!ops.empty()) ops += " ";
                ops += m;
            }
            std::fprintf(stderr, "[purity] unmodelled opcodes seen: %s\n",
                         ops.empty() ? "(none)" : ops.c_str());
        }
        for (const PurityNode& n : nodes) {
            const CallableInfo* ci = n.fn->callable;
            // local= is what the BODY alone said, before callees were folded in.
            // Printing both is what separates "this body stores" from "a callee
            // does" without a second run at a different point in the pass.
            std::string line = std::string("[purity]   ") + name(n.result)
                + (n.terminates ? " terminates " : " may-loop   ")
                + ci->mangledName.c_str() + " @"
                + (ci->module.empty() ? "(script)" : ci->module.c_str())
                + "  local=" + name(n.localEffect);
            if (!n.demotedBy.empty())  line += "  demoted-by: " + n.demotedBy;
            if (!n.loopReason.empty()) line += "  loops: " + n.loopReason;
            std::fprintf(stderr, "%s\n", line.c_str());
        }

        // IMPORTED callables that carry a fact but have no body here. This is
        // the main hazard, and it is invisible in the
        // list above by construction: a consumer never materializes most of
        // what it imports, so if the .pmod round-trip is broken these simply
        // read back NEITHER and everything still "works", just conservatively.
        // Printing them is the only way to see the difference.
        // (A whole IR's run only: a component's leaves are its callees, not the imports.)
        size_t imported = 0;
        if (ir) for (const auto& cip : ir->callables.allCallables()) {
            const CallableInfo* ci = cip.get();
            if (!ci || nodeOf.count(ci)) continue;
            if (ci->purity == Purity::NEITHER && !ci->alwaysTerminates) continue;
            ++imported;
            std::string line = std::string("[purity]   imported ") + name(ci->purity)
                + (ci->alwaysTerminates ? " terminates " : " may-loop   ")
                + ci->mangledName.c_str() + " @"
                + (ci->module.empty() ? "(script)" : ci->module.c_str());
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        if (ir)
            std::fprintf(stderr, "[purity] %zu imported callable(s) carried a fact across the pmod\n",
                         imported);
    }
}
