#include <transphorm/cfg/transforms/lowering_clobber_check.h>

#include <inphorm/ir_ops.h>                // opToString
#include <inphorm/operand_constraints.h>   // registerWrites
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>                  // hwIndex
#include <inphorm/x64_regs.h>

#include <transphorm/callable_registry.h>   // builtins(): the preserving thunks
#include <transphorm/ir_access.h>           // siteWrittenPhysRegs, clobbersYmmUpperHalves
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/jit_emit_context.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>         // isCondJumpOp, renderInstr

#include <transphorm/cfg/transforms/emit_passes.h>
#include <transphorm/cfg/verify.h>

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

// The lowering's code: runs of instructions in blocks, the first being where the op stood.
struct LoweredSpan {
    BasicBlock* blk;
    size_t begin;
    size_t end;
    bool exitsAtEnd;   // the op's own sequence, or the tail's prefix: past it is the op's successor
};

static std::vector<LoweredSpan> loweredSpans(const LowerCtx& ctx) {
    std::vector<LoweredSpan> spans;
    if (ctx.replaced) {
        spans.push_back({&ctx.currentBlock, ctx.instrIndex, ctx.instrIndex + ctx.replacedCount, true});
        return spans;
    }
    if (!ctx.tail) return spans;   // the op is still there: emitLowerRuntimeOps throws on it
    spans.push_back({&ctx.currentBlock, ctx.instrIndex, ctx.currentBlock.instructions.size(), false});
    for (BasicBlock* b : ctx.insertedBlocks) spans.push_back({b, 0, b->instructions.size(), false});
    const size_t tailSize = ctx.tail->instructions.size();
    if (tailSize < ctx.tailOwnSize)
        throw std::logic_error("lowering: the tail block lost instructions of its own");
    spans.push_back({ctx.tail, 0, tailSize - ctx.tailOwnSize, true});
    return spans;
}

void markLowered(LowerCtx& ctx) {
    for (const LoweredSpan& s : loweredSpans(ctx))
        for (size_t i = s.begin; i < s.end; ++i) s.blk->instructions[i].setFlag(FLAG_LOWERED);
}

constexpr int kTracked = static_cast<int>(x64::NUM_GPRS + x64::NUM_VEC_REGS);
// An entry value is one bit of SymVal::entries; the bit past them names a call's answer.
static_assert(kTracked < 64, "a SymVal names every tracked register's entry value by a bit");
constexpr uint64_t kCallAnswerBit = uint64_t{1} << kTracked;

static int trackIndex(VReg r) {
    if (x64::isPhysicalReg(r)) return r == physGpr(x64::RSP) ? -1 : hwIndex(r);
    if (x64::isPhysicalXmm(r)) return static_cast<int>(x64::NUM_GPRS) + hwIndex(r);
    return -1;
}

static VReg trackedReg(int i) {
    return i < static_cast<int>(x64::NUM_GPRS) ? physGpr(i) : physVec(i - static_cast<int>(x64::NUM_GPRS));
}

// A register's value, as far as the walk can say.
struct SymVal {
    enum class Kind : uint8_t {
        Unknown,
        Value,       // XOR of the entry values of `entries`, XOR `cst`
        TableSlot,   // the address of dispatch-table entry `cst`
        Fn,          // the address of function `cst` (a table entry loaded)
        TlsEntry,    // the address of the library's TLS entry
    };
    Kind kind = Kind::Unknown;
    uint64_t entries = 0;
    int64_t cst = 0;
    bool operator==(const SymVal&) const = default;

    static SymVal entry(int i) { return {Kind::Value, uint64_t{1} << i, 0}; }
    static SymVal constant(int64_t c) { return {Kind::Value, 0, c}; }
};

static SymVal xorOf(const SymVal& a, const SymVal& b) {
    if (a.kind != SymVal::Kind::Value || b.kind != SymVal::Kind::Value) return {};
    return {SymVal::Kind::Value, a.entries ^ b.entries, a.cst ^ b.cst};
}

struct WalkState {
    std::array<SymVal, kTracked> regs{};
    std::vector<SymVal> stack;   // back() is at [rsp]
    bool ymmUppersLost = false;
    std::string stackLost;       // why the walk lost track of RSP, if it did

    // The meet of two paths: a register two paths disagree on is unknown.
    bool meet(const WalkState& o) {
        bool changed = false;
        for (int i = 0; i < kTracked; ++i)
            if (regs[i] != o.regs[i] && regs[i].kind != SymVal::Kind::Unknown) {
                regs[i] = {};
                changed = true;
            }
        if (stack.size() != o.stack.size()) {
            if (stackLost.empty()) {
                stackLost = "two paths meet with different stack depths";
                changed = true;
            }
        } else {
            for (size_t k = 0; k < stack.size(); ++k)
                if (stack[k] != o.stack[k] && stack[k].kind != SymVal::Kind::Unknown) {
                    stack[k] = {};
                    changed = true;
                }
        }
        if (o.ymmUppersLost && !ymmUppersLost) ymmUppersLost = changed = true;
        if (!o.stackLost.empty() && stackLost.empty()) {
            stackLost = o.stackLost;
            changed = true;
        }
        return changed;
    }
};

struct LoweringWalk {
    const LowerCtx& ctx;
    const Instruction& op;
    PhysRegSet declared;
    uint32_t thunkIds[2] = {UINT32_MAX, UINT32_MAX};

    std::vector<LoweredSpan> spans;
    std::unordered_map<const BasicBlock*, size_t> spanOfBlock;   // entered at its start
    std::vector<WalkState> entryState;   // per span, the meet of the paths into it
    std::vector<bool> reached;
    std::vector<size_t> work;

    PhysRegSet changed{};
    bool ymmLost = false;
    std::string stackLost;

    // What the op's own call changes: for a CALL, what its caller's allocator assumed (the
    // callee's mask under ipa-clobber, InstrAccess::callSiteClobbers); for any other call
    // inside a lowering, the ABI's caller-saved set.
    PhysRegSet callChanges = x64::kCallerSavedRegs;

    LoweringWalk(const LowerCtx& c, const Instruction& o)
        : ctx(c), op(o), declared(InstrAccess::siteWrittenPhysRegs(o, c.func)) {
        if (o.op == OpRegistry::CALL) callChanges = InstrAccess::callSiteClobbers(o);
        // A tail jump through the dispatch table loads its target into the dispatch scratch;
        // nothing is live across a terminator, and the function's mask counts the scratch.
        if (o.op == OpRegistry::TAIL_JMP) declared.add(InstrAccess::kCallDispatchScratch);
        if (const CallableRegistry* cr = c.emitCtx.callables) {
            if (const CallableInfo* t = cr->builtins().preserve_thunk) thunkIds[0] = t->funcId;
            if (const CallableInfo* t = cr->builtins().preserve_thunk_v4) thunkIds[1] = t->funcId;
        }
        spans = loweredSpans(c);
        for (size_t s = 1; s < spans.size(); ++s) spanOfBlock[spans[s].blk] = s;
        entryState.resize(spans.size());
        reached.assign(spans.size(), false);
    }

    SymVal get(const WalkState& st, VReg r) const {
        const int t = trackIndex(r);
        return t >= 0 ? st.regs[t] : SymVal{};
    }
    static void set(WalkState& st, VReg r, SymVal v) {
        const int t = trackIndex(r);
        if (t >= 0) st.regs[t] = v;
    }
    static void killAll(WalkState& st, PhysRegSet regs) {
        regs.forEach([&](VReg r) { set(st, r, {}); });
    }

    // What a call inside the lowering may change: the preserving thunks nothing, the TLS entry
    // RAX (its answer), anything else callChanges. The TLS entry's answer is a value of its
    // own, not an unknown one: lower_tls_addr swaps it with the RAX it saved by three XORs,
    // which cancel only over named values.
    void call(WalkState& st, const SymVal& target) const {
        if (target.kind == SymVal::Kind::TlsEntry) {
            set(st, physGpr(x64::RAX), SymVal{SymVal::Kind::Value, kCallAnswerBit, 0});
            return;
        }
        if (target.kind == SymVal::Kind::Fn &&
            (target.cst == thunkIds[0] || target.cst == thunkIds[1]))
            return;
        killAll(st, callChanges);
        st.ymmUppersLost = true;
    }

    // The plain register address an instruction names, if it names one.
    static std::optional<RegAddr> regAddrOf(const Instruction& in) {
        // A load from a TLS slot or through a fixup has a memory operand that is no register
        // address (memOperand refuses it).
        if (!hasMemOperand(in.op) || !std::holds_alternative<OpndAddr>(in.operand)) return std::nullopt;
        const MemOperand m = memOperand(in);
        const RegAddr* a = std::get_if<RegAddr>(&m);
        if (!a || a->index != NO_REG || a->seg != 0) return std::nullopt;
        return *a;
    }
    static std::optional<RegAddr> rspSlot(const Instruction& in) {
        std::optional<RegAddr> a = regAddrOf(in);
        if (a && a->base != physGpr(x64::RSP)) return std::nullopt;
        return a;
    }

    // An address the lowering materializes: a dispatch-table entry, the TLS entry, or a
    // plain constant.
    static SymVal addressOf(const Instruction& in, bool isMovImm) {
        if (const auto* t = std::get_if<OpndTableEntry>(&in.operand))
            return {SymVal::Kind::TableSlot, 0, static_cast<int64_t>(t->funcId)};
        if (std::holds_alternative<OpndTlsBlockFn>(in.operand)) return {SymVal::Kind::TlsEntry, 0, 0};
        if (isMovImm && std::holds_alternative<OpndAddr>(in.operand)) return SymVal::constant(in.imm);
        return {};
    }

    void transfer(WalkState& st, const Instruction& in) const {
        const VReg rsp = physGpr(x64::RSP);
        switch (in.op) {
        case Op::PUSH_R:
            st.stack.push_back(get(st, in.rs1));
            return;
        case Op::POP_R:
            if (st.stack.empty()) {
                if (st.stackLost.empty()) st.stackLost = "pops below the stack it was entered with";
                set(st, in.rd, {});
            } else {
                set(st, in.rd, st.stack.back());
                st.stack.pop_back();
            }
            return;
        case Op::ADD_RI:
        case Op::SUB_RI:
            if (in.rd == rsp) {
                if (in.rs1 != rsp || in.imm % 8 != 0) {
                    if (st.stackLost.empty()) st.stackLost = "moves RSP by " + renderInstr(in);
                    return;
                }
                const int64_t n = (in.op == Op::SUB_RI ? in.imm : -in.imm) / 8;
                for (int64_t k = 0; k < n; ++k) st.stack.push_back({});
                for (int64_t k = 0; k < -n; ++k) {
                    if (st.stack.empty()) {
                        if (st.stackLost.empty()) st.stackLost = "frees stack it did not allocate";
                        return;
                    }
                    st.stack.pop_back();
                }
                return;
            }
            break;
        case Op::MOV_RR:
            if (in.size == 8) {
                set(st, in.rd, get(st, in.rs1));
                return;
            }
            break;
        case Op::MOV_RI:
            if (in.size == 8) {
                set(st, in.rd, addressOf(in, true));
                return;
            }
            break;
        case Op::LEA_R:
            if (!std::holds_alternative<OpndAddr>(in.operand)) {
                set(st, in.rd, addressOf(in, false));
                return;
            }
            break;
        case Op::XOR_RR:
            if (in.size == 8) {
                set(st, in.rd, in.rs1 == in.rs2 ? SymVal::constant(0) : xorOf(get(st, in.rs1), get(st, in.rs2)));
                return;
            }
            break;
        case Op::MOV_RM:
            if (in.size == 8) {
                if (const std::optional<RegAddr> a = rspSlot(in)) {
                    const size_t k = static_cast<size_t>(a->disp) / 8;
                    const bool inStack = a->disp >= 0 && a->disp % 8 == 0 && k < st.stack.size();
                    set(st, in.rd, inStack ? st.stack[st.stack.size() - 1 - k] : SymVal{});
                    return;
                }
                const std::optional<RegAddr> a = regAddrOf(in);
                const SymVal base = a && a->disp == 0 ? get(st, a->base) : SymVal{};
                set(st, in.rd, base.kind == SymVal::Kind::TableSlot
                    ? SymVal{SymVal::Kind::Fn, 0, base.cst} : SymVal{});
                return;
            }
            break;
        case Op::MOV_MR:
            if (const std::optional<RegAddr> a = rspSlot(in)) {
                const size_t k = static_cast<size_t>(a->disp) / 8;
                if (a->disp >= 0 && k < st.stack.size()) st.stack[st.stack.size() - 1 - k] = {};
                return;
            }
            break;
        case Op::CALL_R:
            call(st, in.hasFlag(FLAG_CALL_DIRECT_REL32) ? SymVal{} : get(st, in.rd));
            return;
        case Op::CALL_REL32:
            call(st, {});
            return;
        case Op::VZEROUPPER:
            st.ymmUppersLost = true;
            return;
        default:
            break;
        }
        const PhysRegSet w = inphorm::registerWrites(in.core());
        if (w.contains(rsp) && st.stackLost.empty()) st.stackLost = "writes RSP by " + renderInstr(in);
        killAll(st, w);
    }

    void exitWith(const WalkState& st) {
        for (int i = 0; i < kTracked; ++i) {
            const VReg r = trackedReg(i);
            if (!declared.contains(r) && st.regs[i] != SymVal::entry(i)) changed.add(r);
        }
        // No function: the op checked is a runtime op's lowering, never an #asm block.
        if (st.ymmUppersLost && !InstrAccess::clobbersYmmUpperHalves(nullptr, op)) ymmLost = true;
        if (!st.stackLost.empty()) {
            if (stackLost.empty()) stackLost = st.stackLost;
        } else if (!st.stack.empty() && stackLost.empty()) {
            stackLost = "leaves " + std::to_string(st.stack.size()) + " slot(s) pushed";
        }
    }

    void edge(const BasicBlock* to, const WalkState& st) {
        auto it = to ? spanOfBlock.find(to) : spanOfBlock.end();
        if (it == spanOfBlock.end()) {
            exitWith(st);
            return;
        }
        const size_t s = it->second;
        if (!reached[s]) {
            reached[s] = true;
            entryState[s] = st;
            work.push_back(s);
        } else if (entryState[s].meet(st)) {
            work.push_back(s);
        }
    }

    const BasicBlock* nextInLayout(const BasicBlock* b) const {
        const auto& blocks = ctx.func.blocks;
        for (size_t i = 0; i + 1 < blocks.size(); ++i)
            if (blocks[i].get() == b) return blocks[i + 1].get();
        return nullptr;
    }

    void walkSpan(size_t s) {
        WalkState st = entryState[s];
        const LoweredSpan& sp = spans[s];
        for (size_t i = sp.begin; i < sp.end; ++i) {
            const Instruction& ins = sp.blk->instructions[i];
            if (isCondJumpOp(ins.op)) {
                edge(ins.targetBlock, st);
                continue;
            }
            if (ins.op == Op::X86_JMP) {
                edge(ins.targetBlock, st);
                return;
            }
            if (ins.op == OpRegistry::SWITCH_BR) {
                InstrAccess::forEachSuccessor(ins, [&](const BasicBlock* t) { edge(t, st); });
                return;
            }
            if (ins.op == Op::X86_RET || ins.op == Op::JMP_R || ins.op == OpRegistry::TAIL_JMP ||
                ins.op == OpRegistry::RETURN) {
                exitWith(st);
                return;
            }
            transfer(st, ins);
        }
        if (sp.exitsAtEnd) exitWith(st);
        else edge(nextInLayout(sp.blk), st);
    }

    void run() {
        if (spans.empty()) return;
        for (int i = 0; i < kTracked; ++i) entryState[0].regs[i] = SymVal::entry(i);
        reached[0] = true;
        work.push_back(0);
        while (!work.empty()) {
            const size_t s = work.back();
            work.pop_back();
            walkSpan(s);
        }
    }
};

LoweringClobbers analyzeLoweringClobbers(const LowerCtx& ctx, const Instruction& op) {
    LoweringWalk w(ctx, op);
    w.run();
    return {w.changed, w.ymmLost, w.stackLost};
}

void checkLoweringClobbers(const LowerCtx& ctx, const Instruction& op) {
    if (!phorm_verify::enabled()) return;
    const LoweringClobbers v = analyzeLoweringClobbers(ctx, op);
    if (v.clean()) return;
    std::string detail = "the lowering of `" + renderInstr(op) + "`";
    std::string regs;
    if (!v.changed.empty()) {
        v.changed.forEach([&](VReg r) {
            if (!regs.empty()) regs += ", ";
            const int8_t hw = static_cast<int8_t>(hwIndex(r));
            regs += x64::isPhysicalReg(r) ? x64::gprName(hw) : x64::xmmName(hw);
        });
        detail += " leaves " + regs + " changed, which the op does not declare it writes";
    }
    if (v.ymmUppersLost) detail += "; it zeroes the ymm upper halves (VZEROUPPER), which the op does not declare";
    if (!v.stackLost.empty()) detail += "; its stack does not balance: " + v.stackLost;
    phorm_verify::record("emit-lower", ctx.func.name.c_str(),
                         std::string(opToString(op.op)) + (regs.empty() ? "" : " " + regs),
                         "lowering-clobber", detail);
}
