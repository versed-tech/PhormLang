#include <transphorm/cfg/transforms/register_names_check.h>

#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/interference_rules.h>   // ifrules::defInterferePoint
#include <transphorm/cfg/analyses/ssa_liveness.h>         // edgeLeaveIndex
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/spill_lower.h>        // spillSlotClasses
#include <transphorm/cfg/verify.h>
#include <transphorm/cfg/verify_dataflow.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// A set of value names, kept sorted.
using RegisterNames = std::vector<VReg>;

static bool namesHave(const RegisterNames& s, VReg v) { return std::binary_search(s.begin(), s.end(), v); }
static void namesAdd(RegisterNames& s, VReg v) {
    auto it = std::lower_bound(s.begin(), s.end(), v);
    if (it == s.end() || *it != v) s.insert(it, v);
}
static void namesRemove(RegisterNames& s, VReg v) {
    auto it = std::lower_bound(s.begin(), s.end(), v);
    if (it != s.end() && *it == v) s.erase(it);
}
static void namesIntersect(RegisterNames& a, const RegisterNames& b) {
    RegisterNames out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    a = std::move(out);
}

// Per colour key (colour * 3, + 1 for XMM, + 2 for a mask) and per abstract spill slot: the
// names the location equals. `top` is the meet's identity (an unvisited back edge), not
// "nothing known".
struct RegisterNamesState {
    bool top = true;
    std::array<RegisterNames, 3 * kFileSpan> reg;
    std::unordered_map<int32_t, RegisterNames> slot;
    bool operator==(const RegisterNamesState& o) const { return top == o.top && reg == o.reg && slot == o.slot; }
};

struct RegisterNamesRun {
    const CFG& cfg;
    const Function& fn;
    const VRegToInt& gprColors;
    const VRegToInt& xmmColors;
    const VRegToInt& maskColors;
    const std::string fname;
    std::unordered_map<int32_t, SpillSlotClass> slotClass;
    std::array<int, kFileSpan> gprKeyOfPhys{};
    RegisterNamesCensus census;

    RegisterNamesRun(const CFG& c, const VRegToInt& g, const VRegToInt& x, const VRegToInt& m, bool useRsp)
        : cfg(c), fn(*c.function), gprColors(g), xmmColors(x), maskColors(m),
          fname(c.function->name.c_str()), slotClass(spillSlotClasses(c)) {
        gprKeyOfPhys.fill(-1);
        for (int col = 0; col < static_cast<int>(x64::NUM_GPRS); ++col) {
            const int p = x64::gprColorToPhys(col, useRsp);
            if (p >= 0 && p < static_cast<int>(kFileSpan)) gprKeyOfPhys[static_cast<size_t>(p)] = col * 3;
        }
    }

    // A colour's key: colour * 3, + 1 for XMM (a vector colour is its register, 0..31), + 2 for
    // a mask (colour c is k(c+1)).
    int keyOf(VReg v) const {
        if (!x64::isVirtualReg(v)) return -1;
        const int file = fn.isXmm(v) ? 1 : fn.isMask(v) ? 2 : 0;
        const int c = vrInt::get(file == 1 ? xmmColors : file == 2 ? maskColors : gprColors, v);
        return (c < 0 || c >= static_cast<int>(kFileSpan)) ? -1 : c * 3 + file;
    }
    static const char* fileName(int k) { return k % 3 == 1 ? "xmm" : k % 3 == 2 ? "mask" : "gpr"; }

    RegisterNamesState entry() const {
        RegisterNamesState s;
        s.top = false;
        auto seed = [&](VReg p) { if (const int k = keyOf(p); k >= 0) namesAdd(s.reg[static_cast<size_t>(k)], p); };
        for (VReg p : fn.paramVirtRegs) seed(p);
        seed(fn.hiddenRetPtrVReg);
        for (const auto& [v, fs] : fn.spilledParamSlots)
            if (frameSlotKind(fs) == FrameSlotKind::Spill)
                namesAdd(s.slot[static_cast<int32_t>(frameSlotIndex(fs))], v);
        return s;
    }
    static RegisterNamesState top() { return RegisterNamesState{}; }
    static void meet(RegisterNamesState& acc, const RegisterNamesState& p) {
        if (p.top) return;
        if (acc.top) { acc = p; acc.top = false; return; }
        for (size_t k = 0; k < acc.reg.size(); ++k) namesIntersect(acc.reg[k], p.reg[k]);
        for (auto it = acc.slot.begin(); it != acc.slot.end();) {
            auto jt = p.slot.find(it->first);
            if (jt == p.slot.end()) { it = acc.slot.erase(it); continue; }
            namesIntersect(it->second, jt->second);
            ++it;
        }
    }

    // A name redefined is no longer what any location held under it.
    static void forget(RegisterNamesState& st, VReg d) {
        for (RegisterNames& s : st.reg) namesRemove(s, d);
        for (auto& [slot, s] : st.slot) namesRemove(s, d);
    }

    // The names a reload from slot `s` restores: every one at a full-width slot; at a narrow
    // one, only those whose class is the slot's (SpillLower moves that width, then extends).
    RegisterNames throughSlot(int32_t s, const RegisterNames& names) const {
        auto it = slotClass.find(s);
        if (it == slotClass.end() || it->second.vec || !it->second.uniform || it->second.bytes == 8) return names;
        RegisterNames out;
        for (VReg n : names) {
            const Function::VRegType t = fn.typeOf(n);
            if (t.known && t.bytes == it->second.bytes && t.isSigned == it->second.isSigned) out.push_back(n);
        }
        return out;
    }

    // The names a register move `d <- s` leaves in d's register: what the emitted move copies.
    // COPY and an 8-byte MOV_RR copy the whole register; MOVSD_RR / MOVSS_RR its low lane, which
    // is every scalar name of that width; a narrower MOV_RR zero-extends, so only `d`. A move
    // whose source is a physical register brings no name either.
    RegisterNames moved(const Instruction& in, const RegisterNamesState& from, int kd) const {
        const int ks = keyOf(in.rs1);
        if (ks < 0) return {};
        const RegisterNames& src = from.reg[static_cast<size_t>(ks)];
        const bool full = in.op == Op::COPY || (in.op == Op::MOV_RR && in.size == 8);
        if (full) return src;
        if (in.op == Op::MOVSD_RR || in.op == Op::MOVSS_RR) {
            const uint8_t lane = in.op == Op::MOVSD_RR ? 8 : 4;
            RegisterNames out;
            for (VReg n : src) {
                const Function::VRegType t = fn.typeOf(n);
                if (t.xmm && t.known && t.bytes == lane) out.push_back(n);
            }
            return out;
        }
        // A narrow MOV_RR between two colours: the destination holds only itself. Between one
        // colour, RegRewrite drops it (a self-move, narrow ones included), so the register
        // keeps what it held.
        return ks == kd ? src : RegisterNames{};
    }

    static bool isRegisterMove(const Instruction& in) {
        return (in.op == Op::COPY || in.op == Op::MOV_RR || in.op == Op::MOVSD_RR || in.op == Op::MOVSS_RR) &&
               in.rs1 != NO_REG && in.rs2 == NO_REG;
    }

    void checkUses(const CFGBlock* blk, size_t idx, const Instruction& in, const RegisterNamesState& st, bool report) {
        if (!report) return;
        VRegList us;
        InstrAccess::getUses(in, us);
        for (VReg u : us) {
            const int k = keyOf(u);
            if (k < 0) continue;
            const RegisterNames& held = st.reg[static_cast<size_t>(k)];
            if (held.empty()) { ++census.unknownUses; continue; }
            if (namesHave(held, u)) continue;
            const std::string names = render(held);
            phorm_verify::record("register-names", fname, blockId(blk) + "[" + std::to_string(idx) + "]",
                                 "value-not-in-register",
                                 std::string(fileName(k)) + " colour " + std::to_string(k / 3) +
                                     " holds {" + names + "} but `" + renderInstr(in) + "` reads v" +
                                     std::to_string(static_cast<int>(u.num())) +
                                     ": two values on one register (a same-value excuse or a deleted copy was wrong)");
        }
    }

    // `in`'s effect on `st`, reading the locations it copies from `from`: the state before the
    // whole parallel-copy run it belongs to, or `st` itself, which is read before it is written.
    void apply(const Instruction& in, const RegisterNamesState& from, RegisterNamesState& st) const {
        // Only the prologue's `sub rsp` gets a stack probe, and the parameters, the only names
        // entry() knows, are moved to their registers after it: the probe overwrites none of them.
        if (InstrAccess::getsStackProbe(in)) return;

        // 1. What it writes, read from `from` before anything changes.
        const bool spill = in.op == OpRegistry::SPILL;
        const VReg d = spill ? NO_REG : InstrAccess::getDef(in);
        const int kd = keyOf(d);
        RegisterNames names;
        if (spill) {
            const int k = keyOf(in.rs1);
            if (k >= 0) names = from.reg[static_cast<size_t>(k)];
            if (x64::isVirtualReg(in.rs1)) namesAdd(names, in.rs1);
        } else if (kd >= 0 && in.op == OpRegistry::RELOAD) {
            auto it = from.slot.find(in.spillSlot());
            if (it != from.slot.end()) names = throughSlot(in.spillSlot(), it->second);
        } else if (kd >= 0 && isRegisterMove(in)) {
            names = moved(in, from, kd);
        }

        // 2. What it overwrites besides its own result: a call what its callee really writes,
        // anything else the physical registers it names (an #asm block's clobbers).
        PhysRegSet written;
        if (isCallOp(in.op)) {
            written = InstrAccess::callSiteClobbers(in);
        } else {
            written = InstrAccess::writtenPhysRegs(in, fn);
        }
        written.onlyFile(RegCls::Gpr).forEach([&](VReg r) {
            if (const int k = gprKeyOfPhys.at(static_cast<size_t>(hwIndex(r))); k >= 0)
                st.reg.at(static_cast<size_t>(k)).clear();
        });
        written.onlyFile(RegCls::Vec).forEach([&](VReg r) {
            st.reg.at(static_cast<size_t>(hwIndex(r) * 3 + 1)).clear();
        });
        // k0 is never allocated; k(c+1) is mask colour c.
        written.onlyFile(RegCls::Mask).forEach([&](VReg r) {
            if (hwIndex(r) > 0) st.reg.at(static_cast<size_t>((hwIndex(r) - 1) * 3 + 2)).clear();
        });

        // 3. The write.
        if (spill) {
            st.slot[in.spillSlot()] = std::move(names);
            return;
        }
        if (kd < 0) return;
        // A value that already goes by `d` -- a reload from a slot holding it, as the spills around
        // a call reload a name into its own register -- is d's value restored, not a new one: the
        // other places holding d still hold its value. Anything else redefines d.
        if (!namesHave(names, d)) forget(st, d);
        namesAdd(names, d);
        st.reg[static_cast<size_t>(kd)] = std::move(names);
    }

    static std::string render(const RegisterNames& s) {
        std::string out;
        for (VReg n : s) out += (out.empty() ? "v" : " v") + std::to_string(static_cast<int>(n.num()));
        return out;
    }

    // Under PHORM_CFG_DEBUG, on the reporting pass: what each instruction leaves in the register
    // it writes, or the slot a spill writes -- the trail a finding is read from.
    void trace(const CFGBlock* blk, size_t idx, const Instruction& in, const RegisterNamesState& st) const {
        if (!cfgDebugActive()) return;
        std::string what;
        if (in.op == OpRegistry::SPILL) {
            auto it = st.slot.find(in.spillSlot());
            what = "slot " + std::to_string(in.spillSlot()) + " {" + (it == st.slot.end() ? "" : render(it->second)) + "}";
        } else if (const int k = keyOf(InstrAccess::getDef(in)); k >= 0) {
            what = std::string(fileName(k)) + " colour " + std::to_string(k / 3) + " {" +
                   render(st.reg[static_cast<size_t>(k)]) + "}";
        } else if (!isCallOp(in.op)) {
            return;
        }
        CFG_DEBUG_PRINT("RegisterNames", "%s[%zu] %s -> %s\n", blockId(blk).c_str(), idx,
                        renderInstr(in).c_str(), what.c_str());
    }

    RegisterNamesState transferRange(const CFGBlock* blk, RegisterNamesState st, size_t end, bool report) {
        const InstrVec& ins = blk->irBlock->instructions;
        // A parallel-copy run reads every source before it writes any destination
        // (ifrules::defInterferePoint), so its members read the state from before the run.
        for (size_t idx = 0; idx < end;) {
            const size_t runEnd = std::min(ifrules::defInterferePoint(ins, idx), end);
            for (size_t j = idx; j < runEnd; ++j) checkUses(blk, j, ins[j], st, report);
            if (runEnd - idx == 1) {
                apply(ins[idx], st, st);
            } else {
                const RegisterNamesState before = st;
                for (size_t j = idx; j < runEnd; ++j) apply(ins[j], before, st);
            }
            if (report)
                for (size_t j = idx; j < runEnd; ++j) trace(blk, j, ins[j], st);
            idx = runEnd;
        }
        return st;
    }

    RegisterNamesState handOff(const CFGBlock* P, const RegisterNamesState& inP, const RegisterNamesState& outP,
                               const CFGBlock* S) {
        const size_t end = edgeLeaveIndex(P->irBlock->instructions, S->irBlock);
        if (end == P->irBlock->instructions.size() || inP.top) return outP;
        return transferRange(P, inP, end, false);
    }

    void countOneUnknownClassCopies() {
        for (const auto& blk : cfg.blocks) {
            if (!blk->reachable || !blk->irBlock) continue;
            for (const Instruction& in : blk->irBlock->instructions) {
                if (in.op != Op::COPY || InstrAccess::valueCopySource(fn, in) == NO_REG) continue;
                if (fn.typeOf(in.rd).known != fn.typeOf(in.rs1).known) ++census.oneUnknownClassCopies;
            }
        }
    }
};

RegisterNamesCensus verifyRegisterNames(const CFG& cfg, const VRegToInt& gprColors,
                                        const VRegToInt& xmmColors, const VRegToInt& maskColors,
                                        bool useRsp) {
    if (!cfg.function || !phorm_verify::enabled()) return {};
    RegisterNamesRun run(cfg, gprColors, xmmColors, maskColors, useRsp);
    run.countOneUnknownClassCopies();
    phorm_verify::forwardMust<RegisterNamesState>(
        cfg,
        [&] { return run.entry(); }, &RegisterNamesRun::top, &RegisterNamesRun::meet,
        [&](CFGBlock* b, RegisterNamesState s, bool r) {
            return run.transferRange(b, std::move(s), b->irBlock->instructions.size(), r);
        },
        [&](CFGBlock* p, const RegisterNamesState& in, const RegisterNamesState& out, const CFGBlock* s) {
            return run.handOff(p, in, out, s);
        });
    return run.census;
}
