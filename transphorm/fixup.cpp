#include <transphorm/fixup.h>

#include <platphorm/flat_map.h>
#include <platphorm/tls_runtime.h>   // phorm_tls_slot_disp, the displacement variables

#include <transphorm/callable_registry.h>
#include <transphorm/jit_emit_context.h>
#include <transphorm/op_registry.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <type_traits>

std::optional<RelocTarget> fixupTargetOf(const Instruction& in) {
    return std::visit([&](const auto& v) -> std::optional<RelocTarget> {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, OpndTableEntry> || std::is_same_v<T, OpndTableBase> ||
                      std::is_same_v<T, OpndTlsSlot> || std::is_same_v<T, OpndFuncId> ||
                      std::is_same_v<T, OpndActorIds> || std::is_same_v<T, OpndTlsBlockFn>) {
            return RelocTarget{v};
        }
        else if constexpr (std::is_same_v<T, OpndGlobal> || std::is_same_v<T, OpndRodata>) {
            if (in.op == Op::MOV_RI || in.op == Op::LEA_R) return RelocTarget{v};
            return std::nullopt;   // the unlowered GLOBAL_ADDR / RODATA_ADDR
        }
        else if constexpr (std::is_same_v<T, OpndTlsDisp>) {
            return RelocTarget{v};
        }
        // A static library's module base in the per-thread block (lower_tls_addr); on TLS_ADDR
        // itself the operand is the unlowered access.
        else if constexpr (std::is_same_v<T, OpndTls>) {
            if (in.op == Op::ADD_RI || in.op == Op::ADD_RM) return RelocTarget{v};
            return std::nullopt;
        }
        else if constexpr (std::is_same_v<T, OpndAddr> || std::is_same_v<T, OpndSlot> ||
                           std::is_same_v<T, OpndSpillSlot> ||
                           std::is_same_v<T, OpndDropType> || std::is_same_v<T, OpndMarker> ||
                           std::is_same_v<T, OpndFusedCmp>) {
            return std::nullopt;
        }
        else static_assert(kUnhandledAlternative<T>, "fixupTargetOf: an InstrOperand alternative with no arm");
    }, in.operand());
}

FixupField fixupFieldOf(const Instruction& in, const RelocTarget& t) {
    return std::visit([&](const auto& v) -> FixupField {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, RelocCallee>) return {4, true};
        else if constexpr (std::is_same_v<T, OpndTlsSlot>) return {4, false};
        // The imm32 of `mov r32, imm32`, or library code's ELF GOT load's disp32.
        else if constexpr (std::is_same_v<T, OpndFuncId>) return {4, in.op == Op::MOV_RM};
        // A library's TLS base: `add r, imm32` (COFF) or the GOT load `add r, [rip + disp32]` (ELF).
        else if constexpr (std::is_same_v<T, OpndTls>) {
            if (in.op == Op::ADD_RI) return {4, false};
            if (in.op == Op::ADD_RM) return {4, true};
            throw std::runtime_error("fixupFieldOf: a TLS base on neither ADD_RI nor ADD_RM: " +
                                     renderInstr(in));
        }
        else if constexpr (std::is_same_v<T, OpndTableEntry> || std::is_same_v<T, OpndTableBase> ||
                           std::is_same_v<T, OpndGlobal> || std::is_same_v<T, OpndRodata> ||
                           std::is_same_v<T, OpndTlsDisp> || std::is_same_v<T, OpndActorIds> ||
                           std::is_same_v<T, OpndTlsBlockFn>) {
            if (in.op == Op::MOV_RI) return {8, false};
            if (in.op == Op::LEA_R) return {4, true};
            throw std::runtime_error("fixupFieldOf: an address fixup on neither a MOV_RI nor a "
                                     "RIP-relative LEA_R: " + renderInstr(in));
        }
        else static_assert(kUnhandledAlternative<T>, "fixupFieldOf: a RelocTarget alternative with no arm");
    }, t);
}

static std::string funcText(uint32_t funcId, const CallableRegistry* callables) {
    std::string s = std::to_string(funcId);
    if (const CallableInfo* ci = callables ? callables->getByFuncId(funcId) : nullptr) {
        s += ' ';
        s += ci->mangledName.c_str();
    }
    return s;
}

std::string callNoteText(uint32_t funcId, const CallableRegistry* callables) {
    std::string s = "funcId=" + std::to_string(funcId);
    if (const CallableInfo* ci = callables ? callables->getByFuncId(funcId) : nullptr) {
        s += "  name=";
        s += ci->name.c_str();
        s += " sig=";
        s += ci->mangledName.c_str();
        s += " ovl=";
        s += std::to_string(callables->getOverloads(ci->name).size());
    }
    return s;
}

std::string fixupTargetText(const RelocTarget& t, const CallableRegistry* callables) {
    return std::visit([&](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        char buf[64];
        if constexpr (std::is_same_v<T, RelocCallee>) return "fn[" + funcText(v.funcId, callables) + "]";
        else if constexpr (std::is_same_v<T, OpndTableEntry>)
            return "&table[" + funcText(v.funcId, callables) + "]";
        else if constexpr (std::is_same_v<T, OpndTableBase>) return std::string("&table");
        else if constexpr (std::is_same_v<T, OpndActorIds>) return std::string("&actor-ids");
        else if constexpr (std::is_same_v<T, OpndTlsBlockFn>)
            return std::string(v.preemptSlots ? "&preempt-slots-fn" : "&tls-block-fn");
        else if constexpr (std::is_same_v<T, OpndGlobal>) {
            std::snprintf(buf, sizeof(buf), "+0x%x", static_cast<unsigned>(v.offset));
            return std::string("&globals(") + (v.module.empty() ? "(no-module)" : v.module.c_str()) +
                   ")" + buf;
        }
        else if constexpr (std::is_same_v<T, OpndRodata>) {
            std::snprintf(buf, sizeof(buf), "&rodata+0x%x", static_cast<unsigned>(v.offset));
            return buf;
        }
        else if constexpr (std::is_same_v<T, OpndTlsSlot>) return std::string("tcb-slot");
        else if constexpr (std::is_same_v<T, OpndTlsDisp>)
            return v.preempt < 0 ? std::string("&tcb-slot-disp")
                                 : "&preempt-slot-disp[" + std::to_string(v.preempt) + "]";
        else if constexpr (std::is_same_v<T, OpndFuncId>) return "id[" + funcText(v.funcId, callables) + "]";
        else if constexpr (std::is_same_v<T, OpndTls>)
            return std::string("tlsbase(") + (v.module.empty() ? "(own)" : v.module.c_str()) + ")+" +
                   std::to_string(v.offset);
        else static_assert(kUnhandledAlternative<T>, "fixupTargetText: a RelocTarget alternative with no arm");
    }, t);
}

size_t globalBlockBase(const FlatMap<ISymbol, size_t>* depBlockBase, size_t ownBase,
                       ISymbol module) {
    // A dependency's block base comes from the accumulator; the program's own block sits
    // after every dependency's.
    if (depBlockBase) {
        auto it = depBlockBase->find(module);
        if (it != depBlockBase->end()) return it->second;
    }
    return ownBase;
}

uint64_t jitFixupValue(const RelocTarget& t, const JitEmitContext& ctx) {
    return std::visit([&](const auto& v) -> uint64_t {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, RelocCallee>) {
            throw std::runtime_error("jitFixupValue: a direct callee (funcId " +
                                     std::to_string(v.funcId) + ") is bound by Pass 4, not at placement");
        }
        else if constexpr (std::is_same_v<T, OpndTableEntry>)
            return ctx.tableBase + static_cast<uint64_t>(v.funcId) * sizeof(void*);
        else if constexpr (std::is_same_v<T, OpndTableBase>) return ctx.tableBase;
        else if constexpr (std::is_same_v<T, OpndActorIds>) {
            if (!ctx.actorIdsBase)
                throw std::runtime_error("jitFixupValue: actor dispatch with no actor-id map");
            return ctx.actorIdsBase;
        }
        else if constexpr (std::is_same_v<T, OpndGlobal>) {
            // The offset is MODULE-LOCAL.
            return reinterpret_cast<uint64_t>(ctx.globalBase) +
                   globalBlockBase(ctx.depBlockBase, ctx.ownGlobalBase, v.module) +
                   static_cast<int64_t>(v.offset);
        }
        else if constexpr (std::is_same_v<T, OpndRodata>)
            return reinterpret_cast<uint64_t>(ctx.rodataBase) + static_cast<int64_t>(v.offset);
        else if constexpr (std::is_same_v<T, OpndTlsSlot>) {
            if (!phorm_tls_slot_offset_is_constant())
                throw std::runtime_error(
                    "jitFixupValue: in a shared library the TCB slot's offset differs per thread "
                    "(it is reached through a TLS descriptor), so JIT code cannot bake one");
            return static_cast<uint32_t>(phorm_tls_slot_disp());
        }
        else if constexpr (std::is_same_v<T, OpndTlsDisp>)
            return v.preempt < 0 ? reinterpret_cast<uint64_t>(&phorm_tls_slot_disp_value)
                                 : reinterpret_cast<uint64_t>(&phorm_preempt_slot_disp_value[v.preempt]);
        else if constexpr (std::is_same_v<T, OpndFuncId>) return v.funcId;
        else if constexpr (std::is_same_v<T, OpndTlsBlockFn>)
            throw std::runtime_error("jitFixupValue: the TLS block entry is a SysV shared "
                                     "library's (lower_tls_addr), never JIT code's");
        else if constexpr (std::is_same_v<T, OpndTls>)
            throw std::runtime_error("jitFixupValue: a TLS base fixup is a static library's "
                                     "(lower_tls_addr), never JIT code's");
        else static_assert(kUnhandledAlternative<T>, "jitFixupValue: a RelocTarget alternative with no arm");
    }, t);
}

void applyJitFixups(uint8_t* code, const std::vector<Fixup>& fixups, const JitEmitContext& ctx) {
    for (const Fixup& f : fixups) {
        if (std::holds_alternative<RelocCallee>(f.target)) continue;   // Pass 4 binds callees
        // JIT code loads its addresses whole (makeAddr); the RIP-relative form is an image's,
        // whose code and data are one linked unit. One here was lowered for the wrong output.
        if (f.pcRel)
            throw std::runtime_error("applyJitFixups: a pc-relative address of " +
                                     fixupTargetText(f.target, ctx.callables) +
                                     " in JIT code (an image's lowering)");
        const uint64_t value = jitFixupValue(f.target, ctx);
        if (f.width == 4 && (value >> 32) != 0)
            throw std::runtime_error("applyJitFixups: " + fixupTargetText(f.target, ctx.callables) +
                                     " does not fit its 4-byte field");
        std::memcpy(code + f.field, &value, f.width);   // x86-64 is little-endian
    }
}
