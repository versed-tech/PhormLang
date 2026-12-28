#include <transphorm/cfg/transforms/libcall_simplify.h>

#include <inphorm/vreg_table.h>
#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <platphorm/flag_registry.h>   // Flag

#include <transphorm/callable_registry.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>           // RodataSegment
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>             // kLibcallSimplify, classifyCopyTier, copyTierScratchBytes
#include <transphorm/type_info.h>               // TypeInfo::Signature (memcpy's argument types)

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/vreg_minter.h>
#include <transphorm/cfg/ymm_legacy.h>          // firstStayingLegacyInYmm

#include <memory>
#include <variant>

Flag kWideBlockMoves{"wide-block-moves", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                     "inline copies and zero fills at the vector width of a function that holds wide vectors; =0 keeps 16 bytes"};

size_t simplifyLibCalls(CFG& cfg, const CallableRegistry& callables, const RodataSegment* rodata) {
    static const bool on = kLibcallSimplify.asBool();
    if (!on || !cfg.function) return 0;
    const bool dbg = cfgDebugActive();
    const char* fnName = cfg.function->name.c_str();

    // Each name's def, read only when it is the name's ONLY def.
    struct NameDef {
        const Instruction* in = nullptr;
        bool several = false;
        explicit operator bool() const { return in && !several; }
    };
    VRegTable<NameDef> soleDef;
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        for (Instruction& in : bp->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d == NO_REG || !x64::isVirtualReg(d)) continue;
            NameDef& def = soleDef.slot(d);
            def = { &in, def.in != nullptr };
        }
    }

    // The instruction producing `v`'s value, through full-width register copies.
    auto origin = [&](VReg v) -> const Instruction* {
        for (int hop = 0; hop < 16; ++hop) {
            const NameDef* sole = soleDef.get(v);
            if (!sole) return nullptr;
            const Instruction* def = sole->in;
            if (!isRegToRegMove(def->op) || (def->size != 0 && def->size != 8)) return def;
            if (def->rs1 == NO_REG || !x64::isVirtualReg(def->rs1)) return def;
            v = def->rs1;
        }
        return nullptr;
    };
    auto constOf = [&](VReg v, int64_t& k) -> bool {
        const Instruction* def = origin(v);
        if (!def || def->op != Op::MOV_RI) return false;
        k = def->imm;
        return true;
    };

    size_t folded = 0;
    std::unique_ptr<VRegMinter> minter;   // only when a MEM_COPY needs a scratch
    const CallableInfo* memcpyFn = callables.builtins().mem_copy;
    // Two rounds: a strlen folded in the first is the constant size a memcpy reads in the
    // second, and the def pointers stay valid because every rewrite is in place.
    for (int round = 0; round < 2; ++round) {
        for (auto& bp : cfg.blocks) {
            if (!bp->irBlock) continue;
            for (Instruction& in : bp->irBlock->instructions) {
                if (in.op != OpRegistry::CALL) continue;
                const CallableInfo* callee = callTargetOf(in, callables);
                if (!callee) continue;

                if (round == 0 && rodata && callee->kind == CallableInfo::ImplKind::EXTERN &&
                    callee->externFunc && callee->externFunc->symbolName == ISYM("strlen") &&
                    in.callArgs.size() == 1) {
                    const VReg result = InstrAccess::getDef(in);
                    const Instruction* src = origin(in.callArgs[0]);
                    if (result == NO_REG || !src || src->op != OpRegistry::RODATA_ADDR) continue;
                    const OpndRodata* ro = std::get_if<OpndRodata>(&src->operand);
                    size_t len = 0;
                    if (!ro || !rodata->constantCStrLen(static_cast<uint32_t>(ro->offset), len)) continue;
                    if (dbg) CFG_DEBUG_PRINT("LibcallSimplify", "%s: strlen(rodata+%d) -> %zu\n",
                                             fnName, (int)ro->offset, len);
                    in = Instr::mov_ri(result, static_cast<int64_t>(len));
                    ++folded;
                    continue;
                }

                if (round == 1 && callee == memcpyFn && in.callArgs.size() == 3 &&
                    InstrAccess::getDef(in) == NO_REG) {
                    int64_t n = 0;
                    if (!constOf(in.callArgs[2], n) || n < 0) continue;
                    if (n == 0) {
                        if (dbg) CFG_DEBUG_PRINT("LibcallSimplify", "%s: memcpy of 0 bytes -> nothing\n", fnName);
                        in = Instr::nop();
                        ++folded;
                        continue;
                    }
                    const CopyTier tier = classifyCopyTier(static_cast<size_t>(n));
                    bool isXmm = false;
                    // The large tier has no scratch: it becomes the call again in
                    // largeCopiesToCalls.
                    const uint8_t scratchBytes = tier == CopyTier::Memcpy ? 0 : copyTierScratchBytes(tier, isXmm);
                    VReg scratch = NO_REG;
                    if (scratchBytes != 0) {
                        if (!minter) minter = std::make_unique<VRegMinter>(cfg);
                        // The tier's scratch, as IRGen mints it for the same MEM_COPY.
                        scratch = isXmm ? minter->mintXmmChunk(scratchBytes)
                                        : minter->mint(scratchBytes, /*isSigned=*/false);
                    }
                    if (dbg) CFG_DEBUG_PRINT("LibcallSimplify", "%s: memcpy of %lld bytes -> MEM_COPY\n",
                                             fnName, (long long)n);
                    in = Instr::mem_copy(scratch, in.callArgs[0], in.callArgs[1],
                                         static_cast<size_t>(n));
                    ++folded;
                }
            }
        }
    }
    return folded;
}

size_t widenBlockMoves(CFG& cfg) {
    static const bool on = kWideBlockMoves.asBool();
    if (!on || !cfg.function || !cfg.function->holdsWideVectors()) return 0;
    std::unique_ptr<VRegMinter> minter;
    size_t widened = 0;
    for (auto& bp : cfg.blocks) {
        if (!bp->reachable || !bp->irBlock) continue;
        for (Instruction& in : bp->irBlock->instructions) {
            const bool copy = in.op == OpRegistry::MEM_COPY;
            if ((!copy && in.op != OpRegistry::MEM_ZERO) || in.imm < 32) continue;
            const size_t n = static_cast<size_t>(in.imm);
            if (copy ? classifyCopyTier(n) != CopyTier::Vec128 : classifyZeroTier(n) != ZeroTier::Vec128) continue;
            if (widened == 0 && firstStayingLegacyInYmm(cfg)) return 0;   // it would run against dirty upper halves
            const uint8_t W = n >= 64 && cfg.function->vectorBytes >= 64 ? 64 : 32;
            if (!minter) minter = std::make_unique<VRegMinter>(cfg);
            in.rd = minter->mintVector(W);
            in.size = W;
            ++widened;
        }
    }
    if (widened && cfgDebugActive())
        CFG_DEBUG_PRINT("LibcallSimplify", "%s: %zu inline copies / zero fills at the function's vector width\n",
                        cfg.function->name.c_str(), widened);
    return widened;
}

size_t largeCopiesToCalls(CFG& cfg, const CallableRegistry& callables) {
    const CallableInfo* memcpyFn = callables.builtins().mem_copy;
    const CallableInfo* memsetFn = callables.builtins().mem_set;
    const TypeInfo::Signature& cpySig = memcpyFn->signature;
    const TypeInfo::Signature& setSig = memsetFn->signature;
    std::unique_ptr<VRegMinter> minter;
    size_t made = 0;
    for (auto& bp : cfg.blocks) {
        if (!bp->irBlock) continue;
        InstrVec& ins = bp->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            // A runtime-length copy is always the call: its count is already a register.
            if (ins[i].op == OpRegistry::MEM_COPY_N) {
                ins[i] = Instr::call(memcpyFn, {ins[i].rs1, ins[i].rs2, ins[i].rs3},
                                     {cpySig[1], cpySig[2], cpySig[3]}, NO_REG, false, -1, nullptr);
                ++made;
                continue;
            }
            const bool copy = ins[i].op == OpRegistry::MEM_COPY;
            if (!copy && ins[i].op != OpRegistry::MEM_ZERO) continue;
            const int64_t n = ins[i].imm;
            if (n <= 0) continue;
            if (copy ? classifyCopyTier(static_cast<size_t>(n)) != CopyTier::Memcpy
                     : classifyZeroTier(static_cast<size_t>(n)) != ZeroTier::Memzero)
                continue;
            if (!minter) minter = std::make_unique<VRegMinter>(cfg);
            const VReg size = minter->mint(8, /*isSigned=*/false);
            InstrVec with;
            if (copy) {
                with.push_back(Instr::mov_ri(size, n));
                with.push_back(Instr::call(memcpyFn, {ins[i].rs1, ins[i].rs2, size}, {cpySig[1], cpySig[2], cpySig[3]},
                                           NO_REG, false, -1, nullptr));
            } else {
                const VReg zero = minter->mint(4, /*isSigned=*/true);   // memset's `int` fill byte
                with.push_back(Instr::mov_ri(zero, 0));
                with.push_back(Instr::mov_ri(size, n));
                with.push_back(Instr::call(memsetFn, {ins[i].rs1, zero, size}, {setSig[1], setSig[2], setSig[3]},
                                           NO_REG, false, -1, nullptr));
            }
            ins[i] = with[0];
            ins.insert(ins.begin() + static_cast<std::ptrdiff_t>(i) + 1, with.begin() + 1, with.end());
            i += with.size() - 1;
            ++made;
        }
    }
    if (made && cfgDebugActive())
        CFG_DEBUG_PRINT("LibcallSimplify", "%s: %zu MEM_COPY_N / large MEM_COPY / MEM_ZERO -> memcpy / memset\n",
                        cfg.function ? cfg.function->name.c_str() : "?", made);
    return made;
}
