#include <transphorm/cfg/transforms/narrow_iv_recurrence.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_map>

namespace {

struct DefSite { CFGBlock* block = nullptr; int idx = -1; };

} // namespace

std::vector<DependencyRunner> NarrowIvRecurrence::dependencies() {
    // Pure def-use rewrite over strict SSA -- no analysis results needed.
    return {};
}

bool NarrowIvRecurrence::run(CFG& cfg, AnalysisManager& am) {
    (void)am;

    // Strict SSA: one def per vreg, so a flat map is the whole def-use answer.
    std::unordered_map<VReg, DefSite> defOf;
    for (auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (!b->reachable || !b->irBlock) continue;
        int idx = 0;
        for (const Instruction& in : b->irBlock->instructions) {
            const VReg d = InstrAccess::getDef(in);
            if (d != NO_REG) defOf[d] = DefSite{b, idx};
            ++idx;
        }
    }

    auto instrAt = [&](const DefSite& s) -> Instruction* {
        if (!s.block || !s.block->irBlock || s.idx < 0) return nullptr;
        return &s.block->irBlock->instructions[s.idx];
    };

    // The SCOPE half of an origin walk: whole-function, since strict SSA gives one
    // def per vreg. Paired with InstrAccess::traceCopyOrigin at the mirror-shape
    // case below: the walk itself is shared and only the lookup is per-caller.
    auto findDefFn = [&](VReg r) -> const Instruction* {
        auto dit = defOf.find(r);
        return dit == defOf.end() ? nullptr : instrAt(dit->second);
    };

    // Every reader of `r` observes at most `w` bytes of it. An address operand
    // reads the whole 64-bit register and so is NOT narrow; neither is a use by
    // another phi, which would carry the value somewhere this scan cannot see.
    // `skip` is the phi being rewritten, whose own argument is the thing under
    // consideration. The per-use test is InstrAccess::readsAtMostBytes.
    auto everyUseNarrow = [&](VReg r, uint8_t w, const Instruction* skip) -> bool {
        for (auto& bp2 : cfg.blocks) {
            CFGBlock* b2 = bp2.get();
            if (!b2->reachable || !b2->irBlock) continue;
            for (const Instruction& U : b2->irBlock->instructions) {
                if (&U == skip) continue;
                // An address register is a use, so getUses covers that case too.
                VRegList uses;
                InstrAccess::getUses(U, uses);
                bool readsIt = false;
                for (VReg u : uses) if (u == r) { readsIt = true; break; }
                if (!readsIt) continue;
                if (!InstrAccess::readsAtMostBytes(U, r, w)) return false;
            }
        }
        return true;
    };

    bool changed = false;
    size_t fixed = 0;

    for (auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (!b->reachable || !b->irBlock) continue;
        for (Instruction& phi : b->irBlock->instructions) {
            if (phi.op != OpRegistry::PHI) continue;
            const VReg p = phi.rd;
            if (p == NO_REG) continue;

            for (VReg arg : phi.callArgs) {
                if (arg == NO_REG || arg == p) continue;
                auto it = defOf.find(arg);
                if (it == defOf.end()) continue;
                Instruction* inc = instrAt(it->second);
                if (!inc) continue;

                // ---- MIRROR SHAPE: the phi CARRIES the widened value --------
                //
                // The case below is `add(movx(phi))` -- the increment reads a
                // widened copy, so the repair is to point the increment back at
                // the phi. The mirror is `movx(add(phi))`:
                //
                //     PHI  v42 = [v44, ...]     <- carries the WIDENED value
                //     add  v43, v42, 1          <- increment is ALREADY narrow
                //     movx v44, v43             <- widen feeds the phi AND an address
                //
                // Here the increment is already right and what is wrong is what
                // the PHI carries, so the repair is the other one: retarget the
                // phi ARGUMENT to the narrow add. The widen stays where it is and
                // keeps feeding the address; it just leaves the cycle.
                //
                // Both spellings cost the same thing -- the extension lands in
                // the loop-carried chain, so the recurrence is two cycles where
                // it should be one. A SENTINEL loop (`while (p[len]) ++len;`)
                // reaches this form rather than the one below because it has no
                // trip count for IV widening to work from (strlen_scalar: 103us
                // against gcc's 65 with the same four instructions, the extension
                // written back into the register the increment reads).
                if (inc->op == Op::MOVX_RR && !inc->isRdFP() &&
                    inc->size != 0 && inc->size < 8) {
                    const uint8_t w = inc->size;
                    // The widen's source, through value-transparent moves, must
                    // be a constant step off THIS phi. The copy-follow is
                    // InstrAccess::traceCopyOrigin -- copies ONLY, which is right
                    // here: a widen on this path would mean a different shape, and
                    // the walk below owns that one. `copySource` admits only
                    // MOV_RR / COPY, not the XMM moves, and none can occur here:
                    // `inc->isRdFP()` is already refused above and this is
                    // integer IV arithmetic, so no XMM move can define it.
                    const VReg src = InstrAccess::traceCopyOrigin(inc->rs1, findDefFn);
                    auto sit = defOf.find(src);
                    Instruction* nadd = (sit == defOf.end()) ? nullptr : instrAt(sit->second);
                    if (nadd && nadd->op != Op::ADD_RI && nadd->op != Op::SUB_RI)
                        nadd = nullptr;
                    if (!nadd || nadd->rs1 != p) continue;
                    // The add must ALREADY run at the narrow width. If it does
                    // not, this is the other shape and the code below owns it.
                    if (nadd->size == 0 || nadd->size > w) continue;
                    // SOUNDNESS: carrying the pre-extension value changes the
                    // phi's UPPER bits, so every reader of the phi must be
                    // narrow. An address operand reads the full 64-bit register
                    // and is therefore not narrow -- exactly the case that must
                    // decline, and the reason this cannot just assume the
                    // extension is redundant.
                    if (!everyUseNarrow(p, w, &phi)) continue;

                    CFG_DEBUG_PRINT("NarrowIV",
                        "  %s: phi v%d carried WIDENED v%d -> carry v%d at %d bytes\n",
                        cfg.function ? cfg.function->name.c_str() : "?",
                        static_cast<int>(p.num()), static_cast<int>(arg.num()),
                        static_cast<int>(nadd->rd.num()), static_cast<int>(w));
                    for (VReg& a2 : phi.callArgs)
                        if (a2 == arg) a2 = nadd->rd;
                    changed = true;
                    ++fixed;
                    continue;
                }

                // The carried value must be a constant step off something.
                if (inc->op != Op::ADD_RI && inc->op != Op::SUB_RI) continue;

                // Walk the increment's operand back to the phi through widening
                // extensions and copies (InstrAccess::traceWidenChain). The narrowest
                // widen on the way is the width the recurrence should run at, and any
                // move is crossed: the rewrite reads the phi no wider than that.
                //
                // Join phis are crossed too: an index used in only one arm of a branch
                // (`if (c) s += a[i]; else s -= a[i];`) widens `i` in place in that arm,
                // so the join merges the widened and the unwidened value and `++i`
                // reads the merge. Left alone, the loop is not even recognized as
                // counted (the latch's step is not `phi + c`). An input from anywhere
                // else (an arm assigning `i`) declines.
                const InstrAccess::WidenChain wc = InstrAccess::traceWidenChain(
                    *cfg.function, inc->rs1, p, findDefFn, false, true);
                const uint8_t narrowWidth = static_cast<uint8_t>(wc.narrowest);
                // No widen on the path means the recurrence is already narrow --
                // nothing to repair, and rewriting would be a no-op that still
                // churns the IR.
                if (!wc.reaches || narrowWidth == 0) continue;
                if (inc->rs1 == p && inc->size == narrowWidth) continue;

                // Retarget the increment to the phi at the narrow width. The
                // widened temps are untouched and keep feeding the address
                // computations; they simply leave the carried chain.
                //
                // This is the SOURCE's own arithmetic width. `int i; ++i` wraps
                // at 32 bits, and Phorm pins signed overflow to wrap, so adding
                // narrowly is what the program says. Adding at 64 bits to a
                // sign-extended value does NOT wrap at 32 -- so where the two
                // differ, the narrow add is the correct answer.
                CFG_DEBUG_PRINT("NarrowIV",
                    "  %s: carried v%d = v%d %s %lld -> read phi v%d at %d bytes\n",
                    cfg.function ? cfg.function->name.c_str() : "?",
                    static_cast<int>(arg.num()), static_cast<int>(inc->rs1.num()),
                    inc->op == Op::ADD_RI ? "+" : "-",
                    static_cast<long long>(inc->imm), static_cast<int>(p.num()),
                    static_cast<int>(narrowWidth));
                inc->rs1 = p;
                inc->size = narrowWidth;
                changed = true;
                ++fixed;
            }
        }
    }

    if (changed) {
        CFG_DEBUG_PRINT("NarrowIV", "%s: %zu carried chain(s) narrowed\n",
                        cfg.function ? cfg.function->name.c_str() : "?", fixed);
        am.invalidate(ChangeKind::Instrs);
    }
    return changed;
}
