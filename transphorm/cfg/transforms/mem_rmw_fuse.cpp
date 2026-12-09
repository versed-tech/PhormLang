#include <transphorm/cfg/transforms/mem_rmw_fuse.h>

#include <inphorm/x64_regs.h>   // x64::isPhysicalIndex

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>    // mayClobberMemory
#include <transphorm/op_registry.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_access.h>   // forEachReachableInstrUses
#include <transphorm/cfg/cfg_debug.h>

#include <unordered_map>
#include <vector>

namespace {

bool isPlainLoad(Op op) { return op == Op::MOV_RM || op == Op::MOVX_RM; }

} // namespace

std::vector<DependencyRunner> MemRmwFuse::dependencies() { return {}; }

bool MemRmwFuse::run(CFG& cfg, AnalysisManager& am) {
    Function* fn = cfg.function;
    if (!fn) return false;
    const bool trace = cfgDebugActive();

    std::unordered_map<VReg, int> useCount;
    forEachReachableInstrUses(cfg, [&](const CFGBlock*, const Instruction&, const VRegList& uses) {
        for (VReg u : uses) if (u != NO_REG) ++useCount[u];
    });

    size_t fused = 0;

    for (auto& bptr : cfg.blocks) {
        CFGBlock* b = bptr.get();
        if (!b->reachable || !b->irBlock) continue;
        auto& ins = b->irBlock->instructions;

        // def index within this block, for walking a value back to its producer.
        std::unordered_map<VReg, size_t> defIdx;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG) defIdx[d] = i;
        }

        // Anchored on the STORE and walking BACKWARD, rather than matching three
        // adjacent instructions. The pipeline leaves reg-to-reg copies between
        // the load and the add (`MOV_RR 52, 51` in histogram_u8), so a strict
        // triple matches nothing real.
        for (size_t is = 0; is < ins.size(); ++is) {
            Instruction& st = ins[is];
            if (!isMemStore(st.op) || st.rs1 == NO_REG) continue;
            if (st.size == 0 || st.isRsFP()) continue;

            // Collect the slots this fusion consumes, so they can be NOP'd only
            // once every check has passed.
            std::vector<size_t> consumed;

            // The stored value must come from a constant add/sub.
            auto itAlu = defIdx.find(st.rs1);
            if (itAlu == defIdx.end() || itAlu->second >= is) continue;
            const size_t ib = itAlu->second;
            Instruction& alu = ins[ib];
            if (alu.op != Op::ADD_RI && alu.op != Op::SUB_RI) continue;
            if (alu.isRdFP() || useCount[st.rs1] != 1) continue;
            if (alu.size != 0 && alu.size != st.size) continue;
            consumed.push_back(ib);

            // Follow the ALU's operand back through single-use copies to a load.
            VReg cur = alu.rs1;
            size_t ia = ins.size();
            for (int guard = 0; guard < 8; ++guard) {
                auto it = defIdx.find(cur);
                if (it == defIdx.end() || it->second >= ib) break;
                if (useCount[cur] != 1) break;          // the value is observed elsewhere
                Instruction& d = ins[it->second];
                if (isRegToRegMove(d.op)) { consumed.push_back(it->second); cur = d.rs1; continue; }
                if (isPlainLoad(d.op)) { ia = it->second; }
                break;
            }
            if (ia >= ins.size()) continue;
            Instruction& ld = ins[ia];
            if (ld.isRdFP() || x64::isPhysicalIndex(ld.rd)) continue;
            consumed.push_back(ia);

            // SAME ADDRESS -- the whole aliasing argument. Compared THROUGH
            // reg-to-reg copies: the pipeline routes the store's index through a
            // `COPY 59, 48` of the load's, so a literal vreg comparison calls one
            // address two. Resolving is sound for the same reason the value walk
            // above is: in strict SSA a copy names the same value.
            //
            // A WIDEN is followed too, but only as a MATCHED PAIR: the extension
            // signature (width + signedness) is accumulated and compared, never
            // discarded. `movx(x)` is not `x` -- which is exactly why
            // canonicalizeThroughCopies refuses to look through one -- but
            // `movx.w8s(x)` IS `movx.w8s(x)`, so two indices that are identical
            // extensions of one value do name one address. The index reaches the
            // load and the store through SEPARATE widens of the same narrow value
            // (histogram_u8's `bins[d & 255] = bins[d & 255] + 1` leaves
            // `movx v78, v77` for the load and `movx v87, v86`, `v86 = mov v77`,
            // for the store); stopping at the widen would refuse the fuse and
            // leave load/inc/store (+24% on that kernel).
            //
            // The walk is InstrAccess::traceValueOrigin, with the scope as a
            // callback -- here, defs in THIS BLOCK only. Its `copySource` admits
            // only MOV_RR / COPY, not the XMM moves: every vreg reaching here is a
            // base or index of a GPR load/store (`isRdFP`/`isRsFP` are already
            // refused above), and no XMM move can define a GPR.
            //
            // WHOLE-ADDRESS, not four separate field comparisons: `[b + i*4]` and
            // `[b + off*1]` with `off = i<<2` are one address spelled two ways.
            // traceAddrOrigin normalizes the constant into a BYTE offset and the
            // shift into the scale, so both spellings compare equal here by
            // construction.
            auto findDef = [&](VReg r) -> const Instruction* {
                auto it = defIdx.find(r);
                return it == defIdx.end() ? nullptr : &ins[it->second];
            };
            if (memBaseReg(ld) == NO_REG) continue;
            if (InstrAccess::traceAddrOrigin(ld, findDef) !=
                InstrAccess::traceAddrOrigin(st, findDef)) continue;

            // Nothing may WRITE memory between the load and the store, or the
            // value we folded away is not what is there any more. Reads are
            // transparent: the location does not change until our own store.
            bool blocked = false;
            for (size_t j = ia + 1; j < is; ++j) {
                const Instruction& mid = ins[j];
                if (mayClobberMemory(mid.op)) { blocked = true; break; }
            }
            if (blocked) continue;

            // Rewrite IN THE STORE'S SLOT: the read-modify-write happens where
            // the store did, so anything between that reads this location still
            // sees the old value, exactly as before.
            Instruction f = st;
            f.op  = (alu.op == Op::ADD_RI) ? Op::ADD_MI : Op::SUB_MI;
            f.rs1 = NO_REG;          // the MI shape has NO register source
            f.imm = alu.imm;
            ins[is] = f;
            for (size_t s : consumed) ins[s] = Instr::nop();
            ++fused;
        }
    }

    if (fused) {
        if (trace)
            CFG_DEBUG_PRINT("MemRmw", "%s: fused %zu memory read-modify-write(s)\n",
                            fn->name.c_str(), fused);
        am.invalidate(ChangeKind::Instrs);
    }
    return fused != 0;
}
