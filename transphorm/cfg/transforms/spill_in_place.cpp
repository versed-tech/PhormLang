#include <transphorm/cfg/transforms/spill_in_place.h>

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/transforms/cfg_edit.h>   // replaceVRegUse, cfgEdgeInsertPoint

#include <unordered_set>
#include <vector>

bool spillVregInPlace(CFG& cfg, VReg v, int32_t slot,
                      VRegMinter& minter, uint32_t& numReloads) {
    numReloads = 0;
    if (!x64::isVirtualReg(v)) return false;

    // Pre-pass: locate v's def. A PHI-defined v is a *spilled phi* —
    // owned by SpilledPhiLower -- reject so the
    // caller picks a different victim. Require a (non-phi) def here.
    bool hasNonPhiDef = false;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (auto& in : blk->irBlock->instructions) {
            if (in.op == OpRegistry::PHI) {
                if (in.rd == v) return false;  // spilled-phi: not ours
                continue;
            }
            if (InstrAccess::getDef(in) == v) hasNonPhiDef = true;
        }
    }
    if (!hasNonPhiDef) return false;

    // ---- Pass A: STORE-after-def + reload-at-use for NON-phi uses.
    // Phis are passed through unchanged here; their operand reads are
    // edge values, handled in Pass B.
    VRegList uses;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        auto& instrs = blk->irBlock->instructions;
        InstrVec out;
        out.reserve(instrs.size() + 4);
        for (auto& in : instrs) {
            if (in.op == OpRegistry::PHI) {
                out.push_back(in);
                continue;
            }
            uses.clear();
            InstrAccess::getUses(in, uses);
            bool usesV = false;
            for (VReg u : uses) {
                if (u == v) { usesV = true; break; }
            }
            if (usesV) {
                // The temp holds v reloaded from v's OWN slot, so it takes v's whole
                // class -- the XMM-file membership AND the width. Without the width
                // this reload reads 8 bytes from a slot the spill wrote narrow and
                // SpillLower has to widen the slot; that pairing is what `mintLike`
                // is (vreg_minter.h).
                VReg t = minter.mintLike(v);
                out.push_back(Instr::reload(t, slot));
                replaceVRegUse(in, v, t);
                ++numReloads;
            }
            const bool defsV = (InstrAccess::getDef(in) == v);
            out.push_back(in);
            if (defsV) {
                out.push_back(Instr::spill(v, slot));
            }
        }
        instrs = std::move(out);
    }

    // ---- Pass B: phi-operand edge spill. For every phi P whose
    // callArgs[i] is v, reload v from its slot into a fresh temp at
    // the tail of predecessor i (before the branch to P's block) and
    // rewrite P.callArgs[i] to that temp. The phi then takes a
    // register value materialised on that exact edge; v itself is
    // never live across the edge. Re-scans the post-Pass-A IR (phi
    // instructions were passed through unchanged, so their callArgs
    // still reference v) and mutates phis in place / inserts reloads
    // into predecessor blocks by recomputed index.
    for (auto& blkUp : cfg.blocks) {
        CFGBlock* B = blkUp.get();
        if (!B->reachable) continue;
        auto& bInstrs = B->irBlock->instructions;
        for (size_t pidx = 0; pidx < bInstrs.size(); ++pidx) {
            Instruction& phi = bInstrs[pidx];
            if (phi.op != OpRegistry::PHI) break;  // phis at head only
            const size_t nPred = std::min(B->predecessors.size(),
                                          phi.callArgs.size());
            for (size_t i = 0; i < nPred; ++i) {
                if (phi.callArgs[i] != v) continue;
                CFGBlock* pred = B->predecessors[i];
                if (!pred || !pred->reachable) continue;
                VReg t = minter.mintLike(v);   // reloaded from v's own slot
                auto& pIns = pred->irBlock->instructions;
                size_t at = cfgEdgeInsertPoint(*pred->irBlock, B->irBlock);
                pIns.insert(pIns.begin() + at, Instr::reload(t, slot));
                phi.callArgs[i] = t;
                ++numReloads;
            }
        }
    }

    return true;   // the high-water publish is the minter's, on every mint
}

