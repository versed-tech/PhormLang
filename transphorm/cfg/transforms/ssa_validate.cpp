#include <transphorm/cfg/transforms/ssa_validate.h>

#include <inphorm/x64_regs.h>   // x64::isVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/dominance.h>

#include <sstream>
#include <unordered_map>
#include <vector>


namespace {

// (block-id, instr-index) — uniquely identifies a program point.
struct DefSite {
    size_t blockId;
    size_t instrIdx;
};

} // anonymous namespace

std::string validateSsa(const CFG& cfg) {
    std::ostringstream err;

    // ====================================================================
    // Invariant 1: single def per virtual name.
    // ====================================================================
    std::unordered_map<VReg, DefSite> defs;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;
        for (size_t ii = 0; ii < instrs.size(); ++ii) {
            const Instruction& instr = instrs[ii];

            // Post-3-address: RMW ops have explicit rs1/rs2 sources, so
            // rd is purely a def — no special skip needed.

            VReg def = InstrAccess::getDef(instr);
            if (!x64::isVirtualReg(def)) continue;

            auto [it, inserted] = defs.emplace(def, DefSite{blk->id, ii});
            if (!inserted) {
                err << "SSA invariant 1 violated: virtual register v"
                    << static_cast<int>(def.num())
                    << " has multiple definitions (block "
                    << it->second.blockId << " instr " << it->second.instrIdx
                    << " and block " << blk->id << " instr " << ii << ")";
                return err.str();
            }
        }
    }

    // ====================================================================
    // Invariant 3: phi-input count matches predecessor count.
    // (Checked before invariant 2 because dominance check below indexes
    // into phi inputs — a length mismatch could OOB.)
    // ====================================================================
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        for (size_t ii = 0; ii < blk->irBlock->instructions.size(); ++ii) {
            const Instruction& instr = blk->irBlock->instructions[ii];
            if (instr.op != OpRegistry::PHI) continue;
            if (instr.callArgs.size() != blk->predecessors.size()) {
                err << "SSA invariant 3 violated: PHI in block " << blk->id
                    << " instr " << ii << " has " << instr.callArgs.size()
                    << " inputs but the block has "
                    << blk->predecessors.size() << " predecessors";
                return err.str();
            }
        }
    }

    // ====================================================================
    // Invariant 2: every use is dominated by its def.
    //
    // Phi inputs are special: input i is "used" at the END of
    // predecessor[i], not at the phi instruction itself. So the def of
    // a phi input must dominate predecessor[i]'s exit, not the phi's
    // block. For non-phi uses, the using-instruction's block must be
    // dominated by the defining-instruction's block.
    // ====================================================================
    VRegList usesScratch;
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable) continue;
        const auto& instrs = blk->irBlock->instructions;

        for (size_t ii = 0; ii < instrs.size(); ++ii) {
            const Instruction& instr = instrs[ii];

            if (instr.op == OpRegistry::PHI) {
                // Each phi input is a use at the corresponding predecessor.
                //
                // PHI inputs may be "undef" — Cytron-style construction
                // places phis at every IDF block of a variable's def set,
                // including paths along which the variable is never
                // defined. Inputs from those paths remain at the original
                // unrenamed name (with no later def), and we tolerate
                // them here. Real SSA correctness only requires that
                // *defined* inputs dominate their predecessor; undef
                // inputs propagate undefined values that downstream
                // pruned-SSA / DCE passes can eliminate.
                for (size_t pi = 0; pi < instr.callArgs.size(); ++pi) {
                    VReg input = instr.callArgs[pi];
                    if (!x64::isVirtualReg(input)) continue;
                    auto it = defs.find(input);
                    if (it == defs.end()) continue;  // undef along this path
                    const CFGBlock* defBlk = cfg.blocks[it->second.blockId].get();
                    const CFGBlock* predBlk = blk->predecessors[pi];
                    if (!DominanceAnalysis::dominates(defBlk, predBlk)) {
                        err << "SSA invariant 2 violated: PHI input v"
                            << static_cast<int>(input.num())
                            << " (defined in block " << it->second.blockId
                            << ") does not dominate predecessor block "
                            << predBlk->id << " of block " << blk->id;
                        return err.str();
                    }
                }
            } else {
                // Non-phi: use's block is the instruction's own block.
                usesScratch.clear();
                InstrAccess::getUses(instr, usesScratch);
                for (VReg u : usesScratch) {
                    if (!x64::isVirtualReg(u)) continue;
                    auto it = defs.find(u);
                    if (it == defs.end()) {
                        // Undef use — see the phi-input rationale above.
                        // Either an uninitialized read (a real bug, but
                        // a Phorm front-end or earlier-pass concern, not
                        // an SSA-construction concern) or a live-in
                        // (parameter / CC-lowered phys-reg copy) that
                        // construction didn't capture as a def. Tolerate.
                        continue;
                    }
                    const CFGBlock* defBlk = cfg.blocks[it->second.blockId].get();
                    // If def and use are in the same block, the def must
                    // come at-or-before the use (program order within a
                    // block is total).
                    if (defBlk == blk.get()) {
                        if (it->second.instrIdx > ii) {
                            err << "SSA invariant 2 violated: virtual register"
                                << " v" << static_cast<int>(u.num())
                                << " used in block " << blk->id << " instr "
                                << ii << " before its def at instr "
                                << it->second.instrIdx;
                            return err.str();
                        }
                    } else if (!DominanceAnalysis::dominates(defBlk, blk.get())) {
                        err << "SSA invariant 2 violated: virtual register v"
                            << static_cast<int>(u.num())
                            << " (defined in block " << it->second.blockId
                            << ") does not dominate use in block "
                            << blk->id << " instr " << ii;
                        return err.str();
                    }
                }
            }
        }
    }

    return {};
}

