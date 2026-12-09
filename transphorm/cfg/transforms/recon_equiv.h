#pragma once

// ============================================================================
// recon_equiv.h — reconstruction-equivalence verifier (PHORM_VERIFY).
//
// The generalization of verifyParamMarshal from "entry-arrival ground truth" to
// "PRE-SPILL strict-SSA ground truth." A spill pass (SPILL/RELOAD, name-reuse)
// followed by SSA reconstruction (placePhisAtIDF + renameDominatorTree) splits
// each spilled range into fresh strict-SSA names with new phis. A CORRECT
// spill+reconstruction PRESERVES the value flow: every use must still receive the
// value its pre-spill operand carried. A wrong-epoch wiring (a loop-carried phi
// operand / reload pointed at the wrong iteration's value) is invisible to every
// other verifier — the SSA is valid (dominance/undef clean), the coloring value-
// sound (RegisterValueFlow) — yet the value DELIVERED is the wrong loop iteration.
//
// Separate from belady_spill.cpp so it can be re-run at MULTIPLE pipeline
// points against the same pre-spill ground truth (e.g. immediately after
// ssaReconstruct in BeladySpiller, and again post-coloring in
// IntegratedSpillColor) to bisect which downstream stage first breaks the
// value flow.
// ============================================================================

#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/cfg.h>

#include <unordered_map>
#include <vector>

// Verify that the CURRENT CFG IR preserves the value flow of `preSpill` (the
// strict-SSA IR snapshotted at spill-pass entry). `freshToOrig` maps every name
// minted since the snapshot (by rename's inheritClass and remat's clone
// provenance) back to the pre-spill original vreg it reconstructs; `origOf`
// chases it transitively. Records any divergence via phorm_verify::record under
// check "ssa-reconstruct" / id "reconstruct-wrong-reaching".
//
// `phaseTag` (e.g. "post-recon", "post-color") is appended to the verifier
// location so multiple call sites are distinguishable in the [VERIFY] output.
//
// Honors PHORM_RECON_TRACE (substring match on function name) for per-operand
// tracing. No-op when `preSpill` is empty or the function is null.
// The strict-SSA IR at spill-pass entry AND each block's predecessor order then, both indexed
// by block id. The order is what a phi operand's position MEANS: an edge split later
// (BeladySpill's critical-edge coupling code, insertOnEdge) rebuilds edges, which legally
// reorders predecessor lists and realigns the phis with them, so comparing operand k with the
// snapshot's operand k reads a correct realignment as a wrong-epoch swap.
struct PreSpillSnapshot {
    std::vector<InstrVec> ir;
    std::vector<std::vector<const CFGBlock*>> preds;
    bool empty() const { return ir.empty(); }
    void clear() { ir.clear(); preds.clear(); }
};
PreSpillSnapshot snapshotPreSpill(const CFG& cfg);

void verifyReconstructionEquivalence(
    CFG& cfg,
    const PreSpillSnapshot& snap,
    const VRegToVReg& freshToOrig,
    const char* phaseTag);

// The pre-spill original a name reconstructs: `freshToOrig` chased transitively (a remat
// clone maps to the value it recomputes, which may itself be a renamed name).
VReg reconOrigOf(const VRegToVReg& freshToOrig, VReg v);

// A block's phis as a later check needs them once lowering has removed them: the name each
// predecessor BLOCK hands in, and the name defined. By block, not index: an edge split
// rebuilds the edges, which may reorder a block's predecessors. A block minted on an edge
// since is not a key and stands for its one predecessor (argFromEdge).
struct PhiRecord {
    VReg rd;
    std::unordered_map<const CFGBlock*, VReg> argFrom;
};
// The name `phi` takes along the edge from `p`, seeing through blocks minted on the edge;
// NO_REG when the edge is not one the phi had.
VReg argFromEdge(const PhiRecord& phi, const CFGBlock* p);
using PhiSnapshot = std::unordered_map<const CFGBlock*, std::vector<PhiRecord>>;
PhiSnapshot snapshotPhis(const CFG& cfg);

// Does every RELOAD read back the VALUE it names?
//
// The equivalence check above follows a RELOAD transparently -- it takes the reload to
// deliver origOf(rd) -- so it cannot see a slot whose bytes another value overwrote. This
// asks the slot: a forward MUST-analysis per abstract slot of the original names the slot
// is guaranteed to hold. `SPILL v` makes it {orig v}; entering a block adds each phi's
// result whose incoming argument is held (the same bits under the phi's name); the meet
// is intersection; `entrySlots` seeds what cc_lowering stores at entry. A RELOAD of a name
// not guaranteed held is recorded under "spill-slot-value".
//
// Several values share one abstract slot BY DESIGN (a phi-congruence slot class), which
// is why the slot-overlap check after colouring, comparing abstract slots, cannot see a
// sharing that went wrong. `phaseTag` names the call site in the finding.
void verifySpillSlotValues(CFG& cfg, const PhiSnapshot& phis, const VRegToVReg& freshToOrig,
                           const std::unordered_map<VReg, int32_t>& entrySlots,
                           const char* phaseTag);
