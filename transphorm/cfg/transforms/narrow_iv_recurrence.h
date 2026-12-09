#pragma once

// ============================================================================
// Narrow-IV recurrence -- keep a narrow induction variable's carried chain narrow
// ============================================================================
//
// `emitCallReturnExtension` widens a signed array index IN PLACE (`MOVX_RR rd,
// rd`), so after the first subscript the indexed VARIABLE'S value is the widened
// one and `++i` is computed on it. The widen then sits inside the loop-carried
// dependency chain:
//
//     v58 (phi) -> movx v65 -> movx v70 -> add +1 -> v73 -> v58
//
// gcc instead keeps the narrow recurrence in a 32-bit register and widens into a
// separate register whose uses are all address operands. Sign extension is
// value-preserving, so this is a LATENCY bug, not a correctness one.
//
// This pass restores gcc's shape after the fact: where a loop phi's back-edge
// value is an add/sub of a WIDENED copy of that same phi, retarget the
// increment to read the phi directly at its narrow width. The widens stay where
// they are, now feeding only addresses, off the carried chain.
//
// WHY A PASS AND NOT THE IRGEN FLAG. `PHORM_IDX_WIDEN_VALUE` does the fresh-vreg
// widen at IRGen, and it is OFF because applied blanket it regresses (qsort_int
// +12.76%): it fires on EVERY signed index while the win exists only where the
// index is a loop-carried value updated narrowly, and elsewhere it just adds a
// live value and defeats the scale fold into the SIB byte. The per-site test --
// the index is a PHI whose narrow form is live across the back edge -- is stated
// in SSA terms and cannot be checked at IRGen, where phis do not exist yet. Here
// it is exactly checkable.
//
// Placed BEFORE Ssa::Unroll so the repair happens once rather than being
// duplicated into every unrolled copy.

#include <transphorm/cfg/analysis.h>

class NarrowIvRecurrence : public TransformBase {
public:
    const char* name() const override { return "NarrowIvRecurrence"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
