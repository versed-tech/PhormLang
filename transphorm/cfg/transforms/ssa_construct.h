#pragma once

// ============================================================================
// SSA Construction
// ============================================================================
//
// Converts a CFG with virtual registers into Static Single Assignment form
// using the Cytron-Ferrante-Rosen-Wegman-Zadeck algorithm (TOPLAS 1991):
//
//   1. Per virtual register v, compute the set of blocks where v is defined.
//   2. Place phi nodes at the iterated dominance frontier of those blocks.
//   3. Walk the dominator tree; for each block, rename defs to fresh SSA
//      names and uses to the most recent dominating definition (stack of
//      defs). Fill phi inputs as we leave each block to its successors.
//
// Input contract: a CFG with reachability + dominance computed; per-block
// dominance frontiers populated. Virtual registers (>= 16) are renamed;
// physical registers (0..15) are passed through unchanged -- this pass
// intentionally treats them as opaque "external" values, so it can run on
// post-CC-lowering IR.
//
// Output: SSA-form IR — every virtual register has exactly one definition,
// phi nodes (OpRegistry::PHI) at the IDF of multi-defined variables. Function's
// frameMaxValueId is updated to reflect the highest fresh name allocated.
//
// SSA destruction (phi_destruct.h) is the inverse and must run before module
// serialization or JIT — OpRegistry::PHI is in-process only, see the header
// comment in ir_ops.h.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class SsaConstructor {
public:
    bool run(CFG& cfg, AnalysisManager& am);
};

