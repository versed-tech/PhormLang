#pragma once

// ============================================================================
// VRegAudit
// ============================================================================
//
// Classifies every virtual register in the function by category and reports
// per-function counts under `CFG_DEBUG=1`. Each category is the target of one
// candidate vreg-elision technique.
//
// Run once per function, just after `SsaConstructor`, before any spill or
// coalescing pass. The IR at that point is strict SSA (one def per vreg) ;
// later passes will mutate it, so the audit numbers reflect the IRGen output
// the elisions would target.

#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>


// Per-category counts AND per-category liveness footprint (sum of
// liveness-row bits set across all per-program-point liveBefore vectors).
// A vreg falls into the FIRST matching category in the order declared
// here (mirrors production-pipeline order : structural / IRGen-time
// elisions take priority over CFG-pass-time ones).
//
// The `*_live_bits` fields are what V-scaled passes actually pay for :
// every set bit in a per-pp liveBefore vector costs one bit-test in
// liveness propagation, IFG-edge formation, etc. A vreg that's alive for
// 1 instruction contributes 1 to its category's live_bits ; a vreg
// alive for the whole function contributes thousands. The synthesised
// CFG-ms savings are weighted by this.
struct VRegAuditCounts {
    size_t total                       = 0;
    size_t single_use_to_store         = 0;
    size_t const_def                   = 0;
    size_t addr_def                    = 0;
    size_t single_block_short          = 0;
    size_t copy_chain                  = 0;
    size_t other                       = 0;
    size_t total_live_bits             = 0;
    size_t single_use_to_store_bits    = 0;
    size_t const_def_bits              = 0;
    size_t addr_def_bits               = 0;
    size_t single_block_short_bits     = 0;
    size_t copy_chain_bits             = 0;
    size_t other_bits                  = 0;
    // Regional-V analysis. For each vreg, find the nearest common
    // dominator of (defBlock, all useBlocks) -- call it the vreg's
    // "region root". The vreg is dead outside the dom-tree subtree
    // rooted there ; a region-based allocator (GCC IRA / SESE-region
    // partitioning) would only carry a bit for this vreg in PPs within
    // its region.
    //   global_bitvec_work   = numPPs * total                 (today's cost)
    //   regional_bitvec_work = sum over vregs of |v.region|   (optimal)
    //   headroom%            = 1 - regional/global
    // This is the upper bound on what an "auto-region partitioning"
    // compiler enhancement could save on per-PP bitvec width work.
    size_t global_bitvec_work          = 0;
    size_t regional_bitvec_work        = 0;
};

// Run the audit and print one `[VRegAudit]` line per function under CFG_DEBUG.
// The compiler-wide aggregate is emitted at the end of compileAll via
// `printVRegAuditSummary` (called from the IR pipeline driver).
void runVRegAudit(CFG& cfg, AnalysisManager& am);

// Compiler-wide aggregate accumulator. The `runVRegAudit` call adds its
// per-function counts in here ; `printVRegAuditSummary` dumps the totals and
// the synthesised "expected CFG-ms saved" column.
struct VRegAuditAggregate {
    size_t functions = 0;
    VRegAuditCounts totals;
    void add(const VRegAuditCounts& c);
};

VRegAuditAggregate& vregAuditAggregate();
void printVRegAuditSummary();
