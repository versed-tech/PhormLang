#pragma once

// ============================================================================
// vreg -> physreg rewrite.
// ============================================================================
//
// After IntegratedSpillColor assigns each virtual register a color in
// [0, k_class), this pass walks the IR and rewrites every virtual
// operand to its assigned physical register index. Phorm IR uses a
// single numerical space for GPR and XMM operands (0..15 for both)
// — the OP determines which register file is meant — so the rewrite
// just substitutes color values directly.
//
// Operand sites visited per instruction:
//   - rd, rs1, rs2  — primary three operand slots.
//   - callResult, retValue — RETURN / CALL result-bearing slots.
//   - callArgs[i]   — CALL argument vector.
//
// Coalescing application:
//   We do NOT apply Coalescer's decisions in this pass. Forcibly
//   remapping a merged-away vreg onto the canonical's color after
//   coloring can break the assignment (the merged-away vreg may
//   interfere with another vreg already using that color). Production
//   skips the Coalescer entirely (`run-coalescer` OFF); biased coloring
//   already prefers matching colors for copy/φ-related pairs.
//
//   After the rewrite we run a redundant-move-removal pass:
//   `mov rX, rX` (same physreg) becomes a NOP. This catches the
//   coalesce wins biased coloring naturally produces. Remaining
//   candidates the opt-in Coalescer would accept but the colorer
//   placed on different colors are simply not applied -- that is
//   intentional.
//
// Output: IR with no virtual operands. Every register reference is a
// physical register index. SPILL/RELOAD lowering is the only remaining
// IR-shape work before the IR is consumable by the emitter / interpreter.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <unordered_map>
#include <vector>


// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class RegRewrite {
public:
    // The color maps from a prior ChordalColorer run. They specify
    // vreg → physreg-index for each class. Vregs not in either map
    // are left unchanged (treated as physregs already, or unmapped
    // dead values).
    RegRewrite(const VRegToInt& gprColors,
               const VRegToInt& xmmColors,
               const VRegToInt& maskColors)
        : gprColors_(gprColors), xmmColors_(xmmColors), maskColors_(maskColors) {}

    // The colourer produces dense colour indices [0, k_class);
    // they translate to x86-64 register encodings via x64::gprColorToPhys for
    // GPRs and the IDENTITY for XMMs (colour c == XMM c). Excluded from the
    // GPR colour space: RSP always, and RBP unless frame-pointer omission
    // makes it allocatable as the LAST colour -- which is the only thing this
    // class needs to be told, hence one flag rather than a materialised map.
    void setUseRsp(bool useRsp) { useRsp_ = useRsp; }

    bool run(CFG& cfg, AnalysisManager& am);

    uint32_t numOperandsRewritten() const { return numOperandsRewritten_; }
    uint32_t numRedundantMovsRemoved() const {
        return numRedundantMovsRemoved_;
    }

private:
    const VRegToInt& gprColors_;
    const VRegToInt& xmmColors_;
    const VRegToInt& maskColors_;   // colour c is k(c+1): k0 is "unmasked"
    bool useRsp_ = false;
    uint32_t numOperandsRewritten_ = 0;
    uint32_t numRedundantMovsRemoved_ = 0;

    // Resolve a vreg through both color maps: the physical register of its file
    // (physGpr / physVec), or NO_REG if v isn't in either map.
    VReg physOf(VReg v) const;
};

