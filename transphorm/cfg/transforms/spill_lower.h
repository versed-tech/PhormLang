#pragma once

// ============================================================================
// SPILL / RELOAD lowering.
// ============================================================================
//
// After the vreg->physreg rewrite (reg_rewrite.h), the IR may still contain
// `OpRegistry::SPILL` and `OpRegistry::RELOAD` with abstract slot IDs. This pass
// rewrites them to concrete MOV_MR / MOV_RM instructions targeting
// stack slots at RBP-relative byte offsets:
//
//   SPILL rs1, slot=N    →    MOV_MR rbp, [rbp + slotOffset(N)], rs1
//   RELOAD rd, slot=N    →    MOV_RM rd, [rbp + slotOffset(N)]
//
// Where `slotOffset(N)` = `slotBaseOffset - (N + 1) * 8`. Slots grow
// in the negative-RBP direction; slot 0 lives at the highest (closest
// to RBP) offset.
//
// `slotBaseOffset` is the byte offset from RBP at which slot space
// begins. The default is 0 (slot 0 at [rbp-8]), suitable for tests.
// Production wiring sets `slotBaseOffset = -localsEnd` so
// spill slots come after the locals area in the frame.
//
// Slot width: 8 bytes uniformly. XMM slots would naturally be 16 bytes.
//
// Frame size: this pass tracks `slotsBytesUsed` so the caller can
// extend the function's frame by that amount. Production wiring
// splices it into `Function::spillSlotsSize`.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <unordered_map>

// One abstract spill slot's access class, unified over every SPILL and RELOAD that names it
// (the slot's width, not an access's -- see the definition): `bytes` and `isSigned` are the
// width every access gets when `uniform`, else the slot is a full 8; `vec` is the vector width
// when some access is a vector one (0 for none). SpillLower lowers by it, and the register-names
// checker (register_names_check.h) models a reload by it.
struct SpillSlotClass { uint8_t bytes; bool isSigned; bool uniform; uint8_t vec; };
std::unordered_map<int32_t, SpillSlotClass> spillSlotClasses(const CFG& cfg);

// SSA-pipeline-internal helper. See BeladySpiller for the rationale.
class SpillLower {
public:
    // Construct with the byte offset where slot space begins (offset
    // from RBP). Default 0 — slot 0 occupies [rbp-8].
    explicit SpillLower(int32_t slotBaseOffset)
        : slotBaseOffset_(slotBaseOffset) {}

    bool run(CFG& cfg, AnalysisManager& am);

    // Number of SPILL/RELOAD instructions lowered. After a successful
    // run, the IR contains zero of either op.
    uint32_t numLowered() const { return numLowered_; }

    // Total bytes occupied by slots (max_slot_id + 1) × 8. Caller
    // adds this to the function's frame size.
    int32_t slotsBytesUsed() const { return slotsBytesUsed_; }

private:
    int32_t slotBaseOffset_;
    uint32_t numLowered_ = 0;
    int32_t slotsBytesUsed_ = 0;
};

