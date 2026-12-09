#pragma once

#include <cstdint>

// ============================================================================
// Selective-invalidation change categories
// ============================================================================
//
// A cached analysis is dropped by invalidate(mask) iff its `affectedBy` mask
// intersects `mask`. A pass that mutates the IR invalidates with the categories
// it actually changed, so analyses that don't depend on those categories
// survive (e.g. an instruction-only fold preserves Dominance/Loops). The
// no-arg invalidate() stays a full clear (= invalidate(ChangeKind::All)) so any
// call site not yet refined remains conservatively correct.
//
// A leaf header of its own so the pass registry (pass_registry.h) can
// carry a per-pass `changeKind` column without pulling in the full AnalysisManager.
namespace ChangeKind {
    enum : uint32_t {
        Cfg    = 1u << 0,  // blocks/edges added, removed, retargeted, or split
        Instrs = 1u << 1,  // instructions added/removed/moved — def/use SETS change
        Values = 1u << 2,  // operand values/immediates change, def/use sets intact
        All    = Cfg | Instrs | Values,
    };
}
