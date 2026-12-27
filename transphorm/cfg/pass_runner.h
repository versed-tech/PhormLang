#pragma once

#include <transphorm/cfg_pass_timer.h>       // cfg_pass_timer::Scope (per-pass timing)

#include <transphorm/cfg/analysis.h>                // AnalysisManager (invalidate / ensure) + AnalysisId
#include <transphorm/cfg/cfg.h>                     // CFG::optLevel
#include <transphorm/cfg/pass_outcome.h>            // PassOutcomeScope (--flag pass-outcomes)
#include <transphorm/cfg/pass_registry.h>          // passDesc / passPreservesSsa / passRunsAt / PassDesc.changeKind
#include <transphorm/cfg/verify.h>                  // phorm_verify::checkStrictSsa

// ============================================================================
// runSsaPass -- the single funnel every SSA-pipeline pass routes through.
//
// It centralises four things every pass site needs:
//   1. per-pass TIMING under the registry's trace name,
//   2. running the pass BODY (which mutates the IR and returns whether it changed
//      anything -- the body no longer performs its own invalidation),
//   3. declarative INVALIDATION + field re-warm from the registry's changeKind
//      column (see rewarmFieldBacked), and
//   4. phase-gated strict-SSA VERIFICATION -- only when the pass changed IR and
//      belongs to a phase where strict-SSA must hold (passPreservesSsa).
//
// The strict-SSA verifier self-gates on PHORM_VERIFY, so a production compile
// pays only one predicted-not-taken branch per pass. `body` returns bool
// "modified" (mirrors TransformBase::run's contract).
// ============================================================================

// Re-populate the field-backed analyses after a mutating pass. Reachability /
// Dominance / Loops write CFGBlock fields (`reachable` / `dominators` / `loop`)
// that hundreds of sites read DIRECTLY (not through getResult), so invalidating
// their cache marker is not enough -- the fields must be recomputed before the
// next direct read. A Cfg change drops all three (they are kAffectedBy = Cfg);
// an Instrs-only change leaves them intact, so nothing is re-warmed.
inline void rewarmFieldBacked(CFG& cfg, AnalysisManager& am, uint32_t changeKind) {
    if (changeKind & ChangeKind::Cfg) {
        am.ensure(AnalysisId::Reachability, cfg);   // data-keyed; no analysis header needed here
        am.ensure(AnalysisId::Dominance, cfg);
        am.ensure(AnalysisId::Loops, cfg);
    }
}

template <typename Body>
bool runSsaPass(PassId id, CFG& cfg, AnalysisManager& am, Body&& body) {
    // The pass's level column decides first: below its level the
    // pass does not run, so no pass reaches a level its table entry does not name.
    if (!passRunsAt(id, cfg.optLevel)) return false;
    const PassDesc& d = passDesc(id);
    cfg_pass_timer::Scope _timer(d.traceName);
    bool modified;
    {
        PassOutcomeScope outcome(cfg, d.traceName);
        modified = body();
        outcome.finish(modified);
    }
    if (modified) {
        cfg_pass_timer::Scope _rewarm("Pass::InvalidateRewarm");
        am.invalidate(d.changeKind);
        rewarmFieldBacked(cfg, am, d.changeKind);
    }
    if (modified && passPreservesSsa(id))
        phorm_verify::checkStrictSsa(cfg, am, d.traceName);
    if (modified) phorm_verify::checkOperandTypes(cfg, d.traceName);
    // Per-pass IR dump (dump-pass-fn), right after the verifier. UNCONDITIONAL --
    // NOT gated on `modified`/`passPreservesSsa`, so MidOpt passes (unroll,
    // const-prop, ...) where strict-SSA legitimately does not hold are dumped too.
    // Self-gates on the flag + function-name match; a no-op otherwise.
    dumpPassIr(cfg, d.traceName);
    return modified;
}
