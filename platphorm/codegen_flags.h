#pragma once

// Per-compile snapshot of the opt-aware CODEGEN flags (frame-pointer omission,
// tail-call frame reuse). Standalone + dependency-free so widely-included
// headers (IRGen) can hold one WITHOUT pulling the whole flag-registry machinery.
//
// Minted once per compile from that compile's OWN opt level
// (`snapshotCodegenFlags` in phorm_flags.h) and carried on the IRGen +
// PipelineConfig, so codegen policy belongs to the WORK UNIT and cannot be
// changed out from under a concurrent compile at a different level.
//
// A process compiles at ONE level; the snapshot is there on OWNERSHIP grounds:
// a codegen decision belongs to the work unit that made it, so it cannot be
// invalidated by whatever the process is configured to later, and a second
// level would be safe rather than a miscompile.
struct CodegenFlags {
    bool omitFp = false;   // frame-pointer omission (frame addressing mode)
    bool tco    = false;   // tail-call frame reuse
};
