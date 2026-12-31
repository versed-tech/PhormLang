#pragma once

// ============================================================================
// Frame locals into registers, for a target that keeps virtual registers.
//
// The native pipeline leaves IRGen's form once, in SsaPipeline, and comes back out
// with physical registers. WebAssembly has no register allocation here (the engine
// does it), so its functions were emitted from IRGen's form with every struct still
// in the frame: an inlined callee's by-value struct is a memory.copy the engine
// keeps. This runs the memory half of the native pipeline on its own -- SSA in,
// scalar replacement, the load and store passes that feed on it, SSA out -- and
// hands back phi-free IR over virtual registers.
//
// Runs AFTER drop elaboration, whose destructor calls take the addresses that keep
// an owner in memory. A function with no frame is left as it is.
// ============================================================================

struct CFG;
class AnalysisManager;

// Whether the function changed (it did whenever it has a frame).
bool promoteFrameLocals(CFG& cfg, AnalysisManager& am);
