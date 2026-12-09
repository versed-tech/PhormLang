#pragma once

// ============================================================================
// Optimization Level
// ============================================================================

// Pipeline always runs required transforms (CC Lowering, Register Allocation).
// OptLevel controls additional optimizations:
//   O0 - No extra optimizations
//   O1 - Copy Elimination
//   O2 - Copy Elimination + future optimizations
enum class OptLevel {
    O0,  // Required transforms only
    O1,  // + Copy Elimination
    O2   // + Future optimizations (DCE, etc.)
};
