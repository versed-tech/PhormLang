#pragma once

struct BitMatrix;
struct CFG;

// ============================================================================
// Forward gen/kill dataflow -- the one solver for AvailableExprs and ReachingDefs
// ============================================================================
//
// Over the reachable blocks, a worklist seeded in reverse post-order:
//   in(b)  = MEET over b's reachable predecessors of out(p); empty at the entry block
//   out(b) = gen(b) | (in(b) - kill(b))
// a row per block id, every matrix as wide as `gen`. The caller sizes `in` and `out` and seeds
// them; only reachable blocks are written, and `out` must start empty.
//
// `in` IS COMMITTED ON EVERY VISIT, not only when `out` changes. Gating it miscompiles both
// clients: AvailableExprs would leave a block's availIn at its all-set seed and CSE reuse a value
// whose def does not dominate the block; ReachingDefs would freeze a loop latch's reachIn at its
// first visit and ConstProp take a loop-carried value for its initial constant. After the fixpoint every reachable block's `in` is checked against its predecessors,
// and a mismatch throws naming `who`.

enum class GenKillMeet { Union, Intersect };

void solveForwardGenKill(CFG& cfg, GenKillMeet meet, const char* who, const BitMatrix& gen,
                         const BitMatrix& kill, BitMatrix& in, BitMatrix& out);
