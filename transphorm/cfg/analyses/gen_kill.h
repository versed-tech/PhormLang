#pragma once
#include <transphorm/cfg/bitvector.h>   // BitVector (held in the vectors by value)

#include <cstddef>
#include <vector>

struct CFG;

// ============================================================================
// Forward gen/kill dataflow -- the one solver for AvailableExprs and ReachingDefs
// ============================================================================
//
// Over the reachable blocks, a worklist seeded in reverse post-order:
//   in(b)  = MEET over b's reachable predecessors of out(p); empty at the entry block
//   out(b) = gen(b) | (in(b) - kill(b))
// indexed by block id. The caller sizes `in` and `out` (`width` bits each) and seeds them;
// only reachable blocks are written, and `out` must start empty.
//
// `in` IS COMMITTED ON EVERY VISIT, not only when `out` changes. Gating it miscompiles both
// clients: AvailableExprs would leave a block's availIn at its all-set seed and CSE reuse a value
// whose def does not dominate the block; ReachingDefs would freeze a loop latch's reachIn at its
// first visit and ConstProp take a loop-carried value for its initial constant. After the fixpoint every reachable block's `in` is checked against its predecessors,
// and a mismatch throws naming `who`.

enum class GenKillMeet { Union, Intersect };

void solveForwardGenKill(CFG& cfg, size_t width, GenKillMeet meet, const char* who,
                         const std::vector<BitVector>& gen, const std::vector<BitVector>& kill,
                         std::vector<BitVector>& in, std::vector<BitVector>& out);
