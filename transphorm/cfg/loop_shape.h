#pragma once

struct LoopInfo;
struct CFGBlock;

// The blocks of a counted loop whose IV a pass recognized: the base of AffineIV and of
// UnrollInfo, which describe the same loop and so share its shape.
struct LoopShape {
    LoopInfo* loop      = nullptr;
    CFGBlock* header    = nullptr;   // holds the IV phi (and, for unrolling, the loop work)
    CFGBlock* preheader = nullptr;   // single non-back-edge predecessor of header
    CFGBlock* advance   = nullptr;   // holds the `i_next = i + step` increment
    CFGBlock* latch     = nullptr;   // single back-edge source; holds the exit test
    CFGBlock* exit      = nullptr;   // latch's non-header successor (out of loop)
};
