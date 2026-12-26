#pragma once

// ============================================================================
// Copy forwarding -- a local written and then copied whole is written in place.
// ============================================================================
//
// `Big z; z.a = k; *dst = z;` builds z in the frame and copies it out: every byte is
// stored twice and loaded once. When the block that holds the copy also holds the writes
// that give the copied bytes their value, those writes are repeated on the destination at
// the copy and the copy goes. The temporary's own writes are then dead, and dead-store
// elimination, which runs next, removes them with the temporary (LLVM's MemCpyOptimizer
// does the fill-then-copy case as a memset of the destination; its copy elision is SROA's).
//
// The writes are REPLAYED at the copy, never moved up to where the temporary took them:
// the destination then changes at exactly the point it did, so nothing between the
// temporary's writes and the copy can observe a difference, and no question arises of
// what may alias the destination there.
//
// THE CALL SLOT. `d = f(...)` returns into a temporary that is then copied into d: when
// the temporary is only f's hidden return destination and only the copy reads it, f returns
// into d itself, provided f cannot reach d (its address never leaves the function), nothing
// between the call and the copy touches either, and d is aligned as f's result. Any size:
// the robots narrowphase copied a 5 KB result after every pair call (LLVM MemCpyOpt's
// call-slot optimization).
//
// Declined, each traced:
//   * the source is not an exact range of a frame local whose address stays in the
//     function, or is longer than 64 bytes;
//   * anything else reads those bytes (a load, another copy, a call that can reach them):
//     the temporary would keep its writes and the destination would repeat them;
//   * the bytes are not all written in the copy's block before it (a value carried in
//     from another block or the previous iteration), or by something other than a plain
//     register or immediate store or a zero fill lying wholly inside the range.
//
// Off-switch: `copy-forward=0`.

#include <transphorm/cfg/analysis.h>

class CopyForward : public TransformBase {
public:
    const char* name() const override { return "CopyForward"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
