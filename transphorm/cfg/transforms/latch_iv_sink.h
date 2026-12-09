#pragma once

// ============================================================================
// Latch IV sink -- move a loop's self-recurrence update below its last use
// ============================================================================
//
// A counted loop ends with the induction variable's own update:
//
//     v58 = PHI [v73 (latch), v218 (preheader)]
//     ...                                        <- body, reads v58
//     v73 = v58 + 8                              <- HERE, at instruction 17
//     ...                                        <- body, still reads v58
//     v193 = ... [base + v58*4 + 28]             <- last read of v58, at 131
//
// v73's live range opens at 17 and v58's does not close until 131, so the two
// INTERFERE and the coalescer cannot merge the phi with its own back-edge
// argument. What survives is a copy on the back edge, and because that edge is
// critical the copy needs a block of its own:
//
//     cmp esi, edi                  clang, for the same loop:
//     jge -> exit                       addq $2, %rax
//   phi.split:                          cmpq %rax, %r13
//     mov rdi, rsi                      jne  .LBB2_5
//     jmp -> header
//
// Sinking the update below the last read of the phi closes v58's range before
// v73's opens. They no longer interfere, the coalescer merges them, and the
// update becomes the in-place `add rdi, 8` that lets the conditional branch BE
// the back edge -- one taken branch per iteration instead of a not-taken test,
// a copy and an unconditional jump.
//
// Narrow by construction: the only instruction considered is one whose operand
// is the phi it feeds (`v = phi + c`, the self-recurrence). That shape cannot
// occur outside an induction update, so the pass has no way to fire on
// unrelated code, and it strictly SHORTENS the live range it moves -- the
// operand is the phi, which is live to its last use either way.
//
// Why the update is stranded: foldAddressModes puts an unrolled copy's `+k` in
// the displacement rather than a per-copy `lea`, so the phi's last use is the
// final memory op, well after the update.

#include <transphorm/cfg/analysis.h>

class LatchIvSink : public TransformBase {
public:
    const char* name() const override { return "LatchIvSink"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies();

    bool run(CFG& cfg, AnalysisManager& am) override;
};
