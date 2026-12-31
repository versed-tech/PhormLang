#pragma once

// ============================================================================
// Loop rotation in SSA -- LLVM's LoopRotate (LoopRotationUtils.cpp, rotateLoop).
// ============================================================================
//
// A loop whose HEADER holds its exit test runs that test at the top of every iteration
// and jumps back to it from the bottom: two branches per iteration where one will do.
// Rotation copies the header into the preheader as the entry guard; the original header
// is then entered only from the latch and becomes the loop's bottom test, and the
// header's in-loop successor becomes the new header. A block goes between the guard and the
// loop (ssa-loop-rotate-preheader): LICM hoists into such a block only, and LoopIdiom and the
// vectorizer leave a loop alone without one.
//
// Pre::LoopRotation already rotates what IRGen marks `.rotcond` -- a `while (c)` whose
// test is its own block -- and it does so before SSA, which is why it can only copy one
// block verbatim. A `while (true)` loop that exits from its body is out of its reach: the
// IRGen header is a bare jump, and the body block holding the test becomes the header
// only once SimplifyCfg merges the two in SSA. heapsort's `_sift_down` is that shape, and
// msvc and clang both run its sift loop bottom-tested.
//
// The copy is block_copy.h's, so the SSA repair -- a phi wherever the header's values
// now arrive from both the guard and the bottom test -- is JumpThread's.
//
// LLVM's preconditions, adopted: more than one block; the header is exiting with exactly
// one successor inside the loop, which it alone enters; a unique preheader and a unique
// latch, the latch not exiting (otherwise the loop already tests at the bottom); the
// header at most rotation-max-header-size (16) instructions.

#include <cstddef>

// The most values a loop may carry and still be rotated (max-carried-rotate). Rotation
// keeps everything the body touches live across the back edge; past this, IRGen's
// shouldRotateLoop leaves a loop top-tested, and this pass, counting the same values in
// SSA form, must not undo that.
size_t maxCarriedForRotate();

// Whether a loop carrying `gpr` general-purpose and `xmm` XMM values may be rotated: their
// sum within maxCarriedForRotate, or under rotate-cap-per-class each within it -- the two
// are separate register files, and a loop of eight row pointers and eight broadcast
// scalars (sgemv T's eight-row update) presses neither past half. IRGen and this pass
// decide by it alike.
bool carriedFitsRotate(size_t gpr, size_t xmm);

struct CFG;
class AnalysisManager;

// Rotate every loop it can; returns how many it rotated. CFG-structure change. Gated by
// the pipeline (PipelineConfig::runLoopRotate), not here.
size_t rotateExitingHeaders(CFG& cfg, AnalysisManager& am);
