#pragma once

// ============================================================================
// Loop idiom: a counted loop whose only effect is a strided store of one value
// becomes a single MEM_FILL (LLVM LoopIdiomRecognize's memset / memset_pattern,
// processLoopStridedStore).
// ============================================================================
//
// The shape: an innermost counted loop with a unit-step IV, entered through a
// dedicated preheader, whose body stores a loop-invariant value through an address
// that advances by exactly the store's width each iteration (up or down), and does
// nothing else -- no other memory access, no call, no live-out.
//
// The loop is VERSIONED, not replaced: the preheader computes the element count and
// the lowest address written, then branches on the element count. At least
// `fill-idiom-min-elems` goes to a block holding the MEM_FILL and jumping to the
// exit; fewer runs the loop as before (still unrolled for short fills, where `rep
// stos`'s startup cost would lose). The threshold counts ELEMENTS, not bytes: the
// loop pays per store and `rep stos` a near-flat startup, so the crossover is an
// element count (measured ~77 for int, bench/micro/fill_crossover.phorm). A
// compile-time trip count decides that branch statically.
//
// The count is computed at the IV's own width and zero-extended: a 32-bit `int`
// span can exceed INT_MAX, and `rep stos` reads all of RCX. The formula holds only
// when the loop is ENTERED, so the pass requires that proven -- a constant trip, or
// a dominating guard on the loop's own continue test (the rotated loop's entry
// test); a do-while entered past its bound would otherwise fill a wrapped count.
//
// Returns the number of loops transformed. Mutates CFG structure (new blocks, and
// a statically decided loop pruned); the caller invalidates ChangeKind::Cfg.

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

size_t formFillIdioms(CFG& cfg, AnalysisManager& am);

// ============================================================================
// The COPY idiom: a counted loop whose only effect is copying elements becomes one
// MEM_COPY_N (LLVM LoopIdiomRecognize's memcpy, processLoopStoreOfLoopLoad).
// ============================================================================
//
// The shape is the fill's loop (innermost, unit-step IV, dedicated preheader, one exit from
// the latch, nothing live out, entry proven) whose body is one element copy: a MEM_COPY (a
// struct element), or a plain load whose value only a same-width store takes (a scalar),
// with the destination and the source both advancing by the element, the same way, and
// nothing else touching memory or with an effect.
//
// Versioned like the fill, on BYTES against a threshold by element kind. A struct element's
// loop copies field by field, so its threshold is copyTierMemcpyMin(), the copy tiers' own
// boundary. A scalar element's loop is widened by the vectorizer and beats the call further
// up, so its threshold is copy-idiom-scalar-min-bytes (768). Below the threshold the loop
// stays; a compile-time trip below it keeps the loop outright. Above it the ranges
// are tested at run time, `dst + n <= src || src + n <= dst`: a block copy of ranges that
// meet reads bytes the loop would already have overwritten, so those keep the loop too.
// MEM_COPY_N is a memcpy call after the optimizations (largeCopiesToCalls), so until then
// no alias proof sees its buffers as passed to a call.
//
// Returns the number of loops transformed; mutates CFG structure as the fill does.
size_t formCopyIdioms(CFG& cfg, AnalysisManager& am);

// ============================================================================
// The MASK-BUILD idiom
// ============================================================================
//
// A loop that builds a bitmask of a byte predicate over a fixed window -- the
// form every byte scan in regex.phorm takes, the mask PCMPEQB + PMOVMSKB
// compute:
//
//     size_t mask = 0;
//     for 0..32 : k { if (src[i + k] == a && src[i + k + m - 1] == b) { mask |= size_t(1) << k; } }
//
// Recognized: an innermost loop with an IV {0,+,1} and a constant trip of 16 or
// 32; exactly one other header phi, the mask, entering as 0; a chain of
// compare-and-branch blocks from the header, each testing ONE byte expression for
// EQUALITY with a loop-invariant value or a constant (a byte loaded at
// `start + k`, optionally ORed with a constant: the case fold), all ANDed or all
// ORed (`c == a || c == b`, memchr2); on success a block doing `mask | (1 << k)`;
// and a join phi that takes the mask unchanged from every failing edge. No store,
// no call, no side effect, and nothing but the mask used
// after the loop. Neither gcc nor LLVM recognizes this (they widen it as an OR
// reduction at the mask's width); the precedent is LLVM's LoopIdiomRecognize.
//
// Replaced by vector code in the preheader, which then
// jumps to the exit with the mask: per term a 16/32-byte load at `start`, ORed
// with the broadcast constant for a case fold, VPCMPEQB against the broadcast
// compared byte; the terms ANDed or ORed; PMOVMSKB / VPMOVMSKB into the mask. The loop
// read exactly those bytes, so the loads stay in bounds. Exact only when the
// compared value is a byte at the compare's width: a one-byte compare, or a
// constant / value proven to lie in 0..255 -- otherwise the loop is kept.
//
// `replace` false only recognizes: under the CFG debug trace it prints, per loop,
// the decline reason or what it would replace. Returns the number of loops
// REPLACED (0 when only recognizing).
size_t formMaskBuildIdioms(CFG& cfg, AnalysisManager& am, bool replace);
