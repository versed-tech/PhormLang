#pragma once

// ============================================================================
// Wide scan: test U windows of a scan loop per iteration, with one exit test
// ============================================================================
//
//   loop { m = pure(i); if (m != 0) exit-to-candidate; i += S; while (i + c <= Bd) }
//
// The loop scan-loop-split leaves (scan_loop_split.h): an innermost loop whose path is
// free of side effects and whose one early exit is `m != 0`. gcc's
// vectorizable_early_exit (tree-vect-stmts.cc, in pass_vectorize) widens such a loop by
// OR-reducing the exit masks of its vector copies and branching once; this is that, for
// a loop whose body already IS one vector window.
//
// A new loop W runs ahead of the scan loop L, entered where L was:
//
//   W:  windows w, w+S, .., w+S(U-1): masks ORed into one register, one test.
//       zero -> w += SU and again.
//       non-zero -> THE CANDIDATE LOOP, when the loop around L is the split's outer loop
//       and its candidate path stores nothing and calls nothing: a bitmap of the windows
//       with a candidate, their masks computed again and stored to a frame slot each; walked lowest first
//       (tzcnt), the window's mask reloaded and what else of L's path the candidate path
//       reads recomputed at its position, into ONE copy of the candidate path, whose way
//       back to the outer latch clears the window's bit (blsr) and returns to the walk
//       and whose returns stay returns; then on with W. Otherwise L at w.
//   L:  unchanged; entered at w it redoes those windows one at a time and finds the
//       exact one, as gcc's scalar epilogue restarts the iteration.
//
// A window's mask may be several vectors' (64 bytes on a 32-byte target: two movemasks, one
// shifted over the other). W then ORs the vectors of every window and moves one mask, and a
// window with a candidate makes its whole mask again. What L's path computes without the
// window's position (a needle byte loaded and splatted in the loop) W computes once, ahead.
//
// THE CANDIDATE LOOP is beyond what gcc and LLVM do: both leave the vector loop on a hit
// and restart in scalar code, which RESCANS the rest of the iteration -- 2.6 us of
// memmem's 4.4 us gap to hand-written SIMD, where the round trip itself is 0.1. Its walk is a loop with ONE header (it
// holds the bitmap), so every cycle through the copy enters there. Values the outer loop carries (a count, an
// output position) are re-defined under their own names where the copy's latch edge would
// hand them back, and the shared SSA updater (ssa_rename.h) places their phis -- inside the
// region the outer header dominates, which holds both defs.
//
// L GOES FIRST AND EARNS W. Every entry -- the first, and each return from L's candidate
// path (every one, where that path stores or calls and there is no candidate loop: regex's
// `_batch_region` records each hit) -- runs L, which hands its next window to W
// after 32 of them (wide-scan-plain-windows; 128 where a window is longer than the target's
// vector, wide-scan-plain-halves): its latch compares with a bound set once per entry, and
// one compare on its exit edge tells the hand-off from the real exit. Re-entering
// W straight after a candidate would re-test windows the iteration that found it already
// passed; with hits in most groups (`the` over prose) that runs 0.75x of the plain scan.
// So a dense scan stays in L, and a sparse one pays that many single windows per hit. Fewer
// lose on scans of a few hundred bytes, which W cannot repay.
//
// W STOPS (its bounds or the end of a strip) with every window before the next one done
// -- tested, and its candidates handled -- so L must not see the last of them again: W
// leaves through a copy of L's latch for its last window, which continues to L at the
// next window when that one is in bounds and otherwise takes L's exit with L's values.
//
// BOUNDS. Window x runs in L iff (x - S) + c <= Bd, so all U windows from w do iff
// w <= Bd - K with K = S(U-1) + c - S. W is entered only when K + SU <= Bd < 2^63 (one
// signed compare): Bd - K cannot wrap, and neither can w + SU for any w <= Bd - K, so the
// latch compares the next w itself.
//
// LOADS. Windows past one that would exit are windows L never reads, and a raw pointer
// says nothing about the memory there. The only basis available is the page: a page
// holding a byte the program reads is mapped in full. Window w's loads are real reads
// (the window runs), so a load whose U-window span stays in the page of its window-w
// address is safe: `(a & 4095) <= 4096 - span`. That offset rises by SU per iteration, so
// W is STRIP-MINED: a strip head computes, per load, how far the wide loop may run before
// the offset reaches its page end, and the wide loop's latch compares with the least of
// those and the bounds limit -- one compare, as in a loop with no checks at all. A strip
// whose first window is already within a span of a page end runs its U windows one at a
// time, each exiting on its own mask -- every load then one the windows before it let the
// program reach, as in L -- and the next strip starts past them. The wide loop has one
// step and one latch, so its IV is an affine recurrence the later passes can
// strength-reduce.

#include <inphorm/encoder_instruction.h>   // VReg
#include <inphorm/vreg_map.h>
#include <inphorm/vreg_table.h>

#include <cstddef>
#include <cstdint>

struct BasicBlock;
struct CFG;
struct CFGBlock;
struct Instruction;
class AnalysisManager;

size_t widenScanLoops(CFG& cfg, AnalysisManager& am);

// The scan cycle's latch, read as the wide scan needs it: the IV steps by a positive
// constant (`next = iv + step`), the latch continues while `iv + latchOff <=u bound`, all
// at full width, and U windows' bound fits an imm32. `ivNext` is the IV's value back at the
// header; `again` is where the latch branches to go on; `alongScan` maps a value to the one
// it takes on the scan cycle -- empty once the split has run, and before it a latch phi to
// its input on the scan's edge, so the split can ask whether it would leave a loop this pass
// widens. nullptr, or why not.
struct ScanLatch {
    int64_t step = 0;
    int64_t latchOff = 0;
    VReg bound{};
};
const char* readScanLatch(const BasicBlock* again, const CFGBlock* Lt, VReg iv, VReg ivNext,
                          const VRegTable<const Instruction*>& defIns,
                          const VRegMap<VReg>& alongScan, int U, ScanLatch& out);
