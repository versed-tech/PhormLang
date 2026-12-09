#pragma once

// ============================================================================
// Copying a whole loop: the CFG surgery loop unswitching and loop peeling share.
// ============================================================================
//
// Unswitching runs ONE of two copies, chosen by a dispatch; peeling runs the copy FIRST,
// as the loop's leading iterations. Both clone the loop region under fresh names, hand the
// exit blocks the clone's edges, merge every value read after the loop, and then settle
// the CFG -- dead-edge trimming, the clear of what the rewiring made unreachable, the phi
// fixups, the trivial-phi collapse. Only the WIRING between the two copies differs, and
// that stays with each caller:
//
//   planLoopCopy        preconditions + the snapshots, before ANY edit
//   cloneLoopRegion     the copy, with the header's phis renamed or bound to entry values
//   (caller)            retarget edges, build the copy's header phis if it keeps any,
//                       re-key `loopFix`'s header edges, fold guards
//   mergeLoopCopyExits  the exits gain the clone's edges; live-outs get merge phis
//   finishLoopCopy      rebuild, settle, apply, collapse, re-analyze, audit

#include <transphorm/ir_instruction.h>     // VReg

#include <transphorm/cfg/transforms/cfg_edit.h>                 // PhiFixup

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct CFG;
struct CFGBlock;
struct LoopInfo;
struct BasicBlock;
class AnalysisManager;
class VRegMinter;
struct MentionIndex;

// Every value defined in a loop and read by a NON-PHI instruction in one of its exit
// blocks, grouped by that exit block. Once the loop is copied each such value has two
// definitions, and each entry becomes one merge phi.
struct ExitMerges {
    CFGBlock* exit = nullptr;
    std::vector<VReg> values;
};

struct LoopCopy {
    // Planned before any edit (planLoopCopy).
    const LoopInfo* loop = nullptr;
    CFGBlock* preheader = nullptr;
    CFGBlock* latch = nullptr;
    size_t preheaderIdx = SIZE_MAX;   // the preheader's position among the header's preds
    size_t latchIdx = SIZE_MAX;
    std::vector<ExitMerges> liveOuts;
    std::vector<PhiFixup> exitFix;    // the exit blocks' phis
    std::vector<PhiFixup> loopFix;    // every loop block's phis; a caller re-keys the header's
    // The copy (cloneLoopRegion).
    std::unordered_map<VReg, VReg> map;            // original -> clone, seeded entries included
    std::vector<VReg> headerPhis;                   // the original header's phi results, in order
    std::unordered_map<CFGBlock*, BasicBlock*> blockMap;
    std::unordered_map<BasicBlock*, BasicBlock*> irClone;
    BasicBlock* cloneHeader = nullptr;
    BasicBlock* cloneLatch = nullptr;
    // Everything to apply in finishLoopCopy, in order.
    std::vector<PhiFixup> fixups;
};

// nullptr when `L` can be copied, else why not. Must run before any edit: a loop value
// that cannot be merged has to DECLINE the transform, and once a clone exists declining is
// no longer available. It reads every block outside the loop, which a copy's own
// finishLoopCopy outweighs; a caller planning without copying (a probe, a decline) passes
// its current `mentions` to planLoopCopyIndexed instead, which reads only the blocks naming
// the loop's values, for the same answer.
const char* planLoopCopy(CFG& cfg, const LoopInfo* L, LoopCopy& lc);
const char* planLoopCopyIndexed(CFG& cfg, const LoopInfo* L, LoopCopy& lc, const MentionIndex& mentions);

// What the clone's header does with the original header's phis.
enum class CloneHeader {
    FreshPhis,     // the copy stays a loop: each phi gets a fresh name the caller defines
    EntryValues,   // the copy is the FIRST iteration: each phi is its preheader value
    LatchValues,   // the copy is the NEXT iteration, on the back edge: each phi is its latch value
};

// Clone the loop region. False when the cloner refuses the region (a decline).
bool cloneLoopRegion(CFG& cfg, LoopCopy& lc, CloneHeader mode, const char* suffix,
                     VRegMinter& minter, const char* tag);

// The wiring a loop run as ONE OF TWO COPIES needs (unswitching, versioning), after
// cloneLoopRegion(FreshPhis): the preheader's edge into the header now enters `dispatch`,
// and each copy gets its own preheader, entered from the dispatch, so LICM can still hoist
// into either (a two-way block is no hoist target). The clone header's phis are built --
// preheader edge from `clonePh`, back edge from the clone latch -- and the original
// header's preheader edge is re-keyed to `origPh`. `dispatch` is left EMPTY: the caller
// emits its test, a Jcc and a JMP to the two preheaders.
struct LoopDispatch {
    BasicBlock* dispatch = nullptr;
    BasicBlock* origPh = nullptr;
    BasicBlock* clonePh = nullptr;
};
LoopDispatch makeLoopDispatch(CFG& cfg, LoopCopy& lc, const char* dispatchLabel,
                              const char* origPhLabel, const char* clonePhLabel,
                              const char* tag);

// The exit blocks gain the clone's exiting edges, and every live-out a merge phi.
void mergeLoopCopyExits(CFG& cfg, LoopCopy& lc, VRegMinter& minter, const char* tag);

// Settle the CFG after the caller's rewiring: append `loopFix`, rebuild, clear what became
// unreachable, apply the fixups, collapse the phis the rewiring made trivial, re-run loop
// analysis. `lc.loop` dangles afterwards.
void finishLoopCopy(CFG& cfg, AnalysisManager& am, LoopCopy& lc, const VRegMinter& minter,
                    const char* tag);

// The loop's instructions, phis and NOPs excluded: what a copy of it costs.
int64_t loopInstrCount(const LoopInfo* L);

// Replace a block's `[... cmp][jcc -> A][jmp -> B]` tail with one unconditional jump: how a
// guard whose outcome is known in a copy is folded.
void foldGuardToJump(const CFG& cfg, BasicBlock* blk, BasicBlock* target);

// The loop whose header is `h`, or nullptr. A copy re-runs loop analysis (finishLoopCopy),
// so a LoopInfo* does not survive it; a transform that copies a loop more than once
// re-finds it by its header block, which does.
LoopInfo* loopWithHeader(CFG& cfg, BasicBlock* h);

// Copy `L` onto its own back edge: the latch's back edge enters the copy, and the copy's
// latch closes the loop into the original header, so one trip round the loop now runs the
// body twice. Every exit the copy has is kept. The caller may edit the copy (lc.irClone)
// before mergeLoopCopyExits + finishLoopCopy settle it. nullptr on success, else why not,
// with nothing edited.
const char* cloneOnBackEdge(CFG& cfg, LoopInfo* L, LoopCopy& lc, VRegMinter& minter,
                            const char* suffix, const char* tag);

// Run a copy of `L` FIRST, for at most `trips` trips round it, then the loop itself from
// where the copy stopped: the preheader enters `<header><suffix>.test`, which heads the
// copy with its header phis and a count of the trips left; when none is, those phis enter
// the loop through `<header><suffix>.done`. Every exit the copy has is kept, so a loop that
// leaves within `trips` iterations never reaches the original. The caller then runs
// mergeLoopCopyExits + finishLoopCopy. nullptr on success, else why not, with nothing edited.
const char* cloneAsBoundedPrefix(CFG& cfg, LoopInfo* L, LoopCopy& lc, VRegMinter& minter, int64_t trips,
                                 const char* suffix, const char* tag);
