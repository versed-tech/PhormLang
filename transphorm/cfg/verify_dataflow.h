#pragma once
// ---------------------------------------------------------------------------
// Shared scaffolding for the PHORM_VERIFY soundness analyses.
//
// verifyNoClobberedUse (register validity), verifyNoUninitSlotRead (frame-slot
// validity) and verifyRegisterValueIdentity (which value occupies each colour
// register) are all the SAME shape: a forward greatest-fixpoint MUST dataflow
// over the reachable CFG, followed by a reporting pass. Only the lattice and
// the entry/meet/transfer differ. `forwardMust` factors out the iteration so
// each analysis is just its lattice + three lambdas.
// ---------------------------------------------------------------------------
#include <transphorm/cfg/cfg.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace phorm_verify {

// Sweeps the last forwardMustStates on this thread took to converge (instrument).
inline thread_local size_t g_lastForwardMustSweeps = 0;

// Forward MUST greatest-fixpoint over the reachable blocks of `cfg`.
//
//   State          lattice element; must be copyable and support `==`.
//   entryFn()    -> State   value at the function-entry block (no predecessors).
//   topFn()      -> State   the meet identity (TOP); the per-block accumulator
//                           is seeded with it before folding predecessors, so
//                           meetFn(top, p) must equal p.
//   meetFn(acc,p)           fold predecessor out-state `p` into `acc` in place
//                           (acc starts at topFn()); this is the MUST meet.
//   transferFn(blk,in,report) -> State
//                           block transfer over `in`; when report==true it is
//                           the reporting pass and may emit PHORM_VERIFY
//                           findings (it must be side-effect-free otherwise).
//   edgeFn(p,inP,outP,s) -> State
//                           what predecessor `p` hands successor `s`: `outP`,
//                           unless control leaves `p` for `s` before its end
//                           (edgeLeaveIndex, ssa_liveness.h) -- then the state at
//                           that branch. The meet folds this, not `outP`.
//
// Core: run the fixpoint to convergence and return the converged {inS, outS}
// per-block state vectors (indexed by block->id; unreachable/out-of-range
// entries stay at topFn()). The 100000 guard is a runaway backstop (validity
// only ever drops). Callers either report over inS (forwardMust) or keep the
// states for their own per-edge queries -- neither re-implements the iteration.
template <class State, class EntryFn, class TopFn, class MeetFn, class TransferFn, class EdgeFn>
std::pair<std::vector<State>, std::vector<State>>
forwardMustStates(const CFG& cfg, EntryFn entryFn, TopFn topFn,
                  MeetFn meetFn, TransferFn transferFn, EdgeFn edgeFn) {
    const size_t nb = cfg.numBlocks();
    std::vector<State> inS, outS;
    inS.reserve(nb);
    outS.reserve(nb);
    for (size_t i = 0; i < nb; ++i) { inS.push_back(topFn()); outS.push_back(topFn()); }

    // REVERSE POST-ORDER, so a block's forward predecessors are settled before it and a
    // forward CFG converges in ~2 sweeps. In block-ID order a block split later (a drop
    // diamond) sits after its successors, each sweep moves facts one level, and the
    // fixpoint took one sweep per level: 252 sweeps on a 250-branch function, against 2.
    // Order changes only the sweep count, never the fixpoint (every state starts at
    // TOP). Reachable blocks the DFS did not reach follow in ID order, as before.
    std::vector<CFGBlock*> order = cfg.reversePostOrder();
    {
        std::vector<char> inOrder(nb, 0);
        for (CFGBlock* b : order) if (b->id < nb) inOrder[b->id] = 1;
        for (auto& blk : cfg.blocks)
            if (blk->reachable && blk->id < nb && !inOrder[blk->id]) order.push_back(blk.get());
    }
    bool changed = true;
    g_lastForwardMustSweeps = 0;
    for (int guard = 0; changed && guard < 100000; ++guard) {
        changed = false;
        ++g_lastForwardMustSweeps;
        for (CFGBlock* blk : order) {
            if (!blk->reachable || blk->id >= nb) continue;
            const size_t id = blk->id;
            State ni;
            if (blk->predecessors.empty()) {
                ni = entryFn();
            } else {
                ni = topFn();
                for (CFGBlock* p : blk->predecessors)
                    if (p && p->reachable && p->id < nb)
                        meetFn(ni, edgeFn(p, inS[p->id], outS[p->id], blk));
            }
            State no = transferFn(blk, ni, /*report=*/false);
            if (!(ni == inS[id]) || !(no == outS[id])) {
                inS[id] = std::move(ni);
                outS[id] = std::move(no);
                changed = true;
            }
        }
    }
    return {std::move(inS), std::move(outS)};
}

// Runs the fixpoint to convergence, then one reporting pass over the converged
// in-states.
template <class State, class EntryFn, class TopFn, class MeetFn, class TransferFn, class EdgeFn>
void forwardMust(const CFG& cfg, EntryFn entryFn, TopFn topFn,
                 MeetFn meetFn, TransferFn transferFn, EdgeFn edgeFn) {
    auto states = forwardMustStates<State>(cfg, entryFn, topFn, meetFn, transferFn, edgeFn);
    const std::vector<State>& inS = states.first;
    const size_t nb = cfg.numBlocks();
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || blk->id >= nb) continue;
        transferFn(blk.get(), inS[blk->id], /*report=*/true);
    }
}

}  // namespace phorm_verify
