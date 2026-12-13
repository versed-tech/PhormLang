#pragma once

#include <functional>

class AnalysisManager;
class VRegMinter;
struct CFG;
struct CFGBlock;

// Ssa::ReductionCost's insertion half (ssa_pipeline.cpp): a `mov cost ; call __check_preempt` at
// each loop head of a function an actor reaches (the cost a seed the pass stamps over) and at the
// entry of one on a call cycle, where none is yet, and where `allowAt` allows. Drop elaboration runs it
// first under the kill unwind (actor-kill-unwind), at the heads where an owned value may be live,
// so those checks have their unwind edges before the drops are placed; ReductionCost places the
// rest after unrolling and vectorizing (a check in a loop stops both). True if it inserted one.
bool insertCalleeChargeChecks(CFG& cfg, AnalysisManager& am, VRegMinter& minter,
                              const std::function<bool(const CFGBlock*)>& allowAt);
