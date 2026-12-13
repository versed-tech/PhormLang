#pragma once

class AnalysisManager;
class VRegMinter;
struct CFG;

// Ssa::ReductionCost's insertion half (ssa_pipeline.cpp): a `mov cost ; call __check_preempt` at
// each loop head of a function an actor reaches (the cost a seed the pass stamps over) and at the
// entry of one on a call cycle, where none is yet. Drop elaboration runs it first under the kill
// unwind (actor-kill-unwind), so each check has its unwind edge before the drops are placed. True
// if it inserted one.
bool insertCalleeChargeChecks(CFG& cfg, AnalysisManager& am, VRegMinter& minter);
