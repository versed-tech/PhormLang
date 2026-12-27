#pragma once

// ============================================================================
// Pass outcomes (--flag pass-outcomes): how much of the SSA pipeline's time goes to
// pass runs that change nothing.
// ============================================================================
//
// runSsaPass opens a PassOutcomeScope around each pass body and finishes it with the
// body's answer. The time splits three ways: the pass's own work, the cached analyses it
// was the first to ask for, and passes nested in it. The split matters for a pass that
// changed nothing: skipping it saves its own work, but an analysis it built stays cached
// and the next pass to ask would build it instead.
//
// --flag pass-outcomes-check also digests the function before and after each body and
// counts the answers the digest contradicts. The digests are outside every time reported.
//
// --flag pass-outcomes-fn=NAME prints each run on the functions NAME matches, in order.

#include <cstdint>

struct CFG;   // cfg/cfg.h

struct PassOutcomeScope {
    PassOutcomeScope(const CFG& cfg, const char* pass);
    ~PassOutcomeScope();
    PassOutcomeScope(const PassOutcomeScope&) = delete;
    PassOutcomeScope& operator=(const PassOutcomeScope&) = delete;

    // The body returned `modified`. Not called when the body throws: the run is then not
    // recorded.
    void finish(bool modified);

    const CFG& cfg;
    const char* pass;
    bool printed;                        // --flag pass-outcomes-fn names this function
    bool active;
    PassOutcomeScope* outer = nullptr;   // the pass running when this one started
    uint64_t enteredNs = 0;              // before the first digest
    uint64_t startNs = 0;                // after it
    uint64_t analysisNs = 0;
    uint64_t nestedNs = 0;
    uint64_t digestBefore = 0;
};

// Charges the enclosing time to the running pass's analyses. An analysis computed for
// another one is part of it, so only the outermost scope charges.
struct AnalysisOutcomeScope {
    AnalysisOutcomeScope();
    ~AnalysisOutcomeScope();
    AnalysisOutcomeScope(const AnalysisOutcomeScope&) = delete;
    AnalysisOutcomeScope& operator=(const AnalysisOutcomeScope&) = delete;

    PassOutcomeScope* charged;   // null: no pass is running, or an outer scope charges it
    uint64_t startNs = 0;
};

// The whole compile's table on stderr, the most time in unchanged runs first. Prints
// nothing when no run was recorded.
void printPassOutcomes();
