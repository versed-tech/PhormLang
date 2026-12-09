#pragma once

// ============================================================================
// Unreachable Code Detection for IRGen2 Register-Based IR
// ============================================================================
//
// Identifies blocks that cannot be reached from the entry point.
// Produces warnings for user code that will never execute.
//
// Common causes:
// - Code after an unconditional return
// - Branches that can never be taken
// - Dead code from constant folding
//
// Dependencies: ReachabilityAnalysis

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <string>


// Diagnostic for unreachable code
struct UnreachableCodeDiagnostic {
    enum class Kind { Warning, Note };

    Kind kind = Kind::Warning;
    CFGBlock* block;        // The unreachable block
    std::string message;    // Human-readable message

    // Source location (if available from IR)
    int line = 0;
    int column = 0;
};

class UnreachableCodeAnalysis : public Analysis<std::vector<UnreachableCodeDiagnostic>> {
public:
    const char* name() const override { return "UnreachableCode"; }

    static std::vector<DependencyRunner> dependencies();

    std::vector<UnreachableCodeDiagnostic> runAnalysis(CFG& cfg, AnalysisManager& am) override;

private:
    // Try to determine why a block is unreachable
    std::string determineUnreachableCause(const CFGBlock& block);
};

