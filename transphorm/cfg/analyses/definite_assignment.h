#pragma once

// ============================================================================
// Definite Assignment Analysis for IRGen2 Register-Based IR
// ============================================================================
//
// Ensures variables are initialized before use on all paths.
// Uses reaching definitions to check that at least one definition
// reaches each use point.
//
// Reports diagnostics for uses where no definition reaches.
//
// Dependencies: ReachabilityAnalysis, ReachingDefsAnalysis

#include <inphorm/x64_regs.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>    // Function (params, name)

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <vector>
#include <string>
#include <unordered_set>


struct UninitializedVarDiagnostic {
    VReg varId;             // Register that may be uninitialized
    CFGBlock* block;        // Block where use occurs
    size_t instrIndex;      // Index of the use instruction
    std::string message;    // Human-readable message
    int line = 0;
    int column = 0;
};

class DefiniteAssignmentAnalysis : public Analysis<std::vector<UninitializedVarDiagnostic>> {
public:
    const char* name() const override { return "DefiniteAssignment"; }

    static std::vector<DependencyRunner> dependencies() {
        return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
    }

    std::vector<UninitializedVarDiagnostic> runAnalysis(CFG& cfg, AnalysisManager& am) override {
        CFG_DEBUG_PRINT("DefiniteAssignment", "%s: starting\n", cfg.function->name.c_str());
        std::vector<UninitializedVarDiagnostic> diagnostics;

        // Reaching definitions (cached by the AnalysisManager).
        auto rdaPtr = am.getResult<ReachingDefsAnalysis>(cfg);
        const ReachingDefsResult& rda = *rdaPtr;

        // Determine parameter registers to skip (they're pre-initialized by caller)
        VRegSet paramRegs;
        size_t paramCount = cfg.function->params.size();
        size_t numRegParams = std::min(paramCount, static_cast<size_t>(x64::NUM_PARAM_REGS));
        for (size_t i = 0; i < numRegParams; ++i) {
            paramRegs.insert(physGpr(x64::PARAM_REG[i]));
        }

        // For each reachable block, check that every use has a reaching definition
        for (const auto& block : cfg.blocks) {
            if (!block->reachable) continue;

            VRegSet definedInBlock;

            size_t instrIdx = 0;
            for (const Instruction& instr : block->irBlock->instructions) {
                // Gather uses
                VRegList uses;
                InstrAccess::getUses(instr, uses);

                for (VReg use : uses) {
                    if (use == NO_REG) continue;

                    // Skip physical registers (0-15) — always "defined" by convention
                    if (!x64::isVirtualReg(use)) continue;

                    // Skip parameter registers
                    if (paramRegs.count(use)) continue;

                    // Skip if already defined earlier in this block
                    if (definedInBlock.count(use)) continue;

                    // Check if any definition reaches this use
                    auto reachingDefs = rda.getDefsReachingUse(
                        block.get(), instrIdx, use);

                    if (reachingDefs.empty()) {
                        UninitializedVarDiagnostic diag;
                        diag.varId = use;
                        diag.block = block.get();
                        diag.instrIndex = instrIdx;
                        diag.message = "Register v" + std::to_string(use.num()) +
                                      " may be used before initialization";
                        diagnostics.push_back(std::move(diag));
                    }
                }

                // Track definitions in this block
                VReg def = InstrAccess::getDef(instr);
                if (def != NO_REG) {
                    definedInBlock.insert(def);
                }

                ++instrIdx;
            }
        }

        return diagnostics;
    }
};

