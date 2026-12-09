#include <transphorm/cfg/analyses/unreachable.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>

// Code the compiler writes rather than the user: control flow, scope markers, and the
// function's frame teardown. IRGen puts the fall-off exit in the block that closes the
// body, so after an if/else whose arms both return, that block is unreachable and holds
// only this -- nothing to warn about.
static bool compilerOnly(const Instruction& in) {
    return isJumpOp(in.op) || in.op == OpRegistry::RETURN || in.op == OpRegistry::TAIL_JMP ||
           in.op == Op::X86_RET || isScopeMarker(in.op) || InstrAccess::isEpilogueOp(in);
}

std::vector<DependencyRunner> UnreachableCodeAnalysis::dependencies() {
    return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
}

std::vector<UnreachableCodeDiagnostic> UnreachableCodeAnalysis::runAnalysis(CFG& cfg, AnalysisManager& /*am*/) {
    CFG_DEBUG_PRINT("UnreachableCode", "%s: starting\n", cfg.function->name.c_str());
    std::vector<UnreachableCodeDiagnostic> diagnostics;

    for (auto& block : cfg.blocks) {
        if (!block->reachable) {
            // Skip empty blocks (synthesized exit blocks, etc.)
            if (block->irBlock->instructions.empty()) {
                continue;
            }

            // Skip blocks holding only what the compiler wrote (see compilerOnly).
            bool hasRealInstructions = false;
            for (const auto& instr : block->irBlock->instructions) {
                if (!compilerOnly(instr)) {
                    hasRealInstructions = true;
                    break;
                }
            }

            if (!hasRealInstructions) {
                continue;
            }

            UnreachableCodeDiagnostic diag;
            diag.kind = UnreachableCodeDiagnostic::Kind::Warning;
            diag.block = block.get();

            std::string cause = determineUnreachableCause(*block);

            diag.message = "Unreachable code in block '" + blockId(block.get()) + "'";
            if (!cause.empty()) {
                diag.message += " (" + cause + ")";
            }

            diagnostics.push_back(std::move(diag));
        }
    }

    return diagnostics;
}

std::string UnreachableCodeAnalysis::determineUnreachableCause(const CFGBlock& block) {
    for (CFGBlock* pred : block.predecessors) {
        if (pred->reachable) {
            const Instruction* term = pred->terminator();
            if (term) {
                if (term->op == OpRegistry::RETURN) {
                    return "after return statement";
                }
                if (isJumpOp(term->op) && term->op != Op::X86_JMP) {
                    return "branch condition never true for this path";
                }
            }
        }
    }

    if (block.predecessors.empty()) {
        return "no paths lead to this code";
    }

    return "";
}

