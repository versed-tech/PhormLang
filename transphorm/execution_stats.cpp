#include <transphorm/execution_stats.h>

#include <platphorm/flat_map.h>

#include <transphorm/phorm_flags.h>   // kProfileOutput

#include <fstream>
#include <iomanip>
#include <algorithm>
#include <map>
#include <set>

// Static member definitions
const char* ExecutionStats::s_outputPath = nullptr;

void ExecutionStats::initialize() {
    // One read, and one object to point at: s_outputPath points into this static.
    static const std::string profileOutput = kProfileOutput.asStr();
    s_outputPath = profileOutput.empty() ? nullptr : profileOutput.c_str();
    if (g_profiling_enabled && s_outputPath) {
        std::cerr << "[Profiler] Output to: " << s_outputPath << "\n";
    }
}

void ExecutionStats::start() {
    if (!g_profiling_enabled) return;
    startTime_ = std::chrono::high_resolution_clock::now();
    totalCycles_ = rdtsc();
}

void ExecutionStats::stop() {
    if (!g_profiling_enabled) return;
    totalCycles_ = rdtsc() - totalCycles_;
}

void ExecutionStats::recordInstructionCycles(Op op, uint64_t cycles) {
    auto& stats = opStats_[static_cast<size_t>(op)];
    stats.count++;
    stats.cycles += cycles;
}

void ExecutionStats::enterFunction(ISymbol name) {
    uint64_t now = rdtsc();

    // Record caller->callee edge
    if (!callStack_.empty()) {
        ISymbol caller = callStack_.back().name;
        uint64_t key = packEdgeKey(caller, name);
        callEdges_[key].count++;
    }

    callStack_.push_back({name, now, 0});
}

void ExecutionStats::exitFunction(ISymbol name) {
    if (callStack_.empty()) return;

    uint64_t now = rdtsc();
    auto& frame = callStack_.back();

    if (frame.name == name) {
        uint64_t elapsed = now - frame.startCycles;

        auto& stats = functionStats_[name];
        stats.callCount++;
        stats.totalCycles += elapsed;
        stats.selfCycles += elapsed - frame.childCycles;

        // Record cycles on caller->callee edge
        if (callStack_.size() >= 2) {
            ISymbol caller = callStack_[callStack_.size() - 2].name;
            uint64_t key = packEdgeKey(caller, name);
            callEdges_[key].totalCycles += elapsed;
        }

        // Propagate our total time as child time to parent
        callStack_.pop_back();
        if (!callStack_.empty()) {
            callStack_.back().childCycles += elapsed;
        }
    }
}

void ExecutionStats::recordHeapAlloc(size_t bytes) {
    if (!g_profiling_enabled) return;
    heapAllocCount_++;
    heapAllocBytes_ += bytes;
}

void ExecutionStats::recordStackAlloc(size_t bytes) {
    if (!g_profiling_enabled) return;
    stackAllocCount_++;
    stackAllocBytes_ += bytes;
}

std::string ExecutionStats::formatBytes(uint64_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + " B";
    if (bytes < 1024 * 1024) return std::to_string(bytes / 1024) + " KB";
    return std::to_string(bytes / (1024 * 1024)) + " MB";
}

void ExecutionStats::reportCallTree(std::ostream& out) {
    if (callEdges_.empty()) return;

    // Build adjacency: caller -> [(callee, edge)]
    // Use ISymbol index as key for the adjacency map
    struct EdgeInfo {
        ISymbol callee;
        uint64_t count;
        uint64_t totalCycles;
    };
    std::map<uint32_t, std::vector<EdgeInfo>> adjacency;
    std::set<uint32_t> allCallees;

    for (const auto& [key, edge] : callEdges_) {
        uint32_t callerIdx = static_cast<uint32_t>(key >> 32);
        uint32_t calleeIdx = static_cast<uint32_t>(key & 0xFFFFFFFF);
        ISymbol callee = ISymbol::fromIndex(calleeIdx);
        adjacency[callerIdx].push_back({callee, edge.count, edge.totalCycles});
        allCallees.insert(calleeIdx);
    }

    // Find roots: callers that are not callees (or pick top by total cycles)
    std::vector<uint32_t> roots;
    for (const auto& [callerIdx, edges] : adjacency) {
        if (allCallees.find(callerIdx) == allCallees.end()) {
            roots.push_back(callerIdx);
        }
    }

    // If no root found (all functions are both callers and callees, e.g. recursion),
    // pick the function with the highest total cycles
    if (roots.empty() && !functionStats_.empty()) {
        ISymbol best;
        uint64_t bestCycles = 0;
        for (const auto& [sym, stats] : functionStats_) {
            if (stats.totalCycles > bestCycles) {
                bestCycles = stats.totalCycles;
                best = sym;
            }
        }
        if (!best.empty()) {
            roots.push_back(best.index());
        }
    }

    out << "CALL TREE\n";
    out << "--------------------------------------------------------------------------------\n";

    // Recursive tree printer with depth limit
    std::set<uint32_t> visited;  // prevent infinite recursion
    struct TreePrinter {
        std::ostream& out;
        const std::map<uint32_t, std::vector<EdgeInfo>>& adj;
        const FlatMap<ISymbol, FunctionStats>& funcStats;
        std::set<uint32_t>& visited;

        void print(uint32_t nodeIdx, int depth, uint64_t callCount, uint64_t edgeCycles) {
            ISymbol name = ISymbol::fromIndex(nodeIdx);
            std::string indent(depth * 2, ' ');

            if (depth == 0) {
                // Root node
                auto it = funcStats.find(name);
                uint64_t total = it != funcStats.end() ? it->second.totalCycles : 0;
                out << indent << name.c_str() << "  " << total << " total cycles\n";
            } else {
                out << indent << name.c_str()
                    << "  " << callCount << " calls"
                    << "  " << edgeCycles << " cycles\n";
            }

            // Don't recurse into already-visited nodes (handles recursion)
            if (visited.count(nodeIdx)) {
                auto it = adj.find(nodeIdx);
                if (it != adj.end() && !it->second.empty()) {
                    std::string childIndent((depth + 1) * 2, ' ');
                    out << childIndent << "(...recursive)\n";
                }
                return;
            }
            visited.insert(nodeIdx);

            // Print children sorted by cycles descending
            auto it = adj.find(nodeIdx);
            if (it != adj.end()) {
                auto children = it->second;  // copy to sort
                std::sort(children.begin(), children.end(),
                    [](const EdgeInfo& a, const EdgeInfo& b) {
                        return a.totalCycles > b.totalCycles;
                    });
                for (const auto& child : children) {
                    print(child.callee.index(), depth + 1, child.count, child.totalCycles);
                }
            }

            visited.erase(nodeIdx);
        }
    };

    TreePrinter printer{out, adjacency, functionStats_, visited};
    for (uint32_t root : roots) {
        printer.print(root, 0, 0, 0);
    }
    out << "\n";
}

void ExecutionStats::report() {
    if (!g_profiling_enabled) return;

    std::ostream* out = &std::cout;
    std::ofstream file;

    if (s_outputPath) {
        file.open(s_outputPath);
        if (file.is_open()) {
            out = &file;
        }
    }

    auto endTime = std::chrono::high_resolution_clock::now();
    auto wallTime = std::chrono::duration_cast<std::chrono::microseconds>(endTime - startTime_).count();

    *out << "\n";
    *out << "================================================================================\n";
    *out << "                           PHORM EXECUTION PROFILE\n";
    *out << "================================================================================\n\n";

    // Summary
    *out << "SUMMARY\n";
    *out << "--------------------------------------------------------------------------------\n";
    *out << "  Wall time:         " << std::fixed << std::setprecision(3)
         << (wallTime / 1000.0) << " ms\n";
    *out << "  Total cycles:      " << totalCycles_ << "\n";
    *out << "  Heap allocations:  " << heapAllocCount_ << " (" << formatBytes(heapAllocBytes_) << ")\n";
    *out << "  Stack allocations: " << stackAllocCount_ << " (" << formatBytes(stackAllocBytes_) << ")\n";
    *out << "\n";

    // Instruction stats
    *out << "INSTRUCTION STATISTICS (sorted by count)\n";
    *out << "--------------------------------------------------------------------------------\n";
    *out << std::left << std::setw(20) << "Opcode"
         << std::right << std::setw(15) << "Count"
         << std::setw(18) << "Cycles"
         << std::setw(12) << "Avg Cyc"
         << std::setw(10) << "% Time" << "\n";
    *out << std::string(75, '-') << "\n";

    // Collect and sort by count
    std::vector<std::pair<Op, OpStats>> sortedOps;
    for (size_t i = 0; i < opStats_.size(); ++i) {
        if (opStats_[i].count > 0) {
            sortedOps.push_back({static_cast<Op>(i), opStats_[i]});
        }
    }
    std::sort(sortedOps.begin(), sortedOps.end(),
              [](const auto& a, const auto& b) { return a.second.count > b.second.count; });

    uint64_t totalInstrCycles = 0;
    for (const auto& [op, stats] : sortedOps) {
        totalInstrCycles += stats.cycles;
    }

    for (const auto& [op, stats] : sortedOps) {
        double avgCycles = stats.cycles > 0 ? static_cast<double>(stats.cycles) / stats.count : 0;
        double pctTime = totalInstrCycles > 0 ? (100.0 * stats.cycles / totalInstrCycles) : 0;

        *out << std::left << std::setw(20) << opToString(op)
             << std::right << std::setw(15) << stats.count
             << std::setw(18) << stats.cycles
             << std::setw(12) << std::fixed << std::setprecision(1) << avgCycles
             << std::setw(9) << std::setprecision(1) << pctTime << "%\n";
    }
    *out << "\n";

    // Function stats
    if (!functionStats_.empty()) {
        // Compute total self cycles for percentage
        uint64_t totalSelfCycles = 0;
        for (const auto& [sym, stats] : functionStats_) {
            totalSelfCycles += stats.selfCycles;
        }

        *out << "FUNCTION STATISTICS (sorted by self cycles)\n";
        *out << "--------------------------------------------------------------------------------\n";
        *out << std::left << std::setw(35) << "Function"
             << std::right << std::setw(12) << "Calls"
             << std::setw(16) << "Self Cycles"
             << std::setw(16) << "Total Cycles"
             << std::setw(8) << "Self%" << "\n";
        *out << std::string(87, '-') << "\n";

        std::vector<std::pair<ISymbol, FunctionStats>> sortedFuncs(
            functionStats_.begin(), functionStats_.end());
        std::sort(sortedFuncs.begin(), sortedFuncs.end(),
                  [](const auto& a, const auto& b) { return a.second.selfCycles > b.second.selfCycles; });

        for (const auto& [sym, stats] : sortedFuncs) {
            double selfPct = totalSelfCycles > 0 ? (100.0 * stats.selfCycles / totalSelfCycles) : 0;

            std::string name = sym.c_str();
            if (name.length() > 33) {
                name = name.substr(0, 30) + "...";
            }

            *out << std::left << std::setw(35) << name
                 << std::right << std::setw(12) << stats.callCount
                 << std::setw(16) << stats.selfCycles
                 << std::setw(16) << stats.totalCycles
                 << std::setw(7) << std::fixed << std::setprecision(1) << selfPct << "%\n";
        }
        *out << "\n";

        // Call tree
        reportCallTree(*out);
    }

    *out << "================================================================================\n";
}
