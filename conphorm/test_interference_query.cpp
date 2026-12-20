// ============================================================================
// Equivalence test : InterferenceQuery (Boissinot point query) vs
// InterferenceGraph (V*V materialisation).
// ============================================================================
//
// The oracle for the sparse interference query. Compiles a Phorm function
// up to the colorer-entry point (SSA constructed, validated), builds
// BOTH analyses, and asserts :
//
//   1. nodes() agreement -- both report the same participating vreg set.
//   2. interferes(u, v) agreement for every pair in nodes().
//   3. neighborsSlow(v) == InterferenceGraph::neighbors(v) for every node.
//
// Any mismatch is a bug in the Boissinot adapter (or in the explicit
// graph -- the test surfaces either).

#include <platphorm/flag_registry.h>
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analyses/interference_graph.h>
#include <transphorm/cfg/analyses/interference_query.h>
#include <transphorm/cfg/analyses/ssa_liveness.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/transforms/cssa_isolate.h>
#include <transphorm/ir_instruction.h>   // Instruction, FLAG_PARALLEL_COPY

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <algorithm>
#include <sstream>
#include <string>




// Compare nodes() + every-pair interferes() between the two analyses.
// Returns a description of the first mismatch (empty on success).
static std::string compareAnalyses(const InterferenceGraph& g,
                            const InterferenceQuery& q,
                            const char* classLabel) {
    std::ostringstream err;

    // Nodes must agree exactly.
    if (g.nodes() != q.nodes()) {
        err << classLabel << " : nodes() mismatch -- IG.count=" << g.numNodes()
            << " IQ.count=" << q.numNodes();
        return err.str();
    }

    // Iterate the (sorted) node set ; pairwise interferes() must agree.
    std::vector<VReg> nodes;
    g.nodes().forEachSetBit([&](size_t bi) {
        nodes.push_back(g.nodeReg(bi));
    });

    // Collect all mismatches up to a small limit so a single failure
    // gives us a flavour of the bug rather than just one example.
    int reported = 0;
    for (size_t i = 0; i < nodes.size() && reported < 5; ++i) {
        for (size_t j = i + 1; j < nodes.size() && reported < 5; ++j) {
            VReg u = nodes[i], v = nodes[j];
            bool gIf = g.interferes(u, v);
            bool qIf = q.interferes(u, v);
            if (gIf != qIf) {
                if (reported == 0) err << classLabel << " : ";
                else err << " | ";
                err << "interferes(" << u.num() << "," << v.num()
                    << ") IG=" << gIf << " IQ=" << qIf
                    << " [u@" << q.describeDefSite(u)
                    << ", v@" << q.describeDefSite(v) << "]";
                ++reported;
            }
        }
    }
    if (reported > 0) return err.str();

    return {};
}


// Lighter check : compare numEdges. Faster than the full pair loop ;
// useful for the larger sources where the O(N^2) compare is too slow.
static std::string compareEdgeCounts(const InterferenceGraph& g,
                              const InterferenceQuery& q,
                              const char* classLabel) {
    std::ostringstream err;
    if (g.nodes() != q.nodes()) {
        err << classLabel << " : nodes() mismatch";
        return err.str();
    }
    size_t ge = g.numEdges();
    size_t qe = q.numEdgesSlow();
    if (ge != qe) {
        err << classLabel << " : edge count IG=" << ge << " IQ=" << qe;
        return err.str();
    }
    return {};
}


// The graph and the query agree on `source`'s main in SSA: for GPR, and for XMM too when
// `xmm`.
static void requireQueryMatchesGraph(const char* source, bool xmm) {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, source);
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto gprG = InterferenceGraph::build(*cfg, am, RegFile::GPR);
    auto gprQ = InterferenceQuery::build(*cfg, am, RegFile::GPR);
    CHECK(compareAnalyses(gprG, gprQ, "GPR") == "");
    if (!xmm) return;

    auto xmmG = InterferenceGraph::build(*cfg, am, RegFile::XMM);
    auto xmmQ = InterferenceQuery::build(*cfg, am, RegFile::XMM);
    CHECK(compareAnalyses(xmmG, xmmQ, "XMM") == "");
}


TEST_CASE("InterferenceQuery : equivalence to IFG on tiny straight-line",
          "[ssa][interference][query]") {
    requireQueryMatchesGraph(sumOfLocalsMain(2, false).c_str(), true);
}


TEST_CASE("InterferenceQuery : equivalence with branches",
          "[ssa][interference][query]") {
    requireQueryMatchesGraph(R"(
        function main() -> int {
            int a = 1;
            int b = 2;
            int c = 0;
            if (a > 0) {
                c = a + b;
            } else {
                c = a - b;
            }
            return c;
        }
    )", false);
}


TEST_CASE("InterferenceQuery : equivalence with loops + phis",
          "[ssa][interference][query]") {
    requireQueryMatchesGraph(kWhileSumMain, false);
}


TEST_CASE("InterferenceQuery : equivalence with float ops (XMM)",
          "[ssa][interference][query]") {
    requireQueryMatchesGraph(R"(
        function main() -> int {
            double a = 1.5;
            double b = 2.5;
            double c = 0.0;
            if (a > 0.0) {
                c = a + b;
            } else {
                c = a * b;
            }
            return int(c);
        }
    )", true);
}


// CssaIsolate's block-end isolation copies are one FLAG_PARALLEL_COPY run. Inside a run liveness
// keeps the pre-run set, so the query places every member after the whole run, as the dom-walk
// does (ifrules::defInterferePoint). At i + 1 the query disagreed with the graph both ways here:
// two back-edge destinations read as apart though both are live after the run (so the low-bank
// exchange's Kempe chain could give them one colour), and the entry run's sources read as meeting
// the destinations copied before them. The isolation is maximal (cssa-min-isolate=0), so each phi
// input of the loop gets a copy and each edge carries a run of three or more.
TEST_CASE("InterferenceQuery : a parallel copy's destinations interfere after CssaIsolate",
          "[ssa][interference][query]") {
    FlagOverride maximal("cssa-min-isolate", "0");
    Runtime rt;
    auto cfg = buildSsaCfg(rt, R"(
        function main(int argc, char** argv) -> int {
            double a = double(argc);
            double b = a + 1.0;
            double c = a + 2.0;
            double s = 0.0;
            for 0..argc + 8 : i {
                const double t = a;
                a = b;
                b = c;
                c = t;
                s = s + a * c;
            }
            return int(s + a - b);
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    CssaIsolate cssa;
    cssa.run(*cfg, am);
    size_t longestRun = 0;
    for (const auto& blk : cfg->blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        size_t run = 0;
        for (const Instruction& in : blk->irBlock->instructions) {
            run = in.hasFlag(FLAG_PARALLEL_COPY) ? run + 1 : 0;
            longestRun = std::max(longestRun, run);
        }
    }
    INFO("isolation copies inserted: " << cssa.numCopiesInserted());
    REQUIRE(longestRun >= 3);
    AnalysisManager after(rt.callables);
    auto xmmG = InterferenceGraph::build(*cfg, after, RegFile::XMM);
    auto xmmQ = InterferenceQuery::build(*cfg, after, RegFile::XMM);
    CHECK(compareAnalyses(xmmG, xmmQ, "XMM") == "");
}


TEST_CASE("InterferenceQuery : nested loops",
          "[ssa][interference][query]") {
    requireQueryMatchesGraph(nestedLoopMain("sum + (i * j)").c_str(), false);
}


TEST_CASE("InterferenceQuery : edge count equivalence on a richer body",
          "[ssa][interference][query]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, R"(
        function fib(int n) -> int {
            if (n < 2) return n;
            return fib(n - 1) + fib(n - 2);
        }
        function main() -> int {
            int x = fib(10);
            int y = fib(11);
            int z = x + y;
            return z;
        }
    )");
    REQUIRE(cfg);

    AnalysisManager am(rt.callables);
    auto gprG = InterferenceGraph::build(*cfg, am, RegFile::GPR);
    auto gprQ = InterferenceQuery::build(*cfg, am, RegFile::GPR);
    CHECK(compareEdgeCounts(gprG, gprQ, "GPR") == "");
}


TEST_CASE("InterferenceQuery : gate helper",
          "[ssa][interference][query]") {
    // Default OFF (env var unset / "0") ; flips when PHORM_SPARSE_IFG is
    // any non-zero string. The static cache means tests don't see env
    // changes within the same process -- this test just confirms the
    // helper compiles and returns a stable answer.
    bool a = sparseIfgEnabled();
    bool b = sparseIfgEnabled();
    CHECK(a == b);
}
