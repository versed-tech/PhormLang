#pragma once

// The AST-shaped allocation workload the allocator benchmarks share (test_arena_bench,
// test_bump_arena): many small fixed-size Node-shaped objects, each with an attached array
// of child pointers, wired into a tree.

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

// Node-shaped struct ~160 bytes. Matches the rough shape of transphorm's Node
// (tag + location + union of variant data), enough to stress the allocator.
struct BenchNode {
    int32_t kind;
    int32_t line, column, endLine, endColumn;
    uint64_t pad[17];                // Pad to ~160 bytes total
    BenchNode** children;             // Child pointer array (allocated separately)
    uint32_t numChildren;
};
static_assert(sizeof(BenchNode) >= 152 && sizeof(BenchNode) <= 192,
              "BenchNode should be approximately Node-sized");

// Workload parameters tuned to mirror a small parse: the nodes allocated per trial, and
// the most children one node gets.
constexpr int NUM_NODES = 2000;
constexpr int MAX_CHILDREN = 8;

// Deterministic child-count distribution: roughly matches a real parse where
// most nodes are leaves or have 1-4 children, occasionally 8.
inline uint32_t childCount(std::mt19937& rng) {
    uint32_t r = rng() % 100;
    if (r < 55) return 0;         // leaf
    if (r < 80) return 1 + (rng() % 2);   // 1-2
    if (r < 95) return 3 + (rng() % 2);   // 3-4
    return 5 + (rng() % 4);                // 5-8
}

// Fills `pool` (NUM_NODES slots) with nodes from `allocNode()`, zeroed (the real Node ctor
// does more, but the point is to isolate allocator cost), each `kind` its index, then wires
// them into a tree: node i gets childCount(rng) children, an array from `allocChildren(n)`
// holding the nodes right after it, which keeps the graph acyclic.
template <typename AllocNode, typename AllocChildren>
void buildBenchGraph(std::mt19937& rng, BenchNode** pool, AllocNode allocNode,
                     AllocChildren allocChildren) {
    for (int i = 0; i < NUM_NODES; ++i) {
        pool[i] = allocNode();
        std::memset(pool[i], 0, sizeof(BenchNode));
        pool[i]->kind = i;
    }
    for (int i = 0; i < NUM_NODES; ++i) {
        uint32_t n = childCount(rng);
        if (i + 1 + n > NUM_NODES) n = (i + 1 < NUM_NODES) ? (NUM_NODES - i - 1) : 0;
        if (n > MAX_CHILDREN) n = MAX_CHILDREN;
        pool[i]->numChildren = n;
        if (n > 0) {
            pool[i]->children = allocChildren(n);
            for (uint32_t c = 0; c < n; ++c) pool[i]->children[c] = pool[i + 1 + c];
        } else {
            pool[i]->children = nullptr;
        }
    }
}

// Every node reachable from `root`, once each, into `seen` -- the graph shares children,
// so a fair free-cost comparison frees each node exactly once. Non-recursive.
inline void collectBenchNodes(BenchNode* root, std::vector<BenchNode*>& seen) {
    seen.clear();
    seen.reserve(NUM_NODES);
    std::vector<BenchNode*> stack = {root};
    std::vector<bool> visited(NUM_NODES, false);
    while (!stack.empty()) {
        BenchNode* n = stack.back();
        stack.pop_back();
        if (n->kind >= 0 && n->kind < NUM_NODES && visited[n->kind]) continue;
        if (n->kind >= 0 && n->kind < NUM_NODES) visited[n->kind] = true;
        seen.push_back(n);
        for (uint32_t i = 0; i < n->numChildren; ++i) stack.push_back(n->children[i]);
    }
}
