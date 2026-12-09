#include <transphorm/cfg/analyses/post_dominance.h>

#include <transphorm/cfg_pass_timer.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg_debug.h>

#include <vector>

// Post-dominance = dominance on the reversed CFG rooted at a synthetic exit V.
// V (index n) is the reversed-successor of every real exit block (return / no
// reachable forward successor) and the post-dominator root. We mirror the CHK
// idom algorithm from DominanceAnalysis, swapping the roles of predecessors and
// successors:
//   - DFS traversal walks reversed-successors  = a block's forward PREDECESSORS
//     (plus V -> exits), to build the reversed reverse-postorder.
//   - the idom meet runs over reversed-predecessors = a block's forward
//     SUCCESSORS (an exit additionally meets V).

void PostDominanceAnalysis::run(CFG& cfg, AnalysisManager& /*am*/) {
    // TIMED: RegionMap reads its immediate post-dominators too, so a cost that is
    // quadratic in block count lands here, and an untimed analysis would hide it.
    CFG_PASS_TIME("PostDominance");
    CFG_DEBUG_FUNC("PostDominance", cfg.function->name.c_str());
    if (!cfg.entry) return;

    const size_t n = cfg.numBlocks();
    for (auto& b : cfg.blocks) {
        b->postIdom = nullptr;
        // Not-in-the-tree sentinel, same derivation as the dominance side (cfg.h):
        // post-dominates nothing, post-dominated by nothing. A block that cannot reach
        // any exit -- an infinite loop -- keeps it.
        b->postDomPre  = 0;
        b->postDomPost = 0;
    }

    std::vector<CFGBlock*> byId(n, nullptr);
    for (auto& b : cfg.blocks) byId[b->id] = b.get();

    const int V = static_cast<int>(n);   // virtual exit sentinel

    auto isExit = [](CFGBlock* b) -> bool {
        for (CFGBlock* s : b->successors) if (s->reachable) return false;
        return true;   // reachable block with no reachable successor = a function exit
    };

    // children(id) = reversed-successors, used to DFS the reversed CFG from V.
    auto children = [&](int id) -> std::vector<int> {
        std::vector<int> ch;
        if (id == V) {
            for (auto& b : cfg.blocks)
                if (b->reachable && isExit(b.get())) ch.push_back(static_cast<int>(b->id));
        } else if (CFGBlock* b = byId[id]) {
            for (CFGBlock* p : b->predecessors) if (p->reachable) ch.push_back(static_cast<int>(p->id));
        }
        return ch;
    };

    // Iterative postorder DFS from V over reversed edges, then reverse -> RPO.
    std::vector<int> rpo;
    {
        std::vector<char> visited(n + 1, 0);
        std::vector<int> postorder;
        std::vector<std::vector<int>> childCache(n + 1);
        struct Frame { int id; size_t childIdx; };
        std::vector<Frame> stack;
        visited[V] = 1;
        childCache[V] = children(V);
        stack.push_back({V, 0});
        while (!stack.empty()) {
            Frame& f = stack.back();
            std::vector<int>& ch = childCache[f.id];
            if (f.childIdx < ch.size()) {
                int c = ch[f.childIdx++];
                if (!visited[c]) {
                    visited[c] = 1;
                    childCache[c] = children(c);
                    stack.push_back({c, 0});
                }
            } else {
                postorder.push_back(f.id);
                stack.pop_back();
            }
        }
        rpo.assign(postorder.rbegin(), postorder.rend());   // V first
    }

    std::vector<int> rpoNum(n + 1, -1);
    for (size_t i = 0; i < rpo.size(); ++i) rpoNum[rpo[i]] = static_cast<int>(i);

    std::vector<int> ipdom(n + 1, -1);
    ipdom[V] = V;   // root is its own ipdom (sentinel)

    auto intersect = [&](int a, int b) -> int {
        while (a != b) {
            while (rpoNum[a] > rpoNum[b]) a = ipdom[a];
            while (rpoNum[b] > rpoNum[a]) b = ipdom[b];
        }
        return a;
    };

    // reversed-predecessors(id) = forward successors (an exit also meets V).
    auto revPreds = [&](int id) -> std::vector<int> {
        std::vector<int> ps;
        CFGBlock* b = byId[id];
        if (!b) return ps;
        for (CFGBlock* s : b->successors) if (s->reachable) ps.push_back(static_cast<int>(s->id));
        if (isExit(b)) ps.push_back(V);
        return ps;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (int id : rpo) {
            if (id == V) continue;
            int newIp = -1;
            for (int p : revPreds(id)) {
                if (rpoNum[p] < 0 || ipdom[p] == -1) continue;   // unprocessed
                newIp = (newIp == -1) ? p : intersect(p, newIp);
            }
            if (newIp != -1 && ipdom[id] != newIp) {
                ipdom[id] = newIp;
                changed = true;
            }
        }
    }

    // Materialize postIdom from the ipdom tree.
    for (int id : rpo) {
        if (id == V) continue;
        CFGBlock* b = byId[id];
        int ip = ipdom[id];
        b->postIdom = (ip == V || ip == -1) ? nullptr : byId[ip];
    }

    // POST-DOM TREE INTERVAL NUMBERING, not a per-block n-bit post-dominator SET, for
    // the dominance side's reason: a set is O(V^2) to clear and to copy down the tree,
    // and interval containment answers the only query anyone makes (`postDominates`)
    // in O(1) from two ints.
    //
    // Rooted at V, which is NOT a CFGBlock, so the walk starts from V's children and the
    // numbering runs across them -- two blocks whose post-idom is V get DISJOINT
    // intervals, which is right: neither post-dominates the other.
    //
    // Children come from the LOCAL `ipdom` array rather than from `postIdom`, because
    // `postIdom` deliberately conflates "my post-idom is V" with "never processed" (both
    // nullptr) and only the array can tell a real root from a block that is not in the
    // tree at all.
    {
    CFG_PASS_TIME("PostDominance::PDomIntervals");
    std::vector<std::vector<int>> kids(n + 1);
    for (int id : rpo) {
        if (id == V) continue;
        if (ipdom[id] == -1) continue;            // not in the tree
        kids[ipdom[id]].push_back(id);
    }
    uint32_t clock = 0;
    // Explicit stack: the post-dom tree is as deep as the CFG is long.
    std::vector<std::pair<int, size_t>> stack;
    for (int root : kids[V]) {
        byId[root]->postDomPre = ++clock;
        stack.push_back({root, 0});
        while (!stack.empty()) {
            auto& top = stack.back();
            if (top.second < kids[top.first].size()) {
                int c = kids[top.first][top.second++];
                byId[c]->postDomPre = ++clock;
                stack.push_back({c, 0});
            } else {
                byId[top.first]->postDomPost = ++clock;
                stack.pop_back();
            }
        }
    }
    }
}
