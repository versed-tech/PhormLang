#include <transphorm/cfg/transforms/loop_rotate_ssa.h>

#include <inphorm/vreg_map.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/loops.h>
#include <transphorm/cfg/analyses/mention_index.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/block_copy.h>
#include <transphorm/cfg/transforms/live_range_split.h>   // insertOnSplitEdges
#include <transphorm/cfg/transforms/loop_deletion.h>
#include <transphorm/cfg/transforms/loop_invariance.h>    // loopEntryPred
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <optional>
#include <vector>

Flag kSsaLoopRotatePreheader{"ssa-loop-rotate-preheader", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
    "ssa-loop-rotate: put a block between the entry guard and the rotated loop, which the passes that hoist out of a "
    "loop or replace it need"};

size_t maxCarriedForRotate() {
    static const size_t cap =
        kMaxCarriedRotate.asInt() >= 0 ? static_cast<size_t>(kMaxCarriedRotate.asInt()) : 14;
    return cap;
}

bool carriedFitsRotate(size_t gpr, size_t xmm) {
    static const bool perClass = kRotateCapPerClass.asBool();
    const size_t cap = maxCarriedForRotate();
    return perClass ? gpr <= cap && xmm <= cap : gpr + xmm <= cap;
}

// IRGen's carried count in SSA terms, by register file: the header's phis (values the
// body writes) plus each distinct value defined outside `L` and read inside it. A header
// phi's own inputs are its initial values, not reads.
static bool carriedFits(const Function& fn, LoopInfo* L) {
    VRegSet defs;
    collectLoopDefs(L, defs);
    VRegSet carried;
    VRegList uses;
    for (CFGBlock* b : L->blocks) {
        for (const Instruction& instr : b->irBlock->instructions) {
            if (b == L->header && instr.op == OpRegistry::PHI) { carried.insert(instr.rd); continue; }
            uses.clear();
            InstrAccess::getAllUses(instr, uses);
            for (VReg u : uses)
                if (!defs.count(u)) carried.insert(u);
        }
    }
    size_t xmm = 0;
    for (VReg v : carried)
        if (InstrAccess::isXmmVirtual(v, &fn)) ++xmm;
    return carriedFitsRotate(carried.size() - xmm, xmm);
}

// Why `L` is not rotated, or nullptr; `preheader` is set when it is.
static const char* rotateDecline(const LoopInfo* L, int maxHeader, CFGBlock*& preheader) {
    CFGBlock* H = L->header;
    if (L->blocks.size() < 2) return "one block";
    preheader = nullptr;
    CFGBlock* latch = nullptr;
    for (CFGBlock* p : H->predecessors) {
        CFGBlock*& slot = L->contains(p) ? latch : preheader;
        if (slot && slot != p) return L->contains(p) ? "more than one latch" : "more than one entry";
        slot = p;
    }
    if (!preheader || !latch) return "no preheader or no latch";
    if (H->successors.size() != 2) return "the header is not a two-way branch";
    CFGBlock* next = nullptr;
    bool exits = false;
    for (CFGBlock* s : H->successors) {
        if (!L->contains(s)) { exits = true; continue; }
        if (next) return "the header branches inside the loop";
        next = s;
    }
    if (!exits) return "the header does not exit";
    if (!next) return "the header has no successor in the loop";
    if (next->predecessors.size() != 1) return "the header's successor in the loop is a join";
    for (CFGBlock* s : latch->successors)
        if (!L->contains(s)) return "the latch exits: already bottom-tested";
    return blockCopyDecline(preheader, H, maxHeader);
}

// A block of its own on the edge from its guard into each loop headed by one of `headers`,
// as LLVM's rotateLoop leaves it.
void addPreheaders(CFG& cfg, AnalysisManager& am, const std::vector<BasicBlock*>& headers) {
    am.getResult<LoopAnalysis>(cfg);
    std::vector<EdgeInsertion> edges;
    for (auto& Lp : cfg.loops) {
        if (!Lp->header || std::find(headers.begin(), headers.end(), Lp->header->irBlock) == headers.end()) continue;
        CFGBlock* guard = loopEntryPred(Lp.get());
        if (guard && guard->successors.size() > 1)
            edges.push_back(EdgeInsertion{ guard, Lp->header, {} });
    }
    if (edges.empty()) return;
    const std::vector<CFGBlock*> made = insertOnSplitEdges(cfg, edges, "rot.preheader", "LoopRotate");
    for (CFGBlock* b : made)
        CFG_DEBUG_PRINT("LoopRotate", "%s: preheader %s\n", cfg.function->name.c_str(), blockId(b).c_str());
    am.invalidate(ChangeKind::Cfg);
}

size_t rotateExitingHeaders(CFG& cfg, AnalysisManager& am) {
    if (!cfg.function) return 0;
    static const int maxHeader = kSsaLoopRotateMaxHeader.asInt();
    const char* fname = cfg.function->name.c_str();

    am.getResult<LoopAnalysis>(cfg);
    // Decide every loop against one CFG; rotate after, finding each loop again by its
    // header and re-checking it, since an earlier rotation changes the blocks around it.
    // The carried count is decided here only, before any rotation moves it.
    std::vector<BasicBlock*> headers;
    for (auto& Lp : cfg.loops) {
        CFGBlock* preheader = nullptr;
        const char* why = rotateDecline(Lp.get(), maxHeader, preheader);
        if (!why && !carriedFits(*cfg.function, Lp.get()))
            why = "carries too many values";
        CFG_DEBUG_PRINT("LoopRotate", "%s: loop %s %s%s\n", fname, blockId(Lp->header).c_str(),
                        why ? "NOT rotated -- " : "rotates", why ? why : "");
        if (!why) headers.push_back(Lp->header->irBlock);
    }
    if (headers.empty()) return 0;

    MentionIndex mentions(cfg);
    VRegMinter minter(cfg);
    size_t rotated = 0;
    std::vector<BasicBlock*> newHeaders;
    for (BasicBlock* hdr : headers) {
        const LoopInfo* L = nullptr;
        for (auto& Lp : cfg.loops)
            if (Lp->header && Lp->header->irBlock == hdr) L = Lp.get();
        if (!L) continue;
        CFGBlock* preheader = nullptr;
        if (const char* why = rotateDecline(L, maxHeader, preheader)) {
            CFG_DEBUG_PRINT("LoopRotate", "%s: loop %s NOT rotated after all -- %s\n",
                            fname, blockId(L->header).c_str(), why);
            continue;
        }
        for (CFGBlock* s : L->header->successors)
            if (L->contains(s)) newHeaders.push_back(s->irBlock);
        copyBlockForPred(cfg, am, mentions, minter, preheader, L->header, ".rot", "LoopRotate");
        ++rotated;
    }
    static const bool addsPreheader = kSsaLoopRotatePreheader.asBool();
    if (addsPreheader) addPreheaders(cfg, am, newHeaders);
    return rotated;
}
