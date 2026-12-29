#include <transphorm/cfg/transforms/loop_rotation.h>

#include <platphorm/flat_map.h>

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>        // CFGBlock::loop -- which region successor leaves the loop
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/cfg_debug.h>
#include <transphorm/cfg/transforms/cfg_edit.h>   // cfgMakeBlock

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Rotation gate: kLoopRotate 0 = off, -1 (opt default) / 1 = on. The pass then
// self-gates per function on the presence of `.rotcond` markers emitLoop leaves.
static bool lrActive() {
    static const bool on = kLoopRotate.asInt() != 0;
    return on;
}

// `invertJccOp` (op_registry.h) maps the signed/unsigned conditional jumps
// emitLoop's exit test (genCondBranch, branch when false) can leave in a `.rotcond` header to their
// logical inverse, and returns OpRegistry::NOP for anything not invertible --
// which the call sites below use as the "leave this header flat" test as much
// as for the inverse itself.

static bool hasRotcondSuffix(ISymbol label) {
    const char* s = label.c_str();
    size_t n = std::strlen(s);
    static const char* kSuf = ".rotcond";
    static const size_t kSufLen = 8;
    return n >= kSufLen && std::strcmp(s + n - kSufLen, kSuf) == 0;
}

// Strip ".rotcond" -> the loop-kind prefix ("while" / "for" / "rangefor").
static std::string rotcondPrefix(ISymbol label) {
    std::string s(label.c_str());
    return s.substr(0, s.size() - 8);
}

static bool hasRotmembSuffix(ISymbol label) {
    const char* s = label.c_str();
    size_t n = std::strlen(s);
    static const size_t kL = 8;   // ".rotmemb"
    return n >= kL && std::strcmp(s + n - kL, ".rotmemb") == 0;
}

// The per-loop plan gathered under one dominance snapshot, applied afterwards
// (surgeries touch disjoint blocks, so a single analysis pass is enough).
struct RotSite {
    std::vector<BasicBlock*> region;  // region[0] = header H; size 1 = simple header
    BasicBlock* entryPred = nullptr;  // reaches H via `jmp H` -> becomes/enters the guard
    BasicBlock* body = nullptr;       // condition's continue target (new back-edge target)
    BasicBlock* end = nullptr;        // condition's exit target (loop exit)
    // A no-advance loop (the back-edge src IS the body) is a while; emitLoop
    // gives those a dedicated LoopSimplify exit (while.after) for the unroller,
    // so the pass replicates it. for/range have an advance block and don't.
    bool dedicatedExit = false;
    const char* bailReason = "ok";    // diagnostic: why analyze() declined
};

// Set a diagnostic reason and bail out of analyze().
#define LR_BAIL(r) do { out.bailReason = (r); return false; } while (0)

// Diagnostic identity for an IR block: `blockId`'s label#id, resolved through the CFG.
//
// A LABEL IS NOT AN IDENTITY IN THIS PASS. It mints `<prefix>.guard0..N` as verbatim clones
// of the region and a `<prefix>.preheader` per rotation, so blocks whose names differ only by
// an index -- and whose instructions carry the SAME vregs -- coexist. A trace printing bare
// labels cannot say which one an edge, a def or a clone belongs to: name them through
// blockId(cfg, irBlock).

// THE ONE MULTI-BLOCK SHAPE THIS PASS CAN LOWER SOUNDLY: a pure `&&` chain, where every
// member is a conditional exit test failing to `end` and, on success, flowing to the next
// member, and the head's success reaches region[1]. Only the HEAD is then peeled into the
// guard, so exactly one block is duplicated -- the same single-block duplication the simple
// path does, and the reason both are sound.
//
// Anything else (a `||` join, an irregular region) would need the whole region duplicated,
// and a verbatim multi-block clone CANNOT be lowered correctly here: the copy carries the
// SAME vregs as the original, so a value defined in one member and read in a later one ends
// up with its def renamed in the clone chain while the later block still reads the original
// name: the guard can read a value whose only def sits in a block the guard JUMPS TO -- a use
// before its def, which the verifier reports as `strict-ssa-nonstrict` and coloring then
// turns into a wrong-value read.
//
// Doing it properly means renaming every cloned def to a fresh vreg, rewriting intra-clone
// uses, and inserting phis where a cloned value reaches the body. Without that the region is
// left flat, which is always correct.
static bool isAndChainRegion(const std::vector<BasicBlock*>& region, const BasicBlock* end) {
    if (region.size() < 2) return false;
    const BasicBlock* H = region[0];
    if (H->instructions.size() < 2) return false;
    if (H->instructions.back().op != Op::X86_JMP) return false;
    if (H->instructions.back().targetBlock() != region[1]) return false;
    for (const BasicBlock* b : region) {
        const size_t n = b->instructions.size();
        if (n < 2) return false;
        if (b->instructions[n - 1].op != Op::X86_JMP) return false;
        if (b->instructions[n - 2].targetBlock() != end) return false;
        if (invertJccOp(b->instructions[n - 2].op) == OpRegistry::NOP) return false;
    }
    return true;
}

// Recognize the flat condition emitLoop emits (a `.rotcond` header plus the
// connected `.rotmemb` short-circuit blocks) and, if it matches, fill `out`.
// Bails (returns false, leaves the loop flat) on any precondition miss.
static bool analyze(CFG& cfg, const CfgOfMap& cbOf, BasicBlock* H, RotSite& out) {
    auto& hins = H->instructions;
    if (hins.size() < 3) LR_BAIL("hdr<3");                    // <test>, Jcc, jmp
    if (hins.back().op != Op::X86_JMP) LR_BAIL("hdr-no-jmp");
    if (invertJccOp(hins[hins.size() - 2].op) == OpRegistry::NOP) LR_BAIL("hdr-not-jcc");
    // WHICH REGION SUCCESSOR IS THE EXIT CANNOT BE READ OFF THE HEADER'S JCC once the
    // condition is more than one block. For a ONE-block condition the Jcc does target the
    // exit. For `&&` it targets the next condition block, and for `||` it targets the BODY --
    // so `end` would land INSIDE the region, the real exit would count as a second body
    // target, and the pass would bail `>2-exits` (bench/cpp_std/walkoset's iterator end
    // test, `a.node !=@ b.node || a.pos != b.pos`, where gcc's equivalent loop is
    // bottom-tested).
    //
    // Loop membership is the sound question instead: a region successor inside H's loop is
    // the body, one outside it is the exit. For the one-block condition this gives the same
    // answer the Jcc does.
    BasicBlock* end = hins[hins.size() - 2].targetBlock();      // provisional; fixed below
    if (!end) LR_BAIL("no-end");
    auto hIt = cbOf.find(H);
    if (hIt == cbOf.end()) LR_BAIL("no-cfgblock");
    const LoopInfo* HL = hIt->second->loop;
    if (!HL) LR_BAIL("header-not-in-loop");

    // Gather the region: H plus every `.rotmemb` block reachable from it.
    std::vector<BasicBlock*> region = {H};
    FlatSet<BasicBlock*> inRegion = {H};
    for (size_t qi = 0; qi < region.size(); ++qi) {
        auto it = cbOf.find(region[qi]);
        if (it == cbOf.end()) LR_BAIL("no-cfgblock");
        for (CFGBlock* sc : it->second->successors) {
            BasicBlock* s = sc->irBlock;
            if (hasRotmembSuffix(s->label) && !inRegion.count(s)) {
                if (region.size() >= 16) LR_BAIL("region>16");
                inRegion.insert(s);
                region.push_back(s);
            }
        }
    }

    // Region soundness: no side-effecting op (we clone the whole block for the
    // guard); each non-header member is entered only from inside the region.
    for (BasicBlock* b : region) {
        for (auto& in : b->instructions)
            if (isNonClonableOp(in.op)) LR_BAIL("nonclonable-op");
        if (b != H) {
            // Only a REACHABLE external pred breaks single-entry -- the inliner
            // leaves dead `inline.dead` forwarders that are tagged but never run
            // and never collected by the forward walk; ignore them.
            //
            // THE IGNORING IS REPORTED. Every dead pred waived here keeps its edge
            // INTO a member that the surgery below then rewrites, and nothing in
            // this pass revisits it -- so which preds were waived is a decision a
            // reader needs, not an implementation detail.
            for (CFGBlock* p : cbOf.at(b)->predecessors) {
                if (inRegion.count(p->irBlock)) continue;
                if (p->reachable) LR_BAIL("member-ext-pred");
                CFG_DEBUG_PRINT("LoopRotate",
                    "%s: member %s has UNREACHABLE ext pred %s -- waiving single-entry\n",
                    cfg.function->name.c_str(), blockId(cbOf.at(b)).c_str(),
                    blockId(p).c_str());
            }
        }
    }

    // The region's non-region successors must be exactly {exit, body}, classified by loop
    // membership rather than by the header's Jcc (see `end` above).
    //
    // EVERY BLOCK NAMED BELOW IS NAMED BY `blockId`, label#id, not by its label. A label is
    // NOT an identity here: this pass MINTS `<prefix>.guard0..N` clones of the region and a
    // `<prefix>.preheader` per rotation, so several live blocks can carry names that differ
    // only by an index, and the clone carries the SAME vregs as its original. A trace that
    // prints bare labels cannot say which of them an edge or a def belongs to, which is
    // exactly the question when a rotation produces invalid SSA.
    BasicBlock* body = nullptr;
    BasicBlock* exitB = nullptr;
    for (BasicBlock* b : region) {
        for (CFGBlock* sc : cbOf.at(b)->successors) {
            BasicBlock* s = sc->irBlock;
            if (inRegion.count(s)) continue;
            if (!HL->contains(sc)) {
                if (!exitB) exitB = s;
                else if (exitB != s) {
                    CFG_DEBUG_PRINT("LoopRotate",
                        "%s: >2-exits -- member %s leaves the loop to %s, but %s was already"
                        " the exit\n", cfg.function->name.c_str(),
                        blockId(cbOf.at(b)).c_str(), blockId(sc).c_str(),
                        blockId(cbOf.at(exitB)).c_str());
                    LR_BAIL(">2-exits");
                }
                continue;
            }
            if (!body) body = s;
            else if (body != s) {
                // NAME both candidates and the member that produced the second: which edge
                // disqualified the region is the whole question when this fires.
                CFG_DEBUG_PRINT("LoopRotate",
                    "%s: >2-bodies -- member %s continues to %s, but %s was already the"
                    " body target\n", cfg.function->name.c_str(),
                    blockId(cbOf.at(b)).c_str(), blockId(sc).c_str(),
                    blockId(cbOf.at(body)).c_str());
                LR_BAIL(">2-bodies");
            }
        }
    }
    // The loop-membership classification is the authority; the Jcc guess only seeded it.
    if (!exitB) LR_BAIL("no-exit");
    end = exitB;
    if (!body || body == end) LR_BAIL("no-body");

    // A multi-block region is rotated one of two ways, and `apply` picks with the SAME
    // predicate: a pure `&&` chain peels its head alone (one block duplicated), anything
    // else needs the WHOLE region in the guard, because entry to a `||` loop cannot be
    // decided from the head -- `while (A || B)` enters when EITHER holds. Refused HERE so
    // the header is renamed and left flat with a reason in the trace; by `apply` the
    // preheader and guard blocks already exist.
    if (region.size() > 1) {
        static const bool leanOk = kLoopLeanGuard.asBool();
        static const bool orShape = kLoopRotateOrShape.asBool();
        if (!(leanOk && isAndChainRegion(region, end)) && !orShape)
            LR_BAIL("multiblock-needs-or-shape");
    }

    // H's preds: exactly one ENTRY pred (not dominated by H); every other pred
    // is a back-edge or a `continue` (dominated by H) -- a while's continue
    // targets the header, so there can be several. Only the entry pred is
    // rerouted to the guard; the rest keep targeting H (the latch).
    CFGBlock* cbH = cbOf.at(H);
    CFGBlock* entry = nullptr;
    bool sawBackEdge = false;
    for (CFGBlock* p : cbH->predecessors) {
        bool domByH = DominanceAnalysis::dominates(cbH, p);   // H dominates its pred => back-edge
        if (domByH) sawBackEdge = true;
        else { if (entry) LR_BAIL("multi-entry-pred"); entry = p; }
    }
    if (!entry || !sawBackEdge) LR_BAIL("no-entry-or-backedge");
    BasicBlock* ep = entry->irBlock;
    if (ep->instructions.empty() || ep->instructions.back().op != Op::X86_JMP ||
        ep->instructions.back().targetBlock() != H) LR_BAIL("entrypred-not-jmp");

    out.region = std::move(region);
    out.entryPred = ep;
    out.body = body;
    out.end = end;
    // Only while-loops get emitLoop's dedicated LoopSimplify exit; the label
    // prefix ("while" vs "for"/"rangefor") is the reliable signal.
    out.dedicatedExit = (rotcondPrefix(H->label) == "while");
    return true;
}

// Retarget the loop's exit edges through a fresh single-purpose forwarder so the
// unroller can keep the natural exit phi-free (emitLoop's while.after). No
// instructions move; folds away in block layout.
static void addDedicatedExit(CFG& cfg, const std::string& prefix, BasicBlock* end,
                             const std::vector<BasicBlock*>& exitBlocks) {
    BasicBlock* d = cfgMakeBlock(cfg, (prefix + ".exit").c_str()).ir;
    d->instructions.push_back(Instr::jmp(end));
    size_t retargeted = 0;
    for (BasicBlock* b : exitBlocks)
        for (auto& in : b->instructions)
            if (in.targetBlock() == end) { in.setTargetBlock(d); ++retargeted; }
    CFG_DEBUG_PRINT("LoopRotate",
        "%s: dedicated exit %s inserted before %s, %zu edge(s) retargeted from %zu exit block(s)\n",
        cfg.function->name.c_str(), blockId(cfg, d).c_str(), blockId(cfg, end).c_str(),
        retargeted, exitBlocks.size());
}

// Perform the rotation for one analyzed site.
static void apply(CFG& cfg, const RotSite& s) {
    BasicBlock* H = s.region[0];
    std::string prefix = rotcondPrefix(H->label);

    // Preheader: single-successor LICM hoist target -> body.
    BasicBlock* pre = cfgMakeBlock(cfg, (prefix + ".preheader").c_str()).ir;
    pre->instructions.push_back(Instr::jmp(s.body));

    std::vector<BasicBlock*> exitBlocks;

    if (s.region.size() == 1) {
        // Simple header: repurpose H in place as the latch (invert its exit Jcc
        // into a continue-Jcc to body, point the fall-through jmp at end), and
        // inline a clone of its test into the entry pred as the guard. This is
        // byte-identical to emitLoop's inline rotation.
        auto& hins = H->instructions;
        size_t sz = hins.size();
        Instruction exitJcc = hins[sz - 2];          // op=exit, target=end, operands
        std::vector<Instruction> test(hins.begin(), hins.begin() + (sz - 2));

        // [Jcc end; JMP body] -> [Jcc' body; JMP end].
        if (!invertJccInPlace(hins[sz - 2], hins[sz - 1]) ||
            hins[sz - 2].targetBlock() != s.body || hins[sz - 1].targetBlock() != s.end)
            throw std::logic_error(std::string("loop-rotation: ") + cfg.function->name.c_str() +
                                   ": the simple header is not [Jcc end; JMP body] at " + blockId(cfg, H));
        H->label = ISymbol::intern((prefix + ".latch").c_str());

        auto& gins = s.entryPred->instructions;
        gins.pop_back();                             // remove jmp H
        for (auto& t : test) gins.push_back(t);      // clone the test
        gins.push_back(exitJcc);                     // Jcc exit -> end
        gins.push_back(Instr::jmp(pre));             // else -> preheader
        exitBlocks = {s.entryPred, H};
        // Traced so a simple-header rotation is visible next to the multi-block one below.
        CFG_DEBUG_PRINT("LoopRotate",
            "%s: SIMPLE header -> latch %s, %zu test instr cloned into guard %s, preheader %s -> body %s, exit %s\n",
            cfg.function->name.c_str(), blockId(cfg, H).c_str(), test.size(),
            blockId(cfg, s.entryPred).c_str(), blockId(cfg, pre).c_str(), blockId(cfg, s.body).c_str(),
            blockId(cfg, s.end).c_str());
    } else {
        // Multi-block (&&) condition, guaranteed by analyze's isAndChainRegion check: the
        // head's FAILURE exits to `end` and its SUCCESS flows to the next member
        // (region[1]), so peel a guard for the COUNTED head (region[0], the `.rotcond`)
        // ONLY and leave the data-dependent `.rotmemb` members IN the loop as the loop-top
        // test evaluated each iteration. They are NOT duplicated into the guard. This
        // matches clang (guard on the trip precondition; the &&-tail stays the loop header)
        // instead of cloning the whole condition, which would put a second copy of e.g.
        // strfind's char compare in `guard1` and multiply the exit-merge critical edges into
        // phi.split pads.
        //
        // A non-&& region (a `||`, an inlined diamond) takes the whole-region clone below,
        // because entry to such a loop cannot be decided from the head alone: `while (A || B)`
        // enters when EITHER holds, so the guard has to evaluate the whole condition.
        BasicBlock* rm1 = s.region[1];
        if (cfgDebugActive()) {
            std::string rd;
            for (BasicBlock* b : s.region) {
                rd += " ["; rd += blockId(cfg, b); rd += ":";
                size_t n = b->instructions.size();
                if (n >= 1 && b->instructions[n-1].targetBlock())
                    { rd += "jmp->"; rd += blockId(cfg, b->instructions[n-1].targetBlock()); }
                if (n >= 2 && b->instructions[n-2].targetBlock())
                    { rd += ",jcc->"; rd += blockId(cfg, b->instructions[n-2].targetBlock()); }
                rd += "]";
            }
            CFG_DEBUG_PRINT("LoopRotate", "%s: region body=%s end=%s%s\n",
                cfg.function->name.c_str(), blockId(cfg, s.body).c_str(),
                blockId(cfg, s.end).c_str(), rd.c_str());
        }

        static const bool leanOk = kLoopLeanGuard.asBool();
        if (leanOk && isAndChainRegion(s.region, s.end)) {
            // Guard = the counted head only. Its success edge (-> rm1) routes
            // through the preheader into the loop top; its failure edge (-> end)
            // stays. The rotmemb members stay in the loop untouched here, so the
            // char compare lives in exactly one place (the loop-top rm1).
            BasicBlock* guard = cfgMakeBlock(cfg, (prefix + ".guard").c_str()).ir;
            guard->instructions = H->instructions;             // clone head verbatim
            for (auto& in : guard->instructions)
                if (in.targetBlock() == rm1) in.setTargetBlock(pre);
            pre->instructions.back().setTargetBlock(rm1);         // preheader -> loop top
            for (auto& in : s.entryPred->instructions)
                if (in.targetBlock() == H) in.setTargetBlock(guard);
            exitBlocks.push_back(guard);
            CFG_DEBUG_PRINT("LoopRotate",
                "%s: LEAN guard %s = clone of head %s (%zu instr); preheader %s -> loop top %s; "
                "entryPred %s -> guard; %zu rotmemb member(s) LEFT IN LOOP\n",
                cfg.function->name.c_str(), blockId(cfg, guard).c_str(), blockId(cfg, H).c_str(),
                guard->instructions.size(), blockId(cfg, pre).c_str(), blockId(cfg, rm1).c_str(),
                blockId(cfg, s.entryPred).c_str(), s.region.size() - 1);
        } else {
            // Whole-region clone (the `||` / diamond shape, gated on loop-rotate-or-shape):
            // continue-edges -> preheader, exit-edges -> end, intra-region -> the matching
            // clone; the original region stays as the latch, entry pred -> cloned head.
            //
            // The clone this produces is sound pre-SSA IR: it is self-contained (a cloned member's uses are satisfied by the
            // clone chain's own defs, and a value assigned on both arms of the cloned diamond
            // is a normal two-def variable SSA construction inserts a phi for). The vregs it
            // shares with the latch are two defs of one pre-SSA variable, which is what an
            // `if/else` assigning a variable already looks like here.
            FlatMap<BasicBlock*, BasicBlock*> cloneOf;
            for (size_t i = 0; i < s.region.size(); ++i) {
                BasicBlock* g = cfgMakeBlock(cfg, (prefix + ".guard" + std::to_string(i)).c_str()).ir;
                g->instructions = s.region[i]->instructions;   // verbatim
                cloneOf[s.region[i]] = g;
            }
            for (BasicBlock* b : s.region) {
                for (auto& in : cloneOf[b]->instructions) {
                    if (!in.targetBlock()) continue;
                    if (in.targetBlock() == s.body) in.setTargetBlock(pre);
                    else { auto it = cloneOf.find(in.targetBlock());
                           if (it != cloneOf.end()) in.setTargetBlock(it->second); }
                }
            }
            for (auto& in : s.entryPred->instructions)
                if (in.targetBlock() == H) in.setTargetBlock(cloneOf[H]);
            for (auto& kv : cloneOf) exitBlocks.push_back(kv.second);   // guard clones
            if (cfgDebugActive()) {
                std::string cl;
                for (BasicBlock* b : s.region) {
                    cl += " "; cl += blockId(cfg, b);
                    cl += "->"; cl += blockId(cfg, cloneOf[b]);
                }
                CFG_DEBUG_PRINT("LoopRotate",
                    "%s: FULL-CLONE guard, %zu block(s) duplicated, entryPred %s -> %s, clones:%s\n",
                    cfg.function->name.c_str(), s.region.size(),
                    blockId(cfg, s.entryPred).c_str(), blockId(cfg, cloneOf[H]).c_str(), cl.c_str());
            }
        }

        // Latch: convert the terminal member ending [Jcc->end, jmp->body] into a
        // single conditional back-edge -- invert in place so the jmp goes to
        // `end` and the Jcc continues to body (lets layout fall body through).
        // Applies to the in-loop region for BOTH paths. Blocks whose continue-
        // edge is already conditional (||) have no `jmp body` and are left alone.
        for (BasicBlock* b : s.region) {
            auto& in = b->instructions;
            // THE SKIP IS REPORTED, NOT SILENT. A member that does not match is left
            // with its original edges, which is correct for a `||` continue-edge and a
            // defect for anything else -- and the two were indistinguishable in a dump.
            const char* skip = nullptr;
            if (in.size() < 2) skip = "fewer than 2 instrs";
            else if (in.back().op != Op::X86_JMP) skip = "no terminal jmp";
            else if (in.back().targetBlock() != s.body) skip = "terminal jmp is not -> body";
            else if (in[in.size() - 2].targetBlock() != s.end) skip = "jcc is not -> end";
            else if (invertJccOp(in[in.size() - 2].op) == OpRegistry::NOP) skip = "jcc not invertible";
            if (!skip) {
                invertJccInPlace(in[in.size() - 2], in.back());   // invertibility checked above
                CFG_DEBUG_PRINT("LoopRotate", "%s: latch-convert %s (jcc -> body, jmp -> end)\n",
                                cfg.function->name.c_str(), blockId(cfg, b).c_str());
            } else {
                CFG_DEBUG_PRINT("LoopRotate", "%s: latch-SKIP %s [%s]\n",
                                cfg.function->name.c_str(), blockId(cfg, b).c_str(), skip);
            }
        }

        for (BasicBlock* b : s.region) exitBlocks.push_back(b);     // latch region
    }

    if (s.dedicatedExit) addDedicatedExit(cfg, prefix, s.end, exitBlocks);
}

size_t rotateLoops(CFG& cfg, AnalysisManager& am) {
    if (!lrActive()) return 0;
    Function* fn = cfg.function;
    if (!fn || fn->blocks.size() < 2) return 0;

    // Collect marked headers before touching anything (surgery grows the list).
    std::vector<BasicBlock*> headers;
    for (auto& b : fn->blocks)
        if (hasRotcondSuffix(b->label)) headers.push_back(b.get());
    if (headers.empty()) return 0;

    // Fresh edges + dominance for the entry/back-edge pred split.
    cfg.rebuildEdges();
    am.invalidate(ChangeKind::Cfg);
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    // Populates CFGBlock::loop, which `analyze` classifies region successors with.
    am.getResult<LoopAnalysis>(cfg);

    const CfgOfMap cbOf = buildCfgOf(cfg);

    std::vector<RotSite> sites;
    for (BasicBlock* H : headers) {
        RotSite s;
        if (analyze(cfg, cbOf, H, s)) sites.push_back(s);
        else {
            // Left flat (still correct). Rename so it reads as a plain cond in
            // dumps and isn't rescanned.
            std::string p = rotcondPrefix(H->label);
            H->label = ISymbol::intern((p + ".cond").c_str());
            CFG_DEBUG_PRINT("LoopRotate", "%s: header %s left flat [%s]\n",
                            fn->name.c_str(), p.c_str(), s.bailReason);
        }
    }

    for (const RotSite& s : sites) apply(cfg, s);

    if (!sites.empty()) {
        cfg.rebuildEdges();
        am.invalidate(ChangeKind::Cfg);
        CFG_DEBUG_PRINT("LoopRotate", "%s: rotated %zu loop(s)\n",
                        fn->name.c_str(), sites.size());
    }
    return sites.size();
}
