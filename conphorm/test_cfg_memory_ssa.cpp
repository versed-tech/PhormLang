#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>          // InstrAccess::traceAddrOrigin (slot-form address identity)
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>          // optLevelToConfig
#include <transphorm/purity_analysis.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/loops.h>     // LoopAnalysis (the carried-sum test's loop blocks)
#include <transphorm/cfg/analyses/memory_location.h>  // accessOperand / SlotAddr
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/post_dominance.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/transforms/dead_store.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>
#include <string>

// MemorySSA. Validates the
// graph the construction builds: every load gets a defining access, defs
// dominate their uses, a load after a store to the SAME location reads that
// store (not LiveOnEntry), and a control-flow merge places a wired MemoryPhi.

// `cfg`'s MemorySSA through `am`, with the reachability and dominance it is built on.
static std::shared_ptr<const MemorySSAResult> memorySsaOf(AnalysisManager& am, CFG& cfg) {
    am.getResult<ReachabilityAnalysis>(cfg);
    am.getResult<DominanceAnalysis>(cfg);
    auto mssa = am.getResult<MemorySSAAnalysis>(cfg);
    REQUIRE(mssa);
    return mssa;
}

TEST_CASE("MemorySSA: well-formed graph (uses have defs that dominate)", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 7;
            int* p = &x;
            p[0] = 5;
            return p[0];
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);
    REQUIRE(mssa->liveOnEntry != nullptr);

    int uses = 0, defs = 0;
    for (const auto& a : mssa->accesses) {
        if (a->kind == MemoryAccessKind::Use) {
            ++uses;
            REQUIRE(a->definingAccess != nullptr);
            REQUIRE(a->block != nullptr);
            // The defining access must dominate the use: a Phi/Def in the same
            // or a dominating block (LiveOnEntry at the root dominates all).
            if (a->definingAccess->kind != MemoryAccessKind::LiveOnEntry &&
                a->definingAccess->block != a->block) {
                REQUIRE(DominanceAnalysis::dominates(a->definingAccess->block, a->block));
            }
        } else if (a->kind == MemoryAccessKind::Def) {
            ++defs;
        }
    }
    REQUIRE(defs >= 1);
    REQUIRE(uses >= 1);
}

TEST_CASE("MemorySSA: load reads the dominating store to the same location", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 0;
            int* p = &x;
            p[0] = 42;
            return p[0];
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);

    // At least one load's defining access must be a real Def (the p[0]=42
    // store), proving the store->load dependence was found rather than every
    // use defaulting to LiveOnEntry.
    bool aUseReadsADef = false;
    for (const auto& a : mssa->accesses) {
        if (a->kind == MemoryAccessKind::Use && a->definingAccess &&
            a->definingAccess->kind == MemoryAccessKind::Def) {
            aUseReadsADef = true;
        }
    }
    REQUIRE(aUseReadsADef);
}

TEST_CASE("MemorySSA clobber walk: invariant field load past a non-aliasing in-loop store reaches LiveOnEntry", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        struct Buf { int* data; int len; };
        function fill(Buf* b, int n) -> void {
            int i = 0;
            while (i < n) { b.data[i] = i; i = i + 1; }
        }
    )", "fill");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);

    // `b.data` (the field load) is NOT clobbered by the `b.data[i]` store (that
    // hits the pointee, a distinct object -- the underlying-object proof). The
    // store puts a MemoryPhi at the loop header, so without the phi-aware walk
    // the field load's defining access would be that phi (inside the loop). The
    // clobber walk must see THROUGH the phi (back-edge optimism) to LiveOnEntry.
    bool reachesEntry = false;
    for (const auto& a : mssa->accesses) {
        if (a->kind == MemoryAccessKind::Use &&
            mssa->clobberFor(a.get()) == mssa->liveOnEntry) {
            reachesEntry = true;
        }
    }
    REQUIRE(reachesEntry);
}

TEST_CASE("MemorySSA clobber walk: load aliased by an in-loop store is clobbered inside the loop", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        function accum(int* p, int n) -> void {
            int i = 0;
            while (i < n) { p[0] = p[0] + i; i = i + 1; }
        }
    )", "accum");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);

    // `p[0]` is loaded AND stored each iteration (same location) -> the load's
    // clobber is the loop-carried store via the header phi (operands disagree:
    // LiveOnEntry on the preheader edge vs the store on the back edge), NOT
    // LiveOnEntry. No memory use here may resolve to LiveOnEntry.
    bool anyUse = false, anyReachesEntry = false;
    for (const auto& a : mssa->accesses) {
        if (a->kind == MemoryAccessKind::Use) {
            anyUse = true;
            if (mssa->clobberFor(a.get()) == mssa->liveOnEntry) anyReachesEntry = true;
        }
    }
    REQUIRE(anyUse);
    REQUIRE_FALSE(anyReachesEntry);
}

TEST_CASE("MemorySSA: control-flow merge places a wired MemoryPhi", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, R"(
        function main() -> int {
            int x = 0;
            int* p = &x;
            if (x == 0) { p[0] = 1; } else { p[0] = 2; }
            return p[0];
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);

    // The two branch stores converge -> a MemoryPhi exists with every operand
    // wired (construction left no null incoming state).
    bool sawPhi = false;
    for (const auto& a : mssa->accesses) {
        if (a->kind == MemoryAccessKind::Phi) {
            sawPhi = true;
            for (MemoryAccess* op : a->phiOperands) REQUIRE(op != nullptr);
        }
    }
    REQUIRE(sawPhi);
}

TEST_CASE("alias: same root + exact range is MustAlias (the load-CSE/DSE proof)", "[cfg][memssa][alias]") {
    // Direct alias() matrix on hand-built locations -- same root, both precise.
    Function fn(ISymbol::intern("alias_matrix"), nullptr);
    const VReg v100 = fn.mintGpr(8, false);
    MemoryLocation a;        a.root = v100; a.offset = 8;  a.size = 8;
    MemoryLocation same;     same.root = v100; same.offset = 8;  same.size = 8;
    MemoryLocation disjoint; disjoint.root = v100; disjoint.offset = 16; disjoint.size = 8;
    MemoryLocation overlap;  overlap.root = v100; overlap.offset = 12; overlap.size = 8;
    MemoryLocation imp;      imp.root = v100; imp.offset = 8; imp.size = 8; imp.imprecise = true;

    REQUIRE(alias(a, same,     nullptr) == AliasResult::MustAlias);  // identical bytes
    REQUIRE(alias(a, disjoint, nullptr) == AliasResult::NoAlias);    // [8,16) vs [16,24)
    REQUIRE(alias(a, overlap,  nullptr) == AliasResult::MayAlias);   // [8,16) vs [12,20)
    REQUIRE(alias(a, imp,      nullptr) == AliasResult::MayAlias);   // imprecise can't be Must
    REQUIRE(alias(a, a,        nullptr) == AliasResult::MustAlias);  // reflexive
}

TEST_CASE("alias: a Local slot id is a BYTE ADDRESS, so two spellings of one field must alias",
          "[cfg][memssa][alias]") {
    // FrameFinalize resolves a Local slot to `[RBP - index]`, so the index is a
    // byte magnitude and NOT an object number. One 3-byte struct at [RBP-3] is
    // therefore addressable as slot(3) for its first bytes and as slot(1) for its
    // third -- the same object, two ids -- while every other slot kind (Spill,
    // StackParam, OutgoingArg) is a real object number with a fixed stride.
    //
    // Treating the id as an identity would make those two spellings NoAlias, which
    // is wrong in the UNSAFE direction: a read through one spelling would not count
    // as a read of the other, so DSE would delete the write -- a function returning
    // a 3-byte struct packed in RAX losing its caller-side unpack at -O2 and coming
    // back holding whatever the slot already contained.
    const int32_t structBase = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Local, 3).raw);
    const int32_t thirdByte  = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Local, 1).raw);

    // The third byte, both ways it is actually emitted: DIRECT (its own slot id,
    // from a base-register-free store) and INDIRECT (a lea of the struct's slot,
    // plus 2).
    MemoryLocation direct;   direct.frameSlot   = thirdByte;  direct.offset   = 0; direct.size = 1;
    MemoryLocation indirect; indirect.frameSlot = structBase; indirect.offset = 2; indirect.size = 1;
    CHECK(alias(direct, indirect, nullptr) == AliasResult::MustAlias);
    CHECK(alias(indirect, direct, nullptr) == AliasResult::MustAlias);   // symmetric
    // So their MustAlias keys agree: DSE looks for a store's overwrite among the stores with
    // its key, and keyed by slot id it missed an overwrite through the other spelling.
    CHECK(mustAliasKey(direct) == mustAliasKey(indirect));

    // PRECISION IS NOT LOST, which is the other half of the claim. The first two
    // bytes written as a word through the struct's own slot do not touch the third.
    MemoryLocation word; word.frameSlot = structBase; word.offset = 0; word.size = 2;
    CHECK(alias(word, direct,   nullptr) == AliasResult::NoAlias);
    CHECK(alias(word, indirect, nullptr) == AliasResult::NoAlias);
    CHECK(!(mustAliasKey(word) == mustAliasKey(direct)));

    // Partial overlap stays partial: a 2-byte access at [RBP-2] covers the struct's
    // second and third bytes, so it overlaps the word without being it.
    MemoryLocation straddle;
    straddle.frameSlot = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Local, 2).raw);
    straddle.offset = 0; straddle.size = 2;
    CHECK(alias(word, straddle, nullptr) == AliasResult::MayAlias);

    // And a genuinely different local is still a different object: 8 bytes at
    // [RBP-16] cannot reach any of the above.
    MemoryLocation other;
    other.frameSlot = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Local, 16).raw);
    other.offset = 0; other.size = 8;
    CHECK(alias(other, word,   nullptr) == AliasResult::NoAlias);
    CHECK(alias(other, direct, nullptr) == AliasResult::NoAlias);

    // A Spill slot's index IS an object number, so the rule above must not leak to
    // it: two spill slots stay distinct however close their indices are.
    MemoryLocation s1, s2;
    s1.frameSlot = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Spill, 1).raw);
    s1.offset = 0; s1.size = 8;
    s2.frameSlot = static_cast<int32_t>(makeFrameSlot(FrameSlotKind::Spill, 2).raw);
    s2.offset = 0; s2.size = 8;
    CHECK(alias(s1, s2, nullptr) == AliasResult::NoAlias);
    CHECK(alias(s1, s1, nullptr) == AliasResult::MustAlias);
    CHECK(!(mustAliasKey(s1) == mustAliasKey(s2)));
}

TEST_CASE("traceAddrOrigin: slot-form fields at different offsets are DIFFERENT addresses",
          "[cfg][memssa][alias]") {
    // REGRESSION for a MISCOMPILE.
    //
    // A slot-form access carries the packed FrameSlotId in `disp` and the byte offset
    // WITHIN the slot in `imm` (FrameFinalize folds them later: `disp = resolved +
    // imm`), and its base register is NO_REG. Reading `disp` as the byte offset,
    // traceAddrOrigin would give EVERY FIELD OF ONE STACK OBJECT the same AddrOrigin:
    // `base` NO_REG for all of them and `disp` the one slot id.
    //
    // LoadCSE groups loads by that key, so LICM's three store-promotion preloads for
    // an iterator's node (+0), pos (+8) and depth (+336) would collapse into ONE load
    // of +336 plus two copies of it: all three promoted scalars holding `depth`, and
    // the `node` scalar, a small integer, used as a base pointer and faulting.
    // Two DIFFERENT addresses comparing EQUAL is the unsafe direction for every
    // consumer of this key, because they use it to authorize forwarding.
    const FrameSlotId slot = makeFrameSlot(FrameSlotKind::Local, 360);
    auto noDefs = [](VReg) -> const Instruction* { return nullptr; };

    Function fn(ISymbol::intern("trace_addr_origin"), nullptr);
    const VReg v100 = fn.mintGpr(8, false);
    const VReg v101 = fn.mintGpr(8, false);
    const VReg v102 = fn.mintGpr(8, false);
    const VReg v103 = fn.mintGpr(8, false);
    const VReg v104 = fn.mintGpr(8, false);
    const VReg v105 = fn.mintGpr(8, false);

    const Instruction node  = Instr::load_rm_slot_at(v100, slot, 8, false, 0);
    const Instruction pos   = Instr::load_rm_slot_at(v101, slot, 8, false, 8);
    const Instruction depth = Instr::load_rm_slot_at(v102, slot, 8, false, 336);

    const InstrAccess::AddrOrigin aNode  = InstrAccess::traceAddrOrigin(node,  noDefs);
    const InstrAccess::AddrOrigin aPos   = InstrAccess::traceAddrOrigin(pos,   noDefs);
    const InstrAccess::AddrOrigin aDepth = InstrAccess::traceAddrOrigin(depth, noDefs);

    CHECK(aNode != aPos);
    CHECK(aNode != aDepth);
    CHECK(aPos  != aDepth);

    // The offset is the WITHIN-SLOT one and the object identity is carried separately,
    // so the three differ by offset while naming one object. Asserting both halves
    // matters: reading the offset right but dropping the slot would make two different
    // objects collide at the same field, which is the same bug mirrored.
    CHECK(aNode.byteOffset  == 0);
    CHECK(aPos.byteOffset   == 8);
    CHECK(aDepth.byteOffset == 336);
    CHECK(aNode.frameSlot == static_cast<int32_t>(slot.raw));
    CHECK(aPos.frameSlot  == aNode.frameSlot);
    CHECK(aDepth.frameSlot == aNode.frameSlot);

    // THE OPTIMIZATION MUST SURVIVE: two loads of the SAME field still key
    // alike, or LoadCSE stops collapsing genuine redundancy on stack objects.
    const Instruction posAgain = Instr::load_rm_slot_at(v103, slot, 8, false, 8);
    CHECK(InstrAccess::traceAddrOrigin(posAgain, noDefs) == aPos);

    // A different slot is a different object at the same offset.
    const FrameSlotId other = makeFrameSlot(FrameSlotKind::Local, 392);
    const Instruction otherNode = Instr::load_rm_slot_at(v104, other, 8, false, 0);
    CHECK(InstrAccess::traceAddrOrigin(otherNode, noDefs) != aNode);

    // And a REGISTER-based address never collides with a slot-form one even when its
    // displacement happens to equal a packed slot id -- `frameSlot` stays -1 there.
    // With both sides reduced to (base NO_REG or a vreg, byteOffset = slot.raw), a
    // RIP-relative global at that displacement could key with a frame slot -- a second
    // false identity the same field closes.
    const Instruction reg = Instr::load_rm(v105, physGpr(7), static_cast<int32_t>(slot.raw), 8, false);
    const InstrAccess::AddrOrigin aReg = InstrAccess::traceAddrOrigin(reg, noDefs);
    CHECK(aReg.frameSlot == -1);
    CHECK(aReg != aNode);
}

TEST_CASE("traceAddrOrigin: a self-referential pointer add terminates", "[cfg][memssa][alias]") {
    // A pre-SSA two-address `add p, p, w` in a loop: p's own definition reaches it
    // around the back edge, so the base walk finds the add as the definition of its own
    // operand. Deciding which operand of an add is the pointer probes each one's
    // derivation, and the probe walks back into the add; with the depth bound restarted
    // at every add that recursion would never end (a stack overflow in inferPurity).
    const VReg r10 = physGpr(10);
    const Instruction bump = [&] {
        Instruction i = Instr::add_rr(r10, r10, physGpr(11));
        i.size = 8;
        return i;
    }();
    auto defs = [&](VReg v) -> const Instruction* { return v == r10 ? &bump : nullptr; };
    const Instruction load = Instr::load_rm(physGpr(12), r10, 0, 8, false);
    const InstrAccess::AddrOrigin a = InstrAccess::traceAddrOrigin(load, defs);
    // Neither operand reaches an address formation, so the add is no link and the
    // address stays rooted at p.
    CHECK(a.frameSlot == -1);
    CHECK(a.byteOffset == 0);
}

static size_t countStores(const CFG& cfg) {
    size_t n = 0;
    for (auto& blk : cfg.blocks) {
        if (!blk || !blk->irBlock) continue;
        for (auto& in : blk->irBlock->instructions)
            if (in.op == Op::MOV_MR) ++n;
    }
    return n;
}

// The stores left in `src`'s function `f` after the full -O2 pipeline, run in place with
// DSE on or off. Each compile gets its own Runtime; the count is taken inside it.
static size_t o2StoresAfter(const char* src, bool dse) {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src, "f");
    REQUIRE(cfg);
    PipelineConfig config = optLevelToConfig(OptLevel::O2);
    config.runDSE = dse;
    runPipeline(rt.callables, *cfg, config);
    return countStores(*cfg);
}

TEST_CASE("DSE removes a dead store through the -O2 pipeline", "[cfg][memssa][dse]") {
    // Two writes to p[0]; the first is overwritten before any read -> dead. Run
    // the FULL -O2 pipeline (the faithful path) with DSE OFF vs ON and confirm
    // the store count drops. DSE can only fire if the two p[0] bases -- each an
    // ADD_RI(p,0) into a fresh temp -- unify to one root, so this also guards the
    // resolveAddr ADD_RI unification.
    const char* src = R"(
        function f(int* p, int a, int b) -> int {
            p[0] = a;
            p[0] = b;
            return p[0];
        }
    )";
    size_t off = o2StoresAfter(src, false);
    size_t on  = o2StoresAfter(src, true);
    CHECK(off >= 2);     // both p[0] stores present without DSE
    CHECK(on < off);     // DSE killed the dead store (requires the ADD_RI unification)
}

// The same-block scan's pending stores are indexed (dead_store.cpp, PendingStores): a
// same-base access asks only about the stores its byte range overlaps, and stores on
// another base are settled one group at a time. Each case is a load the index must not
// miss: a read of a pending store that a later overwrite would otherwise kill, so a
// missed read is a deleted store and a wrong value.
TEST_CASE("DSE: a load through another pointer keeps the pending store it may read",
          "[cfg][memssa][dse]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function f(int* p, int* q) -> int {
    p[0] = 1;
    p[1] = 2;
    p[2] = 3;
    p[3] = 4;
    int x = q[2];
    p[2] = 30;
    p[0] = 10;
    return x * 100 + p[0];
}
function main() -> int {
    int<4> a;
    return f(&a[0], &a[0]) - 310;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// The clobber walk's per-query memo: an answer that held only while a loop's phi was on
// the walk stack must not outlive it. Here `p[0]` is read before an inner loop that may
// store to it and `continue outer`, and again after the inner loop: the two loads may
// not be merged.
TEST_CASE("MemorySSA clobber walk: a load after an inner loop that stores is not merged with one before it",
          "[cfg][memssa]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function f(int* p, int n, int m) -> int {
    int sum = 0;
    outer: for 0..n : a {
        const int v = p[0];
        if (a != 0) {
            for 0..m : i {
                if (i == 1) { p[0] = v + 1; }
                if (i == a) { continue outer; }
            }
        }
        sum += v + p[0];
    }
    return sum;
}
function main() -> int {
    int<1> x;
    x[0] = 5;
    return f(&x[0], 4, 3) - 25;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// The same memo, three loops deep: the load in the middle loop's header is clobbered by
// the innermost loop's store and must stay in the middle loop, though the innermost one
// can `continue` the outermost. Runtime bounds, so no loop unrolls away before LICM.
TEST_CASE("MemorySSA clobber walk: a load in a middle loop stays there when the inner loop stores",
          "[cfg][memssa]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function g(int* p, int n, int m) -> int {
    int sum = 0;
    r: for 0..n : a {
        for 0..m : b {
            sum += p[0];
            for 0..m : c {
                if (c == b) { p[0] = p[0] + 1; }
                if (c == a && b == 1) { continue r; }
            }
        }
    }
    return sum;
}
function main() -> int {
    int<1> x;
    return g(&x[0], 3, 3) - 11;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// A struct copy writes every byte of its destination. A pointer loaded from the struct's
// first field may point into the rest of it, so a load through that pointer must see the
// copy (it read 1, not 7, at -O2 when the copy's destination first reached the clobber walk).
TEST_CASE("MemorySSA clobber walk: a struct copy clobbers what a pointer loaded from it points into",
          "[cfg][memssa]") {
    Runtime rt;
    auto result = rt.run(R"(
struct Node { i64* q; i64 val; i64 a; i64 b; }
#noinline function h(Node* s, Node* t) -> i64 {
    i64* q = s.q;
    const i64 x = q[0];
    *s = *t;
    const i64 y = q[0];
    return x * 100 + y;
}
function main() -> int {
    Node a;
    a.val = 1;
    a.q =@ &a.val;
    Node b;
    b.val = 7;
    b.q =@ &a.val;
    return int(h(&a, &b) - 107);
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

TEST_CASE("DSE: a narrow load inside a pending wider store keeps it", "[cfg][memssa][dse]") {
    Runtime rt;
    auto result = rt.run(R"(
#noinline function g(int* p) -> int {
    u8* b = p;
    p[1] = 5;
    p[0] = 66051;
    int y = int(b[2]);
    p[0] = 7;
    return y * 1000 + p[0] + p[1];
}
function main() -> int {
    int<2> c;
    return g(&c[0]) - 1012;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// A 5-byte struct comes back in RAX and is spilled to its slot in two chunks (a dword,
// then a byte after a shift). Its address escapes to `use`, which reads the fifth byte.
// The slot had no layout marker (register-carried), so the escape covered the dword's
// byte address alone and DSE deleted the byte store as unread: `use` saw poison false
// under the JIT at -O2 (mma's enchanted hit lost its fifth enchantment).
TEST_CASE("DSE: an odd-size struct spilled from RAX keeps its last chunk when its address escapes",
          "[cfg][memssa][dse][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
enum El : u8 { fire, light, ice, death, poison }
struct Pl {
    El active;
    bool paired;
    El partner;
};
struct Five {
    bool fire;
    bool ice;
    bool light;
    bool death;
    bool poison;
};
function att(const Pl* p, El e) -> bool {
    return e == p.active || (p.paired && e == p.partner);
}
#noinline function now(const Pl* p) -> Five {
    Five en;
    en.fire = att(p, El::fire);
    en.ice = att(p, El::ice);
    en.light = att(p, El::light);
    en.death = att(p, El::death);
    en.poison = att(p, El::poison);
    return en;
}
#noinline function use(const Five* en, int* out) -> void {
    if (en.poison) { *out = *out + 1; }
    if (en.fire) { *out = *out + 10; }
}
function blow(Pl* p) -> int {
    Five en = now(p);
    int out = 0;
    use(&en, &out);
    return out;
}
function main() -> int {
    Pl p;
    p.active = El::poison;
    p.paired = true;
    p.partner = El::fire;
    return blow(&p) - 11;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}

// Cross-block DSE (phase 2): p[0]=a is overwritten by p[0]=c after a branch with
// no read between -- the two stores live in different blocks, so the same-block
// scan can't see it; it needs post-dominance + the forward walk. `r` is returned
// so the diamond survives DCE and the stores stay cross-block.
TEST_CASE("DSE removes a cross-block dead store", "[cfg][memssa][dse]") {
    const char* src = R"(
        function f(int* p, int a, int b, int c) -> int {
            p[0] = a;
            int r = 0;
            if (b > 0) { r = b + 1; } else { r = b - 1; }
            p[0] = c;
            return p[0] + r;
        }
    )";
    size_t off = o2StoresAfter(src, false);
    size_t on  = o2StoresAfter(src, true);
    CHECK(off >= 2);     // both stores present without DSE
    CHECK(on < off);     // cross-block DSE killed p[0]=a
}

// A MEM_COPY reads only its source range. A store nothing reads again, followed (in a
// later block) by a copy between two OTHER objects, is dead to the exit; a walk ending at
// the copy as if it read all memory would keep it (string/sso's loop carrying three LICM
// writebacks once inlining puts string copies after the loop). DSE alone, on IRGen's CFG,
// so no earlier pass removes the shape first; phase 3 cannot take the store because
// `p.a` IS read (before it).
TEST_CASE("DSE: a store unread to the exit dies past a MEM_COPY between other objects",
          "[cfg][memssa][dse]") {
    const char* src = R"(
        struct P { int a; int b; }
        function f(int a, int b, int c) -> int {
            P p;
            p.a = a;
            int r = p.a;
            p.a = b;
            int<4> u = noinit;
            int<4> w = noinit;
            if (c > 0) { u[0] = c; } else { u[0] = a; }
            w = u;
            return r + w[0];
        }
    )";
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, src, "f");
    REQUIRE(cfg);
    // Field stores are BASED (`lea v,[slot] ; mov dword [v+0], x`), so p's stores are
    // found as DSE finds them: by MemorySSA's resolved location. p is the location the
    // entry block's first scalar store writes (`p.a = a`).
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    bool pSet = false;
    int64_t pByte = 0;
    auto storesToP = [&]() {
        am.invalidate(ChangeKind::Instrs);
        auto m = am.getResult<MemorySSAAnalysis>(*cfg);
        size_t n = 0;
        for (auto& blk : cfg->blocks) {
            if (!blk || !blk->reachable || !blk->irBlock) continue;
            for (int i = 0; i < static_cast<int>(blk->irBlock->instructions.size()); ++i) {
                if (blk->irBlock->instructions[i].op != Op::MOV_MR) continue;
                const MemoryAccess* a = m->accessFor(blk.get(), i);
                if (!a || a->loc.wildcard || !isLocalSlot(a->loc)) continue;
                if (!pSet) { pSet = true; pByte = comparisonOffset(a->loc); }
                if (comparisonOffset(a->loc) == pByte) ++n;
            }
        }
        return n;
    };
    bool sawCopy = false;
    for (auto& blk : cfg->blocks)
        if (blk && blk->irBlock)
            for (auto& in : blk->irBlock->instructions)
                if (in.op == OpRegistry::MEM_COPY) sawCopy = true;
    REQUIRE(sawCopy);                 // the shape under test: `w = u` is a MEM_COPY
    REQUIRE(storesToP() == 2);
    DeadStoreElimination dse;
    dse.run(*cfg, am);
    CHECK(storesToP() == 1);          // `p.a = b` died; `p.a = a` is read by `r`
}

// MemorySSA derives the block's memory effect from its payload
// (mem_base_pos on each row's InstrDesc) or, when precision matters, from
// user-declared memread / memwrite ranges. This test pins the soundness
// side of the ladder : a payload with a load-form mnemonic MUST barrier
// DSE for the address it might touch, so a pending store above the block
// cannot be silently killed.
TEST_CASE("MemorySSA: #asm payload load barriers DSE against the pending store", "[cfg][memssa][dse][asm]") {
    Runtime rt;
    const char* src = R"(
        function f(int* p, int a, int b) -> int {
            p[0] = a;
            int r;
            #asm out(eax, r), in(rcx, p) {
                MOV eax, [rcx];
            }
            p[0] = b;
            return r + p[0];
        }
    )";
    auto cfg = buildCFGForFunction(rt, src, "f");
    REQUIRE(cfg);
    PipelineConfig config = optLevelToConfig(OptLevel::O2);
    runPipeline(rt.callables, *cfg, config);
    // BOTH stores must survive : the pre-`#asm` store is potentially read by
    // the payload's `MOV eax, [rcx]`, the post-`#asm` store feeds the outer
    // read. Silently killing either is the miscompile.
    CHECK(countStores(*cfg) >= 2);
}

// The precision side of the ladder -- a payload with NO memory-
// touching mnemonics emits ZERO MemoryAccess entries, so DSE stays
// welcome to reorder / kill stores around the block. Regression against
// treating every ASM_BLOCK as a wildcard clobber-all by default (which
// would silently defeat DSE for every register-only consumer -- most of
// math_fast / regex_native).
TEST_CASE("MemorySSA: register-only #asm does not barrier DSE", "[cfg][memssa][dse][asm]") {
    const char* src = R"(
        function f(int* p, int a, int b, int q) -> int {
            p[0] = a;
            int r;
            #asm out(eax, r), in(ecx, q) {
                MOV eax, ecx;
                ADD eax, 1;
            }
            p[0] = b;
            return r + p[0];
        }
    )";
    size_t off = o2StoresAfter(src, false);
    size_t on  = o2StoresAfter(src, true);
    CHECK(off >= 2);
    CHECK(on < off);   // DSE crosses the register-only #asm and kills `p[0]=a`.
}

// A load FUSED into an ALU op reads memory through an rs2 base (`ADDSD_RM_MEM rd, rs1,
// [rs2 + ...]`), which neither isMemLoad nor isMemStore sees. It must still be a Use:
// with no access, a store it reads would be dead to any store-deleting pass that runs
// after the fold. `q` is a second pointer so the load is not forwarded from `p[0]`.
TEST_CASE("MemorySSA: a load fused into an ALU op is a Use", "[cfg][memssa]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        function f(double* p, double* q, double a, double b) -> double {
            p[0] = a;
            return b + q[0];
        }
    )", "f");
    REQUIRE(cfg);
    PipelineConfig config = optLevelToConfig(OptLevel::O2);
    runPipeline(rt.callables, *cfg, config);

    AnalysisManager am(rt.callables);
    auto mssa = memorySsaOf(am, *cfg);

    size_t fused = 0;
    for (const auto& blk : cfg->blocks) {
        if (!blk || !blk->reachable || !blk->irBlock) continue;
        int idx = 0;
        for (const auto& in : blk->irBlock->instructions) {
            const bool rs2Base = memBasePos(in.op) == MemBasePos::Rs2;
            if (rs2Base) {
                ++fused;
                auto it = mssa->instrToAccess.find(MemorySSAResult::key(blk.get(), idx));
                REQUIRE(it != mssa->instrToAccess.end());
                CHECK(it->second->kind == MemoryAccessKind::Use);
            }
            ++idx;
        }
    }
    REQUIRE(fused >= 1);   // the fold did produce the form under test
}

// A store to a LOCAL is our own frame, not memory a caller can see. IRGen addresses a
// local as a frame SLOT (no base register), so purity asking only for an RSP/RBP base
// would read every function that keeps a local in memory as NEITHER.
TEST_CASE("purity: a store to a local does not make a body NEITHER", "[purity]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        struct P { int x; int y; };
        function f(int a) -> int {
            P q = P{a, 2};
            return q.x + q.y;
        }
    )", "f");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    CHECK(localBodyPurity(*cfg->function, nullptr) != CallableInfo::Purity::NEITHER);
}

// `x * 0.3` multiplies by an operand in the constant pool, which nothing writes: the body
// depends on its argument alone.
TEST_CASE("purity: a constant-pool operand is not a memory read", "[purity]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        #noinline function f(double x) -> double { return x * 0.3; }
        function main() -> int { return f(1.0) > 0.0 ? 0 : 1; }
    )");
    runTestPipeline(rt, ir);
    Function* f = findFunctionByName(ir, "f");
    REQUIRE(f);
    size_t pooled = 0;
    for (const auto& blk : f->blocks)
        for (const auto& in : blk->instructions)
            if (readsConstantPool(in.op) && accessesMemory(in.op)) ++pooled;
    if (g_testOptLevel != OptLevel::O0) REQUIRE(pooled >= 1);   // the arithmetic form
    CHECK(localBodyPurity(*f, nullptr) == CallableInfo::Purity::CONSTANT);
}

// ASM_BLOCK is a static op: without its own case the per-op path would take an `#asm`
// load for register arithmetic and report the body CONST.
TEST_CASE("purity: an #asm block that reads memory makes a body NEITHER", "[purity][asm]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        function f(int* p) -> int {
            int r = 0;
            #asm in(r10, p), out(r11d, r) {
                MOV r11d, [r10];
            }
            return r;
        }
    )", "f");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    CHECK(localBodyPurity(*cfg->function, nullptr) == CallableInfo::Purity::NEITHER);
}

// An `#asm` block that touches only registers hides no definition but its own outputs.
// Dropping EVERY register's definition in a body holding one, purity would read zeroing a
// local struct (a mem_zero through a register holding the slot's address) as a write a caller
// sees: an inlined bits.ilog2 making math's fmod_any NEITHER, and every loop calling it scalar.
TEST_CASE("purity: an #asm block keeps a local's zeroing frame traffic", "[purity][asm]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        struct S { u64 m; i64 e; };
        function f(u64 a) -> u64 {
            S s;
            if (a != 0) { s.m = a; s.e = 3; }
            u64 y;
            #asm out(rax, y), in(rcx, a) {
                LZCNT rax, rcx;
            }
            return y + s.m + u64(s.e);
        }
    )", "f");
    REQUIRE(cfg);
    REQUIRE(cfg->function);
    CHECK(localBodyPurity(*cfg->function, nullptr) != CallableInfo::Purity::NEITHER);
}

// A PURE call reads only memory it can name, exactly as an impure call only clobbers
// what it can name -- so a store to a local whose address never leaves the function is
// dead across either. Excusing the impure call (a wildcard Def) but not the pure one (a
// wildcard Use), DSE would keep MORE dead stores alive for making a callee pure.
TEST_CASE("DSE: a pure callee keeps no more dead local stores than an impure one", "[cfg][memssa][dse]") {
    const char* src = R"(
        struct Adder { int offset; };
        operator () (Adder a, int x) -> int { return a.offset + x; }
        #noinline function g(int v) -> int { return v + 1; }
        function f(int a) -> int {
            Adder add5 = Adder{5};
            return g(add5(a));
        }
    )";
    auto storesAfter = [&](CallableInfo::Purity calleePurity) -> size_t {
        Runtime rt;
        auto cfg = buildCFGForFunction(rt, src, "f");
        REQUIRE(cfg);
        for (CallableInfo* ci : rt.callables.getOverloads(ISYM("g"))) {
            ci->purity = calleePurity;
            ci->purityComputed = true;
        }
        PipelineConfig config = optLevelToConfig(OptLevel::O2);
        runPipeline(rt.callables, *cfg, config);
        size_t n = 0;
        for (auto& blk : cfg->blocks) {
            if (!blk || !blk->reachable || !blk->irBlock) continue;
            for (auto& in : blk->irBlock->instructions)
                if (isMemStore(in.op) && !InstrAccess::isNoDef(in.op)) ++n;
        }
        return n;
    };
    const size_t impure = storesAfter(CallableInfo::Purity::NEITHER);
    const size_t pure   = storesAfter(CallableInfo::Purity::PURE);
    CHECK(pure <= impure);
}

// STORE-TO-LOAD THROUGH A MEMORY PHI (atax's `tmp[i] += A[...] * x[j]`). The preheader
// stores the location and the latch stores the sum, with only loads between, so the load
// at the loop top is a phi of the two stored values and the sum stays in a register; the
// store remains (`tmp` may alias `A`). Three things each keep it in memory: StoreToLoad
// stopping at a memory phi or at FP loads; the in-place index widen making `i` a phi in the
// loop, re-widened every iteration, so the store and load name it differently; and the
// address path that folds an ADD_RR index not canonicalizing it. `clobbered` is the
// refusal: a store through `a` may write `t[i]` between, so the load must stay.
const char* const kCarriedSum = R"(
function carried(double* t, double* a, double* x, int i, int n) -> void {
    t[i] = 0.0;
    int j = 0;
    while (j < n) { t[i] = t[i] + a[j] * x[j]; ++j; }
}
function clobbered(double* t, double* a, int i, int n) -> void {
    int j = 0;
    while (j < n) { t[i] = t[i] + a[j]; a[j] = 1.0; ++j; }
}
)";

// Memory reads and stores in the function's loops after the -O2 pipeline.
struct LoopMem { int reads = 0, stores = 0; };
LoopMem loopMemAccesses(const char* fn) {
    Runtime rt;                                 // one program per Runtime
    const std::string src = std::string(kCarriedSum) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    am.getResult<LoopAnalysis>(*cfg);
    LoopMem m;
    for (auto& b : cfg->blocks) {
        if (!b->reachable || !b->irBlock || !b->loop) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (isMemStore(in.op)) ++m.stores;
            else if (accessesMemory(in.op)) ++m.reads;
        }
    }
    return m;
}

// The counts are of the scalar loop: the vectorizer widens `carried`'s sum in order and writes
// t[i] once after its vector loop, a loop with reads and no store.
TEST_CASE("StoreToLoad: a loop-carried store/load pair becomes a register phi (needs PHORM_LOOP_VECTORIZE=0)",
          "[.loop-vectorize-off]") {
    requireLegFlag("loop-vectorize", 0, "loop-vectorize-off");
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    // Per body copy (unrolling repeats it): one store of t[i], reads of a[j] and x[j] only
    // -- t[i] arrives in a register. Unforwarded it would be three reads per store.
    const LoopMem carried = loopMemAccesses("carried");
    REQUIRE(carried.stores > 0);
    CHECK(carried.reads == 2 * carried.stores);
    // The store to a[j] may write t[i], so each copy still reads t[i] and a[j]: two reads
    // for its two stores.
    const LoopMem clobbered = loopMemAccesses("clobbered");
    REQUIRE(clobbered.stores > 0);
    CHECK(clobbered.reads == clobbered.stores);
}

TEST_CASE("StoreToLoad Exec: a carried sum matches memory, and an aliasing store is honored",
          "[cfg][memssa][stl][exec]") {
    Runtime rt;
    const std::string src = std::string(kCarriedSum) + R"(
        function main() -> int {
            double<8> t; double<8> a; double<8> x;
            for 0..8 : k { a[k] = double(k + 1); x[k] = double(2 * k); t[k] = 0.0; }
            carried(&t[0], &a[0], &x[0], 3, 8);
            double want = 0.0;
            for 0..8 : k { want = want + a[k] * x[k]; }
            int bad = int(t[3] - want);
            // t aliases a: t[2] is a[2], set to 1.0 at j == 2 and read back after it.
            double<8> b;
            for 0..8 : k { b[k] = double(k + 1); }
            clobbered(&b[0], &b[0], 2, 8);
            // j=0: b2=3+1=4; j=1: 4+2=6; j=2: 6+6=12, then b2=1; j=3..7: 1+4+5+6+7+8 = 31.
            bad += int(b[2] - 31.0);
            return bad;
        }
    )";
    // 0 is correct; otherwise the summed difference from the reference values.
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// A store reaching a load the earlier FoldLoadIntoAlu already fused into an FP subtract (`subsd
// x, [r + i*8]`) forwards as that subtract's register form. Forwarding only plain loads would
// send a block operator's residual -- the row sum stored to r[i], `b - r[i]` once its one-trip
// loop flattens -- through memory on Gauss-Seidel's dependency chain.
TEST_CASE("StoreToLoad: a store forwards into an FP subtract's memory operand", "[cfg][memssa][stl][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // the fused form and the late forwarding are -O2
    const std::string src = R"(
        #noinline function resid(double* r, const double* b, i64 i, double s) -> double {
            r[i] = s;
            for 0..(i + 1) - i : k { r[i + k] = b[i + k] - r[i + k]; }
            return r[i];
        }
        function main() -> int {
            double<4> r;
            double<4> b;
            for 0..4 : k {
                r[k] = 0.0;
                b[k] = double(k);
            }
            return int(resid(&r[0], &b[0], 2, 0.5) * 2.0) - 3;   // (2 - 0.5) * 2
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "resid@");
    INFO(fn);
    REQUIRE(!fn.empty());
    size_t memSubs = 0;
    size_t at = 0;
    while ((at = fn.find("subsd", at)) != std::string::npos) {
        const size_t eol = fn.find('\n', at);
        if (fn.substr(at, eol - at).find('[') != std::string::npos) ++memSubs;
        at = eol;
    }
    CHECK(memSubs == 0);
}

// A phi of a local's address keeps the local unescaped (SlotEscapeRun: a phi is a derivation
// step), and when every input is that address an access through it is an access to the local
// (resolveAddr's stepPhi). The store through each `p` below must reach the read after it.
// Losing the phi as a pointer that may reach the local when an input comes from elsewhere
// (`outside`), placing it at one input's offset (`two`), losing the loop's bumped pointer
// (`bump`), or a phi of two locals (`pair`) would let alias() call the store and the read
// disjoint and forward the stale value. `touch` keeps each `if` a branch: if-converted, the
// phi is a cmov, which escapes the local anyway.
TEST_CASE("MemorySSA Exec: a store through a phi of local addresses reaches the local",
          "[cfg][memssa][exec]") {
    Runtime rt;
    const char* src = R"(
        i64 g_touched = 0;
        #noinline function touch() -> void { g_touched += 1; }
        #noinline function outside(bool c, i64* other) -> i64 {
            i64<4> s;
            s[0] = 1;
            i64* p = other;
            if (c) { p =@ &s[0]; touch(); }
            p = 7;
            return s[0] * 10 + other[0];
        }
        #noinline function two(bool c) -> i64 {
            i64<4> s;
            s[1] = 1;
            s[2] = 2;
            i64* p = &s[1];
            if (c) { p =@ &s[2]; touch(); }
            p = 9;
            return s[1] * 10 + s[2];
        }
        #noinline function bump(i64 n) -> i64 {
            i64<8> s;
            i64* p = &s[0];
            i64 v = 0;
            while (v < n) {
                v += 1;
                p = v;
                p =@ p +@ 1;
            }
            i64 t = 0;
            for 0..8 : k { t = t * 10 + s[k]; }
            return t;
        }
        #noinline function pair(bool c) -> i64 {
            i64<2> a;
            i64<2> b;
            a[0] = 1;
            b[0] = 2;
            i64* p = &a[0];
            if (c) { p =@ &b[0]; touch(); }
            p = 5;
            return a[0] * 10 + b[0];
        }
        function main() -> int {
            i64<1> o;
            o[0] = 5;
            if (outside(true, &o[0]) != 75) { return 1; }
            if (outside(false, &o[0]) != 17) { return 2; }
            if (two(true) != 19) { return 3; }
            if (two(false) != 92) { return 4; }
            if (bump(8) != 12345678) { return 5; }
            if (bump(3) != 12300000) { return 6; }
            if (pair(true) != 15) { return 7; }
            if (pair(false) != 52) { return 8; }
            return 0;
        }
    )";
    auto result = rt.run(src, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// PostDominanceAnalysis (cross-block DSE phase-2 foundation). A diamond
// (if/else reconverging before return): the merge post-dominates the branch,
// neither arm does, and the exit post-dominates everything.
TEST_CASE("PostDominance: diamond merge post-dominates the branch", "[cfg][postdom]") {
    Runtime rt;
    auto cfg = buildCFGForMain(rt, kDiamondMain);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    am.getResult<ReachabilityAnalysis>(*cfg);
    am.getResult<PostDominanceAnalysis>(*cfg);

    auto reachSuccs = [](CFGBlock* b) {
        std::vector<CFGBlock*> s;
        for (CFGBlock* x : b->successors) if (x->reachable) s.push_back(x);
        return s;
    };

    // Branch block B: the (only) block with two reachable successors.
    CFGBlock* B = nullptr;
    for (auto& blk : cfg->blocks) {
        if (blk->reachable && reachSuccs(blk.get()).size() == 2) { B = blk.get(); break; }
    }
    REQUIRE(B);
    auto arms = reachSuccs(B);
    CFGBlock* S1 = arms[0];
    CFGBlock* S2 = arms[1];

    // Merge M: the block both arms flow into.
    CFGBlock* M = nullptr;
    for (CFGBlock* a : reachSuccs(S1))
        for (CFGBlock* b : reachSuccs(S2))
            if (a == b) { M = a; break; }
    REQUIRE(M);

    // Exit: the (reachable) block with no reachable successor.
    CFGBlock* exit = nullptr;
    for (auto& blk : cfg->blocks)
        if (blk->reachable && reachSuccs(blk.get()).empty()) { exit = blk.get(); break; }
    REQUIRE(exit);

    CHECK(PostDominanceAnalysis::postDominates(B, B));        // reflexive
    CHECK(PostDominanceAnalysis::postDominates(M, B));        // every path from B reaches M
    CHECK(PostDominanceAnalysis::postDominates(exit, B));     // exit post-dominates all
    CHECK_FALSE(PostDominanceAnalysis::postDominates(S1, B)); // S2 path skips S1
    CHECK_FALSE(PostDominanceAnalysis::postDominates(S2, B)); // S1 path skips S2
    CHECK_FALSE(PostDominanceAnalysis::postDominates(B, M));  // B runs before M, not after
}

// A store of a constant is one instruction, `mov [m], imm`, when the constant has no other
// use: materializing it in a register first is a second instruction and a register. A qword
// store takes a sign-extended 32-bit immediate, so a constant outside that range keeps its
// register.
TEST_CASE("StoreImm: a constant with no other use is stored as an immediate", "[cfg][storeimm][exec]") {
    const char* src = R"(
        struct Rec { i64 a; int b; u8 c; u16 d; }
        #noinline function fill(Rec* r) -> void { r.a = 5; r.b = -7; r.c = 200; r.d = 60000; }
        #noinline function clear(Rec* r) -> void { r.a = 0; r.b = 0; r.c = 0; r.d = 0; }
        #noinline function wide(i64* p) -> void { *p = 4294967296; }
        #noinline function indexed(int* p, i64 i) -> void { p[i] = 77; p[i + 1] = -1; }
        function main() -> int {
            int bad = 0;
            Rec r;
            fill(&r);
            if (r.a != 5 || r.b != -7 || r.c != 200 || r.d != 60000) { bad += 1; }
            clear(&r);
            if (r.a != 0 || r.b != 0 || r.c != 0 || r.d != 0) { bad += 2; }
            i64 w = 0;
            wide(&w);
            if (w != 4294967296) { bad += 4; }
            int<4> xs;
            indexed(&xs[0], 1);
            if (xs[1] != 77 || xs[2] != -1) { bad += 8; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // the fold is a cleanup, O1 and up
    // The stores of a listing, by what they store: `mov <size> [..], <source>` with a number
    // for a source or a register. (Counted so, not as every `mov`: a framed build's prologue
    // has a `mov rbp, rsp` of its own.)
    struct Stores { size_t immediate = 0; size_t fromRegister = 0; };
    const auto storesOf = [](const std::string& body) {
        Stores s;
        for (size_t at = body.find("], "); at != std::string::npos; at = body.find("], ", at + 1)) {
            const size_t lineStart = body.rfind('\n', at) + 1;
            if (body.compare(lineStart, 6, "  mov ") != 0) continue;
            const char first = body[at + 3];
            if (first == '-' || (first >= '0' && first <= '9')) ++s.immediate;
            else ++s.fromRegister;
        }
        return s;
    };
    struct Want { const char* fn; size_t stores; };
    for (const Want& w : { Want{"fill@", 4}, Want{"clear@", 4}, Want{"indexed@", 2} }) {
        const std::string body = functionAsm(dump, w.fn);
        INFO(body);
        REQUIRE(!body.empty());
        const Stores s = storesOf(body);
        CHECK(s.immediate == w.stores);
        CHECK(s.fromRegister == 0);
        CHECK(countOf(body, "  xor ") == 0);
    }
    // 2^32 is outside a qword store's sign-extended imm32: it keeps its register.
    const std::string wide = functionAsm(dump, "wide@");
    INFO(wide);
    REQUIRE(!wide.empty());
    const Stores w = storesOf(wide);
    CHECK(w.immediate == 0);
    CHECK(w.fromRegister == 1);
}

// `mov r, 0` becomes `xor r, r` where the flags it would clobber are dead. A zero set up
// in a loop preheader is followed by nothing in its own block, so that question has to be
// asked of the loop header it falls into: the counter of an unrolled loop is exactly that.
TEST_CASE("ZeroIdiom: a zero in a loop preheader is the xor idiom", "[cfg][zeroidiom][exec]") {
    const char* src = R"(
        #noinline function count(u8* p, int n, u8 c) -> int {
            int k = 0;
            for 0..n : i { if (p[i] == c) { ++k; } }
            return k;
        }
        function main() -> int {
            u8<12> b;
            for 0..12 : i { b[i] = u8(i % 3); }
            return count(&b[0], 12, 1) == 4 ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the unrolled loop's preheader is -O2's
    const std::string body = functionAsm(dump, "count@");
    INFO(body);
    REQUIRE(!body.empty());
    // A register loaded with the constant 0: `  mov <reg>, 0`.
    size_t zeroLoads = 0;
    for (size_t at = body.find("  mov "); at != std::string::npos; at = body.find("  mov ", at + 1)) {
        const size_t end = body.find('\n', at);
        const std::string line = body.substr(at, end == std::string::npos ? std::string::npos : end - at);
        if (line.find('[') == std::string::npos && line.size() >= 3 && line.compare(line.size() - 3, 3, ", 0") == 0)
            ++zeroLoads;
    }
    CHECK(zeroLoads == 0);
}

// Two selects on one value each bring a compare of their own, and the second repeats the
// first exactly with only a CMOV between, which writes no flag: one compare serves both.
TEST_CASE("Peephole: a compare that repeats an earlier one is dropped", "[cfg][peephole][exec]") {
    const char* src = R"(
        #noinline function sign(int x) -> int { return x > 0 ? 1 : (x < 0 ? -1 : 0); }
        function main() -> int {
            return (sign(5) == 1 && sign(-5) == -1 && sign(0) == 0) ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the selects are -O2's if-conversion
    const std::string body = functionAsm(dump, "sign@");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "  test ") + countOf(body, "  cmp ") == 1);
}

// robots' P6e stand probe, reduced (cut by cut, the failure checked after each; its physics
// replaced by #noinline stand-ins, since main inlines none of it). The accumulators start at
// one shared zero, a 16-byte xorps, which may live in 16..31 on AVX-512 and does once the
// doubles fill 0..15; its copies into the scalars are register copies, which take any bank.
// Copy propagation then renamed a scalar movsd's source through that copy to xmm16, and a
// scalar SSE/VEX op then had no EVEX form: "MOVSD_RR has no EVEX form" at -O2. A rename is kept
// only when the instruction still encodes, as it is or as YmmFinalize's VEX twin
// (encodableWithItsRegisters). Without AVX-512 there is no upper bank, and the test only runs.
TEST_CASE("Peephole: XMM copy propagation renames into 16..31 only an op that reaches them",
          "[cfg][peephole][evex][exec][regression]") {
    const char* src = R"phorm(
        import math;
        import string;
        struct worldS { double<64> q; }
        struct standBody { double<40> sp; double sHip; double sKnee; double sAnk; double torsoZ; }
        struct stepBufs { double* wG; double<32> tauZ; }
        struct stepObs {
            i64 ret; bool finite; i64 selfColl;
            double roll; double yaw; double pitch; double comY; double comZ; double zTorso;
        }
        #noinline function standBodyMake() -> standBody {
            standBody b;
            for 0..40 : i { b.sp[i] = double(i) * 0.01; }
            b.sHip = -0.2;
            b.sKnee = 0.4;
            b.sAnk = -0.2;
            b.torsoZ = 1.03;
            return b;
        }
        #noinline function buildWorld(worldS* w, const standBody* b) -> i64 {
            for 0..64 : i { w.q[i] = b.sp[i % 40] + b.torsoZ; }
            return 16;
        }
        #noinline function stepBufsNew() -> stepBufs {
            stepBufs b;
            b.wG =@ alloc(64 * 8);
            memset(b.wG, 0, 64 * 8);
            for 0..32 : i { b.tauZ[i] = 0; }
            return b;
        }
        #noinline function stepBufsFree(stepBufs* b) -> void { free(b.wG); }
        #noinline function obsStep(worldS* w, stepBufs* bufs, const double h,
                                   const double hL, const double kL, const double aL,
                                   const double hR, const double kR, const double aR) -> stepObs {
            for 0..64 : i { w.q[i] = w.q[i] + h * (hL + kL + aL - hR - kR - aR + bufs.tauZ[i % 32]); }
            stepObs o;
            o.ret = 30;
            o.finite = true;
            o.selfColl = 0;
            o.roll = w.q[1] * 1e-9;
            o.yaw = w.q[2] * 1e-9;
            o.pitch = w.q[3] * 1e-4;
            o.comY = w.q[4] * 1e-6;
            o.comZ = w.q[5];
            o.zTorso = w.q[6];
            return o;
        }
        #noinline function ok(char* what, bool pass) -> int {
            if (!pass) { print(`FAIL {what}\n`); }
            return pass ? 0 : 1;
        }
        function main() -> int {
            int fails = 0;
            print("a\n");
            print("b\n");
            print("c\n");
            print("d\n\n");
            const standBody body = standBodyMake();
            const double sHip = body.sHip;
            const double sKnee = body.sKnee;
            const double sAnk = body.sAnk;
            worldS w;
            const i64 lay = buildWorld(&w, &body);
            if (lay != 16) {
                print(`layout {lay}\n`);
                return 1;
            }
            stepBufs bufs = stepBufsNew();
            i64 stepFail = 0;
            i64 selfColl = 0;
            i64 nonFinite = 0;
            i64 fallStep = -1;
            double zMin = 1e9;
            double zSum200 = 0;
            double maxAbsRoll = 0;
            double maxAbsPitch = 0;
            double maxAbsYaw = 0;
            double comYDrift = 0;
            const double z0 = zSum200 / 200.0;
            for 0..500 : i {
                const stepObs o = obsStep(&w, &bufs, 2e-3, sHip, sKnee, sAnk, sHip, sKnee, sAnk);
                if (o.ret < 0) { stepFail++; }
                if (!o.finite) { nonFinite++; }
                selfColl = selfColl + o.selfColl;
                if (fabs(o.roll) > maxAbsRoll) { maxAbsRoll = fabs(o.roll); }
                if (fabs(o.pitch) > maxAbsPitch) { maxAbsPitch = fabs(o.pitch); }
                if (fabs(o.yaw) > maxAbsYaw) { maxAbsYaw = fabs(o.yaw); }
                if (o.zTorso < zMin) { zMin = o.zTorso; }
            }
            print(`roll={to_precision(maxAbsRoll * 57.29577951308232, 6)} pitch={to_precision(maxAbsPitch * 57.29577951308232, 6)} yaw={to_precision(maxAbsYaw * 57.29577951308232, 6)}\n`);
            fails += ok("C1", fallStep < 0 && zMin >= 0.62 && zMin >= z0 - 0.35);
            fails += ok("C2", nonFinite == 0);
            fails += ok("C3", maxAbsRoll < 0.17453292519943295 && maxAbsYaw < 0.17453292519943295
                        && comYDrift < 0.03 && maxAbsPitch < 0.2617993877991494);
            fails += ok("C4", selfColl == 0);
            fails += ok("C5", stepFail == 0);
            stepBufsFree(&bufs);
            return fails;
        }
    )phorm";
    Runtime rt;
    auto r = rt.run(Strng(src), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// robots' p6dCompareS2, reduced cut by cut. `band` merges the two double parameters through a
// PHI, which is each parameter's only use. The low-bank forbid read a value's uses through
// getXmmUses, which lists no PHI input, so on AVX-512 the parameter took xmm16, and the
// to_precision calls it is live across were bracketed by an 8-byte spill: then a VEX-only MOVSD,
// "MOVSD_MR has no EVEX form" at -O2. A scalar may take 16..31 since VMOVSD has its EVEX form
// (avx512.md P8); the PHI inputs still answer to the low-bank rule, and the spill must encode.
// #noinline keeps the parameters parameters (inlined into main, they are constants). Without
// AVX-512 there is no upper bank, and the test only runs.
TEST_CASE("Colouring: a scalar used only as a PHI input is spilled around calls in any bank",
          "[cfg][regalloc][evex][exec][regression]") {
    const char* src = R"phorm(
        import string;
        struct cmpResult { bool ok; string report; }
        #noinline function pickBands(const double band1, const double band2) -> cmpResult {
            cmpResult out;
            string rep;
            for 0..2 : q {
                const i64 kt = q == 0 ? 499 : 999;
                const double band = q == 0 ? band1 : band2;
                rep += to_precision(band, 8);
            }
            out.report = rep;
            return out;
        }
        function main() -> int {
            const cmpResult r = pickBands(0.008, 0.025);
            return r.report == "0.0080.025" ? 0 : 1;
        }
    )phorm";
    Runtime rt;
    auto r = rt.run(Strng(src), g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// A local written and then copied whole through a pointer (`Big z; z.a = k; *dst = z;`, a
// buffer's elements reset from a zeroed temporary) is a temporary: the copy's destination
// takes the writes directly, and the temporary, which nothing else reads, goes with its copy.
// The body of the two cases below, at target level `level`: the listing's vector copies are
// `vmovdqu`, at v4 `vmovdqu64` too (countOpAt).
void copyForwardTemporaryAt(int level) {
    const char* src = R"(
        struct Big { i64 a; i64 b; i64 c; i64 d; i64 e; }
        struct Gap { int a; i64 b; int c; i64 d; i64 e; }

        #noinline function big_zero(Big* dst) -> void { Big z; *dst = z; }
        #noinline function big_fill(Big* dst, i64 k) -> void { Big z; z.a = k; z.c = k * 2; *dst = z; }
        #noinline function reset_all(Big* xs, i64 n) -> void { for 0..n : i { Big z; xs[i] = z; } }
        // The destination is written between the temporary's writes and the copy.
        #noinline function big_between(Big* dst, i64 k) -> void { Big z; z.a = k; dst.b = 77; dst.a = 78; *dst = z; }
        // Padding bytes are part of the copy.
        #noinline function gap_fill(Gap* dst, int k) -> void { Gap z; z.a = k; z.c = k + 1; z.e = 9; *dst = z; }
        // The temporary is read again after the copy: the copy stays a copy.
        #noinline function big_keep(Big* dst, i64 k) -> i64 { Big z; z.b = k; *dst = z; dst.b = 99; return z.b; }
        // Two copies of one temporary.
        #noinline function big_twice(Big* p, Big* q, i64 k) -> void { Big z; z.d = k; *p = z; z.e = k; *q = z; }
        // The temporary outlives an iteration: each copy carries the fields set before it.
        #noinline function carried(Big* xs, i64 n) -> void { Big z; for 0..n : i { if (i == 2) { z.b = 5; } z.a = i; xs[i] = z; } }

        function sum(Big* b) -> i64 { return b.a + b.b * 10 + b.c * 100 + b.d * 1000 + b.e * 10000; }
        function dirty(Big* b) -> void { b.a = 7; b.b = 7; b.c = 7; b.d = 7; b.e = 7; }

        function main() -> int {
            int bad = 0;
            Big t;
            dirty(&t);
            big_zero(&t);
            if (sum(&t) != 0) { bad |= 1; }
            dirty(&t);
            big_fill(&t, 5);
            if (sum(&t) != 5 + 1000) { bad |= 2; }
            Big<4> xs;
            for 0..4 : i { dirty(&xs[i]); }
            reset_all(&xs[0], 4);
            for 0..4 : i { if (sum(&xs[i]) != 0) { bad |= 4; } }
            dirty(&t);
            big_between(&t, 3);
            if (sum(&t) != 3) { bad |= 8; }
            Gap g;
            g.a = -1; g.b = -1; g.c = -1; g.d = -1; g.e = -1;
            gap_fill(&g, 4);
            if (g.a != 4 || g.b != 0 || g.c != 5 || g.d != 0 || g.e != 9) { bad |= 16; }
            dirty(&t);
            if (big_keep(&t, 6) != 6 || t.b != 99 || t.a != 0) { bad |= 32; }
            Big u;
            dirty(&t);
            dirty(&u);
            big_twice(&t, &u, 2);
            if (sum(&t) != 2000 || sum(&u) != 2000 + 20000) { bad |= 64; }
            for 0..4 : i { dirty(&xs[i]); }
            carried(&xs[0], 4);
            if (sum(&xs[0]) != 0 || sum(&xs[1]) != 1 || sum(&xs[2]) != 52 || sum(&xs[3]) != 53) { bad |= 128; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the memory passes are -O2's
    // A copy's chunks are vector loads from the temporary (`vmovdqu xmm, [..]`); the writes
    // that replace it are stores.
    for (const char* fn : { "big_zero@", "big_fill@", "reset_all@", "big_between@", "gap_fill@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(countOpAt(level, body, "vmovdqu xmm", "vmovdqu64 xmm") == 0);
    }
    const std::string keep = functionAsm(dump, "big_keep@");
    INFO(keep);
    REQUIRE(!keep.empty());
    CHECK(countOpAt(level, keep, "vmovdqu xmm", "vmovdqu64 xmm") > 0);
}

TEST_CASE("CopyForward: a copy out of a local temporary writes its destination directly",
          "[cfg][memssa][copyfwd][exec]") {
    if (runsAtLevel(3)) copyForwardTemporaryAt(3);
}

TEST_CASE("CopyForward: a copy out of a local temporary writes its destination directly (v4)",
          "[cfg][memssa][copyfwd][exec][evex]") {
    if (runsAtLevel(4)) copyForwardTemporaryAt(4);
}

// The call slot: `d = f(...)` with a large result returns into a temporary that is then
// copied whole into d (the robots narrowphase copied 5 KB after every pair call). When f
// cannot reach d, f returns into d and the copy goes. When it can (d passed to f by value or
// by pointer), or d is read between the call and the copy, the copy stays: f writing its
// result over d would change what it reads.
TEST_CASE("CopyForward: a call returns its large result straight into the assigned local",
          "[cfg][memssa][copyfwd][exec]") {
    const char* src = R"(
        struct Row { i64 a; double d; double<3> p; }
        struct Set { i64 count; Row<64> rows; }
        struct Outer { i64 tag; Set s; }

        #noinline function make(i64 k) -> Set {
            Set r;
            r.count = k % 5;
            for 0..r.count : i { r.rows[i].a = k + i; r.rows[i].d = i; r.rows[i].p[2] = 0.5; }
            return r;
        }
        #noinline function other(i64 k) -> Set {
            Set r;
            r.count = 1;
            r.rows[0].a = -k;
            return r;
        }
        // The result's rows are the argument's shifted up by one: returned over the argument,
        // each row would read one already shifted.
        #noinline function shift(Set s, i64 k) -> Set {
            Set r;
            r.count = s.count + 1;
            for 0..s.count : i { r.rows[i + 1] = s.rows[i]; }
            r.rows[0].a = k;
            return r;
        }
        #noinline function grow(const Set* s, i64 k) -> Set {
            Set r;
            r.count = s.count + 1;
            for 0..s.count : i { r.rows[i + 1] = s.rows[i]; }
            r.rows[0].a = k;
            return r;
        }
        function weigh(const Set* s) -> i64 {
            i64 w = 0;
            for 0..s.count : i { w = w * 7 + s.rows[i].a + i64(s.rows[i].d) + i64(s.rows[i].p[2] * 2.0); }
            return w * 100 + s.count;
        }
        function weighAll(i64 n) -> i64 {
            i64 w = 0;
            for 0..n : k { const Set m = make(k); const Set o = other(k); w += k % 2 == 0 ? weigh(&m) : weigh(&o); }
            return w;
        }

        // Forwarded: two producers into one local, in a loop.
        #noinline function assign_loop(i64 n) -> i64 {
            Set ps;
            i64 w = 0;
            for 0..n : k {
                if (k % 2 == 0) { ps = make(k); } else { ps = other(k); }
                w += weigh(&ps);
            }
            return w;
        }
        // Forwarded past loads through a pointer parameter (the narrowphase's world pointer):
        // the call's returned local is out of their reach.
        #noinline function through_pointer(const Set* base, i64 n) -> i64 {
            Set ps;
            i64 w = 0;
            for 0..n : k {
                ps = make(k + base.count);
                w += weigh(&ps) + base.rows[0].a;
            }
            return w;
        }
        // Forwarded into a field of a larger local.
        #noinline function into_field(i64 k) -> i64 {
            Outer o;
            o.tag = 3;
            o.s = make(k);
            return weigh(&o.s) * 10 + o.tag;
        }
        // Declined: the destination is the call's argument, by value and by pointer.
        #noinline function by_value(i64 n) -> i64 {
            Set ps;
            for 0..n : k { ps = shift(ps, k); }
            return weigh(&ps);
        }
        #noinline function by_pointer(i64 n) -> i64 {
            Set ps;
            for 0..n : k { ps = grow(&ps, k); }
            return weigh(&ps);
        }
        // Declined: the destination is read between the call and the copy.
        #noinline function read_between(i64 k) -> i64 {
            Set ps = other(k);
            const Set t = make(k);
            const i64 before = weigh(&ps);
            ps = t;
            return before * 1000 + weigh(&ps);
        }

        function main() -> int {
            int bad = 0;
            if (assign_loop(9) != weighAll(9)) { bad |= 1; }
            const Set m = make(4);
            if (into_field(4) != weigh(&m) * 10 + 3) { bad |= 2; }
            const Set b = other(5);
            i64 expect = 0;
            for 0..6 : k { const Set e = make(k + 1); expect += weigh(&e) - 5; }
            if (through_pointer(&b, 6) != expect) { bad |= 32; }
            // Rows hold the step that put them there, newest first: 3, 2, 1, 0.
            if (by_value(4) != ((3 * 7 + 2) * 7 + 1) * 7 * 100 + 4) { bad |= 4; }
            if (by_pointer(4) != ((3 * 7 + 2) * 7 + 1) * 7 * 100 + 4) { bad |= 8; }
            const Set o = other(6);
            const Set m6 = make(6);
            if (read_between(6) != weigh(&o) * 1000 + weigh(&m6)) { bad |= 16; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the memory passes are -O2's
    for (const char* fn : { "assign_loop@", "into_field@", "through_pointer@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(body.find("name=memcpy") == std::string::npos);
    }
    for (const char* fn : { "by_value@", "by_pointer@", "read_between@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        CHECK(body.find("name=memcpy") != std::string::npos);
    }
}

// The reuse of p[i] in the branch has room: twelve of the fourteen registers. The four q loads
// beside it merge in the same round, into values held to the end anyway; priced while their
// uses still name the removed loads, the reuse read four registers more and was refused. A
// later round allowed it, so only the first answer shows the difference.
TEST_CASE("LoadCSE: a reuse is priced without the loads its round already removed "
          "(needs PHORM_CFG_DEBUG=1)", "[.load-cse-priced]") {
    requireLegFlag("cfg-debug", 1, "load-cse-priced");
    OutputCapture cap(OutputCapture::Err, OutputCapture::Layer::Descriptor);
    Runtime rt;
    auto result = rt.run(R"(
        #noinline function priced_reuse(const int* q, const int* p, i64 i, int n) -> int {
            const int c0 = q[0], c1 = q[1], c2 = q[2], c3 = q[3];
            const int c4 = q[4], c5 = q[5], c6 = q[6], c7 = q[7];
            int s = p[i] * n;
            if (s > n) {
                s += p[i] ^ n;
                s = s * q[0] + (s ^ q[1]) * q[2] + (s ^ q[3]);
            }
            return s + c0 * c1 + c2 * c3 + c4 * c5 + c6 * c7;
        }
        function main() -> int {
            const auto p = [1, 2, 3, 4];
            const auto q = [1, 2, 3, 4, 5, 6, 7, 8];
            return priced_reuse(&q[0], &p[0], 2, 2);
        }
    )", g_testOptLevel);
    const std::string trace = cap.err();
    INFO(trace);
    REQUIRE(result.has_value());
    CHECK(*result == 125);
    CHECK(countOf(trace, "ALLOW (headroom)") == 1);
    CHECK(countOf(trace, "DECLINE (no headroom)") == 0);
}

// A small struct or enum that arrives in a register (a call's result, a by-value parameter) is
// stored whole and read back a field at a time. Each of those loads lies inside the stored
// register, so it is a shift and an extension of that register, and the slot then has no
// reader (LLVM GVN's load from a clobbering wider store). Every width and signedness, a field
// in the middle and the one at the top, against values computed without the struct.
TEST_CASE("StoreToLoad: a narrow load inside a wider stored register reads the register",
          "[cfg][memssa][stl][exec]") {
    const char* src = R"(
        struct Mix { u8 a; i8 b; i16 c; int d; }
        struct Pair { u32 lo; u32 hi; }

        #noinline function mix(int k) -> Mix { Mix m; m.a = u8(k & 255); m.b = i8(-3); m.c = i16(-k); m.d = k * 1000; return m; }
        #noinline function pair(u32 k) -> Pair { Pair p; p.lo = k; p.hi = ~k; return p; }

        #noinline function fields(int k) -> i64 {
            Mix m = mix(k);
            return i64(m.a) + i64(m.b) * 1000 + i64(m.c) * 1000000 + i64(m.d);
        }
        #noinline function halves(u32 k) -> u64 {
            Pair p = pair(k);
            return u64(p.lo) * 3 + u64(p.hi);
        }
        // The slot is written again between the store and one of the reads: that read is of
        // the new byte, the others of the register.
        #noinline function patched(int k) -> i64 {
            Mix m = mix(k);
            m.b = i8(5);
            return i64(m.a) + i64(m.b) * 1000 + i64(m.d);
        }

        function main() -> int {
            int bad = 0;
            if (fields(7) != 7 - 3000 - 7000000 + 7000) { bad |= 1; }
            if (fields(300) != 44 - 3000 - 300000000 + 300000) { bad |= 2; }
            if (fields(-2) != 254 - 3000 + 2000000 - 2000) { bad |= 4; }
            const u32 k = 4000000000;
            if (halves(k) != u64(k) * 3 + u64(~k)) { bad |= 8; }
            if (halves(0) != 4294967295) { bad |= 16; }
            if (patched(7) != 7 + 5000 + 7000 || patched(-2) != 254 + 5000 - 2000) { bad |= 32; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the memory passes are -O2's
    for (const char* fn : { "fields@", "halves@" }) {
        const std::string body = functionAsm(dump, fn);
        INFO(body);
        REQUIRE(!body.empty());
        // No field is read from memory, and the store nothing reads is gone with them. Every
        // field is 1, 2 or 4 bytes; a qword access is the call's own (its dispatch-table load
        // under no-direct-call).
        CHECK(countOf(body, "byte [") == 0);
        CHECK(countOf(body, " word [") == 0);
        CHECK(countOf(body, "dword [") == 0);
    }
}

// The whole-store side of the same contract: a load that reads exactly what a store wrote
// still reads only the store's WIDTH of the stored register. A struct stored whole and then
// flipped a field at a time keeps the register's bits above that width live -- the next
// field's -- and a plain register move carries the whole register (the interpreter copies
// it; a coalesced copy leaves it in the JIT too). The reloads of the two halves are then
// OR-recombined, and the OR cannot clear a bit the unflipped copy still sets: the 1->0
// field write is lost. The forward must cut to the load's width and extend (MOVX_RR), as
// the field path above does.
//
// The trigger shape: a FOUR-iteration loop, which the unroller fully expands, so each
// copy's flip is an unconditional one-byte store in the same block as the whole-struct
// store and the reloads (an 8-iteration copy is not expanded and stays correct). The
// base sets only f0, f4, f5 to 1, so each flip is a 1->0 write; f0's flip lands in the
// dword half and survives the leak (its load is the one the flip clobbers, so it reads
// memory), f4/f5's land in the word half and are the ones the leak ate.
TEST_CASE("StoreToLoad Exec: a width-equal load of a whole struct store cuts the stored register to the load's width",
          "[cfg][memssa][stl][exec]") {
    Runtime rt;
    const std::string src = R"(
        struct Preset6 { u8 f0; u8 f1; u8 f2; u8 f3; u8 f4; u8 f5; }

        function presetBase() -> Preset6 {
            Preset6 p;
            p.f0 = 1; p.f1 = 0; p.f2 = 0; p.f3 = 0; p.f4 = 1; p.f5 = 1;
            return p;
        }

        function presetFlipped(const i64 k) -> Preset6 {
            Preset6 p = presetBase();
            if (k == 0) { p.f0 = 0; }
            if (k == 1) { p.f4 = 0; }
            if (k == 2) { p.f5 = 0; }
            return p;
        }

        function main() -> int {
            i64<4> diffs;
            for 0..4 : k {
                const Preset6 p = presetFlipped(k);
                const Preset6 r = presetBase();
                i64 d = 0;
                if (p.f0 != r.f0) { d += 1; }
                if (p.f1 != r.f1) { d += 1; }
                if (p.f2 != r.f2) { d += 1; }
                if (p.f3 != r.f3) { d += 1; }
                if (p.f4 != r.f4) { d += 1; }
                if (p.f5 != r.f5) { d += 1; }
                diffs[k] = d;
            }
            int bad = 0;
            for 0..4 : k {
                if (diffs[k] != (k < 3 ? 1 : 0)) { bad += 1; }
            }
            return bad;
        }
    )";
    // 0 is correct: every flip observed. The old compiler lost the f4/f5 flips (bad = 2).
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}
