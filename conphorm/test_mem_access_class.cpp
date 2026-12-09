// Memory-access classification invariants over the whole op table.
//
// WHY THIS FILE EXISTS. A pass that asks "is this a memory access?" as
// `isMemLoad(op) || isMemStore(op)` is asking the wrong question, and the answer
// is wrong SILENTLY. Those two predicates cover memory-base positions Rs1 and
// Rd; the ARITH_RM read-modify-write family keeps its base in rs2 and answers
// false to both, so a fused `add eax, [mem]` reads memory while looking like a
// register op.
//
// It matters because `foldLoadIntoAlu` CONVERTS the first form into the second
// mid-pipeline, so every pass downstream of it is exposed. Three such passes:
//
//   foldAddressModes            index lives in rs3, so an rs2-only rewrite
//                               reaches the stores and misses every load
//   ScalarEvolution::getAccessAddr   returning null for every fused load-op
//                               hides half of aos_dot's accesses from LSR
//                               (22% on that kernel)
//   dependenceSafeToVectorize   a memory READ that never enters the access
//                               list, in a hazard check that only inspects
//                               pairs involving a store -- a soundness gap
//
// These tests find nothing on a clean corpus (`bench/ab.phorm --mode memclass`
// checks it). Their job is to make a new instance impossible to introduce quietly: when a FOURTH MemBasePos family is added, the partition
// check below fails and names the ops whose classification nobody updated.

#include <inphorm/ir_ops.h>

#include <transphorm/ir_access.h>
#include <transphorm/op_registry.h>

#include <conphorm/catch.hpp>

namespace {

template <typename Fn>
void for_each_op(Fn&& fn) {
    for (size_t i = 0; i < static_cast<size_t>(Op::NUM_OPS); ++i)
        fn(static_cast<Op>(i));
}

} // namespace

TEST_CASE("mem class: accessesMemory is exactly the impure memory-base ops",
          "[mem_class][ir_access]") {
    for_each_op([](Op op) {
        INFO("op = " << opToString(op));
        const bool hasMemBase =
            memBasePos(op) != MemBasePos::None;
        const bool expected = hasMemBase && !InstrAccess::isPure(op);
        CHECK(accessesMemory(op) == expected);
    });
}

TEST_CASE("mem class: load and store are strict subsets of accessesMemory",
          "[mem_class][ir_access]") {
    for_each_op([](Op op) {
        INFO("op = " << opToString(op));
        if (isMemLoad(op))  CHECK(accessesMemory(op));
        if (isMemStore(op)) CHECK(accessesMemory(op));
    });
}

// THE LOAD-BEARING ONE. `isMemLoad || isMemStore` must NOT be a synonym for
// accessesMemory -- if it ever becomes one, every pass spelling the union by
// hand is accidentally correct and the next family added to the table breaks
// them all at once with no test failing. This asserts the gap is real and
// non-empty, and names what is in it.
TEST_CASE("mem class: the rs2-base family is memory that load/store MISS",
          "[mem_class][ir_access]") {
    int inGap = 0;
    for_each_op([&](Op op) {
        if (!accessesMemory(op)) return;
        if (isMemLoad(op) || isMemStore(op)) return;
        INFO("op = " << opToString(op));
        // Anything here reads memory while answering false to both narrow
        // predicates. It must be the rs2-base family; nothing else qualifies.
        CHECK(memBasePos(op) == MemBasePos::Rs2);
        ++inGap;
    });
    INFO("ops that access memory but are neither isMemLoad nor isMemStore: " << inGap);
    CHECK(inGap > 0);
}

// LEA_R computes an address and dereferences nothing. It carries a memory-base
// position and is pure, which is exactly the case `accessesMemory` excludes --
// spelled out because a future edit that drops the purity term would silently
// admit it and hand every memory analysis a non-access to reason about.
TEST_CASE("mem class: LEA_R has a memory base but is not an access",
          "[mem_class][ir_access]") {
    REQUIRE(memBasePos(Op::LEA_R) != MemBasePos::None);
    REQUIRE(InstrAccess::isPure(Op::LEA_R));
    CHECK_FALSE(accessesMemory(Op::LEA_R));
    CHECK_FALSE(isMemLoad(Op::LEA_R));
}

// memIndexReg must answer for every memory family, not just the two narrow ones.
// A foldAddressModes reading `rs2` directly instead of going through this
// reaches the stores and misses every fused load.
TEST_CASE("mem class: index slot follows the base slot for every family",
          "[mem_class][ir_access]") {
    for_each_op([](Op op) {
        INFO("op = " << opToString(op));
        Instruction in{op};
        in.rs1 = physGpr(1); in.rs2 = physGpr(2); in.rs3 = physGpr(3); in.rd = physGpr(4);
        switch (memBasePos(op)) {
            case MemBasePos::Rs1:
                CHECK(memBaseReg(in) == physGpr(1));
                CHECK(memIndexReg(in) == physGpr(2));
                break;
            case MemBasePos::Rd:
                CHECK(memBaseReg(in) == physGpr(4));
                CHECK(memIndexReg(in) == physGpr(2));
                break;
            case MemBasePos::Rs2:
                CHECK(memBaseReg(in) == physGpr(2));
                CHECK(memIndexReg(in) == physGpr(3));
                break;
            case MemBasePos::None:
                CHECK(memBaseReg(in) == NO_REG);
                CHECK(memIndexReg(in) == NO_REG);
                break;
        }
    });
}
