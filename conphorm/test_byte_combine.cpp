// Byte permutation recognition (cfg/transforms/byte_combine.h): gcc's symbolic numbers.
//
// The structural cases pin what each shape becomes after the -O2 pipeline -- a bswap, one
// wide load, one wide store -- and the two refusals that keep it sound: a mask that is not
// whole bytes is not a permutation, and a store run with a read of possibly the same
// memory between its stores is not one chain. The exec case checks every shape against a per-byte
// reference at every opt level, including the refusals.

#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>    // optLevelToConfig

#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pipeline.h>     // runPipeline
#include <transphorm/cfg/transforms/byte_combine.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

namespace {

const char* kShapes = R"(
function swap_reg(u32 v) -> u32 {
    return (v >> 24) | ((v >> 8) & 0xFF00) | ((v << 8) & 0xFF0000) | (v << 24);
}
function load_be(u8* p) -> u32 {
    return (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | u32(p[3]);
}
function load_le(u8* p) -> u32 {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}
function store_le(u8* p, u32 v) -> void {
    p[0] = u8(v); p[1] = u8(v >> 8); p[2] = u8(v >> 16); p[3] = u8(v >> 24);
}
function store_be(u8* p, u32 v) -> void {
    p[0] = u8(v >> 24); p[1] = u8(v >> 16); p[2] = u8(v >> 8); p[3] = u8(v);
}
function half_mask(u32 v) -> u32 {
    return ((v >> 8) & 0xFF0) | (v << 24);
}
function store_read_between(u8* p, u8* q, u32 v) -> u32 {
    p[0] = u8(v); p[1] = u8(v >> 8);
    u32 seen = u32(q[0]);
    p[2] = u8(v >> 16); p[3] = u8(v >> 24);
    return seen;
}
function load_both(u8* p) -> u32 {
    u32 be = (u32(p[0]) << 24) | (u32(p[1]) << 16) | (u32(p[2]) << 8) | u32(p[3]);
    u32 le = u32(p[4]) | (u32(p[5]) << 8) | (u32(p[6]) << 16) | (u32(p[7]) << 24);
    return be - le;
}
function store_both(u8* p, u8* q, u32 v) -> u32 {
    p[0] = u8(v >> 24); p[1] = u8(v >> 16); p[2] = u8(v >> 8); p[3] = u8(v);
    u32 seen = q[0];
    p[4] = u8(v); p[5] = u8(v >> 8); p[6] = u8(v >> 16); p[7] = u8(v >> 24);
    return seen;
}
)";

struct OpCounts {
    int bswaps = 0, dwordLoads = 0, byteLoads = 0, dwordStores = 0, wordStores = 0, byteStores = 0,
        shifts = 0;
};

OpCounts countAfterO2(Runtime& rt, const char* fn) {
    const std::string src = std::string(kShapes) + "function main() -> int { return 0; }\n";
    auto cfg = buildCFGForFunction(rt, src.c_str(), fn);
    REQUIRE(cfg);
    runPipeline(rt.callables, *cfg, optLevelToConfig(OptLevel::O2));
    OpCounts c;
    for (auto& b : cfg->blocks) {
        if (!b || !b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            if (in.op == Op::BSWAP_R) ++c.bswaps;
            if (in.op == Op::MOV_RM && in.operandBytes() == 4) ++c.dwordLoads;
            if (in.op == Op::MOVX_RM && in.operandBytes() == 1) ++c.byteLoads;
            if (in.op == Op::MOV_MR && in.operandBytes() == 4) ++c.dwordStores;
            if (in.op == Op::MOV_MR && in.operandBytes() == 2) ++c.wordStores;
            if (in.op == Op::MOV_MR && in.operandBytes() == 1) ++c.byteStores;
            if (in.op == Op::SHL_RI || in.op == Op::SHR_RI) ++c.shifts;
        }
    }
    return c;
}

} // namespace

TEST_CASE("byte combine: byte permutations become bswap, wide loads and wide stores",
          "[cfg][byte_combine]") {
    if (g_testOptLevel != OptLevel::O2) return;   // one opt level per process
    Runtime rt;
    SECTION("a register's bytes reversed by shifts and masks is a bswap") {
        const OpCounts c = countAfterO2(rt, "swap_reg");
        CHECK(c.bswaps == 1);
        CHECK(c.shifts == 0);
    }
    SECTION("four byte loads assembled big-endian are a dword load and a bswap") {
        const OpCounts c = countAfterO2(rt, "load_be");
        CHECK(c.dwordLoads == 1);
        CHECK(c.bswaps == 1);
        CHECK(c.byteLoads == 0);
    }
    SECTION("four byte loads assembled little-endian are one dword load") {
        const OpCounts c = countAfterO2(rt, "load_le");
        CHECK(c.dwordLoads == 1);
        CHECK(c.bswaps == 0);
        CHECK(c.byteLoads == 0);
    }
    SECTION("a value stored a byte at a time, little-endian, is one dword store") {
        const OpCounts c = countAfterO2(rt, "store_le");
        CHECK(c.dwordStores == 1);
        CHECK(c.byteStores == 0);
        CHECK(c.bswaps == 0);
    }
    SECTION("a value stored a byte at a time, big-endian, is a bswap and one dword store") {
        const OpCounts c = countAfterO2(rt, "store_be");
        CHECK(c.dwordStores == 1);
        CHECK(c.byteStores == 0);
        CHECK(c.bswaps == 1);
    }
    SECTION("a mask that is not whole bytes is not a permutation") {
        CHECK(countAfterO2(rt, "half_mask").bswaps == 0);
    }
    // Through a second pointer that may alias, so StoreToLoad cannot forward the read away
    // first (a read through `p` itself is forwarded and the stores then merge correctly).
    SECTION("a read of possibly-stored bytes between the stores keeps them separate") {
        // The read splits the run: the two bytes before it stay separate, the two after it
        // are their own run and merge into one word store.
        const OpCounts c = countAfterO2(rt, "store_read_between");
        CHECK(c.dwordStores == 0);
        CHECK(c.byteStores == 2);
        CHECK(c.wordStores == 1);
    }
    SECTION("two permutations in one function are both combined") {
        const OpCounts c = countAfterO2(rt, "load_both");
        CHECK(c.bswaps == 1);
        CHECK(c.byteLoads == 0);
        CHECK(c.shifts == 0);
    }
    SECTION("two store runs in one function are both merged") {
        const OpCounts c = countAfterO2(rt, "store_both");
        CHECK(c.dwordStores == 2);
        CHECK(c.byteStores == 0);
        CHECK(c.bswaps == 1);
    }
}

// MemorySSA is most of what these cost, and most functions have no byte to combine.
TEST_CASE("byte combine: a function with nothing to combine builds no MemorySSA", "[cfg][byte_combine]") {
    Runtime rt;
    auto cfg = buildSsaCfg(rt, R"(
        function main() -> int {
            int<8> xs;
            int s = 0;
            for 0..8 : i { xs[i] = int(i) * 3; }
            for 0..8 : i { s += xs[i]; }
            return s;
        }
    )");
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    CHECK(combineBytePermutations(*cfg, am) == 0);
    CHECK(mergeByteStores(*cfg, am) == 0);
    CHECK_FALSE(am.isCached<MemorySSAAnalysis>());
}

TEST_CASE("byte combine Exec: every shape matches a per-byte reference",
          "[cfg][byte_combine][exec]") {
    Runtime rt;
    const std::string src = std::string(kShapes) + R"(
        function ref_swap(u32 v) -> u32 {
            u32 r = u32(0);
            for 0..4 : k { r = (r << 8) | ((v >> (u32(k) * 8)) & 255); }
            return r;
        }
        function main() -> int {
            u8<8> buf;
            u32 x = u32(2463534242);
            for 0..200 : it {
                x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5);
                if (swap_reg(x) != ref_swap(x)) { return 1; }
                store_le(&buf[0], x);
                for 0..4 : k { if (u32(buf[k]) != ((x >> (u32(k) * 8)) & 255)) { return 2; } }
                if (load_le(&buf[0]) != x) { return 3; }
                if (load_be(&buf[0]) != ref_swap(x)) { return 4; }
                store_be(&buf[0], x);
                if (load_le(&buf[0]) != ref_swap(x)) { return 5; }
                if (half_mask(x) != (((x >> 8) & 4080) | (x << 24))) { return 6; }
                if (store_read_between(&buf[0], &buf[1], x) != ((x >> 8) & 255)) { return 7; }
                if (load_le(&buf[0]) != x) { return 8; }
                if (store_both(&buf[0], &buf[1], x) != ((x >> 16) & 255)) { return 9; }
                if (load_be(&buf[0]) != x || load_le(&buf[4]) != x) { return 10; }
                if (load_both(&buf[0]) != 0) { return 11; }
                buf[4] = buf[4] ^ 1;
                if (load_both(&buf[0]) != x - (x ^ 1)) { return 12; }
            }
            return 0;
        }
    )";
    // 0 is correct; otherwise the number of the first shape that disagreed.
    auto result = rt.run(src.c_str(), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}
