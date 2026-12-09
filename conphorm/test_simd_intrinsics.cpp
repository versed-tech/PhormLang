#include <platphorm/runtime_simd.h>

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/simd_scalar_refs.h>
#include <conphorm/tools.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Correctness tests for the runtime_simd.h kernels exposed as Phorm
// intrinsics. Default-on
// (`[simd-intrinsics]` tag -- no leading `.`). Each kernel is exercised
// against a scalar reference implementation across the edge sizes that
// matter for the chunked SIMD loop (n = 0, 1, 15, 16, 17, 31, 32, 33, ...)
// AND a randomized sweep.
// ============================================================================

// Shared edge-size lists for the size-sweep tests. Picked to land on every
// boundary the 16-byte SIMD chunk + scalar tail care about.
constexpr size_t kEdgeSizes[] = {
    0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1023, 1024
};
constexpr size_t kMemmemSizes[] = {
    0, 1, 2, 15, 16, 17, 31, 32, 33, 255, 256, 1024
};

// ============================================================================
// simd_xor_repeating_key
// ============================================================================

TEST_CASE("simd_xor_repeating_key: edge sizes with 4-byte WS-style key",
          "[simd-intrinsics][xor_repeating_key]") {
    std::mt19937 rng(0xCAFEBABEu);
    const uint8_t key[4] = { 0x37, 0xFA, 0x21, 0x3D };

    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> buf_ref(n), buf_simd(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t b = static_cast<uint8_t>(rng() & 0xFF);
            buf_ref[i] = b;
            buf_simd[i] = b;
        }
        scalar_xor_repeating_key(buf_ref.data(), n, key, 4);
        phorm_simd_xor_repeating_key(buf_simd.data(), n, key, 4);
        INFO("n=" << n);
        REQUIRE(buf_ref == buf_simd);
    }
}

TEST_CASE("simd_xor_repeating_key: round-trip (XOR twice == identity)",
          "[simd-intrinsics][xor_repeating_key]") {
    std::mt19937 rng(0xDEADBEEFu);
    const uint8_t key[4] = { 0xAA, 0xBB, 0xCC, 0xDD };
    static constexpr size_t kRoundtripSizes[] = { 16, 100, 1024, 65536 };
    for (size_t n : kRoundtripSizes) {
        std::vector<uint8_t> orig(n);
        for (size_t i = 0; i < n; ++i) orig[i] = static_cast<uint8_t>(rng() & 0xFF);
        std::vector<uint8_t> buf = orig;
        phorm_simd_xor_repeating_key(buf.data(), n, key, 4);
        phorm_simd_xor_repeating_key(buf.data(), n, key, 4);
        INFO("n=" << n);
        REQUIRE(buf == orig);
    }
}

TEST_CASE("simd_xor_repeating_key: key_len 1 / 2 / 3 / 5 / 8 / 16",
          "[simd-intrinsics][xor_repeating_key]") {
    std::mt19937 rng(0x12345678u);
    static constexpr size_t kKeyLens[] = { 1, 2, 3, 5, 8, 16 };
    static constexpr size_t kNsForKey[] = { 0, 1, 15, 16, 17, 100 };
    for (size_t key_len : kKeyLens) {
        std::vector<uint8_t> key(key_len);
        for (auto& k : key) k = static_cast<uint8_t>(rng() & 0xFF);
        for (size_t n : kNsForKey) {
            std::vector<uint8_t> buf_ref(n), buf_simd(n);
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = static_cast<uint8_t>(rng() & 0xFF);
                buf_ref[i] = b;
                buf_simd[i] = b;
            }
            scalar_xor_repeating_key(buf_ref.data(), n, key.data(), key_len);
            phorm_simd_xor_repeating_key(buf_simd.data(), n, key.data(), key_len);
            INFO("key_len=" << key_len << " n=" << n);
            REQUIRE(buf_ref == buf_simd);
        }
    }
}

TEST_CASE("simd_xor_repeating_key: n=0 / key_len=0 must be no-op",
          "[simd-intrinsics][xor_repeating_key]") {
    uint8_t buf[1] = { 0xAB };
    uint8_t key[1] = { 0xCD };
    // n=0
    phorm_simd_xor_repeating_key(buf, 0, key, 1);
    REQUIRE(buf[0] == 0xAB);
    // key_len=0
    phorm_simd_xor_repeating_key(buf, 1, key, 0);
    REQUIRE(buf[0] == 0xAB);
}

// ============================================================================
// simd_memmem
// ============================================================================

TEST_CASE("simd_memmem: HTTP CRLF (the primary use case)",
          "[simd-intrinsics][memmem]") {
    const std::string http =
        "GET / HTTP/1.1\r\nHost: example.com\r\nUser-Agent: test\r\n\r\n";
    const uint8_t crlf[2] = { 0x0D, 0x0A };
    const uint8_t* src = reinterpret_cast<const uint8_t*>(http.data());
    size_t n = http.size();
    size_t at = phorm_simd_memmem(src, n, crlf, 2);
    REQUIRE(at == 14);   // after "GET / HTTP/1.1"

    // After the first CRLF, scan again — next CRLF terminates "Host: example.com" (17 chars).
    size_t at2 = phorm_simd_memmem(src + at + 2, n - at - 2, crlf, 2);
    REQUIRE(at2 == 17);
}

TEST_CASE("simd_memmem: edge sizes against scalar reference",
          "[simd-intrinsics][memmem]") {
    std::mt19937 rng(0xABCD1234u);
    const uint8_t needles[][4] = {
        { 0x0D, 0x0A, 0, 0 },         // CRLF
        { 0x0D, 0x0A, 0x0D, 0x0A },   // CRLF CRLF
        { '"', 0, 0, 0 },             // single byte
        { '\\', '"', 0, 0 },          // 2 bytes (JSON escaped quote)
    };
    const size_t mlens[] = { 2, 4, 1, 2 };

    for (size_t ni = 0; ni < 4; ++ni) {
        size_t m = mlens[ni];
        for (size_t n : kMemmemSizes) {
            // Random src buffer with sparse needle hits.
            std::vector<uint8_t> src(n);
            for (auto& b : src) b = static_cast<uint8_t>((rng() & 0x7F) | 0x20);
            // Maybe plant the needle at a random position.
            if (n >= m && (rng() & 1)) {
                size_t pos = rng() % (n - m + 1);
                std::memcpy(src.data() + pos, needles[ni], m);
            }
            size_t simd_at = phorm_simd_memmem(src.data(), n, needles[ni], m);
            size_t scal_at = scalar_memmem(src.data(), n, needles[ni], m);
            INFO("ni=" << ni << " m=" << m << " n=" << n);
            REQUIRE(simd_at == scal_at);
        }
    }
}

TEST_CASE("simd_memmem: needle at every position 0..N-m",
          "[simd-intrinsics][memmem]") {
    // For each possible position, plant a 2-byte needle ("\r\n") in an
    // otherwise-non-matching buffer ; verify the scan finds exactly that
    // position. Exercises the 16-byte chunk + tail boundary.
    static constexpr size_t kPlantedNeedleSizes[] = { 2, 16, 17, 32, 33, 64 };
    const uint8_t needle[2] = { 0x0D, 0x0A };
    for (size_t n : kPlantedNeedleSizes) {
        for (size_t pos = 0; pos + 2 <= n; ++pos) {
            std::vector<uint8_t> src(n, 'X');   // No \r or \n
            src[pos] = 0x0D;
            src[pos + 1] = 0x0A;
            size_t at = phorm_simd_memmem(src.data(), n, needle, 2);
            INFO("n=" << n << " pos=" << pos << " got=" << at);
            REQUIRE(at == pos);
        }
    }
}

TEST_CASE("simd_memmem: not-found returns n",
          "[simd-intrinsics][memmem]") {
    static constexpr size_t kNotFoundSizes[] = { 0, 1, 2, 15, 16, 17, 100, 1024 };
    const uint8_t needle[2] = { 0x0D, 0x0A };
    for (size_t n : kNotFoundSizes) {
        std::vector<uint8_t> src(n, 'Z');   // No CRLF anywhere
        size_t at = phorm_simd_memmem(src.data(), n, needle, 2);
        INFO("n=" << n);
        REQUIRE(at == n);
    }
}

TEST_CASE("simd_memmem: needle longer than src returns n",
          "[simd-intrinsics][memmem]") {
    const uint8_t needle[10] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    uint8_t src[5] = { 1, 2, 3, 4, 5 };
    REQUIRE(phorm_simd_memmem(src, 5, needle, 10) == 5);
}

TEST_CASE("simd_memmem: m=0 returns 0",
          "[simd-intrinsics][memmem]") {
    uint8_t src[5] = { 1, 2, 3, 4, 5 };
    uint8_t needle[1] = { 0 };
    REQUIRE(phorm_simd_memmem(src, 5, needle, 0) == 0);
}

TEST_CASE("simd_memmem: false-prefix-match correctly skipped",
          "[simd-intrinsics][memmem]") {
    // First byte of needle matches early but rest doesn't — scan must
    // continue past those false starts.
    const std::string s = "abcabcabd abcabcabe";   // needle "abcabcabe" matches at end
    const std::string needle = "abcabcabe";
    size_t at = phorm_simd_memmem(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(),
        reinterpret_cast<const uint8_t*>(needle.data()), needle.size());
    REQUIRE(at == 10);   // length-of "abcabcabd " == 10
}

// ============================================================================
// simd_classify + simd_classify_until
// ============================================================================

// A small set of (lo, hi) table designs for sweep tests -- covers different
// rectangle shapes a real consumer might pick. Design A, JSON structurals +
// whitespace + quote (used in the smoke test), is kJsonLo / kJsonHi.

// Design B : digit only -- bit 0 set iff '0'..'9'. Simplest cross-product.
constexpr uint8_t kDigitHi[16] = {
    0, 0, 0, 0x01,  // hi=3
    0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0
};
constexpr uint8_t kDigitLo[16] = {
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0, 0, 0, 0, 0, 0
};

TEST_CASE("simd_classify: matches scalar reference on edge sizes",
          "[simd-intrinsics][classify]") {
    std::mt19937 rng(0xFADEBABEu);
    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> src(n);
        for (auto& b : src) b = static_cast<uint8_t>(rng() & 0xFF);

        // Run against JSON tables.
        std::vector<uint8_t> ref(n), simd(n);
        scalar_classify(src.data(), n, ref.data(), kJsonLo, kJsonHi);
        phorm_simd_classify(src.data(), n, simd.data(), kJsonLo, kJsonHi);
        INFO("n=" << n << " (JSON tables)");
        REQUIRE(ref == simd);

        // And against digit tables.
        scalar_classify(src.data(), n, ref.data(), kDigitLo, kDigitHi);
        phorm_simd_classify(src.data(), n, simd.data(), kDigitLo, kDigitHi);
        INFO("n=" << n << " (digit tables)");
        REQUIRE(ref == simd);
    }
}

TEST_CASE("simd_classify: every byte 0..255 classifies identically scalar vs SIMD",
          "[simd-intrinsics][classify]") {
    // 256-byte buffer containing every possible input byte exactly once.
    uint8_t src[256];
    for (int b = 0; b < 256; ++b) src[b] = static_cast<uint8_t>(b);
    uint8_t ref[256], simd[256];
    scalar_classify(src, 256, ref, kJsonLo, kJsonHi);
    phorm_simd_classify(src, 256, simd, kJsonLo, kJsonHi);
    for (int b = 0; b < 256; ++b) {
        INFO("byte=" << b);
        REQUIRE(ref[b] == simd[b]);
    }
}

TEST_CASE("simd_classify_until: edge sizes with stop_mask",
          "[simd-intrinsics][classify_until]") {
    std::mt19937 rng(0x1234FACEu);
    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> src(n);
        for (auto& b : src) b = static_cast<uint8_t>(rng() & 0xFF);
        for (uint8_t stop : { uint8_t(0x01), uint8_t(0x08), uint8_t(0x0E), uint8_t(0xFF) }) {
            size_t ref = scalar_classify_until(src.data(), n, kJsonLo, kJsonHi, stop);
            size_t got = phorm_simd_classify_until(src.data(), n, kJsonLo, kJsonHi, stop);
            INFO("n=" << n << " stop=0x" << std::hex << int(stop));
            REQUIRE(ref == got);
        }
    }
}

TEST_CASE("simd_classify_until: stop byte at every position 0..N-1",
          "[simd-intrinsics][classify_until]") {
    // Stop on bit 3 (structural). Plant a structural byte at position k
    // in an otherwise-non-stopping buffer ; verify the scan returns k.
    for (size_t n : { size_t(1), size_t(16), size_t(17), size_t(32), size_t(33), size_t(64) }) {
        for (size_t k = 0; k < n; ++k) {
            std::vector<uint8_t> src(n, 'a');   // 'a' classifies to 0 in our table
            src[k] = ',';                       // structural — sets bit 3
            size_t got = phorm_simd_classify_until(src.data(), n,
                                                    kJsonLo, kJsonHi, 0x08);
            INFO("n=" << n << " k=" << k);
            REQUIRE(got == k);
        }
    }
}

TEST_CASE("simd_classify_until: no match returns n",
          "[simd-intrinsics][classify_until]") {
    static constexpr size_t kSizes[] = { 0, 1, 15, 16, 17, 100, 1024 };
    for (size_t n : kSizes) {
        // All 'a' bytes — classify to 0 in our JSON table, no bit set.
        std::vector<uint8_t> src(n, 'a');
        size_t got = phorm_simd_classify_until(src.data(), n,
                                                kJsonLo, kJsonHi, 0xFF);
        INFO("n=" << n);
        REQUIRE(got == n);
    }
}

// ============================================================================
// REGRESSION : 5+ arg intrinsic dispatch in INTERPRETER mode
// ============================================================================
//
// simd_classify and simd_classify_until take 5 args, which is one more than
// Win64 has parameter registers (RCX/RDX/R8/R9). The 5th arg overflows to
// [rsp+SHADOW_SPACE_SIZE]. The interp's intrinsic handler must read the
// overflow arg from the stack, NOT from `ctx.cpu.gpr[callArgs[4]]` -- see
// Interpreter::callArg in interpreter_intrinsics.cpp.
//
// These tests run the call through Phorm-side dispatch (via rt.run
// -> interp `handle_call` -> INTRINSIC handler) -- the direct-C tests
// above don't exercise that path. Lock the contract in BOTH dispatch paths.

// The opening of a main holding zeroed 16-entry `lo` and `hi` classifier tables.
static constexpr const char* kZeroedClassTablesMain = R"(
function main() -> int {
    u8<16> lo;
    u8<16> hi;
    for 0..16 : i { lo[i] = u8(0); hi[i] = u8(0); })";

// Runs kZeroedClassTablesMain followed by `rest`; it must return `expected`.
static void requireClassTablesMainReturns(const char* rest, int64_t expected) {
    const std::string src = std::string(kZeroedClassTablesMain) + rest;
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == expected);
}

TEST_CASE("simd_classify_until: 5-arg interp dispatch (regression)",
          "[simd-intrinsics][classify_until][interp-dispatch]") {
    requireClassTablesMainReturns(R"(
    // Mark '"' (0x22, lo=2 hi=2) via shared bit 0.
    lo[2] = u8(1); hi[2] = u8(1);
    char* input = "hi\"there";
    // Find first byte whose class has bit 0 set ; expect position 2.
    size_t pos = simd_classify_until(u8*(input), 8, begin(lo), begin(hi), u8(1));
    return int(pos);
}
)", 2);
}

TEST_CASE("simd_classify: 5-arg interp dispatch (regression)",
          "[simd-intrinsics][classify][interp-dispatch]") {
    requireClassTablesMainReturns(R"(
    // '[' = 0x5B (lo=B hi=5) → bit 2 ; ']' = 0x5D (lo=D hi=5) → bit 3.
    lo[0xB] = u8(0x04); hi[5] = hi[5] | u8(0x04);
    lo[0xD] = u8(0x08); hi[5] = hi[5] | u8(0x08);
    u8<8> classes;
    simd_classify(u8*("[]"), 2, begin(classes), begin(lo), begin(hi));
    // Pack the two class bytes into one int : class[0] in low byte,
    // class[1] in next byte. Expect (8 << 8) | 4 = 2052.
    return int(classes[0]) | (int(classes[1]) << 8);
}
)", 2052);
}

// ============================================================================
// simd_bsf : IRGen inlining to TZCNT_RR (matches phorm_simd_bsf semantics)
// ============================================================================
//
// IRGen rewrites `simd_bsf(w)` calls into a single TZCNT_RR IR op (see
// transphorm/irgen_exprs.cpp's genIntrinsic). The JIT path lowers it to
// `F3 REX.W 0F BC ModR/M(rd, rs1)` (~1 cycle). The interp path implements
// TZCNT_RR by delegating to phorm_simd_bsf, the same C kernel the
// CALL form invokes. Both paths must produce results identical
// to direct phorm_simd_bsf calls — including the BMI1-defined
// `rs1 == 0 ⇒ rd == 64` contract that BSF (undefined on 0) does NOT
// have. Lock both contracts via Phorm-side dispatch through rt.run
// (which exercises whichever path g_testOptLevel selects).
//
// Why this matters : as a function CALL simd_bsf costs ~2.18 ns of
// dispatch overhead. The inlining cuts that to ~1 cycle, which
// is the whole reason the simdjson stage-1 bitmap-walk path becomes
// faster than the per-byte walk. A future refactor that breaks the
// inlining or the interp parity would silently regress that perf without
// these tests firing.

TEST_CASE("simd_bsf: inlines to TZCNT_RR with phorm_simd_bsf semantics",
          "[simd-intrinsics][bsf][interp-dispatch]") {
    Runtime rt;
    auto result = rt.run(R"(
function bsf(u64 w) -> int { return simd_bsf(w); }
function main() -> int {
    if (bsf(u64(1)) != 0)                       { return 1; }
    if (bsf(u64(2)) != 1)                       { return 2; }
    if (bsf(u64(8)) != 3)                       { return 3; }
    if (bsf(u64(0xAAAAAAAAAAAAAAAA)) != 1)      { return 4; }
    if (bsf(u64(0x8000000000000000)) != 63)     { return 5; }
    // BMI1-defined contract : tzcnt(0) == operand width (64).
    if (bsf(u64(0)) != 64)                      { return 6; }
    // Single-bit at every position.
    for 0..64 : i {
        u64 w = u64(1) << u64(i);
        if (bsf(w) != int(i))                   { return 100 + int(i); }
    }
    return 0;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// ============================================================================
// simd_parse_int_dec
// ============================================================================

TEST_CASE("simd_parse_int_dec: known small cases",
          "[simd-intrinsics][parse_int]") {
    int64_t v = 0;
    struct C { const char* s; size_t n; size_t expect_consumed; int64_t expect_val; };
    static const C cases[] = {
        { "0",            1,  1, 0 },
        { "5",            1,  1, 5 },
        { "12345",        5,  5, 12345 },
        { "12345abc",     8,  5, 12345 },
        { "no-digits",    9,  0, 0 },
        { "",             0,  0, 0 },
        { "9876543210",   10, 10, 9876543210LL },
        { "999999999999", 12, 12, 999999999999LL },
        // 19 digits = max for i64 (9223372036854775807).
        { "9223372036854775807", 19, 19, 9223372036854775807LL },
    };
    for (const auto& c : cases) {
        v = -1;
        size_t got = phorm_simd_parse_int_dec(
            reinterpret_cast<const uint8_t*>(c.s), c.n, &v);
        INFO("input=\"" << c.s << "\" n=" << c.n);
        REQUIRE(got == c.expect_consumed);
        if (c.expect_consumed > 0) REQUIRE(v == c.expect_val);
    }
}

TEST_CASE("simd_parse_int_dec: overflow saturates to INT64_MAX",
          "[simd-intrinsics][parse_int]") {
    int64_t v = 0;
    // Way too large — 25 nines.
    const char* s = "9999999999999999999999999";
    size_t got = phorm_simd_parse_int_dec(
        reinterpret_cast<const uint8_t*>(s), 25, &v);
    REQUIRE(v == INT64_MAX);
    // Returns the prefix that fit (the digit-run is 25 ; consumed reports
    // the bytes the accumulator processed before saturating).
    REQUIRE(got > 0);
    REQUIRE(got <= 25);
}

TEST_CASE("simd_parse_int_dec: long digit runs (SIMD-path)",
          "[simd-intrinsics][parse_int]") {
    // 20-byte buffer of digits then non-digit — exercises the SIMD chunk.
    char buf[32];
    std::memset(buf, 0, sizeof(buf));
    for (int i = 0; i < 20; ++i) buf[i] = static_cast<char>('0' + (i % 10));
    buf[20] = 'X';
    int64_t v = 0;
    size_t got = phorm_simd_parse_int_dec(
        reinterpret_cast<const uint8_t*>(buf), 32, &v);
    // 20 leading digits ; value overflows but consumed should be ≤ 20.
    REQUIRE(got > 0);
    REQUIRE(got <= 20);
}

// ============================================================================
// simd_caseinsensitive_eq
// ============================================================================

TEST_CASE("simd_caseinsensitive_eq: HTTP header cases",
          "[simd-intrinsics][cieq]") {
    auto cmp = [](const char* a, const char* b, size_t n) {
        return phorm_simd_caseinsensitive_eq(
            reinterpret_cast<const uint8_t*>(a),
            reinterpret_cast<const uint8_t*>(b), n);
    };
    REQUIRE(cmp("Content-Length", "content-length", 14));
    REQUIRE(cmp("Content-Length", "CONTENT-LENGTH", 14));
    REQUIRE(cmp("Content-Length", "Content-Length", 14));
    REQUIRE(cmp("Host", "host", 4));
    REQUIRE(cmp("User-Agent", "USER-AGENT", 10));
    REQUIRE(!cmp("Content-Length", "Content-Type",  12));
    REQUIRE(!cmp("Host",           "Hist",          4));
    REQUIRE(!cmp("abc",            "abd",           3));
}

TEST_CASE("simd_caseinsensitive_eq: non-letter bytes don't fold",
          "[simd-intrinsics][cieq]") {
    auto cmp = [](const char* a, const char* b, size_t n) {
        return phorm_simd_caseinsensitive_eq(
            reinterpret_cast<const uint8_t*>(a),
            reinterpret_cast<const uint8_t*>(b), n);
    };
    // '@' xor 0x20 = '`' but neither is a letter ; must not match.
    REQUIRE(!cmp("@@@",   "```", 3));
    REQUIRE(!cmp("[",     "{",   1));   // 0x5B xor 0x20 = 0x7B
    // Digits, spaces, punctuation compare verbatim.
    REQUIRE(cmp("Bearer abc123", "bearer abc123", 13));
    REQUIRE(!cmp("Bearer abc123", "Bearer abc124", 13));
}

TEST_CASE("simd_caseinsensitive_eq: edge sizes",
          "[simd-intrinsics][cieq]") {
    std::mt19937 rng(0x55556666u);
    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> a(n), b(n);
        for (size_t i = 0; i < n; ++i) {
            // Random printable byte ; randomly upper/lowercase the same
            // letter on each side.
            unsigned char c = static_cast<unsigned char>((rng() & 0x5Fu) | 0x20u);
            a[i] = c;
            b[i] = (c >= 'a' && c <= 'z' && (rng() & 1))
                ? static_cast<unsigned char>(c - 0x20)
                : c;
        }
        INFO("n=" << n << " (equal mod-case)");
        REQUIRE(phorm_simd_caseinsensitive_eq(a.data(), b.data(), n));
    }
}

TEST_CASE("simd_caseinsensitive_eq: single-byte mismatch at every position",
          "[simd-intrinsics][cieq]") {
    static constexpr size_t kPlantSizes[] = { 1, 15, 16, 17, 32, 33, 64 };
    for (size_t n : kPlantSizes) {
        for (size_t k = 0; k < n; ++k) {
            std::vector<uint8_t> a(n, 'A'), b(n, 'a');
            b[k] = 'b';   // mismatch at position k after fold
            INFO("n=" << n << " k=" << k);
            REQUIRE(!phorm_simd_caseinsensitive_eq(a.data(), b.data(), n));
        }
    }
}

// ============================================================================
// simd_validate_utf8
// ============================================================================

namespace {
inline bool utf8_ok(const char* s) {
    return phorm_simd_validate_utf8(
        reinterpret_cast<const uint8_t*>(s), std::strlen(s));
}
inline bool utf8_ok(const uint8_t* s, size_t n) {
    return phorm_simd_validate_utf8(s, n);
}
} // namespace

TEST_CASE("simd_validate_utf8: ASCII inputs (fast-path)",
          "[simd-intrinsics][utf8]") {
    REQUIRE(utf8_ok(""));
    REQUIRE(utf8_ok("hello"));
    REQUIRE(utf8_ok("A long ASCII string with punctuation, digits 123, etc!"));
    // 17 bytes — crosses the 16-byte SIMD chunk boundary.
    REQUIRE(utf8_ok("12345678901234567"));
    // 1 KB of ASCII.
    std::vector<uint8_t> big(1024, 'X');
    REQUIRE(utf8_ok(big.data(), big.size()));
}

TEST_CASE("simd_validate_utf8: valid multibyte sequences",
          "[simd-intrinsics][utf8]") {
    // 2-byte : ñ = C3 B1, é = C3 A9.
    REQUIRE(utf8_ok("\xC3\xB1"));
    REQUIRE(utf8_ok("hello\xC3\xA9world"));
    // 3-byte : Δ = CE 94, € = E2 82 AC.
    REQUIRE(utf8_ok("\xCE\x94"));
    REQUIRE(utf8_ok("price: \xE2\x82\xAC 9.99"));
    // 4-byte : 🐈 = F0 9F 90 88.
    REQUIRE(utf8_ok("cat \xF0\x9F\x90\x88 emoji"));
    // Mixed multibyte at chunk boundary.
    REQUIRE(utf8_ok("123456789012345\xE2\x82\xACtail"));
}

TEST_CASE("simd_validate_utf8: invalid sequences must reject",
          "[simd-intrinsics][utf8]") {
    // Lone continuation byte.
    const uint8_t lone[] = { 0x80 };
    REQUIRE(!utf8_ok(lone, 1));

    // Truncated multibyte (2-byte lead with no continuation).
    const uint8_t trunc2[] = { 'a', 0xC3 };
    REQUIRE(!utf8_ok(trunc2, 2));

    // Overlong : 2-byte encoding of NUL (0xC0 0x80) — disallowed.
    const uint8_t overlong[] = { 0xC0, 0x80 };
    REQUIRE(!utf8_ok(overlong, 2));

    // Overlong : 3-byte encoding of '/' (0xE0 0x80 0xAF) — disallowed.
    const uint8_t overlong3[] = { 0xE0, 0x80, 0xAF };
    REQUIRE(!utf8_ok(overlong3, 3));

    // Surrogate codepoint U+D800 encoded as 3 bytes (0xED 0xA0 0x80).
    const uint8_t surrogate[] = { 0xED, 0xA0, 0x80 };
    REQUIRE(!utf8_ok(surrogate, 3));

    // F5..FF lead bytes are invalid (UTF-8 max valid lead is F4).
    const uint8_t f5lead[] = { 0xF5, 0x80, 0x80, 0x80 };
    REQUIRE(!utf8_ok(f5lead, 4));

    // Invalid byte in the middle of an otherwise-valid ASCII run.
    const uint8_t mid_invalid[] = {
        'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p',
        0x80, 'q', 'r'
    };
    REQUIRE(!utf8_ok(mid_invalid, sizeof(mid_invalid)));
}

TEST_CASE("simd_validate_utf8: multibyte spanning chunk boundary",
          "[simd-intrinsics][utf8]") {
    // 15 ASCII bytes + a 4-byte sequence that starts at byte 15 (so the
    // lead is in the first chunk and continuations span into the second).
    // The ASCII-fast-path can't be taken because byte 15 has high bit set.
    const uint8_t buf[] = {
        'A','A','A','A','A','A','A','A','A','A','A','A','A','A','A',
        0xF0, 0x9F, 0x90, 0x88,   // 🐈 — 4 bytes spanning into next chunk
        'Z'
    };
    REQUIRE(utf8_ok(buf, sizeof(buf)));
}

TEST_CASE("simd_validate_utf8: truncated multibyte at end rejected",
          "[simd-intrinsics][utf8]") {
    // Multibyte lead followed by EOF — must reject (state != 0 at end).
    const uint8_t buf[] = { 'a', 'b', 'c', 0xE2, 0x82 };   // 2/3 of €
    REQUIRE(!utf8_ok(buf, sizeof(buf)));
}

TEST_CASE("simd_validate_utf8_chunk: ASCII chunks preserve accept state",
          "[simd-intrinsics][utf8]") {
    const char* s = "hello world ascii content";
    uint32_t st = 0;
    st = phorm_simd_validate_utf8_chunk(st,
        reinterpret_cast<const uint8_t*>(s), std::strlen(s));
    REQUIRE(st == 0);
}

TEST_CASE("simd_validate_utf8_chunk: multibyte straddles chunk boundary",
          "[simd-intrinsics][utf8]") {
    // € = E2 82 AC, split it across two feed calls.
    const uint8_t chunk1[] = { 'a', 0xE2 };
    const uint8_t chunk2[] = { 0x82, 0xAC, 'b' };
    uint32_t st = 0;
    st = phorm_simd_validate_utf8_chunk(st, chunk1, sizeof(chunk1));
    REQUIRE(st != 0);   // mid-multibyte after the lead byte
    REQUIRE(st != 12);  // and not rejected
    st = phorm_simd_validate_utf8_chunk(st, chunk2, sizeof(chunk2));
    REQUIRE(st == 0);   // completed at 'b' — back to accept
}

TEST_CASE("simd_validate_utf8_chunk: invalid byte → sticky 12",
          "[simd-intrinsics][utf8]") {
    const uint8_t bad[] = { 'a', 0x80, 'b' };   // lone continuation
    uint32_t st = 0;
    st = phorm_simd_validate_utf8_chunk(st, bad, sizeof(bad));
    REQUIRE(st == 12);
    // Subsequent good input must stay rejected (sticky).
    const uint8_t good[] = { 'h', 'i' };
    st = phorm_simd_validate_utf8_chunk(st, good, sizeof(good));
    REQUIRE(st == 12);
}

TEST_CASE("simd_validate_utf8_chunk: truncated multibyte → state != 0 at end",
          "[simd-intrinsics][utf8]") {
    // Caller must check state == 0 after the final chunk ; truncated
    // multibyte at message-end leaves state in a non-accept (and non-
    // reject) state.
    const uint8_t buf[] = { 'a', 0xE2, 0x82 };
    uint32_t st = phorm_simd_validate_utf8_chunk(0, buf, sizeof(buf));
    REQUIRE(st != 0);
    REQUIRE(st != 12);
}

// ============================================================================
// simd_base64_encode / simd_base64_decode
// ============================================================================

namespace {

std::string b64_enc(const std::string& s) {
    std::string out;
    out.resize(((s.size() + 2) / 3) * 4);
    size_t n = phorm_simd_base64_encode(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(),
        reinterpret_cast<uint8_t*>(out.data()));
    out.resize(n);
    return out;
}

bool b64_dec(const std::string& s, std::string& out) {
    out.resize((s.size() / 4) * 3);
    size_t actual = 0;
    bool ok = phorm_simd_base64_decode(
        reinterpret_cast<const uint8_t*>(s.data()), s.size(),
        reinterpret_cast<uint8_t*>(out.data()), &actual);
    out.resize(ok ? actual : 0);
    return ok;
}

} // namespace

TEST_CASE("simd_base64_encode: RFC 4648 §10 test vectors",
          "[simd-intrinsics][base64]") {
    // Canonical RFC test vectors.
    REQUIRE(b64_enc("")       == "");
    REQUIRE(b64_enc("f")      == "Zg==");
    REQUIRE(b64_enc("fo")     == "Zm8=");
    REQUIRE(b64_enc("foo")    == "Zm9v");
    REQUIRE(b64_enc("foob")   == "Zm9vYg==");
    REQUIRE(b64_enc("fooba")  == "Zm9vYmE=");
    REQUIRE(b64_enc("foobar") == "Zm9vYmFy");
}

TEST_CASE("simd_base64_decode: RFC 4648 §10 test vectors",
          "[simd-intrinsics][base64]") {
    std::string out;
    REQUIRE(b64_dec("",          out)); REQUIRE(out == "");
    REQUIRE(b64_dec("Zg==",      out)); REQUIRE(out == "f");
    REQUIRE(b64_dec("Zm8=",      out)); REQUIRE(out == "fo");
    REQUIRE(b64_dec("Zm9v",      out)); REQUIRE(out == "foo");
    REQUIRE(b64_dec("Zm9vYg==",  out)); REQUIRE(out == "foob");
    REQUIRE(b64_dec("Zm9vYmE=",  out)); REQUIRE(out == "fooba");
    REQUIRE(b64_dec("Zm9vYmFy",  out)); REQUIRE(out == "foobar");
}

TEST_CASE("simd_base64: round-trip arbitrary byte payloads",
          "[simd-intrinsics][base64]") {
    std::mt19937 rng(0xB6B6B6B6u);
    static constexpr size_t kSizes[] = { 0, 1, 2, 3, 4, 5, 16, 17, 31, 32, 33, 100, 1024 };
    for (size_t n : kSizes) {
        std::string in(n, '\0');
        for (auto& c : in) c = static_cast<char>(rng() & 0xFF);
        std::string enc = b64_enc(in);
        std::string dec;
        REQUIRE(b64_dec(enc, dec));
        INFO("n=" << n);
        REQUIRE(dec == in);
    }
}

TEST_CASE("simd_base64_decode: invalid inputs rejected",
          "[simd-intrinsics][base64]") {
    std::string out;
    // Wrong length (not multiple of 4).
    REQUIRE(!b64_dec("Zg",     out));
    REQUIRE(!b64_dec("Zm8",    out));
    // Invalid character.
    REQUIRE(!b64_dec("Z@==",   out));
    REQUIRE(!b64_dec("AAAA AAAA", out));   // space is not a valid base64 char
    // Misplaced '=' (in first 2 chars of last group).
    REQUIRE(!b64_dec("====",   out));
    REQUIRE(!b64_dec("A===",   out));
    // 3 '=' in last group.
    REQUIRE(!b64_dec("AB==Z===", out));
}

TEST_CASE("simd_base64_decode: the SSSE3 chunk accepts exactly the alphabet",
          "[simd-intrinsics][base64]") {
    // 24 chars: the first 16 go through one SIMD chunk, the rest scalar.
    const std::string base = "QUJDREVGR0hJSktMTU5PUA==";
    const std::string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t pos = 0; pos < 16; ++pos) {
        for (int b = 0; b < 256; ++b) {
            std::string s = base;
            s[pos] = static_cast<char>(b);
            const bool valid = alphabet.find(static_cast<char>(b)) != std::string::npos;
            INFO("pos=" << pos << " byte=" << b);
            REQUIRE(b64_dec(s, out) == valid);
        }
    }
}

// ============================================================================
// simd_count_byte
// ============================================================================

TEST_CASE("simd_count_byte: matches scalar count across edge sizes",
          "[simd-intrinsics][count_byte]") {
    std::mt19937 rng(0xABCDEF01u);
    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> buf(n);
        for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFF);
        for (uint8_t target : { uint8_t('\n'), uint8_t(','), uint8_t(0xFF), uint8_t(0) }) {
            size_t scal = 0;
            for (auto b : buf) if (b == target) ++scal;
            size_t simd = phorm_simd_count_byte(buf.data(), n, target);
            INFO("n=" << n << " target=0x" << std::hex << int(target));
            REQUIRE(scal == simd);
        }
    }
}

TEST_CASE("simd_count_byte: dense / sparse / empty",
          "[simd-intrinsics][count_byte]") {
    // All target.
    std::vector<uint8_t> dense(1000, 'X');
    REQUIRE(phorm_simd_count_byte(dense.data(), dense.size(), 'X') == 1000);
    // None target.
    std::vector<uint8_t> none(1000, 'Y');
    REQUIRE(phorm_simd_count_byte(none.data(), none.size(), 'X') == 0);
    // Empty.
    uint8_t dummy = 0;
    REQUIRE(phorm_simd_count_byte(&dummy, 0, 'X') == 0);
}

// ============================================================================
// simd_compress_bitmap
// ============================================================================

TEST_CASE("simd_compress_bitmap: matches scalar bitmap across edge sizes",
          "[simd-intrinsics][compress_bitmap]") {
    std::mt19937 rng(0x12121212u);
    for (size_t n : kEdgeSizes) {
        std::vector<uint8_t> cls(n);
        for (auto& b : cls) b = static_cast<uint8_t>(rng() & 0xFF);
        for (uint8_t mask : { uint8_t(0x01), uint8_t(0x08), uint8_t(0x0F), uint8_t(0xFF) }) {
            size_t words = (n + 63) / 64;
            std::vector<uint64_t> simd(words, 0), scal(words, 0);
            phorm_simd_compress_bitmap(cls.data(), n, mask, simd.data());
            // Scalar reference.
            for (size_t i = 0; i < n; ++i) {
                if (cls[i] & mask) scal[i >> 6] |= uint64_t(1) << (i & 63);
            }
            INFO("n=" << n << " mask=0x" << std::hex << int(mask));
            REQUIRE(simd == scal);
        }
    }
}

TEST_CASE("memchr / simd_memchr: basic", "[simd-intrinsics][memchr]") {
    const uint8_t s[] = { 'a', 'b', 'c', 'd', 'X', 'e', 'f' };
    REQUIRE(phorm_memchr(s, 7, 'X') == 4);
    REQUIRE(phorm_memchr(s, 4, 'X') == 4);   // not found in first 4
    REQUIRE(phorm_memchr(s, 0, 'X') == 0);   // empty
    REQUIRE(phorm_memchr(s, 7, 'Z') == 7);   // not found
}

TEST_CASE("simd_compress_bitmap: bit at every position 0..N-1",
          "[simd-intrinsics][compress_bitmap]") {
    static constexpr size_t kPlantSizes[] = { 1, 15, 16, 17, 63, 64, 65, 127, 128, 129 };
    for (size_t n : kPlantSizes) {
        for (size_t k = 0; k < n; ++k) {
            std::vector<uint8_t> cls(n, 0);
            cls[k] = 0x01;
            size_t words = (n + 63) / 64;
            std::vector<uint64_t> bm(words, 0);
            phorm_simd_compress_bitmap(cls.data(), n, 0x01, bm.data());
            // Exactly the bit at position k should be set.
            INFO("n=" << n << " k=" << k);
            REQUIRE(bm[k >> 6] == (uint64_t(1) << (k & 63)));
            for (size_t w = 0; w < words; ++w) {
                if (w != (k >> 6)) REQUIRE(bm[w] == 0);
            }
        }
    }
}

TEST_CASE("simd_base64_encode: WebSocket Sec-WebSocket-Accept shape",
          "[simd-intrinsics][base64]") {
    // SHA-1 output is 20 bytes ; base64(20 bytes) is 28 chars.
    // (Real Sec-WebSocket-Accept is SHA-1 of key + magic, then base64 ;
    // we just test the encoder on a 20-byte payload here.)
    uint8_t sha1[20];
    for (int i = 0; i < 20; ++i) sha1[i] = static_cast<uint8_t>(i * 13 + 7);
    std::string in(reinterpret_cast<char*>(sha1), 20);
    std::string enc = b64_enc(in);
    REQUIRE(enc.size() == 28);
    REQUIRE(enc.back() == '=');   // 20-byte input always ends with one '='

    std::string dec;
    REQUIRE(b64_dec(enc, dec));
    REQUIRE(dec == in);
}
