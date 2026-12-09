#include <transphorm/lexer_simd.h>

#include <conphorm/catch.hpp>

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Correctness tests for transphorm/lexer_simd.h. Runs by default (no leading
// `.` in tags). Each scan_X helper is checked against its scalar reference for
// every byte 0..255 in the leading position and across a sweep of input
// lengths 0..40 with mixed in/out-of-class bytes. Edge tests pin down the
// exact 16-byte chunk-boundary behavior.
// ============================================================================

namespace {

using lexsimd::scalar::is_ident_continue;
using lexsimd::scalar::is_digit;
using lexsimd::scalar::is_hex_digit;
using lexsimd::scalar::is_alnum;
using lexsimd::scalar::is_ws_not_nl;
using lexsimd::scalar::is_string_break;

// Reference scan_X: byte-loop using the scalar predicate.
template <typename Pred>
size_t ref_scan_while(const char* p, size_t n, Pred pred) {
    size_t i = 0;
    while (i < n && pred(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

template <typename Pred>
size_t ref_scan_until(const char* p, size_t n, Pred pred) {
    size_t i = 0;
    while (i < n && !pred(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

struct WsRef {
    size_t bytes;
    size_t newlines;
    size_t lastNl;
};
WsRef ref_scan_ws_with_nl_info(const char* p, size_t n) {
    WsRef r{ 0, 0, SIZE_MAX };
    while (r.bytes < n) {
        char c = p[r.bytes];
        if (c == ' ' || c == '\t' || c == '\r') { ++r.bytes; }
        else if (c == '\n') { r.newlines++; r.lastNl = r.bytes; ++r.bytes; }
        else break;
    }
    return r;
}

// Pick a random in-class byte for the given pred. `rng` deterministic.
char rand_in_class(std::mt19937_64& rng, bool (*pred)(unsigned char)) {
    while (true) {
        unsigned char c = static_cast<unsigned char>(rng() & 0xFF);
        if (c == 0) continue;
        if (pred(c)) return static_cast<char>(c);
    }
}

// Pick a random out-of-class byte (non-null) for the given pred.
char rand_out_of_class(std::mt19937_64& rng, bool (*pred)(unsigned char)) {
    while (true) {
        unsigned char c = static_cast<unsigned char>(rng() & 0xFF);
        if (c == 0) continue;
        if (!pred(c)) return static_cast<char>(c);
    }
}

} // namespace

// ============================================================================
// Property test : single byte semantics. For every byte 0..255, the scan
// helpers must report the byte's class identically to the scalar predicate.
// Tests are formulated as "scan over a single-byte input of value c" — if
// the byte is in-class the scan returns 1 (length n), otherwise 0.
// ============================================================================

TEST_CASE("lexer_simd: per-byte class equivalence", "[lexer-simd]") {
    char buf[1] = { 0 };
    for (int c = 0; c < 256; ++c) {
        buf[0] = static_cast<char>(c);
        unsigned char uc = static_cast<unsigned char>(c);

        REQUIRE(lexsimd::scan_ident_continue(buf, 1) ==
                (is_ident_continue(uc) ? 1u : 0u));
        REQUIRE(lexsimd::scan_digit(buf, 1) ==
                (is_digit(uc) ? 1u : 0u));
        REQUIRE(lexsimd::scan_hex_digit(buf, 1) ==
                (is_hex_digit(uc) ? 1u : 0u));
        REQUIRE(lexsimd::scan_alnum(buf, 1) ==
                (is_alnum(uc) ? 1u : 0u));
        REQUIRE(lexsimd::scan_ws_not_nl(buf, 1) ==
                (is_ws_not_nl(uc) ? 1u : 0u));
        REQUIRE(lexsimd::scan_until_string_break(buf, 1) ==
                (is_string_break(uc) ? 0u : 1u));
    }
}

// ============================================================================
// Sweep test: lengths 0..40, mixed in/out-of-class. Verifies the 16-byte
// chunk + scalar tail combine correctly for every length.
// ============================================================================

// A scan WHILE `pred` holds (or, when `until`, until it does): for every length, the run
// before a random stop position is made of bytes that keep the scan going and the stop byte
// of one that ends it; `helper` must stop exactly where the reference does.
template <typename Pred, typename Helper>
void sweep_scan(Pred pred, Helper helper, const char* label, uint64_t seed, bool until) {
    std::mt19937_64 rng(seed);
    for (size_t len = 0; len <= 40; ++len) {
        for (int trial = 0; trial < 16; ++trial) {
            std::string s(len, ' ');
            // Decide the position at which the scan will stop (or len for all-pass).
            std::uniform_int_distribution<size_t> stop_dist(0, len);
            size_t stop = stop_dist(rng);
            for (size_t i = 0; i < stop; ++i) {
                s[i] = until ? rand_out_of_class(rng, pred) : rand_in_class(rng, pred);
            }
            if (stop < len) {
                s[stop] = until ? rand_in_class(rng, pred) : rand_out_of_class(rng, pred);
                for (size_t i = stop + 1; i < len; ++i) {
                    // Fill the tail arbitrarily -- scan must stop at `stop`.
                    s[i] = static_cast<char>((rng() & 0x7F) | 0x21);
                }
            }
            size_t got = helper(s.data(), s.size());
            size_t want = until ? ref_scan_until(s.data(), s.size(), pred)
                                : ref_scan_while(s.data(), s.size(), pred);
            INFO(label << " len=" << len << " trial=" << trial
                 << " want=" << want << " got=" << got);
            REQUIRE(got == want);
        }
    }
}

template <typename Pred, typename Helper>
void sweep_scan_while(Pred pred, Helper helper, const char* label, uint64_t seed) {
    sweep_scan(pred, helper, label, seed, false);
}

template <typename Pred, typename Helper>
void sweep_scan_until(Pred pred, Helper helper, const char* label, uint64_t seed) {
    sweep_scan(pred, helper, label, seed, true);
}

TEST_CASE("lexer_simd: sweep scan_ident_continue", "[lexer-simd]") {
    sweep_scan_while(is_ident_continue, lexsimd::scan_ident_continue,
                     "scan_ident_continue", 0x1234ULL);
}

#if LEXSIMD_X64
TEST_CASE("lexer_simd: pshufb v2 (single-bit + supplementary mask)",
          "[lexer-simd][pshufb-variants]") {
    // Per-byte equivalence to scalar reference.
    for (int c = 0; c < 256; ++c) {
        unsigned char uc = static_cast<unsigned char>(c);
        // n=1 falls through to scalar tail in the helper, so this only
        // covers the SIMD path indirectly. Construct a length-16 chunk
        // with the test byte at every position 0..15 to exercise pshufb.
        char chunk[16];
        for (int i = 0; i < 16; ++i) chunk[i] = 'a';     // baseline ident byte
        for (int pos = 0; pos < 16; ++pos) {
            chunk[pos] = static_cast<char>(c);
            size_t got = lexsimd::scan_ident_continue_v2_pshufb_mask(chunk, 16);
            size_t want = is_ident_continue(uc) ? 16u : static_cast<size_t>(pos);
            // If c IS ident, scan goes through all 16 ; if c is NOT, scan
            // stops at pos.
            INFO("byte=" << c << " pos=" << pos << " want=" << want << " got=" << got);
            REQUIRE(got == want);
            chunk[pos] = 'a';
        }
    }
    sweep_scan_while(is_ident_continue,
                     lexsimd::scan_ident_continue_v2_pshufb_mask,
                     "scan_ident_continue_v2_pshufb_mask", 0x7777ULL);
}

TEST_CASE("lexer_simd: pshufb v3 (multi-bit OR)",
          "[lexer-simd][pshufb-variants]") {
    // Per-byte SIMD-path equivalence (length-16 chunks, test byte at every
    // position 0..15).
    for (int c = 0; c < 256; ++c) {
        unsigned char uc = static_cast<unsigned char>(c);
        char chunk[16];
        for (int i = 0; i < 16; ++i) chunk[i] = 'a';
        for (int pos = 0; pos < 16; ++pos) {
            chunk[pos] = static_cast<char>(c);
            size_t got = lexsimd::scan_ident_continue_v3_pshufb_multibit(chunk, 16);
            size_t want = is_ident_continue(uc) ? 16u : static_cast<size_t>(pos);
            INFO("byte=" << c << " pos=" << pos << " want=" << want << " got=" << got);
            REQUIRE(got == want);
            chunk[pos] = 'a';
        }
    }
    sweep_scan_while(is_ident_continue,
                     lexsimd::scan_ident_continue_v3_pshufb_multibit,
                     "scan_ident_continue_v3_pshufb_multibit", 0x8888ULL);
}
#endif // LEXSIMD_X64
TEST_CASE("lexer_simd: sweep scan_digit", "[lexer-simd]") {
    sweep_scan_while(is_digit, lexsimd::scan_digit,
                     "scan_digit", 0x2345ULL);
}
TEST_CASE("lexer_simd: sweep scan_hex_digit", "[lexer-simd]") {
    sweep_scan_while(is_hex_digit, lexsimd::scan_hex_digit,
                     "scan_hex_digit", 0x3456ULL);
}
TEST_CASE("lexer_simd: sweep scan_alnum", "[lexer-simd]") {
    sweep_scan_while(is_alnum, lexsimd::scan_alnum,
                     "scan_alnum", 0x4567ULL);
}
TEST_CASE("lexer_simd: sweep scan_ws_not_nl", "[lexer-simd]") {
    sweep_scan_while(is_ws_not_nl, lexsimd::scan_ws_not_nl,
                     "scan_ws_not_nl", 0x5678ULL);
}
TEST_CASE("lexer_simd: sweep scan_until_string_break", "[lexer-simd]") {
    sweep_scan_until(is_string_break, lexsimd::scan_until_string_break,
                     "scan_until_string_break", 0x6789ULL);
}

// ============================================================================
// Single-mismatch-at-every-position test: for lengths spanning the 16-byte
// boundary, pin the "stop" byte at every position and verify the scan
// returns exactly that position.
// ============================================================================

TEST_CASE("lexer_simd: single mismatch at every position 0..31", "[lexer-simd]") {
    // For scan_ident_continue, fill with 'a' (in class), put a single space at
    // position k. Scan must return k for k in [0, len).
    for (size_t len = 1; len <= 32; ++len) {
        for (size_t k = 0; k < len; ++k) {
            std::string s(len, 'a');
            s[k] = ' ';
            size_t got = lexsimd::scan_ident_continue(s.data(), s.size());
            INFO("len=" << len << " k=" << k);
            REQUIRE(got == k);
        }
    }
}

// ============================================================================
// Chunk-boundary edges: empty, 1B, 15B, 16B, 17B, 32B, 33B. Each tested with
// all-in-class and all-out-of-class.
// ============================================================================

TEST_CASE("lexer_simd: chunk boundary edges", "[lexer-simd]") {
    for (size_t len : { 0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 47u, 48u }) {
        // All in-class : expect len returned.
        {
            std::string s(len, 'x');
            REQUIRE(lexsimd::scan_ident_continue(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_alnum(s.data(), s.size()) == len);
        }
        // All digits : expect len for scan_digit, hex_digit, ident_continue,
        // alnum ; expect 0 for ws_not_nl.
        {
            std::string s(len, '5');
            REQUIRE(lexsimd::scan_digit(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_hex_digit(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_ident_continue(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_alnum(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_ws_not_nl(s.data(), s.size()) == 0u);
        }
        // All spaces : expect len for ws_not_nl ; 0 for everything else.
        {
            std::string s(len, ' ');
            REQUIRE(lexsimd::scan_ws_not_nl(s.data(), s.size()) == len);
            if (len > 0) REQUIRE(lexsimd::scan_ident_continue(s.data(), s.size()) == 0u);
        }
        // All hex letters
        {
            std::string s(len, 'f');
            REQUIRE(lexsimd::scan_hex_digit(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_alnum(s.data(), s.size()) == len);
            REQUIRE(lexsimd::scan_digit(s.data(), s.size()) == 0u);
        }
        // String body : all plain ascii, no break chars.
        {
            std::string s(len, 'A');
            REQUIRE(lexsimd::scan_until_string_break(s.data(), s.size()) == len);
        }
    }
}

// ============================================================================
// scan_ws_with_nl_info: sweep across mixed whitespace/newline shapes.
// ============================================================================

TEST_CASE("lexer_simd: scan_ws_with_nl_info sweep", "[lexer-simd]") {
    std::mt19937_64 rng(0xCAFEBABEULL);
    // Mix of ' ', '\t', '\r', '\n' plus a terminator that breaks the scan.
    auto pick_ws = [&](std::mt19937_64& r) -> char {
        switch (r() % 4) {
            case 0: return ' ';
            case 1: return '\t';
            case 2: return '\r';
            default: return '\n';
        }
    };
    for (size_t len = 0; len <= 64; ++len) {
        for (int trial = 0; trial < 12; ++trial) {
            std::string s(len, ' ');
            std::uniform_int_distribution<size_t> stop_dist(0, len);
            size_t stop = stop_dist(rng);
            for (size_t i = 0; i < stop; ++i) s[i] = pick_ws(rng);
            if (stop < len) {
                s[stop] = 'x';
                for (size_t i = stop + 1; i < len; ++i) {
                    s[i] = static_cast<char>((rng() & 0x7F) | 0x21);
                }
            }
            auto got = lexsimd::scan_ws_with_nl_info(s.data(), s.size());
            auto want = ref_scan_ws_with_nl_info(s.data(), s.size());
            INFO("len=" << len << " trial=" << trial
                 << " bytes want=" << want.bytes << " got=" << got.bytes
                 << " nl want=" << want.newlines << " got=" << got.newlines
                 << " lastNl want=" << static_cast<int64_t>(want.lastNl)
                 << " got=" << static_cast<int64_t>(got.lastNl));
            REQUIRE(got.bytes    == want.bytes);
            REQUIRE(got.newlines == want.newlines);
            REQUIRE(got.lastNl   == want.lastNl);
        }
    }
}

// ============================================================================
// Empty input must return 0 / SIZE_MAX without dereferencing.
// ============================================================================

TEST_CASE("lexer_simd: empty input safety", "[lexer-simd]") {
    // Pass a non-null pointer (the helpers must not read it).
    const char dummy = 'x';
    REQUIRE(lexsimd::scan_ident_continue(&dummy, 0) == 0u);
    REQUIRE(lexsimd::scan_digit(&dummy, 0) == 0u);
    REQUIRE(lexsimd::scan_hex_digit(&dummy, 0) == 0u);
    REQUIRE(lexsimd::scan_alnum(&dummy, 0) == 0u);
    REQUIRE(lexsimd::scan_ws_not_nl(&dummy, 0) == 0u);
    REQUIRE(lexsimd::scan_until_string_break(&dummy, 0) == 0u);
    auto ws = lexsimd::scan_ws_with_nl_info(&dummy, 0);
    REQUIRE(ws.bytes == 0u);
    REQUIRE(ws.newlines == 0u);
    REQUIRE(ws.lastNl == SIZE_MAX);
}
