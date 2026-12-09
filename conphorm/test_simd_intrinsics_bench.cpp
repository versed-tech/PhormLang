#include <platphorm/runtime_simd.h>

#include <conphorm/catch.hpp>
#include <conphorm/simd_scalar_refs.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Microbenches for the SIMD intrinsics. Default-disabled
// ([.benchmark] leading `.`). Each intrinsic has a SIMD-vs-scalar A/B
// over a workload representative of its primary consumer.
//
//   simd_xor_repeating_key : WS frame masking (4-byte key, 64KB payload)
//   simd_memmem            : HTTP CRLF scan in headers
//
// Run:
//   conphorm.exe "[.benchmark][simd-intrinsics]"
// ============================================================================

using namespace std::chrono;

static volatile uint64_t g_sink = 0;

// ---------------------------------------------------------------------------
// Bench driver : min-of-N with N warmup + ITERS measured passes.
// Returns ns/byte (or ns/call for non-byte-scaled ops).
// ---------------------------------------------------------------------------

// Min-of-N bench driver. Repeats `fn` enough times per iteration to land
// above the high_resolution_clock's resolution floor (target: 1 ms per
// iter so the timer noise is < 1%).
template <typename Fn>
static double bench(Fn&& fn, size_t bytes_per_pass, int warmup, int iters) {
    // Calibrate : how many passes to land ~1 ms per iteration.
    auto t0 = high_resolution_clock::now();
    fn();
    auto t1 = high_resolution_clock::now();
    uint64_t one_pass_ns = std::max<uint64_t>(
        1, static_cast<uint64_t>(
               duration_cast<nanoseconds>(t1 - t0).count()));
    size_t passes = std::max<size_t>(
        1, 1'000'000ull / one_pass_ns);     // ~1 ms per iter

    for (int i = 0; i < warmup; ++i) {
        for (size_t p = 0; p < passes; ++p) fn();
    }
    double best = 1e30;
    for (int i = 0; i < iters; ++i) {
        auto s = high_resolution_clock::now();
        for (size_t p = 0; p < passes; ++p) fn();
        auto e = high_resolution_clock::now();
        double ns = static_cast<double>(
            duration_cast<nanoseconds>(e - s).count());
        double total_bytes = static_cast<double>(bytes_per_pass) * passes;
        double per = (total_bytes > 0.0) ? (ns / total_bytes) : ns;
        if (per < best) best = per;
    }
    return best;
}

static void print_pair(const char* label, double scal, double simd) {
    std::printf("  %-32s scalar=%7.3f  simd=%7.3f  speedup=%.2fx\n",
                label, scal, simd, (simd > 0.0 ? scal / simd : 0.0));
}

// ============================================================================
// simd_xor_repeating_key bench — WebSocket frame masking case
// ============================================================================

TEST_CASE("SIMD bench — simd_xor_repeating_key (WS-style 4-byte key)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 16, 64, 256, 1024, 4096, 65536, 1048576 };
    const uint8_t key[4] = { 0x37, 0xFA, 0x21, 0x3D };

    std::printf("\n=== simd_xor_repeating_key (key_len=4, ns/byte, lower is better) ===\n");
    for (size_t n : kSizes) {
        std::vector<uint8_t> buf(n);
        std::mt19937 rng(0xC0FFEEu);
        for (auto& b : buf) b = static_cast<uint8_t>(rng() & 0xFF);

        std::vector<uint8_t> buf_scal = buf;
        std::vector<uint8_t> buf_simd = buf;

        double scal = bench([&] {
            scalar_xor_repeating_key(buf_scal.data(), n, key, 4);
            g_sink += buf_scal[0];
        }, n, /*warmup*/ 3, /*iters*/ 20);

        double simd = bench([&] {
            phorm_simd_xor_repeating_key(buf_simd.data(), n, key, 4);
            g_sink += buf_simd[0];
        }, n, /*warmup*/ 3, /*iters*/ 20);

        char label[32];
        std::snprintf(label, sizeof(label), "n=%zu", n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);  // anchor
}

// ============================================================================
// simd_memmem bench — HTTP CRLF case
// ============================================================================

// ============================================================================
// simd_classify + simd_classify_until benches
// ============================================================================

// A representative JSON document -- array of small objects. Mostly bytes
// that classify to 0 ; structurals + whitespace + quotes are sparse.
static std::string build_json_corpus(size_t n_objects) {
    std::string s = "[";
    for (size_t i = 0; i < n_objects; ++i) {
        if (i) s += ",";
        s += "{\"id\":";
        s += std::to_string(i);
        s += ",\"name\":\"item-";
        s += std::to_string(i);
        s += "\",\"price\":";
        s += std::to_string(i * 3 + 7);
        s += ".42}";
    }
    s += "]";
    return s;
}

TEST_CASE("SIMD bench — simd_classify (whole-buffer JSON classify)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kJsonObjects[] = { 16, 256, 4096 };
    std::printf("\n=== simd_classify (JSON-shape source → 8-bit class buffer, ns/byte) ===\n");
    for (size_t no : kJsonObjects) {
        std::string s = build_json_corpus(no);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(s.data());
        size_t n = s.size();
        std::vector<uint8_t> dst_scal(n), dst_simd(n);

        double scal = bench([&] {
            scalar_classify(src, n, dst_scal.data(), kJsonLo, kJsonHi);
            g_sink += dst_scal[0];
        }, n, /*warmup*/ 3, /*iters*/ 20);

        double simd = bench([&] {
            phorm_simd_classify(src, n, dst_simd.data(), kJsonLo, kJsonHi);
            g_sink += dst_simd[0];
        }, n, /*warmup*/ 3, /*iters*/ 20);

        char label[40];
        std::snprintf(label, sizeof(label), "%zu objects (%zu B)", no, n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

TEST_CASE("SIMD bench — simd_classify_until (find next structural in JSON)",
          "[.benchmark][simd-intrinsics]") {
    // Walk a JSON document, repeatedly finding the next structural byte
    // (bits 2|3 — quote OR structural). Mimics a JSON tokenizer's
    // scan-until-token-boundary loop.
    static constexpr size_t kJsonObjects[] = { 16, 256, 4096 };
    std::printf("\n=== simd_classify_until (find next structural/quote in JSON, ns/byte) ===\n");
    for (size_t no : kJsonObjects) {
        std::string s = build_json_corpus(no);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(s.data());
        size_t n = s.size();

        double scal = bench([&] {
            size_t off = 0;
            while (off < n) {
                size_t at = scalar_classify_until(src + off, n - off,
                                                      kJsonLo, kJsonHi, 0x0C);
                if (at == n - off) break;
                g_sink += at;
                off += at + 1;
            }
        }, n, /*warmup*/ 3, /*iters*/ 20);

        double simd = bench([&] {
            size_t off = 0;
            while (off < n) {
                size_t at = phorm_simd_classify_until(src + off, n - off,
                                                       kJsonLo, kJsonHi, 0x0C);
                if (at == n - off) break;
                g_sink += at;
                off += at + 1;
            }
        }, n, /*warmup*/ 3, /*iters*/ 20);

        char label[40];
        std::snprintf(label, sizeof(label), "%zu objects (%zu B)", no, n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

// ============================================================================
// simd_parse_int_dec + simd_caseinsensitive_eq benches (HTTP-shape)
// ============================================================================

namespace {

size_t scalar_parse_int_dec(const uint8_t* src, size_t n, int64_t* out) {
    if (n == 0 || src[0] < '0' || src[0] > '9') { *out = 0; return 0; }
    uint64_t v = 0;
    size_t i = 0;
    while (i < n && src[i] >= '0' && src[i] <= '9') {
        v = v * 10 + (src[i] - '0');
        ++i;
    }
    *out = static_cast<int64_t>(v);
    return i;
}

bool scalar_cieq(const uint8_t* a, const uint8_t* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint8_t ca = a[i], cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca |= 0x20;
        if (cb >= 'A' && cb <= 'Z') cb |= 0x20;
        if (ca != cb) return false;
    }
    return true;
}

} // namespace

TEST_CASE("SIMD bench — simd_parse_int_dec (HTTP Content-Length values)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr struct { const char* s; size_t n; } cases[] = {
        { "200",          3  },
        { "8192",         4  },
        { "65536",        5  },
        { "1048576",      7  },
        { "999999999999", 12 },
    };
    std::printf("\n=== simd_parse_int_dec (decimal length, ns/call) ===\n");
    for (const auto& c : cases) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(c.s);
        int64_t v = 0;
        double scal = bench([&] {
            v = 0;
            g_sink += scalar_parse_int_dec(p, c.n, &v) + v;
        }, /*bytes*/ c.n, /*warmup*/ 3, /*iters*/ 20);
        double simd = bench([&] {
            v = 0;
            g_sink += phorm_simd_parse_int_dec(p, c.n, &v) + v;
        }, /*bytes*/ c.n, /*warmup*/ 3, /*iters*/ 20);
        char label[40];
        std::snprintf(label, sizeof(label), "\"%s\" (%zu digits)", c.s, c.n);
        // Per-byte for symmetry with other benches.
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

TEST_CASE("SIMD bench — simd_caseinsensitive_eq (HTTP header names)",
          "[.benchmark][simd-intrinsics]") {
    struct HdrPair { const char* a; const char* b; size_t n; };
    static const HdrPair pairs[] = {
        { "Host",            "host",            4 },
        { "Content-Length",  "content-length",  14 },
        { "Content-Type",    "CONTENT-TYPE",    12 },
        { "User-Agent",      "user-agent",      10 },
        { "Sec-WebSocket-Key", "sec-websocket-key", 17 },
    };
    std::printf("\n=== simd_caseinsensitive_eq (HTTP header names, ns/byte) ===\n");
    for (const auto& p : pairs) {
        const uint8_t* a = reinterpret_cast<const uint8_t*>(p.a);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p.b);
        bool eq;
        double scal = bench([&] {
            eq = scalar_cieq(a, b, p.n);
            g_sink += eq ? 1u : 0u;
        }, p.n, /*warmup*/ 3, /*iters*/ 20);
        double simd = bench([&] {
            eq = phorm_simd_caseinsensitive_eq(a, b, p.n);
            g_sink += eq ? 1u : 0u;
        }, p.n, /*warmup*/ 3, /*iters*/ 20);
        char label[40];
        std::snprintf(label, sizeof(label), "%s (%zu B)", p.a, p.n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

// ============================================================================
// simd_validate_utf8 bench — WebSocket text-frame validation profile
// ============================================================================

namespace {

// Scalar UTF-8 validator (Höhrmann DFA) for the A/B baseline. Walks one
// byte at a time, no ASCII shortcut.
bool scalar_validate_utf8(const uint8_t* src, size_t n) {
    static const uint8_t cls_table[256] = {
        0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
        1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,
        7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,
        8,8,2,2,2,2,2,2, 2,2,2,2,2,2,2,2, 2,2,2,2,2,2,2,2, 2,2,2,2,2,2,2,2,
        10,3,3,3,3,3,3,3, 3,3,3,3,3,4,3,3, 11,6,6,6,5,8,8,8, 8,8,8,8,8,8,8,8
    };
    static const uint8_t tx_table[108] = {
         0,12,24,36,60,96,84,12,12,12,48,72,
        12,12,12,12,12,12,12,12,12,12,12,12,
        12, 0,12,12,12,12,12, 0,12, 0,12,12,
        12,24,12,12,12,12,12,24,12,24,12,12,
        12,12,12,12,12,12,12,24,12,12,12,12,
        12,24,12,12,12,12,12,12,12,24,12,12,
        12,12,12,12,12,12,12,36,12,36,12,12,
        12,36,12,12,12,12,12,36,12,36,12,12,
        12,12,12,12,12,12,12,12,12,12,12,12,
    };
    uint32_t state = 0;
    for (size_t i = 0; i < n; ++i) {
        state = tx_table[state + cls_table[src[i]]];
        if (state == 12) return false;
    }
    return state == 0;
}

} // namespace

// Scalar vs SIMD validate_utf8 over `buf`, printed as one row.
static void benchValidateUtf8(const std::vector<uint8_t>& buf) {
    const size_t n = buf.size();
    double scal = bench([&]{ g_sink += scalar_validate_utf8(buf.data(), n) ? 1u : 0u; },
                        n, 3, 20);
    double simd = bench([&]{ g_sink += phorm_simd_validate_utf8(buf.data(), n) ? 1u : 0u; },
                        n, 3, 20);
    char label[40];
    std::snprintf(label, sizeof(label), "n=%zu", n);
    print_pair(label, scal, simd);
}

TEST_CASE("SIMD bench — simd_validate_utf8 (WS text-frame profile)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 64, 256, 1024, 4096, 65536, 1048576 };

    std::printf("\n=== simd_validate_utf8 (pure-ASCII payload, ns/byte) ===\n");
    for (size_t n : kSizes) benchValidateUtf8(std::vector<uint8_t>(n, 'X'));

    std::printf("\n=== simd_validate_utf8 (mixed ASCII + multibyte, ns/byte) ===\n");
    // 90% ASCII, 10% €-style 3-byte sequences. Realistic for English text
    // with occasional currency / punctuation / quotes.
    for (size_t n : kSizes) {
        std::vector<uint8_t> buf;
        buf.reserve(n);
        size_t k = 0;
        while (buf.size() < n) {
            if (k % 10 == 0 && buf.size() + 3 <= n) {
                buf.push_back(0xE2); buf.push_back(0x82); buf.push_back(0xAC);   // €
            } else {
                buf.push_back('A' + static_cast<uint8_t>(k % 26));
            }
            ++k;
        }
        buf.resize(n);   // trim to exact size
        benchValidateUtf8(buf);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

// ============================================================================
// base64, count_byte, compress_bitmap benches
// ============================================================================

namespace {

size_t scalar_count_byte(const uint8_t* src, size_t n, uint8_t t) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) if (src[i] == t) ++c;
    return c;
}

size_t scalar_b64_enc(const uint8_t* src, size_t n, uint8_t* dst) {
    static constexpr char alpha[64] = {
        'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
        'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
        'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
        'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'
    };
    size_t di = 0, si = 0;
    while (si + 3 <= n) {
        uint32_t v = (uint32_t(src[si]) << 16) | (uint32_t(src[si+1]) << 8) | src[si+2];
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 12) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[(v >>  6) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[ v        & 0x3F]);
        si += 3;
    }
    if (si + 1 == n) {
        uint32_t v = uint32_t(src[si]) << 16;
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 12) & 0x3F]);
        dst[di++] = '='; dst[di++] = '=';
    } else if (si + 2 == n) {
        uint32_t v = (uint32_t(src[si]) << 16) | (uint32_t(src[si+1]) << 8);
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[(v >> 12) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(alpha[(v >>  6) & 0x3F]);
        dst[di++] = '=';
    }
    return di;
}

} // namespace

TEST_CASE("SIMD bench — simd_count_byte (count '\\n' in CSV-shape input)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 64, 1024, 65536, 1048576 };
    std::printf("\n=== simd_count_byte ('\\n' in CSV-shape, ns/byte) ===\n");
    for (size_t n : kSizes) {
        // CSV-shape : every ~25 bytes a newline.
        std::vector<uint8_t> buf(n, 'X');
        for (size_t i = 24; i < n; i += 25) buf[i] = '\n';
        double scal = bench([&]{ g_sink += scalar_count_byte(buf.data(), n, '\n'); },
                             n, 3, 20);
        double simd = bench([&]{ g_sink += phorm_simd_count_byte(buf.data(), n, '\n'); },
                             n, 3, 20);
        char label[32];
        std::snprintf(label, sizeof(label), "n=%zu", n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

TEST_CASE("SIMD bench — simd_compress_bitmap (class bytes → 1-bit-per-byte mask)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 64, 1024, 65536, 1048576 };
    std::printf("\n=== simd_compress_bitmap (1 bit per cls byte, ns/byte) ===\n");
    for (size_t n : kSizes) {
        std::mt19937 rng(0xCAFED00Du);
        std::vector<uint8_t> cls(n);
        for (auto& b : cls) b = static_cast<uint8_t>(rng() & 0x0Fu);   // sparse
        size_t words = (n + 63) / 64;
        std::vector<uint64_t> bm_scal(words), bm_simd(words);
        double scal = bench([&]{
            for (auto& w : bm_scal) w = 0;
            for (size_t i = 0; i < n; ++i)
                if (cls[i] & 0x01) bm_scal[i >> 6] |= uint64_t(1) << (i & 63);
            g_sink += bm_scal[0];
        }, n, 3, 20);
        double simd = bench([&]{
            phorm_simd_compress_bitmap(cls.data(), n, 0x01, bm_simd.data());
            g_sink += bm_simd[0];
        }, n, 3, 20);
        char label[32];
        std::snprintf(label, sizeof(label), "n=%zu", n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

// Scalar reference base64 decode for the A/B bench.
namespace {
size_t scalar_b64_dec(const uint8_t* src, size_t n, uint8_t* dst) {
    static uint8_t dec[256];
    static bool init = false;
    if (!init) {
        static constexpr char alpha[64] = {
            'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
            'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
            'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
            'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'
        };
        for (auto& b : dec) b = 0xFF;
        for (uint8_t i = 0; i < 64; ++i) dec[static_cast<uint8_t>(alpha[i])] = i;
        dec[static_cast<uint8_t>('=')] = 0xFE;
        init = true;
    }
    if (n == 0 || n % 4 != 0) return 0;
    size_t di = 0, si = 0;
    size_t groups = (n / 4) - 1;
    for (size_t g = 0; g < groups; ++g, si += 4) {
        uint32_t b = (uint32_t(dec[src[si]]) << 18) | (uint32_t(dec[src[si+1]]) << 12)
                   | (uint32_t(dec[src[si+2]]) << 6) | uint32_t(dec[src[si+3]]);
        dst[di++] = uint8_t((b >> 16) & 0xFF);
        dst[di++] = uint8_t((b >>  8) & 0xFF);
        dst[di++] = uint8_t( b        & 0xFF);
    }
    // Skip handling of final group; for benchmarking even an approximation is fine.
    return di;
}
} // namespace

TEST_CASE("SIMD bench — simd_base64_decode (Aklomp/Muła SSSE3)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 28, 64, 1024, 65536, 1048576 };   // 28B = WS handshake
    std::printf("\n=== simd_base64_decode (ns/byte of encoded input) ===\n");
    for (size_t enc_n : kSizes) {
        std::vector<uint8_t> raw(enc_n * 3 / 4);
        std::mt19937 rng(0xB6B6ULL);
        for (auto& b : raw) b = static_cast<uint8_t>(rng() & 0xFF);
        std::vector<uint8_t> enc(((raw.size() + 2) / 3) * 4);
        size_t actual_enc_n = phorm_simd_base64_encode(raw.data(), raw.size(), enc.data());
        std::vector<uint8_t> dec(raw.size() + 16);
        size_t actual_dec_n;

        double scal = bench([&]{
            g_sink += scalar_b64_dec(enc.data(), actual_enc_n, dec.data());
        }, actual_enc_n, 3, 20);
        double simd = bench([&]{
            phorm_simd_base64_decode(enc.data(), actual_enc_n, dec.data(), &actual_dec_n);
            g_sink += actual_dec_n;
        }, actual_enc_n, 3, 20);

        char label[40];
        std::snprintf(label, sizeof(label), "enc_n=%zu", actual_enc_n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

TEST_CASE("SIMD bench — simd_base64_encode (Muła SSSE3)",
          "[.benchmark][simd-intrinsics]") {
    static constexpr size_t kSizes[] = { 20, 64, 1024, 65536, 1048576 };
    std::printf("\n=== simd_base64_encode (Mula SSSE3, ns/byte input) ===\n");
    for (size_t n : kSizes) {
        std::vector<uint8_t> src(n);
        std::mt19937 rng(0x55ABULL);
        for (auto& b : src) b = static_cast<uint8_t>(rng() & 0xFF);
        std::vector<uint8_t> dst(((n + 2) / 3) * 4);
        double scal = bench([&]{
            g_sink += scalar_b64_enc(src.data(), n, dst.data());
        }, n, 3, 20);
        double simd = bench([&]{
            g_sink += phorm_simd_base64_encode(src.data(), n, dst.data());
        }, n, 3, 20);
        char label[32];
        std::snprintf(label, sizeof(label), "n=%zu", n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}

TEST_CASE("SIMD bench — simd_memmem (HTTP CRLF in headers)",
          "[.benchmark][simd-intrinsics]") {
    // Realistic HTTP header blob. Build a request with N headers.
    auto build_headers = [](size_t n_headers) {
        std::string s = "GET /api/v1/resource HTTP/1.1\r\n";
        for (size_t i = 0; i < n_headers; ++i) {
            s += "X-Custom-Header-";
            s += std::to_string(i);
            s += ": this-is-a-value-with-some-length-to-it-";
            s += std::to_string(i * 17);
            s += "\r\n";
        }
        s += "\r\n";
        return s;
    };

    static constexpr size_t kHeaderCounts[] = { 4, 16, 64, 256 };
    const uint8_t crlf[2] = { 0x0D, 0x0A };

    std::printf("\n=== simd_memmem (find CRLF in HTTP header block, ns/byte) ===\n");
    for (size_t nh : kHeaderCounts) {
        std::string hdr = build_headers(nh);
        const uint8_t* src = reinterpret_cast<const uint8_t*>(hdr.data());
        size_t n = hdr.size();

        // Each pass walks the WHOLE buffer finding every CRLF (mimics
        // header-by-header parsing loop in a real HTTP parser).
        double scal = bench([&] {
            size_t off = 0;
            while (off < n) {
                size_t at = scalar_memmem(src + off, n - off, crlf, 2);
                if (at == n - off) break;
                g_sink += at;
                off += at + 2;
            }
        }, n, /*warmup*/ 3, /*iters*/ 20);

        double simd = bench([&] {
            size_t off = 0;
            while (off < n) {
                size_t at = phorm_simd_memmem(src + off, n - off, crlf, 2);
                if (at == n - off) break;
                g_sink += at;
                off += at + 2;
            }
        }, n, /*warmup*/ 3, /*iters*/ 20);

        char label[32];
        std::snprintf(label, sizeof(label), "%zu hdrs (%zu B)", nh, n);
        print_pair(label, scal, simd);
    }
    REQUIRE(g_sink != 0xDEADBEEFCAFEBABEull);
}
