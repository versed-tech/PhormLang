// Byte-loop benchmark: C++ baseline vs Phorm.
//
// Empirically validates that pure-Phorm loops over a byte buffer run
// within a small constant factor of a hand-written C++ baseline, so the
// WebSocket code can stay all-Phorm (frame parser, masking, UTF-8 DFA)
// instead of falling back to runtime intrinsics. The decision gate is
// `REQUIRE(phormMs < 10 * cppMs)`: if any loop exceeds 10x C++, that one
// specific loop falls back to a runtime intrinsic.
//
// JIT mode is selected at process start via PHORM_JIT, so this file
// only knows about the active mode. Run conphorm twice (no-JIT and
// JIT) to see both numbers; the gate does exactly that. Output is one INFO() line per benchmark
// per run, easy to grep for [bench].

#include <transphorm/phorm_flags.h>
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------
// Hand-written C++ SHA-1 (FIPS 180-4). Matches the algorithm in
// scripts/modules/sha1.phorm one-for-one so any timing difference reflects
// the runtime/JIT, not algorithmic skew.
// ---------------------------------------------------------------------
struct Sha1Cpp {
    uint32_t h[5];

    static uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

    void init() {
        h[0] = 0x67452301; h[1] = 0xEFCDAB89; h[2] = 0x98BADCFE;
        h[3] = 0x10325476; h[4] = 0xC3D2E1F0;
    }

    void block(const uint8_t* p) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t)p[i*4] << 24 | (uint32_t)p[i*4+1] << 16
                 | (uint32_t)p[i*4+2] << 8 | (uint32_t)p[i*4+3];
        }
        for (int i = 16; i < 80; ++i)
            w[i] = rotl(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20)      { f = (b & c) ^ (~b & d);                    k = 0x5A827999; }
            else if (i < 40) { f = b ^ c ^ d;                              k = 0x6ED9EBA1; }
            else if (i < 60) { f = (b & c) ^ (b & d) ^ (c & d);            k = 0x8F1BBCDC; }
            else             { f = b ^ c ^ d;                              k = 0xCA62C1D6; }
            uint32_t t = rotl(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rotl(b, 30); b = a; a = t;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    }

    void hash(const uint8_t* msg, size_t len) {
        init();
        size_t full = len & ~size_t(63);
        for (size_t off = 0; off < full; off += 64) block(msg + off);
        uint8_t tail[128] = {};
        size_t rem = len - full;
        std::memcpy(tail, msg + full, rem);
        tail[rem] = 0x80;
        size_t total = (rem < 56) ? 64 : 128;
        uint64_t bits = (uint64_t)len * 8;
        for (int i = 0; i < 8; ++i)
            tail[total - 8 + i] = (uint8_t)(bits >> (56 - 8 * i));
        block(tail);
        if (total == 128) block(tail + 64);
    }
};

// Best-of-N timing reduces OS / cache jitter without inflating runtime —
// the floor reflects steady-state inner-loop cost.
constexpr int kIters = 5;

double timeCppSha1(const uint8_t* buf, size_t len) {
    double best = 0.0;
    Sha1Cpp s;
    for (int i = 0; i < kIters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        s.hash(buf, len);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (i == 0 || ms < best) best = ms;
    }
    return best;
}

} // namespace

TEST_CASE("Byte-loop bench: SHA-1 over 1 MiB", "[bench][sha1][byteloop]") {
    // Same deterministic content on both sides. Content doesn't affect
    // SHA-1's per-block cost (every block runs all 80 rounds), so the
    // simplest fill — a constant byte — keeps the harness lean.
    constexpr size_t N = 1u << 20;  // 1 MiB
    std::vector<uint8_t> buf(N, 0xAA);

    double cppMs = timeCppSha1(buf.data(), buf.size());

    // Phorm side: identical algorithm, identical buffer. Time reported
    // back via timer_elapsed_us so the C++ chrono overhead doesn't
    // contaminate the measurement. Best-of-N picked inside the script.
    // Interpreted, the run is not gated, only reported: 64 KiB once, where
    // 1 MiB five times takes the interpreter legs 4-13 s. The ratio scales by
    // the size, so it stays comparable.
    const size_t phormN = kJit ? N : size_t(1) << 16;
    const int trials = kJit ? kIters : 1;
    const std::string src = std::string(R"(
        import sha1;
        function main() -> int {
            size_t N = size_t()") + std::to_string(phormN) + R"();
            u8* buf = alloc(N);
            memset(buf, 0xAA, N);
            double best = 1.0e300;
            for 0..)" + std::to_string(trials) + R"(: trial {
                u64 t0 = timer_start();
                Sha1Digest d = sha1_bytes(buf, N);
                double us = timer_elapsed_us(t0);
                if (us < best) { best = us; }
            }
            free(buf);
            return int(best);  // microseconds
        }
    )";
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);

    REQUIRE(result.has_value());
    double phormMs = static_cast<double>(*result) / 1000.0 * (double(N) / double(phormN));
    double ratio = phormMs / cppMs;

    UNSCOPED_INFO("[bench] SHA-1 1MiB  c++=" << cppMs
                  << " ms  phorm[" << (kJit ? "JIT" : "O0")
                  << "]=" << phormMs << " ms  ratio=" << ratio << "x");

    // Decision gate (JIT only): anything more than 10x C++ tells us this
    // specific loop should fall back to a runtime intrinsic. Below 10x
    // the loop stays all-Phorm. The interpreter path is measured for
    // visibility but not gated — interpreters always run hot loops with
    // huge dispatch overhead and aren't the production target.
    if (kJit) {
        REQUIRE(phormMs < 10.0 * cppMs);
    }
}
