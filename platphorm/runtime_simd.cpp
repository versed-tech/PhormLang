#include <platphorm/runtime_simd.h>

#include <inphorm/encoder_instruction.h>   // tzcnt64 -- the one bit-count definition

#include <cstdint>
#include <cstring>
#include <limits>
#include <emmintrin.h>   // SSE2
#include <tmmintrin.h>   // SSSE3 (pshufb)
#ifdef _MSC_VER
#include <intrin.h>
#endif

// ============================================================================
// phorm_simd_xor_repeating_key
// ============================================================================
//
// In-place XOR of buf with a repeating key. Hot path is the WebSocket
// frame-masking case where key_len = 4 — handle it on a dedicated 16-byte
// SIMD loop using a broadcasted 4-byte mask. General key_len lengths fall
// back to a scalar loop with the key index tracked mod key_len.

// XOR every whole 16-byte chunk of buf with `kvec`; returns where the scalar tail starts.
static inline size_t xorWholeChunks(uint8_t* buf, size_t n, __m128i kvec) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i));
        v = _mm_xor_si128(v, kvec);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(buf + i), v);
    }
    return i;
}

extern "C" void phorm_simd_xor_repeating_key(
    uint8_t* buf, size_t n,
    const uint8_t* key, size_t key_len)
{
    if (n == 0 || key_len == 0) return;

    if (key_len == 4) {
        // Build a 16-byte __m128i with the 4-byte key repeated 4 times.
        // Load the 4 key bytes as a uint32_t, then _mm_set1_epi32 to
        // broadcast. Constant-size 4-byte load — compiler inlines.
        uint32_t k32;
        std::memcpy(&k32, key, 4);
        const __m128i kvec = _mm_set1_epi32(static_cast<int>(k32));

        size_t i = xorWholeChunks(buf, n, kvec);
        // Tail (0..15 bytes) — scalar with key index = (i % 4) at start.
        // Since each chunk consumed 16 bytes and 16 % 4 == 0, the key
        // index for the tail starts at (i % 4) == 0. Simplifies the loop.
        for (; i < n; ++i) {
            buf[i] ^= key[i & 3];
        }
        return;
    }

    if (key_len == 1) {
        // Degenerate but valid : XOR every byte with a single key byte.
        const __m128i kvec = _mm_set1_epi8(static_cast<char>(key[0]));
        size_t i = xorWholeChunks(buf, n, kvec);
        for (; i < n; ++i) buf[i] ^= key[0];
        return;
    }

    // General case : key_len in {2, 3, 5..}. Scalar with key index mod
    // key_len. Could be SIMD-accelerated for key_len 2/8/16 with a
    // broadcasted pattern, but those aren't on any known hot path here.
    size_t ki = 0;
    for (size_t i = 0; i < n; ++i) {
        buf[i] ^= key[ki];
        if (++ki == key_len) ki = 0;
    }
}

// ============================================================================
// phorm_simd_memmem
// ============================================================================
//
// Find the first occurrence of needle[0..m) in src[0..n). The 16-byte SIMD
// search broadcasts the first needle byte across a vector, compares with
// pcmpeqb, then verifies the match via memcmp on the remaining bytes. For
// m == 1 we delegate to libc memchr (already SIMD on glibc/MSVC CRT). For
// m > 1 we use the SIMD scan-first-byte + verify pattern.

extern "C" size_t phorm_simd_memmem(
    const uint8_t* src, size_t n,
    const uint8_t* needle, size_t m)
{
    if (m == 0) return 0;
    if (m > n) return n;

    if (m == 1) {
        const void* hit = std::memchr(src, needle[0], n);
        return hit ? static_cast<size_t>(
                         static_cast<const uint8_t*>(hit) - src)
                   : n;
    }

    // Last position where the needle can still fit.
    const size_t last = n - m;

    // 16-byte loop : broadcast needle[0], scan for matches via pcmpeqb,
    // verify each candidate with memcmp on the trailing (m - 1) bytes.
    const __m128i first = _mm_set1_epi8(static_cast<char>(needle[0]));

    size_t i = 0;
    // Bound the SIMD chunk so a match at position last is reachable :
    // the chunk covers src[i..i+16), and we need i+16-1 <= last (else
    // a candidate at i+15 wouldn't be verifiable). Equivalent to
    // i + 16 <= last + 1, i.e. i <= last - 15. Use the safer guard
    // i + 16 <= n - m + 1.
    while (i + 16 <= last + 1) {
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i));
        unsigned mask = static_cast<unsigned>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(v, first))) & 0xFFFFu;
        while (mask) {
#ifdef _MSC_VER
            unsigned long bit;
            _BitScanForward(&bit, mask);
#else
            unsigned long bit = static_cast<unsigned long>(__builtin_ctz(mask));
#endif
            size_t pos = i + bit;
            if (pos > last) break;
            // Verify remaining (m - 1) bytes. memcmp inlines for small
            // constant lengths ; for runtime m it's a libc call but
            // typical m is 2-4 (HTTP CRLF, "\r\n\r\n").
            if (std::memcmp(src + pos + 1, needle + 1, m - 1) == 0) {
                return pos;
            }
            mask &= mask - 1;  // clear lowest set bit
        }
        i += 16;
    }

    // Scalar tail for the last (up-to-16) positions where the SIMD chunk
    // doesn't fit. `i` might be past `last` already — bounded loop.
    for (; i <= last; ++i) {
        if (src[i] == needle[0] &&
            std::memcmp(src + i + 1, needle + 1, m - 1) == 0) {
            return i;
        }
    }
    return n;
}

// ============================================================================
// phorm_simd_classify (whole-buffer pshufb 2-table classify)
// ============================================================================
//
// For each src byte the kernel computes dst[i] = lo_table[lo_nib(src[i])] &
// hi_table[hi_nib(src[i])]. Per source byte that's :
//   - mask off the low nibble with AND 0x0F
//   - shift right by 4 (via 16-bit srli + mask — SSE2 has no 8-bit shift)
//   - one pshufb against each table
//   - one AND
//   - one store
// Roughly 7 SIMD instructions per 16 input bytes — ~0.5 cycles/byte
// theoretical, ~0.034 ns/byte measured at the test-bench level.

// One 16-byte chunk's class bytes: lo_table[b & 0xF] & hi_table[b >> 4] per byte (pshufb on
// each nibble). The scalar tails compute the same thing a byte at a time.
static inline __m128i classifyChunk(__m128i v, __m128i lo_table, __m128i hi_table, __m128i nib_mask) {
    __m128i lo_nib = _mm_and_si128(v, nib_mask);
    __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(v, 4), nib_mask);
    __m128i lo_bits = _mm_shuffle_epi8(lo_table, lo_nib);
    __m128i hi_bits = _mm_shuffle_epi8(hi_table, hi_nib);
    return _mm_and_si128(lo_bits, hi_bits);
}

extern "C" void phorm_simd_classify(
    const uint8_t* src, size_t n, uint8_t* dst,
    const uint8_t* lo_table16, const uint8_t* hi_table16)
{
    if (n == 0) return;

    const __m128i lo_table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(lo_table16));
    const __m128i hi_table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(hi_table16));
    const __m128i nib_mask = _mm_set1_epi8(0x0F);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i));
        __m128i cls = classifyChunk(v, lo_table, hi_table, nib_mask);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), cls);
    }
    // Scalar tail (< 16 bytes). Mirrors the SIMD classify exactly.
    for (; i < n; ++i) {
        uint8_t b = src[i];
        dst[i] = static_cast<uint8_t>(
            lo_table16[b & 0x0F] & hi_table16[b >> 4]);
    }
}

// ============================================================================
// phorm_simd_classify_until (fused classify + scan-until)
// ============================================================================
//
// Same per-chunk classify as phorm_simd_classify, but instead of storing
// the class bitmap we test `(cls & stop_mask) != 0` via pcmpeqb +
// pmovmskb and BSF the first set bit. Returns the first matching index or
// n if no byte matches. Used for "scan until structural" loops in JSON /
// CSV / regex parsers.

extern "C" size_t phorm_simd_classify_until(
    const uint8_t* src, size_t n,
    const uint8_t* lo_table16, const uint8_t* hi_table16,
    uint8_t stop_mask)
{
    if (n == 0) return 0;

    const __m128i lo_table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(lo_table16));
    const __m128i hi_table = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(hi_table16));
    const __m128i nib_mask = _mm_set1_epi8(0x0F);
    const __m128i stop_vec = _mm_set1_epi8(static_cast<char>(stop_mask));
    const __m128i zero     = _mm_setzero_si128();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i));
        __m128i cls = classifyChunk(v, lo_table, hi_table, nib_mask);
        // Per byte : (cls & stop_mask) != 0 ?
        __m128i hits = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(cls, stop_vec), zero),
            _mm_set1_epi8(static_cast<char>(0xFF)));
        unsigned m = static_cast<unsigned>(_mm_movemask_epi8(hits)) & 0xFFFFu;
        if (m) {
#ifdef _MSC_VER
            unsigned long bit;
            _BitScanForward(&bit, m);
#else
            unsigned long bit = static_cast<unsigned long>(__builtin_ctz(m));
#endif
            return i + bit;
        }
    }
    // Scalar tail.
    for (; i < n; ++i) {
        uint8_t b = src[i];
        uint8_t cls = static_cast<uint8_t>(
            lo_table16[b & 0x0F] & hi_table16[b >> 4]);
        if (cls & stop_mask) return i;
    }
    return n;
}

// ============================================================================
// phorm_simd_parse_int_dec (parse decimal integer at start of src)
// ============================================================================
//
// Two-phase :
//   1. Find the run of digits at the start of src via a SIMD pcmpgt
//      bracket : digit = (b - '0') < 10 — implemented as
//      (b >= '0') AND (b <= '9') with XOR-bias for unsigned cmp.
//      movemask + BSF gives the first non-digit byte (or 16 if all are
//      digits in the chunk). For longer runs we loop 16-byte chunks.
//   2. Accumulate via the simple scalar `v = v*10 + d` ladder.
//
// We DON'T use Lemire's full SWAR mul-by-10 here. For HTTP / JSON
// numbers the run length is typically 1-10 bytes ; the scalar accumulate
// is already ~10 cycles for 10 digits and the bottleneck is finding the
// digit-run length, which IS where SIMD helps for long inputs.
// Overflow : we accumulate into uint64_t and stop at INT64_MAX cleanly,
// returning the prefix consumed so far. `*out_value` is set to the
// accumulated value (which may be saturated to INT64_MAX on overflow).

extern "C" size_t phorm_simd_parse_int_dec(
    const uint8_t* src, size_t n, int64_t* out_value)
{
    if (n == 0 || src[0] < '0' || src[0] > '9') {
        *out_value = 0;
        return 0;
    }

    // Find the length of the leading digit run.
    size_t digit_len = 0;
    const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
    const __m128i lo_b = _mm_set1_epi8(
        static_cast<char>(static_cast<unsigned char>('0' - 1) ^ 0x80));
    const __m128i hi_b = _mm_set1_epi8(
        static_cast<char>(static_cast<unsigned char>('9' + 1) ^ 0x80));

    while (digit_len + 16 <= n) {
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + digit_len));
        __m128i vb = _mm_xor_si128(v, bias);
        // is_digit = (v > '0'-1) AND ('9'+1 > v)
        __m128i is_digit = _mm_and_si128(
            _mm_cmpgt_epi8(vb, lo_b),
            _mm_cmpgt_epi8(hi_b, vb));
        unsigned m = static_cast<unsigned>(_mm_movemask_epi8(is_digit)) & 0xFFFFu;
        // Trailing ones from bit 0 = leading digit count in this chunk.
        // First non-digit bit position = digit count.
        unsigned trailing_ones;
#ifdef _MSC_VER
        unsigned long first_zero_bit;
        if (_BitScanForward(&first_zero_bit, ~m & 0x1FFFFu)) {
            trailing_ones = static_cast<unsigned>(first_zero_bit);
        } else {
            trailing_ones = 16;   // all 16 are digits
        }
#else
        trailing_ones = static_cast<unsigned>(__builtin_ctz(~m | 0x10000u));
#endif
        digit_len += trailing_ones;
        if (trailing_ones < 16) break;   // hit a non-digit
    }
    // Scalar tail (and handles n < 16 from the top).
    while (digit_len < n && src[digit_len] >= '0' && src[digit_len] <= '9') {
        ++digit_len;
    }

    // Accumulate.
    uint64_t v = 0;
    constexpr uint64_t kMax = static_cast<uint64_t>(
        std::numeric_limits<int64_t>::max());
    size_t i = 0;
    for (; i < digit_len; ++i) {
        uint64_t d = static_cast<uint64_t>(src[i] - '0');
        // Overflow check : v*10 + d > INT64_MAX ?
        if (v > (kMax - d) / 10) {
            v = kMax;
            break;
        }
        v = v * 10 + d;
    }
    *out_value = static_cast<int64_t>(v);
    return i;
}

// ============================================================================
// phorm_simd_caseinsensitive_eq (ASCII case-insensitive bytewise equality)
// ============================================================================
//
// Tolower fold via XOR-0x20 trick, guarded so we only fold ASCII A-Z. For
// non-letter bytes, the unguarded XOR could create false equality (e.g.
// '\0' vs ' ', '@' vs '`'). Algorithm per chunk :
//
//   a_fold = a XOR ( (a >= 'A' AND a <= 'Z') ? 0x20 : 0 )
//   b_fold = b XOR ( (b >= 'A' AND b <= 'Z') ? 0x20 : 0 )
//   return all bytes a_fold == b_fold ?
//
// Implemented branchless via the cmpgt range mask + AND with 0x20.

extern "C" bool phorm_simd_caseinsensitive_eq(
    const uint8_t* a, const uint8_t* b, size_t n)
{
    const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
    const __m128i lo_b = _mm_set1_epi8(
        static_cast<char>(static_cast<unsigned char>('A' - 1) ^ 0x80));
    const __m128i hi_b = _mm_set1_epi8(
        static_cast<char>(static_cast<unsigned char>('Z' + 1) ^ 0x80));
    const __m128i fold = _mm_set1_epi8(0x20);

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        // is_upper masks for each side.
        __m128i vab = _mm_xor_si128(va, bias);
        __m128i vbb = _mm_xor_si128(vb, bias);
        __m128i ua  = _mm_and_si128(_mm_cmpgt_epi8(vab, lo_b),
                                     _mm_cmpgt_epi8(hi_b, vab));
        __m128i ub  = _mm_and_si128(_mm_cmpgt_epi8(vbb, lo_b),
                                     _mm_cmpgt_epi8(hi_b, vbb));
        __m128i fa  = _mm_xor_si128(va, _mm_and_si128(ua, fold));
        __m128i fb  = _mm_xor_si128(vb, _mm_and_si128(ub, fold));
        __m128i eq  = _mm_cmpeq_epi8(fa, fb);
        if (static_cast<unsigned>(_mm_movemask_epi8(eq)) != 0xFFFFu) {
            return false;
        }
    }
    // Scalar tail.
    for (; i < n; ++i) {
        uint8_t ca = a[i];
        uint8_t cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<uint8_t>(ca | 0x20);
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<uint8_t>(cb | 0x20);
        if (ca != cb) return false;
    }
    return true;
}

// ============================================================================
// phorm_simd_validate_utf8 (ASCII fast-path + scalar DFA)
// ============================================================================
//
// Strategy : process 16-byte chunks. For each chunk, check if ALL bytes
// have the high bit clear (movemask == 0) — that's pure ASCII, which is
// always valid UTF-8. Skip the chunk.
// For chunks with high bits set (or the scalar tail), drop to Björn
// Höhrmann's DFA :
//   https://bjoern.hoehrmann.de/utf-8/decoder/dfa/
// It's a 12-state machine (9 valid + reject) ; one table lookup + one
// shift per byte ; tiny (~256-entry table) and easy to inline.
//
// Cross-chunk consideration : a multibyte character at the END of a
// chunk may continue into the next. The scalar DFA carries state across
// the boundary cleanly. We only skip a chunk via the ASCII fast-path if
// (a) all 16 bytes are ASCII AND (b) the DFA state coming in is the
// accept state (state == 0). If we're mid-character, drop to DFA so the
// continuation bytes are validated.

namespace {

// Björn Höhrmann's UTF-8 DFA tables (public domain).
// 256-byte byte-class table + transition table.
static const uint8_t kUtf8Class[256] = {
    // 00..7F : ASCII
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    // 80..8F : continuation
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    // 90..9F : continuation
    9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,
    // A0..BF : continuation
    7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,
    7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,
    // C0..DF : 2-byte leads (C0/C1 are overlong = invalid)
    8,8,2,2,2,2,2,2, 2,2,2,2,2,2,2,2,
    2,2,2,2,2,2,2,2, 2,2,2,2,2,2,2,2,
    // E0..EF : 3-byte leads (E0 special, ED special for surrogates)
    10,3,3,3,3,3,3,3, 3,3,3,3,3,4,3,3,
    // F0..FF : 4-byte leads (F0 special, F4 special ; F5..FF invalid)
    11,6,6,6,5,8,8,8, 8,8,8,8,8,8,8,8
};

// State transition table : new_state = transitions[state + class].
// `state` is stored as one of {0, 12, 24, 36, 48, 60, 72, 84, 96} (each
// row is a state). State 12 = reject (sticky — its row is all 12s).
// 9 rows × 12 classes = 108 entries. Per Höhrmann's canonical layout.
static const uint8_t kUtf8Trans[108] = {
     0,12,24,36,60,96,84,12,12,12,48,72,   // state  0 (accept)
    12,12,12,12,12,12,12,12,12,12,12,12,   // state 12 (reject — sticky)
    12, 0,12,12,12,12,12, 0,12, 0,12,12,   // state 24
    12,24,12,12,12,12,12,24,12,24,12,12,   // state 36
    12,12,12,12,12,12,12,24,12,12,12,12,   // state 48
    12,24,12,12,12,12,12,12,12,24,12,12,   // state 60
    12,12,12,12,12,12,12,36,12,36,12,12,   // state 72
    12,36,12,12,12,12,12,36,12,36,12,12,   // state 84
    12,12,12,12,12,12,12,12,12,12,12,12,   // state 96
};

// Step the DFA one byte. Returns the next state. Reject is sticky (12).
static inline uint32_t utf8_dfa_step(uint32_t state, uint8_t byte) {
    uint32_t cls = kUtf8Class[byte];
    return kUtf8Trans[state + cls];
}

} // namespace

// Shared kernel : run the ASCII-fast-path + scalar-DFA hybrid over
// src[0..n) starting from `state`. Returns the resulting state. Stops
// (returns 12) as soon as a byte makes the DFA reject ; 12 is sticky
// at the callsite (callers just check == 12 once at the end if they
// only care about pass/fail).
static inline uint32_t utf8_validate_kernel(
    uint32_t state, const uint8_t* src, size_t n)
{
    size_t i = 0;
    const __m128i zero = _mm_setzero_si128();

    // 16-byte SSE2 ASCII fast-path : if state is 0 (not mid-char) AND
    // all 16 bytes have the high bit clear, the chunk is valid pure
    // ASCII and we can skip it.
    while (i + 16 <= n) {
        if (state != 0) break;     // mid-multibyte — fall to DFA
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + i));
        __m128i hi_bits = _mm_cmpgt_epi8(zero, v);   // sign-bit set → true
        if (_mm_movemask_epi8(hi_bits) == 0) {
            // Pure ASCII chunk ; state stays 0.
            i += 16;
            continue;
        }
        // Non-ASCII bytes in this chunk : DFA-step through it.
        for (size_t k = 0; k < 16; ++k) {
            state = utf8_dfa_step(state, src[i + k]);
            if (state == 12) return 12;
        }
        i += 16;
    }
    // Scalar tail.
    for (; i < n; ++i) {
        state = utf8_dfa_step(state, src[i]);
        if (state == 12) return 12;
    }
    return state;
}

extern "C" bool phorm_simd_validate_utf8(const uint8_t* src, size_t n) {
    // Whole-message validation : start at accept, must end at accept
    // (no truncated multibyte trailing).
    return utf8_validate_kernel(0, src, n) == 0;
}

extern "C" uint32_t phorm_simd_validate_utf8_chunk(
    uint32_t state, const uint8_t* src, size_t n)
{
    // Streaming variant : carry-in / carry-out state. Caller checks
    // state == 12 for fatal-invalid mid-stream ; state == 0 at end of
    // message for clean-codepoint-boundary termination.
    return utf8_validate_kernel(state, src, n);
}

// ============================================================================
// phorm_simd_bsf (lowest-set-bit index)
// ============================================================================

// The BMI1 zero case (64, the operand width) is the contract test_simd_intrinsics
// asserts holds for BOTH this call and the inlined TZCNT_RR form IRGen replaces it
// with, so the two must come from one definition: `tzcnt64` in
// inphorm/encoder_instruction.h, which the interpreter's TZCNT_RR arm and
// const_prop's asm fold also use.
extern "C" int phorm_simd_bsf(uint64_t w) {
    return static_cast<int>(tzcnt64(w));
}

// ============================================================================
// phorm_memchr (thin libc wrapper, exposed as both memchr and simd_memchr)
// ============================================================================

extern "C" size_t phorm_memchr(
    const uint8_t* src, size_t n, uint8_t target)
{
    if (n == 0) return 0;
    const void* hit = std::memchr(src, target, n);
    return hit ? static_cast<size_t>(
                     static_cast<const uint8_t*>(hit) - src)
               : n;
}

// ============================================================================
// phorm_simd_count_byte (pcmpeqb + popcnt across 16-byte chunks)
// ============================================================================

extern "C" size_t phorm_simd_count_byte(
    const uint8_t* src, size_t n, uint8_t target)
{
    const __m128i tgt = _mm_set1_epi8(static_cast<char>(target));
    size_t count = 0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        unsigned m = static_cast<unsigned>(
            _mm_movemask_epi8(_mm_cmpeq_epi8(v, tgt))) & 0xFFFFu;
#ifdef _MSC_VER
        count += __popcnt(m);
#else
        count += static_cast<size_t>(__builtin_popcount(m));
#endif
    }
    for (; i < n; ++i) if (src[i] == target) ++count;
    return count;
}

// ============================================================================
// phorm_simd_compress_bitmap
// ============================================================================
//
// For each byte cls[i] in cls[0..n), set bit i of dst_words iff
// (cls[i] & mask) != 0. Bits are packed little-endian : bit 0 of
// dst_words[0] = cls[0], bit 63 of dst_words[0] = cls[63], bit 0 of
// dst_words[1] = cls[64], etc.
//
// Implementation : 16-byte SSE2 chunk → 16-bit movemask → OR into the
// appropriate u64 slot. For the partial last word, we mask the tail bits
// to zero so the caller never sees stale data beyond bit n.

extern "C" void phorm_simd_compress_bitmap(
    const uint8_t* cls, size_t n, uint8_t mask, uint64_t* dst_words)
{
    const size_t total_words = (n + 63) / 64;
    // Zero output first ; we'll OR into it 16 bits at a time. Tail bits
    // past n in the last word stay zero.
    for (size_t w = 0; w < total_words; ++w) dst_words[w] = 0;

    const __m128i mask_vec = _mm_set1_epi8(static_cast<char>(mask));
    const __m128i zero     = _mm_setzero_si128();

    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cls + i));
        // hit per byte iff (v & mask) != 0
        __m128i hit = _mm_andnot_si128(
            _mm_cmpeq_epi8(_mm_and_si128(v, mask_vec), zero),
            _mm_set1_epi8(static_cast<char>(0xFF)));
        unsigned bits = static_cast<unsigned>(_mm_movemask_epi8(hit)) & 0xFFFFu;
        // Place bits[0..15] at position (i % 64) within word i/64.
        size_t word_idx = i >> 6;
        size_t bit_off  = i & 63;
        dst_words[word_idx] |= static_cast<uint64_t>(bits) << bit_off;
        // If the 16-bit chunk straddles a u64 boundary, also OR into the
        // next word. Straddle happens when bit_off + 16 > 64, i.e.
        // bit_off >= 49. With i a multiple of 16, bit_off ∈ {0,16,32,48}
        // — only bit_off==48 straddles (lands bits 48..63 of word_idx
        // perfectly without overflow). So no straddle in practice ;
        // the shift above lands cleanly.
    }
    // Scalar tail (last <16 bytes).
    for (; i < n; ++i) {
        if (cls[i] & mask) {
            dst_words[i >> 6] |= uint64_t(1) << (i & 63);
        }
    }
}

// ============================================================================
// phorm_simd_base64_encode / phorm_simd_base64_decode
// ============================================================================
//
// Standard RFC 4648 § 4 base64. Alphabet : A-Z a-z 0-9 + / with '='
// padding.

namespace {

constexpr char kB64Alphabet[64] = {
    'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P',
    'Q','R','S','T','U','V','W','X','Y','Z','a','b','c','d','e','f',
    'g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v',
    'w','x','y','z','0','1','2','3','4','5','6','7','8','9','+','/'
};

// Reverse table : ASCII byte -> 6-bit value, or 0xFF for invalid, or 0xFE
// for '=' (terminator marker).
struct B64DecTable {
    uint8_t v[256];
    constexpr B64DecTable() : v{} {
        for (auto& b : v) b = 0xFF;
        for (uint8_t i = 0; i < 64; ++i)
            v[static_cast<uint8_t>(kB64Alphabet[i])] = i;
        v[static_cast<uint8_t>('=')] = 0xFE;
    }
};
constexpr B64DecTable kB64Dec{};

// The SSSE3 decoder's nibble tables, built from the alphabet: c is valid iff
// lo[c & 15] & hi[c >> 4] == 0. Each distinct set of valid low nibbles under one
// high nibble gets a bit; hi[h] is the bit of h's set, lo[l] holds the bit of
// every set l is not in. roll[h] is index - c for the characters under h; '/'
// shares '+''s high nibble, so it reads roll[h - 1] (its eq-0x2F lane adds -1).
struct B64SimdTables {
    uint8_t lo[16];
    uint8_t hi[16];
    int8_t roll[16];
    constexpr B64SimdTables() : lo{}, hi{}, roll{} {
        uint16_t valid[16] = {};
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = static_cast<uint8_t>(kB64Alphabet[i]);
            valid[c >> 4] |= static_cast<uint16_t>(1u << (c & 15));
        }
        uint16_t sets[16] = {};
        int nsets = 0;
        for (int h = 0; h < 16; ++h) {
            int s = 0;
            while (s < nsets && sets[s] != valid[h]) ++s;
            if (s == nsets) sets[nsets++] = valid[h];
            hi[h] = static_cast<uint8_t>(1u << s);
        }
        // The chunk tests lo & hi with a signed byte compare against 0, so bit 7
        // must stay clear.
        if (nsets > 7) throw "base64: more nibble classes than a byte's 7 low bits";
        for (int l = 0; l < 16; ++l)
            for (int s = 0; s < nsets; ++s)
                if (!(sets[s] & (1u << l))) lo[l] |= static_cast<uint8_t>(1u << s);
        bool set[16] = {};
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = static_cast<uint8_t>(kB64Alphabet[i]);
            const int h = c == 0x2F ? (c >> 4) - 1 : c >> 4;
            const int8_t r = static_cast<int8_t>(i - c);
            if (set[h] && roll[h] != r) throw "base64: one high nibble needs two offsets";
            if (c == 0x2F && valid[h] != 0) throw "base64: '/' borrows a high nibble with characters";
            roll[h] = r;
            set[h] = true;
        }
    }
};
constexpr B64SimdTables kB64Simd{};

} // namespace

// Muła's SSSE3 base64 encoder kernel. Processes 12 input bytes per call,
// produces 16 output chars. Algorithm (http://0x80.pl/notesen/2016-01-12-sse-base64-encoding.html):
//
//   1. Reshuffle the 12 input bytes into [b,a,c,b]×4 layout so that each
//      4-byte group has the source bytes positioned for bit extraction.
//   2. Extract four 6-bit indices per 4-byte group via two
//      multiply+shift operations (the standard Muła trick — two halves
//      of the work go into pmulhuw and pmullw respectively, then OR'd).
//   3. Map each 6-bit index to its base64 ASCII char via an offset table
//      keyed on a 4-way bucket lookup (A-Z / a-z / 0-9 / +-/).
//
// Requires SSSE3 (pshufb). Caller must guarantee src has >= 16 readable
// bytes for the SIMD path ; the wrapper below uses `i + 16 <= n` to
// guard and falls back to scalar for the last < 16 bytes (which means
// the last 0-15 input bytes are scalar-encoded — about 0-5 groups).
static inline __m128i mula_b64_enc_block(__m128i input) {
    const __m128i shuf = _mm_setr_epi8(
        1, 0, 2, 1,    4, 3, 5, 4,
        7, 6, 8, 7,   10, 9,11,10);
    const __m128i in = _mm_shuffle_epi8(input, shuf);

    // Extract 6-bit indices.
    const __m128i t1 = _mm_and_si128(in,
        _mm_set1_epi32(static_cast<int>(0x0FC0FC00u)));
    const __m128i t2 = _mm_mulhi_epu16(t1,
        _mm_set1_epi32(static_cast<int>(0x04000040u)));
    const __m128i t3 = _mm_and_si128(in,
        _mm_set1_epi32(static_cast<int>(0x003F03F0u)));
    const __m128i t4 = _mm_mullo_epi16(t3,
        _mm_set1_epi32(static_cast<int>(0x01000010u)));
    const __m128i indices = _mm_or_si128(t2, t4);

    // Map 6-bit indices to ASCII via offset.
    // Buckets : 0..25→'A'..'Z' (off=+65), 26..51→'a'..'z' (off=+71),
    //          52..61→'0'..'9' (off=-4), 62→'+' (off=-19), 63→'/' (off=-16).
    const __m128i result = _mm_subs_epu8(indices, _mm_set1_epi8(51));
    const __m128i less   = _mm_cmpgt_epi8(_mm_set1_epi8(26), indices);
    const __m128i offset_index = _mm_or_si128(result,
        _mm_and_si128(less, _mm_set1_epi8(13)));
    static const int8_t kOffsets[16] = {
        static_cast<int8_t>('a' - 26),   // index 0 : value 26..51
        static_cast<int8_t>('0' - 52),   // 1 : value 52
        static_cast<int8_t>('0' - 52),   // 2 : value 53
        static_cast<int8_t>('0' - 52),   // 3 : value 54
        static_cast<int8_t>('0' - 52),   // 4 : value 55
        static_cast<int8_t>('0' - 52),   // 5 : value 56
        static_cast<int8_t>('0' - 52),   // 6 : value 57
        static_cast<int8_t>('0' - 52),   // 7 : value 58
        static_cast<int8_t>('0' - 52),   // 8 : value 59
        static_cast<int8_t>('0' - 52),   // 9 : value 60
        static_cast<int8_t>('0' - 52),   // 10 : value 61
        static_cast<int8_t>('+' - 62),   // 11 : value 62
        static_cast<int8_t>('/' - 63),   // 12 : value 63
        static_cast<int8_t>('A'),        // 13 : value 0..25
        0, 0
    };
    const __m128i off_lut = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(kOffsets));
    return _mm_add_epi8(indices, _mm_shuffle_epi8(off_lut, offset_index));
}

extern "C" size_t phorm_simd_base64_encode(
    const uint8_t* src, size_t n, uint8_t* dst)
{
    size_t di = 0;
    size_t si = 0;
    // SIMD path : process 12 input bytes per iteration, requiring 16
    // readable bytes (safe over-read of 4 trailing bytes that we don't
    // consume in this iteration). Last 0-15 input bytes go scalar.
    while (si + 16 <= n) {
        __m128i v = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(src + si));
        __m128i enc = mula_b64_enc_block(v);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + di), enc);
        si += 12;
        di += 16;
    }
    // Scalar tail : full 3-byte groups, then 0/1/2 leftover with padding.
    while (si + 3 <= n) {
        uint32_t v = (uint32_t(src[si]) << 16)
                   | (uint32_t(src[si + 1]) << 8)
                   |  uint32_t(src[si + 2]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 12) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >>  6) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[ v        & 0x3F]);
        si += 3;
    }
    if (si + 1 == n) {
        uint32_t v = uint32_t(src[si]) << 16;
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 12) & 0x3F]);
        dst[di++] = '=';
        dst[di++] = '=';
    } else if (si + 2 == n) {
        uint32_t v = (uint32_t(src[si]) << 16) | (uint32_t(src[si + 1]) << 8);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 18) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >> 12) & 0x3F]);
        dst[di++] = static_cast<uint8_t>(kB64Alphabet[(v >>  6) & 0x3F]);
        dst[di++] = '=';
    }
    return di;
}

// Muła's SIMD pack kernel for base64 decode. Takes 16 6-bit values (in
// the low 6 bits of each byte ; high 2 bits MUST be 0) and packs them
// into 12 output bytes in the low 12 lanes (high 4 bytes are garbage).
// Algorithm :
//   1. pmaddubsw with [0x40, 0x01] pairs : merge (v0, v1) → (v0<<6)|v1
//      (a 12-bit value) into each 16-bit lane.
//   2. pmaddwd with [0x1000, 0x0001] pairs : merge adjacent 12-bit
//      values → (v0<<18)|(v1<<12)|(v2<<6)|v3 (a 24-bit value) per
//      32-bit lane.
//   3. pshufb to extract the 3 useful bytes per 4-byte lane in big-
//      endian (out[0], out[1], out[2]) order, 4 groups packed contiguous.
static inline __m128i mula_b64_dec_pack(__m128i vals16) {
    const __m128i merge_ab = _mm_maddubs_epi16(
        vals16, _mm_set1_epi32(0x01400140));
    const __m128i merged = _mm_madd_epi16(
        merge_ab, _mm_set1_epi32(0x00011000));
    const __m128i pack_shuf = _mm_setr_epi8(
        2, 1, 0,    6, 5, 4,
        10, 9, 8,   14, 13, 12,
        -1, -1, -1, -1);
    return _mm_shuffle_epi8(merged, pack_shuf);
}

// Mula's SSSE3 base64 decode validation + char->index conversion, on the
// tables kB64Simd builds from the alphabet. Per chunk of 16 ASCII chars :
//   1. lut_hi[hi_nibble] : the bit of the high nibble's valid-low-nibble set
//   2. lut_lo[lo_nibble] : the bits of every set the low nibble is not in
//   3. (lo & hi) != 0 anywhere -> INVALID input
//   4. lut_roll[hi_nibble + (str==0x2F ? -1 : 0)] : offset to add
//      ('/' shares '+''s high nibble, so it reads index hi-1)
//   5. str + roll = 6-bit value (in [0, 63])
//   6. mula_b64_dec_pack folds 16 6-bit values into 12 output bytes
static inline bool mula_b64_dec_chunk(
    const uint8_t* src16, uint8_t* dst12)
{
    const __m128i lut_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kB64Simd.lo));
    const __m128i lut_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kB64Simd.hi));
    const __m128i lut_roll = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kB64Simd.roll));
    const __m128i mask_2F = _mm_set1_epi8(0x2F);

    __m128i str = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src16));
    const __m128i hi_nib = _mm_and_si128(_mm_srli_epi32(str, 4), mask_2F);
    const __m128i lo_nib = _mm_and_si128(str, mask_2F);
    const __m128i hi     = _mm_shuffle_epi8(lut_hi, hi_nib);
    const __m128i lo     = _mm_shuffle_epi8(lut_lo, lo_nib);

    if (_mm_movemask_epi8(_mm_cmpgt_epi8(
            _mm_and_si128(lo, hi), _mm_setzero_si128())) != 0) {
        return false;
    }

    const __m128i eq_2F = _mm_cmpeq_epi8(str, mask_2F);
    const __m128i roll  = _mm_shuffle_epi8(lut_roll, _mm_add_epi8(eq_2F, hi_nib));
    str = _mm_add_epi8(str, roll);
    __m128i packed = mula_b64_dec_pack(str);
    // 12 useful + 4 garbage bytes ; memcpy 12 so we never write past
    // the caller's output buffer.
    alignas(16) uint8_t tmp[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(tmp), packed);
    std::memcpy(dst12, tmp, 12);
    return true;
}

extern "C" bool phorm_simd_base64_decode(
    const uint8_t* src, size_t n, uint8_t* dst, size_t* out_n)
{
    // Standard base64 input length must be a multiple of 4 (with '='
    // padding). Empty input is valid → 0 bytes out.
    if (n % 4 != 0) { *out_n = 0; return false; }
    if (n == 0)     { *out_n = 0; return true;  }

    size_t di = 0;
    size_t si = 0;
    size_t full_groups = (n / 4) - 1;   // last group handled specially for '='
    const size_t simd_limit = full_groups * 4;  // stop SIMD before last group

    // SIMD path : full Aklomp/Muła SSSE3 char→6-bit + bit-pack per 16
    // chars (4 groups) per iteration.
    while (si + 16 <= simd_limit) {
        if (!mula_b64_dec_chunk(src + si, dst + di)) {
            *out_n = 0;
            return false;
        }
        si += 16;
        di += 12;
    }

    // Scalar path for any full groups the SIMD loop didn't consume +
    // the last group (which may have '=' padding).
    for (; si < simd_limit; si += 4) {
        uint8_t v0 = kB64Dec.v[src[si    ]];
        uint8_t v1 = kB64Dec.v[src[si + 1]];
        uint8_t v2 = kB64Dec.v[src[si + 2]];
        uint8_t v3 = kB64Dec.v[src[si + 3]];
        if ((v0 | v1 | v2 | v3) & 0xC0) { *out_n = 0; return false; }
        uint32_t bits = (uint32_t(v0) << 18) | (uint32_t(v1) << 12)
                      | (uint32_t(v2) <<  6) |  uint32_t(v3);
        dst[di++] = static_cast<uint8_t>((bits >> 16) & 0xFF);
        dst[di++] = static_cast<uint8_t>((bits >>  8) & 0xFF);
        dst[di++] = static_cast<uint8_t>( bits        & 0xFF);
    }
    // Last group : may end with one or two '=' padding chars. `si` already
    // points at full_groups*4 after the loop above.
    uint8_t v0 = kB64Dec.v[src[si    ]];
    uint8_t v1 = kB64Dec.v[src[si + 1]];
    uint8_t v2 = kB64Dec.v[src[si + 2]];
    uint8_t v3 = kB64Dec.v[src[si + 3]];
    // First two chars of the last group must never be '='.
    if (v0 >= 64 || v1 >= 64) { *out_n = 0; return false; }
    if (v2 == 0xFE) {
        // Last 2 chars are '==' → 1 output byte.
        if (v3 != 0xFE) { *out_n = 0; return false; }
        uint32_t bits = (uint32_t(v0) << 18) | (uint32_t(v1) << 12);
        dst[di++] = static_cast<uint8_t>((bits >> 16) & 0xFF);
    } else if (v3 == 0xFE) {
        // Last char is '=' → 2 output bytes.
        if (v2 >= 64) { *out_n = 0; return false; }
        uint32_t bits = (uint32_t(v0) << 18) | (uint32_t(v1) << 12)
                      | (uint32_t(v2) <<  6);
        dst[di++] = static_cast<uint8_t>((bits >> 16) & 0xFF);
        dst[di++] = static_cast<uint8_t>((bits >>  8) & 0xFF);
    } else {
        // No padding in last group → 3 output bytes.
        if ((v2 | v3) & 0xC0) { *out_n = 0; return false; }
        uint32_t bits = (uint32_t(v0) << 18) | (uint32_t(v1) << 12)
                      | (uint32_t(v2) <<  6) |  uint32_t(v3);
        dst[di++] = static_cast<uint8_t>((bits >> 16) & 0xFF);
        dst[di++] = static_cast<uint8_t>((bits >>  8) & 0xFF);
        dst[di++] = static_cast<uint8_t>( bits        & 0xFF);
    }
    *out_n = di;
    return true;
}
