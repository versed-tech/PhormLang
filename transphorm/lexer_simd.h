#pragma once

// SSE2 character-class scan helpers for the lexer. Per-helper 16-byte loop
// with a scalar tail for the last n%16 bytes. SSE2 is x64-mandatory ; no
// /arch: flag change or runtime dispatch required.
//
// Why per-helper SSE2 loops instead of a single pshufb classifier:
//   The classic simdjson (lo_table[lo] AND hi_table[hi]) trick yields the
//   right class membership ONLY when each class is a clean cross-product of
//   nibble ranges. The ident_continue class is not — '_' (0x5F) collides
//   with the (alpha) hi=5 row used by P..Z, so naive bit-packing leaks an
//   alpha bit onto '_'. Fixing that requires extra masking that erases the
//   instruction-count win. The per-helper form below uses 3-4 SSE2 range
//   checks (XOR-bias + signed cmpgt) plus an OR, which is competitive on
//   16-byte chunks and stays correct on every byte.
//
// EOF / page-crossing safety:
//   Each helper takes the scalar path when n < 16 and bounds the SIMD loop
//   with `i + 16 <= n`, so we never read past p[n-1]. The caller is
//   responsible for n being correct.

#include <cstddef>
#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__) || defined(__SSE2__)
  #define LEXSIMD_X64 1
  #include <emmintrin.h>      // SSE2
  #include <tmmintrin.h>      // SSSE3 (pshufb)
  #ifdef _MSC_VER
    #include <intrin.h>
  #endif
#else
  #define LEXSIMD_X64 0
#endif

namespace lexsimd {

// ============================================================================
// Scalar reference predicates — also used as the n<16 tail and as the
// non-x64 fallback. Kept ASCII-only and locale-free (no <cctype>).
// ============================================================================
namespace scalar {

inline bool is_ident_continue(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z')
        || (c >= 'a' && c <= 'z') || c == '_';
}
inline bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
inline bool is_hex_digit(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f');
}
inline bool is_alnum(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
inline bool is_ws_not_nl(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r';
}
inline bool is_string_break(unsigned char c) {
    return c == '"' || c == '\\' || c == '\n';
}

// The first index at or after `i` (below `n`) whose byte fails `in_class`, or `n`.
template <typename InClass>
inline size_t scan_while(const char* p, size_t i, size_t n, InClass in_class) {
    while (i < n && in_class(static_cast<unsigned char>(p[i]))) ++i;
    return i;
}

// One byte's class bits in streaming_classify's layout.
inline uint8_t classify_byte(unsigned char c) {
    if (c >= '0' && c <= '9')          return 0x01;
    if (c >= 'A' && c <= 'O')          return 0x02;
    if (c >= 'P' && c <= 'Z')          return 0x04;
    if (c == '_')                      return 0x08;
    if (c >= 'a' && c <= 'o')          return 0x10;
    if (c >= 'p' && c <= 'z')          return 0x20;
    if (c == ' ' || c == '\t' || c == '\r') return 0x40;
    if (c == '\n')                     return 0x80;
    return 0;
}

} // namespace scalar

#if LEXSIMD_X64

// First 0-bit position in low 16 bits of `match_mask`. Returns 16 if all set.
static inline unsigned first_unmatched(unsigned match_mask) {
    unsigned bad = (~match_mask) & 0xFFFFu;
    if (!bad) return 16;
#ifdef _MSC_VER
    unsigned long b;
    _BitScanForward(&b, bad);
    return static_cast<unsigned>(b);
#else
    return static_cast<unsigned>(__builtin_ctz(bad));
#endif
}

// Unsigned-byte range test [lo, hi] via XOR-0x80 bias + signed cmpgt.
// lo must be >= 1 (uses lo-1 internally; '0'..'z' all safe).
static inline __m128i in_range_u8(__m128i v, unsigned char lo, unsigned char hi) {
    const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
    __m128i vb = _mm_xor_si128(v, bias);
    __m128i lo_b = _mm_set1_epi8(static_cast<char>(
        static_cast<unsigned char>(lo - 1) ^ 0x80));
    __m128i hi_b = _mm_set1_epi8(static_cast<char>(
        static_cast<unsigned char>(hi + 1) ^ 0x80));
    return _mm_and_si128(_mm_cmpgt_epi8(vb, lo_b), _mm_cmpgt_epi8(hi_b, vb));
}

// The 16-bit movemask of a byte-compare result.
static inline unsigned mask16(__m128i v) {
    return static_cast<unsigned>(_mm_movemask_epi8(v));
}

// Advance `i` 16 bytes at a time while 16 remain and every byte is in class: `match16(v)`
// is the mask of the in-class bytes of the chunk `v`. True with `i` at the first byte out
// of class; false with `i` at the remainder the caller's scalar test finishes (never
// reading past p[n-1]).
template <typename Match16>
static inline bool scan16(const char* p, size_t n, size_t& i, Match16 match16) {
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        unsigned z = first_unmatched(match16(v));
        if (z != 16) { i += z; return true; }
    }
    return false;
}

#endif // LEXSIMD_X64

// ============================================================================
// Public scan API. Each scan_X returns the first index in [0, n) NOT in class
// X, or n if all bytes belong. scan_until_X returns the first index in class X,
// or n if none.
// ============================================================================

// V1 — SSE2 range tests. The production helper used by Lexer::measureIdentifierLength.
// 3 in_range_u8 (3 XOR-bias loads + 6 cmpgt + 3 AND) + 1 cmpeq + 3 OR + movemask.
inline size_t scan_ident_continue(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    const __m128i us = _mm_set1_epi8('_');
    if (scan16(p, n, i, [us](__m128i v) {
            __m128i d = in_range_u8(v, '0', '9');
            __m128i u = in_range_u8(v, 'A', 'Z');
            __m128i l = in_range_u8(v, 'a', 'z');
            __m128i e = _mm_cmpeq_epi8(v, us);
            return mask16(_mm_or_si128(_mm_or_si128(d, u), _mm_or_si128(l, e)));
        })) {
        return i;
    }
#endif
    return scalar::scan_while(p, i, n, scalar::is_ident_continue);
}

#if LEXSIMD_X64
// ============================================================================
// Alternative pshufb-based scan_ident_continue implementations (A/B benchmark
// targets, not used by the production lexer). The production helper above
// stays SSE2-only ; these add an SSSE3 dependency for benchmarking.
// ============================================================================

// V2 — Single-bit 2-table pshufb classifier + supplementary cmpeq mask for the
// 11 ASCII gap bytes the naive classifier accepts as false positives.
//
// Naive single-bit classifier:
//   lo_table[L] bit = 1 iff some byte in [A-Za-z0-9_] has lo nibble L.
//   hi_table[H] bit = 1 iff some byte in [A-Za-z0-9_] has hi nibble H.
//   Both nibble tables saturate at all-bits-set for lo and hi∈{3,4,5,6,7}.
//   Cross-product false positives: bytes at (hi∈{4,5,6,7}, lo) NOT in the
//   actual class — namely '@' '[' '\\' ']' '^' '`' '{' '|' '}' '~' 0x7F.
// Supplementary mask: classify range 0x40..0x40, 0x5B..0x5E, 0x60..0x60,
// 0x7B..0x7F via in_range_u8 / cmpeq, andnot from the classifier output.
inline size_t scan_ident_continue_v2_pshufb_mask(const char* p, size_t n) {
    size_t i = 0;
    {
        // lo_table all-set across the lo nibbles used by digits + letters + _.
        // The lo positions of accepted bytes: digit→0..9 ; A-O / a-o → 1..F ;
        // P-Z / p-z → 0..A ; _ → F. Union = 0..F (all 16 entries hit).
        const __m128i lo_table = _mm_setr_epi8(
            1,1,1,1,1,1,1,1,  1,1,1,1,1,1,1,1);
        // hi_table: bytes 0x30..0x7F have hi nibbles 3..7. Only those rows
        // can contain class bytes; rows 0,1,2,8..F must be zero so non-ASCII
        // and control/punctuation bytes never match.
        const __m128i hi_table = _mm_setr_epi8(
            0, 0, 0, 1, 1, 1, 1, 1,
            0, 0, 0, 0, 0, 0, 0, 0);
        const __m128i nib_mask = _mm_set1_epi8(0x0F);
        if (scan16(p, n, i, [=](__m128i v) {
            __m128i lo_nib = _mm_and_si128(v, nib_mask);
            // For high nibble we need (v >> 4) & 0x0F. SSE2 has no 8-bit
            // shift ; shift 16-bit then mask.
            __m128i hi_nib = _mm_and_si128(
                _mm_srli_epi16(v, 4), nib_mask);
            __m128i lo_class = _mm_shuffle_epi8(lo_table, lo_nib);
            __m128i hi_class = _mm_shuffle_epi8(hi_table, hi_nib);
            __m128i naive    = _mm_and_si128(lo_class, hi_class);
            // Supplementary false-positive mask. The accepted bytes from the
            // naive classifier that are NOT in [A-Za-z0-9_]:
            //   ':'..'@' 0x3A..0x40        → 7-byte range (digit-row gap +`@`)
            //   '['..'^' 0x5B..0x5E        → 4-byte range
            //   '`'  0x60                  → single byte
            //   '{'..0x7F 0x7B..0x7F       → 5-byte range
            __m128i fp1 = in_range_u8(v, 0x3A, 0x40);
            __m128i fp2 = in_range_u8(v, 0x5B, 0x5E);
            __m128i fp3 = _mm_cmpeq_epi8(v, _mm_set1_epi8('`'));
            __m128i fp4 = in_range_u8(v, 0x7B, 0x7F);
            __m128i fp_any = _mm_or_si128(_mm_or_si128(fp1, fp2),
                                          _mm_or_si128(fp3, fp4));
            // any = naive AND NOT fp_any
            __m128i any = _mm_andnot_si128(fp_any, naive);
            return mask16(_mm_cmpgt_epi8(any, _mm_setzero_si128()));
        })) {
            return i;
        }
    }
    return scalar::scan_while(p, i, n, scalar::is_ident_continue);
}

// V3 — Multi-bit 2-table pshufb classifier. Decompose the class into 6 clean
// rectangular subsets, give each its own bit, OR all bits at end. No
// supplementary mask needed ; the multi-bit packing makes the cross-product
// exactly equal to the class.
//
// Rectangles:
//   R1 digit  : hi=3, lo=0..9     → bit 0
//   R2 A-O    : hi=4, lo=1..F     → bit 1
//   R3 P-Z    : hi=5, lo=0..A     → bit 2
//   R4 _      : hi=5, lo=F        → bit 3
//   R5 a-o    : hi=6, lo=1..F     → bit 4
//   R6 p-z    : hi=7, lo=0..A     → bit 5
//
// Verified by hand: every byte in [A-Za-z0-9_] sets exactly one bit ;
// every byte outside (including '@' '[' '\\' ']' '^' '`' '{'..0x7F and
// all bytes ≥ 0x80) yields zero.
inline size_t scan_ident_continue_v3_pshufb_multibit(const char* p, size_t n) {
    size_t i = 0;
    {
        // Per lo nibble: which rectangles' lo-range covers this lo?
        //   lo 0  : R1(yes) R2(no  1..F) R3(yes 0..A) R4(no F-only) R5(no) R6(yes) → bits 0|2|5
        //   lo 1  : R1 R2 R3 R5 R6                                                 → 0|1|2|4|5
        //   lo 2-6: R1 R2 R3 R5 R6                                                 → 0|1|2|4|5
        //   lo 7-9: R1 R2 R3 R5 R6                                                 → 0|1|2|4|5
        //   lo A  : R2 R3 R5 R6  (R1 ends at 9 ; R3/R6 include A)                  → 1|2|4|5
        //   lo B-E: R2 R5         (R3/R6 end at A)                                 → 1|4
        //   lo F  : R2 R4 R5      (R3 ends at A ; R4 only at F)                    → 1|3|4
        const __m128i lo_table = _mm_setr_epi8(
            /* 0 */ 0x01|0x04|0x20,
            /* 1 */ 0x01|0x02|0x04|0x10|0x20,
            /* 2 */ 0x01|0x02|0x04|0x10|0x20,
            /* 3 */ 0x01|0x02|0x04|0x10|0x20,
            /* 4 */ 0x01|0x02|0x04|0x10|0x20,
            /* 5 */ 0x01|0x02|0x04|0x10|0x20,
            /* 6 */ 0x01|0x02|0x04|0x10|0x20,
            /* 7 */ 0x01|0x02|0x04|0x10|0x20,
            /* 8 */ 0x01|0x02|0x04|0x10|0x20,
            /* 9 */ 0x01|0x02|0x04|0x10|0x20,
            /* A */ 0x02|0x04|0x10|0x20,
            /* B */ 0x02|0x10,
            /* C */ 0x02|0x10,
            /* D */ 0x02|0x10,
            /* E */ 0x02|0x10,
            /* F */ 0x02|0x08|0x10);
        // Per hi nibble: which rectangles' hi-row this is.
        //   hi 0-2 : none
        //   hi 3   : R1                             → bit 0
        //   hi 4   : R2                             → bit 1
        //   hi 5   : R3 (P-Z) ∪ R4 (_)              → bit 2 | bit 3
        //   hi 6   : R5                             → bit 4
        //   hi 7   : R6                             → bit 5
        //   hi 8-F : none (non-ASCII)
        const __m128i hi_table = _mm_setr_epi8(
            0, 0, 0,
            0x01,           // hi=3 → digit
            0x02,           // hi=4 → A-O
            0x04|0x08,      // hi=5 → P-Z | _
            0x10,           // hi=6 → a-o
            0x20,           // hi=7 → p-z
            0, 0, 0, 0, 0, 0, 0, 0);
        const __m128i nib_mask = _mm_set1_epi8(0x0F);
        const __m128i zero     = _mm_setzero_si128();
        if (scan16(p, n, i, [=](__m128i v) {
            __m128i lo_nib = _mm_and_si128(v, nib_mask);
            __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(v, 4), nib_mask);
            __m128i lo_bits = _mm_shuffle_epi8(lo_table, lo_nib);
            __m128i hi_bits = _mm_shuffle_epi8(hi_table, hi_nib);
            __m128i cls = _mm_and_si128(lo_bits, hi_bits);
            // any class bit set → in class.
            __m128i in_class = _mm_cmpeq_epi8(cls, zero);
            // in_class is 0xFF where cls == 0 (NOT in class). We want match
            // mask where in-class bytes are 1. Invert.
            return ~mask16(in_class) & 0xFFFFu;
        })) {
            return i;
        }
    }
    return scalar::scan_while(p, i, n, scalar::is_ident_continue);
}
#endif // LEXSIMD_X64

inline size_t scan_digit(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    if (scan16(p, n, i, [](__m128i v) { return mask16(in_range_u8(v, '0', '9')); })) return i;
#endif
    return scalar::scan_while(p, i, n, scalar::is_digit);
}

inline size_t scan_hex_digit(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    if (scan16(p, n, i, [](__m128i v) {
            __m128i d = in_range_u8(v, '0', '9');
            __m128i u = in_range_u8(v, 'A', 'F');
            __m128i l = in_range_u8(v, 'a', 'f');
            return mask16(_mm_or_si128(d, _mm_or_si128(u, l)));
        })) {
        return i;
    }
#endif
    return scalar::scan_while(p, i, n, scalar::is_hex_digit);
}

inline size_t scan_alnum(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    if (scan16(p, n, i, [](__m128i v) {
            __m128i d = in_range_u8(v, '0', '9');
            __m128i u = in_range_u8(v, 'A', 'Z');
            __m128i l = in_range_u8(v, 'a', 'z');
            return mask16(_mm_or_si128(d, _mm_or_si128(u, l)));
        })) {
        return i;
    }
#endif
    return scalar::scan_while(p, i, n, scalar::is_alnum);
}

inline size_t scan_ws_not_nl(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    const __m128i sp = _mm_set1_epi8(' ');
    const __m128i tb = _mm_set1_epi8('\t');
    const __m128i cr = _mm_set1_epi8('\r');
    if (scan16(p, n, i, [=](__m128i v) {
            return mask16(_mm_or_si128(
                _mm_cmpeq_epi8(v, sp),
                _mm_or_si128(_mm_cmpeq_epi8(v, tb), _mm_cmpeq_epi8(v, cr))));
        })) {
        return i;
    }
#endif
    return scalar::scan_while(p, i, n, scalar::is_ws_not_nl);
}

inline size_t scan_until_string_break(const char* p, size_t n) {
    size_t i = 0;
#if LEXSIMD_X64
    const __m128i dq = _mm_set1_epi8('"');
    const __m128i bs = _mm_set1_epi8('\\');
    const __m128i nl = _mm_set1_epi8('\n');
    // In class = NOT a break byte, so the first unmatched byte is the first break.
    if (scan16(p, n, i, [=](__m128i v) {
            return ~mask16(_mm_or_si128(
                _mm_cmpeq_epi8(v, dq),
                _mm_or_si128(_mm_cmpeq_epi8(v, bs), _mm_cmpeq_epi8(v, nl)))) & 0xFFFFu;
        })) {
        return i;
    }
#endif
    return scalar::scan_while(p, i, n,
                              [](unsigned char c) { return !scalar::is_string_break(c); });
}

// ============================================================================
// Whitespace skip with newline accounting. Skips space/tab/CR/newline until
// reaching either a non-WS byte or EOF. Returns bytes skipped + newline count
// + index of the LAST newline in the skipped span (or SIZE_MAX if none).
//
// Used by Lexer::skipWhitespace to keep `line`/`column` correct after a bulk
// skip:
//   line   += r.newlines;
//   column = (r.lastNl == SIZE_MAX) ? (column + r.bytes)
//                                   : (r.bytes - r.lastNl);
// ============================================================================
struct WsScanResult {
    size_t bytes;       // bytes skipped
    size_t newlines;    // count of '\n' in those bytes
    size_t lastNl;      // index of last '\n' in [0..bytes), or SIZE_MAX if none
};

#if LEXSIMD_X64
// Account the newlines `nlBits` marks in the chunk at `i`: their count, and the last one.
static inline void count_newlines(WsScanResult& r, size_t i, unsigned nlBits) {
    if (!nlBits) return;
#ifdef _MSC_VER
    r.newlines += __popcnt(nlBits);
    unsigned long b;
    _BitScanReverse(&b, nlBits);
    r.lastNl = i + b;
#else
    r.newlines += static_cast<size_t>(__builtin_popcount(nlBits));
    r.lastNl = i + (31u - static_cast<unsigned>(__builtin_clz(nlBits)));
#endif
}
#endif

// The scalar whitespace skip from `i`, counting newlines into `r`.
inline WsScanResult scan_ws_scalar(const char* p, size_t i, size_t n, WsScanResult r) {
    while (i < n) {
        char c = p[i];
        if (c == ' ' || c == '\t' || c == '\r') { ++i; }
        else if (c == '\n') { r.newlines++; r.lastNl = i; ++i; }
        else break;
    }
    r.bytes = i;
    return r;
}

inline WsScanResult scan_ws_with_nl_info(const char* p, size_t n) {
    WsScanResult r{ 0, 0, SIZE_MAX };
#if LEXSIMD_X64
    if (n >= 16) {
        const __m128i sp = _mm_set1_epi8(' ');
        const __m128i tb = _mm_set1_epi8('\t');
        const __m128i cr = _mm_set1_epi8('\r');
        const __m128i nl = _mm_set1_epi8('\n');
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
            __m128i nlmask = _mm_cmpeq_epi8(v, nl);
            __m128i any = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(v, sp), _mm_cmpeq_epi8(v, tb)),
                _mm_or_si128(_mm_cmpeq_epi8(v, cr), nlmask));
            unsigned m = static_cast<unsigned>(_mm_movemask_epi8(any));
            unsigned nlBits = static_cast<unsigned>(_mm_movemask_epi8(nlmask)) & 0xFFFFu;

            if (m != 0xFFFFu) {
                // First non-WS byte ends the skip.
                unsigned z = first_unmatched(m);
                count_newlines(r, i, nlBits & ((1u << z) - 1u));
                r.bytes = i + z;
                return r;
            }
            // Full chunk is WS.
            count_newlines(r, i, nlBits);
        }
        // Scalar tail.
        return scan_ws_scalar(p, i, n, r);
    }
#endif
    return scan_ws_scalar(p, 0, n, r);
}

// ============================================================================
// Streaming whole-buffer classifier. Produces a per-byte class bitmap in one
// SIMD pass over the entire source — the architectural alternative to the
// token-at-a-time scan helpers above. Used by `test_lexer_bench.cpp`'s
// streaming bench to measure the byte-scan ceiling of a simdjson-style
// lexer architecture (no token boundaries identified by this pass — just the
// class bitmap consumers would walk to find them).
//
// Class bit layout (per output byte):
//   bit 0 : digit              [0-9]
//   bit 1 : alpha A-O          (clean rectangle hi=4, lo=1..F)
//   bit 2 : alpha P-Z          (clean rectangle hi=5, lo=0..A)
//   bit 3 : underscore         '_' only
//   bit 4 : alpha a-o          (clean rectangle hi=6, lo=1..F)
//   bit 5 : alpha p-z          (clean rectangle hi=7, lo=0..A)
//   bit 6 : ws-not-nl          space, tab, CR
//   bit 7 : newline            '\n'
//
// Composite tests on the output byte:
//   ident_continue = bits 0|1|2|3|4|5 set
//   digit          = bit 0
//   alpha          = bits 1|2|4|5
//   ws-not-nl      = bit 6
//   newline        = bit 7
//   any-WS         = bits 6|7
//   structural     = output byte == 0  (none of the above — punctuation,
//                                       operators, string delimiters — these
//                                       are the simdjson "structural" bytes
//                                       that mark token boundaries)
//
// `dst` must have at least n bytes of writable space. The caller can either
// allocate exactly n bytes or pad to a 16-byte multiple ; this helper writes
// up to (n + 15) bytes if n is not a multiple of 16 — pad accordingly OR pass
// a dst buffer guaranteed to have at least n+15 bytes.
//
// On non-x64 the helper falls back to a scalar loop (correctness preserved,
// no SIMD throughput).
// ============================================================================

inline void streaming_classify(const char* src, size_t n, uint8_t* dst) {
#if LEXSIMD_X64
    // lo_table[L] : OR of all rectangle bits whose lo-range includes L.
    // Rectangle bits per the layout comment above ; computed by hand and
    // shared with scan_ident_continue_v3 (extended with ws/nl rectangles).
    //
    //   R0 digit (bit 0) :     lo 0..9
    //   R1 A-O   (bit 1) :     lo 1..F
    //   R2 P-Z   (bit 2) :     lo 0..A
    //   R3 _     (bit 3) :     lo F
    //   R4 a-o   (bit 4) :     lo 1..F
    //   R5 p-z   (bit 5) :     lo 0..A
    //   R6 ws    (bit 6) :     lo 0 (space=0x20), lo 9 (tab=0x09), lo D (CR=0x0D)
    //   R7 nl    (bit 7) :     lo A (newline=0x0A)
    const __m128i lo_table = _mm_setr_epi8(
        /* 0 */ 0x01|0x04|0x20|0x40,                          // digit, P-Z, p-z, ws(space)
        /* 1 */ 0x01|0x02|0x04|0x10|0x20,
        /* 2 */ 0x01|0x02|0x04|0x10|0x20,
        /* 3 */ 0x01|0x02|0x04|0x10|0x20,
        /* 4 */ 0x01|0x02|0x04|0x10|0x20,
        /* 5 */ 0x01|0x02|0x04|0x10|0x20,
        /* 6 */ 0x01|0x02|0x04|0x10|0x20,
        /* 7 */ 0x01|0x02|0x04|0x10|0x20,
        /* 8 */ 0x01|0x02|0x04|0x10|0x20,
        /* 9 */ 0x01|0x02|0x04|0x10|0x20|0x40,                 // ws(tab)
        /* A */ static_cast<char>(0x02|0x04|0x10|0x20|0x80),   // nl (0xB6>127 -> cast, C4309)
        /* B */ 0x02|0x10,
        /* C */ 0x02|0x10,
        /* D */ 0x02|0x10|0x40,                                 // ws(CR)
        /* E */ 0x02|0x10,
        /* F */ 0x02|0x08|0x10);
    // hi_table[H] : OR of all rectangle bits whose hi-row matches H.
    //   hi 0 : tab (bit 6), nl (bit 7), CR (bit 6) → bit 6|7
    //   hi 2 : space (bit 6) → bit 6
    //   hi 3 : digit (bit 0)
    //   hi 4 : A-O (bit 1)
    //   hi 5 : P-Z (bit 2) | _ (bit 3)
    //   hi 6 : a-o (bit 4)
    //   hi 7 : p-z (bit 5)
    //   hi 8-F : none
    const __m128i hi_table = _mm_setr_epi8(
        /* 0 */ static_cast<char>(0x40|0x80),    // 0xC0 — signed-truncate cast
        /* 1 */ 0,
        /* 2 */ 0x40,
        /* 3 */ 0x01,
        /* 4 */ 0x02,
        /* 5 */ 0x04|0x08,
        /* 6 */ 0x10,
        /* 7 */ 0x20,
        0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i nib_mask = _mm_set1_epi8(0x0F);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m128i lo_nib = _mm_and_si128(v, nib_mask);
        __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(v, 4), nib_mask);
        __m128i lo_bits = _mm_shuffle_epi8(lo_table, lo_nib);
        __m128i hi_bits = _mm_shuffle_epi8(hi_table, hi_nib);
        __m128i cls = _mm_and_si128(lo_bits, hi_bits);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), cls);
    }
#else
    size_t i = 0;
#endif
    // Scalar tail
    for (; i < n; ++i) dst[i] = scalar::classify_byte(static_cast<unsigned char>(src[i]));
}

} // namespace lexsimd
