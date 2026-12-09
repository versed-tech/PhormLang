#pragma once
//
// Runtime SIMD kernels exposed to Phorm code via compiler-registered
// intrinsics. Counterparts of the entries in
// CallableRegistry::registerStandaloneIntrinsics and
// JitCompiler::registerIntrinsicAddrs.
//
// All are extern "C" so the JIT can directly call into them.
// SSE2 / SSSE3 baseline (x64-mandatory) ; no /arch: flag change.

#include <cstddef>
#include <cstdint>

extern "C" {

// ============================================================================
// WebSocket masking
// ============================================================================

// In-place XOR of buf[0..n) with the repeating key[0..key_len) pattern.
// Hot path for WebSocket frame masking/unmasking — mandatory on every
// client->server frame per RFC 6455 § 5.3. For key_len=4 (the WS spec case)
// the SIMD version is ~10x faster than scalar.
//
// key_len must be > 0 ; buf and key must be non-null when n > 0.
void phorm_simd_xor_repeating_key(uint8_t* buf, size_t n,
                                  const uint8_t* key, size_t key_len);

// ============================================================================
// Byte and substring search
// ============================================================================

// Find the first occurrence of needle[0..m) in src[0..n). Returns the byte
// offset into src, or n if not found. Optimized for small m (1-8 bytes) —
// the common case is HTTP CRLF (m=2). For m == 1 this delegates to libc
// memchr (which is already SIMD). For m == 0 returns 0.
size_t phorm_simd_memmem(const uint8_t* src, size_t n,
                         const uint8_t* needle, size_t m);

// Find the first occurrence of `target` in src[0..n). Returns the byte
// offset, or n if not found. Thin wrapper over libc memchr (already SIMD
// on glibc / MSVC CRT). Registered in CallableRegistry under BOTH
// `memchr` (parity with memcpy/memset/memmove/memcmp — fills the missing
// member of the standard memory-intrinsic family) AND `simd_memchr`
// (parity with the other simd_* surface). Consumers can use either
// name ; they dispatch to the same kernel.
size_t phorm_memchr(const uint8_t* src, size_t n, uint8_t target);

// ============================================================================
// General byte-class classification
// ============================================================================

// Whole-buffer 2-table pshufb classify. For each src byte, writes one
// output byte where the class bits selected by the user's tables are set :
//
//   dst[i] = lo_table16[src[i] & 0x0F] & hi_table16[src[i] >> 4]
//
// The user designs lo_table16 + hi_table16 to map their character set
// onto whichever bits matter (e.g., JSON structurals = bit 0, whitespace =
// bit 1, quote = bit 2, ...). 16-byte loop using SSSE3 pshufb ; ~0.034
// ns/byte measured in the lexer-streaming bench.
//
// Both tables must be EXACTLY 16 bytes ; the kernel reads 16 bytes from
// each. dst must have at least n bytes of writable space.
void phorm_simd_classify(const uint8_t* src, size_t n, uint8_t* dst,
                         const uint8_t* lo_table16,
                         const uint8_t* hi_table16);

// Fused classify + scan-until. Returns the index of the first byte where
// (classify(src[i]) & stop_mask) != 0, or n if no byte matches. Avoids
// materialising the full class bitmap when the consumer only cares about
// the next boundary — used for "scan until structural" tight loops.
//
// Same table format as simd_classify.
size_t phorm_simd_classify_until(const uint8_t* src, size_t n,
                                 const uint8_t* lo_table16,
                                 const uint8_t* hi_table16,
                                 uint8_t stop_mask);

// ============================================================================
// Parser utilities
// ============================================================================

// Parse a decimal integer at the start of src[0..n). Writes the parsed
// value to *out_value. Returns the number of bytes consumed (the count of
// leading '0'..'9' bytes), or 0 if the first byte isn't a digit. Used for
// HTTP Content-Length / status codes / JSON number integer parts.
//
// SIMD path : load 16 bytes, mask "is digit" via two unsigned-cmp tricks,
// find the first non-digit via movemask + BSF, then accumulate the digits
// with the SWAR mul-by-10 trick (Daniel Lemire's parse-int). For lengths
// > 16 the kernel iterates 16-byte blocks. Bounded to values that fit in
// int64_t ; on overflow it stops at the byte that would push past INT64_MAX
// and returns the consumed prefix.
size_t phorm_simd_parse_int_dec(const uint8_t* src, size_t n,
                                int64_t* out_value);

// Case-insensitive ASCII bytewise equality. Returns true iff
// for all i in [0, n) : tolower_ascii(a[i]) == tolower_ascii(b[i]).
// Folds ONLY the ASCII A-Z to a-z range (XOR-0x20 trick guarded by an
// is-letter check) ; non-letter bytes compare verbatim. Used for HTTP
// header-name matching (Content-Length vs content-length vs CONTENT-LENGTH).
bool phorm_simd_caseinsensitive_eq(const uint8_t* a, const uint8_t* b,
                                   size_t n);

// ============================================================================
// Wire-format codecs
// ============================================================================

// RFC 3629 strict UTF-8 validation. Returns true iff src[0..n) is a
// valid UTF-8 byte sequence. Mandatory on every WebSocket text frame per
// RFC 6455 § 5.6 ; also useful for JSON string contents and any other
// "must be text" byte stream.
//
// Implementation : SSE2 ASCII fast-path (skip 16-byte chunks where every
// byte is < 0x80) + Björn Höhrmann's scalar DFA for chunks with high bits
// set. Wins ~5-10x on mostly-ASCII content (typical web traffic) ; on
// dense multibyte content (e.g. CJK) it's roughly scalar.
bool phorm_simd_validate_utf8(const uint8_t* src, size_t n);

// Streaming variant. Takes the current Höhrmann DFA state (0 = accept,
// 12 = reject sticky, other = mid-multibyte) and returns the new state
// after processing src[0..n). Lets callers feed a message in chunks —
// the natural shape for WebSocket text-frame validation across
// continuation frames (state is carried across chunks/frames). Returns
// 12 as soon as a byte makes the state become reject ; 12 is sticky.
// To validate a COMPLETE message, start with state=0 and after feeding
// the last chunk check state==0 (the message ended cleanly on a code-
// point boundary — no truncated multibyte trailing).
uint32_t phorm_simd_validate_utf8_chunk(uint32_t state,
                                        const uint8_t* src, size_t n);

// ============================================================================
// Bitmap-walking utilities
// ============================================================================

// Count occurrences of `target` in src[0..n). SSE2 pcmpeqb + popcnt of
// the per-chunk movemask. Used for pre-sizing : count '\n' to size a
// CSV rows vector, count ',' between brackets for JSON arrays, etc.
size_t phorm_simd_count_byte(const uint8_t* src, size_t n, uint8_t target);

// For each byte in cls[0..n) set 1 bit in dst_words iff
// (cls[i] & mask) != 0. dst_words is treated as little-endian 64-bit
// words ; caller pre-sizes to ceil(n / 64) words. Lets the consumer
// walk the structural-byte bitmap via BSF over u64 words instead of
// byte-scanning the class array — simdjson's canonical bitmap-walk
// pattern.
void phorm_simd_compress_bitmap(const uint8_t* cls, size_t n,
                                uint8_t mask, uint64_t* dst_words);

// Bit Scan Forward — index of the lowest set bit in w. Returns 64 if
// w == 0. Single-instruction tzcnt/bsf on x86-64. Used by consumers
// of simd_compress_bitmap to walk a structural-bit bitmap u64-by-u64,
// extracting each set position then clearing the lowest set bit
// (`w & (w-1)`).
int phorm_simd_bsf(uint64_t w);

// Standard base64 (RFC 4648 § 4 — alphabet A-Z a-z 0-9 + / with '='
// padding). encode writes ceil(n/3)*4 output bytes (caller pre-sizes dst)
// and returns the byte count written. decode parses src[0..n), writes the
// decoded payload to dst (caller pre-sizes for the max output of
// (n/4)*3 bytes), sets *out_n to the actual decoded length, and returns
// true on success / false on invalid input (non-alphabet char, malformed
// padding).
//
// Used for WebSocket Sec-WebSocket-Accept handshake, HTTP Basic auth,
// JSON binary payloads.
//
// Implementation : both use Wojciech Mula's SSSE3 algorithms
// (http://0x80.pl/notesen/2016-01-12-sse-base64-encoding.html), the decoder's
// nibble tables built from the alphabet at compile time (runtime_simd.cpp).
// Encode 4.6x at 1 MB / ~13 GB/s, 1.31x at WS handshake's 20-byte size.
// Decode 2.8x at 1 MB, 1.35x at 64 B ; the 28-byte WS handshake case
// is ~0.9x (per-call SIMD setup vs 7 scalar groups doesn't amortize),
// which is acceptable since handshake is once per connection.
size_t phorm_simd_base64_encode(const uint8_t* src, size_t n, uint8_t* dst);
bool   phorm_simd_base64_decode(const uint8_t* src, size_t n,
                                uint8_t* dst, size_t* out_n);

} // extern "C"
