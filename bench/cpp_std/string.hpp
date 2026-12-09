// string.hpp -- the C++ port of scripts/modules/string.phorm, for COMPILE-TIME and EXECUTION
// comparison. Two types: `pstring` (SSO) and `pstring_view`.
//
// NAMED pstring / pstring_view, not string / string_view, because this header is included
// alongside <cstdio> and friends in the run_* TU and `pstd::string` next to `std::string` in a
// file that says `using namespace` nowhere is still a name a reader has to disambiguate. Every
// other ported container kept its Phorm name because nothing in the standard library collides
// at `pstd::` scope; these two do, in the reader's head if not the compiler's.
//
// THE LAYOUT IS EXACT AND THAT TOOK CARE. Measured on the Phorm side rather than trusted from
// the module's comment: sizeof(string) == 16, sizeof(stringData) == 15, sizeof(ThinArray<char>)
// == 8.
//
//   SSO mode  (info & 0x80 set):   15 inline bytes, low 7 bits of info are the length
//   heap mode (info & 0x80 clear): a ThinArray<char> pointer at offset 0, info == 0
//
// The naive union of {ThinArray<char>, unsigned char[15]} does NOT reproduce that: it has size 16
// and alignment 8, so adding a sibling info byte gives 24, where Phorm puts info at offset 15
// INSIDE what C++ would leave as tail padding. The shape that does work is the compiler's own
// `Strng` (transphorm/Strng.h): put the discriminator INSIDE one arm and always read it through
// that arm. Its S2 is `char sso[sso_max + 1]; unsigned short info;`, which is why Strng is 16
// bytes from a natural union rather than a packing trick. The same trick here gives 15 inline
// bytes plus info at offset 15, size 16, alignment 8 -- so an array of strings has Phorm's
// stride, the heap pointer stays aligned in every element, and the heap arm can stay a real
// `ThinArray<char>` instead of bytes punned through memcpy.
//
// `Strng` ITSELF IS NOT USABLE AS THIS PORT, which is worth recording because it looks like it
// should be. Its sso_max is 13 against Phorm's 14, so the inline-to-heap transition lands at a
// different length and the two languages would allocate at different points -- the closed-form
// oracle would then need DIFFERENT constants per side, and one predicted value validating both
// ports is the whole contract. Its heap arm is a plain `char* data_` where Phorm's points PAST a
// 16-byte ThinArray header and frees `ptr - 16`, and Phorm's `capacity()` is
// `capacity(heap) - 1` because of it. And it exposes ~15 methods against 170 exports, with no
// string_view type at all. Using it would be using std::string under another name, which is
// what memory.hpp already declines to do with std::swap.
//
// READ-ONLY PARAMETERS ARE `const pstring&`, NEVER BY VALUE, and this is the one decision most
// likely to be read as a deviation. The Phorm module takes `string s` by value nearly
// everywhere (`len(const string s)`, `find(string s, ...)`, `substr(string s, ...)`), and that
// looks like it should port to a by-value parameter -- but a Phorm by-value string copies the
// 16-byte HANDLE and SHARES the heap buffer. Verified structurally, not assumed: the buffer
// address inside the callee equals the caller's. A by-value C++ parameter would deep-copy
// and malloc on every call (a by-value comparator costs the C++ column 36x, enough to invert
// a row's verdict). So by-value in Phorm maps to by-const-reference here; the two perform the same work.
//
// `find` MIRRORS PHORM'S SIMD SEARCH rather than going scalar. The module dispatches needles of
// 4 bytes or fewer to the `simd_memmem` intrinsic, and a hand-written scalar loop here would
// lose that row to a difference that is not codegen. The mirror is `memchr` for the first-byte
// scan plus `memcmp` to confirm -- both SIMD-backed in the CRT -- rather than hand-written SSE2,
// which is the same bet with far less that can go quietly wrong. Note this is NOT defeated by
// the corpus's `-fno-tree-vectorize`: that disables AUTO-vectorization of loops, and these are
// calls into an already-vectorized library routine, exactly as Phorm's is an explicit intrinsic.
//
// WHAT CANNOT BE PORTED AT ALL: the module owns the backtick interpolation handler
// (`__sigil__noprefix`), a `#literal` macro the comptime interpreter runs to expand
// `` `text {expr}` `` at compile time. C++ has no comptime-macro facility, so the port has no
// equivalent and the exerciser does not use one. This is the largest single reason the string
// COMPILE row is not a like-for-like comparison, and it is stated in README.md rather than
// buried: a measurable part of what `import string;` costs Phorm is a macro handler the C++ TU
// never has to compile.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include "array.hpp"
#include "hash.hpp"
#include "thin_array.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>       // placement new, for the assignment operators' destroy-then-construct

namespace pstd {

inline constexpr unsigned char STRING_IS_SSO = 0x80;
inline constexpr size_t SSO_MAX = 14;

// --- pstring ----------------------------------------------------------------

struct pstring {
    // THE MODULE'S LAYOUT, MEMBER FOR MEMBER. string.phorm is
    //
    //     union stringData { heap(ThinArray<char>), sso(u8<15>) };
    //     struct string { stringData data; u8 info; };
    //
    // measured at sizeof 16 with `info` at offset 15. This is that, with `rep` added as a third
    // arm purely so the info byte and the whole-object memcpy/memset the module's copy and move
    // constructors perform have a legal `unsigned char` view. `heap` really is `ThinArray<char>`,
    // so every heap operation below is thin_array.hpp's own `reserve` / `_set_size` / `len` /
    // `capacity` -- the same growth policy the Phorm side gets and the same specializations on
    // the compile axis.
    //
    // TWO THINGS HERE ARE EASY TO "SIMPLIFY" WRONG, both measured:
    //
    //   Use `heap` DIRECTLY, never through an accessor that returns it BY VALUE. The heap arm's
    //   copy constructor DEEP COPIES, so a `get_heap()` returning it by value allocates on the
    //   way out and again on the way back, making every `len()` call perform a heap allocation
    //   while silently writing back a stale buffer.
    //
    //   Keep the SSO bytes on `sso` and the info byte on `rep`. With the heap arm wrapped in a
    //   reference accessor and info read through the SSO arm, gcc at -O2 cannot tell `data()`'s
    //   two return paths apart and says so -- `memmove ... from a region of size
    //   0`, `memmove offset 20 is out of the bounds [0, 16] of object 'sh'`, `free() called on a
    //   pointer to an unallocated object '18446744073709551600'` (that is -16). This shape is
    //   warning-free at -O1 and -O2; verified on the erase/memmove and free(p-16) paths that
    //   produced those.
    //
    // The union needs the do-nothing constructor and destructor below because `ThinArray<char>`
    // is a non-trivial member. That is not a workaround: the arms are switched by hand here
    // exactly as the module switches them, and the module's destructor likewise nulls
    // `data.heap.ptr` to disarm the field's own RAII drop.
    union {
        ThinArray<char> heap;      // bytes 0-7   -- Phorm's heap(ThinArray<char>)
        unsigned char sso[15];     // bytes 0-14  -- Phorm's sso(u8<15>)
        unsigned char rep[16];     // object representation; info lives at rep[15]
    };

    // --- layout accessors, the only places that know the encoding ---
    unsigned char info() const { return rep[15]; }
    void set_info(unsigned char v) { rep[15] = v; }

    char* inline_data() { return reinterpret_cast<char*>(sso); }
    const char* inline_data() const { return reinterpret_cast<const char*>(sso); }

    // AN OPAQUE LOAD, NOT `return heap.ptr`, and that one word is what keeps the union honest to
    // the optimizer. Reading the member directly gives gcc an expression rooted at this object, so
    // in contexts where it proves the SSO arm it concludes this pointer IS the object's address --
    // and then reports the same conflation under three different flags (-Wstringop-overread,
    // -Wfree-nonheap-object, -Warray-bounds), one of them from inside array.hpp. A memcpy load
    // yields a value with no such provenance. The member stays a real `ThinArray<char>` so every
    // heap operation is still thin_array.hpp's own reserve/_set_size/len/capacity.
    char* heap_ptr() const {
        char* p;
        std::memcpy(&p, rep, sizeof(char*));
        return p;
    }
    void set_heap_ptr(char* p) { std::memcpy(rep, &p, sizeof(char*)); }

    pstring() { std::memset(rep, 0, 16); set_info(STRING_IS_SSO); }
    pstring(const char* src);
    pstring(const char* src, size_t n);
    pstring(const pstring& src);
    pstring(pstring&& src) noexcept;
    pstring& operator=(const pstring& src);
    pstring& operator=(pstring&& src) noexcept;
    ~pstring();
};

bool is_sso(const pstring& s) { return (s.info() & STRING_IS_SSO) != 0; }

size_t len(const pstring& s) {
    if (is_sso(s)) return static_cast<size_t>(s.info() & 0x7F);
    if (s.heap_ptr() == nullptr) return 0;
    return len(s.heap);
}

char* data(pstring* s) {
    if (is_sso(*s)) return s->inline_data();
    return s->heap_ptr();
}

const char* data(const pstring& s) {
    if (is_sso(s)) return s.inline_data();
    return s.heap_ptr();
}

size_t capacity(const pstring& s) {
    if (is_sso(s)) return SSO_MAX;
    if (s.heap_ptr() == nullptr) return 0;
    return capacity(s.heap) - 1;
}

bool empty(const pstring& s) { return len(s) == 0; }
char charAt(const pstring& s, size_t i) { return data(s)[i]; }
char front(const pstring& s) { return *data(s); }
char back(const pstring& s) { return data(s)[len(s) - 1]; }

size_t cstr_len(const char* s) {
    size_t n = 0;
    while (s[n] != '\0') ++n;
    return n;
}

// --- char classification ---------------------------------------------------

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_upper(char c) { return c >= 'A' && c <= 'Z'; }
bool is_lower(char c) { return c >= 'a' && c <= 'z'; }

// --- construction ----------------------------------------------------------

// The heap path is the module's, call for call: `reserve(result.data.heap, n + 1)`, memcpy, NUL
// terminate, `_set_size(result.data.heap, n)`.
pstring::pstring(const char* src) {
    std::memset(rep, 0, 16);
    size_t n = std::strlen(src);
    if (n <= SSO_MAX) {
        if (n > 0) std::memcpy(sso, src, n);
        set_info(static_cast<unsigned char>(n) | STRING_IS_SSO);
    } else {
        // Same length bound as the (src, n) constructor below, same reason.
        if (n > static_cast<size_t>(-1) - 32) std::abort();
        set_info(0);
        heap.ptr = nullptr;
        reserve(heap, n + 1);
        std::memcpy(heap.ptr, src, n);
        heap.ptr[n] = '\0';
        _set_size(heap, n);
    }
}

pstring::pstring(const char* src, size_t n) {
    std::memset(rep, 0, 16);
    if (n <= SSO_MAX) {
        if (n > 0) std::memcpy(sso, src, n);
        set_info(static_cast<unsigned char>(n) | STRING_IS_SSO);
    } else {
        // A LENGTH BOUND, which is a real check and not only warning silence. `n` arrives from
        // `cstr_len`/`strlen`/a view's length, all unbounded `size_t`, and flows into
        // `reserve(heap, n + 1)` where `n + 1` would wrap and hand array.hpp a capacity smaller
        // than the memcpy that follows. gcc sees exactly that and says so at -O2: `writing 8 bytes
        // into a region of size between 4 and 7` inside `_grow_uninit`, plus a memset bound near
        // SIZE_MAX. Unreachable in practice -- it needs a string near SIZE_MAX bytes -- but the
        // module has the identical exposure through `_c_strlen` and simply is not diagnosed, so
        // this is the port being told something true about both.
        if (n > static_cast<size_t>(-1) - 32) std::abort();
        set_info(0);
        heap.ptr = nullptr;
        reserve(heap, n + 1);
        std::memcpy(heap.ptr, src, n);
        heap.ptr[n] = '\0';
        _set_size(heap, n);
    }
}

// Deep-copies the heap buffer, mirroring the module's copy ctor including its hand-rolled
// header write: cap at offset 0, size at offset 8, text at offset 16 -- the ThinArray<char>
// header thin_array.hpp also uses.
pstring::pstring(const pstring& src) {
    std::memcpy(rep, src.rep, 16);
    if ((src.info() & STRING_IS_SSO) == 0 && src.heap.ptr != nullptr) {
        char* sp = src.heap.ptr;
        size_t n = len(src.heap);
        size_t cap = capacity(src.heap);
        unsigned char* block = static_cast<unsigned char*>(std::malloc(16 + cap));
        if (block == nullptr) std::abort();
        std::memcpy(block, &cap, sizeof(size_t));
        std::memcpy(block + 8, &n, sizeof(size_t));
        char* np = reinterpret_cast<char*>(block + 16);
        if (n > 0) std::memcpy(np, sp, n + 1);
        else np[0] = '\0';
        heap.ptr = np;
    }
}

pstring::pstring(pstring&& src) noexcept {
    std::memcpy(rep, src.rep, 16);
    std::memset(src.rep, 0, 16);
}

pstring::~pstring() {
    if ((info() & STRING_IS_SSO) == 0 && heap_ptr() != nullptr) {
        std::free(reinterpret_cast<unsigned char*>(heap_ptr()) - 16);
        // A REPEAT DROP MUST BE A NULL-DROP, the contract every container here follows.
        set_heap_ptr(nullptr);
    }
}

pstring& pstring::operator=(const pstring& src) {
    if (this == &src) return *this;
    this->~pstring();
    new (this) pstring(src);
    return *this;
}

pstring& pstring::operator=(pstring&& src) noexcept {
    if (this == &src) return *this;
    this->~pstring();
    new (this) pstring(static_cast<pstring&&>(src));
    return *this;
}

// Hands the contents out as an owned, NUL-terminated char*. A COPY, not a detach: `*s` is left
// intact and destructs normally, so there are two distinct owners and no double free. The
// module cannot skip the copy under the Array shadow-header layout, and neither does this.
char* release(pstring* s) {
    size_t n = len(*s);
    char* out = static_cast<char*>(std::malloc(n + 1));
    if (out == nullptr) std::abort();
    if (n > 0) std::memcpy(out, data(s), n);
    out[n] = '\0';
    return out;
}

char* strdup_owned(const char* s) {
    size_t n = cstr_len(s);
    char* out = static_cast<char*>(std::malloc(n + 1));
    if (out == nullptr) std::abort();
    if (n > 0) std::memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

pstring from_cstr(const char* src) { return pstring(src); }

pstring from_char(char c, size_t count) {
    pstring s;
    if (count <= SSO_MAX) {
        std::memset(s.sso, static_cast<unsigned char>(c), count);
        s.set_info(static_cast<unsigned char>(count) | STRING_IS_SSO);
    } else {
        std::memset(s.rep, 0, 16);
        s.set_info(0);
        s.heap.ptr = nullptr;
        reserve(s.heap, count + 1);
        std::memset(s.heap.ptr, static_cast<unsigned char>(c), count);
        s.heap.ptr[count] = '\0';
        _set_size(s.heap, count);
    }
    return s;
}

// --- internal mutation helpers ---------------------------------------------

void set_len(pstring* s, size_t n) {
    if ((s->info() & STRING_IS_SSO) != 0) {
        s->set_info(static_cast<unsigned char>(n) | STRING_IS_SSO);
        s->inline_data()[n] = '\0';
    } else if (s->heap.ptr != nullptr) {
        _set_size(s->heap, n);
        s->heap.ptr[n] = '\0';
    } else {
        // Zero-init string with no buffer: normalize to a valid SSO string rather than
        // dereferencing the null heap pointer, exactly as the module does.
        std::memset(s->rep, 0, 16);
        s->set_info(static_cast<unsigned char>(n) | STRING_IS_SSO);
    }
}

void ensure_capacity(pstring* s, size_t needed) {
    if ((s->info() & STRING_IS_SSO) != 0) {
        if (needed <= SSO_MAX) return;
        // SSO -> heap transition: save the inline bytes before overwriting the storage.
        size_t n = static_cast<size_t>(s->info() & 0x7F);
        unsigned char saved[15];
        std::memcpy(saved, s->sso, 15);
        std::memset(s->rep, 0, 16);
        s->set_info(0);
        s->heap.ptr = nullptr;
        reserve(s->heap, needed + 1);
        if (n > 0) std::memcpy(s->heap.ptr, saved, n);
        s->heap.ptr[n] = '\0';
        _set_size(s->heap, n);
    } else {
        size_t cur_cap = capacity(s->heap);
        if (needed + 1 > cur_cap) reserve(s->heap, needed + 1);
    }
}

// --- mutation --------------------------------------------------------------
//
// The append family returns `s` -- the same buffer, an alias, NOT a new object -- so the `+=`
// and `<<` operators are one-liners over it and a caller can chain.

pstring* append(pstring* s, const pstring& other) {
    size_t slen = len(*s);
    size_t olen = len(other);
    if (olen == 0) return s;
    ensure_capacity(s, slen + olen);
    std::memcpy(data(s) + slen, data(other), olen);
    set_len(s, slen + olen);
    return s;
}

pstring* append_cstr(pstring* s, const char* src) {
    size_t slen = len(*s);
    size_t olen = std::strlen(src);
    if (olen == 0) return s;
    ensure_capacity(s, slen + olen);
    std::memcpy(data(s) + slen, src, olen);
    set_len(s, slen + olen);
    return s;
}

pstring* append(pstring* s, const char* src, size_t n) {
    if (n == 0) return s;
    size_t slen = len(*s);
    ensure_capacity(s, slen + n);
    std::memcpy(data(s) + slen, src, n);
    set_len(s, slen + n);
    return s;
}

void push_back(pstring* s, char c) {
    size_t n = len(*s);
    ensure_capacity(s, n + 1);
    data(s)[n] = c;
    set_len(s, n + 1);
}

void pop_back(pstring* s) {
    size_t n = len(*s);
    if (n > 0) set_len(s, n - 1);
}

void insert(pstring* s, size_t pos, const pstring& other) {
    size_t slen = len(*s);
    size_t olen = len(other);
    if (olen == 0) return;
    ensure_capacity(s, slen + olen);
    char* p = data(s);
    if (pos < slen) std::memmove(p + pos + olen, p + pos, slen - pos);
    std::memcpy(p + pos, data(other), olen);
    set_len(s, slen + olen);
}

void erase(pstring* s, size_t pos, size_t count) {
    size_t slen = len(*s);
    if (pos >= slen) return;
    if (pos + count > slen) count = slen - pos;
    char* p = data(s);
    if (pos + count < slen) std::memmove(p + pos, p + pos + count, slen - pos - count);
    set_len(s, slen - count);
}

void replace(pstring* s, size_t pos, size_t count, const pstring& rep) {
    size_t slen = len(*s);
    size_t rlen = len(rep);
    if (pos > slen) return;
    if (pos + count > slen) count = slen - pos;
    size_t new_len = slen - count + rlen;
    ensure_capacity(s, new_len);
    char* p = data(s);
    if (count != rlen && pos + count < slen) {
        std::memmove(p + pos + rlen, p + pos + count, slen - pos - count);
    }
    if (rlen > 0) std::memcpy(p + pos, data(rep), rlen);
    set_len(s, new_len);
}

// Reset to empty KEEPING the allocation (std::string::clear semantics). set_len never frees, so
// this is a length reset; shrink_to_fit or destruction releases the heap.
void clear(pstring* s) { set_len(s, 0); }

void resize(pstring* s, size_t n, char fill) {
    size_t cur = len(*s);
    if (n == cur) return;
    if (n < cur) { set_len(s, n); return; }
    ensure_capacity(s, n);
    char* p = data(s);
    std::memset(p + cur, static_cast<unsigned char>(fill), n - cur);
    set_len(s, n);
}

void reserve(pstring* s, size_t cap) { ensure_capacity(s, cap); }

void shrink_to_fit(pstring* s) {
    if (is_sso(*s)) return;
    size_t n = len(*s);
    if (n <= SSO_MAX) {
        // Heap -> SSO: copy back inline and release the block.
        char* old = s->heap.ptr;
        unsigned char tmp[16];
        std::memset(tmp, 0, 16);
        if (n > 0) std::memcpy(tmp, old, n);
        std::free(reinterpret_cast<unsigned char*>(old) - 16);
        std::memcpy(s->rep, tmp, 16);
        s->set_info(static_cast<unsigned char>(n) | STRING_IS_SSO);
    }
}

// --- search -----------------------------------------------------------------
//
// The two-arm dispatch is the module's, not an invention here, and mirroring it is the whole
// point: substituting `std::search` would make this row compare a different algorithm.
//
//   needles <= 4 bytes : Phorm calls the `simd_memmem` intrinsic. The mirror is `memchr` for the
//                        first-byte scan plus `memcmp` to confirm -- both SIMD-backed in the CRT,
//                        which is the same bet with far less to go quietly wrong than
//                        hand-written SSE2. NOT defeated by the corpus's -fno-tree-vectorize:
//                        that disables AUTO-vectorization of loops, and these are calls into
//                        already-vectorized library routines, exactly as Phorm's is an explicit
//                        intrinsic.
//   needles  > 4 bytes : Boyer-Moore-Horspool with a 256-entry skip table on the window's last
//                        byte, ported literally.

size_t find(const pstring& s, const pstring& needle, size_t start) {
    size_t slen = len(s);
    size_t nlen = len(needle);
    if (nlen == 0) return start;
    if (start + nlen > slen) return NPOS;
    const char* sp = data(s);
    const char* np = data(needle);

    if (nlen <= 4) {
        const char* hay = sp + start;
        size_t avail = slen - start;
        while (avail >= nlen) {
            const void* hit = std::memchr(hay, static_cast<unsigned char>(np[0]), avail - nlen + 1);
            if (hit == nullptr) return NPOS;
            const char* at = static_cast<const char*>(hit);
            if (std::memcmp(at, np, nlen) == 0) return static_cast<size_t>(at - sp);
            avail -= static_cast<size_t>(at - hay) + 1;
            hay = at + 1;
        }
        return NPOS;
    }

    // Boyer-Moore-Horspool: skip table on the last byte of the window.
    int skip[256];
    int inlen = static_cast<int>(nlen);
    for (int j = 0; j < 256; ++j) skip[j] = inlen;
    for (int j = 0; j < inlen - 1; ++j) {
        skip[static_cast<int>(static_cast<unsigned char>(np[j]))] = inlen - 1 - j;
    }

    size_t i = start;
    size_t last = nlen - 1;
    size_t limit = slen - nlen;
    while (i <= limit) {
        if (std::memcmp(sp + i, np, nlen) == 0) return i;
        i += static_cast<size_t>(skip[static_cast<int>(static_cast<unsigned char>(sp[i + last]))]);
    }
    return NPOS;
}

size_t find(const pstring& s, const pstring& needle) { return find(s, needle, 0); }
size_t find(const pstring& s, const char* needle) { return find(s, pstring(needle), 0); }
size_t find(const pstring& s, const char* needle, size_t start) {
    return find(s, pstring(needle), start);
}

size_t rfind(const pstring& s, const pstring& needle) {
    size_t slen = len(s);
    size_t nlen = len(needle);
    if (nlen == 0) return slen;
    if (nlen > slen) return NPOS;
    const char* sp = data(s);
    const char* np = data(needle);
    size_t i = slen - nlen;
    for (;;) {
        if (std::memcmp(sp + i, np, nlen) == 0) return i;
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

size_t find(const pstring& s, char c, size_t start) {
    size_t slen = len(s);
    if (start >= slen) return NPOS;
    const char* sp = data(s);
    const void* hit = std::memchr(sp + start, static_cast<unsigned char>(c), slen - start);
    return hit == nullptr ? NPOS : static_cast<size_t>(static_cast<const char*>(hit) - sp);
}

size_t find(const pstring& s, char c) { return find(s, c, 0); }

size_t rfind(const pstring& s, char c) {
    size_t slen = len(s);
    if (slen == 0) return NPOS;
    const char* sp = data(s);
    size_t i = slen - 1;
    for (;;) {
        if (sp[i] == c) return i;
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

size_t find_first_of(const pstring& s, const pstring& chars) {
    size_t slen = len(s);
    size_t clen = len(chars);
    const char* sp = data(s);
    const char* cp = data(chars);
    for (size_t i = 0; i < slen; ++i) {
        for (size_t j = 0; j < clen; ++j) {
            if (sp[i] == cp[j]) return i;
        }
    }
    return NPOS;
}

size_t find_last_of(const pstring& s, const pstring& chars) {
    size_t slen = len(s);
    if (slen == 0) return NPOS;
    size_t clen = len(chars);
    const char* sp = data(s);
    const char* cp = data(chars);
    size_t i = slen - 1;
    for (;;) {
        for (size_t j = 0; j < clen; ++j) {
            if (sp[i] == cp[j]) return i;
        }
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

// --- comparison -------------------------------------------------------------

int compare(const pstring& a, const pstring& b) {
    size_t alen = len(a);
    size_t blen = len(b);
    size_t minlen = alen < blen ? alen : blen;
    if (minlen > 0) {
        int c = std::memcmp(data(a), data(b), minlen);
        if (c != 0) return c;
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

bool starts_with(const pstring& s, const pstring& prefix) {
    size_t slen = len(s);
    size_t plen = len(prefix);
    if (plen > slen) return false;
    if (plen == 0) return true;
    return std::memcmp(data(s), data(prefix), plen) == 0;
}

bool ends_with(const pstring& s, const pstring& suffix) {
    size_t slen = len(s);
    size_t xlen = len(suffix);
    if (xlen > slen) return false;
    if (xlen == 0) return true;
    return std::memcmp(data(s) + (slen - xlen), data(suffix), xlen) == 0;
}

bool contains(const pstring& s, const pstring& sub) { return find(s, sub) != NPOS; }

// --- transforms (return a new string) ---------------------------------------

pstring concat(const pstring& a, const pstring& b) {
    size_t alen = len(a);
    size_t blen = len(b);
    size_t total = alen + blen;
    pstring result;
    if (total <= SSO_MAX) {
        if (alen > 0) std::memcpy(result.sso, data(a), alen);
        if (blen > 0) std::memcpy(result.sso + alen, data(b), blen);
        result.set_info(static_cast<unsigned char>(total) | STRING_IS_SSO);
    } else {
        std::memset(result.rep, 0, 16);
        result.set_info(0);
        result.heap.ptr = nullptr;
        reserve(result.heap, total + 1);
        if (alen > 0) std::memcpy(result.heap.ptr, data(a), alen);
        if (blen > 0) std::memcpy(result.heap.ptr + alen, data(b), blen);
        result.heap.ptr[total] = '\0';
        _set_size(result.heap, total);
    }
    return result;
}

pstring substr(const pstring& s, size_t start) {
    size_t slen = len(s);
    if (start >= slen) return pstring();
    return pstring(data(s) + start, slen - start);
}

pstring substr(const pstring& s, size_t start, size_t n) {
    size_t slen = len(s);
    if (start >= slen) return pstring();
    // `n > slen - start`, NOT the module's `start + n > slen`. The two agree for every input that
    // does not overflow, and `slen - start` cannot underflow because `start < slen` was just
    // checked -- but `start + n` CAN overflow, in which case the module's test is false and `n`
    // survives unclamped. gcc sees that and says so: `memcpy specified bound
    // 18446744073709551615 exceeds maximum object size`, reported through substr inlined into
    // replace_all. A deliberate, behaviour-preserving divergence; the module has the same latent
    // exposure and is noted in README.md rather than changed underneath a measurement.
    if (n > slen - start) n = slen - start;
    return pstring(data(s) + start, n);
}

pstring repeat(const pstring& s, size_t count) {
    size_t slen = len(s);
    size_t total = slen * count;
    pstring result;
    if (total == 0) return result;
    if (total <= SSO_MAX) {
        for (size_t i = 0; i < count; ++i) std::memcpy(result.sso + i * slen, data(s), slen);
        result.set_info(static_cast<unsigned char>(total) | STRING_IS_SSO);
    } else {
        std::memset(result.rep, 0, 16);
        result.set_info(0);
        result.heap.ptr = nullptr;
        reserve(result.heap, total + 1);
        for (size_t i = 0; i < count; ++i) {
            std::memcpy(result.heap.ptr + i * slen, data(s), slen);
        }
        result.heap.ptr[total] = '\0';
        _set_size(result.heap, total);
    }
    return result;
}

// `pstring result = s;` is a real deep copy on both sides -- the module writes the same thing
// and relies on it, mutating the copy in place.
pstring to_lower(const pstring& s) {
    size_t n = len(s);
    pstring result = s;
    char* p = data(&result);
    for (size_t i = 0; i < n; ++i) {
        if (is_upper(p[i])) p[i] = static_cast<char>(static_cast<int>(p[i]) + 32);
    }
    return result;
}

pstring to_upper(const pstring& s) {
    size_t n = len(s);
    pstring result = s;
    char* p = data(&result);
    for (size_t i = 0; i < n; ++i) {
        if (is_lower(p[i])) p[i] = static_cast<char>(static_cast<int>(p[i]) - 32);
    }
    return result;
}

pstring trim_left(const pstring& s) {
    size_t n = len(s);
    const char* p = data(s);
    size_t start = 0;
    while (start < n && is_space(p[start])) ++start;
    return substr(s, start, n - start);
}

pstring trim_right(const pstring& s) {
    size_t n = len(s);
    const char* p = data(s);
    size_t end_ = n;
    while (end_ > 0 && is_space(p[end_ - 1])) --end_;
    return substr(s, 0, end_);
}

pstring trim(const pstring& s) { return trim_left(trim_right(s)); }

pstring reverse(const pstring& s) {
    size_t n = len(s);
    pstring result = s;
    if (n < 2) return result;
    char* p = data(&result);
    size_t i = 0;
    size_t j = n - 1;
    while (i < j) {
        char tmp = p[i];
        p[i] = p[j];
        p[j] = tmp;
        ++i;
        --j;
    }
    return result;
}

pstring strip_suffix(const pstring& s, const pstring& suffix) {
    if (ends_with(s, suffix)) return substr(s, 0, len(s) - len(suffix));
    return s;
}

pstring strip_prefix(const pstring& s, const pstring& prefix) {
    if (starts_with(s, prefix)) return substr(s, len(prefix));
    return s;
}

// --- hash -------------------------------------------------------------------
//
// The module's length-branched wyhash-style mix, ported literally including the `i + 16 <= n`
// loop bound. That bound is NOT a transcription slip: `i + 32 <= n` (ISymbol.cpp's
// fast_hash32) leaves bytes [16, n-16) unread for 33 <= n <= 47, so two 36-byte strings
// differing at byte 17 hash identically, and a port with that hole would disagree with the
// Phorm column on which keys collide.
inline constexpr uint64_t HASH_SEED_STR = 0xA0761D6478BD642Full;
inline constexpr uint64_t HASH_P1_STR   = 0xE7037ED1A0B428DBull;

size_t _hash_bytes(const char* p, size_t n) {
    if (n == 0) return 0;
    uint64_t a;
    uint64_t b;
    if (n <= 3) {
        uint64_t b0 = static_cast<unsigned char>(p[0]);
        uint64_t b1 = static_cast<unsigned char>(p[n >> 1]);
        uint64_t b2 = static_cast<unsigned char>(p[n - 1]);
        a = (b0 << 16) | (b1 << 8) | b2;
        b = n;
    } else if (n <= 8) {
        uint32_t lo;
        uint32_t hi;
        std::memcpy(&lo, p, 4);
        std::memcpy(&hi, p + (n - 4), 4);
        a = lo;
        b = static_cast<uint64_t>(hi) ^ (static_cast<uint64_t>(n) << 32);
    } else if (n <= 16) {
        std::memcpy(&a, p, 8);
        std::memcpy(&b, p + (n - 8), 8);
    } else {
        uint64_t h = HASH_SEED_STR ^ n;
        uint64_t w0;
        uint64_t w1;
        std::memcpy(&w0, p, 8);
        std::memcpy(&w1, p + 8, 8);
        h = mix64(h ^ w0, HASH_P1_STR ^ w1);
        size_t i = 16;
        while (i + 16 <= n) {
            std::memcpy(&w0, p + i, 8);
            std::memcpy(&w1, p + i + 8, 8);
            h = mix64(h ^ w0, HASH_P1_STR ^ w1);
            i += 16;
        }
        std::memcpy(&w0, p + (n - 16), 8);
        std::memcpy(&w1, p + (n - 8), 8);
        h = mix64(h ^ w0, HASH_P1_STR ^ w1);
        return h;
    }
    return mix64(a ^ HASH_SEED_STR, b ^ HASH_P1_STR);
}

size_t hash(const pstring& s) { return _hash_bytes(data(s), len(s)); }

pstring replace_all(const pstring& s, const pstring& old, const pstring& rep) {
    size_t olen = len(old);
    if (olen == 0) return s;
    size_t slen = len(s);
    pstring result;
    size_t pos = 0;
    size_t found = find(s, old, pos);
    while (found != NPOS) {
        if (found > pos) {
            pstring chunk = substr(s, pos, found - pos);
            append(&result, chunk);
        }
        append(&result, rep);
        pos = found + olen;
        found = find(s, old, pos);
    }
    if (pos < slen) {
        pstring rem = substr(s, pos, slen - pos);
        append(&result, rem);
    }
    return result;
}

// --- operators --------------------------------------------------------------

// THE RECEIVER IS `pstring&`, NOT `pstring*`, and that is forced by C++ rather than chosen. The
// module writes `operator += (string* a, string b)` -- a POINTER receiver, which Phorm's auto-ref
// lets a caller invoke as `s += x`. C++ requires at least one operand of an overloaded operator
// to be of class or enumerated type, so `operator+=(pstring*, const char*)` is ill-formed (both
// operands are pointers) and g++ rejects it outright. A `pstring&` receiver is the exact
// equivalent at the call site, which is what matters: `s += x` reads and performs the same on
// both sides. The `append` FUNCTIONS keep their pointer receivers, matching the module, because
// functions have no such restriction.
pstring operator+(const pstring& a, const pstring& b) { return concat(a, b); }
pstring& operator+=(pstring& a, const pstring& b) { append(&a, b); return a; }
pstring& operator+=(pstring& a, const char* b) { append_cstr(&a, b); return a; }
bool operator==(const pstring& a, const pstring& b) { return compare(a, b) == 0; }
bool operator!=(const pstring& a, const pstring& b) { return compare(a, b) != 0; }
bool operator<(const pstring& a, const pstring& b) { return compare(a, b) < 0; }
bool operator<=(const pstring& a, const pstring& b) { return compare(a, b) <= 0; }
bool operator>(const pstring& a, const pstring& b) { return compare(a, b) > 0; }
bool operator>=(const pstring& a, const pstring& b) { return compare(a, b) >= 0; }
bool operator==(const pstring& a, const char* b) { return compare(a, pstring(b)) == 0; }
bool operator!=(const pstring& a, const char* b) { return compare(a, pstring(b)) != 0; }

// `operator[]` returns a POINTER, matching the module (`[] (string s, size_t i) -> char*`), for
// the same reason every other ported container's does: auto-deref makes it read like a value on
// the Phorm side.
char* index_of(pstring* s, size_t i) { return data(s) + i; }

// --- pstring_view -----------------------------------------------------------
//
// A pointer and a length, 16 bytes, matching the module's measured sizeof(string_view) == 16.
// Non-owning: every view borrows, so nothing here allocates except `to_string` and the `split`
// result array.
//
// THE RETURN TYPE FOLLOWS THE ARGUMENT TYPE, which is the module's rule and the one thing most
// likely to be got wrong: `substr` on a `string` yields a `string`, on a view yields a view, and
// `split` ALWAYS yields views regardless of which it was handed. That is why `split(string)`
// forwards to the view core rather than being a second implementation.

struct pstring_view {
    char* ptr;
    size_t length;

    pstring_view() : ptr(nullptr), length(0) {}
    pstring_view(const pstring_view& src) : ptr(src.ptr), length(src.length) {}
    pstring_view& operator=(const pstring_view& src) {
        ptr = src.ptr;
        length = src.length;
        return *this;
    }
    // `const char*` in, `char*` held: the module's view is over mutable bytes and its `[]` hands
    // back a `char*`. Borrowing from a literal is the common case, so the cast is here once
    // rather than at every call site.
    explicit pstring_view(const char* s)
        : ptr(const_cast<char*>(s)), length(s == nullptr ? 0 : cstr_len(s)) {}
    pstring_view(const char* s, size_t n) : ptr(const_cast<char*>(s)), length(n) {}
    // From a string: borrows its buffer, so the view dies with the string.
    explicit pstring_view(const pstring& s)
        : ptr(const_cast<char*>(data(s))), length(len(s)) {}
};

size_t len(const pstring_view& sv) { return sv.length; }
char* data(const pstring_view& sv) { return sv.ptr; }
bool empty(const pstring_view& sv) { return sv.length == 0; }
char charAt(const pstring_view& sv, size_t i) { return sv.ptr[i]; }
char front(const pstring_view& sv) { return sv.ptr[0]; }
char back(const pstring_view& sv) { return sv.ptr[sv.length - 1]; }
char* index_of(const pstring_view& sv, size_t i) { return sv.ptr + i; }

pstring to_string(const pstring_view& sv) { return pstring(sv.ptr, sv.length); }
pstring_view view(const pstring& s) { return pstring_view(s); }

pstring_view subview(const pstring_view& sv, size_t start, size_t n) {
    if (start >= sv.length) return pstring_view(sv.ptr + sv.length, 0);
    // Overflow-safe clamp, same reasoning as substr(pstring) above.
    if (n > sv.length - start) n = sv.length - start;
    return pstring_view(sv.ptr + start, n);
}

pstring_view subview(const pstring_view& sv, size_t start) {
    if (start >= sv.length) return pstring_view(sv.ptr + sv.length, 0);
    return pstring_view(sv.ptr + start, sv.length - start);
}

pstring_view substr(const pstring_view& sv, size_t start) { return subview(sv, start); }
pstring_view substr(const pstring_view& sv, size_t start, size_t n) {
    return subview(sv, start, n);
}

// The chop family MUTATES the view and returns the removed part -- the module's shape, and what
// makes a view usable as a cursor.
pstring_view chop_left(pstring_view* sv, size_t n) {
    if (n > sv->length) n = sv->length;
    pstring_view head(sv->ptr, n);
    sv->ptr += n;
    sv->length -= n;
    return head;
}

pstring_view chop_right(pstring_view* sv, size_t n) {
    if (n > sv->length) n = sv->length;
    pstring_view tail(sv->ptr + (sv->length - n), n);
    sv->length -= n;
    return tail;
}

size_t find(const pstring_view& s, char c, size_t start) {
    if (start >= s.length) return NPOS;
    const void* hit = std::memchr(s.ptr + start, static_cast<unsigned char>(c), s.length - start);
    return hit == nullptr ? NPOS : static_cast<size_t>(static_cast<const char*>(hit) - s.ptr);
}

size_t find(const pstring_view& s, char c) { return find(s, c, 0); }

size_t find(const pstring_view& s, const pstring_view& needle, size_t start) {
    if (needle.length == 0) return start;
    if (start + needle.length > s.length) return NPOS;
    const char* hay = s.ptr + start;
    size_t avail = s.length - start;
    while (avail >= needle.length) {
        const void* hit =
            std::memchr(hay, static_cast<unsigned char>(needle.ptr[0]), avail - needle.length + 1);
        if (hit == nullptr) return NPOS;
        const char* at = static_cast<const char*>(hit);
        if (std::memcmp(at, needle.ptr, needle.length) == 0) {
            return static_cast<size_t>(at - s.ptr);
        }
        avail -= static_cast<size_t>(at - hay) + 1;
        hay = at + 1;
    }
    return NPOS;
}

size_t find(const pstring_view& s, const pstring_view& needle) { return find(s, needle, 0); }
size_t find(const pstring_view& s, const char* needle) {
    return find(s, pstring_view(needle), 0);
}

size_t rfind(const pstring_view& s, char c) {
    if (s.length == 0) return NPOS;
    size_t i = s.length - 1;
    for (;;) {
        if (s.ptr[i] == c) return i;
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

size_t rfind(const pstring_view& s, const pstring_view& needle) {
    if (needle.length == 0) return s.length;
    if (needle.length > s.length) return NPOS;
    size_t i = s.length - needle.length;
    for (;;) {
        if (std::memcmp(s.ptr + i, needle.ptr, needle.length) == 0) return i;
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

size_t find_first_of(const pstring_view& s, const pstring_view& chars) {
    for (size_t i = 0; i < s.length; ++i) {
        for (size_t j = 0; j < chars.length; ++j) {
            if (s.ptr[i] == chars.ptr[j]) return i;
        }
    }
    return NPOS;
}

size_t find_last_of(const pstring_view& s, const pstring_view& chars) {
    if (s.length == 0) return NPOS;
    size_t i = s.length - 1;
    for (;;) {
        for (size_t j = 0; j < chars.length; ++j) {
            if (s.ptr[i] == chars.ptr[j]) return i;
        }
        if (i == 0) break;
        --i;
    }
    return NPOS;
}

int compare(const pstring_view& a, const pstring_view& b) {
    size_t minlen = a.length < b.length ? a.length : b.length;
    if (minlen > 0) {
        int c = std::memcmp(a.ptr, b.ptr, minlen);
        if (c != 0) return c;
    }
    if (a.length < b.length) return -1;
    if (a.length > b.length) return 1;
    return 0;
}

bool starts_with(const pstring_view& s, const pstring_view& prefix) {
    if (prefix.length > s.length) return false;
    if (prefix.length == 0) return true;
    return std::memcmp(s.ptr, prefix.ptr, prefix.length) == 0;
}

bool ends_with(const pstring_view& s, const pstring_view& suffix) {
    if (suffix.length > s.length) return false;
    if (suffix.length == 0) return true;
    return std::memcmp(s.ptr + (s.length - suffix.length), suffix.ptr, suffix.length) == 0;
}

bool contains(const pstring_view& s, const pstring_view& sub) {
    return find(s, sub) != NPOS;
}

bool operator==(const pstring_view& a, const pstring_view& b) { return compare(a, b) == 0; }
bool operator!=(const pstring_view& a, const pstring_view& b) { return compare(a, b) != 0; }
bool operator<(const pstring_view& a, const pstring_view& b) { return compare(a, b) < 0; }
bool operator<=(const pstring_view& a, const pstring_view& b) { return compare(a, b) <= 0; }
bool operator>(const pstring_view& a, const pstring_view& b) { return compare(a, b) > 0; }
bool operator>=(const pstring_view& a, const pstring_view& b) { return compare(a, b) >= 0; }

pstring_view trim_left(const pstring_view& sv) {
    size_t start = 0;
    while (start < sv.length && is_space(sv.ptr[start])) ++start;
    return subview(sv, start);
}

pstring_view trim_right(const pstring_view& sv) {
    size_t end_ = sv.length;
    while (end_ > 0 && is_space(sv.ptr[end_ - 1])) --end_;
    return subview(sv, 0, end_);
}

pstring_view trim(const pstring_view& sv) { return trim_left(trim_right(sv)); }

size_t hash(const pstring_view& sv) { return _hash_bytes(sv.ptr, sv.length); }

// ALWAYS yields VIEWS, even from a `string`, which is the module's rule. Note the loop always
// pushes a final segment, so "a,b," splits to three with an empty last -- matching Phorm rather
// than dropping trailing empties.
Array<pstring_view> split(const pstring_view& sv, char delim) {
    Array<pstring_view> out;
    size_t start = 0;
    for (;;) {
        size_t idx = find(sv, delim, start);
        if (idx == NPOS) {
            push(out, subview(sv, start));
            break;
        }
        push(out, subview(sv, start, idx - start));
        start = idx + 1;
    }
    return out;
}

Array<pstring_view> split(const pstring& s, char delim) {
    return split(pstring_view(s), delim);
}

pstring* append(pstring* s, const pstring_view& sv) {
    return append(s, sv.ptr, sv.length);
}

// --- to_string / to_hex -----------------------------------------------------
//
// snprintf on both sides, with the module's exact format strings. The module binds `_snprintf`
// from msvcrt on Windows because ucrtbase exports no conformant `snprintf`; a C++ TU gets the
// header-inline one, so the two are not the identical symbol -- but they are the same formatter
// doing the same conversion, which is what the row measures. Widths and specifiers are copied
// verbatim so the OUTPUT is byte-identical, which the checksum depends on.

pstring to_string(int val) {
    char buf[32];
    int n = std::snprintf(buf, 32, "%d", val);
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_string(size_t val) {
    char buf[32];
    int n = std::snprintf(buf, 32, "%llu", static_cast<unsigned long long>(val));
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_string(int64_t val) {
    char buf[32];
    int n = std::snprintf(buf, 32, "%lld", static_cast<long long>(val));
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_string(double val) {
    char buf[32];
    int n = std::snprintf(buf, 32, "%g", val);
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_string(float val) { return to_string(static_cast<double>(val)); }
pstring to_string(bool val) { return pstring(val ? "true" : "false"); }
pstring to_string(char val) { return pstring(&val, 1); }
pstring to_string(const char* s) { return pstring(s); }
pstring to_string(const pstring& s) { return s; }

pstring to_hex(uint64_t val) {
    char buf[24];
    int n = std::snprintf(buf, 24, "%016llX", static_cast<unsigned long long>(val));
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_hex(uint32_t val) {
    char buf[24];
    int n = std::snprintf(buf, 24, "%08X", val);
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_hex(uint16_t val) {
    char buf[24];
    int n = std::snprintf(buf, 24, "%04X", val);
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_hex(uint8_t val) {
    char buf[24];
    int n = std::snprintf(buf, 24, "%02X", val);
    return pstring(buf, static_cast<size_t>(n));
}

pstring to_hex(int val) { return to_hex(static_cast<uint32_t>(val)); }

// The generic append + `<<` chain. The module spells these `append<T>` and `operator<<`, both
// forwarding to to_string; `<<` is the left-associative surface that chains in one expression.
template <class T>
pstring* append(pstring* s, const T& x) {
    pstring tmp = to_string(x);
    return append(s, tmp);
}

// Same `pstring&` receiver as `+=` and for the same reason. Returning the reference is what
// makes `s << a << b` chain in one expression, which is the module's stated purpose for `<<`.
pstring& operator<<(pstring& s, const pstring& x) { append(&s, x); return s; }
pstring& operator<<(pstring& s, const char* x) { append_cstr(&s, x); return s; }
pstring& operator<<(pstring& s, char x) { push_back(&s, x); return s; }

template <class T>
pstring& operator<<(pstring& s, const T& x) { append(&s, x); return s; }

// --- escape_cstr ------------------------------------------------------------
//
// Public API and used by the sigil handler on the Phorm side; ported because it is exported, not
// because the port needs it.
pstring escape_cstr(const pstring& s) {
    pstring out;
    reserve(&out, len(s) + 16);
    size_t n = len(s);
    for (size_t i = 0; i < n; ++i) {
        char c = data(s)[i];
        if (c == '\\')                 append_cstr(&out, "\\\\");
        else if (c == '"')             append_cstr(&out, "\\\"");
        else if (c == '\n')            append_cstr(&out, "\\n");
        else if (c == '\r')            append_cstr(&out, "\\r");
        else if (c == '\t')            append_cstr(&out, "\\t");
        else if (c == '\0')            append_cstr(&out, "\\0");
        else if (static_cast<unsigned char>(c) < 0x20 ||
                 static_cast<unsigned char>(c) == 0x7f) {
            append_cstr(&out, "\\x");
            pstring h = to_hex(static_cast<uint8_t>(c));
            append(&out, h);
        } else {
            push_back(&out, c);
        }
    }
    return out;
}

}  // namespace pstd
