// exercise_string.hpp -- the ONE C++ string exerciser body. Same contract as exercise.hpp and
// exercise_bitset.hpp.
//
// TWO BODIES, because the module has two types -- the same reason exercise_bitset has two.
// Neither is a template: `string` is not generic over an element type, so there is no rung
// ladder here and each body contributes a fixed cost.
//
// THE SEQUENCE IS BUILT TO BE PREDICTABLE IN CLOSED FORM. Every term folded into `acc` is a
// LENGTH, a FLAG, an INDEX, or SSO_MAX -- never a heap capacity after growth, never anything
// address-derived. `capacity` appears only while the string is SSO, where it is exactly SSO_MAX;
// once heap-backed it is Array's growth policy and would be testing the wrong module. `hash`
// contributes only EQUALITY FLAGS, never a value, so a future change to the mix cannot break an
// oracle about strings.
//
//     exercise_string()      == 391
//     exercise_string_view() == 201
//
// derived in README.md and term-by-term in the Phorm twin's running subtotals.
//
// THE SSO BOUNDARY IS THE POINT, crossed deliberately in both directions: a 5-byte string grows
// past 14 into the heap, and shrink_to_fit brings a short heap string back inline. Those are
// where every accessor must consult `info` rather than a fixed field.
//
// Kept in lockstep with exercise_string.phorm: same operations, same order.
#include "string.hpp"

namespace pbench {

size_t exercise_string() {
    using namespace pstd;
    size_t acc = 0;

    // --- construction and the SSO arm -------------------------------------
    pstring s("hello");
    acc += len(s);                                        // +5
    if (is_sso(s)) acc += 1;                              // +1
    acc += capacity(s);                                   // +14  (SSO_MAX, fixed)
    if (!empty(s)) acc += 1;                              // +1
    if (charAt(s, 1) == 'e') acc += 1;                    // +1
    if (front(s) == 'h') acc += 1;                        // +1
    if (back(s) == 'o') acc += 1;                         // +1
                                                          // running 24

    // --- grow ACROSS the SSO boundary --------------------------------------
    append_cstr(&s, " world and then more!");
    acc += len(s);                                        // +26
    if (!is_sso(s)) acc += 1;                             // +1
                                                          // running 51

    // --- search, BOTH dispatch arms ---------------------------------------
    acc += find(s, pstring("world"));                     // +6   (BMH arm)
    acc += find(s, pstring("and"));                       // +12  (BMH arm)
    acc += find(s, 'o');                                  // +4   (char arm)
    acc += find(s, pstring("lo"));                        // +3   (short arm)
    // The LAST 'o' is the one in "more", at 22 -- not the 'o' in "hello" at 4.
    acc += rfind(s, 'o');                                 // +22
    acc += find_first_of(s, pstring("wd"));               // +6
    acc += find_last_of(s, pstring("wd"));                // +14
    if (contains(s, pstring("then"))) acc += 1;           // +1
    if (find(s, pstring("absent")) == NPOS) acc += 1;     // +1
                                                          // running 120

    // --- comparison -------------------------------------------------------
    if (compare(pstring("abc"), pstring("abc")) == 0) acc += 1;   // +1
    if (compare(pstring("abc"), pstring("abd")) < 0) acc += 1;    // +1
    if (starts_with(s, pstring("hello"))) acc += 1;               // +1
    if (ends_with(s, pstring("more!"))) acc += 1;                 // +1
                                                          // running 124

    // --- transforms, each returning a NEW string ---------------------------
    pstring up = to_upper(s);
    acc += len(up);                                       // +26
    if (charAt(up, 0) == 'H') acc += 1;                   // +1
    pstring low = to_lower(up);
    acc += len(low);                                      // +26
    if (charAt(low, 0) == 'h') acc += 1;                  // +1
    pstring sub = substr(s, 6, 5);
    acc += len(sub);                                      // +5
    if (sub == pstring("world")) acc += 1;                // +1
    pstring cat = concat(pstring("ab"), pstring("cd"));
    acc += len(cat);                                      // +4
    pstring rep = repeat(pstring("xy"), 4);
    acc += len(rep);                                      // +8
    pstring trimmed = trim(pstring("   pad   "));
    acc += len(trimmed);                                  // +3
    pstring rev = reverse(pstring("abcdef"));
    acc += len(rev);                                      // +6
    if (rev == pstring("fedcba")) acc += 1;               // +1
    pstring ra = replace_all(pstring("a-b-c"), pstring("-"), pstring("__"));
    acc += len(ra);                                       // +7
    acc += len(strip_prefix(pstring("pre-body"), pstring("pre-")));   // +4
    acc += len(strip_suffix(pstring("body.ext"), pstring(".ext")));   // +4
                                                          // running 221

    // --- mutation ---------------------------------------------------------
    pstring m("abc");
    push_back(&m, 'd');
    acc += len(m);                                        // +4
    pop_back(&m);
    acc += len(m);                                        // +3
    insert(&m, 1, pstring("XY"));
    acc += len(m);                                        // +5
    erase(&m, 1, 2);
    acc += len(m);                                        // +3
    replace(&m, 1, 1, pstring("ZZZ"));
    acc += len(m);                                        // +5
    resize(&m, 8, '*');
    acc += len(m);                                        // +8
    clear(&m);
    acc += len(m);                                        // +0
    if (empty(m)) acc += 1;                               // +1
                                                          // running 250

    // --- the heap -> SSO transition, which only shrink_to_fit performs -----
    pstring sh("0123456789abcdefghij");                   // 20 bytes -> heap
    if (!is_sso(sh)) acc += 1;                            // +1
    erase(&sh, 10, 10);                                   // 10 bytes, still heap-backed
    acc += len(sh);                                       // +10
    shrink_to_fit(&sh);
    if (is_sso(sh)) acc += 1;                             // +1
    acc += capacity(sh);                                  // +14  (SSO_MAX again)
    acc += len(sh);                                       // +10
                                                          // running 286

    // --- copy and move ----------------------------------------------------
    pstring heapy("a heap-backed string, definitely over fourteen");
    pstring cp = heapy;                                   // deep copy
    acc += len(cp);                                       // +46
    if (cp == heapy) acc += 1;                            // +1
                                                          // running 333

    // --- hash: equality FLAGS only, never a value -------------------------
    if (hash(pstring("hello")) == hash(pstring("hello"))) acc += 1;   // +1
    if (hash(pstring("hello")) != hash(pstring("hellp"))) acc += 1;   // +1
    // Two 36-byte keys differing ONLY at byte 17, the middle-block case.
    pstring k1("aaaaaaaaaaaaaaaaaXaaaaaaaaaaaaaaaaaa");
    pstring k2("aaaaaaaaaaaaaaaaaYaaaaaaaaaaaaaaaaaa");
    acc += len(k1);                                       // +36
    if (hash(k1) != hash(k2)) acc += 1;                   // +1
                                                          // running 372

    // --- conversions ------------------------------------------------------
    acc += len(to_string(42));                            // +2
    acc += len(to_string(-7));                            // +2
    acc += len(to_string(true));                          // +4
    acc += len(to_hex(static_cast<uint8_t>(0xAB)));       // +2
    acc += len(to_hex(static_cast<uint32_t>(0xDEADBEEF)));// +8
    if (to_hex(static_cast<uint8_t>(0xAB)) == pstring("AB")) acc += 1;  // +1

    return acc;                                           // 391
}

// The borrowing half. A view allocates nothing, so there is no capacity or SSO term here at all
// -- which is why it is a separate body rather than more lines in the same one.
size_t exercise_string_view() {
    using namespace pstd;
    size_t acc = 0;

    // A NAMED local, never a temporary: a view borrows, and for an SSO string the bytes live in
    // the string object itself, so views into a temporary dangle once the full expression ends.
    // True on both sides.
    pstring backing("the quick brown fox");
    pstring_view sv = view(backing);
    acc += len(sv);                                       // +19
    if (!empty(sv)) acc += 1;                             // +1
    if (charAt(sv, 4) == 'q') acc += 1;                   // +1
    if (front(sv) == 't') acc += 1;                       // +1
    if (back(sv) == 'x') acc += 1;                        // +1
                                                          // running 23

    // --- search over a view -----------------------------------------------
    acc += find(sv, 'q');                                 // +4
    acc += find(sv, pstring_view("brown"));               // +10
    acc += rfind(sv, 'o');                                // +17
    acc += find_first_of(sv, pstring_view("xq"));         // +4
    acc += find_last_of(sv, pstring_view("xq"));          // +18
    if (find(sv, pstring_view("absent")) == NPOS) acc += 1;   // +1
    if (contains(sv, pstring_view("quick"))) acc += 1;        // +1
                                                          // running 78

    // --- comparison -------------------------------------------------------
    if (starts_with(sv, pstring_view("the"))) acc += 1;       // +1
    if (ends_with(sv, pstring_view("fox"))) acc += 1;         // +1
    if (compare(pstring_view("abc"), pstring_view("abc")) == 0) acc += 1;  // +1
    if (pstring_view("abc") < pstring_view("abd")) acc += 1;  // +1
                                                          // running 82

    // --- subviews and trimming, all borrowing ------------------------------
    acc += len(subview(sv, 4, 5));                        // +5
    acc += len(subview(sv, 10));                          // +9
    acc += len(substr(sv, 4, 5));                         // +5
    pstring padded("   pad   ");
    acc += len(trim(view(padded)));                       // +3
    acc += len(trim_left(view(padded)));                  // +6
    acc += len(trim_right(view(padded)));                 // +6
                                                          // running 116

    // --- chop MUTATES the view and returns what it removed ----------------
    pstring chopsrc("aa|bb|cc");
    pstring_view cur = view(chopsrc);
    pstring_view head = chop_left(&cur, 3);
    acc += len(head);                                     // +3
    acc += len(cur);                                      // +5
    pstring_view tail = chop_right(&cur, 3);
    acc += len(tail);                                     // +3
    acc += len(cur);                                      // +2
    if (to_string(cur) == pstring("bb")) acc += 1;        // +1
                                                          // running 130

    // --- split ALWAYS yields views, and keeps a trailing empty -------------
    pstring csv("a,bb,ccc");
    Array<pstring_view> parts = split(csv, ',');
    acc += len(parts);                                    // +3
    acc += len(parts.ptr[0]);                             // +1
    acc += len(parts.ptr[1]);                             // +2
    acc += len(parts.ptr[2]);                             // +3
    pstring trail("a,b,");
    Array<pstring_view> tparts = split(trail, ',');
    acc += len(tparts);                                   // +3
    acc += len(tparts.ptr[2]);                            // +0  (the trailing empty)
                                                          // running 142

    // --- materializing a view, and the hash agreeing with the string's -----
    pstring mat = to_string(subview(sv, 4, 5));
    acc += len(mat);                                      // +5
    if (mat == pstring("quick")) acc += 1;                // +1
    if (hash(view(backing)) == hash(backing)) acc += 1;   // +1
    acc += len(backing);                                  // +19

    // --- appending a view to a string -------------------------------------
    pstring dst("head:");
    append(&dst, subview(sv, 4, 5));
    acc += len(dst);                                      // +10
    if (dst == pstring("head:quick")) acc += 1;           // +1
    acc += len(view(dst));                                // +10
    if (len(pstring_view("abc")) == 3) acc += 1;          // +1
    acc += len(to_string(view(dst)));                     // +10
    if (subview(sv, 0, 3) == pstring_view("the")) acc += 1;   // +1

    return acc;                                           // 201
}

}  // namespace pbench
