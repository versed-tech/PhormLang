// Const semantics tests.
//
// The positive, observable-behavior cases (value-const transparency, const
// container-for binder auto-deref, const T* borrow deref) live in
// scripts/selftests/const_selftest.phorm. What remains here is the negative
// half of const's contract: writes to a const lvalue / laundering const away
// must be rejected at compile time. Each case parses + type-checks and asserts
// the exact diagnostic — there is no runtime result to check.

#include <transphorm/ast.h>   // Program
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Const - reassigning a const local is rejected", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function main() -> int { const int k = 7; k = 9; return k; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const variable"));
}

TEST_CASE("Const - reassigning a const value param is rejected", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(const int x) -> int { x = 3; return x; }
        function main() -> int { return f(1); }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const variable"));
}

TEST_CASE("Const - writing through a const binder is rejected", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3];
            for a : const v { v = 9; }   // write through const int* pointee
            return a[0];
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const value"));
}

TEST_CASE("Const - passing a const binder to a mutable T* param is rejected", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import array;
        function bump(int* p) -> void { p = p + 1; }
        function main() -> int {
            int[] a = [1, 2, 3];
            for a : const v { bump(v); }   // const int* -/-> int* (borrow contract)
            return a[0];
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("const int*"));
}

// Auto-ref takes the ADDRESS of its argument, so a const value auto-ref'd into a `T*`
// parameter hands the callee write access to it. Run first, the top-level const rule ("a
// const value copies freely") would strip the const, compile `bump(b)` and change the
// caller's const Box (string.phorm's `data(s)` on a const string is the same shape).
TEST_CASE("Const - a const value cannot auto-ref into a mutable T* param", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Box { int v; int w; };
        function bump(Box* b) -> void { b.v = b.v + 1; }
        function f(const Box b) -> void { bump(b); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("const Box"));
}

// A constructor's untyped-pointer bridge (u8* <-> T*) may add pointee const, never drop it: a
// `const Box*` bound to a constructor's plain `u8*` parameter would let it write the Box.
TEST_CASE("Const - a const T* cannot bind a constructor's mutable u8* param", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Box { int v; };
        struct Raw { u8* p; };
        function Raw(u8* p) -> Raw { Raw r; r.p =@ p; return r; }
        function f(const Box* b) -> int { Raw r = Raw(b); return 0; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No matching constructor for 'Raw'"));
}

// The string case: `data` of a const string is the const reader's
// `const char*`, so handing it back as a writable `char*` is refused.
TEST_CASE("Const - data() of a const string is read-only", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import string;
        function f(const string s) -> char* { return data(s); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("const char*"));
}

// `=@` REBINDS a `const char*` -- it writes nothing through it -- so it is legal, as C's
// `p = q` is. Refused as an assignment through the pointer, it would leave a
// pointer-to-const unusable as a field or a loop cursor.
TEST_CASE("Const - a pointer-to-const can be rebound with =@", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct V { const char* ptr; };
        function f(char* a) -> char {
            const char* p = a;
            p =@ a +@ 1;
            V v;
            v.ptr =@ a;
            return *p;
        }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// `+=@` / `-=@` move the pointer, but a plain `+=` adds to the value it points at.
TEST_CASE("Const - a compound write through a pointer-to-const is refused", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(const int* p) -> void { p += 1; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasError("Cannot assign to const value"));
}

// `++` steps the value a pointer points at (`++@` moves the pointer), so it is a write too.
TEST_CASE("Const - an increment through a pointer-to-const is refused", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(const int* p) -> void { ++p; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasError("Cannot assign to const value"));
}

// ...but a write THROUGH it is still refused.
TEST_CASE("Const - a write through a pointer-to-const is refused", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(const char* p) -> void { *p = 'x'; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
}

// A constructor may add const to a pointer argument but not drop it: only a copy
// constructor's own source (`T(T* src)`) reads a `const T*` safely. Otherwise a `const char*`
// binds any constructor's `char*` and so builds a writable view into a const string.
TEST_CASE("Const - a constructor's char* parameter refuses a const char*", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Holder { char* p; };
        function Holder(char* p) -> Holder { Holder h; h.p =@ p; return h; }
        function f(const char* c) -> Holder { return Holder(c); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
}

// A `const T*` reaches a generic `const u8*` but never a mutable `u8*`: a generic-pointer
// rule run BEFORE the pointee-const check would make any const pointer a writable `u8*` (C++
// refuses `const T*` -> `void*` the same way). memcpy's source is `const u8*`, its
// destination `u8*`.
TEST_CASE("Const - a const pointer reaches const u8* but not u8*", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function sink(u8* p) -> void { *p = u8(0); }
        function f(const char* c) -> void { sink(c); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());

    Runtime ok;
    auto okAst = parseProgram(ok, R"(
        function g(char* dst, const char* src) -> void { memcpy(dst, src, 4); }
        function main() -> int { return 0; }
    )", "<input>", ISymbol{});
    REQUIRE(okAst != nullptr);
    ok.typeCheck(*okAst);
    REQUIRE_FALSE(ok.diag.hasErrors());
}

// The other half: a `const T*` parameter still takes a const value by auto-ref.
TEST_CASE("Const - a const value auto-refs into a const T* param", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Box { int v; int w; };
        function peek(const Box* b) -> int { return b.v; }
        function f(const Box b) -> int { return peek(b); }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// A const receiver must NOT bind to a mutable `operator []`. That operator hands
// back a writable pointer INTO a value the caller promised not to modify, so
// accepting it launders the const away silently. The body below reaches the
// cost-based path (an index literal types as `int` while the operator declares
// `size_t`, so the exact lookup misses for an ordinary reason), which must not
// rank const-to-mutable as a viable receiver conversion.
TEST_CASE("Const - a const receiver cannot use a mutable operator []", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Box { int* data; };
        operator [] (Box b, size_t i) -> int* { return b.data +@ i; }
        function write_through(const Box b) -> void { b[0] = 99; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    // And the diagnostic must name the real gap, not claim the type is not
    // subscriptable -- about a type that plainly is -- as skipping the whole
    // user-operator lookup for a const receiver would.
    REQUIRE(rt.diag.hasError("No const 'operator []'"));
    REQUIRE_FALSE(rt.diag.hasError("Subscripted value is not"));
}

// The index's half: a const INDEX of a type needing cleanup cannot bind a mutable
// index parameter, which borrows it. The refusal used to fall through to built-in
// indexing and report the struct as "not array, buffer, pointer, or map"; it names
// the operator, the index type and the const instead.
TEST_CASE("Const - a const index a mutable operator [] parameter refuses is named", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Key { int* p; };
        destructor Key { }
        struct Table { int* data; };
        operator [] (Table* t, Key k) -> int* { return t.data; }
        function get(Table* t, const Key k) -> int { return t[k]; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No 'operator []' of 'Table' takes an index of type"));
    REQUIRE(rt.diag.hasError("a const argument binds only a const parameter"));
    REQUIRE_FALSE(rt.diag.hasError("Subscripted value is not"));
}

// The library's maps take their key const, as C++'s `operator[](const Key&)` does: a
// const key (a field of a const array element, a const local) subscripts a map.
TEST_CASE("Const - umap and omap subscript with a const key", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import string;
        import array;
        import umap;
        import omap;
        function count(const string[] keys) -> int {
            umap<string, int> u;
            omap<string, int> o;
            for 0..i64(len(keys)) : i { ++u[keys[i]]; ++o[keys[i]]; }
            const string k = "a";
            return u[k] + o[k];
        }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// The other half: with a const overload present, a const receiver resolves to it
// rather than being refused. Guards against "fix" by blanket rejection.
TEST_CASE("Const - a const receiver uses the const operator [] when one exists", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Box { int* data; };
        operator [] (Box b, size_t i) -> int* { return b.data +@ i; }
        operator [] (const Box b, size_t i) -> const int* { return b.data +@ i; }
        function read_only(const Box b) -> int { return b[0]; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// A const container iterates with a for-each through its const begin/end: the element binds
// as `const T*` and the cursor (a `const T*` too) advances. A for-each looking for an iterator
// type on the CONST wrapper finds none and falls to the elem()/key()/value() fallback, which
// refuses it.
TEST_CASE("Const - a const container iterates with a for-each", "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        function sum(int[] const xs) -> int { int s = 0; for xs : x { s += x; } return s; }
        function lens(const Array<string> names) -> size_t {
            size_t n = 0;
            for names : nm, i { n += len(nm) * (i + 1); }
            return n;
        }
        function main() -> int {
            int[] a = [1, 2, 3, 4];
            string[] b = ["ab", "cde"];
            return sum(a) * 100 + int(lens(b));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1008);
}

// ...and its element stays read-only.
TEST_CASE("Const - a const container's for-each element is read-only", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function bump(const Array<int> xs) -> void { for xs : x { x = 5; } }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const value"));
}

// A container whose begin/end take it by POINTER (a small view, spared the copy by value,
// as `span`'s are) iterates with a for-each, mutable and const, the element of a view of
// const elements read through `const T*`. The iterable protocol matched only a by-value
// receiver, so such a container fell to the begin()/end() fallback, which refuses it.
TEST_CASE("Const - a container with pointer-receiver begin/end iterates with a for-each", "[const][exec]") {
    auto result = Runtime().run(R"(
        struct<T> Run { T* ptr; size_t length; }
        function<T> begin(Run<T>* r) -> T* { return r.ptr; }
        function<T> end(Run<T>* r) -> T* { return r.ptr +@ r.length; }
        function<T> begin(const Run<T>* r) -> const T* { return r.ptr; }
        function<T> end(const Run<T>* r) -> const T* { return r.ptr +@ r.length; }
        function bump(Run<int> r) -> void { for r : x { x += 1; } }
        function sum(const Run<int> r) -> int { int s = 0; for r : x { s += x; } return s; }
        function sum_ro(const Run<const int> r) -> int { int s = 0; for r : x, i { s += x * int(i + 1); } return s; }
        function main() -> int {
            int<3> b = [1, 2, 3];
            Run<int> r; r.ptr =@ &b[0]; r.length = 3;
            bump(r);
            Run<const int> c; c.ptr =@ &b[0]; c.length = 3;
            return sum(r) * 100 + sum_ro(c);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 920);
}

// A POINTER to a const container iterates it too, as a pointer to a mutable one does. The
// pointer is turned into its pointee only when the pointee is iterable, and a test reading
// the const wrapper, which has no iterator type, would send `for p : x` over a
// `const Array<int>*` to the begin()/end() fallback, which refuses it.
TEST_CASE("Const - a pointer to a const container iterates with a for-each", "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        function sum(const Array<int>* xs) -> int { int s = 0; for xs : x { s += x; } return s; }
        function lens(const Array<string_view>* names) -> size_t {
            size_t n = 0;
            for names : nm, i { n += len(nm) * (i + 1); }
            return n;
        }
        function om(const omap<int, int>* m) -> int { int s = 0; for m : k, v { s += v - k; } return s; }
        function us(const uset<int>* s) -> int { int t = 0; for s : x { t += x; } return t; }
        function main() -> int {
            int[] a = [1, 2, 3, 4];
            string_view[] b; push(b, "ab"); push(b, "cde");
            omap<int, int> m; m[1] = 11; m[2] = 22;
            uset<int> s; add(s, 5); add(s, 7);
            return sum(&a) * 1000 + int(lens(&b)) * 100 + om(&m) + us(&s);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 10842);
}

// The containers whose iterator's `!=` and accessors take the iterator by POINTER (omap,
// oset, umap, uset: no copy of a large cursor) carry the iterator traits as a by-value
// protocol does. Matching `!=(Iter, Iter)` and `key(Iter)` by exact type only would leave
// these four never ITERABLE, reached only through the begin/end fallback, which refuses a
// pointer to a const one.
TEST_CASE("Const - a pointer-receiver iterator protocol sets the iterator traits",
          "[const][exec][traits]") {
    auto result = Runtime().run(R"(
        import std;
        function main() -> int {
            int r = 0;
            #if (hasTrait<omap<int, int>>("ITERABLE") && hasTrait<omap<int, int>>("KEY_VALUE"))
            r += 1;
            #endif
            #if (hasTrait<umap<int, int>>("ITERABLE") && hasTrait<umap<int, int>>("KEY_VALUE"))
            r += 10;
            #endif
            #if (hasTrait<oset<int>>("ITERABLE") && hasTrait<oset<int>>("SET_LIKE"))
            r += 100;
            #endif
            #if (hasTrait<uset<int>>("ITERABLE") && hasTrait<uset<int>>("SET_LIKE"))
            r += 1000;
            #endif
            return r;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1111);
}

// A pointer to const auto-derefs into a generic's const parameter, as into a plain
// function's. Deduction strips the parameter's top-level const; handing the argument's
// pointee over still wrapped in ITS const, the same-template match would refuse the
// wrapper: `len(m)` on a `const omap*` finding no overload while `len(m)` on an `omap*` and
// a plain `f(const S)` from a `const S*` both resolve.
TEST_CASE("Const - a pointer to const auto-derefs into a generic const parameter",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct<T> G { T v; }
        function<T> g(const G<T> s) -> T { return s.v; }
        function viaG(const G<int>* p) -> int { return g(p); }
        function viaLen(const omap<int, int>* m) -> int { return int(len(m)); }
        function viaBegin(const omap<int, int>* m) -> int {
            OMapConstIter<int, int> it = begin(m);
            return key(&it);
        }
        function viaContains(const uset<int>* s) -> int { return contains(s, 7) ? 1 : 0; }
        function main() -> int {
            G<int> t; t.v = 4;
            omap<int, int> m; m[3] = 30; m[5] = 50;
            uset<int> s; add(s, 7);
            return viaG(&t) * 1000 + viaLen(&m) * 100 + viaBegin(&m) * 10 + viaContains(&s);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 4231);
}

// A const argument resolves to the const overload whatever was specialized before it.
// Dropping a value's top-level const scores 0, so trying the generic templates only when no
// concrete overload scores 0 would let a const map's `begin` take a `begin<int,int>(omap)` a
// mutable call had minted, and hand out a writable iterator.
TEST_CASE("Const - a const argument takes the const overload after a mutable one is specialized",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        function first(omap<int, int>* m) -> int { OMapIter<int, int> it = begin(m); return key(&it); }
        function viaVal(const omap<int, int> m) -> int { OMapConstIter<int, int> it = begin(m); return key(&it); }
        function viaPtr(const omap<int, int>* m) -> int { OMapConstIter<int, int> it = begin(m); return key(&it); }
        function main() -> int {
            omap<int, int> m; m[3] = 30;
            return first(&m) * 100 + viaVal(m) * 10 + viaPtr(&m);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 333);
}

TEST_CASE("Const - a pointer to a const container's for-each element is read-only",
          "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function bump(const Array<int>* xs) -> void { for xs : x { x = 5; } }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const value"));
}

// The struct-iterator containers have a const iterator each (C++'s const_iterator), which a
// const source's for-each resolves through the const begin/end. The trees are sized past one
// node so the B-tree walks climb and descend, and the ordered ones check their order.
TEST_CASE("Const - const maps and sets iterate with a for-each", "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        function um(const umap<int, int> m) -> int { int s = 0; for m : k, v { s += v - k; } return s; }
        function om(const omap<int, int> m) -> int {
            int s = 0; int prev = -1;
            for m : k, v { if (k <= prev) { return -1; } prev = k; s += v; }
            return s;
        }
        function us(const uset<int> s) -> int { int t = 0; for s : x { t += x; } return t; }
        function os(const oset<int> s) -> int {
            int t = 0; int prev = -1;
            for s : x { if (x <= prev) { return -1; } prev = x; t += x; }
            return t;
        }
        function main() -> int {
            umap<int, int> a; omap<int, int> b; uset<int> c; oset<int> d;
            for 0..2000 : i {
                int n = int(i);
                a[n] = 2 * n; b[n] = n; add(c, n); add(d, (n * 7919) % 2000);
            }
            int sum = 1999000;
            return (um(a) - sum) + (om(b) - sum) + (us(c) - sum) + (os(d) - sum);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// ...and a const map's value is read-only: its const iterator's `value` is `const V*`.
TEST_CASE("Const - a const map's for-each value is read-only", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function clear(const omap<int, int> m) -> void { for m : k, v { *v = 0; } }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const"));
}

// A map's key binding points at the key, const in a mutable map too: changing a key in place
// would break its bucket or its order. A set's element binding the same.
TEST_CASE("Const - a map's for-each key and a set's element are read-only", "[const][typecheck]") {
    auto refused = [](const char* body) {
        Runtime rt;
        typeCheckProgram(rt, (Strng(R"(
            import std;
            )") + body + R"(
            function main() -> int { return 0; }
        )"));
        INFO(body);
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("Cannot assign to const"));
    };
    refused("function f(umap<int, int> m) -> void { for m : k, v { *k = 0; } }");
    refused("function f(omap<int, int> m) -> void { for m : k, v { *k = 0; } }");
    refused("function f(uset<int> s) -> void { for s : x { *x = 0; } }");
    refused("function f(oset<int> s) -> void { for s : x { *x = 0; } }");
}

// A const T* buffer and a const buffer of T* are different types: named alike ("const N*<4>"),
// declaring the first would turn every read of the second's elements const. omap's const iterator holds the first; a const omap iterator holds the
// second.
TEST_CASE("Const - a buffer of pointers-to-const is not a const buffer of pointers",
          "[const][typecheck][regression]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct N { int v; }
        struct MIter { N*<4> stack; }
        struct CIter { const N*<4> stack; }
        function get(MIter* it) -> int { N* n = it.stack[0]; return n.v; }
        function main() -> int { CIter c; return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// Adding const to a buffer's elements through a pointer is adding const, as C++'s
// qualification conversion through an array (`int (*)[4]` -> `const int (*)[4]`): the
// elements are inline, so `const int<4>` and `int<4> const` are the same read-only bytes.
// `int<4>*` binds a `const int<4>*` parameter as `int*` and a struct pointer do. Removing it
// stays refused.
TEST_CASE("Const - a pointer to a buffer takes const on its elements", "[const][exec]") {
    auto result = Runtime().run(R"(
        function second(const int<4>* p) -> int { return (*p)[1]; }
        function main() -> int {
            int<4> b;
            b[1] = 5;
            return second(&b) - 5;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Const - a pointer to a const-element buffer does not drop the const", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(int<4>* p) -> int { (*p)[0] = 1; return 0; }
        function g(const int<4>* p) -> int { return f(p); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
}

// `auto` copies, so it drops the initializer's top-level const -- and a `T* const` read
// through something const deduces `T*` (const is shallow): a cursor that moves.
TEST_CASE("Const - auto from a pointer read through const is a movable pointer", "[const][exec]") {
    auto result = Runtime().run(R"(
        struct N { int v; N* next; }
        function walk(const N* start) -> int {
            int s = 0;
            auto n = start.next;
            while (n !=@ null) { s += n.v; n =@ n.next; }
            return s;
        }
        function main() -> int {
            N c; c.v = 3; N b; b.v = 2; b.next =@ &c; N a; a.v = 1; a.next =@ &b;
            return walk(&a) - 5;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A rebind may not drop the pointee's const. Matched on keys with the pointee const stripped
// from both sides, `=@` would accept `char* =@ const char*`.
TEST_CASE("Const - a rebind cannot drop the pointee's const", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function f(const char* c) -> char { char* m; m =@ c; return *m; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("would drop the const"));
}

// A pointer cast keeps the pointee's const: `T*(c)` of a `const` pointer is a `const T*`,
// so a read through it compiles and a write does not. Otherwise `T*(ctx)` would silently
// make writable a pointer the implicit conversion refuses (`const u8*` -> `T*`).
TEST_CASE("Const - a pointer cast keeps the pointee's const", "[const][typecheck]") {
    struct Case { const char* source; const char* error; };
    const Case drops[] = {
        {"function f(const int* c) -> int { int* m = int*(c); return *m; }",
         "of type 'int*' with value of type 'const int*'"},
        {"function f(const u8* c) -> int { int* m = int*(c); return *m; }",
         "of type 'int*' with value of type 'const int*'"},
        {"function f(const int* c) -> int { u8* m = u8*(c); return 0; }",
         "of type 'u8*' with value of type 'const u8*'"},
        {"struct Box { const int* p; } function f(const Box* b) -> int { int* m = int*(b.p); return *m; }",
         "of type 'int*' with value of type 'const int*'"},
        {"function f(const int* c) -> int { *int*(c) = 5; return 0; }",
         "Cannot assign to const"},
        {"function g(int* p) -> int { return *p; } function f(const int* c) -> int { return g(int*(c)); }",
         "expected 'int*' but got 'const int*'"},
    };
    for (const Case& c : drops) {
        Runtime rt;
        typeCheckProgram(rt, Strng(c.source) + " function main() -> int { return 0; }");
        INFO(c.source);
        REQUIRE(rt.diag.hasError(c.error));
    }
}

// Const is SHALLOW, as in C and C++: a pointer field read through a const
// struct is an `int* const` -- the field may not be rebound -- and what it points at is as
// writable as the field's type says. Every route out of it is a writable `int*`.
TEST_CASE("Const - a pointer read through a const struct writes what it points at",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        struct Box { int* p; }
        function g(int* p) -> int { *p += 1; return *p; }
        function f(const Box* b, const Box v) -> int {
            int* m = b.p; *m += 1;            // a copy of the field
            int* n; n =@ b.p; *n += 1;        // a rebind from it
            g(b.p);                           // an argument
            *(b.p +@ 0) += 1;                 // pointer arithmetic on it
            *b.p += 1; b.p[0] += 1;           // through the field itself
            *v.p += 1;                        // through a const struct VALUE's field
            return *b.p;
        }
        function main() -> int {
            int k = 0;
            Box b; b.p =@ &k;
            return f(&b, b) - 7;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);

    // What stays const is the field itself, and a pointee the field's type makes const.
    struct Case { const char* body; const char* error; };
    const Case refused[] = {
        {"struct Box { int* p; } function f(const Box* b, int* q) -> int { b.p =@ q; return 0; }",
         "const"},
        {"struct Box { int* p; } function f(const Box b, int* q) -> int { b.p =@ q; return 0; }",
         "const"},
        {"struct Box { const int* p; } function f(const Box* b) -> int { *b.p = 1; return 0; }",
         "Cannot assign to const"},
        {"struct Box { const int* p; } function f(const Box* b) -> int { int* m = b.p; return *m; }",
         "of type 'int*' with value of type"},
    };
    for (const Case& c : refused) {
        Runtime rt;
        typeCheckProgram(rt, Strng(c.body) + " function main() -> int { return 0; }");
        INFO(c.body);
        REQUIRE(rt.diag.hasError(c.error));
    }
}

// DROPPING const at a BY-VALUE parameter is a copy, which the type checker accepts, and
// for a type with no constructor codegen agrees. `string_view` has constructors, so the
// call path must not go looking for a converting one from 'const string_view' (it would
// throw). Only an OUT-OF-LINE call reaches that search -- the inline binder never asks -- so
// `score` is sized to stay a call (a loop, two call sites; PHORM_INLINE_DEBUG reports
// `-> call`). `_um_find`'s `bucket.key == key` on a const umap, under PHORM_NO_INLINE, has
// this shape.
TEST_CASE("Const - a const value passed to a by-value parameter of a constructible type",
          "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;

        function score(string_view a, string_view b) -> int {
            int n = 0;
            size_t la = len(a);
            size_t lb = len(b);
            for 0..la : i {
                if (i < lb) {
                    if (find(a, substr(b, i, 1)) != NPOS) { ++n; }
                }
            }
            n = n * 10 + int(la);
            n = n * 10 + int(lb);
            return n;
        }

        function probe(const string_view s, string_view t) -> int {
            return score(s, t) + score(t, s);
        }

        function main() -> int {
            string a = string("abcd");
            string b = string("bcx");
            return probe(string_view(a), string_view(b));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // score("abcd","bcx") = 243 ('b','c' found; lengths 4, 3), score("bcx","abcd") = 234.
    CHECK(result.value() == 477);
}

// A copy of a const value drops the const, as in C and C++: const is shallow, so a
// `const P` copies into a `P` whose `int*` is the original's, writable, by every
// route a value is copied. Only a copy constructor refusing a const source stops it (C++'s
// `T(T&)`; "a copy constructor takes a const source only as T(const T* src)" below).
TEST_CASE("Const - a const struct holding a pointer copies into a mutable one",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        struct P { int* p; }
        struct W { P inner; }
        function g(P s) -> int { *s.p += 1; return 0; }
        function ret(const P q) -> P { return q; }
        function f(const P q, const P* pq, const W w) -> int {
            P x = q; *x.p += 1;
            P y; y = q; *y.p += 1;
            P z = ret(q); *z.p += 1;
            g(q);
            g(pq);
            W v = w; *v.inner.p += 1;
            return 0;
        }
        function main() -> int {
            int k = 0;
            P p; p.p =@ &k;
            W w; w.inner = p;
            f(p, &p, w);
            return k - 6;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Const - a copy that reaches nothing writable still drops const", "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct S { int v; }
        struct V { const char* p; size_t n; }
        function byS(S s) -> int { return s.v; }
        function byV(V v) -> int { return int(v.n); }
        function f(const S s, const V v, const string t, int[] const a) -> int {
            S s2 = s; V v2 = v; string t2 = t; int[] a2 = a;
            push(a2, 1); t2 += "?";
            return byS(s) + byV(v) * 10
                 + int(len(t2)) * 10000 + int(len(a2)) * 100000 + s2.v + int(v2.n) - 7;
        }
        function main() -> int {
            S s; s.v = 4; V v; v.p =@ "abc"; v.n = 3;
            string t = "xy"; int[] a = [5, 6];
            int r = f(s, v, t, a);
            // the copies are independent: the originals are unchanged
            if (len(t) != 2 || len(a) != 2) { return -1; }
            return r;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // byS 4, byV 3*10, t2 3*10000, a2 3*100000, then s2.v + v2.n - 7 = 0; t and a still 2 long
    REQUIRE(*result == 330034);
}

// A by-value parameter of a type needing cleanup is a BORROW: the callee receives the
// caller's value by address and its writes reach the caller (reference ch06). So it binds
// as C++'s `T&` does: a const argument only to a `const` parameter. Otherwise a
// `const string` passed to `f(string s)` lets `s += "!"` write a const.
// A container's copy constructor is written once, `T(const T* src)`, and copies elements that
// share mutable data -- a string beside a raw pointer -- from a mutable container and from a
// const one alike. Inserting a const element is a copy too: `push`, `set` and `add` take a
// `const T`, as C++'s `push_back(const T&)` does.
TEST_CASE("Const - a container of pointer-sharing elements copies from mutable and from const",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct Entry { string name; int* target; }
        function copy_const(const Array<Entry> a) -> int {
            Entry[] b = a;
            *b[0].target += 100;
            return int(len(b));
        }
        function main() -> int {
            int x = 1;
            Entry e; e.name = "x"; e.target =@ &x;
            Entry[] a; push(a, e);
            Entry[] b = a;
            *b[0].target = 10;
            const Entry ce = e;
            push(b, ce);
            umap<string, int*> m; m["k"] =@ &x;
            umap<string, int*> n = m;
            const string key = "j";
            set(n, key, &x);
            uset<string> s; add(s, key);
            const int copied = copy_const(a);
            return x + copied * 1000 + int(len(b)) * 10000 + int(len(n)) * 100000
                 + int(len(s)) * 1000000;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // x = 10, then +100 through the const copy: 110; one Entry in a, two in b, two keys, one elem
    REQUIRE(*result == 1221110);
}

TEST_CASE("Const - a borrowed by-value parameter takes a const argument only when const",
          "[const][typecheck]") {
    requireTypeChecks({
        "function g(string s) -> int { s += \"!\"; return 0; } function f(const string t) -> int { return g(t); }",
        "function g(string s) -> int { return 0; } function f(const string* t) -> int { return g(t); }",
        "function g(int[] a) -> int { push(a, 1); return 0; } function f(int[] const a) -> int { return g(a); }",
        "struct N { string s; } function g(N n) -> int { return 0; } function f(const N n) -> int { return g(n); }",
    }, "import std; ", true);
    requireTypeChecks({
        // the parameter is const: nothing reaches the caller's value
        "function g(const string s) -> int { return int(len(s)); } function f(const string t) -> int { return g(t); }",
        "function g(const string s) -> int { return int(len(s)); } function f(const string* t) -> int { return g(t); }",
        // a conversion builds a temporary, which is not a borrow of the const
        "function g(string s) -> int { return int(len(s)); } function f(const char* p) -> int { return g(p); }",
        // a generic deduces T with the const, so its parameter is const
        "function<T> g(T x) -> int { return 0; } function f(const string t) -> int { return g(t); }",
        // a mutable argument binds a mutable borrow as before
        "function g(string s) -> int { s += \"!\"; return 0; } function f(string t) -> int { return g(t); }",
    }, "import std; ", false);
}

// A const value's enum payload is const, as a const struct's field is. It was the payload's
// own type, so `get(v.Obj, k)` on a `const JsonValue v` bound umap's mutable `get` (which
// inserts) to the caller's map.
TEST_CASE("Const - a const enum's payload is const", "[const][typecheck]") {
    requireTypeChecks({
        "enum B { E, F(umap<string, string>) } function f(const B b) -> string { return get(b.F, \"k\"); }",
        "enum B { E, F(string) } function f(const B b) -> int { b.F += \"!\"; return 0; }",
        "enum B { E, F(int[]) } function g(int[] a) -> int { push(a, 1); return 0; } "
        "function f(const B* b) -> int { return g(b.F); }",
    }, "import std; ", true);
    requireTypeChecks({
        "enum B { E, F(umap<string, string>) } function f(const B b) -> int { return lookup(b.F, \"k\") ==@ null ? 0 : 1; }",
        "enum B { E, F(string) } function f(B b) -> int { b.F += \"!\"; return int(len(b.F)); }",
        "enum B { E, F(string) } function f(const B b) -> string { return b.F; }",
    }, "import std; ", false);
}

// `const u8*` is the read-only void*: it rebinds from any `const T*` as `u8*` does from any
// `T*`, and a rebind that would drop the const stays refused.
TEST_CASE("Const - a const u8* rebinds from any const pointer", "[const][typecheck]") {
    {
        Runtime rt;
        typeCheckProgram(rt, "struct S { const u8* q; } function main() -> int { const char* c = null; "
            "const int* ip = null; const u8* b = null; b =@ c; S s; s.q =@ ip; const char* back = null; "
            "back =@ b; return 0; }");
        REQUIRE(!rt.diag.hasErrors());
    }
    {
        Runtime rt;
        typeCheckProgram(rt, "function main() -> int { const char* c = null; u8* b = null; b =@ c; return 0; }");
        REQUIRE(rt.diag.hasError("const"));
    }
}

// A by-value parameter of a TEMPLATE (`Optional<T>`, `Array<T>`) given a const argument is
// decided on the deduced type, as a plain function's is: a type needing no cleanup is copied,
// one needing cleanup is a borrow a const argument may not bind.
TEST_CASE("Const - a generic template parameter takes a const argument when it is a copy",
          "[const][generics][exec]") {
    auto result = Runtime().run(R"(
        import optional;
        struct K { i64? d; }
        function<T> pick(Optional<T> o, T d) -> T { return o.tag == Optional<T>::none ? d : o.value; }
        function main() -> int {
            K kv;
            kv.d = Optional<i64>::value(7);
            const K* k = &kv;
            K empty;
            const K none = empty;
            return int(pick(k.d, 4) * 10 + pick(none.d, 3));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 73);
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function<T> g(T[] a) -> int { push(a, a[0]); return 0; }
        function f(int[] const a) -> int { return g(a); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
}

TEST_CASE("Const - a copy constructor takes a const source only as T(const T* src)",
          "[const][typecheck]") {
    {
        Runtime rt;
        typeCheckProgram(rt, R"(
            struct H { int v; }
            function H(H* src) -> H { H r; r.v = src.v; return r; }
            function f(const H q) -> int { H x = q; return x.v; }
            function main() -> int { return 0; }
        )");
        REQUIRE(rt.diag.hasErrors());
    }
    {
        Runtime rt;
        typeCheckProgram(rt, R"(
            struct H { int* p; }
            function H(const H* src) -> H { H r; r.p =@ alloc(8); *r.p = *src.p; return r; }
            function f(const H q) -> int { H x = q; return *x.p; }
            function main() -> int { return 0; }
        )");
        REQUIRE(!rt.diag.hasErrors());
    }
}

// `registerConst(POINTER(T))` and `registerPointer(CONST(T))` must not both build
// the name "const int*": the type map is keyed by NAME, so two structurally
// different types would share one slot and whichever was registered first would
// silently win for both spellings. A const POINTER is spelled postfix.
//
// Asserting through behaviour rather than the registry: a `const int*` parameter
// must reject a write through it (pointee is const) while remaining usable as a
// value, which is only coherent if the two types are distinct.
TEST_CASE("Const - pointer-to-const and const-pointer are distinct types", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function w(const int* p) -> void { *p = 1; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("const"));
}

// A COPY drops its source's top-level const where nothing reaches through it (C++'s rule
// for `auto` and for a by-value template parameter). Otherwise `auto x = c` over a
// `const double` is itself const, and a generic `function<S> f(S v)` given one deduces
// S = const double, so bit_cast<u64>(c) matches none of its #switch cases.
TEST_CASE("Const - a copy of a const scalar is not const: auto and by-value deduction",
          "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        import memory;
        function<S> kind(S v) -> int {
            #switch (S) {
                case double: return 1;
                case const double: return 2;
                default: return 3;
            }
        }
        struct Pair { int a; double b; }
        function<S> bump(S v) -> S { v.a = v.a + 1; return v; }
        function main() -> int {
            const double c = 1.5;
            auto x = c;
            x = 3.0;
            int bad = 0;
            if (x != 3.0) { bad += 1; }
            if (kind(c) != 1) { bad += 2; }
            if (bit_cast<u64>(c) != 0x3FF8000000000000) { bad += 4; }
            const Pair p = Pair{1, 2.0};
            if (bump(p).a != 2) { bad += 8; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// ...and where the value holds a pointer too: const is shallow, so a copy of a const struct
// is a mutable one sharing the pointee, which is as writable as the pointer's type says.
TEST_CASE("Const - a copy of a const value holding a pointer is not const",
          "[const][exec]") {
    auto result = Runtime().run(R"(
        struct Ref { int* p; }
        function<S> poke(S v) -> void { *v.p += 1; }
        function main() -> int {
            int k = 0;
            const Ref r = Ref{&k};
            auto c = r;
            *c.p += 2;
            c.p =@ null;
            poke(r);
            return k - 3;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// `.tag` of a const payload enum is its tag type, const: `base` must read through the const
// wrapper as `isEnum` / `hasPayload` do, or the tag of a `const Result<...>` comes back as the
// Result itself and `b.tag == Result<string, int>::ok` finds no `==`.
TEST_CASE("Const - the tag of a const payload enum is its tag type", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        function f(int v) -> Result<string, int> {
            if (v < 0) { return Result<string, int>::error("negative"); }
            return Result<string, int>::ok(v);
        }
        function main() -> int {
            int bad = 0;
            const Result<string, int> a = f(3);
            const Result<string, int> b = f(-1);
            if (a.tag != Result<string, int>::ok) { bad += 1; }
            if (b.tag != Result<string, int>::error) { bad += 2; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A buffer literal reaches a `const Array<T>` parameter through Array's generic converting
// ctor, as it reaches a plain `Array<T>` one: adding const is implicit. A converting-ctor
// search taking only a STRUCT would give up on the const target before it looked, failing the
// call while the same call to an `i64[]` parameter runs.
TEST_CASE("Const - a buffer literal converts to a const Array parameter", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        function total(i64[] const v) -> i64 {
            i64 t = 0;
            for v : e { t += *e; }
            return t;
        }
        function two(i64 k, i64[] const v, const Array<i64> w) -> i64 { return k + total(v) + total(w); }
        function main() -> int {
            int bad = 0;
            if (total([1, 2, 3]) != 6) { bad += 1; }
            if (two(1, [1, 2, 3], [4, 5]) != 16) { bad += 2; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// A constructor's `const T` parameter takes a T, as a function's does: adding const is
// implicit. A constructor lookup admitting pointee const (`T*` to `const T*`) but not a
// by-value parameter's would find no constructor for `Box(2, s)` while `plain(2, s)` runs.
TEST_CASE("Const - a constructor's const parameter takes a value", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        struct Shape { i64 m; }
        struct Box { i64 v; }
        function Box(i64 k, const Shape s) -> Box {
            Box b;
            b.v = k + s.m;
            return b;
        }
        function main() -> int {
            Shape s;
            s.m = 5;
            Box b = Box(i64(2), s);
            return int(b.v) - 7;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// The other way: a `const T` value into a constructor's by-value T, which copies it as a
// function call does (compatibility strips a value's top-level const). With only the adding
// direction in the exact pass, `P(t, k)` over two const locals would find no constructor
// while `f(t, k)` runs.
TEST_CASE("Const - a constructor's value parameter takes a const value", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        struct P { bool a; i64 n; }
        function P(bool a, i64 n) -> P {
            P p;
            p.a = a;
            p.n = n;
            return p;
        }
        function f(bool a, i64 n) -> i64 { return a ? n : 0; }
        function main() -> int {
            const bool t = true;
            const i64 k = 3;
            const i64 viaFn = f(t, k);
            P p = P(t, k);
            return int(viaFn - 3) + int(p.n - 3) + (p.a ? 0 : 1);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// Calling through a callable field reads the field, so a const struct allows it, by pointer
// or by value. A member-call rewrite peeling pointers with the const-blind `base` and
// comparing the raw kind would find no callable field on a const struct and fall to UFCS:
// "No member or function 'g'".
TEST_CASE("Const - a callable field is called through a const struct", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        struct H { function_ptr(int) -> int g; }
        function twice(int v) -> int { return 2 * v; }
        function via_mut(H* h) -> int { return h.g(3); }
        function via_const(const H* h) -> int { return h.g(4); }
        function via_val(const H h) -> int { return h.g(5); }
        function main() -> int {
            H h;
            h.g = twice;
            return via_mut(&h) + via_const(&h) + via_val(h) - 24;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

// ...and still a const: the tag of a const value is not written.
TEST_CASE("Const - the tag of a const payload enum cannot be assigned", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function main() -> int {
            const Result<string, int> a = Result<string, int>::ok(3);
            a.tag = Result<string, int>::error;
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("const"));
}

// A local copied from a const borrowed parameter is a COPY. The constructor lookup's
// auto-deref bridge must not take the `const T*` copy source for the move constructor's
// `T&&`: `MDef o = v;` would move out of the caller's value (umap's `set` emptying every
// value it stores).
TEST_CASE("Const - a copy of a const borrowed parameter leaves the caller's value",
          "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        struct MDef { string name; int[] body; }
        #noinline function copy_const(const MDef v) -> int { MDef o = v; return int(len(o.body)); }
        function main() -> int {
            MDef m; m.name = "X"; push(&m.body, 1);
            int copied = copy_const(m);
            umap<string, MDef> macros;
            set(macros, m.name, m);
            return copied * 100 + int(len(m.body)) * 10 + int(len(m.name)) - 111;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A by-value parameter of a type needing cleanup is a borrow, so it needs no copy
// constructor: `Array<Node>` passes to `_grow(Array<T> arr, ...)` though a Node copied only
// from mutable (`Node(Node* src)`) leaves Array<Node> without one (C++'s `T(T&)`).
TEST_CASE("Const - a borrowed parameter needs no copy constructor", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        struct Node { int id; Node[] kids; }
        function Node(Node* src) -> Node {
            Node r; r.id = src.id;
            for 0..len(src.kids) : i { push_empty(&r.kids).id = src.kids[i].id; }
            return r;
        }
        function count(Node[] ns) -> int { return int(len(ns)); }
        function main() -> int {
            Node root; root.id = 1;
            push_empty(&root.kids).id = 2;
            push_empty(&root.kids).id = 3;
            return count(root.kids) - 2;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// An OVERLOADED name whose candidates all refuse the call reports them. The binding a
// function declaration makes of its own name is not a shadowing variable; taken for one, the
// callable-value path that follows can only say "Cannot resolve function name".
TEST_CASE("Const - an overloaded name refusing a const argument names its overloads",
          "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        struct HK { int a; int[] t; }
        function hash(HK k) -> size_t { return size_t(k.a); }
        function f(const HK k) -> size_t { return hash(k); }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No matching overload for 'hash'"));
    REQUIRE_FALSE(rt.diag.hasError("Cannot resolve function name"));
}

// A const global is used as a const value, so its elements are read-only, as in C. A declared
// const reaching only the global's own assignment would let `T[0] = 5` write the table and
// `&T[0]` hand out a mutable pointer into it.
TEST_CASE("Const - an element of a const global buffer cannot be assigned", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        const u32<3> T = [1, 2, 3];
        function main() -> int { T[0] = 5; return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("the target's type is 'const u32'"));
}

TEST_CASE("Const - an element of a const global buffer gives only a const pointer",
          "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        const u32<3> T = [1, 2, 3];
        function main() -> int { u32* p = &T[0]; return int(*p); }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("with value of type 'const u32*'"));
}

TEST_CASE("Const - an element of a const global Array cannot be assigned", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import array;
        const int[] G = [1, 2, 3];
        function main() -> int { G[0] = 4; return G[0]; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("the target's type is 'const int'"));
}

// Const written on both sides of a typesuffix array is one const, as a repeated cv-qualifier is in
// C and C++: `const double[] const` is `const Array<double>`, and indexes as it does. As a const
// of a const, the subscript's user-type lookup (testing the kind through one unwrap) would not
// see it as a struct and report the array as "not array, buffer, pointer, or map".
TEST_CASE("Const - const written twice is one const", "[const][exec]") {
    auto result = Runtime().run(R"(
        import array;
        function f(const double[] const v) -> double { return v[1]; }
        function main() -> int {
            double[] a = [1.5, 2.5];
            return f(a) == 2.5 ? 7 : 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

// The type suffix applies before a leading const, so `const int[]` is `const Array<int>`: its
// readers bind and its writers do not.
TEST_CASE("Const - const int[] is a const Array<int>", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import array;
        function main() -> int { const int[] a = [1, 2]; push(a, 3); return int(len(a)) + a[1]; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("argument types (array.const Array<int>, int)"));
}

// `const auto`: the deduced type, made const. It did not parse in a function (parseType read
// `const` and wanted a type name), and the const of a global one had nothing to carry it.
TEST_CASE("Const - a const auto local is const", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        function main() -> int { const auto k = 7; k = 9; return k; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const variable"));
}

TEST_CASE("Const - a const auto global is const", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        const auto K = 7;
        function main() -> int { K = 9; return K; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot assign to const variable"));
}

// An auto global was declared nowhere: its deduction stored the type in the node before the
// test meant to declare it ran, so the first use was "Undefined variable".
TEST_CASE("Const - an auto global is declared, from a literal or a call", "[const][exec]") {
    auto result = Runtime().run(R"(
        function five() -> int { return 5; }
        auto SEVEN = 7;
        const auto FIVE = five();
        function main() -> int { SEVEN = SEVEN + 1; return SEVEN + FIVE - 13; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A table written once, as an auto buffer of struct literals, and a struct sized by its length.
// Three things had to change: the literal-only auto global is deduced as it is registered (so a
// struct below it sees its type), the struct field's last-chance fold is written back (it only
// reported), and the registry drops the struct's stale deferred entry (whose replay put the
// unsized field back).
TEST_CASE("Const - a struct field sized by len() of a const auto table", "[const][exec]") {
    auto result = Runtime().run(R"(
        struct Verdict { const char* name; bool passes; }
        const auto VERDICTS = [Verdict{"OK", true}, Verdict{"FAILED", false}, Verdict{"other", false}];
        struct Tally { int<len(VERDICTS)> by; }
        function main() -> int {
            Tally t;
            int passing = 0;
            for VERDICTS : v, k { if (v.passes) { ++passing; } ++t.by[k]; }
            return int(sizeof<Tally>()) - 12 + int(len(t.by)) - 3 + passing - 1 + t.by[2] - 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Const - a struct sized by a table declared below it is refused", "[const][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Verdict { const char* name; bool passes; }
        struct Tally { int<len(VERDICTS)> by; }
        const auto VERDICTS = [Verdict{"OK", true}];
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("is not a compile-time constant"));
}

// A table of enum variants is made of literals too: deduced as it is registered, it sizes a
// struct below it. It waited for the statement pass, after the struct was laid out, and the
// field's length was "not a compile-time constant".
TEST_CASE("Const - a struct field sized by len() of a const auto table of enum variants", "[const][exec]") {
    auto result = Runtime().run(R"(
        enum Goal : u8 { vpip, pfr, wtsd }
        const auto GOALS = [Goal::vpip, Goal::pfr, Goal::wtsd];
        struct Scored { bool<len(GOALS)> on; }
        function main() -> int {
            Scored s;
            int at = 0;
            for GOALS : g, k { if (*g == Goal::wtsd) { s.on[k] = true; at = int(k); } }
            return int(sizeof<Scored>()) - 3 + int(len(s.on)) - 3 + at - 2 + (s.on[2] ? 0 : 1);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A function's parameter and return types sized by len() of a table: never folded (only
// declarations were), the parameter was `i64<expr:...>` and matched no argument.
TEST_CASE("Const - a signature sized by len() of a table", "[const][exec]") {
    auto result = Runtime().run(R"(
        enum Goal : u8 { vpip, pfr, wtsd }
        const auto GOALS = [Goal::vpip, Goal::pfr, Goal::wtsd];
        const int<2> PAIR = [1, 2];
        function sum(const i64<len(GOALS)> x) -> i64 { return x[0] + x[1] + x[2]; }
        function bump(i64<len(GOALS)>* x) -> void { (*x)[2] += 10; }
        function pair() -> i64<len(PAIR)> { i64<len(PAIR)> p = [3, 4]; return p; }
        function main() -> int {
            i64<len(GOALS)> v = [1, 2, 3];
            bump(&v);
            const i64<len(PAIR)> p = pair();
            return int(sum(v)) - 16 + int(p[0] + p[1]) - 7;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A named constant made of a table's length (`const size_t COUNT = len(TABLE)`, the table an auto
// global of this unit) sizes a global and a struct: the parser folds named constants before the
// checker types the table, so COUNT folded nowhere ("not a compile-time constant").
TEST_CASE("Const - a constant of len() of an auto table sizes a buffer", "[const][exec]") {
    auto result = Runtime().run(R"(
        enum Leg : u8 { out, back, routed }
        const auto LEGS = [Leg::out, Leg::back, Leg::routed];
        const size_t COUNT = len(LEGS);
        const size_t TWICE = COUNT * 2;
        i64<COUNT> g_n;
        struct Hist { i64<TWICE> by; }
        function main() -> int {
            Hist h;
            g_n[2] = 5;
            return int(len(g_n)) - 3 + int(len(h.by)) - 6 + int(g_n[2]) - 5;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// The global's initializer stands in for its name only where the name is the global's: a generic's
// value parameter of that name, and a local, are their own.
TEST_CASE("Const - a constant of len() of an auto table yields to a parameter or local of its name", "[const][exec]") {
    auto result = Runtime().run(R"(
        enum Leg : u8 { out, back, routed }
        const auto LEGS = [Leg::out, Leg::back, Leg::routed];
        const size_t N = len(LEGS);
        function<size_t N> width(const int<N> xs) -> size_t { int<N + 1> more; return len(more); }
        function main() -> int {
            const int<5> five = [1, 2, 3, 4, 5];
            return int(width(five)) - 6;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);

    // A typed constant of that name too: the parser folded it in for the value parameter, so
    // `int<N + 1>` was 4 here, not 6.
    auto typed = Runtime().run(R"(
        const size_t N = 3;
        function<size_t N> width(const int<N> xs) -> size_t { int<N + 1> more; return len(more); }
        function main() -> int {
            const int<5> five = [1, 2, 3, 4, 5];
            return int(width(five)) - 6;
        }
    )", g_testOptLevel);
    REQUIRE(typed.has_value());
    REQUIRE(*typed == 0);

    // A local constant sizes no buffer, and the global of its name does not stand in for it.
    Runtime rt;
    typeCheckProgram(rt, R"(
        enum Leg : u8 { out, back, routed }
        const auto LEGS = [Leg::out, Leg::back, Leg::routed];
        const size_t N = len(LEGS);
        function main() -> int { const size_t N = 2; int<N> local; return int(len(local)); }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("is not a compile-time constant"));
}

// And of casts of literals: a typed table of numbers (`i64(2000)`), which waited for the statement
// pass as a cast was not a literal.
TEST_CASE("Const - a struct field sized by len() of a const auto table of casts", "[const][exec]") {
    auto result = Runtime().run(R"(
        const auto CLOCKS = [i64(2000), i64(10000), i64(30000)];
        struct Counts { i64<len(CLOCKS)> n; }
        i64<len(CLOCKS) * 2> g_hist;
        function main() -> int {
            Counts c;
            const i64 last = CLOCKS[2];
            return int(len(c.n)) - 3 + int(len(g_hist)) - 6 + int(last / 10000) - 3;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// And of named constants declared above it, on their own, in a cast and beside literals.
TEST_CASE("Const - a struct field sized by len() of a const auto table of named constants", "[const][exec]") {
    auto result = Runtime().run(R"(
        const i64 FIRST = 22;
        const i64 SECOND = FIRST + 3;
        const auto TERMS = [FIRST, SECOND, i64(7)];
        const auto CASTS = [int(FIRST), int(SECOND)];
        struct Pay { double<len(TERMS)> of; int<len(CASTS)> n; }
        enum Held { none, some(double<len(TERMS)>) }
        function main() -> int {
            Pay p;
            return int(len(p.of)) - 3 + int(len(p.n)) - 2 + int(TERMS[1]) - 25 + CASTS[0] - 22 + int(sizeof<Pay>()) - 32;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A constant declared below the table: the table's own value is right, whatever its length may size.
TEST_CASE("Const - a const auto table of a constant declared below it", "[const][exec]") {
    auto result = Runtime().run(R"(
        const auto TERMS = [LATER, i64(7)];
        const i64 LATER = 22;
        function main() -> int {
            double<len(TERMS)> of;
            return int(len(of)) - 2 + int(TERMS[0]) - 22;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// And of variants with literal payloads.
TEST_CASE("Const - a struct field sized by len() of a const auto table of payload variants", "[const][exec]") {
    auto result = Runtime().run(R"(
        enum Shape : u8 { dot, square(int) }
        const auto SHAPES = [Shape::dot(), Shape::square(3), Shape::square(5)];
        struct Seen { int<len(SHAPES)> by; }
        function main() -> int {
            Seen s;
            for SHAPES : x, k { ++s.by[k]; }
            return int(len(s.by)) - 3 + s.by[0] + s.by[1] + s.by[2] - 3;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Constants and generic functions are found by a scan of the source's bytes before the parse
// (Lexer::findDeclarations). Brackets, quotes and `const` inside comments, strings, characters
// and backtick literals are text to it, or every declaration below them is missed.
TEST_CASE("Const - constants and generics used above their declaration, past misleading text", "[const][exec]") {
    auto result = Runtime().run(R"PHORM(
        import string;
        // A brace in a comment { and a quote " and a const int NOT_ONE = 1;
        /* { ( [ const int NOR_THIS = 2; */
        const char OPEN = '{';
        const char QUOTE = '\'';
        const char* TEXT = "{ \" ( const int NOR_IN_TEXT = 3;";
        function backtick() -> string { return `{{ ( {twice<int>(4)} "`; }

        struct Row { int<WIDTH> cells; }
        struct Table { int<len(PRIMES)> cells; }
        const double RATIO = 1.5;
        const int WIDTH = HALF + int(len(PRIMES));
        const int<4> PRIMES = [2, 3, 5, 7];
        const int HALF = 0x3;

        function main() -> int {
            int bad = 0;
            if (sizeof<Row>() != size_t(28)) ++bad;
            if (sizeof<Table>() != size_t(16)) ++bad;
            if (twice<int>(21) != 42) ++bad;
            if (first<int, long>(5) != 5) ++bad;
            string s = backtick();
            if (s != "{ ( 8 \"") ++bad;
            if (OPEN != '{' || QUOTE != '\'' || RATIO != 1.5 || TEXT[0] != '{') ++bad;
            return bad;
        }
        function<T> twice(T x) -> T { return x + x; }
        function<A, B> first(A x) -> A { return x; }
    )PHORM", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// The leading imports are read before the scan, and the preamble ends inside the `#if`. Its
// `#endif` was then counted without its `#if`, so no constant below it was usable above its
// declaration: "Buffer size for 'cells' is not a compile-time constant".
TEST_CASE("Const - an #if around the leading imports hides no constant below it", "[const][exec][regression]") {
    auto result = Runtime().run(R"(
        #if (sizeof<int>() == 4)
        import hash;
        const int INSIDE = 1;
        #endif
        struct Row { int<WIDTH> cells; }
        const int WIDTH = 2 * HALF, SPARE = 7;
        const int HALF = 3;
        struct Extra { int<SPARE> cells; }
        function main() -> int {
            return int(sizeof<Row>()) - 24 + int(sizeof<Extra>()) - 28 + INSIDE - 1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}
