// Buffer Tests -- compile-artifact / trap cases only.
//
// The runtime behavior of buffers (T<N> fixed-size stack arrays: zero-init,
// noinit, literal/partial init, element assign, len/empty, for-each, by-value
// param copy semantics, bool/char/string buffers, scope-exit/loop lifetime,
// return/reassign/copy independence, nested 2D, find/contains/begin/end/back/
// clone, buffer-literal inference) is in
// scripts/selftests/buffers_selftest.phorm.
//
// What stays here can't be expressed by a running program: the two [noinit]
// cases assert `= noinit` FAILS TO COMPILE for a type that needs cleanup, and
// the bounds-check cases (Debug builds only) assert an out-of-bounds index
// THROWS.

#include <transphorm/ast.h>   // Node
#include <transphorm/irgen.h>   // g_norun
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

//==============================================================================
// noinit safety gate (must fail to compile)
//==============================================================================

// Safety gate: `noinit` is rejected for any type that needs cleanup — a
// destructor would otherwise run over uninitialized memory at scope exit.
// (Also covers payload-cleanup enums, whose garbage tag could drive a
// destructor over a garbage payload.) Must FAIL to compile.
TEST_CASE("Buffer: noinit rejected for a type with a destructor", "[buffer][noinit]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct S { int x; }
        destructor S { }
        function main() -> int {
            S s = noinit;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// Payload-cleanup enum: a variant payload with a destructor makes the enum
// needsCleanup — `noinit` must be REJECTED (a garbage tag could drive that
// destructor over a garbage payload at scope exit). Must FAIL to compile.
TEST_CASE("Buffer: noinit rejected for an enum with a destructor-bearing payload", "[buffer][noinit]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct H { int v; }
        destructor H { }
        enum E { A(H), B }
        function main() -> int {
            E e = noinit;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

// A literal with no element type to go by takes its first element's; when that
// element does not type-check, the literal is an error, not a comparison of the
// next element against no type (the checker would dereference it and crash).
TEST_CASE("Buffer: a literal whose first element does not type-check is an error",
          "[buffer][regression]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            auto b = [missing, 1];
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

//==============================================================================
// Bounds checking (debug mode) -- out-of-bounds index must throw
//==============================================================================

#ifdef _DEBUG
TEST_CASE("Buffer: bounds check - positive OOB", "[buffer]") {
    Runtime rt;
    REQUIRE_THROWS(rt.run(R"(
        function main() -> int {
            int<3> buf = [1, 2, 3];
            return buf[3];
        }
    )", g_testOptLevel));
}

TEST_CASE("Buffer: bounds check - negative index", "[buffer]") {
    Runtime rt;
    REQUIRE_THROWS(rt.run(R"(
        function main() -> int {
            int<3> buf = [1, 2, 3];
            return buf[-1];
        }
    )", g_testOptLevel));
}

TEST_CASE("Buffer: bounds check - write OOB", "[buffer]") {
    Runtime rt;
    REQUIRE_THROWS(rt.run(R"(
        function main() -> int {
            int<3> buf = [1, 2, 3];
            buf[5] = 99;
            return 0;
        }
    )", g_testOptLevel));
}
#endif

//==============================================================================
// Expression-sized buffer IDENTITY
//==============================================================================
//
// `u8<sizeof<T>()>` / `u64<(N + 63) / 64>` -- a buffer whose length is a
// comptime EXPRESSION -- is interned like any other type, and its identity must
// come from the expression's CONTENT. Nothing a running program can observe
// covers this: the wrong answer still compiles, still reports the right
// `sizeof`, and still behaves correctly within one compile. What it breaks is
// POINTER IDENTITY, and the damage only appears once such a type outlives the
// call that made it -- across a `.pmod`.
//
// Keyed on a monotonically increasing storage index, every call would mint a
// distinct type for the same buffer. `ModuleReader::resolveTypeSection` is
// deliberately re-runnable, so re-resolving one module would produce 14 types
// for 2 logical ones. Full non-ASan conphorm runs pass WITH that bug, which is
// why the invariant is asserted here directly rather than left to a symptom.

TEST_CASE("Buffer: an expression length interns by content, not by call count",
          "[buffer][types]") {
    Runtime rt;   // a fresh Runtime's registry already holds the builtins
    auto& types = rt.callables.types();
    auto& b = types.builtins();

    // `(N + 63)` built twice, independently -- the shape `bitset<N>` uses.
    auto mkExpr = [&]() {
        auto lhs = Node::makeIdentifier(ISymbol::intern("N"));
        auto rhs = Node::makeLiteral(ISymbol::intern("63"), b.t_int);
        return Node::makeBinary(ISymbol::intern("+"), std::move(lhs), std::move(rhs));
    };

    auto* first  = types.registerBuffer(b.t_u64, mkExpr());
    auto* second = types.registerBuffer(b.t_u64, mkExpr());

    // ONE type, by pointer. Interned types are compared by pointer everywhere in
    // the compiler, so two entries for one buffer is not a cosmetic duplicate --
    // it is two types that no lookup can tell apart and only one of which any
    // given cache holds.
    REQUIRE(first == second);

    // A DIFFERENT length must still be a different type, so the content key is
    // actually reading the content rather than collapsing everything.
    auto otherLhs = Node::makeIdentifier(ISymbol::intern("N"));
    auto otherRhs = Node::makeLiteral(ISymbol::intern("31"), b.t_int);
    auto* different = types.registerBuffer(
        b.t_u64, Node::makeBinary(ISymbol::intern("+"),
                                  std::move(otherLhs), std::move(otherRhs)));
    REQUIRE(different != first);

    // And the element type is part of the identity as much as the length is.
    auto* otherElem = types.registerBuffer(b.t_u8, mkExpr());
    REQUIRE(otherElem != first);

    // Unresolved by construction: the length names a parameter nothing has bound
    // yet, which is what makes the type defer its layout instead of claiming to
    // be a legitimate zero-length buffer.
    REQUIRE(first->size == 0);
    REQUIRE(first->bufferSizeExpr != nullptr);
}

// A table of constant constructor calls is filled by an interpreter the IRGen keeps, over the
// program's own IR. A compile that runs nothing (--norun, AOT) ends with that IR, and the IRGen
// has to go first: its interpreter clears pointers in the IR's functions as it dies.
TEST_CASE("Buffers - a compile-only run with constant rows tears down in order", "[buffers][norun]") {
    struct NoRun {
        bool before = g_norun;
        NoRun() { g_norun = true; }
        ~NoRun() { g_norun = before; }
    } noRun;
    Runtime rt;
    auto result = rt.run(R"(
        struct Tiny { i16 a; u8 b; };
        #noinline function Tiny(int a, int b) -> Tiny { Tiny r; r.a = i16(a); r.b = u8(b); return r; }
        function main() -> int {
            Tiny<3> rows = [Tiny(1, 2), Tiny(3, 4), Tiny(5, 6)];
            return int(rows[1].a);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);
}
