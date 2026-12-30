// NONCOPYABLE / `= delete` semantics.
//
// The negative half of the contract: every site where the compiler would have to
// duplicate a non-copyable value must be rejected at compile time, with a message
// that distinguishes a DELETED copy ctor (a deliberate choice, so do not tell the
// reader to define one) from a type that simply never got one. Each case parses +
// type-checks and asserts the exact diagnostic; there is no runtime result.
//
// The positive, observable-behavior half (construct in place, use through a
// pointer, destruct once) lives in scripts/selftests/noncopyable_selftest.phorm,
// since it has to actually run.
//
// Two ready-made non-copyable shapes exist in the language and both are covered:
// a `= delete`d copy ctor, and the older "user destructor, no copy ctor" case.
// The latter is a non-regression guard: routing the gate through isCopyable must
// not change its wording.

#include <transphorm/ast.h>   // Program
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// A type whose copy ctor is deleted, plus a real ctor so it can be built at all.
static const char* kHandleDecls = R"(
    struct Handle { int fd; }
    function Handle(Handle* src) -> Handle = delete;
    function Handle(int fd) -> Handle { Handle result; result.fd = fd; return result; }
)";

TEST_CASE("NONCOPYABLE - copy-assign is rejected", "[noncopyable][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function main() -> int {
            Handle a = Handle(7);
            Handle b = Handle(9);
            b = a;
            return b.fd;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot copy-assign type 'Handle'"));
    REQUIRE(rt.diag.hasError("its copy constructor is deleted"));
}

TEST_CASE("NONCOPYABLE - copy-assign through a pointer is rejected, a move is not", "[noncopyable][typecheck]") {
    for (const char* stmt : {"p = *q;", "p = q;", "*p = *q;"}) {
        INFO(stmt);
        Runtime rt;
        typeCheckProgram(rt, Strng(kHandleDecls) + "function f(Handle* p, Handle* q) -> void { " + stmt + " }\n"
                                 "function main() -> int { return 0; }");
        REQUIRE(rt.diag.hasError("Cannot copy-assign type 'Handle'"));
    }
    for (const char* stmt : {"p = Handle(3);", "p = move(*q);", "p =@ q;"}) {
        INFO(stmt);
        Runtime rt;
        typeCheckProgram(rt, Strng(kHandleDecls) + "function f(Handle* p, Handle* q) -> void { " + stmt + " }\n"
                                 "function main() -> int { return 0; }");
        REQUIRE_FALSE(rt.diag.hasErrors());
    }
}

// The copy is inside array's copy ctor, specialized in this program from the
// module's .pmod. Its location must name array.phorm: decoded nodes carrying
// sourceId 0, the importer's own buffer, would have the printer drop a line past that
// buffer's end, printing the error with no location at all.
TEST_CASE("NONCOPYABLE - an error in a module generic names the module's file", "[noncopyable][typecheck][diagnostic]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import array;
        struct Res { int fd; }
        destructor Res { }
        function main() -> int {
            Res[] rs;
            return 0;
        }
    )");
    INFO(rt.diag.formatErrors(false));
    REQUIRE(rt.diag.hasError("Cannot copy-assign type 'Res'"));
    const std::string text = rt.diag.formatErrors(false);
    INFO(text);
    REQUIRE(text.find("array.phorm:") != std::string::npos);
}

// A named `T&&` parameter is an lvalue of T, so copying it is a copy like any
// other: rejected for a non-copyable T. Ownership moves on only through move().
TEST_CASE("NONCOPYABLE - copying a T&& parameter is rejected, moving it is not", "[noncopyable][typecheck]") {
    static const char* kOwned = R"(
        struct Res { int fd; }
        destructor Res { }
    )";
    SECTION("copy") {
        Runtime rt;
        typeCheckProgram(rt, Strng(kOwned) + R"(
            function keep(Res&& r) -> int { Res other = r; return other.fd; }
            function main() -> int { return 0; }
        )");
        REQUIRE(rt.diag.hasError("Cannot copy-construct type 'Res'"));
    }
    SECTION("move") {
        Runtime rt;
        typeCheckProgram(rt, Strng(kOwned) + R"(
            function pass(Res&& r) -> int { Res other = move(r); return other.fd; }
            function main() -> int { return 0; }
        )");
        INFO(rt.diag.formatErrors(false));
        REQUIRE_FALSE(rt.diag.hasErrors());
    }
}

// Resolution on a named `T&&` is resolution on T: `x + 1` for `int&& x` is integer
// addition, never an unrelated imported `operator +` (datetime's).
TEST_CASE("T&& parameter - operators resolve on the referent type", "[typecheck][rvalue]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function inc(int&& x) -> int { return x + 1; }
        function main() -> int { return 0; }
    )");
    INFO(rt.diag.formatErrors(false));
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// The reference: `T&&` is a parameter type only. A `T&&` local, if accepted, is
// one no overload could take.
TEST_CASE("T&& - a local cannot be declared T&&", "[typecheck][rvalue]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import std;
        function main() -> int {
            string a = "abc";
            string&& r = move(a);
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasError("'string&&' cannot be a variable type"));
}

TEST_CASE("NONCOPYABLE - copy-construct is rejected", "[noncopyable][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function main() -> int {
            Handle a = Handle(7);
            Handle b = a;
            return b.fd;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot copy-construct type 'Handle'"));
}

TEST_CASE("NONCOPYABLE - passing by value is rejected", "[noncopyable][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function take(Handle h) -> int { return h.fd; }
        function main() -> int {
            Handle a = Handle(7);
            return take(a);
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("pass by value an lvalue of type 'Handle'"));
}

TEST_CASE("NONCOPYABLE - returning a field of a live object is rejected",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // `b` outlives the return, so handing back `b.h` duplicates a sub-object.
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        struct Box { Handle h; }
        function unwrap(Box* b) -> Handle { return b.h; }
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("return by value an lvalue of type 'Handle'"));
}

TEST_CASE("NONCOPYABLE - returning a field of a TEMPORARY is allowed",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // Reading out of a temporary consumes it, so this is a move, not a copy. The
    // shape `!` desugars to; a return gate rejecting it breaks try_unwrap_selftest.
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        struct Box { Handle h; }
        function makeBox() -> Box { Box b; b.h = Handle(3); return b; }
        function take() -> Handle { return makeBox().h; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

TEST_CASE("NONCOPYABLE - a struct or enum HOLDING a non-copyable member is non-copyable",
          "[noncopyable][typecheck]") {
    // Handle owns nothing, so neither does a composite of it: copyability must come from
    // the members, not stop at "nothing to clean up". `Box b2 = b1;` and copying a
    // Result<int, Handle> would duplicate the Handle its author forbade copying.
    {
        Runtime rt;
        typeCheckProgram(rt, Strng(kHandleDecls) + R"(
            struct Box { Handle h; }
            function main() -> int {
                Box a;
                a.h = Handle(1);
                Box b = a;
                return b.h.fd;
            }
        )");
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("Cannot copy-construct type 'Box'"));
        REQUIRE(rt.diag.hasError("it holds a 'Handle', which cannot be copied"));
    }
    {
        Runtime rt;
        typeCheckProgram(rt, Strng(kHandleDecls) + R"(
            enum Slot { empty, full(Handle) };
            function main() -> int {
                Slot a = Slot::full(Handle(2));
                Slot b = a;
                return 0;
            }
        )");
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("Cannot copy-construct type 'Slot'"));
    }
}

TEST_CASE("NONCOPYABLE - `!` on a NAMED Result is rejected, on a temporary it is not",
          "[noncopyable][typecheck]") {
    // `!` returns its operand's payload, which for a non-copyable payload can only be a
    // MOVE out of the operand. A temporary dies anyway; a named Result would be emptied
    // in place, so the second `r!` (or any later read of `r`) would see nothing.
    {
        Runtime rt;
        typeCheckProgram(rt, Strng("import result;\n") + kHandleDecls + R"(
            function mk() -> Result<int, Handle> { return Result<int, Handle>::ok(Handle(3)); }
            function take() -> Result<int, int> {
                Result<int, Handle> r = mk();
                Handle h = r!;
                return Result<int, int>::ok(h.fd);
            }
            function main() -> int { return 0; }
        )");
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("lvalue of type"));
    }
    {
        Runtime rt;
        typeCheckProgram(rt, Strng("import result;\n") + kHandleDecls + R"(
            function mk() -> Result<int, Handle> { return Result<int, Handle>::ok(Handle(3)); }
            function take() -> Result<int, int> {
                Handle h = mk()!;
                return Result<int, int>::ok(h.fd);
            }
            function main() -> int { return 0; }
        )");
        REQUIRE_FALSE(rt.diag.hasErrors());
    }
    // A payload that needs cleanup is BORROWED by the by-value `!` rather than copied
    // into it, so the refusal is the borrowed parameter's `return r.ok;`, not the call.
    static const char* kOwnedDecls = R"(
        import result;
        struct Res { int* p; }
        function Res(Res* src) -> Res = delete;
        function Res(int v) -> Res { Res r; r.p =@ int*(alloc(8)); *r.p = v; return r; }
        destructor Res { free(this.p); }
        function mk() -> Result<int, Res> { return Result<int, Res>::ok(Res(4)); }
    )";
    {
        Runtime rt;
        typeCheckProgram(rt, Strng(kOwnedDecls) + R"(
            function take() -> Result<int, int> {
                Result<int, Res> r = mk();
                Res h = r!;
                return Result<int, int>::ok(*h.p);
            }
            function main() -> int { return 0; }
        )");
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("Cannot move a 'Res' out of 'r': a by-value parameter is borrowed"));
    }
    {
        Runtime rt;
        typeCheckProgram(rt, Strng(kOwnedDecls) + R"(
            function take() -> Result<int, int> {
                Result<int, Res> r = mk();
                Res h = move(r)!;
                Res g = mk()!;
                return Result<int, int>::ok(*h.p + *g.p);
            }
            function main() -> int { return 0; }
        )");
        REQUIRE_FALSE(rt.diag.hasErrors());
    }
}

// --- The type must remain USABLE, not merely rejected ------------------------

TEST_CASE("NONCOPYABLE - construct, pass by pointer, and NRVO-return are allowed",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // `return result;` inside the ctor is the NRVO case: it writes straight into
    // the caller's slot and copies nothing. If the by-value-return gate did not
    // exempt it, a non-copyable type could not be constructed at all.
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function use(Handle* h) -> int { return h.fd; }
        function main() -> int {
            Handle a = Handle(7);
            return use(a);
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

TEST_CASE("NONCOPYABLE - assigning an rvalue is a move, not a copy",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // The temporary dies at the end of the statement, so its resource is stolen
    // rather than duplicated. Rejecting this breaks ctor_dtor_selftest.
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function main() -> int {
            Handle a = Handle(7);
            a = Handle(9);
            return a.fd;
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// --- Trait plumbing ----------------------------------------------------------

TEST_CASE("NONCOPYABLE - deletion drives the trait, visible to hasTrait",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // Also pins the parse-time derivation: a body-level #if is resolved during
    // parsing and only the taken branch is parsed at all, so a trait derived only
    // at registration would make BOTH branches vanish silently.
    typeCheckProgram(rt, Strng(kHandleDecls) + R"(
        function main() -> int {
            #if (hasTrait<Handle>("NONCOPYABLE"))
                return 1;
            #else
                return 0;
            #endif
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

TEST_CASE("NONCOPYABLE - cannot be set by hand with #addTrait",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // The trait is DERIVED from a deleted copy ctor. A hand-settable mark would
    // make "marked NONCOPYABLE and has a copy ctor" reachable in two declaration
    // orders, each needing its own error path.
    auto parsed = parseProgram(rt, R"(
        struct Plain { int x; }
        #addTrait Plain "NONCOPYABLE";
        function main() -> int { return 0; }
    )", "<input>", ISymbol{});
    REQUIRE(parsed != nullptr);
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("cannot be set by hand"));
}

TEST_CASE("NONCOPYABLE - `= delete` is limited to the copy ctor",
          "[noncopyable][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct Plain { int x; }
        function Plain(int v) -> Plain = delete;
        function main() -> int { return 0; }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("only supported on a copy constructor"));
}

// --- PINNED: the relocation half of the contract -----------------------------
//
// Distinct from NONCOPYABLE and not implied by it. The paths that RELOCATE call
// no constructor at all (Array growth is a realloc, insert / erase are memmoves,
// swap is three memcpys), so deleting every ctor would not stop any of them.
// Enforcement lives in the modules that do the byte-moving, next to the code that
// would otherwise be wrong.

static const char* kPinnedDecls = R"(
    struct Slot { i64 v; }
    #addTrait Slot "PINNED";
)";

TEST_CASE("PINNED - implies NONCOPYABLE", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // One mark is all an address-sensitive type should have to carry.
    typeCheckProgram(rt, Strng(kPinnedDecls) + R"(
        function main() -> int {
            #if (hasTrait<Slot>("NONCOPYABLE"))
                return 0;
            #else
                return 1;
            #endif
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

TEST_CASE("PINNED - Array of a pinned type is rejected", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // The case that matters. Without it the feature looks complete and still
    // silently relocates, because deletion alone never reaches realloc.
    typeCheckProgram(rt, Strng("import array;\n") + kPinnedDecls + R"(
        function main() -> int {
            Slot[] xs;
            push(xs, Slot{1});
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("PINNED"));
}

TEST_CASE("PINNED - swap of a pinned type is rejected", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // By extension this covers sort / reverse / anything else built on swap.
    typeCheckProgram(rt, Strng("import memory;\n") + kPinnedDecls + R"(
        function main() -> int {
            Slot<2> ring;
            swap(ring[0], ring[1]);
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("bit-swap"));
}

TEST_CASE("PINNED - a struct holding one inline is also not relocatable",
          "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // Relocating the outer object relocates the inner bytes with it, so the
    // predicate has to recurse. hasTrait alone would miss this.
    typeCheckProgram(rt, Strng("import array;\n") + kPinnedDecls + R"(
        struct Holder { Slot s; }
        function main() -> int {
            Holder[] xs;
            push(xs, Holder{Slot{1}});
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("PINNED"));
}

TEST_CASE("PINNED - move() of a pinned value is rejected", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // A move IS a relocation: IRGen memcpys the bytes out and zeroes the source,
    // so the value lands at a new address. It is the one relocation path that goes
    // through the language rather than through a module's realloc / memmove /
    // memcpy, so the container-side isRelocatable guards never see it.
    //
    // The type needs ownership semantics for move() to apply at all, hence the
    // destructor. This shape (publish own address, revoke on destruct) is the
    // canonical reason a type is pinned in the first place.
    typeCheckProgram(rt, R"(
        struct Slot { i64 v; }
        Slot* g_registered;
        destructor Slot { g_registered =@ null; }
        #addTrait Slot "PINNED";
        function main() -> int {
            Slot a;
            g_registered =@ &a;
            Slot b = move(a);
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot move type 'Slot'"));
    REQUIRE(rt.diag.hasError("it is PINNED"));
}

TEST_CASE("PINNED - a copy of a pinned value does not suggest move()", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // A pinned type has a move constructor whenever its fields do, but a move is
    // refused too, so the copy's advice must be the pointer, not move().
    typeCheckProgram(rt, R"(
        import string;
        struct Slot { string name; }
        #addTrait Slot "PINNED";
        function main() -> int {
            Slot a;
            Slot b = a;
            return 0;
        }
    )");
    REQUIRE(rt.diag.hasError("Cannot copy-construct type 'Slot'"));
    REQUIRE(rt.diag.hasError("it is PINNED"));
    REQUIRE_FALSE(rt.diag.hasError("move()"));
}

TEST_CASE("PINNED - a pointer field stops the recursion", "[noncopyable][pinned][typecheck]") {
    Runtime rt;
    // Relocating a `Slot*` moves the pointer, not the pointee, so an Array of
    // these is fine. Over-rejecting here would make pinned types unusable.
    typeCheckProgram(rt, Strng("import array;\n") + kPinnedDecls + R"(
        struct ByPtr { Slot* p; }
        function main() -> int {
            ByPtr[] xs;
            push(xs, ByPtr{null});
            return len(xs) > 0 ? 0 : 1;
        }
    )");
    REQUIRE_FALSE(rt.diag.hasErrors());
}

// --- Non-regression: the pre-existing non-copyable shape ---------------------

TEST_CASE("NONCOPYABLE - user destructor without a copy ctor keeps its wording",
          "[noncopyable][typecheck]") {
    Runtime rt;
    // Not a deletion, so the advice must still be "define a copy constructor".
    // The TypeChecker's inline re-derivation must ask what the IRGen backstop
    // asks (isCopyable): hasOwningFields is false for a struct of primitives,
    // so consulting it lets this case reach IRGen and ICE ("emitCloneValue
    // reached for non-implicitly-copyable type").
    typeCheckProgram(rt, R"(
        struct Obj { int id; }
        destructor Obj { }
        function main() -> int {
            Obj a; a.id = 1;
            Obj b; b.id = 2;
            b = a;
            return b.id;
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot copy-assign type 'Obj'"));
    REQUIRE(rt.diag.hasError("it has a destructor but no copy constructor"));
}

// ============================================================================
// A CLOSURE CAPTURE IS A COPY, and goes through this rule like every other copy.
// Outside it the consequence is not a missing diagnostic: the capture copies the
// struct SHALLOWLY, so a heap-owning field ends up with two owners.
//
// The reduction names the trigger, and both NEGATIVE results matter:
//
//   struct + one int, no destructor      -> fine, no copy problem
//   + a destructor, still no owning field -> fine
//   + a heap-owning field                 -> corrupted: wrong field read, double
//                                            free of the buffer, and a free of a
//                                            pointer never allocated
//
// So the tests below need the destructor AND the owning field; drop either and they
// stop proving anything.
// ============================================================================

// An owning struct with a destructor, and a function that runs a closure.
static const char* kOwningCaptureDecls = R"(
    import array_min;
    struct S { int v; Array<int> xs; }
    destructor S { }
    function callIt(closure() -> int body) -> int { return body(); }
)";

TEST_CASE("NonCopyable: a closure cannot capture an owning struct by value",
          "[noncopyable][closure][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, Strng(kOwningCaptureDecls) + R"(
        function main() -> int {
            S s; s.v = 42; push(s.xs, 7);
            return callIt(closure() -> int { return s.v; });
        }
    )");
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("Cannot capture type 'S'"));
    REQUIRE(rt.diag.hasError("it has a destructor but no copy constructor"));
    // The remedy has to be CAPTURE A POINTER, not move(): moving a local into a
    // closure would leave the enclosing scope destroying a gutted value.
    REQUIRE(rt.diag.hasError("Capture a pointer to it instead"));
}

// The negative control, so the rule cannot quietly widen into rejecting every
// capture. A plain struct is copyable and must still capture by value.
TEST_CASE("NonCopyable: a copyable struct still captures by value",
          "[noncopyable][closure][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        struct P { int v; }
        function callIt(closure() -> int body) -> int { return body(); }
        function main() -> int {
            P p; p.v = 42;
            return callIt(closure() -> int { return p.v; });
        }
    )");
    REQUIRE(!rt.diag.hasErrors());
}

// A name a NESTED closure binds itself (a for-each binding, a local, a parameter) is
// its own, so the enclosing closure does not capture the outer variable it shadows:
// here an owning struct, which would be refused. Found drawing mma's flashes, a
// for-each over them three closures deep, its binding `g` named like the frame's
// graphics.
TEST_CASE("NonCopyable: a nested closure's own bindings are not captures of the closure around it",
          "[noncopyable][closure][typecheck]") {
    Runtime rt;
    typeCheckProgram(rt, Strng(kOwningCaptureDecls) + R"(
        function callWith(closure(int g) -> int body) -> int { return body(3); }
        function main() -> int {
            S g; g.v = 42; push(g.xs, 7);
            int<3> xs = [1, 2, 3];
            int<3>* xp = &xs;
            int a = callIt(closure() -> int {
                return callIt(closure() -> int { int n = 0; for *xp : g { n += *g; } return n; });
            });
            int b = callIt(closure() -> int {
                return callIt(closure() -> int { int g = 5; return g; });
            });
            int c = callIt(closure() -> int {
                return callWith(closure(int g) -> int { return g; });
            });
            return a + b + c;
        }
    )");
    REQUIRE(!rt.diag.hasErrors());
}
