// ============================================================================
// Compile-Time Evaluation Tests
// ============================================================================
// Only compile-artifact / diagnostic cases live here: the 3 #assert
// cases (compile-time throw), the inline "no CALL instruction" IR check,
// and the backtick-after-type-error crash regression. Behavioral #run,
// comptime-if/switch, generic-explicit, #SOB, #inline, and scoped/generic
// `using` cases are in scripts/selftests/{comptime,inline,sob,
// generics}_selftest.phorm.

#include <platphorm/flag_registry.h>      // FlagOverride (scoped macro-debug for the trace scrape)

#include <transphorm/comptime_cond.h>      // ComptimeCondEval (shared #if evaluator)
#include <transphorm/comptime_defines.h>   // ComptimeDefineRegistry
#include <transphorm/module_loader.h>      // ModuleLoader, getModuleFilename (module fixture)
#include <transphorm/parser.h>             // Parser::parseExpression to build the condition AST
#include <transphorm/phorm_flags.h>         // kNoInline (the [no-inline] gate config disables auto-inline)
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>                 // asmOfZeroExit / functionAsm / countOf / targetVecReg

#include <filesystem>
#include <optional>
#include <string>

// ===========================================================================
// #assert
// ===========================================================================

TEST_CASE("Comptime: #assert passes", "[comptime]") {
    Runtime rt;
    auto result = rt.run(R"(
#assert(1 > 0);
function main() -> int { return 42; }
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Comptime: #assert fails", "[comptime]") {
    Runtime rt;
    REQUIRE_THROWS_WITH(rt.run(R"(
#assert(1 < 0);
function main() -> int { return 0; }
)", g_testOptLevel), Catch::Contains("#assert failed"));
}

TEST_CASE("Comptime: #assert with message", "[comptime]") {
    Runtime rt;
    REQUIRE_THROWS_WITH(rt.run(R"(
#assert(false, "must be true");
function main() -> int { return 0; }
)", g_testOptLevel), Catch::Contains("must be true"));
}

// A `#run` result holding a closure carries a code handle that does not exist past the
// comptime boundary, so it cannot be frozen into the program: refused with a message, never
// compiled into a binary that calls through it.
TEST_CASE("Comptime: #run cannot freeze a closure", "[comptime][run]") {
    Runtime rt;
    REQUIRE_THROWS_WITH(rt.run(R"(
function build() -> closure() -> int {
    int captured = 7;
    return closure() -> int { return captured; };
}
closure() -> int Gbad = #run { return build(); };
function main() -> int { return Gbad(); }
)", g_testOptLevel), Catch::Contains("not freezable"));
}

// `!` returns the error from its CALLER, so the caller must return an enum -- and a `#run`
// block is a caller. Checked inside `!`'s body (result.phorm), it would be checked once, against
// whichever function first used it, and not at all for a `#run`, which fails in IRGen with no
// location. It is one error, at the user's `!`, whether the type is the function's, a `#run`'s expected
// type, or decided by the `#run`'s first return.
TEST_CASE("Comptime: '!' in a caller that cannot propagate is one error at the '!'",
          "[comptime][run][diagnostics]") {
    const char* header = "import std;\n"
        "function f() -> Result<string, int> { return Result<string, int>::ok(3); }\n";
    for (const char* tail : {
             "function g() -> int { return f()!; }\nfunction main() -> int { return g(); }\n",
             "const u8 X = #run { return u8(f()!); };\nfunction main() -> int { return int(X); }\n",
             "function main() -> int { auto x = #run { return u8(f()!); }; return int(x); }\n"}) {
        Runtime rt;
        typeCheckProgram(rt, (std::string(header) + tail).c_str());
        REQUIRE(rt.diag.numErrors() == 1);
        REQUIRE(rt.diag.hasError("propagates an error by returning it"));
        for (const auto& d : rt.diag.all()) {
            if (d.severity == DiagnosticSeverity::ERROR) REQUIRE(d.location.startLine == 3);
        }
    }
}

// A comptime evaluation (here the interpolation handler) builds the script's prefix globals in
// runInit and destroys them in runFini. The demand-compile of that evaluation's callees is
// seeded with __phorm_fini as well as __phorm_init; without it a global with a user
// destructor reaches teardown with the destructor never compiled: "comptime teardown error: ... function body not
// linked for 'destructor@Marker*'".
TEST_CASE("Comptime: a global's user destructor is compiled for comptime teardown",
          "[comptime][run]") {
    // The teardown error is an fprintf to stderr, so capture the descriptor, not the stream.
    std::string err;
    std::optional<int64_t> value;
    {
        OutputCapture cap(OutputCapture::Err, OutputCapture::Layer::Descriptor);
        Runtime rt;
        value = rt.run(R"(
import std;
struct Marker { int x; }
destructor Marker { int y = this.x; }
Marker g_marker;
function main() -> int { int n = 3; print(`main {n}`); return 0; }
)", g_testOptLevel);
        err = cap.err();
    }
    REQUIRE(value.has_value());
    REQUIRE(*value == 0);
    REQUIRE_THAT(err, !Catch::Contains("teardown error"));
    REQUIRE_THAT(err, !Catch::Contains("UNLINKED"));
}

// ===========================================================================
// Top-level side-effect `#run { ... };`
// ===========================================================================
// A top-level #run has no runtime-observable result -- its whole point is the
// compile-time side effect -- so this cannot be a runtime self-test; the marker
// is only visible in the compiler's own output. runCaptured wraps the
// whole run, compilation included, so the compile-time print is captured.
//
// Regression: the parser emits this form as an EXPR_STMT wrapping a RUN_EXPR
// into program.statements and the type checker checks it; IRGen's top-level
// passes must evaluate it too (not only GLOBAL_VAR_DECL / FUNCTION_DECL /
// specializations / ASSERT_DIRECTIVE), or it is silently dropped: clean
// compile, exit 0, block never ran. It is evaluated in Pass 4, next to
// #assert -- after function bodies exist, so the block can call anything in the
// file regardless of declaration order.

TEST_CASE("Comptime: top-level #run executes its side effect", "[comptime][run]") {
    Runtime rt;
    auto captured = runCaptured(rt, R"(
#run { print("TOPLEVEL_RUN_MARKER"); };
function main() -> int { return 42; }
)", g_testOptLevel);
    REQUIRE(captured.value.has_value());
    REQUIRE(*captured.value == 42);
    REQUIRE_THAT(captured.output, Catch::Contains("TOPLEVEL_RUN_MARKER"));
}

TEST_CASE("Comptime: top-level #run runs once and sees later declarations",
          "[comptime][run]") {
    Runtime rt;
    auto captured = runCaptured(rt, R"(
import string;
#run { print(`FWD:{later()}`); };
function later() -> int { return 7; }
function main() -> int { return 0; }
)", g_testOptLevel);
    REQUIRE(captured.value.has_value());
    // Forward reference resolves: Pass 4 runs after function bodies are built.
    REQUIRE_THAT(captured.output, Catch::Contains("FWD:7"));
    // Exactly once -- the comptime prefix evaluator must not re-run it (it
    // early-returns before Pass 3, which is what keeps side effects single).
    const std::string& out = captured.output;
    size_t first = out.find("FWD:7");
    REQUIRE(first != std::string::npos);
    REQUIRE(out.find("FWD:7", first + 1) == std::string::npos);
}

// ===========================================================================
// Shared #if condition evaluator: comptime-define consumption
// ===========================================================================
// Exercises ComptimeCondEval directly: parse a condition into an AST, then evaluate it against a
// configured define. Covers bare-name value, defined() presence, int compares,
// char* string equality (PLATFORM == "Windows"), and STRICT absence.

TEST_CASE("Comptime: #if define consumption via the shared evaluator", "[comptime][defines]") {
    RestoreDefinesOnExit _restoreDefines;
    Runtime rt;
    auto& D = ComptimeDefineRegistry::instance();

    auto evalCond = [&](const char* src) -> int {
        Parser p(src, rt.ctx, rt.diag);
        auto ast = p.parseExpression(0);
        REQUIRE(ast != nullptr);
        return ComptimeCondEval(rt.callables, rt.diag, p.visibleFn()).evalCondition(*ast, {});
    };

    SECTION("char* define == string literal (PLATFORM-style gate)") {
        D.clear();
        D.defineOne("PLATFORM=Windows");
        REQUIRE(evalCond("PLATFORM == \"Windows\"") == 1);   // match
        REQUIRE(evalCond("PLATFORM == \"Linux\"")   == 0);   // mismatch
        REQUIRE(evalCond("PLATFORM != \"Linux\"")   == 1);   // != mismatch -> true
        REQUIRE(evalCond("PLATFORM != \"Windows\"") == 0);   // != match -> false
        D.clear();
    }
    SECTION("bare-name value + defined() presence") {
        D.clear();
        D.defineOne("feature");        // presence
        D.defineOne("version=11");     // int
        REQUIRE(evalCond("feature") == 1);
        REQUIRE(evalCond("#defined(feature)") == 1);
        REQUIRE(evalCond("#defined(missing)") == 0);
        REQUIRE(evalCond("version >= 11") == 1);
        REQUIRE(evalCond("version > 11") == 0);
        REQUIRE(evalCond("feature && version == 11") == 1);
        D.clear();
    }
    SECTION("STRICT absence -> not met (never a stray value)") {
        D.clear();
        REQUIRE(evalCond("missing") == 0);                    // bare undefined
        REQUIRE(evalCond("missing == 0") == 0);               // NOT true despite ==0
        REQUIRE(evalCond("missing == \"Windows\"") == 0);     // undefined vs string
        REQUIRE(evalCond("missing != \"Windows\"") == 0);     // != also not met
        REQUIRE(evalCond("#defined(missing)") == 0);          // presence is honest false
        D.clear();
    }
}

// A string compared with something that is neither a string nor an undefined name is an
// error, not a quiet "unequal": otherwise `PLATFORM == OS::Windows` (there is no OS enum)
// compiles the Windows arm out with no diagnostic. One error, not two: the parser's
// generic "not a compile-time integer" stays silent when the evaluator said why.
TEST_CASE("Comptime: #if comparing a string with a non-string is one error", "[comptime][defines]") {
    for (const char* src : {
             "#if (PLATFORM == OS::Windows)\nfunction f() -> int { return 1; }\n#else\n"
             "function f() -> int { return 2; }\n#endif\nfunction main() -> int { return f(); }\n",
             "function main() -> int {\n#if (PLATFORM == 3)\nreturn 1;\n#else\nreturn 2;\n#endif\n}\n"}) {
        Runtime rt;
        auto ast = parseProgram(rt, src, "<input>", ISymbol{});
        // As the pipeline does: a program with a parse error is not type-checked.
        if (ast && !rt.diag.hasErrors()) rt.typeCheck(*ast);
        INFO(allDiagnostics(rt));
        REQUIRE(rt.diag.hasError("compares a string with an operand that is not one"));
        REQUIRE(rt.diag.numErrors() == 1);
    }
}

// The evaluator test above only checks evalCondition in isolation -- it never
// compiles a program whose DEAD #if branch is unparseable, which is exactly the
// case a body-level #if must skip. A concrete-condition statement #if resolves at
// PARSE time and parses only the taken branch, so the dead branch may reference a
// type that is never defined/imported (e.g. a profiling zone whose `import` is
// itself gated out). Parsing BOTH branches, the parser's decl-shape check would
// error "unknown type" on the dead one. These cases compile a full program and require it to run.
TEST_CASE("Comptime: body #if skips the dead branch's unparseable tokens", "[comptime][defines]") {
    Runtime rt;

    SECTION("false condition, no #else: dead THEN references an unknown type") {
        auto result = rt.run(R"(
function main() -> int {
#if (#defined(PHORM_NOPE_UNUSED))
    NotAThing z = NotAThing(1);
#endif
    return 7;
}
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 7);
    }

    SECTION("true condition: dead #else references an unknown type") {
        // Also checks the taken branch's declaration is transparent to the
        // enclosing scope (the splice is inline, not a nested block scope).
        auto result = rt.run(R"(
function main() -> int {
#if (1 == 1)
    int x = 5;
#else
    NotAThing z = NotAThing(1);
#endif
    return x;
}
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 5);
    }

    // A condition naming no generic parameter is as concrete inside a generic body as
    // outside one. Deferring EVERY condition in a generic body and parsing both branches
    // would make a profiling zone behind a define in a generic function "unknown type".
    SECTION("generic function: a define's dead branch references an unknown type") {
        auto result = rt.run(R"(
function<T> f(T v) -> T {
#if (#defined(PHORM_NOPE_UNUSED))
    NotAThing z = NotAThing(1);
#endif
    return v;
}
function main() -> int { return f(7); }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 7);
    }

    SECTION("generic function: a condition on T still waits for the specialization") {
        auto result = rt.run(R"(
function<T> f(T v) -> int {
#if (T == int)
    int n = 1;
#else
    int n = 2;
#endif
    return n;
}
function main() -> int { return f(3) * 10 + f(3.0); }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 12);
    }

    SECTION("generic function: a condition on a value parameter waits too") {
        auto result = rt.run(R"(
function<size_t N> g() -> int {
#if (N > 4)
    int n = 1;
#else
    int n = 2;
#endif
    return n;
}
function main() -> int { return g<8>() * 10 + g<2>(); }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 12);
    }
}

// A skipped branch is still lexed, and a backtick literal's handler is registered by the
// string module. A top-level branch is skipped by the import preamble, before any import has
// loaded, so the lexer must scan the literal without its handler (a selftest gated by
// `#if (PLATFORM == ...)` at top level failed on every platform its block skipped).
TEST_CASE("Comptime: a backtick literal in a skipped #if branch needs no handler",
          "[comptime][defines]") {
    SECTION("top level, the handler's module imported above it") {
        Runtime rt;
        auto result = rt.run(R"(
import string;
#if (#defined(PHORM_NOPE_UNUSED))
function f(int n) -> string { return `n is {n}`; }
#endif
function main() -> int { string s = `{7}`; return int(len(s)); }
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 1);
    }
    SECTION("in a function body, no handler loaded at all") {
        Runtime rt;
        auto result = rt.run(R"(
function main() -> int {
#if (#defined(PHORM_NOPE_UNUSED))
    print(`it's {1}`);
#endif
    return 7;
}
)", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 7);
    }
    SECTION("a live literal with no handler is one error, at the literal") {
        Runtime rt;
        auto ast = parseProgram(rt, "function main() -> int {\n    char* s = `{1}`;\n    return 0;\n}\n",
                                "<input>", ISymbol{});
        if (ast && !rt.diag.hasErrors()) rt.typeCheck(*ast);
        INFO(allDiagnostics(rt));
        REQUIRE(rt.diag.hasError("no `#literal \\`\\`` handler is registered"));
        REQUIRE(rt.diag.numErrors() == 1);
    }
}

// A taken arm ending in an `if` with no `else`: the `#else` that follows is a directive, not
// that statement's `else`. Matched by lexeme alone it was, so the dead arm became the if's
// else branch and was checked ("Undefined variable 'held_mods'" in ui_gl's gl_mods on the
// platform its #else skips, 2026-12-08, reported by the beast session).
TEST_CASE("Comptime: an #else after a taken arm's last if is not that if's else",
          "[comptime][defines]") {
    Runtime rt;
    auto result = rt.run(R"(
function f(int x) -> int {
    int m = 1;
#if (!#defined(PHORM_NOPE_UNUSED))
    if (x > 0) { m = 2; }
#else
    m = never_declared();
#endif
    return m;
}
function main() -> int { return f(5) * 10 + f(-5); }
)", g_testOptLevel);
    INFO(allDiagnostics(rt));
    REQUIRE(result.has_value());
    REQUIRE(*result == 21);
}

// ===========================================================================
// #inline Directive - No CALL Instruction Emitted
// ===========================================================================

TEST_CASE("Inline: no CALL instruction for inline function", "[inline]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, Strng(R"(
#inline function double_it(int x) -> int { return x * 2; }
function main() -> int { return double_it(21); }
)"));
    REQUIRE(ir != nullptr);
    // The IR should NOT contain a CALL to the inline function's mangled name
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("double_it")));
}

// #noinline is the escape hatch: identical trivial bodies, but the
// plain one is auto-inlined away while the #noinline one keeps its CALL
// boundary. The two-function contrast proves the directive flips behavior
// (not merely that the callee happened not to inline).
TEST_CASE("Noinline: #noinline suppresses auto-inline while the control inlines", "[inline]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, Strng(R"(
function ctrl(int x) -> int { return x + 1; }
#noinline function held(int x) -> int { return x + 1; }
function main() -> int { return ctrl(21) + held(21); }
)"));
    REQUIRE(ir != nullptr);
    // #noinline keeps the CALL in every config — the load-bearing invariant.
    REQUIRE(mainHasCall(*ir, ISYM("held")));
    // The contrast (control inlines away) only holds when auto-inline is on;
    // the [no-inline] gate config disables it globally, inlining nothing.
    if (!kNoInline.asBool()) {
        REQUIRE_FALSE(mainHasCall(*ir, ISYM("ctrl")));
    }
}

// A type error in one function plus a backtick in a *later* function must report
// the error, not SEGFAULT. Backtick interpolation expands at type-check time via
// evaluateInsertCommon, which IR-gens the prefix [0, prefixEnd) to
// comptime-evaluate the #literal handler. An earlier function that failed to
// type-check (here: an invalid `string(string)` ctor whose callee was left
// untyped by error recovery) sits in that prefix, and IRGen -- which assumes a
// well-typed AST -- would dereference the null callee type and crash. So the
// prefix IR-gen bails when diag.hasErrors(), and the real "No matching
// constructor" diagnostic surfaces. Reaching the REQUIREs at all (no crash) is
// the core of the regression check.
//
// The backtick that bail leaves untyped is a consequence of the first error, so
// it must not draw one of its own ("Invalid initializer" / "Return type mismatch
// ... got 'NULL'" against a line with nothing wrong on it).
TEST_CASE("Comptime: type error before a backtick reports, does not crash",
          "[comptime][insert][regression]") {
    Runtime rt;
    typeCheckProgram(rt, R"(
        import string;
        function bad() -> string {
            string s = "x";
            return string(s);          // string(string): no matching constructor
        }

        function later() -> string {
            string name = "world";
            string held = `hi {name}`;
            return `hello {name}`;     // backtick -> #literal expansion of the prefix
        }

        function main() -> int { return 0; }
    )");                               // the check must not crash on the error'd prefix
    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("No matching constructor for 'string'"));
    CHECK_FALSE(rt.diag.hasError("Invalid initializer"));
    CHECK_FALSE(rt.diag.hasError("Return type mismatch"));
    CHECK(rt.diag.numErrors() == 1);
}

// ===========================================================================
// A #run block that returns nothing is an error, not a value
// ===========================================================================
//
// `runExprReturnType_` is SEEDED with the context's expected type so a return
// value can be contextually typed, which makes "non-null means a return
// produced it" untrue: read that way, a body with NO return at all is typed as
// whatever the caller wanted, IRGen builds a wrapper for that type containing
// no RETURN, and the caller reads whatever happens to be left in RAX.
//
// That is right by accident for a block owning nothing, and silently wrong the
// moment anything runs after the value is materialized. A destructor is the
// ordinary case: the DROP scratches RAX to take the address of the dying local,
// so `int g = #run { string s = "..."; n };` would hand back `&s` as an int.
//
// The body is a STATEMENT block (parseBlock), not a block expression, so a
// trailing bare expression is a discarded expression statement. Requiring the
// `return` turns a silent miscompile into a diagnostic.
TEST_CASE("Comptime: #run with no return is diagnosed, not silently garbage",
          "[comptime][run][regression]") {
    Runtime rt;

    // `g` initialized by a #run block that yields no value: refused, by name.
    auto requireNoValue = [&](const char* runBlock) {
        typeCheckProgram(rt, Strng("\n            int g = ") + runBlock + R"(;
            function main() -> int { return 0; }
        )");
        REQUIRE(rt.diag.hasErrors());
        REQUIRE(rt.diag.hasError("#run block produces no value"));
    };

    SECTION("trailing expression is not a return") {
        requireNoValue("#run { int n = 7; n }");
    }

    SECTION("empty body with a value expected") {
        requireNoValue("#run { }");
    }

    // The statement form has no expected type, so a body with no return stays
    // legal there -- its whole point is the compile-time side effect.
    SECTION("statement-form #run needs no return") {
        typeCheckProgram(rt, R"(
            #run { int unused = 1; };
            function main() -> int { return 0; }
        )");
        REQUIRE_FALSE(rt.diag.hasErrors());
    }
}

// ===========================================================================
// A foreign body entered by TAIL_JMP carries return points
// ===========================================================================
//
// Importing a module whose DESTRUCTOR calls a function materializes that
// function into the importer's IR. A later comptime eval runs in a SEPARATE IR,
// and the registry entry already carries the importer's body, so the eval's
// reachability closure skips it. Dispatch must adopt such a foreign body (clone
// + return points) on a TAIL_JMP exactly as on a CALL; entered as-is, its own
// CALLs carry no return points here and the CALL push throws.
//
// rp_top only tail-calls rp_mid, the foreign body, which CALLs rp_leaf. All
// three are #noinline so the shape cannot be inlined away.
//
// Asserting only the behavior would pass vacuously if the shape stopped
// arising, so the run also scrapes lazy-ir-debug for the adoption of rp_mid.
// TCO is off at -O0, so that check is -O1/-O2 only.
TEST_CASE("Comptime: a foreign body entered by TAIL_JMP is adopted",
          "[comptime][modules][regression]") {
    std::string tempDir = testTempDir().string();
    std::string modulePath = tempDir + "/" +
        getModuleFilename("comptime_rp_fixture", static_cast<int>(g_testOptLevel));

    REQUIRE(compileModuleFromSource(R"(
        import string;
        export #noinline function rp_leaf(int n) -> int { return n + 1; }
        export #noinline function rp_mid(int n) -> int { return rp_leaf(n) * 2; }
        export #noinline function rp_top(int n) -> int { return rp_mid(n); }
        export struct BtHolder { string name; };
        destructor BtHolder { print(`bye {this.name} {rp_mid(1)}`); }
    )", "comptime_rp_fixture", modulePath, g_testOptLevel));

    ModuleLoader::clear();
    Runtime rt;
    rt.addModuleSearchPath(tempDir);

    std::optional<int64_t> result;
    std::string lazyIrTrace;
    {
        FlagOverride lazyIrDebug("lazy-ir-debug", "1");   // RuntimeOnly: no pmod-cache impact
        // Descriptor layer: the trace is fprintf(stderr), a C-level write that
        // bypasses std::cerr, so a streambuf swap would not see it.
        OutputCapture trace(OutputCapture::Err, OutputCapture::Layer::Descriptor);
        result = rt.run(R"(
            import comprehension;
            import array;
            import comptime_rp_fixture;
            int G_K = #run { return rp_top(3); };
            function main() -> int {
                if (G_K != 8) { return 3; }
                size_t[] sq = [x * x for 1..5 : x];
                if (len(sq) != 4) { return 1; }
                if (sq[0] != 1 || sq[1] != 4 || sq[2] != 9 || sq[3] != 16) { return 2; }
                return 0;
            }
        )", g_testOptLevel);
        lazyIrTrace = trace.err();   // stops the capture before any assertion below
    }

    REQUIRE(result.has_value());
    REQUIRE(*result == 0);

    if (g_testOptLevel != OptLevel::O0) {
        INFO("rp_mid was never adopted into the comptime program: either the #run "
             "no longer reaches it through a foreign body (the test has gone "
             "vacuous and the fixture needs rebuilding) or the TAIL_JMP path "
             "stopped adopting.");
        REQUIRE(lazyIrTrace.find("adopt-dtor 'comptime_rp_fixture.rp_mid@int'") != std::string::npos);
    }
}

// A frozen #run value is relocated by watching its pointer-width stores, and the barrier cannot
// see a store's type. Taking any stored word of 64KB or more that is not arena or rodata for a
// borrowed pointer would refuse an Array of 65536+ elements (its length and capacity are such
// words) as "a non-owned/borrowed/code pointer", so a word is a pointer only if it is also a
// mapped address.
TEST_CASE("Comptime: a #run can freeze an array of more than 65536 elements", "[comptime][run]") {
    Runtime rt;
    auto result = rt.run(Strng(R"(
        import array;
        u32[] BIG = #run {
            u32[] v;
            for 0..70000 : i { push(v, u32(i)); }
            return v;
        };
        function main() -> int {
            if (len(BIG) != 70000) { return 1; }
            if (BIG[69999] != 69999) { return 2; }
            return 0;
        }
    )"), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A frozen value's image is relocated by __phorm_thaw. At three instructions per image pointer,
// a frozen table of ~10k pointers would make a 29k-instruction thaw the JIT compiles on every
// run (3 s). The relocs are a table, walked by one loop, so the thaw stays small however many pointers there are -- here 2000 inner arrays, each owning a
// heap buffer (short strings would not do: they live inline, with no pointer) -- and the values
// still come back right.
TEST_CASE("Comptime: a frozen value's relocations are a table, not code per pointer", "[comptime][run]") {
    const std::string src = R"(
        import std;
        u32[][] ROWS = #run {
            u32[][] v;
            for 0..2000 : i {
                u32[] row;
                push(row, u32(i));
                push(row, u32(i * 3));
                push(v, move(row));
            }
            return v;
        };
        function main() -> int {
            if (len(ROWS) != 2000) { return 1; }
            if (ROWS[1999][1] != 5997 || ROWS[7][0] != 7) { return 2; }
            return 0;
        }
    )";
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    const std::string thaw = functionAsm(codeDumpOf(src, "ir"), "__phorm_thaw");
    REQUIRE(!thaw.empty());
    UNSCOPED_INFO(thaw);
    CHECK(countOf(thaw, "\n") < 200);   // per-pointer code would be 6000+ lines
}

// A #run's interpreter needs the marshal stub the program-run setup builds: without it, its
// first extern call with an FP argument -- to_string(double) reaches _snprintf with a double --
// calls address 0 and takes the compiler down.
TEST_CASE("Comptime: a #run can call an extern that takes a double", "[comptime][run]") {
    Runtime rt;
    auto result = rt.run(Strng(R"(
        import std;
        const int D = #run {
            string s = to_string(1.5);
            if (s != "1.5") { return 1; }
            return 7;
        };
        function main() -> int { return D; }
    )"), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}


// A `#run` of plain data is static data: its bytes are the global's initial data at compile
// time, as a literal's are. Frozen and thawed at program start instead, a `const double` from
// #run would not fold and a loop reading it would not vectorize ("an invariant
// address ... does not expand at the preheader"). A scalar, a buffer computed by a function
// (read in a loop and at constant indices), a struct of plain fields and a negative narrow
// integer (its bytes, not RAX's upper half).
TEST_CASE("Comptime: a #run of plain data is static data", "[comptime][run][exec]") {
    const std::string src = R"(
        import std;
        function table() -> double<4> {
            double<4> t;
            for 0..4 : i { t[i] = double(i) * 0.5 + 1.0; }
            return t;
        }
        struct Pair { int a; double b; }
        function pair() -> Pair { Pair p; p.a = 7; p.b = 2.25; return p; }
        const double RC = #run { return 1.5 * 2.0; };
        const double<4> RT = #run { return table(); };
        const Pair RP = #run { return pair(); };
        const i16 RN = #run { return i16(-300); };
        #noinline function scale(const double* x, double* y, i64 n) -> void { for 0..n : i { y[i] = x[i] * RC + RT[3]; } }
        function main() -> int {
            double<16> x; double<16> y;
            for 0..16 : i { x[i] = double(i); }
            scale(&x[0], &y[0], 16);
            int bad = 0;
            for 0..16 : i { if (y[i] != double(i) * 3.0 + 2.5) { bad += 1; } }
            double s = 0.0;
            for 0..4 : i { s += RT[i]; }
            if (s != 7.0) { bad += 1; }
            if (RP.a != 7 || RP.b != 2.25) { bad += 1; }
            if (int(RN) != -300) { bad += 1; }
            return bad;
        }
    )";
    const std::string all = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string body = functionAsm(all, "scale@");
    INFO(body);
    CHECK(countOf(body, targetVecReg()) > 0);   // widened
}

// A `#run` of plain data is static data, and a later `#run` reading it through memory (an
// index the fold cannot see) gets its value. The persistent comptime interpreter resyncs only
// growth, so a copy of the global's slot taken, zeroed, while that slot's own #run ran there
// would leave the later #run reading 0. A fresh program, where that interpreter is made by
// these globals.
TEST_CASE("Comptime: a #run reads a buffer an earlier #run computed", "[comptime][run][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct P { double a; double b; }
        function mk() -> P<3> { P<3> t; for 0..3 : i { t[i].a = double(i) + 1.0; t[i].b = 0.5; } return t; }
        const P<3> G = #run { return mk(); };
        const double<3> D = #run { double<3> d; d[0] = 1.0; d[1] = 2.0; d[2] = 3.0; return d; };
        function g_a(i64 k) -> double { return G[k].a; }
        function d_k(i64 k) -> double { return D[k]; }
        const double RG = #run { return g_a(1); };
        const double RD = #run { return d_k(2); };
        // The interpolation runs string's #literal handler first, which makes the persistent
        // comptime interpreter before these globals have values: the order that lost them.
        function main() -> int { string s = `{RG}`; return (RG == 2.0 ? 0 : 1) + (RD == 3.0 ? 0 : 2) + (len(s) > 0 ? 0 : 4); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A closure inside a #run returns its own type: its `return` is the closure's, not the block's
// (it was checked as the block's, "Inconsistent return types in #run block").
TEST_CASE("Comptime: a closure's return inside a #run is the closure's", "[comptime][run][exec]") {
    auto result = Runtime().run(R"(
        import std;
        const int N = #run {
            closure(int) -> bool even = closure(int v) -> bool { return v % 2 == 0; };
            return even(4) ? 40 : 0;
        };
        function main() -> int { return N; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 40);
}

// A struct with constructors is still plain data: the #run already constructed the value, and
// fields of plain types own nothing. Refusing it would send `dd<23>` (dd has ctors) to a runtime
// init, and a later #run would read the table as zeros.
TEST_CASE("Comptime: a #run of a struct with constructors is static data", "[comptime][run][exec]") {
    auto result = Runtime().run(R"(
        import std;
        struct Q { double hi; double lo; }
        function Q(double h) -> Q { Q q; q.hi = h; q.lo = 0.25; return q; }
        function mk() -> Q<3> { Q<3> t; for 0..3 : i { t[i] = Q(double(i) + 1.0); } return t; }
        const Q<3> T = #run { return mk(); };
        function hi_k(i64 k) -> double { return T[k].hi + T[k].lo; }
        const double R = #run { return hi_k(1); };
        function main() -> int { return R == 2.25 ? 0 : 1; }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}
