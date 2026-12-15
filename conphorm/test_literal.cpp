// ============================================================================
// #literal directive tests
// ============================================================================
// Covers the directive surface diagnostics — sigil registration conflicts,
// handler signature validation, and the `compile_error(...)` failure channel.
// The runtime-behavioral parser-position sigil dispatch (`/.../ ` regex sigil
// in nud vs led position, nested positions) is in
// scripts/selftests/literal_selftest.phorm; the macro-kernel substrate that
// #literal handlers return into (quote / splice / GRAFT_DIRECTIVE) is tested
// in test_macro.cpp / macro_selftest.phorm.
//
// `#literal` handlers return `Syntax` directly; the parser lowers
// each sigil-literal use site to a `GRAFT_DIRECTIVE` wrapping the handler call.
// ============================================================================

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

TEST_CASE("Literal - Handler compile_error surfaces as a diagnostic",
          "[literal][sigil]") {
    // The failure channel for #literal handlers: `compile_error(msg)` emits
    // a comptime diagnostic with the handler's own descriptive message and
    // returns a sentinel Syntax handle the substrate recognizes as "diag
    // already reported, don't double-surface". Compile-time errors are
    // diagnostics, not Result values. The error is reported at the literal: the
    // handler has no location of its own. Fresh Runtime() so the custom `err`
    // sigil doesn't pollute the shared registry.
    auto result = Runtime().tryTypeCheck(R"(
        #literal err // lambda (char* b, char* s) -> Syntax {
            return compile_error("custom handler error: bad input");
        }
        function main() -> int { int x = err/whatever/; return x; }
    )");
    REQUIRE_FALSE(result.success);
    INFO(result.errorMessage);
    REQUIRE(result.errorMessage.find("custom handler error: bad input") != std::string::npos);
    REQUIRE(result.errorMessage.find("line 5:") != std::string::npos);
}

// An error inside a literal leaves the lexer after the literal, not inside it. It used to stop
// at the bad escape, so recovery lexed the rest of the string as code: its closing quote opened
// a string that never closed, and that error escaped the parse with no location, hiding the
// located one (seen in a module as "Unterminated string literal" and nothing else).
TEST_CASE("Literal - a bad escape is reported where it is, and lexing resumes after the literal",
          "[literal]") {
    auto inString = Runtime().tryTypeCheck(R"(
        function ws(char c) -> bool { const char* s = " \t\f"; return c == s[0]; }
        function bt(char c) -> bool { return c == '`'; }
        function main() -> int { return 0; }
    )");
    INFO(inString.errorMessage);
    REQUIRE_FALSE(inString.success);
    CHECK(inString.errorMessage.find("Invalid escape sequence in string: \\f") != std::string::npos);
    CHECK(inString.errorMessage.find("line 2:") != std::string::npos);
    CHECK(inString.errorMessage.find("Unterminated") == std::string::npos);

    auto inChar = Runtime().tryTypeCheck(R"(
        function f() -> char { return '\q'; }
        function g() -> char* { return "it's"; }
        function main() -> int { return 0; }
    )");
    INFO(inChar.errorMessage);
    REQUIRE_FALSE(inChar.success);
    CHECK(inChar.errorMessage.find("Invalid escape sequence: \\q") != std::string::npos);
    CHECK(inChar.errorMessage.find("Unterminated") == std::string::npos);
}

// The comprehension `[` handler is a #literal handler that uses the same
// compile_error channel. It validates each generator's binder (the name after
// ':') and rejects a non-identifier up front, so the user gets a
// comprehension-specific message quoting the offending generator -- rather than
// the for-loop parser firing against the desugared `for … { }` text at a
// synthetic location, plus a generic "#graft: invalid Syntax handle" tail. See
// scripts/modules/comprehension.phorm (_lc_check_gen).
TEST_CASE("Comprehension - non-identifier binder is rejected with a clear message",
          "[literal][comprehension]") {
    SECTION("numeric literal in the binder slot") {
        Runtime rt;
        auto result = rt.tryTypeCheck(R"(
            import array;
            import comprehension;
            function main() -> int {
                int[] xs = [1, 2, 3];
                int[] ys = [x * 2 for xs : 5];   // binder '5' is not a name
                return int(len(ys));
            }
        )");
        REQUIRE_FALSE(result.success);
        REQUIRE(result.errorMessage.find("must be a plain identifier") != std::string::npos);
        REQUIRE(result.errorMessage.find("for xs : 5") != std::string::npos);
    }
    SECTION("compound expression in the binder slot") {
        Runtime rt;
        auto result = rt.tryTypeCheck(R"(
            import array;
            import comprehension;
            function main() -> int {
                int[] xs = [1, 2, 3];
                int[] ys = [x * 2 for xs : x.y];  // binder 'x.y' is not a name
                return int(len(ys));
            }
        )");
        REQUIRE_FALSE(result.success);
        REQUIRE(result.errorMessage.find("must be a plain identifier") != std::string::npos);
    }
    SECTION("a valid single-identifier binder still compiles") {
        Runtime rt;
        auto result = rt.tryTypeCheck(R"(
            import array;
            import comprehension;
            function main() -> int {
                int[] xs = [1, 2, 3];
                int[] ys = [x * 2 for xs : x];
                return int(len(ys));
            }
        )");
        REQUIRE(result.success);
    }
}

// ============================================================================
// Registration / validation diagnostics
// ============================================================================

TEST_CASE("Literal - Duplicate sigil registration is rejected",
          "[literal][sigil]") {
    // Registering `foo //` twice in the same compilation reports a conflict
    // at the second `#literal` (the first registration is the one that
    // takes effect). The message includes the `prefix+open+close` identity
    // and the locations of both declarations so the user can disambiguate.
    auto result = Runtime().tryTypeCheck(R"(
        #literal foo // lambda (char* b, char* s) -> Syntax { return quote { 1 }; }
        #literal foo // lambda (char* b, char* s) -> Syntax { return quote { 2 }; }
        function main() -> int { return foo/x/; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("conflicts with an existing registration") != std::string::npos);
}

TEST_CASE("Literal - Handler return type must be Syntax",
          "[literal][sigil]") {
    // The parser validates the handler signature at the `#literal`
    // declaration site. Returning `int` (or any non-`Syntax`) fires a
    // targeted message at the return-type token. The only accepted
    // return type is `Syntax`.
    auto result = Runtime().tryTypeCheck(R"(
        #literal bad // lambda (char* b, char* s) -> int { return 0; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("handler signature must be") != std::string::npos);
    REQUIRE(result.errorMessage.find("-> Syntax") != std::string::npos);
}

TEST_CASE("Literal - Handler arity must be exactly two parameters",
          "[literal][sigil]") {
    // A handler with one parameter (forgetting the suffix `char* s`) is
    // diagnosed at the parameter-list close, before the return-type check
    // runs.
    auto result = Runtime().tryTypeCheck(R"(
        #literal bad // lambda (char* b) -> Syntax { return quote { 1 }; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("must take exactly two parameters") != std::string::npos);
}

TEST_CASE("Literal - Malformed sigil-pair declaration is rejected",
          "[literal][sigil]") {
    // The sigil identity (`[prefix] OPEN+CLOSE`) must come from the
    // master table. A `#literal` declaration that elides the delimiter
    // pair entirely is rejected before any handler-signature check.
    auto result = Runtime().tryTypeCheck(R"(
        #literal foo lambda (char* b, char* s) -> Syntax { return quote { 1 }; }
        function main() -> int { return 0; }
    )");
    REQUIRE_FALSE(result.success);
    REQUIRE(result.errorMessage.find("OPEN+CLOSE sigil pair") != std::string::npos);
}

// A sigil literal's body may span lines, and each of its line breaks is one line: a later
// token's line is where it is written. Counting each break twice (once itself, once in the
// lexer's advance), the body scan would put every line after a multi-line literal one later
// per break -- an add-in's multi-line @xl_func(.{ ... }) options putting an error 141 lines away.
// `sigil` is a #literal's name and pair ("ms //"), `use` the literal spanning lines 4-6; the
// error is on line 8.
void requireErrorOnLine8AfterSigil(const std::string& sigil, const std::string& use) {
    std::string source = "#literal " + sigil + R"( lambda (char* b, char* s) -> Syntax {
    return parse_expr("1");
}
function f() -> int { return )" + use + R"(; }
function g() -> int {
    int x = ;
    return x;
}
function main() -> int { return 0; }
)";
    auto result = Runtime().tryTypeCheck(source.c_str());
    REQUIRE_FALSE(result.success);
    INFO(result.errorMessage);
    REQUIRE(result.errorMessage.find("Expected expression") != std::string::npos);
    REQUIRE(result.errorMessage.find("line 8:") != std::string::npos);
}

TEST_CASE("Literal - a line after a multi-line sigil literal is reported where it is",
          "[literal][sigil]") {
    SECTION("a delimited body (//)") { requireErrorOnLine8AfterSigil("ms //", "ms/one\ntwo\nthree/"); }
    SECTION("a bracketed body ({})") { requireErrorOnLine8AfterSigil("mb {}", "mb{one\ntwo\nthree}"); }
}
