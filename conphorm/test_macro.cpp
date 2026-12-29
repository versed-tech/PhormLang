// ============================================================================
// Macro Kernel Tests
// ============================================================================
// Owns the `[macro]` Catch2 tag. Only compile-artifact / diagnostic cases live
// here: parse/type errors (REQUIRE_FALSE + diag.hasError), decorator error
// attribution, the astHash / ast_ser_des / manual-AST roundtrip invariants
// (C++ internals), and the cross-module decorator handler (temp-module +
// ModuleLoader recompile). All behavioral macro cases (quote/#graft/$-splice,
// gensym, reflection, decorators, derive/memoize, expected_type, `.{}`) are
// in scripts/selftests/macro_selftest.phorm.

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>
#include <transphorm/comptime_arena.h>
#include <transphorm/irgen.h>   // g_expand_macros: the post-expansion print
#include <transphorm/module_format.h>
#include <transphorm/module_loader.h>
#include <transphorm/node_list.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/type_registry.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>
#include <utility>
#include <vector>


TEST_CASE("Macro - Syntax-typed variable declaration is rejected (escape rule)",
          "[macro][syntax-type]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            Syntax s;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("'Syntax' is comptime-only"));
}

TEST_CASE("Macro - #graft operand must produce Syntax",
          "[macro][syntax-type]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int x = #graft 42;
            return x;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("#graft: operand must produce 'Syntax'"));
}

TEST_CASE("Macro - a #graft operand that failed to check is one error, at its cause",
          "[macro][diagnostic]") {
    Runtime rt;
    auto result = rt.run(R"(
        function lift(int n) -> Syntax { return quote { $n }; }
        function main() -> int {
            int a = #graft lift(missing_name);
            int b = #graft lift(3);
            return a + b;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("Undefined variable 'missing_name'"));
    CHECK(rt.diag.numErrors() == 1);
}

TEST_CASE("Macro - a decorator that fails takes nothing after it along",
          "[macro][decorator][diagnostic]") {
    // An evaluation is skipped once there is an error, so no later decorator runs. The
    // declarations they stand on are there all the same, and only the cause is reported.
    Runtime rt;
    auto result = rt.run(R"(
        function mark(Syntax target, int n) -> Syntax { return target; }
        @mark(missing_name)
        function first() -> int { return 1; }
        @mark(2)
        function second() -> int { return 2; }
        @mark(3) @mark(4)
        export function third() -> int { return 3; }
        function main() -> int { return first() + second() + third(); }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("Undefined variable 'missing_name'"));
    CHECK(rt.diag.numErrors() == 1);
}

TEST_CASE("Macro - an imported decorator that fails is reported once",
          "[macro][decorator][diagnostic]") {
    // It is expanded ahead of the walk that expands the rest, which then met it again.
    Runtime rt;
    auto result = rt.run(R"(
        import derive;
        @derive(missing_name)
        struct Point { int x; int y; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("Undefined variable 'missing_name'"));
    CHECK(rt.diag.numErrors() == 1);
}

TEST_CASE("Macro - a decorator that returns no Syntax is named, where it is written",
          "[macro][decorator][diagnostic]") {
    Runtime rt;
    auto result = rt.run(R"(
        function five(Syntax target) -> int { return 5; }
        @five
        function f() -> int { return 1; }
        function main() -> int { return f(); }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    CHECK(rt.diag.hasError("Decorator @five must return 'Syntax' (got int)"));
    REQUIRE(rt.diag.numErrors() == 1);
    for (const auto& d : rt.diag.all())
        if (d.severity == DiagnosticSeverity::ERROR) CHECK(d.location.startLine == 3);
}

TEST_CASE("Macro - $ outside a quote body is a parse error",
          "[macro][quote]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            int n = 5;
            return $n;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("`$` splice prefix only valid inside a `quote"));
}

TEST_CASE("Macro - $@ outside a quote body is a parse error",
          "[macro][quote]") {
    Runtime rt;
    auto result = rt.run(R"(
        function main() -> int {
            return $@x;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("`$@` splice prefix only valid inside a `quote"));
}

TEST_CASE("Macro - compile_error from a handler surfaces as a diagnostic",
          "[macro][diagnostic]") {
    // A handler that wants to fail emits a comptime diagnostic via the
    // `compile_error(msg)` intrinsic and returns its sentinel Syntax.
    // The substrate detects the sentinel handle and bails without
    // double-reporting (the handler's diag is the user-facing message).
    // Compile-time errors are diagnostics, not runtime Result values.
    auto rt = Runtime();
    auto result = rt.run(R"(
        #literal fail // lambda (char* b, char* s) -> Syntax {
            return compile_error("m5 sentinel");
        }
        function main() -> int { int x = fail/x/; return x; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("m5 sentinel"));
}

TEST_CASE("Macro - a decorator's compile_error is the only error",
          "[macro][diagnostic]") {
    // The handler's message is the final word, as for a #graft: no second, contentless
    // "invalid Syntax handle" error pointing at the `@`.
    auto rt = Runtime();
    auto result = rt.run(R"(
        import macro;
        function refuse(Syntax fn) -> Syntax { return compile_error("m5 decorator refusal"); }
        @refuse
        function f() -> int { return 1; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("m5 decorator refusal"));
    CHECK_FALSE(rt.diag.hasError("invalid Syntax handle"));
    CHECK(rt.diag.numErrors() == 1);
}

TEST_CASE("Macro - a text splice holding more than one declaration is refused",
          "[macro][diagnostic]") {
    // One text is one statement: what follows the first must not be dropped silently. And
    // ONE error, at the #graft: the refused splice must not be parsed a second time (the same
    // error twice, with no location) and left in the tree as "Unknown expression type".
    auto rt = Runtime();
    auto result = rt.run(R"(
        import macro;
        function two() -> Syntax {
            char* src = "function one_a() -> int { return 1; } function one_b() -> int { return 2; }";
            return quote { #src; };
        }
        #graft two();
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("the text holds more than one; the rest begins at 'function'"));
    CHECK_FALSE(rt.diag.hasError("Unknown expression type"));
    CHECK(rt.diag.numErrors() == 1);
    for (const auto& d : rt.diag.all())
        if (d.severity == DiagnosticSeverity::ERROR) CHECK(d.location.startLine == 7);   // the #graft
}

TEST_CASE("Macro - a type text parse_type refuses is reported where the text is written",
          "[macro][diagnostic]") {
    // parse_type parses its text with a parser of its own, whose positions count from the
    // text's start: reported as they came, the error named line 1, `import macro;`.
    auto rt = Runtime();
    auto result = rt.run(R"(
        import macro;
        struct<T> Box { T v; };
        function gen(Syntax t) -> Syntax { return parse_stmt("function probe() -> int { return 0; }"); }
        #graft gen(parse_type("Box"));
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("requires type arguments"));
    for (const auto& d : rt.diag.all()) {
        if (d.severity != DiagnosticSeverity::ERROR) continue;
        CHECK(d.location.startLine == 5);     // the #graft
        CHECK(d.location.startColumn == 32);  // the `B` of "Box"
    }
}

// ============================================================================
// astHash + ast_ser_des roundtrip invariant
// ============================================================================
//
// Regression test for the contract documented in
// `transphorm/type_checker.cpp::hashRec`: any nullable TypeInfo*/
// CallableInfo* field that astHash branches on (null-vs-set) MUST
// round-trip null-vs-set faithfully through ast_ser_des. The failure
// it catches: writing nullptr and t_void to the same pmod type-id
// (TYPE_VOID) reads both back as t_void, so in-memory
// `varDecl.typeInfo == nullptr` (auto declaration) becomes
// `varDecl.typeInfo == t_void` after a pmod roundtrip, astHash takes
// different branches on each side, and __syn_instantiate's
// TemplateStore lookup misses on every pmod-loaded handler.
//
// `TYPE_NULLPTR` is a sentinel distinct from `TYPE_VOID`. The test
// serializes a body that exercises the nullable type-info branches,
// deserializes, re-hashes, and asserts equality.

namespace {
// Minimal vector-backed AstSerializeContext / AstDeserializeContext for
// the roundtrip test. Strings and (custom-type) TypeInfo*s are tracked
// in private vectors keyed by sequential ids. Builtin types use the
// same ID space as the pmod format.
struct VectorAstCtx : AstSerializeContext, AstDeserializeContext {
    std::vector<ISymbol> strings;
    std::vector<TypeInfo::ConstPointer> types;
    CallableRegistry& callables;
    explicit VectorAstCtx(CallableRegistry& cr) : callables(cr) {}

    uint32_t getStringId(ISymbol sym) override {
        for (size_t i = 0; i < strings.size(); ++i) {
            if (strings[i] == sym) return uint32_t(i);
        }
        strings.push_back(sym);
        return uint32_t(strings.size() - 1);
    }
    ISymbol getString(uint32_t id) override {
        if (id >= strings.size()) return ISymbol();
        return strings[id];
    }

    uint32_t getTypeId(TypeInfo::ConstPointer type) override {
        if (!type) return TYPE_NULLPTR;  // the sentinel under test
        auto& b = callables.types().builtins();
        if (type == b.t_void) return TYPE_VOID;
        if (type == b.t_int)  return TYPE_INT;
        if (type == b.t_bool) return TYPE_BOOL;
        for (size_t i = 0; i < types.size(); ++i) {
            if (types[i] == type) return uint32_t(i + FIRST_CUSTOM_TYPE);
        }
        types.push_back(type);
        return uint32_t(types.size() - 1 + FIRST_CUSTOM_TYPE);
    }
    TypeInfo::ConstPointer resolveTypeId(uint32_t id) override {
        if (id == TYPE_NULLPTR) return nullptr;
        auto& b = callables.types().builtins();
        if (id == TYPE_VOID) return b.t_void;
        if (id == TYPE_INT)  return b.t_int;
        if (id == TYPE_BOOL) return b.t_bool;
        if (id >= FIRST_CUSTOM_TYPE) {
            uint32_t idx = id - FIRST_CUSTOM_TYPE;
            if (idx < types.size()) return types[idx];
        }
        return nullptr;
    }
};
}  // namespace

// `$x` and `#x` holes at the same slot are different templates: one splices a
// Syntax, the other parses a string fill. TemplateStore is first-wins by this
// hash, so equal hashes would hand one quote the other's body -- `quote { $d; #c; }`
// instantiated as `{ $d; $c; }`, the parsed declaration never appearing.
TEST_CASE("Macro - astHash distinguishes a splice's mode", "[macro][ast-hash]") {
    auto withMode = [](SpliceMode mode) {
        auto splice = Node::makeSpliceExpr(nullptr);
        splice->spliceExpr.slot = 0;
        splice->spliceExpr.mode = mode;
        NodeList stmts;
        stmts.push_back(Node::makeExprStmt(std::move(splice)));
        return astHash(*Node::makeBlock(std::move(stmts)));
    };
    CHECK(withMode(SpliceMode::Identity) != withMode(SpliceMode::ParseStmt));
    CHECK(withMode(SpliceMode::ParseExpr) != withMode(SpliceMode::ParseStmt));
    CHECK(withMode(SpliceMode::Identity) == withMode(SpliceMode::Identity));
}

TEST_CASE("Macro - astHash is stable across ast_ser_des roundtrip",
          "[macro][ast-hash]") {
    // Build a BLOCK_EXPR body that touches all three nullable-type
    // hash branches in astHash:
    //   - VAR_DECL.typeInfo == nullptr  (auto declaration)
    //   - LITERAL.type      != nullptr  (parser-typed int literal)
    //   - CAST_EXPR.targetType != nullptr (and a sibling CAST with null
    //     targetType — synthetic but exercises the null branch)
    // If any of these fields' nullness changes across the roundtrip,
    // astHash diverges and the assertion fires.
    Runtime rt;   // a fresh Runtime's registry already holds the builtins
    auto& callables = rt.callables;
    auto& b = callables.types().builtins();

    // Construct: { auto x = 42; (int)x }
    auto lit = Node::makeLiteral(ISymbol::intern("42"), b.t_int);
    auto varDecl = Node::makeVarDecl(nullptr, ISymbol::intern("x"), false, std::move(lit));
    auto ident = Node::makeIdentifier(ISymbol::intern("x"));
    auto cast = Node::makeCastExpr(b.t_int, std::move(ident));
    auto castStmt = Node::makeExprStmt(std::move(cast));

    // Also include a CAST_EXPR with NULL targetType to exercise the
    // null branch directly (synthetic — production parsers don't emit
    // this shape, but the hash-vs-roundtrip contract still has to
    // hold).
    auto identNullCast = Node::makeIdentifier(ISymbol::intern("x"));
    auto nullCast = Node::makeCastExpr(nullptr, std::move(identNullCast));
    auto nullCastStmt = Node::makeExprStmt(std::move(nullCast));

    auto body = Node::makeBlockExpr({});
    body->blockExpr.statements.push_back(std::move(varDecl));
    body->blockExpr.statements.push_back(std::move(nullCastStmt));
    body->blockExpr.statements.push_back(std::move(castStmt));

    uint64_t h1 = astHash(*body);

    // Serialize → bytes → deserialize → fresh AST.
    VectorAstCtx ctx(callables);
    std::vector<uint8_t> blob;
    body->serialize(blob, ctx);

    size_t off = 0;
    auto roundtripped = Node::deserialize(blob.data(), off, blob.size(), ctx);
    REQUIRE(roundtripped);

    uint64_t h2 = astHash(*roundtripped);
    REQUIRE(h1 == h2);
}

TEST_CASE("Macro - TYPE_REF round-trips through astHash + ast_ser_des",
          "[macro][ast-hash]") {
    Runtime rt;   // a fresh Runtime's registry already holds the builtins
    auto& callables = rt.callables;
    auto& b = callables.types().builtins();

    // A TYPE_REF for `int`, the canonical case parse_type emits.
    auto typeRef = Node::makeTypeRef(b.t_int);
    uint64_t h1 = astHash(*typeRef);

    VectorAstCtx ctx(callables);
    std::vector<uint8_t> blob;
    typeRef->serialize(blob, ctx);

    size_t off = 0;
    auto roundtripped = Node::deserialize(blob.data(), off, blob.size(), ctx);
    REQUIRE(roundtripped);
    REQUIRE(roundtripped->kind == NodeKind::TYPE_REF);
    REQUIRE(roundtripped->typeRef.type != nullptr);
    REQUIRE(roundtripped->typeRef.type->name == b.t_int->name);

    uint64_t h2 = astHash(*roundtripped);
    REQUIRE(h1 == h2);
}

TEST_CASE("Macro - $@ at non-sequence position reports a clear error",
          "[macro][quote]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        import macro;
        function bad_pos() -> Syntax {
            Syntax[] xs;
            push(xs, quote { 1 });
            push(xs, quote { 2 });
            // $@xs as a binary OPERAND — not a sequence position. The
            // template substrate cannot expand N nodes into a single
            // operand slot; emit the targeted diagnostic.
            return quote { $@xs + 0 };
        }
        function main() -> int {
            int r = #graft bad_pos();
            return r;
        }
    )", g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(rt.diag.hasError("$@"));
    REQUIRE(rt.diag.hasError("non-sequence position"));
}

TEST_CASE("Macro - unknown decorator emits a clear decorator-aware diagnostic",
          "[macro][decorator][diagnostic]") {
    // Without a pre-check the user gets three cascading errors:
    //   "Undefined variable 'X'", "Cannot resolve function name",
    //   "#graft: operand must produce 'Syntax' (got <unresolved>)".
    // None of these says "this is a decorator." A pre-check fires in
    // expandDecoratorAtIndex when the decorator's callee resolves to no
    // callable, and emits a single clear diagnostic naming the decorator
    // and suggesting spelling/import checks.
    Runtime rt;
    auto result = rt.run(R"(
        @no_such_decorator
        struct Foo { int x; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE(!result.has_value());
    bool sawDecoratorAware = false;
    for (auto& d : rt.diag.all()) {
        std::string msg(d.message.c_str());
        if (msg.find("Decorator @no_such_decorator") != std::string::npos) {
            sawDecoratorAware = true;
            break;
        }
    }
    REQUIRE(sawDecoratorAware);
}

// A decorated EXPORTED declaration is exported, with everything its decorator generated: a
// module's type takes `@derive` and its importer compares and hashes it. The decorator sees
// the declaration as written after `export` (`is_struct()` holds). Before, the parse failed as
// "Expected expression, got: export", and then the decorator was refused outright.
TEST_CASE("Macro - a decorated exported declaration is exported with what it generated",
          "[macro][decorator]") {
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string moduleSrc = tempDir + "/test_decor_export.phorm";
    {
        std::ofstream f(moduleSrc);
        // @once's expansion has all three kinds to export: a global (its flag), the renamed
        // body and the wrapper an importer calls.
        f << R"(
            import derive;
            import thread;
            @derive
            export struct Spot { int x; int y; };
            export int bumps = 0;
            @once
            export function bump() -> void { bumps += 1; }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import test_decor_export;
        function main() -> int {
            Spot a = Spot{1, 2};
            Spot b = Spot{1, 2};
            if (!(a == b)) { return 1; }
            if (hash(a) != hash(b)) { return 2; }
            bump();
            bump();
            return 10 + bumps;   // 11: the body ran once
        }
    )", g_testOptLevel);
    std::filesystem::remove(moduleSrc);
    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

// A text splice at statement position takes a module's top-level forms: an `export`, an
// `#inline` / `#noinline` declaration and an `#assert` among them. The exported one was held
// as an expression ("Unknown expression type"); `#noinline` and `#assert` did not parse
// ("Expected expression, got: noinline").
TEST_CASE("Macro - a text splice can be an exported or #noinline declaration or an #assert",
          "[macro][decorator]") {
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string moduleSrc = tempDir + "/test_splice_decls.phorm";
    {
        std::ofstream f(moduleSrc);
        f << R"(
            import macro;
            import string;
            function twins(Syntax fn) -> Syntax {
                string pub = "export function ";
                pub << fn.name() << "_pub(int x) -> int { return " << fn.name() << "(x) + 1; }";
                string cold = "#noinline function ";
                cold << fn.name() << "_cold(int x) -> int { return " << fn.name() << "(x) + 2; }";
                char* pub_c = data(&pub);
                char* cold_c = data(&cold);
                char* sure = "#assert(sizeof<int>() == 4);";
                return quote { $fn; #pub_c; #cold_c; #sure; };
            }
            @twins
            function base(int x) -> int { return x * 2; }
            export function via_cold(int x) -> int { return base_cold(x); }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import test_splice_decls;
        function main() -> int { return base_pub(5) * 100 + via_cold(5); }
    )", g_testOptLevel);
    std::filesystem::remove(moduleSrc);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1112);
}

// A directive that does not exist, written in a block, is named as one, not left to the
// expression parser's errors.
TEST_CASE("Macro - an unknown directive in a block is named", "[macro]") {
    auto result = Runtime().tryTypeCheck(R"(
        function main() -> int {
            int x = 1;
            #bogus foo();
            return x;
        }
    )");
    INFO(result.errorMessage);
    REQUIRE_FALSE(result.success);
    CHECK(result.errorMessage.find("Unexpected directive '#bogus' in block") != std::string::npos);
}

// A text splice is a statement in a block nested in the quote as it is at the quote's own
// level: a block's parse refused it ("Unexpected directive '#src' in block"). The text here
// is a range-for, a statement kind the splice fill used to hold as an expression.
TEST_CASE("Macro - a text splice is a statement inside a quoted function's body",
          "[macro][decorator]") {
    auto result = Runtime().run(R"(
        import macro;
        import string;
        function with_body(Syntax fn, string text) -> Syntax {
            char* src = data(&text);
            return quote {
                function summed() -> int {
                    int total = 0;
                    #src;
                    return total;
                }
            };
        }
        @with_body("for 0..4 : i { total += 2; }")
        function unused() -> int { return 0; }
        function main() -> int { return summed(); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 8);
}

// A `$` splice inside any node kind is numbered and filled. Both walkers -- the checker's
// collectSplices, which gives each splice its slot, and the expansion's fillHolesInPlace -- named
// only some kinds and stopped at the rest, so a splice inside a struct literal or a range-for was
// left in place and reported as "Unknown expression type".
TEST_CASE("Macro - a splice inside a struct literal and a range-for is filled",
          "[macro][literal]") {
    auto result = Runtime().run(R"(
        import macro;
        struct Version { int major; int minor; int patch; }
        #literal ver // lambda (char* body, char* suffix) -> Syntax {
            int a = 1;
            int b = 4;
            int c = 2;
            return quote { Version{$a, $b, $c} };
        }
        function looped(Syntax fn) -> Syntax {
            int n = 5;
            int step = 3;
            return quote {
                function stepped() -> int {
                    int total = 0;
                    for 0..$n : i { total += $step; }
                    return total;
                }
            };
        }
        @looped
        function unused() -> int { return 0; }
        function main() -> int {
            Version v = ver/x/;
            return v.major * 1000 + v.minor * 100 + v.patch * 10 + stepped();
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1435);
}

// --expand-macros prints what a literal expanded to. The printer had no case for a graft (a
// backtick string's use), a block expression, a range-for or an export, and printed each as a
// numbered comment: `print(/* expr-AST:58 */)` where the interpolation's expansion belonged.
TEST_CASE("Macro - --expand-macros prints an interpolation's expansion and a range-for",
          "[macro][literal]") {
    std::string text;
    {
        g_expand_macros = true;
        OutputCapture cap(OutputCapture::Out, OutputCapture::Layer::Stream);
        (void)Runtime().run(R"(
            import string;
            function main() -> int {
                int n = 3;
                for 0..n : i { print(`item {i}`); }
                return 0;
            }
        )", g_testOptLevel);
        g_expand_macros = false;
        text = cap.out();
    }
    INFO(text);
    CHECK(text.find("for 0..n : i {") != std::string::npos);
    CHECK(text.find("__fs += \"item \"; __fs += to_string(i); __fs }") != std::string::npos);
    CHECK(text.find("/* ") == std::string::npos);
}

TEST_CASE("Macro - a decorator on an export that is not a declaration is refused",
          "[macro][decorator]") {
    Runtime rt;
    auto result = rt.run(R"(
        import thread;
        @once export #from "kernel32" { extern function GetTickCount() -> u32; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    REQUIRE(!result.has_value());
    REQUIRE(rt.diag.hasError("a decorator decorates a declaration; this export is not one"));
}

TEST_CASE("Macro - decorator error attribution adds expansion note",
          "[macro][decorator]") {
    // When a decorator handler emits a malformed decl, the inner
    // error points at the synthesized source. The attribution
    // hook appends a NOTE pointing at the `@<expr>` site so the user
    // sees both: the inner error AND which decorator produced it.
    // This test checks the COMPILE STDERR for the attribution note;
    // the assertion lives in the captured diagnostic string.
    Runtime rt;
    auto result = rt.run(R"(
        function emit_garbage(Syntax decl) -> Syntax {
            // Returns a decl that references an undefined identifier.
            return quote {
                function broken() -> int { return undef_var; }
            };
        }
        @emit_garbage
        struct Doomed { int x; }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    // Compile should fail and the diagnostic engine should hold a
    // note tying the inner error back to `@emit_garbage`.
    REQUIRE(!result.has_value());
    bool sawAttribution = false;
    for (auto& d : rt.diag.all()) {
        std::string msg(d.message.c_str());
        if (msg.find("decorator @emit_garbage") != std::string::npos) {
            sawAttribution = true;
            break;
        }
    }
    REQUIRE(sawAttribution);
}

TEST_CASE("Macro - decorator handler imported from another module",
          "[macro][decorator]") {
    // The decorator handler lives in a library module; the consumer
    // imports the module and applies `@with_tag` to its own struct.
    // Exercises the pmod round-trip path for DECORATOR_DECL handler
    // *callsites* — the handler is a regular exported function in
    // the library; the only decorator surface the consumer hits is the
    // `@<expr>` parser and the decorator expansion path. Auto-
    // recompile picks up the .phorm file under tempDir.
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string moduleSrc = tempDir + "/test_decor_lib.phorm";
    {
        std::ofstream f(moduleSrc);
        f << R"(
            import macro;
            // `@with_tag` reads the struct's name and emits a sibling
            // `<Name>_tag()` that returns 7. Uses the macro.phorm
            // ergonomic surface across the module boundary.
            export function with_tag(Syntax decl) -> Syntax {
                if (!decl.is_struct()) {
                    return compile_error("with_tag: expected a struct");
                }
                string nm = decl.name();
                string code = `function {nm}_tag() -> int {{ return 7; }}`;
                Syntax fn = parse_stmt(data(&code));
                return quote { $decl; $fn; };
            }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    // Force a recompile of the test module (clears any stale pmod
    // from previous runs of this test).
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import test_decor_lib;
        @with_tag
        struct Widget { int n; }
        function main() -> int {
            return Widget_tag();   // 7 — handler from another module ran
        }
    )", g_testOptLevel);
    std::filesystem::remove(moduleSrc);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

TEST_CASE("Macro - variant_has_payload is false for a variant with none",
          "[macro][decorator]") {
    // A variant with no payload carries `void` as its payload type (TypeInfo::hasPayload's
    // convention), not a null one: the reflection said every variant had a payload.
    Runtime rt;
    auto result = rt.run(R"(
        import macro;
        import string;
        function payloads(Syntax decl) -> Syntax {
            size_t n = 0;
            for 0..decl.variant_count() : i { if (decl.variant_has_payload(i)) { ++n; } }
            string text = "function ";
            text << decl.name() << "_payloads() -> int { return " << n << "; }";
            char* src = data(&text);
            return quote { $decl; #src; };
        }
        @payloads
        enum Mode : u8 { once, loop }
        @payloads
        enum Shape { dot, circle(float), square(float) }
        function main() -> int { return Mode_payloads() * 10 + Shape_payloads(); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

// `@derive` gives a struct `==`, `hash`, `to_string` and `<`, from which HASHABLE and ORDERED
// are inferred, so it can key a umap and an omap. The decorator's handler is evaluated with
// every queued specialization drained first; specializing `umap<Point,int>`'s ctor -- queued
// where `main` names it -- before `@derive` has run would fail its HASHABLE #assert, so what is
// queued over a type still awaiting its decorator waits for it.
TEST_CASE("Macro - @derive makes a struct a umap and omap key", "[macro][decorator][exec]") {
    auto result = Runtime().run(R"(
        import std;
        import derive;
        @derive
        struct Point { int x; int y; }
        function main() -> int {
            umap<Point, int> u;
            u[Point{1, 2}] = 5;
            omap<Point, int> o;
            o[Point{2, 0}] = 7;
            o[Point{1, 9}] = 3;
            int first = 0;
            for o : k, v { first = *v; break; }
            return u[Point{1, 2}] * 10 + first - 53;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// An error inside a backtick interpolation is reported at the literal, in the user's file.
// The `#` splice re-parses the expression's TEXT, whose positions count from its own start;
// printed against the user's file, they would point at line 1, under `import std;`.
TEST_CASE("Macro - an error inside an interpolation is reported at the literal",
          "[macro][diagnostics]") {
    Runtime rt;
    auto ast = parseProgram(rt, R"(import std;
function up2(int a) -> int { return a; }
function main() -> int {
    size_t n = 3;
    print(`x {up2(n)}`);
    return 0;
}
)", "<input>", ISymbol{});
    REQUIRE(ast != nullptr);
    rt.typeCheck(*ast);
    REQUIRE(rt.diag.hasError("Cannot implicitly narrow argument"));
    bool atLiteral = false;
    for (const auto& d : rt.diag.all()) {
        if (d.severity == DiagnosticSeverity::ERROR) atLiteral = (d.location.startLine == 5);
    }
    REQUIRE(atLiteral);
}

// An interpolation inside a generic body names the body's type parameters as the body does.
// The handler's text is re-parsed by a fresh parser, which starts with the specialization's
// parameters in scope, both when the arguments were inferred and when written: with no `T` in
// scope, `one<T>(v)` reads as two comparisons and fails "Undefined variable 'T'".
TEST_CASE("Macro - an interpolation in a generic body names its type parameters",
          "[macro][generic][exec]") {
    auto result = Runtime().run(R"(
        import std;
        #noinline function<T> one(T x) -> T { return x; }
        function<T> show(T v) -> string {
            return `{one<T>(v)} {sizeof<T>()} {v + T(1)}`;
        }
        function main() -> int {
            int bad = 0;
            if (show(2.5) != "2.5 8 3.5") { print(show(2.5)); bad += 1; }
            if (show<int>(7) != "7 4 8") { print(show<int>(7)); bad += 1; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Stacked individual decorators compose. Registering the first one's (`@hashable`) output and
// draining the queue before the second has emitted `==` would leave `umap<K,int>`'s ctor with
// no HASHABLE, so every drain inside a decorator expansion holds back what is queued over a
// type a decorator is still pending on.
TEST_CASE("Macro - stacked @equatable @hashable / @ordered make map keys",
          "[macro][decorator][exec]") {
    auto result = Runtime().run(R"(
        import std;
        import derive;
        @equatable @hashable
        struct K { int a; int b; }
        @ordered @equatable
        struct L { int a; }
        function main() -> int {
            umap<K, int> u;
            u[K{1, 2}] = 5;
            omap<L, int> o;
            o[L{3}] = 4;
            o[L{1}] = 6;
            int first = 0;
            for o : k, v { first = *v; break; }
            return u[K{1, 2}] * 10 + first - 56;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A quote's fills must survive a .pmod round-trip.
//
// collectSplices is DESTRUCTIVE: it moves each placeholder's operand out of the
// body into quoteExpr.fillExprs and leaves the SPLICE_EXPR's own `expr` null.
// A writer serializing only `body` loads a quote with the harvested body and its
// fills discarded, and a type-check gate on `inferredType == nullptr` (which a
// round-trip also does not restore) opens and re-harvests. The second harvest
// pushes NULLS, and IRGen's lift loop dereferences one:
//
//     [CRASH] SEH 0xC0000005 at exprInferredType+0x0
//
// Two conditions, both needed, and both absent from the "decorator handler
// imported from another module" test above:
//   - the handler is SMALL enough to be auto-inlined, since inlining is what
//     re-type-checks an imported body in the consumer (PHORM_NO_INLINE=1 hides
//     the crash);
//   - the quote actually HAS splices.
// Keep this handler tiny. Adding statements stops it inlining and the test
// silently stops testing anything.
TEST_CASE("Macro - a quote's fills survive the pmod round-trip",
          "[macro][decorator][regression]") {
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string moduleSrc = tempDir + "/test_quotefill_lib.phorm";
    {
        std::ofstream f(moduleSrc);
        f << R"(
            import macro;
            export function emit_src(Syntax decl) -> Syntax {
                char* c = "function qf_src() -> int { return 9; }";
                return quote { $decl; #c; };
            }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import macro;
        import test_quotefill_lib;
        @emit_src
        struct QfHost { int n; }
        function main() -> int {
            return qf_src();   // 9 — the `#c` fill survived export + reload
        }
    )", g_testOptLevel);
    std::filesystem::remove(moduleSrc);
    REQUIRE(result.has_value());
    REQUIRE(*result == 9);
}

TEST_CASE("Macro - _decl_rename refuses to rename a constructor",
          "[macro][decorator]") {
    // Constructors are functions whose name matches a registered
    // type. Renaming them silently breaks the constructor binding
    // (the type still exists, but no callable resolves anymore).
    // `_decl_rename` detects this and emits a clear diagnostic
    // instead of producing the malformed program.
    Runtime rt;
    auto result = rt.run(R"(
        import macro;
        function bad_rename(Syntax fn) -> Syntax {
            // The wrapped function shares its name with the struct
            // `Point` defined below — i.e. it's a constructor. The
            // rename must fail; `_decl_rename` returns -1 and emits
            // a diagnostic, halting compilation before main runs.
            Syntax renamed = fn.rename("_Point_impl");
            return quote { $renamed };
        }
        struct Point { int x; int y; }
        @bad_rename
        function Point(int x, int y) -> Point {
            Point p; p.x = x; p.y = y; return p;
        }
        function main() -> int { return 0; }
    )", g_testOptLevel);
    // Expect compile failure: the diagnostic from _decl_rename
    // halts the build before main runs.
    REQUIRE(!result.has_value());
}

TEST_CASE("Macro - TYPE_APPLY round-trips through astHash + clone",
          "[macro][ast-hash]") {
    Runtime rt;   // a fresh Runtime's registry already holds the builtins
    auto& callables = rt.callables;
    auto& b = callables.types().builtins();

    // Build TYPE_APPLY(Array, [TYPE_REF(int)]) manually.
    auto tapp = Node::makeTypeApply(ISYM("Array"), ISYM("array"));
    tapp->typeApply.typeArgs.push_back(Node::makeTypeRef(b.t_int));
    uint64_t h1 = astHash(*tapp);

    auto cloned = tapp->clone();
    REQUIRE(cloned);
    REQUIRE(cloned->kind == NodeKind::TYPE_APPLY);
    REQUIRE(cloned->typeApply.templateName == ISYM("Array"));
    REQUIRE(cloned->typeApply.typeArgs.size() == 1);
    REQUIRE(cloned->typeApply.typeArgs[0]->kind == NodeKind::TYPE_REF);

    // Hash equality after clone — cross-process-stable hash.
    uint64_t h2 = astHash(*cloned);
    REQUIRE(h1 == h2);
}

// A `Box { int v; }` with a default ctor, and a main running `mainBody`: the program must
// fail to build.
static void requireBoxMainFails(const char* mainBody) {
    const std::string src = std::string(R"(
        struct Box { int v; }
        function Box() -> Box { Box r; r.v = 1; return r; }
        function main() -> int {)") + mainBody + R"(
        }
    )";
    Runtime rt;
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("`.{}` library — no context type produces a comptime error",
          "[macro][init][dot_literal]") {
    // A top-level expression statement with no expected type → the
    // intrinsic returns null, and the handler emits compile_error.
    // Construction of the program is expected to fail (result.has_value
    // is false); we don't assert on the exact diagnostic text since
    // it may evolve.
    requireBoxMainFails(R"(
            .{v: 5};   // expression statement, no target type
            return 0;)");
}

TEST_CASE("`.{}` library — entry without colon is rejected",
          "[macro][init][dot_literal]") {
    // Each top-level comma-separated entry must be `name: value`.
    // A bare expression without `:` is malformed.
    requireBoxMainFails(R"(
            Box b = .{42};
            return b.v;)");
}

// A specialization over a type its module did not export sees that module's private
// functions (argument-dependent lookup). Only that module can name the type, so only it can
// ask for the specialization. Without this a generic from another module could not reach the
// private functions that operate on a private type -- json_derive's `json_decode<T>` on a
// module's own private @json struct found no reader.
TEST_CASE("Macro - a generic over a private type sees its module's private functions",
          "[macro][generics][modules]") {
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string libSrc = tempDir + "/test_adl_lib.phorm";
    std::string useSrc = tempDir + "/test_adl_user.phorm";
    {
        std::ofstream f(libSrc);
        f << R"(
            export function<T> twice(T* p) -> int { return weigh(p) * 2; }
        )";
    }
    {
        std::ofstream f(useSrc);
        f << R"(
            import test_adl_lib;
            struct Stone { int kg; };
            function weigh(Stone* s) -> int { return s.kg; }
            export function stone_twice() -> int {
                Stone s;
                s.kg = 21;
                return twice(&s);
            }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import test_adl_user;
        function main() -> int { return stone_twice(); }
    )", g_testOptLevel);
    std::filesystem::remove(libSrc);
    std::filesystem::remove(useSrc);
    REQUIRE(result.has_value());
    CHECK(*result == 42);
}

// A decorator whose handler is imported runs before the unit's top level is checked (pass 1.5),
// and its comptime evaluation lowered the statements above it: an array global's literal,
// unchecked, had no type, and IRGen stopped ("Buffer literal must have inferred type", with no
// location). That evaluation now lowers no prefix; the handler's module is checked already.
TEST_CASE("Macro - an imported decorator after an array global",
          "[macro][decorator]") {
    Runtime rt;
    std::string tempDir = testTempDir().string();
    std::string libSrc = tempDir + "/test_same_lib.phorm";
    {
        std::ofstream f(libSrc);
        f << R"(
            import macro;
            export function same(Syntax decl) -> Syntax { return decl; }
        )";
    }
    rt.addModuleSearchPath(tempDir);
    ModuleLoader::clear();
    auto result = rt.run(R"(
        import array;
        import test_same_lib;
        const int[] XS = [1, 2];
        @same
        struct S { int a; };
        function main() -> int { return int(len(XS)) + 1; }
    )", g_testOptLevel);
    std::filesystem::remove(libSrc);
    REQUIRE(result.has_value());
    CHECK(*result == 3);
}

// A generic minted over a decorated type before its decorator has run (a struct field naming
// `Holder<Rec>`, registered in pass 1) has its ctors and dtor held back until the decorator
// finishes. They were held back on the queue itself, and a drain around the one holding them
// back (a `#literal` operand inside @json's expansion) cleared them when it ended, so
// `Array<Item<Rec>>` never got its destructor: "DROP of 'Array<Item<Rec>>', which has no
// destructor to call" (mma's `Stage<SpawnSpec>`).
TEST_CASE("Macro - a generic over a decorated struct keeps its destructor",
          "[macro][decorator][exec]") {
    auto result = Runtime().run(R"(
        import string;
        import array;
        import result;
        import json_derive;
        struct<T> Item {
            string name;
            T[] xs;
        };
        struct<T> Holder {
            Item<T>[] items;
        };
        @json
        struct Rec {
            int k;
        };
        struct World {
            Holder<Rec> h;
        };
        function make() -> Result<string, World> {
            World w;
            Item<Rec> it;
            it.name = "first";
            Rec r;
            r.k = 4;
            it.xs.push(r);
            w.h.items.push(it);
            return Result<string, World>::ok(w);
        }
        function main() -> int {
            Result<string, World> made = make();
            World w = made.ok;
            return int(len(w.h.items)) * 10 + w.h.items[0].xs[0].k;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 14);
}

// The same hold-back has to see through an array: what reaches the decorated type is the
// teardown of `Array<At<Item>>`'s ELEMENTS (Item's payload Spec holds the @json Kind), and the
// array holds them by pointer. The walk stopped at that pointer, so the graft built `Def<Item>`'s
// destructor while the array's was still held back: "DROP of 'Array<At<Item>>', which has no
// destructor to call" (mma's `SegmentDef<StageItem>`).
TEST_CASE("Macro - a generic over an array of a decorated payload keeps its destructor",
          "[macro][decorator][exec]") {
    auto result = Runtime().run(R"(
        import string;
        import array;
        import json_derive;
        struct<T> At {
            float row;
            T what;
        };
        struct<T> Def {
            string name;
            At<T>[] spawns;
        };
        @json
        enum Kind : u8 { skeleton, zombie }
        struct Spec {
            Kind kind;
            int count;
        };
        enum Item : u8 { monsters(Spec), gap(float) }
        using ItemDef = Def<Item>;
        function main() -> int {
            ItemDef d;
            At<Item> a;
            Spec s;
            s.count = 3;
            a.what = Item::monsters(s);
            d.spawns.push(a);
            return int(len(d.spawns)) * 10 + d.spawns[0].what.monsters.count;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 13);
}

// Each source, with a `main` added, fails to compile and says the text beside it.
static void checkRefused(const std::vector<std::pair<const char*, const char*>>& cases) {
    for (const auto& [source, expected] : cases) {
        INFO(source);
        Runtime rt;
        const auto result = rt.run(Strng(source) + "\nfunction main() -> int { return 0; }\n", g_testOptLevel);
        const std::string said = allDiagnostics(rt);
        INFO(said);
        CHECK_FALSE(result.has_value());
        CHECK(said.find(expected) != std::string::npos);
    }
}

TEST_CASE("trait requires - what the directive refuses", "[macro][trait_requires][error]") {
    checkRefused({
        {R"(#trait<T> "TR_A";)", "expected `requires`"},
        {R"(#trait<T> "TR_A" requires;)", "expected a function's name or `operator`"},
        {R"(#trait<T> "TR_A" requires f(int) -> int;)", "does not use type parameter 'T'"},
        {R"(#trait<T> "TR_A" requires f(T) -> int, g(int) -> int;)", "does not use type parameter 'T'"},
        {R"(#trait<T, U> "TR_A" requires f(T, U) -> int;)", "a trait is about one type"},
        {R"(#trait<size_t N> "TR_A" requires f(int) -> int;)", "a trait is about one type"},
        {R"(#trait "TR_A"; #trait<T> "TR_A" requires f(T) -> int;)", "is not one declared with `requires`"},
        // It follows from the functions, so neither way of setting a trait may give it.
        {R"(#trait<T> "TR_A" requires f(T) -> int;
            #addTrait int "TR_A";)", "cannot be set by hand"},
        {R"(#trait<T> "TR_A" requires f(T) -> int;
            #on_register<T> g(T) -> int { #addTrait T "TR_A"; })", "cannot be set by hand"},
        {R"(bool b = hasTrait<int>("PRINTABLE");)", "Unknown trait name 'PRINTABLE'"},
    });
}

TEST_CASE("trait requires - a failed #assert names the missing function", "[macro][trait_requires][error]") {
    checkRefused({
        {R"(import umap;
            struct Point { int x; };
            operator ==(const Point a, const Point b) -> bool { return a.x == b.x; }
            umap<Point, int> m;)",
         "umap key type must be hashable. 'Point' is not HASHABLE: it has no `hash(Point) -> size_t`"},
        {R"(import uset;
            struct Point { int x; };
            uset<Point> s;)",
         "it has no `operator ==(Point, Point) -> bool` and no `hash(Point) -> size_t`"},
        {R"(struct Token { int x; };
            #trait<T> "TR_T" requires f(Token, T) -> T;
            function<T> need(T x) -> void { #assert(hasTrait<T>("TR_T")); }
            function use() -> void { need(1); })",
         "it has no `f(Token, int) -> int`"},
        {R"(#trait<T> "TR_B" requires f(T*) -> T*;
            function<T> need(T x) -> void { #assert(hasTrait<T>("TR_B")); }
            function use() -> void { need(1); })",
         "#assert failed. 'int' is not TR_B: it has no `f(int*) -> int*`"},
    });
}

// The second Runtime reads the first one's .pmod files: the declaration comes from there, and
// through a module in between that saw only one of the two functions.
TEST_CASE("trait requires - a declaration survives the pmod round trip", "[macro][trait_requires][modules]") {
    const std::string tempDir = testTempDir().string();
    std::ofstream(tempDir + "/test_traitreq_decl.phorm") << R"(
        #trait<T> "TR_WEIGHED" requires tr_weigh(T) -> int, operator +(T, T) -> T;
    )";
    std::ofstream(tempDir + "/test_traitreq_between.phorm") << R"(
        import test_traitreq_decl;
        export struct Stone { int kg; };
        export function tr_weigh(const Stone s) -> int { return s.kg; }
        export function stone_weighed() -> bool { return hasTrait<Stone>("TR_WEIGHED"); }
        export function int_weighed() -> bool { return hasTrait<int>("TR_WEIGHED"); }
        export function tr_weigh(int n) -> int { return n; }
        export function<T> weighs(const T x) -> bool { return hasTrait<T>("TR_WEIGHED"); }
        export function stone_weighs() -> bool { Stone s; return weighs(s); }
    )";
    for (int pass = 0; pass < 2; ++pass) {
        INFO("pass " << pass);
        Runtime rt;
        searchModuleDir(rt, tempDir);
        // Stone's `+` is the program's: its own question counts it. The module's functions, the
        // generic one included, could not call it, wherever they are compiled.
        const auto result = rt.run(R"(
            import test_traitreq_between;
            operator +(const Stone a, const Stone b) -> Stone { return a; }
            struct Air { int x; };
            operator +(const Air a, const Air b) -> Air { return a; }
            struct Lead { int kg; };
            operator +(const Lead a, const Lead b) -> Lead { return a; }
            function tr_weigh(const Lead a) -> int { return a.kg; }
            function main() -> int {
                Stone stone;
                Lead lead;
                return (hasTrait<Stone>("TR_WEIGHED") ? 1 : 0) + (int_weighed() ? 10 : 0) +
                       (stone_weighed() ? 100 : 0) + (hasTrait<Air>("TR_WEIGHED") ? 1000 : 0) +
                       (weighs(stone) ? 10000 : 0) + (stone_weighs() ? 100000 : 0) + (weighs(lead) ? 1000000 : 0);
            }
        )", g_testOptLevel);
        INFO(allDiagnostics(rt));
        REQUIRE(result.has_value());
        CHECK(*result == 1000011);
    }
}

// A type of one module with its functions in the program: a generic body of a third module sees
// the type's module and its own, not the program.
TEST_CASE("generic bodies - a function the body cannot see", "[macro][trait_requires][modules][error]") {
    const std::string tempDir = testTempDir().string();
    std::ofstream(tempDir + "/test_unseen_type.phorm") << "export struct Stone { int kg; };\n";
    std::ofstream(tempDir + "/test_unseen_generic.phorm")
        << "export function<T> key_of(const T x) -> int { return unseen_key(x); }\n";
    // {source, a part of the message expected}
    const std::pair<const char*, const char*> cases[] = {
        {R"(import test_unseen_type; import umap;
            operator ==(const Stone a, const Stone b) -> bool { return a.kg == b.kg; }
            function hash(const Stone s) -> size_t { return hash(s.kg); }
            umap<Stone, int> m;)",
         "Defined in the program, out of sight of module 'umap': it must be in the type's module "
         "('test_unseen_type') and exported"},
        {R"(import test_unseen_type; import test_unseen_generic;
            function unseen_key(const Stone s) -> int { return s.kg; }
            function use() -> int { Stone s; return key_of(s); })",
         "Function 'unseen_key' is not visible in module 'test_unseen_generic'"},
    };
    for (const auto& [source, expected] : cases) {
        INFO(source);
        Runtime rt;
        searchModuleDir(rt, tempDir);
        const auto result = rt.run(Strng(source) + "\nfunction main() -> int { return 0; }\n", g_testOptLevel);
        const std::string said = allDiagnostics(rt);
        INFO(said);
        CHECK_FALSE(result.has_value());
        CHECK(said.find(expected) != std::string::npos);
    }
}

TEST_CASE("on_register - what the directive and its body refuse", "[macro][on_register][error]") {
    checkRefused({
        {R"(#on_register f(int) -> int { })", "expected the type parameters it binds"},
        {R"(#on_register<T> f(int) -> int { })", "does not use type parameter 'T'"},
        {R"(#on_register<T, size_t N> f(T) -> int { })", "binds types, not values"},
        {R"(#on_register<T> 5(T) -> int { })", "expected a function's name or `operator`"},
        {R"(#on_register<T> f(T) -> int { #addTrait T "OR_NONE"; })", "unknown trait 'OR_NONE'"},
        {R"(#on_register<T> f(T) -> int { #addTrait T "NONCOPYABLE"; })", "cannot be set by hand"},
        // Only a type the match binds may be marked.
        {R"(import macro;
            #trait "OR_X";
            struct S { int x; };
            struct Q { S s; };
            #on_register<T> f(T) -> int { Syntax inner = field_type(T, 0); #addTrait inner "OR_X"; }
            function f(Q q) -> int { return 1; })",
         "'S' is not one of the types an #on_register is running for"},
        // Asked while the file that gives it is still being read.
        {R"(#trait "OR_Y";
            struct S { int x; };
            function f(S s) -> int { return 1; }
            #on_register<T> f(T) -> int { #addTrait T "OR_Y"; }
            #if (hasTrait<S>("OR_Y"))
            #endif)",
         "cannot run while the file is still being read"},
        {R"(bool b = hasTrait<int>("OR_NONE");)", "Unknown trait name 'OR_NONE'"},
    });
}

// The second Runtime reads the first one's .pmod files: the hook, its handler and the handler's
// private helper come from there, and so does what a module in between passes on.
TEST_CASE("on_register - a hook survives the pmod round trip", "[macro][on_register][modules]") {
    const std::string tempDir = testTempDir().string();
    std::ofstream(tempDir + "/test_onreg_hooks.phorm") << R"(
        #trait "OR_WEIGHED";
        function mark(Syntax type) -> void { #addTrait type "OR_WEIGHED"; }
        #on_register<T> or_weigh(T) -> int { mark(T); }
    )";
    std::ofstream(tempDir + "/test_onreg_between.phorm") << R"(
        import test_onreg_hooks;
        export struct Stone { int kg; };
        export function or_weigh(const Stone s) -> int { return s.kg; }
        export function stone_weighed() -> bool { return hasTrait<Stone>("OR_WEIGHED"); }
    )";
    for (int pass = 0; pass < 2; ++pass) {
        INFO("pass " << pass);
        Runtime rt;
        searchModuleDir(rt, tempDir);
        const auto result = rt.run(R"(
            import test_onreg_between;
            struct Leaf { int g; };
            struct Air { int x; };
            function or_weigh(const Leaf l) -> int { return l.g; }
            function main() -> int {
                return (hasTrait<Stone>("OR_WEIGHED") ? 1 : 0) + (hasTrait<Leaf>("OR_WEIGHED") ? 10 : 0) +
                       (stone_weighed() ? 100 : 0) + (hasTrait<Air>("OR_WEIGHED") ? 1000 : 0);
            }
        )", g_testOptLevel);
        INFO(allDiagnostics(rt));
        REQUIRE(result.has_value());
        CHECK(*result == 111);
    }
}

// The evaluator is made at a unit's first expansion, over the declarations above it. A global
// declared after that was never initialized in it, and read as zero.
TEST_CASE("Macro - a handler reads a global declared after the first expansion", "[macro][exec]") {
    const auto result = Runtime().run(R"(
        import macro;
        int g_calls = 0;
        function count(int want) -> Syntax {
            g_calls += 1;
            return g_calls == want ? parse_stmt("#assert(true);") : compile_error("the count was lost");
        }
        #graft count(1);
        const int LATE = 7;
        int g_run = LATE * 2;
        const char* g_chars = "late chars";
        function made() -> Syntax {
            return LATE == 7 && g_run == 14 && g_chars[5] == 'c'
                ? parse_stmt("function first() -> int { return 1; }") : compile_error("a late global was not set");
        }
        #graft made();
        #graft count(2);
        function main() -> int { return first(); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 1);
}

// A function a handler reaches only through a global's value is compiled for the evaluator too:
// calling it stopped with "function body not linked".
TEST_CASE("Macro - a handler calls through a global function pointer", "[macro][exec]") {
    const auto result = Runtime().run(R"(
        import macro;
        function five() -> int { return 5; }
        function_ptr() -> int g_five = five;
        function made() -> Syntax {
            return g_five() == 5 ? parse_stmt("function first() -> int { return 1; }") : compile_error("wrong");
        }
        #graft made();
        function main() -> int { return first(); }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 1);
}
