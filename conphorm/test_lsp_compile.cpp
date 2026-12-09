// LSP compile-intrinsic tests.
//
// Covers `_compile_with_lsp` and its module-aware sibling
// `compile_module_with_lsp` (defined in `scripts/modules/compiler.phorm`). The
// driver-level tests in `scripts/selftests/lsp_driver_selftest.phorm` already exercise the
// full LSP RPC path; these are the small-scope unit tests that catch
// regressions in the intrinsic itself -- particularly the module-name
// argument that lets `_ensure_import_loaded` lazy-compile a known
// module file and stamp its decls with the right module provenance.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("LSP compile: clean source produces zero diagnostics", "[lsp][compile]") {
    Runtime rt;
    auto result = rt.run(R"(
        import compiler;
        function main() -> int {
            CompileResult cr = compile_with_lsp(
                "function main() -> int { return 0; }");
            return int(cr.diagnostics.len());
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("LSP compile: broken source produces diagnostics", "[lsp][compile]") {
    Runtime rt;
    auto result = rt.run(R"(
        import compiler;
        function main() -> int {
            CompileResult cr = compile_with_lsp(
                "function main() -> int { return undeclared_var; }");
            return int(cr.diagnostics.len()) > 0 ? 1 : 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

TEST_CASE("LSP compile: module file recompiled with module name has zero "
          "diagnostics", "[lsp][compile]") {
    // Without the module-name arg, compiling a library module file
    // (e.g. array.phorm) registers the source's own decls under "(local)",
    // so they don't match the same decls reached via the module's real name
    // and every `Array<T>` use becomes ambiguous. With the module name
    // passed, the parser knows the source IS that module and registers its
    // decls under the real module name. Zero diagnostics.
    Runtime rt;
    auto result = rt.run(R"(
        import compiler;
        import fs;
        function main() -> int {
            char* path = resolve_module("array");
            if (path ==@ null) { return 100; }
            FsResult<string> txt = read_text(string(path));
            if (txt.tag != FsResult<string>::ok) { return 101; }
            CompileResult cr = compile_module_with_lsp(txt.ok, "array");
            return int(cr.diagnostics.len());
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// A module file compiled WITHOUT its module name beside `import` of that module is
// not an ambiguity: defining a type whose name collides with an imported one is LEGAL
// coexistence (`.Name` picks the script-local type; the imported one is reached via
// its module), so there is no diagnostic to count. The feature is covered by "Module
// Import - script-local type shadows imported type" in test_modules.cpp, which
// instantiates both types and checks the values resolve.

TEST_CASE("LSP compile: AST blob is non-empty after a clean compile",
          "[lsp][compile]") {
    // Smoke test — confirm the bundle's nodes / top_level / blob carry
    // through. Most LSP queries walk these; an empty bundle would be a
    // silent failure where the LSP server returns null for everything.
    Runtime rt;
    auto result = rt.run(R"(
        import compiler;
        function main() -> int {
            CompileResult cr = compile_with_lsp(
                "function add(int a, int b) -> int { return a + b; }");
            if (cr.ast.nodes.empty())     { return 1; }
            if (cr.ast.top_level.empty()) { return 2; }
            if (cr.ast.blob.empty())      { return 3; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("LSP compile: source containing #asm serializes instead of throwing",
          "[lsp][compile][asm]") {
    // ast_json.cpp's two NodeKind switches need an ASM_BLOCK case: both end in
    // a throwing default (the project convention), so without one compile_json
    // THROWS on any source containing an `#asm`, taking the LSP down on
    // math_fast.phorm / regex_native.phorm rather than degrading on them.
    //
    // The constraint operands must also reach `children`: they are the only
    // place an asm block names Phorm variables, so an LSP walking the tree for
    // identifier references finds `p` in `in(rcx, p)` only if they are there.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string src = string("function f(int* p) -> int { int r; #asm out(eax, r), in(rcx, p) { MOV rax, 42; } return r; }");
            string j = string(compile_json(data(&src), len(src)));
            if (empty(j))                             { return 1; }
            if (find(j, "ASM_BLOCK") == NPOS)         { return 2; }
            if (find(j, "constraintOperands") == NPOS){ return 3; }
            // The `p` reference inside `in(rcx, p)` must be discoverable.
            if (find(j, "IDENTIFIER") == NPOS)        { return 4; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// ============================================================================
// Code dump (`dump-code`): the run's own compile, printed instead of run
// ============================================================================

TEST_CASE("Code dump: asm lists the kernel function", "[dump_code][compile]") {
    const std::string d = codeDumpOf(
        "#noinline function kernel() -> int { return 42; } "
        "function main() -> int { return kernel(); }", "asm");
    INFO(d);
    REQUIRE(d.rfind("ERROR:", 0) != 0);
    CHECK(d.find("; ===== kernel") != std::string::npos);
    CHECK(d.find("42") != std::string::npos);
}

TEST_CASE("Code dump: ir lists the kernel's post-pipeline IR", "[dump_code][compile]") {
    const std::string d = codeDumpOf(
        "#noinline function kernel() -> int { return 7; } "
        "function main() -> int { return kernel(); }", "ir");
    INFO(d);
    REQUIRE(d.rfind("ERROR:", 0) != 0);
    CHECK(d.find("; ===== kernel") != std::string::npos);
    CHECK(d.find("mov ") != std::string::npos);   // renderInstr's asm-form `mov`
}

TEST_CASE("Code dump: bytes name each placement-dependent field", "[dump_code][compile]") {
    // main calls kernel: a direct call whose rel32 depends on where both landed, or under
    // no-direct-call the absolute address of kernel's dispatch table slot. Either way the
    // field's reloc line names kernel.
    const std::string d = codeDumpOf(
        "#noinline function kernel() -> int { return 7; } "
        "function main() -> int { return kernel(); }", "bytes");
    INFO(d);
    REQUIRE(d.rfind("ERROR:", 0) != 0);
    const size_t at = d.find("; ===== main");
    REQUIRE(at != std::string::npos);
    const size_t reloc = d.find("; reloc +0x", at);
    REQUIRE(reloc != std::string::npos);
    const std::string line = d.substr(reloc, d.find('\n', reloc) - reloc);
    INFO(line);
    CHECK(line.find("kernel@") != std::string::npos);
    CHECK((line.find(" rel32 ") != std::string::npos || line.find(" abs64 &table[") != std::string::npos));
}

TEST_CASE("Code dump: broken source returns the ERROR: prefix", "[dump_code][compile]") {
    CHECK(codeDumpOf("this is not valid phorm", "asm").rfind("ERROR:", 0) == 0);
}
