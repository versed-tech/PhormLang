// Module Serialization Tests
// Tests for module interface serialization (types, functions, constants)

#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>

#include <platphorm/flag_registry.h>        // FlagOverride: force-recompile for one test

#include <transphorm/build_settings.h>
#include <transphorm/comptime_defines.h>
#include <transphorm/ir_core.h>             // AsmBlockPayload
#include <transphorm/ir_serialization.h>
#include <transphorm/irgen.h>
#include <transphorm/ISymbol.h>
#include <transphorm/module_format.h>       // getModuleFilename, PmodHeader
#include <transphorm/module_loader.h>
#include <transphorm/module_reader.h>
#include <transphorm/module_writer.h>
#include <transphorm/op_registry.h>
#include <transphorm/parser.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/pmod_file.h>
#include <transphorm/stack_summary.h>       // StackSummary: the writer's exported-function argument
#include <transphorm/symbols.h>
#include <transphorm/type_checker.h>
#include <transphorm/type_registry.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <vector>

// Helper: build a config-prefixed .pmod path for a module name. Uses the
// loader's currently-configured opt level so the filename matches what the
// loader will look up when the test imports the module.
static std::string tempPmodPath(const std::string& moduleName) {
    return testTempDir().string() + "/" +
           getModuleFilename(moduleName, ModuleLoader::getOptLevel());
}

// Helper to create a temp file path
static std::string tempModulePath() {
    static int counter = 0;
    return tempPmodPath("test_module_" + std::to_string(counter++));
}

// Cleanup helper
struct TempFile {
    std::string path;
    TempFile(const std::string& p) : path(p) {}
    ~TempFile() { std::filesystem::remove(path); }
};

// writer.write(path), REQUIREd, saying why it failed: the temp could not be opened or written,
// or the publish was refused and by whom (ModuleWriter::getError). A bare false said nothing
// (the FP roundtrip's one gate failure, 2026-11-07, passes every local run).
void requireWrite(ModuleWriter& writer, const std::string& path) {
    bool written = writer.write(path);
    INFO("ModuleWriter::write(" << path << "): " << writer.getError());
    REQUIRE(written);
}

// Module `name` compiled from `source` into the test temp dir, its pmod removed with this
// object.
struct TempModule {
    TempFile file;
    TempModule(const char* source, const char* name) : file(tempPmodPath(name)) {
        REQUIRE(compileModuleFromSource(source, name, file.path, g_testOptLevel));
    }
};

// What a test that writes a pmod by hand starts from: a Runtime, a temp pmod path removed
// again at the end of the test, and the int type.
struct SerializationFixture {
    Runtime rt;
    std::string path = tempModulePath();
    TempFile cleanup{path};
    const TypeInfo* intType = rt.types.builtins().t_int;
};

// compileModuleFromSource lives in tools.cpp -- test_comptime.cpp needs the same
// fixture (an imported module whose specs materialize late), and duplicating it
// would leave two copies to keep in sync with the import path.

// ============================================================================
// Source-based import scanning: scanSourceImports
// discovers a module's deps straight from its import preamble -- no compile, no
// pmod, no callables -- with #if (PLATFORM == "X") gates evaluated against the
// host-injected PLATFORM comptime define via the shared ComptimeCondEval.
// ============================================================================

TEST_CASE("scanSourceImports: source-based dep discovery with #if platform gating",
          "[modules]") {
    // Self-contained fixture (no on-disk file / cwd assumptions): plain imports plus two
    // platform-gated ones. Exactly one of winonly/linonly should survive on this host.
    auto tmp = testTempDir() / "phorm_scanimports_test.phorm";
    {
        std::ofstream f(tmp);
        f << "import alpha;\n"
             "import beta;\n"
             "#if (PLATFORM == \"Windows\")\n"
             "import winonly;\n"
             "#endif\n"
             "#if (PLATFORM == \"Linux\")\n"
             "import linonly;\n"
             "#endif\n"
             "function main() -> int { return 0; }\n";
    }

    auto imports = ModuleLoader::scanSourceImports(tmp);
    std::vector<std::string> names;
    for (ISymbol s : imports) names.emplace_back(s.c_str());
    auto has = [&](const char* n) {
        return std::find(names.begin(), names.end(), n) != names.end();
    };

    REQUIRE(has("alpha"));
    REQUIRE(has("beta"));
#if defined(_WIN32)
    REQUIRE(has("winonly"));
    REQUIRE_FALSE(has("linonly"));
#else
    REQUIRE(has("linonly"));
    REQUIRE_FALSE(has("winonly"));
#endif
    // Preamble stops at the first non-import -- `function main` must not leak in.
    REQUIRE_FALSE(has("main"));
    std::filesystem::remove(tmp);
}

// `program` type-checks on `rt`; the checker's message is printed when it does not.
static void requireTypeChecks(Runtime& rt, const char* program) {
    auto result = rt.tryTypeCheck(program);
    if (!result.success) {
        std::cerr << result.errorMessage;
    }
    REQUIRE(result.success);
}

// Runs `before`, then `#module_dir "<dir>";`, then `after`, at the suite's opt level on a
// Runtime that searches `dir` (searchModuleDir).
static std::optional<int64_t> runWithModuleDir(const std::filesystem::path& dir, const char* before,
                                               const char* after) {
    Runtime rt;
    searchModuleDir(rt, dir);
    const std::string src =
        std::string(before) + "#module_dir \"" + dir.generic_string() + "\";\n" + after;
    return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
}

// Defined with the cold-and-warm tests below.
static void runColdThenWarm(const std::string& dir, const char* program, int64_t expected,
                            const std::function<void()>& afterCold);

// The imports a `#graft`-ed comptime probe needs.
static const char* const kMacroStringImports = "import macro;\nimport string;\n";

// `#module_dir "path";` -- import every .phorm in a directory.
//
// The plugin primitive. A macro cannot emit an import, and that is deliberate
// rather than a gap: dependency discovery is a PRE-PARSE textual scan so the
// build DAG can be computed before anything is compiled, and a macro-emitted
// import is invisible to it by construction (running the macro needs the
// macro's module compiled, which needs the DAG the macro was going to inform).
// A directive breaks the circle because listing a directory is not running user
// code -- the scanner can do it as cheaply as it reads a token.
//
// The FIRST section is the load-bearing one: it checks the SCANNER, i.e. that
// the modules reach the DAG. Without that they are imported but never
// scheduled, which fails only on a cold build and only sometimes.
TEST_CASE("#module_dir imports a directory, and the DAG sees it", "[modules]") {
    auto dir = testTempDir() / "phorm_moddir_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "mdalpha.phorm");
        a << "export struct State { int v; }\n"
             "export function make() -> State { State s; s.v = 1; return s; }\n"
             "export function describe() -> int { return 10; }\n";
        std::ofstream b(dir / "mdbeta.phorm");
        b << "export struct State { int v; }\n"
             "export function make() -> State { State s; s.v = 2; return s; }\n"
             "export function describe() -> int { return 20; }\n";
        // Not a module: must be ignored rather than imported as one.
        std::ofstream n(dir / "notamodule.txt");
        n << "this is not phorm\n";
    }

    SECTION("the scanner reports the directory's modules as dependencies") {
        auto src = testTempDir() / "phorm_moddir_use.phorm";
        {
            std::ofstream f(src);
            f << "#module_dir \"" << dir.generic_string() << "\";\n"
                 "function main() -> int { return 0; }\n";
        }
        auto imports = ModuleLoader::scanSourceImports(src);
        std::vector<std::string> names;
        for (ISymbol s : imports) names.emplace_back(s.c_str());
        auto has = [&](const char* n) {
            return std::find(names.begin(), names.end(), n) != names.end();
        };
        REQUIRE(has("mdalpha"));
        REQUIRE(has("mdbeta"));
        REQUIRE_FALSE(has("notamodule"));
        // SORTED, so the import set (and any generated code built over it) does
        // not depend on directory-enumeration order.
        REQUIRE(std::is_sorted(names.begin(), names.end()));
        std::filesystem::remove(src);
    }

    SECTION("the imported modules are usable, module-qualified") {
        // Both plugins export `describe` and `State`; unqualified would be
        // ambiguous. Qualification is how a plugin kit dispatches -- by module,
        // not by a name-mangling convention.
        auto result = runWithModuleDir(dir, "",
            "function main() -> int {\n"
            "    mdalpha.State a = mdalpha.make();\n"
            "    mdbeta.State  b = mdbeta.make();\n"
            "    return mdalpha.describe() + mdbeta.describe() + a.v + b.v;\n"
            "}\n");
        REQUIRE(result.has_value());
        REQUIRE(*result == 33);   // 10 + 20 + 1 + 2
    }

    std::filesystem::remove_all(dir);
}

// Every module a thread compiles adds its own directory to the search path. Kept once per module
// instead of once, the list grew with the compile and so did every lookup.
TEST_CASE("a directory is on the module search path once", "[modules]") {
    const auto dir = testTempDir() / "phorm_search_path_once_test";
    const size_t mark = ModuleLoader::searchPathMark();
    ModuleLoader::addSearchPath(dir / "one");
    ModuleLoader::addSearchPath(dir / "two");
    ModuleLoader::addSearchPath(dir / "one");
    const std::vector<std::filesystem::path> paths = ModuleLoader::searchPaths();
    ModuleLoader::restoreSearchPaths(mark);

    REQUIRE(paths.size() == mark + 2);
    CHECK(paths[mark] == dir / "one");
    CHECK(paths[mark + 1] == dir / "two");
}

// A module found in two places is an error naming every copy. The places it lists name the
// importer's directory only when there is one: an importer named without a directory printed
// "(from , the working directory and the module path)".
TEST_CASE("a module in two places is an error naming both copies", "[modules]") {
    auto dir = testTempDir() / "phorm_dup_module_test";
    std::filesystem::remove_all(dir);
    for (const char* sub : {"one", "two"}) {
        std::filesystem::create_directories(dir / sub);
        std::ofstream f(dir / sub / "dupmod.phorm");
        f << "export function f() -> int { return 1; }\n";
    }
    const size_t mark = ModuleLoader::searchPathMark();
    ModuleLoader::addSearchPath(dir / "one");
    ModuleLoader::addSearchPath(dir / "two");
    std::string message;
    try {
        ModuleLoader::findModuleUncached(ISymbol::intern("dupmod"), "importer.phorm");
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    ModuleLoader::restoreSearchPaths(mark);
    std::filesystem::remove_all(dir);

    INFO(message);
    REQUIRE(message.find("is ambiguous") != std::string::npos);
    REQUIRE(message.find((dir / "one").filename().string()) != std::string::npos);
    REQUIRE(message.find((dir / "two").filename().string()) != std::string::npos);
    REQUIRE(message.find("(from ,") == std::string::npos);
    REQUIRE(message.find("(the working directory and the module path)") != std::string::npos);
}

// The pmod at `pmod` as another machine would have written it: its recorded settings, and the hash
// of them in its header, name a vector width this run does not build for.
static void retargetPmod(const std::filesystem::path& pmod) {
    std::string bytes;
    {
        std::ifstream in(pmod, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const std::string settings = currentBuildSettings();
    const size_t at = bytes.find(settings);
    REQUIRE(at != std::string::npos);
    std::string other = settings;
    const std::string width = "vector-width=";
    other.replace(other.find(width) + width.size(), 3, "128");
    bytes.replace(at, other.size(), other);
    const uint64_t hash = buildSettingsHash(other);
    std::memcpy(&bytes[offsetof(PmodHeader, settingsHash)], &hash, sizeof(hash));
    std::ofstream out(pmod, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

TEST_CASE("a pmod built for another target is stale, and refused without its source", "[modules][target_isa]") {
    const auto dir = testTempDir() / "phorm_other_target_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto source = dir / "otmod.phorm";
    {
        std::ofstream m(source);
        m << "export function seven() -> int { return 7; }\n";
    }
    const auto pmod = dir / getModuleFilename("otmod", static_cast<int>(g_testOptLevel));
    auto runImporter = [&] {
        ModuleLoader::clear();
        ModuleReader::clearPmodCache();
        Runtime rt;
        searchModuleDir(rt, dir);
        return rt.run("import otmod;\nfunction main() -> int { return seven(); }\n", g_testOptLevel);
    };
    REQUIRE(runImporter().value_or(0) == 7);
    CHECK(listBuildSettings(dir) == pmod.filename().string() + "\t" + buildSettingsSummary(currentBuildSettings()) + "\n");

    retargetPmod(pmod);
    std::string why;
    CHECK_FALSE(ModuleLoader::isPmodFresh(pmod, source, &why));
    INFO(why);
    CHECK((why.find("built for \"") == 0 || why.find("not written by this process") != std::string::npos ||
           why.find("recompile epoch") != std::string::npos));   // a verify leg's own reason comes first
    // That the next process compiles it again: build_settings_selftest. This one keeps what it built.

    std::filesystem::remove(source);
    std::string message;
    try {
        if (!runImporter()) message = "(no result)";
    } catch (const std::exception& e) {
        message = e.what();
    }
    INFO(message);
    CHECK(message.find("has no source to recompile") != std::string::npos);
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// Force-recompile without a stamp reuses only the images THIS process wrote. Newer than the
// process start is not built under its flags: a process running beside it, under none, can
// write an image in that window.
TEST_CASE("force-recompile reuses only the images this process wrote", "[modules]") {
    auto dir = testTempDir() / "phorm_force_recompile_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto source = dir / "frmod.phorm";
    {
        std::ofstream m(source);
        m << "export function seven() -> int { return 7; }\n";
    }
    const FlagOverride force("force-recompile", "1");
    const FlagOverride noStamp("recompile-since", "");   // a gate leg runs under one
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        std::string src = "import frmod;\nfunction main() -> int { return seven(); }\n";
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 7);
    }
    const auto pmod = dir / getModuleFilename("frmod", ModuleLoader::getOptLevel());
    std::string why;
    const bool ownFresh = ModuleLoader::isPmodFresh(pmod, source, &why);
    INFO("own image stale: " << why);
    REQUIRE(ownFresh);

    // Another process republishes it: the same bytes, renamed over it, at a later time.
    std::vector<char> bytes;
    {
        std::ifstream in(pmod, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    REQUIRE(!bytes.empty());
    const auto written = std::filesystem::last_write_time(pmod);
    const auto tmp = dir / "frmod.other.tmp";
    {
        std::ofstream out(tmp, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    std::filesystem::rename(tmp, pmod);
    std::filesystem::last_write_time(pmod, written + std::chrono::seconds(1));
    why.clear();
    REQUIRE_FALSE(ModuleLoader::isPmodFresh(pmod, source, &why));
    REQUIRE(why.find("another process") != std::string::npos);

    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// A module that folds another's exported const into its code is stale once that const's value
// changes. The value lives in the exporting module's DATA; an interface hash that leaves it out
// keeps the dependent's image fresh with the old value, while the same function inlined into a
// fresh program reads the new one, and the two forms of one function disagree.
TEST_CASE("a dependent that folded an imported const is stale when the const changes", "[modules]") {
    auto dir = testTempDir() / "phorm_const_fold_dep_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto writeA = [&](int value) {
        std::ofstream m(dir / "cfa.phorm");
        m << "export const int CFA_K = " << value << ";\n"
          << "export const double<2> CFA_T = [1.5, " << value << ".0];\n";
    };
    {
        std::ofstream m(dir / "cfb.phorm");
        m << "import cfa;\n"
          << "export #noinline function cfb_k() -> int { return CFA_K + int(CFA_T[1]); }\n";
    }
    const std::string src = "import cfb;\nfunction main() -> int { return cfb_k(); }\n";
    auto run = [&]() {
        ModuleLoader::clear();
        Runtime rt;
        searchModuleDir(rt, dir);
        return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    };
    writeA(3);
    auto first = run();
    REQUIRE(first.has_value());
    REQUIRE(*first == 6);
    writeA(20);
    auto second = run();
    REQUIRE(second.has_value());
    REQUIRE(*second == 40);
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// A module that compiles a copy of a generic from a module TWO imports away is stale once that
// generic changes. tgc's non-generic calls tgb's generic, which calls tga's: tgc's image holds
// tga_f<double>. Recording only its DIRECT imports' interface hashes, tgc sees no change (tgb's
// generic still just calls tga_f) and keeps tga's old body while tga and tgb are rebuilt.
TEST_CASE("a generic two imports away re-stales the module that compiled it", "[modules][generics]") {
    auto dir = testTempDir() / "phorm_transitive_generic_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto writeA = [&](int value) {
        std::ofstream m(dir / "tga.phorm");
        m << "export function<T> tga_f(T x) -> int { return " << value << "; }\n";
    };
    {
        std::ofstream m(dir / "tgb.phorm");
        m << "import tga;\n"
          << "export function<T> tgb_g(T x) -> int { return tga_f(x); }\n";
    }
    {
        std::ofstream m(dir / "tgc.phorm");
        m << "import tgb;\n"
          << "export #noinline function tgc_h() -> int { return tgb_g(1.0); }\n";
    }
    const std::string src = "import tgc;\nfunction main() -> int { return tgc_h(); }\n";
    auto run = [&]() {
        ModuleLoader::clear();
        Runtime rt;
        searchModuleDir(rt, dir);
        return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    };
    writeA(1);
    auto first = run();
    REQUIRE(first.has_value());
    REQUIRE(*first == 1);
    writeA(2);
    auto second = run();
    REQUIRE(second.has_value());
    REQUIRE(*second == 2);
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// A module that #grafts what another module's function generates is stale once that function's
// BODY changes, though its interface does not: the generated code is in the grafting module's own
// image. The interface-hash rule alone (a body-only edit re-stales no dependent) kept the old
// generated code -- an AVX-512 gemm kernel edited in blas_sup_gen ran as the old one, 2026-12-18.
// Each function the graft reaches is #noinline, so its body is not part of an interface.
TEST_CASE("a module grafting a generator is stale when the generator's body changes", "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_graft_generator_body_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto writeGen = [&](int value) {
        std::ofstream m(dir / "ggg.phorm");
        m << "import array;\n"
          << "import macro;\n"
          << "export #noinline function ggg_decls() -> Syntax {\n"
          << "    char*[] srcs;\n"
          << "    srcs.push(\"export function ggu_k() -> int { return " << value << "; }\\n\");\n"
          << "    return quote { #@srcs; };\n"
          << "}\n";
    };
    {
        std::ofstream m(dir / "ggu.phorm");
        m << "import ggg;\n"
          << "#graft ggg_decls();\n";
    }
    const std::string src = "import ggu;\nfunction main() -> int { return ggu_k(); }\n";
    auto run = [&]() {
        ModuleLoader::clear();
        Runtime rt;
        searchModuleDir(rt, dir);
        return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    };
    writeGen(5);
    auto first = run();
    REQUIRE(first.has_value());
    REQUIRE(*first == 5);
    writeGen(7);
    auto second = run();
    REQUIRE(second.has_value());
    REQUIRE(*second == 7);
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// The same through a module the grafting module does not import: the generator calls ggh_v, in
// ggh, whose body decides the generated code. A change there re-stales the grafting module, as
// every module whose code its comptime ran is recorded with its source hash.
TEST_CASE("a module grafting a generator is stale when code the generator calls changes", "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_graft_callee_body_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    auto writeHelper = [&](int value) {
        std::ofstream m(dir / "ggh.phorm");
        m << "export #noinline function ggh_v() -> int { return " << value << "; }\n";
    };
    {
        std::ofstream m(dir / "ggf.phorm");
        m << "import array;\n"
          << "import macro;\n"
          << "import string;\n"
          << "import ggh;\n"
          << "export #noinline function ggf_decls() -> Syntax {\n"
          << "    string s = `export function ggv_k() -> int {{ return {ggh_v()}; }}\\n`;\n"
          << "    char*[] srcs;\n"
          << "    srcs.push(s.data());\n"
          << "    return quote { #@srcs; };\n"
          << "}\n";
    }
    {
        std::ofstream m(dir / "ggv.phorm");
        m << "import ggf;\n"
          << "#graft ggf_decls();\n";
    }
    const std::string src = "import ggv;\nfunction main() -> int { return ggv_k(); }\n";
    auto run = [&]() {
        ModuleLoader::clear();
        Runtime rt;
        searchModuleDir(rt, dir);
        return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    };
    writeHelper(5);
    auto first = run();
    REQUIRE(first.has_value());
    REQUIRE(*first == 5);
    writeHelper(7);
    auto second = run();
    REQUIRE(second.has_value());
    REQUIRE(*second == 7);
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// A module's backtick literal evaluates in a comptime sandbox whose __phorm_init runs the
// module's prefix globals -- here `SER = ser()`, a private function the sandbox skips the body
// of. Asking the store for it fails, as the module (mid-compile) has not published it:
// "materializeImportedFunction: 'ser@void' ... published no body for it", on a cold parallel
// compile.
TEST_CASE("a module's comptime literal after a global its own function initializes", "[modules]") {
    auto dir = testTempDir() / "phorm_comptime_prefix_fn_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "cpf.phorm");
        m << "import array;\n"
          << "import string;\n"
          << "function ser() -> double[] {\n"
          << "    double[] c;\n"
          << "    for 0..4 : k { push(c, double(k) + 0.5); }\n"
          << "    return c;\n"
          << "}\n"
          << "double[] SER = ser();\n"
          << "export function cpf_at(i64 i) -> double { return SER[i]; }\n"
          << "export function cpf_msg(i64 i) -> string { return `at {i}`; }\n";
    }
    const std::string src = "import string;\nimport cpf;\n"
                            "function main() -> int { return int(cpf_at(2) * 2.0) + int(len(cpf_msg(3))); }\n";
    ModuleLoader::clear();
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 9);   // 2.5 * 2 + len("at 3")
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// The same prefix function, built in its module's comptime sandbox (the module has a comptime
// literal), then run again in a CONSUMER's comptime: the consumer's own literal runs the module's
// __phorm_init, which calls the function. The function reads one of its module's own globals, so
// its GLOBAL_ADDR must name the module: an unnamed one resolves against the consumer's own block.
// The globals before NAMES put its disp (16) past the consumer's 8 bytes, so a wrong block reads
// past the end ("GLOBAL_ADDR out of bounds") rather than silently reading the consumer's DIR.
TEST_CASE("a module's prefix function reads its own global in a consumer's comptime", "[modules]") {
    auto dir = testTempDir() / "phorm_comptime_prefix_global_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "gpo.phorm");
        m << "import array;\n"
          << "import string;\n"
          << "export const char* PAD_A = \"a\";\n"
          << "export const char* PAD_B = \"b\";\n"
          << "export const char*<2> NAMES = [\"brick\", \"stone\"];\n"
          << "function names() -> string[] {\n"
          << "    string[] out;\n"
          << "    for NAMES : s { push(out, string(*s)); }\n"
          << "    return out;\n"
          << "}\n"
          << "export const string[] BUILT = names();\n"
          << "export function gpo_shown(string s) -> string { return `{s}!`; }\n";
    }
    const std::string src = "import string;\nimport gpo;\n"
                            "const char* DIR = \"d\";\n"
                            "function main() -> int {\n"
                            "    string x = `{DIR}/{BUILT[1]}`;\n"
                            "    return int(len(x)) + (x == \"d/stone\" ? 100 : 0);\n"
                            "}\n";
    ModuleLoader::clear();
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 107);   // "d/stone": 7, and it matches
    ModuleLoader::clear();
    std::filesystem::remove_all(dir);
}

// A pmod a reader has open must not stop another process republishing it. The publish renames a
// new image over the old one (ModuleWriter::write, through publishPmodFile), and a plain Windows
// rename is refused while any handle on the target is open ("Failed to publish module file
// ...: Access is denied"). The open handle
// keeps reading the image it opened.
TEST_CASE("a pmod open for reading can be republished under it", "[modules]") {
    auto dir = testTempDir() / "phorm_pmod_republish_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto pmod = dir / "held.pmod";
    const std::string oldBytes = "PMOD the image a reader has open";
    const std::string newBytes = "PMOD the image another process publishes";
    {
        std::ofstream out(pmod, std::ios::binary);
        out << oldBytes;
    }
    {
        PmodReadFile held(pmod);
        REQUIRE(held.ok());
        const auto tmp = dir / "held.pmod.1234.tmp";
        {
            std::ofstream out(tmp, std::ios::binary);
            out << newBytes;
        }
        std::string why;
        const bool published = publishPmodFile(tmp, pmod, why);
        INFO("publish over the held pmod: " << why);
        REQUIRE(published);
        std::string seen(oldBytes.size(), '\0');
        REQUIRE(held.read(0, seen.data(), seen.size()));
        CHECK(seen == oldBytes);
    }
    std::ifstream in(pmod, std::ios::binary);
    const std::string now((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(now == newBytes);
    in.close();
    std::filesystem::remove_all(dir);
}

// `module_has<Sig>("module.function")` -- compile-time query for whether a
// module exports a name with a given signature.
//
// The query a plugin kit asks of a module it DISCOVERED rather than was written
// against: a directory of modules is only a widget set if each one actually
// provides the contract. Without it the failure surfaces inside generated code,
// naming a line the user never wrote.
//
// Three outcomes on purpose. MISSING (no such export) and MISMATCH (exported,
// wrong signature) send a reader to different places, and collapsing them into
// a bool is what makes a "not a valid plugin" message useless.
TEST_CASE("module_has: exported signature query", "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_modhas_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "mhalpha.phorm");
        a << "export struct State { int v; }\n"
             "export function make() -> State { State s; s.v = 1; return s; }\n"
             "export function describe() -> int { return 10; }\n";
        // A second module exporting the SAME name, so a match must not leak
        // across the module boundary.
        std::ofstream b(dir / "mhbeta.phorm");
        b << "export function describe() -> int { return 20; }\n";
    }
    // Encoded so one run covers every outcome: each digit is one query.
    auto result = runWithModuleDir(dir, "",
        "function main() -> int {\n"
        // exact match, including a module-qualified return type
        "    int a = module_has<function_ptr() -> int>(\"mhalpha.describe\");\n"
        "    int b = module_has<function_ptr() -> mhalpha.State>(\"mhalpha.make\");\n"
        // exported, wrong signature -- return type, then arity
        "    int c = module_has<function_ptr() -> bool>(\"mhalpha.describe\");\n"
        "    int d = module_has<function_ptr(int) -> int>(\"mhalpha.describe\");\n"
        // no such export
        "    int e = module_has<function_ptr() -> int>(\"mhalpha.nope\");\n"
        // the name exists, but in the OTHER module
        "    int f = module_has<function_ptr() -> int>(\"mhbeta.make\");\n"
        "    return a*1000000 + b*100000 + c*10000 + d*1000 + e*100 + f*10;\n"
        "}\n");
    REQUIRE(result.has_value());
    //          a b c d e f
    // expected 0 0 1 1 2 2  -> 0*1e6 + 0*1e5 + 1*1e4 + 1*1e3 + 2*1e2 + 2*10
    REQUIRE(*result == 11220);

    std::filesystem::remove_all(dir);
}

// `module.fn` as a VALUE is the address of that function, as an unqualified `fn` is.
//
// The member-access path rewrites it into a module-qualified identifier carrying the
// function_ptr type, marked a function reference: unmarked, IRGen looks for a GLOBAL
// `qfmod.twice` and fails with "unresolved variable" after the checker accepted it. An OVERLOADED name is picked by the function_ptr type expected, exactly as
// the unqualified path picks it.
TEST_CASE("a module-qualified function is usable as a value", "[modules][exec]") {
    auto dir = testTempDir() / "phorm_qualfn_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "qfmod.phorm");
        m << "export function twice(int v) -> int { return v * 2; }\n"
             "export function scale(int v) -> int { return v * 3; }\n"
             "export function scale(int v, int k) -> int { return v * k; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    const std::string src =
        "import qfmod;\n"
        "using One = function_ptr(int) -> int;\n"
        "function apply(One f, int v) -> int { return f(v); }\n"
        "function main() -> int {\n"
        "    One a = qfmod.twice;\n"            // a declaration
        "    int b = apply(qfmod.twice, 5);\n"  // an argument
        "    One c = qfmod.scale;\n"            // overloaded: the one taking (int)
        "    return a(1) * 100 + b * 10 + c(1);\n"
        "}\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    // twice(1) = 2, twice(5) = 10, scale(1) = 3
    REQUIRE(*result == 2 * 100 + 10 * 10 + 3);

    std::filesystem::remove_all(dir);
}

// A module's PRIVATE generic struct, declared inside a body the importer specializes (an
// exported function's generic callee, instantiated at the importer's call). The template
// travels in the .pmod flagged private, as a private generic function does; written only when
// exported, the importer's specialization would keep `Box<$0>`, its fields of the bare
// parameter ("No matching overload for '=@' with $0* and double*").
TEST_CASE("a module's private generic struct specializes in an importer", "[modules][exec]") {
    auto dir = testTempDir() / "phorm_privgen_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "pgmod.phorm");
        m << "struct<T> Holder { T* base; T tol; }\n"
             "function<T> f(T* p, T x) -> T {\n"
             "    Holder<T> h;\n"
             "    h.base =@ p;\n"
             "    h.tol = x;\n"
             "    return h.tol + h.base[0];\n"
             "}\n"
             "export function fd(double* p, double x) -> double { return f(p, x); }\n"
             "export function fi(int* p, int x) -> int { return f(p, x); }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    const std::string src =
        "import pgmod;\n"
        "function main() -> int {\n"
        "    double<1> d;\n"
        "    d[0] = 1.5;\n"
        "    int<1> i;\n"
        "    i[0] = 4;\n"
        "    return int(fd(&d[0], 2.5)) * 100 + fi(&i[0], 3);\n"
        "}\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 4 * 100 + 7);

    std::filesystem::remove_all(dir);
}

// A parameter that names no type parameter has nothing to deduce, so a generic's u8* takes
// any pointer, as a plain function's does, rather than comparing u8 against the argument's
// pointee. And a module's generic deduces T through a function-pointer parameter: the walk
// asking whether a type names a parameter must read the callable's parameter types, not their
// (absent) field NAMES, or a pmod-loaded `function_ptr(u8*, const $0*) -> $0` names none.
TEST_CASE("a module's generic deduces through a function pointer beside a u8* parameter", "[modules][exec]") {
    auto dir = testTempDir() / "phorm_genfp_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "genfp.phorm");
        m << "export struct<T> Op { u8* ctx; function_ptr(u8*, const T*) -> T f; }\n"
             "export function<T> Op(u8* ctx, function_ptr(u8*, const T*) -> T f) -> Op<T> {\n"
             "    Op<T> op;\n"
             "    op.ctx =@ ctx;\n"
             "    op.f = f;\n"
             "    return op;\n"
             "}\n"
             "export function<T> first(u8* p, T v) -> T { return v + T(p[0]); }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    const std::string src =
        "import genfp;\n"
        "struct Ctx { double add; }\n"
        "function shift(u8* c, const double* x) -> double { return x[0] + Ctx*(c).add; }\n"
        "function main() -> int {\n"
        "    Ctx c;\n"
        "    c.add = 5.0;\n"
        "    double x = 2.0;\n"
        "    Op<double> op = Op(&c, shift);\n"
        "    i32 one = 1;\n"
        "    i64 v = first(&one, i64(30));\n"
        "    return int(op.f(op.ctx, &x)) + int(v);\n"
        "}\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7 + 31);

    std::filesystem::remove_all(dir);
}

// A comptime run inside a module's own compile (here a backtick literal, the string module's
// #literal handler) serves the module's pending specializations; one of them inlining a
// function of the module itself must not ask for the module's published interface, which does
// not exist mid-compile ("appendDepGlobals: module 'ctself' has no published interface").
TEST_CASE("a comptime run in a module inlines the module's own function", "[modules][exec]") {
    auto dir = testTempDir() / "phorm_ctself_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "ctself.phorm");
        m << "import string;\n"
             "function mn(i64 a, i64 b) -> i64 { return a < b ? a : b; }\n"
             "function<T> fill(T* p, i64 n) -> void {\n"
             "    for 0..n : i {\n"
             "        const i64 k = mn(i, 3);\n"
             "        p[i] = T(k);\n"
             "    }\n"
             "}\n"
             "#inline function<T> work(T* p, i64 n) -> T {\n"
             "    fill(p, n);\n"
             "    string s = `filled {n}`;\n"
             "    return p[n - 1] + T(len(s));\n"
             "}\n"
             "export function wd(double* p, i64 n) -> double { return work<double>(p, n); }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run("import ctself;\nfunction main() -> int { double<5> b; return int(wd(&b[0], 5)); }\n",
                         g_testOptLevel);
    REQUIRE(result.has_value());
    // p[4] = min(4, 3) = 3, plus len("filled 5") = 8
    REQUIRE(*result == 3 + 8);

    std::filesystem::remove_all(dir);
}

// A private non-generic struct an exported function's carried body uses reaches the importer's
// registry, so its layout is known, but registered private, as a private callable is: it is
// not nameable there, bare or qualified.
TEST_CASE("an importer cannot name a module's private struct", "[modules][diagnostics]") {
    auto dir = testTempDir() / "phorm_privstruct_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "psmod.phorm");
        m << "struct Hidden { int v; }\n"
             "export function make() -> int { Hidden h; h.v = 3; return h.v; }\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto ok = rt.run("import psmod;\nfunction main() -> int { return make(); }\n", g_testOptLevel);
        REQUIRE(ok.has_value());
        REQUIRE(*ok == 3);
    }
    for (const char* use : {"Hidden h;", "psmod.Hidden h;"}) {
        Runtime rt;
        searchModuleDir(rt, dir);
        const std::string src = std::string("import psmod;\nfunction main() -> int {\n    ") + use +
                                "\n    h.v = make();\n    return h.v;\n}\n";
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        auto err = capture.err();
        INFO(use);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find("Hidden") != std::string::npos);
    }

    std::filesystem::remove_all(dir);
}

// The private template travels, but the importer still cannot NAME it, bare or qualified.
TEST_CASE("an importer cannot name a module's private generic struct", "[modules][diagnostics]") {
    auto dir = testTempDir() / "phorm_privgen_name_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "pgname.phorm");
        m << "struct<T> Secret { T v; }\n"
             "function<T> g(T x) -> T { Secret<T> s; s.v = x; return s.v; }\n"
             "export function gi(int x) -> int { return g(x); }\n";
    }
    for (const char* use : {"Secret<int> s;", "pgname.Secret<int> s;"}) {
        Runtime rt;
        searchModuleDir(rt, dir);
        const std::string src = std::string("import pgname;\nfunction main() -> int {\n    ") + use +
                                "\n    s.v = gi(1);\n    return s.v;\n}\n";
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        auto err = capture.err();
        INFO(use);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find("Secret") != std::string::npos);
    }

    std::filesystem::remove_all(dir);
}

// An imported module's threadlocals are destroyed at thread exit, by that module's __tls_dtor.
//
// Nothing CALLs a module's __tls_dtor -- the runtime runs it by funcId -- so the import closure,
// which follows calls, cannot bring it into an importing program; it is served as the lifecycle
// hooks are (IR::tlsDtorFunction). And each module's is resolved by role: were the program's own
// unqualified `__tls_dtor` resolved to the dependency's, that one would run twice per thread.
TEST_CASE("an imported module's threadlocals are destroyed at thread exit", "[modules][exec]") {
    auto dir = testTempDir() / "phorm_tlsdtor_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "tlsdmod.phorm");
        m << "int g_runs = 0;\n"
             "struct Tr { int v; };\n"
             "destructor Tr { g_runs += 1; }\n"
             "threadlocal Tr t_tr;\n"
             "export function touch() -> void { t_tr.v = 1; }\n"
             "export function runs() -> int { return g_runs; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    const std::string src =
        "import std;\n"
        "import thread;\n"
        "import tlsdmod;\n"
        "int g_own = 0;\n"
        "struct Own { int v; };\n"
        "destructor Own { g_own += 1; }\n"
        "threadlocal Own t_own;\n"
        "function _touch_own() -> void { t_own.v = 1; }\n"
        "function main() -> int {\n"
        "    closure() -> void c = closure() -> void { touch(); _touch_own(); };\n"
        "    Thread th = spawn_thread(c);\n"
        "    if (th.tag == Thread::ok) { join(th.ok); }\n"
        "    return runs() * 10 + g_own;\n"
        "}\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    // The module's destructor once and the program's once, for the one thread that ended.
    REQUIRE(*result == 11);

    std::filesystem::remove_all(dir);
}

// A consumer that re-specializes a module's generic checks its body as that module, so it must
// see every private function the body calls, not only the module's inline-transported ones:
// `lanemax(const double<4>)` calls the private generic `larger` and so is not transported, and
// without it the call resolves against the other overload alone ("No matching overload ...
// Available overloads: lanemax(const float<8>)"); a private `scale` too large to inline is
// "Undefined variable". `gtop` is reached only through the consumer's own specialization, so
// nothing in the module keeps `scale`'s body alive but the declaration.
TEST_CASE("a re-specialized generic sees its module's private overloads", "[modules][generics]") {
    auto dir = testTempDir() / "phorm_privovl_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "privovl.phorm");
        m << "function<A> larger(A a, A b) -> A { return a > b ? a : b; }\n"
             "function lanemax(const double<4> s) -> double { return larger(larger(s[0], s[1]), larger(s[2], s[3])); }\n"
             "function lanemax(const float<8> s) -> float { return s[0]; }\n"
             "function<T, size_t L> probe_top(const T* x) -> T {\n"
             "    T<L> s;\n"
             "    for 0..i64(L) : k { s[k] = x[k]; }\n"
             "    return lanemax(s);\n"
             "}\n"
             "export function top4(const double* x) -> double { return probe_top<double, 4>(x); }\n"
             "function scale(double v) -> double {\n"
             "    double t = v;\n"
             "    for 0..4 : k { t += 1.0; if (t > 100.0) { t -= 1.0; } }\n"
             "    for 0..4 : k { t *= 2.0; if (t > 500.0) { t *= 0.5; } }\n"
             "    for 0..4 : k { t -= 3.0; if (t < 0.0) { t = -t; } }\n"
             "    return t;\n"
             "}\n"
             "export function<T> gtop(const T* x) -> T { return scale(x[0]); }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    const std::string src =
        "import privovl;\n"
        "function main() -> int {\n"
        "    double<4> v;\n"
        "    v[0] = 1.0; v[1] = 4.0; v[2] = 2.0; v[3] = 3.0;\n"
        "    return int(top4(&v[0])) - 4 + int(gtop(&v[0])) - 68;\n"
        "}\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    std::filesystem::remove_all(dir);
}

// regex_native inlines a full-clobber `#asm` kernel (every allocatable GPR pinned) into
// functions whose phis also cross partially-pinning blocks. Two spiller hazards meet there at
// -O0: a per-block sub-budget that skips a block reserving EVERY register (`k > reserved`) lets
// a parameter live across it reach the colourer with no register at all; and counting that
// block's pins into the function-wide callee-saved budget zeroes it, which switches the
// sub-budget off, so phis that need no callee-saved seats take all seven. Each fails as
// "register allocation failed". Forced, with no recompile-since stamp (a gate leg runs under
// one, and a pmod newer than it would be reused), so the module really compiles here.
TEST_CASE("regex_native compiles: full-clobber asm kernels beside callee-confined phis",
          "[modules][regalloc]") {
    const FlagOverride force("force-recompile", "1");
    const FlagOverride noStamp("recompile-since", "");
    Runtime rt;
    ModuleLoader::clear();
    const std::string src = "import std;\nimport regex_native;\nfunction main() -> int { return 0; }\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    ModuleLoader::clear();
}

// A module-qualified CONSTRUCTOR call must select that module's constructor.
//
// `Module.Type(args)` reaches the checker as a constructor call, not as the
// `Module.func(args)` member-access form, and the parser must keep the qualifier
// when it builds the callee. Dropped, the call resolves as a plain unqualified
// call to `State`, which a second imported module exporting a same-named type
// whose constructor has the SAME signature makes ambiguous: the qualifier written
// at the call site is the only thing that can answer that.
TEST_CASE("qualified constructor call selects the module", "[modules][types]") {
    auto dir = testTempDir() / "phorm_qctor_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        // Same type name, same ctor signature, different modules. Nothing but
        // the qualifier distinguishes the two calls below.
        std::ofstream a(dir / "qctora.phorm");
        a << "export struct State { i32 v; }\n"
             "export function State() -> State { State r; r.v = 1; return r; }\n";
        std::ofstream b(dir / "qctorb.phorm");
        b << "export struct State { i32 v; }\n"
             "export function State() -> State { State r; r.v = 2; return r; }\n";
    }
    auto result = runWithModuleDir(dir, "",
        "function main() -> int {\n"
        "    qctora.State a = qctora.State();\n"
        "    qctorb.State b = qctorb.State();\n"
        "    return int(a.v) * 10 + int(b.v);\n"
        "}\n");
    REQUIRE(result.has_value());
    REQUIRE(*result == 12);

    std::filesystem::remove_all(dir);
}

TEST_CASE("Array literals of same-named module types use separate buffer constructors",
          "[modules][comptime][regression]") {
    const auto dir = testTempDir() / "buffer_ctor_modules";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "leftbuf.phorm") << R"(
        import array;
        export struct Item { int value; };
        export function read_left() -> int {
            Item a;
            a.value = 5;
            Item[] items = [a, a];
            return items[1].value;
        }
    )";
    std::ofstream(dir / "rightbuf.phorm") << R"(
        import array;
        export struct Item { int pad; int value; };
        export function read_right() -> int {
            Item b;
            b.pad = 1;
            b.value = 7;
            Item[] items = [b, b];
            return items[1].value;
        }
    )";
    auto result = runWithModuleDir(dir, "", R"(
        function main() -> int { return leftbuf.read_left() * 10 + rightbuf.read_right(); }
    )");
    REQUIRE(result.has_value());
    REQUIRE(*result == 57);
}

// The graft runs servedmod's initializer, which serves its `Array(string<3>)`. The program then
// instantiates the same constructor and must find it among Array's overloads, as it finds one
// it built itself.
TEST_CASE("a specialization a module served is found when the program instantiates it",
          "[modules][comptime][regression]") {
    const auto dir = testTempDir() / "served_specialization";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "servedmod.phorm") << R"(
        import array;
        import string;
        const string[] KEYS = ["a", "b", "c"];
        export function key_count() -> int { return int(len(KEYS)); }
    )";
    const char* program = R"(
        import macro;
        import string;
        import array;
        import servedmod;
        function probe() -> Syntax {
            int n = key_count();
            string out = `const int N = {n};`;
            return parse_stmt(data(&out));
        }
        #graft probe();
        const string[] MINE = ["x", "yy", "zzz"];
        function main() -> int { return N * 10 + int(len(MINE[2])); }
    )";
    runColdThenWarm(dir.string(), program, 33, [] {});
    std::filesystem::remove_all(dir);
}

// Two modules each define a `Row` and each instantiate `Array<Row>`. The specialization of
// `Array(T* ptr, size_t n)` named from its parameters alone -- `Array@Row*@size_t` -- under the
// template's home module would serve the second module to compile the FIRST one's body, and with
// it the other `Row`'s lifecycle: "DROP of 'Array<srb.Cell>', which has no destructor to call"
// in one import order, the wrong type's code in the other.
TEST_CASE("same-named types in two modules get separate specializations", "[modules][types]") {
    auto dir = testTempDir() / "phorm_samename_spec_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "sra.phorm");
        a << "import std;\n"
             "export struct Row { string label; };\n"
             "export struct State { Row[] rows; };\n"
             "export function set_rows(State* s, Row[] rows) -> void { s.rows = rows; }\n"
             "export function one_row(string l) -> Row[] { Row r; r.label = l; Row[] rs; push(rs, r); return rs; }\n";
        std::ofstream b(dir / "srb.phorm");
        b << "import std;\n"
             "export enum Cell : u8 { Null, Text(string) };\n"
             "export struct Row { Array<Cell> cells; };\n"
             "export function fetch_all() -> Array<Row> {\n"
             "    Array<Row> rows; Row r; push(r.cells, Cell::Text(\"b\")); push(r.cells, Cell::Text(\"c\"));\n"
             "    push(rows, r); return rows;\n"
             "}\n";
    }
    auto result = runWithModuleDir(dir, "",
        "import std;\n"
        "function main() -> int {\n"
        "    sra.State s;\n"
        "    sra.set_rows(&s, sra.one_row(\"abc\"));\n"
        "    Array<srb.Row> rows = srb.fetch_all();\n"
        "    return int(len(s.rows[0].label)) * 10 + int(len(rows[0].cells));\n"
        "}\n");
    REQUIRE(result.has_value());
    REQUIRE(*result == 32);

    std::filesystem::remove_all(dir);
}

// Two modules each have a generic function of the same name and parameters, and a program makes the
// same instance of both. The two instances share a mangled name, so the compiler's queue of
// instances to build must be asked by name AND module: asked by name alone, it answered with the
// first module's, already built, and the second one's body was never generated ("unlinked call
// target 'join@const double@const double'", or a call through a null address). Private and exported
// templates alike, and with the instance named from a generic struct of the same name as well.
TEST_CASE("same-named generic functions in two modules each get their body", "[modules][generics]") {
    const bool exported = GENERATE(false, true);
    const bool throughStruct = GENERATE(false, true);
    INFO("exported " << exported << ", through a generic struct " << throughStruct);
    auto dir = testTempDir() / "phorm_samename_generic_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string mark = exported ? "export " : "";
    auto write = [&](const char* file, const char* caller, const char* op) {
        std::ofstream f(dir / file);
        if (throughStruct)
            f << mark << "struct<T> Two { T x; T y; };\n"
              << mark << "#noinline function<T> join(const Two<T>* p) -> T { return p.x " << op << " p.y; }\n"
              << "export #noinline function<T> " << caller
              << "(const T a) -> T { Two<T> p; p.x = a; p.y = a; return join(&p); }\n";
        else
            f << mark << "#noinline function<T> join(const T a, const T b) -> T { return a " << op << " b; }\n"
              << "export #noinline function<T> " << caller << "(const T a) -> T { return join(a, a); }\n";
    };
    write("sga.phorm", "adds", "+");
    write("sgb.phorm", "multiplies", "*");
    runColdThenWarm(dir.string(),
                    "import sga;\n"
                    "import sgb;\n"
                    "function main() -> int { return int(adds(3.0)) * 10 + int(multiplies(3.0)); }\n",
                    69, [] {});
    std::filesystem::remove_all(dir);
}

// Two visible modules defining the same operator signature are ambiguous, and a
// visible GENERIC operator of the same lexeme must not hide it: specializing the
// generic before the scored step that reports ties would let `x + y` compile and
// silently run the generic.
TEST_CASE("operator clash between modules is not hidden by a generic", "[modules][operators]") {
    auto dir = testTempDir() / "phorm_opclash_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream v(dir / "ocv.phorm");
        v << "export struct V { int n; };\n";
        std::ofstream a(dir / "oca.phorm");
        a << "import ocv;\nexport operator + (V a, V b) -> int { return 1; }\n";
        std::ofstream b(dir / "ocb.phorm");
        b << "import ocv;\nexport operator + (V a, V b) -> int { return 2; }\n";
        std::ofstream g(dir / "ocg.phorm");
        g << "export operator<T> + (T a, T b) -> int { return 3; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
    auto result = rt.run(R"(
        import ocv;
        import oca;
        import ocb;
        import ocg;
        function main() -> int {
            V x;
            V y;
            return x + y;
        }
    )", g_testOptLevel);
    auto err = capture.err();   // stops the capture before the assertions below
    REQUIRE_FALSE(result.has_value());
    REQUIRE(err.find("Ambiguous operator '+'") != std::string::npos);
    REQUIRE(err.find("oca") != std::string::npos);
    REQUIRE(err.find("ocb") != std::string::npos);

    std::filesystem::remove_all(dir);
}

// A variable whose initializer fails is reported ONCE, by the initializer's own error. Left
// undeclared, each later use would add "Undefined variable" -- for an ambiguous for-each
// `begin`, errors naming the desugaring's synthesized `__foreach_iter`.
// Diagnostics are colored ("\x1B[1;31merror\x1B[0m:"); a test matching their text strips that first.
static std::string stripAnsi(const std::string& colored) {
    std::string text;
    for (size_t i = 0; i < colored.size(); ++i) {
        if (colored[i] == '\x1B') { while (i < colored.size() && colored[i] != 'm') ++i; continue; }
        text += colored[i];
    }
    return text;
}

TEST_CASE("a failed initializer does not cascade", "[modules][diagnostics]") {
    auto countErrors = [](const std::string& colored) {
        std::string text = stripAnsi(colored);
        size_t n = 0;
        for (size_t at = text.find("error:"); at != std::string::npos; at = text.find("error:", at + 1)) ++n;
        return n;
    };
    SECTION("a user variable") {
        Runtime rt;
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(R"(
            function main() -> int {
                int y = no_such_function();
                int z = y + 1;
                return z;
            }
        )", g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(countErrors(err) == 1);
    }
    SECTION("a return value, in a function and in a lambda") {
        Runtime rt;
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(R"(
            struct P { int x; };
            function less(P a, P b) -> bool { return a < b; }
            function main() -> int {
                P a;
                P b;
                auto f = lambda(P c, P d) -> bool { return c < d; };
                return 0;
            }
        )", g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(countErrors(err) == 2);
        REQUIRE(err.find("Return type mismatch") == std::string::npos);
    }
    SECTION("an ambiguous for-each begin") {
        auto dir = testTempDir() / "phorm_foreach_cascade_test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        {
            std::ofstream box(dir / "fcbox.phorm");
            box << "export struct Box { int n; };\nexport struct BoxIt { int i; };\n"
                   "export function end(Box b) -> BoxIt { BoxIt r; r.i = b.n; return r; }\n"
                   "export function advance(BoxIt* it) -> void { it.i += 1; }\n"
                   "export function elem(BoxIt* it) -> int { return it.i; }\n"
                   "export operator != (BoxIt a, BoxIt b) -> bool { return a.i != b.i; }\n";
            std::ofstream a(dir / "fca.phorm");
            a << "import fcbox;\nexport function begin(Box b) -> BoxIt { BoxIt r; return r; }\n";
            std::ofstream b(dir / "fcb.phorm");
            b << "import fcbox;\nexport function begin(Box b) -> BoxIt { BoxIt r; return r; }\n";
        }
        Runtime rt;
        searchModuleDir(rt, dir);
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(R"(
            import fcbox;
            import fca;
            import fcb;
            function main() -> int {
                Box b;
                int sum = 0;
                for b : x { sum += x; }
                return sum;
            }
        )", g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find("Ambiguous call to 'begin'") != std::string::npos);
        REQUIRE(countErrors(err) == 1);
        REQUIRE(err.find("__foreach_iter") == std::string::npos);
        std::filesystem::remove_all(dir);
    }
    SECTION("an import that resolves nowhere") {
        Runtime rt;
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(R"(
            import phorm_no_such_module;
            function area(Widget w) -> int { return w.width * w.height; }
            function main() -> int {
                Widget w;
                return area(w);
            }
        )", g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find("Cannot find module 'phorm_no_such_module'") != std::string::npos);
        REQUIRE(countErrors(err) == 1);
    }
}

// An error inside an imported module's source names that file. A bare
// "--> line 1:37" reads as a line of the importing file.
TEST_CASE("a diagnostic in an imported module names its file", "[modules][diagnostics]") {
    auto dir = testTempDir() / "phorm_diag_file_name_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream bad(dir / "dnbad.phorm");
        bad << "export function f() -> int { return undefined_name; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
    // A module whose front end fails throws out of the driver; its diagnostics are printed first.
    REQUIRE_THROWS_WITH(rt.run(R"(
        import dnbad;
        function main() -> int { return f(); }
    )", g_testOptLevel), Catch::Contains("front-end failed for 'dnbad'"));
    auto err = stripAnsi(capture.err());   // stops the capture before the assertions below
    INFO(err);
    REQUIRE(err.find("Undefined variable 'undefined_name'") != std::string::npos);
    REQUIRE(err.find("dnbad.phorm:1:37") != std::string::npos);
    std::filesystem::remove_all(dir);
}

// An error inside a module's generic points into that module; a note must name the line of
// THIS program that instantiated it, for a type's ctor as for a called generic function.
TEST_CASE("an error in a module generic notes the instantiating line", "[modules][diagnostics]") {
    auto noteFor = [](const char* program, const char* instantiated, const char* userLine) {
        Runtime rt;
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run(program, g_testOptLevel);
        auto err = stripAnsi(capture.err());   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        size_t note = err.find(std::string("note: in the instantiation of '") + instantiated);
        REQUIRE(note != std::string::npos);
        REQUIRE(err.find(userLine, note) != std::string::npos);
    };
    SECTION("a type's copy constructor") {
        noteFor(R"(
            import std;
            struct Res { int h; };
            destructor Res { }
            function main() -> int {
                Res[] rs;
                return 0;
            }
        )", "Array(array.const Array<Res>*)", "Res[] rs;");
    }
    SECTION("a generic function") {
        noteFor(R"(
            import std;
            struct P { int x; };
            function main() -> int {
                P[] v;
                sort(v);
                return 0;
            }
        )", "sort(", "sort(v);");
    }
}

// A qualified operator (`x mod.+ y`) resolves in that module ONLY: a qualifier naming no
// visible module, or a module without that operator, is an error -- never a quiet
// fallback to another module's operator or to the built-in one.
TEST_CASE("qualified operator names its module or is an error", "[modules][operators]") {
    auto dir = testTempDir() / "phorm_qualop_diag_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream v(dir / "qdv.phorm");
        v << "export struct V { int n; };\n";
        std::ofstream a(dir / "qda.phorm");
        a << "import qdv;\nexport operator + (V a, V b) -> int { return 1; }\n";
    }
    auto runExpectingError = [&](const std::string& expr, const char* expected) {
        Runtime rt;
        searchModuleDir(rt, dir);
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        std::string src = "import qdv;\nimport qda;\nfunction main() -> int {\n"
                          "    V x;\n    V y;\n    return " + expr + ";\n}\n";
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find(expected) != std::string::npos);
    };
    SECTION("a qualifier that names no visible module") {
        runExpectingError("x nosuch.+ y", "Operator qualifier 'nosuch' names no module visible here");
    }
    SECTION("a module without that operator") {
        runExpectingError("x qdv.+ y", "No operator '+' for (qdv.V, qdv.V) in module 'qdv'");
    }
    SECTION("not the built-in operator on ints") {
        runExpectingError("1 qda.+ 2", "No operator '+' for (int, int) in module 'qda'");
    }

    std::filesystem::remove_all(dir);
}

// A module's non-exported functions, generics and operators are not visible to an importer
// although their bodies travel to it for inlining and specialization: visibility is decided
// per callable, not per MODULE. The positive half
// (exported code still reaching them) is module_private_reach_selftest.
TEST_CASE("private module function is not visible to an importer", "[modules][visibility]") {
    auto dir = testTempDir() / "phorm_private_vis_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "pvm.phorm");
        m << "export struct PV { int n; };\n"
             "function helper(int x) -> int { return x + 100; }\n"
             "function<T> gen_helper(T x) -> T { return x; }\n"
             "operator + (PV a, PV b) -> int { return 5; }\n"
             "export function api(int x) -> int { return helper(x); }\n"
             // A plain `#from` extern: private to this module (only `export #from` publishes).
             "#if (PLATFORM == \"Windows\")\n"
             "#from \"ucrtbase\" { extern function abs(int x) -> int as _pv_abs; }\n"
             "#else\n"
             "#from \"libc.so.6\" { extern function abs(int x) -> int as _pv_abs; }\n"
             "#endif\n"
             "export function pv_mag(int x) -> int { return _pv_abs(x); }\n";
    }
    auto runExpectingError = [&](const std::string& body, const char* expected) {
        Runtime rt;
        searchModuleDir(rt, dir);
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        std::string src = "import pvm;\nfunction main() -> int {\n    PV p;\n    " + body + "\n}\n";
        auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        auto err = capture.err();   // stops the capture before the assertions below
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find(expected) != std::string::npos);
    };
    SECTION("a private function") {
        runExpectingError("return helper(1);", "helper");
    }
    SECTION("a private function, qualified") {
        runExpectingError("return pvm.helper(1);", "has no exported function or callable 'helper'");
    }
    SECTION("a private generic") {
        runExpectingError("return gen_helper(1);", "gen_helper");
    }
    SECTION("a private operator") {
        runExpectingError("return p + p;", "'+'");
    }
    SECTION("a private extern") {
        runExpectingError("return _pv_abs(-3);", "_pv_abs");
    }
    SECTION("a private extern, qualified") {
        runExpectingError("return pvm._pv_abs(-3);", "has no exported function or callable '_pv_abs'");
    }
    // The module does export `api`; only the argument does not fit. Reported as a missing
    // name, it would send a reader looking for an export that is there.
    SECTION("an exported function with an argument it does not take, qualified") {
        runExpectingError("return pvm.api(p);", "No matching overload for 'api'");
        runExpectingError("return pvm.api(p);", "api(int) -> int [pvm]");
    }
    SECTION("the exported function that calls them still works") {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run("import pvm;\nfunction main() -> int { return api(1) + pv_mag(-3); }\n",
                             g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 104);
    }

    std::filesystem::remove_all(dir);
}

// An ODBC statement handle has one owner, so odbc.Stmt is move-only. With a copy
// constructor that copies the handle and leaves the source to free it, `query`'s
// `OdbcResult<Stmt>::ok(q)` copies `q` into the result, `q` is then destroyed, and every
// fetch on the returned statement is SQL_INVALID_HANDLE. A live fetch needs a DSN, so
// this pins the invariant instead: a copy must not compile.
TEST_CASE("odbc.Stmt is move-only", "[modules][odbc][typecheck]") {
    Strng source = R"(
        import odbc;
        function main() -> int {
            odbc.Stmt a;
            odbc.Stmt b = a;
            return 0;
        }
    )";
    Runtime rt;
    typeCheckProgram(rt, source);
    INFO(rt.diag.formatErrors(false));
    REQUIRE(rt.diag.hasError("its copy constructor is deleted"));
}

// A const struct's scalar field converts through a constructor like the scalar it is.
// `fabs(t.hi)` with dd's `fabs(dd)` the only one visible and t a `const dd`: the field is a
// `const double`, which the constructor lookup must match to `dd(double)`: otherwise the
// argument needs "no conversion" and the double itself is bound as the dd, its body reading
// `a.hi` through the double's bits (a fault in JIT'd code; a wrong value in the interpreter).
// Both the inline binder and the out-of-line call.
TEST_CASE("a const struct's scalar field reaches a converting constructor", "[modules][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct P { double hi; double lo; }
        function P(double x) -> P { P p; p.hi = x; p.lo = 0.0; return p; }
        #inline function mag_in(P a) -> double { return a.hi < 0.0 ? -a.hi : a.hi; }
        #noinline function mag_out(P a) -> double { return a.hi < 0.0 ? -a.hi : a.hi; }
        function main() -> int {
            const P t = P(-3.0);
            int bad = 0;
            if (mag_in(t.hi) != 3.0) bad += 1;
            if (mag_out(t.hi) != 3.0) bad += 2;
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// An exported #inline function may call a private function of its module. The importer expands
// the body, checked as that module, so the private name is declared to importers (FN_PRIVATE)
// as a generic body's mentions are; otherwise the expansion fails "Undefined variable 'helper'"
// (math's fmod calling its out-of-window path). The importer still cannot name it.
TEST_CASE("an #inline export calls its module's private function", "[modules][visibility]") {
    auto dir = testTempDir() / "phorm_inline_private_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "ipm.phorm");
        m << "function ipm_helper(int x) -> int {\n"
             "    int s = 0;\n"
             "    for 0..x : i { s += i; }\n"
             "    return s;\n"
             "}\n"
             "export #inline function ipm_wrap(int x) -> int { return x < 0 ? 0 : ipm_helper(x); }\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run("import ipm;\nfunction main() -> int { return ipm_wrap(5) - 10; }\n", g_testOptLevel);
        REQUIRE(result.has_value());
        REQUIRE(*result == 0);
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run("import ipm;\nfunction main() -> int { return ipm_helper(5); }\n", g_testOptLevel);
        auto err = capture.err();
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(err.find("ipm_helper") != std::string::npos);
    }
    std::filesystem::remove_all(dir);
}

// An #inline export has no body in its module's pmod: an importer inlines it from the
// transported declaration. Taking its address needs one, which the importer builds from that
// declaration. The address-take queues it, and the importer's Pass 3.5 must not skip it as
// `#inline` ("published no body for it" at the FUNC_ADDR), with a direct call beside it or not.
TEST_CASE("an #inline export taken as a function pointer has a body", "[modules][inline]") {
    auto dir = testTempDir() / "phorm_inline_addr_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "iam.phorm");
        m << "export #inline function iam_twice(double x) -> double { return x + x; }\n";
    }
    const char* programs[] = {
        "import iam;\n"
        "function main() -> int {\n"
        "    function_ptr(double) -> double f = iam_twice;\n"
        "    return int(f(1.5)) - 3;\n"
        "}\n",
        "import iam;\n"
        "function main() -> int {\n"
        "    double d = iam_twice(2.0);\n"
        "    function_ptr(double) -> double f = iam_twice;\n"
        "    return int(f(1.5)) + int(d) - 7;\n"
        "}\n",
        "import iam;\n"
        "function main() -> int {\n"
        "    function_ptr(double) -> double f = iam.iam_twice;\n"
        "    return int(f(1.5)) - 3;\n"
        "}\n",
        "import iam as q;\n"
        "function main() -> int {\n"
        "    auto f = q.iam_twice;\n"
        "    return int(f(1.5)) - 3;\n"
        "}\n",
    };
    for (const char* src : programs) {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run(src, g_testOptLevel);
        INFO(src);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
    std::filesystem::remove_all(dir);
}

// `module.name` as a value picks an overload as the bare `name` does, by the function_ptr it is
// bound to, a typed binding included; with no type to choose by it says the name is overloaded,
// not "Module 'm' has no exported member 'name'".
TEST_CASE("a module-qualified overloaded function as a value picks by its function_ptr",
          "[modules][inline]") {
    auto dir = testTempDir() / "phorm_qualified_overload_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "qov.phorm");
        m << "export function qov_f(double x) -> double { return x + 1.0; }\n"
             "export function qov_f(int x) -> int { return x * 10; }\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run("import qov as q;\n"
                             "function main() -> int {\n"
                             "    function_ptr(double) -> double f = q.qov_f;\n"
                             "    function_ptr(int) -> int g = q.qov_f;\n"
                             "    return int(f(1.0)) + g(3) - 32;\n"
                             "}\n", g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 0);
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        OutputCapture capture(OutputCapture::Err, OutputCapture::Layer::Stream);
        auto result = rt.run("import qov;\n"
                             "function main() -> int { auto f = qov.qov_f; return 0; }\n", g_testOptLevel);
        auto err = capture.err();
        INFO(err);
        REQUIRE_FALSE(result.has_value());
        CHECK(err.find("'qov.qov_f' names 2 functions") != std::string::npos);
    }
    std::filesystem::remove_all(dir);
}

// `.Name` inside a MODULE means that module's own `Name`.
//
// A module's own types register under its module name, so a `.Name` pinned to
// NO_MODULE could only report "no script-local type" there, leaving a module NO
// way to name its own type once an import collides: a bare `Name` is a hard
// ambiguity error (correctly: silently preferring one would make the meaning
// depend on the import list), and a module cannot qualify with its own name.
// Covers all three positions the parser has to agree on: return type,
// declaration statement, and parameter.
TEST_CASE("leading dot names the module's own type", "[modules][types]") {
    auto dir = testTempDir() / "phorm_selfqual_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "sqleaf.phorm");
        a << "export struct State { i32 v; }\n";
        // Imports a module that also exports `State`, so every bare `State`
        // here would be ambiguous.
        std::ofstream b(dir / "sqbox.phorm");
        b << "import sqleaf;\n"
             "export struct State { i32 n; using ChildType = sqleaf.State; }\n"
             "export function State() -> .State { .State r; r.n = 7; return r; }\n"
             "export function bump(.State* s) -> i32 { s.n += 1; return s.n; }\n";
    }
    auto result = runWithModuleDir(dir, "",
        "function main() -> int {\n"
        "    sqbox.State b = sqbox.State();\n"
        "    return int(sqbox.bump(&b));\n"
        "}\n");
    REQUIRE(result.has_value());
    REQUIRE(*result == 8);

    std::filesystem::remove_all(dir);
}

// `module_alias_module("mod.Type", "Alias")` -- which module defines the target
// of a scoped `using` alias.
//
// Two things at once, and both are load-bearing for a generator reading an
// OPTIONAL type-valued declaration off a plugin:
//
//   - Scoped type aliases must survive `.pmod`: the type section carries an
//     alias count, alias names are interned (else they come back as ""), and
//     alias TARGETS are collected into the type table (else their ids are
//     invalid). Otherwise an alias works in-file and silently vanishes on
//     import, surfacing as "type has no type alias X" with nothing pointing at
//     serialization.
//   - Absence must be an ANSWER, not a diagnostic. A container that adopts
//     arbitrary children declares no ChildType, and asking is how you find out.
TEST_CASE("module_alias_module: scoped alias target across a module boundary",
          "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_aliasmod_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "maleaf.phorm");
        a << "export struct State { i32 v; }\n";
        // Declares the alias; its target lives in ANOTHER module, which is the
        // case that needs the target collected into the type table.
        std::ofstream b(dir / "mabox.phorm");
        b << "import maleaf;\n"
             "export struct State { i32 n; using ChildType = maleaf.State; }\n";
        // Declares no alias -- the legal "adopts anything" shape.
        std::ofstream c(dir / "maplain.phorm");
        c << "export struct State { i32 n; }\n";
    }
    auto result = runWithModuleDir(dir, kMacroStringImports,
        "function probe() -> Syntax {\n"
        // present: the target's module, across a module boundary
        "    string a = string(module_alias_module(\"mabox.State\", \"ChildType\"));\n"
        // absent on a type that resolves -- an answer, not an error
        "    string b = string(module_alias_module(\"maplain.State\", \"ChildType\"));\n"
        // absent because the alias name is wrong
        "    string c = string(module_alias_module(\"mabox.State\", \"Nope\"));\n"
        "    int p = a == string(\"maleaf\") ? 1 : 0;\n"
        "    int q = len(b) == 0 ? 1 : 0;\n"
        "    int r = len(c) == 0 ? 1 : 0;\n"
        "    string out = `function main() -> int {{ return {p}*100 + {q}*10 + {r}; }}`;\n"
        "    return parse_stmt(data(&out));\n"
        "}\n"
        "#graft probe();\n");
    REQUIRE(result.has_value());
    REQUIRE(*result == 111);

    std::filesystem::remove_all(dir);
}

// A generic alias's specializations cross a module boundary with it, and so does a generic
// signature spelled through one: `count_of(Array<strip<T>>)` holds the deferred application
// `strip<$0>`, which the importer reads back, deduces through and expands. The first Runtime
// compiles the module and writes its pmod; the second loads that pmod.
TEST_CASE("Generic alias specializations and a signature through one cross a module boundary",
          "[modules][generic][alias]") {
    auto dir = testTempDir() / "phorm_aliasspec_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "asmod.phorm");
        a << "import array;\n"
             "export using<T> pick = u8<1>;\n"
             "export using<T> pick<T*> = u8<2>;\n"
             "export using<T> pick<T**> = u8<3>;\n"
             "export using<T> strip = T;\n"
             "export using<T> strip<const T> = T;\n"
             "export function<T> count_of(Array<strip<T>> a) -> size_t { return len(a); }\n"
             "export function<T> width(T x) -> size_t { return sizeof<pick<T>>(); }\n";
    }
    const char* program =
        "import array;\n"
        "import asmod;\n"
        "function main() -> int {\n"
        "    int[] xs = [1, 2, 3];\n"
        "    int v = 0;\n"
        "    strip<const int> s = 4;\n"
        "    s += 1;\n"
        "    return int(sizeof<pick<int>>() * 10000 + sizeof<pick<int**>>() * 1000\n"
        "               + width(&v) * 100 + count_of(xs) * 10) + s;\n"
        "}\n";
    for (int pass = 0; pass < 2; ++pass) {
        INFO("pass " << pass << (pass == 0 ? " (compiles the module)" : " (loads its pmod)"));
        auto result = runWithModuleDir(dir, "", program);
        REQUIRE(result.has_value());
        REQUIRE(*result == 13235);   // 1, 3, 2, 3 and 5
    }

    std::filesystem::remove_all(dir);
}

// `module_has_sig(char*, char*)` / `module_has_sig_text` -- the same query with
// the signature as TEXT rather than a type argument.
//
// This is the form a GENERATOR must use. `module_has<Sig>` is a comptime fold,
// so its signature has to be a literal type at the call site -- which a macro
// that discovered its modules by scanning a directory cannot write: the
// parameter types mention modules whose names are not known until the scan
// runs. Tested through a `#graft` because both are comptime-only (they read the
// comptime CallableRegistry), which is also the only context that can call them.
//
// Same implementation underneath as the fold (CallableRegistry::describeModuleHas),
// so this pins the property that matters: a contract checked by a generator and
// the same contract checked by hand cannot disagree.
TEST_CASE("module_has_sig: signature-as-text query", "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_modhassig_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream a(dir / "mhsalpha.phorm");
        a << "export struct State { int v; }\n"
             "export function make() -> State { State s; s.v = 1; return s; }\n"
             "export function describe() -> int { return 10; }\n";
    }
    auto result = runWithModuleDir(dir, kMacroStringImports,
        "function probe() -> Syntax {\n"
        // the three outcome codes, matching the fold's numbering
        "    int a = module_has_sig(\"function_ptr() -> int\", \"mhsalpha.describe\");\n"
        "    int c = module_has_sig(\"function_ptr() -> bool\", \"mhsalpha.describe\");\n"
        "    int e = module_has_sig(\"function_ptr() -> int\", \"mhsalpha.nope\");\n"
        // the _text sibling: empty on a match, a message otherwise
        "    string t1 = string(module_has_sig_text(\"function_ptr() -> int\", \"mhsalpha.describe\"));\n"
        "    string t2 = string(module_has_sig_text(\"function_ptr() -> bool\", \"mhsalpha.describe\"));\n"
        "    int g = len(t1) == 0 ? 1 : 0;\n"
        "    int h = len(t2) > 0 ? 1 : 0;\n"
        // A struct return type must be rendered MODULE-QUALIFIED. This is the
        // property a plugin diagnostic lives on: two plugins may each export a
        // `State`, and an unqualified rendering prints identical text for
        // different types -- turning the message into the confusion it exists
        // to resolve.
        "    string t3 = string(module_has_sig_text(\"function_ptr() -> int\", \"mhsalpha.make\"));\n"
        "    int k = find(t3, string(\"mhsalpha.State\")) != NPOS ? 1 : 0;\n"
        "    string out = `function main() -> int {{ return {a}*100000 + {c}*10000 "
        "+ {e}*1000 + {g}*100 + {h}*10 + {k}; }}`;\n"
        "    return parse_stmt(data(&out));\n"
        "}\n"
        "#graft probe();\n");
    REQUIRE(result.has_value());
    //          a c e g h k
    // expected 0 1 2 1 1 1
    REQUIRE(*result == 12111);

    std::filesystem::remove_all(dir);
}

// `module_dir_path(char* spec) -> char*` -- the directory `#module_dir spec` imports from, or "".
//
// A generator that pairs with `#module_dir` (one `#graft` over every widget or tool in the
// directory) has to list the SAME directory the directive imported. The directive resolves a
// relative spec against the module search paths before the working directory; a generator that
// lists `spec` itself sees the working directory only, so the pair would agree only when the
// program is compiled from the directory that holds the plugins.
TEST_CASE("module_dir_path: a generator lists the directory #module_dir imported", "[modules][comptime]") {
    auto base = testTempDir() / "phorm_moddirpath_test";
    std::filesystem::remove_all(base);
    std::filesystem::create_directories(base / "mdpwidgets");
    {
        std::ofstream a(base / "mdpwidgets" / "mdpalpha.phorm");
        a << "export function describe() -> int { return 1; }\n";
        std::ofstream b(base / "mdpwidgets" / "mdpbeta.phorm");
        b << "export function describe() -> int { return 2; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, base);
    // The spec is RELATIVE and the working directory is not `base`: only the search path finds it.
    const std::string src = std::string(kMacroStringImports) +
        "import fs;\n"
        "#module_dir \"mdpwidgets\";\n"
        "function probe() -> Syntax {\n"
        "    string dir = string(module_dir_path(\"mdpwidgets\"));\n"
        "    int n = 0;\n"
        "    Result<string, DirEntry[]> r = list_dir(dir);\n"
        "    if (r.tag == Result<string, DirEntry[]>::ok) {\n"
        "        for r.ok : e { if (ends_with(e.name, \".phorm\")) { ++n; } }\n"
        "    }\n"
        "    int missing = len(string(module_dir_path(\"mdp_no_such_dir\"))) == 0 ? 1 : 0;\n"
        "    string out = `function main() -> int {{ return {n}*10 + {missing}; }}`;\n"
        "    return parse_stmt(data(&out));\n"
        "}\n"
        "#graft probe();\n";
    auto result = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    // two modules listed, and an unknown spec answers ""
    REQUIRE(*result == 21);

    std::filesystem::remove_all(base);
}

// The string-returning comptime intrinsics, and the property that makes them
// safe: a folded string is emitted through the RODATA path a string literal
// uses, not as an immediate.
//
// A `char*` immediate would be a host address baked into IR that is then
// serialized into a .pmod -- correct only in the process that folded it. So the
// second section is the load-bearing one: it folds inside a MODULE and reads
// the result back from the importer, i.e. across a serialize/reload.
TEST_CASE("signature_text / module_has_text fold through rodata", "[modules][comptime]") {
    auto dir = testTempDir() / "phorm_sigtext_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "stmod.phorm");
        m << "import string;\n"
             "export function sig() -> string {\n"
             "    return string(signature_text<function_ptr(int, double) -> bool>());\n"
             "}\n"
             "export function miss() -> string {\n"
             "    return string(module_has_text<function_ptr() -> int>(\"stmod.nope\"));\n"
             "}\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);

    SECTION("rendering, in the compiling unit") {
        std::string src =
            "import string;\n"
            "function main() -> int {\n"
            "    string a = string(signature_text<function_ptr(int, double) -> bool>());\n"
            "    string b = string(signature_text<function_ptr() -> int>());\n"
            "    int r = 0;\n"
            "    if (a == string(\"(int, double) -> bool\")) { r += 1; }\n"
            "    if (b == string(\"() -> int\")) { r += 2; }\n"      // nullary: no `void` param
            "    return r;\n"
            "}\n";
        auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        REQUIRE(r.has_value());
        REQUIRE(*r == 3);
    }

    SECTION("a folded string survives a .pmod round-trip") {
        std::string src =
            "import stmod;\n"
            "import string;\n"
            "function main() -> int {\n"
            "    int r = 0;\n"
            "    if (sig() == string(\"(int, double) -> bool\")) { r += 1; }\n"
            // The whole diagnostic, composed at fold time in the module.
            "    if (len(miss()) > 0) { r += 2; }\n"
            "    return r;\n"
            "}\n";
        auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
        REQUIRE(r.has_value());
        REQUIRE(*r == 3);
    }

    std::filesystem::remove_all(dir);
}

// ============================================================================
// Basic Module Write/Read Tests
// ============================================================================

TEST_CASE("Module Serialization - Empty module", "[modules]") {
    Runtime rt;
    std::string path = tempModulePath();
    TempFile cleanup(path);

    // Write empty module
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("empty_module"));
        writer.setSourceHash(12345);
        requireWrite(writer, path);
    }

    // Read it back
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));
        REQUIRE(reader.moduleName() == ISYM("empty_module"));
        REQUIRE(reader.sourceHash() == 12345);

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->name == ISYM("empty_module"));
        REQUIRE(iface->functions.empty());
        REQUIRE(iface->structs.empty());
        REQUIRE(iface->enums.empty());
        REQUIRE(iface->globals.empty());
    }
}

// `--flag dump-pmod`'s text, which tools/pmoddiff.phorm parses: one `kind<TAB>key<TAB>value`
// record per line, the header's fields and a record per section with its size and content hash.
TEST_CASE("Module Serialization - dumpText records the header and every section", "[modules][pmoddiff]") {
    Runtime rt;
    std::string path = tempModulePath();
    TempFile cleanup(path);
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("dump_module"));
        writer.setSourceHash(0x3039);
        requireWrite(writer, path);
    }
    ModuleReader reader(rt.ctx);
    REQUIRE(reader.open(path));
    const std::string text = reader.dumpText(/*bodies=*/true);
    REQUIRE_FALSE(text.empty());
    CHECK(text.rfind("pmod\tdump_module\n", 0) == 0);
    CHECK(text.find("header\tsourceHash\t0x0000000000003039\n") != std::string::npos);
    CHECK(text.find("header\tcompilerHash\t") != std::string::npos);
    CHECK(text.find("section\tINTERFACE_STRINGS\tsize=") != std::string::npos);
    // Every line is a record of at least a kind and a key.
    size_t at = 0;
    while (at < text.size()) {
        const size_t nl = text.find('\n', at);
        REQUIRE(nl != std::string::npos);
        CHECK(text.find('\t', at) < nl);
        at = nl + 1;
    }
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Function signatures", "[modules]") {
    auto doubleType = rt.types.builtins().t_double;
    auto voidType = rt.types.builtins().t_void;

    // Mangled names go through CallableRegistry::mangleName so the test
    // doesn't depend on the current spelling of the format.
    ISymbol addMangle = CallableRegistry::mangleName(
        ISYM("add"), {intType, intType, intType});
    ISymbol sinMangle = CallableRegistry::mangleName(
        ISYM("sin"), {doubleType, doubleType});
    ISymbol printHelloMangle = CallableRegistry::mangleName(
        ISYM("print_hello"), {voidType, voidType});

    // Write module with functions
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("math_module"));

        // add(int, int) -> int
        writer.addExportedFunction(
            ISYM("add"), addMangle, intType,
            {{ISYM("a"), intType}, {ISYM("b"), intType}}, 0, ISymbol(), BorrowFacts(), StackSummary{});

        // sin(double) -> double
        writer.addExportedFunction(
            ISYM("sin"), sinMangle, doubleType,
            {{ISYM("x"), doubleType}}, 0, ISymbol(), BorrowFacts(), StackSummary{});

        // print() -> void
        writer.addExportedFunction(
            ISYM("print_hello"), printHelloMangle, voidType, {}, 0, ISymbol(), BorrowFacts(), StackSummary{});

        requireWrite(writer, path);
    }

    // Read and verify
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->functions.size() == 3);

        // Verify add function
        auto& addFn = iface->functions[0];
        REQUIRE(addFn.name == ISYM("add"));
        REQUIRE(addFn.returnType == intType);
        REQUIRE(addFn.params.size() == 2);
        REQUIRE(addFn.params[0].first == ISYM("a"));
        REQUIRE(addFn.params[0].second == intType);
        REQUIRE(addFn.params[1].first == ISYM("b"));
        REQUIRE(addFn.params[1].second == intType);

        // Verify sin function
        auto& sinFn = iface->functions[1];
        REQUIRE(sinFn.name == ISYM("sin"));
        REQUIRE(sinFn.returnType == doubleType);
        REQUIRE(sinFn.params.size() == 1);
        REQUIRE(sinFn.params[0].first == ISYM("x"));
        REQUIRE(sinFn.params[0].second == doubleType);

        // Verify print_hello function
        auto& printFn = iface->functions[2];
        REQUIRE(printFn.name == ISYM("print_hello"));
        REQUIRE(printFn.returnType == voidType);
        // No-param functions get a void sentinel from the reader
        REQUIRE(printFn.params.size() == 1);
        REQUIRE(printFn.params[0].second == voidType);
    }
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Constants", "[modules]") {
    auto doubleType = rt.types.builtins().t_double;

    // Write module with constants (no values in format — just type info)
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("constants_module"));

        writer.addExportedConstant(ISYM("MAX_VALUE"), intType);
        writer.addExportedConstant(ISYM("MIN_VALUE"), intType);
        writer.addExportedConstant(ISYM("PI"), doubleType);

        requireWrite(writer, path);
    }

    // Read and verify — constants appear as globals with isConst=true
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->globals.size() == 3);

        REQUIRE(iface->globals[0].name == ISYM("MAX_VALUE"));
        REQUIRE(iface->globals[0].type == intType);
        REQUIRE(iface->globals[0].isConst == true);

        REQUIRE(iface->globals[1].name == ISYM("MIN_VALUE"));
        REQUIRE(iface->globals[1].type == intType);
        REQUIRE(iface->globals[1].isConst == true);

        REQUIRE(iface->globals[2].name == ISYM("PI"));
        REQUIRE(iface->globals[2].type == doubleType);
        REQUIRE(iface->globals[2].isConst == true);
    }
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Struct types", "[modules]") {

    // Create a struct type under the module name
    TypeInfo::Fields pointFields;
    pointFields.push_back(ISYM("x"), intType, 0);
    pointFields.push_back(ISYM("y"), intType, 4);
    auto pointType = rt.types.registerStruct("Point", ISYM("geometry_module"), ISymbol());
    rt.types.finalizeStruct(pointType, std::move(pointFields));

    // Write module with struct
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("geometry_module"));
        writer.addExportedStruct(pointType);
        requireWrite(writer, path);
    }

    // Read and verify
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->structs.size() == 1);

        auto loadedType = iface->structs[0];
        REQUIRE(loadedType->name == ISYM("Point"));
        REQUIRE(loadedType->kind == TypeInfo::Kind::STRUCT);
        REQUIRE(loadedType->fields.size() == 2);
        REQUIRE(loadedType->fields.names[0] == ISYM("x"));
        REQUIRE(loadedType->fields.names[1] == ISYM("y"));
        REQUIRE(loadedType->fields.types[0] == intType);
        REQUIRE(loadedType->fields.types[1] == intType);
        REQUIRE(loadedType->fields.offsets[0] == 0);
        REQUIRE(loadedType->fields.offsets[1] == 4);
    }
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Enum types", "[modules]") {
    rt.precompileImports("import string;");
    auto stringType = stringTypeOf(rt);
    REQUIRE(stringType != nullptr);

    // Create an enum type with payloads
    std::vector<ISymbol> variantNames = {ISYM("None"), ISYM("Some"), ISYM("Error")};
    std::vector<TypeInfo::ConstPointer> payloadTypes = {rt.types.builtins().t_void, intType, stringType};
    auto optionType = rt.types.registerEnum(
        "Option", rt.types.builtins().t_u8, variantNames, payloadTypes, ISYM("option_module"), ISymbol());

    // Write module with enum
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("option_module"));
        writer.addExportedEnum(optionType);
        requireWrite(writer, path);
    }

    // Read and verify
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->enums.size() == 1);

        auto loadedType = iface->enums[0];
        REQUIRE(loadedType->name == ISYM("Option"));
        REQUIRE(loadedType->kind == TypeInfo::Kind::ENUM);
        REQUIRE(loadedType->fields.size() == 3);
        REQUIRE(loadedType->fields.names[0] == ISYM("None"));
        REQUIRE(loadedType->fields.names[1] == ISYM("Some"));
        REQUIRE(loadedType->fields.names[2] == ISYM("Error"));
        REQUIRE(loadedType->fields.types[0] == rt.types.builtins().t_void);  // None has no payload (t_void)
        REQUIRE(loadedType->fields.types[1] == intType);  // Some(int)
        REQUIRE(loadedType->fields.types[2] == stringType);  // Error(string)
    }
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Globals", "[modules]") {

    // Write module with globals
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("globals_module"));

        // const global
        writer.addExportedGlobal(ISYM("CONST_VAL"), intType, true, ISymbol(), false, nullptr, nullptr);

        // mutable global needing runtime init
        writer.addExportedGlobal(ISYM("counter"), intType, false, ISymbol(), false, nullptr, nullptr);

        requireWrite(writer, path);
    }

    // Read and verify
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->globals.size() == 2);

        REQUIRE(iface->globals[0].name == ISYM("CONST_VAL"));
        REQUIRE(iface->globals[0].type == intType);
        REQUIRE(iface->globals[0].isConst == true);

        REQUIRE(iface->globals[1].name == ISYM("counter"));
        REQUIRE(iface->globals[1].type == intType);
        REQUIRE(iface->globals[1].isConst == false);
    }
}

TEST_CASE("Module Serialization - Dependencies", "[modules]") {
    Runtime rt;
    std::string path = tempModulePath();
    TempFile cleanup(path);

    // Write module with dependencies
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("app_module"));
        writer.addDependency(ISYM("math"), 111111, 0, 0, false);
        writer.addDependency(ISYM("io"), 222222, 0, 0, false);
        requireWrite(writer, path);
    }

    // Read and verify
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->dependencies.size() == 2);

        REQUIRE(iface->dependencies[0].name == ISYM("math"));
        REQUIRE(iface->dependencies[0].hash == 111111);
        REQUIRE(iface->dependencies[1].name == ISYM("io"));
        REQUIRE(iface->dependencies[1].hash == 222222);
    }
}

// A module's dependency records are interned into its INTERFACE strings, so their order is
// part of the interface hash. They must follow the dependency NAMES, not intern order: intern
// order depends on the importing program, and two programs sharing a module would disagree on
// its hash and recompile each other's pmods.
// The deps are interned zeta-first, against name order, so an intern-ordered walk shows here.
TEST_CASE("Module dependencies are recorded in name order rather than intern order", "[modules]") {
    ISymbol zeta = ISYM("ifo_zeta");
    ISymbol alpha = ISYM("ifo_alpha");
    TempModule zetaMod("export function z() -> int { return 1; }", "ifo_zeta");
    TempModule alphaMod("export function a() -> int { return 2; }", "ifo_alpha");
    TempModule userMod(R"(
        import ifo_zeta;
        import ifo_alpha;
        export function u() -> int { return z() + a(); }
    )", "ifo_user");
    const std::string& userPmod = userMod.file.path;

    std::vector<std::string> names;
    for (const auto& dh : ModuleReader::readDependencyHashes(userPmod)) names.push_back(dh.name.c_str());
    INFO("dependencies of ifo_user: " << names.size());
    REQUIRE(std::find(names.begin(), names.end(), std::string(zeta.c_str())) != names.end());
    REQUIRE(std::find(names.begin(), names.end(), std::string(alpha.c_str())) != names.end());
    REQUIRE(std::is_sorted(names.begin(), names.end()));
    ModuleLoader::clear();
}

// ============================================================================
// Type Checker Integration Tests
// ============================================================================

TEST_CASE("Module Import - Type checker loads module", "[modules]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile a real module (exported function + constant) via the production path, then import it.
    TempModule mod(R"(
        export function add(int a, int b) -> int { return a + b; }
        export const int MAGIC = 7;
    )", "test_math");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    requireTypeChecks(rt, R"(
        import test_math;
        function main() -> int {
            return 0;
        }
    )");
}

// A module exporting one constant, and a program returning it.
static const char* const kAnswerModule = R"(
        export const int ANSWER = 42;
    )";
static const char* const kReturnsAnswer = R"(
        import test_consts;
        function main() -> int {
            return test_consts.ANSWER;
        }
    )";

TEST_CASE("Module Import - Use imported constant", "[modules]") {
    ModuleLoader::clear();
    TempModule mod(kAnswerModule, "test_consts");

    Runtime rt;
    searchModuleDir(rt, testTempDir());
    requireTypeChecks(rt, kReturnsAnswer);
}

// A compile-time run during a module's check (a backtick string is one) builds what the run
// reaches, and only that. In the run's generator the module's own globals are not laid out yet,
// so building EVERY pending specialization would fail the whole module compile with "unresolved
// variable" on a pending body reading a module const (here `worker<double>`, inlined with
// `settled`, left pending by `dworker`). `srelax`'s run is the one that reaches it.
static const char* const kRunWithPendingConstReader = R"(
import string;
function<T> fault(T* seen) -> string {
    for 0..4 : i {
        if (seen[i] == T(0)) { return `block {i} is not in the sweep`; }
    }
    return "";
}
#inline function<T> relax(T* x) -> int { return len(fault(x)) > 0 ? 1 : 0; }
export function srelax(float* x) -> int { return relax<float>(x); }
export struct<T> Team {
    i64 n;
    i64 nworkers;
    T* scratch;
    i64 done;
}
const i64 SPENT = 2;
function<T> settled(Team<T>* t, T* d) -> i64 {
    if (t.n > 3) { return SPENT; }
    return 0;
}
function<T> spin(Team<T>* t, T* d) -> void {
    while (t.done == 0) {
        const i64 why = settled(t, d);
        if (why != 0) { t.done = why; }
    }
}
#inline function<T> worker(Team<T>* t, i64 w) -> void {
    if (w < 0 || w >= t.nworkers) { panic(`worker: id {w} outside [0, {t.nworkers})`); }
    spin(t, t.scratch);
}
export function dworker(Team<double>* t, i64 w) -> void { worker<double>(t, w); }
export function sworker(Team<float>* t, i64 w) -> void { worker<float>(t, w); }
)";

TEST_CASE("Module Import - a compile-time run builds only what it reaches", "[modules][comptime][exec]") {
    ModuleLoader::clear();
    TempModule mod(kRunWithPendingConstReader, "test_run_pending");

    Runtime rt;
    searchModuleDir(rt, testTempDir());
    auto r = rt.run(R"(
        import test_run_pending;
        function main() -> int {
            Team<double> t;
            t.n = 5;
            t.nworkers = 1;
            dworker(&t, 0);
            return int(t.done) - 2;
        }
    )", g_testOptLevel);   // 0 is correct
    REQUIRE(r.has_value());
    CHECK(r.value() == 0);
}

// An imported FP const reads as an immediate, as an integral one does. As an address and a load
// at every use, an imported `const double` in a map loop is a global address the vectorizer
// cannot expand at the preheader, and the loop stays scalar (activations' vexp over
// activations_data).
TEST_CASE("Module Import - an imported FP const folds and a loop over it vectorizes", "[modules][exec]") {
    ModuleLoader::clear();
    TempModule mod(R"(
        export const double SCALE_D = 2.5;
        export const double SHIFT_D = -0.75;
        export const float SCALE_F = 1.5f;
    )", "test_fp_consts");
    const char* src = R"(
        import std;
        import test_fp_consts;
        #noinline function scale(const double* x, double* y, i64 n) -> void {
            for 0..n : i { y[i] = x[i] * SCALE_D + SHIFT_D; }
        }
        function main() -> int {
            double<37> x; double<37> y;
            for 0..37 : i { x[i] = double(i) - 5.0; }
            scale(&x[0], &y[0], 37);
            int bad = 0;
            for 0..37 : i { if (y[i] != (double(i) - 5.0) * 2.5 - 0.75) { bad += 1; } }
            if (SCALE_F * 2.0f != 3.0f) { bad += 1; }
            return bad;
        }
    )";
    Runtime rt;
    searchModuleDir(rt, testTempDir());
    auto result = rt.run(src, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    if (g_testOptLevel != OptLevel::O2) return;   // the vectorizer is -O2's
    const std::string body = functionAsm(codeDumpOf(src, "asm", testTempDir().string()), "scale@");
    INFO(body);
    CHECK(countOf(body, targetVecReg()) > 0);   // widened
}

TEST_CASE("Module Import - script-local type shadows imported type "
          "(leading-dot disambiguation)", "[modules][exec]") {
    // Functional guard for the leading-dot disambiguation feature: a script may
    // define a type whose name collides with an imported one, and BOTH stay
    // usable -- `.Name` selects the script-local definition, while the imported
    // type is reached through the module's own functions / qualified names.
    // The module's `Gadget` (field `imp`) and the script's `Gadget` (field
    // `loc`) are distinct types with distinct fields; the program touches both,
    // so a dropped import or a collapsed type would fail to compile rather than
    // silently pass.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct Gadget { int imp; }
        export function make_gadget(int v) -> Gadget {
            Gadget g;
            g.imp = v;
            return g;
        }
    )", "shadowmod");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import shadowmod;
        struct Gadget { int loc; }
        function main() -> int {
            .Gadget g;                // script-local Gadget
            g.loc = 40;
            auto h = make_gadget(9);  // imported Gadget (inferred type)
            return g.loc + h.imp;     // 40 + 9 == 49 iff both types resolved
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 49);
}

TEST_CASE("Module Import - Qualified type resolution", "[modules]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct Point { int x; int y; };
    )", "test_geom");

    ModuleLoader::clear();
    Runtime rt;
    // Use qualified type name: test_geom.Point
    rt.addModuleSearchPath(tempDir);
    requireTypeChecks(rt, R"(
        import test_geom;
        function main() -> int {
            test_geom.Point p = test_geom.Point{1, 2};
            return p.x;
        }
    )");
}

// ============================================================================
// Global Data Serialization Tests
// ============================================================================

// A global for a serialization test: `name`, `size` bytes of `type`, initialized by `init` at
// runtime, or by bytes the test writes into initialData when `init` is null.
static GlobalVariable testGlobal(const char* name, const TypeInfo* type, size_t size, bool isConst,
                                 std::unique_ptr<Node> init) {
    GlobalVariable gv;
    gv.name = ISymbol::intern(name);
    gv.type = type;
    gv.size = size;
    gv.isConst = isConst;
    gv.initNode = std::move(init);
    return gv;
}

// Writes `ir` (built on its own CompileContext, so it does not inherit rt's accumulated
// globals) as module `name` exporting the globals named `exported`, then reads its global
// data back on `rt`, REQUIREd present.
static std::unique_ptr<ModuleGlobalData> roundTripGlobals(Runtime& rt, IR& ir, const char* name,
                                                          std::initializer_list<const char*> exported) {
    const std::string path = tempModulePath();
    TempFile cleanup(path);
    {
        ModuleWriter writer;
        writer.setModuleName(ISymbol::intern(name));
        for (const char* g : exported) {
            const ISymbol sym = ISymbol::intern(g);
            const GlobalVariable* gv = ir.globals.find(sym);
            REQUIRE(gv);
            writer.addExportedGlobal(sym, gv->type, gv->isConst, ISymbol(), false, gv->initNode.get(), nullptr);
        }
        writer.setIR(ir);
        requireWrite(writer, path);
    }
    ModuleReader reader(rt.ctx);
    REQUIRE(reader.open(path));
    auto gdata = reader.loadGlobalData();
    REQUIRE(gdata != nullptr);
    return gdata;
}

// Writes `ir` to `path` as module `name`, `addExports(writer)` naming its exports.
template <typename Exports>
static void writeModuleIR(const IR& ir, const char* name, const std::string& path, Exports&& addExports) {
    ModuleWriter writer;
    writer.setModuleName(ISymbol::intern(name));
    addExports(writer);
    writer.setIR(ir);
    requireWrite(writer, path);
}

// No exports, for writeModuleIR.
static void noExports(ModuleWriter&) {}

// The IR of the pmod at `path`, read by `reader` (which must outlive it), REQUIREd present.
static std::unique_ptr<IR> readModuleIR(ModuleReader& reader, const std::string& path) {
    REQUIRE(reader.open(path));
    auto ir = reader.loadIR();
    REQUIRE(ir != nullptr);
    return ir;
}

TEST_CASE("Module Serialization - Primitive const global with data", "[modules]") {
    Runtime rt;
    auto intType = rt.types.builtins().t_int;

    // Build an IR with a const int global (value = 42)
    CompileContext serCtx;
    IR ir(serCtx);
    size_t off = ir.globals.addVariable(testGlobal("ANSWER", intType, sizeof(int), true, nullptr));
    int value = 42;
    // Write value directly into initialData
    std::memcpy(ir.globals.initialData.data() + off, &value, sizeof(int));

    // Read back with loadGlobalData and verify
    {
        auto gdata = roundTripGlobals(rt, ir, "test_prim", {"ANSWER"});
        REQUIRE(gdata->totalSize >= sizeof(int));
        REQUIRE(gdata->initialData.size() >= sizeof(int));
        REQUIRE(gdata->variables.size() == 1);

        auto& v = gdata->variables[0];
        REQUIRE(v.name == ISYM("ANSWER"));
        REQUIRE(v.type == intType);
        REQUIRE(v.isConst == true);
        REQUIRE(v.size == sizeof(int));

        // Verify the raw bytes contain 42
        int readBack = 0;
        std::memcpy(&readBack, gdata->initialData.data() + v.offset, sizeof(int));
        REQUIRE(readBack == 42);
    }
}

TEST_CASE("Fixed literals do not alias writable module images", "[modules][rodata]") {
    RodataSegment segment;
    const size_t image = segment.addUnshared("", 1);
    const size_t empty = segment.getStringOffset("", 0);
    CHECK(empty != image);
    CHECK(segment.getStringOffset("", 0) == empty);

    const char bytes[] = {1, 0, 2};
    const size_t writable = segment.addUnshared(bytes, sizeof(bytes));
    const size_t literal = segment.getDataOffset(bytes, sizeof(bytes));
    CHECK(literal != writable);
    CHECK(segment.getDataOffset(bytes, sizeof(bytes)) == literal);

    segment.data[image] = 'x';
    segment.data[writable] = 3;
    CHECK(segment.data[empty] == 0);
    CHECK(segment.data[literal] == 1);
}

TEST_CASE("Module Serialization - Rodata roundtrip", "[modules]") {
    Runtime rt;
    rt.precompileImports("import string;");
    auto stringType = stringTypeOf(rt);
    REQUIRE(stringType != nullptr);

    // Build an IR with a string global (needs runtime init via initNode)
    CompileContext serCtx;
    IR ir(serCtx);
    const char* testStr = "hello world";
    ir.rodata.getStringOffset(testStr, std::strlen(testStr));
    ir.globals.addVariable(testGlobal("GREETING", stringType, 16 /* Strng size */, true,
                                      Node::makeStringLiteral(ISymbol::intern(testStr))));

    // Read back and verify rodata bytes survive and initNode is deserialized
    {
        auto gdata = roundTripGlobals(rt, ir, "test_rodata", {"GREETING"});
        REQUIRE(gdata->variables.size() == 1);

        auto& v = gdata->variables[0];
        REQUIRE(v.name == ISYM("GREETING"));
        REQUIRE(v.initNode != nullptr);
        REQUIRE(v.initNode->kind == NodeKind::STRING_LITERAL);

        // Verify rodata bytes
        REQUIRE(gdata->rodataBytes.size() >= 11);
        std::string readBack(gdata->rodataBytes.data(), 11);
        REQUIRE(readBack == "hello world");
    }
}

TEST_CASE("Module Serialization - Multiple globals with data", "[modules]") {
    Runtime rt;
    auto intType = rt.types.builtins().t_int;
    auto doubleType = rt.types.builtins().t_double;

    // Build IR with multiple globals
    CompileContext serCtx;
    IR ir(serCtx);
    int val1 = 100;
    double val2 = 3.14;
    size_t off1 = ir.globals.addVariable(testGlobal("X", intType, sizeof(int), true, nullptr));
    size_t off2 = ir.globals.addVariable(testGlobal("Y", doubleType, sizeof(double), false, nullptr));
    // Write values directly into initialData
    std::memcpy(ir.globals.initialData.data() + off1, &val1, sizeof(int));
    std::memcpy(ir.globals.initialData.data() + off2, &val2, sizeof(double));

    // Read back and verify
    {
        auto gdata = roundTripGlobals(rt, ir, "test_multi", {"X", "Y"});
        REQUIRE(gdata->variables.size() == 2);

        // Verify X
        auto& vx = gdata->variables[0];
        REQUIRE(vx.name == ISYM("X"));
        int readX = 0;
        std::memcpy(&readX, gdata->initialData.data() + vx.offset, sizeof(int));
        REQUIRE(readX == 100);

        // Verify Y
        auto& vy = gdata->variables[1];
        REQUIRE(vy.name == ISYM("Y"));
        double readY = 0.0;
        std::memcpy(&readY, gdata->initialData.data() + vy.offset, sizeof(double));
        REQUIRE(readY == Approx(3.14));
    }
}

TEST_CASE("Module Serialization - InitNode AST roundtrip", "[modules]") {
    Runtime rt;
    auto intType = rt.types.builtins().t_int;

    // Build IR with a global that has an initNode (runtime init): a literal init expression
    CompileContext serCtx;
    IR ir(serCtx);
    ir.globals.addVariable(testGlobal("MY_VALUE", intType, sizeof(int), false,
                                      Node::makeLiteral(ISymbol::intern("123"), intType)));

    // Read back and verify initNode survived serialization
    {
        auto gdata = roundTripGlobals(rt, ir, "test_initnode", {"MY_VALUE"});
        REQUIRE(gdata->variables.size() == 1);

        auto& v = gdata->variables[0];
        REQUIRE(v.name == ISYM("MY_VALUE"));
        REQUIRE(v.initNode != nullptr);
        REQUIRE(v.initNode->kind == NodeKind::LITERAL);
        REQUIRE(v.initNode->literal.value == ISymbol::intern("123"));
    }
}

TEST_CASE("Module Import - const string global", "[modules]") {
    // Compile a module with a const string global, then import and use it.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        import std;
        export const string GREETING = "hello";
        export function getGreeting() -> string { return GREETING; }
    )", "test_init_str");

    Runtime rt;
    searchModuleDir(rt, tempDir);

    // Test both direct global access and function call returning string
    auto [result, output] = runCaptured(rt, R"(
        import test_init_str;
        function main() -> int {
            print(test_init_str.GREETING);
            string s = test_init_str.getGreeting();
            print(s);
            return int(len(test_init_str.GREETING)) * 100 + int(len(s));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 505);
    REQUIRE(output == "hello\nhello\n");
}

// ============================================================================
// End-to-end Global Import Tests
// ============================================================================

TEST_CASE("Module Import - const int global", "[modules]") {
    ModuleLoader::clear();
    TempModule mod(kAnswerModule, "test_consts");

    // Compile and run code that imports the global
    Runtime rt;
    searchModuleDir(rt, testTempDir());
    auto result = rt.run(kReturnsAnswer, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Import - const int global arithmetic", "[modules]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export const int X = 10;
        export const int Y = 32;
    )", "test_math_consts");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_math_consts;
        function main() -> int {
            return test_math_consts.X + test_math_consts.Y;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Import - const int global from source", "[modules]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module from source using isolated Runtime to avoid polluting
    // shared callables with Function* tied to a temporary IR
    TempModule mod(R"(
        export const int ANSWER = 42;
        export const int FACTOR = 10;
    )", "test_src_consts");

    // Import and run
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_src_consts;
        function main() -> int {
            return test_src_consts.ANSWER + test_src_consts.FACTOR;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 52);
}

TEST_CASE("Module Import - all global types from source", "[modules]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module via production path
    TempModule mod(R"(
        import std;
        export struct Point {
            int x;
            int y;
        };

        export struct Named {
            int id;
            string label;
        };

        export enum Color : u8 {
            Red,
            Green,
            Blue
        };

        export enum ResultType {
            Ok(int),
            Err(string)
        };

        export const int NUM = 7;
        export string GREETING = "hello";
        export Point ORIGIN = Point{0, 0};
        export Named ITEM = Named{42, "widget"};
        export Color COLOR = Color::Green;
        export ResultType STATUS = ResultType::Ok(200);
        export int[] NUMS = [10, 20, 30];
        export umap<int, string> LABELS = {1: "one", 2: "two"};
        export omap<int, string> SORTED = {3: "three", 1: "one", 2: "two"};
    )", "test_all_globals");

    // Import and verify all globals
    Runtime rt;
    searchModuleDir(rt, tempDir);

    auto result = runCaptured(rt, R"(
        import test_all_globals;
        function main() -> int {
            print(`NUM={test_all_globals.NUM}`);

            string s = test_all_globals.GREETING;
            print(`GREETING={s},len={int(len(s))}`);

            int ox = test_all_globals.ORIGIN.x;
            int oy = test_all_globals.ORIGIN.y;
            print(`ORIGIN={ox},{oy}`);

            int itemId = test_all_globals.ITEM.id;
            string itemLabel = test_all_globals.ITEM.label;
            print(`ITEM={itemId},{itemLabel}`);

            Color c = test_all_globals.COLOR;
            if (c.tag == Color::Green) {
                print(`COLOR=Green`);
            }

            ResultType r = test_all_globals.STATUS;
            if (r.tag == ResultType::Ok) {
                print(`STATUS=Ok({r.Ok})`);
            }

            int[] nums = test_all_globals.NUMS;
            print(`NUMS={nums[0]},{nums[1]},{nums[2]},len={int(len(nums))}`);

            umap<int, string> labels = test_all_globals.LABELS;
            print(`LABELS={int(len(labels))}`);
            string v1 = get(labels, 1);
            string v2 = get(labels, 2);
            print(`L1={v1},L2={v2}`);

            omap<int, string> sorted = test_all_globals.SORTED;
            print(`SORTED={int(len(sorted))}`);
            string s1 = get(sorted, 1);
            string s2 = get(sorted, 2);
            string s3 = get(sorted, 3);
            print(`S1={s1},S2={s2},S3={s3}`);

            return 0;
        }
    )", g_testOptLevel);
    auto& [exitCode, output] = result;
    fprintf(stderr, "[TEST] captured output:\n%s\n[/TEST]\n", output.c_str());
    REQUIRE(exitCode.has_value());
    REQUIRE(*exitCode == 0);
    REQUIRE(output.find("NUM=7") != std::string::npos);
    REQUIRE(output.find("GREETING=hello,len=5") != std::string::npos);
    REQUIRE(output.find("ORIGIN=0,0") != std::string::npos);
    REQUIRE(output.find("ITEM=42,widget") != std::string::npos);
    REQUIRE(output.find("COLOR=Green") != std::string::npos);
    REQUIRE(output.find("STATUS=Ok(200)") != std::string::npos);
    REQUIRE(output.find("NUMS=10,20,30,len=3") != std::string::npos);
    REQUIRE(output.find("LABELS=2") != std::string::npos);
    REQUIRE(output.find("L1=one,L2=two") != std::string::npos);
    REQUIRE(output.find("SORTED=3") != std::string::npos);
    REQUIRE(output.find("S1=one,S2=two,S3=three") != std::string::npos);
}

TEST_CASE("Module Import - Unqualified type resolution", "[modules]") {
    // Compile a real source-backed module exporting a struct, then reference the
    // struct by its UNQUALIFIED name (Rect, not test_shapes.Rect). An import
    // front-ends the module's SOURCE, so a sourceless interface pmod would never
    // be published and the import would MISS. Mirrors "Qualified type resolution"
    // above.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct Rect { int w; int h; };
    )", "test_shapes");

    ModuleLoader::clear();
    Runtime rt;
    // Use unqualified type name: Rect (resolved from the imported module)
    rt.addModuleSearchPath(tempDir);
    requireTypeChecks(rt, R"(
        import test_shapes;
        function main() -> int {
            Rect r = Rect{10, 20};
            return r.w;
        }
    )");
}

// ============================================================================
// IR Serialization Roundtrip Tests
// ============================================================================

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - Simple function roundtrip", "[modules][ir]") {

    // Build an IR with a simple function: add(a, b) -> a + b
    VReg v16, v17, v18;   // minted from the function in the build block, compared in the read block
    {
        CompileContext serCtx;   // isolated staging segments (don't inherit rt's accumulated globals)
        IR ir(serCtx);
        auto func = std::make_unique<Function>(ISYM("add"), intType);
        func->params.push_back({ISYM("a"), intType});
        func->params.push_back({ISYM("b"), intType});
        func->frameNumRegisters = 20;
        func->stackSize = 0;
        // RAX|RCX|RDX -- the clobber shape a small leaf like cp_step actually produces -- plus
        // xmm17 and mask register k1, so each stored word that numbers registers carries a bit.
        func->clobberMask = PhysRegSet{physGpr(0), physGpr(1), physGpr(2), physVec(17),
                                       VReg::phys(RegCls::Mask, regFileBase(RegCls::Mask) + 1)};
        func->clobberMaskComputed = true;
        v16 = func->mintGpr(8, false);
        v17 = func->mintGpr(8, false);
        v18 = func->mintGpr(8, false);
        func->paramVirtRegs = {v16, v17};

        auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
        entry->instructions.push_back(Instr::alloc_locals(0));
        entry->instructions.push_back(Instr::mov_rr(v18, v16));   // rd=v18, rs1=v16
        entry->instructions.push_back(Instr::add_rr(v18, v18, v17));  // rd=v18 = v18 + v17
        entry->instructions.push_back(Instr::mov_rr(physGpr(0), v18));    // RAX = result
        entry->instructions.push_back(Instr::ret());

        func->entryBlock = entry.get();
        func->blocks.push_back(std::move(entry));
        ir.mainFunction = func.get();
        ir.functions.push_back(std::move(func));

        writeModuleIR(ir, "test_ir_simple", path, [&](ModuleWriter& writer) {
            writer.addExportedFunction(ISYM("add"),
                CallableRegistry::mangleName(ISYM("add"), {intType, intType, intType}),
                intType,
                {{ISYM("a"), intType}, {ISYM("b"), intType}}, 0, ISymbol(), BorrowFacts(), StackSummary{});
        });
    }

    // Read back and verify
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);
        REQUIRE(ir->functions.size() == 1);

        auto& func = ir->functions[0];
        REQUIRE(func->name == ISYM("add"));
        REQUIRE(func->returnType == intType);
        REQUIRE(func->params.size() == 2);
        REQUIRE(func->params[0].first == ISYM("a"));
        REQUIRE(func->params[1].first == ISYM("b"));
        REQUIRE(func->frameNumRegisters == 20);
        // The clobber mask must survive the pmod round-trip, INCLUDING the "computed"
        // marker: a mask that read back as 0/uncomputed would silently disable the
        // per-callee refinement for every imported function.
        REQUIRE(func->clobberMaskComputed);
        REQUIRE(func->clobberMask ==
                PhysRegSet{physGpr(0), physGpr(1), physGpr(2), physVec(17),
                           VReg::phys(RegCls::Mask, regFileBase(RegCls::Mask) + 1)});
        REQUIRE(func->paramVirtRegs.size() == 2);
        REQUIRE(func->paramVirtRegs[0] == v16);
        REQUIRE(func->paramVirtRegs[1] == v17);

        REQUIRE(func->blocks.size() == 1);
        auto& block = func->blocks[0];
        REQUIRE(block->label == ISYM("entry"));
        REQUIRE(block->instructions.size() == 5);

        REQUIRE(block->instructions[0].op == OpRegistry::ALLOC_LOCALS);
        REQUIRE(block->instructions[1].op == Op::MOV_RR);
        REQUIRE(block->instructions[1].rd == v18);
        REQUIRE(block->instructions[1].rs1 == v16);
        REQUIRE(block->instructions[2].op == Op::ADD_RR);
        REQUIRE(block->instructions[2].rd == v18);
        REQUIRE(block->instructions[2].rs1 == v18);
        REQUIRE(block->instructions[2].rs2 == v17);
        REQUIRE(block->instructions[3].op == Op::MOV_RR);
        REQUIRE(block->instructions[3].rd == physGpr(0));
        REQUIRE(block->instructions[3].rs1 == v18);
        REQUIRE(block->instructions[4].op == Op::X86_RET);

        // Verify main function pointer is set
        REQUIRE(ir->mainFunction == func.get());
    }
}

// An #asm block's input, output and clobber sets survive the payload's wire form, each with a
// register outside the old 16-per-file masks (xmm17, k1) and the two files apart (rax vs xmm0).
TEST_CASE("IR Serialization - asm payload register sets roundtrip", "[modules][ir]") {
    const VReg k1 = VReg::phys(RegCls::Mask, regFileBase(RegCls::Mask) + 1);
    AsmBlockPayload p;
    p.inputs = PhysRegSet{physGpr(0), physVec(3)};
    p.outputs = PhysRegSet{physVec(17), physGpr(15)};
    p.clobbers = PhysRegSet{k1, physVec(0)};
    std::vector<uint8_t> bytes;
    const size_t n = serializeAsmBlockPayload(p, bytes);
    REQUIRE(n == bytes.size());
    size_t offset = 0;
    const AsmBlockPayload q = deserializeAsmBlockPayload(bytes.data(), offset, bytes.size());
    REQUIRE(offset == bytes.size());
    REQUIRE(q.inputs == p.inputs);
    REQUIRE(q.outputs == p.outputs);
    REQUIRE(q.clobbers == p.clobbers);
    REQUIRE(q.pinned() == (p.inputs | p.outputs | p.clobbers));
    REQUIRE_FALSE(q.inputs.contains(physVec(0)));   // rax is not xmm0
}

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - Control flow roundtrip", "[modules][ir]") {

    // Build IR with branches: if (a > 0) return 1; else return 0;
    VReg v16;   // minted from the function in the build block, compared in the read block
    {
        CompileContext serCtx;   // isolated staging segments (don't inherit rt's accumulated globals)
        IR ir(serCtx);
        auto func = std::make_unique<Function>(ISYM("is_positive"), intType);
        func->params.push_back({ISYM("a"), intType});
        func->frameNumRegisters = 18;
        v16 = func->mintGpr(8, false);
        func->paramVirtRegs = {v16};

        auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
        auto thenBlk = std::make_unique<BasicBlock>(ISYM("then"));
        auto elseBlk = std::make_unique<BasicBlock>(ISYM("else"));

        BasicBlock* thenPtr = thenBlk.get();
        BasicBlock* elsePtr = elseBlk.get();
        BasicBlock* entryPtr = entry.get();

        // entry: cmp v16, 0; jg then; jmp else
        entry->instructions.push_back(Instr::alloc_locals(0));
        entry->instructions.push_back(Instr::cmp_ri(v16, 0));
        entry->instructions.push_back(Instr::jg(thenPtr));
        entry->instructions.push_back(Instr::jmp(elsePtr));
        entry->successors = {thenPtr, elsePtr};

        // then: mov rax, 1; ret
        thenBlk->instructions.push_back(Instr::mov_ri(physGpr(0), 1));
        thenBlk->instructions.push_back(Instr::ret());
        thenBlk->predecessors = {entryPtr};

        // else: mov rax, 0; ret
        elseBlk->instructions.push_back(Instr::mov_ri(physGpr(0), 0));
        elseBlk->instructions.push_back(Instr::ret());
        elseBlk->predecessors = {entryPtr};

        func->entryBlock = entryPtr;
        func->blocks.push_back(std::move(entry));
        func->blocks.push_back(std::move(thenBlk));
        func->blocks.push_back(std::move(elseBlk));
        ir.functions.push_back(std::move(func));

        writeModuleIR(ir, "test_ir_cfg", path, noExports);
    }

    // Read back and verify control flow edges
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);
        REQUIRE(ir->functions.size() == 1);

        auto& func = ir->functions[0];
        REQUIRE(func->blocks.size() == 3);
        REQUIRE(func->entryBlock == func->blocks[0].get());

        auto* entryBlk = func->blocks[0].get();
        auto* thenBlk = func->blocks[1].get();
        auto* elseBlk = func->blocks[2].get();

        REQUIRE(entryBlk->label == ISYM("entry"));
        REQUIRE(thenBlk->label == ISYM("then"));
        REQUIRE(elseBlk->label == ISYM("else"));

        // Check branch targets
        REQUIRE(entryBlk->instructions.size() == 4);
        REQUIRE(entryBlk->instructions[1].op == Op::CMP_RI);
        REQUIRE(entryBlk->instructions[1].rs1 == v16);
        REQUIRE(entryBlk->instructions[1].imm == 0);
        REQUIRE(entryBlk->instructions[2].op == Op::X86_JG);
        REQUIRE(entryBlk->instructions[2].targetBlock() == thenBlk);
        REQUIRE(entryBlk->instructions[3].op == Op::X86_JMP);
        REQUIRE(entryBlk->instructions[3].targetBlock() == elseBlk);

        // Check successor/predecessor edges
        REQUIRE(entryBlk->successors.size() == 2);
        REQUIRE(entryBlk->successors[0] == thenBlk);
        REQUIRE(entryBlk->successors[1] == elseBlk);

        REQUIRE(thenBlk->predecessors.size() == 1);
        REQUIRE(thenBlk->predecessors[0] == entryBlk);

        REQUIRE(elseBlk->predecessors.size() == 1);
        REQUIRE(elseBlk->predecessors[0] == entryBlk);
    }
}

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - CALL instruction roundtrip", "[modules][ir]") {

    // Build IR with a CALL instruction
    VReg v16, v17, v18;   // minted from the function in the build block, compared in the read block
    {
        CompileContext serCtx;   // isolated staging segments (don't inherit rt's accumulated globals)
        IR ir(serCtx);
        auto func = std::make_unique<Function>(ISYM("caller"), intType);
        func->frameNumRegisters = 20;
        func->paramVirtRegs = {};
        v16 = func->mintGpr(8, false);
        v17 = func->mintGpr(8, false);
        v18 = func->mintGpr(8, false);

        auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
        entry->instructions.push_back(Instr::alloc_locals(0));

        // Load args and call add(10, 20)
        entry->instructions.push_back(Instr::mov_ri(v16, 10));
        entry->instructions.push_back(Instr::mov_ri(v17, 20));

        auto* addCallable = rt.callables.registerFunction(
            ISYM("add"), {intType, intType, intType}, ISYM("test_ir_simple"));
        Instruction callInstr = Instr::call(addCallable,
            {v16, v17}, {intType, intType}, v18, false, 42, nullptr);
        entry->instructions.push_back(std::move(callInstr));

        entry->instructions.push_back(Instr::mov_rr(physGpr(0), v18));
        entry->instructions.push_back(Instr::ret());

        func->entryBlock = entry.get();
        func->blocks.push_back(std::move(entry));
        ir.functions.push_back(std::move(func));

        writeModuleIR(ir, "test_ir_call", path, noExports);
    }

    // Read back and verify CALL
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);

        auto& block = ir->functions[0]->blocks[0];
        // Instructions: ALLOC_LOCALS, MOV_RI, MOV_RI, CALL, MOV_RR, RET
        REQUIRE(block->instructions.size() == 6);

        auto& call = block->instructions[3];
        REQUIRE(call.op == OpRegistry::CALL);
        // Module load qualifies the mangled name with the module prefix.
        ISymbol addMangle = CallableRegistry::mangleName(
            ISYM("add"), {intType, intType, intType});
        std::string qualified = std::string("test_ir_simple.") + addMangle.c_str();
        REQUIRE(call.funcName() == ISymbol::intern(qualified.c_str()));
        REQUIRE(call.callArgs.size() == 2);
        REQUIRE(call.callArgs[0] == v16);
        REQUIRE(call.callArgs[1] == v17);
        REQUIRE(call.callArgTypes().size() == 2);
        REQUIRE(call.callArgTypes()[0] == intType);
        REQUIRE(call.callArgTypes()[1] == intType);
        REQUIRE(call.callResult() == v18);
        REQUIRE(call.allocScopeId() == 42);
    }
}

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - Memory ops roundtrip", "[modules][ir]") {

    // Build IR with memory operations
    VReg v16, v17, v18, v19;   // minted from the function in the build block, compared in the read block
    {
        CompileContext serCtx;   // isolated staging segments (don't inherit rt's accumulated globals)
        IR ir(serCtx);
        auto func = std::make_unique<Function>(ISYM("mem_test"), intType);
        func->frameNumRegisters = 20;
        v16 = func->mintGpr(8, false);
        v17 = func->mintGpr(8, false);
        v18 = func->mintGpr(8, false);
        v19 = func->mintGpr(8, false);

        auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
        entry->instructions.push_back(Instr::alloc_locals(0));

        // MOV_RM: load from [base+disp]
        entry->instructions.push_back(Instr::mov_rm(v16, v17, 24));
        // MOV_MR size=4: store to [base+disp]
        entry->instructions.push_back(Instr::mov_mr(v17, 32, v16, 4));
        // LEA: address computation
        entry->instructions.push_back(Instr::lea_r(v18, v17, 64));
        // GLOBAL_ADDR (globalModule is required + round-trips)
        entry->instructions.push_back(Instr::global_addr(v19, 128, ISYM("mod")));

        entry->instructions.push_back(Instr::ret());

        func->entryBlock = entry.get();
        func->blocks.push_back(std::move(entry));
        ir.functions.push_back(std::move(func));

        writeModuleIR(ir, "test_ir_mem", path, noExports);
    }

    // Read back and verify
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);

        auto& instrs = ir->functions[0]->blocks[0]->instructions;
        REQUIRE(instrs.size() == 6);

        // MOV_RM
        REQUIRE(instrs[1].op == Op::MOV_RM);
        REQUIRE(instrs[1].rd == v16);
        REQUIRE(instrs[1].rs1 == v17);
        REQUIRE(instrs[1].operand() == InstrOperand{OpndAddr{24}});
        REQUIRE(instrs[1].size == 8);

        // MOV_MR size=4 (4-byte store)
        REQUIRE(instrs[2].op == Op::MOV_MR);
        REQUIRE(instrs[2].size == 4);
        REQUIRE(instrs[2].rd == v17);
        REQUIRE(instrs[2].rs1 == v16);
        REQUIRE(instrs[2].operand() == InstrOperand{OpndAddr{32}});

        // LEA
        REQUIRE(instrs[3].op == Op::LEA_R);
        REQUIRE(instrs[3].rd == v18);
        REQUIRE(instrs[3].rs1 == v17);
        REQUIRE(instrs[3].operand() == InstrOperand{OpndAddr{64}});

        // GLOBAL_ADDR
        REQUIRE(instrs[4].op == OpRegistry::GLOBAL_ADDR);
        REQUIRE(instrs[4].rd == v19);
        REQUIRE(instrs[4].operand() == InstrOperand{OpndGlobal{ISYM("mod"), 128}});
    }
}

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - From source roundtrip", "[modules][ir]") {

    // Compile from source, write, read back, verify structure
    {
        Strng moduleSource(R"(
            export function add(int a, int b) -> int {
                return a + b;
            }
        )");

        DiagnosticEngine diag;
        Parser parser(moduleSource, rt.ctx, diag);
        parser.setModuleName(ISYM("test_ir_from_src"));   // parsed AS the module it is checked as
        auto program = parser.parse();
        REQUIRE(program != nullptr);
        REQUIRE(!diag.hasErrors());

        TypeChecker checker(rt, rt.ctx, diag);
        checker.setModuleName(ISYM("test_ir_from_src"));
        checker.check(*program);
        REQUIRE(!diag.hasErrors());

        IRGen gen(&rt, rt.ctx);
        auto ir = gen.generate(*program, true);
        REQUIRE(ir != nullptr);

        writeModuleIR(*ir, "test_ir_from_src", path, [&](ModuleWriter& writer) {
            for (const auto& fnName : checker.getExports().callables) {
                auto* func = ir->getFunction(fnName);
                if (func) {
                    writer.addExportedFunction(fnName, func->name, func->returnType, func->params, 0,
                                               func->module, exportBorrowFacts(func), exportStackSummary(func));
                }
            }
        });
    }

    // Read back and verify
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);

        // Should have at least the add function (may also have __phorm_init)
        // Function name is mangled: "add@int@int"
        bool foundAdd = false;
        for (const auto& func : ir->functions) {
            // Check for mangled name (add@int@int) or plain name
            std::string name(func->name.c_str());
            if (name.find("add") == 0) {
                foundAdd = true;
                REQUIRE(func->returnType == intType);
                REQUIRE(func->params.size() == 2);
                REQUIRE(func->params[0].first == ISYM("a"));
                REQUIRE(func->params[0].second == intType);
                REQUIRE(func->params[1].first == ISYM("b"));
                REQUIRE(func->params[1].second == intType);

                // Should have at least one block with some instructions
                REQUIRE(!func->blocks.empty());
                REQUIRE(!func->blocks[0]->instructions.empty());
            }
        }
        REQUIRE(foundAdd);
    }
}

// ============================================================================
// End-to-End Cross-Module Function Call Tests
// ============================================================================

TEST_CASE("Module Import - cross-module function call", "[modules][e2e]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module with exported function via production path
    TempModule mod(R"(
        export function add(int a, int b) -> int {
            return a + b;
        }
    )", "test_func_call");

    // Import module and call the function
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_func_call;
        function main() -> int {
            return test_func_call.add(3, 4);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

TEST_CASE("Module Import - cross-module multiple functions", "[modules][e2e]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module with multiple exported functions via production path
    TempModule mod(R"(
        export function multiply(int a, int b) -> int {
            return a * b;
        }
        export function square(int x) -> int {
            return multiply(x, x);
        }
    )", "test_multi_func");

    // Import and call functions
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_multi_func;
        function main() -> int {
            return test_multi_func.square(5) + test_multi_func.multiply(2, 3);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 31);  // 25 + 6
}

TEST_CASE("Module Import - cross-module function with globals", "[modules][e2e]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module with exported function and global via production path
    TempModule mod(R"(
        export const int OFFSET = 100;
        export function offset_add(int x) -> int {
            return x + OFFSET;
        }
    )", "test_func_globals");

    // Import and call function that uses global
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_func_globals;
        function main() -> int {
            return test_func_globals.offset_add(42);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 142);  // 42 + 100
}

// A buffer whose element is laid out after it, on both sides of a stored module: the producer
// registers `Inner<2>` while Inner waits for NAMES' length, and the consumer may read the
// buffer's entry before Inner's.
TEST_CASE("Module Import - a struct holding a buffer of a struct sized by a table", "[modules][e2e][buffer]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        const auto NAMES = [10, 20, 30];
        struct Inner;
        export struct Outer { Inner<2> in; i64 after; }
        export struct Inner { i64 load; i64<len(NAMES)> v; }
        export function rows(const Inner<2>* p) -> i64 { return (*p)[0].v[2] + (*p)[1].v[2]; }
        export function last(const Outer* o) -> i64 { return o.after; }
    )", "test_unsized_elem");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_unsized_elem;
        function main() -> int {
            Outer o;
            o.after = 7;
            o.in[0].v[2] = 100;
            o.in[1].v[2] = 200;
            Inner<2> two = o.in;
            const int sizes = int(sizeof<Outer>()) - 72 + int(sizeof<Inner<2>>()) - 64;
            return int(last(&o) + rows(&two) + rows(&o.in)) + 1000 * sizes;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 607);
}

TEST_CASE("Module Import - cross-module buffer global and function", "[modules][e2e][buffer]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // Compile module with exported buffer global and function via production path
    TempModule mod(R"(
        export int<4> WEIGHTS = [1, 2, 3, 4];
        export function dot4(int<4> buf) -> int {
            return buf[0] * WEIGHTS[0] + buf[1] * WEIGHTS[1]
                 + buf[2] * WEIGHTS[2] + buf[3] * WEIGHTS[3];
        }
    )", "test_buf_mod");

    // Import and use both the buffer global and function
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_buf_mod;
        function main() -> int {
            int<4> vals = [10, 20, 30, 40];
            return test_buf_mod.dot4(vals);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // 10*1 + 20*2 + 30*3 + 40*4 = 10 + 40 + 90 + 160 = 300
    REQUIRE(*result == 300);
}

TEST_CASE_METHOD(SerializationFixture,"IR Serialization - FP operations roundtrip", "[modules][ir]") {
    auto doubleType = rt.types.builtins().t_double;

    // Build IR with FP operations
    VReg v16;   // minted from the function in the build block, compared in the read block
    {
        CompileContext serCtx;   // isolated staging segments (don't inherit rt's accumulated globals)
        IR ir(serCtx);
        auto func = std::make_unique<Function>(ISYM("fp_test"), doubleType);
        func->frameNumRegisters = 20;
        func->clobberMask = PhysRegSet{physVec(0), physVec(1)};
        func->clobberMaskComputed = true;
        v16 = func->mintGpr(8, false);

        auto entry = std::make_unique<BasicBlock>(ISYM("entry"));
        entry->instructions.push_back(Instr::alloc_locals(0));
        entry->instructions.push_back(Instr::movsd_rr(physVec(0), physVec(1)));   // FP move
        entry->instructions.push_back(Instr::sse_rr(Op::ADDSD_RR, physVec(0), physVec(0), physVec(1)));   // FP add
        entry->instructions.push_back(Instr::cvtsi2sd(physVec(0), v16));  // int->double
        entry->instructions.push_back(Instr::copy(physVec(2), physVec(3))); // FP copy: its class is its registers'
        entry->instructions.push_back(Instr::ret());

        func->entryBlock = entry.get();
        func->blocks.push_back(std::move(entry));
        ir.functions.push_back(std::move(func));

        writeModuleIR(ir, "test_ir_fp", path, noExports);
    }

    // Read back and verify
    {
        ModuleReader reader(rt.ctx);
        auto ir = readModuleIR(reader, path);

        auto& instrs = ir->functions[0]->blocks[0]->instructions;

        // Each operand's register class survives: for an FP op the op says it, for a COPY its
        // registers do, so a register's class has to round-trip with it.
        REQUIRE(instrs[1].op == Op::MOVSD_RR);
        REQUIRE(instrs[1].rd == physVec(0));
        REQUIRE(instrs[1].rs1 == physVec(1));
        REQUIRE(instrs[1].isRdFP());
        REQUIRE(instrs[1].isRsFP());

        REQUIRE(instrs[2].op == Op::ADDSD_RR);
        REQUIRE(instrs[2].isRdFP());
        REQUIRE(instrs[2].isRsFP());

        // CVTSI2SD: rd is FP, rs1 is GPR
        REQUIRE(instrs[3].op == Op::CVTSI2SD_RR);
        REQUIRE(instrs[3].rd == physVec(0));
        REQUIRE(instrs[3].rs1 == v16);
        REQUIRE(instrs[3].isRdFP());
        REQUIRE(!instrs[3].isRsFP());

        REQUIRE(instrs[4].op == Op::COPY);
        REQUIRE(instrs[4].rd.cls == RegCls::Vec);
        REQUIRE(instrs[4].rs1.cls == RegCls::Vec);
        REQUIRE(instrs[4].isRdFP());
        REQUIRE(instrs[4].isRsFP());
    }
}

// ============================================================================
// Buffer Type Serialization
// ============================================================================

// ============================================================================
// Generic Template Serialization (AST Section)
// ============================================================================

TEST_CASE("Module Generic - export/import generic struct", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct<T> Box {
            T value;
        };
    )", "test_gen_struct");

    // Import and use Box<int>
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_struct;
        function main() -> int {
            Box<int> b = Box<int>{42};
            return b.value;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - export/import generic struct multiple specializations", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct<T> Wrap {
            T val;
        };
    )", "test_gen_multi");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_multi;
        function main() -> int {
            Wrap<int> a = Wrap<int>{10};
            Wrap<int> b = Wrap<int>{32};
            return a.val + b.val;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - export/import generic struct with two type params", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct<K, V> MyPair {
            K first;
            V second;
        };
    )", "test_gen_pair");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_pair;
        function main() -> int {
            MyPair<int, int> p = MyPair<int, int>{10, 32};
            return p.first + p.second;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - export/import generic enum", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export enum<T> Option {
            None,
            Some(T)
        };
    )", "test_gen_enum");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_enum;
        function main() -> int {
            Option<int> x = Option<int>::Some(42);
            if (x.tag == Option<int>::Some) {
                return x.Some;
            }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - export/import generic function", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function<T> identity(T x) -> T {
            return x;
        }
    )", "test_gen_func");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_func;
        function main() -> int {
            return identity(42);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - generic function with multiple type params", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function<A, B> pick_first(A a, B b) -> A {
            return a;
        }
    )", "test_gen_func2");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_func2;
        function main() -> int {
            return pick_first(42, 99);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - generic struct + generic function combined", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct<T> Box {
            T value;
        };
        export function<T> unbox(Box<T> b) -> T {
            return b.value;
        }
    )", "test_gen_combo");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_combo;
        function main() -> int {
            Box<int> b = Box<int>{42};
            return unbox(b);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - generic struct with template constructor", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export int ctorCount = 0;
        export struct<T> Tracked {
            T value;
        };
        export function<T> Tracked(T v) -> Tracked<T> {
            Tracked<T> result;
            result.value = v;
            ctorCount = ctorCount + 1;
            return result;
        }
        export function getCtorCount() -> int {
            return ctorCount;
        }
    )", "test_gen_ctor");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_ctor;
        function main() -> int {
            Tracked<int> a = Tracked(10);
            Tracked<int> b = Tracked(20);
            return test_gen_ctor.getCtorCount();
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

TEST_CASE("Module Generic - generic enum with two type params (Result)", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export enum<T, E> ResultType {
            Ok(T),
            Err(E)
        };
    )", "test_gen_result");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_result;
        function main() -> int {
            ResultType<int, int> r = ResultType<int, int>::Ok(42);
            if (r.tag == ResultType<int, int>::Ok) {
                return r.Ok;
            }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Generic - export both generic and concrete types", "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export struct Point {
            int x;
            int y;
        };
        export struct<T> Box {
            T value;
        };
        export const int MAGIC = 100;
    )", "test_gen_mixed");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_gen_mixed;
        function main() -> int {
            Point p = Point{3, 4};
            Box<int> b = Box<int>{p.x + p.y};
            return b.value + test_gen_mixed.MAGIC;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 107);  // (3+4) + 100
}

// Regression: recompiling a module NAME with DIFFERENT content in the same process
// must re-register the new types, not serve the stale store entry ("type not registered
// at parse"). ParallelCompiler::resolveModule cannot reuse a persistent moduleStore_ entry
// unconditionally: a test (compileModuleFromSource) or a watch/REPL host recompiles a name
// with new content. Alternating two shapes under one name fires it at iter 1 in EVERY
// config (JIT / interp, no pool knobs) -- a straggler-free, deterministic check.
TEST_CASE("Module Generic - recompiling a module name with changed content re-registers types",
          "[modules][generic]") {
    std::string tempDir = testTempDir().string();
    const int N = 6;
    int fired = 0;
    int firstFire = -1;
    // Alternate TWO distinct module shapes under the same module NAME each
    // iteration. If a straggler async compile job from iter N (shape A) outlives
    // pc.compile() and writes into iter N+1's (shape B) store/registry, the import
    // resolves the wrong types -> parse error / wrong result. A homogeneous hammer
    // masks that (a straggler writes the same data the next iter expects).
    const char* shapeA = R"(
        export struct Point { int x; int y; };
        export struct<T> Box { T value; };
        export const int MAGIC = 100;
    )";
    const char* shapeB = R"(
        export struct Vec { int a; int b; int c; };
        export struct<T> Bag { T item; };
        export const int MAGIC = 200;
    )";
    const char* useA = R"(
        import test_repro_race;
        function main() -> int {
            Point p = Point{3, 4};
            Box<int> b = Box<int>{p.x + p.y};
            return b.value + test_repro_race.MAGIC;
        }
    )";
    const char* useB = R"(
        import test_repro_race;
        function main() -> int {
            Vec v = Vec{1, 2, 3};
            Bag<int> g = Bag<int>{v.a + v.b + v.c};
            return g.item + test_repro_race.MAGIC;
        }
    )";
    for (int iter = 0; iter < N; ++iter) {
        const bool useShapeA = (iter % 2) == 0;
        ModuleLoader::clear();
        std::string modulePath = tempPmodPath("test_repro_race");
        TempFile cleanup(modulePath);
        bool compiled = compileModuleFromSource(useShapeA ? shapeA : shapeB,
                                                 "test_repro_race", modulePath,
                                                 g_testOptLevel);
        if (!compiled) {
            ++fired; if (firstFire < 0) firstFire = iter;
            continue;
        }
        Runtime rt;
        searchModuleDir(rt, tempDir);
        auto result = rt.run(useShapeA ? useA : useB, g_testOptLevel);
        const int64_t expect = useShapeA ? 107 : 206;   // (3+4)+100  |  (1+2+3)+200
        if (!result.has_value() || *result != expect) {
            ++fired; if (firstFire < 0) firstFire = iter;
        }
    }
    INFO("fired " << fired << " / " << N << " (first at iter " << firstFire << ")");
    REQUIRE(fired == 0);
}

TEST_CASE_METHOD(SerializationFixture, "Module Serialization - Buffer type round-trip", "[modules][buffer]") {
    auto bufType = rt.types.registerBuffer(intType, 5);

    // Write module with function that takes/returns buffer type
    {
        ModuleWriter writer;
        writer.setModuleName(ISYM("buf_module"));
        writer.addExportedFunction(
            ISYM("sum_buf"),
            CallableRegistry::mangleName(ISYM("sum_buf"), {intType, bufType}),
            intType,
            {{ISYM("buf"), bufType}}, 0, ISymbol(), BorrowFacts(), StackSummary{});
        requireWrite(writer, path);
    }

    // Read and verify buffer type survives round-trip
    {
        ModuleReader reader(rt.ctx);
        REQUIRE(reader.open(path));

        auto iface = reader.loadInterface();
        REQUIRE(iface != nullptr);
        REQUIRE(iface->functions.size() == 1);

        auto& func = iface->functions[0];
        REQUIRE(func.name == ISYM("sum_buf"));
        REQUIRE(func.params.size() == 1);

        auto paramType = func.params[0].second;
        REQUIRE(paramType != nullptr);
        REQUIRE(paramType->isBuffer());
        REQUIRE(paramType->base == intType);
        REQUIRE(paramType->elementCount() == 5);
        REQUIRE(paramType->size == 5 * intType->size);
    }
}

// ============================================================================
// Cross-module dependency chain: A -> B -> script
// ============================================================================

TEST_CASE("Module Import - cross-module dependency globals", "[modules][e2e]") {
    // Module A exports a const int and a struct with constructor.
    // Module B imports A, exports globals whose initializers reference A's globals.
    // A script imports B and reads B's globals to verify the full chain.

    std::string tempDir = testTempDir().string();
    std::string modASource = tempDir + "/dep_mod_a.phorm";
    std::string modAPmod   = tempPmodPath("dep_mod_a");
    std::string modBSource = tempDir + "/dep_mod_b.phorm";
    std::string modBPmod   = tempPmodPath("dep_mod_b");
    TempFile cleanA1(modASource), cleanA2(modAPmod);
    TempFile cleanB1(modBSource), cleanB2(modBPmod);

    // Write module A source
    {
        std::ofstream f(modASource);
        f << R"(
export const int A_NUM = 5;

export struct Triple {
    int x;
    int y;
    int z;
};

function Triple(int a, int b, int c) -> Triple {
    Triple result;
    result.x = a;
    result.y = b;
    result.z = c;
    return result;
}

export const Triple A_TRI = Triple{1, 2, 3};
)";
    }

    // Write module B source
    {
        std::ofstream f(modBSource);
        f << R"(
import dep_mod_a;

export const int B_NUM = 7;

export Triple B_TRI = Triple{dep_mod_a.A_NUM, dep_mod_a.A_NUM + 1, dep_mod_a.A_NUM + 2};
)";
    }

    // Run script that imports B (which transitively depends on A) -- the loader auto-compiles the whole
    // chain (dep_mod_b + dep_mod_a) on demand from the import; no explicit pre-compile needed.
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import dep_mod_b;
        function main() -> int {
            // B_NUM=7, B_TRI=Triple{5,6,7}
            return dep_mod_b.B_NUM + dep_mod_b.B_TRI.x + dep_mod_b.B_TRI.y + dep_mod_b.B_TRI.z;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 25);
}

TEST_CASE("Module Import - cross-module user-defined traits", "[modules][e2e][traits]") {
    // Module A defines trait "Serializable" and applies it to a struct.
    // Module B defines trait "Drawable" and applies it to a struct.
    // A script imports both and verifies both traits survive serialization
    // by using hasTrait<T>("NAME") directly and #if compile-time branching.

    std::string tempDir = testTempDir().string();
    std::string modASource = tempDir + "/trait_mod_a.phorm";
    std::string modAPmod   = tempPmodPath("trait_mod_a");
    std::string modBSource = tempDir + "/trait_mod_b.phorm";
    std::string modBPmod   = tempPmodPath("trait_mod_b");
    TempFile cleanA1(modASource), cleanA2(modAPmod);
    TempFile cleanB1(modBSource), cleanB2(modBPmod);

    // Write module A source
    {
        std::ofstream f(modASource);
        f << R"(
#trait "Serializable";

export struct Widget {
    int id;
};
#addTrait Widget "Serializable";
)";
    }

    // Write module B source
    {
        std::ofstream f(modBSource);
        f << R"(
#trait "Drawable";

export struct Shape {
    int sides;
};
#addTrait Shape "Drawable";
)";
    }

    // Run script that imports both modules and checks traits via hasTrait -- the loader auto-compiles
    // trait_mod_a + trait_mod_b on demand from the imports.
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import trait_mod_a;
        import trait_mod_b;
        function check_widget() -> int {
            int r = 0;
            #if (hasTrait<Widget>("Serializable"))
                r = r + 1;
            #endif
            #if (hasTrait<Widget>("Drawable"))
                r = r + 10;
            #endif
            return r;
        }
        function check_shape() -> int {
            int r = 0;
            #if (hasTrait<Shape>("Serializable"))
                r = r + 100;
            #endif
            #if (hasTrait<Shape>("Drawable"))
                r = r + 1000;
            #endif
            return r;
        }
        function main() -> int {
            return check_widget() + check_shape();
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1001);  // Widget=Serializable(1), Shape=Drawable(1000)
}

// ============================================================================
// Module System: Dependency Globals, Internal Symbols, XMM Serialization
// ============================================================================

TEST_CASE("Module Import - transitive extern function pointer globals", "[modules][e2e]") {
    // Module A wraps an extern FFI function (sqrt) as a function pointer global.
    // Module B imports A and calls through that function pointer.
    // Script imports B — tests the full transitive chain with extern resolution.
    // This catches: stale dependency data, missing funcId init, wrong global offsets.

    std::string tempDir = testTempDir().string();
    std::string modASource = tempDir + "/fnptr_a.phorm";
    std::string modAPmod   = tempPmodPath("fnptr_a");
    std::string modBSource = tempDir + "/fnptr_b.phorm";
    std::string modBPmod   = tempPmodPath("fnptr_b");
    TempFile c1(modASource), c2(modAPmod), c3(modBSource), c4(modBPmod);

    {
        // `sqrt` lives in the platform C/math runtime under different library
        // names: msvcrt.dll on Windows, libm.so.6 on Linux, libSystem on macOS.
        // Name the correct one per OS -- the resolver applies no cross-platform
        // fallback, so a wrong name is a hard "unresolved extern" failure.
#ifdef _WIN32
        const char* mathLib = "msvcrt.dll";
#elif defined(__APPLE__)
        const char* mathLib = "libSystem.dylib";
#else
        const char* mathLib = "libm.so.6";
#endif
        std::ofstream f(modASource);
        f << "\n#from \"" << mathLib << "\" {\n"
          << "    extern function sqrt(double x) -> double as _c_sqrt;\n"
          << "}\n"
          << "export function_ptr(double) -> double sqrt = _c_sqrt;\n";
    }
    {
        std::ofstream f(modBSource);
        f << R"(
import fnptr_a;
export function calc(double x) -> double {
    return fnptr_a.sqrt(x);
}
)";
    }

    // The loader auto-compiles fnptr_b + fnptr_a on demand from the import below; no explicit pre-compile.
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import fnptr_b;
        function main() -> int {
            return int(fnptr_b.calc(9.0));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 3);  // sqrt(9.0) = 3.0
}

TEST_CASE("Module Import - internal helper function (not exported)", "[modules][e2e]") {
    // Exported function calls a non-exported internal helper.
    // Tests that internal functions are serialized and linked correctly.

    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        function helper(int x) -> int {
            return x * x + 1;
        }
        export function compute(int a, int b) -> int {
            return helper(a) + helper(b);
        }
    )", "test_internal_fn");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_internal_fn;
        function main() -> int {
            return test_internal_fn.compute(3, 4);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 27);  // helper(3)=10, helper(4)=17, total=27
}

TEST_CASE("Module Import - float constant in module function", "[modules][e2e]") {
    // Module function uses a float literal, which allocates an internal
    // float constant global during codegen. Tests that module-internal
    // globals (not declared in source) survive serialization.

    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function scale(float x) -> float {
            return x * 2.5f;
        }
    )", "test_float_const");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_float_const;
        function main() -> int {
            float v = test_float_const.scale(4.0f);
            return int(v);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 10);  // 4.0 * 2.5 = 10.0
}

TEST_CASE("Module Import - XMM registers in module functions", "[modules][e2e]") {
    // Module function takes and returns doubles: an imported XMM-class body runs correctly.

    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function lerp(double a, double b, double t) -> double {
            return a + (b - a) * t;
        }
    )", "test_xmm_mod");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_xmm_mod;
        function main() -> int {
            double v = test_xmm_mod.lerp(10.0, 20.0, 0.5);
            return int(v);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 15);  // lerp(10, 20, 0.5) = 15.0
}

TEST_CASE("Module Import - double comparison in module function", "[modules][e2e]") {
    // Module function compares doubles, testing that UCOMISD rs2
    // is correctly serialized (a lost rs2 crashes).

    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function clamp(double val, double lo, double hi) -> double {
            if (val < lo) { return lo; }
            if (val > hi) { return hi; }
            return val;
        }
    )", "test_dbl_cmp");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_dbl_cmp;
        function main() -> int {
            double a = test_dbl_cmp.clamp(-5.0, 0.0, 10.0);
            double b = test_dbl_cmp.clamp(7.0, 0.0, 10.0);
            double c = test_dbl_cmp.clamp(15.0, 0.0, 10.0);
            return int(a) + int(b) * 10 + int(c) * 100;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1070);  // 0 + 70 + 1000
}

TEST_CASE("Module Import - deep dependency chain A -> B -> C", "[modules][e2e]") {
    // Three-level chain: C imports B, B imports A.
    // A exports a function, B wraps it, C calls B's wrapper.
    // Tests that dependency global relocation works at arbitrary depth.

    std::string tempDir = testTempDir().string();
    std::string modASource = tempDir + "/chain_a.phorm";
    std::string modAPmod   = tempPmodPath("chain_a");
    std::string modBSource = tempDir + "/chain_b.phorm";
    std::string modBPmod   = tempPmodPath("chain_b");
    std::string modCSource = tempDir + "/chain_c.phorm";
    std::string modCPmod   = tempPmodPath("chain_c");
    TempFile c1(modASource), c2(modAPmod), c3(modBSource), c4(modBPmod), c5(modCSource), c6(modCPmod);

    {
        std::ofstream f(modASource);
        f << R"(
export const int BASE = 100;
export function add_base(int x) -> int {
    return x + BASE;
}
)";
    }
    {
        std::ofstream f(modBSource);
        f << R"(
import chain_a;
export function double_add(int x) -> int {
    return chain_a.add_base(x) * 2;
}
)";
    }
    {
        std::ofstream f(modCSource);
        f << R"(
import chain_b;
export function triple_op(int x) -> int {
    return chain_b.double_add(x) + 1;
}
)";
    }

    // The loader auto-compiles the whole chain (chain_c -> chain_b -> chain_a) on demand from the import
    // below; no explicit pre-compile needed.
    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import chain_c;
        function main() -> int {
            return chain_c.triple_op(5);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 211);  // add_base(5)=105, *2=210, +1=211
}

// ============================================================================
// Cross-Module Generic Specialization Tests
// ============================================================================

TEST_CASE("Module Generic - cross-module specialization reuse", "[modules][generic][e2e]") {
    // mod_gen exports a generic Box<T>
    // mod_user imports mod_gen, uses Box<int> internally
    // Script imports mod_user and also uses Box<int> — should reuse same type
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    TempModule genMod(R"(
        export struct<T> Box { T value; };
        export function<T> unbox(Box<T> b) -> T { return b.value; }
    )", "mod_gen");
    TempModule userMod(R"(
        import mod_gen;
        export function wrap_int(int x) -> int {
            Box<int> b = Box<int>{x};
            return unbox(b) + 1;
        }
    )", "mod_user");

    // Script imports mod_user and uses Box<int> directly
    Runtime rt;
    searchModuleDir(rt, tempDir);

    auto result = rt.run(R"(
        import mod_gen;
        import mod_user;
        function main() -> int {
            Box<int> b = Box<int>{100};
            return unbox(b) + wrap_int(5);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 106);  // unbox(100) + (5+1) = 106
}

// An imported specialization primes the cache of the template that PRODUCES it, not of every
// template its arguments deduce against. Deduction ignores a top-level const, so the const
// `[]@const Array<V>` a module exports (under ARRAY_CHECKED its body is a call, so it is
// served rather than expanded) deduced T=V against the mutable `[](Array<T>, size_t)` too,
// and the script's mutable `b.xs[i]` was answered with a `const V*`: "Return type mismatch:
// expected 'V*', got 'const V*'".
TEST_CASE("Module Generic - an imported const specialization does not answer the mutable template", "[modules][generic][e2e]") {
    RestoreDefinesOnExit restoreDefines;
    ComptimeDefineRegistry::instance().defineOne("ARRAY_CHECKED");
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    TempModule valMod(R"(
        import array;
        export enum V { num(int), list(V[]) }
        export operator [](const V* v, int index) -> V {
            if (v.tag == V::list) { return v.list[index]; }
            return V::num(0);
        }
    )", "mod_constspec");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import array;
        import mod_constspec;
        struct Box { V[] xs; }
        function last(Box* b) -> V* {
            push(b.xs, V::num(7));
            return &b.xs[len(b.xs) - 1];
        }
        function main() -> int {
            Box b;
            V* p = last(&b);
            return p.num;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

TEST_CASE("Module Generic - specialization not duplicated in downstream module", "[modules][generic][e2e]") {
    // mod_base exports generic MyPair<T>
    // mod_mid imports mod_base, uses MyPair<int> — should NOT serialize MyPair<int> functions
    // Script imports both, uses MyPair<int> — should work via re-specialization
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    TempModule baseMod(R"(
        export struct<T> MyPair { T first; T second; };
        export function<T> sum_pair(MyPair<T> p) -> T { return p.first + p.second; }
    )", "mod_base");
    TempModule midMod(R"(
        import mod_base;
        export function test_pair() -> int {
            MyPair<int> p = MyPair<int>{10, 20};
            return sum_pair(p);
        }
    )", "mod_mid");

    // Script imports both and uses MyPair<int> + test_pair
    Runtime rt;
    searchModuleDir(rt, tempDir);

    auto result = rt.run(R"(
        import mod_base;
        import mod_mid;
        function main() -> int {
            MyPair<int> p = MyPair<int>{3, 4};
            return sum_pair(p) + test_pair();
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 37);  // (3+4) + (10+20) = 37
}

// ============================================================================
// Internal global initNode serialization tests
// ============================================================================

TEST_CASE("Module Import - internal char* buffer global", "[modules][e2e][buffer]") {
    // Regression: internal (non-exported) globals with initNode (e.g., char*<N>
    // buffers with string literal elements) must serialize their initNode AST
    // blob so the importing program can generate runtime init code.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        const char*<3> _NAMES = ["alpha", "beta", "gamma"];
        export function get_name(int idx) -> char* {
            return _NAMES[idx];
        }
    )", "test_internal_buf");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_internal_buf;
        function main() -> int {
            char* name = test_internal_buf.get_name(1);
            // "beta" has length 4
            int n = 0;
            char* p = name;
            while (*p != char(0)) { ++n; ++@p; }
            return n;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 4);  // "beta" length
}

TEST_CASE("Module Import - internal char* buffer used in string construction", "[modules][e2e][buffer]") {
    // Tests that internal char* buffers work with string interpolation
    // (the datetime module's shape)
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        import std;
        const char*<4> _LABELS = ["zero", "one", "two", "three"];
        export function label(int idx) -> string {
            return string(_LABELS[idx]);
        }
    )", "test_internal_strbuf");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_internal_strbuf;
        function main() -> int {
            string s = test_internal_strbuf.label(2);
            return int(len(s));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 3);  // "two" length
}

TEST_CASE("Module Import - internal global with runtime init (non-buffer)", "[modules][e2e]") {
    // Ensures non-buffer internal globals with initNode also serialize correctly
    // (e.g., a char* global pointing to a string literal)
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        const char* _PREFIX = "hello";
        export function get_prefix() -> char* {
            return _PREFIX;
        }
    )", "test_internal_charptr");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_internal_charptr;
        function main() -> int {
            char* p = test_internal_charptr.get_prefix();
            int n = 0;
            while (*p != char(0)) { ++n; ++@p; }
            return n;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);  // "hello" length
}

TEST_CASE("Module Import - function pointer from imported module", "[modules][e2e]") {
    // Imported module functions should be usable as function pointers.
    // Tests: unqualified lookup in scope resolves to function_ptr type,
    //        FUNC_ADDR emitted for imported function, CALL_INDIRECT works.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function is_big(int x) -> bool {
            return x > 100;
        }
    )", "test_fp_mod");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import test_fp_mod;
        function main() -> int {
            function_ptr(int) -> bool fp = is_big;
            if (fp(200)) { return 1; }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

// Runs, on a Runtime searching `dir`, a program importing `module` that passes its `fn` to
// apply(function_ptr(int) -> int, 21).
static std::optional<int64_t> runApplyTo21(const std::string& dir, const char* module, const char* fn) {
    Runtime rt;
    searchModuleDir(rt, dir);
    const std::string src = std::string("\n        import ") + module + R"(;
        function apply(function_ptr(int) -> int f, int val) -> int {
            return f(val);
        }
        function main() -> int {
            return apply()" + fn + R"(, 21);
        }
    )";
    return rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
}

TEST_CASE("Module Import - function pointer passed as argument", "[modules][e2e]") {
    // Imported function passed as function_ptr argument to another function.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function double_it(int x) -> int {
            return x * 2;
        }
    )", "test_fp_arg_mod");

    auto result = runApplyTo21(tempDir, "test_fp_arg_mod", "double_it");
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Import - function pointer with expectedType disambiguates overloads", "[modules][e2e]") {
    // When a module exports multiple overloads, expectedType (function_ptr)
    // should disambiguate to the correct one via mangled name.
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        export function process(int x) -> int {
            return x * 2;
        }
        export function process(int x, int y) -> int {
            return x + y;
        }
    )", "test_fp_overload");

    auto result = runApplyTo21(tempDir, "test_fp_overload", "process");
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Module Import - local function pointer variable not confused with callable", "[modules][e2e]") {
    // A local function_ptr variable should NOT be treated as a function
    // reference — it's a reassignable variable (memory load, not FUNC_ADDR).
    Runtime rt;
    auto result = rt.run(R"(
function double_it(int x) -> int { return x * 2; }
function triple_it(int x) -> int { return x * 3; }
function main() -> int {
    function_ptr(int) -> int fp = double_it;
    int a = fp(10);
    fp = triple_it;
    int b = fp(10);
    return a + b;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 50);  // 20 + 30
}

// The script-local twin of the expectedType test above. A script function is declared into
// scope under its own name, ONE binding per name (the last overload's), so the pointer must
// be picked by the type it is converted to, not that binding: every use below would get the
// float `f`.
TEST_CASE("Function pointer: the expected type picks a script function's overload", "[modules][e2e]") {
    Runtime rt;
    auto result = rt.run(R"(
function f(double x) -> int { return 1; }
function f(float x) -> int { return 2; }
function<T> call(function_ptr(T) -> int g, T v) -> int { return g(v); }
function callD(function_ptr(double) -> int g) -> int { return g(1.0); }
function callF(function_ptr(float) -> int g) -> int { return g(1.0f); }
function main() -> int {
    int bad = 0;
    if (callD(f) != 1) { bad += 1; }
    if (callF(f) != 2) { bad += 1; }
    if (call<double>(f, 1.0) != 1) { bad += 1; }
    if (call<float>(f, 1.0f) != 2) { bad += 1; }
    // T from the value, then the f it names; the second after call<double> exists, which is
    // as viable (the float widens) but costs more.
    if (call(f, 1.0) != 1) { bad += 1; }
    if (call(f, 1.0f) != 2) { bad += 1; }
    function_ptr(double) -> int pd = f;
    function_ptr(float) -> int pf = f;
    if (pd(1.0) != 1 || pf(1.0f) != 2) { bad += 1; }
    if (f(1.0) != 1 || f(1.0f) != 2) { bad += 1; }
    return bad;
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Regression: a generic imported from a module (algorithm's sort -> _quicksort_c)
// that references a MODULE-PRIVATE global const (_INSERTION_THRESHOLD) must
// resolve that const when the generic is specialized fresh in the CONSUMER. The
// interface-only publish must carry SECTION_TEMPLATE_GLOBALS (not gate it on IR
// presence), or the const is an "Undefined variable". No other conphorm test
// instantiates the Phorm algorithm.sort.
TEST_CASE("Imported generic referencing a module-private const specializes at consumer",
          "[modules][generic][algorithm]") {
    Runtime rt;
    auto result = rt.run(R"(
import std;
function main() -> int {
    int[] xs;
    push(xs, 5); push(xs, 3); push(xs, 8); push(xs, 1); push(xs, 9); push(xs, 2);
    sort(xs);
    return xs[0];   // smallest after a correct sort
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

// Companion to the POD case above, but the module-private const is a NON-POD
// `string` (needs runtime construction; it is NOT byte-seeded into the consumer
// segment the way a scalar const is -- it is built by the module's chained
// __phorm_init). The consumer still needs the const's name+type in its
// dependencyGlobals so the generic body resolves `_SEP` when specialized; only
// the *value* path differs. Covers non-POD closure globals.
TEST_CASE("Imported generic referencing a NON-POD module-private const specializes at consumer",
          "[modules][generic]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    TempModule mod(R"(
        import string;
        const string _SEP = "ab";
        export function<T> sep_plus(T extra) -> size_t {
            return len(_SEP) + extra;
        }
    )", "npconst");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import npconst;
        function main() -> int {
            size_t n = 5;
            return int(sep_plus(n));   // len("ab")==2 + 5 == 7
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}


// A C-TYPE IN A MODULE EXTERN'S SIGNATURE, which is the one place a type's NAME
// is load-bearing across a .pmod round trip.
//
// `long`/`ulong`/`short`/... are host-sized, so each collapses onto a fixed-size
// type on any given platform. Encoded AS that type, one round-trips the size
// correctly and the name not at all. That is invisible almost everywhere -- but
// a serialized CALL carries its callee's MANGLED NAME, spelled from type names,
// while the import path re-registers the extern from the DESERIALIZED types. So
// the call looks up 'msvcrt.labs@long' against a registration made under
// 'msvcrt.labs@i32' and misses, leaving callTarget null:
//
//     CALL: no callTarget for 'msvcrt.labs@long'
//
// Only reachable through a MODULE: the same extern declared in a script compiles
// and runs, because nothing is ever re-registered from deserialized types. The
// test must CALL it -- resolving the name is what fails, so a test that only
// imported the module would pass with the failure present.
TEST_CASE("Module Import - extern whose signature uses a C-type resolves",
          "[modules][e2e][extern]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();

    // THE LIBRARY IS PLATFORM-GATED, like every other from-block in the tree.
    // `labs` is in the C runtime on both, and `long` is the point of the test:
    // 32-bit here, 64-bit there, and the name has to survive either way.
    TempModule mod(R"(
        #from #if (PLATFORM == "Windows") "msvcrt" #else "libc.so.6" #endif {
            extern function labs(long v) -> long;
        }
        export function abs_via_c(int v) -> int { return int(labs(long(v))); }
    )", "ctype_extern_mod");

    Runtime rt;
    searchModuleDir(rt, tempDir);
    auto result = rt.run(R"(
        import ctype_extern_mod;
        function main() -> int {
            return abs_via_c(-7);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
}

// Every type an exported declaration names must itself be exported. Phorm has no per-field
// visibility, so an importer reads, copies and destroys such a type -- and needs its layout and
// lifecycle functions from the interface. Each case compiles a module that names `Hidden` from one
// exported position; the control exports `Hidden` and must compile, so the rejection is the rule's.
TEST_CASE("Exports: an exported declaration may name only exported types",
          "[modules][export][diagnostic]") {
    auto dir = testTempDir() / "phorm_export_visibility_test";
    const char* positions[] = {
        "export struct Shown { Hidden h; int k; };\n",
        "export enum Wrap { Empty, Has(Hidden) };\n",
        "export function make_hidden(int n) -> Hidden { Hidden r; r.n = n; return r; }\n",
        "export function hidden_n(Hidden* h) -> int { return h.n; }\n",
        "export Hidden G_HIDDEN;\n",
    };
    auto compiles = [&](const std::string& hiddenDecl, const char* use) {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        {
            std::ofstream m(dir / "visibmod.phorm");
            m << hiddenDecl << use
              << "export function probe() -> int { return 1; }\n";
        }
        Runtime rt;
        searchModuleDir(rt, dir);
        // A module's front-end error aborts the compile by throwing rather than returning empty.
        try {
            auto result = rt.run(Strng("import visibmod;\nfunction main() -> int { return probe(); }\n"),
                                 g_testOptLevel);
            return result.has_value();
        } catch (const std::exception&) {
            return false;
        }
    };
    for (const char* use : positions) {
        INFO("exported position: " << use);
        CHECK_FALSE(compiles("struct Hidden { int n; };\n", use));
        CHECK(compiles("export struct Hidden { int n; };\n", use));
    }
    std::filesystem::remove_all(dir);
}

// An exported struct's SYNTHESIZED copy constructor belongs to its home module's interface, and a
// dependent can need its body before the home has built it: the dependent's front end (and its
// global #run) runs once the home's interface is published, while the home builds synthesized
// bodies in its backend tail. Here the consumer's frozen global copies a `Rec`, so its comptime
// calls `Rec@Rec*` from `synhome`. The consumer builds the member from the type and publishes it
// for the home; otherwise the freeze fails with "function body not linked for 'Rec@Rec*'".
// Discriminates at PHORM_PARALLEL_THREADS=1: serially the consumer's front end always precedes
// the home's backend tail. With workers the home usually wins.
TEST_CASE("Exports: a dependent's #run can copy a home type before the home builds its copy ctor",
          "[modules][export][lifecycle]") {
    auto dir = testTempDir() / "phorm_home_synth_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "synhome.phorm");
        m << "import string;\n"
             "export struct Rec { string s; int n; }\n"
             "export function make_rec(int n) -> Rec { Rec r; r.s = \"frozen\"; r.n = n; return r; }\n";
    }
    {
        std::ofstream m(dir / "synuse.phorm");
        m << "import string;\n"
             "import synhome;\n"
             "export Rec BASE = #run { return make_rec(35); };\n"
             "export function base_score() -> int { return BASE.n + int(len(BASE.s)); }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng("import synuse;\nfunction main() -> int { return base_score(); }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 41);
    std::filesystem::remove_all(dir);
}

// A module's #run reads an imported module's globals. One whose value its __phorm_init builds (a
// `const char*` into rodata, a `string`) holds it only after that init has run, so a MODULE
// compile's comptime interpreter must run its deps' inits: without them the `char*` reads null
// (and streaming it crashes the compiler in strlen) and the `string` empty. A literal table,
// baked into the module's initial data, always reads right; it is here as the control.
TEST_CASE("Exports: a module's #run sees an imported module's init-built globals",
          "[modules][export][comptime]") {
    auto dir = testTempDir() / "phorm_run_dep_init_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "rdi_home.phorm");
        m << "import string;\n"
             "export const u32<4> TBL = [11, 22, 33, 44];\n"
             "export const char* STR = \"hello\";\n"
             "export const string OWNED = \"owned!\";\n"
             "export function tbl_sum() -> u32 { u32 s = 0; for 0..4 : i { s += TBL[i]; } return s; }\n"
             "export function str_len() -> size_t { return STR ==@ null ? 900 : len(string(STR)); }\n";
    }
    {
        std::ofstream m(dir / "rdi_use.phorm");
        m << "import string;\n"
             "import rdi_home;\n"
             "export const u32 USE_TBL = #run { return tbl_sum(); };\n"
             "export const size_t USE_STR = #run { return str_len(); };\n"
             "export const size_t USE_OWNED = #run { return len(OWNED); };\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    // 110 + 5 + 10 * 6: the table sum, the char*'s length, ten times the string's.
    auto result = rt.run(Strng("import rdi_use;\n"
                               "function main() -> int { return int(USE_TBL + USE_STR + 10 * USE_OWNED); }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 175);
    std::filesystem::remove_all(dir);
}

// An imported module's #run-FROZEN global (a table module's const array) holds its value only
// after that module's __phorm_thaw has run, so a #run's comptime interpreter must run its deps'
// thaws as well as their inits, or every frozen table reads empty at compile time (unicode_props'
// BINARY: 0 names in a #run, 63 at run time). Read here from another module's #run and from the
// script's own.
TEST_CASE("Exports: a #run sees an imported module's #run-frozen globals",
          "[modules][export][comptime]") {
    auto dir = testTempDir() / "phorm_run_dep_thaw_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "rdt_home.phorm");
        m << "import std;\n"
             "export const u32[] FROZEN = #run { u32[] a; push(a, 7); push(a, 8); push(a, 9); return a; };\n";
    }
    {
        std::ofstream m(dir / "rdt_use.phorm");
        m << "import std;\n"
             "import rdt_home;\n"
             "export const u32 USE = #run { return u32(len(FROZEN)) * 100 + FROZEN[2]; };\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    // 309 from the module's #run, 3 from the script's.
    auto result = rt.run(Strng("import std;\n"
                               "import rdt_home;\n"
                               "import rdt_use;\n"
                               "const u32 MINE = #run { return u32(len(FROZEN)); };\n"
                               "function main() -> int { return int(USE + MINE); }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 312);
    std::filesystem::remove_all(dir);
}

// An importer folds an imported scalar const to an immediate when nothing initializes it at
// run time. A `const u8 X = #run {...}` IS initialized at run time (its value is stored by
// __phorm_init; the data bytes are a zero placeholder), but an internal global's init AST is
// written only to INTERNAL_META, which the interface-only publish an in-process importer reads
// lacks -- so folding it gives 0 on a cold compile and 13 on a warm one (from the full .pmod).
TEST_CASE("Exports: an importer does not fold a module's #run scalar const to its placeholder",
          "[modules][export][comptime]") {
    auto dir = testTempDir() / "phorm_run_scalar_fold_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "rsf_home.phorm");
        m << "export function get() -> int { return int(_X); }\n"
             "const u8 _X = #run { return u8(13); };\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng("import rsf_home;\nfunction main() -> int { return get(); }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 13);
    std::filesystem::remove_all(dir);
}

// The inliner's body walk must see a call inside an enum-variant construction. Invisible,
// `return Result<string, u8>::ok(u8(_lookup(n)));` counts no calls, is inlined into the
// importer, and the re-check there cannot resolve the module-private `_lookup` ("Undefined
// variable"). The string local keeps `_lookup` itself
// out of line, which is what left the private name to resolve.
TEST_CASE("Inline: a call inside an enum-variant construction is seen by the inliner",
          "[modules][inline]") {
    auto dir = testTempDir() / "phorm_inline_variant_call_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "ivc_home.phorm");
        m << "import std;\n"
             "function _lookup(string_view name) -> size_t {\n"
             "    string kept;\n"
             "    kept << name;\n"
             "    return len(kept) + 2;\n"
             "}\n"
             "export function lookup_value(string_view name) -> Result<string, u8> {\n"
             "    return Result<string, u8>::ok(u8(_lookup(name)));\n"
             "}\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng("import std;\nimport ivc_home;\n"
                               "function main() -> int { return int(lookup_value(\"abc\").ok); }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 5);
    std::filesystem::remove_all(dir);
}

TEST_CASE("moduleQualifierDot: the boundary is before any type arguments in the name",
          "[modules]") {
    auto split = [](const char* s) -> std::pair<std::string, std::string> {
        ISymbol mod, unqual;
        if (!splitModuleQualified(ISymbol::intern(s), mod, unqual)) return {"", s};
        return {mod.c_str(), unqual.c_str()};
    };
    // A synthesized glue name carries its type arguments in the name, and one of them
    // can be module-qualified: the dot in `hmap.Msg` is not the boundary.
    CHECK(split("umap.__dtor_umap<u32,function_ptr(u8*)->hmap.Msg>") ==
          std::make_pair(std::string("umap"),
                         std::string("__dtor_umap<u32,function_ptr(u8*)->hmap.Msg>")));
    CHECK(split("gl_kit.__dtor_WndProcState<4>") ==
          std::make_pair(std::string("gl_kit"), std::string("__dtor_WndProcState<4>")));
    // The plain shapes.
    CHECK(split("msvcrt.dll._c_sqrt2@double") ==
          std::make_pair(std::string("msvcrt.dll"), std::string("_c_sqrt2@double")));
    CHECK(split("pcre2-8._pcre2_compile@u8*") ==
          std::make_pair(std::string("pcre2-8"), std::string("_pcre2_compile@u8*")));
    CHECK(split("net.serve@function_ptr(http_proto.HttpRequest)->int") ==
          std::make_pair(std::string("net"),
                         std::string("serve@function_ptr(http_proto.HttpRequest)->int")));
    // Unqualified: no dot before the first delimiter.
    CHECK(split("__dtor_umap<u32,function_ptr(u8*)->hmap.Msg>").first.empty());
    CHECK(split("<@int@int").first.empty());
}

TEST_CASE("Exports: a module global holding a map of a module-typed function pointer is "
          "destroyed at teardown", "[modules][lifecycle]") {
    // The global's synthesized destructor is served from its home at teardown, and its
    // CALL to `umap.__dtor_umap<u32,function_ptr(u8*)->hmap.Msg>`, split at the dot
    // inside `hmap.Msg`, never resolves: "CALL: no callTarget" in the interpreter,
    // reached by any program that merely imports the module.
    auto dir = testTempDir() / "phorm_teardown_fnptr_map_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "hmap.phorm");
        m << "import std;\n"
             "export struct Msg { int v; }\n"
             "export using Handler = function_ptr(u8*) -> Msg;\n"
             "struct State { umap<u32, Handler> handlers; int n; }\n"
             "State g_state;\n"
             "export function hmap_count() -> int { return g_state.n; }\n";
    }
    Runtime rt;
    searchModuleDir(rt, dir);
    auto result = rt.run(Strng("import hmap;\nfunction main() -> int { return 7; }\n"),
                         g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 7);
    std::filesystem::remove_all(dir);
}

// A CALL's types survive the pmod as themselves. `void` is builtin id 0, which must not also
// mean "no type" to the IR serializer (a void return would come back NULL), and `f64` must not
// share its builtin id with `double` (it would come back as `double`). Either way a warm body
// would differ from the one that was compiled.
TEST_CASE("Modules: a call's void and f64 types survive the pmod round trip",
          "[modules][serialization][regression]") {
    auto dir = testTempDir() / "phorm_void_ret_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "vvmod.phorm");
        m << "export #noinline function vv_side(int* p) -> void { *p = 7; }\n"
             "export #noinline function vv_run() -> int { int x = 0; vv_side(&x); return x; }\n"
             "export #noinline function vv_f(f64 a) -> f64 { return a; }\n"
             "export #noinline function vv_g(f64 a) -> f64 { return vv_f(a) + a; }\n";   // not a tail call
    }
    const char* src =
        "import vvmod;\n"
        "function main() -> int { return vv_run(); }\n";
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run(Strng(src), g_testOptLevel);   // builds vvmod's pmod
        REQUIRE(result.has_value());
        CHECK(*result == 7);
    }
    Runtime rt;
    ModuleReader reader(rt.ctx);
    auto pmod = dir / getModuleFilename("vvmod", static_cast<int>(g_testOptLevel));
    REQUIRE(reader.open(pmod.string()));
    REQUIRE(reader.loadInterface());
    auto ir = reader.loadIR();
    REQUIRE(ir);
    Function* run = findFunctionByName(ir.get(), "vvmod.vv_run");
    REQUIRE(run);
    const Instruction* call = nullptr;
    for (const auto& block : run->blocks)
        for (const auto& instr : block->instructions)
            if (instr.op == OpRegistry::CALL && instr.funcName() == ISYM("vvmod.vv_side@int*"))
                call = &instr;
    REQUIRE(call);
    REQUIRE(call->callReturnType());
    CHECK(call->callReturnType()->name == sym::TYPE_VOID);

    // `f64` must not come back as `double`.
    Function* g = findFunctionByName(ir.get(), "vvmod.vv_g");
    REQUIRE(g);
    const Instruction* fcall = nullptr;
    for (const auto& block : g->blocks)
        for (const auto& instr : block->instructions)
            if (instr.op == OpRegistry::CALL && instr.funcName() == ISYM("vvmod.vv_f@f64"))
                fcall = &instr;
    REQUIRE(fcall);
    REQUIRE(fcall->callReturnType());
    CHECK(fcall->callReturnType()->name == sym::TYPE_F64);
    REQUIRE(!fcall->callArgTypes().empty());
    REQUIRE(fcall->callArgTypes()[0]);
    CHECK(fcall->callArgTypes()[0]->name == sym::TYPE_F64);
    std::filesystem::remove_all(dir);
}

// A lambda type is its own TypeInfo kind; written as a function_ptr in the pmod type table, a
// lambda-typed parameter would come back as `function_ptr(...)` from every module.
TEST_CASE("Modules: a lambda type survives the pmod round trip as a lambda",
          "[modules][serialization][regression]") {
    auto dir = testTempDir() / "phorm_lambda_type_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        // A lambda type comes from deduction: vlmod's own call specializes vl_apply<F> with
        // F = lambda(int)->int, and its pmod carries that specialization.
        std::ofstream m(dir / "vlmod.phorm");
        m << "export #noinline function<F> vl_apply(F f, int x) -> int { return f(x); }\n"
             "export function vl_use(int x) -> int {\n"
             "    return vl_apply(lambda(int v) -> int { return v + 1; }, x);\n"
             "}\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run(Strng("import vlmod;\n"
                                   "function main() -> int { return vl_use(6); }\n"),
                             g_testOptLevel);   // builds vlmod's pmod
        REQUIRE(result.has_value());
        CHECK(*result == 7);
    }
    Runtime rt;
    ModuleReader reader(rt.ctx);
    auto pmod = dir / getModuleFilename("vlmod", static_cast<int>(g_testOptLevel));
    REQUIRE(reader.open(pmod.string()));
    REQUIRE(reader.loadInterface());
    auto ir = reader.loadIR();
    REQUIRE(ir);
    Function* apply = findFunctionByName(ir.get(), "vlmod.vl_apply");
    REQUIRE(apply);
    REQUIRE(apply->params.size() == 2);
    REQUIRE(apply->params[0].second);
    CHECK(apply->params[0].second->kind == TypeInfo::Kind::LAMBDA);
    std::filesystem::remove_all(dir);
}

// A consumer served one function from a fresh-loaded module's IMAGE registers only the types
// that function reaches. Resolving the image's whole table would register every type the module
// mentions: a consumer that never imported `json` gets `umap<string,JsonValue>` and its bucket
// array bare, with no lifecycle, and its own later build of that umap's destructor fails on a
// drop with no destructor to call.
TEST_CASE("Modules: an image decode registers only the served function's types",
          "[modules][serialization][regression]") {
    auto dir = testTempDir() / "phorm_image_types_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "tbmod.phorm");
        m << "export struct TbBig { int a; int b; int c; }\n"
             "export function tb_make() -> TbBig { TbBig t; t.a = 1; return t; }\n"
             "export #noinline function tb_small(int x) -> int { return x + 1; }\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run(Strng("import tbmod;\n"
                                   "function main() -> int { return tb_small(6) + tb_make().a; }\n"),
                             g_testOptLevel);   // builds tbmod's pmod
        REQUIRE(result.has_value());
        CHECK(*result == 8);
    }
    Runtime rt;   // a registry that never imported tbmod
    ModuleReader reader(rt.ctx);
    reader.resolveTypesOnDemand();
    auto pmod = dir / getModuleFilename("tbmod", static_cast<int>(g_testOptLevel));
    REQUIRE(reader.open(pmod.string()));
    REQUIRE(reader.loadIRFunction(ISYM("tbmod.tb_small@int")));
    CHECK(rt.types.get(ISYM("TbBig"), ISYM("tbmod")) == nullptr);
    REQUIRE(reader.loadIRFunction(ISYM("tbmod.tb_make@void")));
    CHECK(rt.types.get(ISYM("TbBig"), ISYM("tbmod")) != nullptr);
    std::filesystem::remove_all(dir);
}

// A module carries the buffer glue its bodies reach and no other member of the buffer's type. The
// array literal's constructor drops the `const string<5>` it takes, so gluemod needs that type's
// destructor alone. Which module builds such glue first depends on the job order, so a copy and
// move built along with it would follow that order from one pmod to another.
TEST_CASE("Module Export - buffer glue is built member by member", "[modules][lifecycle][regression]") {
    const auto dir = testTempDir() / "phorm_buffer_glue_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "gluemod.phorm");
        m << "import array;\n"
             "import string;\n"
             "export function glue_count(string s) -> int { string[] v = [s, s, s, s, s]; return int(len(v)); }\n";
    }
    {
        Runtime rt;
        searchModuleDir(rt, dir);
        auto result = rt.run(Strng("import string;\n"
                                   "import gluemod;\n"
                                   "function main() -> int { return glue_count(\"a\"); }\n"),
                             g_testOptLevel);   // builds gluemod's pmod
        REQUIRE(result.has_value());
        CHECK(*result == 5);
    }
    Runtime rt;
    ModuleReader reader(rt.ctx);
    reader.resolveTypesOnDemand();
    REQUIRE(reader.open((dir / getModuleFilename("gluemod", static_cast<int>(g_testOptLevel))).string()));
    CHECK(reader.loadIRFunction(ISYM("string.__dtor_const string<5>")));
    CHECK_FALSE(reader.loadIRFunction(ISYM("string.__copy_const string<5>")));
    CHECK_FALSE(reader.loadIRFunction(ISYM("string.__move_const string<5>")));
    std::filesystem::remove_all(dir);
}

// A specialization SERVED from the module that published it keeps the facts that module recorded
// -- here `noReturn`, which nothing in the consumer re-derives: it is not type-checked there (the
// checker sets noReturn on a body it checks), and the served copy's facts come only from the
// serve's registration. A serve that registers no flags wipes it. The program must really be
// served the body for the test to discriminate: serve_nr publishes
// `_bounds_fail@const Array<serve_nr.Rec>`; the program asks for the same specialization.
TEST_CASE("Module Import - a served specialization keeps its home's noReturn", "[modules][serve]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    std::string modSource = tempDir + "/serve_nr.phorm";
    std::string modPmod   = tempPmodPath("serve_nr");
    TempFile c1(modSource), c2(modPmod);
    {
        std::ofstream f(modSource);
        f << R"(
import std;
export struct Rec { int a; }
export function first_a(Rec[] rs) -> int { return at(rs, 0).a; }
)";
    }
    Runtime rt;
    rt.addModuleSearchPath(tempDir);
    IR* ir = generateTestIR(rt, R"(
        import std;
        import serve_nr;
        function main() -> int {
            Rec[] rs;
            Rec r;
            r.a = 4;
            push(rs, r);
            return at(rs, 0).a + first_a(rs) - 8;
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);   // the serve links the body in as it pipelines
    const Function* served = nullptr;
    for (const auto& f : ir->functions)
        if (f && f->name == ISYM("array._bounds_fail@const Array<serve_nr.Rec>@size_t@char*"))
            served = f.get();
    REQUIRE(served);
    REQUIRE(served->callable);
    CHECK(served->callable->noReturn);
}

// `program` run twice against the modules in `dir`: cold (compiling them), then from their pmods, each
// run returning `expected`; `afterCold` checks what the cold compile left behind.
static void runColdThenWarm(const std::string& dir, const char* program, int64_t expected,
                            const std::function<void()>& afterCold) {
    for (int round = 0; round < 2; ++round) {
        INFO("round " << round << (round == 0 ? " (cold)" : " (from the pmods)"));
        Runtime rt;
        rt.addModuleSearchPath(dir);
        auto r = rt.run(program, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(*r == expected);
        if (round == 0) afterCold();
    }
}

// An #asm `CALL <function>` in a MODULE, run from an importing program. IRGen resolves the name
// to the callee's dispatch id and the asm element carries it in `imm`. Written raw to the pmod,
// that number is read against the consumer's registry, where it names another function or none;
// and unless the asm reference is a call reference the importer links, a module-internal callee's
// body never arrives ("#asm: CALL target 'seven@void' has no linked body"). The
// program declares functions of its own so its ids differ from the module's.
TEST_CASE("Module Import - an #asm CALL in a module reaches its callee", "[modules][asm]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    std::string modSource = tempDir + "/asm_call_mod.phorm";
    std::string modPmod   = tempPmodPath("asm_call_mod");
    TempFile c1(modSource), c2(modPmod);
    {
        std::ofstream f(modSource);
        f << R"(
function seven() -> int { return 7; }
export function viaasm() -> int {
    int r;
    #asm out(eax, r), clobber(rcx, rdx, r8, r9, r10, r11) {
        CALL seven;
    }
    return r;
}
)";
    }
    const char* program = R"(
        import asm_call_mod;
        function a1() -> int { return 1; }
        function a2() -> int { return 2; }
        function a3() -> int { return 3; }
        function main() -> int { return viaasm() - 7 + a1() + a2() + a3() - 6; }
    )";
    runColdThenWarm(tempDir, program, 0, [] {});
}

// An imported #inline converting constructor reached only by a declaration's implicit conversion
// (`dd e = 0.0;`). The loader registers no stub for it, so its borrow facts come from the checker
// re-checking the transported body, as an explicit call does; the conversion did not, and borrow
// inference refused the program ("no facts for 'dd@double'").
TEST_CASE("Module Import - an implicit conversion through an imported #inline constructor", "[modules][borrow]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    std::string modSource = tempDir + "/conv_inline_mod.phorm";
    std::string modPmod   = tempPmodPath("conv_inline_mod");
    TempFile c1(modSource), c2(modPmod);
    {
        std::ofstream f(modSource);
        f << R"(
export struct Pair {
    double hi;
    double lo;
}
export #inline function Pair(double x) -> Pair {
    Pair r;
    r.hi = x;
    r.lo = 0.0;
    return r;
}
)";
    }
    const char* program = R"(
        import conv_inline_mod;
        function main() -> int {
            Pair e = 2.5;
            return e.hi == 2.5 ? 0 : 1;
        }
    )";
    runColdThenWarm(tempDir, program, 0, [] {});
}

// The comptime sandbox lowers a module's prefix -- a const global's initializer and the functions it
// calls -- when a backtick literal later in the module runs at compile time, BEFORE the module's inline
// census. Those are the module's own functions, whose home is the module's own backend. Published to the
// spec store, the sandbox's copy filled the entry first (with no builder), and the backend consumed it
// over the body it built after the census: mma's env_art shipped cavern_look calling _arch, a helper the
// census had expanded at its one call site and dropped, and every warm load failed "CALL: no callTarget
// for 'env_art._arch@char*@float@float'". Whether that call survives to run depends on the global's shape;
// the store entry's builder is the fact itself.
TEST_CASE("Module Import - the comptime sandbox does not publish its module's own functions",
          "[modules][comptime][spec][regression]") {
    ModuleLoader::clear();
    std::string tempDir = testTempDir().string();
    std::string modSource = tempDir + "/sandbox_home_mod.phorm";
    std::string modPmod   = tempPmodPath("sandbox_home_mod");
    TempFile c1(modSource), c2(modPmod);
    {
        std::ofstream f(modSource);
        f << R"(
import string;
import array;
export struct Piece { string name; bool solid; float cell; float x; float y; float front; float radius; bool over; };
function Piece(char* name, bool solid, float cell, float x, float y, float front, float radius) -> Piece {
    Piece p;
    p.name = name;
    p.solid = solid;
    p.cell = cell;
    p.x = x;
    p.y = y;
    p.front = front;
    p.radius = radius;
    return p;
}
export struct Look { string dir; Piece[] props; };
function _helper(char* name, float y, float front) -> Piece {
    Piece p = Piece(name, false, 640.0, 320.0, y, front, 0.0);
    p.over = true;
    return p;
}
function plain_look() -> Look {
    Look l;
    l.dir = "assets/plain";
    l.props = [Piece("a", true, 80.0, 1.0, 2.0, 3.0, 0.0), Piece("b", true, 80.0, 4.0, 5.0, 6.0, 0.0)];
    return l;
}
function arch_look() -> Look {
    Look l;
    l.dir = "assets/arch";
    Piece arch = _helper("arch", 410.0, 425.0);
    l.props = [Piece("c", true, 80.0, 7.0, 8.0, 9.0, 0.0), arch];
    return l;
}
export const Look[] LOOKS = [plain_look(), arch_look()];
export function describe() -> string { return `{len(LOOKS)} looks`; }
)";
    }
    const char* program = R"(
        import string;
        import array;
        import sandbox_home_mod;
        function main() -> int { return LOOKS[1].props[1].over ? 0 : 1; }
    )";
    // The module's own functions are in the store as the module built them, never as the sandbox did.
    runColdThenWarm(tempDir, program, 0, [] {
        for (const char* name : {"arch_look@void", "plain_look@void"}) {
            INFO(name);
            const SpecEntry* e = ModuleLoader::specGetForWait(ISymbol::intern("sandbox_home_mod"), ISymbol::intern(name));
            if (!e) continue;   // not published at all: nothing for a consumer to take
            CHECK(ISymbol::fromIndex(e->builtBy.load()) == ISymbol::intern("sandbox_home_mod"));
        }
    });
}
