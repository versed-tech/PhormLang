// Inline CALL-SITE CENSUS tests.
//
// `CallableInfo::inlineCallSites` feeds the called-once shrink: a callable with
// one call site loses its out-of-line body when that site expands, so the
// expansion is free whatever its size. The count is taken from source
// resolutions, and an expansion that keeps its own body duplicates every call
// inside it -- the census has to follow, or a callee resolved once but reached
// through N expansions takes the shrink at all N.

#include <transphorm/module_loader.h>
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>
#include <string>

// `module`, whose text is `moduleText`, exports a hot-only `early` (its call to the recursive
// `later` survives, so it expands only at a hot site, and only if its body travels) and `src`
// calls it in a loop: the program returns 50, and in the importer's IR `early`'s call is gone
// while `later`'s stays.
void checkHotOnlyBodyTravels(const char* module, const char* moduleText, const char* src,
                             const char* earlyCall, const char* laterCall) {
    auto dir = testTempDir() / (std::string("phorm_census_") + module);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / (std::string(module) + ".phorm"));
        m << moduleText;
    }
    Runtime rt;
    rt.addModuleSearchPath(dir.string());
    ModuleLoader::clear();
    auto result = rt.run(Strng(src), g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 50);

    // -O0 and the [no-inline] gate config do not auto-inline, so nothing expands there.
    if (testAutoInlines()) {
        Runtime irRt;
        irRt.addModuleSearchPath(dir.string());
        IR* ir = generateTestIR(irRt, src);
        REQUIRE(ir);
        CHECK(countCalls(*ir, ISymbol::intern(earlyCall)) == 0);
        CHECK(countCalls(*ir, ISymbol::intern(laterCall)) >= 1);
    }
    std::filesystem::remove_all(dir);
}

// The VISIBILITY census decides whether a hot-only body may travel to importers: it may not
// if it names a function an importer cannot resolve. Reading "exported" from a set filled as
// the statement pass reaches each `export` would make a body calling an export declared
// LATER read it as private and stay home, and every importer's hot call to it stay a CALL.
TEST_CASE("InlineCensus: a later export is visible to the transport census",
          "[inline][census][modules][regression]") {
    checkHotOnlyBodyTravels("censusord",
                            "export function early(int x) -> int { return later(x) + 1; }\n"
                            "export function later(int x) -> int {\n"
                            "    if (x > 1000000) { return later(x - 1); }\n"
                            "    return x * 3;\n"
                            "}\n",
                            "import censusord;\n"
                            "function main() -> int {\n"
                            "    int s = 0;\n"
                            "    for (int i = 0; i < 100; ++i) { s += early(i); }\n"
                            "    return s - 14900;\n"
                            "}\n",
                            "censusord.early@int", "censusord.later@int");
}

// The fast-path/slow-path pair: an exported hot-only `fast` whose rare arm calls a PRIVATE `slow`.
// The importer can call `slow` only if the module declares it (rustc's reachability rule), and
// without that `fast` stayed home and every importer's site a call -- string's `append` over its
// private `_append_slow`.
TEST_CASE("InlineCensus: a hot-only body calling a private function travels",
          "[inline][census][modules][regression]") {
    checkHotOnlyBodyTravels("censuspriv",
                            "export function fast(int x) -> int {\n"
                            "    if (x < 1000) { return x + 1; }\n"
                            "    return slow(x);\n"
                            "}\n"
                            "function slow(int x) -> int {\n"
                            "    if (x > 1000000) { return slow(x - 1); }\n"
                            "    return x * 3;\n"
                            "}\n",
                            "import censuspriv;\n"
                            "function main() -> int {\n"
                            "    int s = 0;\n"
                            "    for (int i = 0; i < 100; ++i) { s += fast(i); }\n"
                            "    return s - 5000;\n"
                            "}\n",
                            "censuspriv.fast@int", "censuspriv.slow@int");
}

// A pointer type's built-in operators (`*p`, `p +@ n`, `p ==@ q`) are owned by the module of the
// type pointed to, so `*c` for a module's own `Cell*` resolves to an operator of that module. It
// is no function an importer could fail to find -- every registry makes a pointer type's
// operators when the type exists -- but read as one it held back every hot-only body that
// dereferenced its own type: string's push_back and append (`len(*s)`), so each character a
// program appended to a string was a call.
TEST_CASE("InlineCensus: a pointer type's built-in operators are visible to the transport census",
          "[inline][census][modules][regression]") {
    checkHotOnlyBodyTravels("censusderef",
                            "export struct Cell { int n; };\n"
                            "export function later(int x) -> int {\n"
                            "    if (x > 1000000) { return later(x - 1); }\n"
                            "    return x * 3;\n"
                            "}\n"
                            "export function early(Cell* c) -> int { Cell v = *c; return later(v.n) + 1; }\n",
                            "import censusderef;\n"
                            "function main() -> int {\n"
                            "    int s = 0;\n"
                            "    Cell c;\n"
                            "    for (int i = 0; i < 100; ++i) { c.n = i; s += early(&c); }\n"
                            "    return s - 14900;\n"
                            "}\n",
                            "censusderef.early@Cell*", "censusderef.later@int");
}

// A body that travels is checked again in the importer, so the importer must be able to
// resolve everything it calls. A declaration initialized through a CONVERTING constructor
// calls one without naming it, so no walk of the body's calls finds it: when the type is
// private and the constructor's parameter is not, nothing else declared it to importers, and
// every program importing the module failed to compile at `PState st = o;` (bindgen_pp's
// preprocess_file, once a body declaring a constructed local could travel).
TEST_CASE("InlineCensus: a carried body's converting constructor of a private type resolves in the importer",
          "[inline][census][modules][regression]") {
    auto dir = testTempDir() / "phorm_census_privctor_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "privctor.phorm");
        m << "import array;\n"
             "export struct POpts { int base; }\n"
             "struct PState { int total; int[] seen; }\n"
             "function PState(POpts* o) -> PState { PState s; s.total = o.base; return s; }\n"
             "function bump(PState* s, int v) -> void {\n"
             "    if (v > 1000000) { bump(s, v - 1); }\n"
             "    s.total += v;\n"
             "    push(s.seen, v);\n"
             "}\n"
             "export function run_state(POpts* o, int v) -> int {\n"
             "    PState st = o;\n"
             "    bump(&st, v);\n"
             "    return st.total + int(len(st.seen));\n"
             "}\n";
    }
    Runtime rt;
    rt.addModuleSearchPath(dir.string());
    ModuleLoader::clear();
    const char* src =
        "import privctor;\n"
        "function main() -> int {\n"
        "    POpts o;\n"
        "    o.base = 5;\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < 10; ++i) { s += run_state(&o, i); }\n"
        "    return s;\n"
        "}\n";
    auto result = rt.run(Strng(src), g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 105);
    std::filesystem::remove_all(dir);
}

// A specialization another module BUILT can be in this compile's registry, linked, before this
// compile specializes the template itself: here a graft generator from a module runs `vuser`'s
// code at compile time, which links its specializations of `stable_array`. Resolution then binds
// `main`'s hot `at` to that body; were it to carry no inline decision, the call would stay a
// CALL cold and warm. The builder's verdict travels with the body (Function::inlineVerdict) and resolution
// reaches such a body through its template, so it expands.
TEST_CASE("InlineCensus: a specialization built elsewhere keeps its builder's inline verdict",
          "[inline][census][modules][regression]") {
    auto dir = testTempDir() / "phorm_served_verdict_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "vuser.phorm");
        m << "import stable_array;\n"
             "export struct VBox { int a; int b; }\n"
             "export function vuser_add(stable_array<VBox, 4>* s, int v) -> void {\n"
             "    VBox* b = push_empty(s);\n"
             "    b.a = v;\n"
             "}\n"
             "export function vuser_first(stable_array<VBox, 4>* s) -> int { return at(s, 0).a; }\n";
    }
    {
        std::ofstream m(dir / "vgen.phorm");
        m << "import macro;\n"
             "import string;\n"
             "import stable_array;\n"
             "import vuser;\n"
             "export function vgen() -> Syntax {\n"
             "    stable_array<VBox, 4> t;\n"
             "    vuser_add(&t, 5);\n"
             "    int k = vuser_first(&t);\n"
             "    string out = `function kval() -> int {{ return {k}; }}`;\n"
             "    return parse_stmt(data(&out));\n"
             "}\n";
    }
    const char* src =
        "import stable_array;\n"
        "import vuser;\n"
        "import vgen;\n"
        "#graft vgen();\n"
        "function main() -> int {\n"
        "    stable_array<VBox, 4> s;\n"
        "    vuser_add(&s, 3);\n"
        "    int r = vuser_first(&s) + kval();\n"
        "    for (int i = 0; i < 10; ++i) { r += at(&s, 0).a; }\n"
        "    return r;\n"
        "}\n";
    {
        Runtime rt;
        rt.addModuleSearchPath(dir.string());
        ModuleLoader::clear();
        auto result = rt.run(Strng(src), g_testOptLevel);
        REQUIRE(result.has_value());
        CHECK(*result == 38);
    }
    if (testAutoInlines()) {
        Runtime irRt;
        irRt.addModuleSearchPath(dir.string());
        IR* ir = generateTestIR(irRt, src);
        REQUIRE(ir);
        CHECK_FALSE(mainHasCall(*ir, ISYM("stable_array.at@stable_array<VBox,4>*@size_t")));
    }
    std::filesystem::remove_all(dir);
}

// The inline decision the compile of `src` reaches for the specialization `name` of a template in
// `vtmpl`, in `dir`.
static Function::InlineVerdict verdictIn(const std::filesystem::path& dir, const char* src, ISymbol name) {
    Runtime rt;
    searchModuleDir(rt, dir);
    REQUIRE(generateTestIR(rt, src));
    const CallableInfo* ci = rt.callables.get(name, ISYM("vtmpl"));
    REQUIRE(ci);
    return ci->isInline ? Function::InlineVerdict::Inline
         : ci->inlineHotOnly ? Function::InlineVerdict::HotOnly
                             : Function::InlineVerdict::None;
}

// Whichever module builds a specialization first publishes it, verdict included, for all of them:
// the verdict may depend on nothing but the function, or a pmod follows the job order.
TEST_CASE("InlineCensus: a specialization's verdict does not depend on how the module reached it",
          "[inline][census][modules][regression]") {
    const auto dir = testTempDir() / "phorm_spec_verdict_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        std::ofstream m(dir / "vtmpl.phorm");
        m << "export struct<T> GBox { T* ptr; size_t n; }\n"
             "export function<T> GBox(T* p, size_t n) -> GBox<T> {\n"
             "    GBox<T> b; b.ptr =@ p; b.n = n; return b;\n"
             "}\n"
             "export function<T> weigh(T v) -> int {\n"
             "    #if (T == int)\n"
             "        return v;\n"
             "    #else\n"
             "        int t = 0;\n"
             "        for (int i = 0; i < 9; ++i) { t += i; if (t > 7) { t -= 3; } t = t ^ i; t += 2; t -= i; }\n"
             "        for (int i = 0; i < 9; ++i) { t += i; if (t > 5) { t -= 2; } t = t ^ i; t += 7; t -= i; }\n"
             "        return t;\n"
             "    #endif\n"
             "}\n";
    }
    SECTION("a constructor called, and one its type brings in") {
        const ISymbol ctor = ISYM("GBox@double*@size_t");
        const auto called = verdictIn(dir,
            "import vtmpl;\n"
            "function main() -> int { double d = 1.0; auto b = GBox(&d, 2); return int(b.n); }\n", ctor);
        const auto named = verdictIn(dir,
            "import vtmpl;\n"
            "function main() -> int { double d = 1.0; GBox<double> b; b.ptr =@ &d; b.n = 2; return int(b.n); }\n",
            ctor);
        CHECK(called == named);
        if (testAutoInlines()) CHECK(named == Function::InlineVerdict::Inline);
    }
    SECTION("alone, and after a smaller specialization of its template") {
        const ISymbol large = ISYM("weigh@double");
        const auto alone = verdictIn(dir, "import vtmpl;\nfunction main() -> int { return weigh(2.0); }\n", large);
        const auto after = verdictIn(dir, "import vtmpl;\nfunction main() -> int { return weigh(1) + weigh(2.0); }\n",
                                     large);
        CHECK(alone == after);
        CHECK(after != Function::InlineVerdict::Inline);
    }
    std::filesystem::remove_all(dir);
}

// A template's body is checked where it is instantiated, but as itself: `#return` belongs to an
// `#inline` body, and instantiating this one from inside such a body does not make it one.
TEST_CASE("InlineCensus: #return in a template that is not #inline is refused from an #inline caller",
          "[inline][census][regression]") {
    Runtime rt;
    CHECK(generateTestIR(rt, R"(
        function<T> leaves(T v) -> int { #return 1; }
        #inline function outer(int x) -> int { return leaves(x); }
        function main() -> int { return outer(3); }
    )") == nullptr);
    CHECK(rt.diag.hasError("'#return' can only be used inside #inline function bodies"));
}

// A recursive function: a body calling it keeps a surviving call, so that body is hot-only rather
// than always-inline. The called-once tests below build on it.
static const std::string kRecursiveSink = R"(
        function sink(int n) -> int {
            if (n <= 0) { return 0; }
            return sink(n - 1) + 1;
        }
)";

TEST_CASE("InlineCensus: an expansion that keeps its body duplicates the calls inside it",
          "[inline][census][regression]") {
    // `cold` is resolved ONCE in source, inside `check`, and `check` is expanded
    // at four sites (#inline, so the expansions do not depend on the price). A
    // census leaving `cold` at one site would let all four copies of `check`
    // splice `cold` in as a "shrink", no call to it surviving. Each copy is a
    // real call edge, as it is in gcc's and LLVM's inliners, so `cold` is priced
    // as an ordinary site and, costing more than nothing outside a loop, stays a
    // call. `sink` is recursive so `cold` keeps a surviving call and
    // is hot-only rather than always-inline; `argc` keeps the `i > 100` branch
    // from folding away.
    Strng source = Strng((kRecursiveSink + R"(
        function cold(int i) -> int {
            int a = i * 3;
            a += sink(i);
            a += i - 7;
            a += i * i;
            a += 11;
            a += i + 5;
            a += i * 13;
            return a;
        }
        #inline function check(int i) -> int {
            if (i > 100) { return cold(i); }
            return i;
        }
        function main(int argc, char** argv) -> int {
            int s = check(argc);
            s += check(argc + 1);
            s += check(argc + 2);
            s += check(argc + 3);
            return s - 4 * argc;
        }
    )").c_str());

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 6);

    Runtime rt;
    IR* ir = generateTestIR(rt, source.c_str());
    REQUIRE(ir);
    CHECK(countCalls(*ir, ISYM("cold@int")) >= 1);
}

// The called-once shrink is priced on the out-of-line body going away once its one call site
// expands, so that body must be removed: otherwise every such body is compiled twice, expanded
// and again as its own backend job (regex._find_all absorbs seven strategies that way). `helper` is
// hot-only (its call to the recursive `sink` survives), private, and called once, at depth 0,
// where only the shrink admits it. `kept` is called once too, but its address is also taken,
// so its body must stay for the pointer call.
TEST_CASE("InlineCensus: a called-once body is gone once its one call site expands",
          "[inline][census][regression]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    Strng source = Strng((kRecursiveSink + R"(
        function helper(int x) -> int {
            int a = x * 3 + sink(x);
            a += x * x - 7;
            a += x * 13 + 5;
            return a;
        }
        function kept(int x) -> int {
            int a = x * 5 + sink(x);
            a += x * x - 9;
            return a;
        }
        function apply(function_ptr(int) -> int fp, int v) -> int { return fp(v); }
        function main() -> int {
            int s = helper(1);
            s += kept(2);
            s += apply(kept, 3);
            return s - 41;
        }
    )").c_str());

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);   // helper(1) 16, kept(2) 7, kept(3) 18

    Runtime rt;
    IR* ir = generateTestIR(rt, source.c_str());
    REQUIRE(ir);
    Function* mainFn = findFunctionByName(ir, "main");
    REQUIRE(mainFn);
    CHECK_FALSE(functionHasCall(mainFn, "helper@int"));
    CHECK(findFunctionByName(ir, "helper") == nullptr);
    CHECK(findFunctionByName(ir, "kept") != nullptr);
}

// The shrink is a shrink only where the callee's body then goes away. `fast` is a fast path whose
// rare arm calls `slow` (so `fast` is hot-only: it expands in `main`'s loop and keeps its own body
// for the straight-line call). `slow` is called once, from `fast`, and private -- but `fast`'s body
// names it again wherever `fast` expands, so `slow` stays, and expanding it into `fast` would only
// grow the fast path (string's `append` took its `_append_slow` back this way: five callee-saved
// pushes on every append). `fast` must keep calling `slow`.
TEST_CASE("InlineCensus: no called-once shrink into a body that expands elsewhere",
          "[inline][census][regression]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    Strng source = Strng((kRecursiveSink + R"(
        function slow(int x) -> int {
            int b = x * 5 + sink(x);
            b += x * x - 11;
            b ^= x << 3;
            b += (b >> 2) * 9;
            b -= x * 21 + (b & 255);
            return b + x * 17;
        }
        function fast(int x) -> int {
            if (x < 100) { return x + 1; }
            return slow(x);
        }
        function main() -> int {
            int s = 0;
            for 0..10 : i { s += fast(int(i) + 1); }   // a loop site: fast expands
            s += fast(201);                             // a straight-line one: fast keeps its body
            return s - 135709;
        }
    )").c_str());

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);   // fast(1..10) 65, fast(201) = slow(201) 135644

    Runtime rt;
    IR* ir = generateTestIR(rt, source.c_str());
    REQUIRE(ir);
    Function* fastFn = findFunctionByName(ir, "fast");
    REQUIRE(fastFn);
    CHECK(functionHasCall(fastFn, "slow@int"));
    CHECK(findFunctionByName(ir, "slow") != nullptr);
}

// gcc's caller_growth_limits: once a function is LARGE (inline-large-function-insns), hot-only
// expansions may grow it to at most (1 + inline-large-function-growth%) of the biggest body
// involved; past that the call stays a CALL. `early` is hot-only (its call to the recursive
// `later` survives), so it expands only inside a loop, and its arithmetic makes each expansion
// cost more than the call it replaces. `small` calls it twice and is nowhere near large: both
// sites expand. `big` calls it 600 times in one loop body: its own size passes the threshold,
// and the expansions would more than double it, so some stay calls.
TEST_CASE("InlineGrowth: a large function stops expanding hot-only calls past its growth limit",
          "[inline][growth]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    std::string src =
        "function later(int x) -> int {\n"
        "    if (x > 1000000) { return later(x - 1); }\n"
        "    return x * 3;\n"
        "}\n"
        "function early(int x) -> int {\n"
        "    int a = x * 7 + 3;\n"
        "    int b = a ^ (x << 2);\n"
        "    int c = (a + b) * (a - b) + 11;\n"
        "    int d = c ^ (a >> 1);\n"
        "    int e = (d + a) * (c - b) ^ (d >> 3);\n"
        "    int f = (e ^ c) * 13 + (b >> 2);\n"
        "    int g = (f + d) * (e - a) ^ (f >> 5);\n"
        "    int h = (g ^ e) * 17 + (c >> 1);\n"
        "    int j = (h + f) * (g - d) ^ (h >> 2);\n"
        "    int k = (j ^ g) * 19 + (e >> 3);\n"
        "    return later(d) + a + b + c + e + f + g + h + j + k;\n"
        "}\n"
        "function small(int n) -> int {\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; ++i) { s += early(i); s += early(i + 1); }\n"
        "    return s;\n"
        "}\n"
        "function big(int n) -> int {\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n";
    for (int k = 0; k < 600; ++k) src += "        s += early(i + " + std::to_string(k) + ");\n";
    src +=
        "    }\n"
        "    return s;\n"
        "}\n"
        "function main() -> int { return small(3) + big(1) - small(3) - big(1); }\n";
    Runtime rt;
    IR* ir = generateTestIR(rt, src.c_str());
    REQUIRE(ir);
    Function* smallFn = findFunctionByName(ir, "small");
    Function* bigFn = findFunctionByName(ir, "big");
    REQUIRE((smallFn && bigFn));
    CHECK_FALSE(functionHasCall(smallFn, "early@int"));
    CHECK(functionHasCall(bigFn, "early@int"));
}

// The limit is spent in source order. `many` has spent it on straight-line expansions before its
// loop, which calls leaves (`hot`: arithmetic only, and `wrap`, whose one call is to `hot`) and a
// body that keeps a call (`far`). The call to a leaf is what can keep the loop scalar, so it
// still expands (inline-growth-loop-leaf); the other does not.
TEST_CASE("InlineGrowth: a leaf in a loop expands past the limit, a body with calls does not",
          "[inline][growth]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    std::string src =
        "function later(int x) -> int {\n"
        "    if (x > 1000000) { return later(x - 1); }\n"
        "    return x * 3;\n"
        "}\n"
        "function hot(int x) -> int {\n"
        "    int a = x * 7 + 3;\n"
        "    int b = a ^ (x << 2);\n"
        "    int c = (a + b) * (a - b) + 11;\n"
        "    int d = c ^ (a >> 1);\n"
        "    int e = (d + a) * (c - b) ^ (d >> 3);\n"
        "    int f = (e ^ c) * 13 + (b >> 2);\n"
        "    int g = (f + d) * (e - a) ^ (f >> 5);\n"
        "    return a + b + c + d + e + f + g;\n"
        "}\n"
        "function wrap(int x) -> int {\n"
        "    int a = x * 11 + 5;\n"
        "    int b = a ^ (x << 1);\n"
        "    return hot(b) + a * b;\n"
        "}\n"
        "function far(int x) -> int {\n"
        "    int a = x * 5 + 1;\n"
        "    int b = a ^ (x << 3);\n"
        "    return later(b) + a * b;\n"
        "}\n"
        "function mix(int x, int y) -> int { return ((x * 3 + y) ^ (x >> 2)) * 5 + (y ^ 9) - (x & 7); }\n"
        "function many(int n) -> int {\n"
        "    int s = n;\n";
    for (int k = 0; k < 500; ++k) src += "    s = mix(s, " + std::to_string(k) + ");\n";
    src +=
        "    for (int i = 0; i < n; ++i) { s += hot(i) + wrap(i); s ^= far(i); }\n"
        "    return s;\n"
        "}\n"
        "function main() -> int { return many(3) - many(3); }\n";
    Runtime rt;
    IR* ir = generateTestIR(rt, src.c_str());
    REQUIRE(ir);
    Function* fn = findFunctionByName(ir, "many");
    REQUIRE(fn);
    CHECK(functionHasCall(fn, "far@int"));
    CHECK_FALSE(functionHasCall(fn, "hot@int"));
    CHECK_FALSE(functionHasCall(fn, "wrap@int"));
}

// A statement that always leaves its loop runs once per entry of the loop, so a call in it is
// no per-iteration call. `early` is worth expanding at a hot site only, so whether its call is
// still there says how the site was priced: kept outside every loop (`once`) and where the
// statement leaves the last loop around it; expanded where control comes back, by a `continue`,
// a further trip of an outer loop, or a `return` that lands in the caller's loop.
TEST_CASE("InlineCensus: a call in a statement that leaves its loop is not a per-iteration call",
          "[inline][loops]") {
    const char* src = R"(
        #noinline function later(int x) -> int { return x * 3; }
        function early(int x) -> int {
            int y = x * 5 + 3;
            if (y > 40) { y -= x; }
            if (y % 7 == 3) { y += 11; }
            return later(y) + x;
        }
        #noinline function once(int n) -> int { return early(n); }
        #noinline function at_return(int n) -> int {
            for 0..n : i { if (i == 7) { return early(i); } }
            return 0;
        }
        #noinline function at_break(int n) -> int {
            int r = 0;
            for 0..n : i { if (i == 7) { r = early(i); break; } }
            return r;
        }
        #noinline function outer_break(int n) -> int {
            int r = 0;
            outer: for 0..n : i {
                for 0..n : j { if (i * j == 6) { r = early(j); break outer; } }
            }
            return r;
        }
        #noinline function each_time(int n) -> int {
            int r = 0;
            for 0..n : i { r += early(i); }
            return r;
        }
        #noinline function at_continue(int n) -> int {
            int r = 0;
            for 0..n : i { if (i < 3) { r += early(i); continue; } ++r; }
            return r;
        }
        #noinline function inner_break(int n) -> int {
            int r = 0;
            for 0..n : i {
                for 0..n : j { if (j == i) { r += early(j); break; } }
            }
            return r;
        }
        #inline function search(int n) -> int {
            for 0..n : i { if (i == 2) { return early(i); } }
            return 0;
        }
        #noinline function inlined_return(int n) -> int {
            int r = 0;
            for 0..n : i { r += search(i); }
            return r;
        }
        function main() -> int {
            const int first3 = early(0) + early(1) + early(2);
            int bad = 0;
            if (once(5) != early(5)) { bad |= 1; }
            if (at_return(9) != early(7) || at_return(7) != 0) { bad |= 2; }
            if (at_break(9) != early(7) || at_break(7) != 0) { bad |= 4; }
            if (outer_break(9) != early(6)) { bad |= 8; }
            if (each_time(3) != first3) { bad |= 16; }
            if (at_continue(5) != first3 + 2) { bad |= 32; }
            if (inner_break(3) != first3) { bad |= 64; }
            if (inlined_return(5) != early(2) * 2) { bad |= 128; }
            return bad;
        }
    )";
    Runtime rt;
    IR* ir = runZeroThenIR(rt, src);
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    for (const char* name : {"once", "at_return", "at_break", "outer_break"}) {
        INFO(name);
        Function* fn = findFunctionByName(ir, name);
        REQUIRE(fn);
        CHECK(functionHasCall(fn, "early@int"));
    }
    for (const char* name : {"each_time", "at_continue", "inner_break", "inlined_return"}) {
        INFO(name);
        Function* fn = findFunctionByName(ir, name);
        REQUIRE(fn);
        CHECK_FALSE(functionHasCall(fn, "early@int"));
    }
}
