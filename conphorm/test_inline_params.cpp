// Inline PARAMETER BINDING tests.
//
// When the auto-inliner splices a body in, each parameter has to be bound to
// something in the caller, and the shape of that binding depends on how the
// caller happens to hold the argument (register, frame slot, address-in-
// register for a large value, tag-in-register for an enum). That is exactly
// where the bugs are: `PHORM_INLINE_DEBUG=1` prints one line per binding for
// this reason, and each case below is a representation the binding can guess
// wrong.
//
// These are EXEC tests rather than IR-shape tests because the failures are
// silent wrong values, not missing instructions.

#include <transphorm/callable_registry.h>
#include <transphorm/ir_core.h>
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("InlineParams: an isolated POINTER parameter still holds a pointer",
          "[inline][params][exec][regression]") {
    // A parameter is "isolated" (given private storage) when the inlined body
    // writes it -- and address-of counts as a write, deliberately, since the
    // callee could store through the pointer. `data(string* s)` in the string
    // module trips that on `&s.data`.
    //
    // The isolation copies the pointer's 8 bytes into a private slot; binding
    // the parameter to that SLOT'S ADDRESS, as the aggregate path does, is
    // wrong by one level for a pointer: every later `s.field` would compute
    // slot + offset instead of load(slot) + offset, reading the storage that
    // HOLDS the pointer as though it were the pointee. So is_sso() would read
    // an uninitialised byte, take the SSO branch for a heap string, and data()
    // return a pointer into the copy. Anything sliced through it is silent
    // garbage -- correct length, wrong bytes.
    //
    // THE SHAPE IS LOAD-BEARING, and it is why this is an exec test with its
    // own `main` rather than a check inside the inline selftest:
    //   - the string must exceed SSO (26 chars), so data() takes the heap path;
    //   - the element must be reached through a `string[]` loop variable;
    //   - a SECOND loop must use the element BY VALUE. That is what makes the
    //     caller's loop variable slot-resident rather than register-resident,
    //     and only the slot-resident case selects the branch under test.
    //     Without it the reads are correct and the test passes against a
    //     compiler that has the bug (PHORM_INLINE_DEBUG shows it: the
    //     register-resident shape reports `reg=43`, this one `reg=-1 slot=-32`).
    Strng source = R"(
        import std;

        function takesByValue(string s) -> bool { return len(s) > 0; }

        function main() -> int {
            string[] xs;
            push(xs, string("ABCDEFGHIJKLMNOPQRSTUVWXYZ"));
            int got = 0;
            for xs : x { got = int(data(x)[0]); }
            for xs : x { bool b = takesByValue(x); }
            return got;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    // 'A'. The bug yields whatever byte the pointer's own storage holds there,
    // never 65.
    CHECK(result.value() == 65);
}

TEST_CASE("InlineParams: a caller name equal to a callee parameter is not captured",
          "[inline][params][exec][regression]") {
    // `operator + (string a, string b)` inlined into a function whose OWN parameter is
    // named `a`. Binding the callee's `a` first, then resolving the argument `a` (for
    // `b`) inside the callee's scope, would find the callee's `a` -- the left operand --
    // so `string("a [") + a` concatenates the temporary with itself and prints "a [a [".
    // A caller parameter named `q` or `b` cannot show it.
    Strng source = R"(
        import std;

        function via_a(string a) -> int {
            string r = string("a [") + a + "]";
            return int(len(r)) * 1000 + int(data(r)[3]);
        }

        function main() -> int {
            string d = string("summary line");
            return via_a(d);
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    // "a [summary line]": 16 bytes, and 's' (115) right after the bracket.
    CHECK(result.value() == 16115);
}

TEST_CASE("InlineParams: a numeric argument is converted, not aliased, into its parameter",
          "[inline][params][exec][regression]") {
    // A caller VARIABLE passed to an inlined function is aliased -- the parameter takes the
    // variable's own register -- unless the argument needs converting. Were only a converting
    // CONSTRUCTOR to count as one, an i64 variable would bind a double parameter as the
    // integer's register: `x * 0.5` stops the compile ("ensureInXmm: a GPR value of type
    // 'double'"), and through math's #inline sqrt the intrinsic reads the integer's bits as a
    // double, so sqrt(64) is 0. Silently: it makes every initial weight of a network NaN.
    Strng source = R"(
        import std;

        function half(double x) -> double { return x * 0.5; }
        function wide(i64 x) -> i64 { return x + 1; }

        function main() -> int {
            i64 n = 64;
            i32 m = -5;
            float f = 1.5f;
            const double a = half(n);
            const double s = sqrt(n);
            const i64 w = wide(m);
            const double g = half(f);
            return int(a) * 1000 + int(s) * 100 + int(w + 10) * 10 + int(g * 4.0);
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    // half(64) 32, sqrt(64) 8, wide(-5) -4 (sign-extended), half(1.5f) 0.75.
    CHECK(result.value() == 32863);
}

TEST_CASE("InlineParams: a captured pointer passed to a borrowed parameter is read, not aliased",
          "[inline][params][closure][exec][regression]") {
    // Shared state reached through a captured pointer (reference ch06): the closure's `op`
    // lives in its environment, so its home holds the ADDRESS of the pointer, not the
    // pointer. Inlining push(op, r) bound push's borrowed `arr` to that home as if it held
    // the pointer, so push grew the environment as an array and freed a pointer it never
    // allocated (-O1 and -O2, where push is auto-inlined).
    Strng source = R"(
        import array;
        struct Rd { i64 dst; i64 edge; i64 x; }
        #noinline function each(i64 n, closure(const Rd) -> void visit) -> void {
            for 0..n : k { Rd r; r.dst = k; r.edge = k * 2; r.x = k * 3; visit(r); }
        }
        #noinline function reads_of(i64 n) -> Rd[] {
            Rd[] out;
            Rd[]* op = &out;
            each(n, closure(const Rd r) -> void { push(op, r); });
            return out;
        }
        function main() -> int {
            const Rd[] v = reads_of(3);
            return len(v) == 3 ? 0 : 1;
        }
    )";

    auto result = Runtime().run(source, g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(result.value() == 0);
}

TEST_CASE("InlineParams: a field address of a by-address parameter keeps its SROA credit",
          "[inline][params][sroa]") {
    // `&t.a` is a constant offset into the parameter (LLVM's SROAArgValues): the loads of
    // t's fields stay refundable until that address ESCAPES. Casting it and comparing it to
    // null are not escapes; storing it in a global is. The estimator must not disable
    // the credit at the `&` itself, nor miss the global store. (`pick` compares the cast
    // address rather than RETURNING it, string's `data` shape, which the borrow check
    // refuses for a by-value parameter.)
    // The facts are stamped on a function marked inline, and -O0 and the [no-inline] gate
    // config do not auto-inline.
    if (!testAutoInlines()) return;
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct Trio { i64 a; i64 b; i64 c; }
        i64* g_keep = null;
        function pick(const Trio t) -> i64 {
            if (i64*(&t.a) ==@ null) { return 0; }
            return t.b + t.c;
        }
        function keep(Trio t) -> i64 {
            g_keep =@ &t.a;
            return t.b + t.c;
        }
        function main() -> int {
            Trio t;
            t.a = 1; t.b = 3; t.c = 2;
            return int(pick(t) - 5) + int(keep(t) - 5);
        }
    )");
    REQUIRE(ir);
    Function* pick = findFunctionByName(ir, "pick");
    Function* keep = findFunctionByName(ir, "keep");
    REQUIRE(pick);
    REQUIRE(keep);
    REQUIRE(pick->callable);
    REQUIRE(keep->callable);
    const CallableInfo& p = *pick->callable;
    const CallableInfo& k = *keep->callable;
    REQUIRE(p.inlineAtLoop.sroaOff.size() == 1);
    REQUIRE(k.inlineAtLoop.sroaOff.size() == 1);
    CHECK_FALSE(p.inlineAtLoop.sroaOff[0]);
    CHECK(p.inlineAtLoop.sroaCost[0] > 0);
    CHECK(k.inlineAtLoop.sroaOff[0]);
}

TEST_CASE("InlinePrice: a widening costs the same written or implicit",
          "[inline][price]") {
    // `i64 y = i64(x)` and `i64 y = x` compile to the same widening (applyAutoDeref and the
    // explicit cast share widenFromSource), so the inline estimate prices them alike: in a
    // declaration, return, argument, assignment, operand, comparison, index, conditional arm
    // and int-to-double operand. Pricing only the written one put regex_native's
    // _simd_memmem_sse on the threshold's edge, and removing a no-op conversion there decided
    // whether its dispatcher was inlined into a dozen callers.
    if (!testAutoInlines()) return;
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function wide(i64 v) -> i64 { return v + 1; }
        function decl_e(int x) -> i64 { i64 y = i64(x); return y + 1; }
        function decl_i(int x) -> i64 { i64 y = x; return y + 1; }
        function ret_e(int x) -> i64 { return i64(x); }
        function ret_i(int x) -> i64 { return x; }
        function arg_e(int x) -> i64 { return wide(i64(x)); }
        function arg_i(int x) -> i64 { return wide(x); }
        function op_e(int x, i64 y) -> i64 { return i64(x) * y; }
        function op_i(int x, i64 y) -> i64 { return x * y; }
        function cmp_e(int x, i64 y) -> bool { return i64(x) < y; }
        function cmp_i(int x, i64 y) -> bool { return x < y; }
        function asg_e(int x) -> i64 { i64 y = 0; y = i64(x); return y; }
        function asg_i(int x) -> i64 { i64 y = 0; y = x; return y; }
        function idx_e(const int* p, int i) -> int { return p[size_t(i)]; }
        function idx_i(const int* p, int i) -> int { return p[i]; }
        function sel_e(bool c, int x, i64 y) -> i64 { return c ? i64(x) : y; }
        function sel_i(bool c, int x, i64 y) -> i64 { return c ? x : y; }
        function fp_e(int x, double d) -> double { return double(x) * d; }
        function fp_i(int x, double d) -> double { return x * d; }
        function main() -> int {
            int<4> a;
            a[2] = 7;
            i64 s = decl_e(1) + decl_i(1) + ret_e(2) + ret_i(2) + arg_e(3) + arg_i(3) + op_e(2, 3) +
                    op_i(2, 3) + asg_e(4) + asg_i(4) + sel_e(true, 5, 6) + sel_i(true, 5, 6);
            int t = idx_e(&a[0], 2) + idx_i(&a[0], 2);
            bool b = cmp_e(1, 2) && cmp_i(1, 2);
            double f = fp_e(2, 1.5) + fp_i(2, 1.5);
            return s == 46 && t == 14 && b && f == 6.0 ? 0 : 1;
        }
    )");
    REQUIRE(ir);
    for (const char* slot : {"decl", "ret", "arg", "op", "cmp", "asg", "idx", "sel", "fp"}) {
        const std::string written = std::string(slot) + "_e";
        const std::string implicit = std::string(slot) + "_i";
        Function* e = findFunctionByName(ir, written.c_str());
        Function* i = findFunctionByName(ir, implicit.c_str());
        REQUIRE(e);
        REQUIRE(i);
        REQUIRE(e->callable);
        REQUIRE(i->callable);
        INFO(slot << ": written " << e->callable->inlineAtLoop.cost << ", implicit " << i->callable->inlineAtLoop.cost);
        CHECK(e->callable->inlineAtLoop.cost >= 0);
        CHECK(e->callable->inlineAtLoop.cost == i->callable->inlineAtLoop.cost);
    }
}

TEST_CASE("InlinePrice: a function's price does not depend on where its callees are defined",
          "[inline][price]") {
    // The unit's functions are measured callees first (measureInlineFactsBottomUp). Measured in
    // file order, a callee defined after its caller had no estimate yet and was priced as a
    // call: `find2` cost 55 with `scan` below it and 40 with `scan` above (regex_native's
    // `_simd_memmem` over `_simd_memmem_avx`). Two functions calling each other are recursion
    // to each other, whichever comes first.
    if (!testAutoInlines()) return;
    const std::string scan =
        "function scan(const u8* p, size_t n, u8 c) -> size_t {\n"
        "    size_t i = 0;\n"
        "    while (i < n) { if (p[i] == c) { return i; } ++i; }\n"
        "    return n;\n"
        "}\n";
    const std::string find2 =
        "function find2(const u8* p, size_t n) -> size_t { if (n < 4) { return n; } return scan(p, n, 32); }\n";
    const std::string even =
        "function even(u32 n) -> bool { if (n == 0) { return true; } return odd(n - 1); }\n";
    const std::string odd =
        "function odd(u32 n) -> bool { if (n == 0) { return false; } return even(n - 1); }\n";
    const std::string main =
        "function main() -> int {\n"
        "    u8<8> b;\n"
        "    b[3] = 32;\n"
        "    size_t s = 0;\n"
        "    for 0..3 : k { s += find2(&b[0], 8); }\n"
        "    return s == 9 && even(10) && odd(7) ? 0 : 1;\n"
        "}\n";
    auto costs = [&](const std::string& source) {
        Runtime rt;
        IR* ir = generateTestIR(rt, source.c_str());
        REQUIRE(ir);
        // From the registry: a function expanded at every site has no out-of-line body.
        std::vector<int> out;
        for (const char* name : {"scan", "find2", "even", "odd"}) {
            const auto& overloads = rt.callables.getOverloads(ISymbol::intern(name));
            REQUIRE(overloads.size() == 1);
            out.push_back(overloads[0]->inlineAtLoop.cost);
        }
        return out;
    };
    const std::vector<int> first = costs(scan + find2 + even + odd + main);
    const std::vector<int> after = costs(find2 + scan + odd + even + main);
    INFO("callees first: scan " << first[0] << " find2 " << first[1] << " even " << first[2] << " odd " << first[3]);
    INFO("callees after: scan " << after[0] << " find2 " << after[1] << " even " << after[2] << " odd " << after[3]);
    CHECK(first[1] >= 0);
    CHECK(first == after);
}

TEST_CASE("InlinePrice: a keyword #inline constructor is measured",
          "[inline][price]") {
    // A constructor is never auto-inlined, so its measurement returned before it began; but one
    // declared `#inline` (math's `dd`) expands wherever it is called, and a caller's price walks
    // it in place. Unmeasured, it read there as a plain call.
    if (!testAutoInlines()) return;
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct P { double a; double b; }
        #inline function P(double a) -> P { P r; r.a = a; r.b = 0.0; return r; }
        function mk(double x) -> double { return P(x).a; }
        function main() -> int { double m = mk(2.0); return m == 2.0 ? 0 : 1; }
    )");
    REQUIRE(ir);
    const CallableInfo* ctor = nullptr;
    for (CallableInfo* ci : rt.callables.getOverloads(ISymbol::intern("P")))
        if (ci->signature.size() == 2) ctor = ci;
    REQUIRE(ctor);
    const auto& mk = rt.callables.getOverloads(ISymbol::intern("mk"));
    REQUIRE(mk.size() == 1);
    INFO("P " << ctor->inlineAtLoop.cost << ", mk " << mk[0]->inlineAtLoop.cost);
    CHECK(ctor->inlineAtLoop.cost >= 0);
    REQUIRE(mk[0]->inlineAtLoop.cost >= 0);
    CHECK(mk[0]->inlineAtLoop.cost < InlineCostUnits::callsiteCost(1));
}

TEST_CASE("InlinePrice: the site credit charges the call protocol the ABI emits",
          "[inline][price]") {
    // A 24-byte struct goes in memory on SysV, copied a word at a time by the caller (LLVM's
    // byval), and comes back through a hidden pointer and a copy out. The credit for removing
    // such a call counts those copies; a call passing scalars gets one instruction an argument.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        struct V3 { double x; double y; double z; }
        function scale(V3 a, double s) -> V3 { return V3{a.x * s, a.y * s, a.z * s}; }
        function add2(double a, double b) -> double { return a + b; }
        function main() -> int { V3 v = scale(V3{1.0, 2.0, 3.0}, add2(1.0, 1.0)); return v.z == 6.0 ? 0 : 1; }
    )");
    REQUIRE(ir);
    const auto& scale = rt.callables.getOverloads(ISymbol::intern("scale"));
    const auto& add2 = rt.callables.getOverloads(ISymbol::intern("add2"));
    REQUIRE(scale.size() == 1);
    REQUIRE(add2.size() == 1);
    using U = InlineCostUnits;
    CHECK(U::abiCallsiteCost(rt.types, add2[0]->signature) == U::callsiteCost(2));
#ifdef _WIN32
    CHECK(U::abiCallsiteCost(rt.types, scale[0]->signature) == U::callsiteCost(2));
#else
    // The call, the V3 argument (3 words, a load and a store each), the double, and the result's
    // hidden pointer plus its 3-word copy out.
    const int words = 2 * 3 * U::instr;
    CHECK(U::abiCallsiteCost(rt.types, scale[0]->signature) ==
          U::instr + U::callPenalty + words + U::instr + U::instr + words);
#endif
}

// The fast-path shape label (CallableInfo::inlineFastPath; auto_inline_improvements.md 18.12):
// GUARDED is a guard and an early return, the rare path one call in return position; WRAPPER
// returns a call to such a body. A call to a body that makes no call (`sum3`, hot-only for its
// loop) is a leaf, as string's `len` and `data` are in `append(string*, const string)`. Not the
// shape: two calls out, or the one call not returned. Each is called twice so no called-once
// shrink takes its body.
TEST_CASE("Inline facts: the fast-path shape is labelled", "[inline][fastpath]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config measure no inline facts
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        function slow(int x) -> int {
            if (x > 1000000) { return slow(x - 1); }
            return x * 3;
        }
        function fast(int x) -> int {
            if (x < 100) { return x + 1; }
            return slow(x);
        }
        function wrap(int x) -> int { return fast(x * 2); }
        function sum3(int x) -> int {
            int s = 0;
            for 0..3 : i { s += x; }
            return s;
        }
        function wrapLeaf(int x) -> int { return fast(sum3(x)); }
        function twice(int x) -> int {
            if (x < 100) { return slow(x); }
            return slow(x + 1);
        }
        function kept(int x) -> int {
            int a = slow(x);
            if (a < 7) { return 0; }
            return a + 1;
        }
        function main(int argc, char** argv) -> int {
            int s = fast(argc) + fast(argc + 1) + wrap(argc) + wrap(argc + 2);
            s += wrapLeaf(argc) + wrapLeaf(argc + 5);
            s += twice(argc) + twice(argc + 3) + kept(argc) + kept(argc + 4);
            return s == 0 ? 1 : 0;
        }
    )");
    REQUIRE(ir);
    using Shape = CallableInfo::FastPathShape;
    auto shape = [&](const char* name) {
        Function* f = findFunctionByName(ir, name);
        REQUIRE(f);
        REQUIRE(f->callable);
        return f->callable->inlineFastPath;
    };
    CHECK(shape("fast") == Shape::Guarded);
    CHECK(shape("wrap") == Shape::Wrapper);
    {
        Function* s3 = findFunctionByName(ir, "sum3");
        REQUIRE(s3);
        REQUIRE(s3->callable);
        CHECK(s3->callable->inlineHotOnly);   // so the leaf path, not settledInline, admits it
    }
    CHECK(shape("wrapLeaf") == Shape::Wrapper);
    CHECK(shape("twice") == Shape::None);
    CHECK(shape("kept") == Shape::None);
    CHECK(shape("slow") == Shape::None);
}

// The fast-path limit (InlineCostUnits::outsideLoopSmallGrowthLimit; auto_inline_improvements.md
// 18.14): at a straight-line site the small-function limit (50 units at inline-auto-max-insns 10)
// doubles for a fast-path callee and doubles again where the site passes a constant -- gcc's two
// hints. `big` (cost 65) expands on its shape alone; `midNot` (80, two calls out: no shape) stays a
// call; `bigger` (135) expands where its `k` is a literal and stays a call where it is not.
TEST_CASE("Inline: a fast-path callee gets the hinted straight-line limit", "[inline][fastpath]") {
    if (!testAutoInlines()) return;   // -O0 and the [no-inline] gate config expand nothing
    const char* src = R"(
        function slow(int x) -> int {
            if (x > 1000000) { return slow(x - 1); }
            return x * 3;
        }
        function big(int x, int k) -> int {
            if (x < 1000) {
                int a = x * k + 3;
                int b = a ^ (x << 2);
                int c = (a + b) * (a - b) + k;
                int d = c ^ (a >> 1);
                return d + (b >> 2);
            }
            return slow(x);
        }
        function midNot(int x, int k) -> int {
            if (x < 1000) {
                int a = x * k + 3;
                int b = a ^ (x << 2);
                return a + (b >> 2);
            }
            return slow(x) + slow(x + 1);
        }
        function bigger(int x, int k) -> int {
            if (x < 1000) {
                int a = x * k + 3;
                int b = a ^ (x << 2);
                int c = (a + b) * (a - b) + k;
                int d = c ^ (a >> 1);
                int e = (d + a) * (c - b) ^ (d >> 3);
                int f = (e ^ c) * 13 + (b >> 2);
                int g = (f + d) * (e - a) ^ (f >> 5);
                return g + (e >> 2);
            }
            return slow(x);
        }
        function main(int argc, char** argv) -> int {
            int s = big(argc, 7) + big(argc + 1, argc);
            s += midNot(argc, 7) + midNot(argc + 1, argc);
            s += bigger(argc, 7) + bigger(argc + 1, argc);
            return s == 0 ? 1 : 0;
        }
    )";
    Runtime rt;
    IR* ir = runZeroThenIR(rt, src);
    REQUIRE(ir);
    CHECK(countCalls(*ir, ISYM("big@int@int")) == 0);
    CHECK(countCalls(*ir, ISYM("midNot@int@int")) == 2);
    CHECK(countCalls(*ir, ISYM("bigger@int@int")) == 1);
}
