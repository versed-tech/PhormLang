// test_callables.cpp - codegen/optimizer regression cases only.
//
// The behavioral coverage (function / function_ptr / lambda / closure /
// coroutine / generator / actor returning a struct with a needsCleanup string
// field -- i.e. hidden-return-pointer handling -- and the function_ptr null
// check via ==@/!=@) is in scripts/selftests/callables_selftest.phorm.
//
// What stays here pins specific optimizer/allocator/inliner bug shapes across
// opt levels through the C++ harness -- each case's comment documents the exact
// regression it guards (a self-test would only see the value, not the pass).

#include <transphorm/actor_charging.h>   // chargingMangledName
#include <transphorm/module_format.h>    // FN_OPERATOR, FN_OP_INDEX
#include <transphorm/module_reader.h>    // registerImportedCallable
#include <transphorm/phorm_runtime.h>
#include <transphorm/stack_summary.h>   // StackSummary: a FunctionSig field

#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

TEST_CASE("Callables: a function and a closure do not convert into each other",
          "[callables][closure]") {
    // A function_ptr and a lambda are both a funcId; a closure is a handle carrying its
    // environment, whose target takes that environment first. Accepting either for the other
    // (any callable kind at cost 1) would leave IRGen failing on the function ("unresolved
    // variable") or calling a handle as a funcId.
    auto errorsOf = [](const char* src) {
        Runtime rt;
        auto r = rt.run(src, g_testOptLevel);
        return std::make_pair(r.has_value(), allDiagnostics(rt));
    };
    SECTION("a function where a closure is expected") {
        auto [ran, errors] = errorsOf(R"(
            function a() -> void { }
            function take(closure() -> void f) -> void { f(); }
            function main() -> int { take(a); return 0; }
        )");
        INFO(errors);
        CHECK(!ran);
        CHECK(errors.find("A function is not a closure") != std::string::npos);
    }
    SECTION("a closure where a function pointer is expected") {
        auto [ran, errors] = errorsOf(R"(
            using IntFn = function_ptr(int) -> int;
            function apply(IntFn f, int x) -> int { return f(x); }
            function main() -> int { int k = 3; return apply(closure(int x) -> int { return x * k; }, 2); }
        )");
        INFO(errors);
        CHECK(!ran);
        CHECK(errors.find("A closure is not a function pointer") != std::string::npos);
    }
    SECTION("a lambda where a function pointer is expected still converts") {
        auto r = Runtime().run(R"(
            using IntFn = function_ptr(int) -> int;
            function apply(IntFn f, int x) -> int { return f(x); }
            function main() -> int { return apply(lambda (int x) -> int { return x * 21; }, 2); }
        )", g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(r.value() == 42);
    }
}

// ============================================================================
// Regression: a parameter-marshal copy of a function-pointer / lambda
// argument must survive BOTH copy-elimination and the peephole dead-MOV
// sweep. `f` takes a generic comparator `C` as a parameter and invokes it
// via CALL_INDIRECT on values dereferenced from a pointer parameter; the
// allocator homes the comparator into a callee-saved register. Two hazards
// each drop that param-home copy:
//   (1) copy_elim's parallel-move grouping splitting the FLAG_PM_LAST
//       marshal group when the home register is a non-param (callee-saved)
//       reg, serialising the shuffle and clobbering a still-live source;
//   (2) peephole Pass 7's dead-MOV sweep walking past a CALL_INDIRECT
//       without counting its TARGET register as a use for callee-saved
//       regs, so `MOV <callee-saved>, <paramreg>` looks dead.
// Either way the indirect call dispatches through a garbage register ->
// SEGV / "Invalid funcId in CALL_INDIRECT" (`sort`'s lambda comparator in
// algorithm.phorm has this shape). A correct run returns 0
// (b[0]=0 < b[4]=4 => true). Runs at the suite's opt level under both the
// interpreter and JIT.
// ============================================================================
TEST_CASE("Callables: lambda param-home survives copy-elim + peephole",
          "[callables][copyelimreg][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        function<T, C> f(T arr, size_t lo, size_t hi, C less) -> bool {
            size_t m = lo + (hi - lo) / size_t(2);
            return less(*(arr +@ lo), *(arr +@ m));
        }
        function main() -> int {
            int<8> b;
            size_t i = size_t(0);
            while (i < size_t(8)) { b[i] = int(i); i = i + size_t(1); }
            int* p = &b[0];
            bool r = f(p, size_t(0), size_t(8),
                       lambda(int x, int y) -> bool { return x < y; });
            return r ? 0 : 7;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// ============================================================================
// Regression: the interpreter's CALL handler INTRINSIC case must not do
// `gpr[callResult] = gpr[RAX]` whenever `callResult < NUM_GPRS (16)`. GPR
// and XMM physreg indices both occupy 0..15, so for `CALL fp_intrinsic ->
// XMM6` -- with `callResult` == 6 -- that would silently smash `gpr[6]`
// (== RSI) with stale RAX (a TSC value left over from a prior
// `timer_start`). The FP destination still gets its real value via the
// COPY xmm6, xmm0 that CC lowering emits after every FP-returning CALL, so
// RSI is the collateral victim.
//
// The shape below mirrors the array_bench micro-benchmark: `row(...)`'s
// by-value `string` arg is materialised as a stack temp whose address the
// SSA allocator parks in callee-saved RSI across the intervening `bench(N)`
// CALL, whose tail-most intrinsic (`timer_elapsed_us` -> XMM6) would
// corrupt RSI; on return, RCX = RSI feeds `row`'s string-arg with garbage
// and `print(label)` SEGVs inside string.data on a [RCX+15] deref.
//
// Legacy regalloc re-LEAs the temp address before each use, so this test
// passes trivially under legacy, and the JIT never touches the interpreter
// CALL handler at all. The failure needs the SSA allocator; under legacy
// the test still exercises the GPR path, so the "skip GPR copy when FP"
// guard is checked not to break the common case.
// ============================================================================
TEST_CASE("Callables: SSA interp CALL fp-intrinsic -> XMMn must not alias gpr[n]",
          "[callables][ssaxmmgpr][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"PH(
        import string;
        struct<T> Foo {
            using element_type = T;
            T* ptr;
        }
        destructor<T> Foo<T> {
            if (this.ptr !=@ null) { free(u8*(this.ptr)); }
        }

        function bench(int N) -> double {
            Foo<int> a;
            i64 t = timer_start();
            return timer_elapsed_us(t);
        }

        function header(string s) -> void { print(s); }

        function row(string label, double t1, double t2) -> int {
            return int(len(label));
        }

        function run_it(int N) -> int {
            header(`N = {N}`);
            return row("push (grow)", bench(N), 2.0);
        }

        function main() -> int {
            int n = run_it(0);
            return n == 11 ? 0 : 9;
        }
    )PH", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// ============================================================================
// SSA Belady spill of a loop-carried value + a sibling nested loop = undefined
// phi source, in the shape of pair.phorm's `{}` map-literal handler `_m_lower`
// (zero entries counted: every `{k:v}` literal failing to expand). The
// loop-carried counter `emitted` is spilled by the Belady spiller (the nested
// `while`+`break` adds just enough pressure); post-spill SSA reconstruction
// (BeladyRename) must place the reload so it dominates the diamond's no-op
// (else) edge, or that edge's phi source is undefined and coloring lands it on
// a register only defined post-loop (RAX): `emitted` is clobbered every
// non-counting iteration -> final 0. The nested loop never even executes here
// (`i == 100` is never true) -- its mere presence perturbs spilling. Passes
// under legacy linear-scan.
// ============================================================================
TEST_CASE("Callables: SSA Belady spill of loop-carried counter w/ nested loop",
          "[callables][ssaspillphi][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"PH(
        function main() -> int {
            int emitted = 0;
            int i = 0;
            int n = 12;
            while (i < n) {
                if (i == 100) {                 // never true; nested loop never runs
                    ++i;
                    while (i < n) { ++i; if (i == 200) { break; } }
                } else if (i == 3 || i == 7) {  // counting (key:value) branch
                    ++emitted;
                    ++i;
                } else {                        // no-op edge: emitted must pass through
                    ++i;
                }
            }
            return emitted;                     // expect 2 (i == 3 and i == 7)
        }
    )PH", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

TEST_CASE("Callables: buffer-literal arg lifts to Array<T> across overloads",
          "[callables][overload][arrays][regression][exec]") {
    // `[a, b]` parses as a buffer literal (`T<N>`); overload resolution must
    // recognize the generic `Array<T>(T<N>)` lift so a buffer arg binds the
    // matching `T[]` overload. Invisible to overload scoring (compatibility()
    // only sees already-specialized converting ctors), buffer->Array would drop
    // a multi-overload call into the variable-call fallback and hard-error on
    // the wrong overload's element type ("Buffer literal element type
    // mismatch"). This is fs.phorm's `join([a, b])` shape.
    Runtime rt;

    auto r1 = rt.run(R"PH(
        import array;
        struct S { int v; }
        function f(int[] p) -> int { return p[0]; }
        function f(S[] p)   -> int { return 99; }
        function via(int x, int y) -> int { return f([x, y]); }
        function main() -> int { return via(7, 8); }   // f([7,8]) -> f(int[]) -> 7
    )PH", g_testOptLevel);
    REQUIRE(r1.has_value());
    REQUIRE(*r1 == 7);

    Runtime rt2;
    auto r2 = rt2.run(R"PH(
        import array;
        function g(int[] p)      -> int { return p[0] + 100; }
        function g(int a, int b) -> int { return a + b; }
        function main() -> int { return g([3, 4]); }    // g([3,4]) -> g(int[]) -> 103
    )PH", g_testOptLevel);
    REQUIRE(r2.has_value());
    REQUIRE(*r2 == 103);
}

TEST_CASE("Callables: an integer argument takes the double overload over the float one",
          "[callables][overload][regression][exec]") {
    // An integer converting to floating point ranked by the size it grew, so a float
    // parameter (4 bytes) beat a double (8): sqrt(3) and sqrt(n) for an i64 n ran math's
    // sqrt(float), 3.1e-8 off, silently. The precision an integer keeps is the double's.
    Runtime rt;
    auto r = rt.run(R"PH(
        function pick(float x) -> int { return 4; }
        function pick(double x) -> int { return 8; }
        function main() -> int {
            i32 a = 3;
            i64 b = 3;
            u8 c = 3;
            return pick(3) * 1000 + pick(a) * 100 + pick(b) * 10 + pick(c) - 8888;
        }
    )PH", g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

TEST_CASE("Callables: NRVO'd return not clobbered by a temp-producing arg",
          "[callables][nrvo][regression][exec]") {
    // `T b = f(<arg>)` where f returns an NRVO'd named local AND the argument is
    // a block expression that produces an intermediate call-result temporary:
    // f's return must land in b's symbol slot; written into a slot that diverges
    // from it, b comes back uninitialized / holding the argument temporary
    // instead of f's return. A literal return or a non-temp argument each avoids
    // the collision. Library-free repro (no string / no interpolation): a struct
    // with a destructor whose block-arg's inner `g(7)` temporary collides with
    // b's NRVO destination (fs.phorm's `join([a, b])` interpolation has this
    // shape, the colliding temp the `to_string(...)` result).
    Runtime rt;
    auto result = rt.run(R"PH(
        struct Box { int a; int b; int c; }
        destructor Box { }
        function g(int v) -> Box { Box r; r.a = v; r.b = 0; r.c = 0; return r; }
        function f(Box arg) -> Box { Box r; r.a = 99; r.b = 0; r.c = 0; return r; }
        function main() -> int {
            Box b = f({ Box t = g(7); Box s; s.a = t.a; s.b = 0; s.c = 0; s });
            return b.a;   // expect 99 (f's return); bug -> uninitialized slot
        }
    )PH", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 99);
}

// `const R x = f(...)` for a payload ENUM returned through the hidden pointer: the callee builds
// it in x's home, as for a struct. Without the home advertised, the callee writes a temporary
// that is then copied in -- 18 bytes, and a store-forwarding stall, on every blas gemm call (`const BlasResult dims = gemm_dims_check(...)`). Both variants run, the error
// one owning a string, so a slip in who drops what shows as a wrong length or a leak.
TEST_CASE("Callables: a payload enum local is built in place by the call that initializes it",
          "[callables][nrvo][regression][exec]") {
    const char* src = R"PH(
        import std;
        enum Err { bad(int), named(string) };
        using Res = Result<Err, int>;
        #noinline function check(i64 x) -> Res {
            if (x < 0) { return Res::error(Err::named(string("negative"))); }
            return Res::ok(int(x) + 1);
        }
        #noinline function use(i64 x) -> int {
            const Res r = check(x);
            if (r.tag == Res::ok) { return r.ok; }
            switch (r.error) {
                case Err::named(s): return int(len(s)) + 100;
                case Err::bad(i): return i;
            }
            return -1;
        }
        function main() -> int {
            return use(4) == 5 && use(-1) == 108 ? 0 : 1;
        }
    )PH";
    CHECK(Runtime().run(src, g_testOptLevel).value_or(-1) == 0);
    const std::string ir = codeDumpOf(src, "ir");
    REQUIRE(ir.rfind("ERROR:", 0) != 0);
    const size_t at = ir.find("===== use@");
    REQUIRE(at != std::string::npos);
    const size_t next = ir.find("\n; =====", at + 1);
    const std::string fn = ir.substr(at, next == std::string::npos ? std::string::npos : next - at);
    INFO(fn);
    CHECK(fn.find("mem_copy") == std::string::npos);
}

// On SysV a struct of two doubles comes back in XMM0:XMM1. An indirect call must carry its
// return type: without it the allocator does not know the call defines XMM1, keeps values live
// across the call there, and their restore after the call overwrites the result. Win64 returns
// this struct through a hidden pointer; only Linux runs the shape.
TEST_CASE("Callables: a register-pair struct returned through a function_ptr survives live values",
          "[callables][function_ptr][regression][exec]") {
    Runtime rt;
    auto result = rt.run(R"PH(
        struct D2 { double hi; double lo; }
        #noinline function halves(D2 x) -> D2 { D2 r; r.hi = x.hi * 0.5; r.lo = x.lo * 0.5; return r; }
        function worst(function_ptr(D2) -> D2 f, int n) -> double {
            double w = 0.0;
            double one = 1.0;
            for 0..n : i {
                D2 a; a.hi = double(i); a.lo = one;
                const D2 r = f(a);
                const double e = r.hi + r.lo;
                if (e > w) { w = e; }
            }
            return w;
        }
        function main() -> int { return worst(halves, 5) == 2.5 ? 0 : 1; }
    )PH", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// On SysV `struct Num { double v; }` comes back whole in XMM0. Storing a <=8-byte struct is
// an integer store, so handing that XMM value on as the struct puts an XMM value in a
// GPR-only store (the verifier reports it). The value is moved into a GPR at the call, the
// form the struct has everywhere else.
static const char* kXmmWholeStruct = R"PH(
    struct Num { double v; }
    #noinline function Num(double x) -> Num { Num n; n.v = x; return n; }
    #noinline function twice(Num a) -> Num { return Num(a.v * 2.0); }
    function main() -> int {
        Num a = twice(Num(1.25));
        Num b = twice(a);
        return a.v == 2.5 && b.v == 5.0 ? 0 : 1;
    }
)PH";

TEST_CASE("Callables: a struct returned whole in XMM0 is stored from a GPR",
          "[callables][regression][exec]") {
    Runtime rt;
    auto result = rt.run(kXmmWholeStruct, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("Callables: PHORM_VERIFY finds no XMM value in a struct return's integer store",
          "[callables][verify][regression]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kXmmWholeStruct, "main");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O0);
}

TEST_CASE("Callables: by-value odd-sized struct param field survives intervening call",
          "[callables][regression][exec]") {
    // A struct <=8 bytes arrives packed in a GP register (Win64 ABI). Taking the
    // address of a field spills that register to a stack slot via emitStore, whose
    // odd-size path (3/5/6/7 bytes) shifts to expose each byte-chunk -- on a
    // scratch copy, never the caller's src. Shifting the *source* register
    // destroys the param value: the struct param is re-spilled on every field
    // access, so a second field read re-spills the garbage register and comes
    // back 0. An intervening call makes it deterministic. csv.phorm's
    // _serialize_row reading cfg.delimiter then cfg.quote has this shape (a NUL
    // delimiter: rows serialized as "1\02\03"). Library-free repro (5-byte struct == 2 char + 3 bool, mirroring CsvConfig).
    Runtime rt;
    auto result = rt.run(R"PH(
        struct Cfg { char a; char b; bool c; bool d; bool e; }   // 5 bytes (odd)
        function noop(int x) -> int { return x + 1; }
        function read2(Cfg cfg) -> int {
            int first = int(cfg.a);        // 1st field read -> spills cfg register
            int y = noop(first);           // intervening call clobbers the reg
            int second = int(cfg.b);       // 2nd field read -> must NOT be 0
            return first * 1000 + second;
        }
        function main() -> int {
            Cfg c;
            c.a = 'X';   // 88
            c.b = 'Y';   // 89
            c.c = true; c.d = false; c.e = true;
            return read2(c);   // expect 88089; bug -> 88000 (second field read 0)
        }
    )PH", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 88089);
}

// NOTE: the JIT IDIV/UDIV/IMOD/UMOD "result reaches its allocated reg" case
// (the soft RAX/RDX result hint rejected by the colourer, so the emitter must
// move the result out, jit_emitter.cpp) has no conphorm test: it only matters
// when the div result lands in a non-RAX *register* (not a memory spill),
// which needs a precise function-level register pressure the conphorm harness
// never recreates -- every opt level colours the result onto RAX or spills it.

// ===========================================================================
// Regression : inline `!` operator on Result<E, T> double-frees the payload
// when E is needsCleanup
// ===========================================================================
//
// `pendingOwnedSlot_` (a per-IRGen field that some expression evaluations
// set as a side-channel "I just allocated this owned slot, you should
// consume it") must not leak across SIBLING control-flow branches inside an
// inlined function body. The inlined `!` operator has the shape :
//
//   #inline operator<E, T> ! (Result<E, T> r) -> T {
//       if (r.tag == Result<E, T>::error) {
//           #return #return_type::error(r.error);   // <-- (a)
//       }
//       return r.ok;                                  // <-- (b)
//   }
//
// When E needs cleanup, (a)'s `::error(r.error)` constructs an enum
// payload that calls `allocOwnedSlot` and SETS pendingOwnedSlot_ to its
// fresh err-enum slot. Control-flow then jumps via `#return` ; the
// else-branch (b)'s `return r.ok` enters genReturn with that stale
// pendingOwnedSlot_ value still set, and genReturn's first branch
// (pendingOwnedSlot_ != INT32_MIN) would fire INCORRECTLY -- taking the
// stale slot for the CURRENT return value's owned source -- and skip the
// source-clearance else-branch. The enum's payload field is then never
// nulled, both the inlineReturnSlot and the enum's payload field hold the
// same heap ptr, and both drop at scope exit -> double-free.
//
// So genReturn's inline path clears `pendingOwnedSlot_` before evaluating
// retStmt.value (irgen_exprs.cpp). The csv module's `_parse_row(...)!`
// pattern has this shape.

TEST_CASE("Inline ! operator on Result<needsCleanup, T> doesn't double-free",
          "[callables][inliner][exec]") {
    Runtime rt;
    auto result = rt.run(R"PH(
        import array;
        import string;
        import result;
        function make() -> Result<string, string[]> {
            return Result<string, string[]>::ok(["a", "b"]);
        }
        function try_extract() -> Result<string, int> {
            string[] f = make()!;
            return Result<string, int>::ok(int(len(f)));
        }
        function main() -> int {
            Result<string, int> r = try_extract();
            if (r.tag == Result<string, int>::ok) { return r.ok; }
            return -1;
        }
    )PH", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 2);  // [a, b] has length 2 ; double-free if the slot leaks
}

// =============================================================================
// Regression : emitStoreGlobal must deep-copy large + needsCleanup globals
// =============================================================================
//
// Clamping the store size to 8 bytes (`std::min(type->size, 8)` + bare
// emitStore) would write only the first 8 bytes of a `string` (16-byte SSO
// struct) for `_g = v` -- and because needsCleanup types are passed by
// *address* (size > 8 ABI), it would write v's STACK ADDRESS into the
// global, which aliases garbage once the calling function returns and the
// stack is reused (the webserver basic_auth middleware's
// `_basic_auth_user = user` setter has this shape).
//
// So emitStoreGlobal mirrors genVarDecl's deep-copy path --
// emitFieldDestructors on the old global, then emitCopyConstruct (or
// memcpy + emitFieldCopy fallback) on the new value.

TEST_CASE("Module-level string global assignment deep-copies",
          "[callables][globals][exec]") {
    Runtime rt;
    auto result = rt.run(R"PH(
        import string;
        string _g = "initial";
        function set_g(string v) -> void { _g = v; }
        function main() -> int {
            set_g("hello-world-this-is-long-enough-to-heap-allocate");
            string expected = "hello-world-this-is-long-enough-to-heap-allocate";
            return compare(_g, expected);
        }
    )PH", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);  // compare == 0 means strings match
}

// `&fn` on a function is refused by the type checker, naming the bare form: a function has
// one spelling, the bare name. Unrefused it would reach IRGen and fail there as an internal
// error -- "IRGen: unresolved variable 'add' ... not a local, parameter, capture, or global".
TEST_CASE("Callables: `&fn` is refused, naming the bare form", "[callables][function_ptr]") {
    Runtime rt;
    rt.run(R"PH(
        function add(int a, int b) -> int { return a + b; }
        function main() -> int {
            function_ptr(int, int) -> int fp = &add;
            return fp(1, 2) - 3;
        }
    )PH", g_testOptLevel);
    REQUIRE(rt.diag.hasErrors());
    CHECK(rt.diag.hasError("a function is named without `&`"));
    CHECK_FALSE(rt.diag.hasError("IRGen"));
}

// A container-for binding passed to a `u8*` parameter: refused, as free on a binding is never
// legal. The binding of `for ps : p` is a cursor INTO the container, so the implicit
// T* -> u8* conversion would hand free()/memcpy() the container's own slot -- PHORM_TRACK_
// ALLOCS: "phorm_free: pointer ... was never allocated" -- where `*p`, the element, is meant.
TEST_CASE("Callables: a loop binding is not passed as u8*", "[callables][foreach]") {
    {
        Runtime rt;
        rt.run(R"PH(
            import std;
            function main() -> int {
                u16*[] ps;
                ps.push(u16*(alloc(4)));
                for ps : p { free(p); }
                return 0;
            }
        )PH", g_testOptLevel);
        REQUIRE(rt.diag.hasErrors());
        CHECK(rt.diag.hasError("loop binding"));
        CHECK(rt.diag.hasError("*p"));
    }
    {
        // The element itself is fine.
        Runtime rt;
        auto r = rt.run(R"PH(
            import std;
            function main() -> int {
                u16*[] ps;
                ps.push(u16*(alloc(4)));
                for ps : p { free(*p); }
                return 0;
            }
        )PH", g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(*r == 0);
    }
}

// A conversion of a container-for binding converts the ELEMENT, as every other value use of the
// binding reads it. The binding is a cursor (`const int*` here), and the cast took it for
// POINTER -> INTEGER: `i64(v)` was the element's ADDRESS (sums of ~2.8e14 for [1, 2]), and the
// narrowing and float conversions were refused as address truncations. A real pointer's address
// is `bit_cast<size_t>(p)` (a numeric cast of a pointer is refused).
TEST_CASE("Callables: a cast of a loop binding converts the element", "[callables][foreach]") {
    Runtime rt;
    auto r = rt.run(R"PH(
        import std;
        function main() -> int {
            int[] r;
            push(r, 1);
            push(r, 2);
            u8[] bs;
            push(bs, u8(200));
            push(bs, u8(100));
            double[] ds;
            push(ds, 1.75);
            push(ds, -2.5);
            i64 a = 0;
            for r : v { a += i64(v); }
            i64 b = 0;
            for r : const v { b += i64(v) * 10; }
            int c = 0;
            for bs : v { c += int(v); }
            u8 d = 0;
            for r : v { d += u8(v); }
            double e = 0.0;
            for r : v { e += double(v); }
            int g = 0;
            for ds : v { g += int(v); }
            int* p = &r[0];
            if (a != 3) { return 1; }
            if (b != 30) { return 2; }
            if (c != 300) { return 3; }
            if (d != u8(3)) { return 4; }
            if (e != 3.0) { return 5; }
            if (g != -1) { return 6; }
            if (bit_cast<size_t>(p) < size_t(4096)) { return 7; }
            return 0;
        }
    )PH", g_testOptLevel);
    REQUIRE(r.has_value());
    CHECK(*r == 0);
}

// A call through a function pointer whose value is one named function is a call to that
// function: `apply(leaf, x)` once `apply` is inlined, or a local pointer bound to a name.
// Left indirect it loads the dispatch table per call and keeps the id in a register. The
// callee returning an owning handle stays indirect (an indirect call's result is not the
// tracked temporary a direct call's is), and still runs and drops once.
TEST_CASE("Callables: a call through a pointer to one known function is direct", "[callables][function_ptr][codegen]") {
    const char* src = R"(
        #noinline function leaf(int x) -> int { return x * 3 + 1; }
        function apply(function_ptr(int) -> int f, int x) -> int { return f(x); }
        #noinline function through_param(int x) -> int { return apply(leaf, x) + 1; }
        #noinline function through_local(int x) -> int {
            function_ptr(int) -> int f = leaf;
            return f(x) + f(x + 1);
        }
        #noinline function adder(int k) -> closure(int) -> int { return closure(int y) -> int { return y + k; }; }
        #noinline function owning_result(int x) -> int {
            function_ptr(int) -> closure(int) -> int mk = adder;
            closure(int) -> int c = mk(10);
            return c(x);
        }
        function main() -> int {
            int bad = 0;
            if (through_param(2) != 8) { bad += 1; }
            if (through_local(1) != 11) { bad += 2; }
            if (owning_result(5) != 15) { bad += 4; }
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel == OptLevel::O0) return;   // the fold is a cleanup, O1 and up
    const std::string viaParam = functionAsm(dump, "through_param@");
    INFO(viaParam);
    REQUIRE(!viaParam.empty());
    CHECK(pointerCallsIn(viaParam) == 0);
    CHECK(countOf(viaParam, "name=leaf") == 1);
    const std::string viaLocal = functionAsm(dump, "through_local@");
    INFO(viaLocal);
    REQUIRE(!viaLocal.empty());
    CHECK(pointerCallsIn(viaLocal) == 0);
    CHECK(countOf(viaLocal, "name=leaf") == 2);
}

// A charging version shares its plain operator's lexeme and signature (`[]@Array<json.JsonMember>@size_t`
// and `...$actor`). Imported, its entry once registered under a name re-derived from those, which is
// the plain one: the version's own callable never got the facts the image recorded, the body served
// from the image linked to a bare one, and a charging build writing it failed with "exportBorrowFacts:
// no borrow facts" -- in every uge actor-server test, whenever the version was served from an image.
TEST_CASE("Callables: an imported operator registers under the mangled name its module recorded",
          "[callables][actor][pmod]") {
    Runtime rt;
    const ISymbol mod = ISymbol::intern("opmod");
    TypeInfo::ConstPointer i64 = rt.types.builtins().t_i64;
    CallableInfo* plain = rt.callables.registerOperator(ISymbol::intern("[]"), Fixity::INDEX, {i64, i64, i64}, mod);
    REQUIRE(plain);
    const ISymbol actorName = chargingMangledName(plain->mangledName);
    BorrowFacts facts;
    facts.known = true;
    ModuleInterface::FunctionSig sig{ISymbol::intern("[]"), actorName, i64, {{ISymbol(), i64}, {ISymbol(), i64}},
                                     uint16_t(FN_OPERATOR | FN_OP_INDEX), mod, facts, StackSummary{}};
    CallableInfo* ci = registerImportedCallable(rt.callables, sig, mod);
    REQUIRE(ci);
    CHECK(ci != plain);
    CHECK(ci->mangledName == actorName);
    CHECK(ci->borrowFacts.known);
    CHECK(rt.callables.get(actorName, mod) == ci);
}
