// test_foreign_fnptr.cpp - late-bound foreign function pointers.
//
// Calling GL entry points that only exist behind wglGetProcAddress meets the
// fact that a Phorm `function_ptr` holds a FUNCID (measured: 3976 for an
// extern, in both engines) rather than a machine address. So the funcId is
// reserved at compile time and the address supplied later, which is the GOT
// discipline and is why no second dispatch table is needed.
//
// registerLateBoundNative reserves the slot and bindNative fills it before the
// run (the tests' own natives are bound that way). A running program binds
// through the `F(addr)` cast, which is what the mid-run tests use -- once a JIT run's image is complete the registry no
// longer exists, so a C++ reach into it mid-run is not a path a program has.
//
// The property that matters is that the bind lands AFTER the dispatch table is
// built and its base has been baked into emitted code. A test that bound before
// running would prove nothing -- buildFromIR would have picked the address up
// on its own. So the address arrives through a cast executed by the running
// program itself.

#include <platphorm/runtime_helpers.h>

#include <transphorm/callable_registry.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/type_registry.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <string>

// The function under test: an ordinary C function standing in for whatever
// GetProcAddress / wglGetProcAddress would hand back.
extern "C" int test_ffp_add(int a, int b) {
    return a + b;
}

extern "C" int64_t test_ffp_widen(int64_t v) {
    return v * 1000000;
}

// Stands in for GetProcAddress / dlsym: hands back a real code address at
// runtime. Deliberately not the OS call -- the cast is what is under test, and
// routing through kernel32 would make a compiler test depend on a platform API.
extern "C" void* test_ffp_addr_of_add() {
    return reinterpret_cast<void*>(&test_ffp_add);
}

extern "C" void* test_ffp_addr_of_widen() {
    return reinterpret_cast<void*>(&test_ffp_widen);
}

// What a failed symbol lookup returns. Binding this must leave the slot
// trapping rather than holding a null that emitted code would call.
extern "C" void* test_ffp_addr_null() {
    return nullptr;
}

// Three DISTINCT implementations of one signature, standing in for three plugins
// exporting the same entry point. They must
// be distinguishable by RESULT, so a test can tell which one a slot ended up
// holding -- if all three collapsed onto the binding site's single reserved
// slot, every call would reach the last one bound.
extern "C" int test_ffp_plugin_a(int x, int y) { return x + y; }
extern "C" int test_ffp_plugin_b(int x, int y) { return x * y; }
extern "C" int test_ffp_plugin_c(int x, int y) { return x - y; }

// The loop's GetProcAddress: a different address per index. ONE syntactic cast
// site consumes this, which is exactly the shape a slot-per-site cannot serve.
extern "C" void* test_ffp_addr_by_index(int i) {
    switch (i) {
        case 0: return reinterpret_cast<void*>(&test_ffp_plugin_a);
        case 1: return reinterpret_cast<void*>(&test_ffp_plugin_b);
        case 2: return reinterpret_cast<void*>(&test_ffp_plugin_c);
        default: return reinterpret_cast<void*>(&test_ffp_plugin_a);
    }
}

// Calls a Phorm function through its dispatch-table entry as an ordinary C
// function pointer -- i.e. the INBOUND direction, a native caller reaching a
// Phorm callee. That is precisely what a C callback does, and under the
// trampoline-only config the entry IS a trampoline, so this executes the
// arity/FP forwarding rather than real JIT code.
//
// Seven integer args: three past the four integer argument registers.
extern "C" int64_t test_ffp_call7(int64_t funcId) {
    void** table = phorm_get_jit_dispatch_table();
    if (!table) return -1;
    void* entry = table[funcId];
    if (!entry) return -2;
    using Fn7 = int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
    return reinterpret_cast<Fn7>(entry)(1, 2, 3, 4, 5, 6, 7);
}

// A float in the middle, to pin that FP args travel in XMM and integers keep
// their own slots around them.
extern "C" int64_t test_ffp_call_mixed(int64_t funcId) {
    void** table = phorm_get_jit_dispatch_table();
    if (!table) return -1;
    void* entry = table[funcId];
    if (!entry) return -2;
    using FnMix = int64_t (*)(int64_t, double, int64_t, double, int64_t, int64_t);
    return reinterpret_cast<FnMix>(entry)(10, 2.5, 30, 4.5, 50, 60);
}

// Defined in jit_compiler.cpp. Seeded into the dispatch slot of a NATIVE whose
// address has not arrived, so an unbound call reports itself instead of jumping
// to address 0. Declared here because the only thing that should ever reference
// it besides the table builder is a test asserting it got installed.
extern "C" void phorm_unbound_foreign_trap();

// Called FROM the running program with a function_ptr (its value is the funcId):
// 1 if that dispatch slot holds the unbound trap, 0 if it holds anything else. An
// unbound slot must hold the trap, never null. Only checkable when a table exists
// at all, so under the interpreter configs (no table) it answers 1 -- a no-op
// check rather than a false failure.
extern "C" int test_ffp_slot_is_trap(int64_t funcId) {
    void** table = phorm_get_jit_dispatch_table();
    if (!table) return 1;
    return table[funcId] == reinterpret_cast<void*>(&phorm_unbound_foreign_trap) ? 1 : 0;
}

namespace {

// Register the slot probe, taking the `function_ptr(int, int) -> int` the tests load.
void setupSlotProbe(Runtime& rt) {
    const auto& b = rt.types.builtins();
    TypeInfo::ConstPointer pfnAdd = rt.types.registerFunctionPointer({b.t_int, b.t_int, b.t_int});
    TypeInfo::Signature sig{b.t_int, pfnAdd};
    CallableInfo* ci = rt.callables.registerLateBoundNative(
        ISYM("__test_ffp_slot_is_trap"), std::move(sig), sym::NO_MODULE);
    REQUIRE(ci != nullptr);
    REQUIRE(rt.callables.bindNative(ci->funcId, reinterpret_cast<void*>(&test_ffp_slot_is_trap)));
}

// Register the address-supplier natives so a Phorm source can obtain a real
// code address at runtime and cast it.
void setupAddrSuppliers(Runtime& rt) {
    const auto& b = rt.types.builtins();
    auto add = [&](const char* name, void* fn) {
        TypeInfo::Signature sig{b.t_byte_ptr, b.t_void};
        CallableInfo* ci = rt.callables.registerLateBoundNative(
            ISymbol::intern(name), std::move(sig), sym::NO_MODULE);
        REQUIRE(ci != nullptr);
        REQUIRE(rt.callables.bindNative(ci->funcId, fn));
    };
    add("__test_ffp_addr_of_add",   reinterpret_cast<void*>(&test_ffp_addr_of_add));
    add("__test_ffp_addr_of_widen", reinterpret_cast<void*>(&test_ffp_addr_of_widen));
    add("__test_ffp_addr_null",     reinterpret_cast<void*>(&test_ffp_addr_null));

    // int -> u8*, unlike the no-arg suppliers above.
    TypeInfo::Signature bySig{b.t_byte_ptr, b.t_int};
    CallableInfo* byIdx = rt.callables.registerLateBoundNative(
        ISymbol::intern("__test_ffp_addr_by_index"), std::move(bySig), sym::NO_MODULE);
    REQUIRE(byIdx != nullptr);
    REQUIRE(rt.callables.bindNative(byIdx->funcId,
                                    reinterpret_cast<void*>(&test_ffp_addr_by_index)));
}

}  // namespace

// `PFN_ADD`, the function_ptr type the add supplier's address is cast to.
static constexpr const char* kPfnAdd = "\nusing PFN_ADD = function_ptr(int, int) -> int;";

// Runs `program` with the address suppliers registered (and the slot probe, when
// `withSlotProbe`); it must return `expected`.
static void requireFfpReturns(const std::string& program, bool withSlotProbe, int64_t expected) {
    Runtime rt;
    setupAddrSuppliers(rt);
    if (withSlotProbe) setupSlotProbe(rt);
    auto result = rt.run(Strng(program.c_str(), program.size()), g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == expected);
}

// ============================================================================
// The load-bearing case: bind at RUNTIME, after the table was built, then call
// through it. ONE cast site loads twice: first a failed lookup, which must leave
// the site's reserved slot holding the trap (the half that can be asserted
// without invoking the abort), then the real address into that same slot, from
// inside the running program, exactly as a GL loader would. Runs under whatever
// engine and opt level the config selects.
// ============================================================================
TEST_CASE("ForeignFnPtr: a native bound mid-run is callable", "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function load(u8* addr) -> PFN_ADD { return PFN_ADD(addr); }
function main() -> int {
    PFN_ADD missing = load(__test_ffp_addr_null());
    if (__test_ffp_slot_is_trap(missing) != 1) { return -1; }
    PFN_ADD f = load(__test_ffp_addr_of_add());
    return f(20, 22);
}
)"), true, 42);
}

// ============================================================================
// Same slot going from trap to address, but called through a function_ptr in a
// callee, so the call goes out as CALL_INDIRECT with the funcId loaded from a
// value at runtime rather than baked at the site. This is the shape a GL loader
// needs -- it stores entry points in variables.
// ============================================================================
TEST_CASE("ForeignFnPtr: bound native dispatches through CALL_INDIRECT",
          "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function load(u8* addr) -> PFN_ADD { return PFN_ADD(addr); }
function apply(PFN_ADD f, int a, int b) -> int {
    // Crossing a call boundary means this CALL_INDIRECT has no idea it is
    // dispatching a foreign function.
    return f(a, b);
}
function main() -> int {
    if (__test_ffp_slot_is_trap(load(__test_ffp_addr_null())) != 1) { return -1; }
    return apply(load(__test_ffp_addr_of_add()), 300, 45);
}
)"), true, 345);
}

// ============================================================================
// Re-binding replaces the address. The GL case rebinds nothing, but a plugin
// host reloading a module does, and it is permitted explicitly -- so pin
// the behaviour rather than leave it to be discovered.
// ============================================================================
TEST_CASE("ForeignFnPtr: rebinding replaces the address", "[ffp][foreign]") {
    Runtime rt;
    const auto& b = rt.types.builtins();
    TypeInfo::Signature sig{b.t_i64, b.t_i64};
    CallableInfo* late = rt.callables.registerLateBoundNative(
        ISYM("__test_ffp_widen"), std::move(sig), sym::NO_MODULE);
    REQUIRE(late->nativeFunc == nullptr);

    REQUIRE(rt.callables.bindNative(late->funcId,
                                    reinterpret_cast<void*>(&test_ffp_add)));
    REQUIRE(late->nativeFunc == reinterpret_cast<void*>(&test_ffp_add));

    REQUIRE(rt.callables.bindNative(late->funcId,
                                    reinterpret_cast<void*>(&test_ffp_widen)));
    REQUIRE(late->nativeFunc == reinterpret_cast<void*>(&test_ffp_widen));
}

// ============================================================================
// bindNative refuses what it cannot bind. An out-of-range funcId and a
// non-NATIVE callable are both errors the `F(addr)` cast must report, so the
// registry answers rather than corrupting a slot that belongs to something
// else -- a silent OOB write.
// ============================================================================
TEST_CASE("ForeignFnPtr: bindNative rejects a bad target", "[ffp][foreign]") {
    Runtime rt;
    const auto& b = rt.types.builtins();

    // Out of range.
    REQUIRE_FALSE(rt.callables.bindNative(rt.callables.numFuncIds() + 1000,
                                          reinterpret_cast<void*>(&test_ffp_add)));

    // A real callable that is not NATIVE. registerFunction produces a
    // FUNCTION-kind entry; binding an address into it would make the two
    // engines disagree about how to call it.
    TypeInfo::Signature sig{b.t_int, b.t_void};
    CallableInfo* fn = rt.callables.registerFunction(
        ISYM("__test_ffp_not_native"), std::move(sig), sym::NO_MODULE);
    REQUIRE(fn != nullptr);
    REQUIRE_FALSE(rt.callables.bindNative(fn->funcId,
                                          reinterpret_cast<void*>(&test_ffp_add)));
}

// ============================================================================
// INBOUND ARITY. A native caller reaching a Phorm callee goes through the
// dispatch entry, and for a function the JIT did not compile that entry is a
// trampoline. A trampoline forwarding only four integer arguments would make a
// wider callee silently lose the rest and a floating-point parameter read the
// wrong register.
//
// Self-emit coverage is 100%, so trampolines are essentially never built (`0
// trampolines` in a normal run); a C callback makes them reachable, so these
// run under the gate's trampoline-only config where the entry really is a
// trampoline. They are also meaningful in the default configs, where the entry
// is real JIT code -- that path handles any arity, so a failure there would
// mean something else broke.
// ============================================================================
TEST_CASE("ForeignFnPtr: inbound call forwards seven arguments",
          "[ffp][foreign][exec][.trampoline-arity]") {
    Runtime rt;
    const auto& b = rt.types.builtins();
    // The native takes the function_ptr itself -- a function_ptr does not
    // convert to i64, and the VALUE it carries is the funcId the C side needs.
    TypeInfo::ConstPointer fp7 = rt.types.registerFunctionPointer(
        {b.t_i64, b.t_i64, b.t_i64, b.t_i64, b.t_i64, b.t_i64, b.t_i64, b.t_i64});
    TypeInfo::Signature sig{b.t_i64, fp7};
    CallableInfo* ci = rt.callables.registerLateBoundNative(
        ISYM("__test_ffp_call7"), std::move(sig), sym::NO_MODULE);
    REQUIRE(rt.callables.bindNative(ci->funcId,
                                    reinterpret_cast<void*>(&test_ffp_call7)));

    auto result = rt.run(R"(
function seven(i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, i64 g) -> i64 {
    // Distinct weights: dropping ANY argument changes the total, and dropping
    // the ones past the fourth (the old cap) changes it a lot.
    return a + b*2 + c*3 + d*4 + e*5 + f*6 + g*7;
}
function main() -> int {
    return int(__test_ffp_call7(seven));
}
)", g_testOptLevel);

    REQUIRE(result.has_value());
    // 1 + 4 + 9 + 16 + 25 + 36 + 49
    REQUIRE(*result == 140);
}

TEST_CASE("ForeignFnPtr: inbound call forwards floats in the right bank",
          "[ffp][foreign][exec][.trampoline-arity]") {
    Runtime rt;
    const auto& b = rt.types.builtins();
    TypeInfo::ConstPointer fpMix = rt.types.registerFunctionPointer(
        {b.t_i64, b.t_i64, b.t_f64, b.t_i64, b.t_f64, b.t_i64, b.t_i64});
    TypeInfo::Signature sig{b.t_i64, fpMix};
    CallableInfo* ci = rt.callables.registerLateBoundNative(
        ISYM("__test_ffp_call_mixed"), std::move(sig), sym::NO_MODULE);
    REQUIRE(rt.callables.bindNative(
        ci->funcId, reinterpret_cast<void*>(&test_ffp_call_mixed)));

    auto result = rt.run(R"(
function mixed(i64 a, double b, i64 c, double d, i64 e, i64 f) -> i64 {
    // b and d arrive in XMM1/XMM3 while a, c, e, f use the integer bank; e and
    // f are past the register args entirely.
    return a + i64(b * 2.0) + c + i64(d * 2.0) + e + f;
}
function main() -> int {
    return int(__test_ffp_call_mixed(mixed));
}
)", g_testOptLevel);

    REQUIRE(result.has_value());
    // 10 + 5 + 30 + 9 + 50 + 60
    REQUIRE(*result == 164);
}

// ============================================================================
// The `F(addr)` cast. An address obtained at RUNTIME becomes an ordinary
// function_ptr. A GL loader is exactly this, once per
// entry point -- and it is the first case where the language, not a C++ test,
// drives the mechanism.
// ============================================================================
TEST_CASE("ForeignFnPtr: cast binds a runtime address", "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function main() -> int {
    u8* addr = __test_ffp_addr_of_add();
    PFN_ADD f = PFN_ADD(addr);
    return f(20, 22);
}
)"), false, 42);
}

// ============================================================================
// The cast's result is an ordinary function_ptr, so it survives being passed
// across a call boundary -- where the callee dispatches it by CALL_INDIRECT
// without knowing it is foreign.
// ============================================================================
TEST_CASE("ForeignFnPtr: a cast result crosses a call boundary",
          "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function apply(PFN_ADD f, int a, int b) -> int { return f(a, b); }
function main() -> int {
    return apply(PFN_ADD(__test_ffp_addr_of_add()), 300, 45);
}
)"), false, 345);
}

// ============================================================================
// TWO cast sites must get TWO slots. This is the property the whole
// reserve-per-site design turns on: if sites shared a slot, the second bind
// would silently redirect the first, and a GL loader's twenty entry points
// would all become whichever one loaded last. Distinct signatures AND the
// first pointer still being correct after the second binds.
// ============================================================================
TEST_CASE("ForeignFnPtr: separate cast sites get separate slots",
          "[ffp][foreign][exec]") {
    requireFfpReturns(R"(
using PFN_ADD   = function_ptr(int, int) -> int;
using PFN_WIDEN = function_ptr(i64) -> i64;
function main() -> int {
    PFN_ADD   a = PFN_ADD(__test_ffp_addr_of_add());
    PFN_WIDEN w = PFN_WIDEN(__test_ffp_addr_of_widen());
    // Bind order is a then w; if they shared a slot, `a` would now be `w`.
    int viaA = a(1, 2);              // 3
    i64 viaW = w(7);                 // 7000000
    int again = a(10, 5);            // 15 -- still the ORIGINAL binding
    return viaA + int(viaW / 1000000) + again;   // 3 + 7 + 15
}
)", false, 25);
}

// ============================================================================
// Two casts of the SAME signature are still two sites. The signature is what a
// slot carries, so this is the case where a shared-slot implementation would
// look correct in the test above and still be wrong here.
// ============================================================================
TEST_CASE("ForeignFnPtr: same-signature casts do not share a slot",
          "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function main() -> int {
    PFN_ADD f = PFN_ADD(__test_ffp_addr_of_add());
    PFN_ADD g = PFN_ADD(__test_ffp_addr_of_add());
    // Same target, two sites. Both must work; the point is that binding g did
    // not disturb f.
    return f(1, 2) + g(10, 20);   // 3 + 30
}
)"), false, 33);
}

// ============================================================================
// A failed symbol lookup returns null, which is a normal runtime outcome and
// not a compiler error. Binding it must be harmless: the slot keeps trapping
// rather than holding a null that emitted code would call. The program checks
// for null the way C does -- which is the whole reason this must not throw.
// ============================================================================
TEST_CASE("ForeignFnPtr: binding a null address is not fatal",
          "[ffp][foreign][exec]") {
    requireFfpReturns(kPfnAdd + std::string(R"(
function main() -> int {
    u8* missing = __test_ffp_addr_null();
    // The cast itself must survive a null address. Only CALLING it would fail,
    // and a careful program checks first -- exactly as it would with dlsym.
    PFN_ADD f = PFN_ADD(missing);
    if (missing ==@ null) { return 7; }
    return f(1, 1);
}
)"), false, 7);
}

// ============================================================================
// The reverse cast stays refused, and says why. A funcId is not an address, so
// there is nothing to reinterpret; handing a Phorm function to a C API needs a
// generated thunk. Pins the diagnostic so the restriction reads as a
// decision rather than an omission.
// ============================================================================
TEST_CASE("ForeignFnPtr: function_ptr -> pointer is rejected", "[ffp][foreign]") {
    Runtime rt;
    rt.run(R"(
using PFN_ADD = function_ptr(int, int) -> int;
function add(int a, int b) -> int { return a + b; }
function main() -> int {
    PFN_ADD f = add;
    u8* p = u8*(f);
    return 0;
}
)", g_testOptLevel);

    REQUIRE(rt.diag.hasErrors());
    REQUIRE(rt.diag.hasError("holds a dispatch id, not an address"));
}

// ============================================================================
// ONE binding site, N live addresses.
//
// The motivating shape: a loop over a
// plugin directory, where the count is not knowable until the directory is read.
// A slot reserved per SITE gives every plugin the same funcId and therefore the
// same address -- the last one bound -- which is a silent wrong answer rather
// than a diagnostic.
//
// The bindings are stored and called AFTER the loop on purpose. Calling each one
// immediately after binding it would pass even with a shared slot; what has to
// hold is that an earlier binding SURVIVES a later one.
// ============================================================================
TEST_CASE("ForeignFnPtr: one site binds N distinct addresses",
          "[ffp][foreign][exec]") {
    Runtime rt;
    setupAddrSuppliers(rt);

    auto result = rt.run(R"(
import std;
using PFN_OP = function_ptr(int, int) -> int;
function main() -> int {
    PFN_OP[] ops;
    for (int i = 0; i < 3; ++i) {
        // ONE syntactic cast site, three different addresses.
        push(ops, PFN_OP(__test_ffp_addr_by_index(i)));
    }
    int sum = 0;
    for (int i = 0; i < 3; ++i) { sum += ops[i](10, 1); }
    // a: 10+1=11, b: 10*1=10, c: 10-1=9  -> 30
    // All-collapsed-onto-the-last would be 9*3 = 27.
    return sum;
}
)", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

// ============================================================================
// Growth is deduped BY ADDRESS, which is what bounds it. Re-binding the same
// address must reuse the funcId already minted for it, or a bind in a hot loop
// mints a slot per iteration and the table grows without limit.
//
// Asserted on the funcId count rather than on behaviour, because the behaviour
// is identical either way -- that is exactly what makes an unbounded leak the
// kind of bug nothing notices.
// ============================================================================
TEST_CASE("ForeignFnPtr: rebinding one address does not grow the table",
          "[ffp][foreign][exec]") {
    // DIFFERENTIAL: the same program at two iteration counts. Comparing against
    // an absolute number would only encode whatever the compiler happens to
    // register today; comparing 2 against 64 isolates the one thing that must
    // not scale with the loop.
    auto idsAfter = [](int iterations) -> uint32_t {
        Runtime rt;
        setupAddrSuppliers(rt);
        std::string src =
            "using PFN_OP = function_ptr(int, int) -> int;\n"
            "function main() -> int {\n"
            "    int sum = 0;\n"
            "    for (int i = 0; i < " + std::to_string(iterations) + "; ++i) {\n"
            "        PFN_OP f = PFN_OP(__test_ffp_addr_by_index(0));\n"
            "        sum += f(1, 1);\n"
            "    }\n"
            "    return sum;\n"
            "}\n";
        auto r = rt.run(Strng(src.c_str()), g_testOptLevel);
        REQUIRE(r.has_value());
        REQUIRE(*r == iterations * 2);
        return rt.programFuncIdCount();
    };

    // One address bound N times must cost the same as binding it twice: the
    // site's reserved slot serves every repeat. A per-iteration mint would make
    // this differ by ~62.
    REQUIRE(idsAfter(64) == idsAfter(2));
}
