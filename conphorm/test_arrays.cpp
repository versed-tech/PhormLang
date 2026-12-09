// IRGen Array Tests
// Tests for array support in the GPR-first IR generator.

#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kSsaRegalloc -- a panic does not unwind under legacy
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// ============================================================================
// Array IR Generation Tests
// ============================================================================

TEST_CASE("Arrays - Array index generates element load", "[arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [10, 20, 30];
            int x = arr[1];
            return x;
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should have an element load. `int x = arr[1]` is a SIGNED sub-quad
    // (int) load, so it's a MOVX_RM (movsxd); a plain MOV_RM (e.g. the size-8 data
    // pointer load) also counts as "an element load appeared".
    bool foundMovRm = false;
    for (const auto& block : ir->mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == Op::MOV_RM || instr.op == Op::MOVX_RM) {
                foundMovRm = true;
                break;
            }
        }
    }
    REQUIRE(foundMovRm);
}

TEST_CASE("Arrays - Array element assignment generates store", "[arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            arr[0] = 99;
            return 0;
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should have a MOV_MR (element store)
    bool foundMovMr = false;
    for (const auto& block : ir->mainFunction->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == Op::MOV_MR) {
                foundMovMr = true;
                break;
            }
        }
    }
    REQUIRE(foundMovMr);
}

// ============================================================================
// Clone Verification Tests
// These tests verify that clone is called at ownership transfer points
// ============================================================================

// The Array<int> copy constructor's call name. The new-form copy ctor,
// `function<T> Array(const Array<T>* src) -> Array<T>`, mangles as `Array@const Array<int>*`
// after specialization for T=int.
static ISymbol arrayIntCopyCtor(Runtime& rt) {
    auto arrayIntType = rt.types.get(ISYM("Array<int>"), ISYM("array"));
    REQUIRE(arrayIntType != nullptr);
    auto arrayIntPtrType = rt.types.registerPointer(rt.types.registerConst(arrayIntType));
    return CallableRegistry::mangleName(ISYM("array.Array"), {arrayIntType, arrayIntPtrType});
}

TEST_CASE("Arrays - Copy constructor called when assigning from array element (nested array)", "[arrays][clone]") {
    Runtime rt;

    // arr2 = arr1[0] should deep-copy via copy constructor
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[][] arr1 = [[1, 2, 3]];
            int[] arr2 = arr1[0];
            return int(len(arr2));
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    REQUIRE(mainHasCall(*ir, arrayIntCopyCtor(rt)));
}

TEST_CASE("Arrays - No clone when assigning from literal", "[arrays][clone]") {
    Runtime rt;

    // arr = [1, 2, 3] should NOT clone because literal is already owned
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            return int(len(arr));
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should NOT have CALL to clone
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("clone")));
}

TEST_CASE("Arrays - Copy constructor called when assigning from variable", "[arrays][clone]") {
    Runtime rt;

    // arr2 = arr1 should deep-copy via copy constructor
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr1 = [1, 2, 3];
            int[] arr2 = arr1;
            return int(len(arr2));
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    REQUIRE(mainHasCall(*ir, arrayIntCopyCtor(rt)));
}

TEST_CASE("Arrays - No clone for read-only access (len)", "[arrays][clone]") {
    Runtime rt;

    // len(arr[0]) should NOT clone arr[0] - just reads it
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[][] arr = [[1, 2, 3, 4, 5]];
            return int(len(arr[0]));
        }
    )");

    REQUIRE(ir != nullptr);
    REQUIRE(ir->mainFunction != nullptr);

    // Should NOT have CALL to clone (only array_alloc, array_len)
    REQUIRE_FALSE(mainHasCall(*ir, ISYM("clone")));
}

// A PANIC MUST SURVIVE TO BE REPORTED, which is not the same as a panic firing.
//
// `at()` out of range calls `panic`, and `phorm_panic` must not report through
// `std::fprintf`: the CRT's formatting uses aligned SSE stores, so whenever the caller's
// stack is 8 off -- which a pmod-loaded generic specialization still is -- the reporter
// itself takes an access violation and the program dies with a crash inside file I/O and
// NO MESSAGE. The real fault is invisible; what surfaces points at the wrong subsystem
// entirely.
//
// So this asserts the MESSAGE, not merely that something failed: the text is the whole
// deliverable of a panic, and a broken reporter fails this test by taking the process
// down rather than by reporting the wrong thing.
TEST_CASE("Arrays - an out-of-range at() reports its panic", "[arrays][bounds][panic]") {
    // Runs in EVERY leg, both allocators. What propagation hinges on is the terminator
    // the CFG synthesizes after a call to a `noReturn` callee: a bare `ret` there is
    // correct as CFG shape and fatal as machine code, because that address is the CALL'S
    // RETURN ADDRESS and Windows performs EPILOGUE DETECTION there. A lone `ret` in a
    // framed function reads as a finished epilogue, so the unwinder would emulate it
    // (RSP += 8) instead of applying the real codes and resume the handler search from
    // whatever sits in that slot. `cfg.cpp` emits the canonical frame teardown before
    // that `ret`, which makes the detection correct instead of defeating it.
    Runtime rt;
    bool reported = false;
    std::string what;
    try {
        auto result = rt.run(R"(
            import array;
            function main() -> int {
                int[] a;
                int* e = a.at(0);
                return 0;
            }
        )", g_testOptLevel);
        (void)result;
    } catch (const std::exception& e) {
        reported = true;
        what = e.what();
    }
    REQUIRE(reported);
    REQUIRE(what.find("out of range") != std::string::npos);
}

// A `sizeof<T>()` SIZE MEETS THE CONSTANT memcpy / memset FOLD. That is how every relocating
// container spells a move (`swap<T>`, umap's `_um_move`, array / string / omap), and a fold
// recognising only a literal size would leave a generic `memcpy(d, s, sizeof<T>())` a call
// through the dispatch table (umap's lifecycle row at 7.5x clang on 4-byte moves).
TEST_CASE("Arrays - memcpy / memset with a sizeof<T>() size lower inline", "[arrays][ir][memcpy]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import std;
        function<T> relocate(T* d, T* s) -> void {
            memcpy(u8*(d), u8*(s), sizeof<T>());
            memset(u8*(s), 0, sizeof<T>());
        }
        #noinline function move_int(int* d, int* s) -> void { relocate(d, s); }
        function main() -> int {
            int a = 0;
            int b = 5;
            move_int(&a, &b);
            return a;
        }
    )");
    REQUIRE(ir);
    Function* specialized = findFunctionByName(ir, "relocate");
    REQUIRE(specialized);
    // By call TARGET, not name: the callee's name is module-qualified and mangled.
    int calls = 0, inlineCopies = 0, inlineZeros = 0;
    for (const auto& block : specialized->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::CALL &&
                (instr.callTarget == rt.callables.builtins().mem_copy ||
                 instr.callTarget == rt.callables.builtins().mem_set)) ++calls;
            if (instr.op == OpRegistry::MEM_COPY) ++inlineCopies;
            if (instr.op == OpRegistry::MEM_ZERO) ++inlineZeros;
        }
    }
    CHECK(calls == 0);
    CHECK(inlineCopies == 1);
    CHECK(inlineZeros == 1);
}

// ============================================================================
// Debug-only Bounds Checking Tests
// ============================================================================
// These tests exercise the interpreter's bounds checking machinery directly.
// Only compiled in debug builds.

#ifdef _DEBUG

// A minimal pipelined IR, just to construct an interpreter over.
static IR* trivialPipelinedIR(Runtime& rt) {
    IR* ir = generateTestIR(rt, R"(
        function main() -> int { return 0; }
    )");
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);
    return ir;
}

TEST_CASE("Debug Bounds Checking - registerArrayBounds and checkArrayIndex", "[arrays][debug][bounds]") {
    Runtime rt;
    IR* ir = trivialPipelinedIR(rt);
    ProgramImage image;
    Interpreter interp(*ir, image);

    // Allocate a small buffer to simulate an array
    constexpr size_t elemSize = sizeof(int64_t);
    constexpr size_t capacity = 4;
    constexpr size_t size = 3;
    int64_t buffer[capacity] = {10, 20, 30, 0};
    int64_t arrayAddr = reinterpret_cast<int64_t>(buffer);

    // Register the array bounds
    interp.registerArrayBounds(arrayAddr, arrayAddr, size, capacity, elemSize);

    // Valid index access should not throw
    REQUIRE_NOTHROW(interp.checkArrayIndex(arrayAddr, 0, "test"));
    REQUIRE_NOTHROW(interp.checkArrayIndex(arrayAddr, 1, "test"));
    REQUIRE_NOTHROW(interp.checkArrayIndex(arrayAddr, 2, "test"));

    // Index == size should throw (one past end)
    REQUIRE_THROWS_AS(interp.checkArrayIndex(arrayAddr, 3, "test"), std::runtime_error);

    // Negative index should throw
    REQUIRE_THROWS_AS(interp.checkArrayIndex(arrayAddr, -1, "test"), std::runtime_error);

    // Way out of bounds should throw
    REQUIRE_THROWS_AS(interp.checkArrayIndex(arrayAddr, 100, "test"), std::runtime_error);
}

TEST_CASE("Debug Bounds Checking - updateArrayBounds after resize", "[arrays][debug][bounds]") {
    Runtime rt;
    IR* ir = trivialPipelinedIR(rt);
    ProgramImage image;
    Interpreter interp(*ir, image);

    constexpr size_t elemSize = sizeof(int64_t);
    int64_t buffer[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int64_t arrayAddr = reinterpret_cast<int64_t>(buffer);

    // Start with size=2, capacity=4
    interp.registerArrayBounds(arrayAddr, arrayAddr, 2, 4, elemSize);

    // Index 1 valid, index 2 invalid
    REQUIRE_NOTHROW(interp.checkArrayIndex(arrayAddr, 1, "test"));
    REQUIRE_THROWS_AS(interp.checkArrayIndex(arrayAddr, 2, "test"), std::runtime_error);

    // "Grow" the array to size=5, capacity=8
    interp.updateArrayBounds(arrayAddr, arrayAddr, 5, 8);

    // Now index 4 is valid
    REQUIRE_NOTHROW(interp.checkArrayIndex(arrayAddr, 4, "test"));
    REQUIRE_THROWS_AS(interp.checkArrayIndex(arrayAddr, 5, "test"), std::runtime_error);
}

TEST_CASE("Debug Bounds Checking - markEndPointer prevents dereference", "[arrays][debug][bounds]") {
    Runtime rt;
    IR* ir = trivialPipelinedIR(rt);
    ProgramImage image;
    Interpreter interp(*ir, image);

    int64_t someAddress = 0x12345678;

    // Before marking, checkNotEndPointer should not throw
    REQUIRE_NOTHROW(interp.checkNotEndPointer(someAddress, "test"));

    // Mark as end pointer
    interp.markEndPointer(someAddress);

    // Now it should throw
    REQUIRE_THROWS_AS(interp.checkNotEndPointer(someAddress, "dereference"), std::runtime_error);

    // Unmark it
    interp.unmarkEndPointer(someAddress);

    // Should be ok again
    REQUIRE_NOTHROW(interp.checkNotEndPointer(someAddress, "test"));
}

TEST_CASE("Debug Bounds Checking - checkPointerInBounds validates access", "[arrays][debug][bounds]") {
    Runtime rt;
    IR* ir = trivialPipelinedIR(rt);
    ProgramImage image;
    Interpreter interp(*ir, image);

    constexpr size_t elemSize = sizeof(int64_t);
    constexpr size_t size = 4;
    constexpr size_t capacity = 4;
    int64_t buffer[capacity] = {100, 200, 300, 400};
    int64_t arrayAddr = reinterpret_cast<int64_t>(buffer);

    interp.registerArrayBounds(arrayAddr, arrayAddr, size, capacity, elemSize);

    // Access within bounds (element 0)
    REQUIRE_NOTHROW(interp.checkPointerInBounds(arrayAddr, elemSize, "load"));

    // Access element 3 (last valid)
    int64_t elem3Addr = arrayAddr + 3 * elemSize;
    REQUIRE_NOTHROW(interp.checkPointerInBounds(elem3Addr, elemSize, "load"));

    // Access that would cross array boundary should throw
    int64_t lastByteAddr = arrayAddr + 4 * elemSize - 1;
    REQUIRE_THROWS_AS(interp.checkPointerInBounds(lastByteAddr, elemSize, "load"), std::runtime_error);
}

#endif // _DEBUG
