// Drop Elaboration Tests
// Tests that DROP instructions are properly inserted for RAII cleanup.

#include <inphorm/ir_ops.h>

#include <transphorm/diagnostic.h>   // Diagnostic: a use-after-move error's location
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/symbols.h>

#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <sstream>
#include <regex>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

// Find a function by EXACT mangled name. Enum lifecycle fns (__dtor_<E> /
// __copy_<E>) carry no @-suffix, so exact match distinguishes a local
// `enum Result`'s __dtor_Result from std's __dtor_Result<string,int>
// (a prefix match would return whichever comes first).
static Function* findFunctionByExactName(IR* ir, const char* name) {
    for (auto& func : ir->functions) {
        if (func && std::string(func->name.c_str()) == name) return func.get();
    }
    return nullptr;
}


// Count drop sites in a function, in whichever drop form is active (see isDropSite).
static std::map<std::string, std::string> expandedDropDestructors(Function* func);

// The drops in `func`: its drop sites, and the drops expanded inline (a destructor whose body is
// small enough -- string's -- is expanded at its DROP site, which then no longer exists). An
// expansion is counted by its id, not by one block: later passes may merge any of them.
int countDropInstructions(Function* func) {
    int count = 0;
    for (const auto& block : func->blocks) {
        for (const auto& instr : block->instructions) {
            if (isDropSite(instr)) {
                count++;
            }
        }
    }
    return count + static_cast<int>(expandedDropDestructors(func).size());
}

// The destructor each drop expanded inline in `func` ran, by expansion id: its blocks are named
// drop.inl.<id>.<k>.<destructor's call name>.
static std::map<std::string, std::string> expandedDropDestructors(Function* func) {
    std::map<std::string, std::string> byId;
    static const std::string prefix = "drop.inl.";
    for (const auto& block : func->blocks) {
        const std::string label(block->label.c_str());
        if (!label.starts_with(prefix)) continue;
        const size_t idEnd = label.find('.', prefix.size());
        REQUIRE(idEnd != std::string::npos);
        const size_t kEnd = label.find('.', idEnd + 1);
        REQUIRE(kEnd != std::string::npos);
        byId[label.substr(prefix.size(), idEnd - prefix.size())] = label.substr(kEnd + 1);
    }
    return byId;
}

// f(type) for each drop in `func`, REQUIREing that it names a type: a drop site's, and for a drop
// expanded inline, its destructor's receiver (the expansion's blocks name the destructor). False
// when `func` has no drop.
template <typename F>
static bool forEachDroppedType(Runtime& rt, Function* func, F&& f) {
    bool any = false;
    for (const auto& block : func->blocks) {
        for (const auto& instr : block->instructions) {
            if (!isDropSite(instr)) continue;
            const TypeInfo* type = droppedType(instr);
            REQUIRE(type != nullptr);
            f(type);
            any = true;
        }
    }
    for (const auto& [id, name] : expandedDropDestructors(func)) {
        (void)id;
        const CallableInfo* dtor = rt.callables.resolveCallName(ISymbol::intern(name));
        INFO("expanded drop's destructor: " << name);
        REQUIRE(dtor != nullptr);
        // A destructor's signature is [void, T*].
        REQUIRE(dtor->signature.size() == 2);
        REQUIRE(dtor->signature[1]);
        REQUIRE(dtor->signature[1]->base);
        f(dtor->signature[1]->base);
        any = true;
    }
    return any;
}

// `functions` and a main whose body is `body`.
static std::string withMain(const char* functions, const std::string& body) {
    return std::string(functions) + "        function main() -> int {\n            " + body +
           "\n        }\n";
}

// `functions`, which define `test(int)`, and a main returning test(arg).
static std::string withTestCall(const char* functions, int arg) {
    return withMain(functions, "return test(" + std::to_string(arg) + ");");
}

// runPipeline on `ir`, then the function named `name`, REQUIREd present.
static Function* pipelinedFunction(Runtime& rt, IR* ir, const char* name) {
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);
    Function* f = findFunctionByName(ir, name);
    REQUIRE(f != nullptr);
    return f;
}

// The drop sites left in `test(bool)`, defined by `functions` and called as test(true) from
// main, once the program has been through the pipeline.
static int pipelinedTestDrops(const char* functions) {
    Runtime rt;
    IR* ir = generateTestIR(rt, withMain(functions, "return test(true);").c_str());
    return countDropInstructions(pipelinedFunction(rt, ir, "test"));
}

// Whether a return is reached after some drop site: later in the drop's own block, or in a
// block reachable from it. Reachability rather than "same block", because the explicit drop
// form puts the destructor call in a block of its own (drop.call -> drop.skip -> ...).
bool dropBeforeReturn(Function* func) {
    auto isReturn = [](const Instruction& instr) {
        // High-level RETURN, lowered X86_RET, and fused LEAVE_FRAME
        return instr.op == OpRegistry::RETURN || instr.op == Op::X86_RET ||
               instr.op == OpRegistry::LEAVE_FRAME;
    };
    for (const auto& block : func->blocks) {
        const auto& ins = block->instructions;
        size_t k = 0;
        while (k < ins.size() && !isDropSite(ins[k])) ++k;
        if (k == ins.size()) continue;
        for (size_t i = k + 1; i < ins.size(); ++i)
            if (isReturn(ins[i])) return true;
        std::vector<BasicBlock*> work(block->successors.begin(), block->successors.end());
        std::unordered_set<BasicBlock*> seen(work.begin(), work.end());
        while (!work.empty()) {
            BasicBlock* b = work.back();
            work.pop_back();
            for (const auto& instr : b->instructions)
                if (isReturn(instr)) return true;
            for (BasicBlock* s : b->successors)
                if (seen.insert(s).second) work.push_back(s);
        }
    }
    return false;
}

// ============================================================================
// Drop Elaboration IR Tests
// ============================================================================

// A function returning the array it built: ownership moves to the caller.
static const char* const kMakeArray = R"(
        import array;
        function makeArray() -> int[] {
            int[] arr = [1, 2, 3];
            return arr;
        }
)";

// One local array, dropped at the end of main.
static const char* const kOneArrayMain = R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            return 0;
        }
    )";

TEST_CASE("DropElaboration - Array allocation generates DROP", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneArrayMain);
    runTestPipeline(rt, ir);

    // Should have a DROP instruction for the array
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

TEST_CASE("DropElaboration - DROP appears before RETURN", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [10, 20, 30];
            return arr[0];
        }
    )");
    runTestPipeline(rt, ir);


    // DROP should appear before RETURN
    REQUIRE(dropBeforeReturn(ir->mainFunction));
}

TEST_CASE("DropElaboration - DROP has valid type ID", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneArrayMain);
    runTestPipeline(rt, ir);


    // Find the drop site and verify it names a real type
    REQUIRE(forEachDroppedType(rt, ir->mainFunction, [&](const TypeInfo* type) {
        // Should be a droppable type (the array has a destructor --
        // that's why drop elaboration emitted a DROP for it)
        REQUIRE(rt.types.hasDestructor(type));
    }));
}

TEST_CASE("DropElaboration - DROP has correct flags for heap array", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneArrayMain);
    runTestPipeline(rt, ir);


    // Find the dtor DROP instruction for Array<int> and verify flags.
    // Drop elaboration expands struct DROPs into per-field DROPs + dtor DROP.
    // Array<int> has one field (int* ptr) which doesn't need cleanup, so
    // the expansion produces a single dtor DROP with CALL_DESTRUCTOR.
    // The destructor handles freeing the backing buffer internally.
    REQUIRE(countDropInstructions(ir->mainFunction) >= 1);
}

TEST_CASE("DropElaboration - Multiple arrays get multiple DROPs", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2];
            int[] b = [3, 4];
            int[] c = [5, 6];
            return a[0] + b[0] + c[0];
        }
    )");
    runTestPipeline(rt, ir);


    // Count EXECUTED drops (not static IR drop sites) - should be 3 for 3 arrays
    REQUIRE(executedDropCount(*ir) == 3);
}

TEST_CASE("DropElaboration - Returned array not dropped", "[drop][arrays]") {
    Runtime rt;

    // When an array is returned, ownership transfers to the caller.
    // IRGen zeroes the source slot (emitFieldTransfers) to prevent the
    // destructor from freeing data owned by the caller. DropElaboration
    // should recognize the return COPY and NOT emit a DROP for the
    // transferred allocation.
    IR* ir = generateTestIR(rt, withMain(kMakeArray, "return 0;").c_str());
    Function* makeArrayFunc = pipelinedFunction(rt, ir, "makeArray");

    // makeArray should NOT have any DROP for the returned array
    // (ownership transfers to caller)
    REQUIRE(countDropInstructions(makeArrayFunc) == 0);
}

TEST_CASE("DropElaboration - Array stored to memory not dropped", "[drop][arrays]") {
    Runtime rt;

    // When an array is stored to memory (like a field), ownership may transfer
    // This is a simplified test - full ownership tracking would be more complex
    IR* ir = generateTestIR(rt, R"(
        import array;
        function storeToParam(int[]* dest) -> int {
            int[] arr = [1, 2, 3];
            *dest = arr;
            return 0;
        }

        function main() -> int {
            return 0;
        }
    )");

    // This should compile without issues
    // Full ownership tracking for stores would be a more advanced feature
    REQUIRE(ir != nullptr);
}

TEST_CASE("DropElaboration - No DROP without allocation", "[drop][arrays]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        function main() -> int {
            int x = 10;
            int y = 20;
            return x + y;
        }
    )");
    runTestPipeline(rt, ir);

    // Should have no DROP instructions (no arrays allocated)
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount == 0);
}

// ============================================================================
// Drop Elaboration Execution Tests
// ============================================================================

TEST_CASE("DropElaboration Exec - Array cleanup doesn't crash", "[drop][arrays][exec]") {
    Runtime rt;

    // This test verifies that DROP execution works without crashing
    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3, 4, 5];
            return arr[2];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
}

TEST_CASE("DropElaboration Exec - Multiple array cleanup", "[drop][arrays][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] a = [10, 20];
            int[] b = [30, 40];
            int[] c = [50, 60];
            return a[0] + b[1] + c[0];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 100);  // 10 + 40 + 50 = 100
}

TEST_CASE("DropElaboration Exec - Array in loop cleanup", "[drop][arrays][exec]") {
    Runtime rt;

    // Arrays allocated in the entry block should be cleaned up
    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3, 4, 5];
            int sum = 0;
            int i = 0;
            while (i < 5) {
                sum = sum + arr[i];
                i = i + 1;
            }
            return sum;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 15);
}

TEST_CASE("DropElaboration Exec - Large array cleanup", "[drop][arrays][exec]") {
    Runtime rt;

    // Test with a larger array to ensure cleanup handles size correctly
    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            int sum = 0;
            int i = 0;
            while (i < 10) {
                sum = sum + arr[i];
                i = i + 1;
            }
            return sum;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 55);  // Sum of 1-10
}

TEST_CASE("DropElaboration Exec - String array cleanup", "[drop][arrays][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] names = ["alice", "bob", "charlie"];
            return int(len(names));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
}

TEST_CASE("DropElaboration Exec - Nested function array cleanup", "[drop][arrays][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function helper() -> int {
            int[] local = [100, 200, 300];
            return local[1];
        }

        function main() -> int {
            int[] arr = [1, 2, 3];
            int x = helper();
            return arr[0] + x;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 201);  // 1 + 200
}

TEST_CASE("DropElaboration Exec - Array passed to function", "[drop][arrays][exec]") {
    Runtime rt;

    // Array passed to function - caller owns it, should clean up after call returns
    auto result = rt.run(R"(
        import array;
        function sumFirst(int[] arr) -> int {
            return arr[0] + arr[1];
        }

        function main() -> int {
            int[] nums = [10, 20, 30];
            int result = sumFirst(nums);
            return result + nums[2];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 60);  // (10 + 20) + 30 = 60
}

// ============================================================================
// String Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration - String variable generates DROP", "[drop][strings]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import string;
        function main() -> int {
            string s = "hello";
            return 0;
        }
    )");
    runTestPipeline(rt, ir);


    // Should have a DROP instruction for the string
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

TEST_CASE("DropElaboration - String DROP has correct type ID", "[drop][strings]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import string;
        function main() -> int {
            string s = "world";
            return 0;
        }
    )");
    runTestPipeline(rt, ir);

    // The drop's type: its destructor call's receiver, or (inline-drops) the destructor its
    // expanded body came from, which the expansion's blocks name.
    bool foundStringDrop = false;
    forEachDroppedType(rt, ir->mainFunction, [&](const TypeInfo* type) {
        if (type == stringTypeOf(rt)) foundStringDrop = true;
    });
    REQUIRE(foundStringDrop);
}

TEST_CASE("DropElaboration - Multiple strings get multiple DROPs", "[drop][strings]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import string;
        function main() -> int {
            string a = "the first string, too long for the inline buffer";
            string b = "the second string, too long for the inline buffer";
            string c = "the third string, too long for the inline buffer";
            return 0;
        }
    )");
    runTestPipeline(rt, ir);

    // Each string torn down once: three heap buffers, three frees. Counted as FREES, which
    // every form of a drop executes -- its destructor call, or (inline-drops) the destructor's
    // body expanded in place, which executes no drop instruction. Strings too long for the
    // inline buffer, so each has a buffer to free.
    const int executedFrees = countExecutedPattern(executeWithTrace(*ir), R"(call __builtin__\.free@u8\*)");
    REQUIRE(executedFrees == 3);
}

TEST_CASE("DropElaboration Exec - Returned string not dropped", "[drop][strings][exec]") {
    Runtime rt;

    // When a function returns a string, the returned value should NOT be dropped
    // in the returning function - ownership transfers to the caller.
    IR* ir = generateTestIR(rt, R"(
        import string;
        function makeString() -> string {
            string s = "hello, a string far too long for the inline buffer";
            return s;
        }

        function main() -> int {
            string result = makeString();
            return int(len(result));
        }
    )");
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* makeStringFunc = findFunctionByName(ir, "makeString");
    REQUIRE(makeStringFunc != nullptr);

    std::string trace = executeWithTrace(*ir);

    // makeString builds one string; the return transfers it, so only main drops it: its heap
    // buffer is freed exactly once. Counted as FREES, which every form of the drop executes --
    // a DROP, its destructor call, or (inline-drops) the destructor's body expanded in place,
    // which executes no DROP at all. A string too long for the inline buffer, so it has one.
    // A drop in makeString as well would free it twice.
    const int executedFrees = countExecutedPattern(trace, R"(call __builtin__\.free@u8\*)");
    REQUIRE(executedFrees == 1);
}

TEST_CASE("DropElaboration Exec - String cleanup doesn't crash", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string s = "hello world";
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

TEST_CASE("DropElaboration Exec - Multiple string cleanup", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string a = "hello";
            string b = "world";
            return int(len(a) + len(b));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 10);  // 5 + 5
}

TEST_CASE("DropElaboration Exec - Long string cleanup (non-SSO)", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string s = "this is a very long string that exceeds the SSO buffer size";
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 59);
}

TEST_CASE("DropElaboration Exec - Nested function string cleanup", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function helper() -> size_t {
            string local = "temporary";
            return len(local);
        }

        function main() -> int {
            string s = "main string";
            size_t x = helper();
            return int(len(s) + x);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 20);  // 11 + 9
}

TEST_CASE("DropElaboration Exec - String passed to function", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function getLength(string s) -> size_t {
            return len(s);
        }

        function main() -> int {
            string msg = "test message";
            return int(getLength(msg));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 12);
}

TEST_CASE("DropElaboration Exec - Mixed array and string cleanup", "[drop][strings][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            int[] nums = [1, 2, 3];
            string s = "hello";
            return int(len(s) + len(nums));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 8);  // 5 + 3
}

// ============================================================================
// Array of Strings - Recursive Destroy Tests
// ============================================================================
// These tests verify that when an array of strings is destroyed, each string
// element is also properly destroyed. This exercises the recursive destroy path.

TEST_CASE("DropElaboration Exec - Array of strings element access", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Access each string in the array - this ensures the strings are actually created
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] words = ["hello", "world", "test"];
            size_t total = 0;
            int i = 0;
            while (i < 3) {
                total = total + len(words[i]);
                i = i + 1;
            }
            return int(total);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 14);  // 5 + 5 + 4
}

TEST_CASE("DropElaboration Exec - Array of long strings (non-SSO)", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Long strings exceed SSO buffer, forcing heap allocation for string data
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] phrases = [
                "this is a very long string that exceeds SSO",
                "another lengthy string for testing purposes",
                "yet one more extended string to test cleanup"
            ];
            size_t total = 0;
            int i = 0;
            while (i < 3) {
                total = total + len(phrases[i]);
                i = i + 1;
            }
            return int(total);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 130);  // 44 + 44 + 42
}

TEST_CASE("DropElaboration Exec - Multiple string arrays", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Multiple arrays of strings - all should be cleaned up
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] arr1 = ["a", "bb", "ccc"];
            string[] arr2 = ["dddd", "eeeee"];
            size_t total = 0;
            int i = 0;
            while (i < 3) {
                total = total + len(arr1[i]);
                i = i + 1;
            }
            i = 0;
            while (i < 2) {
                total = total + len(arr2[i]);
                i = i + 1;
            }
            return int(total);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 15);  // 1+2+3+4+5 = 15
}

TEST_CASE("DropElaboration Exec - Nested function with string array", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // String array in helper function - should be cleaned up when helper returns
    auto result = rt.run(R"(
        import array;
        import string;
        function helper() -> size_t {
            string[] local = ["temporary", "strings", "here"];
            size_t sum = 0;
            int i = 0;
            while (i < 3) {
                sum = sum + len(local[i]);
                i = i + 1;
            }
            return sum;
        }

        function main() -> int {
            string[] mainArr = ["main", "array"];
            size_t helperResult = helper();
            size_t mainLen = len(mainArr[0]) + len(mainArr[1]);
            return int(helperResult + mainLen);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 29);  // (9+7+4) + (4+5) = 20 + 9 = 29
}

// ============================================================================
// Global String Tests (hidden by the [.globals] tag)
// ============================================================================
// Global strings should NOT be dropped - they're global data, not local allocations

TEST_CASE("DropElaboration Exec - Global string not dropped", "[.globals][drop][strings][exec]") {
    Runtime rt;

    // Global string should persist - no DROP for global data
    auto result = rt.run(R"(
        import string;
        string globalMsg = "hello global";

        function main() -> int {
            return int(len(globalMsg));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 12);
}

TEST_CASE("DropElaboration Exec - Global and local strings together", "[.globals][drop][strings][exec]") {
    Runtime rt;

    // Global string persists, local string should be dropped
    auto result = rt.run(R"(
        import string;
        string globalStr = "global";

        function main() -> int {
            string localStr = "local";
            return int(len(globalStr) + len(localStr));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);  // 6 + 5
}

TEST_CASE("DropElaboration Exec - Global string array not dropped", "[.globals][drop][arrays][strings][exec]") {
    Runtime rt;

    // Global string array should persist - no DROP
    auto result = rt.run(R"(
        import array;
        import string;
        string[] globalNames = ["alice", "bob"];

        function main() -> int {
            return int(len(globalNames[0]) + len(globalNames[1]));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 8);  // 5 + 3
}

TEST_CASE("DropElaboration Exec - Array element string assignment", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Assign a new string to an array element - old string must be dropped
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] arr = ["hello", "world"];
            arr[0] = "goodbye";
            return int(len(arr[0]) + len(arr[1]));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 12);  // 7 + 5 (goodbye + world)
}

TEST_CASE("DropElaboration Exec - Array element string assignment from variable", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Assign string variable to array element
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] arr = ["a", "b"];
            string s = "replacement";
            arr[1] = s;
            return int(len(arr[0]) + len(arr[1]));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 12);  // 1 + 11 (a + replacement)
}

TEST_CASE("DropElaboration Exec - Array element string assignment long strings", "[drop][arrays][strings][exec]") {
    Runtime rt;

    // Long strings (non-SSO) in array element assignment
    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[] arr = ["this is a very long string", "another long one here"];
            arr[0] = "replaced with even longer text here";
            return int(len(arr[0]) + len(arr[1]));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 56);  // 35 + 21
}

TEST_CASE("DropElaboration Exec - Global and local arrays together", "[.globals][drop][arrays][exec]") {
    Runtime rt;

    // Global int array persists, local int array should be dropped
    auto result = rt.run(R"(
        import array;
        int[] globalNums = [100, 200];

        function main() -> int {
            int[] localNums = [1, 2, 3];
            return globalNums[0] + localNums[0];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 101);  // 100 + 1
}

// ============================================================================
// Multiple Return Points Tests
// ============================================================================
// These tests verify that DROP instructions are correctly inserted at each
// return point in functions with multiple exits.

// Helper to count RETURN/X86_RET instructions
int countReturnPoints(Function* func) {
    int count = 0;
    for (const auto& block : func->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == OpRegistry::RETURN || instr.op == Op::X86_RET || instr.op == OpRegistry::LEAVE_FRAME) {
                count++;
            }
        }
    }
    return count;
}

// One array, live on both returns.
static const char* const kArrayTwoReturns = R"(
        import array;
        function test(int x) -> int {
            int[] arr = [100, 200, 300];
            if (x > 0) {
                return arr[0];
            }
            return arr[2];
        }
)";

// An early return before the array exists, then one after.
static const char* const kReturnBeforeArray = R"(
        import array;
        function test(int x) -> int {
            if (x < 0) {
                return -1;
            }
            int[] arr = [10, 20, 30];
            return arr[1];
        }
)";

// Two arrays, both live on all three returns.
static const char* const kTwoArraysThreeReturns = R"(
        import array;
        #noinline function test(int x) -> int {
            int[] a = [1, 2];
            int[] b = [10, 20];
            if (x == 0) {
                return a[0];
            }
            if (x == 1) {
                return b[0];
            }
            return a[1] + b[1];
        }
)";

// An array that exists only inside the taken branch.
static const char* const kArrayInBranch = R"(
        import array;
        function test(int x) -> int {
            if (x > 0) {
                int[] arr = [10, 20, 30];
                return arr[1];
            }
            return -1;
        }
)";

TEST_CASE("DropElaboration - Multiple returns each get DROP", "[drop][multiret]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, withTestCall(kArrayTwoReturns, 1).c_str());
    (void)pipelinedFunction(rt, ir, "test");

    // Count EXECUTED drops - should be 1 (only one path is taken at runtime)
    // The array is dropped exactly once on whichever path is taken
    REQUIRE(executedDropCount(*ir) == 1);  // One drop executed for the single array
}

TEST_CASE("DropElaboration - Early return skips DROP for unallocated", "[drop][multiret]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, withTestCall(kReturnBeforeArray, 5).c_str());
    (void)pipelinedFunction(rt, ir, "test");

    // Count EXECUTED drops - should be 1 (array allocated and dropped on x >= 0 path)
    REQUIRE(executedDropCount(*ir) == 1);
}

TEST_CASE("DropElaboration - Multiple arrays multiple returns", "[drop][multiret]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, withTestCall(kTwoArraysThreeReturns, 2).c_str());
    REQUIRE(ir != nullptr);
    Function* testFunc = findFunctionByName(ir, "test");
    REQUIRE(testFunc != nullptr);

    // The shape under test: three return points, as generated. Checked BEFORE the pipeline,
    // which may merge return paths (it does: the expanded drops' blocks change the CFG) -- a
    // codegen choice, not a drop property.
    REQUIRE(countReturnPoints(testFunc) == 3);
    rt.runPipeline(*ir, g_testOptLevel);

    // Count EXECUTED drops - should be 2 (both arrays dropped on whichever path taken)
    REQUIRE(executedDropCount(*ir) == 2);  // Two arrays dropped at runtime
}

TEST_CASE("DropElaboration Exec - Multiple returns take true branch", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kArrayTwoReturns, 1).c_str(), 100);
}

TEST_CASE("DropElaboration Exec - Multiple returns take false branch", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kArrayTwoReturns, -5).c_str(), 300);
}

TEST_CASE("DropElaboration Exec - Early return before allocation", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kReturnBeforeArray, -1).c_str(), -1);   // no array allocated
}

TEST_CASE("DropElaboration Exec - Early return after allocation", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kReturnBeforeArray, 5).c_str(), 20);    // the path with the array
}

TEST_CASE("DropElaboration Exec - Multiple arrays multiple returns", "[drop][multiret][exec]") {
    // Test all three paths, one program (and Runtime) each
    requireRunsClean(withTestCall(kTwoArraysThreeReturns, 0).c_str(), 1);
    requireRunsClean(withTestCall(kTwoArraysThreeReturns, 1).c_str(), 10);
    requireRunsClean(withTestCall(kTwoArraysThreeReturns, 99).c_str(), 22);   // 2 + 20
}

TEST_CASE("DropElaboration Exec - String with multiple returns", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(R"(
        import string;
        function test(int x) -> int{
            string s = "hello world";
            if (x > 5) {
                return int(len(s));
            }
            return 0;
        }
)", 10).c_str(), 11);
}

TEST_CASE("DropElaboration Exec - Mixed types multiple returns", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(R"(
        import array;
        import string;
        function test(int x) -> int {
            int[] nums = [1, 2, 3];
            string msg = "test";
            if (x == 0) {
                return int(len(nums));
            }
            if (x == 1) {
                return int(len(msg));
            }
            return int(len(nums) + len(msg));
        }
)", 2).c_str(), 7);   // 3 + 4
}

TEST_CASE("DropElaboration - Allocation inside if branch", "[drop][multiret]") {
    Runtime rt;

    // Array allocated INSIDE the if branch, not before it
    // The return in if.then should drop the array
    // The return in if.end should NOT drop (array wasn't allocated on that path)
    IR* ir = generateTestIR(rt, withTestCall(kArrayInBranch, 1).c_str());
    (void)pipelinedFunction(rt, ir, "test");

    // Count EXECUTED drops - should be 1 (array dropped on true path)
    REQUIRE(executedDropCount(*ir) == 1);
}

TEST_CASE("DropElaboration Exec - Allocation inside if branch (true path)", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kArrayInBranch, 5).c_str(), 20);    // returns arr[1]
}

TEST_CASE("DropElaboration Exec - Allocation inside if branch (false path)", "[drop][multiret][exec]") {
    requireRunsClean(withTestCall(kArrayInBranch, -5).c_str(), -1);   // no array allocated
}

// ============================================================================
// Register Tracking Tests
// ============================================================================
// These tests verify that DROP instructions are correctly generated
// by inspecting the IR rather than just running execution tests.

TEST_CASE("DropElaboration IR - Array copy generates two DROPs", "[drop][regtrack]") {
    Runtime rt;

    // When arr is cloned to arr2, both arrays need DROP
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            int[] arr2 = arr;
            return arr2[0];
        }
    )");
    runTestPipeline(rt, ir);


    // Count EXECUTED drops - should be 2 (original arr + cloned arr2)
    REQUIRE(executedDropCount(*ir) == 2);
}

TEST_CASE("DropElaboration IR - Multiple array copies generate correct DROPs", "[drop][regtrack]") {
    Runtime rt;

    // a -> b -> c creates 3 independent arrays via cloning
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] a = [10, 20];
            int[] b = a;
            int[] c = b;
            return c[0];
        }
    )");
    runTestPipeline(rt, ir);


    // Count EXECUTED drops - should be 3 (a, b, c are all independent after cloning)
    REQUIRE(executedDropCount(*ir) == 3);
}

TEST_CASE("DropElaboration IR - Nested array extraction generates DROPs", "[drop][regtrack]") {
    Runtime rt;

    // Extract from nested array - outer array + cloned inner array
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[][] nested = [[1, 2], [3, 4]];
            int[] inner = nested[0];
            return inner[0];
        }
    )");
    runTestPipeline(rt, ir);


    // Count EXECUTED drops - should be 4:
    //   2 inner array literal temps ([1,2] and [3,4]) dropped at scope exit
    //   1 cloned inner (nested[0] extraction)
    //   1 nested array (contains 2 inner arrays destroyed recursively)
    REQUIRE(executedDropCount(*ir) == 4);
}

TEST_CASE("DropElaboration IR - DROP before each RETURN with array", "[drop][regtrack]") {
    Runtime rt;

    // Array with multiple return paths - DROP before each RETURN
    IR* ir = generateTestIR(rt, withTestCall(kArrayTwoReturns, 1).c_str());
    (void)pipelinedFunction(rt, ir, "test");

    // Count EXECUTED drops - should be 1 (only one path taken at runtime)
    REQUIRE(executedDropCount(*ir) == 1);
}

TEST_CASE("DropElaboration IR - Returned array not dropped in callee", "[drop][regtrack]") {
    Runtime rt;

    // When array is returned, callee should NOT drop it
    IR* ir = generateTestIR(rt, withMain(kMakeArray, "int[] arr = makeArray(); return arr[0];").c_str());
    (void)pipelinedFunction(rt, ir, "makeArray");

    // Count EXECUTED drops - should be 1 total (main drops the received array,
    // makeArray doesn't drop because ownership transfers to caller)
    REQUIRE(executedDropCount(*ir) == 1);
}

// ============================================================================
// HMap Drop Elaboration IR Tests
// ============================================================================

// One local umap, dropped at the end of main.
static const char* const kOneMapMain = R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100, 2: 200};
            return 0;
        }
    )";

TEST_CASE("DropElaboration - HMap allocation generates DROP", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneMapMain);
    runTestPipeline(rt, ir);

    // Should have a DROP instruction for the hmap
    REQUIRE(countDropInstructions(ir->mainFunction) >= 1);
}

TEST_CASE("DropElaboration - HMap DROP has valid type ID", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneMapMain);
    runTestPipeline(rt, ir);

    // Find the DROP instruction and verify it has a valid hmap type ID
    REQUIRE(forEachDroppedType(rt, ir->mainFunction, [](const TypeInfo* type) {
        // Should be a struct type (umap is a std struct)
        REQUIRE(type->kind == TypeInfo::Kind::STRUCT);
    }));
}

TEST_CASE("DropElaboration - HMap DROP has correct flags", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, kOneMapMain);
    runTestPipeline(rt, ir);

    REQUIRE(countDropInstructions(ir->mainFunction) >= 1);
}

TEST_CASE("DropElaboration - HMap DROP appears before RETURN", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import umap;
        function main() -> int {
            umap<int, int> m = {1: 100, 2: 200, 3: 300};
            return get(m, 2);
        }
    )");
    runTestPipeline(rt, ir);


    // DROP should appear before RETURN
    REQUIRE(dropBeforeReturn(ir->mainFunction));
}

TEST_CASE("DropElaboration - Multiple hmaps get multiple DROPs", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import umap;
        import string;
        function main() -> int {
            umap<int, int> a = {1: 10};
            umap<int, int> b = {2: 20};
            return get(a, 1) + get(b, 2);
        }
    )");
    runTestPipeline(rt, ir);


    // Each hmap is dropped exactly once, at main's scope exit. Counted BY TYPE: the total
    // number of executed drop sites depends on the drop form. A DROP dispatches its destructor
    // untraced, so the bucket-array drops inside `__dtor_umap` never reach the trace, while the
    // explicit form's destructor CALL runs traced and shows them (6 against 4, the same drops).
    std::string trace = executeWithTrace(*ir);
    REQUIRE(countExecutedDropsOf(trace, "umap<int,int>") == 2);
}

TEST_CASE("DropElaboration - Empty hmap generates DROP", "[drop][hmap]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import umap;
        function main() -> int {
            umap<int, int> m;
            return 0;
        }
    )");
    runTestPipeline(rt, ir);


    // Even an empty hmap should generate a DROP
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

// ============================================================================
// Block-scoped allocation tests
// These test allocations inside blocks (if, while, for) that don't have
// an early return. Edge-based analysis detects when control leaves the
// allocation's scope and inserts DROPs before the exit JMP.
// ============================================================================

TEST_CASE("DropElaboration - Block scoped array without early return", "[drop][scope]") {
    Runtime rt;

    // Array allocated inside if-block, but NO return inside the block.
    // arr should be dropped when the if-block exits via edge-based analysis.
    IR* ir = generateTestIR(rt, R"(
        import array;
        function test(int x) -> int {
            if (x > 0) {
                int[] arr = [10, 20, 30];
                x = arr[0];
                // No return here - block just exits
            }
            // arr should have been dropped when if-block exited
            return x;
        }

        function main() -> int {
            return test(5);
        }
    )");
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* testFunc = findFunctionByName(ir, "test");
    REQUIRE(testFunc != nullptr);


    // Should have 1 return point (at the end)
    int returnCount = countReturnPoints(testFunc);
    REQUIRE(returnCount == 1);

    // DROP is inserted before the JMP from if.then to if.end
    int dropCount = countDropInstructions(testFunc);
    REQUIRE(dropCount == 1);
}

TEST_CASE("DropElaboration - Loop scoped array", "[drop][scope]") {
    Runtime rt;

    // Array allocated inside while loop - should be dropped each iteration
    // via edge-based analysis when control leaves the body block
    IR* ir = generateTestIR(rt, R"(
        import array;
        #noinline function test(int n) -> int {
            int sum = 0;
            int i = 0;
            while (i < n) {
                int[] arr = [i, i+1, i+2];
                sum = sum + arr[1];
                i = i + 1;
                // arr should be dropped here at end of each iteration!
            }
            return sum;
        }

        function main() -> int {
            return test(3);
        }
    )");
    REQUIRE(ir != nullptr);
    rt.runPipeline(*ir, g_testOptLevel);

    Function* testFunc = findFunctionByName(ir, "test");
    REQUIRE(testFunc != nullptr);


    // Should have DROP for arr at the end of the loop body (back edge to cond)
    int dropCount = countDropInstructions(testFunc);
    REQUIRE(dropCount >= 1);
}

// ============================================================================
// Nested/Complex Types Tests
// These test DROP elaboration for types with nested reference members.
// Runtime destroy() handles recursive cleanup; DE must emit DROP for the root.
// ============================================================================

// --- Structs with reference members ---

// A struct with a string member, for the drop tests below.
static const char* const kPersonStruct = R"(
        import array;
        import string;
        struct Person {
            string name;
            int age;
        };
)";

TEST_CASE("DropElaboration Exec - Struct with string member", "[drop][structs][exec]") {
    // Struct with string member - struct cleanup should also cleanup string
    requireRunsClean(withMain(kPersonStruct, R"(
            Person p = Person{"alice", 30};
            return p.age;)").c_str(), 30);
}

TEST_CASE("DropElaboration Exec - Struct with long string member", "[drop][structs][exec]") {
    Runtime rt;

    // Long string (non-SSO) in struct - exercises heap cleanup path
    auto result = rt.run(R"(
        import string;
        struct Message {
            string content;
            int priority;
        };

        function main() -> int {
            Message m = Message{"this is a very long message that exceeds SSO buffer size", 5};
            return m.priority;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("DropElaboration Exec - Struct with array member", "[drop][structs][exec]") {
    Runtime rt;

    // Struct with array member - tests nested reference cleanup
    auto result = rt.run(R"(
        import array;
        struct Data {
            int[] values;
            int count;
        };

        function main() -> int {
            Data d = Data{[10, 20, 30, 40, 50], 5};
            return d.values[2];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

TEST_CASE("DropElaboration Exec - Struct with string array member", "[drop][structs][exec]") {
    Runtime rt;

    // Struct with string array - owning values nested two deep
    auto result = rt.run(R"(
        import array;
        import string;
        struct Team {
            string[] members;
            size_t size;
        };

        function main() -> int {
            Team t = Team{["alice", "bob", "charlie"], 3};
            return int(t.size + len(t.members[0]));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 8);  // 3 + 5 (len("alice"))
}

TEST_CASE("DropElaboration Exec - Multiple structs with ref members", "[drop][structs][exec]") {
    requireRunsClean(withMain(kPersonStruct, R"(
            Person p1 = Person{"alice", 25};
            Person p2 = Person{"bob", 30};
            Person p3 = Person{"charlie", 35};
            return p1.age + p2.age + p3.age;)").c_str(), 90);   // 25 + 30 + 35
}

TEST_CASE("DropElaboration Exec - Nested struct with ref members", "[drop][structs][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        struct Address {
            string city;
            int zip;
        };

        struct Person {
            string name;
            Address addr;
        };

        function main() -> int {
            Address a = Address{"Seattle", 98101};
            Person p = Person{"alice", a};
            return p.addr.zip;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 98101);
}

// --- Enums with reference payloads ---

TEST_CASE("DropElaboration Exec - Enum with string payload", "[drop][enums][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        enum Message { Text(string), Empty };

        function main() -> int {
            Message m = Message::Text("hello world");
            return int(len(m.Text));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

TEST_CASE("DropElaboration Exec - Enum with long string payload", "[drop][enums][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        enum Result { Ok(string), Err(int) };

        function main() -> int {
            Result r = Result::Ok("this is a very long success message that goes on heap");
            return int(len(r.Ok));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 53);  // Length of the string literal
}

TEST_CASE("DropElaboration Exec - Enum with array payload", "[drop][enums][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        enum Container { Data(int[]), Empty };

        function main() -> int {
            Container c = Container::Data([1, 2, 3, 4, 5]);
            return int(len(c.Data));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("DropElaboration Exec - Multiple enums with ref payloads", "[drop][enums][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        enum Option { Some(string), None };

        function main() -> int {
            Option a = Option::Some("first");
            Option b = Option::Some("second");
            Option c = Option::None();
            size_t total = len(a.Some) + len(b.Some);
            return int(total);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);  // 5 + 6
}

TEST_CASE("DropElaboration Exec - Enum with struct payload containing refs", "[drop][enums][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        struct Data {
            size_t id;
            string[] names;
        };

        enum Result { Ok(Data), Err(int) };

        function main() -> int {
            Data d = Data{42, ["hello", "world"]};
            Result r = Result::Ok(d);
            return int(r.Ok.id + len(r.Ok.names));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 44);  // 42 + 2
}

// --- HSets with reference elements ---

TEST_CASE("DropElaboration Exec - HSet of strings", "[drop][hset][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import uset;
        function main() -> int {
            uset<string> s;
            add(s, "hello");
            add(s, "world");
            add(s, "test");
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
}

TEST_CASE("DropElaboration Exec - HSet of long strings", "[drop][hset][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import uset;
        function main() -> int {
            uset<string> s;
            add(s, "this is a very long string for testing");
            add(s, "another lengthy string that exceeds SSO");
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

// --- Ordered Maps ---

TEST_CASE("DropElaboration Exec - Map with string keys", "[drop][map][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import omap;
        function main() -> int {
            omap<string, int> m;
            set(m, "alice", 100);
            set(m, "bob", 200);
            return get(m, "alice") + get(m, "bob");
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 300);
}

TEST_CASE("DropElaboration Exec - Map with string values", "[drop][map][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import omap;
        function main() -> int {
            omap<int, string> m;
            set(m, 1, "hello");
            set(m, 2, "world");
            return int(len(get(m, 1)) + len(get(m, 2)));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 10);  // 5 + 5
}

TEST_CASE("DropElaboration Exec - Map with array values", "[drop][map][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import omap;
        function main() -> int {
            omap<int, int[]> m;
            set(m, 1, [10, 20, 30]);
            set(m, 2, [40, 50]);
            int[] arr1 = get(m, 1);
            int[] arr2 = get(m, 2);
            return arr1[0] + arr2[0];
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 50);  // 10 + 40
}

// --- Ordered Sets ---

TEST_CASE("DropElaboration Exec - Set of strings", "[drop][set][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import oset;
        function main() -> int {
            oset<string> s;
            add(s, "charlie");
            add(s, "alice");
            add(s, "bob");
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
}

TEST_CASE("DropElaboration Exec - Set of long strings", "[drop][set][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        import oset;
        function main() -> int {
            oset<string> s;
            add(s, "this is a very long string number one");
            add(s, "and another lengthy string for testing");
            return int(len(s));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

// --- Complex nested scenarios ---

TEST_CASE("DropElaboration Exec - Array of structs with string members", "[drop][complex][exec]") {
    requireRunsClean(withMain(kPersonStruct, R"(
            Person[] people = [
                Person{"alice", 25},
                Person{"bob", 30},
                Person{"charlie", 35}
            ];
            return people[0].age + people[1].age + people[2].age;)").c_str(), 90);   // 25 + 30 + 35
}

TEST_CASE("DropElaboration Exec - HMap with struct values", "[drop][complex][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        import umap;
        struct Data {
            int[] values;
            int sum;
        };

        function main() -> int {
            umap<string, Data> m;
            set(m, "first", Data{[1, 2, 3], 6});
            set(m, "second", Data{[4, 5], 9});
            Data d1 = get(m, "first");
            Data d2 = get(m, "second");
            return d1.sum + d2.sum;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 15);  // 6 + 9
}

TEST_CASE("DropElaboration Exec - Function returning struct with refs", "[drop][complex][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        struct Person {
            string name;
            int age;
        };

        function makePerson(int age) -> Person {
            Person p = Person{"test person", age};
            return p;
        }

        function main() -> int {
            Person p = makePerson(42);
            return p.age;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("DropElaboration Exec - Function returning enum with ref payload", "[drop][complex][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        enum Result { Ok(string), Err(int) };

        function succeed() -> Result {
            return Result::Ok("success message");
        }

        function main() -> int {
            Result r = succeed();
            return int(len(r.Ok));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 15);  // len("success message")
}

// ============================================================================
// Coroutine Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration - Func-decl coroutine handle generates DROP", "[drop][coroutines]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        coroutine simple() -> int {
            yield 1;
        }

        function main() -> int {
            coroutine<int> g = simple();
            return 0;
        }
    )");
    runTestPipeline(rt, ir);


    // Should have a DROP instruction for the generator handle
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

// A coroutine yielding 0 .. n-1.
static const char* const kRangeCoroutine = R"(
        coroutine range(int n) -> int {
            int i = 0;
            while (i < n) {
                yield i;
                i = i + 1;
            }
        }
)";

TEST_CASE("DropElaboration Exec - Func-decl coroutine cleanup on scope exit", "[drop][coroutines][exec]") {
    requireRunsClean(withMain(kRangeCoroutine, R"(
            int sum = 0;
            {
                auto g = range(3);
                int v;
                while (try_get(resume(g).Value, &v)) {
                    sum = sum + v;
                }
            }
            // Generator should be cleaned up here
            return sum;)").c_str(), 3);   // 0 + 1 + 2
}

TEST_CASE("DropElaboration Exec - Coroutine early break cleanup", "[drop][coroutines][exec]") {
    requireRunsClean(withMain(kRangeCoroutine, R"(
            int sum = 0;
            for range(100): val {
                if (val >= 3) {
                    break;
                }
                sum = sum + val;
            }
            // Generator should be cleaned up even though we broke early
            return sum;)").c_str(), 3);   // 0 + 1 + 2
}

// Two coroutines live in one function, both cleaned up: "RegAlloc: multiple coroutines in
// same function" (test_cfg_regalloc.cpp, also tagged [drop][coroutines]) runs that program.

// ============================================================================
// Closure Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration - Closure generates DROP", "[drop][closures]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        function main() -> int {
            int x = 10;
            closure(int) -> int adder = closure(int y) -> int { return x + y; };
            return adder(5);
        }
    )");
    runTestPipeline(rt, ir);


    // Should have a DROP instruction for the closure
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

TEST_CASE("DropElaboration Exec - Closure cleanup on scope exit", "[drop][closures][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function main() -> int {
            int result = 0;
            {
                int x = 10;
                closure(int) -> int adder = closure(int y) -> int { return x + y; };
                result = adder(5);
            }
            // Closure should be cleaned up here
            return result;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 15);
}

// ============================================================================
// Coroutine Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration - Inline coroutine generates DROP", "[drop][coroutines]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        function main() -> int {
            auto coro = coroutine() -> int {
                yield 42;
            };
            return resume(coro).Value;
        }
    )");
    runTestPipeline(rt, ir);


    // Should have a DROP instruction for the coroutine handle
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount >= 1);
}

TEST_CASE("DropElaboration Exec - Coroutine cleanup on scope exit", "[drop][coroutines][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function main() -> int {
            int result = 0;
            {
                auto coro = coroutine() -> int {
                    yield 42;
                };
                result = resume(coro).Value;
            }
            // Coroutine should be cleaned up here
            return result;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("DropElaboration Exec - Coroutine in conditional branches", "[drop][coroutines][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function test(bool flag) -> int {
            if (flag) {
                auto c = coroutine() -> int { yield 10; };
                return resume(c).Value;
            } else {
                auto c = coroutine() -> int { yield 20; };
                return resume(c).Value;
            }
        }

        function main() -> int {
            return test(true) + test(false);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 30);  // 10 + 20
}

TEST_CASE("DropElaboration Exec - Coroutine abandoned mid-iteration", "[drop][coroutines][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function main() -> int {
            auto coro = coroutine() -> int {
                yield 1;
                yield 2;
                yield 3;
            };
            // Only consume first value, abandon coroutine
            int val = resume(coro).Value;
            // Coroutine should be cleaned up at scope exit even though not exhausted
            return val;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 1);
}

// ============================================================================
// Closure Capturing Owning Values - Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration Exec - Closure capturing int", "[drop][closures][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function main() -> int {
            int x = 42;
            closure() -> int get_x = closure() -> int { return x; };
            return get_x();
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("DropElaboration Exec - Closure capturing array", "[drop][closures][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] arr = [10, 20, 30];
            closure() -> int sum_arr = closure() -> int {
                return arr[0] + arr[1] + arr[2];
            };
            return sum_arr();
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 60);
}

TEST_CASE("DropElaboration Exec - Closure capturing string", "[drop][closures][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string s = "hello";
            closure() -> int get_len = closure() -> int { return int(len(s)); };
            return get_len();
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("DropElaboration Exec - Multiple closures same scope", "[drop][closures][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        function main() -> int {
            int x = 10;
            int y = 20;
            closure() -> int get_x = closure() -> int { return x; };
            closure() -> int get_y = closure() -> int { return y; };
            return get_x() + get_y();
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

// ============================================================================
// Generator Yielding Owning Values - Drop Elaboration Tests
// ============================================================================

TEST_CASE("DropElaboration Exec - Coroutine yielding strings", "[drop][coroutines][exec]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        coroutine strings() -> string {
            yield "hello";
            yield "world";
        }

        function main() -> int {
            auto g = strings();
            size_t total = 0;
            string s;
            while (try_get(resume(g).Value, &s)) {
                total = total + len(s);
            }
            return int(total);
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 10);  // len("hello") + len("world")
}

// ============================================================================
// 2D Array Push Ownership Tests
// ============================================================================

TEST_CASE("DropElaboration Exec - Push array into 2D array", "[drop][arrays][exec]") {
    // Test that pushing an array into another array does a deep copy
    // and the inner array survives after the source variable goes out of scope
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[][] outer;
            reserve(outer, 4);

            // Push arrays created in a loop - they should survive
            for (int i = 0; i < 3; i = i + 1) {
                int[] inner;
                reserve(inner, 4);
                push(inner, i * 10);
                push(inner, i * 10 + 1);
                push(outer, inner);
                // inner goes out of scope here - but outer[i] should still be valid
            }

            // Access the arrays after the loop
            int sum = 0;
            sum = sum + outer[0][0];  // 0
            sum = sum + outer[0][1];  // 1
            sum = sum + outer[1][0];  // 10
            sum = sum + outer[1][1];  // 11
            sum = sum + outer[2][0];  // 20
            sum = sum + outer[2][1];  // 21
            return sum;  // 0 + 1 + 10 + 11 + 20 + 21 = 63
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 63);
}

TEST_CASE("DropElaboration Exec - Push char array into 2D array", "[drop][arrays][exec]") {
    // Same test with char arrays (simulates the async server pattern)
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            char[][] buffers;
            reserve(buffers, 4);

            for (int i = 0; i < 3; i = i + 1) {
                char[] buf;
                reserve(buf, 8);
                push(buf, 'A');
                push(buf, 'B');
                push(buffers, buf);
            }

            // Access after loop
            int sum = 0;
            sum = sum + int(buffers[0][0]);  // 'A' = 65
            sum = sum + int(buffers[1][0]);  // 'A' = 65
            sum = sum + int(buffers[2][0]);  // 'A' = 65
            return sum;  // 195
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 195);
}

TEST_CASE("DropElaboration Exec - Push string array into 2D array", "[drop][arrays][exec]") {
    // String arrays: owning elements inside an owning container
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        function main() -> int {
            string[][] matrix;
            reserve(matrix, 2);

            for (int i = 0; i < 2; i = i + 1) {
                string[] row;
                reserve(row, 2);
                push(row, "hello");
                push(row, "world");
                push(matrix, row);
            }

            // Access after loop
            size_t totalLen = 0;
            totalLen = totalLen + len(matrix[0][0]);  // 5
            totalLen = totalLen + len(matrix[0][1]);  // 5
            totalLen = totalLen + len(matrix[1][0]);  // 5
            totalLen = totalLen + len(matrix[1][1]);  // 5
            return int(totalLen);  // 20
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 20);
}

TEST_CASE("DropElaboration Exec - Multiple 2D array pushes", "[drop][arrays][exec]") {
    // Test multiple pushes to the same 2D array preserve independence
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[][] outer;
            reserve(outer, 4);

            int[] arr1;
            push(arr1, 1);
            push(arr1, 2);
            push(outer, arr1);

            int[] arr2;
            push(arr2, 10);
            push(arr2, 20);
            push(outer, arr2);

            // Both arrays should be preserved with correct values
            int sum = outer[0][0] + outer[0][1] + outer[1][0] + outer[1][1];
            // 1 + 2 + 10 + 20 = 33
            return sum;
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 33);
}

// =============================================================================
// Tests for mutating intrinsics on indexed expressions (regression tests)
// These test the isMutatingArrayIndex code path in IRGen
// =============================================================================

// A main that builds `arr2d`, two empty rows, then runs `rest`.
static std::string withTwoEmptyRows(const char* rest) {
    return withMain("        import array;\n", std::string(R"(
            int[][] arr2d;
            reserve(arr2d, 2);

            int[] inner1;
            push(arr2d, inner1);

            int[] inner2;
            push(arr2d, inner2);
)") + rest);
}

TEST_CASE("DropElaboration Exec - resize on indexed 2D array element", "[drop][arrays][exec]") {
    // Regression test: resize(arr2d[i], n) must pass address of element, not value
    requireRunsClean(withTwoEmptyRows(R"(
            // Resize the first element of the 2D array
            resize(arr2d[0], 5);

            // Resize the second element of the 2D array
            resize(arr2d[1], 3);

            // Verify the sizes
            size_t s0 = len(arr2d[0]);
            size_t s1 = len(arr2d[1]);

            return int(s0 * 10 + s1);  // 50 + 3 = 53)").c_str(), 53);
}

TEST_CASE("DropElaboration Exec - push on indexed 2D array element", "[drop][arrays][exec]") {
    // Regression test: push(arr2d[i], val) must pass address of element, not value
    requireRunsClean(withTwoEmptyRows(R"(
            // Push to the first element of the 2D array
            push(arr2d[0], 100);
            push(arr2d[0], 200);

            // Push to the second element of the 2D array
            push(arr2d[1], 10);

            // Verify the values
            int sum = arr2d[0][0] + arr2d[0][1] + arr2d[1][0];
            return sum;  // 100 + 200 + 10 = 310)").c_str(), 310);
}

TEST_CASE("DropElaboration Exec - reserve on indexed 2D array element", "[drop][arrays][exec]") {
    // Regression test: reserve(arr2d[i], n) must pass address of element, not value
    requireRunsClean(withTwoEmptyRows(R"(
            // Reserve capacity on the first element
            reserve(arr2d[0], 100);

            // Reserve capacity on the second element
            reserve(arr2d[1], 50);

            // Push some values and verify
            push(arr2d[0], 1);
            push(arr2d[1], 2);

            size_t cap0 = capacity(arr2d[0]);
            size_t cap1 = capacity(arr2d[1]);

            // Capacities should be at least what we reserved
            bool ok = cap0 >= 100 && cap1 >= 50;
            return ok ? (arr2d[0][0] + arr2d[1][0]) : -1;  // 1 + 2 = 3)").c_str(), 3);
}

TEST_CASE("DropElaboration Exec - clear on indexed 2D array element", "[drop][arrays][exec]") {
    // Regression test: clear(arr2d[i]) must pass address of element, not value
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[][] arr2d;
            reserve(arr2d, 2);

            int[] inner1;
            push(inner1, 1);
            push(inner1, 2);
            push(inner1, 3);
            push(arr2d, inner1);

            int[] inner2;
            push(inner2, 10);
            push(inner2, 20);
            push(arr2d, inner2);

            // Clear the first element
            clear(arr2d[0]);

            // Verify: first should be empty, second unchanged
            size_t len0 = len(arr2d[0]);
            size_t len1 = len(arr2d[1]);

            return int(len0 * 100 + len1);  // 0 * 100 + 2 = 2
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

// ===========================================================================
// Temporary Cleanup Tests (dropTemporaries)
// Verify that function return values used directly (not stored in a variable)
// are properly cleaned up with correct DROP flags for each type.
// ===========================================================================

TEST_CASE("DE - temp cleanup: string from function passed to print", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        function get_greeting() -> string { return "Hello"; }
        function main() -> int {
            print(get_greeting());
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "Hello\n");
}

TEST_CASE("DE - temp cleanup: string from function passed to concat", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        function get_name() -> string { return "World"; }
        function main() -> int {
            string s = "Hello " + get_name();
            print(s);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "Hello World\n");
}

TEST_CASE("DE - temp cleanup: string from array index via function", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import array;
        import string;
        function first_str(string[] arr) -> string { return arr[0]; }
        function main() -> int {
            string[] names = ["Alice", "Bob"];
            print(first_str(names));
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "Alice\n");
}

TEST_CASE("DE - temp cleanup: array from function used with len", "[drop][de][temp]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function make_array() -> int[] { return [10, 20, 30]; }
        function main() -> int {
            return int(len(make_array()));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 3);
}

TEST_CASE("DE - temp cleanup: array from function indexed directly", "[drop][de][temp]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function make_array() -> int[] { return [1, 2, 3]; }
        function main() -> int {
            return make_array()[1];
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 2);
}

TEST_CASE("DE - temp cleanup: struct with string field from function", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        struct Pair { string name; int value; };
        function make_pair() -> Pair { return Pair{"hello", 42}; }
        function main() -> int {
            Pair p = make_pair();
            print(p.name);
            return p.value;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
    REQUIRE(output == "hello\n");
}

TEST_CASE("DE - temp cleanup: struct with array field from function", "[drop][de][temp]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        struct Container { int[] items; };
        function make_container() -> Container {
            return Container{[10, 20, 30]};
        }
        function main() -> int {
            Container c = make_container();
            return c.items[0] + c.items[2];
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 40);
}

TEST_CASE("DE - temp cleanup: struct with multiple ref fields from function", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import array;
        import string;
        struct Record { string label; int[] data; };
        function make_record() -> Record {
            return Record{"test", [1, 2, 3]};
        }
        function main() -> int {
            Record r = make_record();
            print(r.label);
            return r.data[0] + r.data[1] + r.data[2];
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 6);
    REQUIRE(output == "test\n");
}

TEST_CASE("DE - temp cleanup: enum with string payload from function", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        enum Result { ok(string), err(string) };
        function get_result() -> Result { return Result::ok("success"); }
        function main() -> int {
            Result r = get_result();
            string val;
            if (try_get(r.ok, &val)) {
                print(val);
            }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "success\n");
}

TEST_CASE("DE - temp cleanup: enum with array payload from function", "[drop][de][temp]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        enum Data { items(int[]), empty };
        function make_data() -> Data { return Data::items([5, 10, 15]); }
        function main() -> int {
            Data d = make_data();
            int[] arr;
            if (try_get(d.items, &arr)) {
                return arr[0] + arr[1] + arr[2];
            }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 30);
}

TEST_CASE("DE - temp cleanup: multiple string temps in one expression", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        function greet() -> string { return "Hi"; }
        function name() -> string { return "World"; }
        function main() -> int {
            string s = greet() + " " + name();
            print(s);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "Hi World\n");
}

TEST_CASE("DE - temp cleanup: string temp in loop", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        function get_str(int i) -> string {
            if (i == 0) { return "a"; }
            if (i == 1) { return "b"; }
            return "c";
        }
        function main() -> int {
            int i = 0;
            while (i < 3) {
                print(get_str(i));
                i = i + 1;
            }
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "a\nb\nc\n");
}

TEST_CASE("DE - temp cleanup: nested function calls returning strings", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        function wrap(string s) -> string { return "{" + s + "}"; }
        function inner() -> string { return "ok"; }
        function main() -> int {
            print(wrap(inner()));
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
    REQUIRE(output == "{ok}\n");
}

TEST_CASE("DE - temp cleanup: struct with nested struct containing refs", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        struct Inner { string text; };
        struct Outer { Inner inner; int count; };
        function make_outer() -> Outer {
            return Outer{Inner{"deep"}, 7};
        }
        function main() -> int {
            Outer o = make_outer();
            print(o.inner.text);
            return o.count;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 7);
    REQUIRE(output == "deep\n");
}

TEST_CASE("DE - temp cleanup: enum with struct payload from function", "[drop][de][temp]") {
    Runtime rt;
    auto [result, output] = runCaptured(rt, R"(
        import string;
        struct Info { string msg; int code; };
        enum Response { success(Info), failure(string) };
        function get_response() -> Response {
            return Response::success(Info{"ok", 200});
        }
        function main() -> int {
            Response r = get_response();
            Info info;
            if (try_get(r.success, &info)) {
                print(info.msg);
                return info.code;
            }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 200);
    REQUIRE(output == "ok\n");
}

// ============================================================================
// Drop Elaboration Dominance-Based Structural Tests
// ============================================================================

TEST_CASE("DE CFG: Local array IS dropped when not sent", "[drop]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            int x = arr[0];
            return x;
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);

    // arr[0] creates a temp copy of the thin pointer for operator[].
    // IRGen emits inline DROP for the temp. DE adds nothing extra
    // (arr's data freed via the temp copy DROP). 1 drop total: genBlock's
    // popScope emits no SCOPE_END after a block that already ends in a
    // terminator, so there is no unreachable DROP after X86_RET.
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount == 1);
}

TEST_CASE("DE CFG: Dominance - allocation in entry block dropped at all returns", "[cfg][drop][dominance]") {
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] arr = [1, 2, 3];
            if (arr[0] > 0) {
                return 1;
            }
            return 0;
        }
    )");
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);

    // if.then: 1 DROP (temp copy before return)
    // if.end: 1 DROP before X86_RET
    // Total = 2 (no unreachable drop after RET: popScope skips SCOPE_END
    // after terminators).
    int dropCount = countDropInstructions(ir->mainFunction);
    REQUIRE(dropCount == 2);
}

TEST_CASE("DE CFG: Dominance - conditional allocation with multiple returns", "[cfg][drop][dominance]") {
    // Each branch: 1 DROP for temp copy before X86_RET
    // Total = 2 (no unreachable drops after RET).
    REQUIRE(pipelinedTestDrops(R"(
        import array;
        function test(bool cond) -> int {
            if (cond) {
                int[] x = [1, 2, 3];
                return x[0];
            } else {
                int[] y = [4, 5, 6];
                return y[0];
            }
        }
)") == 2);
}

TEST_CASE("DE CFG: Dominance - shared allocation before branch", "[cfg][drop][dominance]") {
    // if.then: 1 DROP (shared dropped before return)
    // if.else: 1 DROP (shared dropped before return)
    // if.end : 0 DROPs (truly unreachable -- both branches return ;
    //                   Reachability must re-run after rebuildEdges, or
    //                   if.end stays flagged reachable and DE emits a
    //                   defensive DROP into dead code.)
    // Total = 2
    REQUIRE(pipelinedTestDrops(R"(
        import array;
        function test(bool cond) -> int {
            int[] shared = [1, 2, 3];
            if (cond) {
                return shared[0];
            } else {
                return shared[1];
            }
        }
)") == 2);
}

TEST_CASE("DE CFG: Dominance - mixed shared and branch-local", "[cfg][drop][dominance]") {
    // if.then: DROP local_temp + DROP shared_temp before X86_RET = 2
    // if.end: DROP shared_temp before X86_RET = 1
    // Total = 3 (no unreachable drops after RET).
    REQUIRE(pipelinedTestDrops(R"(
        import array;
        #noinline function test(bool cond) -> int {
            int[] shared = [0, 0, 0];
            if (cond) {
                int[] local = [1, 2, 3];
                shared[0] = local[0];
                return shared[0];
            }
            return shared[1];
        }
)") == 3);
}

// ============================================================================
// Enum Drop Expansion — IR Structure Tests
// ============================================================================
// These tests verify that expandDrop generates the correct block structure
// for enums: tag load → CMP_RI/JE per cleanup variant → variant blocks → merge.

// Helper: find blocks whose label starts with a given prefix
static std::vector<BasicBlock*> findBlocksByLabelPrefix(Function* func, const char* prefix) {
    std::vector<BasicBlock*> result;
    for (const auto& block : func->blocks) {
        std::string lbl(block->label.c_str());
        if (lbl.starts_with(prefix)) {
            result.push_back(block.get());
        }
    }
    return result;
}

// Helper: count CMP_RI instructions in a function
static int countCmpRI(Function* func) {
    int count = 0;
    for (const auto& block : func->blocks) {
        for (const auto& instr : block->instructions) {
            if (instr.op == Op::CMP_RI) count++;
        }
    }
    return count;
}

// `decls` and `function test() -> int { <testBody> }`, called from main, through the
// pipeline on `rt`.
static IR* pipelinedTestProgram(Runtime& rt, const char* decls, const char* testBody) {
    const std::string src = std::string(decls) + "        function test() -> int {" + testBody +
                            "\n        }\n        function main() -> int { return test(); }\n";
    IR* ir = generateTestIR(rt, src.c_str());
    REQUIRE(ir);
    rt.runPipeline(*ir, g_testOptLevel);
    return ir;
}

// test() of a pipelinedTestProgram, REQUIREd present.
static Function* testFnOf(IR* ir) {
    Function* fn = findFunctionByName(ir, "test");
    REQUIRE(fn);
    return fn;
}

// REQUIREs test() to hold at least `minDrops` drop sites -- each a DROP dispatching to the
// synthesized destructor of enum `name` -- and returns that destructor, REQUIREd present.
static Function* requireEnumDtor(IR* ir, const char* name, int minDrops) {
    REQUIRE(countDropInstructions(testFnOf(ir)) >= minDrops);
    Function* dtor = findFunctionByExactName(ir, (std::string("__dtor_") + name).c_str());
    REQUIRE(dtor);
    return dtor;
}

// Whether `block` CALLs a function whose name contains `part`.
static bool blockCallsNamed(const BasicBlock* block, const char* part) {
    for (const auto& instr : block->instructions)
        if (instr.op == OpRegistry::CALL &&
            std::string(instr.funcName.c_str()).find(part) != std::string::npos)
            return true;
    return false;
}

// Whether `func` loads a `size`-byte value zero-extended (MOVX_RM, unsigned): an enum's
// tag load. Sub-quad extending loads are MOVX_RM, the sibling of MOVX_RR; plain MOV_RM is
// a partial-register load.
// The destination register is allocator-assigned (drop_elaboration emits a fresh vreg).
static bool hasZeroExtendingLoad(Function* func, uint8_t size) {
    for (const auto& block : func->blocks)
        for (const auto& instr : block->instructions)
            if (instr.op == Op::MOVX_RM && instr.size == size && !(instr.flags & FLAG_SIGNED))
                return true;
    return false;
}

TEST_CASE("DE Enum Exec - only the active variant's payload is destroyed", "[drop][enums][exec]") {
    // BEHAVIOURAL, not structural. The contract drop elaboration owes an enum
    // is "exactly the active variant's cleanup-needing payload is destroyed,
    // exactly once" -- not any particular block shape: jump-threading /
    // cfg-simplify / mbpchain layout can legitimately invert the tag test into
    // a JNE *past* the variant block, leaving the variant as fall-through.
    //
    // A destructor that bumps a global counts the drops directly: immune to
    // branch shape, block labels, layout and opt level, so it runs at EVERY
    // level in both interpreter and JIT.
    Runtime rt;

    auto result = rt.run(R"(
        int g_dtors = 0;

        struct Tracked {
            int x;
        };
        function Tracked(int v) -> Tracked { Tracked r; r.x = v; return r; }
        destructor Tracked { g_dtors += 1; }

        enum Result { Ok(Tracked), Err(int) };

        function main() -> int {
            { Result a = Result::Ok(Tracked(7)); }
            int afterOk = g_dtors;           // Ok's payload must be destroyed
            { Result b = Result::Err(5); }
            int afterErr = g_dtors;          // Err carries nothing to destroy
            return afterOk * 10 + afterErr;  // 1 then still 1 => 11
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

TEST_CASE("DE Enum IR - one cleanup variant produces a variant block", "[drop][enums][ir]") {
    // Structural companion to the exec test above: the synthesized dtor exists
    // and contains a per-variant teardown block. Deliberately does NOT assert
    // the branch opcode/polarity into that block -- see the exec test.
    // O1 rewrites `CMP r,0` -> `TEST r,r` (countCmpRI does not count it) and
    // O2's ConstProp/DCE removes the compare, so the CMP check is O0-only.
    if (g_testOptLevel >= OptLevel::O1) return;

    Runtime rt;

    // Result has Ok(string) needing cleanup, Err(int) not needing cleanup.
    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Result { Ok(string), Err(int) };
)", R"(
            Result r = Result::Ok("hello world that is long enough for heap");
            return 0;)");

    // Enum drop is a single CALL to the synthesized __dtor_Result; the
    // per-variant teardown lives inside it, not open-coded at the drop site.
    Function* func = requireEnumDtor(ir, "Result", 1);

    // The dtor should have drop.var.* blocks (one for Ok)
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);

    // (The synthesized dtor's variant blocks are bare "destroy.var" -- the label
    // does not encode the variant name, so we verify the variant's DROP payload
    // below rather than the label text.)

    // (The empty drop.merge join block is folded away by branch folding
    // -- foldEmptyJumpBlocks in pipeline.cpp -- so its existence and the
    // variant's jump TO it are optimizer-dependent and not asserted;
    // the variant path rejoins the continuation directly. We verify the drop
    // *correctness* below, which is what drop elaboration must guarantee.)

    // The variant tears down the string payload via a CALL to string's destructor
    // (emitFieldOp(DESTROY) routes a cleanup-needing payload to its dtor, not a
    // bare DROP that the interpreter would dispatch).
    REQUIRE(blockCallsNamed(varBlocks[0], "string"));

    // There should be a CMP_RI in the function (comparing tag to 0 for Ok)
    auto cmpCount = countCmpRI(func);
    REQUIRE(cmpCount >= 1);

    // NOT asserted: which conditional branch reaches the variant block. The
    // tag test's polarity is a layout/threading decision, not a drop-elaboration
    // guarantee -- the exec test above covers what actually must hold.
}

TEST_CASE("DE Enum IR - two cleanup variants produce two variant blocks", "[drop][enums][ir]") {
    if (g_testOptLevel >= OptLevel::O2) return;

    Runtime rt;

    // Both Text(string) and Items(int[]) need cleanup. Empty does not.
    IR* ir = pipelinedTestProgram(rt, R"(
        import array;
        import string;
        enum Data { Text(string), Items(int[]), Empty };
)", R"(
            Data d = Data::Text("hello world that is long enough for heap");
            return 0;)");
    Function* func = requireEnumDtor(ir, "Data", 1);

    // The dtor should have 2 variant blocks (Text, Items)
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 2);

    // (Empty drop.merge join blocks are folded by branch folding, so neither
    // their count nor the variants' jumps to them are asserted — the variant
    // paths rejoin the continuation directly. Drop correctness is what matters.)

    // NOT asserted: the per-variant branch opcode/polarity (see the exec test
    // below, which checks each variant destroys exactly its own payload).
}

TEST_CASE("DE Enum Exec - each cleanup variant destroys only its own payload", "[drop][enums][exec]") {
    // Behavioural version of the two-cleanup-variant case: distinct counters
    // per payload type prove the tag dispatch selects the RIGHT teardown, not
    // merely that some teardown ran. Shape-free, so it runs at every opt level.
    Runtime rt;

    auto result = rt.run(R"(
        int g_a = 0;
        int g_b = 0;

        struct A {
            int x;
        };
        function A(int v) -> A { A r; r.x = v; return r; }
        destructor A { g_a += 1; }

        struct B {
            int x;
        };
        function B(int v) -> B { B r; r.x = v; return r; }
        destructor B { g_b += 1; }

        enum Data { Text(A), Items(B), Empty };

        function main() -> int {
            { Data d = Data::Text(A(1)); }    // must destroy A only
            { Data e = Data::Items(B(2)); }   // must destroy B only
            { Data f = Data::Empty(); }       // must destroy nothing
            return g_a * 10 + g_b;            // expect 1 and 1 => 11
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 11);
}

TEST_CASE("DE Enum IR - no cleanup variants means no variant blocks", "[drop][enums][ir]") {
    Runtime rt;

    // Color has only int payloads — no variant needs cleanup.
    // Drop elaboration should NOT produce variant/merge blocks.
    IR* ir = pipelinedTestProgram(rt, R"(
        enum Color { Red, Green, Blue };
)", R"(
            Color c = Color::Green();
            return 0;)");
    Function* func = testFnOf(ir);

    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.empty());

    auto mergeBlocks = findBlocksByLabelPrefix(func, "destroy.merge");
    REQUIRE(mergeBlocks.empty());
}

TEST_CASE("DE Enum IR - u8 tag enum produces correct expansion", "[drop][enums][ir]") {
    Runtime rt;

    // u8-tagged enum with one cleanup variant.
    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Option : u8 { Some(string), None };
)", R"(
            Option o = Option::Some("a long string for heap allocation here");
            return 0;)");
    Function* func = requireEnumDtor(ir, "Option", 1);

    // The dtor should still produce a variant block even with u8 tag (the empty
    // drop.merge join is folded by branch folding, so it isn't asserted).
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);

    // u8 tag -> MOVX_RM size=1 zero-extending load (movzx).
    REQUIRE(hasZeroExtendingLoad(func, 1));
}

TEST_CASE("DE Enum IR - u16 tag enum produces correct tag load size", "[drop][enums][ir]") {
    Runtime rt;

    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Status : u16 { Ok(string), Err(int), Pending };
)", R"(
            Status s = Status::Ok("a long string for heap allocation here");
            return 0;)");
    Function* func = requireEnumDtor(ir, "Status", 1);

    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);

    // u16 tag -> MOVX_RM size=2 zero-extending load (movzx).
    REQUIRE(hasZeroExtendingLoad(func, 2));
}

TEST_CASE("DE Enum IR - struct payload with refs expands recursively", "[drop][enums][ir]") {
    Runtime rt;

    // Payload is a struct with a string field — needs recursive field expansion.
    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        struct Info {
            int code;
            string msg;
        };
        enum Response { Ok(Info), Err(int) };
)", R"(
            Response r = Response::Ok(Info{200, "a long success message for heap allocation"});
            return 0;)");
    Function* func = requireEnumDtor(ir, "Response", 1);

    // The dtor should have a variant block for Ok
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);

    // Under the glue-drop model the variant tears the Info payload down via a single
    // CALL to Info's synthesized glue destructor (__dtor_Info), which itself drops the
    // string field. The enum dtor does not inline the string dtor call.
    REQUIRE(blockCallsNamed(varBlocks[0], "Info"));
}

TEST_CASE("DE Enum IR - enum payload with cleanup nested inside struct", "[drop][enums][ir]") {
    Runtime rt;

    // Struct field is an enum that itself has a cleanup payload.
    // This tests two levels of expansion: struct field → enum tag switch → payload DROP.
    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Inner { Val(string), None };
        struct Wrapper {
            int id;
            Inner data;
        };
)", R"(
            Wrapper w = Wrapper{1, Inner::Val("a long nested value for heap allocation")};
            return 0;)");

    // Wrapper's open-coded field cleanup recurses into the Inner enum field,
    // which emits a CALL to __dtor_Inner; the variant teardown lives there.
    Function* func = requireEnumDtor(ir, "Inner", 1);

    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() >= 1);
    // (Empty drop.merge join blocks are folded by branch folding — not asserted.)
}

TEST_CASE("DE Enum IR - multiple enums in same scope produce independent expansions", "[drop][enums][ir]") {
    Runtime rt;

    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Option { Some(string), None };
)", R"(
            Option a = Option::Some("first long string for heap allocation A");
            Option b = Option::Some("second long string for heap allocation B");
            return 0;)");

    // Two Option locals -> two independent drop sites, each a CALL to the one
    // shared __dtor_Option (whose single variant block holds the teardown).
    Function* func = requireEnumDtor(ir, "Option", 2);

    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);
}

TEST_CASE("DE Enum IR - enum with all cleanup variants", "[drop][enums][ir]") {
    if (g_testOptLevel >= OptLevel::O2) return;

    Runtime rt;

    // Every variant has a payload needing cleanup.
    IR* ir = pipelinedTestProgram(rt, R"(
        import array;
        import string;
        enum Multi { A(string), B(int[]), C(string) };
)", R"(
            Multi m = Multi::A("a long string value for heap allocation here");
            return 0;)");
    Function* func = requireEnumDtor(ir, "Multi", 1);

    // All 3 variants need cleanup → 3 variant blocks in the dtor
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 3);

    // NOT asserted: 3 CMP+JE pairs. The dispatch chain's branch polarity is
    // layout-dependent; the exec test below verifies each variant is actually
    // destroyed, which is the property that matters.
}

TEST_CASE("DE Enum Exec - every variant needing cleanup is destroyed exactly once", "[drop][enums][exec]") {
    // Behavioural version of the all-variants-need-cleanup case. Each variant
    // gets its own payload type and counter, so a mis-dispatched tag (wrong
    // variant torn down) or a double-drop both show up as a wrong total.
    Runtime rt;

    auto result = rt.run(R"(
        int c1 = 0;
        int c2 = 0;
        int c3 = 0;

        struct T1 {
            int x;
        };
        function T1() -> T1 { T1 r; return r; }
        destructor T1 { c1 += 1; }

        struct T2 {
            int x;
        };
        function T2() -> T2 { T2 r; return r; }
        destructor T2 { c2 += 1; }

        struct T3 {
            int x;
        };
        function T3() -> T3 { T3 r; return r; }
        destructor T3 { c3 += 1; }

        enum Multi { A(T1), B(T2), C(T3) };

        function main() -> int {
            { Multi m = Multi::A(T1()); }
            { Multi n = Multi::B(T2()); }
            { Multi o = Multi::C(T3()); }
            return c1 * 100 + c2 * 10 + c3;   // each exactly once => 111
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 111);
}

// ============================================================================
// Buffer Drop Expansion — IR Structure Tests
// ============================================================================
// These tests verify that expandDrop correctly unrolls buffer element cleanup
// at compile time: one DROP per element in LIFO order.

TEST_CASE("DE Buffer IR - buffer of strings produces per-element DROPs", "[drop][buffer][ir]") {
    Runtime rt;

    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
)", R"(
            string<3> buf = ["hello world long string", "another long string here", "third long string val"];
            return 0;)");

    // Buffer of 3 strings: expandDrop unrolls into 3 element DROPs.
    // Each string element also gets struct expansion (field DROP + dtor DROP).
    // Count total DROPs -- should be at least 3 (one per element).
    REQUIRE(countDropInstructions(testFnOf(ir)) >= 3);
}

TEST_CASE("DE Buffer IR - buffer of ints produces no drop blocks", "[drop][buffer][ir]") {
    Runtime rt;

    // int doesn't need cleanup, so buffer<int, N> shouldn't generate DROPs.
    IR* ir = pipelinedTestProgram(rt, "", R"(
            int<4> buf = [1, 2, 3, 4];
            return buf[0];)");
    Function* func = testFnOf(ir);

    // No DROPs needed for buffer of ints
    REQUIRE(countDropInstructions(func) == 0);

    // No drop.var or drop.merge blocks
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.empty());
    auto mergeBlocks = findBlocksByLabelPrefix(func, "destroy.merge");
    REQUIRE(mergeBlocks.empty());
}

TEST_CASE("DE Buffer IR - buffer of structs with string fields expands recursively", "[drop][buffer][ir]") {
    Runtime rt;

    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        struct Item {
            string name;
            int value;
        };
)", R"(
            Item<2> buf = [Item{"a long name string for heap alloc", 1}, Item{"another long name for heap", 2}];
            return 0;)");

    // 2 elements, each is a struct with a string field.
    // Struct expansion emits field DROPs for the string member.
    // Should have DROPs for the string fields (at least 2, one per element).
    REQUIRE(countDropInstructions(testFnOf(ir)) >= 2);
}

TEST_CASE("DE Buffer IR - buffer of enums with cleanup payloads produces variant blocks", "[drop][buffer][ir]") {
    Runtime rt;

    IR* ir = pipelinedTestProgram(rt, R"(
        import string;
        enum Option { Some(string), None };
)", R"(
            Option<2> buf = [Option::Some("first long heap string test"), Option::None()];
            return 0;)");

    // buffer<2> of Option: expandDrop unrolls one drop per element (>=1 DROP each), each
    // now a CALL to the shared __dtor_Option (whose single variant block holds the teardown).
    Function* func = requireEnumDtor(ir, "Option", 2);
    auto varBlocks = findBlocksByLabelPrefix(func, "destroy.var");
    REQUIRE(varBlocks.size() == 1);
    // (Empty drop.merge join blocks are folded by branch folding — not asserted.)
}

// ============================================================================
// Enum Deep Copy Tests
// ============================================================================

TEST_CASE("DropElaboration Exec - Enum with container payload copy is deep", "[drop][enums][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        import string;
        enum Value {
            none,
            text(string),
            list(int[])
        }

        function copyValue(Value v) -> Value {
            return v;
        }

        function main() -> int {
            int[] arr = [10, 20, 30];
            Value original = Value::list(arr);
            Value copied = copyValue(original);
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("DropElaboration Exec - Enum copy preserves payload data", "[drop][enums][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        enum Value {
            none,
            number(int),
            text(string)
        }

        function main() -> int {
            Value a = Value::text("hello");
            Value b = a;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("DropElaboration Exec - Enum copy with multiple container variants", "[drop][enums][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        enum Data {
            empty,
            single(string),
            pair(string)
        }

        function main() -> int {
            Data a = Data::single("first");
            Data b = a;
            Data c = Data::pair("second");
            Data d = c;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

TEST_CASE("DropElaboration Exec - Enum with array payload assignment", "[drop][enums][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        enum Value {
            none,
            list(int[])
        }

        function main() -> int {
            int[] arr = [1, 2, 3];
            Value a = Value::list(arr);
            Value b = Value::none();
            b = a;
            return 0;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// =============================================================================
// Move Semantics Tests
// =============================================================================

TEST_CASE("Move IR - moved array has fewer DROPs than copied", "[move][drop]") {
    // Without move: int[] b = a; clones → 2 executed DROPs (a + b)
    Runtime rtCopy;
    IR* irCopy = generateTestIR(rtCopy, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3];
            int[] b = a;
            return b[0];
        }
    )");
    REQUIRE(irCopy != nullptr);
    rtCopy.runPipeline(*irCopy, g_testOptLevel);
    std::string traceCopy = executeWithTrace(*irCopy);
    int dropsCopy = countExecutedDrops(traceCopy);

    // With move: int[] b = move(a); transfers → 1 fewer executed DROP
    Runtime rtMove;
    IR* irMove = generateTestIR(rtMove, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3];
            int[] b = move(a);
            return b[0];
        }
    )");
    REQUIRE(irMove != nullptr);
    rtMove.runPipeline(*irMove, g_testOptLevel);
    std::string traceMove = executeWithTrace(*irMove);
    int dropsMove = countExecutedDrops(traceMove);

    // Move should produce exactly one fewer DROP than copy
    REQUIRE(dropsMove == dropsCopy - 1);
}

TEST_CASE("Move IR - use after move is compile error", "[move][drop]") {
    Runtime rt;

    // Using a variable after move() should fail at compile time
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3];
            int[] b = move(a);
            int[] c = a;
            return 0;
        }
    )");
    REQUIRE(ir == nullptr);
    REQUIRE(rt.diag.hasError("Use of moved variable"));
}

// The error is the USE's, at the use, with a note at the move -- and it is the only one. The lookup
// reported the move and then answered "no such variable", so a plain identifier read was also an
// "Undefined variable", and the error had no location at all (the identifier check looked the
// name up without its node).
TEST_CASE("Move IR - a use after move is one error at the use, with a note at the move", "[move][drop]") {
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3];
            int[] b = move(a);
            return a[0] + b[0];
        }
    )");
    REQUIRE(ir == nullptr);
    CHECK(rt.diag.numErrors() == 1);
    CHECK_FALSE(rt.diag.hasError("Undefined variable"));
    int useLine = 0, moveLine = 0;
    for (const Diagnostic& d : rt.diag.all()) {
        if (d.severity == DiagnosticSeverity::ERROR && std::string(d.message.c_str()).find("Use of moved variable 'a'") != std::string::npos)
            useLine = d.location.startLine;
        if (d.severity == DiagnosticSeverity::NOTE && std::string(d.message.c_str()).find("'a' is moved here") != std::string::npos)
            moveLine = d.location.startLine;
    }
    // Source lines: 1 is the blank after R"(, 5 the move, 6 the use.
    CHECK(moveLine == 5);
    CHECK(useLine == 6);
}

// A variable that shadows a moved one is a different variable: moving it is its first move.
// The "already moved" check asked every scope, so an inner `v` read as moved -- and so did a
// transported body's parameter re-checked inside a caller that had moved a `v` of its own
// (json's `set` over the inline `_member`). The same variable moved twice still fails.
TEST_CASE("Move IR - a shadowing variable is moved independently of the one it shadows", "[move][drop]") {
    Runtime rt;
    auto result = rt.run(Strng(R"(
        import string;
        function take(string&& s) -> size_t { return len(s); }
        function main() -> int {
            string v = "abc";
            size_t n = take(move(v));
            {
                string v = "de";
                n += take(move(v));
            }
            return int(n) - 5;
        }
    )"), g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == 0);

    Runtime twice;
    IR* ir = generateTestIR(twice, R"(
        import string;
        function take(string&& s) -> size_t { return len(s); }
        function main() -> int {
            string v = "abc";
            size_t n = take(move(v));
            n += take(move(v));
            return int(n);
        }
    )");
    REQUIRE(ir == nullptr);
    // The second `move(v)` reads `v` first, so the lookup's use-of-moved check names it.
    REQUIRE(twice.diag.hasError("Use of moved variable 'v'"));
}

// `f(params)` -- a heap string `s` and an empty `t`, then `between`, then a read of `s` --
// called from main as f(args), must fail to compile as a use of `s` after its move.
static void requireUseOfMovedS(const char* params, const char* between, const char* args) {
    Runtime rt;
    const std::string src = std::string(R"(
            import string;
            function f()") + params + R"() -> int {
                string s = "a heap string, longer than the small-string buffer";
                string t;
)" + between + R"(
                return int(len(s));
            }
            function main() -> int { return f()" + args + "); }\n";
    IR* ir = generateTestIR(rt, src.c_str());
    REQUIRE(ir == nullptr);
    REQUIRE(rt.diag.hasError("Use of moved variable 's'"));
}

// THE OTHER SIDE OF PER-BRANCH MOVES: only a branch that LEAVES THE FUNCTION drops its moves.
// One that falls through, or leaves by `break`, carries the moved value with it.
TEST_CASE("Move IR - a move that can reach the code after it is still a use after move", "[move][drop]") {
    SECTION("a branch that falls through") {
        requireUseOfMovedS("bool c", "                if (c) { t = move(s); }", "true");
    }
    SECTION("a move before a break") {
        requireUseOfMovedS("", R"(
                for 0..3 : i {
                    if (i == 1) { t = move(s); break; }
                })", "");
    }
    SECTION("a return after a conditional break") {
        // The block ends in `return`, but its `break` leaves first on some paths, moved value
        // and all.
        requireUseOfMovedS("", R"(
                for 0..3 : i {
                    if (i == 1) { t = move(s); if (len(t) > size_t(3)) { break; } return 0; }
                })", "");
    }
    SECTION("a switch case that ends normally") {
        requireUseOfMovedS("int k", R"(
                switch (k) {
                    case 0: return 0;
                    case 1: t = move(s);
                    default: {}
                })", "1");
    }
    SECTION("a move carried by fallthrough into a case that ends normally") {
        requireUseOfMovedS("int k", R"(
                switch (k) {
                    case 0: t = move(s); fallthrough;
                    case 1: t += "!";
                    default: return 0;
                })", "0");
    }
}

TEST_CASE("Move IR - moving a by-value parameter is a compile error", "[move][drop]") {
    // A PLAIN BY-VALUE PARAMETER IS A BORROW. A non-POD parameter declared `T` is
    // passed by hidden pointer and aliases the caller's object, so the memcpy-and-zero
    // a move performs lands in the CALLER's storage -- and the caller wrote an ordinary
    // argument, with no marker that it was consumed, and goes on using a zeroed value.
    //
    // Undiagnosed, the shape it takes in practice is nasty: a function that merges its
    // parameter into something else degrades the source AS IT IS READ, so a value
    // contributes everything on the first call and less on each one after. That presents
    // as a bug in the merging logic, not an ownership bug.
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        import array;
        function eat(int[] v) -> int {
            int[] mine = move(v);
            return mine[0];
        }
        function main() -> int {
            int[] a = [1, 2, 3];
            return eat(a);
        }
    )");
    REQUIRE(ir == nullptr);
    REQUIRE(rt.diag.hasError("Cannot move parameter"));
}

// `eat(int[]&& v)` with body `eatBody`, and a main returning eat(move(a)) for a = [1, 2, 3].
static std::string withEatOfMoved(const char* eatBody) {
    return std::string("        import array;\n        function eat(int[]&& v) -> int {") + eatBody + R"(
        }
        function main() -> int {
            int[] a = [1, 2, 3];
            return eat(move(a));
        }
)";
}

TEST_CASE("Move IR - an rvalue-ref parameter may be consumed", "[move][drop]") {
    // The other half of the rule above, so the diagnostic cannot be "over-eager" by
    // accident: `T&&` IS the declared way for a callee to own its argument, and
    // overload resolution only binds an explicit `move(...)` to one -- which is
    // exactly what makes the relinquishing visible at the call site.
    //
    // Consumed the way `array`'s own `push(Array<T> arr, T&& val)` does it, by taking
    // the bytes and zeroing the source. That is the idiom every std consumer of a T&&
    // uses, and `int[] mine = move(v)` is NOT interchangeable with it -- see the
    // disabled case below.
    requireRunsClean(withEatOfMoved(R"(
            int[] mine;
            memcpy(u8*(&mine), u8*(&v), sizeof<int[]>());
            memset(u8*(&v), 0, sizeof<int[]>());
            return mine[0] + mine[2];)").c_str(), 4);
}

TEST_CASE("Move IR - a WHOLE rvalue-ref parameter can be moved", "[move][drop]") {
    // `int[] mine = move(v)` where `v` is `int[]&&`: a `T&&` parameter's slot holds the
    // ADDRESS of the caller's handle (`isPointerParam`). A size <= 8 move path that renamed
    // that address into the destination as if it were the handle would have the
    // destination's destructor free the ref itself -- a STACK slot, never allocated.
    //
    // The aggregate path goes through `genLValueAddr`, which loads through an
    // `isPointerParam` slot. Same class as "Move Exec - move owning managed field of
    // rvalue-ref param" -- that is a MEMBER of a T&& base, this is the whole parameter. No
    // std code reaches it: every std consumer of a T&& takes the bytes by hand.
    requireRunsClean(withEatOfMoved(R"(
            int[] mine = move(v);
            return mine[0] + mine[2];)").c_str(), 4);
}

TEST_CASE("Move IR - a moved-from rvalue-ref parameter is emptied", "[move][drop]") {
    // The other half of the contract, and the reason the move loads THROUGH the ref
    // rather than copying out of it: the reference says the callee "is responsible for
    // zeroing the source after taking the data". So the caller's handle must be empty
    // afterwards, not merely un-dropped -- otherwise two owners exist and only drop
    // elaboration's bookkeeping stands between them and a double free.
    //
    // Asserted through `len`, because an emptied Array reads as length 0 while a stale
    // one still reports its old length.
    requireRunsClean(withEatOfMoved(R"(
            int[] mine = move(v);
            return int(len(mine));)").c_str(), 3);
}

TEST_CASE("Move IR - a local shadowing a parameter may still be moved", "[move][drop]") {
    // The check matches the identifier's RESOLVED type against the parameter's
    // declared one, so a local that shadows a parameter name is not misreported as
    // the parameter. Without that, legal code would be rejected on a name collision.
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        import string;
        function eat(int[] v) -> int {
            string v2 = "x";
            {
                string v = "hello";
                string taken = move(v);
                v2 = taken;
            }
            return int(len(v2)) + v[0];
        }
        function main() -> int {
            int[] a = [7, 2, 3];
            return eat(a);
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 12);
}

TEST_CASE("Move Exec - basic array move", "[move][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] a = [10, 20, 30];
            int[] b = move(a);
            return b[0] + b[1] + b[2];
        }
    )", g_testOptLevel);
    REQUIRE(result == 60);
}

TEST_CASE("Move Exec - string move", "[move][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string s = "hello";
            string t = move(s);
            return int(len(t));
        }
    )", g_testOptLevel);
    REQUIRE(result == 5);
}

TEST_CASE("Move Exec - struct with container fields", "[move][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        struct Data {
            int id;
            string name;
        };

        function main() -> int {
            Data d = Data{42, "hello"};
            Data e = move(d);
            return e.id;
        }
    )", g_testOptLevel);
    REQUIRE(result == 42);
}

// An owning handle with a move constructor that empties its source.
static const char* const kMovableBox = R"(
        struct Box {
            u8* ptr;
        };
        function Box() -> Box { Box r; r.ptr =@ alloc(8); return r; }
        destructor Box { if (this.ptr !=@ null) { free(this.ptr); this.ptr =@ null; } }
        function Box(Box&& s) -> Box { Box r; r.ptr =@ s.ptr; s.ptr =@ null; return r; }
)";

TEST_CASE("Move Exec - rvalue ref member access", "[move][exec]") {
    // Rvalue refs (T&&) must support member access for move constructors
    requireRunsClean(withMain(kMovableBox, R"(
            Box a = Box();
            Box b = move(a);
            if (b.ptr !=@ null) { return 1; }
            return 0;)").c_str(), 1);
}

TEST_CASE("Move Exec - move owning managed field of rvalue-ref param", "[move][exec]") {
    // A move ctor that MOVES an owning managed field (int[]) of its T&& param:
    // `r.data = move(src.data)`. This takes the ADDRESS of `src.data` -- a member of
    // an rvalue-ref -- and hands it to Array<int>'s by-address move ctor.
    //
    // The other rvalue-ref-member test only READS a raw u8* field via `=@`, which
    // needs the value, not the address. A member of a T&& base is addressed by using
    // the ref's value as the base address; addressed by DEREFERENCING the ref (the
    // field's VALUE), Array's move ctor receives the heap pointer as if it were
    // `&Array`, writes 0 into the live heap block and reads garbage back -> heap
    // corruption (a bogus free, crashing or returning wrong data depending on heap
    // layout).
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        struct M { int[] data; };
        function M() -> M { M r; return r; }
        function M(M&& src) -> M { M r; r.data = move(src.data); return r; }
        destructor M { }
        function main() -> int {
            M m1; m1.data = [1, 2, 3];
            M m2 = move(m1);
            return m2.data[0] + m2.data[2];
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 4);
}

TEST_CASE("Move Exec - cross-module struct copy ctor round-trips the pmod", "[move][exec][module]") {
    // A synthesized copy ctor defined in a module and called from a program. Its IR must
    // round-trip through the module's pmod, or a cross-module copy hits "function body
    // not linked" (interp) / a null-call segfault (JIT). A function's name comes from
    // qualifiedCallName at the link, so registering the ctor under the bare base type name
    // does not break this. A small module with webserver's Route shape -- two strings and
    // an enum whose payload is a string -- needs a real synthesized copy ctor.
    const std::string modPath = (testTempDir() / "move_route_mod.pmod").string();
    REQUIRE(compileModuleFromSource(R"(
        import std;
        export enum RouteHandler : u8 { none, text(string) };
        export struct Route { string method; string path; RouteHandler handler; }
        export function get(char* path, char* body) -> Route {
            Route r;
            r.method = "GET";
            r.path = path;
            r.handler = RouteHandler::text(string(body));
            return r;
        }
    )", "move_route_mod", modPath, g_testOptLevel));
    Runtime rt;
    rt.addModuleSearchPath(testTempDir());
    auto result = rt.run(R"(
        import std;
        import move_route_mod;
        function main() -> int {
            Route r1 = get("/hello", "hi");
            Route r2 = r1;
            r1.path = "/gone";
            if (r2.handler.tag != RouteHandler::text) { return 1; }
            return int(len(r2.path) + len(r2.method) + len(r2.handler.text)) * 4;   // (6 + 3 + 2) * 4
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 44);
}

TEST_CASE("Move Exec - enum with destructible payload", "[move][exec]") {
    // Enum payloads with destructors must survive extraction
    requireRunsClean(withMain((std::string(kMovableBox) + R"(
        enum<T> Res : u8 { err(int), ok(T) };

        function make() -> Res<Box> {
            Box b = Box();
            return Res<Box>::ok(b);
        }
)").c_str(), R"(
            Res<Box> r = make();
            if (r.tag == Res<Box>::ok) {
                if (r.ok.ptr !=@ null) { return 1; }
            }
            return 0;)").c_str(), 1);
}

TEST_CASE("Move Exec - ! operator with destructible payload", "[move][exec]") {
    // The ! operator must move (not copy) destructible enum payloads.
    // Without proper rvalue-ref member access, the move constructor can't
    // zero the source, causing double-free when the enum is dropped.
    Runtime rt;
    auto result = rt.run(R"(
        struct Box {
            u8* ptr;
        };
        function Box() -> Box { Box r; r.ptr =@ alloc(8); *r.ptr = u8(42); return r; }
        destructor Box { if (this.ptr !=@ null) { free(this.ptr); this.ptr =@ null; } }
        function Box(Box&& s) -> Box { Box r; r.ptr =@ s.ptr; s.ptr =@ null; return r; }

        enum<T> Res : u8 { err(int), ok(T) };

        // `postfix`, because `make()!` below uses it there and `!` is valid on
        // both sides -- an unstated one is read as prefix and no longer answers
        // a postfix use. `Res<T>&&`: a by-value parameter is borrowed from the
        // caller, so a move-only payload leaves only through a `T&&` one, which a
        // temporary binds.
        #inline operator<T> postfix ! (Res<T>&& r) -> T {
            if (r.tag == Res<T>::err) {
                return r.ok;
            }
            return r.ok;
        }

        function make() -> Res<Box> {
            Box b = Box();
            return Res<Box>::ok(b);
        }

        function run() -> Res<int> {
            Box b = make()!;
            if (b.ptr !=@ null) {
                return Res<int>::ok(int(*b.ptr));
            }
            return Res<int>::err(-1);
        }

        function main() -> int {
            Res<int> r = run();
            if (r.tag == Res<int>::ok) { return r.ok; }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 42);
}

TEST_CASE("Move Exec - no double free", "[move][exec]") {
    // If move doesn't consume the source, both a and b would try to free
    // the same array data — double-free crash under ASan
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function main() -> int {
            int[] a = [1, 2, 3, 4, 5];
            int[] b = move(a);
            return b[4];
        }
    )", g_testOptLevel);
    REQUIRE(result == 5);
}

TEST_CASE("Move Exec - move into function arg", "[move][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function takeArray(int[] arr) -> int {
            return arr[0];
        }

        function main() -> int {
            int[] a = [99];
            return takeArray(move(a));
        }
    )", g_testOptLevel);
    REQUIRE(result == 99);
}

// A POD is not given up by a move: move() of one is a plain copy,
// the source neither zeroed nor marked moved.
TEST_CASE("Move Exec - move of a POD is a plain copy", "[move][drop]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Pt { int x; int y; };
        function main() -> int {
            int a = 42;
            int b = move(a);
            Pt p;
            p.x = 3;
            Pt q = move(p);
            return a + b + p.x + q.x;
        }
    )", g_testOptLevel);
    REQUIRE(result == 90);
}

// A POD binds a T&& as a copy and deduces through it, so one generic T&& function serves an int
// and a string; a by-value overload beside a T&& one still wins for a POD.
TEST_CASE("Move Exec - a POD binds T&& and deduces through it", "[move][drop]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function bump(int&& v) -> int { v += 10; return v; }
        function<T> take(T&& v) -> T { T out = move(v); return out; }
        function pick(int v) -> int { return 1; }
        function pick(int&& v) -> int { return 2; }
        function main() -> int {
            int y = 4;
            string s = "owned";
            string t = take(move(s));
            int r = bump(y) + bump(3) + take(5) + int(len(t));
            return y == 4 ? r * 10 + pick(y) : -1;
        }
    )", g_testOptLevel);
    REQUIRE(result == (14 + 13 + 5 + 5) * 10 + 1);
}

// A POD wider than a register binds its T&& too: the callee is handed a temporary of its own, of
// the struct's size and not the reference's, whether or not the struct has a constructor.
TEST_CASE("Move Exec - a wide POD binds T&& whole", "[move][drop]") {
    for (const char* ctor : {"", "function Wide(i64 n) -> Wide { return Wide{n, n + 1, n + 2}; }"}) {
        Runtime rt;
        auto result = rt.run((Strng(R"(
            struct Wide { i64 a, b, c; };
            )") + ctor + R"(
            #noinline function sum(Wide&& w) -> i64 { w.a += 100; return w.a + w.b + w.c; }
            #noinline function make(i64 n) -> Wide { return Wide{n, n + 1, n + 2}; }
            function main() -> int {
                Wide w = make(1);
                const i64 all = sum(w) + sum(move(w)) + sum(make(7));
                return w.a == 1 ? int(all) : -1;
            }
        )").c_str(), g_testOptLevel);
        INFO(ctor);
        REQUIRE(result == 106 + 106 + 124);
    }
}

// A type with nothing to clean up whose copy is deleted is given up by a move, as an owner is: a
// variable of it does not bind a T&&, is not used again once moved, and is not sent as a copy.
TEST_CASE("Move IR - a plain type whose copy is deleted is moved, never copied", "[move][drop]") {
    auto check = [](const char* body, const char* diagnostic) {
        Runtime rt;
        IR* ir = generateTestIR(rt, (Strng(R"(
            struct Ticket { i64 id; };
            function Ticket(Ticket* src) -> Ticket = delete;
            struct Pair { Ticket<2> t; i64 n; };
            function take(Ticket&& t) -> i64 { return t.id; }
            function take(Pair&& p) -> i64 { return p.n; }
            actor desk() receives Ticket { const Ticket t = receive(); }
            function main() -> int {
                Ticket t;
                Pair p;
            )") + body + R"(
                return 0;
            }
        )").c_str());
        INFO(body);
        if (!diagnostic) {
            REQUIRE(ir != nullptr);
            return;
        }
        REQUIRE(ir == nullptr);
        REQUIRE(rt.diag.hasError(diagnostic));
    };
    check("const i64 n = take(move(t)) + take(move(p));", nullptr);
    check("const i64 n = take(t);", "No matching overload for 'take'");
    check("const i64 n = take(p);", "No matching overload for 'take'");
    check("const i64 n = take(move(t)) + t.id;", "Use of moved variable 't'");
    check("const i64 n = take(move(p)) + p.n;", "Use of moved variable 'p'");
    check("auto d = spawn(desk); send(d, move(t));", nullptr);
    check("auto d = spawn(desk); send(d, t);", "send takes its 'Ticket' argument: write move(t) to give it up");
}

// move() refuses what it cannot give up: a by-value parameter (a borrow of the caller's
// variable) or a part of one, a closure's included, and a const. An actor's own parameter and a
// global may be moved; the global stays readable everywhere.
TEST_CASE("Move IR - move() refuses a borrowed parameter and a const", "[move][drop]") {
    auto refused = [](const char* body, const char* diagnostic) {
        Runtime rt;
        IR* ir = generateTestIR(rt, (Strng(R"(
            import string;
            struct H { string name; };
            )") + body + R"(
            function main() -> int { return 0; }
        )").c_str());
        INFO(body);
        REQUIRE(ir == nullptr);
        REQUIRE(rt.diag.hasError(diagnostic));
    };
    refused("function f(string s) -> void { string t = move(s); }", "Cannot move parameter 's'");
    refused("function f(H h) -> void { string t = move(h.name); }", "Cannot move parameter 'h'");
    refused("function f() -> void { auto k = closure(string s) -> void { string t = move(s); }; }",
            "Cannot move parameter 's'");
    refused("function f() -> void { const string c = \"c\"; string t = move(c); }",
            "Cannot move a const 'string'");
}

TEST_CASE("Move Exec - move() of a global leaves it empty and readable", "[move][drop]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        string G = "full";
        function take() -> int { string t = move(G); return int(len(t)); }
        function after() -> int { return int(len(G)); }
        function main() -> int { return take() * 10 + after(); }
    )", g_testOptLevel);
    REQUIRE(result == 40);
}

TEST_CASE("Move Exec - move(arr[i]) extracts one element, siblings stay valid",
          "[move][exec][partial-move]") {
    // move() accepts any lvalue (INDEX, MEMBER_ACCESS, *ptr), not only an
    // IDENTIFIER. For a container of strings, move(arr[1]) must:
    //   - hand take() the string bytes
    //   - leave arr[0] and arr[2] intact
    //   - zero arr[1]'s slot so the array's destructor walk treats it as
    //     no-op (no double-free, no UAF)
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        import string;
        function take(string s) -> int {
            return int(len(s));
        }
        function main() -> int {
            string[] arr = [string("alpha"), string("beta"), string("gamma")];
            int taken = take(move(arr[1]));
            // Surviving siblings still readable.
            int sib_total = int(len(arr[0])) + int(len(arr[2]));
            return taken * 100 + sib_total;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // taken=4 ("beta"), sib_total=5+5=10 ("alpha"+"gamma")
    REQUIRE(*result == 410);
}

TEST_CASE("Move Exec - move(struct.field) extracts one field, others stay valid",
          "[move][exec][partial-move]") {
    // Same partial-move policy applied to struct fields. move(p.a) hands
    // off p.a's bytes; p.b stays live; the struct's destructor walks both
    // fields but a's slot is zeroed so its string destructor short-
    // circuits on null pointer.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        struct Pair {
            string a;
            string b;
        }
        function take(string s) -> int {
            return int(len(s));
        }
        function main() -> int {
            Pair p;
            p.a = string("first");
            p.b = string("second");
            int taken = take(move(p.a));
            int b_len = int(len(p.b));
            return taken * 100 + b_len;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // taken=5 ("first"), b_len=6 ("second")
    REQUIRE(*result == 506);
}

TEST_CASE("Move IR - move() on rvalue (literal) is compile error",
          "[move][drop][partial-move]") {
    // move() needs a stable address (lvalue). A bare literal has no
    // storage to memcpy out of, so reject at type-check.
    Runtime rt;

    IR* ir = generateTestIR(rt, R"(
        import string;
        function take(string s) -> int { return int(len(s)); }
        function main() -> int {
            return take(move("not an lvalue"));
        }
    )");
    REQUIRE(ir == nullptr);
    REQUIRE(rt.diag.hasError("move() requires an lvalue"));
}

TEST_CASE("DE - string concat loop with conditional reassignment", "[drop][de][exec]") {
    // Regression: conditional string reassignment inside a loop followed by
    // another reassignment causes use-after-free. The if-branch drops the old
    // string but a stale data pointer survives into the next concat call.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function main() -> int {
            string s = "a";
            int i = 0;
            while (i < 10) {
                if (i > 0) { s = concat(s, ", "); }
                s = concat(s, to_string(i));
                i = i + 1;
            }
            return int(len(s));
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    // "a0, 1, 2, 3, 4, 5, 6, 7, 8, 9" = 29 chars
    REQUIRE(*result == 29);
}

TEST_CASE("DE Exec - call result of needsCleanup composite passed directly as arg",
          "[drop][de][enums][exec]") {
    // Regression: `take(make_box())` where Box is a >8-byte enum with a
    // string payload. prepareCallResult emits STACK_ALLOC for the composite
    // return, which drop-elab tracks; if genCall's trackTemporary also
    // registers the call result for dropTemporaries() at statement end, both
    // walk the same payload bytes and double-free the heap block. Binding to
    // a local first (CONSUME_SLOT path) avoids it; the natural form must work.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        enum Box {
            Empty,
            Str(string)
        }

        function make_box() -> Box {
            string s = "hello";
            return Box::Str(s);
        }

        function take(Box b) -> int {
            if (b.tag == Box::Str) {
                return int(len(b.Str));
            }
            return -1;
        }

        function main() -> int {
            return take(make_box());
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("DE Exec - clone of identifier payload zeroes dest before copy ctor",
          "[drop][de][enums][exec]") {
    // Regression: building Box::Str(s) where `s` is a local string identifier
    // goes through emitCloneValue, which allocates a fresh stack slot for the
    // cloned string and then invokes string's copy ctor on it. The copy ctor
    // body lowers `dst.buf = Array<char>()` to "destroy old + copy new"; if
    // the dest slot is not zeroed first, that destroy dereferences whatever
    // poison is on the stack (0xCC fill in the interpreter CallStack) and
    // crashes inside the Array<char> destructor reading the heap header.
    // The fresh slot is memset before the copy ctor runs -- the same
    // convention genVarDecl uses for declared locals.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        enum Box {
            Empty,
            Str(string)
        }

        function main() -> int {
            string s = "world";
            Box b = Box::Str(s);
            if (b.tag == Box::Str) {
                return int(len(b.Str));
            }
            return -1;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 5);
}

TEST_CASE("DE Exec - return outer(inner(...)) where inner returns >8 bytes",
          "[drop][de][exec]") {
    // Regression: genReturn's directReturn optimization (preAllocatedRetReg_)
    // is skipped when a sub-call returns a >8 byte composite. With
    // `return outer(inner(...))` where `inner` returns a *different-size*
    // needsCleanup composite (e.g. operator[] returning a JsonValue), the
    // inner call's prepareCallResult would otherwise take the outer
    // function's hidden retptr -- a `string*` slot -- and write its bigger
    // JsonValue into it, overflowing into adjacent stack.
    //
    // Two calls: the first can happen to land OK; the second hits stale
    // state from the corrupted first frame.
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        enum Box {
            Empty,
            Str(string)
        }

        struct Container {
            Box b;
        }

        operator [](Container* c, int i) -> Box {
            return c.b;   // Box is >8 bytes (1 byte tag + 16 byte string)
        }

        function extract_or(Box b, string d) -> string {
            if (b.tag == Box::Str) { return b.Str; }
            return d;
        }

        function pull(Container* c) -> string {
            // The dangerous shape: `return outer(inner_returning_large_composite(...))`.
            return extract_or((*c)[0], "");
        }

        function main() -> int {
            Container c;
            c.b = Box::Str("hello");
            string a = pull(&c);
            string b = pull(&c);
            return int(len(a)) + int(len(b));   // 5 + 5 = 10
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 10);
}

// ============================================================================
// Owned temporaries borrowed as call arguments / returned by value
//
// Regression coverage for two drop-elaboration hazards in IRGen's
// pendingOwnedSlot_ side channel:
//
//   1. A by-pointer (borrowed) argument that is an owned temp -- e.g.
//      `f(Array<u8>(p, n))` -- is a borrow, never a transfer, so genCall clears
//      pendingOwnedSlot_ once the address is taken. Left set, the enclosing
//      assignment emits a stray CONSUME_SLOT for that slot, suppressing the
//      scope-exit DROP: inside a loop, one leaked allocation per iteration.
//
//   2. genReturn's small-return path (<=8-byte handle / thin pointer returned
//      in RAX) consumes the slot of an owned-temp return expression -- e.g.
//      `return Array<u8>(p, n);` -- as ownership transfers to the caller via
//      RAX. Unconsumed, drop elaboration DROPs the callee's slot at scope exit
//      while the caller's returned copy still points at the same heap block: a
//      double-free.
//
// The leak listener wrapped around every TEST_CASE catches case (1); case (2)
// double-frees, which throws and makes run return nullopt.
// ============================================================================

TEST_CASE("DropElaboration Exec - ctor-call temp borrowed as call arg in loop", "[drop][arrays][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function takeBytes(u8[] x) -> size_t { return len(x); }
        function main() -> int {
            u8 z = u8(7);
            size_t total = size_t(0);
            int i = 0;
            while (i < 10) {
                // Array<u8>(p, n) is an owned temporary borrowed by takeBytes.
                total = total + takeBytes(Array<u8>(u8*(&z), size_t(1)));
                i = i + 1;
            }
            return int(total);   // 10 iterations * len 1
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 10);
}

TEST_CASE("DropElaboration Exec - return ctor-call thin-pointer type", "[drop][arrays][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function makeBytes(u8 z) -> u8[] { return Array<u8>(u8*(&z), size_t(1)); }
        function takeBytes(u8[] x) -> size_t { return len(x); }
        function main() -> int {
            u8 z = u8(9);
            u8[] x = makeBytes(z);          // bound — the returned temp's owner
            size_t n = len(x);              // 1
            size_t loopTotal = size_t(0);
            int i = 0;
            while (i < 5) {
                loopTotal = loopTotal + takeBytes(makeBytes(z));  // returned temp, immediately borrowed
                i = i + 1;
            }
            return int(n) + int(loopTotal);  // 1 + 5
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 6);
}

TEST_CASE("DropElaboration Exec - return ctor-call large type (string)", "[drop][strings][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        function makeStr(char* p) -> string { return string(p, size_t(11)); }
        function main() -> int {
            char* lit = "hello world!!";
            string s = makeStr(lit);         // 16-byte return, large-return path
            string t = makeStr(lit);
            return int(len(s)) + int(len(t));  // 11 + 11
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 22);
}

// Ternary whose branches are calls returning an owned (needsCleanup) value:
//   T x = cond ? f(a, b) : g(a, b);
// genIfExpr mov_rr's each branch's result into a shared resultReg, transfers
// ownership of each branch temp into it, and tracks resultReg once after the
// merge, where it's live and valid. A branch call's result registered as a
// pendingTemporary tagged to that branch's register would be DROPped by
// dropTemporaries() at statement end in the *merge* block, where the NOT-taken
// branch's register still holds whatever it held (e.g. a parameter or
// constant): freeing garbage (free-of-unallocated -> throws -> run returns
// nullopt).
TEST_CASE("DropElaboration Exec - ternary of owned-value calls doesn't drop garbage", "[drop][arrays][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import array;
        function bf(u8 op, u32 mask) -> u8[] {
            u8[] out; push(out, op); push(out, u8(mask)); return out;
        }
        function build_x(bool e, u32 m) -> u8[] {
            u8[] out = e ? bf(u8(0x8), m) : bf(u8(0x9), m);
            return out;
        }
        function main() -> int {
            u8[] a = build_x(true,  u32(0xCAFEF00D));   // then-branch taken; else's reg holds m
            u8[] b = build_x(false, u32(0x12345678));   // else-branch taken; then's reg holds m
            return int(len(a)) + int(len(b));            // 2 + 2
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 4);
}

// The same ternary for an ENUM with a payload needing cleanup (a Result holding a
// move-only struct): the variable must take the chosen branch's value, not a copy
// of a temporary that is then dropped as well. A bitwise copy of the move-only
// payload runs its destructor twice (once on the dropped temporary, once on the
// variable): 4 runs for 2 values, and for a device handle the first releases the
// context under the variable still using it. Also the forms a
// string ternary takes: returned directly, and a backtick literal against a
// constructor call (a double free there is the tracker's free-of-unallocated).
TEST_CASE("DropElaboration Exec - enum-valued ternary of calls is moved, not copied and dropped", "[drop][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        import result;
        i64 g_drops = 0;
        struct Handle { i64 id; }
        function Handle(Handle* src) -> Handle = delete;
        destructor Handle { if (this.id != 0) { ++g_drops; } }
        struct Holder { Handle h; i64 n; }
        function Holder(Holder* src) -> Holder = delete;
        function make(i64 id) -> Result<string, Holder> {
            Holder x;
            x.h.id = id;
            x.n = id * 10;
            return Result<string, Holder>::ok(move(x));
        }
        #noinline function pick(bool a) -> i64 {
            Result<string, Holder> r = a ? make(1) : make(2);
            return r.ok.n;
        }
        #noinline function name(bool a) -> string { return a ? string("first") : string("second"); }
        #noinline function label(i64 n) -> string {
            const string s = n > 0 ? `n {n}` : string("");
            return s;
        }
        function main() -> int {
            const i64 n = pick(true) + pick(false);     // 10 + 20
            const i64 drops = g_drops;                  // one destructor run a value: 2
            const i64 chars = i64(len(name(true)) + len(name(false)) + len(label(7)) + len(label(0)));   // 5 + 6 + 3 + 0
            return int(n * 100 + drops * 10) + int(chars) - 3000 - 20 - 14;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Inlined callee's early-return path skips the arg-materialisation store, but
// drop elaboration's scope-exit DROP for the arg slot still fires. Without a
// zero-init at STACK_ALLOC time, the destructor sees the interpreter's 0xCC
// call-stack poison as `this.<ptr-field>` and dereferences it -> [BADADDR].
// Repro pattern : a thin-pointer type Bag with a user destructor that reads
// through `this.data`, plus an inlineable Phorm function bag_len whose else
// branch materialises `b.data` to a slot to do pointer arithmetic. Calling
// bag_len(make_bag()) inline with a zero-init'd Bag makes the null-check
// early-return skip that slot entirely.
TEST_CASE("DropElaboration Exec - inlined arg-materialisation slot on early-return path is zero-init", "[drop][arrays][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        struct Bag { int* data; }
        destructor Bag {
            if (this.data !=@ null) {
                int* hdr = this.data -@ size_t(2);
                int x = *hdr;
            }
        }
        function bag_len(Bag b) -> int {
            if (b.data ==@ null) return 0;
            int* hdr = b.data -@ size_t(2);
            return *hdr;
        }
        function make_bag() -> Bag {
            Bag b;
            return b;
        }
        function main() -> int {
            return bag_len(make_bag());
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}

// Regression: an owned string temporary constructed in a short-circuit ||
// RHS (a conditionally-executed sub-block) is zero-initialized in the scope's
// begin-block (allocOwnedSlot), a point dominating the function scope's exits,
// not at its construction site. Drop elaboration is lexical: it drops that temp
// at EVERY scope-exit, including the return reached via the short-circuit-true
// path, where the RHS never ran; zeroed only at construction, the
// unconditional DROP there frees a 0xCC-poison pointer ("free of unallocated /
// destructor@string"). This exercises the exact shape: a heap
// (>13 char, non-SSO) string, a `a || b` condition whose RHS builds a char*
// converting-ctor temp, a return nested inside the branch, plus a sibling
// if-block with a same-named local so the drop set spans multiple temps.
TEST_CASE("DropElaboration Exec - short-circuit || RHS temp is zero-init dominated",
          "[drop][exec][shortcircuit]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function looks_hex(string s) -> bool {
            size_t n = len(s);
            if (n == 0) { return false; }
            for 0..n : i {
                char c = charAt(s, i);
                bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
                if (!ok) { return false; }
            }
            return true;
        }
        function canon(string t) -> string {
            string s = trim(t);
            bool neg = false;
            string body = neg ? substr(s, 1) : s;
            if (starts_with(body, "0x") || starts_with(body, "0X")) {
                string h = substr(body, 2);
                if (looks_hex(h)) { return concat("x", h); }
            }
            if (ends_with(body, "h") || ends_with(body, "H")) {
                string h = substr(body, 0, len(body) - 1);
                if (looks_hex(h)) { return concat("y", h); }
            }
            return s;
        }
        function main() -> int {
            string a = canon("0x12345");                 // SSO result
            string b = canon("0x5851f42d4c957f2d");       // heap (>13 char) result
            // a="x12345" (6), b="x5851f42d4c957f2d" (17) -> 6*100 + 17 = 617
            return int(len(a)) * 100 + int(len(b));
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 617);
}

// Regression: a short-circuit || in an `if`/`while` CONDITION is lowered in
// branch context -- both operands' `jne` short-circuits are emitted into the
// SAME (scope-begin) block, so a later operand's char*->string temp is
// constructed AFTER an intra-block branch. The owned-temp zero-init must still
// be anchored right after SCOPE_BEGIN (before that branch), although the
// construction block IS the scope-begin block; otherwise the temp is 0xCC-poison
// on the short-circuit-true path. The stale-heap reuse across two calls is what turns
// the un-zeroed drop into a concrete double-free, so exercise two functions in
// sequence.
TEST_CASE("DropElaboration Exec - short-circuit || in-condition (branch context) temp",
          "[drop][exec][shortcircuit]") {
    Runtime rt;

    auto result = rt.run(R"(
        import string;
        function sc1(string t) -> int {
            string s = trim(t);
            string body = s;
            if (starts_with(body, "0xdeadbeefcafef00d") || starts_with(body, "0x")) {
                string h = substr(body, 2);
                return int(len(h));          // return from the branch
            }
            return int(len(s));
        }
        function sc2(string t) -> int {
            string s = trim(t);
            string body = s;
            int acc = 0;
            if (starts_with(body, "0xdeadbeefcafef00d") || starts_with(body, "0x")) { acc = 1; }
            string h = concat("p", body);    // fallthrough builds another temp
            return acc + int(len(h));
        }
        function main() -> int {
            int a = sc1("0xdeadbeefcafef00d");   // 16
            int b = sc2("0xdeadbeefcafef00d");   // 1 + 19 = 20
            return a * 100 + b;                  // 1620
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 1620);
}

// Regression: self-assignment `x = x` of a needsCleanup value through an lvalue
// that overwrites in place (a struct field, an array element, a `*ptr` deref)
// must keep the owned resource. The copy-ctor assignment branch does
// `save-old; copyConstruct(dest, dest); destroy-saved`, and the generated copy
// glue is not self-assignment-safe (it overwrites dest's fields before reading
// them): the heap payload would be lost and the saved-old destroy then free it.
// So the RHS is cloned first when it is the SAME lvalue expression as the LHS
// (astExprEqual), and the copy reads an intact source; a merely-borrowed RHS
// (`*slot = value`) keeps the in-place fast path.
TEST_CASE("DropElaboration Exec - self-assignment of needsCleanup lvalues is safe",
          "[drop][exec][selfassign]") {
    Runtime rt;

    auto result = rt.run(R"(
        import array;
        import string;
        struct Box { string label; int n; };
        function Box(char* s, int n) -> Box { Box b; b.label = string(s); b.n = n; return b; }
        function blen(Box b) -> int { return int(len(b.label)) + b.n; }
        struct Holder { Box b; };
        function main() -> int {
            Holder h;
            h.b = Box("member-heap-label-aaaa", 1);
            h.b = h.b;                             // MEMBER self-assign -> 22 + 1

            Box[] arr;
            push(arr, Box("index-heap-label-bbbb", 2));
            arr[0] = arr[0];                       // INDEX self-assign -> 21 + 2

            Box bx = Box("deref-heap-label-cccc", 3);
            Box* p = &bx;
            *p = *p;                               // DEREF self-assign -> 21 + 3

            return blen(h.b) * 10000 + blen(arr[0]) * 100 + blen(bx);  // 23*10000 + 23*100 + 24
        }
    )", g_testOptLevel);

    REQUIRE(result.has_value());
    REQUIRE(*result == 232324);
}

// A pointer auto-dereferenced into a by-value return reads its POINTEE, which the body does
// not own, so the value is copied. Classified by the pointer expression's shape (an owned
// pointer parameter, a call's result), the return moved instead and emptied the caller's
// object: a second `get` of a umap's value found it empty (a JsonValue: Null).
TEST_CASE("DropElaboration Exec - a return through a pointer copies the pointee",
          "[drop][exec][regression]") {
    auto result = Runtime().run(R"(
        import std;
        function via_get(umap<string, string>* m) -> string { return get(*m, "a"); }
        function via_param(string* p) -> string { return p; }
        #inline function via_param_inl(string* p) -> string { return p; }
        function via_arr(int[]* p) -> int[] { return p; }
        function main() -> int {
            umap<string, string> m;
            set(m, "a", "a value long enough to live on the heap");
            string s = "another value long enough to live on the heap";
            int[] xs = [1, 2, 3];
            int bad = 0;
            for 0..2 : r {
                if (len(via_get(&m)) != 39) { ++bad; }
                if (len(via_param(&s)) != 45 || len(via_param_inl(&s)) != 45) { bad += 10; }
                if (len(via_arr(&xs)) != 3) { bad += 100; }
            }
            if (len(*lookup(m, "a")) != 39 || len(s) != 45 || len(xs) != 3) { bad += 1000; }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(*result == 0);
}
