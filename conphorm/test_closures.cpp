// Closure code-shape tests -- compile-artifact cases only.
//
// What a closure computes (captures of every width and class, value semantics, nesting,
// copies) is in scripts/selftests/closures_selftest.phorm and
// small_buffer_capture_selftest.phorm. What stays here is how the code reaches a capture.

#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

// A captured value of 8 bytes or fewer is one load from the environment in the body and one
// store at the closure's creation; a larger plain one is copied in place. Neither is a call:
// a call per capture, per invocation, also gives the body a frame and saved registers it has
// no other use for.
TEST_CASE("Closures - a capture is read and written in place, not through a call", "[closures][codegen]") {
    const char* src = R"(
        struct Pair16 { i64 p; i64 q; }
        #noinline function run(int a, double d, u8 b, Pair16 w) -> int {
            closure(int) -> int f = closure(int y) -> int {
                int bad = 0;
                if (a + y != 12) { bad += 1; }
                if (d != 2.5) { bad += 2; }
                if (b != 200) { bad += 4; }
                if (w.p != 6 || w.q != -7) { bad += 8; }
                return bad;
            };
            return f(5);
        }
        function main() -> int {
            Pair16 w; w.p = 6; w.q = -7;
            return run(7, 2.5, 200, w);
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    // The body reads four captures and calls nothing.
    const std::string body = functionAsm(dump, "run_int_double_u8_Pair16_closure_L");
    INFO(body);
    REQUIRE(!body.empty());
    CHECK(countOf(body, "  call ") == 0);
    // The creation calls what allocates the environment, builds the closure, invokes it
    // and drops it: nothing per capture.
    const std::string make = functionAsm(dump, "run@");
    INFO(make);
    REQUIRE(!make.empty());
    CHECK(countOf(make, "  call ") == 4);
}
