// string_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for `string`. The
// exerciser bodies live in `exercise_string.hpp`; this file contributes only the calls.
//
// NO ELEMENT-TYPE LADDER, unlike every container TU in the corpus. `string` is not generic over
// an element type -- it IS its element type -- so there is nothing to instantiate over and the
// two bodies are called once each, the way bitset's dynamic body is.
//
// Includes exercise_string.hpp (hence string.hpp, array.hpp, hash.hpp) and NOTHING ELSE,
// matching string_tu.phorm's `import string;`. In particular NOT <string> -- the point of the
// corpus is to compile the same program, and pstring IS the ported program.
//
// ONE PLACE THIS ROW IS NOT LIKE-FOR-LIKE, and it is stated rather than buried: the Phorm module
// owns the backtick interpolation handler, a COMPTIME MACRO with no C++ equivalent. The driver
// compiles the Phorm side with --define=NO_STRING_INTERP to gate it out, which removes the
// handler and its helpers -- measured at about 14% of a bare `import string;` (69.9 -> 59.9 ms,
// 206 -> 196 backend jobs). What remains on the Phorm side that this TU still does not have an
// equivalent for is small, but it is not zero.
//
// Kept in lockstep with string_tu.phorm: same calls, same order.
#include "exercise_string.hpp"

int main() {
    size_t acc = 0;
    acc += pbench::exercise_string();        // 391
    acc += pbench::exercise_string_view();   // 201
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form" and anything
    // else means "did not". 391 + 201 = 592. See array_tu.cpp for why a difference and not a
    // reduction.
    return static_cast<int>(acc) - 592;
}
