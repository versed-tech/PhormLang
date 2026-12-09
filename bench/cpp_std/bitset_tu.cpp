// bitset_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for bitset. The
// exerciser bodies live in `exercise_bitset.hpp`; this file contributes only the RUNGS and the
// calls that instantiate over them.
//
// THE RUNGS ARE N, NOT ELEMENT TYPES, which is what this container adds to the corpus. A
// bitset has no element type; its only axis is N, and in the fixed-size set N SELECTS THE
// STORAGE TYPE through a std::conditional_t chain. So 8 / 16 / 32 / 128 is not four sizes of
// one struct -- it is one rung per storage branch (uint8_t, uint16_t, uint32_t, and the
// multi-word uint64_t), each a structurally different type. array_tu, deque_tu and
// small_array_tu hold their type axis fixed at three element types for the opposite reason:
// there the SHAPE is constant and only T moves.
//
// The growing set is not a template, so it is exercised once and contributes a fixed cost,
// the same role the baseline rung plays in the ladder.
//
// Includes exercise_bitset.hpp (hence bitset.hpp, array.hpp, memory.hpp, <bit>) and NOTHING
// ELSE, matching bitset_tu.phorm's `import bitset;`.
//
// Kept in lockstep with bitset_tu.phorm: same rungs, same order.
#include "exercise_bitset.hpp"

int main() {
    size_t acc = 0;
    acc += pbench::exercise_bitset<8>();      // uint8_t word
    acc += pbench::exercise_bitset<16>();     // uint16_t word
    acc += pbench::exercise_bitset<32>();     // uint32_t word
    acc += pbench::exercise_bitset<128>();    // uint64_t words, multi-word
    acc += pbench::exercise_bitset_dyn();     // the growing set, once
    // The same expression bitset_tu.phorm returns, so the exit codes are comparable, and 0
    // from both is the whole correctness claim. Predicted: 49 + 65 + 97 + 289 + 352 = 852.
    return static_cast<int>(acc) - 852;
}
