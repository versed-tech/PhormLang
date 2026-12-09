#include <inphorm/color_set.h>

#include <stdexcept>
#include <string>

void colorSetOutOfRange(int64_t c) {
    throw std::logic_error("ColorSet: colour " + std::to_string(c)
                           + " is outside 0..31 (or a class of more than 32 colours)");
}
