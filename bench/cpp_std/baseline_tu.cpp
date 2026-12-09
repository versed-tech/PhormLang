// baseline_tu.cpp -- the FIXED-COST floor for array_tu.cpp.
//
// Same include, zero instantiation. A C++ header instantiates nothing until it is used, so
// this measures exactly the parse-and-declare cost; subtracting it from array_tu leaves the
// template instantiation work. Paired with baseline_tu.phorm, which does the same for the
// Phorm side.
//
// It must track array_tu.cpp's include list exactly. If that file's includes change and
// this one does not, the subtraction silently starts measuring the difference in includes
// instead of the difference in work. That is why it includes exercise.hpp rather than
// array.hpp directly: the exerciser's own parse cost belongs to the floor, not to the
// instantiation being measured.
#include "exercise.hpp"

int main() { return 0; }
