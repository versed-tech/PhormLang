#pragma once

#include <inphorm/vreg.h>

#include <platphorm/flat_map.h>

#include <cstdint>

// Hash containers keyed by a register, for a few registers of many: where most of a function's
// registers have a value, a vector indexed by the number is the cheaper table.
template <>
struct FlatHash<VReg> {
    static constexpr bool exact = true;   // two VRegs are equal when their numbers are
    static uint32_t tag(VReg v) { return v.num(); }
};

template <typename V>
using VRegMap = FlatMap<VReg, V>;
using VRegSet = FlatSet<VReg>;
