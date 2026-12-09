#pragma once
// Interpreter stores at an operand width. Shared by the MOV_MR family's handlers and the
// runtime ops that stand in for a run of such stores (MEM_FILL), which must write exactly
// what the stores they replace would have.

#include <cstdint>

static inline void storeSized(int64_t addr, int64_t val, uint8_t size) {
    switch (size) {
        case 1: *reinterpret_cast<int8_t*>(addr)  = static_cast<int8_t>(val);  break;
        case 2: *reinterpret_cast<int16_t*>(addr) = static_cast<int16_t>(val); break;
        case 4: *reinterpret_cast<int32_t*>(addr) = static_cast<int32_t>(val); break;
        default: *reinterpret_cast<int64_t*>(addr) = val; break;
    }
}
