// bits.hpp -- the one primitive of scripts/modules/bits.phorm that the ported containers
// use, for COMPILE-TIME comparison.
//
// A SEPARATE HEADER because the Phorm split is separate: `stable_array.phorm` imports
// `bits` rather than reimplementing the bit scan, and the port mirrors that. Same reasoning
// memory.hpp records -- the moment a second container needs ilog2, a copy pasted into
// stable_array.hpp becomes two definitions of one primitive.
//
// THE ZERO CASE IS REPRODUCED ARITHMETICALLY, NOT FROM THE DOC COMMENT. bits.phorm lowers
// ilog2 to `LZCNT rax, rcx` then `XOR rax, 63`, so x = 0 gives 64 ^ 63 = 127, not the 64 its
// comment claims. This header mirrors the INSTRUCTIONS, because the instructions are what the
// Phorm column actually executes and a port that "fixed" the discrepancy would be measuring a
// different function. stable_array never reaches it: its only call is ilog2((j / s0) + 1),
// whose argument is at least 1.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace pstd {

// floor(log2(x)) -- the position of the highest set bit. One instruction on both sides:
// std::countl_zero lowers to LZCNT on every compiler this corpus builds with, which is the
// same instruction bits.phorm writes by hand.
uint64_t ilog2(uint64_t x) {
    return static_cast<uint64_t>(63) ^ static_cast<uint64_t>(std::countl_zero(x));
}

}  // namespace pstd
