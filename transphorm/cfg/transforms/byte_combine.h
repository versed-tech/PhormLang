#pragma once

// ============================================================================
// Byte permutation recognition: bswap, wide loads, merged stores
// ============================================================================
//
// Every value is described byte by byte: for each of the eight bytes of the 64-bit register,
// whether it is zero, unknown, or byte k of one PROVIDER -- a register, or bytes at consecutive
// addresses off one base read in one memory state. Whole-byte shifts, rotates, byte masks,
// extensions, copies and bswap move bytes; or / xor / add of two values over the same provider
// combine them. When the bytes are the provider's in order the expression is the provider
// itself (for memory: one wide load); when they are reversed it is a bswap of it. Compilers
// commonly do this (byte providers in LLVM, store merging in gcc).
//
// Two consumers:
//   combineBytePermutations -- an or/xor/add or byte-rotate root whose bytes form the provider
//     in order or reversed becomes a register bswap, a wide load, or a wide load + bswap, with
//     an AND when some reversed bytes are zero -- from a register or from loads, the terms in
//     any order (bench/kernels/bytes_peep.phorm measures these shapes).
//   mergeByteStores -- consecutive narrow stores, each of a byte slice of one value, that
//     together write that value (or its reversal) become one wide store. The run rule is
//     LLVM's mergeTruncStores: the stores are consecutive memory accesses, so nothing between
//     them reads or writes memory.
//
// Both rewrite only the root (or the last store); the expression they replace is left to DCE.

#include <transphorm/cfg/cfg.h>

#include <cstddef>

class AnalysisManager;

// Both read MemorySSA for the memory state and refresh it after each rewrite.
size_t combineBytePermutations(CFG& cfg, AnalysisManager& am);
size_t mergeByteStores(CFG& cfg, AnalysisManager& am);
