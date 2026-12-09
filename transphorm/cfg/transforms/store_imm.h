#pragma once

// ============================================================================
// Store immediates -- `mov r, imm ; mov [m], r` as `mov [m], imm`.
// ============================================================================
//
// IRGen stores a constant by materializing it in a register and storing the register.
// When the store is the constant's only kind of use, the register form is a second
// instruction and a register for nothing: x86 stores an immediate directly (C7 /0, C6 /0
// for a byte), which is what gcc and clang emit for every constant store.
//
// A constant some other instruction also reads keeps its register, and its stores keep
// reading it: folding them would leave the materialization in place and only lengthen the
// stores. A qword store's immediate is 32 bits sign-extended, so a constant outside that
// range stays in a register too. A frame-slot store is left alone, as the load folds
// leave a slot-form load: frame finalization rewrites that form.
//
// Runs last among the SSA optimizations: store-to-load forwarding, dead-store
// elimination, SRA and the vectorizers match a store by its value REGISTER, and a
// constant's bits are read from its MOV_RI, which this removes.
//
// Not the read-modify-write fusion (`add [m], r`): there is no load here, so no
// store-forwarding question.

#include <cstddef>

struct CFG;

// Returns the number of stores rewritten. Off-switch: `store-imm-fold=0`.
size_t foldStoreImmediates(CFG& cfg);
