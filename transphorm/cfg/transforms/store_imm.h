#pragma once

// ============================================================================
// Store folds -- a value computed only to be stored, stored from what computes it.
// ============================================================================
//
// Two shapes, one rule: when every use of a register is a store of it, and the instruction
// that defines it has a store form of its own input, each store takes that input and the
// definition goes.
//
// - Immediates: `mov r, imm ; mov [m], r` as `mov [m], imm`. IRGen stores a constant by
//   materializing it in a register and storing the register; x86 stores an immediate
//   directly (C7 /0, C6 /0 for a byte), which is what gcc and clang emit for every constant
//   store. A qword store's immediate is 32 bits sign-extended, so a constant outside that
//   range stays in a register. A frame-slot store is left alone, as the load folds leave a
//   slot-form load: frame finalization rewrites that form.
// - Bits across the register files: `movq r, x ; mov qword [m], r` as `movsd [m], x`, and
//   `movd r, x ; mov dword [m], r` as `movss [m], x`. The store writes the same bytes from
//   the XMM register with one instruction and no GPR (LLVM's instcombine folds a store of a
//   bitcast the same way). SRA leaves the move where a double is read as a qword -- a by-value
//   argument staged as qword moves (arg-word-staging) reads a double struct's fields so -- and
//   the qword is only stored again into the outgoing area.
//
// A value some other instruction also reads keeps its register, and its stores keep reading
// it: folding them would leave the definition in place and only lengthen the stores.
//
// Runs last among the SSA optimizations: store-to-load forwarding, dead-store elimination,
// SRA and the vectorizers match a store by its value REGISTER, and a constant's bits are read
// from its MOV_RI, which this removes.
//
// Not the read-modify-write fusion (`add [m], r`): there is no load here, so no
// store-forwarding question.

#include <cstddef>

struct CFG;

// Returns the number of stores rewritten. Off-switch: `store-imm-fold=0`.
size_t foldStoreImmediates(CFG& cfg);

// Returns the number of stores rewritten. Off-switch: `store-bits-fold=0`.
size_t foldStoreCrossFileMoves(CFG& cfg);
