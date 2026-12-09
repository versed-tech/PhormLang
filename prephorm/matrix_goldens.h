#pragma once

// ============================================================================
// Encoder matrix goldens -- prephorm writer
// ============================================================================
//
// After a clean inference + self-check run, optionally dump a text golden
// file of (op, size, regs, expected bytes) assembled via FASM. conphorm
// loads that file and checks emit_instr without needing FASM.DLL.
//
// Format: see matrix_goldens.cpp header comment / the generated file.

#include <prephorm/emit.h>   // EmitEntry

#include <string>
#include <vector>

// Write goldens for every FasmKind that has an emit_instr-comparable
// collector (or an explicit skip: JCC/JMP Rel32, MEM_LOAD_EXTEND).
// Unhandled kinds fail loud. Requires fasm_init() still live.
bool write_matrix_goldens(const char* path,
                          const std::vector<EmitEntry>& entries,
                          std::string& error);
