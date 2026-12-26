#pragma once

// ============================================================================
// The compiler's constant tables, read by vector code through LEA_TABLE_RC: an entry of the
// function's own constant pool in emitted code (jit_emitter_self.cpp), these bytes themselves in
// the interpreter.
// ============================================================================

#include <cstdint>
#include <vector>

// What LEA_TABLE_RC's imm names.
//
// PackDwords / PackQwords pack a 32-byte vector's kept lanes to its bottom, in order (a loop that
// stores some of its elements densely). Two parts:
//  - bytes [0, 64): eight dwords of ones, then eight of zeros. The 32 bytes at 32 - b are the
//    mask of the first b bytes of a vector.
//  - from kPackRows, 8 bytes a lane mask (256 rows of dword lanes, 16 of qword lanes): VPERMD's
//    eight dword indices, a byte each, the kept lanes' first (a qword is its two dwords).
enum class PoolTable : uint8_t { PackDwords, PackQwords };

constexpr int32_t kPackRows = 64;
constexpr uint8_t kPoolTableAlign = 32;

// The table's bytes, built once. Throws for an imm that names none.
const std::vector<uint8_t>& poolTableBytes(int64_t imm);
