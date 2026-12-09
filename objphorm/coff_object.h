#pragma once

// ============================================================================
// objphorm -- an ObjectFile spelled as a relocatable x86-64 COFF object.
// ============================================================================
//
// What link.exe reads.
//
// Format: Microsoft PE/COFF specification, "COFF File Header (Object and Image)",
// "Section Table", "COFF Relocations", "COFF Symbol Table", "COFF String Table".
// One symbol-table entry per symbol, no auxiliary records.

#include <objphorm/object_file.h>

#include <cstdint>
#include <vector>

std::vector<uint8_t> serializeCoff(const ObjectFile& object);
