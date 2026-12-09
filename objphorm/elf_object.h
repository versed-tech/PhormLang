#pragma once

// ============================================================================
// objphorm -- an ObjectFile spelled as a relocatable x86-64 ELF object (ET_REL).
// ============================================================================
//
// What a Linux linker reads. Format: System V ABI,
// "Object Files", and its AMD64 supplement, "Relocation Types". Relocations are RELA: the
// addend a model field holds moves into r_addend and the field is written as zeros.

#include <objphorm/object_file.h>

#include <cstdint>
#include <vector>

std::vector<uint8_t> serializeElf(const ObjectFile& object);
