#pragma once

// Which struct field a memory access lies in, as one stable word: Instruction::fieldTag.
//
// An access through `p.v[i]` lies inside the field `v`: an index outside a fixed buffer is
// undefined (reference ch03, "Index range"). Once the address is folded the instruction no
// longer says so -- `[p + i*8 + 256]` may be element 0 of one field or element 32 of the one
// before -- so IRGen records the field, and alias analysis separates two different fields of
// one struct type (separatedByField, memory_location.h). LLVM's struct-path TBAA is the same fact.
//
// The word: a hash of the struct type's name (18 bits), the field's position plus one (11),
// and the log2 of the access's width (3). A NAME, not a type pointer: it goes into a cached
// module and is compared in another process. Two types whose names share a hash are taken for
// one, which is wrong only where a union also lays them over each other. The WIDTH guards the
// tag: a pass that makes one wide access out of several fields' keeps the first one's word,
// whose width then disagrees with the instruction's, and the tag says nothing. The vectorizers
// widen within a field, and set the new width (fieldTagOfWidth).

#include <cstddef>
#include <cstdint>
#include <string>

// The tag of a struct's field at position `field`, its width still to be set (fieldTagOfWidth).
// 0, unknown, for a position the word cannot hold.
uint32_t makeFieldTag(const char* structName, size_t field);

// `tag` for an access of `bytes` bytes; 0 when `tag` is 0 or `bytes` is no power of two up to 64.
uint32_t fieldTagOfWidth(uint32_t tag, size_t bytes);

// The width a tag was made for; 0 for the unknown tag.
size_t fieldTagBytes(uint32_t tag);

// Whether both are known, of one struct type, and of different fields.
bool differentFieldsOfOneStruct(uint32_t a, uint32_t b);

// For dumps: the type's hash and the field's position, `3f2a1.4`.
std::string describeFieldTag(uint32_t tag);
