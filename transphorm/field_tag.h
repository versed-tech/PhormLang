#pragma once

// Which struct fields a memory access lies in, as one word: Instruction::fieldTag.
//
// An access through `p.v[i]` lies inside the field `v`: an index outside a fixed buffer is
// undefined (reference ch03, "Index range"). Once the address is folded the instruction no
// longer says so -- `[p + i*8 + 256]` may be element 0 of one field or element 32 of the one
// before -- so IRGen records the field, and alias analysis separates two different fields of
// one struct type (separatedByField, memory_location.h). LLVM's struct-path TBAA is the same fact.
//
// A PATH, not one field: `s.kin.M[i]` lies in the field `kin` of s's type and in the field `M`
// of kin's. Beside a store to `s.md[j]` only the outer step tells them apart, beside `kin.S[j]`
// through a pointer to the inner struct only the inner one. A path starts at the pointer or
// variable the access went through, and starts again below a union, whose arms share bytes.
//
// The word: the path's number in a table of the process, and the log2 of the access's width (the
// low 3 bits). A number means nothing in another process, so a module stores the path itself
// (writeFieldTag). A step names its struct type by a hash of the type's module and name (21
// bits) with the field's position plus one (11). A struct cannot contain its own type, so a path
// that seems to name one twice has two types of one hash: the outer steps are dropped then, and
// the types on one path never share a hash. The WIDTH guards the tag: a pass that makes one wide
// access out of several fields' keeps the first one's word, whose width then disagrees with the
// instruction's, and the tag says nothing. The vectorizers widen within a field, and set the new
// width (fieldTagOfWidth).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The tag of field number `field` of the struct type `name` of `module` ("" for a script's), an
// object that itself lies in `outer` (0: nothing known of where it lies), its width still to be set (fieldTagOfWidth). 0, unknown, for a
// position a step cannot hold.
uint32_t makeFieldTag(uint32_t outer, const char* module, const char* name, size_t field);

// `tag` for an access of `bytes` bytes; 0 when `tag` is 0 or `bytes` is no power of two up to 64.
uint32_t fieldTagOfWidth(uint32_t tag, size_t bytes);

// The width a tag was made for; 0 for the unknown tag.
size_t fieldTagBytes(uint32_t tag);

// Whether both are known and some struct type is on both paths with different fields. With
// `innermostOnly`, only the last step of each is looked at.
bool differentFieldsOfOneStruct(uint32_t a, uint32_t b, bool innermostOnly);

// For dumps: each step's type hash and field position, outermost first, `3f2a1.4/159d4.28`.
std::string describeFieldTag(uint32_t tag);

// A tag in a module: one byte for the unknown tag, else one and four for each step.
void writeFieldTag(std::vector<uint8_t>& out, uint32_t tag);
uint32_t readFieldTag(const uint8_t* data, size_t& offset, size_t dataSize);
