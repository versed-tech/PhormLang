#pragma once

#include <cstdint>
#include <string>

// `#asm` names -- mnemonics (`MOV` / `mov`), the `lock` prefix, the `fs:` / `gs:` segment
// names -- match ASCII case-insensitively, the way the encoder-row match does.

// Is `s` the name `lowerLit` (given in lowercase), ignoring case?
bool asmNameIs(const char* s, const char* lowerLit);

// `s` in lowercase (ASCII).
std::string asmNameLower(const char* s);

// An EVEX mnemonic naming a table row's instruction with its lane width spelled out
// (`vmovdqa32` / `vmovdqa64` are VMOVDQA's EVEX forms, as gcc and objdump write a move to or
// from xmm16..31). Unmasked, the lane width changes nothing; under a write mask it is the
// lane the mask selects, so it must match the row's (maskLaneBytes).
struct AsmEvexLaneAlias {
    const char* evex;       // the spelling, lowercase
    const char* row;        // the row's mnemonic
    uint8_t     laneBytes;  // 4 or 8
};

// The alias `lower` (lowercase) spells, or nullptr when it is not one.
const AsmEvexLaneAlias* asmEvexLaneAlias(const char* lower);
