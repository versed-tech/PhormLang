#pragma once
#include <transphorm/ir_instruction.h>   // VRegToInt

#include <cstddef>

// ============================================================================
// PHORM_VERIFY: every use reads a register that holds its own value.
// ============================================================================
//
// The allocator lets two overlapping names share a colour when they hold the SAME value, and
// three places decide "same value" by one relation, ifrules::buildCopyValues: the colourer's
// interference, the post-colouring verifier's excuse, the overlap audit's excuse -- and
// elideValueRedundantCopies deletes copies on it. Nothing checked the relation itself. This
// check does, from a different model.
//
// A forward MUST dataflow over the coloured IR, after phi destruction and the spills around
// calls, before RegRewrite: per colour, the set of value NAMES its register equals, and per
// spill slot the same. The transfer is written from what the emitted code does -- a full-width
// move carries its source's names, a narrow one does not, a dropped self-move adds the name, a
// spill and a reload carry them at the slot's unified width (spillSlotClasses), a call clears
// what it really clobbers -- and never from buildCopyValues, def counts or fn.typeOf's
// value-copy rule. A use of `u` whose register holds names, none of them `u`, is reported
// (`value-not-in-register`); a register of unknown content is only counted, since calls and
// #asm are modelled conservatively.
struct CFG;

struct RegisterNamesCensus {
    size_t unknownUses = 0;          // uses whose register held no known names
    size_t oneUnknownClassCopies = 0;   // COPYs valueCopySource unites with one class unknown
};

RegisterNamesCensus verifyRegisterNames(const CFG& cfg, const VRegToInt& gprColors,
                                        const VRegToInt& xmmColors, const VRegToInt& maskColors,
                                        bool useRsp);
