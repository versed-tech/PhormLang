#pragma once
#include <cstdint>

// WHY a colour was forbidden, parallel to a value's forbid mask. A bare mask tells a colour
// failure "RAX,RCX,RDX are out" and not which rule put them there, which is the difference
// between a report you can act on and a register list you cannot. Bits, because a value can
// collect a forbid from more than one rule.
enum ForbidReason : uint32_t {
    FORBID_NONE            = 0,
    FORBID_OPERAND         = 1u << 0,  // the instruction pins/refuses this operand's register
    FORBID_ACROSS_CLOBBER  = 1u << 1,  // value is live ACROSS an instruction that writes it
    FORBID_ACROSS_CALL     = 1u << 2,  // live across a CALL, barred from that callee's real clobbers
    FORBID_LOW_BANK        = 1u << 3,  // a vector value held below 16 (a scalar, an op with no EVEX form)
    FORBID_RETURN_PAIR     = 1u << 4,  // live while a call's pair return waits in XMM0:XMM1 (SysV)
};
