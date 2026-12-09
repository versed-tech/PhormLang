#pragma once

#include <cstdint>

// The AVX compare predicate: the imm8 of VCMPSD / VCMPSS (Intel SDM, the VCMPPD
// predicate table). The low four bits pick the relation; bit 4 picks signaling vs
// quiet on a NaN, which changes an exception flag, never the result. O = ordered (false
// when either operand is a NaN), U = unordered (true then).
enum class AvxPred : uint8_t {
    EQ_OQ    = 0x00,
    LT_OS    = 0x01,
    LE_OS    = 0x02,
    UNORD_Q  = 0x03,
    NEQ_UQ   = 0x04,
    NLT_US   = 0x05,
    NLE_US   = 0x06,
    ORD_Q    = 0x07,
    EQ_UQ    = 0x08,
    NGE_US   = 0x09,
    NGT_US   = 0x0A,
    FALSE_OQ = 0x0B,
    NEQ_OQ   = 0x0C,
    GE_OS    = 0x0D,
    GT_OS    = 0x0E,
    TRUE_UQ  = 0x0F,
    NGE_UQ   = 0x19,
    NGT_UQ   = 0x1A,
    GE_OQ    = 0x1D,
    GT_OQ    = 0x1E,
};

// The predicate true exactly where `p` is false, a NaN operand included: bit 2 flips the
// relation and its ordering together (LT_OS and NLT_US, GT_OQ and NGT_UQ).
inline AvxPred avxPredNegated(AvxPred p) { return static_cast<AvxPred>(static_cast<uint8_t>(p) ^ 0x04); }
