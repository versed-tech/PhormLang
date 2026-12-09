#pragma once

// ============================================================================
// Byte-REX + wrapper stress checks
// ============================================================================
//
// After EncRow inference + the usual probe self-check, run extra FASM
// round-trips that the tiny inference probe set deliberately omits:
// size=1 encodings into spl/bpl/sil/dil (low3 ∈ [4,7]), which require a
// mandatory REX so they do not decode as ah/ch/dh/bh.
//
// Full `emit_instr` / SelfEmitKind wrapper coverage (SETCC_ZEXT with
// production size=8) lives in conphorm -- prephorm links cophorm only and
// cannot call `emit_instr` (needs generated kEncTable in inphorm). The SETCC
// check here mirrors emit_instr's SETCC size=1 force against the *inferred* row.

#include <inphorm/instr_table.h>

#include <prephorm/infer.h>

#include <string>

// Returns true on success. On failure, `error` describes the mismatch.
bool stresscheck_byte_rex(const InstrDesc& d, const InferResult& ir,
                          std::string& error);
