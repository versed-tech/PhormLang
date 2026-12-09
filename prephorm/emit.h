#pragma once

// ============================================================================
// prephorm output emitter -- writes inphorm/enc_table.gen.cpp
// ============================================================================
//
// Given a vector of (Op, InferResult) for every prephorm-supported
// Op in kInstrTable[], emit a fresh `enc_table.gen.cpp` to a stream.
// Both `kEncTable[]` (one EncDesc per Op, in enum order) and
// `kEncodingPool[]` (the EncRows the EncDescs index into) are
// regenerated in their entirety -- no incremental updates.

#include <inphorm/ir_ops.h>

#include <prephorm/infer.h>

#include <cstdio>
#include <utility>
#include <vector>

// One row in the result list -- pairs an Op with its inferred row.
// `result.ok` decides whether the row is included in the pool;
// failing rows still appear in kEncTable[] as `EncKind::NONE`.
struct EmitEntry {
    Op          op;
    InferResult result;
};

// Write the full contents of `enc_table.gen.cpp` to `out`. Caller is
// responsible for opening / closing the file. Returns the byte count
// written (for logging).
size_t emit_enc_table(std::FILE* out, const std::vector<EmitEntry>& entries);
