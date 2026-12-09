#pragma once

// ============================================================================
// LSP Intrinsics — compiler-as-library surface for language-server scripts
// ============================================================================
// Exposes the compiler hooks a Phorm-native LSP server in `lsp_server.phorm`
// needs.
//
// Two families of intrinsics:
//
//   phorm_compile_json(source, len) -> char*
//     Legacy JSON-producing compile. Returns a JSON string with diagnostics,
//     tokens, and nested AST. Owned by thread-local storage, valid until the
//     next call. See ast_json.cpp for the exact shape.
//
//   phorm_compile(source, len) -> size_t
//     Binary-blob-producing compile. Runs lex + parse + type-check, populates
//     thread-local state accessed via the phorm_compile_* accessors below.
//     Returns the AST blob size (0 means no AST was produced — typically a
//     hard parse failure before any node was formed).
//
//     The AST blob is a self-contained binary format:
//
//       { u32 strings_size, strings_buf,
//         u32 types_size,   types_buf,
//         u32 ast_size,     ast_buf }
//
//     `strings_buf` holds {u32 length, utf8 bytes} records packed back-to-back.
//     `types_buf`   holds structural TypeInfo records (kind, name-offset,
//                   base-offset, size, alignment, fields...) packed back-to-back.
//     `ast_buf`     holds the standard Node serialization (from ast_ser_des.cpp)
//                   with `includeEndPosition = true`. String/type refs in the
//                   AST are u32 offsets into strings_buf / types_buf. UINT32_MAX
//                   is the null sentinel.
//
//   phorm_resolve_module(name) -> char*
//     Resolves a module name to a source-file path using PHORM_MODULES_PATH
//     and exe-relative directories. Returns null if not found.

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

// -------- JSON-based compile (kept alongside the binary path) --------
const char* phorm_compile_json(const char* source, size_t len);

// -------- Binary-blob compile + accessors --------
// Runs the pipeline once; populates thread-local state for the accessors.
// Returns the AST blob size in bytes (0 on total failure).
size_t       phorm_compile(const char* source, size_t len);
// Same as phorm_compile, for the source of the file at `path`: diagnostics name the file, and its
// imports resolve as a run of that file resolves them (its directory on the module path).
size_t       phorm_compile_at(const char* source, size_t len, const char* path, size_t pathLen);
// Same as phorm_compile, but additionally populates the resolutions and
// UFCS sections of the AST blob. Use from Phorm via `_compile_with_lsp`.
// `moduleName` (may be null/zero-length) tells the parser the source IS
// that module, so its decls carry that module's provenance — see
// the comment on Runtime::parse for the rationale.
size_t       phorm_compile_with_lsp(const char* source, size_t len,
                                     const char* moduleName, size_t moduleNameLen);

// AST blob
const uint8_t* phorm_compile_ast_data();
size_t         phorm_compile_ast_size();

// Diagnostics (severity: 0=error, 1=warning, 2=note)
size_t      phorm_compile_diag_count();
int32_t     phorm_compile_diag_severity(size_t i);
int32_t     phorm_compile_diag_start_line(size_t i);
int32_t     phorm_compile_diag_start_col(size_t i);
int32_t     phorm_compile_diag_end_line(size_t i);
int32_t     phorm_compile_diag_end_col(size_t i);
const char* phorm_compile_diag_message(size_t i);

// Tokens (kind is a Token::Type enum value; text is NUL-terminated, valid
// until the next phorm_compile call)
size_t      phorm_compile_token_count();
int32_t     phorm_compile_token_kind(size_t i);
int32_t     phorm_compile_token_start_line(size_t i);
int32_t     phorm_compile_token_start_col(size_t i);
int32_t     phorm_compile_token_end_line(size_t i);
int32_t     phorm_compile_token_end_col(size_t i);
const char* phorm_compile_token_text(size_t i);

// The language's reserved words (KeywordRegistry::all), contextual keywords
// (KeywordRegistry::contextual) and built-in type names (TypeRegistry::primitiveTypeNames), by
// index; the text lives as long as the process.
size_t      phorm_compile_keyword_count();
const char* phorm_compile_keyword(size_t i);
size_t      phorm_compile_contextual_count();
const char* phorm_compile_contextual(size_t i);
size_t      phorm_compile_type_name_count();
const char* phorm_compile_type_name(size_t i);

// -------- Module resolution --------
const char* phorm_resolve_module(const char* moduleName);

// -------- Verifier lab --------
//
// Compile `source` with PHORM_VERIFY invariant checks active and return a
// structured violation report ("VERIFY OK\n" when clean). Used by `verify`
// in compiler.phorm — the Phorm-hosted lab's correctness oracle. `phase` < 0
// is the -O2 pipeline, 0..8 the pass ladder (phaseLadderConfig). The returned
// char* is an Array<char>-formatted buffer for the string module's `adopt`;
// a compile error comes back as "ERROR:\n" plus the diagnostics.
const char* phorm_compile_verify(const char* source, size_t len, int phase);

// Print / reset the cumulative pipeline-timing breakdown (Parse, TypeCheck,
// IRGen, CFG Pipeline, JIT, Execute) maintained in Runtime::timings. Exposed
// to Phorm via compiler.phorm's `print_timings()` / `reset_timings()` to
// profile module compilation. Registered in the intrinsic_natives table so
// they run native under JIT instead of trampolining into the interpreter.
void phorm_print_timings();
void phorm_reset_timings();

// Open / close a CompileSession on the module store for a Phorm caller that compiles
// repeatedly (compiler.phorm's CompileSession). The handle is an owned CompileSession*;
// closing null is a no-op.
uint8_t* phorm_compile_session_open();
void phorm_compile_session_close(uint8_t* handle);

#ifdef __cplusplus
}
#endif
