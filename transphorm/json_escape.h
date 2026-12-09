#pragma once
#include <iosfwd>

// `s` as a JSON string literal, quotes included: control characters, quote and backslash escaped,
// everything else passed through as UTF-8 (no surrogate-pair normalisation). Null writes "".
// One escaper for the AST's JSON (ast_json.cpp, where it is defined) and the LSP's
// (lsp_intrinsics.cpp).
void writeJsonString(std::ostream& os, const char* s);
