#pragma once

// The global a GLOBAL_ADDR names, for a pass that has only the address: what lets a CFG pass
// bound an access to a global (a table read the vectorizer runs in every lane).

#include <transphorm/ISymbol.h>

#include <cstdint>

struct CompileContext;    // compile_context.h
struct GlobalVariable;    // ir_core.h

// The global a GLOBAL_ADDR's (module, module-local offset) lies in, resolved as the address
// is (a dep's block, else the unit's own), or null outside every variable.
const GlobalVariable* globalAt(const CompileContext& ctx, ISymbol module, int64_t offset);
