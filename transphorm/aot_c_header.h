#pragma once

// ============================================================================
// The C header of a shared library.
// ============================================================================
//
// `phorm --aot-shared mod.phorm -o <library>` writes `mod.h` beside the library: what a C caller
// includes to call it. Each export's prototype, with C types for Phorm's; every struct a caller
// needs by value, defined in dependency order, with compile-time checks of its size and of each
// field's offset against Phorm's layout; payload-free enums as their tag type plus a constant per
// variant; a typedef per function-pointer type; and an opaque declaration for a type a caller
// only ever holds a pointer to.

#include <transphorm/aot_image.h>
#include <transphorm/ISymbol.h>

#include <filesystem>
#include <string>
#include <vector>

class TypeRegistry;

// The text of `module`'s header, for the exports aotSharedExports returned. `library` names the
// file in its banner.
std::string aotCHeader(const TypeRegistry& types, ISymbol module,
                       const std::vector<AotExport>& exports, const std::string& library);

// Writes aotCHeader to `header`.
void writeAotCHeader(const TypeRegistry& types, ISymbol module,
                     const std::vector<AotExport>& exports, const std::string& library,
                     const std::filesystem::path& header);
