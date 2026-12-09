#pragma once

// ============================================================================
// objphorm -- CodeView symbols for a COFF object (link /DEBUG reads them into the PDB).
// ============================================================================
//
// A procedure record per function, so a profiler or a debugger names an image's functions: the
// object's symbols are file-local, which a PDB does not carry, and without these records VTune
// and WinDbg see `func@0x...`. No types and no line tables yet: each procedure is its name, its
// start (relocated) and its length.

#include <cstdint>
#include <string>
#include <vector>

struct ObjectFile;

// One function: its symbol in the object (which names it and locates it) and its code bytes.
struct CodeViewProc {
    uint32_t symbol;
    uint32_t size;
};

// Adds a .debug$S section to `obj`: the object's name, the compiler record, then each of `procs`
// as an S_LPROC32 / S_END pair.
void addCodeViewSymbols(ObjectFile& obj, const std::string& objectName, const std::vector<CodeViewProc>& procs);
