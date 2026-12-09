#pragma once

// ============================================================================
// What a static library needs from the program that links it.
// ============================================================================
//
// Built with the library's object (buildAotLibraryObject) and carried in its pmod
// (SECTION_STATIC_LIBRARY), so the final `--aot` compile that imports the module knows the
// archive to link, the hooks to run, and the symbols it must define for the library's code: the
// functions it calls and does not own, the ids (`phorm_fid$<name>`) and dispatch slots
// (`phorm_slot$<name>`) it takes, and the other modules' global blocks it addresses.

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct AotLibraryManifest {
    // A function whose code is only in the archive (its pmod carries no IR for it), with the
    // facts a caller's compile needs and can no longer read from its body.
    struct Owned {
        std::string name;                // its link name, its call name
        bool maySuspend = false;         // computeMaySuspendAttributes, in the library's compile
        bool maySuspendInActor = false;
    };
    std::string archive;                 // the archive's file name, beside the pmod
    bool linksCompiler = false;          // its code calls the compiler at run time
    std::vector<std::string> required;   // functions it calls and does not own (link names)
    std::vector<std::string> ids;        // functions whose `phorm_fid$<name>` it reads
    std::vector<std::string> slots;      // functions whose `phorm_slot$<name>` it addresses
    std::vector<std::string> globals;    // other modules whose `phorm_globals$<module>` it addresses
    std::string init, thaw, entry, exit, fini;   // its hooks' link names; empty when it has none
    std::string ehFrames;                // SysV: its unwind frames' symbol, for the image to register
    // What its code was compiled against, which it baked in -- other modules' struct layouts,
    // their global offsets, their functions' names: the compiler, and every module in its import
    // closure by source hash. An image built against anything else refuses to link it.
    uint64_t compilerHash = 0;
    std::vector<std::pair<std::string, uint64_t>> builtAgainst;   // (module, sourceHash)
    std::vector<Owned> owned;
    // Modules whose base in the per-thread block its code adds (`phorm_tlsbase$<module>`): the
    // final image lays the block out.
    std::vector<std::string> tls;
    // Its actor / coroutine bodies' frame destructors, (body, destructor) by link name, which the
    // image registers by id for teardown.
    std::vector<std::pair<std::string, std::string>> frames;

    // Built with --preempt: the module's charging versions
    // for actor code, a second archive member. What an image linking them must provide is kept
    // apart from the module's own, so a program whose actors never reach the library needs none
    // of it -- not even the other modules' charging versions these call.
    struct Charging {
        std::vector<std::string> versions;        // plain mangled names with a charging version
        std::vector<std::string> calledModules;   // whose charging versions they call
        bool callsIndirect = false;
        std::vector<std::string> required, ids, slots;   // as above, for the charging member
        std::string ehFrames;                     // SysV: the charging member's unwind frames
        std::vector<Owned> owned;                 // the charging versions, by link name
    };
    bool hasCharging = false;
    Charging charging;
};

// The section's bytes: each string a u32 length then its bytes, each list a u32 count then its
// strings, in the field order above (linksCompiler one byte, compilerHash a u64, builtAgainst a
// u32 count then each module's string and u64 hash, owned a u32 count then each name and one
// byte of flags: bit 0 maySuspend, bit 1 maySuspendInActor, then tls as a list, then frames a
// u32 count then each pair's two strings), then one byte hasCharging and, when set, the charging
// member: versions, calledModules, one byte callsIndirect, required, ids, slots, ehFrames, owned).
void writeAotLibraryManifest(const AotLibraryManifest& manifest, std::vector<uint8_t>& out);
// Reads what writeAotLibraryManifest wrote. False, with `error`, when the bytes are not that.
bool readAotLibraryManifest(const uint8_t* data, size_t size, AotLibraryManifest& out,
                            std::string& error);
