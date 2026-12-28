#pragma once

#include <transphorm/build_settings.h>   // the overrides -> the name's fingerprint

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

// Magic number and version
constexpr char PMOD_MAGIC[4] = {'P', 'M', 'O', 'D'};
constexpr uint16_t PMOD_VERSION_MAJOR = 0;
constexpr uint16_t PMOD_VERSION_MINOR = 1;

// A content hash for cache invalidation: a module's source (PmodHeader::sourceHash) and the
// compiler binary (getCompilerHash). Any changed byte changes it.
uint64_t hashSource(const char* data, size_t length);

// Hash of the compiler binary: the running executable, or the one named by
// setCompilerHashExecutable. Computed once on first call.
// Implemented in module_format.cpp to avoid pulling windows.h into headers.
uint64_t getCompilerHash();

// Name the executable getCompilerHash hashes. A harness that runs the compiler in-process
// (conphorm) names the compiler's own executable, so the pmods it writes and loads are the
// compiler's. Throws if that file cannot be read, or if the hash was already computed.
void setCompilerHashExecutable(const std::string& exe);

// Config-specific module filename prefix (set via preprocessor):
// "" for Release, "debug." for Debug, "releaseasan." for Release+ASan.
#ifndef PHORM_MODULE_PREFIX
#define PHORM_MODULE_PREFIX ""
#endif

// Build the module filename. Composition is:
//   [config-prefix][opt-prefix][override-fingerprint.]<moduleName>.pmod
//
// config-prefix is the build config (debug/releaseasan/empty for release).
// opt-prefix encodes the optimization level: nothing for O0, "O1." for O1,
// "O2." for O2. Functions in the resulting pmod are uniformly pipelined at
// that level, so the importing script can skip its own pipeline pass over them.
// override-fingerprint is there only when this run overrides something that changes
// the code (moduleOverrides): a ModuleOutput flag, a define, a target other than this
// machine's default. What the default IS on this machine is not in the name; the file
// records it, and one built for another target is recompiled (build_settings.h).
//
// `optLevel` is taken as int to avoid pulling phorm_runtime.h (which owns
// the OptLevel enum) into this low-level header. Callers static_cast.
// No default -- every call site must be explicit about which level it wants
// (a default would let the helper use 0 while the runtime is at a higher
// level).
inline std::string getModuleFilename(const std::string& moduleName, int optLevel) {
    std::string prefix = PHORM_MODULE_PREFIX;
    switch (optLevel) {
        case 0: break;             // O0 — no opt prefix
        case 1: prefix += "O1."; break;
        case 2: prefix += "O2."; break;
        default: break;
    }
    // An overridden config (e.g. PHORM_SKIP_CSE=1) gets its OWN cached pmod -- A/B
    // reuses both, no manual purge.
    if (const uint32_t fp = moduleOverridesFingerprint(moduleOverrides())) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "f%08x.", fp);
        prefix += buf;
    }
    return prefix + moduleName + ".pmod";
}

// ============================================================================
// Builtin Type IDs (0-63 reserved)
// ============================================================================

enum BuiltinTypeId : uint32_t {
    // Special
    TYPE_VOID       = 0,
    TYPE_NULL       = 1,
    TYPE_AUTO       = 2,
    TYPE_CHAR_ALIAS = 3,  // Distinct from TYPE_I8 so reader can map back to t_char
    // Sentinel for in-memory nullptr (an unset / "no type recorded"
    // TypeInfo* on an AST node). Distinct from TYPE_VOID so that the
    // reader can faithfully reconstruct `nullptr` vs `t_void`. This
    // matters for macro-kernel template bodies: astHash branches
    // on null-vs-set for nullable type fields (VAR_DECL.typeInfo,
    // LITERAL.type, CAST_EXPR.targetType), and the write-side hash
    // must equal the load-side hash after a pmod roundtrip.
    TYPE_NULLPTR    = 4,

    // Signed integers
    TYPE_I8         = 8,
    TYPE_I16        = 9,
    TYPE_I32        = 10,
    TYPE_I64        = 11,

    // C-TYPE ALIASES, distinct ids for the same reason int/size_t have them:
    // they are HOST-SIZED, so on any given platform each collapses onto a
    // fixed-size type, and encoding them AS that type loses the name. A mangled
    // signature is spelled from type names, so a module function or extern
    // declared with one would come back from a pmod mangled differently than the
    // CALL that referenced it (`crc32@ulong@u8*@u32` against a registration made
    // under `@u32@u8*@u32`).
    //
    // The eight of them are split across the two free runs (12-15 and 20-23)
    // purely because that is where the gaps are. These ids are OPAQUE TAGS: the
    // run an id sits in carries no meaning, so `uchar` below is not a statement
    // about signedness.
    TYPE_SHORT      = 12,
    TYPE_LONG       = 13,
    TYPE_LONGLONG   = 14,
    TYPE_UCHAR      = 15,

    // Unsigned integers
    TYPE_U8         = 16,
    TYPE_U16        = 17,
    TYPE_U32        = 18,
    TYPE_U64        = 19,

    // The rest of the C-type aliases -- see the note above.
    TYPE_USHORT     = 20,
    TYPE_UINT       = 21,
    TYPE_ULONG      = 22,
    TYPE_ULONGLONG  = 23,

    // Floating point
    TYPE_F32        = 24,
    TYPE_F64        = 25,

    // Platform-size types (distinct IDs to avoid aliasing with fixed-size types)
    TYPE_INT_ALIAS  = 26,  // int — distinct from TYPE_I32 even when same size
    TYPE_SIZE_T_ALIAS = 27,  // size_t — distinct from TYPE_U64 even when same size
    // float / double -- distinct from TYPE_F32 / TYPE_F64 for the same reason: sharing
    // an id would bring every f64 back from a pmod as `double`.
    TYPE_FLOAT_ALIAS  = 28,
    TYPE_DOUBLE_ALIAS = 29,

    // Other primitives
    TYPE_BOOL       = 32,

    // char* — the ubiquitous C-string pointer, promoted to a first-class builtin
    // id so it round-trips as a stable builtin (like int/bool) rather than a
    // per-module compound pointer entry. Encoded/decoded by module_writer/reader
    // (all OTHER pointer types stay compound) and consumed by the comptime define
    // registry (comptime_defines.h). NOT the same as t_char_ptr's per-Runtime
    // in-memory typeId (a byId_ index) — this is the serialized/stable id.
    TYPE_CHARPTR    = 33,

    // (40-47 unassigned.)

    // Higher-order types
    TYPE_COROUTINE  = 48,
    TYPE_GENERATOR  = 49,
    TYPE_ACTOR      = 50,
    TYPE_EXECUTABLE_RESULT = 51,

    // Macro kernel -- opaque comptime handle into the SyntaxArena.
    // A `Syntax` value never leaves comptime, so it has no runtime
    // representation past its 8-byte handle.
    TYPE_SYNTAX     = 52,

    // Compound type markers (combined with base type)
    TYPE_POINTER    = 56,
    TYPE_ARRAY      = 57,
    TYPE_UMAP       = 58,
    TYPE_OMAP       = 59,
    TYPE_USET       = 60,
    TYPE_OSET       = 61,

    FIRST_CUSTOM_TYPE = 64,
};

// Platform-dependent aliases
namespace detail {
    constexpr uint32_t signedTypeForSize(size_t bytes) {
        return (bytes == 1) ? TYPE_I8 :
               (bytes == 2) ? TYPE_I16 :
               (bytes == 4) ? TYPE_I32 : TYPE_I64;
    }
    constexpr uint32_t unsignedTypeForSize(size_t bytes) {
        return (bytes == 1) ? TYPE_U8 :
               (bytes == 2) ? TYPE_U16 :
               (bytes == 4) ? TYPE_U32 : TYPE_U64;
    }
}

constexpr uint32_t TYPE_INT    = TYPE_INT_ALIAS;
constexpr uint32_t TYPE_CHAR   = TYPE_CHAR_ALIAS;
constexpr uint32_t TYPE_SIZE_T = TYPE_SIZE_T_ALIAS;
constexpr uint32_t TYPE_FLOAT  = TYPE_FLOAT_ALIAS;
constexpr uint32_t TYPE_DOUBLE = TYPE_DOUBLE_ALIAS;

// Type reference encoding
// Bit 31 set = named type (string ID in lower 31 bits)
// Bit 31 clear, < FIRST_CUSTOM_TYPE = builtin type
// Bit 31 clear, >= FIRST_CUSTOM_TYPE = custom type index
constexpr uint32_t TYPE_NAMED_FLAG = 0x80000000;
constexpr uint32_t TYPE_ID_MASK    = 0x7FFFFFFF;

inline bool isBuiltinTypeId(uint32_t id) { return (id & TYPE_NAMED_FLAG) == 0 && id < FIRST_CUSTOM_TYPE; }
inline bool isNamedTypeId(uint32_t id) { return (id & TYPE_NAMED_FLAG) != 0; }
inline uint32_t getNameStringId(uint32_t id) { return id & TYPE_ID_MASK; }
inline uint32_t makeNamedTypeId(uint32_t stringId) { return stringId | TYPE_NAMED_FLAG; }

// ============================================================================
// Module Type and Flags
// ============================================================================

// Module type (stored in low 8 bits of header flags field)
enum ModuleType : uint8_t {
    MODTYPE_EXECUTABLE      = 0,    // Standalone program (requires main)
    MODTYPE_LIBRARY         = 1,    // Interpreted library module (no main required)
};

// Module flags (stored in high 24 bits of header flags field)
enum ModuleFlags : uint32_t {
    MODULE_NONE       = 0,
    MODULE_HAS_MAIN   = 1 << 8,     // Has main() entry point
    MODULE_HAS_INIT   = 1 << 9,     // Has module initializer
    MODULE_HAS_ACTORS = 1 << 10,    // Uses actor system
    // String ids are process ISymbol indices and the string sections are empty. Only for an
    // image that never leaves the process (a spec payload): an index means nothing elsewhere.
    MODULE_SYMBOL_STRINGS = 1 << 11,
    // Custom type ids index the session's shared payload type dictionary and the type
    // sections are empty. Same scope as MODULE_SYMBOL_STRINGS, which it requires.
    MODULE_SHARED_TYPES = 1 << 12,
    // Low 8 bits reserved for ModuleType
    MODULE_TYPE_MASK  = 0xFF,
    MODULE_FLAGS_MASK = 0xFFFFFF00,
};

inline ModuleType getModuleType(uint32_t flags) {
    return static_cast<ModuleType>(flags & MODULE_TYPE_MASK);
}

inline uint32_t getModuleFlags(uint32_t flags) {
    return flags & MODULE_FLAGS_MASK;
}

inline uint32_t makeModuleFlags(ModuleType type, uint32_t flags) {
    return static_cast<uint32_t>(type) | (flags & MODULE_FLAGS_MASK);
}

// ============================================================================
// Section Table
// ============================================================================

// Ordered by availability along the compile timeline: the INTERFACE sections
// are everything a dependent compiles against -- writable when the front-end is
// done, folded by interfaceHash, byte-stable across backend runs. The two INTERNAL
// symbol tables (the strings/types the IR bodies reference, minus what the
// interface already holds) are the LAST sections writable at front-end-done -- not
// interface, so not hashed. The IR + data sections are the only backend-produced
// output. Section values are just tags (the section table is offset-indexed and
// matched by name), so this ordering is documentary; `compilerHash` invalidates
// pmods from another build, so renumbering needs no version bump.
enum SectionType : uint32_t {
    // --- Interface (front-end) sections ---
    SECTION_INTERFACE_STRINGS = 1,   // interface string partition (ids [0..N))
    SECTION_INTERFACE_TYPES   = 2,   // interface type partition (ids [0..NT))
    SECTION_INTERFACE         = 3,   // exported signatures
    SECTION_DEPENDENCIES      = 4,
    SECTION_AST               = 5,   // generic type/function template ASTs
    SECTION_TEMPLATES         = 6,   // macro-kernel quote { ... } template bodies
    // --- Last front-end-writable sections: internal symbol tables the IR
    //     references (ids [N..M) / [NT..MT)), appended by loadIR ---
    SECTION_INTERNAL_STRINGS  = 7,
    SECTION_INTERNAL_TYPES    = 8,
    // Internal (non-exported) function + global metadata that collectInternals
    // derives from the POST-pipeline IR (synthesized dtors etc. appear here). Kept
    // OUT of SECTION_INTERFACE so the interface -- and interfaceHash -- is truly
    // IR-independent: an early-interface publish (front-end only) simply omits this
    // section, and a dependent picks the metadata up later from the full pmod when
    // it materializes bodies. Not folded by interfaceHash.
    SECTION_INTERNAL_META     = 9,
    // Module-own globals (name/type/offset/size) referenced by generic template
    // bodies + used for global-data layout. Apart from the folded AST section
    // because codegen synthesizes module-own globals (float/double constants)
    // during the pipeline, so folding them would make the AST section -- and
    // interfaceHash -- IR-dependent. Not folded. Absent for an
    // interface-only publish (no IR).
    SECTION_TEMPLATE_GLOBALS  = 10,
    // --- Backend / implementation sections ---
    SECTION_RODATA            = 11,  // Read-only data (raw bytes)
    SECTION_DATA              = 12,  // Initialized mutable data (DataSectionHeader + raw bytes)
    SECTION_BSS               = 13,  // Future: uninitialized data (size only)
    SECTION_IR                = 14,
    SECTION_DEBUG             = 15,  // Future: debug info
    // Per-exported-function facts the BACKEND derives: purity (FN_PURE / FN_CONST) and
    // FN_TERMINATES, from inferPurity at the end of synthesizeBackendTail. Apart from
    // SECTION_INTERFACE for the same reason as SECTION_TEMPLATE_GLOBALS: in the exported
    // FunctionEntry flags they would make interfaceHash differ between the front-end
    // publish and the final pmod, recompiling every dependent on the next run. Not
    // folded into interfaceHash; hashed on its own as PmodHeader::factsHash.
    // The reader merges the bits back into each function's flags.
    SECTION_FUNCTION_FACTS    = 16,
    // A module built as a static library (`--aot-static`): its archive
    // and what the program linking it must provide (AotLibraryManifest). Absent otherwise. Not
    // folded into interfaceHash: it changes when the library's code does, not its interface.
    SECTION_STATIC_LIBRARY    = 17,
    // A module's charging build cached on disk: what its
    // versions are, whose it calls, whether it calls indirectly (ChargingRecord). Absent otherwise.
    // Not folded into interfaceHash.
    SECTION_ACTOR_CHARGING    = 18,
    // Each exported function's inferred BorrowFacts (borrow_facts.h): a uint32_t count, then
    // per function its mangled-name string id, a uint16_t result count, a uint16_t store
    // count, a uint16_t frees count, the result refs, two refs per store, then per free a ref and
    // a uint32_t part string id (0: the whole), each ref encodeBorrowRef's uint16_t. A
    // FRONT-END fact (the type check infers it), so folded into interfaceHash: a changed fact
    // recompiles dependents, a body edit that leaves the facts alone does not.
    SECTION_BORROW_FACTS      = 19,
    // The same for the module's INTERNAL functions (collectInternals), whose names are in the
    // internal string partition. A consumer reuses such a function -- a specialization this
    // module compiled -- without checking it, so it reads the facts from here. Not folded into
    // interfaceHash: the front-end publish has no internal functions, and a specialization's
    // facts follow from its template, which its own module's interface hashes.
    SECTION_INTERNAL_BORROW_FACTS = 20,
    // Each exported function's StackSummary (stack_summary.h), a BACKEND fact (the actor stack
    // analysis at the end of synthesizeBackendTail): a uint32_t count, then StackFactsEntry per
    // function that has one. A dependent module's analysis prices a call into the function at
    // it. Folded into neither hash: a changed summary changes a dependent's diagnostics only,
    // never its code.
    SECTION_STACK_FACTS       = 21,
    // The settings the module was compiled under, as text (buildSettingsText). In an image written
    // to disk only. Folded into neither hash; PmodHeader::settingsHash is its own.
    SECTION_BUILD_SETTINGS    = 22,

    // Sentinel — one past the last section type. Each type appears at most once in
    // a pmod, so a section table holds at most (SECTION_TYPE_END - 1) entries; that
    // is the writer's max-sections bound (kMaxSections). Adding a section type
    // above keeps it in sync automatically. Not a real section (never emitted).
    SECTION_TYPE_END
};

struct SectionEntry {
    uint32_t type;          // SectionType
    uint32_t offset;        // File offset
    uint32_t size;          // Size in bytes (for BSS: total allocation size)
    uint32_t flags;         // Section-specific flags
};

// ============================================================================
// File Header (64 bytes)
// ============================================================================

#pragma pack(push, 1)

struct PmodHeader {
    char     magic[4];              // "PMOD"
    uint16_t majorVersion;
    uint16_t minorVersion;          // 0
    uint32_t flags;                 // ModuleFlags | ModuleType
    uint64_t sourceHash;            // For cache invalidation
    uint32_t moduleNameStringId;    // Module name in string table
    uint32_t sectionCount;          // Number of entries in section table
    uint64_t compilerHash;          // Hash of compiler binary (auto-recompile on mismatch)
    uint64_t interfaceHash;         // Semantic hash of the public interface (exports + templates).
                                    // Dependents re-stale only when THIS changes (C# ref-assembly rule).
    uint64_t factsHash;             // Hash of SECTION_FUNCTION_FACTS, 0 when it holds no facts. Kept
                                    // apart from interfaceHash: the facts are backend products (see the
                                    // section), so folding them in would make the hash IR-dependent.
    uint64_t settingsHash;          // buildSettingsHash of SECTION_BUILD_SETTINGS (recompiled when it is
                                    // not this run's); 0 in an image that is never written to disk.
    uint32_t reserved;              // Future expansion (zero-filled)
};

static_assert(sizeof(PmodHeader) == 64, "PmodHeader must be 64 bytes");

// ============================================================================
// String Table
// ============================================================================

struct StringTableHeader {
    uint32_t count;
    uint32_t dataSize;
    // Followed by: count * StringEntry
    // Followed by: dataSize bytes of null-terminated strings
};

struct StringEntry {
    uint32_t offset;    // Offset into string data
    uint32_t length;    // Length excluding null terminator
};

// ============================================================================
// Type Table (custom types only)
// ============================================================================

struct TypeTableHeader {
    uint32_t count;
    uint32_t reserved;
};

enum TypeEntryKind : uint8_t {
    TEK_STRUCT       = 1,
    TEK_ENUM         = 2,
    TEK_POINTER      = 3,
    // (4, 5 unassigned.)
    TEK_CONST        = 6,
    TEK_FUNCTION_PTR = 7,
    TEK_CLOSURE      = 8,
    TEK_COROUTINE    = 9,
    // (10 unassigned.)
    TEK_ACTOR        = 11,
    TEK_BUFFER       = 12,
    TEK_RVALUEREF    = 13,
    // An NTTP argument's value, carried as a type (the `4` in `pool<int, 4>`).
    // The value travels in the entry's `size` field, which is exactly where the
    // in-memory TypeInfo keeps it.
    TEK_VALUE_CONST  = 14,
    // The parameter side of the NTTP pair, in an exported generic's template
    // signature (`pool<$0, $vp:0>`). Its index rides in `valueParamIndex`.
    TEK_VALUE_PARAM  = 15,
    // `B::alias` whose base is not concrete yet (`$0::element_type`,
    // `bitset<$vp:0>::word`). The base travels as a type id in `baseTypeId` -- it is
    // a type parameter OR a real type, so it cannot be written by name -- and the
    // alias name in `nameStringId`.
    TEK_SCOPED_ALIAS = 16,
    // A lambda type: laid out like TEK_FUNCTION_PTR, but a distinct TypeInfo kind, so it
    // must not come back as a function_ptr.
    TEK_LAMBDA       = 17,
    // A specialized generic alias applied to arguments that still hold parameters
    // (`remove_const<$0>`): the alias in `genericBaseStringId`, its module in
    // `sourceModuleStringId`, the arguments as the entry's generic arguments.
    TEK_ALIAS_APPLY  = 18,
};

struct TypeEntry {
    uint32_t nameStringId;
    uint32_t sourceModuleStringId;  // Which module originally defined this type
    uint64_t flags;         // TypeInfo::flags (full 64-bit, supports user-defined traits)
    uint8_t  kind;          // TypeEntryKind
    uint8_t  tagSize;       // For enums
    uint16_t fieldCount;
    // Scoped type aliases (`using element_type = T;` inside a struct body).
    // Part of a struct's INTERFACE -- `StructName::alias` is how generic code
    // names a member type -- so it has to cross a module boundary like the
    // fields do. Without it an alias works in-file and silently vanishes on
    // import, which reads as "the type has no such alias" at the use site with
    // nothing pointing at serialization.
    uint16_t aliasCount;
    // A specialization's type ARGUMENTS (`[int, string]` for `umap<int,string>`).
    // Inferring the arguments back out of the fields works only while every parameter is reachable from some
    // field's type -- true for `Box<T>`, false the moment a parameter is a
    // non-type one, since a value parameter is bound to the enclosing generic by
    // POSITION and appears in no field at all. Carrying the arguments makes the
    // structural path work for imported generics exactly as it does in-file.
    uint16_t genericArgCount;
    // A specialization's TEMPLATE name (`umap` for `umap<int,string.string>`), the
    // empty string for a type that is not one. Carried rather than split off the
    // name: a name is a spelling, and reading structure back out of it is a parse.
    uint32_t genericBaseStringId;
    uint32_t size;
    uint32_t alignment;
    uint32_t baseTypeId;    // base type (element, pointee, entry struct for containers)
    int32_t  valueParamIndex; // NTTP: >=0 → value-param buffer `T<N>` (TypeInfo::valueParamIndex); -1 otherwise
    // A BUFFER whose length is a comptime EXPRESSION (`u8<sizeof<T>()>`,
    // `u64<(N + 63) / 64>`) carries that expression as a serialized AST blob, size
    // in bytes here and 0 for every other type.
    //
    // It has to travel WITH THE TYPE rather than with the declaration that spells
    // it. `size` is 0 for such a buffer -- it is unresolved by construction, since
    // the length depends on the enclosing template's parameters -- so a consumer
    // that receives only the size gets a zero-length buffer, and the fold that
    // should have given it a length has nothing to fold. Hanging the expression off
    // each declaration form instead means one carrier per form (field, local,
    // parameter, alias...), and a missing one (a `u8<sizeof<T>()>` local sized as
    // 8 bytes holding a 16-byte value) writes past the frame. The type is the
    // single place every declaration form already agrees on.
    uint32_t bufferSizeExprBlobSize;
    // Followed by: fieldCount * FieldEntry, aliasCount * AliasEntry,
    // genericArgCount * GenericArgEntry, then bufferSizeExprBlobSize raw bytes
    // (order is load-bearing -- the reader walks them in exactly this sequence).
};

struct GenericArgEntry {
    uint32_t typeId;
};

struct FieldEntry {
    uint32_t nameStringId;
    uint32_t typeId;
    uint32_t offset;        // Byte offset (struct) or tag value (enum)
};

struct AliasEntry {
    uint32_t nameStringId;
    uint32_t typeId;
};

// One type-table entry held in memory: the head plus its tail records, in the order they
// are written. The writer builds it, the reader decodes into it, and the shared payload
// type dictionary stores it. NOT an on-disk record, so it is outside the pack(1) region:
// packed, its vectors would sit at unaligned offsets.
#pragma pack(pop)
struct StoredTypeEntry {
    TypeEntry entry{};
    std::vector<FieldEntry> fields;
    std::vector<AliasEntry> aliases;   // scoped `using` aliases, resolved in Pass 2
    std::vector<GenericArgEntry> genericArgs;  // specialization's type args, resolved in Pass 2
    // An expression-length BUFFER's length expression, still as BYTES. Kept
    // undeserialized here because ModuleShape is the consumer-INDEPENDENT form
    // (no TypeInfo*, shareable read-only across concurrent consumers); Pass 2
    // deserializes it per consumer, where a registry exists.
    std::vector<uint8_t> bufferSizeExprBlob;
    // Already resolved in this consumer (a shared-dictionary entry it has seen before):
    // the resolution passes leave it alone. Never serialized.
    bool settled = false;
};
#pragma pack(push, 1)

// ============================================================================
// Interface Section (exports only)
// ============================================================================

struct InterfaceHeader {
    uint32_t functionCount;     // Includes operators (with FN_OPERATOR flag)
    uint32_t structCount;
    uint32_t enumCount;
    uint32_t actorCount;
    uint32_t globalCount;       // Includes constants (isConst=true)
    uint32_t externCount;       // Extern function declarations (for runtime registration)
    uint32_t operatorSyntaxCount; // #operator directive registrations (lexeme, fixity, prec, assoc)
    uint32_t traitCount;        // #trait directive registrations (user-defined trait names)
    uint32_t traitAssocCount;   // #addTrait associations (type -> trait name)
    uint32_t genericAliasCount;     // Generic type aliases (using<T> Name = ...)
    uint32_t literalSigilCount;     // #literal directive registrations (prefix, open, close, handler)
    uint32_t typeSuffixCount;       // #typesuffix directive registrations (binder, suffix token, rhs type)
    uint32_t registryHookCount;     // #on_register directives (handler, signature)
    uint32_t traitRequirementsCount; // `#trait ... requires` directives (trait name, signatures)
};

// SECTION_INTERNAL_META header. The non-exported globals/functions that
// collectInternals derives from the post-pipeline IR -- kept out of
// InterfaceHeader so SECTION_INTERFACE stays IR-independent.
// Entry payloads reuse GlobalEntry / FunctionEntry (+ ParamEntry), as the
// interface section does.
struct InternalMetaHeader {
    uint32_t globalCount;    // Non-exported module-own globals (float constants etc.)
    uint32_t functionCount;  // Non-exported functions used by exported functions
};

// Operator syntax entry — serializes #operator directives so importers
// can register the lexeme with the parser/lexer.
//
// `sourceModuleStringId` + `declSequenceIndex` form the per-decl identity
// used to dedup re-registrations during transitive imports (same identity =
// silent no-op) and to detect real conflicts (same lexeme, different
// identity = compile error). The .pmod that defined the operator stores
// its own module name as the source so the identity is preserved as the
// entry rides through importing modules' own .pmods.
struct OperatorSyntaxEntry {
    uint32_t lexemeStringId;       // Operator lexeme (e.g., "??")
    uint8_t  fixity;               // 0=prefix, 1=infix, 2=postfix
    uint8_t  assoc;                // 0=left, 1=right
    int16_t  precedence;           // Precedence level
    uint32_t sourceModuleStringId; // Module that originally declared the #operator (0 = empty/script)
    uint32_t declSequenceIndex;    // Position among that module's #operator decls
};

// Literal sigil entry — serializes #literal directives so importers can
// register the sigil with the parser/lexer.
//
// Identity (`sourceModuleStringId`, `declSequenceIndex`) mirrors
// OperatorSyntaxEntry: same identity = silent re-import dedup, different
// identity on the same (prefix, open, close) = compile error.
struct LiteralSigilEntry {
    uint32_t prefixStringId;       // Optional sigil prefix (0 = no prefix)
    uint8_t  openChar;             // Opening delimiter byte
    uint8_t  closeChar;            // Closing delimiter byte
    uint16_t reserved;
    uint32_t handlerNameStringId;  // Short (unmangled) name of the handler function
    uint32_t sourceModuleStringId; // Module that originally declared the #literal (0 = empty/script)
    uint32_t declSequenceIndex;    // Position among that module's #literal decls
};

// A signature over type parameters (signature_pattern.h). Followed by `signatureCount` u32
// type-table ids: the return, then the parameters, the type parameters as TYPE_PARAM[i].
struct SignaturePatternEntry {
    uint32_t nameStringId;         // Function name, or operator lexeme
    uint8_t  isOperator;
    uint8_t  fixity;               // An operator's
    uint16_t typeParamCount;
    uint32_t signatureCount;
};

// Registry-hook entry -- serializes #on_register directives so importers run them over what
// they register. Followed by its SignaturePatternEntry. Identity as LiteralSigilEntry.
struct RegistryHookEntry {
    uint32_t handlerNameStringId;  // Short (unmangled) name of the synthesized handler
    uint32_t sourceModuleStringId; // Module that originally declared the directive (0 = script)
    uint32_t declSequenceIndex;    // Position among that module's #on_register decls
};

// Trait-requirements entry -- serializes `#trait<T> "NAME" requires ...`, so importers decide
// the trait for their own types. Followed by `functionCount` SignaturePatternEntry.
struct TraitRequirementsEntry {
    uint32_t traitNameStringId;
    uint32_t sourceModuleStringId; // Module that originally declared the directive (0 = script)
    uint32_t declSequenceIndex;    // Position among that module's `#trait ... requires` decls
    uint32_t functionCount;
};

// Type-suffix entry -- serializes #typesuffix directives so importers can
// parse the postfix type pattern. Single-token suffix form only
// (fixed-size; multi-token would need a length-prefixed token list). rhsTypeId references the .pmod type table; the
// RHS carries the binder as TYPE_PARAM[0], substituted at the use site.
struct TypeSuffixEntry {
    uint32_t binderStringId;       // Binder name (e.g. "T")
    uint32_t suffixTokenStringId;  // The single suffix token lexeme (e.g. "!")
    uint32_t rhsTypeId;            // RHS type (with binder as TYPE_PARAM[0])
    uint32_t sourceModuleStringId; // Module that originally declared the #typesuffix (0 = script)
};

// Trait entry — serializes #trait directives so importers can register
// user-defined trait names. Stored by name only; bit position assigned on import.
struct TraitEntry {
    uint32_t nameStringId;      // Trait name (e.g., "Serializable")
};

// Trait association entry — serializes #addTrait associations (type -> trait name).
// Stored by name; runtime assigns the actual bit on import.
struct TraitAssocEntry {
    uint32_t typeNameStringId;  // Type name (e.g., "Widget"), or the BASE name of
                                // a generic template (e.g., "Array") when isGeneric
    uint32_t typeModuleStringId;// The type's (or template's) module: a module may mark
                                // another module's type, so the name alone is not enough
    uint32_t traitNameStringId; // Trait name (e.g., "Serializable")
    // 1 for `#addTrait<T> Array<T> "X"` (mark the template, every specialization
    // inherits), 0 for `#addTrait Widget "X"` (mark that one type). Needed because
    // a concrete type and a generic template of the same name can coexist, so the
    // name alone does not say which was marked.
    uint32_t isGeneric;
};

// Extern functions are grouped by DLL for efficient loading
// Format: externCount DLL groups, each with:
//   ExternDllEntry header, then functionCount ExternFunctionEntry entries

struct ExternDllEntry {
    uint32_t dllPathStringId;   // DLL path (e.g., "msvcrt.dll")
    uint32_t functionCount;     // Number of extern functions from this DLL
    // Followed by: functionCount * ExternFunctionEntry
};

struct ExternFunctionEntry {
    uint32_t aliasStringId;     // Local name (e.g., "_c_sin")
    uint32_t symbolStringId;    // DLL symbol name (e.g., "sin")
    uint32_t returnTypeId;
    uint16_t paramCount;
    uint8_t  isVariadic;        // Non-zero = variadic calling convention (...)
    uint8_t  flags;             // ExternFunctionFlag bits
    // Followed by: paramCount * uint32_t (param type IDs)
};

// ExternFunctionEntry::flags bits.
enum ExternFunctionFlag : uint8_t {
    // Declared in an `export #from` block of THIS module: importers may name it. Without it
    // an extern is visible only to the modules that declare it.
    EXTERN_FLAG_EXPORTED = 1 << 0,
    // Declared in THIS module's source. Without it the module only carries another's extern,
    // for the code it took from there, and its own code cannot name it.
    EXTERN_FLAG_DECLARED = 1 << 1,
};

enum FunctionFlags : uint16_t {
    FN_NONE     = 0,
    FN_OPERATOR = 1 << 0,  // Operator overload (lexeme as base name)
    // Operator fixity -- applies only when FN_OPERATOR is set. When
    // none of the three bits below are set on an FN_OPERATOR entry,
    // the loader infers fixity from param count. When any one is set,
    // it wins. INFIX is the default (encoded as "no fixity bit").
    FN_OP_PREFIX  = 1 << 1,
    FN_OP_POSTFIX = 1 << 2,
    FN_OP_INDEX   = 1 << 3,
    // Inferred purity: two bits holding a CallableInfo::Purity, plus the
    // orthogonal termination fact.
    //
    // ON THE INTERFACE ENTRY, NOT THE IR ONE. The IR section is read lazily per body, so a callable whose body a consumer
    // never materializes would never see its flags -- which is exactly the
    // callable purity has to answer for, since the consumer has no body to
    // re-infer from. The interface table is read eagerly for every export.
    //
    // The encoding makes ABSENCE CONSERVATIVE, and the two failure directions
    // are not symmetric: losing the fact leaves purity NEITHER, so consumers
    // silently do nothing (a missed optimization), while inventing it is a
    // miscompile. An older pmod, a zeroed field, or a flags word we fail to
    // write therefore lands on the harmless side. (A fact lost only across the
    // pmod boundary is module-only wrongness that reads as a module-loading bug.)
    FN_PURE     = 1 << 4,   // with FN_CONST clear: PURE
    FN_CONST    = 1 << 5,   // CONST (reads nothing); implies not-writing too
    FN_TERMINATES = 1 << 6,
    // A foreign-pointer binding site: one `F(addr)` cast in this module's
    // source. It has NO body -- it is a reserved dispatch slot -- so it is not
    // among the module's IR functions and has to be carried explicitly. The
    // consumer re-registers it as a late-bound NATIVE, which is what gives the
    // site a funcId in the registry that will actually run it. Without this a
    // module's cast resolves to nothing on import ("not in dispatch table"),
    // which is exactly the shape a GL loader has.
    //
    // These bits are pmod-internal and every C++ rebuild invalidates every pmod,
    // so reassigning one is free; two flags sharing a bit is not.
    FN_FOREIGN_SITE = 1 << 7,
    // CallableInfo::noReturn. An INTERFACE fact, unlike the purity bits above: the
    // consumer's type checker reads it (a non-void function may end in a call to one),
    // so a change to it must re-stale importers. Absence is the safe direction here
    // too -- a missing bit costs a spurious "missing return", never deleted code.
    FN_NO_RETURN = 1 << 8,
    // A compiler-synthesized lifecycle member (CallableInfo::synthesized): its body is a
    // function of the type's layout, so any module holding the type can build it. On an
    // EXPORTED entry it lets a consumer build its home's member when the home has not
    // published the body yet, instead of failing the call.
    FN_SYNTHESIZED = 1 << 9,
    // CallableInfo::movesOwningArgs: the consumer's checker marks a named owning
    // argument moved and its IRGen retires a temporary one, so it must cross modules.
    FN_MOVES_OWNING_ARGS = 1 << 10,
    // An interface entry that is NOT an export: a private function a generic body of the
    // module names. A consumer re-specializing that generic checks it as the module and calls
    // it, so it registers privateToModule -- visible only where its module is the unit.
    FN_PRIVATE = 1 << 11,
    // CallableInfo::inertForActors: a BACKEND fact, like the purity bits (its pipelined body's
    // charging version could not differ from it, Function::ActorFact::InertForActors), so actor
    // code in any compile may call it plain. Absence is conservative: the call goes to the
    // charging version.
    FN_INERT_FOR_ACTORS = 1 << 12,
    // CallableInfo::typeArgsInName: a specialization its signature does not identify, so its
    // mangled name carries its type arguments (`append$string.string@string*@string`, beside a
    // concrete `append(string*, string)`). The importer reaches it by that mangled name only and
    // does not list it among the overloads of its name, where it would compete with the overload
    // it was named apart from. (Its recorded name once carried the arguments, hiding it so.)
    FN_SPECIALIZATION = 1 << 13,
    // CallableInfo::instantiation: an instance of a generic, whatever its mangled name says
    // (FN_SPECIALIZATION is only the one its signature does not identify). A consumer registering
    // a served body from its entry must know it, or actor code's call to it is not given a charging
    // version (needsChargingSpecialization) and the plain body is charged in place instead.
    FN_INSTANTIATION = 1 << 14,
    // CallableInfo::noDiscard: the consumer's checker warns a call whose value nothing uses.
    // An interface fact; without it an imported `#nodiscard` warned only where the body was
    // transported for inlining, so at -O2 and not at -O0.
    FN_NO_DISCARD = 1 << 15,
};
constexpr uint16_t FN_FIXITY_MASK = FN_OP_PREFIX | FN_OP_POSTFIX | FN_OP_INDEX;
constexpr uint16_t FN_PURITY_MASK = FN_PURE | FN_CONST;

// The purity encode/decode pair. Both live here, next to the bits, so the
// layout is stated once -- a writer and a reader that each spell the shift
// themselves is how a serialized field drifts.
//
// They take and return the raw `CallableInfo::Purity` VALUE rather than the
// enum, because this header is the on-disk format and has no business
// depending on the compiler's callable model. The values are NEITHER=0,
// PURE=1, CONST=2, and the ordering is the lattice's (see the enum).
inline uint16_t purityFlagBits(uint8_t purity, bool alwaysTerminates) {
    uint16_t bits = 0;
    if (purity == 1) bits |= FN_PURE;
    if (purity == 2) bits |= FN_CONST;
    if (alwaysTerminates) bits |= FN_TERMINATES;
    return bits;
}

// An unrecognized combination (both bits set) decodes to NEITHER rather than
// guessing: unknown must mean conservative here, since the only way to be wrong
// in the other direction is a miscompile.
inline uint8_t purityFromFlags(uint16_t flags) {
    switch (flags & FN_PURITY_MASK) {
        case FN_CONST: return 2;
        case FN_PURE:  return 1;
        default:       return 0;
    }
}

inline bool terminatesFromFlags(uint16_t flags) {
    return (flags & FN_TERMINATES) != 0;
}

inline bool noReturnFromFlags(uint16_t flags) {
    return (flags & FN_NO_RETURN) != 0;
}

struct FunctionEntry {
    uint32_t nameStringId;          // Base name (e.g., "set", "constructor")
    uint32_t mangledNameStringId;   // Mangled name (e.g., "set@umap<...>@string@string")
    uint32_t returnTypeId;
    uint16_t paramCount;
    uint16_t flags;
    uint32_t sourceModuleStringId;  // Generic template's source module (0 = this module)
    // Followed by: paramCount * ParamEntry
};

struct ParamEntry {
    uint32_t nameStringId;
    uint32_t typeId;
};

struct StructEntry {
    uint32_t typeId;        // Index into type table + FIRST_CUSTOM_TYPE
};

struct EnumEntry {
    uint32_t typeId;
};

struct ActorEntry {
    uint32_t nameStringId;
    uint16_t paramCount;
    uint16_t flags;
    // Followed by: paramCount * ParamEntry
};

// Global variable entry — constants are globals with isConst=true.
// Initial values live in .data/.rodata sections as raw bytes.
// Complex initializers are stored as serialized AST blobs (follows entry inline).
struct GlobalEntry {
    uint32_t nameStringId;
    uint32_t typeId;
    uint32_t externInitNameStringId;  // 0 if not extern-initialized
    uint8_t  isConst;
    // The internal-globals writer sets this to mark an entry module-internal
    // rather than exported.
    uint8_t  isInternal;
    uint8_t  isThreadlocal;     // one instance per OS thread
    // A named integer constant: its value, which an importer substitutes into a template
    // argument, buffer length or #if. Interface, so a changed value changes the hash.
    uint8_t  hasConstValue;
    uint32_t offset;            // Byte offset in .data segment
    uint32_t size;              // Size in bytes
    uint32_t initAstBlobSize;   // Size of serialized init AST (0 = no runtime init)
    uint32_t reserved3;
    int64_t  constValue;
    // Followed by: initAstBlobSize bytes of serialized AST node
};

// Data section header — precedes raw initialData bytes in SECTION_DATA
struct DataSectionHeader {
    uint32_t totalSize;         // Module-own 0-based .data segment size
    uint32_t initialDataSize;   // Bytes of raw initialData that follow
    // Module-own 0-based TLS segment size, the exact counterpart of totalSize
    // for the per-thread block. Sits here rather than in a section of its own
    // because it is the same kind of fact about the same module.
    uint32_t tlsTotalSize;
    uint32_t reserved2;         // keeps the struct 16 bytes
};

// Rodata section header — precedes the entry table + raw bytes in SECTION_RODATA.
// The entry table records each RodataEntry's (offset,size). rodata.entries is a
// live-compile artifact getDataOffset builds; the content-addressed per-function
// serve / cross-module spec store (buildSpecPayload) slices a served function's
// referenced rodata PER ENTRY, so a warm-loaded owner must rebuild entries or it
// has bytes-with-no-entries and cannot serve specs. Entry names are regenerated
// (ro_<index>) on load, matching getDataOffset, so only offset/size travel.
struct RodataSectionHeader {
    uint32_t entryCount;        // number of RodataEntryRecord that follow
    uint32_t dataSize;          // bytes of raw rodata following the entry table
};

struct RodataEntryRecord {
    uint32_t offset;            // byte offset of this entry within the rodata blob
    uint32_t size;              // entry size in bytes
};

// ============================================================================
// Dependency Table
// ============================================================================

struct DependencyTableHeader {
    uint32_t count;
    uint32_t reserved;
};

// SECTION_FUNCTION_FACTS: a uint32_t count, then one entry per exported function
// that has any fact, in export order. The name id is the exported entry's own
// mangled-name id, in the interface string partition.
struct FunctionFactsEntry {
    uint32_t mangledNameStringId;
    uint16_t flags;                 // FN_FACT_BITS only
    uint16_t reserved;
};

// SECTION_STACK_FACTS: one per exported function with a known summary.
struct StackFactsEntry {
    uint32_t mangledNameStringId;
    uint32_t bytes;
    uint8_t unbounded;              // 1: no static bound
    uint8_t reserved[3];
};

// The FunctionEntry flag bits that are backend facts, carried by
// SECTION_FUNCTION_FACTS rather than the hashed interface.
constexpr uint16_t FN_FACT_BITS = FN_PURITY_MASK | FN_TERMINATES | FN_INERT_FOR_ACTORS;

// DependencyEntry::flags.
constexpr uint32_t DEP_RAN_AT_COMPTIME = 1;   // my comptime evals ran this module's code: its SOURCE
                                              // hash (expectedHash) gates me, not only its interface

struct DependencyEntry {
    uint32_t moduleNameStringId;
    uint32_t flags;                   // DEP_* bits
    uint64_t expectedHash;            // the module's source hash at my build
    uint64_t depInterfaceHash;        // This dep's interfaceHash at MY build time (interface-hash staleness)
    uint64_t depFactsHash;            // This dep's factsHash in the interface I CONSUMED, 0 if it carried
                                      // none. A non-zero value re-stales me when the dep's facts change;
                                      // zero means I used no facts, so none of theirs can invalidate me.
};

// ============================================================================
// IR Section
// ============================================================================

struct IRHeader {
    uint32_t functionCount;
    uint32_t initFunctionIndex;   // UINT32_MAX if none
    uint32_t mainFunctionIndex;   // UINT32_MAX if none
    uint32_t finiFunctionIndex;   // UINT32_MAX if none (__phorm_fini is served into consumers)
    uint32_t thawFunctionIndex;   // UINT32_MAX if none (__phorm_thaw is served into consumers)
    uint32_t entryFunctionIndex;  // UINT32_MAX if none — __phorm_entry (#on_entry hooks); served into consumers
    uint32_t exitFunctionIndex;   // UINT32_MAX if none — __phorm_exit (#on_exit hooks); served into consumers
    uint32_t tlsDtorFunctionIndex;   // UINT32_MAX if none -- __tls_dtor (IR::tlsDtorFunction); served into consumers
};

// A per-function offset index written right after IRHeader -- `functionCount`
// entries -- so a single function's record can be seeked to without decoding the
// whole section. `offset`/`size` are relative to the SECTION_IR start (reader:
// readPos = sec->offset + offset). loadIR reads sequentially; loadIRFunction uses
// this to decode one function.
struct IRFuncIndexEntry {
    uint32_t nameStringId;   // mangled name -> string table (== IRFunctionEntry::nameStringId)
    uint32_t offset;         // byte offset of this fn's IRFunctionEntry record, from SECTION_IR start
    uint32_t size;           // record length in bytes
    // == IRFunctionEntry::moduleStringId (0 = none): a function's home without decoding it,
    // so a fresh load can skip a copy whose spec is already published.
    uint32_t moduleStringId;
};

// Bit definitions for IRFunctionEntry::flags. Bit 0 records whether this
// function was compiled with frame-pointer omission ; the host throws on
// load if its current `omitFramePointerEnabled()` setting doesn't match
// (a pmod built without PHORM_OMIT_FP can't be loaded into a host that
// runs with PHORM_OMIT_FP and vice versa -- the prologue / unwind shape
// is incompatible and the SEH walker would treat RBP as a callee-save
// scratch vs. the frame pointer based on the host's read).
constexpr uint16_t kIRFunctionEntryFlag_UseRspAddressing = 1u << 0;
// FunctionKind::Actor survives the pmod. Without this an imported actor BODY
// deserializes as a plain Regular function, so `isActor()` is false on the
// consumer side and anything keyed on it silently does the wrong thing for
// module-defined actors. (The interface's FunctionFlags carry no actor bit: they describe the
// signature table, not the body.)
constexpr uint16_t kIRFunctionEntryFlag_Actor           = 1u << 1;
// Function::homeSource: a consumer served this body keeps it imported exactly when it is set.
constexpr uint16_t kIRFunctionEntryFlag_HomeSource      = 1u << 2;
// Function::inlineVerdict: the builder's inline decision for this body.
constexpr uint16_t kIRFunctionEntryFlag_InlineHotOnly   = 1u << 3;
constexpr uint16_t kIRFunctionEntryFlag_Inline          = 1u << 4;
// The body's pipelined may-suspend answer (Function::ActorFact, finishSuspendFacts): its builder's,
// so a consumer served it reads what the builder decided rather than deciding again from callees
// that are this consumer's. `SuspendFacts` says the answer was recorded.
constexpr uint16_t kIRFunctionEntryFlag_SuspendFacts      = 1u << 5;
constexpr uint16_t kIRFunctionEntryFlag_MaySuspend        = 1u << 6;
constexpr uint16_t kIRFunctionEntryFlag_MaySuspendInActor = 1u << 7;
// The body is inert for actors (Function::ActorFact::InertForActors): its charging version could
// hold nothing it lacks, so actor code may call it plain. Recorded with the suspend facts.
constexpr uint16_t kIRFunctionEntryFlag_InertForActors    = 1u << 8;
// The rest of FunctionKind survives the pmod as Actor does: a lambda served from a pmod came back
// Regular, and its module's charging build took it for a function with a declaration of its own
// ("has no declaration to build its charging version from").
constexpr uint16_t kIRFunctionEntryFlag_Coroutine         = 1u << 9;
constexpr uint16_t kIRFunctionEntryFlag_Lambda            = 1u << 10;
constexpr uint16_t kIRFunctionEntryFlag_Closure           = 1u << 11;
constexpr uint16_t kIRFunctionEntryFlag_FrameDtor         = 1u << 12;
// Function::clobberMaskComputed: the entry's clobber set was computed. Without it the set reads
// back as NOT computed, so consumers fall back to the full caller-saved set instead of trusting
// an empty (and therefore unsound) one -- what a feature-disabled build writes.
constexpr uint16_t kIRFunctionEntryFlag_ClobberComputed   = 1u << 13;
// Function::spawnedAtDefault: a spawn in the body's module named no stack size.
constexpr uint16_t kIRFunctionEntryFlag_SpawnedAtDefault  = 1u << 14;

enum class FunctionKind : uint16_t;
// A function's kind as IRFunctionEntry flags, and back: each FunctionKind bit has its flag (a bit
// without one throws, so a new kind cannot be dropped silently).
uint16_t entryFlagsOfKind(FunctionKind kind);
FunctionKind kindOfEntryFlags(uint16_t flags);

struct IRFunctionEntry {
    uint32_t nameStringId;
    uint32_t returnTypeId;
    uint16_t paramCount;
    uint16_t flags;
    uint32_t frameNumRegisters;
    uint32_t stackSize;
    // Physical registers this function clobbers as seen by its caller (Function::clobberMask), the
    // set's 128 bits as 32-bit words, lowest first: 4-byte fields keep the entry free of padding,
    // whose bytes would differ run to run. Computed or not is kIRFunctionEntryFlag_ClobberComputed.
    uint32_t clobberMask[4];
    uint32_t blockCount;
    uint32_t paramVRegCount;
    uint32_t hiddenRetPtrVReg;
    // SysV register-returned aggregate: the vreg holding the address of the
    // local return slot. Must round-trip, or an IMPORTED function keeps the IR
    // that builds its result in that slot while lowerReturn -- seeing the field
    // cleared -- falls back to returning the slot's ADDRESS: script-compiled
    // callers correct and module-compiled ones not.
    uint32_t aggRetSlotVReg;
    uint32_t moduleStringId;  // Source module for generic specializations (0 = local)
    uint32_t spawnStackKB;    // Function::spawnStackKB: an actor's smallest spawn<N> in its module
    // Followed by: paramCount * ParamEntry
    // Followed by: paramVRegCount * uint16_t
    // Followed by: blockCount * IRBlockEntry
    // Followed by: uint32 ASM payload count, each payload as uint32 size + bytes
    // Followed by: uint32 suspend point count, each as int32 suspendId + uint32 slot count, each
    //   slot as int32 stackOffset + uint32 typeId (Function::suspendPoints: what the body's frame
    //   destructor is synthesized from wherever it is served)
    // (No Function::xmmVirtuals: a stored body is post-regalloc and no decoded body re-enters
    // the pipeline, so the set would be a builder's stale vreg numbering.)
};
// Written as raw bytes: a padding byte would be whatever the stack held.
static_assert(std::has_unique_object_representations_v<IRFunctionEntry>);

struct IRBlockEntry {
    uint32_t labelStringId;
    uint32_t instructionCount;
    uint16_t successorCount;
    uint16_t predecessorCount;
    uint32_t instructionBytes;   // Total byte length of the following
                                 // serialized instruction stream. Lets
                                 // the reader skip past instructions in
                                 // pass 1 (block-boundary discovery)
                                 // without re-deserializing each instr
                                 // just to advance the cursor.
    // Loop-header alignment marks (BlockLayout). These are block FLAGS, not
    // IR, so unlike loop rotation (which rewrites the instruction stream and
    // therefore survives serialization implicitly) they are lost on a pmod
    // round-trip unless carried explicitly -- and the module loader does not
    // re-run BlockLayout on deserialized IR. Dropping them makes loop alignment
    // silently inert for every imported function.
    uint8_t  alignLoopHeader;    // 0/1 : this block is an aligned loop header
    uint8_t  alignLoopMultiExit; // 0/1 : the header's loop has more than one exit
    uint8_t  alignJumpTarget;    // 0/1 : a hot in-loop block reached mainly by jumps
    uint8_t  pad_[1];            // explicit; keeps alignLoopId 4-byte aligned
    uint32_t alignLoopId;        // loop membership tag (0 = not a member)
    // Followed by: instructionCount * variable-length instructions
    // Followed by: successorCount * uint32_t (block indices)
    // Followed by: predecessorCount * uint32_t (block indices)
};

// ============================================================================
// AST Section (generic type/function templates)
// ============================================================================

struct AstSectionHeader {
    uint32_t templateCount;          // Number of generic type templates
    uint32_t functionCount;          // Number of generic function templates (incl. ctor/dtor)
};

// SECTION_TEMPLATE_GLOBALS header. The module-own globals live apart from the AST
// section so the AST section stays IR-independent. Payloads are
// DependencyGlobalEntry[count].
struct TemplateGlobalsHeader {
    uint32_t count;
};

// Module global needed by template ctor/dtor/function bodies
struct DependencyGlobalEntry {
    uint32_t nameStringId;
    uint32_t typeId;
    uint32_t offset;         // Byte offset in the module's segment
    uint32_t size;           // Size in bytes
    // Which segment `offset` is relative to: the module's TLS segment when
    // set, its data segment otherwise. Threadlocals share this table because
    // they are the same kind of record -- a module-own variable with a
    // module-local offset -- differing only in which block resolves it.
    uint32_t isThreadlocal;
    // Carried here, not only in the INTERFACE / INTERNAL_META merges, so the
    // interface-only publish (which has no INTERNAL_META) is enough for a
    // dependent to build this module's global block.
    uint32_t isConst;
    uint32_t externInitNameStringId;   // 0 = none
    // The global is set by __phorm_init (it has an init AST), so its SECTION_DATA bytes are
    // a zero placeholder, not its value. Here for the same reason as isConst: the init AST
    // of an internal global lives only in INTERNAL_META, which the interface-only publish
    // lacks, and an importer that reads "no init AST" there folds the placeholder as the
    // value of a `const u8 X = #run {...}`.
    uint32_t runtimeInit;
};

// Generic struct/enum type template
struct GenericTemplateEntry {
    uint32_t nameStringId;     // Template name (e.g., "Box")
    uint8_t  kind;             // TypeInfo::Kind (STRUCT or ENUM)
    uint8_t  typeParamCount;   // Number of type parameters
    uint16_t flags;            // GenericTemplateFlag bits
    uint32_t astBlobSize;      // Size of serialized STRUCT_DECL/ENUM_DECL AST blob
    // Followed by:
    //   typeParamCount * uint32_t (string IDs for type param names)
    //   astBlobSize bytes (serialized AST)
};

// GenericTemplateEntry::flags. Every template the module owns is written, as every generic
// function is: a transported body (an inline or a generic specialized in the importer) may
// name a private one. The reader registers the rest privateToModule -- visible only where
// their module is the unit.
enum GenericTemplateFlag : uint16_t {
    GTT_FLAG_EXPORTED = 1 << 0,
};

// Role of a SECTION_AST function-AST entry (GenericFunctionEntry::role). Serialized as a u8.
enum GenericFunctionRole : uint8_t {
    GFN_FUNCTION    = 0,  // standalone generic function template (carries type params)
    GFN_CONSTRUCTOR = 1,  // generic constructor template
    GFN_DESTRUCTOR  = 2,  // generic destructor template
};

// GenericFunctionEntry::flags bits.
enum GenericFunctionFlag : uint16_t {
    // A CONCRETE body transported for expansion at hot callsites only: the consumer keeps
    // calling the owner's out-of-line body everywhere else, so it must not mark it isInline.
    GFN_FLAG_HOT_ONLY = 1 << 0,
    // The owner EXPORTS this function (by name, as for every export). Without it the entry
    // is private: the consumer registers it only to expand the owner's own code, and it is
    // invisible to the consumer's names.
    GFN_FLAG_EXPORTED = 1 << 1,
};

// Generic function template (standalone generic functions + template ctors/dtors)
struct GenericFunctionEntry {
    uint32_t nameStringId;     // Function name (e.g., "identity" or "constructor@Box")
    uint32_t ownerStringId;    // 0 if standalone; template name string ID if ctor/dtor
    uint8_t  role;             // GenericFunctionRole
    uint8_t  typeParamCount;   // Standalone functions only; 0 for ctor/dtor
    uint16_t flags;            // GenericFunctionFlag bits
    uint32_t astBlobSize;
    // The body is stored apart from the declaration so a consumer can import the
    // declaration (all overload resolution reads) and decode the body only when it
    // instantiates. 0 = no body.
    uint32_t bodyBlobSize;
    // Named type ids (TYPE_PARAM / SCOPED_TYPE_ALIAS) the body references. A consumer
    // resolves these at IMPORT, so a body decoded later sees the same types an eager
    // decode would have, whatever was imported in between.
    uint32_t namedTypeIdCount;
    // Followed by:
    //   typeParamCount * uint32_t (string IDs for type param names) -- only if role==0
    //   astBlobSize bytes (serialized FUNCTION_DECL AST, its body written as null)
    //   bodyBlobSize bytes (serialized body)
    //   namedTypeIdCount * uint32_t
};

#pragma pack(pop)
