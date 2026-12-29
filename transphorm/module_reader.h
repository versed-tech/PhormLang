#pragma once

#include <platphorm/flat_map.h>

#include <transphorm/aot_library_manifest.h>
#include <transphorm/ast.h>
#include <transphorm/borrow_facts.h>   // BorrowFacts (held by value)
#include <transphorm/ir_core.h>
#include <transphorm/ISymbol.h>
#include <transphorm/module_dep_hash.h>   // ModuleDepHash (returned by value)
#include <transphorm/module_format.h>
#include <transphorm/node_list.h>
#include <transphorm/payload_type_dict.h>
#include <transphorm/registry_hooks.h>   // RegistryHook (held by value)
#include <transphorm/stack_summary.h>   // StackSummary (held by value)
#include <transphorm/trait_requirements.h>   // TraitRequirements (held by value)
#include <transphorm/type_registry.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <filesystem>

struct CallableInfo;
struct DecodedBlockInfo;
struct GlobalLayoutIndex;

/**
 * ModuleInterface - Represents a loaded module's public interface
 *
 * Contains all exported types, functions, and other declarations
 * without the full IR (used for compilation/type checking).
 */
struct ModuleInterface {
    ISymbol name;
    uint64_t sourceHash;

    // Built as a static library (SECTION_STATIC_LIBRARY): its code is in
    // the archive this names, which an `--aot` image links instead of compiling the module.
    std::optional<AotLibraryManifest> staticLibrary;

    struct FunctionSig {
        ISymbol name;          // Base name (e.g., "set", "constructor", "+="). For constructors/destructors, the bare keyword.
        ISymbol mangledName;   // Mangled name (e.g., "set@umap<string,string>@string@string")
        TypeInfo::ConstPointer returnType;
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
        uint16_t flags;
        ISymbol sourceModule;  // Generic template's source module (empty = this module)
        BorrowFacts borrow;    // SECTION_BORROW_FACTS; unknown when the module wrote none
        StackSummary stack;    // SECTION_STACK_FACTS; unknown when the module wrote none
    };
    std::vector<FunctionSig> functions;

    std::vector<TypeInfo::ConstPointer> structs;
    std::vector<TypeInfo::ConstPointer> enums;

    struct ActorSig {
        ISymbol name;
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
        uint16_t flags;
    };
    std::vector<ActorSig> actors;

    // Operators are stored in `functions` with the FN_OPERATOR flag set;
    // their `name` field holds the operator lexeme.

    // Globals (constants are globals with isConst=true)
    struct GlobalDef {
        ISymbol name;
        TypeInfo::ConstPointer type;
        bool isConst;
        ISymbol externInitName;  // For function pointer globals initialized from extern functions
        // An exported named integer constant's value (CompileContext::namedConstants).
        bool hasConstValue = false;
        int64_t constValue = 0;
    };
    std::vector<GlobalDef> globals;

    // Extern function declarations (for runtime registration), grouped by DLL
    struct ExternFunctionDef {
        ISymbol alias;            // Local name (e.g., "_c_sin")
        ISymbol symbol;           // DLL symbol (e.g., "sin")
        TypeInfo::ConstPointer returnType;
        std::vector<TypeInfo::ConstPointer> paramTypes;
        bool isVariadic = false;
        bool exported = false;    // EXTERN_FLAG_EXPORTED: the module's `export #from`
        bool declared = false;    // EXTERN_FLAG_DECLARED: the module's own, not carried for another
    };
    struct ExternDllDef {
        ISymbol dllPath;
        std::vector<ExternFunctionDef> functions;
    };
    std::vector<ExternDllDef> externDlls;

    // Operator syntax registrations (#operator directives)
    struct OperatorSyntaxDef {
        ISymbol lexeme;
        Fixity fixity;
        int precedence;
        Assoc assoc;
        ISymbol sourceModule;       // Module that originally declared the directive (empty = script)
        uint32_t declSequenceIndex; // Position among that module's #operator decls
    };
    std::vector<OperatorSyntaxDef> operatorSyntax;

    // Sigil literal registrations (#literal directives)
    struct LiteralSigilDef {
        ISymbol prefix;             // Empty for no-prefix sigil
        char open;
        char close;
        ISymbol handlerName;        // Short (unmangled) handler function name
        ISymbol sourceModule;       // Module that originally declared the directive (empty = script)
        uint32_t declSequenceIndex; // Position among that module's #literal decls
    };
    std::vector<LiteralSigilDef> literalSigils;

    // #typesuffix registrations
    struct TypeSuffixDef {
        ISymbol binderName;
        ISymbol suffixToken;            // single-token suffix form
        TypeInfo::ConstPointer rhsType; // RHS with binder as TYPE_PARAM[0]
        ISymbol sourceModule;
    };
    std::vector<TypeSuffixDef> typeSuffixes;

    // #on_register hooks, this module's and its imports'
    std::vector<RegistryHook> registryHooks;

    // `#trait ... requires` declarations, this module's and its imports'
    std::vector<TraitRequirements> traitRequirements;

    // User-defined trait registrations (#trait directives)
    std::vector<ISymbol> traits;

    // Trait-to-type associations (#addTrait directives)
    struct TraitAssocDef {
        ISymbol typeName;
        ISymbol typeModule;   // the type's (or template's) module
        ISymbol traitName;
        bool isGeneric;   // mark the generic template of this base name
    };
    std::vector<TraitAssocDef> traitAssocs;

    // Generic type aliases (using<T> Name = Target<..., T, ...>;)
    std::vector<GenericTypeAlias> genericTypeAliases;

    // Internal (non-exported) symbols — needed by exported functions but not part of public API
    std::vector<GlobalDef> internalGlobals;
    std::vector<FunctionSig> internalFunctions;

    struct DependencyInfo {
        ISymbol name;
        uint64_t hash;
    };
    std::vector<DependencyInfo> dependencies;
};

// Restores the facts a module's FRONT END inferred about its own function (noReturn and the like
// from the entry's flags; its borrow facts) onto the consumer's callable. With applyBackendFacts,
// the inverse of exportCallableFlags / exportBorrowFacts / exportStackSummary, and the one place
// that decodes them.
void applyCallableFacts(CallableInfo& ci, const ModuleInterface::FunctionSig& fn);

// The same for what its BACKEND worked out (FN_FACT_BITS of `flags`, the stack summary). Never at an
// import's registration: a dependency's image has them and one compiling beside this module does
// not yet, and the bodies a front end builds for compile-time code would differ by which it met.
// They come with a served body, which is finished, or when the backend starts
// (ModuleLoader::applyImportedFacts).
void applyBackendFacts(CallableInfo& ci, uint16_t flags, const StackSummary& stack);

class CallableRegistry;

// An imported entry's signature in CallableInfo form: [returnType, params...],
// with the void sentinel for a nullary one.
TypeInfo::Signature importedSignature(const TypeRegistry& types,
                                      const ModuleInterface::FunctionSig& fn);

// Register one imported entry (exported or internal) under its source module, or
// `defaultModule` when it has none, decoding the kind and fixity from its flags and
// restoring its front end's facts (applyCallableFacts). Returns the callable, or null if
// registration refused.
CallableInfo* registerImportedCallable(CallableRegistry& callables,
                                       const ModuleInterface::FunctionSig& fn,
                                       ISymbol defaultModule);

/**
 * ModuleGlobalData - Global variable data loaded from a .pmod file
 *
 * Contains the raw .rodata and .data bytes plus reconstructed
 * GlobalVariable metadata. Used for per-module initialization and merging.
 */
struct ModuleGlobalData {
    std::vector<char> rodataBytes;
    // (offset,size) per rodata entry, parsed from SECTION_RODATA's header. Lets a
    // warm-loaded module rebuild ir.rodata.entries (needed by the per-function
    // serve / spec store — see RodataSectionHeader).
    std::vector<std::pair<uint32_t, uint32_t>> rodataEntries;
    std::vector<char> initialData;
    std::vector<GlobalVariable> variables;
    size_t totalSize = 0;
    // The module's threadlocals, kept in their own list because they resolve
    // against a different base (the per-thread block, via tlsBase[mod]) than
    // `variables` does. No initialData counterpart: threadlocals are zero-init
    // only, and the per-thread block is calloc'd.
    std::vector<GlobalVariable> tlsVariables;
    size_t tlsTotalSize = 0;
};

// A builtin type id's TypeInfo in `types`; null for an id that is not a builtin.
TypeInfo::ConstPointer resolveBuiltinTypeId(TypeRegistry& types, uint32_t typeId);

// The decode context a deferred generic body keeps: the import's
// string table and resolved custom types, plus the named type ids its bodies reference,
// resolved at IMPORT, so a body decoded later sees exactly the types an eager decode would
// have, whatever was imported in between. Shared by all deferred bodies of one import.
struct FrozenImportContext : AstDeserializeContext {
    TypeRegistry& types;
    std::vector<ISymbol> strings;
    bool symbolStrings = false;   // MODULE_SYMBOL_STRINGS: ids are ISymbol indices, `strings` unused
    std::vector<TypeInfo::ConstPointer> customTypes;
    FlatMap<uint32_t, TypeInfo::ConstPointer> named;
    explicit FrozenImportContext(TypeRegistry& t) : types(t) {}
    ISymbol getString(uint32_t id) override;
    TypeInfo::ConstPointer resolveTypeId(uint32_t id) override;
};

/**
 * ModuleReader - Deserializes .pmod binary files
 *
 * Usage:
 *   ModuleReader reader(callables);
 *   if (reader.open("module.pmod")) {
 *       auto interface = reader.loadInterface();
 *   }
 */
class ModuleReader {
public:
    // Takes the CompileContext whose registries the decode targets and whose shared rodata/globals
    // segments any scratch IR (loadIR) is built against. callables_/types_ are convenience refs into it.
    explicit ModuleReader(CompileContext& ctx);

    // Open file and validate header
    bool open(const std::string& path);

    // Open from in-memory buffer (skips disk I/O)
    // Open a module image from an in-memory byte buffer by binding a NON-OWNING VIEW over `data`
    // (no copy). The caller MUST keep `data` alive for the reader's lifetime -- a same-scope
    // buffer, a persistent field that outlives the reader, or the stable byte home in
    // moduleStore_'s PerModule. fileData() returns empty after openView (nothing is owned);
    // open() is the disk path that copies into fileData_.
    bool openView(const uint8_t* data, size_t size);

    // Load interface only (for compilation)
    std::unique_ptr<ModuleInterface> loadInterface();

    // Load global variable data (rodata, data, metadata)
    std::unique_ptr<ModuleGlobalData> loadGlobalData();
    // The rodata alone, as a segment -- no registry work (a served image's references).
    bool loadRodata(RodataSegment& out);
    // The flags the image's own entry for `mangled` carries (an exported function's with its
    // backend facts merged, or an internal one's), or nullopt when it has none. No registry
    // work: what a served image registers for a body it decoded. Indexed on first use.
    std::optional<uint16_t> functionFlagsOf(ISymbol mangled);
    // The name the same entry was written under -- its callable's own, `Handle` for the
    // constructor mangled `Handle$TagA@void` -- or nullopt when the image lists no entry.
    std::optional<ISymbol> functionNameOf(ISymbol mangled);
    // The same entry's borrow facts (SECTION_BORROW_FACTS / SECTION_INTERNAL_BORROW_FACTS),
    // unknown when the image recorded none.
    BorrowFacts functionBorrowFactsOf(ISymbol mangled);
    // The same entry's stack summary (SECTION_STACK_FACTS), unknown when the image recorded none.
    StackSummary functionStackSummaryOf(ISymbol mangled);
    // Before the first type load: register only the types a decode actually reaches, as a
    // one-function payload's table would, not the image's whole table (a served image).
    void resolveTypesOnDemand() { typesOnDemand_ = true; }

    // Load full IR (for execution) - not yet implemented for IRGen
    std::unique_ptr<IR> loadIR();

    // Decode exactly one function's IR record. Standalone: the first call loads the
    // strings, types and per-function index. Seeks to the named function's record via
    // the index and decodes just it. Returns nullptr if the name (canonical:
    // qualifiedCallName) isn't in this module or on malformed data.
    std::unique_ptr<Function> loadIRFunction(ISymbol name);
    // A one-function IR (a spec-store payload): its function, or nullptr (error_ set).
    std::unique_ptr<Function> loadSoleIRFunction();

    // The IR index of this image with no registry work -- strings, the IR header and the
    // per-function index only: each function's canonical name and home module, and the
    // lifecycle role functions' names (empty where absent). What a fresh load publishes from.
    struct ImageFunction { ISymbol name; ISymbol module; uint32_t recordSize; };
    struct ImageIndex {
        std::vector<ImageFunction> functions;
        ISymbol init, thaw, fini, entry, exit, tlsDtor;
    };
    bool loadImageIndex(ImageIndex& out);

    // The whole image as text, one record per line, for `--flag dump-pmod=FILE` and
    // tools/pmoddiff.phorm: the header's fields, each section's size and content hash (so a
    // difference in layout alone still shows), both string tables sorted, each IR function's
    // record size and hash with its entry's flags and borrow facts, then -- `bodies` -- each
    // function's decoded body. Every line is `kind<TAB>key<TAB>value` (a name may hold anything
    // but a tab), so two dumps compare record by record. Empty (error_ set) on an image that does
    // not read.
    std::string dumpText(bool bodies);

    // Get module info without full load
    ISymbol moduleName() const { return moduleName_; }
    uint64_t sourceHash() const { return sourceHash_; }
    uint32_t flags() const { return flags_; }

    // Quick header-only read: returns sourceHash from a .pmod file without full deserialization.
    // Returns 0 if the file can't be read or has invalid magic.
    static uint64_t readSourceHash(const std::filesystem::path& path);

    // Quick header-only read: returns compilerHash from a .pmod file.
    static uint64_t readCompilerHash(const std::filesystem::path& path);

    // Both of the above and the settingsHash, from one read of the header: what a pmod's own
    // freshness is decided on. False (all 0) when the file can't be read or has invalid magic.
    static bool readFreshnessHashes(const std::filesystem::path& path, uint64_t& compilerHash,
                                    uint64_t& settingsHash, uint64_t& sourceHash);

    // Quick header-only read: returns the semantic interfaceHash from a .pmod file
    // (0 on unreadable / bad magic / version mismatch). The interface-hash staleness
    // rule compares this against the dependent's stored depInterfaceHash.
    static uint64_t readInterfaceHash(const std::filesystem::path& path);

    // Quick header-only read from an IN-MEMORY pmod image (e.g. a module's early-published
    // interface bytes in the shared store). Sets srcHash + ifaceHash + factsHash from the header
    // and returns true; false on too-small / bad-magic buffer. Lets a dependent read a dep's
    // hashes straight from the shared published bytes -- no thread_local loadedModules().
    static bool readHeaderHashes(const std::vector<uint8_t>& bytes, uint64_t& srcHash,
                                 uint64_t& ifaceHash, uint64_t& factsHash);

    // The dependency table of the .pmod file at `path`, read without opening the whole image.
    // Empty on error.
    static std::vector<ModuleDepHash> readDependencyHashes(const std::filesystem::path& path);
    // The dependency table of the image this reader has open: what a store entry loaded from it
    // was built against.
    std::vector<ModuleDepHash> dependencyHashes() const;
    // Whether the pmod at `path` is a static library's (SECTION_STATIC_LIBRARY), from its header
    // and section table alone. False when it is absent or unreadable.
    static bool isStaticLibrary(const std::filesystem::path& path);
    // Section `type` of the pmod at `path`, read from the file without opening the whole image.
    // False when the file or the section is absent.
    static bool readSection(const std::filesystem::path& path, uint32_t type,
                            std::vector<uint8_t>& bytes);

    // Get raw file data (for caching). Populated only by the disk open(); EMPTY after openView,
    // which views caller-owned bytes without copying.
    const std::vector<uint8_t>& fileData() const { return fileData_; }

    // The session's pmod byte cache: whole files for open(), shared by every
    // thread, emptied when the last CompileSession closes. Header reads
    // (readSourceHash / readCompilerHash / readDependencyHashes) read only the
    // bytes they need from the file and do not populate it.
    // Clear the entire pmod byte cache. Called when the last CompileSession closes
    // (the cache is session-owned), and by ModuleLoader::clear() (test-suite
    // teardown) so stale bytes from a prior test can't reach the next one --
    // temp-file pmod paths get reused across test cases.
    static void clearPmodCache();
    // Seed the cache with bytes the caller already has in memory (replaces
    // any existing entry). ModuleWriter calls this with the just-emitted
    // pmod image so compileModule's downstream loadModule skips the disk
    // re-read of a file we literally just produced.
    static void primePmodCache(const std::string& path, std::vector<uint8_t> bytes);

    // SECTION_TEMPLATES' quote bodies, decoded with this reader's registries, in section order.
    bool decodeTemplates(NodeList& out);

    // Get error message
    const std::string& getError() const { return error_; }

private:
    // A dependency table from the bytes of an image's SECTION_INTERFACE_STRINGS and
    // SECTION_DEPENDENCIES: the one parse readDependencyHashes and dependencyHashes share.
    static std::vector<ModuleDepHash> parseDependencyHashes(const uint8_t* strBytes, size_t strSize,
                                                            const uint8_t* depBytes, size_t depSize);
    // Section lookup
    const SectionEntry* findSection(SectionType type) const;
    // Does `sec` lie inside the file? If not, error_ names it (`what`) and false comes back.
    bool sectionInBounds(const SectionEntry* sec, const char* what);
    // SECTION_RODATA's entries and bytes (loadGlobalData, loadRodata).
    bool readRodataSection(std::vector<std::pair<uint32_t, uint32_t>>& entries,
                           std::vector<char>& bytes);

    // Decode one function record at the current readPos_ (advances readPos_
    // past it). `sec` (the SECTION_IR entry) bounds the block-data reads. Shared by
    // loadIR's sequential loop and loadIRFunction's indexed seek.
    std::unique_ptr<Function> decodeFunctionAt(const SectionEntry* sec, uint32_t fi);
    // decodeFunctionAt phases, in order: the Function shell from its entry, its params, the
    // abandoned first block pass, block-header scan, instruction/edge decode, ASM payloads.
    std::unique_ptr<Function> makeFunctionFromEntry(const IRFunctionEntry& fnEntry, uint32_t fi);
    bool readFunctionParams(Function& func, const IRFunctionEntry& fnEntry);
    bool readFirstPassBlocks(Function& func, std::vector<BasicBlock*>& blockPtrs,
                             const IRFunctionEntry& fnEntry);
    bool scanBlockHeaders(const uint8_t* blockData, size_t blockDataSize, uint32_t blockCount,
                          size_t& localOffset, std::vector<DecodedBlockInfo>& blockInfos);
    bool decodeBlockInstructions(const uint8_t* blockData, size_t blockDataSize,
                                 const std::vector<DecodedBlockInfo>& blockInfos,
                                 std::vector<BasicBlock*>& blockPtrs);
    bool readAsmBlockPayloads(Function& func, const uint8_t* blockData, size_t blockDataSize,
                              size_t& localOffset);
    // The suspend points after the ASM payloads (module_writer's trailer).
    bool readSuspendPoints(Function& func, const uint8_t* blockData, size_t blockDataSize,
                           size_t& localOffset);

    // loadGlobalData phases, in order: SECTION_DATA, the template-globals layout, the
    // interface entries skipped before and after the exported globals, and one global's merge.
    bool loadDataSection(ModuleGlobalData& result);
    void indexTemplateGlobals(ModuleGlobalData& result, GlobalLayoutIndex& layout);
    void mergeGlobalEntry(ModuleGlobalData& result, GlobalLayoutIndex& layout, const GlobalEntry& entry);
    bool skipInterfaceBeforeGlobals(const InterfaceHeader& ifaceHeader);
    bool skipInterfaceAfterGlobals(const InterfaceHeader& ifaceHeader);
    void mergeInternalGlobals(ModuleGlobalData& result, GlobalLayoutIndex& layout);

    // Idempotently load strings/types + read the IRHeader and the per-function
    // index (irFuncIndex_ / irHeaderCache_). Both loadIR and standalone
    // loadIRFunction call this; the guard means a later loadIR after a lazy
    // loadIRFunction is a no-op. Returns false (error_ set) on malformed data.
    bool ensureIRIndexLoaded();

    // Section loading. loadStrings/loadTypes read the INTERFACE partitions
    // (SECTION_INTERFACE_STRINGS/_TYPES); loadInternalStrings/loadInternalTypes
    // append the INTERNAL partitions (SECTION_INTERNAL_*), called by loadIR before
    // deserializing IR that references internal ids. The *Section helpers do
    // the append + (for types) re-resolution over the full array.
    // After the header is read: bind the session dictionary for a MODULE_SHARED_TYPES image.
    bool bindSharedTypes();
    // After the strings are loaded: adopt the header's module identity, then bindSharedTypes.
    bool bindHeader();
    bool parseImage();   // the image at base_ / size_: header, sections, strings, identity
    bool loadStringSection(uint32_t sectionType, bool required);
    bool loadStrings();
    bool loadInternalStrings();
    bool loadTypeSection(uint32_t sectionType, bool required);
    // Two-phase split of loadTypeSection: decodeTypeSection reads the section's raw type entries into
    // shape_.typeEntries (registry-free); resolveTypeSection registers/resolves them into
    // types_/customTypes_. loadTypeSection = decode + resolve.
    bool decodeTypeSection(uint32_t sectionType, bool& present);
    bool resolveTypeSection();
    // This module's own unexported structs / enums in customTypes_[from, to) marked private
    // in the registry (iface null: the internal partition, never exported).
    void markUnexportedTypesPrivate(uint32_t from, uint32_t to, const ModuleInterface* iface);
    bool resolveTypeEntries(const std::vector<uint32_t>& forwardRegister, const std::vector<bool>* scope);
    // Pass 1b of resolveTypeEntries: register (or reuse) the struct of each listed entry.
    void forwardRegisterStructs(const std::vector<uint32_t>& forwardRegister);
    // Does the type exist (registered, forward-registered, or a pointer whose base exists)?
    bool canResolveTypeId(uint32_t typeId) const;
    // Does the type exist AND have its final size (per `finalized`)?
    bool isTypeIdFullyResolved(uint32_t typeId, const std::vector<bool>& finalized) const;
    // The Pass 2 starting set: entries already sized or settled by an earlier resolve.
    std::vector<bool> initialFinalizedFlags() const;
    // Finalize the struct at `i` once its fields are sized; false = deferred to a later round.
    bool resolveStructEntry(uint32_t i, std::vector<bool>& finalized);
    // Register/finalize the enum at `i`; nullptr = payloads not ready, deferred.
    TypeInfo::ConstPointer resolveEnumEntry(uint32_t i);
    // Register the buffer at `i`; nullptr = deferred.
    TypeInfo::ConstPointer resolveBufferEntry(uint32_t i);
    // One Pass 2 round over the in-scope unfinalized entries; false = error_ set.
    bool resolveTypeEntryRound(const std::vector<bool>* scope, std::vector<bool>& finalized,
                               uint32_t& resolved);
    // typesOnDemand_: resolve the entry at `idx` and every unresolved entry it reaches.
    void resolveTypeClosure(uint32_t idx);
    bool loadTypes();
    bool loadInternalTypes();
    bool loadAST();
    // loadAST phase: read `count` generic type templates and register them.
    bool readGenericTypeTemplates(uint32_t count, std::vector<ISymbol>& loadedTemplateNames);
    // loadAST phase: connect each loaded template to its parameterized TypeInfo.
    void linkGenericTemplates(const std::vector<ISymbol>& loadedTemplateNames);
    // loadAST phase: read `count` generic function entries.
    bool readGenericFunctions(uint32_t count, std::vector<ISymbol>& loadedGenericFuncNames,
                              std::vector<CallableInfo*>& loadedConcreteInlines);
    // One generic function entry (entry #i): read it, then dispatch on its role.
    bool readGenericFunctionEntry(uint32_t i, std::vector<ISymbol>& loadedGenericFuncNames,
                                  std::vector<CallableInfo*>& loadedConcreteInlines);
    // Hand a body the registry now owns to the deferred-body store (no-op without a body).
    void deferImportedBody(Node* decl, const std::shared_ptr<FrozenImportContext>& bodyCtx,
                           std::vector<uint8_t>& bodyBytes);
    // Register a standalone generic function template read by readGenericFunctionEntry.
    void registerStandaloneGeneric(const GenericFunctionEntry& entry, ISymbol name,
                                   std::unique_ptr<Node> astNode,
                                   const std::shared_ptr<FrozenImportContext>& bodyCtx,
                                   std::vector<uint8_t>& bodyBytes,
                                   std::vector<ISymbol>& loadedGenericFuncNames);
    // Register a concrete inlinable whose source AST was transported for consumer inlining.
    void registerConcreteInline(const GenericFunctionEntry& entry, ISymbol name,
                                std::unique_ptr<Node> astNode,
                                const std::shared_ptr<FrozenImportContext>& bodyCtx,
                                std::vector<uint8_t>& bodyBytes,
                                std::vector<ISymbol>& loadedGenericFuncNames,
                                std::vector<CallableInfo*>& loadedConcreteInlines);
    // loadAST phase: attach the module's template globals to everything loadAST registered.
    void attachDependencyGlobals(const std::vector<ISymbol>& loadedTemplateNames,
                                 const std::vector<ISymbol>& loadedGenericFuncNames,
                                 const std::vector<CallableInfo*>& loadedConcreteInlines);
    // Register macro-kernel quote bodies in the process-global
    // TemplateStore so IR mov_ri-baked content-hashes resolve at
    // __syn_instantiate time. Idempotent across multiple pmod loads
    // because hashing is content-based.
    bool loadTemplates();
    bool loadDependencies(ModuleInterface& iface);
    // SECTION_INTERNAL_META -> iface.internalGlobals/internalFunctions. Missing
    // section (interface-only publish) is success with empty lists.
    bool loadInternalMeta(ModuleInterface& iface);

    // Interface-body (SECTION_INTERFACE) parse/resolve split. decodeInterfaceBody reads the
    // functions/structs/.../genericAliases descriptors into shape_ with NO registry access;
    // resolveInterfaceBody rebuilds them into a per-consumer ModuleInterface via resolveTypeId.
    bool decodeInterfaceBody();
    bool resolveInterfaceBody(ModuleInterface& iface);
    // A function entry's signature head -- names, return type, flags, source module; the
    // caller adds the params, which the exported and internal tables store differently.
    ModuleInterface::FunctionSig functionSigOf(const FunctionEntry& entry);
    bool readBorrowFacts(SectionType type);
    bool readStackFacts();   // SECTION_STACK_FACTS into shape_.stackFacts

    // Type resolution. resolveTypeId takes an id as the bytes spell it; resolveEntryTypeId an
    // id into this reader's table, as its entries spell them. The two differ only for a
    // MODULE_SHARED_TYPES image, whose ids index the session dictionary (resolveSharedTypeId).
    TypeInfo::ConstPointer resolveTypeId(uint32_t typeId);
    TypeInfo::ConstPointer resolveEntryTypeId(uint32_t typeId);
    TypeInfo::ConstPointer resolveSharedTypeId(uint32_t dictId);

    // Restore a specialization's generic arguments from its decoded entry onto
    // `type`. Two callers: the TEK_STRUCT case, which finalizes and breaks
    // inside the switch and so never reaches the common tail, and that tail
    // itself for every other kind.
    void restoreGenericArgs(uint32_t entryIndex, TypeInfo::ConstPointer type);
    ISymbol getString(uint32_t stringId);

    // Helper to read data from buffer at readPos_
    template<typename T>
    bool read(T& value) {
        if (readPos_ + sizeof(T) > size_) {
            error_ = "Unexpected end of file";
            return false;
        }
        std::memcpy(&value, base_ + readPos_, sizeof(T));
        readPos_ += sizeof(T);
        return true;
    }

    // `fn(entry)` for each SECTION_TEMPLATE_GLOBALS entry, in order, stopping at a short read;
    // nothing when the section is absent (an interface-only pmod). readPos_ is restored.
    template <typename Fn>
    void forEachTemplateGlobal(Fn&& fn) {
        const SectionEntry* tgSec = findSection(SECTION_TEMPLATE_GLOBALS);
        if (!tgSec) return;
        const size_t saved = readPos_;
        readPos_ = tgSec->offset;
        TemplateGlobalsHeader tgh;
        if (read(tgh)) {
            for (uint32_t i = 0; i < tgh.count; i++) {
                DependencyGlobalEntry dg;
                if (!read(dg)) break;
                fn(dg);
            }
        }
        readPos_ = saved;
    }

    // The positional type-parameter names of a generic (`count` of them, read here), with
    // the TYPE_PARAM placeholders AST deserialization resolves them through ensured.
    bool readTypeParams(uint8_t count, std::vector<ISymbol>& out);

    // The GlobalDef of a global entry: its name, type, constness and extern initializer.
    ModuleInterface::GlobalDef globalDefOf(const GlobalEntry& entry);

    CompileContext& ctx_;         // owns the target registries + the segments a scratch IR shares
    CallableRegistry& callables_;  // = ctx_.callables
    TypeRegistry& types_;          // = ctx_.types
    std::vector<uint8_t> fileData_;   // owning byte buffer -- populated by the disk open() path only
    // Non-owning read cursor. Points into fileData_ for open() (disk), or directly at caller-owned
    // bytes for openView (zero-copy). EVERY section/string/blob read and read<T> goes through
    // base_/size_, never fileData_ directly, so both open modes share one read path. Valid for the
    // reader's lifetime: the owning fileData_ is never resized post-open, and openView's caller
    // guarantees the viewed bytes outlive the reader.
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t readPos_ = 0;
    PmodHeader header_;

    // Section table
    std::vector<SectionEntry> sections_;

    // Per-function IR index (name -> record offset/size within SECTION_IR),
    // populated by ensureIRIndexLoaded from the image's index; used by loadIRFunction to
    // seek+decode a single function without decoding the whole section.
    std::vector<IRFuncIndexEntry> irFuncIndex_;
    FlatMap<ISymbol, size_t> irFuncIndexByName_;
    bool irIndexLoaded_ = false;   // ensureIRIndexLoaded ran (idempotent guard)
    IRHeader irHeaderCache_{};     // IRHeader read by ensureIRIndexLoaded (init/main indices)

    // Loaded sections
    std::vector<ISymbol> strings_;
    std::vector<TypeInfo::ConstPointer> customTypes_;
    // The decode context this import's deferred generic bodies share; built on first need.
    std::shared_ptr<FrozenImportContext> frozenCtx_;
    std::shared_ptr<FrozenImportContext> frozenImportContext();

    // ModuleShape: the consumer-INDEPENDENT parsed form of an interface -- type entries plus the
    // function/global/operator/sigil/... interface-body descriptors, all string-id / type-id based,
    // holding NO TypeInfo* (so it is shareable read-only across concurrent consumers). decodeInterfaceBody
    // fills it from bytes with no registry access; resolveInterfaceBody turns it into a per-consumer
    // ModuleInterface via resolveTypeId. Resolve state (customTypes_) stays on the reader.
    //
    // Variable-length wire records (a fixed head + a run of tail records) are stored as a head entry
    // plus a vector of the tail records -- the same shape the writer laid down, kept id-based.
    struct StoredFunctionEntry { FunctionEntry entry; std::vector<ParamEntry> params; };
    struct StoredActorEntry    { ActorEntry entry;    std::vector<ParamEntry> params; };
    struct StoredExternFn      { ExternFunctionEntry entry; std::vector<uint32_t> paramTypeIds; };
    struct StoredExternDll     { ExternDllEntry entry; std::vector<StoredExternFn> functions; };
    struct StoredGenericAlias {
        uint32_t nameId = 0, targetTypeId = 0;
        std::vector<uint32_t> typeParamIds;
        struct Specialization {
            uint16_t paramCount = 0;
            uint32_t targetTypeId = 0;
            std::vector<uint32_t> patternTypeIds;   // one per parameter of the alias
        };
        std::vector<Specialization> specializations;
    };
    struct ModuleShape {
        std::vector<StoredTypeEntry> typeEntries;

        // Interface-body descriptors (SECTION_INTERFACE), decoded id-based.
        InterfaceHeader ifaceHeader{};
        std::vector<StoredFunctionEntry> functions;
        std::vector<StructEntry>         structs;
        std::vector<EnumEntry>           enums;
        std::vector<StoredActorEntry>    actors;
        std::vector<GlobalEntry>         globals;
        std::vector<StoredExternDll>     externDlls;
        std::vector<OperatorSyntaxEntry> operatorSyntax;
        std::vector<LiteralSigilEntry>   literalSigils;
        std::vector<TypeSuffixEntry>     typeSuffixes;
        struct StoredSignaturePattern {
            SignaturePatternEntry entry;
            std::vector<uint32_t> signatureTypeIds;
        };
        struct StoredRegistryHook {
            RegistryHookEntry entry;
            StoredSignaturePattern pattern;
        };
        std::vector<StoredRegistryHook>  registryHooks;
        struct StoredTraitRequirements {
            TraitRequirementsEntry entry;
            std::vector<StoredSignaturePattern> functions;
        };
        std::vector<StoredTraitRequirements> traitRequirements;
        std::vector<TraitEntry>          traits;
        std::vector<TraitAssocEntry>     traitAssocs;
        std::vector<StoredGenericAlias>  genericAliases;
        // SECTION_BORROW_FACTS, by the function's mangled-name string id.
        FlatMap<uint32_t, BorrowFacts> borrowFacts;
        // SECTION_STACK_FACTS, by the function's mangled-name string id.
        FlatMap<uint32_t, StackSummary> stackFacts;
    };
    ModuleShape shape_;
    // One stored signature over type parameters: its bytes, then as this consumer's types.
    bool readSignaturePattern(ModuleShape::StoredSignaturePattern& stored);
    SignaturePattern signaturePatternOf(const ModuleShape::StoredSignaturePattern& stored);

    // Range appended by the most recent decodeTypeSection, consumed by resolveTypeSection's Pass 1b
    // struct forward-register. (Pass 2's multi-round resolution is whole-array and needs neither.)
    size_t typeDecodeBase_ = 0;
    uint32_t typeDecodeCount_ = 0;

    // MODULE_SHARED_TYPES: the session dictionary the image's custom ids index, and which
    // table entry each dictionary id was copied into.
    PayloadTypeDict* typeDict_ = nullptr;
    FlatMap<uint32_t, uint32_t> dictToLocal_;
    std::vector<uint32_t> localToDict_;
    bool resolvingShared_ = false;

    // resolveTypesOnDemand: the type tables are decoded but an entry is resolved into the
    // registry only when an id first reaches it, with its closure. `resolving_` marks the
    // entries of the closures in progress, which Pass 2 resolves itself.
    bool typesOnDemand_ = false;
    std::vector<bool> resolving_;

    ISymbol moduleName_;
    uint64_t sourceHash_ = 0;
    uint32_t flags_ = 0;

    // functionFlagsOf's index: every function entry's flags by mangled name,
    // functionNameOf's, its recorded name, functionBorrowFactsOf's, its borrow facts, and
    // functionStackSummaryOf's, its stack summary.
    FlatMap<ISymbol, uint16_t> flagsByMangled_;
    FlatMap<ISymbol, ISymbol> nameByMangled_;
    FlatMap<ISymbol, BorrowFacts> borrowByMangled_;
    FlatMap<ISymbol, StackSummary> stackByMangled_;
    bool flagsIndexed_ = false;
    void indexFunctionFacts();

    bool headerLoaded_ = false;
    bool stringsLoaded_ = false;          // interface string partition loaded
    bool internalStringsLoaded_ = false;  // internal string partition appended
    bool typesLoaded_ = false;            // interface type partition loaded
    bool internalTypesLoaded_ = false;    // internal type partition appended
    bool astLoaded_ = false;
    bool templatesLoaded_ = false;

    // AST deserialization context adapter
    struct AstCtx : AstDeserializeContext {
        ModuleReader& r;
        AstCtx(ModuleReader& r) : r(r) {}
        ISymbol getString(uint32_t id) override { return r.getString(id); }
        TypeInfo::ConstPointer resolveTypeId(uint32_t id) override {
            auto t = r.resolveTypeId(id);
            // TYPE_NULLPTR resolves to null ON PURPOSE (the faithful "no type
            // recorded" roundtrip), so it is not a miss.
            if (!t && id != TYPE_NULLPTR) ++unresolvedTypeIds;
            return t;
        }
        // Misses counted for the ONE caller that can act on them: a buffer's length
        // expression is deserialized DURING the type-table walk, so a type it names
        // may not exist yet and that entry must defer. Every other blob in this file
        // is read after the table has settled, where a miss is a real absence; those
        // callers ignore this.
        int unresolvedTypeIds = 0;
    };
    AstCtx astCtx_{*this};

    std::string error_;
};

// A VReg is never copied byte for byte (its bit-field layout is the compiler's):
// read the packed uint32_t and vregUnpack it.
template<> bool ModuleReader::read<VReg>(VReg& value) = delete;

// A fresh-loaded module's pmod image as one consumer serves from it: a reader bound to the image, whose tables resolve into that consumer's context on
// the first decode, and the image's rodata, which a served body's references resolve against.
// One per (consumer context, image): CompileContext::servedImages.
struct ServedImage {
    std::shared_ptr<const std::vector<uint8_t>> bytes;   // keeps the viewed image alive
    ModuleReader reader;
    RodataSegment rodata;
    explicit ServedImage(CompileContext& ctx) : reader(ctx) { reader.resolveTypesOnDemand(); }
};
