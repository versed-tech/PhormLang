#pragma once

#include <platphorm/flat_map.h>

#include <transphorm/actor_charging.h>   // ChargingRecord
#include <transphorm/aot_library_manifest.h>
#include <transphorm/ast.h>
#include <transphorm/borrow_facts.h>   // BorrowFacts (held by value)
#include <transphorm/ir_core.h>
#include <transphorm/ISymbol.h>
#include <transphorm/module_dep_hash.h>   // ModuleDepHash (returned by value)
#include <transphorm/module_facts.h>
#include <transphorm/module_format.h>
#include <transphorm/payload_type_dict.h>
#include <transphorm/registry_hooks.h>
#include <transphorm/stack_summary.h>   // StackSummary (held by value)
#include <transphorm/trait_requirements.h>

#include <vector>
#include <string>
#include <functional>
#include <initializer_list>
#include <set>
#include <utility>

struct GenericTypeTemplate;  // Forward declaration (defined in type_registry.h)
struct GenericTypeAlias;     // Forward declaration (defined in type_registry.h)

// The flag bits every exported or internal function entry carries for its callable's
// inferred facts: purity, termination, and noReturn. One helper so no export site can
// forget one -- a lost fact reads exactly like a correct conservative answer.
uint16_t exportCallableFlags(const Function* fn);
// Its callable's borrow facts, unknown (and so not written) when it has none.
const BorrowFacts& exportBorrowFacts(const Function* fn);
// Its callable's stack summary, unknown (and so not written) when it has none.
StackSummary exportStackSummary(const Function* fn);

// An internal function entry's flags (collectInternals).
uint16_t internalEntryFlags(const Function* func);
// The parameters a function's export or internal record declares: its body's, except an
// actor's, whose body takes only its environment (genActorFunctionDecl) while a spawn site
// checks and packs the DECLARED parameters, which its callable's signature carries.
std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> exportedParams(const Function& f);

/**
 * ModuleWriter - Serializes compiled Phorm code to .pmod binary format
 *
 * Usage:
 *   ModuleWriter writer;
 *   writer.setModuleName("mymodule");
 *   writer.setSourceHash(hash);
 *   writer.addExportedFunction(...);
 *   writer.addExportedStruct(...);
 *   writer.addExportedGlobal(...);
 *   writer.write("output.pmod");
 */
class ModuleWriter {
public:
    ModuleWriter();

    // Module metadata
    void setModuleName(ISymbol name);
    void setSourceHash(uint64_t hash);
    // Add exports. `borrow` is the function's inferred borrow facts (SECTION_BORROW_FACTS), and
    // `stack` its stack summary (SECTION_STACK_FACTS); an unknown one is not written.
    void addExportedFunction(ISymbol name, ISymbol mangledName, TypeInfo::ConstPointer returnType,
                             const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                             uint16_t flags, ISymbol sourceModule, const BorrowFacts& borrow,
                             const StackSummary& stack);
    void addExportedStruct(const TypeInfo* type);
    void addExportedEnum(const TypeInfo* type);
    void addExportedActor(ISymbol name,
                          TypeInfo::ConstPointer actorType,
                          const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                          uint16_t flags);
    // `extraFlags` is OR'd into the operator/fixity bits this computes itself --
    // the purity bits, whose value the caller has and this does not.
    void addExportedOperator(ISymbol lexeme, ISymbol mangledName, TypeInfo::ConstPointer returnType,
                             const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                             Fixity fixity, uint16_t extraFlags,
                             ISymbol sourceModule, const BorrowFacts& borrow, const StackSummary& stack);

    // Add global variable (constants are globals with isConst=true; a
    // threadlocal is one whose offset resolves against the per-thread block).
    // `initNode` is the runtime initializer (null when statically initialized);
    // it is serialized HERE, not at write time, so its strings are interned in the
    // interface partition and the front-end publish carries the same blob as the pmod.
    // `constValue`: a named integer constant's value, or null (CompileContext::namedConstants).
    // No default arguments -- every caller states all seven.
    void addExportedGlobal(ISymbol name, TypeInfo::ConstPointer type,
                           bool isConst, ISymbol externInitName,
                           bool isThreadlocal, const Node* initNode, const int64_t* constValue);

    // Convenience: add a const global
    void addExportedConstant(ISymbol name, TypeInfo::ConstPointer type);

    // Add extern function declaration (for runtime registration). `exported`: declared in
    // this module's `export #from`, so importers may name it.
    void addExternFunction(ISymbol alias, ISymbol symbol,
                           ISymbol dllPath, TypeInfo::ConstPointer returnType,
                           const std::vector<TypeInfo::ConstPointer>& paramTypes,
                           bool isVariadic, bool exported);

    // Add a dependency (imported module). depInterfaceHash: the dep's interfaceHash at THIS module's
    // build time (staleness). No compilation-time base/size -- a body's global disp is module-local
    // + portable, base is a per-consumer runtime decision.
    void addDependency(ISymbol moduleName, uint64_t hash, uint64_t depInterfaceHash,
                       uint64_t depFactsHash, bool ranAtComptime);

    // Add generic type template (struct/enum with type params + ctor/dtor templates);
    // `flags` are GenericTemplateFlag bits.
    void addGenericTemplate(const GenericTypeTemplate& tmpl, uint16_t flags);

    // Add generic function template (standalone generic function, or ctor/dtor associated with a type)
    void addGenericFunction(ISymbol name, const Node& ast,
                            ISymbol owner, GenericFunctionRole role, uint16_t flags);

    // Add generic type alias (using<T> Name = GenericType<..., T, ...>;)
    void addGenericTypeAlias(const GenericTypeAlias& alias);

    // Add operator syntax registration (#operator directive — so importers can parse the operator)
    void addOperatorSyntax(ISymbol lexeme, Fixity fixity, int precedence, Assoc assoc,
                           ISymbol sourceModule, uint32_t declSequenceIndex);

    // Add sigil literal registration (#literal directive — so importers can lex the sigil)
    void addLiteralSigil(ISymbol prefix, char open, char close, ISymbol handlerName,
                         ISymbol sourceModule, uint32_t declSequenceIndex);

    // Add an #on_register hook, so importers run it over what they register.
    void addRegistryHook(const RegistryHook& hook);

    // Add a `#trait ... requires`, so importers decide the trait for their own types.
    void addTraitRequirements(const TraitRequirements& declared);

    // Add #typesuffix registration (so importers can parse the postfix type
    // pattern). Single-token suffix form. rhsType carries the binder as
    // TYPE_PARAM[0].
    void addTypeSuffix(ISymbol binder, ISymbol suffixToken,
                       TypeInfo::ConstPointer rhsType, ISymbol sourceModule);

    // Add user-defined trait registration (#trait directive)
    void addTrait(ISymbol name);

    // Add trait-to-type association (#addTrait Type "TraitName")
    // isGeneric: true for `#addTrait<T> Array<T> "X"` (typeName is the template's
    // BASE name and every specialization inherits), false for a concrete type.
    void addTraitAssociation(ISymbol typeName, ISymbol typeModule, ISymbol traitName, bool isGeneric);

    // Set the mask of built-in trait bits (user trait bits are stripped from serialized type flags)
    void setBuiltinTraitMask(uint64_t mask) { builtinTraitMask_ = mask; }

    // Set the IR to serialize
    void setIR(const IR& ir);

    // A module built as a static library: its manifest becomes SECTION_STATIC_LIBRARY. Not
    // owned; it must outlive the write.
    void setStaticLibrary(const AotLibraryManifest* manifest);
    // A module's charging build: its record becomes SECTION_ACTOR_CHARGING. Not owned.
    void setChargingRecord(const ChargingRecord* record);

    // Give the interface-only publish access to the module's own globals so
    // SECTION_TEMPLATE_GLOBALS and SECTION_DATA are emitted without a full
    // setIR. Only the globals are read -- never function bodies -- and they are
    // fully built during IRGen and stable at publish time (all global appends
    // are front-end; Runtime::serializeModule checks that), so this is
    // race-free. A dependent builds this module's global block from these
    // sections alone, and specializes an imported generic whose body
    // references a module-private const through them.
    void setIRForTemplateGlobals(const IR* ir) { irForTemplateGlobals_ = ir; }

    // Add a macro-kernel quote template body (SECTION_TEMPLATES). Serialized to a
    // blob NOW so any strings it references are interned during the export
    // populate (the INTERFACE phase) -- template strings are part of the interface
    // and must get stable interface-partition IDs, else the blob's embedded IDs
    // differ between the interface-only publish and the full pmod (they'd be
    // interned at write-time, after setIR's internal strings). Pass null for an
    // absent body (serialized as a zero-size marker).
    void addTemplateBody(const Node* body);

    // Write the full pmod to file (+ prime the byte cache).
    bool write(const std::string& path);
    // Did write() publish `path` in this process, and is the file on disk still that one (its
    // mtime unchanged since)? Force-recompile without recompile-since reuses only these.
    static bool publishedByThisProcess(const std::string& path);

    // Build the pmod image into a caller buffer -- no disk, no cache. With no
    // setIR the backend sections are empty => interface-only bytes for the
    // early-interface publish.
    bool writeToBuffer(std::vector<uint8_t>& out);

    // Get error message if write failed
    const std::string& getError() const { return error_; }

    // The backend facts the last image built here recorded (empty bits, hash 0 for none).
    const ModuleFacts& writtenFacts() const { return writtenFacts_; }
    // The dependency table this writer records (SECTION_DEPENDENCIES), in its order.
    std::vector<ModuleDepHash> dependencyHashes() const;

    // Flip to the internal string/type phase: capture the interface-partition
    // sizes so the two shared tables can be sliced into interface vs internal
    // sections. Idempotent. Called at the END of the export populate (before
    // setIR, which interns internal IR symbols); write() calls it again as a
    // no-op fallback. Public so the populate helper can freeze the boundary.
    void beginInternalPhase();

    // Refer to strings by their process ISymbol index instead of a string table
    // (MODULE_SYMBOL_STRINGS). For an image that never leaves the process -- a spec
    // payload -- whose strings every consumer already has interned. Call before
    // anything is added.
    void useSymbolStrings();

    // Refer to custom types by their id in `dict` instead of a type table
    // (MODULE_SHARED_TYPES). Same scope as useSymbolStrings, which must come first:
    // a dictionary entry's strings are ISymbol indices.
    void useSharedTypes(PayloadTypeDict& dict);

private:
    // String table management
    uint32_t addString(ISymbol s);
    uint32_t getStringId(ISymbol s);
    ISymbol stringAt(uint32_t id) const;

    // Type management
    uint32_t addType(const TypeInfo* type);
    uint32_t getTypeId(const TypeInfo* type);
    uint32_t getBuiltinTypeId(const TypeInfo* type);

    // Section writers. writeStringTable/writeTypeTable emit only the INTERFACE
    // partition ([0..interfaceStringCount_) / [0..interfaceTypeCount_)); the
    // *Internal* variants emit the remaining tail into SECTION_INTERNAL_*. The
    // *Slice helpers serialize strings_/customTypes_[begin..end) as a self-
    // contained section (offsets/ids relative so the reader appends).
    void writeStringSlice(std::vector<uint8_t>& buffer, size_t begin, size_t end);
    void writeStringTable(std::vector<uint8_t>& buffer);
    void writeInternalStringTable(std::vector<uint8_t>& buffer);
    // Sort the internal string partition so its ids are build-order-independent (determinism
    // hardening). Call after collectInternals, before the content sections serialize.
    void canonicalizeInternalStrings();
    void writeTypeSlice(std::vector<uint8_t>& buffer, size_t begin, size_t end);
    // The trait bits an image stores for `type`. A const type's leave out what the type it wraps
    // has: every reader looks through the const, and whether the wrapper got the bit as well
    // depends on which functions this registry met.
    uint64_t storedTypeFlags(const TypeInfo* type) const;
    // One type's table entry, its ids from getStringId/getTypeId. False (error_ set) for
    // a kind no table can hold.
    bool buildTypeEntry(const TypeInfo* type, const std::vector<uint8_t>* sizeExprBlob,
                        StoredTypeEntry& out);
    void appendTypeEntry(std::vector<uint8_t>& buffer, const StoredTypeEntry& stored);
    // The shared-dictionary entry for `type` (useSharedTypes).
    void fillSharedTypeEntry(const TypeInfo* type, PayloadTypeDict::Entry& out);
    void writeTypeTable(std::vector<uint8_t>& buffer);
    void writeInternalTypeTable(std::vector<uint8_t>& buffer);
    bool buildImage(std::vector<uint8_t>& image);          // full module: the 14-section list

    // Framing shared by every image build: reserve header + section table, emit the given ordered
    // sections (empty ones are dropped), fold the interface-partition sections into interfaceHash, patch
    // the header. The section LIST is the only thing that differs between a full-module image (buildImage)
    // and a single-function-body image (writeFunctionBody) -- no mode flag. The caller runs the phase
    // setup (beginInternalPhase / collectInternals) before calling this.
    using SectionFn = std::function<void(std::vector<uint8_t>&)>;
    bool assembleImage(std::vector<uint8_t>& image,
                       std::initializer_list<std::pair<SectionType, SectionFn>> sectionList);
    void writeInterface(std::vector<uint8_t>& buffer);
    void writeInternalMeta(std::vector<uint8_t>& buffer);  // SECTION_INTERNAL_META
    void writeTemplateGlobals(std::vector<uint8_t>& buffer);// SECTION_TEMPLATE_GLOBALS
    void writeDependencies(std::vector<uint8_t>& buffer);
    void writeFunctionFacts(std::vector<uint8_t>& buffer);
    void writeStackFacts(std::vector<uint8_t>& buffer);   // SECTION_STACK_FACTS
    struct ExportedFunction;
    // SECTION_BORROW_FACTS (exported functions) or SECTION_INTERNAL_BORROW_FACTS (internal).
    void writeBorrowFacts(const std::vector<ExportedFunction>& functions, std::vector<uint8_t>& buffer);
    // The string table entries the borrow-facts sections name: each result's and free's part.
    void addBorrowPartStrings(const BorrowFacts& borrow);
    void writeRodata(std::vector<uint8_t>& buffer);
    void writeData(std::vector<uint8_t>& buffer);
    void writeIR(std::vector<uint8_t>& buffer);
    void writeASTSection(std::vector<uint8_t>& buffer);
    // Serialize the macro-kernel template bodies the IR references.
    // Each entry: u32 body-size + serialized AST blob. Bodies are written
    // in IR's `templateBodies` order; the loader registers each in the
    // process's TemplateStore by content hash (idempotent).
    void writeTemplatesSection(std::vector<uint8_t>& buffer);

    // Helper to append data to buffer
    template<typename T>
    void append(std::vector<uint8_t>& buffer, const T& value) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&value);
        buffer.insert(buffer.end(), ptr, ptr + sizeof(T));
    }

    void appendBytes(std::vector<uint8_t>& buffer, const void* data, size_t size) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(data);
        buffer.insert(buffer.end(), ptr, ptr + size);
    }

    // String table. One contiguous id space, split into an INTERFACE partition
    // (ids [0..interfaceStringCount_)) and an INTERNAL partition (the rest),
    // written as SECTION_STRINGS vs SECTION_INTERNAL_STRINGS. All interface
    // strings are interned during the interface phase (export populate); the flip
    // happens in beginInternalPhase() right before collectInternals().
    std::vector<ISymbol> strings_;
    FlatMap<ISymbol, uint32_t> stringToId_;
    ModuleFacts writtenFacts_;   // writeFunctionFacts' bits, assembleImage's facts hash
    bool symbolStrings_ = false;   // useSymbolStrings: ids are ISymbol indices, strings_ holds only ""
    PayloadTypeDict* typeDict_ = nullptr;   // useSharedTypes: custom type ids index this
    // While a length expression is serialized for a dictionary entry: every custom type id
    // getTypeId hands out, so a consumer can resolve those types before the expression.
    std::vector<uint32_t>* customTypeIdCollector_ = nullptr;

    // Type table (custom types only). Same interface/internal partition as
    // strings: [0..interfaceTypeCount_) is the interface partition.
    std::vector<const TypeInfo*> customTypes_;
    FlatMap<const TypeInfo*, uint32_t> typeToId_;
    // Serialized buffer-length expressions for expression-sized BUFFER types, keyed
    // by the type. Filled in addType BEFORE the type takes its id (serializing
    // interns the strings and types the expression names, and those must get lower
    // ids -- see the note there) and emitted by writeTypeSlice; absent for every
    // other kind.
    FlatMap<const TypeInfo*, std::vector<uint8_t>> bufferSizeExprBlobs_;

    // Interface/internal partition boundary. internalPhase_ flips true in
    // beginInternalPhase(); the counts capture the interface-partition sizes at
    // that instant so writeStringTable/writeTypeTable can slice the two sections.
    bool internalPhase_ = false;
    uint32_t interfaceStringCount_ = 0;
    uint32_t interfaceTypeCount_ = 0;

    // Exported functions
    struct ExportedFunction {
        uint32_t nameId;          // Base name string ID
        uint32_t mangledNameId;   // Mangled name string ID
        uint32_t returnTypeId;
        std::vector<std::pair<uint32_t, uint32_t>> params; // (nameId, typeId)
        uint16_t flags;
        uint32_t sourceModuleId;  // Generic template's source module (0 = this module)
        BorrowFacts borrow;       // SECTION_BORROW_FACTS; written only when known
        StackSummary stack;       // SECTION_STACK_FACTS; written only when known
    };
    std::vector<ExportedFunction> exportedFunctions_;

    // Exported structs/enums (type IDs)
    std::vector<uint32_t> exportedStructs_;
    std::vector<uint32_t> exportedEnums_;

    // Exported actors
    struct ExportedActor {
        uint32_t nameId;
        std::vector<std::pair<uint32_t, uint32_t>> params;
        uint16_t flags;
    };
    std::vector<ExportedActor> exportedActors_;

    // Operators are stored in exportedFunctions_ with FN_OPERATOR flag set.

    // Exported globals (constants are globals with isConst=true)
    struct ExportedGlobal {
        uint32_t nameId;
        uint32_t typeId;
        uint32_t externInitNameId;  // 0 if not extern-initialized
        bool isConst;
        bool isThreadlocal = false;
        uint32_t offset = 0;   // Rebased offset in module-own data
        uint32_t size = 0;
        std::vector<uint8_t> initAstBlob;   // serialized initNode, empty when none
        bool hasConstValue = false;
        int64_t constValue = 0;
    };
    std::vector<ExportedGlobal> exportedGlobals_;

    // Extern function declarations (for runtime registration), grouped by DLL
    struct ExternFunction {
        uint32_t aliasId;       // Local name (e.g., "_c_sin")
        uint32_t symbolId;      // DLL symbol (e.g., "sin")
        uint32_t returnTypeId;
        std::vector<uint32_t> paramTypeIds;
        bool isVariadic = false;
        bool exported = false;  // `export #from` in this module
    };
    FlatMap<uint32_t, std::vector<ExternFunction>> externsByDll_;  // dllPathId -> functions

    // Dependencies
    struct StoredDependency {
        uint32_t nameId;
        uint64_t hash;
        uint64_t interfaceHash;   // dep's interfaceHash at my build time (staleness check)
        uint64_t factsHash;       // dep's factsHash as I consumed it; 0 = I consumed no facts
        bool ranAtComptime;       // my comptime ran its code: its source hash gates me
    };
    std::vector<StoredDependency> dependencies_;

    // Generic type templates (pre-serialized AST blobs)
    struct StoredTemplate {
        uint32_t nameId;
        uint8_t kind;
        uint16_t flags;          // GenericTemplateFlag bits
        std::vector<uint32_t> typeParamIds;
        std::vector<uint8_t> astBlob;
    };
    std::vector<StoredTemplate> storedTemplates_;

    // Generic function templates (pre-serialized AST blobs)
    struct StoredGenericFunction {
        uint32_t nameId;
        uint32_t ownerStringId;  // 0 if standalone
        uint8_t role;            // GenericFunctionRole
        uint16_t flags;          // GenericFunctionFlag bits
        std::vector<uint32_t> typeParamIds;  // Only for GFN_FUNCTION
        std::vector<uint8_t> astBlob;        // the declaration, body written as null
        std::vector<uint8_t> bodyBlob;       // the body alone (empty = none)
        std::vector<uint32_t> namedTypeIds;  // named type ids the body references
    };
    std::vector<StoredGenericFunction> storedGenericFunctions_;
    // While a generic body is serialized: every named type id getTypeId hands out.
    std::set<uint32_t>* namedTypeIdCollector_ = nullptr;

    // Operator syntax registrations (#operator directives)
    struct StoredOperatorSyntax {
        uint32_t lexemeId;
        uint8_t fixity;     // 0=prefix, 1=infix, 2=postfix
        uint8_t assoc;      // 0=left, 1=right
        int16_t precedence;
        uint32_t sourceModuleId;     // String-table id of the originating module (0 = empty/script)
        uint32_t declSequenceIndex;  // Position among that module's #operator decls
    };
    std::vector<StoredOperatorSyntax> storedOperatorSyntax_;

    // Sigil literal registrations (#literal directives)
    struct StoredLiteralSigil {
        uint32_t prefixId;           // 0 = no prefix
        uint8_t openChar;
        uint8_t closeChar;
        uint32_t handlerNameId;
        uint32_t sourceModuleId;
        uint32_t declSequenceIndex;
    };
    std::vector<StoredLiteralSigil> storedLiteralSigils_;

    struct StoredSignaturePattern {
        SignaturePatternEntry entry;
        std::vector<uint32_t> signatureTypeIds;
    };
    StoredSignaturePattern storeSignaturePattern(const SignaturePattern& pattern);
    void appendSignaturePattern(std::vector<uint8_t>& buffer, const StoredSignaturePattern& stored);

    // #on_register hooks
    struct StoredRegistryHook {
        RegistryHookEntry entry;
        StoredSignaturePattern pattern;
    };
    std::vector<StoredRegistryHook> storedRegistryHooks_;

    // `#trait ... requires` declarations
    struct StoredTraitRequirements {
        TraitRequirementsEntry entry;
        std::vector<StoredSignaturePattern> functions;
    };
    std::vector<StoredTraitRequirements> storedTraitRequirements_;

    // #typesuffix registrations
    struct StoredTypeSuffix {
        uint32_t binderId;
        uint32_t suffixTokenId;
        uint32_t rhsTypeId;
        uint32_t sourceModuleId;
    };
    std::vector<StoredTypeSuffix> storedTypeSuffixes_;

    // Generic type aliases (using<T> Name = Target<..., T, ...>;)
    struct StoredGenericTypeAlias {
        uint32_t nameId;
        std::vector<uint32_t> typeParamIds;
        uint32_t targetTypeId;    // TYPE_NULLPTR when none
        struct Specialization {
            uint16_t paramCount;
            std::vector<uint32_t> patternTypeIds;
            uint32_t targetTypeId;
        };
        std::vector<Specialization> specializations;
    };
    std::vector<StoredGenericTypeAlias> storedGenericTypeAliases_;

    // User-defined trait registrations (#trait directives)
    std::vector<uint32_t> storedTraitNameIds_;

    // Trait-to-type associations (#addTrait directives)
    struct StoredTraitAssoc {
        uint32_t typeNameId;
        uint32_t typeModuleId;
        uint32_t traitNameId;
        uint32_t isGeneric;   // 1 = mark the generic TEMPLATE of this name
    };
    std::vector<StoredTraitAssoc> storedTraitAssocs_;

    // Mask for built-in trait bits (user trait bits stripped from serialized TypeEntry::flags)
    uint64_t builtinTraitMask_ = ~0ULL;

    // Non-exported globals needed by template bodies
    struct StoredDependencyGlobal {
        uint32_t nameId;
        uint32_t typeId;
        uint32_t offset;
        uint32_t size;
        uint32_t isThreadlocal;   // offset is into the TLS segment, not .data
        uint32_t isConst;
        uint32_t externInitNameId;   // 0 = none
        uint32_t runtimeInit;        // set by __phorm_init, not by its data bytes
    };
    std::vector<StoredDependencyGlobal> storedDependencyGlobals_;

    // Module-internal (non-exported) globals and functions
    // These are the module's own symbols that exported functions depend on.
    std::vector<ExportedGlobal> internalGlobals_;
    std::vector<ExportedFunction> internalFunctions_;
    void collectInternals();

    // AST serialization context adapter
    struct AstCtx : AstSerializeContext {
        ModuleWriter& w;
        AstCtx(ModuleWriter& w) : w(w) {}
        uint32_t getStringId(ISymbol sym) override { return w.getStringId(sym); }
        uint32_t getTypeId(TypeInfo::ConstPointer type) override { return w.getTypeId(type); }
    };
    AstCtx astCtx_{*this};

    // IR reference
    const IR* ir_ = nullptr;
    const AotLibraryManifest* staticLibrary_ = nullptr;
    const ChargingRecord* chargingRecord_ = nullptr;
    // True while write() builds the image for the pmod on disk, so `--flag recompile-reason`
    // can tell the final pmod from a front-end publish or a spec-body serialization.
    bool writingPmod_ = false;
    // SECTION_BUILD_SETTINGS' text, while writingPmod_ is true; empty otherwise.
    std::string buildSettings_;
    // IR consulted by writeTemplateGlobals and writeData ONLY (the globals), so
    // the interface-only publish carries the module's global block without setIR.
    const IR* irForTemplateGlobals_ = nullptr;
    std::vector<std::vector<uint8_t>> storedTemplateBodies_;  // SECTION_TEMPLATES blobs, serialized at populate

    // Module info
    ISymbol moduleName_;
    uint64_t sourceHash_ = 0;
    uint32_t flags_ = 0;

    // Error message
    std::string error_;
};

// A VReg is never copied byte for byte (its bit-field layout is the compiler's):
// append vregPack(v).
template<> void ModuleWriter::append<VReg>(std::vector<uint8_t>& buffer, const VReg& value) = delete;
