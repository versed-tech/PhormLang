#pragma once

// CompileContext on its own, apart from ir_core.h: it holds both registries BY VALUE, so
// it needs their full definitions, while Function / IR / BasicBlock need neither.

#include <platphorm/flat_map.h>

#include <transphorm/callable_registry.h>  // CallableRegistry (held by value)
#include <transphorm/ir_core.h>            // RodataSegment, GlobalDataSegment
#include <transphorm/ISymbol.h>
#include <transphorm/type_registry.h>      // TypeRegistry (held by value)
#include <transphorm/visible_set.h>        // VisibleSet

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

struct ModuleInterface;   // module_reader.h -- held only by opaque unique_ptr (the import cache)
struct ServedImage;       // module_reader.h -- likewise (servedImages)
struct Node;              // ast.h -- likewise (quoteBodies)

// ============================================================================
// CompileContext - the shared per-compilation resources every IR/IRGen references
// ============================================================================
// Bundles the four things that are the SAME across a module's whole compile: the callable + type
// registries (owned by the Runtime, referenced here) and the rodata + global data segments (owned here).
// An IR/IRGen takes a CompileContext& -- the caller (Runtime, or a test harness) owns the context; the
// IR owns nothing. Two IRs built from the SAME context share one segment pair, so a body's
// RODATA_ADDR/GLOBAL_ADDR offsets resolve wherever that context is used -- which is what lets a comptime
// evalIR reuse the parent's bodies with no copy. Per-Runtime, so separate Runtimes keep separate
// segments. The global segment starts empty -- there are no compiler-injected builtin globals.
struct CompileContext {
    // Host evaluation and target IR can call into each other's Phorm
    // bodies during #run. They must agree on aggregate arguments/results.
    bool portableAggregates = false;
    TypeRegistry types;          // OWNED -- the single home for this compilation's type registry
    CallableRegistry callables;  // OWNED -- references `types` (CallableRegistry(TypeRegistry&))
    RodataSegment rodata;        // OWNED
    GlobalDataSegment globals;   // OWNED -- this module's OWN globals (0-based)

    // One 0-based GlobalDataSegment per IMPORTED module (a whole-segment copy
    // of the dep's own globals -- no rebasing), plus where each lands in the assembled runtime buffer.
    // The buffer is [imported segments at importBase | own globals at importedTotalSize]. The GLOBAL_ADDR
    // resolver turns a body's MODULE-LOCAL disp into an address with importBase[dep] (a dep ref) or
    // importedTotalSize (an own ref). A globals-segment concern owned HERE, not on CallableRegistry.
    FlatMap<ISymbol, GlobalDataSegment> importedGlobals;  // dep qualifier -> its 0-based block
    FlatMap<ISymbol, size_t> importBase;                  // dep qualifier -> base in the buffer
    size_t importedTotalSize = 0;                                    // = own block base (sum of dep blocks)
    // Copy a dep's OWN 0-based segment in (no rebasing), assign its 8-aligned base, bump the running total.
    // Idempotent by module (a repeat import is a no-op). Defined in ir_core.cpp.
    void addImportedGlobals(ISymbol module, GlobalDataSegment seg);

    // The EXACT analogue of the four members above, for the
    // per-thread block. A threadlocal is NOT assigned a program-wide offset --
    // that would bake a cross-module number into a body and break the module
    // cache, the same reason ordinary globals are module-local. So: one
    // 0-based TLS segment per module, module-local offset in the IR, and
    // tlsBase[mod] resolved at import exactly as importBase[mod] is. The
    // per-thread block is the concatenation of the module segments in the same
    // leaves-first order.
    GlobalDataSegment tlsGlobals;                                 // OWNED -- this module's own threadlocals
    FlatMap<ISymbol, GlobalDataSegment> importedTls;   // dep qualifier -> its 0-based TLS block
    FlatMap<ISymbol, size_t> tlsBase;                  // dep qualifier -> base in the TLS block
    size_t importedTlsTotalSize = 0;                              // = own TLS block base
    void addImportedTls(ISymbol module, GlobalDataSegment seg);

    // Total bytes a thread's block must hold: every dep's segment plus our own.
    size_t tlsTotalSize() const { return importedTlsTotalSize + tlsGlobals.totalSize; }

    // This registry's TypeInfo for each id of the session's shared payload type dictionary
    // (PayloadTypeDict), null until a payload decode first resolves it. Stamped with the
    // dictionary generation it was filled under: a new session numbers its types afresh.
    std::vector<TypeInfo::ConstPointer> payloadTypes;
    uint64_t payloadTypesGeneration = 0;

    // Per-consumer imported-MODULE-INTERFACE cache (a repeat import reuses the deserialized interface).
    // A module-import concern, homed HERE next to importedGlobals -- NOT on CallableRegistry, which is
    // callables-only -- because the two reset TOGETHER: the interface cache GATES the globals import (a
    // cache hit short-circuits importDependency before it re-copies the dep's block), so clearing one
    // without the other would leave a re-imported module's globals unseeded. ModuleInterface is opaque
    // here (module_reader.h); ~CompileContext is out-of-line so the unique_ptr dtor sees the full type.
    FlatMap<ISymbol, std::unique_ptr<ModuleInterface>> importedInterfaces;
    const ModuleInterface* importedInterface(ISymbol qualifier) const;
    // An imported static library: its code and its global block are its
    // archive's, never this compile's.
    bool isStaticLibrary(ISymbol module) const;
    // Static libraries whose charging versions this program's actor code links: an AOT image
    // then provides what their charging member needs.
    FlatSet<ISymbol> chargingLibraries;
    const ModuleInterface* storeImportedInterface(ISymbol qualifier, std::unique_ptr<ModuleInterface> iface);

    // Named integer constants: a `const` global of integral type whose initializer folds. A
    // template argument, a buffer length or an #if names one, and the parser substitutes its
    // value where it is WRITTEN, so a module's unexported constant never has to cross its
    // pmod. The unit's own are recorded as the parser meets them (module -> name -> constant);
    // an imported module's EXPORTED ones come from its interface (GlobalDef::constValue).
    struct NamedConstant { int64_t value; TypeInfo::ConstPointer type; };
    FlatMap<ISymbol, FlatMap<ISymbol, NamedConstant>> namedConstants;
    std::optional<NamedConstant> namedConstantIn(ISymbol module, ISymbol name) const;
    // The one visible module defining `name`; nullopt for none, or for several (`ambiguous`
    // then names them).
    std::optional<NamedConstant> resolveNamedConstant(ISymbol name, const VisibleSet& visible,
                                                      std::vector<ISymbol>* ambiguous) const;
    // Named buffers: a `const` global whose type is a concrete buffer, by its type, so a
    // buffer's `len` (its element count, which is in the type) folds where a constant is
    // needed (`int<len(TABLE)>`). Recorded and resolved as the named constants are; an
    // imported one comes from its interface (GlobalDef::type).
    FlatMap<ISymbol, FlatMap<ISymbol, TypeInfo::ConstPointer>> namedBuffers;
    TypeInfo::ConstPointer namedBufferIn(ISymbol module, ISymbol name) const;
    // `type` (const unwrapped) if it is a concrete buffer, its length in the type rather than an
    // expression or a value parameter still to bind; else null.
    static TypeInfo::ConstPointer concreteBuffer(TypeInfo::ConstPointer type);
    TypeInfo::ConstPointer resolveNamedBuffer(ISymbol name, const VisibleSet& visible,
                                              std::vector<ISymbol>* ambiguous) const;

    // One reader per fresh-loaded module's pmod image this context has been served from,
    // keyed by the image's bytes: its tables resolve into
    // THIS context once, however many of its functions are served. Opaque (module_reader.h).
    FlatMap<const void*, std::unique_ptr<ServedImage>> servedImages;

    // Each quote body this compile instantiated, decoded with ITS registries from the
    // TemplateStore's image once (TemplateStore::lookup) and cloned per instantiation after.
    // Opaque (ast.h).
    FlatMap<uint64_t, std::unique_ptr<Node>> quoteBodies;
    std::mutex quoteBodiesMutex;

    // The modules a name WRITTEN IN `unit` may resolve to: `unit` itself, BUILTIN, and the
    // transitive closure of the imports `unit` was compiled against. No lookup searches every module in the registry: a body from
    // module M re-checked here (an inline or a specialization) sees M's world, not this
    // program's. The compile unit's imports come from setCompileUnit; any other module's
    // from its imported interface. Cached per unit; throws for a unit whose imports are unknown.
    using ModuleSet = VisibleSet;
    const ModuleSet& visibleModules(ISymbol unit);
    // The unit this context compiles (NO_MODULE for a script) and its direct imports.
    // Until it is set the unit is NO_MODULE with no imports (an import preamble).
    void setCompileUnit(ISymbol unit, std::vector<ISymbol> directImports);
    ISymbol compileUnit;
    bool compileUnitSet = false;
    std::vector<ISymbol> compileUnitImports;
    FlatMap<ISymbol, ModuleSet> visibleModuleSets;
    // The wider sets of specializations that ask for a trait (Node::askedFrom), as long-lived
    // as the ASTs holding them.
    std::vector<std::shared_ptr<const VisibleSet>> askingScopes;

    // The compile is over: free what only it reads -- the per-import
    // interfaces and every AST the registries own. Types, callables and the global segments stay.
    void releaseCompileOnlyState();

    CompileContext();            // defined in ir_core.cpp: callables(types); empty segments
    ~CompileContext();           // out-of-line (ir_core.cpp): destroys the opaque ModuleInterface cache

    // Non-copyable/movable (CallableRegistry is): a context is owned in one place (a Runtime or a test
    // scope) and referenced everywhere else -- IR/IRGen take `CompileContext&`.
    CompileContext(const CompileContext&) = delete;
    CompileContext& operator=(const CompileContext&) = delete;
};
