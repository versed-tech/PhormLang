#include <transphorm/module_writer.h>

#include <inphorm/phys_reg_set.h>

#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>

#include <transphorm/borrow_infer.h>               // borrowCheckEnabled: no facts to export when off
#include <transphorm/build_settings.h>
#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>            // Probe: where one image build's time and heap go
#include <transphorm/file_holders.h>               // describeFileHolders: who refused a publish
#include <transphorm/ir_core.h>                    // actorChargeTrace, Function::ActorFact: the inert export
#include <transphorm/ir_serialization.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_reader.h>   // ModuleReader::evictPmodCacheEntry
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kRecompileReason: per-section interface hashes
#include <transphorm/pmod_file.h>                  // publishPmodFile: the rename over the old image
#include <transphorm/type_registry.h>

#include <transphorm/cfg/verify.h>                 // phorm_verify::anyFindings: no pmod after a finding

#include <cstdio>
#include <fstream>
#include <filesystem>   // atomic pmod publish: write a temp, then rename over
#include <cstring>
#ifdef _WIN32
#include <process.h>    // _getpid -- uniquifies the temp name across processes
#else
#include <unistd.h>     // getpid
#endif
#include <algorithm>   // std::sort (canonical writeIR function order)
#include <mutex>       // PublishedPmods: write() runs on compile-pool threads
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

uint16_t exportCallableFlags(const Function* fn) {
    if (!fn || !fn->callable) return 0;
    uint16_t bits = purityFlagBits(static_cast<uint8_t>(fn->callable->purity),
                                   fn->callable->alwaysTerminates);
    if (fn->callable->noReturn) bits |= FN_NO_RETURN;
    if (fn->callable->noDiscard) bits |= FN_NO_DISCARD;
    if (fn->callable->synthesized) bits |= FN_SYNTHESIZED;
    if (fn->callable->movesOwningArgs) bits |= FN_MOVES_OWNING_ARGS;
    if (fn->callable->inertForActors) bits |= FN_INERT_FOR_ACTORS;
    if (fn->callable->instantiation) bits |= FN_INSTANTIATION;
    if (fn->callable->inertForActors != fn->has(Function::ActorFact::InertForActors))
        actorChargeTrace("[ACTOR-EXPORT] inert disagrees fn=%s@%p body=%d callable=%d", fn->name.c_str(),
                         (void*)fn, (int)fn->has(Function::ActorFact::InertForActors),
                         (int)fn->callable->inertForActors);
    return bits;
}

StackSummary exportStackSummary(const Function* fn) {
    return fn && fn->callable ? fn->callable->stackSummary : StackSummary{};
}

const BorrowFacts& exportBorrowFacts(const Function* fn) {
    static const BorrowFacts unknown;
    if (!fn || !fn->callable || !borrowCheckEnabled()) return unknown;
    // A synthesized member's facts follow from its signature (borrow_infer.cpp, factsOf), so it
    // records none. Any other function written with a body had its facts inferred when it was
    // checked; one without is a body the inference never saw, and a consumer would refuse it.
    if (!fn->callable->borrowFacts.known && !fn->callable->synthesized && fn->callable->owner)
        fn->callable->owner->resolveBorrowBody(fn->callable);   // checked after its check's own pass
    if (!fn->callable->borrowFacts.known && !fn->callable->synthesized)
        throw std::logic_error(std::string("exportBorrowFacts: no borrow facts for '") +
                               fn->mangledName().c_str() + "' (module '" + fn->module.c_str() + "')");
    return fn->callable->borrowFacts;
}

// An operator's fixity as flag bits, so the loader need not infer it from the
// param count -- which cannot tell a prefix `!` or `++` from its postfix form.
// INFIX is "no bit set".
static uint16_t fixityFlagBits(Fixity fixity) {
    switch (fixity) {
    case Fixity::PREFIX:  return FN_OP_PREFIX;
    case Fixity::POSTFIX: return FN_OP_POSTFIX;
    case Fixity::INDEX:   return FN_OP_INDEX;
    case Fixity::INFIX:   return 0;
    default: throw std::logic_error("fixityFlagBits: unhandled Fixity");
    }
}

uint16_t internalEntryFlags(const Function* func) {
    uint16_t flags = exportCallableFlags(func);
    if (func->callable && func->callable->operatorFlag)
        flags |= FN_OPERATOR | fixityFlagBits(func->callable->fixity);
    if (func->callable && func->callable->typeArgsInName) flags |= FN_SPECIALIZATION;
    return flags;
}

std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> exportedParams(const Function& f) {
    if (!f.isActor()) return f.params;
    if (!f.callable)
        throw std::logic_error(std::string("exportedParams: actor '") + f.name.c_str() +
                               "' is bound to no callable");
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> params;
    const int arity = f.callable->arity();
    for (int i = 1; i <= arity; ++i) params.push_back({ISymbol(), f.callable->signature[i]});
    return params;
}

ModuleWriter::ModuleWriter() {
    // Reserve string ID 0 for empty string
    addString(ISymbol());
}

void ModuleWriter::setModuleName(ISymbol name) {
    moduleName_ = name;
    // Intern the module name NOW (interface phase, before beginInternalPhase) so
    // the header's moduleNameStringId lands in the INTERFACE string partition.
    // Otherwise buildImage's getStringId(moduleName_) runs after the phase flip
    // and, for a module whose own name isn't otherwise interned during populate
    // (e.g. `memory`), the name goes to the INTERNAL partition -- and the reader
    // resolves moduleName_ during header parse, before internal strings load, to
    // EMPTY. That empties the module for every generic loaded from the pmod
    // (registerGeneric(..., moduleName_)), so specializations inherit an empty
    // module and register under the wrong module -> "no callTarget".
    if (!name.empty()) addString(name);
}

void ModuleWriter::setSourceHash(uint64_t hash) {
    sourceHash_ = hash;
}

void ModuleWriter::useSymbolStrings() {
    if (strings_.size() != 1)   // the constructor's "" only
        throw std::runtime_error("ModuleWriter::useSymbolStrings: strings were added before the mode was set");
    symbolStrings_ = true;
    flags_ |= MODULE_SYMBOL_STRINGS;
}

void ModuleWriter::useSharedTypes(PayloadTypeDict& dict) {
    if (!symbolStrings_)
        throw std::runtime_error("ModuleWriter::useSharedTypes: requires useSymbolStrings first");
    if (!typeToId_.empty())
        throw std::runtime_error("ModuleWriter::useSharedTypes: types were added before the mode was set");
    typeDict_ = &dict;
    flags_ |= MODULE_SHARED_TYPES;
}

// Whether a type mentions a TYPE parameter or a VALUE parameter anywhere in its base, generic
// arguments or fields. `containsTypeParam` misses both a parameter reached only through the
// generic arguments and a value parameter (`$vp:0`).
static bool mentionsGenericParam(const TypeInfo* type) {
    FlatSet<const TypeInfo*> seen;
    std::vector<const TypeInfo*> work{type};
    while (!work.empty()) {
        const TypeInfo* t = work.back();
        work.pop_back();
        if (!t || !seen.insert(t).second) continue;
        if (t->kind == TypeInfo::Kind::TYPE_PARAM || t->kind == TypeInfo::Kind::VALUE_PARAM) return true;
        work.push_back(t->base);
        for (const auto* ga : t->genericTypeArgs) work.push_back(ga);
        for (const auto* ft : t->fields.types) work.push_back(ft);
    }
    return false;
}

// Everything but the trait flags, which are merged rather than compared.
static bool sameTypeEntry(const StoredTypeEntry& a, const StoredTypeEntry& b) {
    const TypeEntry& x = a.entry;
    const TypeEntry& y = b.entry;
    if (x.nameStringId != y.nameStringId || x.sourceModuleStringId != y.sourceModuleStringId
        || x.kind != y.kind || x.tagSize != y.tagSize
        || x.fieldCount != y.fieldCount || x.aliasCount != y.aliasCount
        || x.genericArgCount != y.genericArgCount || x.genericBaseStringId != y.genericBaseStringId
        || x.size != y.size || x.alignment != y.alignment
        || x.baseTypeId != y.baseTypeId || x.valueParamIndex != y.valueParamIndex
        || x.bufferSizeExprBlobSize != y.bufferSizeExprBlobSize)
        return false;
    if (a.fields.size() != b.fields.size() || a.aliases.size() != b.aliases.size()
        || a.genericArgs.size() != b.genericArgs.size() || a.bufferSizeExprBlob != b.bufferSizeExprBlob)
        return false;
    for (size_t i = 0; i < a.fields.size(); ++i)
        if (a.fields[i].nameStringId != b.fields[i].nameStringId || a.fields[i].typeId != b.fields[i].typeId
            || a.fields[i].offset != b.fields[i].offset)
            return false;
    for (size_t i = 0; i < a.aliases.size(); ++i)
        if (a.aliases[i].nameStringId != b.aliases[i].nameStringId || a.aliases[i].typeId != b.aliases[i].typeId)
            return false;
    for (size_t i = 0; i < a.genericArgs.size(); ++i)
        if (a.genericArgs[i].typeId != b.genericArgs[i].typeId) return false;
    return true;
}

uint32_t ModuleWriter::addString(ISymbol s) {
    if (symbolStrings_) {
        // Bit 31 marks a named type id (makeNamedTypeId), so an index must stay below it.
        if (s.index() & TYPE_NAMED_FLAG)
            throw std::runtime_error("ModuleWriter: ISymbol index exceeds the 31-bit string id space");
        return s.index();
    }
    auto it = stringToId_.find(s);
    if (it != stringToId_.end()) {
        return it->second;
    }
    static compile_timing::Probe probe("writer.addString(insert)");
    compile_timing::ProbeScope scope(probe);
    uint32_t id = static_cast<uint32_t>(strings_.size());
    strings_.push_back(s);
    stringToId_[s] = id;
    // Log INSERTIONS only (not hits). The string table is sorted before emit, so a pmod byte
    // divergence that reduces to "one extra interned string" says nothing about who interned it;
    // the insertion ORDER does -- diff two runs' insertion sequences and the first divergence
    // names the phase that pulled the extra string in.
    PMOD_LOG("intern[" << id << "] pmod='" << moduleName_.c_str() << "' '" << s.c_str() << "'");
    return id;
}

uint32_t ModuleWriter::getStringId(ISymbol s) {
    auto it = stringToId_.find(s);
    if (it != stringToId_.end()) {
        return it->second;
    }
    return addString(s);
}

ISymbol ModuleWriter::stringAt(uint32_t id) const {
    return symbolStrings_ ? ISymbol::fromIndex(id) : strings_[id];
}

uint32_t ModuleWriter::getBuiltinTypeId(const TypeInfo* type) {
    if (!type) return TYPE_VOID;

    // char* is a first-class builtin id (stable across modules, no custom-type
    // table entry). Detected structurally (pointer-to-char) since its name is
    // "char*"; every OTHER pointer type stays a compound custom type.
    if (type->kind == TypeInfo::Kind::POINTER && type->base &&
        type->base->name == ISYM("char"))
        return TYPE_CHARPTR;

    ISymbol name = type->name;

    if (name == ISYM("void")) return TYPE_VOID;
    if (name == ISYM("i8")) return TYPE_I8;
    if (name == ISYM("i16")) return TYPE_I16;
    if (name == ISYM("i32")) return TYPE_I32;
    if (name == ISYM("i64")) return TYPE_I64;
    if (name == ISYM("u8")) return TYPE_U8;
    if (name == ISYM("u16")) return TYPE_U16;
    if (name == ISYM("u32")) return TYPE_U32;
    if (name == ISYM("u64")) return TYPE_U64;
    if (name == ISYM("f32")) return TYPE_F32;
    if (name == ISYM("f64")) return TYPE_F64;
    if (name == ISYM("bool")) return TYPE_BOOL;

    // Platform-dependent aliases
    if (name == ISYM("int")) return TYPE_INT;
    if (name == ISYM("char")) return TYPE_CHAR;
    if (name == ISYM("size_t")) return TYPE_SIZE_T;
    if (name == ISYM("float")) return TYPE_FLOAT;
    if (name == ISYM("double")) return TYPE_DOUBLE;

    // Macro-kernel comptime handle — opaque 8-byte handle into the
    // SyntaxArena. Recognised as a builtin so pmods that mention it
    // (e.g. LiteralResult::ok_syntax's payload type) serialize the
    // reference rather than try to re-emit the type definition.
    if (name == ISYM("Syntax")) return TYPE_SYNTAX;

    // C-type aliases for FFI interop. Each keeps its OWN id rather than being
    // encoded as the fixed-size type it happens to match on this host: the size
    // is recoverable from the name, but the name is not recoverable from the
    // size, and a mangled signature is spelled from names. Collapsing them here
    // would make a module-level `extern crc32(ulong, ...)` register under a
    // mangled name that no CALL to it could ever look up.
    if (name == ISYM("short")) return TYPE_SHORT;
    if (name == ISYM("long")) return TYPE_LONG;
    if (name == ISYM("longlong")) return TYPE_LONGLONG;
    if (name == ISYM("uchar")) return TYPE_UCHAR;
    if (name == ISYM("ushort")) return TYPE_USHORT;
    if (name == ISYM("uint")) return TYPE_UINT;
    if (name == ISYM("ulong")) return TYPE_ULONG;
    if (name == ISYM("ulonglong")) return TYPE_ULONGLONG;

    return FIRST_CUSTOM_TYPE; // Not a builtin
}

uint32_t ModuleWriter::addType(const TypeInfo* type) {
    if (!type) {
        // Distinct from TYPE_VOID (which maps to t_void on the reader
        // side). TYPE_NULLPTR preserves "no type recorded" through
        // pmod roundtrip — load-side gets nullptr back, not t_void.
        // Required for astHash's null-vs-set branches to stay stable
        // across the roundtrip (see module_format.h TYPE_NULLPTR doc).
        PMOD_LOG("addType: null type -> TYPE_NULLPTR");
        return TYPE_NULLPTR;
    }

    // Check if already added
    auto it = typeToId_.find(type);
    if (it != typeToId_.end()) {
        PMOD_LOG("addType: '" << type->name.c_str() << "' already cached -> " << it->second);
        return it->second;
    }

    // Every type this writer has not seen yet: calls = distinct types added, INCLUSIVE of the
    // recursive closure below.
    static compile_timing::Probe probeMiss("writer.addType(miss, inclusive)");
    compile_timing::ProbeScope scopeMiss(probeMiss);

    // Check for builtin type
    uint32_t builtinId = getBuiltinTypeId(type);
    if (builtinId < FIRST_CUSTOM_TYPE) {
        PMOD_LOG("addType: '" << type->name.c_str() << "' is builtin -> " << builtinId);
        typeToId_[type] = builtinId;
        return builtinId;
    }

    // TYPE_PARAM placeholders (e.g., "T", "$0") use named-type encoding
    if (type->kind == TypeInfo::Kind::TYPE_PARAM) {
        uint32_t id = makeNamedTypeId(getStringId(type->name));
        typeToId_[type] = id;
        PMOD_LOG("addType: '" << type->name.c_str() << "' is TYPE_PARAM -> named " << id);
        return id;
    }

    if (typeDict_) {
        bool filledHere = false;
        uint32_t dictId = typeDict_->intern(type->name, type->module,
            [&](PayloadTypeDict::Entry& e) { fillSharedTypeEntry(type, e); }, filledHere);
        if (dictId >= TYPE_NAMED_FLAG - FIRST_CUSTOM_TYPE)
            throw std::runtime_error("ModuleWriter: shared type id exceeds the custom type id space");
        uint32_t id = FIRST_CUSTOM_TYPE + dictId;
        // Before the check below: its rebuild reaches this type again through any cycle.
        typeToId_[type] = id;
        if (!filledHere) typeDict_->mergeFlags(dictId, storedTypeFlags(type));
        // (name, module) is a type's identity inside one registry; the dictionary spans every
        // registry in the session. The check makes a second definition under one key loud.
        static const bool verify = kPayloadTypeVerify.asBool();
        const PayloadTypeDict::Entry* storedEntry = verify && !filledHere ? typeDict_->completed(dictId) : nullptr;
        if (storedEntry) {
            const PayloadTypeDict::Entry& stored = *storedEntry;
            PayloadTypeDict::Entry mine;
            fillSharedTypeEntry(type, mine);
            // Trait flags are not compared: they are merged (PayloadTypeDict::Entry::flags).
            if (!sameTypeEntry(stored.def, mine.def))
                throw std::runtime_error(std::string("payload-type-verify: '") + type->name.c_str()
                    + "' (module '" + type->module.c_str() + "') has a different definition in module '"
                    + moduleName_.c_str() + "' than the shared dictionary entry " + std::to_string(dictId)
                    + " (size " + std::to_string(stored.def.entry.size) + " vs "
                    + std::to_string(mine.def.entry.size) + ", fields " + std::to_string(stored.def.fields.size()) + " vs "
                    + std::to_string(mine.def.fields.size()) + ")");
        }
        return id;
    }

    // Recursively add base type FIRST so it gets a lower index.
    // The reader processes types in order, so dependencies must appear earlier.
    // Cache a sentinel in typeToId_ to prevent infinite recursion.
    typeToId_[type] = UINT32_MAX;  // Sentinel: "in progress"

    if (type->base) {
        PMOD_LOG("addType: '" << type->name.c_str() << "' -> adding base type first: '" << type->base->name.c_str() << "'");
        addType(type->base);
    }

    // Add field types before this type (struct fields, enum payloads, etc.)
    if (type->kind == TypeInfo::Kind::STRUCT || type->kind == TypeInfo::Kind::ENUM ||
        type->kind == TypeInfo::Kind::FUNCTION_PTR || type->kind == TypeInfo::Kind::CLOSURE ||
        type->kind == TypeInfo::Kind::LAMBDA) {
        for (size_t i = 0; i < type->fields.types.size(); i++) {
            if (type->fields.types[i]) {
                addType(type->fields.types[i]);
            }
        }
    }

    // Alias TARGETS too, and for the same reason as the field types: the entry
    // stores a type id, so the target must already have one. An alias can name
    // a type the struct has no field of (`using ChildType = pane.State;` on a
    // container that stores only child INDICES), so this is not covered by the
    // field walk.
    for (const auto& alias : type->typeAliases) {
        if (alias.second) addType(alias.second);
    }

    // An expression-length BUFFER's length expression, serialized BEFORE this type
    // takes its own id: serializing an AST blob interns every string and type the
    // expression names, and those are dependencies of this entry, so they must come
    // out with LOWER ids -- the same rule the base/field/alias walks above follow
    // ("dependencies appear earlier", because the reader processes types in order).
    //
    // Read off the plain `bufferSizeExpr` pointer because this writer is
    // deliberately given no registry -- see `buildSpecPayload`.
    if (type->bufferSizeExpr) {
        std::vector<uint8_t>& blob = bufferSizeExprBlobs_[type];
        blob.clear();
        type->bufferSizeExpr->serialize(blob, astCtx_);
    }

    // Now add this type
    uint32_t id = FIRST_CUSTOM_TYPE + static_cast<uint32_t>(customTypes_.size());
    customTypes_.push_back(type);
    typeToId_[type] = id;
    PMOD_LOG("addType: '" << type->name.c_str() << "' kind=" << static_cast<int>(type->kind) << " -> custom " << id);

    // Add the type's name, source module and template name to string table
    addString(type->name);
    addString(type->module);
    addString(type->genericBase);

    // Alias NAMES too -- the entry stores a string id, so an un-interned name
    // serializes as id 0 and reads back as "", making the alias unfindable
    // under the name it was declared with.
    for (const auto& alias : type->typeAliases) addString(alias.first);

    // Add field/variant names to string table (needed before writeStringTable)
    if (type->kind == TypeInfo::Kind::STRUCT || type->kind == TypeInfo::Kind::ENUM) {
        for (size_t i = 0; i < type->fields.size(); i++) {
            addString(type->fields.names[i]);
        }
    }

    // Eagerly register the transitive type closure (base + referenced field/param/
    // pointee types) NOW, during whichever phase first reaches this type, rather
    // than lazily in writeTypeTable. Otherwise an interface type's base/field --
    // first getTypeId'd while serializing the type table (post-flip) -- would land
    // in the INTERNAL type partition even though it's interface-reachable.
    // typeToId_[type] is already set above, so a self-referential type (e.g. a
    // struct holding a pointer to itself) terminates.
    if (type->base) getTypeId(type->base);
    for (const auto* ft : type->fields.types) {
        if (ft) getTypeId(ft);
    }
    // A specialization's ARGUMENTS belong to that same closure, and they are the
    // one part not otherwise reachable: `writeTypeSlice` serializes them, so
    // without this their ids -- and, for a TYPE_PARAM, the `addString` of its
    // NAME -- happen while the type table is being written, which is AFTER the
    // string section. The id then points past the emitted table and the reader
    // gets "" back.
    //
    // Usually invisible because an argument is normally also a field type and
    // gets interned by the loop above. It is not for an argument that appears in
    // no field -- a generic union's NTTP argument, say -- and then the
    // specialization comes back as `X<int,>` with an empty-named
    // TYPE_PARAM, sizes to 0, and every member lookup on it fails with
    // "Unknown enum member". No diagnostic points anywhere near serialization.
    for (const auto* ga : type->genericTypeArgs) {
        if (ga) getTypeId(ga);
    }

    // An expression-length BUFFER's length expression, serialized HERE and not in
    // `writeTypeSlice`, for the same reason the closure above is registered here:
    // serializing an AST blob interns the strings and types it names, and doing that
    // while the type table is being written is after the string section and after
    // the interface/internal partition flip -- the ids would point past what was
    // emitted. This is also how every other AST blob in this writer is handled
    // (template bodies, global initializers): serialized at populate, emitted later.
    //
    // Read off the plain `bufferSizeExpr` pointer because this writer is
    // deliberately given no registry -- see `buildSpecPayload`.
    return id;
}

uint32_t ModuleWriter::getTypeId(const TypeInfo* type) {
    if (!type) return TYPE_NULLPTR;  // see addType for the sentinel rationale

    auto it = typeToId_.find(type);
    uint32_t id = it != typeToId_.end() ? it->second : addType(type);
    if (namedTypeIdCollector_ && isNamedTypeId(id)) namedTypeIdCollector_->insert(id);
    if (customTypeIdCollector_ && !isNamedTypeId(id) && id >= FIRST_CUSTOM_TYPE)
        customTypeIdCollector_->push_back(id);
    return id;
}

void ModuleWriter::addExportedFunction(ISymbol name, ISymbol mangledName, TypeInfo::ConstPointer returnType,
                                       const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                                       uint16_t flags, ISymbol sourceModule,
                                       const BorrowFacts& borrow, const StackSummary& stack) {
    ExportedFunction fn;
    fn.nameId = addString(name);
    fn.mangledNameId = addString(mangledName);
    fn.returnTypeId = getTypeId(returnType);
    fn.flags = flags;
    fn.sourceModuleId = sourceModule.empty() ? 0 : addString(sourceModule);
    fn.borrow = borrow;
    fn.stack = stack;
    addBorrowPartStrings(borrow);

    for (const auto& [pname, ptype] : params) {
        fn.params.push_back({addString(pname), getTypeId(ptype)});
    }

    exportedFunctions_.push_back(std::move(fn));
}

void ModuleWriter::addExportedStruct(const TypeInfo* type) {
    uint32_t typeId = addType(type);
    exportedStructs_.push_back(typeId);

    // Add field types and names
    for (size_t i = 0; i < type->fields.size(); i++) {
        addString(type->fields.names[i]);
        addType(type->fields.types[i]);
    }
}

void ModuleWriter::addExportedEnum(const TypeInfo* type) {
    uint32_t typeId = addType(type);
    exportedEnums_.push_back(typeId);

    // Add variant names and payload types
    for (size_t i = 0; i < type->fields.size(); i++) {
        addString(type->fields.names[i]);
        if (type->fields.types[i]) {
            addType(type->fields.types[i]);
        }
    }
}

void ModuleWriter::addExportedActor(ISymbol name,
                                    TypeInfo::ConstPointer actorType,
                                    const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                                    uint16_t flags) {
    ExportedActor actor;
    actor.nameId = addString(name);
    actor.flags = flags;

    for (const auto& [pname, ptype] : params) {
        actor.params.push_back({addString(pname), getTypeId(ptype)});
    }

    // Emit a TEK_ACTOR type entry for the actor's own TypeInfo so
    // importing modules can resolve actorFuncName and
    // get the registered actor type back. Without this, spawn() type-
    // checks fail in the importer with "spawn() requires an actor
    // function, not a regular function". We still keep the params on
    // ExportedActor for the function-side spawn dispatch.
    if (actorType) {
        addType(actorType);
    }

    exportedActors_.push_back(std::move(actor));
}

void ModuleWriter::addExportedOperator(ISymbol lexeme, ISymbol mangledName, TypeInfo::ConstPointer returnType,
                                       const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
                                       Fixity fixity, uint16_t extraFlags,
                                       ISymbol sourceModule, const BorrowFacts& borrow,
                                       const StackSummary& stack) {
    // Operators are stored as functions with the FN_OPERATOR flag,
    // plus a fixity bit so the loader doesn't infer from param count.
    uint16_t flags = FN_OPERATOR | fixityFlagBits(fixity) | extraFlags;
    addExportedFunction(lexeme, mangledName, returnType, params, flags, sourceModule, borrow, stack);
}

void ModuleWriter::addExportedConstant(ISymbol name, TypeInfo::ConstPointer type) {
    addExportedGlobal(name, type, /*isConst=*/true, /*externInitName=*/ISymbol(),
                      /*isThreadlocal=*/false, /*initNode=*/nullptr, /*constValue=*/nullptr);
}

void ModuleWriter::addExportedGlobal(ISymbol name, TypeInfo::ConstPointer type,
                                     bool isConst, ISymbol externInitName,
                                     bool isThreadlocal, const Node* initNode, const int64_t* constValue) {
    ExportedGlobal g;
    g.nameId = addString(name);
    g.typeId = getTypeId(type);
    g.externInitNameId = addString(externInitName);
    g.isConst = isConst;
    g.isThreadlocal = isThreadlocal;
    g.hasConstValue = constValue != nullptr;
    g.constValue = constValue ? *constValue : 0;
    if (initNode) initNode->serialize(g.initAstBlob, astCtx_);
    exportedGlobals_.push_back(std::move(g));
}

void ModuleWriter::addExternFunction(ISymbol alias, ISymbol symbol,
                                     ISymbol dllPath, TypeInfo::ConstPointer returnType,
                                     const std::vector<TypeInfo::ConstPointer>& paramTypes,
                                     bool isVariadic, uint8_t flags) {
    uint32_t dllPathId = addString(dllPath);

    ExternFunction fn;
    fn.aliasId = addString(alias);
    fn.symbolId = addString(symbol);
    fn.returnTypeId = getTypeId(returnType);
    for (auto paramType : paramTypes) {
        fn.paramTypeIds.push_back(getTypeId(paramType));
    }

    fn.isVariadic = isVariadic;
    fn.flags = flags;
    externsByDll_[dllPathId].push_back(std::move(fn));
}

void ModuleWriter::addDependency(ISymbol moduleName, uint64_t hash, uint64_t depInterfaceHash,
                                 uint64_t depFactsHash, bool ranAtComptime) {
    StoredDependency dep;
    dep.nameId = addString(moduleName);
    dep.hash = hash;
    dep.interfaceHash = depInterfaceHash;
    dep.factsHash = depFactsHash;
    dep.ranAtComptime = ranAtComptime;
    dependencies_.push_back(dep);
}

std::vector<ModuleDepHash> ModuleWriter::dependencyHashes() const {
    std::vector<ModuleDepHash> out;
    out.reserve(dependencies_.size());
    for (const StoredDependency& d : dependencies_)
        out.push_back(ModuleDepHash{stringAt(d.nameId), d.hash, d.interfaceHash, d.factsHash, d.ranAtComptime});
    return out;
}

void ModuleWriter::writeFunctionFacts(std::vector<uint8_t>& buffer) {
    std::vector<FunctionFactsEntry> facts;
    writtenFacts_.bits.clear();
    // An interface-only publish has none: the backend jobs that work them out are running, and which
    // have finished is timing. They go out with the image (ModuleLoader::storeWrittenImage).
    if (!ir_) return;
    for (const auto& fn : exportedFunctions_) {
        uint16_t bits = fn.flags & FN_FACT_BITS;
        writtenFacts_.bits.push_back({fn.sourceModuleId ? stringAt(fn.sourceModuleId) : moduleName_,
                                      stringAt(fn.mangledNameId), bits});
        if (!bits) continue;   // the section lists only functions with a fact
        FunctionFactsEntry e{};
        e.mangledNameStringId = fn.mangledNameId;
        e.flags = bits;
        facts.push_back(e);
    }
    if (facts.empty()) return;   // no section: factsHash stays 0
    append(buffer, static_cast<uint32_t>(facts.size()));
    for (const auto& e : facts) append(buffer, e);
}

void ModuleWriter::writeStackFacts(std::vector<uint8_t>& buffer) {
    std::vector<StackFactsEntry> entries;
    writtenFacts_.stack.clear();
    if (!ir_) return;   // as writeFunctionFacts
    for (const auto& fn : exportedFunctions_) {
        if (!fn.stack.known) continue;
        StackFactsEntry e{};
        e.mangledNameStringId = fn.mangledNameId;
        e.bytes = fn.stack.bytes;
        e.unbounded = fn.stack.unbounded ? 1 : 0;
        entries.push_back(e);
        writtenFacts_.stack.push_back({fn.sourceModuleId ? stringAt(fn.sourceModuleId) : moduleName_,
                                       stringAt(fn.mangledNameId), fn.stack});
    }
    if (entries.empty()) return;
    append(buffer, static_cast<uint32_t>(entries.size()));
    for (const auto& e : entries) append(buffer, e);
}

void ModuleWriter::writeBorrowFacts(const std::vector<ExportedFunction>& functions,
                                    std::vector<uint8_t>& buffer) {
    uint32_t count = 0;
    for (const auto& fn : functions)
        if (fn.borrow.known) ++count;
    if (!count) return;
    append(buffer, count);
    for (const auto& fn : functions) {
        if (!fn.borrow.known) continue;
        append(buffer, fn.mangledNameId);
        append(buffer, static_cast<uint16_t>(fn.borrow.result.size()));
        append(buffer, static_cast<uint16_t>(fn.borrow.stores.size()));
        append(buffer, static_cast<uint16_t>(fn.borrow.frees.size()));
        // A part by its string id, 0 (the empty string) for the whole; interned when the
        // facts were collected (addBorrowPartStrings), so this finds the canonical id.
        auto partRef = [&](const BorrowPartRef& p) {
            append(buffer, encodeBorrowRef(p.ref));
            append(buffer, p.part.empty() ? uint32_t(0) : getStringId(p.part));
        };
        for (const BorrowPartRef& r : fn.borrow.result) partRef(r);
        for (const BorrowStore& s : fn.borrow.stores) {
            append(buffer, encodeBorrowRef(s.into));
            append(buffer, encodeBorrowRef(s.from));
        }
        for (const BorrowPartRef& f : fn.borrow.frees) partRef(f);
    }
}

void ModuleWriter::addBorrowPartStrings(const BorrowFacts& borrow) {
    for (const BorrowPartRef& r : borrow.result)
        if (!r.part.empty()) addString(r.part);
    for (const BorrowPartRef& f : borrow.frees)
        if (!f.part.empty()) addString(f.part);
}

void ModuleWriter::addGenericTypeAlias(const GenericTypeAlias& alias) {
    StoredGenericTypeAlias sa;
    sa.nameId = getStringId(alias.name);
    // No target is TYPE_NULLPTR (what addType(nullptr) answers), not 0, which is TYPE_VOID.
    sa.targetTypeId = addType(alias.target);
    for (auto tp : alias.typeParams) {
        sa.typeParamIds.push_back(getStringId(tp));
    }
    for (const GenericTypeAliasSpecialization& spec : alias.specializations) {
        StoredGenericTypeAlias::Specialization ss;
        ss.paramCount = static_cast<uint16_t>(spec.paramCount);
        for (TypeInfo::ConstPointer p : spec.pattern) ss.patternTypeIds.push_back(addType(p));
        ss.targetTypeId = addType(spec.target);
        sa.specializations.push_back(std::move(ss));
    }
    storedGenericTypeAliases_.push_back(std::move(sa));
}

void ModuleWriter::addGenericTemplate(const GenericTypeTemplate& tmpl, uint16_t flags) {
    StoredTemplate st;
    st.nameId = getStringId(tmpl.name);
    st.kind = static_cast<uint8_t>(tmpl.kind);
    st.flags = flags;

    for (auto tp : tmpl.typeParams) {
        st.typeParamIds.push_back(getStringId(tp));
    }

    // Serialize the STRUCT_DECL/ENUM_DECL AST
    if (tmpl.astTemplate) {
        tmpl.astTemplate->serialize(st.astBlob, astCtx_);
    }

    storedTemplates_.push_back(std::move(st));

    // Add associated ctor/dtor templates as generic functions
    for (const auto& ctor : tmpl.ctorTemplates) {
        addGenericFunction(ctor->functionDecl->name, *ctor, tmpl.name, GFN_CONSTRUCTOR, 0);
    }
    for (const auto& dtor : tmpl.dtorTemplates) {
        addGenericFunction(dtor->functionDecl->name, *dtor, tmpl.name, GFN_DESTRUCTOR, 0);
    }
}

void ModuleWriter::addGenericFunction(ISymbol name, const Node& ast,
                                       ISymbol owner, GenericFunctionRole role,
                                       uint16_t flags) {
    StoredGenericFunction sf;
    sf.nameId = getStringId(name);
    sf.ownerStringId = !owner.empty() ? getStringId(owner) : 0;
    sf.role = role;
    sf.flags = flags;

    // Standalone generic functions have their own typeParams
    if (role == GFN_FUNCTION && !ast.functionDecl->typeParams.empty()) {
        for (auto tp : ast.functionDecl->typeParams) {
            sf.typeParamIds.push_back(getStringId(tp));
        }
    }

    // Serialize the declaration and its body apart (the entry format explains why), and
    // list the named type ids the body uses so a consumer can resolve them at import.
    astCtx_.omitBodyOf = &ast;
    ast.serialize(sf.astBlob, astCtx_);
    astCtx_.omitBodyOf = nullptr;
    if (ast.functionDecl->body) {
        std::set<uint32_t> named;
        namedTypeIdCollector_ = &named;
        ast.functionDecl->body->serialize(sf.bodyBlob, astCtx_);
        namedTypeIdCollector_ = nullptr;
        sf.namedTypeIds.assign(named.begin(), named.end());
    }

    storedGenericFunctions_.push_back(std::move(sf));
}

void ModuleWriter::addOperatorSyntax(ISymbol lexeme, Fixity fixity, int precedence, Assoc assoc,
                                     ISymbol sourceModule, uint32_t declSequenceIndex) {
    StoredOperatorSyntax sos;
    sos.lexemeId = getStringId(lexeme);
    sos.fixity = static_cast<uint8_t>(fixity);
    sos.assoc = (assoc == Assoc::RIGHT) ? 1 : 0;
    sos.precedence = static_cast<int16_t>(precedence);
    sos.sourceModuleId = sourceModule.empty() ? 0 : getStringId(sourceModule);
    sos.declSequenceIndex = declSequenceIndex;
    storedOperatorSyntax_.push_back(sos);
}

void ModuleWriter::addLiteralSigil(ISymbol prefix, char open, char close, ISymbol handlerName,
                                   ISymbol sourceModule, uint32_t declSequenceIndex) {
    StoredLiteralSigil sls;
    sls.prefixId = prefix.empty() ? 0 : getStringId(prefix);
    sls.openChar = static_cast<uint8_t>(open);
    sls.closeChar = static_cast<uint8_t>(close);
    sls.handlerNameId = getStringId(handlerName);
    sls.sourceModuleId = sourceModule.empty() ? 0 : getStringId(sourceModule);
    sls.declSequenceIndex = declSequenceIndex;
    storedLiteralSigils_.push_back(sls);
}

void ModuleWriter::addRegistryHook(const RegistryHook& hook) {
    StoredRegistryHook stored;
    stored.entry.handlerNameStringId = getStringId(hook.handlerName);
    stored.entry.sourceModuleStringId = hook.sourceModule.empty() ? 0 : getStringId(hook.sourceModule);
    stored.entry.declSequenceIndex = hook.declSequenceIndex;
    stored.pattern = storeSignaturePattern(hook.pattern);
    storedRegistryHooks_.push_back(std::move(stored));
}

void ModuleWriter::addTraitRequirements(const TraitRequirements& declared) {
    StoredTraitRequirements stored;
    stored.entry.traitNameStringId = getStringId(declared.trait);
    stored.entry.sourceModuleStringId = declared.sourceModule.empty() ? 0 : getStringId(declared.sourceModule);
    stored.entry.declSequenceIndex = declared.declSequenceIndex;
    stored.entry.functionCount = static_cast<uint32_t>(declared.functions.size());
    for (const SignaturePattern& f : declared.functions) stored.functions.push_back(storeSignaturePattern(f));
    storedTraitRequirements_.push_back(std::move(stored));
}

ModuleWriter::StoredSignaturePattern ModuleWriter::storeSignaturePattern(const SignaturePattern& pattern) {
    StoredSignaturePattern stored;
    stored.entry.nameStringId = getStringId(pattern.name);
    stored.entry.isOperator = pattern.isOperator ? 1 : 0;
    stored.entry.fixity = static_cast<uint8_t>(pattern.fixity);
    stored.entry.typeParamCount = static_cast<uint16_t>(pattern.typeParams.size());
    stored.entry.signatureCount = static_cast<uint32_t>(pattern.signature.size());
    for (TypeInfo::ConstPointer t : pattern.signature) stored.signatureTypeIds.push_back(getTypeId(t));
    return stored;
}

void ModuleWriter::appendSignaturePattern(std::vector<uint8_t>& buffer, const StoredSignaturePattern& stored) {
    append(buffer, stored.entry);
    for (uint32_t typeId : stored.signatureTypeIds) append(buffer, typeId);
}

void ModuleWriter::addTypeSuffix(ISymbol binder, ISymbol suffixToken,
                                 TypeInfo::ConstPointer rhsType, ISymbol sourceModule) {
    StoredTypeSuffix sts;
    sts.binderId = getStringId(binder);
    sts.suffixTokenId = getStringId(suffixToken);
    sts.rhsTypeId = rhsType ? getTypeId(rhsType) : 0;   // RHS carries binder as TYPE_PARAM[0]
    sts.sourceModuleId = sourceModule.empty() ? 0 : getStringId(sourceModule);
    storedTypeSuffixes_.push_back(sts);
}

void ModuleWriter::addTrait(ISymbol name) {
    storedTraitNameIds_.push_back(getStringId(name));
}

void ModuleWriter::addTraitAssociation(ISymbol typeName, ISymbol typeModule, ISymbol traitName,
                                       bool isGeneric) {
    storedTraitAssocs_.push_back({getStringId(typeName), getStringId(typeModule),
                                  getStringId(traitName), isGeneric ? 1u : 0u});
}

// Canonical function order for deterministic serialization. ir.functions' raw order
// is parallel-completion-dependent (the per-function backend jobs finish in a
// nondeterministic order on the compile pool), so every writer
// pass that iterates it to emit or intern (collectInternals -> INTERNAL_META,
// setIR -> internal string/type interning, writeIR -> the IR blob section) must go
// through here, or the pmod bytes stop being a pure function of the source. Sort by the mangled-name STRING, NOT the ISymbol index:
// interning order is itself parallel-nondeterministic. Mangled names are unique per
// module (overloads/specializations mangle distinctly), giving a strict total order.
static std::vector<const Function*> functionsByNameSorted(const IR& ir) {
    std::vector<const Function*> v;
    v.reserve(ir.functions.size());
    for (const auto& fn : ir.functions) if (fn) v.push_back(fn.get());
    // Module breaks a tie: cross-module homonyms (`re` / `regex_native` both synthesize
    // `__dtor_Re`) are legal, and an unbroken tie leaves their order to std::sort.
    auto order = [](const Function* a, const Function* b) {
        if (int c = std::strcmp(a->name.c_str(), b->name.c_str())) return c;
        return std::strcmp(a->module.c_str(), b->module.c_str());
    };
    std::sort(v.begin(), v.end(), [&](const Function* a, const Function* b) { return order(a, b) < 0; });
    // Same name AND module is two bodies for one function: a reader resolves the name to one
    // of them, and which one is the sort's choice.
    for (size_t i = 1; i < v.size(); ++i)
        if (order(v[i - 1], v[i]) == 0)
            throw std::runtime_error(std::string("ModuleWriter: two bodies of '") + v[i]->name.c_str()
                + "' (module '" + v[i]->module.c_str() + "') in one IR");
    return v;
}

// Does this function get a record in THIS pmod? Every phase that walks ir_->functions must
// agree, because setIR's walk is what assigns internal-partition string/type IDs while
// writeIR/collectInternals are what emit the records that reference them. When the two
// disagree, a function that is skipped at emit time still interns its name, its block
// labels and its call targets -- strings that end up in the table referenced by nothing.
//
// That is not merely wasteful, it is nondeterministic: which imported specializations
// happen to be resident in a module's ir_ depends on which module won the race to build a
// shared specialization, so the dangling interns come and go between runs. Every later id
// shifts, and the pmod differs in thousands of bytes while the emitted CODE is identical
// (block structure, instruction counts and body lengths all unchanged) -- tools/pmoddiff.phorm
// tells those two apart.
//
// The other direction of that residency question: a pmod can ship a caller whose CALLEE is
// resident in no module at all, leaving every consumer a null callTarget. A synthesized
// lifecycle member is REGISTERED when something needs one and BUILT when something QUEUES its
// type, and a cross-module specialization's caller can cause the first without the second.
// IRGen::buildLifecycleClosure, called from Runtime::synthesizeBackendTail, enforces both.
static bool isSerializableFunction(const Function* fn) {
    if (!fn) return false;
    if (fn->imported) return false;   // has a stable home in its own module's pmod
    if (fn->returnType && fn->returnType->hasUnresolvedTypeParams()) return false;
    for (const auto& [pname, ptype] : fn->params) {
        (void)pname;
        if (ptype && ptype->hasUnresolvedTypeParams()) return false;   // pre-specialized generic
    }
    return true;
}

void ModuleWriter::collectInternals() {
    if (!ir_) return;

    // Collect module-internal globals (OWN globals = empty module, not in exportedGlobals_)
    FlatSet<uint32_t> exportedGlobalNames;
    for (const auto& eg : exportedGlobals_) {
        exportedGlobalNames.insert(eg.nameId);
    }

    // Iterate globals in a canonical (name-sorted) order: getStringId/addString below
    // interns each internal global's name + externInitName into INTERNAL_STRINGS, so
    // the raw ir_->globals.variables order (parallel-completion order -- the backend
    // synthesizes float/double constants during the pipeline and appends them) would
    // make the internal string table nondeterministic. Records carry their own
    // rebased offset, so reordering the metadata is layout-safe. Sort by name STRING.
    std::vector<const GlobalVariable*> sortedGlobals;
    sortedGlobals.reserve(ir_->globals.variables.size());
    for (const auto& gv : ir_->globals.variables) sortedGlobals.push_back(&gv);
    std::sort(sortedGlobals.begin(), sortedGlobals.end(),
              [](const GlobalVariable* a, const GlobalVariable* b) {
                  int c = std::strcmp(a->name.c_str(), b->name.c_str());
                  if (c != 0) return c < 0;
                  return a->offset > b->offset;   // same name: highest offset first, so the dedup below
                                                  // keeps the last-placed copy (the one function bodies
                                                  // reference via declareGlobal) -- a comptime evalGen can
                                                  // leave a stale lower-offset duplicate.
              });
    FlatSet<uint32_t> collectedInternal;   // dedup by name -- a comptime evalGen can leave a
                                                      // duplicate own global (inherited + re-placed)
    for (const auto* gvp : sortedGlobals) {
        const GlobalVariable& gv = *gvp;
        // Own globals only (empty module); dependency globals (foreign module) are rebuilt at load.
        if (!gv.module.empty()) continue;
        uint32_t nameId = getStringId(gv.name);
        if (exportedGlobalNames.count(nameId)) continue;  // already exported
        if (!collectedInternal.insert(nameId).second) continue;  // dedup duplicate own global

        ExportedGlobal g;
        g.nameId = nameId;
        g.typeId = getTypeId(gv.type);
        g.externInitNameId = addString(gv.externInitName);
        g.isConst = gv.isConst;
        g.offset = static_cast<uint32_t>(gv.offset);   // own globals are 0-based
        g.size = static_cast<uint32_t>(gv.size);
        internalGlobals_.push_back(g);
    }

    // Module-internal threadlocals. A separate loop rather than a merged one:
    // they come from a different segment, and their offsets are into the TLS
    // block, so they must not be deduped against same-named data globals.
    FlatSet<uint32_t> collectedInternalTls;
    for (const auto& gv : ir_->tlsGlobals.variables) {
        if (!gv.module.empty()) continue;
        uint32_t nameId = getStringId(gv.name);
        if (exportedGlobalNames.count(nameId)) continue;
        if (!collectedInternalTls.insert(nameId).second) continue;

        ExportedGlobal g;
        g.nameId = nameId;
        g.typeId = getTypeId(gv.type);
        g.externInitNameId = addString(gv.externInitName);
        g.isConst = false;
        g.isThreadlocal = true;
        g.offset = static_cast<uint32_t>(gv.offset);
        g.size = static_cast<uint32_t>(gv.size);
        internalGlobals_.push_back(g);
    }

    // Collect module-internal functions (non-imported, not in exportedFunctions_)
    FlatSet<uint32_t> exportedFuncNames;
    // Operators are stored in exportedFunctions_ with FN_OPERATOR flag.
    // Use mangledNameId for dedup since two operators can share a base name.
    for (const auto& ef : exportedFunctions_) {
        exportedFuncNames.insert(ef.mangledNameId);
    }

    // Canonical order so internalFunctions_ (SECTION_INTERNAL_META) is deterministic
    // regardless of the parallel backend's ir_->functions ordering.
    for (const auto* func : functionsByNameSorted(*ir_)) {
        // Same predicate as setIR/writeIR (imported + unresolved type params), applied BEFORE
        // any interning: every `continue` below is reached after getStringId, so testing these
        // afterwards would leave the skipped function's name in the table with no record
        // referencing it -- see isSerializableFunction.
        if (!isSerializableFunction(func)) continue;
        // Dedup against exported functions by the mangled name.
        const ISymbol funcMangled = func->mangledName();
        uint32_t mangledNameId = getStringId(funcMangled);
        if (exportedFuncNames.count(mangledNameId)) continue;
        // Skip init/main functions
        if (func == ir_->initFunction) continue;
        if (func == ir_->mainFunction) continue;

        // Note: generic specializations (func->module != moduleName_) are included
        // because they were compiled locally and may not exist in any other pmod.

        // THE NAME ITS CALLABLE WAS REGISTERED UNDER, read off the registration rather than cut
        // out of the mangled name: a specialization's mangled name carries its type arguments
        // (`Handle$TagA@void`), and the cut filed its constructor as `Handle$TagA`, out of the
        // importer's `findConstructor`. A function bound to no callable (a module's
        // `__phorm_init`) is known by its mangled name alone, as registerMangledFunction files
        // one, and such a name carries no signature.
        if (!func->callable && strchr(funcMangled.c_str(), '@'))
            throw std::logic_error(std::string("collectInternals: '") + funcMangled.c_str() +
                                   "' has a signature but is bound to no callable, so it has no name to record");
        ExportedFunction ef;
        ef.nameId = addString(func->callable ? func->callable->name : funcMangled);
        ef.mangledNameId = mangledNameId;
        ef.returnTypeId = getTypeId(func->returnType);
        ef.flags = internalEntryFlags(func);
        ef.sourceModuleId = func->module.empty() ? 0 : addString(func->module);
        ef.borrow = exportBorrowFacts(func);
        addBorrowPartStrings(ef.borrow);
        for (const auto& [pname, ptype] : exportedParams(*func)) {
            ef.params.push_back({addString(pname), getTypeId(ptype)});
        }
        internalFunctions_.push_back(std::move(ef));
    }

    PMOD_LOG("collectInternals: pmod='" << moduleName_.c_str() << "' "
             << internalGlobals_.size() << " internal globals, "
             << internalFunctions_.size() << " internal functions");
}

void ModuleWriter::writeASTSection(std::vector<uint8_t>& buffer) {
    if (storedTemplates_.empty() && storedGenericFunctions_.empty()) return;

    AstSectionHeader header;
    header.templateCount = static_cast<uint32_t>(storedTemplates_.size());
    header.functionCount = static_cast<uint32_t>(storedGenericFunctions_.size());
    append(buffer, header);

    // Write generic type templates
    for (const auto& tmpl : storedTemplates_) {
        GenericTemplateEntry entry = {};
        entry.nameStringId = tmpl.nameId;
        entry.kind = tmpl.kind;
        entry.typeParamCount = static_cast<uint8_t>(tmpl.typeParamIds.size());
        entry.flags = tmpl.flags;
        entry.astBlobSize = static_cast<uint32_t>(tmpl.astBlob.size());
        append(buffer, entry);

        // Type param name string IDs
        for (auto id : tmpl.typeParamIds) {
            append(buffer, id);
        }

        // AST blob
        appendBytes(buffer, tmpl.astBlob.data(), tmpl.astBlob.size());
    }

    // Write generic function templates
    for (const auto& fn : storedGenericFunctions_) {
        GenericFunctionEntry entry = {};
        entry.nameStringId = fn.nameId;
        entry.ownerStringId = fn.ownerStringId;
        entry.role = fn.role;
        entry.typeParamCount = static_cast<uint8_t>(fn.typeParamIds.size());
        entry.flags = fn.flags;
        entry.astBlobSize = static_cast<uint32_t>(fn.astBlob.size());
        entry.bodyBlobSize = static_cast<uint32_t>(fn.bodyBlob.size());
        entry.namedTypeIdCount = static_cast<uint32_t>(fn.namedTypeIds.size());
        append(buffer, entry);

        // Type param name string IDs (only for standalone generic functions)
        for (auto id : fn.typeParamIds) {
            append(buffer, id);
        }

        // Declaration, body, and the named type ids the body references
        appendBytes(buffer, fn.astBlob.data(), fn.astBlob.size());
        appendBytes(buffer, fn.bodyBlob.data(), fn.bodyBlob.size());
        for (auto id : fn.namedTypeIds) {
            append(buffer, id);
        }
    }

}

// SECTION_TEMPLATE_GLOBALS: module-own globals (all, exported + internal) that
// template bodies reference by name and that global-data load needs for layout.
// Kept out of the AST section because codegen synthesizes module-own globals
// (float/double constants) during the pipeline -- folding them into the AST
// section would make interfaceHash IR-dependent. Written in the content group
// (registers strings/types) but NOT folded. The interface-only publish emits it
// too, from irForTemplateGlobals_.
void ModuleWriter::writeTemplateGlobals(std::vector<uint8_t>& buffer) {
    // The full-pmod path sets ir_ (via setIR); the interface-only publish sets
    // irForTemplateGlobals_ instead (globals list only, no bodies). Either gives
    // us the module-own globals -- a consumer that specializes an imported generic
    // needs their name+type to resolve a module-private const in the body.
    const IR* tgIr = ir_ ? ir_ : irForTemplateGlobals_;
    if (!tgIr) return;

    // Only module-own globals (empty module), not dependency copies. Own globals are 0-based
    // so the offset is emitted verbatim.
    FlatSet<uint32_t> tgSeen;
    for (const auto& gv : tgIr->globals.variables) {
        if (!gv.module.empty()) continue;
        uint32_t nameId = getStringId(gv.name);
        if (!tgSeen.insert(nameId).second) continue;   // dedup duplicate own global
        storedDependencyGlobals_.push_back({nameId, getTypeId(gv.type),
            static_cast<uint32_t>(gv.offset), static_cast<uint32_t>(gv.size), 0,
            gv.isConst ? 1u : 0u, gv.externInitName.empty() ? 0u : getStringId(gv.externInitName),
            gv.needsRuntimeInit() ? 1u : 0u});
    }
    // Module-own threadlocals, same table. Their offset is into this module's
    // TLS segment; the flag is what tells the loader which base resolves it.
    // A separate `tgSeen` scope is deliberate -- a threadlocal and an ordinary
    // global may legitimately share a name only if they were in different
    // segments, and deduping them against each other would drop one.
    FlatSet<uint32_t> tlsSeen;
    for (const auto& gv : tgIr->tlsGlobals.variables) {
        if (!gv.module.empty()) continue;
        uint32_t nameId = getStringId(gv.name);
        if (!tlsSeen.insert(nameId).second) continue;
        storedDependencyGlobals_.push_back({nameId, getTypeId(gv.type),
            static_cast<uint32_t>(gv.offset), static_cast<uint32_t>(gv.size), 1,
            gv.isConst ? 1u : 0u, gv.externInitName.empty() ? 0u : getStringId(gv.externInitName),
            gv.needsRuntimeInit() ? 1u : 0u});
    }
    if (storedDependencyGlobals_.empty()) return;

    TemplateGlobalsHeader header;
    header.count = static_cast<uint32_t>(storedDependencyGlobals_.size());
    append(buffer, header);

    for (const auto& dg : storedDependencyGlobals_) {
        DependencyGlobalEntry entry;
        entry.nameStringId = dg.nameId;
        entry.typeId = dg.typeId;
        entry.offset = dg.offset;
        entry.size = dg.size;
        entry.isThreadlocal = dg.isThreadlocal;
        entry.isConst = dg.isConst;
        entry.externInitNameStringId = dg.externInitNameId;
        entry.runtimeInit = dg.runtimeInit;
        append(buffer, entry);
    }
}

// Serialize a macro template body to a blob NOW (interface phase) so referenced
// strings get stable interface-partition IDs.
void ModuleWriter::addTemplateBody(const Node* body) {
    std::vector<uint8_t> blob;
    if (body) body->serialize(blob, astCtx_);
    storedTemplateBodies_.push_back(std::move(blob));
}

void ModuleWriter::setStaticLibrary(const AotLibraryManifest* manifest) {
    staticLibrary_ = manifest;
}

void ModuleWriter::setChargingRecord(const ChargingRecord* record) {
    chargingRecord_ = record;
}

void ModuleWriter::setIR(const IR& ir) {
    ir_ = &ir;

    // Intern IR strings/types in CANONICAL function order (functionsByNameSorted),
    // NOT ir.functions' raw order: this interning assigns the INTERNAL-partition
    // string/type IDs, and a parallel-completion order gives nondeterministic IDs
    // referenced throughout SECTION_IR.
    for (const auto* fn : functionsByNameSorted(ir)) {
        // Intern for exactly the set writeIR/collectInternals will emit. Walking a function
        // that is filtered out later leaves dangling strings in the internal partition (see
        // isSerializableFunction).
        if (!isSerializableFunction(fn)) {
            PMOD_LOG("  setIR SKIP(not serializable) fn: '" << fn->name.c_str() << "' pmod='"
                     << moduleName_.c_str() << "' module='"
                     << (fn->module.empty() ? "(none)" : fn->module.c_str())
                     << "' imported=" << fn->imported);
            continue;
        }
        addString(fn->name);
        addType(fn->returnType);

        for (const auto& param : fn->params) {
            addString(param.first);
            addType(param.second);
        }

        for (const auto& block : fn->blocks) {
            addString(block->label);

            // Pre-register funcName and callArgTypes from instructions
            for (const auto& instr : block->instructions) {
                if (instr.op == OpRegistry::CALL || instr.op == OpRegistry::FUNC_ADDR) {
                    if (!instr.funcName().empty()) addString(instr.funcName());
                }
                for (auto argType : instr.callArgTypes()) {
                    if (argType) addType(argType);
                }
            }
        }
        // The types of the slots each suspend point leaves live (writeIR's suspend-point trailer).
        for (const auto& pt : fn->suspendPoints)
            for (const auto& slot : pt.liveSlots)
                if (slot.type) addType(slot.type);
    }

    // No per-field type pre-registration needed — init AST blobs are self-contained
}

// Flip to the internal phase: everything interned so far is the INTERFACE
// partition. Idempotent -- called at the END of the export populate
// (populateModuleWriter), which is the true interface/internal boundary: the
// exports + the recursive addType closure are all interned by then, and it must
// run BEFORE setIR (setIR interns IR function/param names + IR-referenced types,
// which are INTERNAL and would otherwise pollute the interface partition and
// break early-interface reconciliation). write() also calls it as a fallback for
// any path that serializes without the populate helper -- the guard makes that a
// no-op.
void ModuleWriter::beginInternalPhase() {
    if (internalPhase_) return;
    internalPhase_ = true;
    interfaceStringCount_ = static_cast<uint32_t>(strings_.size());
    interfaceTypeCount_   = static_cast<uint32_t>(customTypes_.size());
    PMOD_LOG("beginInternalPhase: interface strings=" << interfaceStringCount_
             << " types=" << interfaceTypeCount_);
}

// Serialize strings_[begin..end) as a self-contained StringTableHeader + entries
// + data blob (entry offsets are relative to THIS slice's data, so the reader
// reads each section independently and appends -- keeping ids contiguous). Shared
// by the interface (SECTION_INTERFACE_STRINGS) and internal
// (SECTION_INTERNAL_STRINGS) partitions.
void ModuleWriter::writeStringSlice(std::vector<uint8_t>& buffer, size_t begin, size_t end) {
    PMOD_LOG("writeStringSlice: [" << begin << ".." << end << ") of " << strings_.size());
    StringTableHeader header;
    header.count = static_cast<uint32_t>(end - begin);
    size_t dataSize = 0;
    for (size_t i = begin; i < end; i++) dataSize += strings_[i].size() + 1;
    header.dataSize = static_cast<uint32_t>(dataSize);
    append(buffer, header);

    uint32_t offset = 0;
    for (size_t i = begin; i < end; i++) {
        StringEntry entry;
        entry.offset = offset;
        entry.length = static_cast<uint32_t>(strings_[i].size());
        append(buffer, entry);
        offset += static_cast<uint32_t>(strings_[i].size() + 1);
    }
    for (size_t i = begin; i < end; i++)
        appendBytes(buffer, strings_[i].c_str(), strings_[i].size() + 1);
}

void ModuleWriter::writeStringTable(std::vector<uint8_t>& buffer) {
    // Interface partition only ([0..interfaceStringCount_)); interfaceHash folds
    // this, so it stays byte-stable whether or not the IR/internals are present.
    writeStringSlice(buffer, 0, interfaceStringCount_);
}

void ModuleWriter::writeInternalStringTable(std::vector<uint8_t>& buffer) {
    writeStringSlice(buffer, interfaceStringCount_, strings_.size());
}

// Determinism: the INTERNAL string partition
// [interfaceStringCount_..end) is interned in content-walk (encounter) order, so its
// ids -- referenced throughout SECTION_IR / INTERNAL_META / INTERNAL_TYPES -- are only
// stable if the walk INPUT is byte-identical. Any change to build STRATEGY that reorders
// when a function is built (e.g. inline vs deferred lifecycle glue) reshuffles the ids
// and every reference to them, even though the string SET is unchanged. functionsByNameSorted
// canonicalizes the function WALK but not the resulting string TABLE. Sort the internal
// partition by string VALUE (unique per module -> strict total order) so its ids are a pure
// function of the string set, independent of interning order, then rebuild stringToId_ so
// the content sections (serialized AFTER this, via getStringId) emit the sorted ids. Runs
// after collectInternals (IR/function/global names all interned) and before assembleImage.
// The interface partition [0..interfaceStringCount_) is interfaceHash-folded and byte-stable
// -- untouched. Sort by string, NOT ISymbol index (interning order is itself nondeterministic).
void ModuleWriter::canonicalizeInternalStrings() {
    const uint32_t begin = interfaceStringCount_;
    if (begin >= strings_.size()) return;
    // Build an old-id -> new-id remap across the sort. collectInternals ALREADY captured
    // raw string ids into internalFunctions_/internalGlobals_ (ef.nameId = addString(...)),
    // and writeInternalMeta emits them raw -- so sorting the table without remapping those
    // would leave INTERNAL_META pointing into the sorted table with pre-sort indices (wrong
    // strings + still build-order-dependent). Identity over the interface partition [0..begin)
    // (untouched), a sorted permutation over the internal partition.
    std::vector<uint32_t> remap(strings_.size());
    for (uint32_t i = 0; i < begin; ++i) remap[i] = i;
    FlatMap<ISymbol, uint32_t> oldId;
    for (uint32_t i = begin; i < strings_.size(); ++i) oldId[strings_[i]] = i;
    std::sort(strings_.begin() + begin, strings_.end(), symbolNameLess);
    for (uint32_t i = begin; i < strings_.size(); ++i) {
        stringToId_[strings_[i]] = i;      // getStringId (IR/type sections) now returns sorted id
        remap[oldId[strings_[i]]] = i;     // and the pre-captured meta ids remap to match
    }
    // Remap the string ids collectInternals captured raw (NOT the type ids -- separate space).
    auto rm = [&](uint32_t& id) { id = remap[id]; };
    for (auto& g : internalGlobals_) { rm(g.nameId); rm(g.externInitNameId); }
    for (auto& fn : internalFunctions_) {
        rm(fn.nameId); rm(fn.mangledNameId); rm(fn.sourceModuleId);
        for (auto& p : fn.params) rm(p.first);
    }
}

// Serialize customTypes_[begin..end) as a self-contained TypeTableHeader + entries
// (type ids are the writer's global custom-type ids, so the reader appends each
// slice keeping ids contiguous). Shared by the interface (SECTION_INTERFACE_TYPES)
// and internal (SECTION_INTERNAL_TYPES) partitions.
void ModuleWriter::writeTypeSlice(std::vector<uint8_t>& buffer, size_t begin, size_t end) {
    PMOD_LOG("writeTypeSlice: [" << begin << ".." << end << ") of " << customTypes_.size());

    TypeTableHeader header;
    header.count = static_cast<uint32_t>(end - begin);
    header.reserved = 0;
    append(buffer, header);

    for (size_t typeIdx = begin; typeIdx < end; typeIdx++) {
        const TypeInfo* type = customTypes_[typeIdx];
        PMOD_LOG("  Type: '" << type->name.c_str() << "' kind=" << static_cast<int>(type->kind));
        // The buffer-length expression blob `addType` already serialized (it cannot
        // be serialized here -- see the note there).
        const std::vector<uint8_t>* sizeExprBlob = nullptr;
        if (auto bit = bufferSizeExprBlobs_.find(type); bit != bufferSizeExprBlobs_.end())
            sizeExprBlob = &bit->second;
        StoredTypeEntry stored;
        if (!buildTypeEntry(type, sizeExprBlob, stored)) return;
        appendTypeEntry(buffer, stored);
    }
}

uint64_t ModuleWriter::storedTypeFlags(const TypeInfo* type) const {
    uint64_t flags = type->flags & builtinTraitMask_;
    if (type->kind == TypeInfo::Kind::CONST_) flags &= ~type->base->flags;
    return flags;
}

bool ModuleWriter::buildTypeEntry(const TypeInfo* type, const std::vector<uint8_t>* sizeExprBlob,
                                  StoredTypeEntry& out) {
    {
        TypeEntry& entry = out.entry;
        entry.nameStringId = getStringId(type->name);
        entry.sourceModuleStringId = getStringId(type->module);
        entry.tagSize = 0;
        entry.flags = storedTypeFlags(type);
        entry.size = static_cast<uint32_t>(type->size);
        entry.alignment = static_cast<uint32_t>(type->alignment);
        entry.baseTypeId = type->base ? getTypeId(type->base) : 0;
        entry.valueParamIndex = type->valueParamIndex;  // NTTP: -1 unless value-param buffer
        // Set for EVERY kind, not just STRUCT: the reader skips `aliasCount`
        // entries unconditionally, so a stale value on a non-struct would
        // desynchronise the whole rest of the slice.
        entry.aliasCount = static_cast<uint16_t>(type->typeAliases.size());
        // Set for EVERY kind, for the same reason aliasCount is: the reader
        // advances past this many entries unconditionally, so a stale count on
        // any kind desynchronises everything after it.
        entry.genericArgCount = static_cast<uint16_t>(type->genericTypeArgs.size());
        entry.genericBaseStringId = getStringId(type->genericBase);
        // Set for EVERY kind for the same reason the two counts above are: the reader
        // advances past this many bytes unconditionally, so a stale size desynchronises
        // the rest of the slice.
        entry.bufferSizeExprBlobSize =
            static_cast<uint32_t>(sizeExprBlob ? sizeExprBlob->size() : 0);

        switch (type->kind) {
            case TypeInfo::Kind::STRUCT:
                entry.kind = TEK_STRUCT;
                entry.fieldCount = static_cast<uint16_t>(type->fields.size());
                // A struct with a sized field cannot be size 0: it is one the registry has not
                // finalized yet (a deferred finalize), and a consumer that materializes it from
                // this table gets a zero-size type.
                // A template shape (`stable_array<$0,$vp:0>`) has no size by construction.
                if (type->size == 0 && !mentionsGenericParam(type)) {
                    for (const auto* ft : type->fields.types) {
                        if (ft && ft->size > 0)
                            throw std::runtime_error(std::string("ModuleWriter: struct '")
                                + type->name.c_str() + "' (module '" + type->module.c_str()
                                + "') has a field of size " + std::to_string(ft->size)
                                + " but size 0 -- not finalized -- while writing module '"
                                + moduleName_.c_str() + "'");
                    }
                }
                break;
            case TypeInfo::Kind::ENUM:
                entry.kind = TEK_ENUM;
                entry.fieldCount = static_cast<uint16_t>(type->fields.size());
                // The wire carries a byte (a pointer cannot be serialized);
                // module_reader rebuilds the tag TYPE from it.
                entry.tagSize = static_cast<uint8_t>(type->tagBytes());
                break;
            case TypeInfo::Kind::POINTER:
                entry.kind = TEK_POINTER;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::RVALUEREF:
                entry.kind = TEK_RVALUEREF;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::BUFFER:
                entry.kind = TEK_BUFFER;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::FUNCTION_PTR:
                entry.kind = TEK_FUNCTION_PTR;
                entry.fieldCount = static_cast<uint16_t>(type->fields.types.size());
                break;
            case TypeInfo::Kind::LAMBDA:
                entry.kind = TEK_LAMBDA;
                entry.fieldCount = static_cast<uint16_t>(type->fields.types.size());
                break;
            case TypeInfo::Kind::CLOSURE:
                entry.kind = TEK_CLOSURE;
                entry.fieldCount = static_cast<uint16_t>(type->fields.types.size());
                break;
            case TypeInfo::Kind::COROUTINE:
                entry.kind = TEK_COROUTINE;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::CONST_:
                entry.kind = TEK_CONST;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::ACTOR:
                entry.kind = TEK_ACTOR;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::VALUE_CONST:
                // Reachable through a specialization's genericTypeArgs: the `4`
                // in an exported `pool<int, 4>`. `entry.size` already carries
                // `type->size`, which for this kind IS the value.
                entry.kind = TEK_VALUE_CONST;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::VALUE_PARAM:
                // The parameter side, reachable through an exported generic's
                // TEMPLATE signature: `pool_add(pool<$0, $vp:0>*)`. The index
                // rides in `valueParamIndex`, the same field a value-param
                // buffer uses.
                entry.kind = TEK_VALUE_PARAM;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::SCOPED_TYPE_ALIAS:
                // The base is already in `baseTypeId`; the entry names the alias alone.
                entry.kind = TEK_SCOPED_ALIAS;
                entry.nameStringId = getStringId(type->scopedAliasName);
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::ALIAS_APPLY:
                // Alias, module and arguments already travel in the fields every entry has.
                entry.kind = TEK_ALIAS_APPLY;
                entry.fieldCount = 0;
                break;
            case TypeInfo::Kind::PRIMITIVE:
                error_ = "Unexpected PRIMITIVE type in custom types: " + std::string(type->name.c_str());
                return false;
            default:
                error_ = "Unsupported type kind in custom types: " + std::to_string(static_cast<int>(type->kind));
                return false;
        }
    }

    // Fields
    if (type->kind == TypeInfo::Kind::STRUCT) {
        for (size_t i = 0; i < type->fields.size(); i++) {
            FieldEntry fe;
            fe.nameStringId = getStringId(type->fields.names[i]);
            fe.typeId = getTypeId(type->fields.types[i]);
            fe.offset = static_cast<uint32_t>(type->fields.offsets[i]);
            out.fields.push_back(fe);
        }
    } else if (type->kind == TypeInfo::Kind::ENUM) {
        for (size_t i = 0; i < type->fields.size(); i++) {
            FieldEntry fe;
            fe.nameStringId = getStringId(type->fields.names[i]);
            fe.typeId = type->fields.types[i] ? getTypeId(type->fields.types[i]) : 0;
            fe.offset = static_cast<uint32_t>(i); // tag value
            out.fields.push_back(fe);
        }
    } else if (type->kind == TypeInfo::Kind::FUNCTION_PTR || type->kind == TypeInfo::Kind::CLOSURE ||
               type->kind == TypeInfo::Kind::LAMBDA) {
        // fields.types contains [return, param1, param2, ...]
        for (size_t i = 0; i < type->fields.types.size(); i++) {
            FieldEntry fe;
            fe.nameStringId = 0;
            fe.typeId = type->fields.types[i] ? getTypeId(type->fields.types[i]) : 0;
            fe.offset = 0;
            out.fields.push_back(fe);
        }
    }

    // Scoped type aliases, after the fields. Written for every kind so the
    // layout matches what the reader skips.
    for (const auto& alias : type->typeAliases) {
        AliasEntry ae;
        ae.nameStringId = getStringId(alias.first);
        ae.typeId = alias.second ? getTypeId(alias.second) : 0;
        out.aliases.push_back(ae);
    }

    // Generic type arguments. Order matters: the reader walks fields, then
    // aliases, then these.
    for (auto arg : type->genericTypeArgs) {
        GenericArgEntry ga;
        ga.typeId = arg ? getTypeId(arg) : 0;
        out.genericArgs.push_back(ga);
    }

    if (sizeExprBlob) out.bufferSizeExprBlob = *sizeExprBlob;
    return true;
}

void ModuleWriter::appendTypeEntry(std::vector<uint8_t>& buffer, const StoredTypeEntry& stored) {
    append(buffer, stored.entry);
    for (const auto& fe : stored.fields) append(buffer, fe);
    for (const auto& ae : stored.aliases) append(buffer, ae);
    for (const auto& ga : stored.genericArgs) append(buffer, ga);
    // The buffer-length expression blob, last, matching the head's declared trailer order.
    buffer.insert(buffer.end(), stored.bufferSizeExprBlob.begin(), stored.bufferSizeExprBlob.end());
}

// The dictionary entry is built with THIS writer's getStringId/getTypeId, which in shared
// mode hand out ISymbol indices and dictionary ids, so the entry reads the same in any
// consumer. The length expression is serialized here rather than ahead of the id as addType
// does: the dictionary's ids are reserved before the fill, so there is no order to keep.
void ModuleWriter::fillSharedTypeEntry(const TypeInfo* type, PayloadTypeDict::Entry& out) {
    std::vector<uint32_t>* savedCollector = customTypeIdCollector_;
    customTypeIdCollector_ = nullptr;
    std::vector<uint8_t> blob;
    if (type->bufferSizeExpr) {
        customTypeIdCollector_ = &out.blobTypeIds;
        type->bufferSizeExpr->serialize(blob, astCtx_);
        customTypeIdCollector_ = nullptr;
    }
    bool ok = buildTypeEntry(type, type->bufferSizeExpr ? &blob : nullptr, out.def);
    out.flags.fetch_or(out.def.entry.flags, std::memory_order_relaxed);
    out.def.entry.flags = 0;
    customTypeIdCollector_ = savedCollector;
    if (!ok) throw std::runtime_error("ModuleWriter: shared type entry for '" + std::string(type->name.c_str())
                                      + "': " + error_);
}

void ModuleWriter::writeTypeTable(std::vector<uint8_t>& buffer) {
    // Interface partition only ([0..interfaceTypeCount_)); interfaceHash folds this.
    writeTypeSlice(buffer, 0, interfaceTypeCount_);
}

void ModuleWriter::writeInternalTypeTable(std::vector<uint8_t>& buffer) {
    writeTypeSlice(buffer, interfaceTypeCount_, customTypes_.size());
}

void ModuleWriter::writeInterface(std::vector<uint8_t>& buffer) {
    PMOD_LOG("writeInterface: " << exportedFunctions_.size() << " functions, "
             << exportedStructs_.size() << " structs, "
             << exportedEnums_.size() << " enums, "
             << exportedGlobals_.size() << " globals, "
             << externsByDll_.size() << " extern DLL groups");

    InterfaceHeader header;
    header.functionCount = static_cast<uint32_t>(exportedFunctions_.size());
    header.structCount = static_cast<uint32_t>(exportedStructs_.size());
    header.enumCount = static_cast<uint32_t>(exportedEnums_.size());
    header.actorCount = static_cast<uint32_t>(exportedActors_.size());
    header.globalCount = static_cast<uint32_t>(exportedGlobals_.size());
    header.externCount = static_cast<uint32_t>(externsByDll_.size());
    header.operatorSyntaxCount = static_cast<uint32_t>(storedOperatorSyntax_.size());
    header.traitCount = static_cast<uint32_t>(storedTraitNameIds_.size());
    header.traitAssocCount = static_cast<uint32_t>(storedTraitAssocs_.size());
    header.genericAliasCount = static_cast<uint32_t>(storedGenericTypeAliases_.size());
    header.literalSigilCount = static_cast<uint32_t>(storedLiteralSigils_.size());
    header.typeSuffixCount = static_cast<uint32_t>(storedTypeSuffixes_.size());
    header.registryHookCount = static_cast<uint32_t>(storedRegistryHooks_.size());
    header.traitRequirementsCount = static_cast<uint32_t>(storedTraitRequirements_.size());
    append(buffer, header);

    // Partition sanity: an INTERFACE entry must reference only interface ids
    // (strings < interfaceStringCount_, custom types < interfaceTypeCount_). A ref
    // into the internal partition means an interface-reachable symbol was interned
    // after beginInternalPhase() -- a partition bug that breaks interface-only load.
    auto strInternal  = [&](uint32_t sid){ return !symbolStrings_ && sid >= interfaceStringCount_; };
    auto typeInternal = [&](uint32_t tid){
        return !typeDict_ && tid >= FIRST_CUSTOM_TYPE && !isNamedTypeId(tid) &&
               (tid - FIRST_CUSTOM_TYPE) >= interfaceTypeCount_;
    };

    // Write functions
    for (const auto& fn : exportedFunctions_) {
        FunctionEntry entry;
        entry.nameStringId = fn.nameId;
        entry.mangledNameStringId = fn.mangledNameId;
        entry.returnTypeId = fn.returnTypeId;
        entry.paramCount = static_cast<uint16_t>(fn.params.size());
        entry.flags = fn.flags & ~FN_FACT_BITS;   // backend facts go to SECTION_FUNCTION_FACTS
        entry.sourceModuleStringId = fn.sourceModuleId;
        append(buffer, entry);

        bool leak = strInternal(fn.nameId) || strInternal(fn.mangledNameId) ||
                    typeInternal(fn.returnTypeId);
        for (const auto& [nameId, typeId] : fn.params) {
            ParamEntry pe;
            pe.nameStringId = nameId;
            pe.typeId = typeId;
            append(buffer, pe);
            if (strInternal(nameId) || typeInternal(typeId)) leak = true;
        }
        PMOD_LOG("  wIfaceFn '" << stringAt(fn.nameId).c_str() << "' mangledId=" << fn.mangledNameId
                 << " retType=" << fn.returnTypeId << " params=" << fn.params.size()
                 << (leak ? "  !! REFERENCES INTERNAL PARTITION (3c bug)" : ""));
    }

    // Write structs
    for (uint32_t typeId : exportedStructs_) {
        StructEntry entry;
        entry.typeId = typeId;
        append(buffer, entry);
    }

    // Write enums
    for (uint32_t typeId : exportedEnums_) {
        EnumEntry entry;
        entry.typeId = typeId;
        append(buffer, entry);
    }

    // Write actors
    for (const auto& actor : exportedActors_) {
        ActorEntry entry;
        entry.nameStringId = actor.nameId;
        entry.paramCount = static_cast<uint16_t>(actor.params.size());
        entry.flags = actor.flags;
        append(buffer, entry);

        for (const auto& [nameId, typeId] : actor.params) {
            ParamEntry pe;
            pe.nameStringId = nameId;
            pe.typeId = typeId;
            append(buffer, pe);
        }
    }

    // Write globals (includes constants)
    for (const auto& g : exportedGlobals_) {
        GlobalEntry entry = {};  // Zero-initialize all fields
        entry.nameStringId = g.nameId;
        entry.typeId = g.typeId;
        entry.externInitNameStringId = g.externInitNameId;
        entry.isConst = g.isConst ? 1 : 0;
        entry.isThreadlocal = g.isThreadlocal ? 1 : 0;
        // offset/size are LAYOUT (pipeline-assigned) -- deliberately NOT stored
        // here so the folded INTERFACE section stays interface-only.
        // Authoritative layout for every module-own global lives in
        // SECTION_TEMPLATE_GLOBALS; loadGlobalData sources it from there.
        entry.initAstBlobSize = static_cast<uint32_t>(g.initAstBlob.size());
        entry.hasConstValue = g.hasConstValue ? 1 : 0;
        entry.constValue = g.constValue;

        append(buffer, entry);

        // Write init AST blob inline
        buffer.insert(buffer.end(), g.initAstBlob.begin(), g.initAstBlob.end());
    }

    // Write extern function declarations (grouped by DLL)
    for (const auto& [dllPathId, functions] : externsByDll_) {
        ExternDllEntry dllEntry;
        dllEntry.dllPathStringId = dllPathId;
        dllEntry.functionCount = static_cast<uint32_t>(functions.size());
        append(buffer, dllEntry);

        for (const auto& fn : functions) {
            ExternFunctionEntry fnEntry;
            fnEntry.aliasStringId = fn.aliasId;
            fnEntry.symbolStringId = fn.symbolId;
            fnEntry.returnTypeId = fn.returnTypeId;
            fnEntry.paramCount = static_cast<uint16_t>(fn.paramTypeIds.size());
            fnEntry.isVariadic = fn.isVariadic ? 1 : 0;
            fnEntry.flags = fn.flags;
            append(buffer, fnEntry);

            for (uint32_t paramTypeId : fn.paramTypeIds) {
                append(buffer, paramTypeId);
            }
        }
    }

    // Write operator syntax registrations (#operator directives)
    for (const auto& sos : storedOperatorSyntax_) {
        OperatorSyntaxEntry entry;
        entry.lexemeStringId = sos.lexemeId;
        entry.fixity = sos.fixity;
        entry.assoc = sos.assoc;
        entry.precedence = sos.precedence;
        entry.sourceModuleStringId = sos.sourceModuleId;
        entry.declSequenceIndex = sos.declSequenceIndex;
        append(buffer, entry);
    }

    // Write sigil literal registrations (#literal directives)
    for (const auto& sls : storedLiteralSigils_) {
        LiteralSigilEntry entry;
        entry.prefixStringId = sls.prefixId;
        entry.openChar = sls.openChar;
        entry.closeChar = sls.closeChar;
        entry.reserved = 0;
        entry.handlerNameStringId = sls.handlerNameId;
        entry.sourceModuleStringId = sls.sourceModuleId;
        entry.declSequenceIndex = sls.declSequenceIndex;
        append(buffer, entry);
    }

    // Write #typesuffix registrations. Read back at
    // the same relative position (after literalSigils) by ModuleReader.
    for (const auto& sts : storedTypeSuffixes_) {
        TypeSuffixEntry entry;
        entry.binderStringId = sts.binderId;
        entry.suffixTokenStringId = sts.suffixTokenId;
        entry.rhsTypeId = sts.rhsTypeId;
        entry.sourceModuleStringId = sts.sourceModuleId;
        append(buffer, entry);
    }

    // Write #on_register hooks, each entry followed by its signature
    for (const auto& hook : storedRegistryHooks_) {
        append(buffer, hook.entry);
        appendSignaturePattern(buffer, hook.pattern);
    }

    // Write `#trait ... requires` declarations, each entry followed by its signatures
    for (const auto& declared : storedTraitRequirements_) {
        append(buffer, declared.entry);
        for (const auto& f : declared.functions) appendSignaturePattern(buffer, f);
    }

    // Write trait registrations (#trait directives)
    for (uint32_t nameId : storedTraitNameIds_) {
        TraitEntry entry;
        entry.nameStringId = nameId;
        append(buffer, entry);
    }

    // Write trait-to-type associations (#addTrait directives)
    for (const auto& assoc : storedTraitAssocs_) {
        TraitAssocEntry entry;
        entry.typeNameStringId = assoc.typeNameId;
        entry.typeModuleStringId = assoc.typeModuleId;
        entry.traitNameStringId = assoc.traitNameId;
        entry.isGeneric = assoc.isGeneric;
        append(buffer, entry);
    }

    // (Internal globals + functions are in SECTION_INTERNAL_META so this
    // section stays IR-independent -- see writeInternalMeta.)

    // Write generic type aliases
    for (const auto& ga : storedGenericTypeAliases_) {
        append<uint32_t>(buffer, ga.nameId);
        append<uint32_t>(buffer, ga.targetTypeId);
        append<uint16_t>(buffer, static_cast<uint16_t>(ga.typeParamIds.size()));
        append<uint16_t>(buffer, static_cast<uint16_t>(ga.specializations.size()));
        for (auto tpId : ga.typeParamIds) {
            append<uint32_t>(buffer, tpId);
        }
        // Each specialization: its parameter count, its target, then one pattern type per
        // parameter of the alias.
        for (const auto& spec : ga.specializations) {
            append<uint16_t>(buffer, spec.paramCount);
            append<uint32_t>(buffer, spec.targetTypeId);
            for (uint32_t p : spec.patternTypeIds) append<uint32_t>(buffer, p);
        }
    }
}

// SECTION_INTERNAL_META: the non-exported globals + functions collectInternals
// derives from the post-pipeline IR. Written in the content group (before the
// string/type tables) because internal-global initNode AST blobs register
// strings/types into the INTERNAL partition. Emitted only when collectInternals
// ran (ir_ present) -- an interface-only publish skips it, leaving the section
// absent so a dependent's loader leaves its internal lists empty.
void ModuleWriter::writeInternalMeta(std::vector<uint8_t>& buffer) {
    // Nothing to emit -> leave the section absent (writeSection records only
    // non-empty writes). An interface-only publish (no IR, no collectInternals)
    // and a genuinely internal-free module both land here; the reader treats an
    // absent section as "no internal metadata".
    if (internalGlobals_.empty() && internalFunctions_.empty()) return;

    InternalMetaHeader header;
    header.globalCount = static_cast<uint32_t>(internalGlobals_.size());
    header.functionCount = static_cast<uint32_t>(internalFunctions_.size());
    append(buffer, header);

    // Internal (non-exported) globals — same wire format as exported globals.
    for (const auto& g : internalGlobals_) {
        // Serialize initNode AST blob (same as exported globals)
        std::vector<uint8_t> astBlob;
        if (ir_) {
            ISymbol globalName = stringAt(g.nameId);
            const GlobalVariable* gv = nullptr;
            for (const auto& v : ir_->globals.variables) {
                if (v.name == globalName && v.module.empty()) {   // own global (module identity)
                    gv = &v;
                    break;
                }
            }
            if (gv && gv->initNode && !gv->initFromData) gv->initNode->serialize(astBlob, astCtx_);
        }

        GlobalEntry entry = {};
        entry.nameStringId = g.nameId;
        entry.typeId = g.typeId;
        entry.externInitNameStringId = g.externInitNameId;
        entry.isConst = g.isConst ? 1 : 0;
        entry.isThreadlocal = g.isThreadlocal ? 1 : 0;
        entry.isInternal = 1;

        entry.offset = g.offset;
        entry.size = g.size;
        entry.initAstBlobSize = static_cast<uint32_t>(astBlob.size());
        append(buffer, entry);

        if (!astBlob.empty()) {
            buffer.insert(buffer.end(), astBlob.begin(), astBlob.end());
        }
    }

    // Internal (non-exported) functions — same wire format as exported functions.
    for (const auto& fn : internalFunctions_) {
        FunctionEntry entry;
        entry.nameStringId = fn.nameId;
        entry.mangledNameStringId = fn.mangledNameId;
        entry.returnTypeId = fn.returnTypeId;
        entry.paramCount = static_cast<uint16_t>(fn.params.size());
        entry.flags = fn.flags;
        actorChargeTrace("[META-FN] module=%s fn=%s flags=0x%04x", moduleName_.c_str(),
                         stringAt(fn.mangledNameId).c_str(), (unsigned)fn.flags);
        entry.sourceModuleStringId = fn.sourceModuleId;
        append(buffer, entry);

        for (const auto& [pnameId, ptypeId] : fn.params) {
            ParamEntry pe;
            pe.nameStringId = pnameId;
            pe.typeId = ptypeId;
            append(buffer, pe);
        }
    }
}

void ModuleWriter::writeDependencies(std::vector<uint8_t>& buffer) {
    PMOD_LOG("writeDependencies: " << dependencies_.size() << " dependencies");

    DependencyTableHeader header;
    header.count = static_cast<uint32_t>(dependencies_.size());
    header.reserved = 0;
    append(buffer, header);

    for (const auto& dep : dependencies_) {
        DependencyEntry entry;
        entry.moduleNameStringId = dep.nameId;
        entry.flags = dep.ranAtComptime ? DEP_RAN_AT_COMPTIME : 0;
        entry.expectedHash = dep.hash;
        entry.depInterfaceHash = dep.interfaceHash;   // dep's interfaceHash at my build time
        entry.depFactsHash = dep.factsHash;           // dep's factsHash as I consumed it (0 = none)
        append(buffer, entry);
    }
}

void ModuleWriter::writeRodata(std::vector<uint8_t>& buffer) {
    if (!ir_ || ir_->rodata.data.empty()) return;

    PMOD_LOG("writeRodata: " << ir_->rodata.data.size() << " bytes, "
             << ir_->rodata.entries.size() << " entries");

    // Header + entry table (offset/size per entry) precede the raw bytes so a warm
    // load can rebuild ir.rodata.entries — see RodataSectionHeader. Entry names are
    // regenerated (ro_<index>) on load, so only offset/size travel. A module's own rodata is
    // laid out canonically before it is written (canonicalizeRodata, serializeModule).
    RodataSectionHeader header = {};
    header.entryCount = static_cast<uint32_t>(ir_->rodata.entries.size());
    header.dataSize   = static_cast<uint32_t>(ir_->rodata.data.size());
    append(buffer, header);

    for (const auto& e : ir_->rodata.entries) {
        RodataEntryRecord rec = {};
        rec.offset = static_cast<uint32_t>(e.offset);
        rec.size   = static_cast<uint32_t>(e.size);
        append(buffer, rec);
    }

    buffer.insert(buffer.end(),
                  reinterpret_cast<const uint8_t*>(ir_->rodata.data.data()),
                  reinterpret_cast<const uint8_t*>(ir_->rodata.data.data() + ir_->rodata.data.size()));
}

void ModuleWriter::writeData(std::vector<uint8_t>& buffer) {
    // The TLS size rides in this section's header, so a module whose only
    // module-level state is a threadlocal must still emit it -- gating purely
    // on the DATA segment would silently drop that size, and the consumer would
    // size its per-thread block at 0 and fault on the first access.
    // The interface-only publish emits it too (irForTemplateGlobals_): a dependent builds this
    // module's global block from the published bytes, never from this module's IR.
    const IR* dataIr = ir_ ? ir_ : irForTemplateGlobals_;
    if (!dataIr || (dataIr->globals.totalSize == 0 && dataIr->tlsGlobals.totalSize == 0)) return;

    // The globals are this module's OWN 0-based segment -- no dep prefix to
    // slice off. Serialize the whole segment; a consumer rebuilds dep blocks by re-importing the deps.
    size_t ownTotalSize = dataIr->globals.totalSize;
    size_t ownDataSize = dataIr->globals.initialData.size();

    PMOD_LOG("writeData: ownTotalSize=" << ownTotalSize << " ownDataSize=" << ownDataSize);

    DataSectionHeader header = {};
    header.totalSize = static_cast<uint32_t>(ownTotalSize);
    header.initialDataSize = static_cast<uint32_t>(ownDataSize);
    // The TLS segment carries no initial bytes to write: threadlocals are zero-init only,
    // and the per-thread block is calloc'd. Only its SIZE crosses the pmod,
    // because the consumer needs it to place this module's slice of the block.
    header.tlsTotalSize = static_cast<uint32_t>(dataIr->tlsGlobals.totalSize);
    append(buffer, header);

    if (ownDataSize > 0) {
        buffer.insert(buffer.end(),
            reinterpret_cast<const uint8_t*>(dataIr->globals.initialData.data()),
            reinterpret_cast<const uint8_t*>(dataIr->globals.initialData.data() + ownDataSize));
    }
}

void ModuleWriter::writeTemplatesSection(std::vector<uint8_t>& buffer) {
    if (storedTemplateBodies_.empty()) return;
    uint32_t count = static_cast<uint32_t>(storedTemplateBodies_.size());
    append(buffer, count);
    for (const auto& blob : storedTemplateBodies_) {
        // A null body serialized as an empty blob -> zero-size marker (matches the
        // reader, which treats size 0 as "no template body").
        uint32_t size = static_cast<uint32_t>(blob.size());
        append(buffer, size);
        buffer.insert(buffer.end(), blob.begin(), blob.end());
    }
}

void ModuleWriter::writeIR(std::vector<uint8_t>& buffer) {
    const size_t sectionStart = buffer.size();   // offsets are SECTION_IR-relative
    if (!ir_ || ir_->functions.empty()) {
        IRHeader header = {};
        header.initFunctionIndex = UINT32_MAX;
        header.mainFunctionIndex = UINT32_MAX;
        header.entryFunctionIndex = UINT32_MAX;
        header.exitFunctionIndex = UINT32_MAX;
        header.tlsDtorFunctionIndex = UINT32_MAX;
        append(buffer, header);
        return;
    }

    // Filter out:
    // - Functions imported from dependency modules (already in their own pmod)
    // - Functions with unresolved type params (pre-specialized generics)
    // Iterate in CANONICAL order (functionsByNameSorted) so the emitted IR blob
    // section is a pure function of the source, not the parallel backend's
    // completion order. init/main/fini/thaw indices below are computed from
    // this already-ordered list, so they stay correct.
    static compile_timing::Probe probePrep("writeIR.prep(sort+filter+index)");
    std::optional<compile_timing::ProbeScope> prepScope;
    prepScope.emplace(probePrep);
    std::vector<const Function*> serializableFuncs;
    // A static library's own functions are in its archive only.
    std::unordered_set<std::string> inArchive;
    if (staticLibrary_)
        for (const AotLibraryManifest::Owned& o : staticLibrary_->owned) inArchive.insert(o.name);
    for (const auto* fn : functionsByNameSorted(*ir_)) {
        if (inArchive.count(fn->name.c_str())) continue;
        if (isSerializableFunction(fn)) {
            serializableFuncs.push_back(fn);
        } else {
            PMOD_LOG("  writeIR SKIP fn: '" << fn->name.c_str() << "' pmod='"
                     << moduleName_.c_str() << "' module='"
                     << (fn->module.empty() ? "(none)" : fn->module.c_str())
                     << "' imported=" << fn->imported);
        }
    }

    // pmod= is the file being WRITTEN; module= is the function's SOURCE module. They differ for
    // every materialized specialization, and it is the pmod side that answers "which file ended up
    // carrying this body" -- the question a determinism divergence actually asks.
    // The IR POINTER is part of the answer, not noise: a body can be synthesized into a
    // DIFFERENT IR than the one that gets written (an on-demand lifecycle build during a
    // specialization serve), and then it is absent here with no filter having rejected it.
    // Printing it lets a PHORM_LIFECYCLE_DEBUG "draining N pending type(s) into IR=%p" line be
    // matched against the IR that actually reached a pmod.
    PMOD_LOG("writeIR: pmod='" << moduleName_.c_str() << "' ir=" << (const void*)ir_ << " "
             << serializableFuncs.size()
             << " functions (filtered from " << ir_->functions.size() << ")");
    for (const auto* fn : serializableFuncs) {
        PMOD_LOG("  writeIR fn: '" << fn->name.c_str()
                 << "' pmod='" << moduleName_.c_str()
                 << "' module='" << (fn->module.empty() ? "(none)" : fn->module.c_str())
                 << "' imported=" << fn->imported);
    }

    // Build function index map for init/main/fini/thaw lookup. fini/thaw are
    // serialized so serveDepInitFunctions can chain each imported module's
    // compiled __phorm_fini / __phorm_thaw into the consumer (their globals are
    // torn down / freeze-materialized by their OWN module's lifecycle, not the
    // consumer's).
    uint32_t initIdx = UINT32_MAX;
    uint32_t mainIdx = UINT32_MAX;
    uint32_t finiIdx = UINT32_MAX;
    uint32_t thawIdx = UINT32_MAX;
    uint32_t entryIdx = UINT32_MAX;
    uint32_t exitIdx = UINT32_MAX;
    uint32_t tlsDtorIdx = UINT32_MAX;
    for (uint32_t i = 0; i < serializableFuncs.size(); i++) {
        if (serializableFuncs[i] == ir_->initFunction) initIdx = i;
        if (serializableFuncs[i] == ir_->mainFunction) mainIdx = i;
        if (serializableFuncs[i] == ir_->finiFunction) finiIdx = i;
        if (serializableFuncs[i] == ir_->thawFunction) thawIdx = i;
        if (serializableFuncs[i] == ir_->entryFunction) entryIdx = i;
        if (serializableFuncs[i] == ir_->exitFunction) exitIdx = i;
        if (serializableFuncs[i] == ir_->tlsDtorFunction) tlsDtorIdx = i;
    }

    IRHeader header = {};
    header.functionCount = static_cast<uint32_t>(serializableFuncs.size());
    header.initFunctionIndex = initIdx;
    header.mainFunctionIndex = mainIdx;
    header.finiFunctionIndex = finiIdx;
    header.thawFunctionIndex = thawIdx;
    header.entryFunctionIndex = entryIdx;
    header.exitFunctionIndex = exitIdx;
    header.tlsDtorFunctionIndex = tlsDtorIdx;
    append(buffer, header);

    // Reserve the per-function index (back-patched after the records below).
    const size_t indexStart = buffer.size();
    std::vector<IRFuncIndexEntry> funcIndex(serializableFuncs.size());
    buffer.resize(buffer.size() + funcIndex.size() * sizeof(IRFuncIndexEntry));
    prepScope.reset();

    // Callback lambdas for instruction serialization
    auto getStrId = [this](ISymbol s) -> uint32_t { return getStringId(s); };
    auto getTypId = [this](TypeInfo::ConstPointer t) -> uint32_t { return getTypeId(t); };

    for (uint32_t fi = 0; fi < serializableFuncs.size(); ++fi) {
        const auto* fn = serializableFuncs[fi];
        funcIndex[fi].nameStringId = getStringId(fn->name);
        funcIndex[fi].offset = static_cast<uint32_t>(buffer.size() - sectionStart);
        PMOD_LOG("  Function: '" << fn->name.c_str() << "' fn=" << (const void*)fn
                 << " blocks=" << fn->blocks.size()
                 << " params=" << fn->params.size() << " regs=" << fn->frameNumRegisters);

        // Build block index map for this function
        FlatMap<BasicBlock*, uint32_t> blockIndexMap;
        {
            static compile_timing::Probe probe("writeIR.blockIndexMap(per fn)");
            compile_timing::ProbeScope scope(probe);
            for (uint32_t bi = 0; bi < fn->blocks.size(); bi++) {
                blockIndexMap[fn->blocks[bi].get()] = bi;
            }
        }
        // UINT32_MAX is "no target". A target outside this function's blocks is a dangling
        // edge: it would read back as no target and silently drop a branch.
        auto getBlkIdx = [&blockIndexMap, fn](BasicBlock* blk) -> uint32_t {
            if (!blk) return UINT32_MAX;
            auto it = blockIndexMap.find(blk);
            if (it == blockIndexMap.end()) {
                throw std::runtime_error("ModuleWriter: an instruction in '" + std::string(fn->name.c_str())
                    + "' targets block '" + blk->label.c_str() + "', which is not one of its blocks");
            }
            return it->second;
        };

        // Write function entry
        IRFunctionEntry fnEntry = {};
        fnEntry.nameStringId = getStringId(fn->name);
        fnEntry.returnTypeId = getTypeId(fn->returnType);
        fnEntry.paramCount = static_cast<uint16_t>(fn->params.size());
        fnEntry.flags = 0;
        if (fn->useRspAddressing) {
            fnEntry.flags |= kIRFunctionEntryFlag_UseRspAddressing;
        }
        fnEntry.flags |= entryFlagsOfKind(fn->kind);
        if (fn->homeSource) {
            fnEntry.flags |= kIRFunctionEntryFlag_HomeSource;
        }
        switch (fn->inlineVerdict) {
        case Function::InlineVerdict::None: break;
        case Function::InlineVerdict::HotOnly: fnEntry.flags |= kIRFunctionEntryFlag_InlineHotOnly; break;
        case Function::InlineVerdict::Inline:  fnEntry.flags |= kIRFunctionEntryFlag_Inline; break;
        default: throw std::logic_error("writeIR: unhandled Function::InlineVerdict");
        }
        if (fn->hasPipelinedSuspendFacts()) {
            fnEntry.flags |= kIRFunctionEntryFlag_SuspendFacts;
            if (fn->has(Function::ActorFact::PipelinedMaySuspend)) fnEntry.flags |= kIRFunctionEntryFlag_MaySuspend;
            if (fn->has(Function::ActorFact::PipelinedMaySuspendInActor))
                fnEntry.flags |= kIRFunctionEntryFlag_MaySuspendInActor;
            if (fn->has(Function::ActorFact::InertForActors)) fnEntry.flags |= kIRFunctionEntryFlag_InertForActors;
        }
        fnEntry.frameNumRegisters = static_cast<uint32_t>(fn->frameNumRegisters);
        fnEntry.stackSize = static_cast<uint32_t>(fn->stackSize);
        if (fn->clobberMaskComputed) {
            fnEntry.flags |= kIRFunctionEntryFlag_ClobberComputed;
            const uint64_t words[2] = {fn->clobberMask.lo, fn->clobberMask.hi};
            for (int w = 0; w < 4; ++w)
                fnEntry.clobberMask[w] = static_cast<uint32_t>(words[w / 2] >> (32 * (w % 2)));
        }
        fnEntry.blockCount = static_cast<uint32_t>(fn->blocks.size());
        fnEntry.paramVRegCount = static_cast<uint32_t>(fn->paramVirtRegs.size());
        fnEntry.hiddenRetPtrVReg = vregPack(fn->hiddenRetPtrVReg);
        fnEntry.aggRetSlotVReg = vregPack(fn->aggRetSlotVReg);
        fnEntry.spawnStackKB = static_cast<uint32_t>(fn->spawnStackKB);
        if (fn->spawnedAtDefault) fnEntry.flags |= kIRFunctionEntryFlag_SpawnedAtDefault;
        fnEntry.moduleStringId = fn->module.empty() ? 0 : addString(fn->module);
        funcIndex[fi].moduleStringId = fnEntry.moduleStringId;
        PMOD_LOG("  Function: '" << fn->name.c_str()
                 << "' module='" << (fn->module.empty() ? "(none)" : fn->module.c_str()) << "'");
        append(buffer, fnEntry);

        // Write params
        for (const auto& [pname, ptype] : fn->params) {
            ParamEntry pe;
            pe.nameStringId = getStringId(pname);
            pe.typeId = getTypeId(ptype);
            append(buffer, pe);
        }

        // Write paramVirtRegs
        for (VReg vreg : fn->paramVirtRegs) {
            append(buffer, vregPack(vreg));
        }

        // Write each block
        for (const auto& block : fn->blocks) {
            // Serialize all instructions into a temp buffer first to get sizes
            std::vector<uint8_t> instrBytes;
            {
                static compile_timing::Probe probe("writeIR.blockInstructions(per block)");
                compile_timing::ProbeScope scope(probe);
                for (const auto& instr : block->instructions) {
                    serializeInstruction(instr, instrBytes, getStrId, getTypId, getBlkIdx);
                }
            }

            IRBlockEntry blkEntry;
            blkEntry.labelStringId = getStringId(block->label);
            blkEntry.instructionCount = static_cast<uint32_t>(block->instructions.size());
            blkEntry.successorCount = static_cast<uint16_t>(block->successors.size());
            blkEntry.predecessorCount = static_cast<uint16_t>(block->predecessors.size());
            blkEntry.instructionBytes = static_cast<uint32_t>(instrBytes.size());
            blkEntry.alignLoopHeader = block->alignLoopHeader ? 1u : 0u;
            blkEntry.alignLoopMultiExit = block->alignLoopMultiExit ? 1u : 0u;
            blkEntry.alignJumpTarget = block->alignJumpTarget ? 1u : 0u;
            blkEntry.pad_[0] = 0;
            blkEntry.alignLoopId = block->alignLoopId;
            append(buffer, blkEntry);

            // Write serialized instruction bytes
            buffer.insert(buffer.end(), instrBytes.begin(), instrBytes.end());

            // Write successor block indices
            for (BasicBlock* succ : block->successors) {
                uint32_t idx = getBlkIdx(succ);
                append(buffer, idx);
            }

            // Write predecessor block indices
            for (BasicBlock* pred : block->predecessors) {
                uint32_t idx = getBlkIdx(pred);
                append(buffer, idx);
            }
        }

        // ASM_BLOCK payloads. Written per-function
        // inline right after the block table -- no cross-function
        // sharing, so no top-level pmod section. Each payload
        // carries the input/output/clobber masks + vreg-phys pairs
        // + the inner EncoderInstruction list. Payload i in the
        // wire corresponds to fn->asmBlockPayloads[i] at read time,
        // which matches the asmBlockPayloadIdx already serialized
        // into each ASM_BLOCK instruction via ENC_ASM_BLOCK.
        uint32_t payloadCount = static_cast<uint32_t>(fn->asmBlockPayloads.size());
        PMOD_LOG("  ASM payloads: fn='" << fn->name.c_str() << "' count=" << payloadCount);
        append(buffer, payloadCount);
        for (const auto& payload : fn->asmBlockPayloads) {
            std::vector<uint8_t> payloadBytes;
            serializeAsmBlockPayload(payload, payloadBytes);
            uint32_t sz = static_cast<uint32_t>(payloadBytes.size());
            append(buffer, sz);
            buffer.insert(buffer.end(), payloadBytes.begin(), payloadBytes.end());
        }
        // The suspend points, after the ASM payloads: per point its id and the (frame offset, type)
        // of each slot live there. What a body's frame destructor is built from
        // (IRGen::synthesizeFrameDestructors), so it travels with the body: a suspendable body served
        // to another compile without it got no destructor there, and a module's .actor.pmod held
        // umap.set$actor's __frame_dtor_ or not by whether that compile had built the body itself.
        const uint32_t pointCount = static_cast<uint32_t>(fn->suspendPoints.size());
        append(buffer, pointCount);
        for (const auto& pt : fn->suspendPoints) {
            append(buffer, pt.suspendId);
            append(buffer, static_cast<uint32_t>(pt.liveSlots.size()));
            for (const auto& slot : pt.liveSlots) {
                append(buffer, slot.stackOffset);
                append(buffer, getTypId(slot.type));
            }
        }
        funcIndex[fi].size = static_cast<uint32_t>(buffer.size() - sectionStart) - funcIndex[fi].offset;
    }

    // Back-patch the reserved index now that all offsets/sizes are known.
    std::memcpy(buffer.data() + indexStart, funcIndex.data(),
                funcIndex.size() * sizeof(IRFuncIndexEntry));
}

// Build the complete pmod image (header + section table + all sections) into
// `image`. Split out of write() so the same image can go to disk (write) or be
// returned in-memory (writeToBuffer -- the interface-only publish; with no IR
// set, the backend sections are naturally empty, yielding interface-only bytes).
// One probe per section writer: a payload build runs all of them for a single function.
static compile_timing::Probe& sectionProbe(SectionType t) {
    static compile_timing::Probe probes[] = {
        compile_timing::Probe("writer.section.0(unused)"),
        compile_timing::Probe("writer.section.INTERFACE_STRINGS"),
        compile_timing::Probe("writer.section.INTERFACE_TYPES"),
        compile_timing::Probe("writer.section.INTERFACE"),
        compile_timing::Probe("writer.section.DEPENDENCIES"),
        compile_timing::Probe("writer.section.AST"),
        compile_timing::Probe("writer.section.TEMPLATES"),
        compile_timing::Probe("writer.section.INTERNAL_STRINGS"),
        compile_timing::Probe("writer.section.INTERNAL_TYPES"),
        compile_timing::Probe("writer.section.INTERNAL_META"),
        compile_timing::Probe("writer.section.TEMPLATE_GLOBALS"),
        compile_timing::Probe("writer.section.RODATA"),
        compile_timing::Probe("writer.section.DATA"),
        compile_timing::Probe("writer.section.BSS"),
        compile_timing::Probe("writer.section.IR"),
        compile_timing::Probe("writer.section.DEBUG"),
        compile_timing::Probe("writer.section.FUNCTION_FACTS"),
        compile_timing::Probe("writer.section.STATIC_LIBRARY"),
        compile_timing::Probe("writer.section.ACTOR_CHARGING"),
        compile_timing::Probe("writer.section.BORROW_FACTS"),
        compile_timing::Probe("writer.section.INTERNAL_BORROW_FACTS"),
        compile_timing::Probe("writer.section.STACK_FACTS"),
        compile_timing::Probe("writer.section.BUILD_SETTINGS"),
    };
    static_assert(sizeof(probes) / sizeof(probes[0]) == SECTION_TYPE_END,
                  "sectionProbe: one probe per SectionType");
    return probes[t];
}

bool ModuleWriter::buildImage(std::vector<uint8_t>& image) {
    PROFILE("ModuleWriter::buildImage");
    static compile_timing::Probe probeImage("writer.buildImage");
    compile_timing::ProbeScope scopeImage(probeImage);

    // Everything interned up to here (export populate + the recursive addType closure) is the INTERFACE
    // partition. Flip so collectInternals + the content sections' AST-blob serialization (e.g. global
    // initNode) land in the INTERNAL partition.
    beginInternalPhase();
    {
        PROFILE("Writer::collectInternals");
        static compile_timing::Probe probe("writer.collectInternals");
        compile_timing::ProbeScope scope(probe);
        collectInternals();
    }
    // Sort the internal string partition so its ids are build-order-independent BEFORE any
    // content section (written by assembleImage below) bakes them in via getStringId.
    {
        static compile_timing::Probe probe("writer.canonicalizeInternalStrings");
        compile_timing::ProbeScope scope(probe);
        canonicalizeInternalStrings();
    }

    // Full module image: content sections first (they register strings/types via AST-blob serialization),
    // then the symbol tables (registration now final, split interface/internal). assembleImage does the
    // framing, interfaceHash and header patch.
    return assembleImage(image, {
        {SECTION_INTERFACE,         [this](std::vector<uint8_t>& b){ writeInterface(b); }},
        {SECTION_FUNCTION_FACTS,    [this](std::vector<uint8_t>& b){ writeFunctionFacts(b); }},
        {SECTION_STACK_FACTS,       [this](std::vector<uint8_t>& b){ writeStackFacts(b); }},
        {SECTION_BORROW_FACTS,      [this](std::vector<uint8_t>& b){ writeBorrowFacts(exportedFunctions_, b); }},
        {SECTION_INTERNAL_BORROW_FACTS, [this](std::vector<uint8_t>& b){ writeBorrowFacts(internalFunctions_, b); }},
        {SECTION_STATIC_LIBRARY,    [this](std::vector<uint8_t>& b){
            if (staticLibrary_) writeAotLibraryManifest(*staticLibrary_, b); }},
        {SECTION_ACTOR_CHARGING,    [this](std::vector<uint8_t>& b){
            if (chargingRecord_) writeChargingRecord(*chargingRecord_, b); }},
        {SECTION_BUILD_SETTINGS,    [this](std::vector<uint8_t>& b){
            b.insert(b.end(), buildSettings_.begin(), buildSettings_.end()); }},
        {SECTION_RODATA,            [this](std::vector<uint8_t>& b){ writeRodata(b); }},
        {SECTION_DATA,              [this](std::vector<uint8_t>& b){ writeData(b); }},
        {SECTION_IR,                [this](std::vector<uint8_t>& b){ writeIR(b); }},
        {SECTION_INTERNAL_META,     [this](std::vector<uint8_t>& b){ writeInternalMeta(b); }},
        {SECTION_TEMPLATE_GLOBALS,  [this](std::vector<uint8_t>& b){ writeTemplateGlobals(b); }},
        {SECTION_AST,               [this](std::vector<uint8_t>& b){ writeASTSection(b); }},
        {SECTION_TEMPLATES,         [this](std::vector<uint8_t>& b){ writeTemplatesSection(b); }},
        {SECTION_INTERFACE_STRINGS, [this](std::vector<uint8_t>& b){ writeStringTable(b); }},
        {SECTION_INTERNAL_STRINGS,  [this](std::vector<uint8_t>& b){ writeInternalStringTable(b); }},
        {SECTION_DEPENDENCIES,      [this](std::vector<uint8_t>& b){ writeDependencies(b); }},
        {SECTION_INTERFACE_TYPES,   [this](std::vector<uint8_t>& b){ writeTypeTable(b); }},
        {SECTION_INTERNAL_TYPES,    [this](std::vector<uint8_t>& b){ writeInternalTypeTable(b); }},
    });
}

bool ModuleWriter::assembleImage(std::vector<uint8_t>& image,
        std::initializer_list<std::pair<SectionType, SectionFn>> sectionList) {
    PROFILE("ModuleWriter::assembleImage");

    // Single-image build. Each writer appends straight into `image`; we record (type, offset, size) per
    // non-empty section in `sections` as we go and patch the header + section table into the bytes
    // reserved at the front when everything's written. Saves per-section vector allocations + a second
    // concat pass.
    //
    // Pmod format detail: the section table holds exactly `sectionCount` entries (header.sectionCount),
    // but each entry carries its own offset, so sections can live anywhere in the file — including past a
    // gap. We pessimistically reserve space for kMaxSections entries at the front of `image` so content
    // writes start at a known fixed offset (kContentStart) regardless of how many sections actually end up
    // non-empty. Unused entry slots between sections.size() and kMaxSections are never read by the loader
    // (it stops at sectionCount). Derived from the SectionType enum, so new sections are tracked
    // automatically; reserving more only shifts kContentStart, and the reader is offset-indexed.
    constexpr uint32_t kMaxSections   = SECTION_TYPE_END - 1;
    constexpr size_t   kHeaderSize    = sizeof(PmodHeader);
    constexpr size_t   kTableMaxBytes = kMaxSections * sizeof(SectionEntry);
    constexpr size_t   kContentStart  = kHeaderSize + kTableMaxBytes;

    {
        static compile_timing::Probe probe("writer.reserveImage");
        compile_timing::ProbeScope scope(probe);
        image.clear();
        // A PMOD headed to disk is typically ~192 KB, so it gets one allocation up front. A buffer
        // build (a spec payload, an interface publish) is ~5 KB and shrinks to fit afterwards;
        // reserving 192 KB for each of those measured 830 MB of allocation in one warm compile,
        // every block too big for the heap's fast path.
        if (writingPmod_) image.reserve(192 * 1024);
        image.resize(kContentStart);  // header + section table placeholders
    }

    std::vector<SectionEntry> sections;
    sections.reserve(kMaxSections);

    for (const auto& [type, writerFn] : sectionList) {
        size_t startOffset = image.size();
        {
            compile_timing::ProbeScope scope(sectionProbe(type));
            writerFn(image);
        }
        if (!error_.empty()) return false;
        size_t endOffset = image.size();
        if (endOffset > startOffset) {
            SectionEntry se;
            se.type   = type;
            se.offset = static_cast<uint32_t>(startOffset);
            se.size   = static_cast<uint32_t>(endOffset - startOffset);
            se.flags  = 0;
            sections.push_back(se);
        }
    }

    if (sections.size() > kMaxSections) {
        error_ = "ModuleWriter: emitted more than kMaxSections sections";
        return false;
    }

    // Interface hash: FNV-1a over the INTERFACE partitions a dependent's
    // front-end observes -- INTERFACE_STRINGS + INTERFACE + INTERFACE_TYPES + AST +
    // TEMPLATES + DATA (an exported const's value is folded into dependents' code).
    // Including the interface strings makes it SAFE: names in
    // INTERFACE/TYPES are string *IDs*, so a rename would leave the ID stable while
    // the content changes -- hashing the string bytes catches it (an under-sensitive
    // hash = miscompile). Excludes the INTERNAL string/type partitions, IR, RODATA
    // and the DEPENDENCIES section (all implementation), so a pure body edit -- even
    // one that adds an internal string or internal-only type -- leaves the hash
    // unchanged and dependents don't re-stale. This is also what makes the
    // interface byte-identical (hash included) whether or not the IR is present,
    // which the early-interface publish relies on.
    //
    // Each dependency's INTERFACE hash is folded in after the sections, in the records'
    // (name) order. A generic's body is interface, and a dependent compiles copies of it --
    // and of what that body calls, from modules the dependent never imports. Its pmod
    // records only its direct imports, so without the fold a generic two imports away could
    // change and leave it fresh with the old copy: c imports b imports a, b's generic calls
    // a's, c's code instantiates both; a changes, b is rebuilt with an unchanged interface
    // hash, and c keeps a's old body. With it, a's interface change changes b's
    // hash and re-stales c. A dependency's body edit leaves its interface hash, and so this
    // one, unchanged. The records are the same in the interface-only publish and the pmod.
    uint64_t interfaceHash = 1469598103934665603ULL;  // FNV-1a offset basis
    uint64_t factsHash = 0;   // stays 0 when the module has no SECTION_FUNCTION_FACTS
    {
        static compile_timing::Probe probe("writer.hashSections");
        compile_timing::ProbeScope scope(probe);
        auto foldInto = [&](uint64_t& h, const SectionEntry& se) {
            const uint8_t* p = image.data() + se.offset;
            for (uint32_t i = 0; i < se.size; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
        };
        // `--flag recompile-reason`: each hashed section's size and own hash, so an interface
        // hash that differs between the front-end publish and the final pmod names the section.
        static const bool perSection = kRecompileReason.asBool();
        for (const auto& se : sections) {
            if (se.type == SECTION_FUNCTION_FACTS) {
                factsHash = 1469598103934665603ULL;
                foldInto(factsHash, se);
            }
            switch (se.type) {
                // DATA too: a dependent folds an exported const's value into its own code
                // (fold-const-global-import, read from this segment), so a changed value must
                // re-stale it -- left out, math's image would keep math_data's old coefficients. It is
                // in the interface-only publish as well, so both hash alike.
                case SECTION_INTERFACE_STRINGS: case SECTION_INTERFACE:
                case SECTION_INTERFACE_TYPES:   case SECTION_AST:
                case SECTION_TEMPLATES:         case SECTION_BORROW_FACTS:
                case SECTION_DATA:
                    foldInto(interfaceHash, se);
                    if (perSection) {
                        uint64_t own = 1469598103934665603ULL;
                        foldInto(own, se);
                        // fe = the front-end publish (no IR); pmod = the final pmod; spec = a
                        // spec-body serialization.
                        const char* what = writingPmod_ ? "pmod" : (ir_ ? "spec" : "fe");
                        std::fprintf(stderr, "[iface-section] %s %s section=%u size=%u hash=%llu\n",
                            moduleName_.c_str(), what, se.type, se.size, (unsigned long long)own);
                        static const std::string dumpModule = kIfaceDump.asStr();
                        if (!dumpModule.empty() && dumpModule == moduleName_.c_str()
                            && (writingPmod_ || !ir_)) {
                            std::string path = "trace/iface_" + dumpModule + "_" + what + "_s"
                                + std::to_string(se.type) + ".bin";
                            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                                std::fwrite(image.data() + se.offset, 1, se.size, f);
                                std::fclose(f);
                            }
                        }
                    }
                    break;
                default: break;
            }
        }
        for (const auto& dep : dependencies_) {
            for (int b = 0; b < 8; ++b) {
                interfaceHash ^= (dep.interfaceHash >> (8 * b)) & 0xFF;
                interfaceHash *= 1099511628211ULL;
            }
        }
    }

    // Patch the header + section table into the bytes reserved at the front.
    // The kTableMaxBytes - sections.size() * sizeof(SectionEntry) bytes of
    // garbage between the populated entries and kContentStart are never read
    // by the loader (it reads exactly sectionCount entries).
    {
        PROFILE("Writer::patchHeader");
        // moduleName_ was interned in the INTERFACE partition by setModuleName, so this is a stable
        // lookup regardless of the phase flip.
        uint32_t moduleNameId = getStringId(moduleName_);
        PmodHeader header = {};
        std::memcpy(header.magic, PMOD_MAGIC, 4);
        header.majorVersion = PMOD_VERSION_MAJOR;
        header.minorVersion = PMOD_VERSION_MINOR;
        header.flags = flags_;
        header.sourceHash = sourceHash_;
        header.compilerHash = getCompilerHash();
        header.interfaceHash = interfaceHash;
        header.factsHash = factsHash;
        header.settingsHash = buildSettings_.empty() ? 0 : buildSettingsHash(buildSettings_);
        writtenFacts_.hash = factsHash;
        header.moduleNameStringId = moduleNameId;
        header.sectionCount = static_cast<uint32_t>(sections.size());
        std::memcpy(image.data(), &header, sizeof(header));
        std::memcpy(image.data() + kHeaderSize, sections.data(),
                    sections.size() * sizeof(SectionEntry));
    }

    return true;
}

// The pmods write() published in this process, each with the mtime its rename left. Never
// destroyed, like the byte cache: compiles on other threads may still be asking at exit.
struct PublishedPmods {
    std::mutex mu;
    std::unordered_map<std::string, std::filesystem::file_time_type> written;
};

static PublishedPmods& publishedPmods() {
    static PublishedPmods* published = new PublishedPmods();
    return *published;
}

static void notePublished(const std::filesystem::path& path) {
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) return;   // unrecorded = not reused under force-recompile, which only recompiles it
    PublishedPmods& published = publishedPmods();
    std::lock_guard<std::mutex> lk(published.mu);
    published.written[path.string()] = mtime;
}

bool ModuleWriter::publishedByThisProcess(const std::string& path) {
    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    PublishedPmods& published = publishedPmods();
    std::lock_guard<std::mutex> lk(published.mu);
    auto it = published.written.find(path);
    return it != published.written.end() && it->second == mtime;
}

// Full pmod -> disk, then seed the byte cache with the fresh bytes so the
// immediate post-compile loadModule for this pmod hits the cache and skips the
// disk read entirely.
bool ModuleWriter::write(const std::string& path) {
    PROFILE("ModuleWriter::write");
    PMOD_LOG("=== ModuleWriter::write() to " << path << " ===");

    std::vector<uint8_t> image;
    writingPmod_ = true;
    buildSettings_ = currentBuildSettings();
    bool built = buildImage(image);
    buildSettings_.clear();
    writingPmod_ = false;
    if (!built) return false;

    // A process that recorded a verifier finding publishes nothing to disk. Under a shared
    // recompile epoch (ModuleLoader::isPmodFresh) a later process would load this module and
    // report clean; left unpublished, it recompiles and reports again. The in-memory cache is
    // still primed, so this process's own consumers are unaffected.
    if (phorm_verify::anyFindings()) {
        std::fprintf(stderr, "[VERIFY-CACHE] not publishing %s: this process recorded a finding\n",
                     path.c_str());
        ModuleReader::primePmodCache(path, std::move(image));
        return true;
    }

    // ATOMIC PUBLISH: fill a private temp, then RENAME it over the target.
    //
    // A straight `ofstream(path)` truncates the existing pmod and then fills it,
    // so the file is INVALID for the whole write. Any process that dies in that
    // window -- and a compiler crash during a mass recompile is exactly when it
    // happens -- leaves a torn pmod on disk for the next run to consume. That is
    // self-perpetuating: one crash corrupts the cache, and the
    // corrupt cache causes the next crash. The reader rejects a plainly TRUNCATED
    // file (magic + minimum-size checks) and recompiles, but a tear that still
    // carries a valid header is read as real data, which is how string CONTENT
    // ends up dereferenced as a pointer.
    //
    // A rename is atomic, so a reader sees the whole old file or the whole new
    // one and never a partial. The temp carries the pid so two processes
    // compiling the same module cannot share one: they write separate temps and
    // whichever renames last wins, with a COMPLETE file either way.
    std::filesystem::path finalPath(path);
    std::filesystem::path tmpPath = finalPath;
#ifdef _WIN32
    tmpPath += "." + std::to_string(_getpid()) + ".tmp";
#else
    tmpPath += "." + std::to_string(getpid()) + ".tmp";
#endif

    {
        PROFILE("Writer::diskWrite");
        std::ofstream file(tmpPath, std::ios::binary);
        if (!file) {
            error_ = "Failed to open file for writing: " + tmpPath.string();
            return false;
        }
        file.write(reinterpret_cast<const char*>(image.data()), image.size());
        file.close();   // flush BEFORE the rename, or the rename can publish a short file
        if (!file) {
            error_ = "Failed to write module file: " + tmpPath.string();
            std::error_code rmEc;
            std::filesystem::remove(tmpPath, rmEc);
            return false;
        }
    }

    {
        PROFILE("Writer::publish");
        // publishPmodFile replaces the old image even while another compiler is reading it
        // (pmod_file.h); a plain rename is refused then, "Access is denied".
        std::string why;
        if (!publishPmodFile(tmpPath, finalPath, why)) {
            // Whose handle refused it: the target or the fresh temp held without delete
            // sharing (a scanner, or a reader that did not open through PmodReadFile).
            const std::string targetHolders = describeFileHolders(finalPath.string());
            const std::string tmpHolders = describeFileHolders(tmpPath.string());
            error_ = "Failed to publish module file " + path + ": " + why +
                     (targetHolders.empty() ? "" : "; the target is " + targetHolders) +
                     (tmpHolders.empty() ? "" : "; the temp is " + tmpHolders);
            std::error_code rmEc;
            std::filesystem::remove(tmpPath, rmEc);
            return false;
        }
        notePublished(finalPath);
    }
    { PROFILE("Writer::primeCache");
      ModuleReader::primePmodCache(path, std::move(image)); }

    PMOD_LOG("=== Write complete ===");
    return true;
}

// Build the image into a caller buffer -- no disk, no cache. Called after
// populateModuleWriter WITHOUT setIR, so the backend sections are empty and the
// result is interface-only bytes a dependent can loadInterface via openFromBuffer
// (the early-interface publish). If setIR were called it would produce the
// full pmod bytes too, but the publish path deliberately omits it.
//
// The result is returned TIGHT. Both callers keep it for the life of the process
// in the module store (the published interface, and every spec body -- one per
// cross-module specialization), while assembleImage's up-front reservation is
// sized for a whole pmod headed to disk. Keeping that reservation costs 192 KB per
// spec body: in one measured import set, 1,809 bodies using 6 MB held 339 MB, half
// the process's private bytes.
bool ModuleWriter::writeToBuffer(std::vector<uint8_t>& out) {
    PROFILE("ModuleWriter::writeToBuffer");
    if (!buildImage(out)) { return false; }
    static compile_timing::Probe probe("writer.shrinkToFit");
    compile_timing::ProbeScope scope(probe);
    out.shrink_to_fit();
    return true;
}

