// ============================================================================
// macro_intrinsics.cpp -- JIT-callable C implementations of the macro
// system's reflection / construction intrinsics. See macro_intrinsics.h
// for the prose rationale ; in short : these are the single source of
// truth for the `_decl_*` / `_type_*` / `compile_error` / `gensym`
// surface, both the interpreter (via thin Interpreter::intrinsic_*
// wrappers in interpreter_intrinsics.cpp) and the JIT (via
// the intrinsic_natives table) dispatch into the symbols
// defined here.
//
// File-scope helpers (`reflectDeclFromHandle`, `reflectTypeFromHandle`,
// `asFunctionDecl`, etc.) are static: the shims are their only callers,
// and keeping them static keeps the public surface (the extern "C" shims
// in the header) minimal.
//
// The comptime globals (`g_comptimeSyntaxArena`, `g_comptimeDiag`,
// `g_comptimeCtx`) are owned and set up by TypeChecker around
// comptime evaluation -- so by the time a shim runs they're always
// populated. Each helper asserts on null and routes the failure through
// the comptime diagnostic stream.

#include <transphorm/macro_intrinsics.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/comptime_arena.h>
#include <transphorm/diagnostic.h>
#include <transphorm/ir_core.h>   // CompileContext (g_comptimeCtx->types / ->callables)
#include <transphorm/ISymbol.h>
#include <transphorm/macro_debug.h>   // MACRO_LOG
#include <transphorm/module_loader.h>
#include <transphorm/parser.h>
#include <transphorm/Strng.h>
#include <transphorm/type_registry.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Comptime globals (g_comptimeSyntaxArena / g_comptimeDiag /
// g_comptimeCtx) are declared `extern thread_local` in
// comptime_arena.h (included above). TypeChecker sets and clears them
// around the comptime eval loop, so by the time a shim runs they're
// always populated.

// ----------------------------------------------------------------------------
// File-scope helpers : Syntax-handle unwrappers + decl-kind narrowers.
// Each emits a comptime diagnostic on failure and returns nullptr. The
// shims short-circuit (return -1 / "" / 0) on a null result, leaving the
// per-handler diagnostic as the final word.
// ----------------------------------------------------------------------------

static SyntaxArena& comptimeArenaOrThrow() {
    if (!g_comptimeSyntaxArena) {
        throw std::runtime_error(
            "macro intrinsic invoked with no comptime SyntaxArena active "
            "(internal compiler error)");
    }
    return *g_comptimeSyntaxArena;
}

// Where a diagnostic raised during a macro's evaluation is reported. An intrinsic, or a
// handler's compile_error, has no location of its own: the error is the use site's (the
// #graft, the sigil literal). Without it the message names no line at all.
static SourceLocation atUseSite(const SourceLocation& loc) {
    return loc.startLine == 0 && g_comptimeUseSite.startLine > 0 ? g_comptimeUseSite : loc;
}

// Reports a macro-intrinsic failure on the comptime diagnostic sink. The caller
// then returns its failure value, so a failure with no sink to explain it would
// be a bare sentinel: that throws instead.
static void macroError(const Strng& msg, SourceLocation loc) {
    if (!g_comptimeDiag)
        throw std::runtime_error(std::string("macro intrinsic failed with no comptime "
                                             "diagnostic sink active: ") + msg.c_str());
    g_comptimeDiag->error(msg, atUseSite(loc), "");
}

static Node* reflectDeclFromHandle(int64_t rawHandle, const char* what) {
    if (!g_comptimeSyntaxArena) {
        macroError(Strng(what) + ": comptime arena not initialized", {});
        return nullptr;
    }
    int handle = static_cast<int>(rawHandle);
    if (handle < 0) {
        macroError(Strng(what) + ": invalid Syntax handle (negative)", {});
        return nullptr;
    }
    Node* node = g_comptimeSyntaxArena->lookup(handle);
    if (!node) {
        macroError(Strng(what) + ": Syntax handle did not resolve in the arena", {});
        return nullptr;
    }
    return node;
}

static TypeInfo::ConstPointer reflectTypeFromHandle(int64_t rawHandle,
                                                     const char* what) {
    Node* node = reflectDeclFromHandle(rawHandle, what);
    if (!node) return nullptr;
    if (node->kind != NodeKind::TYPE_REF) {
        macroError(Strng(what) + ": expected a Syntax wrapping a TYPE_REF (parsed type); got a different node kind", {});
        return nullptr;
    }
    if (!node->typeRef.type) {
        macroError(Strng(what) + ": TYPE_REF carries a null type", {});
        return nullptr;
    }
    return node->typeRef.type;
}

static const FunctionDeclData* asFunctionDecl(Node* n, const char* what) {
    if (n && n->kind == NodeKind::FUNCTION_DECL) return &*n->functionDecl;
    macroError(Strng(what) + ": expected a FUNCTION_DECL Syntax handle", {});
    return nullptr;
}

static const StructDeclData* asStructDecl(Node* n, const char* what) {
    if (n && n->kind == NodeKind::STRUCT_DECL) return &*n->structDecl;
    macroError(Strng(what) + ": expected a STRUCT_DECL Syntax handle", {});
    return nullptr;
}

static const EnumDeclData* asEnumDecl(Node* n, const char* what) {
    if (n && n->kind == NodeKind::ENUM_DECL) return &*n->enumDecl;
    macroError(Strng(what) + ": expected an ENUM_DECL Syntax handle", {});
    return nullptr;
}

static const std::vector<ISymbol>* getTypeParams(Node* n) {
    if (!n) return nullptr;
    switch (n->kind) {
    case NodeKind::FUNCTION_DECL: return &n->functionDecl->typeParams;
    case NodeKind::STRUCT_DECL:   return &n->structDecl->typeParams;
    case NodeKind::ENUM_DECL:     return &n->enumDecl->typeParams;
    default: return nullptr;
    }
}

// ============================================================================
// extern "C" shims -- the JIT calls these directly via dispatch-table
// entries from the intrinsic_natives table. The
// interpreter calls them via thin Interpreter::intrinsic_* wrappers in
// interpreter_intrinsics.cpp. ONE body per intrinsic.
// ============================================================================

extern "C" int64_t phorm_decl_kind(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_kind");
    return n ? static_cast<int64_t>(n->kind) : -1;
}

extern "C" int64_t phorm_decl_name(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_name");
    const char* s = "";
    if (n) {
        switch (n->kind) {
        case NodeKind::FUNCTION_DECL: s = n->functionDecl->name.c_str(); break;
        case NodeKind::STRUCT_DECL:   s = n->structDecl->name.c_str();   break;
        case NodeKind::ENUM_DECL:     s = n->enumDecl->name.c_str();     break;
        case NodeKind::VAR_DECL:      s = n->varDecl.name.c_str();      break;
        case NodeKind::FIELD_DECL:    s = n->fieldDecl.name.c_str();    break;
        default:
            macroError("_decl_name: node kind has no name field", {});
            break;
        }
    }
    return reinterpret_cast<int64_t>(s);
}

extern "C" int64_t phorm_decl_rename(int64_t rawHandle, const char* newName) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_rename");
    if (!n) return -1;
    if (!newName || !*newName) {
        macroError("_decl_rename: empty new name", {});
        return -1;
    }
    if (n->kind == NodeKind::FUNCTION_DECL && g_comptimeCtx) {
        ISymbol origName = n->functionDecl->name;
        auto& types = g_comptimeCtx->types;
        // A same-named type visible where the declaration lives (the unit comptime runs in);
        // several visible definitions still mean one exists.
        std::vector<ISymbol> ambiguous;
        auto existingType = types.resolveIn(
            origName, g_comptimeCtx->visibleModules(g_comptimeCtx->compileUnit), &ambiguous);
        if ((existingType && existingType->module != sym::BUILTIN) || !ambiguous.empty()) {
            macroError(Strng("_decl_rename: refusing to rename '") +
                           Strng(origName.c_str()) +
                           "': a type with the same name exists, so this "
                           "function is a constructor; renaming would orphan "
                           "the constructor binding. Emit a sibling wrapper "
                           "function instead of renaming the constructor.",
                       n->getLocation());
            return -1;
        }
    }
    auto cloned = n->clone();
    ISymbol nm = ISymbol::intern(newName, std::strlen(newName));
    switch (cloned->kind) {
    case NodeKind::FUNCTION_DECL: cloned->functionDecl->name = nm; break;
    case NodeKind::STRUCT_DECL:   cloned->structDecl->name   = nm; break;
    case NodeKind::ENUM_DECL:     cloned->enumDecl->name     = nm; break;
    case NodeKind::VAR_DECL:      cloned->varDecl.name      = nm; break;
    case NodeKind::FIELD_DECL:    cloned->fieldDecl.name    = nm; break;
    default:
        macroError("_decl_rename: node kind has no name field", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(std::move(cloned)));
}

extern "C" int64_t phorm_decl_param_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_param_count");
    auto* fn = asFunctionDecl(n, "_decl_param_count");
    return fn ? static_cast<int64_t>(fn->paramNames.size()) : 0;
}

extern "C" int64_t phorm_decl_param_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_param_name");
    auto* fn = asFunctionDecl(n, "_decl_param_name");
    if (!fn || i >= fn->paramNames.size()) {
        if (fn) macroError("_decl_param_name: param index out of range", {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>(fn->paramNames[i].c_str());
}

extern "C" int64_t phorm_decl_param_type(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_param_type");
    auto* fn = asFunctionDecl(n, "_decl_param_type");
    if (!fn) return -1;
    if (!fn->type || fn->type->fields.types.size() < i + 2) {
        macroError("_decl_param_type: param index out of range or function signature unresolved", {});
        return -1;
    }
    auto t = fn->type->fields.types[i + 1];
    if (!t) return -1;
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(t)));
}

extern "C" int64_t phorm_decl_body_stmt_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_body_stmt_count");
    auto* fn = asFunctionDecl(n, "_decl_body_stmt_count");
    if (!fn || !fn->body) return 0;
    if (fn->body->kind != NodeKind::BLOCK) return 0;
    return static_cast<int64_t>(fn->body->block.statements.size());
}

extern "C" int64_t phorm_decl_body_stmt(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_body_stmt");
    auto* fn = asFunctionDecl(n, "_decl_body_stmt");
    if (!fn || !fn->body || fn->body->kind != NodeKind::BLOCK) return -1;
    if (i >= fn->body->block.statements.size()) {
        macroError("_decl_body_stmt: index out of range", {});
        return -1;
    }
    auto& stmt = fn->body->block.statements[i];
    if (!stmt) return -1;
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(stmt->clone()));
}

extern "C" int64_t phorm_decl_body(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_body");
    auto* fn = asFunctionDecl(n, "_decl_body");
    if (!fn) return -1;
    if (!fn->body) {
        macroError("_decl_body: function has no body (extern or forward decl?)", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(fn->body->clone()));
}

extern "C" int64_t phorm_decl_return_type(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_return_type");
    auto* fn = asFunctionDecl(n, "_decl_return_type");
    if (!fn) return -1;
    if (!fn->type || fn->type->fields.types.empty()) {
        macroError("_decl_return_type: function signature unresolved", {});
        return -1;
    }
    auto t = fn->type->fields.types[0];
    if (!t) return -1;
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(t)));
}

extern "C" int64_t phorm_decl_field_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_field_count");
    auto* s = asStructDecl(n, "_decl_field_count");
    return s ? static_cast<int64_t>(s->fieldDecls.size()) : 0;
}

extern "C" int64_t phorm_decl_field_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_field_name");
    auto* s = asStructDecl(n, "_decl_field_name");
    if (!s || i >= s->fieldDecls.size() || !s->fieldDecls[i]) {
        if (s) macroError("_decl_field_name: field index out of range", {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>(s->fieldDecls[i]->fieldDecl.name.c_str());
}

extern "C" int64_t phorm_decl_field_type(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_field_type");
    auto* s = asStructDecl(n, "_decl_field_type");
    if (!s || i >= s->fieldDecls.size() || !s->fieldDecls[i]) {
        if (s) macroError("_decl_field_type: field index out of range", {});
        return -1;
    }
    auto t = s->fieldDecls[i]->fieldDecl.typeInfo;
    if (!t) {
        macroError("_decl_field_type: field type unresolved (generic placeholder?)", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(t)));
}

extern "C" int64_t phorm_decl_variant_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_variant_count");
    auto* e = asEnumDecl(n, "_decl_variant_count");
    return e ? static_cast<int64_t>(e->variants.size()) : 0;
}

extern "C" int64_t phorm_decl_variant_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_variant_name");
    auto* e = asEnumDecl(n, "_decl_variant_name");
    if (!e || i >= e->variants.size()) {
        if (e) macroError("_decl_variant_name: variant index out of range", {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>(e->variants[i].name.c_str());
}

// A variant's payload type, or null for a variant with none: the parser gives that one
// `void` (TypeInfo::hasPayload's convention), never a null type.
TypeInfo::ConstPointer variantPayloadType(TypeInfo::ConstPointer t) {
    return t && t->name != sym::TYPE_VOID ? t : nullptr;
}

extern "C" int64_t phorm_decl_variant_has_payload(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_variant_has_payload");
    auto* e = asEnumDecl(n, "_decl_variant_has_payload");
    if (!e || i >= e->variants.size()) {
        if (e) macroError("_decl_variant_has_payload: variant index out of range", {});
        return 0;
    }
    return variantPayloadType(e->variants[i].payloadType) ? 1 : 0;
}

extern "C" int64_t phorm_decl_variant_payload_type(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_variant_payload_type");
    auto* e = asEnumDecl(n, "_decl_variant_payload_type");
    if (!e || i >= e->variants.size()) {
        if (e) macroError("_decl_variant_payload_type: variant index out of range", {});
        return -1;
    }
    auto t = variantPayloadType(e->variants[i].payloadType);
    if (!t) {
        macroError("_decl_variant_payload_type: variant has no payload (check _decl_variant_has_payload first)", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(t)));
}

extern "C" int64_t phorm_decl_type_param_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_type_param_count");
    auto* tp = getTypeParams(n);
    if (!tp) {
        if (n) macroError("_decl_type_param_count: decl kind has no type parameters", {});
        return 0;
    }
    return static_cast<int64_t>(tp->size());
}

extern "C" int64_t phorm_decl_type_param_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_type_param_name");
    auto* tp = getTypeParams(n);
    if (!tp || i >= tp->size()) {
        if (tp)
            macroError("_decl_type_param_name: index out of range", {});
        else if (n)
            macroError("_decl_type_param_name: decl kind has no type parameters", {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>((*tp)[i].c_str());
}

extern "C" int64_t phorm_decl_value_param_count(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_value_param_count");
    auto* fn = asFunctionDecl(n, "_decl_value_param_count");
    return fn ? static_cast<int64_t>(fn->valueParams.size()) : 0;
}

extern "C" int64_t phorm_decl_value_param_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_value_param_name");
    auto* fn = asFunctionDecl(n, "_decl_value_param_name");
    if (!fn || i >= fn->valueParams.size()) {
        if (fn) macroError("_decl_value_param_name: index out of range", {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>(fn->valueParams[i].c_str());
}

extern "C" int64_t phorm_decl_tag_type(int64_t rawHandle) {
    Node* n = reflectDeclFromHandle(rawHandle, "_decl_tag_type");
    auto* e = asEnumDecl(n, "_decl_tag_type");
    if (!e || !e->tagType) {
        if (e) macroError("_decl_tag_type: enum tag type unresolved", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(e->tagType)));
}

extern "C" int64_t phorm_type_kind(int64_t rawHandle) {
    auto t = reflectTypeFromHandle(rawHandle, "_type_kind");
    return t ? static_cast<int64_t>(t->kind) : -1;
}

extern "C" int64_t phorm_type_name(int64_t rawHandle) {
    auto t = reflectTypeFromHandle(rawHandle, "_type_name");
    return reinterpret_cast<int64_t>(t ? t->name.c_str() : "");
}

extern "C" int64_t phorm_type_field_count(int64_t rawHandle) {
    auto t = reflectTypeFromHandle(rawHandle, "_type_field_count");
    return t ? static_cast<int64_t>(t->fields.size()) : 0;
}

extern "C" int64_t phorm_type_field_name(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    auto t = reflectTypeFromHandle(rawHandle, "_type_field_name");
    if (!t) return reinterpret_cast<int64_t>("");
    if (i >= t->fields.size()) {
        macroError(Strng("_type_field_name: field index ") +
                       Strng(std::to_string(i).c_str()) +
                       " out of range (type has " +
                       std::to_string(t->fields.size()).c_str() + " fields)",
                   {});
        return reinterpret_cast<int64_t>("");
    }
    return reinterpret_cast<int64_t>(t->fields.names[i].c_str());
}

extern "C" int64_t phorm_type_field_type(int64_t rawHandle, int64_t idx) {
    size_t i = static_cast<size_t>(idx);
    auto t = reflectTypeFromHandle(rawHandle, "_type_field_type");
    if (!t) return -1;
    if (i >= t->fields.size()) {
        macroError(Strng("_type_field_type: field index ") +
                       Strng(std::to_string(i).c_str()) +
                       " out of range (type has " +
                       std::to_string(t->fields.size()).c_str() + " fields)",
                   {});
        return -1;
    }
    auto fieldType = t->fields.types[i];
    if (!fieldType) {
        macroError("_type_field_type: field has null type", {});
        return -1;
    }
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(fieldType)));
}

extern "C" int64_t phorm_compile_error(const char* msg) {
    // No comptimeArenaOrThrow check : compile_error just emits a
    // diagnostic, it doesn't touch the arena. Skipping the check
    // also lets this be a true extern "C" (no exceptions across
    // the language boundary).
    if (g_comptimeDiag) {
        g_comptimeDiag->error(Strng(msg ? msg : "compile_error: <null message>"), atUseSite({}), "");
    }
    // Sentinel handle : any negative value is invalid (arena handles are
    // non-negative indices). The use-site clone path bails on a negative
    // handle without emitting a second "handle did not resolve" message
    // -- the handler-emitted diag is the final word.
    return -1;
}

extern "C" int64_t phorm_gensym(const char* prefix) {
    auto& arena = comptimeArenaOrThrow();
    if (!prefix || !*prefix) prefix = "g";
    int id = arena.nextGensymId();
    std::string fresh;
    fresh.reserve(std::strlen(prefix) + 8);
    fresh.append(prefix);
    fresh.push_back('$');
    fresh.append(std::to_string(id));
    auto node = Node::makeIdentifier(ISymbol::intern(fresh.c_str()));
    return static_cast<int64_t>(arena.registerNode(std::move(node)));
}

// ============================================================================
// Syntax-literal construction : lift a runtime value into a LITERAL Node
// and register it in the comptime arena. The typed literals
// (int / float / bool) pull their TypeInfo via the same comptime
// CallableRegistry the rest of the macro substrate uses -- so no
// thread-local Interpreter pointer is needed.
// ============================================================================

extern "C" int64_t phorm_syn_int_lit(int64_t v) {
    char buf[32];
    int n = std::snprintf(buf, sizeof(buf), "%lld", (long long)v);
    ISymbol valueSym = ISymbol::intern(buf, static_cast<size_t>(n));
    auto intType = g_comptimeCtx
        ? g_comptimeCtx->types.builtins().t_int : nullptr;
    auto lit = Node::makeLiteral(valueSym, intType);
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(std::move(lit)));
}

extern "C" int64_t phorm_syn_str_lit(const char* cstr) {
    ISymbol valueSym = cstr ? ISymbol::intern(cstr) : ISymbol::intern("", 0);
    auto lit = Node::makeStringLiteral(valueSym);
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(std::move(lit)));
}

extern "C" int64_t phorm_syn_float_lit(int64_t rawBits) {
    double v = std::bit_cast<double>(rawBits);
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), "%.17g", v);
    ISymbol valueSym = ISymbol::intern(buf, static_cast<size_t>(n));
    auto fType = g_comptimeCtx
        ? g_comptimeCtx->types.builtins().t_double : nullptr;
    auto lit = Node::makeLiteral(valueSym, fType);
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(std::move(lit)));
}

extern "C" int64_t phorm_syn_bool_lit(int64_t v) {
    ISymbol valueSym = ISymbol::intern(v ? "true" : "false");
    auto boolType = g_comptimeCtx
        ? g_comptimeCtx->types.builtins().t_bool : nullptr;
    auto lit = Node::makeLiteral(valueSym, boolType);
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(std::move(lit)));
}

extern "C" int64_t phorm_syn_list_lit(const int64_t* buf, int64_t n) {
    auto& arena = comptimeArenaOrThrow();
    std::vector<int> handles;
    handles.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        handles.push_back(static_cast<int>(buf[i]));
    }
    return static_cast<int64_t>(arena.registerList(std::move(handles)));
}

extern "C" int64_t phorm_syn_str_list_lit(const char* const* buf, int64_t n) {
    auto& arena = comptimeArenaOrThrow();
    std::vector<int> handles;
    handles.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const char* cstr = buf[i];
        ISymbol valueSym = cstr ? ISymbol::intern(cstr) : ISymbol::intern("", 0);
        auto lit = Node::makeStringLiteral(valueSym);
        handles.push_back(arena.registerNode(std::move(lit)));
    }
    return static_cast<int64_t>(arena.registerList(std::move(handles)));
}

// ============================================================================
// Comptime context query
// ============================================================================

extern "C" int64_t phorm_expected_type() {
    // What a `const T` is given is a T: a handler that makes one in a variable has to write to it.
    auto t = TypeRegistry::withoutConst(g_comptimeExpectedType);
    if (!t) return -1;
    return static_cast<int64_t>(
        comptimeArenaOrThrow().registerNode(Node::makeTypeRef(t)));
}

extern "C" int64_t phorm_type_has_trait(int64_t rawHandle, const char* traitName) {
    auto t = reflectTypeFromHandle(rawHandle, "_type_has_trait");
    if (!t || !traitName) return 0;
    if (!g_comptimeCtx) {
        macroError("_type_has_trait: no comptime CallableRegistry", {});
        return 0;
    }
    try {
        return g_comptimeCtx->callables.typeHasTrait(
                   t, ISymbol::intern(traitName), g_comptimeCtx->visibleModules(g_comptimeCtx->compileUnit)) ? 1 : 0;
    } catch (const std::runtime_error& e) {
        macroError(Strng("_type_has_trait: ") + e.what(), {});
        return 0;
    }
}

extern "C" int64_t phorm_on_register_type(int64_t index) {
    if (!g_onRegisterTypes || index < 0 || static_cast<size_t>(index) >= g_onRegisterTypes->size()) {
        macroError("_on_register_type: only an #on_register body has registered types", {});
        return -1;
    }
    return static_cast<int64_t>(comptimeArenaOrThrow().registerNode(
        Node::makeTypeRef((*g_onRegisterTypes)[static_cast<size_t>(index)])));
}

// Only a type the registration binds: a trait of any other could be asked for before the
// registration that would give it is looked at (CallableRegistry::typeHasTrait).
extern "C" void phorm_type_add_trait(int64_t rawHandle, const char* traitName) {
    auto t = reflectTypeFromHandle(rawHandle, "#addTrait");
    if (!t || !traitName) return;
    const bool bound = g_onRegisterTypes &&
        std::find(g_onRegisterTypes->begin(), g_onRegisterTypes->end(), t) != g_onRegisterTypes->end();
    if (!bound) {
        macroError(Strng("#addTrait: '") + t->name.c_str() +
                   "' is not one of the types an #on_register is running for", {});
        return;
    }
    TypeRegistry& types = g_comptimeCtx->types;
    uint64_t bits = 0;
    const std::string refused = types.settableTraitBits(ISymbol::intern(traitName), bits);
    if (!refused.empty()) {
        macroError(Strng("#addTrait: ") + refused.c_str(), {});
        return;
    }
    types.addDerivedTraits(t, bits);
}

extern "C" int64_t phorm_syntax_is_valid(int64_t rawHandle) {
    return (rawHandle >= 0) ? 1 : 0;
}

// ============================================================================
// Macro template expansion : InstFill + the recursive walkers
// (resolveTypeExpr, expandChildList, fillHolesInPlace, resolveSpliceFill)
// that __syn_instantiate runs over a cloned quote template's AST.
// ============================================================================

// A fill resolved against the arena for one __syn_instantiate call.
// Either `single` holds the cloned Node (SPLICE_EXPR fill -- replaces
// one placeholder), or `isList` is set and `list` holds N cloned
// children (SPLICE_LIST_EXPR fill -- splices inline at a sequence-
// shaped position).
struct InstFill {
    std::unique_ptr<Node> single;
    std::vector<std::unique_ptr<Node>> list;
    bool isList = false;
};

// Forward declarations for mutual recursion : fillHolesInPlace dispatches
// to expandChildList for sequence positions, which in turn calls
// fillHolesInPlace on each child ; resolveSpliceFill re-enters Parser
// via parseToSyntaxHandle for `#` conversion modes.
static void fillHolesInPlace(std::unique_ptr<Node>& node,
                             const std::vector<InstFill>& fills);
static std::unique_ptr<Node> resolveSpliceFill(const SpliceExprData& splice,
                                               const std::vector<InstFill>& fills);
template <class ParseFn>
static int parseToSyntaxHandle(const char* src, const char* what,
                               ParseFn&& parseFn);
static std::unique_ptr<Node> parseSplicedStatement(Parser& p);

// Recursively resolve a quote-template type-expression
// (TYPE_REF leaf, SPLICE_EXPR splice, or TYPE_APPLY generic with
// possibly splice-bearing args) to a concrete TypeInfo*. Returns
// nullptr on failure (unresolved splice, wrong-shape fill, no
// comptime callables available, generic-specialization failure).
// Used by FIELD_DECL.typeExpr / VAR_DECL.typeExpr resolution.
static TypeInfo::ConstPointer resolveTypeExpr(Node* node,
                                               const std::vector<InstFill>& fills) {
    if (!node) return nullptr;
    if (node->kind == NodeKind::TYPE_REF) {
        return node->typeRef.type;
    }
    if (node->kind == NodeKind::SPLICE_EXPR
        && node->spliceExpr.slot >= 0) {
        auto resolved = resolveSpliceFill(node->spliceExpr, fills);
        if (resolved && resolved->kind == NodeKind::TYPE_REF
            && resolved->typeRef.type) {
            return resolved->typeRef.type;
        }
        return nullptr;
    }
    if (node->kind == NodeKind::TYPE_APPLY) {
        std::vector<TypeInfo::ConstPointer> resolvedArgs;
        resolvedArgs.reserve(node->typeApply.typeArgs.size());
        for (auto& a : node->typeApply.typeArgs) {
            auto t = resolveTypeExpr(a.get(), fills);
            if (!t) return nullptr;
            resolvedArgs.push_back(t);
        }
        if (!g_comptimeCtx) return nullptr;
        return g_comptimeCtx->types.specializeGenericType(
            node->typeApply.templateName,
            node->typeApply.templateModule,
            resolvedArgs);
    }
    return nullptr;
}

// Walk a vector-of-children (block statements, blockExpr statements, call
// args). For each child : if it's a SPLICE_LIST_EXPR placeholder, replace
// it with the cloned elements of the matching list fill ; otherwise
// recurse to handle nested splices inside the child.
//
// `stmtPosition` is true when the parent owns a STATEMENT list (block,
// block-expr) and false for an expression sequence (call args). At a
// statement position, BLOCK_EXPR list elements get unwrapped into their
// inner statements ; at an expression position the BLOCK_EXPR stays as-is.
static void expandChildList(std::vector<std::unique_ptr<Node>>& children,
                            const std::vector<InstFill>& fills,
                            bool stmtPosition) {
    std::vector<std::unique_ptr<Node>> out;
    out.reserve(children.size());
    for (auto& c : children) {
        if (!c) { out.push_back(nullptr); continue; }
        Node* listSplice = nullptr;
        if (c->kind == NodeKind::SPLICE_LIST_EXPR && c->spliceListExpr.slot >= 0) {
            listSplice = c.get();
        } else if (c->kind == NodeKind::EXPR_STMT && c->exprStmt.expr &&
                   c->exprStmt.expr->kind == NodeKind::SPLICE_LIST_EXPR &&
                   c->exprStmt.expr->spliceListExpr.slot >= 0) {
            listSplice = c->exprStmt.expr.get();
        }
        if (listSplice) {
            int slot = listSplice->spliceListExpr.slot;
            SpliceMode listMode = listSplice->spliceListExpr.mode;
            if (slot >= 0 && slot < static_cast<int>(fills.size()) &&
                fills[slot].isList) {
                for (auto& elem : fills[slot].list) {
                    if (!elem) { out.push_back(nullptr); continue; }
                    // `#@xs;` stmt-list mode : each element is a
                    // STRING_LITERAL lifted by __syn_str_list_lit ; parse
                    // it as a statement at apply time so a malformed entry
                    // points at the specific source range, not the
                    // assembled blob.
                    if (listMode == SpliceMode::ParseStmt
                        && elem->kind == NodeKind::STRING_LITERAL) {
                        const char* str = elem->stringLiteral.value.c_str();
                        int h = parseToSyntaxHandle(str, "#@stmt", parseSplicedStatement);
                        if (h < 0) continue;
                        auto parsed = g_comptimeSyntaxArena->entry(h)->node->clone();
                        out.push_back(std::move(parsed));
                        continue;
                    }
                    if (stmtPosition && elem->kind == NodeKind::BLOCK_EXPR) {
                        for (auto& s : elem->blockExpr.statements) {
                            out.push_back(s ? s->clone() : nullptr);
                        }
                    } else {
                        out.push_back(elem->clone());
                    }
                }
                continue;
            }
        }
        // Single-splice in statement position : parser produces
        // EXPR_STMT(SPLICE_EXPR(slot)) for `$x;` at stmt position. If
        // the fill resolves to a stmt-shaped node, splice it directly ;
        // if it's a BLOCK_EXPR, splat its statements ; otherwise keep
        // the EXPR_STMT wrap and let fillHolesInPlace do the substitution.
        if (stmtPosition && c->kind == NodeKind::EXPR_STMT && c->exprStmt.expr &&
            c->exprStmt.expr->kind == NodeKind::SPLICE_EXPR &&
            c->exprStmt.expr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(c->exprStmt.expr->spliceExpr, fills);
            if (resolved) {
                // A statement or a declaration goes in as it is (a ParseStmt `#x;` gives an
                // EXPR_STMT for an expression's text, which must not be wrapped twice).
                if (isStatementKind(resolved->kind)) {
                    out.push_back(std::move(resolved));
                    continue;
                }
                if (resolved->kind == NodeKind::BLOCK_EXPR) {
                    for (auto& s : resolved->blockExpr.statements) {
                        out.push_back(s ? s->clone() : nullptr);
                    }
                    continue;
                }
                // Plain-expression result for a `#x;` stmt-position
                // splice : wrap back in EXPR_STMT so the statement list
                // shape is preserved.
                if (c->exprStmt.expr->spliceExpr.mode != SpliceMode::Identity) {
                    int line = c->line, col = c->column;
                    c->exprStmt.expr = std::move(resolved);
                    c->line = line; c->column = col;
                    out.push_back(std::move(c));
                    continue;
                }
                // Identity with plain-expr fill : fall through to the
                // generic fillHolesInPlace handler below (unchanged).
            }
        }
        fillHolesInPlace(c, fills);
        out.push_back(std::move(c));
    }
    children = std::move(out);
}

// Recursive walker that replaces SPLICE_EXPR nodes (slot >= 0) inside a
// cloned template with the corresponding single-fill from `fills[slot]`.
// SPLICE_LIST_EXPR placeholders are handled by expandChildList (the
// parent-context concern) ; this routine surfaces a diagnostic if one
// reaches here, since it means the placeholder landed at a non-sequence
// position where N-node expansion makes no sense.
static void fillHolesInPlace(std::unique_ptr<Node>& node,
                             const std::vector<InstFill>& fills) {
    if (!node) return;
    if (node->kind == NodeKind::SPLICE_EXPR && node->spliceExpr.slot >= 0) {
        auto resolved = resolveSpliceFill(node->spliceExpr, fills);
        if (resolved) node = std::move(resolved);
        return;
    }
    if (node->kind == NodeKind::SPLICE_LIST_EXPR) {
        macroError("`$@` (list splice) used at a non-sequence position. "
                   "`$@xs` is only valid inside block statements, call "
                   "arguments, or buffer-literal `<...>` elements -- places "
                   "where a sequence of N nodes can replace a single "
                   "placeholder. Use `$xs` (single splice) if you meant "
                   "to splice one expression.",
                   node->getLocation());
        int line = node->line, col = node->column;
        node = Node::makeError();
        node->line = line;
        node->column = col;
        return;
    }
    switch (node->kind) {
    case NodeKind::BINARY:
        fillHolesInPlace(node->binary.left, fills);
        fillHolesInPlace(node->binary.right, fills);
        break;
    case NodeKind::UNARY:
        fillHolesInPlace(node->unary.operand, fills);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        fillHolesInPlace(node->incDec.operand, fills);
        break;
    case NodeKind::CALL:
        fillHolesInPlace(node->call.callee, fills);
        // `$T(args)` with a type spliced in is what `T(args)` is for a type the parser knows: a
        // conversion of one value to a type that is not a struct (`$U(a)` with U a double),
        // else that type's constructor call (parseConstructorCall), the type travelling as
        // itself, so a name that two visible modules share (a script's `.Time` beside
        // datetime's) is never looked up again.
        if (node->call.callee && node->call.callee->kind == NodeKind::TYPE_REF &&
            node->call.callee->typeRef.type &&
            node->call.callee->typeRef.type->unwrap()->kind != TypeInfo::Kind::STRUCT &&
            node->call.args.size() == 1) {
            TypeInfo::ConstPointer type = node->call.callee->typeRef.type;
            const int line = node->line;
            const int column = node->column;
            std::unique_ptr<Node> operand = std::move(node->call.args[0]);
            fillHolesInPlace(operand, fills);
            node = Node::makeCastExpr(type, std::move(operand));
            node->line = line;
            node->column = column;
            break;
        }
        if (node->call.callee && node->call.callee->kind == NodeKind::TYPE_REF) {
            TypeInfo::ConstPointer type = node->call.callee->typeRef.type;
            auto callee = Node::makeIdentifier(CallableRegistry::extractBaseTypeName(type));
            callee->line = node->call.callee->line;
            callee->column = node->call.callee->column;
            node->call.callee = std::move(callee);
            node->call.isConstructorCall = true;
            node->call.constructedType = type;
        }
        expandChildList(node->call.args, fills, /*stmtPosition*/ false);
        break;
    case NodeKind::INDEX:
        fillHolesInPlace(node->index.array, fills);
        for (auto& i : node->index.indices) fillHolesInPlace(i, fills);
        break;
    case NodeKind::STRUCT_LITERAL:
        // A struct literal's values are a sequence, as a call's arguments are: `Version{$a, $b}`
        // and `Version{$@parts}` both.
        expandChildList(node->structLiteral.fieldValues, fills, /*stmtPosition*/ false);
        break;
    case NodeKind::MEMBER_ACCESS:
        fillHolesInPlace(node->memberAccess.object, fills);
        if (node->memberAccess.memberExpr
            && node->memberAccess.memberExpr->kind == NodeKind::SPLICE_EXPR
            && node->memberAccess.memberExpr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(
                node->memberAccess.memberExpr->spliceExpr, fills);
            if (resolved && resolved->kind == NodeKind::IDENTIFIER) {
                node->memberAccess.member = resolved->identifier.name;
                node->memberAccess.memberExpr.reset();
            }
        }
        break;
    case NodeKind::CAST_EXPR:
        fillHolesInPlace(node->castExpr.operand, fills);
        break;
    case NodeKind::IF_EXPR:
        fillHolesInPlace(node->ifExpr.condition,  fills);
        fillHolesInPlace(node->ifExpr.thenBranch, fills);
        fillHolesInPlace(node->ifExpr.elseBranch, fills);
        break;
    case NodeKind::BLOCK_EXPR:
        expandChildList(node->blockExpr.statements, fills, /*stmtPosition*/ true);
        break;
    case NodeKind::BLOCK:
        expandChildList(node->block.statements, fills, /*stmtPosition*/ true);
        break;
    case NodeKind::BUFFER_LITERAL:
        expandChildList(node->bufferLiteral.elements, fills, /*stmtPosition*/ false);
        break;
    case NodeKind::EXPR_STMT:
        fillHolesInPlace(node->exprStmt.expr, fills);
        break;
    case NodeKind::VAR_DECL:
        if (node->varDecl.nameExpr
            && node->varDecl.nameExpr->kind == NodeKind::SPLICE_EXPR
            && node->varDecl.nameExpr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(node->varDecl.nameExpr->spliceExpr, fills);
            if (resolved && resolved->kind == NodeKind::IDENTIFIER) {
                node->varDecl.name = resolved->identifier.name;
                node->varDecl.nameExpr.reset();
            }
        }
        if (node->varDecl.typeExpr) {
            auto resolved = resolveTypeExpr(node->varDecl.typeExpr.get(), fills);
            if (resolved) {
                node->varDecl.typeInfo = resolved;
                node->varDecl.typeExpr.reset();
            }
        }
        fillHolesInPlace(node->varDecl.init, fills);
        break;
    case NodeKind::FUNCTION_DECL:
        if (node->functionDecl->nameExpr
            && node->functionDecl->nameExpr->kind == NodeKind::SPLICE_EXPR
            && node->functionDecl->nameExpr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(node->functionDecl->nameExpr->spliceExpr, fills);
            if (resolved && resolved->kind == NodeKind::IDENTIFIER) {
                node->functionDecl->name = resolved->identifier.name;
                node->functionDecl->nameExpr.reset();
            }
        }
        for (size_t i = 0; i < node->functionDecl->paramNameExprs.size(); ++i) {
            auto& pe = node->functionDecl->paramNameExprs[i];
            if (!pe || pe->kind != NodeKind::SPLICE_EXPR) continue;
            if (i >= node->functionDecl->paramNames.size()) continue;
            auto resolved = resolveSpliceFill(pe->spliceExpr, fills);
            if (!resolved || resolved->kind != NodeKind::IDENTIFIER) continue;
            node->functionDecl->paramNames[i] = resolved->identifier.name;
            pe.reset();
        }
        // Type splices in the signature: each resolved carrier replaces its placeholder, and the
        // function's type is the signature registered again. Slot 0 is the return type, slot
        // i + 1 parameter i.
        if ((node->functionDecl->returnTypeExpr || !node->functionDecl->paramTypeExprs.empty()) &&
            node->functionDecl->type && g_comptimeCtx) {
            TypeInfo::Signature sig = node->functionDecl->type->fields.types;
            bool changed = false;
            auto fillSlot = [&](std::unique_ptr<Node>& carrier, size_t slot) {
                if (!carrier || slot >= sig.size()) return;
                auto resolved = resolveTypeExpr(carrier.get(), fills);
                if (!resolved) return;
                sig[slot] = resolved;
                carrier.reset();
                changed = true;
            };
            fillSlot(node->functionDecl->returnTypeExpr, 0);
            for (size_t i = 0; i < node->functionDecl->paramTypeExprs.size(); ++i)
                fillSlot(node->functionDecl->paramTypeExprs[i], i + 1);
            if (changed) node->functionDecl->type = g_comptimeCtx->types.registerFunctionPointer(sig);
            bool anyLeft = false;
            for (const auto& te : node->functionDecl->paramTypeExprs) anyLeft = anyLeft || te;
            if (!anyLeft) node->functionDecl->paramTypeExprs.clear();
        }
        fillHolesInPlace(node->functionDecl->body, fills);
        break;
    case NodeKind::STRUCT_DECL:
        if (node->structDecl->nameExpr
            && node->structDecl->nameExpr->kind == NodeKind::SPLICE_EXPR
            && node->structDecl->nameExpr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(node->structDecl->nameExpr->spliceExpr, fills);
            if (resolved && resolved->kind == NodeKind::IDENTIFIER) {
                node->structDecl->name = resolved->identifier.name;
                node->structDecl->nameExpr.reset();
            }
        }
        expandChildList(node->structDecl->fieldDecls, fills, /*stmtPosition*/ true);
        for (auto& fd : node->structDecl->fieldDecls) {
            if (!fd) continue;
            if (fd->kind == NodeKind::VAR_DECL) {
                fd = Node::makeFieldDeclFromVarDecl(*fd);
            }
        }
        for (auto& fd : node->structDecl->fieldDecls) {
            if (fd) fillHolesInPlace(fd, fills);
        }
        break;
    case NodeKind::FIELD_DECL:
        if (node->fieldDecl.nameExpr
            && node->fieldDecl.nameExpr->kind == NodeKind::SPLICE_EXPR
            && node->fieldDecl.nameExpr->spliceExpr.slot >= 0) {
            auto resolved = resolveSpliceFill(node->fieldDecl.nameExpr->spliceExpr, fills);
            if (resolved && resolved->kind == NodeKind::IDENTIFIER) {
                node->fieldDecl.name = resolved->identifier.name;
                node->fieldDecl.nameExpr.reset();
            }
        }
        if (node->fieldDecl.typeExpr) {
            auto resolved = resolveTypeExpr(node->fieldDecl.typeExpr.get(), fills);
            if (resolved) {
                node->fieldDecl.typeInfo = resolved;
                node->fieldDecl.typeExpr.reset();
            }
        }
        break;
    case NodeKind::RETURN_STMT:
        fillHolesInPlace(node->returnStmt.value, fills);
        break;
    case NodeKind::IF_STMT:
        fillHolesInPlace(node->ifStmt.condition,  fills);
        fillHolesInPlace(node->ifStmt.thenBranch, fills);
        fillHolesInPlace(node->ifStmt.elseBranch, fills);
        break;
    case NodeKind::WHILE_STMT:
        fillHolesInPlace(node->whileStmt.condition, fills);
        fillHolesInPlace(node->whileStmt.body,      fills);
        break;
    // ASM_BLOCK is deliberately NOT handled, and falls to `default` below.
    //
    // An `#asm` block's constraint operands (`in(rcx, p)`, `out(eax, r)`) ARE
    // ordinary expressions, so a `$x` splice inside one would parse and would
    // then need filling here. Other AST walkers (the address-taken scan, the
    // closure capture analyzer, the AST-to-JSON writer) do walk them. Here it
    // is an open question: whether a splice can reach an asm constraint at all
    // is untested, so filling them would be speculative, and ignoring them is
    // consistent with the `default` arm's contract.
    //
    // If you make `quote { #asm ... in(rcx, $p) ... }` work, add the case here
    // AND test it -- and note that the asm body's own operands still need no
    // walk, since they name machine registers and block-local `local` slots
    // rather than Phorm nodes.
    case NodeKind::ASM_BLOCK:
        break;
    // A quote inside the quote has splice slots of its own, filled when IT is applied; a splice
    // with no slot (slot < 0) is one of those. Neither is this application's to fill.
    case NodeKind::QUOTE_EXPR:
    case NodeKind::SPLICE_EXPR:
        break;
    default:
        // Every other kind: its children, as Node::forEachChildSlot lists them (leaves have
        // none). This arm used to stop here, so a `$x` inside a kind the cases above do not name
        // -- a struct literal's value, a loop, a `move`, a lambda's body -- reached the checker
        // unfilled ("Unknown expression type").
        node->forEachChildSlot([&fills](std::unique_ptr<Node>& c) { fillHolesInPlace(c, fills); });
        break;
    }
}

// ============================================================================
// Comptime re-entrancy into the parser. parseToSyntaxHandle is the shared
// helper for parse_expr/stmt/type AND for the `#` splice conversion modes
// inside resolveSpliceFill (expandChildList -> resolveSpliceFill ->
// parseToSyntaxHandle for `#x` / `#@xs;`). Failures already raise
// diagnostics on g_comptimeDiag, so the helper just returns -1 ; callers
// surface the sentinel handle to the user.
// ============================================================================

// Every node of `n` takes the macro's use site: text a handler parsed has no position in any
// file of its own (see g_comptimeUseSite).
static void stampUseSite(Node& n, const SourceLocation& site) {
    n.setLocation(site.startLine, site.startColumn, site.endLine, site.endColumn);
    n.sourceId = site.sourceId;
    n.forEachChildSlot([&](std::unique_ptr<Node>& child) {
        if (child) stampUseSite(*child, site);
    });
}

// Where `text`, spliced into the expansion at `site`, was written in the site's own source, its
// first character as (line, column). Searched from g_comptimeUseSiteCursor, which moves past
// each match, so text the handler copied from what the user wrote (a backtick literal's
// `{expr}`) maps to each place it was written in turn. False when the text is not there: the
// handler built it.
bool findSplicedText(const char* text, const SourceLocation& site, int* line, int* column) {
    if (site.startLine <= 0 || site.startColumn <= 0 || !g_comptimeDiag || !*text) return false;
    const std::vector<Strng>* lines = g_comptimeDiag->sourceLines(site.sourceId);
    if (!lines || site.startLine > static_cast<int>(lines->size())) return false;
    const int last = std::min(std::max(site.endLine, site.startLine), static_cast<int>(lines->size()));
    std::string body;   // the site's text from its first column, its lines joined by '\n'
    for (int l = site.startLine; l <= last; ++l) {
        const Strng& s = (*lines)[static_cast<size_t>(l - 1)];
        const size_t from = l == site.startLine ? static_cast<size_t>(site.startColumn - 1) : 0;
        if (l > site.startLine) body += '\n';
        if (from < s.size()) body.append(s.c_str() + from, s.size() - from);
    }
    const size_t at = body.find(text, g_comptimeUseSiteCursor);
    if (at == std::string::npos) return false;
    g_comptimeUseSiteCursor = at + std::strlen(text);
    *line = site.startLine;
    *column = site.startColumn;
    for (size_t i = 0; i < at; ++i) {
        if (body[i] == '\n') { ++*line; *column = 1; }
        else ++*column;
    }
    return true;
}

// A span inside spliced text (its positions counting from the text's start, line 1 column 1),
// placed where that text starts in the site's source (`line`, `column`). An unlocated span
// takes the site.
SourceLocation splicedLocation(int sLine, int sCol, int eLine, int eCol, int line, int column,
                               const SourceLocation& site) {
    if (sLine <= 0) return site;
    SourceLocation at = site;
    at.startLine = line + sLine - 1;
    at.startColumn = sLine == 1 ? column + sCol - 1 : sCol;
    at.endLine = eLine > 0 ? line + eLine - 1 : 0;
    at.endColumn = eLine == 1 ? column + eCol - 1 : eCol;
    return at;
}

// Every node of `n`, parsed from spliced text, moved to where that text starts in the site's
// source (`line`, `column`).
void relocateSplicedNodes(Node& n, int line, int column, const SourceLocation& site) {
    const SourceLocation at = splicedLocation(n.line, n.column, n.endLine, n.endColumn, line,
                                              column, site);
    n.setLocation(at.startLine, at.startColumn, at.endLine, at.endColumn);
    n.sourceId = site.sourceId;
    n.forEachChildSlot([&](std::unique_ptr<Node>& child) {
        if (child) relocateSplicedNodes(*child, line, column, site);
    });
}

// The diagnostics a sub-parse of `src` raised since `mark`, placed where `src` was written at
// the macro's use site, or at the site itself when the handler built the text.
void placeSpliceDiagnostics(const char* src, DiagnosticEngine::Mark mark) {
    if (g_comptimeUseSite.startLine <= 0) return;
    int line = 0;
    int column = 0;
    const bool written = findSplicedText(src, g_comptimeUseSite, &line, &column);
    for (size_t i = mark.diags; i < g_comptimeDiag->count(); ++i) {
        SourceLocation& loc = g_comptimeDiag->at(i).location;
        loc = written ? splicedLocation(loc.startLine, loc.startColumn, loc.endLine, loc.endColumn,
                                        line, column, g_comptimeUseSite)
                      : g_comptimeUseSite;
    }
}

template <class ParseFn>
static int parseToSyntaxHandle(const char* src, const char* what,
                               ParseFn&& parseFn) {
    if (!src) {
        macroError(Strng(what) + ": null source string", {});
        return -1;
    }
    if (!g_comptimeCtx || !g_comptimeDiag) {
        // Throwing from an extern "C" caller is UB ; return -1 and let
        // the caller surface the missing-context condition.
        return -1;
    }
    size_t len = std::strlen(src);
    auto mark = g_comptimeDiag->mark();
    MACRO_LOG("qualdbg: splice-parse %s over %zu bytes: <<%s>>", what, len, src);
    Parser sub(std::string_view(src, len), *g_comptimeCtx, *g_comptimeDiag,
               /*sourceId*/ 0);
    if (g_comptimeTypeScope) sub.typeParamScope_ = *g_comptimeTypeScope;
    auto node = parseFn(sub);
    if (!node || g_comptimeDiag->numErrors() != mark.errs) {
        placeSpliceDiagnostics(src, mark);
        return -1;
    }
    // One text is one statement, expression or type: what follows would be dropped.
    if (sub.currentToken().type != Token::Type::END_OF_FILE) {
        macroError(Strng(what) + ": the text holds more than one; the rest begins at '" +
                       Strng(sub.currentToken().lexeme.c_str()) +
                       "' (splice each separately, or a list with #@)",
                   {});
        return -1;
    }
    if (g_comptimeUseSite.startLine > 0) {
        int line = 0;
        int column = 0;
        if (findSplicedText(src, g_comptimeUseSite, &line, &column))
            relocateSplicedNodes(*node, line, column, g_comptimeUseSite);
        else
            stampUseSite(*node, g_comptimeUseSite);
    }
    return g_comptimeSyntaxArena->registerNode(std::move(node));
}

static std::unique_ptr<Node> parseSplicedStatement(Parser& p) { return p.parseSplicedStatement(); }

// Resolve one splice fill for a SPLICE_EXPR. Returns a freshly-cloned
// (or freshly-parsed) Node, or nullptr if the splice couldn't be
// resolved (slot out of range, wrong fill kind, or parse failure).
//
//   * Identity     : just clone fills[slot].single ($x).
//   * ParseExpr/Stmt/Type : the fill is a STRING_LITERAL (lifted by
//     IRGen via __syn_str_lit) ; re-enter the parser via
//     parseToSyntaxHandle. Diagnostic capture + arena registration is
//     shared with the user-facing parse_* shims.
//   * IdentName    : lift the STRING_LITERAL's value to an IDENTIFIER
//     Node. Callers at name positions extract the ISymbol from
//     .identifier.name.
static std::unique_ptr<Node> resolveSpliceFill(const SpliceExprData& splice,
                                               const std::vector<InstFill>& fills) {
    int slot = splice.slot;
    if (slot < 0 || slot >= static_cast<int>(fills.size())) return nullptr;
    const InstFill& f = fills[slot];
    if (!f.single || f.isList) return nullptr;
    if (splice.mode == SpliceMode::Identity) {
        return f.single->clone();
    }
    if (f.single->kind != NodeKind::STRING_LITERAL) {
        macroError("`#` splice expects a string-typed fill (lifted via "
                   "__syn_str_lit); got a non-STRING_LITERAL Node -- "
                   "type-check should have caught this",
                   {});
        return nullptr;
    }
    const char* str = f.single->stringLiteral.value.c_str();
    int h = -1;
    switch (splice.mode) {
    case SpliceMode::ParseExpr:
        h = parseToSyntaxHandle(str, "#expr", [](Parser& p) { return p.parseExpression(0); });
        break;
    case SpliceMode::ParseStmt:
        h = parseToSyntaxHandle(str, "#stmt", parseSplicedStatement);
        break;
    case SpliceMode::ParseType:
        h = parseToSyntaxHandle(str, "#type",
            [](Parser& p) -> std::unique_ptr<Node> {
                auto t = p.parseType();
                return t ? Node::makeTypeRef(t) : nullptr;
            });
        break;
    case SpliceMode::IdentName:
        return Node::makeIdentifier(ISymbol::intern(str));
    case SpliceMode::Identity:
        throw std::logic_error("resolveSpliceFill: an identity splice reached the conversion switch");
    }
    // A text that did not parse has been reported. It becomes an ERROR_NODE, which every pass
    // takes as already reported: a null would send the statement-position caller on to
    // fillHolesInPlace, which parses the text again (the same error twice) and leaves the
    // splice in the tree for the checker to call "Unknown expression type" at the template's
    // position.
    if (h < 0) return Node::makeError();
    return g_comptimeSyntaxArena->entry(h)->node->clone();
}

extern "C" int64_t phorm_parse_expr(const char* src) {
    return static_cast<int64_t>(parseToSyntaxHandle(
        src, "parse_expr",
        [](Parser& p) { return p.parseExpression(0); }));
}

extern "C" int64_t phorm_parse_stmt(const char* src) {
    return static_cast<int64_t>(parseToSyntaxHandle(src, "parse_stmt", parseSplicedStatement));
}

extern "C" int64_t phorm_parse_type(const char* src) {
    return static_cast<int64_t>(parseToSyntaxHandle(
        src, "parse_type",
        [](Parser& p) -> std::unique_ptr<Node> {
            auto t = p.parseType();
            if (!t) return nullptr;
            return Node::makeTypeRef(t);
        }));
}

// `module_has_sig(Syntax sig, char* "mod.fn") -> int` and its _text sibling.
// See the header for why these exist alongside the `module_has<Sig>` folds: a
// generator composes its signature as text, and a fold cannot take one.
//
// Both delegate to CallableRegistry::describeModuleHas, which is also what the
// folds call -- so a contract checked by a generator and the same contract
// checked by hand cannot disagree, and their diagnostics are formatted by the
// same renderer.
static std::string moduleHasSigCommon(const char* signature, const char* qualified,
                                      const char* what, int& code) {
    code = 2;
    // The text a generator composed, logged where it is read back. A macro's
    // decisions are otherwise invisible: it builds a signature, asks this, and
    // emits different code depending on the answer, so a string temp freed too
    // early surfaces as a fault in the generated code rather than near the
    // cause. The text plus the resulting code makes that legible, and two runs
    // diffable.
    MACRO_LOG("module_has_sig: sig='%s' qualified='%s'",
              signature ? signature : "(null)", qualified ? qualified : "(null)");
    if (!signature) {
        macroError(Strng(what) + ": null signature text", {});
        return std::string();
    }
    // Re-enter the parser on the composed signature text. A parse failure has
    // already put its own diagnostic on g_comptimeDiag (parse_type returns -1),
    // and reflectTypeFromHandle rejects the -1 handle -- so a malformed
    // signature surfaces once, as a parse error naming the text, rather than as
    // a mysterious "no such export".
    auto sig = reflectTypeFromHandle(phorm_parse_type(signature), what);
    if (!sig) return std::string();
    if (!g_comptimeCtx) {
        macroError(Strng(what) + ": no comptime CallableRegistry", {});
        return std::string();
    }
    if (!qualified) {
        macroError(Strng(what) + ": null \"module.function\"", {});
        return std::string();
    }
    // describeModuleHas throws on a malformed query (a non-function_ptr
    // signature, a name with no dot). Those are macro-author errors, so route
    // them to the comptime diagnostic stream naming this intrinsic rather than
    // letting the exception escape the comptime call.
    try {
        std::string answer = g_comptimeCtx->callables.describeModuleHas(sig, qualified, code);
        MACRO_LOG("module_has_sig: '%s' -> code=%d %s", qualified, code,
                  answer.empty() ? "(match)" : answer.c_str());
        return answer;
    } catch (const std::exception& e) {
        macroError(Strng(what) + ": " + e.what(), {});
        code = 2;
        return std::string();
    }
}

extern "C" int64_t phorm_module_has_sig(const char* signature, const char* qualified) {
    int code = 2;
    moduleHasSigCommon(signature, qualified, "module_has_sig", code);
    return code;
}

extern "C" const char* phorm_module_has_sig_text(const char* signature, const char* qualified) {
    int code = 2;
    std::string msg = moduleHasSigCommon(signature, qualified, "module_has_sig_text", code);
    return ISymbol::intern(msg.c_str()).c_str();
}

extern "C" const char* phorm_module_alias_module(const char* qualifiedType, const char* aliasName) {
    static const char* kEmpty = ISymbol::intern("").c_str();
    if (!qualifiedType || !aliasName) return kEmpty;
    auto t = reflectTypeFromHandle(phorm_parse_type(qualifiedType), "module_alias_module");
    if (!t) return kEmpty;
    auto target = t->getTypeAlias(ISymbol::intern(aliasName));
    // No such alias is a legal ANSWER, not an error: a container that adopts
    // arbitrary children declares no ChildType.
    if (!target) return kEmpty;
    if (target->module.empty() || target->module == sym::BUILTIN) return kEmpty;
    return target->module.c_str();
}

extern "C" const char* phorm_module_dir_path(const char* spec) {
    if (!spec) return ISymbol::intern("").c_str();
    return ISymbol::intern(ModuleLoader::resolveModuleDir(spec).generic_string().c_str()).c_str();
}

// ============================================================================
// __syn_instantiate -- the macro substrate's central operation. Takes a
// content-hashed template ID + an array of N fill handles, clones the
// stored template Node, fills its splice placeholders against the
// resolved fills, registers the result in the arena, returns the new
// Syntax handle.
//
// Throws on a missing template hash : that means pmod load didn't
// re-register the template body, which is an internal compiler error
// (the IR carries a stale hash). Phorm-side macro code can't recover.
// ============================================================================

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4297) // intentional invariant-violation throw (extern "C" nothrow)
#endif
extern "C" int64_t phorm_syn_instantiate(int64_t templateHashSigned,
                                          int64_t nFillsSigned,
                                          const int64_t* fillsBuf) {
    auto& arena = comptimeArenaOrThrow();
    uint64_t templateHash = static_cast<uint64_t>(templateHashSigned);
    size_t nFills = static_cast<size_t>(nFillsSigned);

    std::vector<InstFill> fills;
    fills.reserve(nFills);
    for (size_t i = 0; i < nFills; ++i) {
        int fillHandle = static_cast<int>(fillsBuf[i]);
        const SyntaxArena::Entry* e = arena.entry(fillHandle);
        InstFill f;
        if (e && e->isList) {
            f.isList = true;
            f.list.reserve(e->listHandles.size());
            for (int childHandle : e->listHandles) {
                f.list.push_back(arena.cloneTemplate(childHandle));
            }
        } else if (e && e->node) {
            f.single = e->node->clone();
        }
        fills.push_back(std::move(f));
    }
    if (!g_comptimeCtx)
        throw std::runtime_error("__syn_instantiate: no compile context to give the template its types");
    const Node* tmpl = TemplateStore::global().lookup(templateHash, *g_comptimeCtx);
    if (!tmpl) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                 "__syn_instantiate: template hash 0x%llx not in TemplateStore"
                 " (store size=%zu) -- pmod load may have failed to register",
                 (unsigned long long)templateHash, TemplateStore::global().size());
        throw std::runtime_error(buf);
    }
    std::unique_ptr<Node> instance = tmpl->clone();
    fillHolesInPlace(instance, fills);
    int h = arena.registerNode(std::move(instance));
    MACRO_LOG("phorm_syn_instantiate: g_arena=%p sizeAfter=%zu -> handle=%d hash=0x%llx",
              (void*)g_comptimeSyntaxArena, arena.size(), h,
              (unsigned long long)templateHash);
    return static_cast<int64_t>(h);
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif
