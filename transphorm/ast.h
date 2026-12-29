#pragma once

#include <platphorm/allocator.h>

#include <transphorm/operator_fixity.h>    // Fixity (held by value)
#include <transphorm/owning_ptr.h>         // OwningPtr (the large payloads)
#include <transphorm/scope_set.h>          // ScopeSet (held by value)
#include <transphorm/source_location.h>    // SourceLocation (getLocation)
#include <transphorm/type_info.h>

#include <iostream>
#include <memory>
#include <functional>
//#include <string>
#include <transphorm/Strng.h>

#include <vector>
#include <new>  // For placement new
#include <utility>  // std::as_const

// Tiny shared helper
inline void ast_indent(int level, std::ostream& os) {
    for (int i = 0; i < level; ++i) os << "  ";
}

// =============================================================================
// Macro hygiene -- set-of-scopes (Flatt, POPL 2016).
//
// Every binding occurrence and every reference carries a ScopeSet
// (scope_set.h): the sorted-unique scope IDs identifying which lexical scopes
// the identifier was syntactically introduced in. Empty set = module-
// level / global (resolution falls back to the registry). Local-scope
// bindings (VAR_DECL inside blocks, function params, struct fields)
// get one or more scope IDs from the parser's scope stack.
//
// Resolution rule: a reference with scope set S_ref matches a binding
// with S_bind iff S_bind is a subset of S_ref. Among matches, largest
// S_bind wins (most specific); ties broken by declaration order (later
// wins, mirrors shadow semantics). The type checker tries this first for
// a reference with a non-empty set and falls back to its scope-stack
// lookup on a miss (TypeChecker::lookup).
// =============================================================================

// Forward declarations
struct Node;
class TypeRegistry;
struct CallableInfo;   // callable_registry.h -- resolution results, held by pointer
struct VisibleSet;

// Helper functions for cloning vectors
std::vector<std::unique_ptr<Node>> clone_node_vec(const std::vector<std::unique_ptr<Node>>& vec);

// Serialization context interfaces (implemented by ModuleWriter/ModuleReader
// and by the LSP binary writer). The `includeEndPosition` flag is OFF for
// .pmod files (keeps the on-disk format) and ON for LSP blobs (where range highlights need full spans).
// Both sides must agree — readers infer the flag from context, not from the
// blob itself, so writer and reader of the same blob must use contexts with
// matching flag values.
struct AstSerializeContext {
    bool includeEndPosition = false;
    // A FUNCTION_DECL whose body is written as null: a generic's declaration, serialized
    // apart from its body so a consumer can defer decoding the body.
    const Node* omitBodyOf = nullptr;
    virtual uint32_t getStringId(ISymbol sym) = 0;
    virtual uint32_t getTypeId(TypeInfo::ConstPointer type) = 0;
    // Called once at the top of `Node::serialize` for every node, in
    // serialization order (pre-order, matching the deserializer). The LSP
    // writer overrides this to stamp resolution records into a parallel
    // array indexed by node ordinal. Default no-op for non-LSP writers.
    virtual void noteSerializedNode(const Node* /*node*/) {}
    virtual ~AstSerializeContext() = default;
};

struct AstDeserializeContext {
    bool includeEndPosition = false;
    // Stamped on every decoded node: a .pmod reader sets its module's
    // SourceLocation::moduleSourceId, so its nodes never claim buffer 0.
    int sourceId = 0;
    virtual ISymbol getString(uint32_t id) = 0;
    virtual TypeInfo::ConstPointer resolveTypeId(uint32_t id) = 0;
    virtual ~AstDeserializeContext() = default;
};

// ============================================================================
// NodeKind Enum
// ============================================================================

enum class NodeKind : uint8_t {
    // Expression nodes (0-15)
    LITERAL,
    CHAR_LITERAL,
    STRING_LITERAL,
    NULL_LITERAL,
    BUFFER_LITERAL,
    STRUCT_LITERAL,
    IDENTIFIER,
    UNARY,
    BINARY,
    PREFIX_INC_DEC,
    SUFFIX_INC_DEC,
    CALL,
    INDEX,
    MEMBER_ACCESS,
    LAMBDA,
    CLOSURE,     // Capturing closure (lambda + environment)
    COROUTINE_LITERAL,  // Inline coroutine literal: coroutine() -> T { ... }
    BLOCK_EXPR,  // Block expression (returns value)
    ENUM_VARIANT_EXPR,  // Enum::Variant or Enum::Variant(payload)
    CAST_EXPR,          // type(expr) explicit cast
    IF_EXPR,            // if (cond) { a } else { b } - conditional expression

    // Statement nodes (16-29)
    EXPR_STMT,
    VAR_DECL,
    BLOCK,
    FUNCTION_DECL,
    ENUM_DECL,
    STRUCT_DECL,
    RETURN_STMT,
    IF_STMT,
    WHILE_STMT,
    DO_STMT,
    FOR_STMT,      // C-style for loop: for (init; cond; incr) { body }
    RANGE_FOR_STMT, // Range for loop: for start..end: i { body }
    BREAK_STMT,
    CONTINUE_STMT,
    WITH_STMT,
    FOREACH_STMT,  // For-each loop over container (array or map)
    EXTERN_DECL,   // External function declaration
    SWITCH_STMT,   // Switch statement
    FALLTHROUGH_STMT,  // Explicit fallthrough in switch
    COROUTINE_FUNCTION_DECL,  // Coroutine function declaration
    YIELD_STMT,    // yield statement (only valid inside a coroutine)
    GLOBAL_VAR_DECL,  // Global/static variable declaration (top-level)

    // Actor nodes
    ACTOR_FUNCTION_DECL,  // actor function declaration
    SPAWN_EXPR,           // spawn(actorFn, args...) expression
    SELF_EXPR,            // self() expression (current actor handle)
    MOVE_EXPR,            // move(var) expression — ownership transfer

    // Module system nodes
    IMPORT_DECL,          // import module; import module as alias;
    EXPORT_DECL,          // export <declaration>

    // Compile-time evaluation nodes
    RUN_EXPR,             // #run { ... } - compile-time block execution
    ASSERT_DIRECTIVE,     // #assert(expr) or #assert(expr, "msg")
    CALLER_RETURN_STMT,   // #return [expr]; — return from caller inside #inline body
    COMPTIME_IF,          // #if TYPE == TYPE { ... } #else { ... } #endif — compile-time type branching
    COMPTIME_SWITCH,      // #switch (TYPE) { case TYPE: ... } — compile-time type switch
    TYPESUFFIX_DECL,      // #typesuffix T <suffix-tokens> = <type-expr>; -- user-registerable postfix type pattern

    // Macro kernel.
    // QUOTE_EXPR: `quote { ... }` template literal. Type-checks to Syntax;
    // type-checker lowers each occurrence to a SyntaxArena handle for the
    // (recursively cloned) body, which may hold splice holes.
    QUOTE_EXPR,
    // SPLICE_EXPR / SPLICE_LIST_EXPR: `$expr` / `$@expr` placeholders that
    // are only legal INSIDE a `quote { … }` body. The parser produces them
    // there; everywhere else they're a parse error.
    SPLICE_EXPR,
    SPLICE_LIST_EXPR,
    // GRAFT_DIRECTIVE: `#graft <comptime-Syntax-expr>` — comptime-evaluates
    // the operand, fetches the AST referenced by the resulting Syntax handle,
    // and splices it in place of the directive. At expression position, the
    // type-checker fills
    // `resolvedExpr` with the spliced AST and downstream passes forward
    // through that.
    GRAFT_DIRECTIVE,
    // TYPE_REF: a Syntax-handle carrier for a parsed type, produced by
    // `parse_type(char*)`. Carries the resolved `TypeInfo*` as its
    // payload; the type-checker / IRGen never need to walk children
    // (there are none). A dedicated kind lets type-position splice
    // consumers dispatch on it.
    TYPE_REF,

    // FIELD_DECL: a struct-field declaration as a first-class AST node.
    // Carries name + typeInfo (and, in quote-template form, a `nameExpr`
    // SPLICE_EXPR for `$name`-at-field-name-position), which gives a
    // struct-field splice something to hang `nameExpr` on, and carries
    // source locations, decorators and `#if` inside struct bodies. The
    // flat `TypeInfo::Fields` table is the source of truth for
    // type-checking and codegen; `fieldDecls` is the parallel AST
    // representation that splice and tooling walk.
    FIELD_DECL,

    // TYPE_APPLY: a parameterized type expression carrier that survives
    // the quote → instantiate round trip. `quote { Array<$T> $x; }`
    // produces a VAR_DECL whose `typeExpr` is a TYPE_APPLY carrying
    // (templateName="Array", typeArgs=[SPLICE_EXPR("T")]). At
    // `__syn_instantiate` time `fillHolesInPlace` walks the args
    // (each is TYPE_REF | SPLICE_EXPR | TYPE_APPLY), resolves splices
    // to concrete TypeInfo*s, and calls the type registry to
    // specialize the generic. The resulting concrete TypeInfo* is
    // stamped into `typeInfo` and `typeExpr` is cleared. Only emitted
    // by the parser inside a quote body where a generic application
    // contains at least one splice arg; concrete `Array<int>` keeps
    // taking the eager-specialization path.
    TYPE_APPLY,

    // DECORATOR_DECL: `@<expr> <decl>` wrapper. At parse time the
    // parser builds this with `decoratorExpr` set to the parsed
    // expression and `decoratedDecl` set to the wrapped declaration
    // (FUNCTION_DECL, STRUCT_DECL, …). At type-check time the
    // expander normalizes the expression to a CALL whose first arg is
    // the decorated decl's Syntax handle (synthesizing the CALL when
    // the user wrote a bare `@cache` form, or prepending the arg when
    // the user wrote `@retry(3)`), comptime-evaluates it, and splices
    // the resulting Syntax in place of the wrapper. Composition
    // (`@a @b decl`) nests innermost-first — `DECORATOR_DECL(a,
    // DECORATOR_DECL(b, decl))` — so `b` sees the raw decl and `a`
    // sees `b`'s output.
    DECORATOR_DECL,

    // ASM_BLOCK: `#asm [mode] out(reg) lv, in(reg) expr, clobber(...) { instrs }`
    // -- post-allocation inline assembly. The block survives as a single
    // opaque IR instruction whose def-set / use-set are derived from
    // constraints + the inner instruction list. MUST stay before ERROR_NODE to
    // preserve ERROR_NODE's terminal numeric position in the enum (.pmod
    // binary compat).
    ASM_BLOCK,

    // Error-recovery placeholder. The parser returns this (via Node::makeError)
    // from any production that would otherwise return nullptr, so downstream
    // passes can walk the tree without null-checking every child dereference.
    // Treated as a no-op by the type checker, IR generator, and serializers —
    // the parse error was already reported when the placeholder was produced.
    // MUST stay at the end of the enum: the numeric value is written to .pmod
    // files, so any insertion in the middle would break binary compatibility.
    ERROR_NODE
};

// The enumerator's own spelling ("CAST_EXPR"), for dumps and traces (ast_json.cpp).
const char* nodeKindName(NodeKind k);

// Whether a statement list holds a node of this kind as it is: a statement or a declaration.
// Every other kind is an expression (or a part of one), which a statement list holds inside an
// EXPR_STMT -- `#run` and `#graft` included, expression directives wherever they are written.
bool isStatementKind(NodeKind k);

/// Returns true if the given expression kind produces a freshly-allocated
/// ("owned") value that does not need cloning when assigned to a new owner.
/// Literals construct new values; CALL returns a new value by convention.
inline bool isOwnedExpression(NodeKind kind) {
    switch (kind) {
        case NodeKind::BUFFER_LITERAL:
        case NodeKind::STRUCT_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::ENUM_VARIANT_EXPR:
        case NodeKind::CALL:
        case NodeKind::MOVE_EXPR:
        // Closure / coroutine / actor literals allocate a fresh handle
        // (heap struct + env buffer / fiber stack) at the point of
        // evaluation and return sole ownership of it. Treating them as
        // "owned" lets the assign and var-decl paths move the fresh
        // handle into the lvalue (drop old + raw pointer store) instead
        // of invoking the copy constructor, which would allocate a
        // second handle and orphan the original.
        case NodeKind::CLOSURE:
        case NodeKind::LAMBDA:
        case NodeKind::COROUTINE_LITERAL:
        case NodeKind::SPAWN_EXPR:
        // #run produces a fresh value in the child interpreter's globals
        // that is effectively transferred to the parent — emitCapturedValue
        // copies the struct bytes (incl. any owning heap pointer) into
        // parent rodata, and the child interpreter is torn down immediately
        // after. Marking the expression as owned skips the parent-side copy
        // constructor so the parent moves the heap pointer directly, then
        // drops it at scope exit (reclaiming the child's heap block).
        // Without this, the copy ctor deep-copies into a fresh parent
        // buffer and the child's original stays leaked.
        case NodeKind::RUN_EXPR:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Enum Variant (used by EnumDeclData)
// ============================================================================

struct Variant {
    ISymbol name;
    TypeInfo::ConstPointer payloadType = nullptr;
};

// ============================================================================
// Data Structures (Plain structs, no inheritance)
// ============================================================================

// Expression data structures
struct LiteralData {
    ISymbol value;
    TypeInfo::ConstPointer type = nullptr;

    LiteralData(ISymbol v, TypeInfo::ConstPointer t)
        : value(v), type(t) {}
    ~LiteralData() {}
};

struct CharLiteralData {
    ISymbol value;

    CharLiteralData(ISymbol v) : value(v) {}
    ~CharLiteralData() {}
};

struct StringLiteralData {
    ISymbol value;

    StringLiteralData(ISymbol v) : value(v) {}
    ~StringLiteralData() {}
};

struct NullLiteralData {
    TypeInfo::ConstPointer type = nullptr;

    NullLiteralData(TypeInfo::ConstPointer t) : type(t) {}
    ~NullLiteralData() {}
};

struct BufferLiteralData {
    std::vector<std::unique_ptr<Node>> elements;
    TypeInfo::ConstPointer inferredType = nullptr;

    BufferLiteralData(std::vector<std::unique_ptr<Node>> elems,
                      TypeInfo::ConstPointer t)
        : elements(std::move(elems)), inferredType(t) {}
    ~BufferLiteralData() {}
};

struct StructLiteralData {
    ISymbol typeName;
    ISymbol module;  // Module qualifier (sym::NO_MODULE if unqualified)
    std::vector<std::unique_ptr<Node>> fieldValues;
    TypeInfo::ConstPointer inferredType = nullptr;

    StructLiteralData(ISymbol name, std::vector<std::unique_ptr<Node>> values,
                      TypeInfo::ConstPointer t, ISymbol mod)
        : typeName(name), module(mod), fieldValues(std::move(values)), inferredType(t) {}
    ~StructLiteralData() {}
};

struct IdentifierData {
    ISymbol name;
    ISymbol module;  // Module qualifier (set by type checker for module.global access)
    // `.name` script-local qualifier (parser-set): resolve THIS name in the current
    // compilation unit (NO_MODULE) ONLY — the escape hatch for a local function/global
    // whose name collides with an import (a bare name would be an ambiguity error).
    // Distinct from `module` because NO_MODULE is empty, which already means "unqualified".
    bool localScoped = false;
    // This identifier was SYNTHESIZED by the UFCS rewrite of `obj.name(args)`,
    // not written by the user. Only the diagnostic path reads it: without it a
    // failed member call reports "Undefined variable 'name'" plus "Did you mean
    // to declare it first?", which describes neither what the user wrote nor
    // what actually failed.
    bool fromUfcs = false;
    TypeInfo::ConstPointer inferredType = nullptr;
    bool isFunctionRef = false;  // True if this identifier refers to a function (for function pointers)
    // The function an isFunctionRef identifier names, as the checker resolved it (borrowed;
    // the CallableRegistry owns it). IRGen addresses THIS callable rather than re-resolving
    // a name.
    CallableInfo* resolvedFunction = nullptr;
    std::vector<TypeInfo::ConstPointer> explicitTypeArgs;  // Explicit type args: sort<int> → [int]
    // Set-of-scopes hygiene. Sorted-unique scope IDs identifying the
    // lexical scopes this identifier reference was syntactically
    // introduced in. Empty = module/global; resolution falls back to the
    // registry. Populated by the parser.
    ScopeSet scopeSet;

    IdentifierData(ISymbol n) : name(n) {}
    ~IdentifierData() {}
};

// A module-qualified operator: `x mod.+ y` resolves `+` in `mod` only, `x .+ y` in the
// compilation unit's own module (a script's is NO_MODULE, so `module` is empty there).
// Unqualified resolves among the visible modules. `module` is the name AS WRITTEN (an
// import alias is mapped at type-check).
struct OperatorQualifier {
    bool qualified = false;
    ISymbol module;
};

struct UnaryData {
    ISymbol lexeme;
    std::unique_ptr<Node> operand;
    TypeInfo::ConstPointer inferredType = nullptr;
    CallableInfo* resolvedOp = nullptr;  // Resolved operator overload for IRGen
    // WHICH SIDE THE OPERATOR WAS WRITTEN ON.
    //
    // Both positions build this same node, so without this the tree cannot tell
    // `!x` from `x!` -- and `!` is registered in both: prefix is logical NOT,
    // postfix is error propagation. Without it a PREFIX `!someResult` could resolve
    // to the postfix overload, "unwrap it, or return its error from the enclosing
    // function" -- silent where that function returns a Result.
    //
    // Defaults to false because prefix is the overwhelming majority; only the
    // postfix parse sets it.
    bool postfix = false;
    OperatorQualifier qualifier;

    UnaryData(ISymbol l, std::unique_ptr<Node> oper)
        : lexeme(l), operand(std::move(oper)) {}
    ~UnaryData() {}
};

struct BinaryData {
    ISymbol lexeme;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;
    TypeInfo::ConstPointer inferredType = nullptr;
    CallableInfo* resolvedOp = nullptr;  // Resolved operator overload for IRGen
    OperatorQualifier qualifier;

    BinaryData(ISymbol l, std::unique_ptr<Node> lhs, std::unique_ptr<Node> rhs)
        : lexeme(l), left(std::move(lhs)), right(std::move(rhs)) {}
    ~BinaryData() {}
};

// PREFIX_INC_DEC and SUFFIX_INC_DEC alike: the node kind is the fixity, `op` the spelling.
struct IncDecData {
    ISymbol op;
    std::unique_ptr<Node> operand;
    TypeInfo::ConstPointer inferredType = nullptr;
    CallableInfo* resolvedOp = nullptr;  // Resolved operator overload for IRGen

    IncDecData(ISymbol o, std::unique_ptr<Node> e)
        : op(o), operand(std::move(e)) {}
    ~IncDecData() {}
};

struct CallData {
    std::unique_ptr<Node> callee;
    std::vector<std::unique_ptr<Node>> args;
    TypeInfo::ConstPointer inferredType = nullptr;
    CallableInfo* resolvedCallable = nullptr;  // Resolved function/intrinsic for IRGen
    bool isConstructorCall = false;            // Type(args...) explicit constructor call
    TypeInfo::ConstPointer constructedType = nullptr;  // Struct type being constructed
    // `Module.func(args)` -- the module the callee was qualified by, RECORDED at the point
    // the check decides it rather than re-derived later. That rewrite replaces the
    // MEMBER_ACCESS callee with a bare identifier, so without this a second type-check of
    // the same node (which grafted source gets: once at comptime, once after splicing) has
    // nothing left to tell `Module.func` from an unqualified `func`, and a name exported by
    // several modules reads as ambiguous. Empty = the call was not module-qualified.
    ISymbol moduleQualifier;
    // A checked `hasTrait<T>("NAME")`: what the code asking can name, since code generation, which
    // answers it, no longer knows whose body it is in. The CompileContext owns it.
    const VisibleSet* askedFrom = nullptr;

    CallData(std::unique_ptr<Node> c, std::vector<std::unique_ptr<Node>> a)
        : callee(std::move(c)), args(std::move(a)) {}
    ~CallData() {}
};

struct IndexData {
    std::unique_ptr<Node> array;
    std::vector<std::unique_ptr<Node>> indices;  // 1+ index expressions
    TypeInfo::ConstPointer inferredType = nullptr;
    CallableInfo* resolvedOp = nullptr;           // User-defined operator[]
    // That operator returns BY VALUE: the expression is a fresh owned result, not a place.
    // One returning `T*` (an element of a container) names existing storage and is a borrow.
    bool resultIsValue = false;

    IndexData(std::unique_ptr<Node> a, std::unique_ptr<Node> i)
        : array(std::move(a)) { indices.push_back(std::move(i)); }
    IndexData(std::unique_ptr<Node> a, std::vector<std::unique_ptr<Node>> idxs)
        : array(std::move(a)), indices(std::move(idxs)) {}
    ~IndexData() {}
};

struct MemberAccessData {
    std::unique_ptr<Node> object;
    ISymbol member;
    TypeInfo::ConstPointer inferredType = nullptr;
    // Member-position splice carrier — `obj.$field` / `obj.#field` inside
    // a quote body parses with member = sym::SPLICE_NAME and this carries
    // the SPLICE_EXPR whose mode (Identity / IdentName) tells
    // fillHolesInPlace how to resolve the fill to an ISymbol stamped
    // into `member`. Same shape as VAR_DECL.nameExpr.
    std::unique_ptr<Node> memberExpr;

    MemberAccessData(std::unique_ptr<Node> obj, ISymbol m)
        : object(std::move(obj)), member(m) {}
    ~MemberAccessData() {}
};

struct LambdaData {
    std::vector<ISymbol> names;
    TypeInfo::ConstPointer type = nullptr;
    std::unique_ptr<Node> body;  // Block

    LambdaData(std::vector<ISymbol> n, TypeInfo::ConstPointer t,
               std::unique_ptr<Node> b)
        : names(std::move(n)), type(t), body(std::move(b)) {}
    ~LambdaData() {}
};

// Closure = lambda + captured environment
// Captures are analyzed at type-check time and stored in capturedNames/capturedTypes
struct ClosureData {
    std::vector<ISymbol> paramNames;   // Parameter names (like lambda)
    TypeInfo::ConstPointer type = nullptr;  // Closure type (closure(params)->return)
    std::unique_ptr<Node> body;      // Block body

    // Filled in by type checker after capture analysis:
    std::vector<ISymbol> capturedNames;  // Names of captured variables
    std::vector<TypeInfo::ConstPointer> capturedTypes;  // Types of captures

    ClosureData(std::vector<ISymbol> params, TypeInfo::ConstPointer t,
                std::unique_ptr<Node> b)
        : paramNames(std::move(params)), type(t), body(std::move(b)) {}
    ~ClosureData() {}
};

// Inline coroutine literal: coroutine() -> T { ... }
// Similar to closure but produces a coroutine<T> instead of a function value
// Captures are analyzed at type-check time
struct CoroutineLiteralData {
    std::vector<ISymbol> paramNames;   // Parameter names
    TypeInfo::ConstPointer type = nullptr;      // coroutine<T> or coroutine<T, M> type
    TypeInfo::ConstPointer yieldType = nullptr; // The T in coroutine<T>
    TypeInfo::ConstPointer messageType = nullptr; // The M in coroutine<T, M> (nullptr if no messages)
    std::unique_ptr<Node> body;      // Block body

    // Filled in by type checker after capture analysis:
    std::vector<ISymbol> capturedNames;  // Names of captured variables
    std::vector<TypeInfo::ConstPointer> capturedTypes;  // Types of captures

    CoroutineLiteralData(std::vector<ISymbol> params, TypeInfo::ConstPointer t,
                         TypeInfo::ConstPointer yt, TypeInfo::ConstPointer mt,
                         std::unique_ptr<Node> b)
        : paramNames(std::move(params)), type(t), yieldType(yt),
          messageType(mt), body(std::move(b)) {}
    ~CoroutineLiteralData() {}
};

struct BlockExprData {
    std::vector<std::unique_ptr<Node>> statements;
    TypeInfo::ConstPointer resultType = nullptr;  // Always set (never void in valid code)

    BlockExprData() = default;
    BlockExprData(std::vector<std::unique_ptr<Node>> stmts)
        : statements(std::move(stmts)), resultType(nullptr) {}
    ~BlockExprData() {}
};

// Statement data structures
struct ExprStmtData {
    std::unique_ptr<Node> expr;

    ExprStmtData(std::unique_ptr<Node> e) : expr(std::move(e)) {}
    ~ExprStmtData() {}
};

struct VarDeclData {
    TypeInfo::ConstPointer typeInfo = nullptr;
    ISymbol name;
    bool isConst;
    // `T x = noinit;` — opt out of the universal-init zero fill for a scratch
    // buffer/value the program fully assigns before reading (Zig `= undefined`
    // / C# SkipLocalsInit model). `init` stays null. Only valid for types that
    // do NOT need cleanup (the checker rejects otherwise — a destructor would
    // run on garbage). Reading before assignment is the programmer's
    // responsibility, exactly as with the no-init forms in those languages.
    bool noInit = false;
    // The initializer's other temporaries belong to the enclosing block, not to this
    // declaration: set on a desugared range-for's `__foreach_src`, whose loop reads views
    // into them (`for split(make(), ';') : v`). The spec's full statement there is the
    // `for` (reference ch07, Temporary Lifetime), as in C++23's P2718.
    bool extendTemporaries = false;
    // The type was deduced from `init` (`auto`) and written into `typeInfo`, so a node checked
    // again (an array literal's element is checked twice) still has its type from its value.
    bool typeDeduced = false;
    std::unique_ptr<Node> init;
    // Set-of-scopes hygiene. The scope set this binding was
    // introduced in. Populated by the parser. See IdentifierData.scopeSet.
    ScopeSet scopeSet;
    // Name-position splice. Inside a quote
    // body, `int $a = 7;` parses as a VAR_DECL whose `name` is the
    // placeholder sentinel `sym::SPLICE_NAME_SENTINEL` and whose
    // `nameExpr` owns the SPLICE_EXPR for `a`. At `__syn_instantiate`
    // time the fill is looked up as an IDENTIFIER node and its name
    // ISymbol is stamped into `name` (with `nameExpr` cleared). Null
    // outside quote-template VAR_DECLs and at every runtime VAR_DECL —
    // ordinary user code never produces this field. Not serialised:
    // quote templates live in SyntaxArena (comptime-only) and never
    // reach a .pmod write.
    std::unique_ptr<Node> nameExpr;
    // Type-position splice, mirror of FIELD_DECL.typeExpr.
    // Inside a quote body, `$T name;` parses as a VAR_DECL with
    // `typeInfo` = `t_type_splice_placeholder` and `typeExpr` owning
    // the SPLICE_EXPR for `T`. At `__syn_instantiate` time
    // `fillHolesInPlace` resolves the slot to a TYPE_REF fill, lifts
    // its `typeRef.type` into `typeInfo`, and clears typeExpr. Null
    // in ordinary user-written code. When such a VAR_DECL gets
    // rewrapped as a FIELD_DECL during a struct-body `$@` expansion,
    // typeExpr migrates over to FIELD_DECL.typeExpr.
    std::unique_ptr<Node> typeExpr;

    VarDeclData(TypeInfo::ConstPointer dt, ISymbol n, bool c,
                std::unique_ptr<Node> i)
        : typeInfo(dt), name(n), isConst(c), init(std::move(i)) {}
    ~VarDeclData() {}
};

struct BlockData {
    std::vector<std::unique_ptr<Node>> statements;

    // Scoped type aliases declared by a `using` inside this block. Populated only
    // for the arm blocks of a STRUCT-BODY `#if`, which is the one place `using` is
    // accepted inside a comptime block (`parseComptimeBody`).
    //
    // It lives on the BLOCK rather than on the `#if` or on StructDeclData because
    // `using` produces no node anywhere in this compiler -- a top-level one
    // registers into the registry, a struct-body one appends to
    // `StructDeclData::typeAliases` -- so the only way to make one CONDITIONAL is
    // to attach it to something the branch already owns. The arm block is that
    // thing, and picking it means an `#elseif` chain and a nested `#if` need no
    // special handling at all: each arm block carries its own aliases, and whoever
    // prunes to a branch reads that branch's list, and the aliases survive the
    // template clone with the block.
    //
    // This is what lets a generic name the type it selected for itself: `#if (N <= 8)
    // u8<1> words; using word = u8; #endif` gives the field a width AND a name, and
    // `B<N>::word(1)` then casts to it. Without the name, every operation on such a
    // word is unwritable -- a shift promotes to size_t and cannot narrow back.
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> typeAliases;

    BlockData() = default;
    BlockData(std::vector<std::unique_ptr<Node>> stmts)
        : statements(std::move(stmts)) {}
    ~BlockData() {}
};

struct FunctionDeclData {
    ISymbol name;
    TypeInfo::ConstPointer type = nullptr;
    std::vector<ISymbol> paramNames;
    // Set-of-scopes hygiene. The scope set of every parameter binding: all are bound in the
    // function's own scope. Empty until parser populates.
    ScopeSet paramScopeSet;
    // Param-name splice carrier. Parallel to paramNames:
    // for each parameter, either nullptr (plain `T name` at parse
    // time) or a SPLICE_EXPR(IDENTIFIER-fill) for `T $name` inside
    // a quote body. At `__syn_instantiate` time `fillHolesInPlace`
    // reads the fill and stamps the real ISymbol into paramNames[i],
    // clearing the entry. Vector is either empty or has the same
    // length as paramNames; empty means no splices anywhere.
    std::vector<std::unique_ptr<Node>> paramNameExprs;
    // Type-position splices in the signature (`function f($T a) -> $T`), the carriers
    // VAR_DECL.typeExpr has: the signature holds the placeholder type there until
    // `fillHolesInPlace` resolves the carrier and rebuilds `type`. paramTypeExprs is empty or
    // parallel to paramNames (nullptr where the parameter's type is written plainly).
    std::vector<std::unique_ptr<Node>> paramTypeExprs;
    std::unique_ptr<Node> returnTypeExpr;
    std::unique_ptr<Node> body;  // Block

    // Operator-specific fields (only valid when isOperator is true)
    bool isOperator = false;
    bool isInline = false;       // #inline function/operator — expanded at call sites
    bool noInline = false;       // #noinline -- never auto-inline (escape hatch)
    bool noDiscard = false;      // #nodiscard -- a call whose value nothing uses is warned
    // #on_entry / #on_exit — static registration hooks. A nullary `() -> void`
    // function so annotated is called from the owning module's __phorm_init
    // (on_entry, declaration order) or __phorm_fini (on_exit, reverse order),
    // riding the existing dependency-ordered init/fini invocation. See
    // IRGen::generateInitFunction / generateFiniFunction.
    bool onEntry = false;
    bool onExit = false;
    // Declared `= delete` in place of a body, so `body` is null. The signature is
    // still registered and still resolves; calling it is the error. Drives the
    // NONCOPYABLE trait when the signature is a copy ctor.
    bool deleted = false;
    Fixity fixity = Fixity::INFIX;

    // Generic function type parameters (e.g., ["T"] for function<T>)
    // Empty for non-generic functions.
    std::vector<ISymbol> typeParams;

    // Generic function value (non-type) parameters — NTTP, in
    // declaration order, e.g. ["N"] for `function<T, size_t N>`. Empty
    // unless the function declares value params. On a specialization
    // these are cleared and each becomes an injected `size_t <name> =
    // <bound value>;` const at the top of the specialized body.
    std::vector<ISymbol> valueParams;

    // Pre-computed mangled name for specializations whose type args don't appear in the signature.
    // When set, genFunction uses this instead of recomputing from the signature.
    ISymbol mangledName;

    // Name-position splice. When set, `name` is the `sym::SPLICE_NAME`
    // sentinel and this SPLICE_EXPR carries the IDENTIFIER fill that
    // `fillHolesInPlace` will resolve. After resolution (at __syn_instantiate
    // time) `name` is stamped with the fill's ISymbol and `nameExpr` is
    // reset to null. Same pattern VAR_DECL uses for `int $a = 7;`.
    std::unique_ptr<Node> nameExpr;

    FunctionDeclData(ISymbol n, TypeInfo::ConstPointer t,
                     std::vector<ISymbol> p, std::unique_ptr<Node> b,
                     bool op, Fixity f)
        : name(n), type(t), paramNames(std::move(p)), body(std::move(b)),
          isOperator(op), fixity(f) {}
    ~FunctionDeclData() {}
};

struct ExternDeclData {
    ISymbol name;         // Symbol name in DLL
    ISymbol alias;        // Local binding name (empty = use name)
    TypeInfo::ConstPointer type = nullptr;
    ISymbol libraryPath;  // Path to DLL/shared library (empty if not specified)
    bool isVariadic;      // Has ... in parameter list (variadic calling convention)
    // Declared in an `export #from` block: part of the module's interface. Not serialized
    // with the AST -- the pmod's extern section carries it (EXTERN_FLAG_EXPORTED).
    bool exported = false;

    ExternDeclData(ISymbol n, TypeInfo::ConstPointer t, ISymbol lib, ISymbol a, bool variadic)
        : name(n), alias(a), type(t), libraryPath(lib), isVariadic(variadic) {}
    ~ExternDeclData() {}

    // Returns alias if set, otherwise name
    ISymbol localName() const { return alias.empty() ? name : alias; }
};

struct EnumDeclData {
    ISymbol name;
    TypeInfo::ConstPointer tagType = nullptr;  // u8, u16, u32, u64 (default: u8)
    std::vector<Variant> variants;

    // Generic enum type parameters (e.g., ["T"] for enum<T>)
    // Empty for non-generic enums.
    std::vector<ISymbol> typeParams;

    EnumDeclData(ISymbol n, TypeInfo::ConstPointer tt, std::vector<Variant> v)
        : name(n), tagType(tt), variants(std::move(v)) {}
    ~EnumDeclData() {}
};

struct EnumVariantExprData {
    ISymbol enumName;
    ISymbol variantName;
    ISymbol module;  // Module qualifier (sym::NO_MODULE if unqualified)
    std::unique_ptr<Node> payload;  // nullptr if no payload
    bool emptyConstruct = false;    // true for Enum::Variant() — explicit value construction
    TypeInfo::ConstPointer inferredType = nullptr;  // Set by type checker
    // The enum the checker resolved `enumName` to. Differs from inferredType where the
    // expression is a bare tag (a case label, a tag compare), which types as the tag.
    TypeInfo::ConstPointer enumType = nullptr;

    EnumVariantExprData(ISymbol en, ISymbol vn, std::unique_ptr<Node> p, ISymbol mod)
        : enumName(en), variantName(vn), module(mod), payload(std::move(p)) {}
    ~EnumVariantExprData() {}
};

struct StructDeclData {
    ISymbol name;

    // Per-field AST nodes — the AST-side source of truth. Each FIELD_DECL
    // carries name + typeInfo (and, in quote-template form, a `nameExpr`
    // SPLICE_EXPR for `$name`-at-field-name-position). The runtime/type-
    // checker reads its own flat `TypeInfo::Fields` table on the
    // registered struct type (populated by `types.finalizeStruct` at
    // parse time); AST consumers walk `fieldDecls`.
    std::vector<std::unique_ptr<Node>> fieldDecls;

    // Generic struct type parameters (e.g., ["T"] for struct<T>)
    // Empty for non-generic structs.
    std::vector<ISymbol> typeParams;

    // Scoped type aliases (e.g., using element_type = T; inside struct body)
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> typeAliases;

    // An alias declared inside a field-position `#if` is NOT here: it rides on the
    // arm block that owns it (`BlockData::typeAliases`), and specialization folds it
    // into this list along with that arm's fields.

    // Struct-name splice. `quote { struct $name { ... } }`
    // parses with `name = sym::SPLICE_NAME` and this SPLICE_EXPR
    // carrying the IDENTIFIER fill. At `__syn_instantiate` time
    // `fillHolesInPlace` resolves the slot and stamps the real
    // ISymbol into `name`. Null in ordinary user-written struct
    // bodies; populated only inside quote templates with `$name`
    // at the struct-name position.
    std::unique_ptr<Node> nameExpr;

    explicit StructDeclData(ISymbol n) : name(n) {}
    ~StructDeclData() {}
};

// Decorator wrapper. `decoratorExpr` is the expression after the `@`
// (any shape — IDENT, CALL, MEMBER_ACCESS, …); `decoratedDecl` is the
// declaration the decorator wraps. The expander treats `decoratorExpr`
// uniformly via "call this thing with the decorated decl as the first
// arg" — synthesizing a CALL when the user wrote a bare `@handler`,
// prepending the arg when the user wrote `@handler(extras)`. See the
// NodeKind::DECORATOR_DECL comment.
struct DecoratorDeclData {
    std::unique_ptr<Node> decoratorExpr;
    std::unique_ptr<Node> decoratedDecl;
    // The checker could not expand it and has said why: it is not tried again.
    bool failed = false;

    DecoratorDeclData(std::unique_ptr<Node> de, std::unique_ptr<Node> dd)
        : decoratorExpr(std::move(de)), decoratedDecl(std::move(dd)) {}
    ~DecoratorDeclData() {}
};

// Splice-bearing generic application carrier (e.g.
// `Array<$T>`). See the NodeKind::TYPE_APPLY comment for semantics.
// The args vector entries are each TYPE_REF (concrete), SPLICE_EXPR
// (single splice that fills to a TYPE_REF), or nested TYPE_APPLY.
struct TypeApplyData {
    ISymbol templateName;
    ISymbol templateModule;
    std::vector<std::unique_ptr<Node>> typeArgs;

    TypeApplyData(ISymbol name, ISymbol mod)
        : templateName(name), templateModule(mod) {}
    ~TypeApplyData() {}
};

struct FieldDeclData {
    ISymbol name;
    TypeInfo::ConstPointer typeInfo = nullptr;
    // Set-of-scopes hygiene. Scope set this field is introduced
    // in (the struct's own scope plus any enclosing). Populated by the
    // parser.
    ScopeSet scopeSet;

    // Name-position splice. Same pattern VAR_DECL.nameExpr and
    // FunctionDeclData.nameExpr use — when set, `name` is the
    // `sym::SPLICE_NAME` sentinel and this SPLICE_EXPR carries the
    // IDENTIFIER fill that `fillHolesInPlace` resolves at instantiate
    // time. Null in ordinary user-written struct bodies; populated only
    // inside quote templates.
    std::unique_ptr<Node> nameExpr;

    // Type-position splice. `quote { struct Foo { $T x; } }`
    // parses as a FIELD_DECL whose `typeInfo` is a sentinel splice
    // placeholder and whose `typeExpr` owns the SPLICE_EXPR(IDENT-fill).
    // At `__syn_instantiate` time `fillHolesInPlace` resolves the slot
    // to a TYPE_REF fill, lifts its `typeRef.type` into `typeInfo`,
    // and clears `typeExpr`. Null in ordinary user-written struct
    // bodies and in quote templates without a type-position splice.
    std::unique_ptr<Node> typeExpr;

    FieldDeclData(ISymbol n, TypeInfo::ConstPointer t)
        : name(n), typeInfo(t) {}
    ~FieldDeclData() {}
};

struct ReturnStmtData {
    std::unique_ptr<Node> value;  // nullable

    ReturnStmtData(std::unique_ptr<Node> v)
        : value(std::move(v)) {}
    ~ReturnStmtData() {}
};

struct IfStmtData {
    std::unique_ptr<Node> condition;
    std::unique_ptr<Node> thenBranch;
    std::unique_ptr<Node> elseBranch;  // nullable

    IfStmtData(std::unique_ptr<Node> cond, std::unique_ptr<Node> then,
               std::unique_ptr<Node> else_)
        : condition(std::move(cond)), thenBranch(std::move(then)),
          elseBranch(std::move(else_)) {}
    ~IfStmtData() {}
};

struct IfExprData {
    std::unique_ptr<Node> condition;
    std::unique_ptr<Node> thenBranch;  // Must be BLOCK_EXPR
    std::unique_ptr<Node> elseBranch;  // Must be BLOCK_EXPR (required)
    TypeInfo::ConstPointer resultType = nullptr;

    IfExprData(std::unique_ptr<Node> cond, std::unique_ptr<Node> then_,
               std::unique_ptr<Node> else_)
        : condition(std::move(cond)), thenBranch(std::move(then_)),
          elseBranch(std::move(else_)), resultType(nullptr) {}
    ~IfExprData() {}
};

// Each loop's `label` is the name a `name:` before it gives it, for `break name;` and
// `continue name;`; empty when it has none.
struct WhileStmtData {
    std::unique_ptr<Node> condition;
    std::unique_ptr<Node> body;
    ISymbol label;

    WhileStmtData(std::unique_ptr<Node> cond, std::unique_ptr<Node> b)
        : condition(std::move(cond)), body(std::move(b)) {}
    ~WhileStmtData() {}
};

struct DoStmtData {
    std::unique_ptr<Node> condition;
    std::unique_ptr<Node> body;
    ISymbol label;

    DoStmtData(std::unique_ptr<Node> cond, std::unique_ptr<Node> b)
        : condition(std::move(cond)), body(std::move(b)) {}
    ~DoStmtData() {}
};

struct ForStmtData {
    std::unique_ptr<Node> init;       // Nullable - initialization statement
    std::unique_ptr<Node> condition;  // Nullable - loop condition (defaults to true)
    std::unique_ptr<Node> increment;  // Nullable - increment expression
    std::unique_ptr<Node> body;
    ISymbol label;

    ForStmtData(std::unique_ptr<Node> i, std::unique_ptr<Node> cond,
                std::unique_ptr<Node> incr, std::unique_ptr<Node> b)
        : init(std::move(i)), condition(std::move(cond)),
          increment(std::move(incr)), body(std::move(b)) {}
    ~ForStmtData() {}
};

struct RangeForStmtData {
    std::unique_ptr<Node> start;      // Range start expression
    std::unique_ptr<Node> end;        // Range end expression
    bool inclusive;                    // True for ..= (inclusive), false for .. (exclusive)
    ISymbol varName;                   // Loop variable name
    std::unique_ptr<Node> body;
    ISymbol label;
    // Loop variable's type. Follows the end expression so
    // `for 0..size_t_n : i` declares i as size_t, while
    // `for 0..int_n : i` keeps it int. Set by type checker.
    TypeInfo::ConstPointer loopVarType = nullptr;

    RangeForStmtData(std::unique_ptr<Node> s, std::unique_ptr<Node> e,
                     bool incl, ISymbol name, std::unique_ptr<Node> b)
        : start(std::move(s)), end(std::move(e)), inclusive(incl),
          varName(name), body(std::move(b)) {}
    ~RangeForStmtData() {}
};

struct BreakStmtData {
    ISymbol label;
    std::unique_ptr<Node> value;  // nullable

    BreakStmtData(ISymbol l, std::unique_ptr<Node> v)
        : label(l), value(std::move(v)) {}
    ~BreakStmtData() {}
};

struct ContinueStmtData {
    ISymbol label;

    ContinueStmtData(ISymbol l) : label(l) {}
    ~ContinueStmtData() {}
};

struct WithStmtData {
    std::unique_ptr<Node> object;
    std::unique_ptr<Node> body;

    WithStmtData(std::unique_ptr<Node> obj, std::unique_ptr<Node> b)
        : object(std::move(obj)), body(std::move(b)) {}
    ~WithStmtData() {}
};

struct ForEachStmtData {
    std::unique_ptr<Node> source;     // Container expression (array or map)
    ISymbol elementName;                // Element/entry variable name
    ISymbol indexName;                  // Optional index variable name (for arrays)
    bool hasIndex = false;            // Whether index binding is present
    bool isConst = false;             // Whether element is const
    std::unique_ptr<Node> body;       // Loop body
    ISymbol label;
    // Type checker sets this for map iteration — the entry struct type
    // (key/value pair) the loop binds; a registered TypeInfo, not an AST node.
    TypeInfo::ConstPointer inferredEntryType = nullptr;

    // Iterator protocol (resolved by type checker for ITERABLE containers)
    TypeInfo::ConstPointer iteratorType = nullptr;       // Type returned by begin/end
    CallableInfo* iterBegin = nullptr;             // begin(Container) -> Iter
    CallableInfo* iterEnd = nullptr;               // end(Container) -> Iter
    CallableInfo* iterAdvance = nullptr;           // advance(Iter*) -> void (null for pointer iterators)
    CallableInfo* iterNeq = nullptr;               // operator !=(Iter, Iter) -> bool (null for pointer iterators)
    CallableInfo* iterAccess = nullptr;            // elem(Iter) or key(Iter) (null for pointer iterators)
    CallableInfo* iterValue = nullptr;             // value(Iter) -- only for KEY_VALUE containers

    ForEachStmtData(std::unique_ptr<Node> src, ISymbol elem, ISymbol idx, bool hasIdx, bool isConst_, std::unique_ptr<Node> b)
        : source(std::move(src)), elementName(elem), indexName(idx),
          hasIndex(hasIdx), isConst(isConst_), body(std::move(b)) {}
    ~ForEachStmtData() {}
};

struct CaseBinding {
    ISymbol varName;
    TypeInfo::ConstPointer payloadType = nullptr;
};

struct CaseClause {
    std::vector<std::unique_ptr<Node>> values;  // Empty for default case
    std::vector<CaseBinding> bindings;           // Parallel to values — destructured payload bindings
    std::vector<std::unique_ptr<Node>> body;    // Statements in this case
    bool isDefault = false;
    bool hasFallthrough = false;

    CaseClause() = default;
    ~CaseClause() {}

    // Move constructor and assignment
    CaseClause(CaseClause&&) = default;
    CaseClause& operator=(CaseClause&&) = default;

    // Delete copy (has unique_ptr members)
    CaseClause(const CaseClause&) = delete;
    CaseClause& operator=(const CaseClause&) = delete;
};

struct SwitchStmtData {
    std::unique_ptr<Node> expr;
    std::vector<CaseClause> cases;

    SwitchStmtData(std::unique_ptr<Node> e) : expr(std::move(e)) {}
    ~SwitchStmtData() {}
};

struct FallthroughStmtData {
    FallthroughStmtData() {}
    ~FallthroughStmtData() {}
};

struct CastExprData {
    TypeInfo::ConstPointer targetType = nullptr;  // Target type for the cast
    std::unique_ptr<Node> operand;      // Expression to cast
    TypeInfo::ConstPointer inferredType = nullptr; // Same as targetType (for consistency)

    CastExprData(TypeInfo::ConstPointer t, std::unique_ptr<Node> op)
        : targetType(t), operand(std::move(op)), inferredType(t) {}
    ~CastExprData() {}
};

// Coroutine data structures
struct CoroutineFunctionDeclData {
    ISymbol name;
    TypeInfo::ConstPointer type = nullptr;      // Function signature type
    TypeInfo::ConstPointer yieldType = nullptr; // The -> T yield type
    TypeInfo::ConstPointer messageType = nullptr; // The receives M type (nullptr if no messages)
    std::vector<ISymbol> paramNames;
    std::unique_ptr<Node> body;
    // The body's own size, as ActorFunctionDeclData::selfCost: set by the checker, read by IRGen.
    mutable int selfCost = -1;

    CoroutineFunctionDeclData(ISymbol n, TypeInfo::ConstPointer t,
                               TypeInfo::ConstPointer yt, TypeInfo::ConstPointer mt,
                               std::vector<ISymbol> p, std::unique_ptr<Node> b)
        : name(n), type(t), yieldType(yt), messageType(mt),
          paramNames(std::move(p)), body(std::move(b)) {}
    ~CoroutineFunctionDeclData() {}
};

struct YieldStmtData {
    std::unique_ptr<Node> value;  // nullable for yield;

    YieldStmtData(std::unique_ptr<Node> v) : value(std::move(v)) {}
    ~YieldStmtData() {}
};

// Global variable declaration (top-level, equivalent to .data/.bss/.rodata sections)
struct GlobalVarDeclData {
    TypeInfo::ConstPointer typeInfo = nullptr;
    ISymbol name;
    bool isConst;                    // true = .rodata, false = .data/.bss
    // One instance per OS thread, in that thread's TLS block, instead of one
    // instance in the module's global segment.
    // Mutually exclusive with isConst: the parser accepts one modifier or the
    // other, and the TypeChecker rejects the combination outright.
    bool isThreadlocal;
    std::unique_ptr<Node> init;      // nullptr = zero-init (.bss)

    GlobalVarDeclData(TypeInfo::ConstPointer t, ISymbol n, bool c, bool tl,
                      std::unique_ptr<Node> i)
        : typeInfo(t), name(n), isConst(c), isThreadlocal(tl), init(std::move(i)) {}
    ~GlobalVarDeclData() {}
};

// Actor data structures
struct ActorFunctionDeclData {
    ISymbol name;
    TypeInfo::ConstPointer type = nullptr;         // Function signature type
    TypeInfo::ConstPointer messageType = nullptr;  // receives clause (nullptr = untyped/int)
    std::vector<ISymbol> paramNames;
    std::unique_ptr<Node> body;
    // The body's own size (TypeChecker::selfCostOf), the inliner's growth limit's base, set by
    // the checker: an actor has no CallableInfo until IRGen binds it, so it travels here. -1 =
    // not checked (no limit).
    mutable int selfCost = -1;

    ActorFunctionDeclData(ISymbol n, TypeInfo::ConstPointer t, TypeInfo::ConstPointer mt,
                          std::vector<ISymbol> p, std::unique_ptr<Node> b)
        : name(n), type(t), messageType(mt), paramNames(std::move(p)), body(std::move(b)) {}
    ~ActorFunctionDeclData() {}
};

struct SpawnExprData {
    std::unique_ptr<Node> actorExpr;              // Actor function or inline actor
    std::vector<std::unique_ptr<Node>> args;      // Arguments to pass
    TypeInfo::ConstPointer inferredType = nullptr;  // Actor handle type (set by type checker)
    // Optional per-spawn fiber stack size in KB, parsed as `spawn<N>(...)`.
    // 0 = use the runtime default (PHORM_ACTOR_STACK_KB or 16). Validated
    // by the type checker against the runtime's accepted range [4, 1024].
    int32_t stackSizeKB = 0;

    SpawnExprData(std::unique_ptr<Node> a, std::vector<std::unique_ptr<Node>> args)
        : actorExpr(std::move(a)), args(std::move(args)) {}
    ~SpawnExprData() {}
};

struct SelfExprData {
    TypeInfo::ConstPointer inferredType = nullptr;  // Actor handle type (set by type checker)

    SelfExprData() {}
    ~SelfExprData() {}
};

struct MoveExprData {
    std::unique_ptr<Node> value;                    // The variable being moved
    TypeInfo::ConstPointer inferredType = nullptr;  // Same type as value (set by type checker)

    MoveExprData(std::unique_ptr<Node> v) : value(std::move(v)) {}
    ~MoveExprData() {}
};

// Module system data structures
struct ImportDeclData {
    ISymbol modulePath;   // "math", "./local/utils"
    ISymbol alias;        // For "import math as m" (empty if no alias)

    ImportDeclData(ISymbol path, ISymbol a)
        : modulePath(path), alias(a) {}
    ~ImportDeclData() {}
};

struct ExportDeclData {
    std::unique_ptr<Node> declaration;  // The exported function/struct/enum/etc.

    ExportDeclData(std::unique_ptr<Node> decl)
        : declaration(std::move(decl)) {}
    ~ExportDeclData() {}
};

struct RunExprData {
    std::unique_ptr<Node> body;  // BLOCK containing the #run body
    TypeInfo::ConstPointer inferredType = nullptr;

    RunExprData(std::unique_ptr<Node> b)
        : body(std::move(b)) {}
    ~RunExprData() {}
};

struct AssertDirectiveData {
    std::unique_ptr<Node> condition;
    ISymbol message;  // Empty if no message provided

    AssertDirectiveData(std::unique_ptr<Node> cond, ISymbol msg)
        : condition(std::move(cond)), message(msg) {}
    ~AssertDirectiveData() {}
};

// #if TYPE == TYPE { ... } #else { ... } #endif — compile-time type branching in generic bodies
struct ComptimeIfData {
    std::unique_ptr<Node> condition;   // BINARY(==|!=, IDENTIFIER(type), IDENTIFIER(type))
    std::unique_ptr<Node> thenBranch;  // BLOCK
    std::unique_ptr<Node> elseBranch;  // nullable BLOCK

    ComptimeIfData(std::unique_ptr<Node> cond, std::unique_ptr<Node> then,
                   std::unique_ptr<Node> else_)
        : condition(std::move(cond)), thenBranch(std::move(then)),
          elseBranch(std::move(else_)) {}
    ~ComptimeIfData() {}
};

// #switch (TYPE) { case TYPE: ... } — compile-time type switch in generic bodies
struct ComptimeSwitchData {
    std::unique_ptr<Node> expr;        // IDENTIFIER(type param)
    std::vector<CaseClause> cases;     // case values are IDENTIFIER(type name)

    ComptimeSwitchData(std::unique_ptr<Node> e) : expr(std::move(e)) {}
    ~ComptimeSwitchData() {}
};

// `#asm [mode] out(reg) lv, in(reg) e, clobber(...) { instrs }` -- inline
// assembly.

enum class AsmMode : uint8_t {
    SHIM = 0,   // default : marshal MOVs synthesized around the block.
    PIN  = 1,   // pre-color input/output vregs ; rejected at type-check.
};

// Constraint kinds : Phorm uses PascalCase here because Windows SAL headers
// `#define IN` and `#define OUT` as parameter annotations, and platphorm's
// actor_runtime.cpp pulls those in transitively. Plain `IN = 0` would expand
// to ` = 0` and fail to parse.
enum class AsmConstraintKind : uint8_t {
    In       = 0,
    Out      = 1,
    Clobber  = 2,
    // Declare that the asm block reads / writes a specific memory
    // range so MemorySSA can create a precise access record instead of the
    // opaque wildcard-clobber fallback. `physReg` is unused ; `valueExpr`
    // holds the base pointer expression, `byteCount` the range size in
    // bytes (compile-time constant, non-negative int64). Undeclared
    // memory effects still default to wildcard-clobber for soundness.
    MemRead  = 3,
    MemWrite = 4,
    // `clobber(memory)` (gcc's "memory" clobber): the block may read and write ANY memory,
    // so nothing may be moved, merged or forwarded across it. What an ordered atomic needs:
    // its own access is in the body, but the ORDERING is about every other access around
    // it. `physReg` and `valueExpr` are unused.
    ClobberMemory = 5,
};

// Register class. Names live at namespace scope (not nested in AsmPhysReg)
// because `Class` collides with a macro defined by the Win32 headers
// (`<windows.h>` -> `class` substitution in some MFC/ATL contexts), and
// platphorm/actor_runtime.cpp pulls those headers in transitively before
// it sees ast.h.
enum class AsmRegClass : uint8_t {
    GPR = 0,
    XMM = 1,    // every vector register, its width in AsmPhysReg::width
    YMM = 2,
    MASK = 3,   // an AVX-512 opmask register, k0..k7
};

struct AsmPhysReg {
    AsmRegClass regClass;
    uint8_t     index;    // 0..15 for a GPR ; 0..31 for a vector register (16..31 at v4) ; 0..7 for a k.
    uint8_t     width;    // bytes : 1, 2, 4, 8 (GPR, and a k's 8) ; 16 (xmm) ; 32 (ymm) ; 64 (zmm).
    ISymbol     name;     // original mnemonic ("xmm0", "rax", "eax", ...) for
                          // diagnostics + serialization round-trip.
};

struct VReg;   // inphorm/vreg.h
// The physical register an `#asm` operand or constraint names, in its own register file.
VReg asmPhysReg(const AsmPhysReg& r);

struct AsmConstraint {
    AsmConstraintKind kind;
    AsmPhysReg physReg;
    std::unique_ptr<Node> valueExpr;  // IN: rvalue ; OUT: lvalue ; CLOBBER: nullptr ;
                                      // MEMREAD / MEMWRITE : base pointer expression.
    int64_t   byteCount = 0;          // MEMREAD / MEMWRITE : byte-count (0 for other kinds).
};

// An AsmOperand is a register, an immediate (PSHUFD `xd, xs1, imm8` and
// similar), a memory operand or a label.
//
// MEM. Shape : `[base + index*scale + disp]`.
// `base` must be a GPR that was declared as an input via `in(baseReg, ...)`.
// `index` is optional : if present, must also be a declared input GPR.
// `scale` is 1/2/4/8 (SIB scale factor). `disp` is a signed 32-bit
// integer literal (default 0). Routes to the memory-form IR opcodes
// (MULSS_RM etc.), e.g. for `MULSS xmm, [r9 + rax*4]`-style table lookups.
// LABEL : a jump-target reference. The AST-level operand
// carries the source-level label name (interned as an ISymbol) ;
// the type checker validates the referent exists as a label
// definition within the same asm block and assigns each unique name
// a block-local index. IRGen then folds the label into the target
// jump instruction's `imm` slot on the EncoderInstruction side
// (label-as-operand shape, matching LLVM MC / AsmJit / GAS). Label
// DEFINITIONS become the pseudo-op `Op::ASM_LABEL_DEF` with the
// block-local index in `imm`.
enum class AsmOperandKind : uint8_t { REG, IMM, MEM, LABEL };

// Memory-operand payload : `[base + index*scale + disp]`. Only valid
// when the enclosing AsmOperand's kind == MEM. `base` is required ;
// `index` is present iff `hasIndex` is true ; `scale` must be 1/2/4/8 ;
// `disp` is a signed 32-bit displacement (0 default).
struct AsmMemOperand {
    AsmPhysReg base;
    AsmPhysReg index;
    uint8_t    scale = 1;
    int32_t    disp  = 0;
    bool       hasIndex = false;
    // Source-width prefix : 0 = unspecified, 1/2/4/8 for
    // `byte [mem]` / `word [mem]` / `dword [mem]` / `qword [mem]`.
    // Required for operands whose native width can't be inferred
    // from the paired register operand (e.g. MOVZX/MOVSX where the
    // destination register width doesn't pin down the source width).
    uint8_t    width = 0;
    // If non-empty, the operand was written `[local_name]` (or
    // `[local_name + disp]`) -- refers to an `#asm local <type> name`
    // declaration. The type-checker resolves the name into a stack
    // slot ; IRGen replaces `base` with rbp and `disp` with the slot
    // offset before the instruction reaches the encoder.
    ISymbol    localName;
    // Segment override for this operand : 0 = none, else the legacy prefix
    // byte (0x64 = FS, 0x65 = GS), written `gs:[...]`. Rides to the encoder
    // as EncoderInstruction::segOverride.
    uint8_t    segOverride = 0;
    // False for the absolute form `[0x1480 + 8*rcx]`, which has NO base
    // register. Distinct from "base happens to be register 0" -- the encoder
    // spends SIB.base=101 on the no-base case, so the two are different
    // encodings, not the same one with a different value.
    bool       hasBase = true;
};

struct AsmOperand {
    AsmOperandKind kind = AsmOperandKind::REG;
    // Anonymous union : exactly one member is valid, keyed by `kind`.
    // All member types are trivially copyable (AsmPhysReg is a plain
    // struct of scalars ; AsmMemOperand is the same via its trivial
    // members ; ISymbol wraps a single index_) so the union needs no
    // ctor/dtor gymnastics. Access via the matching kind check ;
    // touching a non-matching member is UB.
    union {
        AsmPhysReg    reg;   // valid when kind == REG
        int64_t       imm;   // valid when kind == IMM
        AsmMemOperand mem;   // valid when kind == MEM
        ISymbol       label; // valid when kind == LABEL
    };

    // Default-construct as an unset REG so brace-init sites in the
    // parser still compile ; the parser overwrites kind + reg on the
    // first successful parse.
    AsmOperand() : kind(AsmOperandKind::REG), reg{} {}
};

struct AsmInstr {
    ISymbol opMnemonic;              // raw text from source ("MULSD", ...).
    int     opTableIdx = -1;         // resolved against kInstrTable at type-check.
    std::vector<AsmOperand> operands;
    int     line = 0;
    int     column = 0;              // for diagnostics that point at the inner line.
    // Label-definition marker. When true, `opMnemonic` is the
    // label name (not an opcode) and `operands` is empty. IRGen emits
    // a bind at the current MachBuffer offset ; interpreter uses the
    // instruction index as the target for jumps referencing this name.
    bool    isLabelDef = false;
    // `lock <mnemonic> ...` -- the LOCK prefix, parsed as a modifier of the
    // instruction that follows rather than as an instruction of its own,
    // because that is what it is: one bit on this instruction's encoding.
    // Rides to the encoder as FLAG_LOCK.
    bool    hasLockPrefix = false;
    // An AVX-512 write mask on the destination, `zmm1{k2}` (writeMask the k register's number,
    // 1..7; -1 none) and its zeroing, `{z}`: the instruction's InstrCore::mask and kEvexZeroing.
    int8_t  writeMask = -1;
    bool    zeroMasking = false;
};

// Stack-local declaration inside an `#asm` block :
//
//     #asm { local i64 scratch; local m128 shuf; ... MOV rax, [scratch]; }
//
// Reserves a slot in the host function's frame ; the block references
// the slot via `[name]` inside a memory-operand slot, and the encoder
// resolves that to `[rbp - N]` at emit time.
struct AsmLocal {
    ISymbol name;
    ISymbol typeName;   // "i64" (8B), "m128", ...
};

struct AsmBlockData {
    AsmMode mode = AsmMode::SHIM;
    std::vector<AsmConstraint> constraints;
    std::vector<AsmLocal>      locals;
    std::vector<AsmInstr>      instructions;

    AsmBlockData() = default;
    ~AsmBlockData() {}
};


// Macro kernel.

// `quote { body }` -- a template literal whose body is normal Phorm AST,
// optionally with SPLICE_EXPR / SPLICE_LIST_EXPR placeholders inside.
// Splice conversion mode. `$x` carries Identity -- the fill is
// already a Syntax, splice as-is. `#x` (the string-splice sigil) carries
// a mode determined at parse-time by the splice's grammatical position;
// applyFills calls the matching conversion on the (string) fill value
// before substituting.
enum class SpliceMode {
    Identity,    // $x       — input is Syntax, splice as-is
    ParseExpr,   // #x       in expression position
    ParseStmt,   // #x / #@x in statement (list) position
    ParseType,   // #x       in type position
    IdentName,   // #x       in name position (lift string to IDENTIFIER)
};

// The body may hold `$x`/`$@xs` splice placeholders. It is held INLINE
// here as the AST's source of truth -- it has to survive across module/compile boundaries (when a
// handler defined in one module is invoked at comptime in another
// module's compile, the body's still the same AST node it was at
// handler-compile time). The SyntaxArena holds runtime-instantiated
// copies (and lifted-literal Syntax values), keyed by handles that are
// valid only within ONE comptime-evaluation run — IRGen for QUOTE_EXPR
// emits an inline register-then-instantiate sequence so the template
// gets bound to a handle in the CURRENT arena every time, rather than
// relying on a cross-compile-stable handle.
struct QuoteExprData {
    std::unique_ptr<Node> body;
    TypeInfo::ConstPointer inferredType = nullptr;   // always t_syntax post type-check
    // Fill expressions extracted from the splice placeholders inside the
    // body during type-check. fillExprs[k] is the user-source operand of
    // the SPLICE_EXPR / SPLICE_LIST_EXPR with slot == k. At IRGen time
    // QUOTE_EXPR emits a CALL(__syn_instantiate, template_id, lift(fill_0),
    // ..., lift(fill_n-1)) — each lift dispatches to __syn_*_lit based on
    // the fill's static type, or is an identity for Syntax-typed fills.
    std::vector<std::unique_ptr<Node>> fillExprs;
    // Parallel to fillExprs: did slot k come from SPLICE_LIST_EXPR (`$@xs`)
    // rather than SPLICE_EXPR (`$x`)? The TypeChecker QUOTE_EXPR case reads
    // this to know how to lower the fill: list splices get wrapped in
    // `__syn_list_lit(xs.ptr, len(xs))` so fillExprs[k] becomes a Syntax-
    // returning CALL; single splices are kept as-is and dispatched to the
    // matching `__syn_*_lit` by the IRGen lift path based on their static
    // type. The list-vs-single distinction at HOLE-FILL time
    // (fillHolesInPlace) reads the placeholder NodeKind directly —
    // SPLICE_LIST_EXPR placeholders trigger inline expansion of an
    // arena list entry into the parent's child sequence.
    std::vector<bool> isListSplice;
    // Parallel to fillExprs: the SpliceMode harvested from each
    // placeholder. Identity for `$x` / `$@xs`; non-Identity for the
    // `#x` family -- IRGen reads this to know it
    // must lift the fill via __syn_str_lit (and `data(&str)` first if
    // the fill is a `string` struct), and apply-time resolveSpliceFill
    // reads the placeholder's mode to pick the conversion.
    std::vector<SpliceMode> modes;
    // Has collectSplices already run on `body`? It MUST be tracked explicitly,
    // because collection is DESTRUCTIVE: it moves each placeholder's operand
    // out into fillExprs and leaves the SPLICE_EXPR's own `expr` null. Running
    // it a second time therefore harvests nulls rather than re-deriving the
    // fills, and a null fill reaches IRGen's lift loop as a null deref.
    // (`inferredType == nullptr` is not the same question: a checked body can
    // be revisited without its inferred types, e.g. after a pmod round-trip.)
    bool splicesCollected = false;
    explicit QuoteExprData(std::unique_ptr<Node> b) : body(std::move(b)) {}
    ~QuoteExprData() {}
};

// `$expr` placeholder inside a quote — only legal nested under a QUOTE_EXPR
// body. Two lifecycle states:
//   (1) Pre-lowering (user-source shape): `slot < 0`, `expr` holds the
//       user-written expression (e.g. `$n` → SpliceExprData{ expr: IDENT(n),
//       slot: -1 }). QUOTE_EXPR's type-check lowering pass walks the body,
//       assigns each splice a slot index in pre-order, peels `expr` out as
//       the fill argument, and stamps slot >= 0.
//   (2) Post-lowering (template shape): `slot >= 0`, `expr` is nullptr or
//       empty. The arena-stored template carries these as numbered holes;
//       __syn_instantiate fills them with the cloned literals built by the
//       lift call corresponding to that slot.
struct SpliceExprData {
    std::unique_ptr<Node> expr;
    int slot = -1;                         // -1 = pre-lowering; >= 0 = numbered hole
    SpliceMode mode = SpliceMode::Identity;
    explicit SpliceExprData(std::unique_ptr<Node> e) : expr(std::move(e)) {}
    ~SpliceExprData() {}
};

// `$@expr` placeholder inside a quote — same lifecycle as SpliceExprData
// but the fill is a Syntax[] whose elements splice in sequence at the
// placeholder position (statement sequence, call args, ...).
struct SpliceListExprData {
    std::unique_ptr<Node> expr;
    int slot = -1;
    SpliceMode mode = SpliceMode::Identity;
    explicit SpliceListExprData(std::unique_ptr<Node> e) : expr(std::move(e)) {}
    ~SpliceListExprData() {}
};

// `#graft <comptime-Syntax-expr>` — the structural splice directive. The
// type-checker comptime-evaluates sourceExpr (which must produce a Syntax
// handle), pulls the AST out of the arena, and stores the (typed) tree in
// resolvedExpr. Downstream passes treat this as a wrapper around
// resolvedExpr.
struct GraftDirectiveData {
    std::unique_ptr<Node> sourceExpr;     // expr returning Syntax
    std::unique_ptr<Node> resolvedExpr;   // populated by the type-checker

    // Type-alias variant: `using IDENT = #graft <expr>;`. At parse
    // time the parser registers a forward-declared struct under
    // `aliasName` (placeholder TypeInfo, kept in `boundTypePlaceholder`)
    // so subsequent code can reference the name. At type-check time,
    // expandGraftAtIndex sees `boundTypePlaceholder != nullptr`,
    // comptime-evals the source expression, dispatches on the
    // returned Syntax kind (STRUCT_DECL → finalize the placeholder
    // with the returned fields; TYPE_REF → defer for now), and
    // crucially does NOT splice statements into program.statements
    // — the directive's effect is purely the type binding.
    ISymbol aliasName;
    TypeInfo::ConstPointer boundTypePlaceholder = nullptr;

    explicit GraftDirectiveData(std::unique_ptr<Node> e)
        : sourceExpr(std::move(e)), resolvedExpr(nullptr) {}
    ~GraftDirectiveData() {}
};

// TYPE_REF — `parse_type(char*)` carrier. The single field `type` is
// the parsed TypeInfo*; cross-process stability comes from `astHash`
// hashing by `type->name` (an ISymbol) and `writeType/readType`
// translating the pointer through the per-process type registry, the
// same pattern CAST_EXPR's targetType uses. No children, no inferred
// type — TYPE_REF IS the type.
struct TypeRefData {
    TypeInfo::ConstPointer type = nullptr;
    explicit TypeRefData(TypeInfo::ConstPointer t) : type(t) {}
    ~TypeRefData() {}
};

// `#typesuffix T <suffix-tokens> = <rhs-type>;` -- user-registerable
// postfix type pattern. E.g.
//   #typesuffix T ! = Result<string, T>;     // int! -> Result<string, int>
// The binder (`T`) is local to this directive. The RHS is parsed as a
// type expression with the binder bound to TYPE_PARAM[0]; at use time
// the parser substitutes binder -> base into rhsType. Single-binder
// postfix only.
struct TypeSuffixDeclData {
    ISymbol binderName;                     // e.g. ISYM("T")
    std::vector<ISymbol> suffixTokens;      // e.g. [ISYM("!")] or [ISYM("=>")]
    TypeInfo::ConstPointer rhsType = nullptr; // RHS type with binder as TYPE_PARAM[0]
    ISymbol module;                         // defining module (for cross-module visibility)

    TypeSuffixDeclData(ISymbol binder, std::vector<ISymbol> toks,
                       TypeInfo::ConstPointer rhs, ISymbol mod)
        : binderName(binder), suffixTokens(std::move(toks)), rhsType(rhs), module(mod) {}
    ~TypeSuffixDeclData() {}
};

// ============================================================================
// Node Union
// ============================================================================

struct Node {
#ifdef _DEBUG
    // Custom allocator for faster debug builds (Release uses operator new)
    static void* operator new(size_t size) { return phorm_allocator_alloc(size); }
    static void operator delete(void* p) { phorm_allocator_free(p); }
#endif

    // Source location
    int line = 0;
    int column = 0;
    int endLine = 0;
    int endColumn = 0;
    // Buffer this node was parsed from. Defaults to 0 for synthesized nodes
    // that don't correspond to any user-visible source. Real parsed nodes
    // get this stamped from the producing Lexer via Parser::setLoc.
    int sourceId = 0;

    // Node type tag
    NodeKind kind;

    // The last statement a resolved `#if` spliced in place of itself. Whether it completes is
    // this build's or this instantiation's answer only: the statement after it is reached in
    // another, so it is not called unreachable (FlowWarningWalker::walkList).
    bool endsComptimeBranch = false;

    // Union of all node data types. The large ones, each rare next to the expressions, are
    // allocated apart and owned from here, so they do not set the size of every node.
    union {
        LiteralData literal;
        CharLiteralData charLiteral;
        StringLiteralData stringLiteral;
        NullLiteralData nullLiteral;
        BufferLiteralData bufferLiteral;
        StructLiteralData structLiteral;
        IdentifierData identifier;
        UnaryData unary;
        BinaryData binary;
        IncDecData incDec;          // PREFIX_INC_DEC, SUFFIX_INC_DEC
        CallData call;
        IndexData index;
        MemberAccessData memberAccess;
        LambdaData lambda;
        OwningPtr<ClosureData> closure;
        OwningPtr<CoroutineLiteralData> coroutineLiteral;
        BlockExprData blockExpr;
        EnumVariantExprData enumVariantExpr;
        ExprStmtData exprStmt;
        VarDeclData varDecl;
        BlockData block;
        OwningPtr<FunctionDeclData> functionDecl;
        ExternDeclData externDecl;
        OwningPtr<EnumDeclData> enumDecl;
        OwningPtr<StructDeclData> structDecl;
        ReturnStmtData returnStmt;
        IfStmtData ifStmt;
        IfExprData ifExpr;
        WhileStmtData whileStmt;
        DoStmtData doStmt;
        ForStmtData forStmt;
        RangeForStmtData rangeForStmt;
        BreakStmtData breakStmt;
        ContinueStmtData continueStmt;
        WithStmtData withStmt;
        OwningPtr<ForEachStmtData> forEachStmt;
        SwitchStmtData switchStmt;
        FallthroughStmtData fallthroughStmt;
        CastExprData castExpr;
        OwningPtr<CoroutineFunctionDeclData> coroutineFunctionDecl;
        YieldStmtData yieldStmt;
        GlobalVarDeclData globalVarDecl;

        // Actor data
        OwningPtr<ActorFunctionDeclData> actorFunctionDecl;
        SpawnExprData spawnExpr;
        SelfExprData selfExpr;
        MoveExprData moveExpr;

        // Module system data
        ImportDeclData importDecl;
        ExportDeclData exportDecl;
        RunExprData runExpr;
        AssertDirectiveData assertDirective;
        ComptimeIfData comptimeIf;
        ComptimeSwitchData comptimeSwitch;
        OwningPtr<TypeSuffixDeclData> typeSuffixDecl;
        // Macro kernel.
        OwningPtr<QuoteExprData> quoteExpr;
        SpliceExprData spliceExpr;
        SpliceListExprData spliceListExpr;
        GraftDirectiveData graftDirective;
        TypeRefData typeRef;
        FieldDeclData fieldDecl;
        TypeApplyData typeApply;
        DecoratorDeclData decoratorDecl;
        OwningPtr<AsmBlockData> asmBlock;
    };

    // Constructor (private - use factory methods)
private:
    explicit Node(NodeKind k) : kind(k) { countLiveNode(1); }

    // Process-wide live-node tally for `--flag mem-report`, `mem-report-after` and
    // `import-use`, zero without one of them: every Node is built by the one ctor
    // above and freed by `~Node`, so the pair is exact.
    static void countLiveNode(int64_t delta);

public:
    static int64_t liveNodeCount();

public:
    // Destructor - CRITICAL: Must manually destruct active union member
    ~Node();

    // Move every directly-owned child into `out`. The destructor uses this to
    // tear a tree down ITERATIVELY -- see ast.cpp for why recursion here is a
    // stack overflow on deep expressions, and why the switch has no `default:`.
    void takeChildren(std::vector<std::unique_ptr<Node>>& out);

    // Delete copy/move constructors/assignment (unique_ptr manages lifetime)
    Node(const Node&) = delete;
    Node& operator=(const Node&) = delete;
    Node(Node&&) = delete;
    Node& operator=(Node&&) = delete;

    // ========================================================================
    // Factory Methods
    // ========================================================================

    static std::unique_ptr<Node> makeLiteral(ISymbol value,
                                             TypeInfo::ConstPointer type) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::LITERAL));
        new (&node->literal) LiteralData(value, type);
        return node;
    }

    static std::unique_ptr<Node> makeCharLiteral(ISymbol value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CHAR_LITERAL));
        new (&node->charLiteral) CharLiteralData(value);
        return node;
    }

    // Error-recovery placeholder. See NodeKind::ERROR_NODE docs. Callers in
    // the parser use this in place of `return nullptr` so downstream passes
    // (type checker, IR gen, serializers) can walk broken trees without
    // null-checking every child.
    static std::unique_ptr<Node> makeError() {
        return std::unique_ptr<Node>(new Node(NodeKind::ERROR_NODE));
    }

    static std::unique_ptr<Node> makeStringLiteral(ISymbol value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::STRING_LITERAL));
        new (&node->stringLiteral) StringLiteralData(value);
        return node;
    }

    static std::unique_ptr<Node> makeNullLiteral(
        TypeInfo::ConstPointer type) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::NULL_LITERAL));
        new (&node->nullLiteral) NullLiteralData(type);
        return node;
    }

    static std::unique_ptr<Node> makeBufferLiteral(
        std::vector<std::unique_ptr<Node>> elements,
        TypeInfo::ConstPointer type) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::BUFFER_LITERAL));
        new (&node->bufferLiteral) BufferLiteralData(std::move(elements), type);
        return node;
    }

    static std::unique_ptr<Node> makeStructLiteral(
        ISymbol typeName,
        std::vector<std::unique_ptr<Node>> fieldValues,
        TypeInfo::ConstPointer type,
        ISymbol module) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::STRUCT_LITERAL));
        new (&node->structLiteral) StructLiteralData(
            typeName, std::move(fieldValues), type, module);
        return node;
    }

    static std::unique_ptr<Node> makeIdentifier(ISymbol name) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::IDENTIFIER));
        // Ensure identifier names are always interned for consistent hash lookups
        new (&node->identifier) IdentifierData(name);
        return node;
    }

    static std::unique_ptr<Node> makeUnary(ISymbol lexeme,
                                            std::unique_ptr<Node> operand) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::UNARY));
        new (&node->unary) UnaryData(lexeme, std::move(operand));
        return node;
    }

    static std::unique_ptr<Node> makeBinary(ISymbol lexeme,
                                             std::unique_ptr<Node> left,
                                             std::unique_ptr<Node> right) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::BINARY));
        new (&node->binary) BinaryData(lexeme, std::move(left),
                                       std::move(right));
        return node;
    }

    static std::unique_ptr<Node> makePrefixIncDec(ISymbol op,
                                                   std::unique_ptr<Node> operand) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::PREFIX_INC_DEC));
        new (&node->incDec) IncDecData(op, std::move(operand));
        return node;
    }

    static std::unique_ptr<Node> makeSuffixIncDec(ISymbol op,
                                                   std::unique_ptr<Node> operand) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SUFFIX_INC_DEC));
        new (&node->incDec) IncDecData(op, std::move(operand));
        return node;
    }

    static std::unique_ptr<Node> makeCall(std::unique_ptr<Node> callee,
                                           std::vector<std::unique_ptr<Node>> args) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CALL));
        new (&node->call) CallData(std::move(callee), std::move(args));
        return node;
    }

    static std::unique_ptr<Node> makeIndex(std::unique_ptr<Node> array,
                                            std::unique_ptr<Node> index) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::INDEX));
        new (&node->index) IndexData(std::move(array), std::move(index));
        return node;
    }

    static std::unique_ptr<Node> makeIndex(std::unique_ptr<Node> array,
                                            std::vector<std::unique_ptr<Node>> indices) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::INDEX));
        new (&node->index) IndexData(std::move(array), std::move(indices));
        return node;
    }

    static std::unique_ptr<Node> makeMemberAccess(std::unique_ptr<Node> object,
                                                   ISymbol member) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::MEMBER_ACCESS));
        new (&node->memberAccess) MemberAccessData(std::move(object), member);
        return node;
    }

    static std::unique_ptr<Node> makeLambda(std::vector<ISymbol> names,
                                             TypeInfo::ConstPointer type,
                                             std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::LAMBDA));
        new (&node->lambda) LambdaData(std::move(names), type, std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeClosure(std::vector<ISymbol> paramNames,
                                              TypeInfo::ConstPointer type,
                                              std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CLOSURE));
        new (&node->closure) OwningPtr<ClosureData>(
            std::make_unique<ClosureData>(std::move(paramNames), type, std::move(body)));
        return node;
    }

    static std::unique_ptr<Node> makeCoroutineLiteral(std::vector<ISymbol> paramNames,
                                                       TypeInfo::ConstPointer type,
                                                       TypeInfo::ConstPointer yieldType,
                                                       TypeInfo::ConstPointer messageType,
                                                       std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::COROUTINE_LITERAL));
        new (&node->coroutineLiteral) OwningPtr<CoroutineLiteralData>(
            std::make_unique<CoroutineLiteralData>(
                std::move(paramNames), type, yieldType, messageType, std::move(body)));
        return node;
    }

    static std::unique_ptr<Node> makeBlockExpr(
        std::vector<std::unique_ptr<Node>> statements) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::BLOCK_EXPR));
        new (&node->blockExpr) BlockExprData(std::move(statements));
        return node;
    }

    static std::unique_ptr<Node> makeEnumVariantExpr(
        ISymbol enumName, ISymbol variantName, std::unique_ptr<Node> payload,
        ISymbol module) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::ENUM_VARIANT_EXPR));
        new (&node->enumVariantExpr) EnumVariantExprData(
            enumName, variantName, std::move(payload), module);
        return node;
    }

    static std::unique_ptr<Node> makeExprStmt(std::unique_ptr<Node> expr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::EXPR_STMT));
        new (&node->exprStmt) ExprStmtData(std::move(expr));
        return node;
    }

    static std::unique_ptr<Node> makeVarDecl(TypeInfo::ConstPointer typeInfo,
                                              ISymbol name,
                                              bool isConst,
                                              std::unique_ptr<Node> init) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::VAR_DECL));
        // Ensure variable names are always interned for consistent symbol table lookups
        new (&node->varDecl) VarDeclData(typeInfo, name, isConst,
                                         std::move(init));
        return node;
    }

    static std::unique_ptr<Node> makeBlock(
        std::vector<std::unique_ptr<Node>> statements) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::BLOCK));
        new (&node->block) BlockData(std::move(statements));
        return node;
    }

    static std::unique_ptr<Node> makeFunctionDecl(
        ISymbol name,
        TypeInfo::ConstPointer type,
        std::vector<ISymbol> paramNames,
        std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FUNCTION_DECL));
        // An ordinary function is not an operator, so `fixity` carries no
        // meaning here; Fixity has no "none", and INFIX is the inert choice
        // every non-operator path already reads past.
        new (&node->functionDecl) OwningPtr<FunctionDeclData>(
            std::make_unique<FunctionDeclData>(name, type, std::move(paramNames), std::move(body),
                                               /*isOperator=*/false, Fixity::INFIX));
        return node;
    }

    static std::unique_ptr<Node> makeOperatorDecl(
        ISymbol lexeme,
        TypeInfo::ConstPointer type,
        std::vector<ISymbol> paramNames,
        std::unique_ptr<Node> body,
        Fixity fixity) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FUNCTION_DECL));
        new (&node->functionDecl) OwningPtr<FunctionDeclData>(
            std::make_unique<FunctionDeclData>(lexeme, type, std::move(paramNames), std::move(body),
                                               /*isOperator=*/true, fixity));
        return node;
    }

    static std::unique_ptr<Node> makeExternDecl(
        ISymbol name,
        TypeInfo::ConstPointer type,
        ISymbol libraryPath,
        ISymbol alias,
        bool isVariadic) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::EXTERN_DECL));
        new (&node->externDecl) ExternDeclData(name, type, libraryPath, alias, isVariadic);
        return node;
    }

    static std::unique_ptr<Node> makeEnumDecl(ISymbol name,
                                               TypeInfo::ConstPointer tagType,
                                               std::vector<Variant> variants) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::ENUM_DECL));
        new (&node->enumDecl) OwningPtr<EnumDeclData>(
            std::make_unique<EnumDeclData>(name, tagType, std::move(variants)));
        return node;
    }

    static std::unique_ptr<Node> makeStructDecl(ISymbol name) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::STRUCT_DECL));
        new (&node->structDecl) OwningPtr<StructDeclData>(std::make_unique<StructDeclData>(name));
        return node;
    }

    static std::unique_ptr<Node> makeReturnStmt(std::unique_ptr<Node> value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::RETURN_STMT));
        new (&node->returnStmt) ReturnStmtData(std::move(value));
        return node;
    }

    static std::unique_ptr<Node> makeCallerReturnStmt(std::unique_ptr<Node> value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CALLER_RETURN_STMT));
        new (&node->returnStmt) ReturnStmtData(std::move(value));
        return node;
    }

    static std::unique_ptr<Node> makeIfStmt(std::unique_ptr<Node> condition,
                                             std::unique_ptr<Node> thenBranch,
                                             std::unique_ptr<Node> elseBranch) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::IF_STMT));
        new (&node->ifStmt) IfStmtData(std::move(condition), std::move(thenBranch),
                                       std::move(elseBranch));
        return node;
    }

    static std::unique_ptr<Node> makeIfExpr(std::unique_ptr<Node> condition,
                                             std::unique_ptr<Node> thenBranch,
                                             std::unique_ptr<Node> elseBranch) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::IF_EXPR));
        new (&node->ifExpr) IfExprData(std::move(condition), std::move(thenBranch),
                                       std::move(elseBranch));
        return node;
    }

    static std::unique_ptr<Node> makeWhileStmt(std::unique_ptr<Node> condition,
                                                std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::WHILE_STMT));
        new (&node->whileStmt) WhileStmtData(std::move(condition), std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeDoStmt(std::unique_ptr<Node> condition,
                                             std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::DO_STMT));
        new (&node->doStmt) DoStmtData(std::move(condition), std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeForStmt(std::unique_ptr<Node> init,
                                              std::unique_ptr<Node> condition,
                                              std::unique_ptr<Node> increment,
                                              std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FOR_STMT));
        new (&node->forStmt) ForStmtData(std::move(init), std::move(condition),
                                          std::move(increment), std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeRangeForStmt(std::unique_ptr<Node> start,
                                                   std::unique_ptr<Node> end,
                                                   bool inclusive,
                                                   ISymbol varName,
                                                   std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::RANGE_FOR_STMT));
        new (&node->rangeForStmt) RangeForStmtData(std::move(start), std::move(end),
                                                    inclusive, varName, std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeBreakStmt(ISymbol label,
                                                std::unique_ptr<Node> value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::BREAK_STMT));
        new (&node->breakStmt) BreakStmtData(label, std::move(value));
        return node;
    }

    static std::unique_ptr<Node> makeContinueStmt(ISymbol label) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CONTINUE_STMT));
        new (&node->continueStmt) ContinueStmtData(label);
        return node;
    }

    static std::unique_ptr<Node> makeWithStmt(std::unique_ptr<Node> object,
                                               std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::WITH_STMT));
        new (&node->withStmt) WithStmtData(std::move(object), std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeForEachStmt(std::unique_ptr<Node> source,
                                                  ISymbol elementName,
                                                  ISymbol indexName,
                                                  bool hasIndex,
                                                  bool isConst,
                                                  std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FOREACH_STMT));
        new (&node->forEachStmt) OwningPtr<ForEachStmtData>(
            std::make_unique<ForEachStmtData>(std::move(source), elementName,
                                              indexName, hasIndex, isConst, std::move(body)));
        return node;
    }

    static std::unique_ptr<Node> makeSwitchStmt(std::unique_ptr<Node> expr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SWITCH_STMT));
        new (&node->switchStmt) SwitchStmtData(std::move(expr));
        return node;
    }

    static std::unique_ptr<Node> makeFallthroughStmt() {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FALLTHROUGH_STMT));
        new (&node->fallthroughStmt) FallthroughStmtData();
        return node;
    }

    static std::unique_ptr<Node> makeCastExpr(TypeInfo::ConstPointer targetType, std::unique_ptr<Node> operand) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::CAST_EXPR));
        new (&node->castExpr) CastExprData(targetType, std::move(operand));
        return node;
    }

    static std::unique_ptr<Node> makeCoroutineFunctionDecl(
        ISymbol name,
        TypeInfo::ConstPointer type,
        TypeInfo::ConstPointer yieldType,
        TypeInfo::ConstPointer messageType,
        std::vector<ISymbol> paramNames,
        std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::COROUTINE_FUNCTION_DECL));
        new (&node->coroutineFunctionDecl) OwningPtr<CoroutineFunctionDeclData>(
            std::make_unique<CoroutineFunctionDeclData>(
                name, type, yieldType, messageType, std::move(paramNames), std::move(body)));
        return node;
    }

    static std::unique_ptr<Node> makeYieldStmt(std::unique_ptr<Node> value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::YIELD_STMT));
        new (&node->yieldStmt) YieldStmtData(std::move(value));
        return node;
    }

    static std::unique_ptr<Node> makeGlobalVarDecl(
        TypeInfo::ConstPointer typeInfo,
        ISymbol name,
        bool isConst,
        bool isThreadlocal,
        std::unique_ptr<Node> init) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::GLOBAL_VAR_DECL));
        new (&node->globalVarDecl) GlobalVarDeclData(typeInfo, name, isConst,
                                                      isThreadlocal,
                                                      std::move(init));
        return node;
    }

    // Actor factory methods
    static std::unique_ptr<Node> makeActorFunctionDecl(
        ISymbol name,
        TypeInfo::ConstPointer type,
        TypeInfo::ConstPointer messageType,
        std::vector<ISymbol> paramNames,
        std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::ACTOR_FUNCTION_DECL));
        new (&node->actorFunctionDecl) OwningPtr<ActorFunctionDeclData>(
            std::make_unique<ActorFunctionDeclData>(
                name, type, messageType, std::move(paramNames), std::move(body)));
        return node;
    }

    static std::unique_ptr<Node> makeSpawnExpr(
        std::unique_ptr<Node> actorExpr,
        std::vector<std::unique_ptr<Node>> args,
        int32_t stackSizeKB) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SPAWN_EXPR));
        new (&node->spawnExpr) SpawnExprData(std::move(actorExpr), std::move(args));
        node->spawnExpr.stackSizeKB = stackSizeKB;
        return node;
    }

    static std::unique_ptr<Node> makeSelfExpr() {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SELF_EXPR));
        new (&node->selfExpr) SelfExprData();
        return node;
    }

    static std::unique_ptr<Node> makeMoveExpr(std::unique_ptr<Node> value) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::MOVE_EXPR));
        new (&node->moveExpr) MoveExprData(std::move(value));
        return node;
    }

    // Module system factory methods
    static std::unique_ptr<Node> makeImportDecl(ISymbol modulePath, ISymbol alias) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::IMPORT_DECL));
        new (&node->importDecl) ImportDeclData(modulePath, alias);
        return node;
    }

    static std::unique_ptr<Node> makeExportDecl(std::unique_ptr<Node> declaration) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::EXPORT_DECL));
        new (&node->exportDecl) ExportDeclData(std::move(declaration));
        return node;
    }

    static std::unique_ptr<Node> makeRunExpr(std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::RUN_EXPR));
        new (&node->runExpr) RunExprData(std::move(body));
        return node;
    }

    static std::unique_ptr<Node> makeAssertDirective(std::unique_ptr<Node> condition, ISymbol message) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::ASSERT_DIRECTIVE));
        new (&node->assertDirective) AssertDirectiveData(std::move(condition), message);
        return node;
    }

    static std::unique_ptr<Node> makeComptimeIf(std::unique_ptr<Node> condition,
                                                  std::unique_ptr<Node> thenBranch,
                                                  std::unique_ptr<Node> elseBranch) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::COMPTIME_IF));
        new (&node->comptimeIf) ComptimeIfData(std::move(condition), std::move(thenBranch),
                                                std::move(elseBranch));
        return node;
    }

    static std::unique_ptr<Node> makeComptimeSwitch(std::unique_ptr<Node> expr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::COMPTIME_SWITCH));
        new (&node->comptimeSwitch) ComptimeSwitchData(std::move(expr));
        return node;
    }

    static std::unique_ptr<Node> makeTypeSuffixDecl(ISymbol binder,
                                                    std::vector<ISymbol> suffixTokens,
                                                    TypeInfo::ConstPointer rhsType,
                                                    ISymbol module) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::TYPESUFFIX_DECL));
        new (&node->typeSuffixDecl) OwningPtr<TypeSuffixDeclData>(
            std::make_unique<TypeSuffixDeclData>(binder, std::move(suffixTokens), rhsType, module));
        return node;
    }

    // Macro kernel factories.
    static std::unique_ptr<Node> makeQuoteExpr(std::unique_ptr<Node> body) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::QUOTE_EXPR));
        new (&node->quoteExpr) OwningPtr<QuoteExprData>(
            std::make_unique<QuoteExprData>(std::move(body)));
        return node;
    }
    static std::unique_ptr<Node> makeSpliceExpr(std::unique_ptr<Node> expr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SPLICE_EXPR));
        new (&node->spliceExpr) SpliceExprData(std::move(expr));
        return node;
    }
    static std::unique_ptr<Node> makeSpliceListExpr(std::unique_ptr<Node> expr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::SPLICE_LIST_EXPR));
        new (&node->spliceListExpr) SpliceListExprData(std::move(expr));
        return node;
    }
    static std::unique_ptr<Node> makeGraftDirective(std::unique_ptr<Node> sourceExpr) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::GRAFT_DIRECTIVE));
        new (&node->graftDirective) GraftDirectiveData(std::move(sourceExpr));
        return node;
    }
    static std::unique_ptr<Node> makeTypeRef(TypeInfo::ConstPointer type) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::TYPE_REF));
        new (&node->typeRef) TypeRefData(type);
        return node;
    }
    static std::unique_ptr<Node> makeFieldDecl(ISymbol name,
                                                TypeInfo::ConstPointer type) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::FIELD_DECL));
        new (&node->fieldDecl) FieldDeclData(name, type);
        return node;
    }
    // A DECLARATION'S NAME AND TYPE, whichever of the declaring kinds it is.
    //
    // `FieldDeclData` is a STRICT SUBSET of `VarDeclData` -- same `name`, `typeInfo`,
    // `scopeSet`, `nameExpr`, `typeExpr`, with VarDecl adding `isConst`/`noInit`/
    // `init`. So a field list holding either kind is not a type confusion to be
    // converted away; the two genuinely are the same declaration in different
    // positions, and a reader that only wants the name and the type should not have
    // to care.
    //
    // Asking is cheaper than converting: no allocation, nothing moved out of the
    // source node, and it works on a const node.
    static ISymbol declName(const Node& n) {
        return n.kind == NodeKind::FIELD_DECL ? n.fieldDecl.name : n.varDecl.name;
    }
    static TypeInfo::ConstPointer declType(const Node& n) {
        return n.kind == NodeKind::FIELD_DECL ? n.fieldDecl.typeInfo : n.varDecl.typeInfo;
    }
    static bool isDeclaring(const Node& n) {
        return n.kind == NodeKind::FIELD_DECL || n.kind == NodeKind::VAR_DECL;
    }

    // The conversion, for the one caller that needs a real FIELD_DECL NODE in the
    // list rather than an answer about it: macro expansion rewrites the spliced
    // VAR_DECL fills in place. The carriers move, so the source node is spent.
    static std::unique_ptr<Node> makeFieldDeclFromVarDecl(Node& vd) {
        auto f = makeFieldDecl(vd.varDecl.name, vd.varDecl.typeInfo);
        f->line = vd.line;
        f->column = vd.column;
        if (vd.varDecl.nameExpr) f->fieldDecl.nameExpr = std::move(vd.varDecl.nameExpr);
        if (vd.varDecl.typeExpr) f->fieldDecl.typeExpr = std::move(vd.varDecl.typeExpr);
        f->fieldDecl.scopeSet = vd.varDecl.scopeSet;
        return f;
    }
    static std::unique_ptr<Node> makeTypeApply(ISymbol templateName,
                                                ISymbol templateModule) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::TYPE_APPLY));
        new (&node->typeApply) TypeApplyData(templateName, templateModule);
        return node;
    }
    static std::unique_ptr<Node> makeDecoratorDecl(std::unique_ptr<Node> decoratorExpr,
                                                    std::unique_ptr<Node> decoratedDecl) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::DECORATOR_DECL));
        new (&node->decoratorDecl) DecoratorDeclData(std::move(decoratorExpr),
                                                      std::move(decoratedDecl));
        return node;
    }

    static std::unique_ptr<Node> makeAsmBlock(AsmMode mode,
                                              std::vector<AsmConstraint> constraints,
                                              std::vector<AsmInstr> instructions,
                                              std::vector<AsmLocal> locals) {
        auto node = std::unique_ptr<Node>(new Node(NodeKind::ASM_BLOCK));
        new (&node->asmBlock) OwningPtr<AsmBlockData>(std::make_unique<AsmBlockData>());
        node->asmBlock->mode         = mode;
        node->asmBlock->constraints  = std::move(constraints);
        node->asmBlock->locals       = std::move(locals);
        node->asmBlock->instructions = std::move(instructions);
        return node;
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================

    void setLocation(int l, int c) {
        line = l;
        column = c;
        endLine = l;
        endColumn = c;
    }

    void setLocation(int sLine, int sCol, int eLine, int eCol) {
        line = sLine;
        column = sCol;
        endLine = eLine;
        endColumn = eCol;
    }

    SourceLocation getLocation() const {
        return SourceLocation(line, column, endLine, endColumn, sourceId);
    }

    // A loop's label (`name:` before it), or null for a node that is not a loop. The one place
    // that knows which kinds are loops, for the parser, cloning, serialization and IRGen.
    ISymbol* loopLabel() { return const_cast<ISymbol*>(std::as_const(*this).loopLabel()); }
    const ISymbol* loopLabel() const {
        switch (kind) {
        case NodeKind::WHILE_STMT:     return &whileStmt.label;
        case NodeKind::DO_STMT:        return &doStmt.label;
        case NodeKind::FOR_STMT:       return &forStmt.label;
        case NodeKind::RANGE_FOR_STMT: return &rangeForStmt.label;
        case NodeKind::FOREACH_STMT:   return &forEachStmt->label;
        default:                       return nullptr;
        }
    }
    ISymbol loopLabelOf() const { return loopLabel() ? *loopLabel() : ISymbol(); }
    // A loop's body (null for a node that is not a loop, or a loop without one).
    const Node* loopBody() const {
        switch (kind) {
        case NodeKind::WHILE_STMT:     return whileStmt.body.get();
        case NodeKind::DO_STMT:        return doStmt.body.get();
        case NodeKind::FOR_STMT:       return forStmt.body.get();
        case NodeKind::RANGE_FOR_STMT: return rangeForStmt.body.get();
        case NodeKind::FOREACH_STMT:   return forEachStmt->body.get();
        default:                       return nullptr;
        }
    }

    // Expression-specific helpers
    bool isLValue() const {
        switch (kind) {
        case NodeKind::IDENTIFIER:
        case NodeKind::MEMBER_ACCESS:
        case NodeKind::INDEX:
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            return true;
        case NodeKind::UNARY:
            return unary.lexeme == sym::OP_STAR;  // dereference is lvalue
        default:
            return false;
        }
    }

    // Root identifier of an lvalue chain: `n`, `p.x`, `a[i].y` and `p.x[i].z`
    // all root at `n` / `p` / `a` / `p`. Returns a default ISymbol (index 0)
    // when the chain does not bottom out in a plain identifier.
    //
    // Two callers need "which variable does this lvalue ultimately name": the
    // inliner, deciding whether a body writes through a parameter, and
    // analyzeForInline's `return &IDENT.chain` guard. This is the shared walk,
    // and it covers INDEX as well as MEMBER_ACCESS, so `return &a[i].x` is
    // caught too.
    ISymbol lvalueRootIdent() const {
        const Node* n = this;
        while (n) {
            switch (n->kind) {
            case NodeKind::IDENTIFIER:    return n->identifier.name;
            case NodeKind::MEMBER_ACCESS: n = n->memberAccess.object.get(); break;
            case NodeKind::INDEX:         n = n->index.array.get();         break;
            default:                      return ISymbol();
            }
        }
        return ISymbol();
    }

    // Clone method (preserves source location). cloneImpl() builds the
    // structural copy; clone() wraps it to copy line/column/sourceId so
    // diagnostics on cloned ASTs and identity-by-location lookups work.
    std::unique_ptr<Node> clone() const;

    // Macro kernel — clear what type checking wrote (inferred types, resolved callees)
    // recursively, so a body stored in the TemplateStore hashes the same from any compile
    // and the use site's checker resolves it afresh. See ast.cpp's stripTypeInfoRec.
    void stripTypeInfo();
    // Every node of this subtree in buffer `from` names buffer `to` instead: a module's quote,
    // stored for other compiles, names the module's source as a decoded one does.
    void retagSource(int from, int to);

    // Calls `fn` on every direct child, for EVERY NodeKind -- the same children
    // cloneImpl copies. A walk that must not miss a subtree (a callee set, say) uses
    // this rather than a hand-written switch with a `default: break`.
    void forEachChild(const std::function<void(const Node&)>& fn) const;
    // Every OWNED child slot, null ones included -- the one statement of which members own
    // nodes, so forEachChild and takeChildren cannot disagree about it. A NodeKind without a
    // case throws rather than silently skipping its children.
    void forEachChildSlot(const std::function<void(std::unique_ptr<Node>&)>& fn);
    // Every node of this subtree with no position (line 0) takes `at`'s: what a macro
    // expansion made is located at the use that expanded it, as C locates a macro's tokens.
    void locateUnlocated(const SourceLocation& at);

    // Does this subtree WRITE parameter `param`: assign or ++/-- through it, take its
    // address, or hand it to a callee that can write back (auto-ref, or a by-value cleanup
    // type passed by reference)? Unrecognized shapes answer yes. `pointerValueOnly` asks
    // about the POINTER alone: a rebind, ++/--, `&param`, or auto-ref to a `T**`; a store
    // THROUGH it is not a write to it (gcc's unmodified_parm on a pointer parameter).
    bool writesParam(ISymbol param, bool pointerValueOnly, const TypeRegistry& types) const;

    // Calls `fn` on every non-null CallableInfo this node itself stores (a resolved call,
    // operator overload, or for-each iterator protocol). Children are not visited. Handed out
    // as stored, non-const: a caller that only reads still passes a `const CallableInfo*`
    // lambda, and one that updates registry state (the inline call-site census) needs no cast.
    void forEachStoredCallable(const std::function<void(CallableInfo*)>& fn) const;
    std::unique_ptr<Node> cloneImpl() const;
    std::unique_ptr<Node> cloneStmtKinds() const;
    std::unique_ptr<Node> cloneDeclKinds() const;

    // Print method for debugging
    void print(int indent, std::ostream& os) const;
    // print's kinds past the expressions (ast.cpp): statements, then declarations and the
    // directive kinds.
    void printStmtKinds(int indent, std::ostream& os) const;
    void printDeclKinds(int indent, std::ostream& os) const;

    // Emit this node as Phorm source (best-effort).
    // Used by `phorm --expand-macros` so handler authors see what their
    // macro produced in the language they wrote it in. Covers the common
    // top-level decls + body forms; rare kinds fall through to a
    // `/* AST:<kind> */` placeholder.
    void prettyPrint(int indent, std::ostream& os) const;

    // JSON serialization — mirrors print() but emits a compact object suitable
    // for the LSP / tooling consumers. Implemented in ast_json.cpp.
    void toJson(std::ostream& os) const;

    // Binary serialization
    void serialize(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const;
    static std::unique_ptr<Node> deserialize(const uint8_t* data, size_t& offset,
                                              size_t dataSize, AstDeserializeContext& ctx);
    // Their payloads past the expressions (ast_ser_des.cpp): statements and declarations,
    // then the module, compile-time, macro and asm kinds.
    void serializeStmtKinds(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const;
    void serializeMetaKinds(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const;
    static std::unique_ptr<Node> deserializeStmtKinds(NodeKind nk, const uint8_t* d, size_t& o,
                                                      size_t sz, AstDeserializeContext& ctx);
    static std::unique_ptr<Node> deserializeMetaKinds(NodeKind nk, const uint8_t* d, size_t& o,
                                                      size_t sz, AstDeserializeContext& ctx);
};

// ============================================================================
// Helper Functions
// ============================================================================

// A fresh owned rvalue can be MOVED (or materialised once into an owned slot);
// anything else is a borrow that must be deep-copied by the binding / re-borrowed
// by the loop. Richer than isOwnedExpression(kind): it also recognises a
// user-defined UNARY/BINARY operator returning a by-value managed result (`x!`,
// `s =~ re/.../g` -> Array<ReMatch>), and recurses through graft/block-expr/
// if-expr so an owned producer nested in those is recognised end-to-end.
//
// Shared by IRGen (genVarDecl move-vs-copy, genContainerFor source binding) and
// the type-checker for-loop desugar (checkForEachStmt): the desugar binds an
// owned source once into `__foreach_src` and clones a plain lvalue twice. Without
// the BINARY case a container-for over such a temporary (`for s =~ re/.../g : m`)
// would clone the source per begin/end accessor -> two distinct heap temporaries,
// mismatched begin/end -> use-after-free.
inline bool effectivelyOwnedExpr(const Node& n) {
    if (isOwnedExpression(n.kind)) return true;
    // A dereference `*ptr` is ALWAYS a borrow: the pointee is owned via the
    // underlying storage, never by the deref expression. This holds even when the
    // deref resolves an operator -- it DOES for a pointer to a managed struct
    // (`*(Array<double>*)` has a non-null resolvedOp), so the resolvedOp!=null test
    // alone misclassifies `*p` as owned, and the for-loop desugar then materialises
    // + drops it once, double-freeing the borrowed value (`for *get(map,k) : v`).
    // Exclude deref explicitly; the remaining test (resolvedOp + non-pointer
    // by-value type) still catches a real owned rvalue: a user unary operator
    // returning a fresh value (e.g. `operator-(Matrix)`).
    if (n.kind == NodeKind::UNARY)
        return n.unary.lexeme != sym::OP_STAR
            && n.unary.resolvedOp != nullptr
            && n.unary.inferredType
            && !n.unary.inferredType->isPointer();
    if (n.kind == NodeKind::BINARY)
        return n.binary.resolvedOp != nullptr
            && n.binary.inferredType
            && !n.binary.inferredType->isPointer();
    // A user operator[] returning by value, like the binary case; one returning `T*` is a borrow.
    if (n.kind == NodeKind::INDEX) return n.index.resultIsValue;
    if (n.kind == NodeKind::GRAFT_DIRECTIVE) {
        // Macro splice -- the actual AST sits in resolvedExpr. Recurse so
        // backtick/sigil-expanded expressions are classified by their shape.
        return n.graftDirective.resolvedExpr
            && effectivelyOwnedExpr(*n.graftDirective.resolvedExpr);
    }
    if (n.kind == NodeKind::BLOCK_EXPR) {
        const auto& stmts = n.blockExpr.statements;
        if (stmts.empty()) return false;
        const auto& last = *stmts.back();
        if (last.kind != NodeKind::EXPR_STMT) return false;
        if (last.exprStmt.expr->kind == NodeKind::IDENTIFIER) {
            ISymbol trailingName = last.exprStmt.expr->identifier.name;
            for (size_t i = 0; i + 1 < stmts.size(); ++i) {
                if (stmts[i]->kind == NodeKind::VAR_DECL &&
                    stmts[i]->varDecl.name == trailingName) {
                    return true;
                }
            }
        }
        return effectivelyOwnedExpr(*last.exprStmt.expr);
    }
    if (n.kind == NodeKind::IF_EXPR) {
        return effectivelyOwnedExpr(*n.ifExpr.thenBranch)
            && effectivelyOwnedExpr(*n.ifExpr.elseBranch);
    }
    return false;
}

// The expression designates EXISTING storage, so a binding or a return must copy out of it. An
// lvalue, except an index through a user operator[] that returns by value: that is a fresh result.
inline bool namesStorage(const Node& n) {
    if (n.kind == NodeKind::INDEX && n.index.resultIsValue) return false;
    return n.isLValue();
}

// Evaluating the expression again names the SAME storage and does nothing else: a variable,
// reached through members, derefs and indexes whose subscripts are variables or literals.
// The for-loop desugar may then write it twice (begin and end). Anything that calls -- a
// function, a user operator -- is evaluated once instead: `opt().value` twice would be two
// temporaries, with begin in the first, already dropped, and end in the second.
inline bool reevaluableStorage(const Node& n) {
    switch (n.kind) {
        case NodeKind::IDENTIFIER:
            return true;
        case NodeKind::MEMBER_ACCESS:
            return n.memberAccess.object && reevaluableStorage(*n.memberAccess.object);
        // A deref is a borrow even when it resolves an operator (see effectivelyOwnedExpr).
        case NodeKind::UNARY:
            return n.unary.lexeme == sym::OP_STAR
                && n.unary.operand && reevaluableStorage(*n.unary.operand);
        case NodeKind::INDEX: {
            if (n.index.resolvedOp != nullptr || !n.index.array) return false;
            if (!reevaluableStorage(*n.index.array)) return false;
            for (const auto& i : n.index.indices) {
                if (!i || (i->kind != NodeKind::IDENTIFIER && i->kind != NodeKind::LITERAL))
                    return false;
            }
            return true;
        }
        case NodeKind::GRAFT_DIRECTIVE:
            return n.graftDirective.resolvedExpr
                && reevaluableStorage(*n.graftDirective.resolvedExpr);
        default:
            return false;
    }
}

inline std::vector<std::unique_ptr<Node>> clone_node_vec(
    const std::vector<std::unique_ptr<Node>>& vec) {
    std::vector<std::unique_ptr<Node>> result;
    result.reserve(vec.size());
    for (const auto& ptr : vec) {
        result.push_back(ptr ? ptr->clone() : nullptr);
    }
    return result;
}

// ============================================================================
// Program Structure
// ============================================================================

struct Program {
    std::vector<std::unique_ptr<Node>> statements;
    // The module this source was parsed AS (Parser::setModuleName), empty for a script.
    // Carried with the program so every later stage agrees with the parser about it:
    // the parser registers the source's types under this module, and a checker that
    // registers its functions anywhere else splits a module's constructors from its
    // own type.
    ISymbol module;

    void print(int indent, std::ostream& os) const {
        ast_indent(indent, os);
        os << "Program\n";
        for (const auto& stmt : statements) {
            stmt->print(indent + 1, os);
        }
    }

    // JSON serialization (ast_json.cpp).
    void toJson(std::ostream& os) const;
};

// Prints the whole program to stdout (used by phorm.cpp).
inline void printAST(const Program& prog) {
    prog.print(0, std::cout);
}

class TypeRegistry;

// Read back the type the TypeChecker stamped on an expression node.
//
// The checker WRITES inferred types onto ~26 node kinds; this is the one reader,
// so no caller duplicates the switch (which drifts) or re-runs checkExpr (which
// re-runs overload resolution and can re-instantiate a generic). Defined in
// ast.cpp, beside the node definitions it reads; IRGen::getExprType delegates to it.
//
// `types` is needed only for CHAR_LITERAL / STRING_LITERAL, which store no type
// and are derived from the builtins. Returns nullptr for a node kind that
// carries no type -- callers must handle that rather than assume.
TypeInfo::ConstPointer exprInferredType(const Node& expr, const TypeRegistry& types);

// A specialization's value parameters as constants: `const size_t NAME = value;` for each,
// inserted at the top of `body` (a BLOCK) in declaration order, so the body reads them as ordinary
// locals that fold. One spelling for a generic function (TypeChecker) and a generic type's
// constructor or destructor (TypeRegistry). `sizeType` is the builtin size_t.
void prependValueParamConsts(Node& body, const std::vector<ISymbol>& names,
                             const std::vector<int64_t>& values, TypeInfo::ConstPointer sizeType);

