#pragma once

#include <transphorm/ast.h>  // includes callable_registry.h
#include <transphorm/borrow_infer.h>   // BorrowBody (held by value)
#include <transphorm/callable_registry.h>   // InlinePrice (held by value)
#include <transphorm/comptime_arena.h>
#include <transphorm/comptime_cond.h>   // VisibleModulesFn
#include <transphorm/diagnostic.h>
#include <transphorm/ISymbol.h>
#include <transphorm/phorm_attrs.h>   // PHORM_NOINLINE (the outlined checkExpr* members below)
#include <transphorm/type_info.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <sstream>
#include <filesystem>
#include <optional>

class TypeRegistry;
struct IR;
struct CompileContext;
class IRGen;
struct Runtime;           // phorm_runtime.h -- the compile this checks (owner_), by reference only
struct ModuleInterface;   // module_reader.h -- taken by reference only
struct AsmClobberDerivation;
struct InstrDesc;
struct AgreedSlotTypes;   // type_checker.cpp -- returned by value from a TypeChecker member
struct OverloadCandidate; // type_checker.cpp -- filled through a reference by a TypeChecker member

// =============================================================================
// LSP resolution sinks
// =============================================================================
// When the LSP path runs the type checker, it passes pointers to two output
// vectors. Resolution sites inside `check()` push records describing
// "this identifier resolved to that decl". UFCS records list every callable
// reachable from the current compile keyed by first-parameter type, so
// completion can answer "given an expression of type T, which dotted calls
// are valid". Both pointers are nullptr in the non-LSP path; the
// instrumentation is a single null check per resolution site.
//
// The alias class of a pointee for the pointer-cast rule (TypeChecker::scalarAliasClass).
enum class ScalarAliasClass : uint8_t { Other, IntOrPointer, Fp };

// Resolution kind constants — matched 1:1 on the Phorm side. Keep numeric
// values stable; the Phorm-side reader hardcodes them.
enum class ResolutionKind : int {
    None         = 0,
    Function     = 1,
    Struct       = 2,
    Enum         = 3,
    EnumVariant  = 4,
    Local        = 5,
    Parameter    = 6,
    Field        = 7,
    Global       = 8,
    Type         = 9,   // built-in or imported type referred to by name
};

struct ResolutionRecord {
    const Node* node;             // identifier/call/member/variant node
    int kind;                      // ResolutionKind value
    ISymbol declModule;            // module that owns the declaration; empty = current/builtin
    ISymbol typeName;              // inferred type's printable name (for hover)
};

struct UfcsRecord {
    TypeInfo::ConstPointer firstParamType;  // resolved to a blob type-index by the writer
    ISymbol funcName;
    ISymbol declModule;                      // empty for builtin / script-local
};

class TypeChecker {
public:
    using MapType = std::unordered_map<ISymbol, TypeInfo::ConstPointer>;
    using StringType = MapType::key_type;

    Runtime& owner_;            // the compile this checks; its comptime generator pipelines through it
    CompileContext& ctx;        // owns the registries + rodata/globals segments (per-Runtime)
    CallableRegistry& callables;  // = ctx.callables
    TypeRegistry& types;          // = ctx.types
    DiagnosticEngine& diag;

    struct Scope {
        MapType symbols;
        // Names declared here AS FUNCTIONS (a function, coroutine, actor or extern declaration),
        // not as variables: a parameter or local of function_ptr type is a different binding,
        // however its type compares with a same-named function's (bindsFunction).
        std::unordered_set<ISymbol> functions;
        // Each moved variable and where its first move is, which a later use's error points at.
        std::unordered_map<ISymbol, SourceLocation> movedVariables;
        // Names declared here as a container-for's BINDING (`for c : p`): a cursor into the
        // container, so passing one where a `u8*` is wanted hands over the container's own
        // slot. Refused at the call (validateAutoRefArgs).
        std::unordered_set<ISymbol> forEachBindings;
        // Names declared here as a by-value PARAMETER whose type needs cleanup: a borrow of
        // the caller's value (reference ch06), which outlives the return. Recorded from the
        // DECLARED type, since a `T&&` parameter's symbol is its referent type T.
        std::unordered_set<ISymbol> borrowedParams;
        // The local declarations (`T x ...;`) checked in this scope, by name: which node, and
        // its hygienic scope set. A second declaration of a name in one scope is refused
        // (checkVarDecl) -- unless its scope set differs (a macro's expansion is its own) or it
        // is the same node checked again.
        std::unordered_map<ISymbol, std::vector<std::pair<const Node*, ScopeSet>>> localDecls;
        // A LOOKUP BARRIER: `lookup` stops here instead of walking on to the
        // scopes outside. Set for the scope a GENERIC or INLINE body is
        // re-checked in, because that body is being checked at its
        // INSTANTIATION site -- with the caller's locals still on the stack --
        // and it must not see them.
        //
        // Without it a caller's `int status = ...` would capture the module
        // qualifier in `status.set_spans(...)` inside a generic defined in
        // another module, turning the call into UFCS on an int.
        //
        // Safe because these sites already inject what the body may
        // legitimately see -- its parameters and its defining module's globals
        // -- one declaration at a time.
        bool barrier = false;
    };
    std::vector<Scope> scopes;

    // Hygiene: a set-of-scopes binding table keyed by name, populated
    // alongside the `scopes` stack at known-tagged declaration sites
    // (VAR_DECL, FIELD_DECL, function params -- places where the
    // parser-tagged scopeSet travels with the AST node). Each entry
    // holds the parser scope set the binding was introduced in.
    // `lookup` tries it first and falls back to the `scopes` walk on a
    // miss; PHORM_HYGIENE_VERIFY=1 cross-checks the two.
    struct HygienicBinding {
        ISymbol name;
        ScopeSet scopeSet;
        TypeInfo::ConstPointer type;
    };
    std::vector<HygienicBinding> hygienicBindings_;

    // Hygiene: fresh scope ID source for macro expansions
    // (decorator expansion, __syn_instantiate). Lives in the type
    // checker's own ID range (1,000,000+) to avoid colliding with the
    // parser's IDs (typically < 10K). Each expansion call site draws
    // exactly one fresh ID; identifiers in the cloned template body
    // get this ID unioned into their scope set, while splice fills
    // retain their use-site scope sets unchanged.
    int nextExpansionScopeId_ = 1'000'000;
    int freshExpansionScopeId() { return nextExpansionScopeId_++; }
    const Node* currentFunction = nullptr;
    TypeInfo::ConstPointer closureReturnType = nullptr;  // Override return type when inside closure/lambda body
    // The literal whose body is being checked (closureReturnType set) is a coroutine: its `-> T`
    // is what it yields, so a bare `return;` ends it (checkReturnStmt).
    bool literalIsCoroutine_ = false;
    // The `return` being checked belongs to a coroutine (a coroutine function's body, or a
    // coroutine literal's, not a closure inside either): a bare `return;` ends the coroutine.
    bool returnEndsCoroutine() const;
    // The function body being checked: its parameter scope's index (SIZE_MAX outside one).
    size_t bodyScopeBase_ = SIZE_MAX;
    // The value of the `return` being checked, so a variant built as that whole value moves a
    // returned local into its payload (returnedLocalMoves).
    const Node* returnValueExpr_ = nullptr;
    int loopDepth = 0;  // Track loop nesting for break/continue validation
    std::vector<ISymbol> loopLabels_;   // each enclosing loop's label, innermost last (empty: none)
    int blockExprDepth = 0;  // Track block expression nesting for return validation
    int switchDepth = 0;  // Track switch nesting for fallthrough validation
    bool inCoroutine = false;  // Track if we're inside a coroutine function
    TypeInfo::ConstPointer currentYieldType = nullptr;  // The declared yield type for current coroutine
    TypeInfo::ConstPointer currentMessageType = nullptr;  // The declared message type for current coroutine (or nullptr)
    bool inActor = false;  // Track if we're inside an actor function
    int runExprDepth_ = 0;  // Track #run block nesting depth
    TypeInfo::ConstPointer runExprReturnType_ = nullptr;  // Inferred return type of current #run block
    // Did a `return` in the CURRENT #run block actually set that type? It has
    // to be tracked separately, because runExprReturnType_ is SEEDED with the
    // context's expected type for contextual typing -- so a non-null value
    // there does not mean a return produced it, and "nobody returned" is
    // otherwise indistinguishable from "returned exactly what was expected".
    bool runExprSawReturn_ = false;
    bool insideInlineFunction_ = false;  // Track if we're inside an #inline function body

    // The contextual checker state a TRANSPORTED or rechecked body is checked without: a body
    // checked mid-expression must neither inherit nor leak it. On construction the current
    // function becomes `body` and the block-expression depth, the #run return type and depth
    // and the closure return type are reset; insideInlineFunction_ is saved but left for the
    // caller to set (whether the body is inline is its call). All of it is restored on
    // destruction.
    struct BodyContextScope {
        TypeChecker& tc;
        const Node* function;
        int blockExprDepth;
        TypeInfo::ConstPointer runExprReturnType;
        int runExprDepth;
        TypeInfo::ConstPointer closureReturnType;
        bool insideInline;
        int loopDepth;                      // a body's break/continue are its own loops'
        std::vector<ISymbol> loopLabels;
        BodyContextScope(TypeChecker& checker, const Node* body);
        ~BodyContextScope();
        BodyContextScope(const BodyContextScope&) = delete;
        BodyContextScope& operator=(const BodyContextScope&) = delete;
    };

    // A lambda, closure or coroutine literal's body: its returns are its own, so for the
    // scope's life the closure return type is `returnType`, the block-expression depth zero
    // (each branch of a `?:` is a block expression, so a literal in one would have every
    // `return` refused), and no #run block encloses it (a literal inside `#run { ... }` would
    // have its returns checked as the block's), and no loop of the enclosing function around it
    // (a `break` in it cannot leave a loop outside it). All are restored on destruction.
    struct CallableLiteralScope {
        TypeChecker& tc;
        TypeInfo::ConstPointer closureReturnType;
        bool literalIsCoroutine;
        int blockExprDepth;
        TypeInfo::ConstPointer runExprReturnType;
        int runExprDepth;
        int loopDepth;
        std::vector<ISymbol> loopLabels;
        // `isCoroutine`: the literal is a coroutine (literalIsCoroutine_).
        CallableLiteralScope(TypeChecker& checker, TypeInfo::ConstPointer returnType, bool isCoroutine);
        ~CallableLiteralScope();
        CallableLiteralScope(const CallableLiteralScope&) = delete;
        CallableLiteralScope& operator=(const CallableLiteralScope&) = delete;
    };

    // Macro kernel. Owns the template ASTs that QUOTE_EXPR nodes
    // register at type-check time. Each registration returns a small integer
    // handle stamped on QuoteExprData.arenaHandle. GRAFT_DIRECTIVE and the
    // __syn_* comptime intrinsics fetch / clone / fill / store via this
    // arena. Lives on the TypeChecker because (a) registration happens
    // during type-check, (b) the arena dies with the type-checker so
    // handles never escape into a runtime image (the COMPTIME_ONLY rule on
    // `Syntax` enforces this at the type-system level too). The `body`
    // field on QuoteExprData stays as the serializable owner (.pmod writer
    // reaches in via writeNode); the arena holds clones for runtime
    // traversal.
    SyntaxArena syntaxArena_;


    // =========================================================================
    // Module System State
    // =========================================================================

    // Imported modules: qualifier -> module info (interface cached in ModuleLoader)
    struct ImportedModule {
        ISymbol originalName;           // Original module name
        ISymbol alias;                  // Alias (or same as originalName if no alias)
    };
    std::unordered_map<ISymbol, ImportedModule> importedModules_;

    // See setComptimeBaseIR -- parent IR seeding the comptime eval's data
    // segments; null when there is none.
    const IR* comptimeBaseIR_ = nullptr;

    // See setLifecycleGen — the module IRGen that owns comptimeBaseIR_ on the
    // module-compile path. The typechecker drives it to synthesize each finalized
    // enum's lifecycle into that persistent base before comptime evals, so the
    // throwaway evalIRs link to it instead of building (and then losing) their own.
    IRGen* lifecycleGen_ = nullptr;

    // Persistent comptime context. ONE comptime IRGen + IR
    // per module, created on the first #literal/#graft eval and reused across every
    // graft: the handler closure is materialised + O0-pipelined ONCE and later grafts
    // reuse it (a per-graft re-pipeline would dominate comptime cost). Phase-
    // separated from the artifact heldIR_ so comptime wrappers/closures never reach the
    // .pmod. finalizeComptimeEvals() nulls comptime-only ci->function and frees these
    // ONCE at end-of-typecheck, BEFORE generate()'s Pass 3.5 (else a comptime-compiled
    // specialization would dangle into the freed comptime IR).
    std::unique_ptr<IRGen> comptimeGen_;
    std::unique_ptr<IR>    comptimeIR_;
    // The top-level statements [0, comptimeSeededEnd_) whose globals that context holds. An eval
    // further down that can read this unit's globals adds the ones declared since.
    size_t comptimeSeededEnd_ = 0;
    void finalizeComptimeEvals();
    // The other modules whose code this unit's comptime evals ran (IR::comptimeRanModules),
    // gathered as the sandbox is torn down: the unit's pmod records their source hashes.
    std::unordered_set<ISymbol> comptimeRanModules_;
    // `buildsQueuedLifecycle`: the evaluator builds the destructors and copies the registry has
    // queued, for want of a module IR that holds them; else only what its code calls or drops.
    void startComptimeContext(Program& prefix, bool buildsQueuedLifecycle);

    // This unit's `#on_register` handlers and what they reach, checked and copied for the
    // evaluators that run them; null until checkOwnHookHandlers has, and if they hold an error.
    std::unique_ptr<Program> ownHookCode_;
    void checkOwnHookHandlers(Program& program);

    // Track unqualified function names -> set of modules that define them
    // If set has 1 entry: can use unqualified. If >1: must qualify (ambiguous).
    using ModuleSet = std::unordered_set<ISymbol>;
    std::unordered_map<ISymbol, ModuleSet> importedFunctionModules_;
    // Each imported global by name, unqualified and qualified: its module and its type as
    // declared, in import order. The global scope holds one binding per name, this unit's own
    // globals among them, so a body written in another module looks its globals up here
    // (transportedGlobal).
    std::unordered_map<ISymbol, std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>> importedGlobals_;

    // Exported symbols (for serialization)
    using SymbolSet = std::unordered_set<ISymbol>;
    struct Exports {
        SymbolSet callables;  // Functions and operators (unified like CallableRegistry)
        SymbolSet structs;
        SymbolSet enums;
        SymbolSet actors;
        SymbolSet globals;
        SymbolSet externs;    // local names of externs in an `export #from` block
    };
    Exports exports_;
    // Every name a TRANSPORTED body of this module mentions (identifiers, members, operators):
    // a generic's, which a consumer re-specializes, and an #inline function's, which a consumer
    // expands. Either is checked there as this module, so a private concrete function of such
    // a name is declared to importers: FN_PRIVATE in the interface, its body never removable.
    // Collected in registerDeclarations, before any body is checked.
    SymbolSet transportedMentions_;

    // Current module name (derived from source file name)
    ISymbol currentModuleName_;
    // The module this checker compiles, which currentModuleName_ is not while a transported
    // body is checked as its own module.
    ISymbol unitModule_;
    // Set during pass 1.5 (preExpandImportedDecorators), when nothing top-level is checked
    // yet: a comptime evaluation then seeds no prefix (evaluateSyntaxOperand).
    bool preExpanding_ = false;

    // LSP resolution sinks. Both nullptr in the regular compile path; the
    // 3-arg `check()` overload installs them for the duration of the call.
    // Resolution sites push to `resolutionOut_` only if non-null; UFCS table
    // is built once at end-of-`check()` if `ufcsOut_` is non-null.
    std::vector<ResolutionRecord>* resolutionOut_ = nullptr;
    std::vector<UfcsRecord>*       ufcsOut_       = nullptr;

    const Scope& currentScope() const;
    Scope& currentScope();

    // ctx owns the registries + rodata/globals segments; callables/types are convenience
    // refs into it. Defined out-of-line in type_checker.cpp where CompileContext is complete.
    // `owner` is the Runtime whose compile this checks: the comptime generator it makes
    // pipelines through that Runtime's backend.
    TypeChecker(Runtime& owner, CompileContext& ctx, DiagnosticEngine& d);
    // Out-of-line: unique_ptr<IRGen>/<IR> members need the complete types, which
    // are only visible in type_checker.cpp.
    ~TypeChecker();

    void enterScope();
    void enterTransportedScope();
    void leaveScope();

    void declare(const StringType& name, TypeInfo::ConstPointer type);
    // The type a use of a global sees: `const T` for a `const` global, as a const local's uses
    // do. The parser takes a global's `const` as a storage modifier and its type without it, so
    // reading the declared type let `G[0] = x` and `u32* p = &G[0]` write a const table.
    TypeInfo::ConstPointer globalUseType(TypeInfo::ConstPointer type, bool isConst);
    // A function's name into the current scope, marked as a function (Scope::functions).
    void declareFunction(const StringType& name, TypeInfo::ConstPointer type);
    // The type a name declared as `declared` has: a named `T&&` is an lvalue of T.
    TypeInfo::ConstPointer namedVariableType(TypeInfo::ConstPointer declared);
    // `owned`: the body owns the parameter (checkCallableBody's `paramsOwned`); else a by-value
    // one of a type needing cleanup is recorded as a borrow (borrowedParams).
    void declareParam(ISymbol name, TypeInfo::ConstPointer paramType, bool owned);

    // Declare into the hygienic store with the
    // parser-tagged scope set. Caller is responsible for reading the
    // scope set off the AST node (VAR_DECL.scopeSet,
    // FIELD_DECL.scopeSet, paramScopeSets[i]). For sites without a
    // parser-tagged scope set (synthetic bindings, etc.) skip — empty
    // scope set bindings would match every reference, which is wrong.
    void declareHygienic(ISymbol name, const ScopeSet& scopeSet,
                          TypeInfo::ConstPointer type);

    // `node`: the IDENTIFIER being resolved, for its hygienic scope set (nullptr: the plain
    // scope walk); `useAt`: where the name is used, which a use-after-move error points at.
    TypeInfo::ConstPointer lookup(const StringType& name, const Node* node, SourceLocation useAt) const;
    // The scope whose binding of `name` the legacy walk finds (lookup's, barrier included), or null.
    // Past a barrier the global scope is this unit's: a body written in another module binds
    // there only where none of the imports it sees has the name; otherwise transportedGlobal
    // answers for it.
    const Scope* bindingScope(const StringType& name) const;
    // Whether the body being checked was written in another module (a transported inline or
    // specialization checked as its own module).
    bool checksImportedBody() const;
    // The imported global `name` a body written in another module means: among the imports
    // that module can see, the last declared, as the global scope's own walk would find; null
    // when it sees none.
    TypeInfo::ConstPointer transportedGlobal(const StringType& name) const;
    // Whether `name` here is bound to a FUNCTION declaration rather than a variable (a hygienic
    // binding is a variable).
    bool bindsFunction(const StringType& name, const Node* node) const;
    // Whether a call `name(...)` here calls a local variable or parameter, which hides every
    // function of the name: its value is a closure, a function pointer or a struct with
    // `operator ()`. A local that cannot be called hides none (`const size_t len = len(s);`).
    bool callsLocalValue(const StringType& name) const;
    // The struct a callee of `type` is, or points at, with its constness; null when it is neither.
    static TypeInfo::ConstPointer structCallee(TypeInfo::ConstPointer type);
    // The names a closure or coroutine literal here may CAPTURE: what `lookup`
    // would find in a non-global scope, innermost binding winning. A global is
    // never captured; the body reaches it directly, as a function's does.
    std::unordered_map<ISymbol, TypeInfo::ConstPointer> capturableBindings() const;

    // Set-of-scopes lookup. Returns the type of
    // the binding whose scope set is a SUBSET of `refScopeSet` AND has
    // the largest size among such bindings (most specific). Ties broken
    // by declaration order (later wins). Returns nullptr when no
    // binding matches -- `lookup` then falls back to the scope walk.
    TypeInfo::ConstPointer lookupHygienic(ISymbol name, const ScopeSet& refScopeSet) const;

    // Move semantics support
    // `at`: the move, for a later use's error.
    void markAsMoved(const StringType& name, SourceLocation at);
    bool isVariableMoved(const StringType& name) const;
    // Whether `name`, the payload of a variant returned as a `return`'s whole value, is a
    // local of the body being checked that may move into a payload of type `payloadType`.
    bool returnedLocalMoves(ISymbol name, TypeInfo::ConstPointer payloadType) const;
    // The scope holding the parameters of the innermost callable body being checked (a
    // closure's barrier scope inside a function), else SIZE_MAX.
    size_t bodyParamScope() const;
    // The innermost open scope declaring `name`, else SIZE_MAX.
    size_t scopeDeclaring(ISymbol name) const;
    // Whether `name` resolves to a by-value parameter whose type needs cleanup (a scope's
    // borrowedParams): a BORROW of the caller's value, which outlives the return.
    bool isBorrowedParam(ISymbol name) const;
    // Whether `path`, a CHECKED field of a variable (`r.error`), names storage that dies at
    // the return and is the body's own, so a payload read from it moves: the variable is
    // declared in the body (a local, or a parameter that is not a borrow -- a `T&&`), not a
    // container-for binding, not moved; no base on the way is a pointer, const, or of a type
    // with a user destructor; the field needs cleanup and is not pinned.
    bool returnedFieldMoves(const Node& path) const;
    // A variant built as a `return`'s (or `#return`'s) whole value whose CHECKED payload is a
    // local or a field returnedLocalMoves / returnedFieldMoves lets move: the payload becomes
    // `move(payload)`, typed as checkMove types one. `payloadType` is the variant's payload
    // type (null for `#return_type`, resolved later); a payload of another type is converted,
    // not moved.
    void moveReturnedPayload(Node& variantExpr, TypeInfo::ConstPointer payloadType);
    // The type overload resolution matches argument `slot` of a call of `name` (an operator
    // on `fixity`'s side when set, resolved in `scope`) on, checked as `type`. A TEMPORARY
    // PREFERS a `T&&` overload: a fresh owned value (effectivelyOwnedExpr) of a type that
    // needs cleanup is `T&&` where some candidate takes a `T&&` at that position, so it
    // binds that one as `move(x)` does, and decays to a by-value one otherwise. Where no
    // candidate does, it is `type`, and resolution is what it always was.
    TypeInfo::ConstPointer resolutionArgType(const Node& arg, TypeInfo::ConstPointer type,
                                             ISymbol name, std::optional<Fixity> fixity,
                                             size_t slot, const VisibleSet& scope);
    // Whether a candidate of `name` in `scope` (an operator's on `fixity`'s side when set)
    // takes a `T&&` at argument `slot`.
    bool rvalueRefParamAt(ISymbol name, std::optional<Fixity> fixity, size_t slot,
                          const VisibleSet& scope) const;
    // Every open scope's moved set, outermost first: what a branch is checked from, and what
    // the branches that fall through are merged back into (checkIfStmt).
    using MovedState = std::vector<std::unordered_map<ISymbol, SourceLocation>>;
    MovedState movedState() const;
    void restoreMoved(const MovedState& state);
    void mergeMoved(const MovedState& state);

    void check(const Program& program);

    // Iterative type-check that runs the standard two-pass walker over
    // the program while exposing `currentProgram_` + `currentTopLevelIndex_`
    // so expression-context comptime evaluation (`GRAFT_DIRECTIVE` from
    // `#literal` sigils) can compute its prefix boundary: a thin wrapper
    // around the standard pass-1 / pass-2 walker that keeps the
    // comptime-eval hooks live.
    void checkWithExpansion(Program& program);

    // LSP overload — installs the resolution + UFCS sinks for the duration
    // of the call, then forwards to the parameter-less `checkWithExpansion`.
    // Either pointer may be null to disable that collector independently.
    // This is the entry point the LSP-collection path uses; it goes
    // through `checkWithExpansion` (rather than the lower-level `check`)
    // so the comptime-eval hooks run in source files the editor opens.
    void checkWithExpansion(Program& program,
                            std::vector<ResolutionRecord>* outResolutions,
                            std::vector<UfcsRecord>* outUfcs);

    // checkWithExpansion pass 0: PHORM_AUTO_PROFILE wraps bare script functions in `@profile`.
    void wrapAutoProfile(Program& program);
    // checkWithExpansion pass 1.5: pre-expand decorators whose handler is imported.
    void preExpandImportedDecorators(Program& program);
    // checkWithExpansion pass 2: walk in source order, expanding grafts/decorators, checking the rest.
    void checkTopLevelStatements(Program& program);

    // =========================================================================
    // Module System Public API
    // =========================================================================

    // Set the current module name (derived from source file)
    void setModuleName(ISymbol name);

    // Get the current module name
    ISymbol moduleName() const { return currentModuleName_; }
    // What an unqualified name in the body being checked can resolve to: the visible set of
    // the module the body was WRITTEN in. A transported body (an
    // inline, a specialization) is checked as its owner (CheckedAsModule); a specialization
    // also sees its type arguments' modules (argument-dependent lookup).
    const VisibleSet& visibleHere() const;
    // One entry per transported body being checked, innermost last: the ADL-extended set of a
    // specialization, or null for a body that sees exactly its module's set. Heap-held so a
    // reference to an outer entry survives a nested push, and shared with a `hasTrait` call
    // that outlives the check (askingScope).
    std::vector<std::shared_ptr<const VisibleSet>> transportedVisible_;
    // visibleHere, good for as long as the CompileContext is: CallData::askedFrom.
    const VisibleSet* askingScope();
    // Beside it, each transported body's type parameters by the names its source uses (empty
    // for an inline): what a macro's text inside that body may name (g_comptimeTypeScope).
    std::vector<std::unordered_map<ISymbol, TypeInfo::ConstPointer>> transportedTypeScope_;
    // visibleHere, handed to the comptime evaluator (which asks only if a name needs it).
    VisibleModulesFn visibleFn();

    // Get exported symbols (for ModuleWriter)
    const Exports& getExports() const { return exports_; }

    // Check if a symbol is exported
    bool isExported(ISymbol name) const;
    // Exported, or a private name a transported body of this module mentions: an importer can
    // reach a function of this name, so it must be able to resolve and call it.
    bool declaredToImporters(ISymbol name) const;
    const SymbolSet& transportedMentions() const { return transportedMentions_; }
    // A private function of this module with a parameter of one of its private types: an
    // importer that receives the type (in a carried body) and specializes a generic over it
    // reaches the function by argument-dependent lookup, so it is declared like a mention.
    // A constructor of a private type too: a carried body constructs one without naming it.
    bool operatesOnPrivateType(const CallableInfo* ci) const;

    // Get imported module interfaces (for IRGen to add globals)
    // The other modules whose code this unit's comptime evals ran; complete once the check is done.
    const std::unordered_set<ISymbol>& comptimeRanModules() const { return comptimeRanModules_; }
    ISymbol unitModule() const { return unitModule_; }
    // Runtime::runRegistryHooks' side: the unit's own handlers, and an evaluator running `runs`.
    const Program* ownHookCode() const { return ownHookCode_.get(); }
    void runRegistryHandlers(const std::vector<HookRun>& runs, const Program* ownCode);
    const std::unordered_map<ISymbol, ImportedModule>& getImportedModules() const {
        return importedModules_;
    }

    // Comptime-eval seed: the compile's base IR. Forwarded to the comptime IRGen
    // so functions already linked there find their rodata/globals.
    void setComptimeBaseIR(const IR* base) { comptimeBaseIR_ = base; }

    // Module-compile path: the IRGen that owns comptimeBaseIR_. The typechecker
    // synthesizes finalized enums' lifecycle into it before comptime evals.
    void setLifecycleGen(IRGen* gen) { lifecycleGen_ = gen; }

    // Helper for first pass - registers declarations (handles BLOCK nodes for 'from' blocks)
    void registerDeclarations(Node& stmt);

    // registerDeclarations' per-kind pieces.
    void registerFunctionDecl(Node& stmt);
    void registerPlainFunctionDecl(Node& stmt, TypeInfo::Signature& sig);
    void registerExternDecl(Node& stmt);

    // Auto-inline: returns true if function body is small enough to inline
    // automatically. recordStats gates PHORM_INLINE_STATS accounting so a body measured
    // again (a recheck, a specialization's size facts) is not counted twice.
    // What the recursive self-inline SIZE budget needs out of the body walk.
    // Handed back rather than recomputed: IRGen's `canExpandInline` holds only a
    // CallableInfo, and counting the body a second time there would be a second
    // definition of "how big is this function", free to drift from this one.
    struct InlineSizeFacts {
        int bodyStmts = 0;
        int selfCalls = 0;
        // The body is small and its ONLY disqualifier is exactly one call to a callee that
        // is not itself inline -- worth expanding at a HOT callsite and not at a cold one.
        // Reported even though the overall decision is false, because that is exactly the case
        // it describes; the caller stamps CallableInfo::inlineHotOnly from it.
        bool hotOnly = false;
        // Call boundaries that SURVIVE expanding this body -- a benefit input to the
        // per-callsite price, not a gate. See CallableInfo::inlineSurvivingCalls.
        int survivingCalls = 0;
        // See CallableInfo::inlineLeaf.
        bool leaf = false;
        // The prices at a loop site and outside any loop. See estimateInlineCost.
        InlinePrice atLoop;
        InlinePrice outsideLoop;
        // Can the out-of-line body be DELETED once every call site expands? Only if
        // nothing outside this module can reach it. See
        // CallableInfo::inlineBodyRemovable.
        bool bodyRemovable = false;
        // Can an importing program resolve every callee this body names? See
        // CallableInfo::inlineCalleesVisible.
        bool calleesVisible = false;
        // See CallableInfo::inlineFastPath.
        CallableInfo::FastPathShape fastPath = CallableInfo::FastPathShape::None;
    };
    // `askVisibility`: fill `facts.calleesVisible`. Only the OWNER's check of a concrete
    // function can answer it -- the question is about this module's export set -- and only
    // that answer is read (the transport gate skips specializations).
    // `alwaysMeasure`: fill the size facts (the cost estimate) whatever the verdict, for a
    // caller whose verdict comes from elsewhere. Otherwise they are filled only when the
    // verdict is inline or hot-only -- the only times anyone reads them -- because the
    // estimate walks the whole body, and on a function too large to inline that walk is
    // nearly all of typecheck (~n^2.4: 23 s of a 23.5 s typecheck at 33k instructions).
    bool shouldAutoInline(const Node& funcDecl, bool recordStats, bool askVisibility,
                          bool alwaysMeasure, InlineSizeFacts& facts) const;
    // Can a program importing this module resolve `callee` by name?
    bool visibleToImporter(const CallableInfo* callee) const;
    // Can an importer resolve every callable `node`'s subtree names -- calls, user
    // operators, and functions referenced as values? A COMPLETE walk (forEachChild):
    // a transported body re-checked in the importer fails to compile on any it misses.
    bool calleesVisibleToImporter(const Node& node) const;

    // Copy the size facts onto the callable the decision was made for. ONE writer for every
    // call site: a hand-stamped copy that misses a new field silently keeps the default, and
    // that callable is then priced as "unknown".
    static void stampInlineFacts(CallableInfo& ci, const InlineSizeFacts& facts);
    void stampSelfCost(CallableInfo& ci, const FunctionDeclData& fd) const;

    // Does this statement always reach a call that cannot return? Infers
    // CallableInfo::noReturn for an ordinary function. Conservative and syntactic -- a wrong
    // yes deletes live code.
    bool alwaysDiverges(const Node& stmt) const;

    // Can this statement leave the function by RETURNING? The guard `alwaysDiverges` needs
    // to stop at a `return` instead of reading a later `panic` as the whole body diverging.
    // Conservative the OTHER way: an unrecognised shape is assumed to be able to return.
    bool mayReturn(const Node& stmt) const;

    // The call to `self` that every path through this statement evaluates before it can
    // leave -- unconditional infinite recursion (gcc/clang -Winfinite-recursion) -- or
    // null. Conservative like alwaysDiverges: an unrecognised shape answers null, so a
    // reported recursion is always one. `rejectUnconditionalRecursion` reports it.
    const Node* findUnconditionalSelfCall(const Node& n, const CallableInfo* self) const;
    void rejectUnconditionalRecursion(const Node& fn, const CallableInfo* self);

    // Can control run past the end of this statement? Exact where the language decides it
    // (return, a call that cannot return, `while (true)` with no break, an exhaustive
    // switch whose every case leaves); any other shape is assumed to complete.
    bool canCompleteNormally(const Node& stmt) const;
    // Does a `break` in this loop body leave THIS loop (labeled `label`, empty for none) to the
    // code after it? A `break label;` in a loop nested inside does too.
    bool breaksOutOf(const Node& body, ISymbol label) const;
    // Does a `break` or `continue` in this statement leave it for a loop around it?
    bool jumpsOutOf(const Node& stmt) const;
    // Does every path through this statement leave the FUNCTION -- a `return` or a call that
    // cannot return -- with no `break` or `continue` on the way? A move made inside such a
    // statement never reaches the code after it. Unrecognised shapes answer no, which keeps
    // their moves: a wrong yes would accept a use of a moved value.
    bool leavesFunction(const Node& stmt) const;
    // The same for a statement list, a block's or a switch case's: it leaves at the first
    // statement that does, provided nothing before it could `break` or `continue`.
    bool leavesFunction(const std::vector<std::unique_ptr<Node>>& stmts) const;
    // Checks a loop's body, with the loop's `name:` label (empty for none) in scope for the
    // `break name;` / `continue name;` inside; a body that always leaves the function keeps its
    // moves to itself.
    void checkLoopBody(Node& body, ISymbol label);
    // A `break name;` / `continue name;` (`what`) whose label no enclosing loop has is an error.
    void checkLoopLabelRef(ISymbol label, const char* what, const Node& stmt);
    // Reports a non-void function or closure whose body can reach its end without a
    // `return`. `what` names it in the diagnostic ("function 'f'", "closure").
    void checkReturnsOnAllPaths(const Node& body, TypeInfo::ConstPointer returnType,
                                const Node& site, const std::string& what);
    // The flow warnings over a checked body (flow_warnings.cpp): a zero-initialized local read
    // where only some paths assigned it, a pointer local dereferenced where no path did, and a
    // statement after one that never completes.
    void warnFlow(const Node& body);
    // The flow warnings reported (source, line, column, message): a generic body is checked once
    // per instantiation, and says the same once.
    std::unordered_set<std::string> flowWarnings_;

    // The enum whose tag `expr` reads when it is `<enum expr>.tag` (through a pointer or
    // const), else nullptr. For a payload enum `.tag` types as an integer, so the scrutinee
    // type alone does not name the enum.
    TypeInfo::ConstPointer enumOfTagAccess(const Node& expr) const;

    // Enum switches with no `default` that cover every variant: no tag leaves them
    // without taking a case. Filled by checkSwitchStmt, read by canCompleteNormally.
    std::unordered_set<const Node*> exhaustiveSwitches_;

    // Each macro expansion's use site, with what generated it. Code a handler built has no
    // position of its own and is located there, so a warning at exactly such a site is about
    // the generator's code, and says so (warn).
    std::vector<std::pair<SourceLocation, Strng>> expansionSites_;
    // Top-level statements an expansion spliced in and already checked (checkTopLevelSplice):
    // the top-level walk passes over them rather than checking each twice.
    std::unordered_set<const Node*> checkedSplices_;
    void spliceIntoProgram(Program& program, size_t i, std::vector<std::unique_ptr<Node>>& spliced);
    void noteExpansionSite(const Node& sourceExpr, const SourceLocation& useSite);
    void warn(const Strng& msg, const SourceLocation& loc, const Strng& suggestion);

    // The unit's own functions are measured for inlining once every body is checked, callees
    // before callers (measureInlineFactsBottomUp), so where a function sits in the file does
    // not decide whether a callee's expansion counts in its price. While the bodies are checked
    // (deferInlineFacts_), checkFunctionDecl only records each one.
    bool deferInlineFacts_ = false;
    std::vector<const Node*> deferredInlineFacts_;
    // Their callables, with their declarations, until each is measured. A body measured before
    // the pass (a specialization made during the check) measures the pending ones it calls
    // first (measurePendingCallees); a price meeting one says so (inline-size-probe).
    std::unordered_map<const CallableInfo*, const Node*> inlineFactsPending_;
    bool inlineFactsPending(const CallableInfo* callee) const;
    // Every declaration under `roots` dropped from deferredInlineFacts_ and inlineFactsPending_:
    // the fragment is about to be freed (a splice that failed to check).
    void forgetInlineFactsUnder(const std::vector<std::unique_ptr<Node>>& roots);
    void measurePendingCallees(const Node& body);
    // The call-graph cycle being measured, each member with whether it is keyword `#inline`. A
    // call to another member is recursion: priced as a call and counted as surviving, whichever
    // member is measured first.
    std::unordered_map<const CallableInfo*, bool> inlineCycle_;
    void measureInlineFacts(const Node& fn);
    // An exported hot-only body's private callees, declared to importers so the body travels.
    void declareReachableFromTransport(const Node& fn, InlineSizeFacts& facts);
    void measureInlineFactsBottomUp();
    bool inInlineCycle(const CallableInfo* callee) const;
    bool settledInline(const CallableInfo* callee) const;

    // Every body this check typed, with its callable: the unit the borrow inference runs
    // over at the end of the check (inferBorrowFacts). Each is also recorded with the
    // registry, which infers one checked after that pass when its facts are first needed.
    std::vector<BorrowBody> borrowBodies_;
    void noteBorrowBody(CallableInfo* ci, const Node* decl);
    void runBorrowInference();

    struct InlineAnalysis {
        int stmtCount = 0;
        bool hasCall = false;
        // Number of CALL nodes in the body, and the first one encountered. Unlike
        // hasCall these keep counting past the first call (the walk does not
        // early-out on a call), so hasLoop/stmtCount stay accurate for a
        // call-containing body -- needed for the inline-stats "A1 candidate"
        // signal (single-call leaf wrapper). `firstCall` lets the caller inspect the callee's resolved
        // CallableInfo (e.g. is it already isInline?).
        int callCount = 0;
        const Node* firstCall = nullptr;
        // Calls whose boundary SURVIVES expanding this body -- i.e. the callee is not
        // itself inline, so expanding here does not collapse it. `callCount` is syntactic and
        // counts an inline callee too, which reads a body as more expensive than it lowers
        // to: `if (index >= len(arr)) _bounds_fail(...)` has two CALL nodes and exactly ONE
        // surviving boundary, because `len` folds away.
        //
        // Kept beside `callCount` rather than replacing it: `singleLeafCall` keys on
        // `firstCall` being THE call, and a body with one inline call plus one surviving call
        // would make that pairing lie.
        int survivingCallCount = 0;
        bool leafBody = true;   // no call but to an inline body or a hot-only leaf (CallableInfo::inlineLeaf)
        // A construct that disqualifies inlining WITHOUT being a call: a lambda / closure /
        // coroutine literal (a lifted nested function whose blocks belong to the enclosing
        // one) or a `spawn`. Those cases signal themselves by setting `hasCall`, which the
        // call COUNTERS deliberately do not see -- so any rule keyed on a count rather than on
        // `hasCall` must consult this instead, or it silently readmits every one of them
        // (the hot-only rule is such a rule).
        bool hasNonCallDisqualifier = false;
        // Does the body branch? Only the ZERO-surviving-boundary admission consults this, and
        // the reason is measured rather than stylistic. That admission trades a CALL for the
        // callee's code, which is strictly better when the code is straight-line arithmetic --
        // but a conditional puts a BRANCH in the loop and forecloses hoisting the whole thing
        // as one call, which LICM can do for a pure invariant call and cannot do for control
        // flow. small_array's `data` (an `if` over the inline/spilled arms) lost 3.08x that way
        // while ring_array's branch-free `[]` gained 2.66x. The surviving==1 path deliberately
        // does NOT consult it: `at` branches and must keep inlining.
        bool hasConditional = false;
        // SELF-recursion. `selfName` and `selfArity` are INPUTS, set by
        // shouldAutoInline before the walk; `selfCallCount` is the output.
        // `hasCall` alone cannot tell "calls something else" from "calls
        // itself", which self-inlining needs.
        //
        // Identity is name + arity, then the RESOLVED callee's parameter types
        // against `selfSignature` (the declaration's interned [ret, params...]).
        // Name + arity alone would conflate a forwarding overload with recursion:
        // `push(priority_queue<T>*, T)` calling `push(Array<T>, T)` would count as
        // a self-call, and a self-call bars the hot-callsite admission, so the
        // wrapper would stay out of line in every loop. An unresolved call keeps
        // the name + arity answer.
        ISymbol selfName;
        size_t selfArity = 0;
        const TypeInfo::Signature* selfSignature = nullptr;
        int selfCallCount = 0;
        // Does a SELF-call pass an ADDRESS? TRE rejects exactly this shape --
        // its trace names it `frame-address-arg` -- because the callee may still
        // be reading the caller's slot, so the frame cannot be reused. That
        // makes it the discriminator letting a SINGLE self-call be self-inlined:
        // normally one self-call is TRE's territory and stealing it loses (see
        // the gate in shouldAutoInline), but when an argument carries a frame
        // address TRE was never going to take it.
        //
        // Syntactic and deliberately conservative -- any `&expr` argument
        // counts, whether or not the operand is provably a local. TRE's own test
        // (functionMaterializesFrameAddress) is broader, so over-counting here
        // can only decline an inline, never enable one TRE wanted.
        bool selfCallTakesAddress = false;
        bool hasLoop = false;
        bool hasCallerReturn = false;
        bool hasConstructedVar = false;
        // Set when the function returns the value of an lvalue (parameter,
        // local, member access). Combined with the function's return-type
        // needsCleanup flag in shouldAutoInline to decide whether inline
        // expansion would skip a required copy ctor invocation — if so,
        // disqualify auto-inlining.
        bool returnsLvalue = false;
        // The lvalue returns split by shape, for inline-lifecycle: a bare identifier naming
        // a local the body declares is MOVED out (the call path's NRVO), so it needs no copy;
        // any other lvalue return (a parameter, a global, a field or element) still would.
        bool returnsNonIdentLvalue = false;
        std::vector<ISymbol> returnedIdents;
        std::vector<ISymbol> declaredLocals;
        // Name of the root identifier when a return value has the shape
        // `&IDENT.chain.field` — i.e. address-of the inline data of some
        // named variable. If that variable is a non-pointer value-
        // aggregate parameter, inlining is unsafe : the call form
        // passes the struct via hidden pointer so `&v.x` aliases the
        // caller, but the inliner materialises a local copy and
        // `&local.x` doesn't. shouldAutoInline cross-references this
        // against fd.paramNames to decide. Default-constructed ISymbol
        // (index 0) = "no such pattern found".
        ISymbol returnAddrOfRootIdent;
    };
    // The inline price's cost model: LLVM's
    // InlineCostCallAnalyzer (InlineCost.cpp) over the AST, in its units (InlineCostUnits).
    struct InlineCostEstimate {
        int cost = 0;                     // the body at a site that passes no local's address
        std::vector<int> sroaByParam;     // of `cost`: loads/stores through parameter i that
                                          // SROA removes where the site passes &local
        std::vector<bool> sroaOffByParam; // parameter i's address escapes or is indexed
                                          // variably: SROA is off for whatever is passed there
        bool singleBlock = true;          // no conditional control flow
        // Set by the loop-site walk: a call outside the body's loops that the outside-loop rule
        // decides otherwise, or whose callee is priced otherwise outside loops, so the body's
        // outside-loop price needs its own walk.
        bool outsideLoopDiffers = false;
        // Set by the loop-site walk: the most the outside-loop price can be below `cost` -- per
        // call outside the body's loops, what the outside-loop rule charges less (a call where
        // the loop rule walks a body, a callee's smaller outside-loop price). A call left
        // standing only raises a price (it forgets memory, it turns SROA off through its
        // arguments), so `cost - outsideLoopSavings` bounds the outside-loop price from below.
        int outsideLoopSavings = 0;
        // Statements the walk visited, the body's own and those of callees walked in place
        // (loops' dry runs included): its work, for inline-cost-timings.
        int stmtsWalked = 0;
        // The known-memory list's largest size, and the entries loads and stores scanned in it,
        // and the entries the state copies at joins and exits copied (inline-cost-timings).
        int knownMax = 0;
        long long knownScanned = 0;
        long long stateCopied = 0;
        // The known list when the walk ends: SSA entries (a local's fields) and memory ones.
        int knownSsaEnd = 0;
        int knownMemEnd = 0;
        // The walk stopped once `cost` passed the most any site could admit (estimateInlineCost's
        // `stopAt`): the price is a lower bound, over every threshold.
        bool stopped = false;
    };
    // What the estimate reads of a declaration: an ordinary function's, an actor's or a
    // coroutine's, so one estimator prices all three.
    struct CostedDecl {
        ISymbol name;
        TypeInfo::ConstPointer type;            // the signature: [return, params...]
        const std::vector<ISymbol>& paramNames;
        const Node* body;
    };
    static CostedDecl costedDecl(const FunctionDeclData& fd);
    // `outsideLoop`: price the body as a site outside any loop emits it (its own calls outside
    // its loops decided by the outside-loop rule), else as a loop site emits it.
    // `stopAt`: stop the walk once the cost (without SROA credit) reaches it, as LLVM's
    // shouldStop does; INT_MAX prices in full.
    void estimateInlineCost(const CostedDecl& decl, bool expandInlinable, bool outsideLoop, int stopAt,
                            InlineCostEstimate& e) const;
    // gcc's self_size: the body's size before anything is inlined into it (stampSelfCost's).
    int selfCostOf(const CostedDecl& decl) const;
    void analyzeForInline(const Node& node, InlineAnalysis& result) const;
    CallableInfo::FastPathShape fastPathShapeOf(const Node& body, const InlineAnalysis& result) const;
    // The verdicts shouldAutoInline's shape phase hands back.
    struct InlineShape {
        bool gatesExceptLoopAndSize{};
        bool baseInlinable{};
        bool singleLeafCall{};
        bool blockedByUninlinedCallee{};
        bool blockedByLocalUninlinedCallee{};
    };
    // shouldAutoInline's phases, in order.
    bool inlineReturnAliasRisk(const FunctionDeclData& fd, const InlineAnalysis& result,
                               bool inlineLifecycle) const;
    InlineShape inlineShapeOf(const InlineAnalysis& result, bool returnAliasRisk,
                              bool inlineLifecycle, bool statsOn) const;
    bool inlineSelfRecursiveShape(const InlineAnalysis& result, bool returnAliasRisk) const;
    void decideHotOnly(const InlineAnalysis& result, bool gatesExceptLoopAndSize, bool decision,
                       InlineSizeFacts& facts) const;
    void reportInlineVerdict(const FunctionDeclData& fd, const InlineAnalysis& result,
                             bool recordStats, bool statsOn, bool decision, bool returnAliasRisk,
                             bool blockedByUninlinedCallee, bool blockedByLocalUninlinedCallee, const InlineSizeFacts& facts) const;
    void fillInlineSizeFacts(const FunctionDeclData& fd, const InlineAnalysis& result,
                             bool alwaysMeasure, bool askVisibility, bool decision,
                             InlineSizeFacts& facts) const;

    // Module system helpers
    bool loadModule(ISymbol modulePath, ISymbol alias);
    void registerImportedSymbols(const ModuleInterface& iface, ISymbol prefix);
    void checkImportDecl(const Node& import);
    void checkExportDecl(Node& exportNode);
    // Adds the declaration's name to exports_; false for a kind that cannot be exported.
    bool recordExport(const Node& inner);
    // Error when an exported declaration names a type of this module that is not exported.
    void checkExportNamesOnlyExported(const Node& inner);

    // Overload resolution helpers
    // Computes cost of widening 'from' type to 'to' type. Returns -1 if not possible.
    int computeWideningCost(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const;

    bool isNarrowing(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const;

    // Resolves best matching overload for given argument types.
    // Returns {returnType, CallableInfo*} or {nullptr, nullptr} if no match.
    struct OverloadMatch {
        TypeInfo::ConstPointer returnType = nullptr;
        CallableInfo* info = nullptr;
        operator bool() const { return returnType != nullptr; }
    };

    // WHICH of the three steps produced a match. Recorded rather than inferred,
    // because the step is the distinguishing fact bugs in this area turn on: two
    // call sites with the same argument types can resolve by different routes,
    // and the result alone cannot say which. Nothing else can report it either --
    // a resolution that SUCCEEDS emits no diagnostic at all.
    enum class OverloadRoute { None, Exact, Generic, Scored };
    static const char* overloadRouteName(OverloadRoute route);

    struct OverloadResolution {
        OverloadMatch match;
        OverloadRoute route = OverloadRoute::None;
        // Keyed on `info`, not on OverloadMatch's returnType: an IR_OP with an
        // unset signature[0] must keep resolving.
        operator bool() const { return match.info != nullptr; }
    };

    // Where the scored step draws its candidates. The two resolvers differ ONLY
    // here, and the lookup stays LAZY behind the first two steps: the operator
    // form builds a filtered vector on every call, and operators resolve
    // constantly, so hoisting it would tax every `+` and `<` in the program.
    enum class OverloadDomain { Function, Operator };

    // The sequence BOTH resolvers share: an exact mangled-name match, else every concrete
    // overload the arguments fit and the generic that fits, ranked as a call's candidates are
    // (overloadCandidateBefore in type_checker.cpp), the generic specialized only if it wins.
    // `skipIrOps` rejects an IR_OP winner (assignment operators).
    // `ambiguousOut` (opt-in): on a cross-module cost tie in the scored step,
    // the lowest-cost candidates are written here so the caller can emit a
    // useful "Ambiguous -- candidates: ..." error (mirrors resolveIn's
    // ambiguousModules). The RETURN value is unchanged by it (still the first
    // best match). This is the one place every resolution passes through, so it
    // is where the PHORM_OVERLOAD_DEBUG trace lives. `scope`: the modules searched --
    // visibleHere(), or one module for a qualified operator (`x mod.+ y`).
    OverloadResolution resolveCallableSteps(ISymbol name, Fixity fixity, OverloadDomain domain,
                                            const std::vector<TypeInfo::ConstPointer>& argTypes,
                                            bool skipIrOps,
                                            const VisibleSet& scope,
                                            std::vector<CallableInfo*>* ambiguousOut);
    // The modules an operator written with `q` resolves in: visibleHere() when unqualified,
    // else `storage` holding that one module. Null (diagnosed at `at`) when the qualifier
    // names no module visible here. An import alias is replaced in `q` by the module it
    // names, so a re-check elsewhere (an inlined body) needs no alias map.
    const VisibleSet* operatorScope(OperatorQualifier& q, const Node& at, VisibleSet& storage);
    // A module-qualified operator (`x mod.+ y`, `mod.-x`): resolved among that module's
    // overloads ONLY, with no built-in fallback -- the qualifier says where it comes from.
    // Sets `resolvedOp` and the node's type; null (diagnosed) when that module has none.
    TypeInfo::ConstPointer checkQualifiedOperator(Node& expr, ISymbol lexeme, Fixity fixity,
                                                  OperatorQualifier& q,
                                                  const std::vector<TypeInfo::ConstPointer>& argTypes,
                                                  bool skipIrOps, CallableInfo*& resolvedOp);

    // One line describing a finished resolution: name, argument types, the
    // route that won, and the chosen signature (`info` null = no match). Shared
    // by the operator/iterator resolver and the named-call path so a resolution
    // reads the same however it was reached. Built only when the trace is on.
    std::string describeResolution(ISymbol name,
                                   const std::vector<TypeInfo::ConstPointer>& argTypes,
                                   const char* route, const CallableInfo* info) const;
    // Under `overload-debug`: every scored candidate of a call -- its signature, total cost,
    // const tie-break, and each argument's cost against its parameter, the types spelled by
    // their wrappers (a `const T*` and a `T* const` print differently).
    void logOverloadCandidates(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                               const std::vector<OverloadCandidate>& candidates) const;
    // A type as its chain of wrappers, outermost first: `POINTER(CONST_(omap<int,int>))`.
    static std::string describeTypeShape(TypeInfo::ConstPointer t);
    static const char* typeKindName(TypeInfo::Kind kind);

    // Commit a resolved named call: validate auto-ref arguments, stamp the
    // callee's function-pointer type, record the chosen callable, set the
    // expression's type. Returns the call's type, or nullptr when an auto-ref
    // argument was not an lvalue (validateAutoRefArgs already emitted the error).
    //
    // The ONE place a named call's overload becomes final. The candidate search
    // reaches it from three exits (sole candidate, same-module lowest cost,
    // cross-module strict win); `route` names which exit, the fact the trace
    // exists to expose.
    TypeInfo::ConstPointer commitResolvedCall(Node& expr, ISymbol name, CallableInfo* best,
                                              const std::vector<TypeInfo::ConstPointer>& argTypes,
                                              const char* route, ISymbol callQualifier, bool callLocalOnly);

    // Try exact match first via mangled name, then compatibility matching.
    OverloadMatch findBestOverload(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                   std::vector<CallableInfo*>* ambiguousOut);

    // Compatibility matching only (used when exact match already checked or not needed).
    // `ambiguousOut`: same opt-in cross-module-tie reporting as findBestOverload.
    OverloadMatch resolveOverload(const std::vector<CallableInfo*>& overloads,
                                  const std::vector<TypeInfo::ConstPointer>& argTypes,
                                  std::vector<CallableInfo*>* ambiguousOut);

    // Emit a uniform "Ambiguous <what> '<name>' — candidates: modA.name, modB.name ..."
    // diagnostic from a cross-module-tie candidate list at `loc`.
    void reportAmbiguousOverload(const char* what, ISymbol name,
                                 const std::vector<CallableInfo*>& candidates, const Node& loc);

    // findBestOverload + emit reportAmbiguousOverload on a cross-module tie (for the
    // iterator-protocol resolutions in for-loop lowering, which have many call sites).
    OverloadMatch findBestOverloadChecked(ISymbol name,
                                          const std::vector<TypeInfo::ConstPointer>& argTypes,
                                          const char* what, const Node& loc);

    // Three-step operator resolution: exact match → generic specialization → compatibility.
    // If skipIrOps is true, skip matches whose impl is IR_OP (used by assignment ops).
    // `ambiguousOut`: opt-in cross-module-tie reporting from the compatibility step.
    CallableInfo* tryResolveOperator(ISymbol lexeme, Fixity fixity,
                                           const std::vector<TypeInfo::ConstPointer>& argTypes,
                                           bool skipIrOps,
                                           const VisibleSet& scope,
                                           std::vector<CallableInfo*>* ambiguousOut);
    // Every callable a check SELECTS passes through here, including the pointer-operator
    // sites that match signatures themselves: the one place `--flag import-use` marks a
    // derived-type operator used, and `--flag operator-selection-trace` records the
    // selection (null included) for an eager-vs-lazy differential.
    CallableInfo* selectOperator(CallableInfo* info, ISymbol name,
                                 const std::vector<TypeInfo::ConstPointer>& argTypes);
    // Every resolved callable stored on a syntax node passes through here: one this checker's
    // registry does not own is refused where it would be stored (callableOwnedBy).
    template <class T> T* ownedCallable(T* ci) {
        if (!callableOwnedBy(ci, callables)) throwForeignCallable(ci, callables, "TypeChecker");
        return ci;
    }

    // Validate that auto-ref arguments are lvalues. Returns false and emits error if not.
    // sigOffset is 1 for normal functions, 2 for constructors (skip return + self ptr).
    bool validateAutoRefArgs(const TypeInfo::Signature& sig,
                             const std::vector<std::unique_ptr<Node>>& args,
                             const std::vector<TypeInfo::ConstPointer>& argTypes,
                             size_t sigOffset);
    // The VAR_DECLs a container-for desugar synthesized as its binding; checking one records
    // its name in the scope's forEachBindings.
    std::unordered_set<const Node*> forEachBindingDecls_;
    // `name` as visible here is a container-for binding (the innermost scope declaring it).
    bool isForEachBinding(ISymbol name) const;

    // Rejects duplicating a non-copyable value. Every site where the compiler
    // would have to COPY -- assignment, initialization, a by-value argument, a
    // by-value return -- routes here, so all four share one predicate
    // (types.isCopyable) and one diagnostic. `verbPhrase` names the operation and
    // is interpolated as "Cannot <verbPhrase> type 'T' - <reason>. <remedy>".
    // Returns true if a diagnostic was emitted.
    //
    // Only an LVALUE source is a copy: an rvalue (temporary, call result) dies at
    // the end of the full expression, so it is moved rather than duplicated.
    bool rejectNonCopyableCopy(TypeInfo::ConstPointer type, const Node* src,
                               const char* verbPhrase, SourceLocation loc);

    // A CLOSURE CAPTURE is a copy of a named lvalue, so it belongs to the same
    // family -- but there is no source expression node to test, only a name.
    // Hence a separate entry rather than a default argument on the above.
    //
    // Without it the capture would copy the struct SHALLOWLY, so an owned buffer
    // would have two owners and be freed twice.
    bool rejectNonCopyableCapture(TypeInfo::ConstPointer type, ISymbol name,
                                  SourceLocation loc);

    // Applies the above to each by-value argument `callee` is applied to -- a call's, an
    // operator's operands, an index operator's base and subscripts. A callee that
    // moves its owning arguments in (CallableInfo::movesOwningArgs) is not copying
    // them: its arguments go through consumeArgument instead.
    void checkByValueArgsCopyable(const CallableInfo* callee, const std::vector<const Node*>& args);

    // THE rule for an argument position that CONSUMES its argument: actor and
    // coroutine `send`, `monitor`, `spawn`, and a coroutine function's owning parameters.
    // Only an OWNING value is consumed, and only as an rvalue: a temporary, a converting
    // constructor's result, or `move(x)`; a place (a variable, element, field, `*p`) is
    // refused, naming move(...) and clone(...). A non-owning
    // value is its bytes, copied, and stays usable. `into` names the position in the
    // diagnostics.
    void consumeArgument(const Node& arg, TypeInfo::ConstPointer type, const char* into);
    // Whether `name` is a global, and the refusal to move one: shared by consumeArgument and
    // the no-match report for a const global a moving callee refused.
    bool isGlobalName(ISymbol name) const;
    static Strng globalMoveError(ISymbol argName, const char* into);
    // The variable a moved place belongs to: `x` for `x`, `x.f`, `x[i]` and their compositions,
    // nullptr when the path goes through a pointer (`p.f` of a `T* p`, `*p`), whose pointee is
    // not the variable's.
    const Node* movedPlaceRoot(const Node& place) const;
    // Why `info` refused a call when its only refusal is const: a const argument at a by-value
    // parameter of the same type, which is a borrow the callee may write through, or a move.
    // Empty when the call fails `info` for any other reason.
    Strng constRefusalNote(const Node& call, const CallableInfo* info,
                           const std::vector<TypeInfo::ConstPointer>& argTypes);

    // Statements
    void checkVarDecl(Node& decl);
    bool rejectRedeclaration(const Node& decl);

    void checkGlobalVarDecl(Node& decl);

    // Walks the quote body in pre-order; for each SPLICE_EXPR /
    // SPLICE_LIST_EXPR, assigns slot = fills.size() and moves the inner
    // expression into fills. The placeholder node stays in the body as a
    // marker — __syn_instantiate finds it by slot and fills it with
    // fills[slot]'s lifted Syntax handle at comptime. `isList` is the
    // parallel bool vector: true for SPLICE_LIST_EXPR (`$@`), false for
    // SPLICE_EXPR (`$`). Both are passed in by reference and grow in
    // lockstep so the caller can pair them up by slot.
    void collectSplices(Node& node,
                        std::vector<std::unique_ptr<Node>>& fills,
                        std::vector<bool>& isList,
                        std::vector<SpliceMode>& modes);

    // Expand a single top-level GRAFT_DIRECTIVE at program.statements[i].
    // Comptime-evaluates the operand, clones the SyntaxArena entry, and
    // splices the result into program.statements. Drives pass-1+pass-2
    // type-checking on the spliced fragment. Returns true on success;
    // on failure, leaves the directive in place and records errors in
    // `diag`.
    bool expandGraftAtIndex(Program& program, size_t i);

    // Top-level splice helper: converts VAR_DECL → GLOBAL_VAR_DECL in
    // the spliced fragment so handler-emitted `parse_stmt("T name;")`
    // results land as globals. Called from both #graft and decorator
    // expansion before registerDeclarations / checkStmt.
    void promoteVarDeclsToGlobals(std::vector<std::unique_ptr<Node>>& stmts);

    // Unwrap a handler's output (BLOCK / BLOCK_EXPR -> inner statements,
    // anything else -> a single node) into the list to splice in its place.
    std::vector<std::unique_ptr<Node>> unwrapSplicedStatements(std::unique_ptr<Node> cloned);

    // promote -> register -> DRAIN -> check a handler-produced top-level
    // fragment; true iff it checked clean (callers own the failure path, which
    // frees the fragment: a failed one first forgets its recorded nodes,
    // forgetInlineFactsUnder).
    // The drain sits between register and check on purpose -- see the
    // definition; getting that order wrong silently mis-lowers aggregates.
    bool checkTopLevelSplice(std::vector<std::unique_ptr<Node>>& spliced);

    // `@<expr> <decl>` expansion. Synthesizes a CALL that
    // invokes the decorator handler with the decorated decl as the
    // first arg (via the `__decoratee()` intrinsic + a thread-local
    // arena handle), comptime-evaluates the result, and splices the
    // returned Syntax in place of the wrapper. Same return convention
    // as expandGraftAtIndex.
    bool expandDecoratorAtIndex(Program& program, size_t i);

    // Leave `wrapper` unexpanded for good, its declaration registered as it was written: a use
    // of its name is no second error. The wrapper stays, so that what is specialized over its
    // type is still held back (typesAwaitingDecoration). Returns false, for the caller to.
    bool failDecorator(Node& wrapper);

    // `using IDENT = #graft <expr>;` finalize. Called by
    // expandGraftAtIndex when the directive's `boundTypePlaceholder`
    // is set. Reads the comptime-eval'd Syntax (already cloned out of
    // the arena), dispatches on its kind, and finalizes the
    // pre-registered placeholder struct. Erases the directive from
    // program.statements on success (no statement output).
    bool finalizeUsingGraft(Program& program, size_t i,
                             GraftDirectiveData& g,
                             Node& cloned);

    // Check an expression that is to be comptime-evaluated to a Syntax; whether it is one.
    // `refusal` says what had to be a Syntax, reported at `at` with the type there is instead.
    // An operand left without a type by an error already reported draws no second one.
    bool checkSyntaxOperand(Node& operand, const char* refusal, const SourceLocation& at);

    // Comptime-evaluate an expression checkSyntaxOperand accepted (the operand of
    // `#graft`), returning the resulting arena handle. Moves the
    // prefix [0, prefixEnd) into
    // a temp Program, IR-gens it, runs the comptime interpreter on
    // `{ return sourceExpr; }`, reads the int64 result from RAX (Syntax
    // is in the isSimple ABI set). Returns nullopt on diagnostic / eval
    // failure. Sets g_comptimeSyntaxArena around the evaluator run so
    // __syn_*_lit / __syn_instantiate intrinsics reach the arena. `useSite` is where the
    // macro was written; what the handler parses from text is reported there.
    std::optional<int> evaluateSyntaxOperand(Node& sourceExpr,
                                             Program& program,
                                             size_t& prefixEnd,
                                             TypeInfo::ConstPointer expectedType,
                                             SourceLocation useSite);

    void checkStructDecl(const Node& sd);
    // Struct declarations whose buffer field lengths have had their last chance to fold:
    // checkStructDecl runs once in registration and again as a statement, and a length that
    // does not fold is reported once.
    std::unordered_set<const Node*> structBufferLengthsChecked_;
    std::unordered_set<const Node*> structFieldNamesChecked_;   // a repeated field is reported once
    // Auto globals with a literal-only initializer, deduced in registerDeclarations, so a
    // later declaration sees their type; the statement pass does not check them again.
    std::unordered_set<const Node*> globalsCheckedEarly_;
    // The unit's `const` globals with an initializer, by name, and each identifier the checker
    // resolved to one of them (not a local or parameter of the same name): the flow warnings
    // fold a loop bound through these.
    std::unordered_map<ISymbol, const Node*> constGlobalInits_;
    std::unordered_map<const Node*, const Node*> constGlobalRefs_;
    void processPendingCtorDtorSpecializations();

    // An `#inline` callee whose body returns through `#return_type` (`!` does: it returns the
    // error from its CALLER) needs a caller that returns an enum. Checked at the call so the
    // error names the user's `!`, not a line inside the operator; a `#run` block counts as a
    // caller. False after reporting.
    bool checkCallerCanPropagate(const CallableInfo* callee, const Node& site);
    bool returnsThroughCaller(const CallableInfo* callee);
    // The same check for a `#run` block whose type its first `return` decided, so a `!`
    // inside that return was checked before the type existed: run once the type is known.
    void checkRunBlockPropagation(const Node& n, TypeInfo::ConstPointer runType);
    // What a `return` here must produce: the `#run` block's, the closure's, or the function's
    // return type; nullptr where none is known yet (a `#run` block before its first return).
    TypeInfo::ConstPointer enclosingReturnType() const;
    std::unordered_map<const CallableInfo*, bool> returnsThroughCaller_;

    // A struct or enum a decorator has yet to finish, by the name it is declared under in
    // `unit`. A NAME rather than a type: a decorated generic is a template, and what gets
    // specialized over it (`DeDup<int>`) names it only through `genericBase`.
    struct AwaitingDecoration {
        ISymbol name;
        ISymbol unit;
    };
    // processPendingCtorDtorSpecializations, except for what is queued over a type in
    // `awaiting`: that is held back (TypeRegistry::heldBackCtorDtorSpecializations) for a drain
    // after the type's decorator has run.
    void drainSpecializationsExcept(const std::vector<AwaitingDecoration>& awaiting);
    void drainAfterDecoration(const Program& program);

    void checkFunctionDecl(const Node& fn);
    // `paramsOwned`: the body owns its parameters (an actor's, held by its spawn cells; a
    // coroutine function's, moved into it), so a by-value one is no borrow and may be moved.
    void checkCallableBody(const std::vector<ISymbol>& paramNames,
                           TypeInfo::ConstPointer funcType,
                           Node& body, bool paramsOwned);
    // Same as above but also populates the hygienic store with each
    // parameter's parser-tagged scope set. FUNCTION_DECL callers use this
    // overload; coroutine/generator/actor callers use the form above.
    // Pass an empty scopeSets vector to skip hygienic tagging entirely
    // (the same as the form above).
    void checkCallableBody(const std::vector<ISymbol>& paramNames,
                           const std::vector<ScopeSet>& paramScopeSets,
                           TypeInfo::ConstPointer funcType,
                           Node& body, bool paramsOwned);

    void checkCoroutineFunctionDecl(const Node& fn);


    void checkYieldStmt(const Node& stmt);

    void checkActorFunctionDecl(const Node& fn);

    void checkReturnStmt(const Node& ret);

    void checkExprStmt(const Node& stmt);

    void checkBlock(Node& block);

    TypeInfo::ConstPointer checkBlockExpr(Node& blockExpr, TypeInfo::ConstPointer expectedType);

    // Check a condition and require it to be bool; `construct` names the statement
    // in the error ("if", "while", ...).
    void checkCondition(Node& cond, const char* construct);

    void checkIfStmt(const Node& stmt);

    TypeInfo::ConstPointer checkIfExpr(Node& expr, TypeInfo::ConstPointer expectedType);
    bool convertTernaryArm(Node& block, TypeInfo::ConstPointer from, TypeInfo::ConstPointer target);

    void checkWhileStmt(const Node& stmt);

    void checkDoStmt(const Node& stmt);

    void checkForStmt(const Node& stmt);

    void checkRangeForStmt(const Node& stmt);

    void checkBreakStmt(const Node& stmt);

    void checkContinueStmt(const Node& stmt);

    void checkForEachStmt(Node& stmt);

    // checkForEachStmt's phases: each runs inside the driver's loop scope and loopDepth.
    void checkForEachCoroutine(Node& stmt, TypeInfo::ConstPointer sourceType);
    void checkForEachPointerIter(Node& stmt, TypeInfo::ConstPointer sourceType,
                                 TypeInfo::ConstPointer iterSource, TypeInfo::ConstPointer iterType,
                                 bool constSource, bool consuming);
    void desugarPointerForEach(Node& stmt, TypeInfo::ConstPointer sourceType,
                               TypeInfo::ConstPointer iterType, TypeInfo::ConstPointer elemType,
                               TypeInfo::ConstPointer elemPtrType, bool consuming);
    void checkForEachStructIter(Node& stmt, TypeInfo::ConstPointer sourceType,
                                TypeInfo::ConstPointer iterType, bool constSource);
    void checkForEachBeginEndFallback(Node& stmt, TypeInfo::ConstPointer sourceType);
    // The iterator accessor `fn` (key/value/elem): pointer receiver first, then by value.
    OverloadMatch resolveIterAccessor(ISymbol fn, TypeInfo::ConstPointer iterPtrType,
                                      TypeInfo::ConstPointer iterType, const Node& stmt);

    void checkSwitchStmt(Node& stmt);

    void checkFallthroughStmt(const Node& stmt);

    // Expressions
    TypeInfo::ConstPointer checkExpr(Node& expr, TypeInfo::ConstPointer expectedType);

    // Per-NodeKind bodies, outlined from checkExpr's switch. checkExpr is
    // RECURSIVE (a binary node checks both operands, and one operand's type is
    // the expected type for the other), so its frame is paid once per level of
    // expression nesting. MSVC allocates the UNION of every switch branch's
    // locals in the enclosing frame: in one switch that union measured 13,872
    // bytes per level -- ~75 levels in 1MB, so `int x = 1+1+...;` with 75 terms
    // crashed the compiler with no diagnostic (under ASan, 52,192 bytes and ~20
    // levels). Outlined, each body's locals live in a frame that exists only
    // while that kind is being checked, and the recursive frame is just the
    // dispatch.
    //
    // Keep them noinline: letting the compiler inline one back into checkExpr
    // silently restores its share of the union and walks the depth limit back
    // down. The attribute lives in phorm_attrs.h (included at the top of this
    // file), shared with ScalarEvolution::build, which needs it for the same
    // reason.
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprLiteral(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprQuote(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprGraftDirective(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCast(Node& expr, TypeInfo::ConstPointer expectedType);
    // The type a conversion reads `operand` (of `type`) as: a container-for binding's element, which
    // it records on the node; any other operand's own type.
    TypeInfo::ConstPointer readBindingElement(Node& operand, TypeInfo::ConstPointer type);
    PHORM_NOINLINE TypeInfo::ConstPointer checkBitCast(Node& expr,
                                                       const std::vector<TypeInfo::ConstPointer>& argTypes);
    ScalarAliasClass scalarAliasClass(TypeInfo::ConstPointer t);
    TypeInfo::ConstPointer pointerValueOf(TypeInfo::ConstPointer t);
    TypeInfo::ConstPointer keepPointeeConst(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprNullLiteral(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprIdentifier(Node& expr, TypeInfo::ConstPointer expectedType);
    // checkExprBinary is the DRIVER: it reduces a left-deep binary chain
    // (a+b+c+...) iteratively so a chain of any length costs ONE frame instead
    // of one per term. checkExprBinaryNode is the per-node body it calls in that
    // loop -- the frames are sequential, not nested, so the spine does not
    // consume stack proportional to its length.
    //
    // `preLeft` is the already-checked type of `expr.binary.left`, supplied by
    // the driver for every node on the spine; `hasPreLeft` distinguishes "not
    // supplied" from "supplied, and it is nullptr because the operand failed to
    // type-check" (that failure must still fall through the normal `!l || !r`
    // path so the right operand is checked and its diagnostics still fire).
    // checkExprCall is decomposed: it is on the recursion path for nested calls,
    // and as one body its 18 container locals shared one MSVC frame -- 5,216
    // bytes in Release, 18,416 under ASan -- paid per nesting level. Each piece below owns its locals in
    // a frame that exists only while that piece runs. Same treatment, and same
    // reasoning, as the checkExpr* family above.
    // The callees are `name`'s overloads, or with `constructs` set only those building
    // that type (a constructor call: the overloads returning it or its template).
    PHORM_NOINLINE bool checkExprCallResolveFuncArgs(Node& expr, ISymbol name,
                                                     TypeInfo::ConstPointer constructs,
                                                     std::vector<TypeInfo::ConstPointer>& argTypes,
                                                     TypeInfo::ConstPointer& out);
    // Whether an argument that did not type-check is a function name with overloads here:
    // left for checkExprCallResolveFuncArgs to choose by the parameter it is passed to.
    bool isUnresolvedFunctionName(const Node& arg);
    // The overload of the bare function name `arg` that a parameter of type `paramType`
    // takes: the most compatible, or null when none is.
    CallableInfo* functionArgFor(const Node& arg, TypeInfo::ConstPointer paramType);
    // Marks the argument `arg` a reference to `fn`, whose function_ptr type is `fpType`.
    void bindFunctionArg(Node& arg, CallableInfo* fn, TypeInfo::ConstPointer fpType);
    // Callee is a plain IDENTIFIER: intrinsics, explicit type args, function-
    // valued arguments, unified overload resolution. Returns checkExprCall's
    // result directly (so its many `return`s are unchanged); `fellThrough` is
    // the out-of-band "not claimed, try the variable path" signal.
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCallIdentifier(
        Node& expr, ISymbol callQualifier, bool callLocalOnly, bool& fellThrough);
    // checkExprCallIdentifier's phases, in order.
    PHORM_NOINLINE bool checkExprCallContextIntrinsics(Node& expr, ISymbol name,
                                                       TypeInfo::ConstPointer& out);
    PHORM_NOINLINE AgreedSlotTypes peekAgreedSlotTypes(Node& expr, ISymbol name, ISymbol callQualifier,
                                                       bool callLocalOnly);
    // The expected type argument i is checked with: its agreed slot type, withheld from a
    // computed (non-literal) argument at a numeric slot. An ordinary call's and a constructor
    // call's arguments both.
    TypeInfo::ConstPointer argSlotHint(const AgreedSlotTypes& agreed, size_t i, const Node* arg) const;
    // A generic's parameter `i` as the arguments before it deduce it (for an argument that
    // takes its type from the slot), or null.
    TypeInfo::ConstPointer deducedSlotType(const AgreedSlotTypes& agreed,
                                           const std::vector<TypeInfo::ConstPointer>& argTypes, size_t i);
    PHORM_NOINLINE bool checkExprCallIdentifierArgs(Node& expr, ISymbol name,
                                                    const AgreedSlotTypes& agreed,
                                                    std::vector<TypeInfo::ConstPointer>& argTypes,
                                                    bool& hasUnresolvedFuncArgs);
    PHORM_NOINLINE void adaptOpenSlotLiteralArgs(Node& expr, ISymbol name, const AgreedSlotTypes& agreed,
                                                 ISymbol callQualifier, bool callLocalOnly,
                                                 std::vector<TypeInfo::ConstPointer>& argTypes);
    PHORM_NOINLINE void adaptGenericLiteralArgs(Node& expr, ISymbol name, TypeInfo::ConstPointer constructed,
                                                std::vector<TypeInfo::ConstPointer>& argTypes);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCallExplicitTypeArgs(
        Node& expr, ISymbol name, ISymbol callQualifier, const std::vector<TypeInfo::ConstPointer>& argTypes);
    // Whether an argument binds to its parameter (compatibility or a converting ctor); reports why
    // not. The one rule every call path holds its arguments to.
    bool checkArgumentBinds(TypeInfo::ConstPointer argType, TypeInfo::ConstPointer paramType,
                            Node& arg, const Node& call);
    // Unified overload resolution -- the largest single piece of the original
    // function. Same `fellThrough` contract as checkExprCallIdentifier.
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCallOverloadResolve(
        Node& expr, ISymbol name,
        const std::vector<TypeInfo::ConstPointer>& argTypes,
        ISymbol callQualifier, bool callLocalOnly, bool& fellThrough);
    // checkExprCallOverloadResolve's phases, in order: candidate collection (plain, converting-ctor
    // fallback, generic specialization), the pick among them, the `Module.name` callable global,
    // and the no-matching-overload diagnostic.
    PHORM_NOINLINE void collectOverloadCandidates(
        ISymbol name, const std::vector<CallableInfo*>& overloads,
        const std::vector<TypeInfo::ConstPointer>& argTypes, ISymbol callQualifier,
        bool callLocalOnly, std::vector<OverloadCandidate>& candidates);
    PHORM_NOINLINE TypeInfo::ConstPointer pickOverloadCandidate(
        Node& expr, ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
        ISymbol callQualifier, bool callLocalOnly, std::vector<OverloadCandidate>& candidates);
    PHORM_NOINLINE TypeInfo::ConstPointer checkQualifiedCallableGlobal(
        Node& expr, ISymbol name, ISymbol callQualifier,
        const std::vector<TypeInfo::ConstPointer>& argTypes,
        const std::vector<CallableInfo*>& overloads);
    PHORM_NOINLINE void reportNoMatchingOverload(
        Node& expr, ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
        const std::vector<CallableInfo*>& overloads);
    // checkExprCall's phases: the explicit `Type(args...)` constructor call (returns
    // checkExprCall's result), the module qualifier of a call (Module.func rewrites the
    // callee to a plain IDENTIFIER), and the UFCS rewrite obj.func(args) -> func(obj, args).
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCallConstructor(Node& expr);
    PHORM_NOINLINE ISymbol resolveCallQualifier(Node& expr);
    PHORM_NOINLINE void rewriteUfcsCall(Node& expr);
    // Callee is an expression: function pointer, closure, or a struct with
    // operator(). Also the destination when identifier resolution falls through.
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCallVariableCallee(
        Node& expr, TypeInfo::ConstPointer expectedType);

    PHORM_NOINLINE TypeInfo::ConstPointer checkExprBinary(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprBinaryNode(Node& expr,
                                                              TypeInfo::ConstPointer expectedType,
                                                              TypeInfo::ConstPointer preLeft,
                                                              bool hasPreLeft);
    // checkExprBinaryNode's phases, PHORM_NOINLINE for the same frame reason. The
    // operands' types land in `l` / `r`; a phase returning a type returns nullptr after
    // its diagnostic, and checkBinaryWidthRules / checkAssignmentTarget return false.
    PHORM_NOINLINE void checkBinaryOperands(Node& expr, TypeInfo::ConstPointer expectedType,
                                            TypeInfo::ConstPointer preLeft, bool hasPreLeft,
                                            bool isAssignment, TypeInfo::ConstPointer& l,
                                            TypeInfo::ConstPointer& r);
    PHORM_NOINLINE bool checkBinaryWidthRules(Node& expr, TypeInfo::ConstPointer l,
                                              TypeInfo::ConstPointer r);
    PHORM_NOINLINE TypeInfo::ConstPointer checkBinaryAssignment(Node& expr,
                                                                TypeInfo::ConstPointer l,
                                                                TypeInfo::ConstPointer r);
    PHORM_NOINLINE bool checkAssignmentTarget(Node& expr, TypeInfo::ConstPointer l);
    // `p = q` between two pointers: reads through both, refused where that cannot assign.
    PHORM_NOINLINE TypeInfo::ConstPointer checkAssignBetweenPointers(Node& expr,
                                                                     TypeInfo::ConstPointer l,
                                                                     TypeInfo::ConstPointer r);
    // A write through `target` to a const pointee (assignment or ++ / --): reported, true.
    bool refusedWriteThroughConst(TypeInfo::ConstPointer target, const Node& at);
    PHORM_NOINLINE TypeInfo::ConstPointer checkPointerAssignmentOp(Node& expr,
                                                                   TypeInfo::ConstPointer l,
                                                                   TypeInfo::ConstPointer r);
    PHORM_NOINLINE TypeInfo::ConstPointer checkBinaryValueOp(Node& expr,
                                                             TypeInfo::ConstPointer l,
                                                             TypeInfo::ConstPointer r);
    // A comparison of a char pointer with a string literal warned, since it compares no text;
    // true when it was.
    bool warnedLiteralComparison(const Node& expr, TypeInfo::ConstPointer l, TypeInfo::ConstPointer r);
    // A string literal read through where a non-pointer is wanted (`int x = "text"`) warned: the
    // literal is a `char*`, read as its first character, which is rarely what the text meant.
    void warnLiteralReadThrough(const Node& value, TypeInfo::ConstPointer slot);
    // Every warning about `value` landing in a slot of type `slot`.
    void warnValueIntoSlot(const Node& value, TypeInfo::ConstPointer slot);
    // A conversion that changes nothing warned: `value` is an explicit conversion to `slot`'s type,
    // landing in a slot of that type, of a value that converts to it by itself.
    void warnRedundantConversion(const Node& value, TypeInfo::ConstPointer slot);
    TypeInfo::ConstPointer redundantConversionSource(const Node& value, TypeInfo::ConstPointer slot);
    TypeInfo::ConstPointer selfMadeCastSource(const Node& value, TypeInfo::ConstPointer slot);
    // A widening conversion of an arithmetic operator's operand that the operator makes by itself
    // warned: the other operand already of its type, or (with `slot`) a literal and the
    // operator's value landing in a slot of its type.
    void warnRedundantOperandCasts(const Node& binary, TypeInfo::ConstPointer slot);
    // A statement that is only a call warned when the value it throws away (`type`) must not be:
    // the function is `#nodiscard`, or the type carries the MUST_USE trait (a Result).
    void warnDiscardedResult(const Node& expr, TypeInfo::ConstPointer type);
    void warnRedundantArguments(Node& call, ISymbol name, const CallableInfo* best,
                                const std::vector<TypeInfo::ConstPointer>& argTypes, ISymbol callQualifier,
                                bool callLocalOnly);
    // The type a literal argument would have written bare: its own (numericLiteralType),
    // or the slot type every overload agrees on when it fits, as checkExprLiteral types it.
    TypeInfo::ConstPointer bareLiteralArgType(const Node& lit, TypeInfo::ConstPointer hint) const;
    // An explicit conversion of a value to its own type warned, wherever it is.
    void warnIdentityConversion(const Node& cast, TypeInfo::ConstPointer operandType);
    // Inside a body checked away from where it is written (a generic's specialization, an inline
    // re-check): a conversion there may be needed for another instantiation, and is not warned.
    bool inTransportedBody() const;
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprLambda(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprClosure(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCoroutineLiteral(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprCall(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprIncDec(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprIndex(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprMemberAccessNode(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprUnary(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprBufferLiteral(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprStructLiteral(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprEnumVariant(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprRun(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprSpawn(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprSelf(Node& expr, TypeInfo::ConstPointer expectedType);
    PHORM_NOINLINE TypeInfo::ConstPointer checkExprMove(Node& expr, TypeInfo::ConstPointer expectedType);

    bool signaturesMatch(TypeInfo::ConstPointer a, TypeInfo::ConstPointer b);

    void checkWithStmt(const Node& w);

    void checkStmt(Node& stmt);

    // Check a statement occupying a `unique_ptr` slot, then apply a desugar node-swap if one was
    // requested. A statement-lowering pass (currently the container-for -> while desugar in
    // checkForEachStmt) builds a replacement node and stashes it in stmtReplacement_; this swaps it
    // into the owning slot. Only the block statement loops (checkBlock / checkBlockExpr) call this,
    // since a lowerable statement can only live in a block's statement vector.
    void checkStmtSlot(std::unique_ptr<Node>& slot);
    std::unique_ptr<Node> stmtReplacement_;   // set by a desugar in checkStmt; consumed by checkStmtSlot

    // Validates the parsed ASM_BLOCK AST (pin-mode rejection, RBP/RSP write
    // rejection, ...).
    void checkAsmBlock(Node& stmt);
    // checkAsmBlock's phases. Each reports its own diagnostic and returns false at the
    // first defect, where the block's check stops.
    bool checkAsmConstraintRegs(const Node& stmt);
    bool checkAsmLocals(const Node& stmt);
    bool checkAsmConstraintValues(Node& stmt);
    bool collectAsmLabels(const Node& stmt, std::vector<ISymbol>& labelDefs);
    bool checkAsmInstr(const Node& stmt, AsmInstr& instr, const std::vector<ISymbol>& labelDefs,
                       AsmClobberDerivation& derived);
    bool checkAsmAlignDirective(const Node& stmt, AsmInstr& instr);
    // The instruction's kInstrTable row, or -1 once its diagnostic is reported.
    int resolveAsmRowOrReport(const Node& stmt, const AsmInstr& instr);
    bool checkAsmMemOperandWidths(const Node& stmt, const AsmInstr& instr, const InstrDesc& row);
    bool checkAsmAvx512(const Node& stmt, const AsmInstr& instr, const InstrDesc& row);
    bool requireAsmV4(const Node& stmt, const std::string& what);
    bool checkAsmLabelOperands(const Node& stmt, const AsmInstr& instr, const InstrDesc& row,
                               const std::vector<ISymbol>& labelDefs);
    bool checkAsmImmediates(const Node& stmt, const AsmInstr& instr, const InstrDesc& row);

    // Index of the top-level statement currently being type-checked in
    // checkWithExpansion's pass 2. Lets expression-position comptime
    // evaluation (sigil-literal GRAFT_DIRECTIVE) use the same "prefix"
    // semantics top-level uses — statements [0, this) are visible.
    size_t currentTopLevelIndex_ = 0;
    Program* currentProgram_ = nullptr;

    // Comptime evaluations evaluateSyntaxOperand declined because an error was
    // already reported. The expression they leave untyped (a backtick literal, a
    // #graft) is a consequence of that error, so it must not draw a second one.
    size_t skippedComptimeEvals_ = 0;

    // While a top-level decorator expands: the types it and every later decorator have yet to
    // finish, taken when it starts. A stacked decorator moves its decl out mid-expansion, so the
    // program alone cannot say. Every drain inside the expansion holds these back.
    std::vector<AwaitingDecoration> awaitingDecoration_;
    int decoratorDepth_ = 0;

    // What a check compares before and after checking a value to learn whether the
    // value's failure is already explained: errors reported, plus evaluations
    // skipped because of an earlier one.
    size_t failuresAccounted() const;

    bool typesCompatible(TypeInfo::ConstPointer a, TypeInfo::ConstPointer b);

    // Store the inferred type on an expression node (for IR generation)
    static void setInferredType(Node& expr, TypeInfo::ConstPointer type);

    TypeInfo::ConstPointer intrinsic_recv(Node& expr);
    // Note: send / alive / kill / wait_for_actor have no per-call overload
    // dispatch here — registerActorIntrinsics installs proper (actor<X>*, ...)
    // overloads at actor declaration time and standard resolution does the
    // matching. The two send-specific side effects that overload resolution
    // alone can't express (no-receives diagnostic, move-tracking on the
    // message identifier) live inline in checkExpr's CALL case.

    // Predicate for "is t the canonical actor handle form, actor<T>*?".
    // Used by the two send-specific side-effect hooks above.
    static bool isActorPtr(TypeInfo::ConstPointer t) {
        return t && t->isPointer() && t->base && t->base->isActor();
    }
    // A coroutine, behind any number of pointers (the levels IRGen's
    // resolveExecutableHandle peels): a `send` to one moves an owning message.
    static bool isCoroutineHandle(TypeInfo::ConstPointer t) {
        while (t && t->isPointer()) t = t->base;
        return t && t->isCoroutine();
    }

    // Generic function specialization. The constructor variant takes an
    // expected return type and uses it as an extra inference source — lets
    // `Array<int>()` (zero args) and `Array<int>(arr)` (args don't fully
    // pin T) bind T from the constructed type, and lets the same scoring +
    // best-match loop pick among multiple overloads (default/copy/from-raw)
    // exactly as it does for ordinary calls.
    OverloadMatch trySpecializeGeneric(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes);
    OverloadMatch trySpecializeGeneric(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                       TypeInfo::ConstPointer expectedReturnType);
    // The same, with the generics drawn from `scope` rather than visibleHere(). An
    // operator query passes the side it was written on in `operatorSide`, and a
    // template declared on the other side is never minted: specializing checks the
    // body, so rejecting the result afterwards still reports that body's errors.
    // `leadingTypeArgs` binds the first type parameters outright (a call's partial
    // explicit arguments, `bit_cast<u64>(d)`); the rest are deduced, and a candidate
    // with no type parameter left to deduce is skipped.
    OverloadMatch trySpecializeGeneric(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                       TypeInfo::ConstPointer expectedReturnType,
                                       const VisibleSet& scope,
                                       std::optional<Fixity> operatorSide,
                                       const std::vector<TypeInfo::ConstPointer>& leadingTypeArgs);

    // Find a single-arg converting constructor `targetType(argType)`,
    // specializing a value-param/generic ctor on demand if needed (so it
    // also resolves e.g. `Array<int>(int<3>)` whose specialization is
    // lazy). Returns the ctor CallableInfo* or nullptr. Used by every
    // implicit-conversion site (var-decl init, return, assignment, args)
    // so they match the explicit `Type(arg)` ctor-call path.
    //
    // When `sourceExpr` is a buffer literal whose element type differs from
    // the resolved ctor's buffer parameter (e.g. a `char*<2>` literal flowing
    // into `Array<string>` via the `Array(string<2>)` ctor), it is re-checked
    // against that parameter type so its elements coerce (char* -> string) and
    // IRGen materialises the literal with the ctor's element type instead of
    // feeding mismatched bytes into the ctor's slots. Pass nullptr to skip the
    // re-check (pure "does a converting ctor exist?" query).
    CallableInfo* findConvertingCtor(TypeInfo::ConstPointer targetType,
                                     TypeInfo::ConstPointer argType,
                                     Node* sourceExpr);
    // Explicit instantiation `f<T1, T2>(args)`. Resolves the (single) generic
    // overload of `name`, builds bindings from explicitTypes, and forwards to
    // the shared finalizer.
    OverloadMatch specializeGenericExplicit(ISymbol name, const std::vector<TypeInfo::ConstPointer>& explicitTypes,
                                            const VisibleSet& scope);
    bool explicitArgsChooseByArguments(ISymbol name, const std::vector<TypeInfo::ConstPointer>& explicitTypes,
                                       const VisibleSet& scope);
    // The modules a written name is looked up in: visibleHere(), or the one its qualifier names
    // (`mod.name`: a call's recorded qualifier, or the identifier's own; `.name`: the script's).
    VisibleSet scopeOfName(const IdentifierData& id, ISymbol callQualifier) const;
    // The error for a call with explicit type arguments that several modules' generics answer.
    void reportAmbiguousGeneric(ISymbol name, const std::vector<CallableInfo*>& generics);
    // trySpecializeGeneric's choice among `name`'s generics in `scope` for these arguments (and the
    // return-type hint): the best candidate, its bindings (synthetic and user names) and its type
    // arguments in declaration order, with valueParamBindings_ left as its. generic null: none deduces.
    struct ChosenGeneric {
        CallableInfo* generic = nullptr;
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
        std::vector<TypeInfo::ConstPointer> concreteTypes;
        // valueParamBindings_ as the choice left it, for a specialization made later
        // (realizeCandidate) after other choices have replaced it.
        std::unordered_map<size_t, int64_t> valueBindings;
        // Other modules' generics that fit exactly as well: with one, an unqualified use is
        // ambiguous. Each has no ties of its own.
        std::vector<ChosenGeneric> ties;
    };
    // The specialization `chosen` names if one was already made, else null.
    CallableInfo* mintedSpecialization(const ChosenGeneric& chosen);
    // An overload candidate's callable, a pending generic specialized now that it is chosen.
    CallableInfo* realizeCandidate(OverloadCandidate& c);
    // As realizeCandidate, null when a pending generic specializes to nothing.
    CallableInfo* realizeCandidateIfAble(OverloadCandidate& c);
    // The generic among `name`'s that fits `argTypes` in `scope` (an operator's on `operatorSide`),
    // added to `candidates` as a pending candidate unless already there, and with it every other
    // module's that fits as well. A call's qualifier (`mod.name(...)`, `.name(...)`) narrows the
    // choice to that module's generics.
    void addGenericCandidate(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                             const VisibleSet& scope, std::optional<Fixity> operatorSide,
                             ISymbol callQualifier, bool callLocalOnly,
                             std::vector<OverloadCandidate>& candidates);
    // `generic`'s signature under `bindings` (and valueParamBindings_), without specializing.
    TypeInfo::Signature specializedSignature(
        CallableInfo* generic, const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    ChosenGeneric chooseGeneric(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                TypeInfo::ConstPointer expectedReturnType, const VisibleSet& scope,
                                std::optional<Fixity> operatorSide,
                                const std::vector<TypeInfo::ConstPointer>& leadingTypeArgs);
    // A generic's specialization under `bindings`: its concrete signature, function type and
    // type-substituted AST (not yet checked).
    struct BuiltSpecialization {
        TypeInfo::Signature signature;
        TypeInfo::ConstPointer funcType = nullptr;
        std::unique_ptr<Node> ast;
    };
    BuiltSpecialization buildSpecialization(CallableInfo* generic,
                                            const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // A specialization whose body another compile built (served: no AST of it here), its checked
    // type-substituted AST built again from the template whose substitution is its signature, and
    // kept by the registry: what a compile that must generate it once more builds from (an
    // actor's charging version). nullptr when no template in its module gives that signature.
    const Node* specializedAstFor(CallableInfo* served);
    // Shared specialization finalizer: cache-check, mangle, register, body
    // type-check. Both inference-driven (`trySpecializeGeneric`) and
    // explicit (`specializeGenericExplicit`) entry points feed it once
    // they've computed `bindings` and `concreteTypes`.
    OverloadMatch finalizeSpecialization(CallableInfo* generic,
                                         const std::vector<TypeInfo::ConstPointer>& concreteTypes,
                                         const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // finalizeSpecialization phase: the cache key -- the type args plus one VALUE_CONST per bound value param.
    std::vector<TypeInfo::ConstPointer> specializationKey(const Node* astTemplate,
                                                          const std::vector<TypeInfo::ConstPointer>& concreteTypes);
    // finalizeSpecialization phase: the clone of the template with types substituted and value params realised as consts.
    std::unique_ptr<Node> buildSpecializedAst(CallableInfo* generic, TypeInfo::ConstPointer funcType,
                                              const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // finalizeSpecialization phase: the name the specialization registers under, and in
    // `typeArgsInName` whether it had to carry the type arguments (CallableInfo::typeArgsInName).
    ISymbol specializationMangledName(CallableInfo* generic,
                                      const std::vector<TypeInfo::ConstPointer>& concreteTypes,
                                      const TypeInfo::Signature& concreteSig,
                                      const std::vector<TypeInfo::ConstPointer>& specKey,
                                      bool* typeArgsInName);
    // finalizeSpecialization phase: reuse the pre-registered stub or register anew, and record the specialization.
    CallableInfo* registerSpecialization(CallableInfo* generic, const TypeInfo::Signature& concreteSig,
                                         const std::vector<TypeInfo::ConstPointer>& specKey,
                                         ISymbol mangledName, CallableInfo* existingCallable,
                                         Node* specializedAst);
    // finalizeSpecialization phase: type-check the specialized body in the template module's context.
    void checkSpecializedBody(CallableInfo* generic, CallableInfo* specializedCallable,
                              TypeInfo::ConstPointer funcType,
                              const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
                              Node* specializedAst);
    // finalizeSpecialization phase: decide whether the specialization inlines and stamp its size facts.
    void chooseSpecializationInline(CallableInfo* generic, CallableInfo* specializedCallable,
                                    bool servedExpandable, bool servedVerdictInline,
                                    Node* specializedAst);
    // finalizeSpecialization phase: queue the body for IRGen, or keep the AST alive for inline expansion.
    void queueSpecialization(CallableInfo* specializedCallable, ISymbol genericModule,
                             std::unique_ptr<Node> specializedAst);
    bool inferTypeParams(const TypeInfo::Signature& genericSig,
                         const std::vector<TypeInfo::ConstPointer>& argTypes,
                         std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    bool inferSingleParam(TypeInfo::ConstPointer expected, TypeInfo::ConstPointer actual,
                          std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // One parameter against its argument, at the top: a by-value type parameter binds the
    // type of a COPY of the argument (copiedType).
    bool inferArgument(TypeInfo::ConstPointer expected, TypeInfo::ConstPointer actual,
                       std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // The type of a COPY of a `type` value (an `auto` variable, a by-value generic
    // parameter): its top-level const dropped, unless a copy constructor on the way refuses
    // a const source (TypeRegistry::copyMayDropConst).
    TypeInfo::ConstPointer copiedType(TypeInfo::ConstPointer type);
    // (No inferCycleStack_ any more. It guarded inferSingleParam's field-based
    // fallback against self-referential generics -- omap's `OMapNode<$0,$1>`
    // holds a buffer of pointers back to itself -- and that fallback is gone.
    // Walking a specialization's stored type ARGUMENTS cannot cycle the same
    // way: the arguments of `OMapNode<$0,$1>` are `$0` and `$1`, leaves, not the
    // node type again.)
    void substituteTypesInNode(Node& node,
                               const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
                               ISymbol module);
    // Resolve a comptime type reference (IDENTIFIER or module.Type) using generic
    // bindings and the type registry. Returns nullptr if not found.
    TypeInfo::ConstPointer resolveComptimeType(
        const Node& node,
        const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);

    // Compile-time if: evaluate type comparisons and boolean expressions during specialization.
    // Returns 1 (true), 0 (false), or -1 (not evaluable).
    int tryEvalComptimeCondition(const Node& cond,
                                 const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);

    // `expr` indexes a const `base` whose `operator []` has no const overload: named as that
    // gap, not as "not subscriptable".
    void reportNoConstIndexOp(TypeInfo::ConstPointer base, const Node& expr);
    // A struct (or enum) whose `operator []` overloads all refuse these index types: lists
    // them. False, reporting nothing, when the type has no `operator []` at all.
    bool reportNoIndexOpFor(TypeInfo::ConstPointer base, const std::vector<TypeInfo::ConstPointer>& indexTypes,
                            const Node& expr);
    // A statement-list `#if` at stmts[i] whose condition resolves here, replaced in place by
    // the taken branch's statements (spliced into the enclosing list, not nested as a block:
    // a comptime #if is a transparent conditional, so its declarations stay visible to the
    // statements after it). False, nothing changed, when it does not resolve.
    bool spliceResolvedComptimeIf(std::vector<std::unique_ptr<Node>>& stmts, size_t i,
                                  const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // The `#if` or `#assert` at stmts[i] of any statement list (a block's, a switch case's, a
    // block expression's) resolved in place; false, nothing changed, when it is neither or
    // does not resolve.
    bool resolveStatementDirective(std::vector<std::unique_ptr<Node>>& stmts, size_t i);
    // substituteTypesInNode for a statement list (a block's, a switch case's, a block
    // expression's): substitute each statement, then splice/prune the comptime #if / #switch /
    // #assert statements that now resolve.
    void substituteTypesInStatements(std::vector<std::unique_ptr<Node>>& stmts,
                                     const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
                                     ISymbol module);
    // A statement-list `#switch (TYPE)` at stmts[i] whose scrutinee resolves here: replaced by
    // the matching case's (or the default's) statements as a block, or removed when no case
    // matches. False, nothing changed, when the scrutinee does not resolve.
    bool resolveComptimeSwitchStmt(std::vector<std::unique_ptr<Node>>& stmts, size_t i,
                                   const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    // A statement-list `#assert` at stmts[i] whose condition evaluates here: reported when it
    // fails, and removed (it is compile-time only). False, nothing changed, when it does not
    // evaluate.
    bool resolveComptimeAssert(std::vector<std::unique_ptr<Node>>& stmts, size_t i,
                               const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);

    // The STRICT sibling of ComptimeCondEval::evalExpr, for a context that needs a real
    // constant rather than a condition. An identifier naming nothing makes this
    // FAIL, where evalExpr deliberately folds it to 0 -- an undefined name
    // in an `#if` must be falsey, C-preprocessor style, and that is load-bearing.
    // A buffer length cannot live with the same rule: 0 is a legal length, so an
    // unresolved name silently produced a zero-element buffer. Same evaluator
    // underneath; only the strictness differs, and they are named apart so a caller
    // cannot pick the wrong one by accident.
    // Each untyped `len(NAME)` operand in `e` given NAME's type in this scope, when that is a
    // concrete buffer: an `auto` global's type exists only once the checker has reached it.
    void bindScopeBufferLens(Node& e);
    // Each name in `e` of a const integer global the parser could not fold, its initializer in
    // its place (`LEG_COUNT` of `const size_t LEG_COUNT = len(LEGS)`, LEGS an auto global, typed
    // only by the checker), to `depth` names deep; a name `bindings` binds is left to it.
    void inlineScopeConstants(std::unique_ptr<Node>& e, int depth,
                              const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);
    std::pair<bool, int64_t> foldComptimeConstant(
        const Node& expr,
        const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);

    // Fold a deferred buffer size onto the declaration that carries it, rebuilding
    // the concrete buffer type. ONE implementation for every site that needs it --
    // ordinary checking, generic substitution, and struct fields.
    //
    // `lastChance` is what separates them: substitution can
    // legitimately run before every binding is known, so it stays quiet and leaves
    // the expression for a later pass, while ordinary checking is the end of the
    // line and must report. Returns false ONLY when it reported an error.
    bool resolveDeferredBufferSize(
        TypeInfo::ConstPointer& type,
        const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
        bool lastChance,
        ISymbol declName,
        const SourceLocation& loc);

    // `type` with every buffer length written as an expression (`i64<len(TABLE)>`) folded in
    // this scope, its elements' included. One that does not fold stays as it is.
    TypeInfo::ConstPointer foldBufferLengths(
        TypeInfo::ConstPointer type,
        const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings);

    // NTTP value-param bindings channel: value-param index -> bound
    // integral value. Transient per generic candidate in
    // trySpecializeGeneric (cleared per candidate); written by
    // inferSingleParam when a value-param buffer `T<N>` unifies with a
    // concrete buffer, read by substituteType to fold `T<N>` → `T<count>`.
    // A member (not threaded through signatures) so substituteType /
    // inferSingleParam need no extra parameter.
    std::unordered_map<size_t, int64_t> valueParamBindings_;

    // Callables taken as a function-pointer VALUE (address-take) during this
    // check. An inlinable spec is kept AST-only, but a function
    // pointer cannot inline — it needs a real body. After the check,
    // reconcileAddressTakenSpecs() promotes any address-taken, still-bodyless
    // inlinable spec into the pending-compile queue.
    std::unordered_set<const CallableInfo*> functionRefDemand_;
    void recordFunctionRefDemand(CallableInfo* ci);
    void reconcileAddressTakenSpecs();

    // Consumer re-check of an imported CONCRETE inlinable: clone + strip +
    // check* the parked transported AST in THIS registry so its callees rebind
    // locally, then set the CI's declAst so IRGen splices it. Idempotent (skips
    // once declAst is set). Triggered where a call / UFCS / operator / &f
    // resolves to such a callable.
    void recheckConcreteInline(CallableInfo* ci);
};
