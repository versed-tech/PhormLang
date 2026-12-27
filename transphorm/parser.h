#pragma once
#include <platphorm/flat_map.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>   // CallableRegistry (types() / callables() bodies)
#include <transphorm/comptime_cond.h>   // VisibleModulesFn
#include <transphorm/diagnostic.h>
#include <transphorm/ISymbol.h>
#include <transphorm/lexer.h>
#include <transphorm/signature_pattern.h>
#include <transphorm/type_info.h>

class TypeRegistry;
struct CompileContext;

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <filesystem>

// RAII guard for type context - ensures cleanup even on exceptions
class TypeContextGuard {
    Lexer& lexer;

public:
    explicit TypeContextGuard(Lexer& l) : lexer(l) {
        lexer.enterTypeContext();
    }

    ~TypeContextGuard() {
        lexer.leaveTypeContext();
    }

    // Delete copy/move to prevent misuse
    TypeContextGuard(const TypeContextGuard&) = delete;
    TypeContextGuard& operator=(const TypeContextGuard&) = delete;
    TypeContextGuard(TypeContextGuard&&) = delete;
    TypeContextGuard& operator=(TypeContextGuard&&) = delete;
};

// Forward decl for the hygiene scope guard below.
class Parser;

// RAII guard: push a fresh hygiene scope ID on construction; pop on
// destruction. Use at every binding-form parse site (function body,
// block, lambda, struct body, switch arm, range-for body, etc.) so
// every identifier consumed within is tagged with the active scope
// stack. The pop is unconditional — exceptions during parsing don't
// leak the scope ID.
class HygieneScopeGuard {
    Parser& parser;
public:
    explicit HygieneScopeGuard(Parser& p);
    ~HygieneScopeGuard();
    HygieneScopeGuard(const HygieneScopeGuard&) = delete;
    HygieneScopeGuard& operator=(const HygieneScopeGuard&) = delete;
    HygieneScopeGuard(HygieneScopeGuard&&) = delete;
    HygieneScopeGuard& operator=(HygieneScopeGuard&&) = delete;
};

// Helper struct for common function declaration parsing
struct FunctionPreamble {
    ISymbol name;
    std::vector<ISymbol> paramNames;
    TypeInfo::Signature params;
    ISymbol genericBaseName;  // For ctor/dtor of generic struct: base template name (e.g., "Box")
    // Name-position splice. Set when the function name is `$ident`
    // inside a quote body; `name` is the SPLICE_NAME sentinel.
    std::unique_ptr<Node> nameExpr;
    // Per-param-name splices. Parallel to paramNames; entry
    // is nullptr for plain `T name`, SPLICE_EXPR(IDENT-fill) for
    // `T $name`. Empty when no params carry splices (the common case
    // outside quote bodies). Caller hands this off to
    // FunctionDeclData.paramNameExprs.
    std::vector<std::unique_ptr<Node>> paramNameExprs;
    // Type-position splices in the signature (FunctionDeclData.paramTypeExprs /
    // returnTypeExpr): parallel to paramNames, empty when no parameter type is spliced.
    std::vector<std::unique_ptr<Node>> paramTypeExprs;
    std::unique_ptr<Node> returnTypeExpr;
};

// Where a speculative parse began, all of it: the lexer, and the current AND previous tokens.
// `previous` decides whether the next operator is prefix or infix (isInPrefixPosition), so a
// backtrack that restores only the lexer and `current` leaves the failed attempt's last token
// there: `at < -cap` (with `at` also an exported generic) read `<` as prefix after `at<...>`
// was tried and abandoned.
struct ParserCheckpoint {
    Lexer::LexerState lexer;
    Token current;
    Token previous;
};

class Parser {
public:
    Lexer lexer;
    Token previous;
    Token current;
    // While a `with` statement's OBJECT is parsed, `T {` there opens the body, not a struct
    // literal (as a condition's `{` does in Rust).
    int withObjectDepth = 0;
    // The objects of the enclosing `with` statements, innermost last: a `.field` in the body is
    // written as `obj.field`, so every later stage sees an ordinary member access.
    std::vector<const Node*> withObjects;
    DiagnosticEngine& diag;  // Reference to diagnostic engine
    bool panicMode = false;  // Error recovery mode flag
    // Latched once parseExpression's stack guard trips. Without it, recovery is
    // QUADRATIC: the guard returns an ERROR_NODE, the parser recovers, retries,
    // and descends again until it trips once more -- measured 14.6 s at 1,200
    // nesting levels and 39.1 s at 2,000 (~n^1.9). A stack-exhausted parse
    // cannot succeed, so report ONCE and then return an ERROR_NODE immediately
    // rather than re-descending.
    bool stackExhausted_ = false;
    std::filesystem::path sourcePath_;  // Path of source file being parsed
    ISymbol moduleName_;  // Module name when compiling via phorm -c (empty for scripts)
    FlatSet<ISymbol> genericFuncNames_;  // Names declared as function<T>
    FlatMap<ISymbol, ISymbol> importAliases_;  // `import M as A;`: A to M
    uint32_t operatorDirectiveCounter_ = 0;  // Per-#operator-directive index in this module (identity for dedup)
    uint32_t literalDirectiveCounter_ = 0;   // Per-#literal-directive index — same conflict-as-error identity model

    uint32_t registryHookCounter_ = 0;       // Per-#on_register-directive index, likewise
    uint32_t traitRequirementsCounter_ = 0;  // Per-`#trait ... requires` index, likewise
    std::vector<ISymbol> onRegisterParams_;  // The type parameters of the #on_register whose body is being parsed

    // Compile-time #if directive support
    int ifDirectiveDepth_ = 0;

    // Macro kernel. Tracks nesting of `quote { ... }` so that
    // `$ident` / `$@ident` splice placeholders are accepted ONLY inside a
    // quote body. Outside a quote, `$` remains a parse error (a Phorm
    // identifier cannot start with `$`, so there's no legitimate non-quote
    // use). Depth counter rather than a bool so nested quotes keep behaving
    // correctly.
    int quoteDepth_ = 0;

    // Parameter-name splice carrier. `parseTypes` populates
    // this with one entry per parameter when called inside a quote
    // body: a SPLICE_EXPR for `T $name`, nullptr for plain `T name`.
    // `parseFunctionDecl` reads the vector after `parseTypes` returns
    // and moves the splices onto `FunctionDeclData.paramNameExprs`.
    // Caller is responsible for clearing before each parseTypes that
    // it intends to read from. Default-empty between uses.
    std::vector<std::unique_ptr<Node>> pendingParamNameSplices_;
    // The same for the signature's type splices: one carrier per parameter (nullptr for a type
    // written plainly) and the return type's, inside a quote body.
    std::vector<std::unique_ptr<Node>> pendingParamTypeSplices_;
    std::unique_ptr<Node> pendingReturnTypeSplice_;

    // Type-position `#graft <expr>` support. When parseType encounters
    // `#graft`, it registers a forward-declared struct under
    // `pendingGraftAliasName_` (the LHS of an enclosing `using NAME =`,
    // set by parseUsingDecl before the RHS parseType call). When unset,
    // parseType invents a gensym'd name (inline graft type usage). The
    // GRAFT_DIRECTIVE nodes themselves are accumulated in
    // pendingGraftTypeDecls_ during parse and flushed into
    // program->statements at the end of parse() so the existing
    // expandGraftAtIndex (with boundTypePlaceholder set) finalizes them
    // during type-checking.
    ISymbol pendingGraftAliasName_;
    // Which KIND of placeholder the enclosing `using` asked for. The parser
    // has to commit to struct-or-enum before the handler has run -- the
    // handler is comptime-eval'd at type-check time, long after this -- and
    // nothing else in the source carries the answer, which is why the keyword
    // is REQUIRED on the `using ... = #graft ...;` form rather than inferred.
    // Unset for the inline form (`function f(#graft h() x)`), which gensyms a
    // name and stays struct-only: an anonymous enum in parameter position has
    // no caller.
    enum class GraftAliasKind : uint8_t { None, Struct, Enum };
    GraftAliasKind pendingGraftAliasKind_ = GraftAliasKind::None;
    std::vector<std::unique_ptr<Node>> pendingGraftTypeDecls_;
    int graftTypeGensymCounter_ = 0;

    // Type-expression carrier. When `parseType` runs inside
    // a quote body and produces a splice-bearing type expression
    // (`$T` directly, or a generic instantiation like `Array<$T>` whose
    // args include splices), it stashes the SPLICE_EXPR / TYPE_APPLY
    // AST node here and returns the `t_type_splice_placeholder`
    // sentinel TypeInfo. The caller (parseStatementBody for VAR_DECL,
    // parseStruct field loop for FIELD_DECL) reads this after the
    // parseType call and attaches it to the decl's `typeExpr`. Reset
    // at every parseType entry so recursive (generic-arg) parsing
    // doesn't carry across siblings.
    std::unique_ptr<Node> pendingTypeExpr_;

    // `int a = 1, b = 2;`: the declarations after the first, waiting for the statement list
    // that takes the first (`first`) to put them after it (appendStatement).
    struct SiblingDecls {
        const Node* first = nullptr;
        std::vector<std::unique_ptr<Node>> decls;
        Token at;   // the first sibling's name, where a misplaced group is reported
    };
    SiblingDecls pendingSiblingDecls_;
    // Push `stmt` onto a block's statement list, then the sibling declarations of a comma
    // declaration it began (reporting siblings left by a body that was no list's statement).
    void appendStatement(std::vector<std::unique_ptr<Node>>& list, std::unique_ptr<Node> stmt);
    // Where only one declaration can stand: report the siblings waiting, if any, and drop them.
    void refuseSiblings(const char* message);
    // `$T a, b;` in a quote: the spliced type (null: none) on the declaration just parsed and on
    // the siblings it left waiting.
    void attachTypeSplice(Node& decl, std::unique_ptr<Node> typeSplice);

    // Generic type parameter scope: user name → TYPE_PARAM pointer (e.g., "B" → $0, "T" → $1)
    // Active only during parsing of a generic declaration's signature + body.
    FlatMap<ISymbol, TypeInfo::ConstPointer> typeParamScope_;

    // Non-type (value) template parameter scope: user name → value-param
    // index (e.g. `function<T, size_t N>` → "N" → 0). Separate index space
    // from typeParamScope_. Active only during a generic function's
    // signature + body parse; consulted when a buffer size `T<N>` names a
    // value-param so the buffer is registered as a value-param buffer
    // (registerValueParamBuffer) rather than a literal/deferred one.
    FlatMap<ISymbol, size_t> valueParamScope_;

    // Hygiene: set-of-scopes. `nextScopeId_` issues fresh IDs at
    // each binding form (function, block, lambda, struct body, etc.).
    // `scopeStack_` holds the currently-active scope IDs, innermost
    // last. Every identifier consumed in the parser gets its current
    // stack snapshot stamped as `scopeSet`. Populated but not yet
    // consulted by the resolver.
    int nextScopeId_ = 1;          // 0 reserved for "no scope" sentinel
    std::vector<int> scopeStack_;  // top-of-stack = innermost active scope

    // Push/pop helpers — RAII guard below is the canonical use.
    int hygieneEnterScope() {
        int id = nextScopeId_++;
        scopeStack_.push_back(id);
        return id;
    }
    void hygieneExitScope() {
        if (!scopeStack_.empty()) scopeStack_.pop_back();
    }
    // Snapshot the current scope stack as a ScopeSet (sorted-unique;
    // empty when no scope is active). The parser stamps this on every
    // binding occurrence and every IDENTIFIER reference at construction.
    ScopeSet currentScopeSet() const {
        // scopeStack_ is push-ordered; IDs are monotonic so it's already
        // sorted ascending. Empty stack = empty set (module/global).
        return scopeStack_;
    }

public:
    // Auto-registering constructor. Registers `source` with the diagnostic
    // engine, captures the assigned sourceId, and stamps every Token / Node
    // produced by this Parser with it. This is the right constructor for
    // any caller that owns a freshly-allocated buffer (the primary user
    // file, a per-test source).
    Parser(std::string_view source, CompileContext& ctx,
           DiagnosticEngine& diagnostics);

    // Explicit-id constructor. Does NOT register the buffer; the caller is
    // asserting that some other Parser already owns `sourceId` and that
    // diagnostics on these nodes should resolve against that pre-existing
    // buffer. Used by the interpolated-string subParser (shares parent's
    // id so segment errors anchor in the parent buffer) and by tooling
    // (LSP) that lexes for token records without going through Diag.
    Parser(std::string_view source, CompileContext& ctx,
           DiagnosticEngine& diagnostics, int sourceId);

    // Set source file path (for resolving relative imports, and naming the file in diagnostics)
    void setSourcePath(const std::filesystem::path& path) {
        sourcePath_ = path;
        diag.nameSource(lexer.sourceId(), Strng(path.string().c_str()));
    }

    // Set module name (for phorm -c: types are registered under this module)
    void setModuleName(ISymbol name) { moduleName_ = name; }
    ISymbol moduleName() const { return moduleName_; }
    // What an unqualified name in the text being parsed can resolve to: the visible set of
    // the context's compile unit, whose text this is (a macro splice's sub-parser too;
    // inside the import preamble, before any import is recorded, builtins alone).
    const VisibleSet& visibleHere();
    // visibleHere, handed to the comptime evaluator.
    VisibleModulesFn visibleFn();
    // A generic type name several visible modules define.
    void reportAmbiguousGeneric(ISymbol name, const std::vector<ISymbol>& modules);

    // Access registries
    TypeRegistry& types() { return lexer.callables().types(); }
    const TypeRegistry& types() const { return lexer.callables().types(); }
    CallableRegistry& callables() { return lexer.callables(); }
    const CallableRegistry& callables() const { return lexer.callables(); }
    std::unique_ptr<Program> parse();
    // A statement from a macro's text. The expansion of a decorator or a #graft lands
    // at a module's top level, so the top level's forms are accepted as well: `export`,
    // the `#on_entry` / `#on_exit` hooks, an `#inline` / `#noinline` declaration and `#assert`.
    // One statement only: a declaration of several names is refused.
    std::unique_ptr<Node> parseSplicedStatement();
    std::unique_ptr<Node> parseSplicedStatementBody();
    // `#inline` / `#noinline` / `#nodiscard` (one or more) and the `function` or `operator` they
    // mark, `current` on the first. Null when neither keyword follows (reported) or the
    // declaration did not parse.
    std::unique_ptr<Node> parseMarkedDirectiveDecl();
    // `#on_entry function ...` / `#on_exit function ...`, `current` on the directive.
    // Null, reported, when it does not annotate a plain function.
    std::unique_ptr<Node> parseHookDecl();
    // The token the parser stands on: END_OF_FILE once the input is consumed.
    const Token& currentToken() const { return current; }

    // A speculative parse: take a checkpoint, try, and rewind to it if the try fails.
    ParserCheckpoint checkpoint() const;
    void rewind(const ParserCheckpoint& at);

    void advance() {
        previous = current;
        current = lexer.nextToken();
        if (current.type == Token::Type::INT_LITERAL) checkOctalLiteral(current);
    }
    // A leading 0 makes an integer literal octal, as in C. A digit 8 or 9 in one is an
    // error (the parse would stop there and silently yield a different number); a
    // literal whose octal and decimal readings differ (`010`) warns, naming its value.
    void checkOctalLiteral(const Token& tok);
    bool match(Token::Type type);
    // Is this the current token's text? Compared as text: a statement tries some twenty keywords
    // in turn, and interning each one to compare symbols costs a hash and a probe a miss.
    bool lexemeIs(std::string_view text) const { return std::string_view(current.lexeme) == text; }
    bool matchKeyword(std::string_view kw);
    void reportExpected(std::string_view what);   // "Expected 'what', got '<current>'"
    bool expectKeyword(std::string_view kw);
    bool matchPunct(std::string_view punct);
    bool expectPunct(std::string_view punct);
    bool matchOperator(std::string_view lexeme);  // any operator
    bool matchArrayBrackets() { return matchPunct("[]"); }

    // Parse everything after the `#addTrait` keyword, in either the concrete
    // (`#addTrait Widget "X";`) or the generic-template
    // (`#addTrait<T> Array<T> "X";`) form. Shared by the top-level and
    // block-statement directive sites. Returns the diagnostic, empty on success.
    std::string parseAddTraitDirective();
    std::string parseAddTraitTo();
    std::unique_ptr<Node> parseAddTraitToValue();
    // Everything after `#trait`: `"NAME";` registers a user-defined trait. Same two sites,
    // same contract.
    std::string parseTraitDirective();
    // ... and `<T> "NAME" requires SIGNATURE, ...;`, one that follows from T's functions.
    std::string parseTraitRequirements();
    // `operator ==(T, T) -> bool` or `hash(T) -> size_t`, over type parameters in scope, each of
    // which it must use. False once reported, naming `directive`.
    bool parseSignaturePattern(const std::string& directive, const std::vector<ISymbol>& typeParams,
                               SignaturePattern& pattern);

    bool isInPrefixPosition() const;
    // A module-qualified operator starting at `current`: `mod.OP` (current is the module
    // IDENT, the dot directly after it) or `.OP` (current is the DOT; the unit's own
    // module). Looks ahead only --
    // nothing is consumed; on a match fills the operator token, the qualifier, and how
    // many tokens the form spans.
    bool peekQualifiedOperator(Token& opTok, OperatorQualifier& qualifier, int& tokenCount);

    // Compute the end position immediately past the last-consumed token.
    // Lexemes are stored as ISymbol (an interned string); for single-line
    // tokens (the overwhelming majority — identifiers, keywords, operators,
    // numeric / char / single-line-string literals) the end column equals
    // column + lexeme.size(). Multi-line tokens (rare: multi-line string
    // literals) get under-reported here; an LSP that cares about exact
    // ranges for those would need lexer-level end tracking. Empty lexemes
    // (synthetic tokens, EOF) collapse to a single-character extent so
    // ranges never go backwards.
    int previousEndLine() const { return previous.line; }
    int previousEndColumn() const {
        int len = static_cast<int>(previous.lexeme.size());
        return previous.column + (len > 0 ? len : 1);
    }

    // Helper to set source location on AST nodes from tokens. The end
    // position comes from `previous` (the last consumed token at the time
    // of node construction, since rule completion implies all tokens for
    // this node have been consumed). Without this, hover / find-node-at /
    // semantic-tokens see degenerate single-point ranges and miss every
    // identifier under the cursor.
    template<typename T>
    T* setLoc(std::unique_ptr<T>& node, const Token& tok) {
        if (node) {
            int el = previousEndLine();
            int ec = previousEndColumn();
            // Reject backwards ranges (start ahead of computed end) by
            // collapsing to a one-char extent at the start token.
            if (el < tok.line || (el == tok.line && ec <= tok.column)) {
                el = tok.line;
                ec = tok.column + std::max(1, static_cast<int>(tok.lexeme.size()));
            }
            node->setLocation(tok.line, tok.column, el, ec);
            node->sourceId = tok.sourceId;
        }
        return node.get();
    }

    template<typename T>
    T* setLoc(std::unique_ptr<T>& node, int line, int col) {
        if (node) {
            int el = previousEndLine();
            int ec = previousEndColumn();
            if (el < line || (el == line && ec <= col)) {
                el = line;
                ec = col + 1;
            }
            node->setLocation(line, col, el, ec);
            node->sourceId = lexer.sourceId();
        }
        return node.get();
    }

    TypeInfo::ConstPointer resolveBaseType();
    // resolveBaseType's chain: it takes the directive and splice forms, resolveKeywordType
    // the keyword-introduced types and `.Name`, resolveNamedType a type named by identifier.
    TypeInfo::ConstPointer resolveKeywordType();
    TypeInfo::ConstPointer resolveNamedType();
    TypeInfo::ConstPointer parseLambdaType();
    TypeInfo::ConstPointer parseClosureType();
    TypeInfo::ConstPointer parseFunctionPointerType();
    TypeInfo::ConstPointer parseType();
    // One `<N>` of a buffer type: its length, and the value parameter it names when it is one
    // alone. `expr` is null when an error was reported.
    struct BufferLength {
        std::unique_ptr<Node> expr;
        bool isValueParam = false;
        size_t valueParamIdx = 0;
    };
    BufferLength parseBufferLength();
    // The buffer of `length` elements of type `elem`.
    TypeInfo::ConstPointer bufferOfLength(TypeInfo::ConstPointer elem, BufferLength length);

    // One argument of a generic argument list: `int` in `pool<int, 4>`, and
    // also the `4`. An integer literal there is a non-type (value) argument and
    // becomes a VALUE_CONST type, which is what lets the whole specialization
    // machinery keep working on `vector<TypeInfo::ConstPointer>`.
    //
    // Separate from `parseType` on purpose: an integer is a type argument ONLY
    // inside `<...>`. Teaching `parseType` itself to swallow integers would make
    // `int 5 x;` parse a little further before failing and would blunt every
    // "expected a type" diagnostic in the language.
    TypeInfo::ConstPointer parseTypeArgument();
    // `A, B, ...>` after the `<` of `name<...>`, checked against `arity`. argSplices[i] is arg
    // i's deferred SPLICE_EXPR / TYPE_APPLY (from pendingTypeExpr_), else null. False on error.
    bool parseTypeArgList(ISymbol name, size_t arity, std::vector<TypeInfo::ConstPointer>& typeArgs,
                          std::vector<std::unique_ptr<Node>>& argSplices);
    // The arguments of generic template `module.name` after its `<`, specialized; or, when an
    // argument defers to instantiate time, the splice placeholder with a TYPE_APPLY left in
    // pendingTypeExpr_ for the calling decl. Null on error.
    TypeInfo::ConstPointer parseGenericTypeArgs(ISymbol name, ISymbol module, size_t arity);
    TypeInfo::ConstPointer parseReturnType();
    TypeInfo::Signature parseTypes(std::vector<ISymbol>* names);
    TypeInfo::Signature parseTypes(std::vector<ISymbol>* names, bool* outVariadic);
    // Pratt parsing
    // Buffer-first `[` dispatch: speculatively parse a primitive buffer literal
    // (`[a, b, c]` → `T<N>`); on failure (a separator that isn't `,`/`]`, e.g.
    // `for`), rewind and route the raw bracket body to the no-prefix `[`
    // #literal handler (the std list-comprehension lowering). The compiler
    // knows nothing about comprehensions.
    std::unique_ptr<Node> parseBracketLiteral();
    // Lower a sigil literal token (lexer-emitted prefixed, or parser-scanned
    // no-prefix) to a comptime `#graft handler(body, suffix)` expression.
    std::unique_ptr<Node> lowerSigilLiteral(const Token& tok);
    // A no-prefix sigil the parser scans itself, its open delimiter already taken as a
    // token (`openTok`): scan the body, lower it, and move past it.
    std::unique_ptr<Node> takeNoPrefixSigil(const Token& openTok, char open, char close, bool nestable);
    // `type`: the struct when the parser already resolved it (a specialization,
    // `Box<int>{...}`), carried on the node; null for a plain name the checker resolves.
    std::unique_ptr<Node> parseStructLiteral(ISymbol typeName, ISymbol module, TypeInfo::ConstPointer type);
    std::unique_ptr<Node> parseExpression(int minPrecedence);
    std::unique_ptr<Node> parsePostfix(std::unique_ptr<Node> left);
    std::unique_ptr<Node> parseLambdaLiteral();
    std::unique_ptr<Node> parseClosureLiteral();
    std::unique_ptr<Node> parseCoroutineLiteral();
    std::unique_ptr<Node> parseIfExpr();
    std::unique_ptr<Node> wrapInBlock(std::unique_ptr<Node> expr);
    std::unique_ptr<Node> parsePrimary();
    // MSVC allocates the union of every branch's locals in one frame, paid per
    // level of expression nesting, because parsePrimary stays live across
    // parsePostfix's recursion into call arguments. These pieces own their
    // locals in frames that exist only while that kind of primary is being
    // parsed. Same treatment as the checkExpr* and checkExprCall* families.
    std::unique_ptr<Node> parsePrimaryLiteralOrKeyword();
    // A char / string / sigil / numeric literal or `true` / `false` / `null`; null when
    // current is none of those.
    std::unique_ptr<Node> tryParseLiteral();
    // A primary that starts with an identifier, and its two speculative forms: an explicit
    // generic call `name<T>`, and a parametric type `Name<Args>` followed by `::`, `*(`,
    // `(` or `{`. The latter returns false when `expr` holds an error to return as it is.
    std::unique_ptr<Node> parsePrimaryIdentifier();
    std::unique_ptr<Node> tryParseGenericFnCall(const Token& tok, ISymbol identName);
    // The module a qualifier written `q.` names: what `import M as q;` made it stand for, else `q`.
    ISymbol moduleOfQualifier(ISymbol qualifier) const;
    // `mod.name<T>` after `mod` (a module or an import's alias), for a generic function of that
    // module: `name<T>` carrying the module. Null with nothing consumed when it is not one.
    std::unique_ptr<Node> tryParseQualifiedGenericFn(const Token& tok, ISymbol qualifier);
    bool parseParametricTypeExpr(const Token& tok, ISymbol identName,
                                 std::unique_ptr<Node>& expr);
    // After `Type::` for a type already resolved: its variant, or a scoped-alias cast.
    std::unique_ptr<Node> parseVariantOfType(TypeInfo::ConstPointer type, const std::string& spelled, const Token& tok);
    // The type suffixes after `base`, applied, when `::` follows them; else null, nothing consumed.
    TypeInfo::ConstPointer suffixedBeforeScope(TypeInfo::ConstPointer base);
    // Parses `( expr )` — shared by runtime `if (cond)` and comptime
    // `#if (cond)`. Returns nullptr on missing `(` or `)`; the caller is
    // responsible for error recovery (typically synchronize()).
    std::unique_ptr<Node> parseParenExpr();

    // Build a freshly-located ERROR_NODE. Used at error-recovery sites where
    // a production can't complete — produces a non-null AST placeholder so
    // the parent node always has a walkable child.
    std::unique_ptr<Node> makeErrorAt(const Token& tok);
    std::unique_ptr<Node> parseReturnTail(const Token& tok, bool toCaller);
    // An enum variant after its `::`: the name, then `(payload)`, `()` (emptyConstruct: an
    // explicit no-payload construction), or nothing. False on error; a missing name reports
    // `nameError`.
    struct VariantTail {
        ISymbol name;
        std::unique_ptr<Node> payload;
        bool emptyConstruct = false;
    };
    bool parseVariantTail(VariantTail& out, const char* nameError);
    static bool isDeclMarker(const Token& t);
    bool parseMarkedDecl(const char* prefix, std::unique_ptr<Node>& decl);
    bool parseCallableGenericParams(const char* kind, std::vector<ISymbol>& typeParams, size_t& valueParamCount);
    void prescanDeclarations();
    void prescanGenericFunctionNames(const std::vector<Lexer::LexerState>& sites);
    // Named integer constants (CompileContext::namedConstants): every unconditional top-level
    // `const` folded before the parse, so one is usable above its declaration; recorded as
    // each declaration is parsed; and substituted, as a literal, into a comptime expression.
    // A `const` global of concrete buffer type is recorded too (CompileContext::namedBuffers),
    // and a name of one gets its type there, so the buffer's `len` folds.
    void prescanNamedConstants(std::vector<Lexer::ConstantSite> sites);
    // One site: false when another pass may still record something there.
    bool prescanNamedConstant(const Lexer::ConstantSite& site);
    void recordNamedConstant(const Node& decl);
    // The constant an identifier names here (module-qualified when `module` is set): false
    // when it names none, or a type or generic parameter in scope.
    bool namedConstantHere(ISymbol module, ISymbol name, int64_t& value, TypeInfo::ConstPointer& type);
    // The buffer type of the `const` global an identifier names here, as namedConstantHere
    // finds a constant; null when it names none.
    TypeInfo::ConstPointer namedBufferHere(ISymbol module, ISymbol name);
    void bindNamedConstants(std::unique_ptr<Node>& expr);
    // `why` says what stopped the parse when it fails.
    bool tryParseTypeArgs(std::vector<TypeInfo::ConstPointer>& typeArgs, std::string& why);
    void traceRejectedTypeArgs(ISymbol name, const Token& tok, const std::string& why,
                               const DiagnosticEngine::Mark& mark);
    bool parseCallArgs(std::vector<std::unique_ptr<Node>>& args);
    std::unique_ptr<Node> parseConstructorCall(TypeInfo::ConstPointer type, const Token& tok);

    // Enum try_get desugaring
    std::unique_ptr<Node> desugarTryGet(std::unique_ptr<Node> call);

    // Statements
    std::unique_ptr<Node> parseStatement();
    // Internal body of parseStatement — callers go through the wrapper which
    // stamps the returned node with the starting token's source location if
    // no specific parser already did.
    std::unique_ptr<Node> parseStatementBody();
    // parseStatementBody's arms. A `try` arm returns null, having consumed nothing, when the
    // statement is not its shape.
    std::unique_ptr<Node> tryParseQuoteSpliceStatement();
    std::unique_ptr<Node> parseSpliceTypedVarDecl();
    std::unique_ptr<Node> parseStmtSplice(bool isList);
    std::unique_ptr<Node> tryParseDeclaration();
    std::unique_ptr<Node> tryParseCoroutineOrActor();
    std::unique_ptr<Node> parseEnumDecl();
    std::unique_ptr<Node> parseStructDecl();
    // A struct's members up to its `}`: null once they parsed, else the error node.
    std::unique_ptr<Node> parseStructBody(
        const Token& structTok, TypeInfo::Fields& fields,
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& typeAliases,
        std::vector<std::unique_ptr<Node>>& fieldDecls);
    std::unique_ptr<Node> parseSwitchStmt();
    // `<T, size_t N>` after `struct` / `enum` (the `<` is current): one index space for type
    // and value parameters, registered in typeParamScope_ / valueParamScope_. False, after
    // reporting, on a malformed list; `what` names the declaration in the message.
    bool parseDeclTypeParams(const char* what, std::vector<ISymbol>& typeParams);
    // `$ident` or `#name` at a name position inside a quote body, as the SPLICE_EXPR apply
    // time resolves (`#name` is IdentName: its fill is a char*). Null when the token is
    // neither, leaving a plain name to the caller; null with `bad` set after reporting a `$`
    // no identifier follows. `position` ends that message's "at ...".
    std::unique_ptr<Node> parseNameSplice(const std::string& position, bool& bad);
    // constAuto: `const auto` -- no written type to carry the const, so the declaration does.
    std::unique_ptr<Node> parseVarDecl(TypeInfo::ConstPointer preType, const ISymbol* preName, bool constAuto);
    std::unique_ptr<Node> parseVarDeclNamedBy(TypeInfo::ConstPointer type, std::unique_ptr<Node> nameSplice);
    // Dispatch from parseStatementBody after a type has been parsed: consume
    // either an IDENT name or `$ident` (the latter only inside a quote body
    // — see quoteDepth_) and produce a VAR_DECL. The `$ident` form builds
    // the VAR_DECL with name = sym::SPLICE_NAME (sentinel) and nameExpr =
    // SPLICE_EXPR(IDENT(ident)); __syn_instantiate fills the actual name at
    // comptime. Returns nullptr if the next token is neither IDENT nor a
    // legal `$ident` so the caller can fall through to expression parsing.
    std::unique_ptr<Node> parseVarDeclAfterType(TypeInfo::ConstPointer type);
    std::unique_ptr<Node> parseGlobalVarDecl();  // Top-level global variable declaration
    bool isModuleQualifiedTypeAhead();           // sitting on `module.Type name`?
    bool moduleHasType(ISymbol name, ISymbol module) const;   // a type or a generic one, by that name
    bool parenthesizedForIsCStyle();             // at `for (`: a `;` directly inside?
    std::unique_ptr<Node> parseFunctionDecl();
    std::unique_ptr<Node> parseDestructorDecl();
    // std::unique_ptr<Node> parseCloneDecl();  // Reserved: clone = byte-copy + constructor for now
    std::unique_ptr<Node> parseOperatorDecl();
    bool parseOperatorSignature(ISymbol& lexeme, bool lexemeParsed, std::vector<ISymbol>* names,
                                TypeInfo::Signature& params, Fixity& fixity);
    std::unique_ptr<Node> parseCoroutineFunctionDecl();
    std::unique_ptr<Node> parseActorFunctionDecl();
    std::unique_ptr<Node> parseExternDecl(ISymbol libraryPath);
    std::unique_ptr<Node> parseFromBlock();
    std::unique_ptr<Node> parseImportDecl();
    std::unique_ptr<Node> parseExportDecl();
    // Parses `using [<T>] Name = Type;` or `using Name = #graft <expr>;`.
    // For the plain alias path: registers in the type registry and
    // returns nullptr (no AST artifact). For the graft path: registers
    // a forward-declared struct under Name and returns a GRAFT_DIRECTIVE
    // node carrying the source expression + the placeholder TypeInfo;
    // the caller pushes the node into program.statements and the type-
    // checker finalizes the placeholder at expansion time. On parse
    // error returns an ERROR_NODE (never nullptr-on-error so the
    // nullptr/node distinction is unambiguous).
    std::unique_ptr<Node> parseUsingDecl();
    std::unique_ptr<Node> parseCStyleFor();
    // Whether the current token starts a TYPE, so what follows is a declaration: a registered
    // type, alias or template, the enclosing generic's type parameter, `const`, `closure`, an
    // own-unit `.Name`. The one test a statement and a for-loop init both use.
    bool currentStartsType();
    std::unique_ptr<Node> parseContainerFor();
    std::unique_ptr<Node> parseBlock();
    // A directive in a statement list (a block's, a switch case's, a block expression's) into
    // `out`; false, nothing consumed, when the current token is not one.
    bool parseStatementDirective(std::vector<std::unique_ptr<Node>>& out);
    // `#assert`, `#trait` or `#addTrait`, which a statement list and the top level take alike,
    // but that only one `inBody` may mark the type a variable holds.
    bool parseAssertOrTraitDirective(std::vector<std::unique_ptr<Node>>& out, bool inBody);
    std::unique_ptr<Node> parseBlockExpr();
    std::unique_ptr<Node> parseBlockExprBody();  // '{' already consumed
    std::unique_ptr<Node> parseBraceExpr();      // '{' already consumed; always a block expr

    // Error recovery methods
    void synchronize();  // Skip to next safe synchronization point
    void reportError(std::string_view message);  // Report error with current token location
    void reportErrorAt(const Token& tok, std::string_view message);  // ... at `tok`'s location
    // A declared name must not be a built-in type name (`int u8 = 1;`): those are reserved
    // (reference ch. 2, the keyword table's Types column), and a variable spelled like one turns
    // every later use of the type in its scope into an expression, silently. `what` names the
    // declaration ("variable", "parameter", ...).
    void rejectBuiltinTypeName(ISymbol name, const Token& at, const char* what);
    bool isAtStatementBoundary() const;  // Check if at a safe sync point

    // Function declaration helpers
    FunctionPreamble parseFunctionPreamble(const char* kindName);
    TypeInfo::ConstPointer registerFunctionType(TypeInfo::Signature& params, const char* kindName);

    // Compile-time #if directive support (top-level)
    // Which directive a false-branch skip landed on (top-level #if / #elseif / #else / #endif chain).
    enum class IfBranch { Endif, Else, Elseif };
    int evalDirectiveCondition();    // Evaluate #if condition, returns 1 (true), 0 (false), or -1 (error)
    IfBranch skipToElseifElseOrEndif(); // Skip a false branch; stop at matching #elseif (UNCONSUMED, for re-eval) / #else / #endif (consumed)
    // A declaration- or statement-level #if / #elseif / #else / #endif at `current`: the
    // taken branch is parsed in place by the caller's loop (its depth counted in
    // ifDirectiveDepth_), the rest skipped. True when `current` was one of them; an
    // #elseif to re-evaluate is left rewritten as #if for the loop's next turn.
    bool handleConditionalDirective();
    void skipToEndif();              // Skip tokens to matching #endif

    // Compile-time #if/#switch inside function bodies (generic type branching)
    //
    // Gates accepting a scoped `using` inside a comptime block. Raised by
    // parseStructDecl around a field-position `#if` and nowhere else: `using` is not
    // a statement in this language, so admitting one in any other comptime block
    // would be a language change nothing downstream consumes. The alias itself is
    // recorded on the arm BLOCK (`BlockData::typeAliases`), so no pending list and no
    // condition bookkeeping is needed here.
    int structBodyComptimeDepth_ = 0;

    // Forward declarations (`struct X;`, `union X;`, `enum X;`): X is registered at
    // once, as a definition registers its own name before its body, so a type
    // declared before X's definition can point to it -- the way C breaks a cycle
    // between types. Only at a module's top level. `forwardDecls_` holds those not
    // yet defined, in declaration order: the keyword that declared each and where.
    struct ForwardDecl {
        ISymbol name;
        ISymbol keyword;
        Token at;
    };
    std::vector<ForwardDecl> forwardDecls_;
    // Whether `current` starts `struct|union|enum Name ;`. The module's top level
    // takes those (parseForwardDecl) before parseStatement, as it takes `using`: a
    // forward declaration leaves nothing in the AST, and parseStatement always
    // returns a node.
    bool atForwardDecl();
    void parseForwardDecl();
    // A forward declaration parseStatement met: inside a body, or generic.
    void refuseForwardDecl(ISymbol keyword, ISymbol name, bool generic, const Token& at);
    // `keyword name;` at `at`: registers name, or checks a repeat against what is there.
    void declareForward(ISymbol keyword, ISymbol name, const Token& at);
    // A definition of `name`: checks it against its forward declaration, if any, and
    // clears it. False (reported) when the definition is a different kind.
    bool defineForwarded(ISymbol keyword, ISymbol name, bool generic, const Token& at);
    // The end of the parse: every forward declaration must have been defined.
    void reportUndefinedForwards();

    // `T::alias(expr)` where `alias` is a scoped `using` on a non-enum type: a CAST,
    // not an enum variant. Returns the CAST_EXPR, or null (leaving `payload` alone)
    // when `scopeType` has no such alias -- the caller then builds the enum-variant
    // node as before. Shared by the plain and the parametric `::` parse sites, which
    // differ only in how they get the scope type.
    std::unique_ptr<Node> tryScopedAliasCast(TypeInfo::ConstPointer scopeType,
                                             ISymbol aliasName,
                                             std::unique_ptr<Node>& payload,
                                             const Token& tok);
    std::unique_ptr<Node> parseComptimeCondition(); // parens-wrapped `#if` condition (shared by the statement + expression forms)
    std::unique_ptr<Node> parseComptimeIf();       // #if ... #endif  (statement/declaration form: conditionally-included code)
    // Whether the #if condition just parsed, whose tokens began at `first` (the lexer then
    // at `from`), names a type or value parameter in scope: the only way it can depend on
    // one. Re-lexes those tokens and leaves the parser where it was.
    bool conditionNamesGenericParam(const Lexer::LexerState& from, const Token& first);
    std::unique_ptr<Node> parseComptimeIfExpr();   // #if (cond) exprA #else exprB #endif  (value form: parse-time-selected sub-expression)
    std::unique_ptr<Node> parseComptimeSwitch();   // #switch (TYPE) { case TYPE: ... }
    void parseComptimeBody(std::unique_ptr<Node>& block);  // Parse stmts until #else/#elseif/#endif
    // An #elseif's branch, as a block holding the chained #if it is re-parsed as (which
    // consumes the shared #endif).
    std::unique_ptr<Node> parseChainedElseif();
    void expectEndif(const char* error);         // consume #endif, else report `error`
    // After a taken #if branch: skip the dead #elseif / #else chain through its #endif, or
    // consume the #endif; report `error` when neither follows.
    void finishTakenBranch(const char* error);
    std::unique_ptr<Node> makeComptimeIfAt(std::unique_ptr<Node> cond,
                                           std::unique_ptr<Node> thenBlock,
                                           std::unique_ptr<Node> elseBlock, const Token& tok);

    // Inline assembly directive.
    std::unique_ptr<Node> parseAsmBlock();         // #asm [mode] out(reg) lv, in(reg) e, clobber(...) { instrs }
    // An `#asm` instruction's operands up to its `;`, and one `[...]` memory operand (the
    // `[` is current) under the width / segment prefix already read. False once an error
    // is reported.
    bool parseAsmOperandList(AsmInstr& instr);
    bool parseAsmMemOperand(AsmOperand& op, uint8_t memWidthPrefix, uint8_t memSegOverride);
    std::unique_ptr<Node> parseAssertDirective();  // #assert(cond[, "msg"]) -- shared with the comptime bodies
    // parse()'s phases. The preamble returns false when an import names no module.
    bool parseImportPreamble(Program* program);
    void flushPendingGraftTypeDecls(Program* program);
    // A top-level directive (current): true once handled, false for one a declaration
    // starts with (`#SOB`).
    bool parseTopLevelDirective(Program* program);
    void parseOperatorDirective();
    void parseLiteralDirective(Program* program);
    void parseOnRegisterDirective(Program* program);
    void parseTypeSuffixDirective(Program* program);
    bool atGlobalVarDecl();
};
