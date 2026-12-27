#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/Strng.h>

#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>
#include <memory>

class CallableRegistry;
struct CompileContext;

struct Token {
    enum class Type {
        // Core
        KEYWORD,
        IDENTIFIER,
        INT_LITERAL,
        FLOAT_LITERAL,
        DOUBLE_LITERAL,
        CHAR_LITERAL,
        STRING_LITERAL,

        // Operators (only used for built-ins - custom use CUSTOM_BINARY_OP)
        PLUS, MINUS, MULTIPLY, DIVIDE, ASSIGN,

        // Custom operators (user-defined: ~>, **, <>, etc.)
        OPERATOR,
        INCREMENT,
        DECREMENT,

        // Pointer operators
        AT,                     // @ (standalone, for pointer operations)
        POINTER_INC_PREFIX,     // ++@
        POINTER_INC_SUFFIX,     // @++
        POINTER_DEC_PREFIX,     // --@
        POINTER_DEC_SUFFIX,     // @--

        // Macro kernel splice prefixes — `$expr` / `$@expr` only legal inside
        // a `quote { ... }` body (parser-enforced via quoteDepth_). Outside
        // a quote the parser produces a diagnostic rather than a generic
        // "Expected expression, got: $" error.
        DOLLAR,                 // $
        DOLLAR_AT,              // $@

        // Punctuation
        COLON, SEMICOLON, LPAREN, RPAREN, COMMA,
        LBRACE, RBRACE, LSQUARE, RSQUARE,
        ARROW, SCOPE, ARRAY_BRACKETS,

        DOT,
        POINTER_DECL,
        RVALUEREF_DECL, // && in type context (rvalue reference T&&)
        TYPE_LT,        // < in type context (for generics like hmap<K,V>)
        TYPE_GT,        // > in type context

        // Ranges
        RANGE,
        RANGE_INCLUSIVE,
        ELLIPSIS,           // ...

        // Generalized sigil literal: [prefix] OPEN body CLOSE [suffix].
        // Produced when the lexer sees IDENT glued to an open-delim that
        // matches a registered #literal entry (or a no-prefix open-delim
        // whose master-table slot has a registered handler). Carries the
        // raw body, suffix flags, and the open/close chars; the parser
        // later expands it via the registered handler.
        SIGIL_LITERAL,

        // Directives
        DIRECTIVE,              // #run, #assert, also #x at expr / stmt
                                // position inside quote bodies (the
                                // string-splice sigil — parser dispatches
                                // on position).
        HASH_AT_IDENT,          // #@xs — list-splice form of the string-
                                // splice sigil. Only legal inside a quote
                                // body; outside the parser errors.

        END_OF_FILE,
        ERROR_
    };

    Type type;
    ISymbol lexeme;
    int line;
    int column;
    // Identifies which source buffer this token came from. 0 = main file.
    // Another buffer the same DiagnosticEngine parses gets a fresh non-zero id
    // so error snippets pull from the right text.
    int sourceId = 0;

    // Sigil-literal-specific fields (only used for SIGIL_LITERAL).
    // `lexeme` carries the prefix (empty ISymbol = no-prefix sigil, e.g.
    // bare backtick or bare slash); open + close identify which master-
    // table delim pair scanned. Body + suffix are interned: matches the
    // shape of STRING_LITERAL's `lexeme` (also an interned ISymbol),
    // keeping the lexer's literal-content storage uniform.
    char sigilOpen = 0;
    char sigilClose = 0;
    ISymbol sigilBody;
    ISymbol sigilSuffix;

    Token()
        : type(Type::ERROR_), line(-1), column(-1) {}

    Token(Type t, ISymbol l, int ln, int col)
        : type(t), lexeme(l), line(ln), column(col) {}

    bool isKeyword(ISymbol kw) const;

    bool isPunctuation() const;

    bool isOperator() const;
};

class Lexer {
public:
    // Lexer state for save/restore (backtracking)
    struct LexerState {
        size_t pos;
        int line;
        int column;
        int typeContextDepth;
    };

    // Non-owning view over the source. The caller (Parser -> compileToModule)
    // owns the Strng holding the bytes and guarantees it outlives the Lexer.
    // Avoids a heap-allocate+memcpy of the whole source per Lexer construction.
    explicit Lexer(std::string_view source, CompileContext& ctx, int sourceId);
    Token nextToken();
    int sourceId() const { return sourceId_; }

    // Access the compile context (owns the registries + rodata/globals segments) and, for the
    // historical lexing sites, its callable registry directly.
    CompileContext& context() { return ctx_; }
    CallableRegistry& callables() { return callables_; }
    const CallableRegistry& callables() const { return callables_; }

    static const char* typeToString(Token::Type type);

    void enterTypeContext() { ++typeContextDepth_; }
    void leaveTypeContext() { if (typeContextDepth_ > 0) --typeContextDepth_; }
    bool inTypeContext() const { return typeContextDepth_ > 0; }

    // The source byte right after the current token, no whitespace skipped: a cheap guard
    // before a token lookahead.
    char nextSourceChar() const { return peek(); }

    // Save/restore for backtracking
    LexerState save() const {
        return {pos, line, column, typeContextDepth_};
    }

    void restore(const LexerState& state) {
        pos = state.pos;
        line = state.line;
        column = state.column;
        typeContextDepth_ = state.typeContextDepth;
    }

    // Parse the head of a #literal directive: optional IDENT prefix,
    // then two raw bytes for the OPEN+CLOSE delim pair. Bypasses normal
    // tokenization so `//` doesn't become a line comment and `""`
    // doesn't become a string literal. Used only by the parser's
    // #literal directive handler. Returns false (and leaves the lexer
    // at the failure point) if the delim pair is missing / malformed
    // / not in the master sigil table.
    //
    // After this returns, the parser must call nextToken() to re-sync —
    // the next token should be the `lambda` keyword.
    bool parseLiteralDeclHead(ISymbol& outPrefix, char& outOpen, char& outClose);

    // Parser-driven no-prefix sigil scan: the open delimiter was already
    // consumed as an operator token (e.g. `/` as DIVIDE in nud position).
    // `pos` is at the body start. Scans body+suffix to the close and returns
    // a SIGIL_LITERAL token (empty prefix). The parser must call advance()/
    // nextToken() afterwards to re-sync. See parser nud-position dispatch.
    Token scanNoPrefixSigilBody(char open, char close, bool nestable,
                                int startLine, int startCol);

    // The declarations the parser reads before the parse proper, over the whole source: a scan
    // of its bytes that builds and interns no token. A site's column may be off after a block
    // comment, as every token's is.
    struct ConstantSite {
        LexerState at;           // at the `const` keyword
        bool topLevelComma;      // a comma outside every bracket: it may declare several names
    };
    struct DeclarationSites {
        std::vector<LexerState> generics;     // at the `<` of each `function<`
        std::vector<ConstantSite> constants;  // each `const` outside braces, parentheses and #if
    };
    DeclarationSites findDeclarations();

    // For infinite loop detection in parser
    size_t currentPosition() const { return pos; }

    // An integer literal's text as everything after the lexer reads it (strtoull base 0: decimal,
    // 0x hex, 0-led octal): a binary `0b101` becomes `0x5`, any other lexeme is itself. The token
    // keeps the source spelling, for positions and tools.
    static ISymbol intLiteralText(ISymbol lexeme);

    // The length of the identifier starting `view`, 0 when none starts there: the lexer's one
    // identifier rule, also how the checker finds the names in a #literal handler's raw text.
    static size_t measureIdentifierLength(std::string_view view);

private:
    CompileContext& ctx_;          // owns the registries + segments (threaded through for downstream use)
    CallableRegistry& callables_;  // = ctx_.callables (historical lexing sites)
    std::string_view source;
    // Cached source size: keeps the common "subtract pos" math one
    // indirection cheaper than string_view::size().
    size_t sourceSize_ = 0;
    size_t pos = 0;
    int line = 1;
    int column = 1;
    int typeContextDepth_ = 0;      // Counter for nested type contexts
    int sourceId_ = 0;              // Stamped onto every emitted token

    Token nextTokenImpl();          // Real lexer body; nextToken stamps sourceId

    char peek() const;
    char peekNext() const;  // Peek the character after current
    char advance();
    void advanceNoNewline(size_t n);  // Bulk advance: n bytes, none of which is '\n'.
    void skipWhitespace();

    // Longest-match symbolic token lookup
    Token trySymbolicToken();

    // Identifier, number, fallback
    Token tryIdentifierOrKeyword();
    Token tryNumber();
    Token tryCharLiteral();
    Token tryStringLiteral();
    // One escape, at the character after its backslash: its bytes appended to `out`.
    // `inString` picks the literal kind the errors name.
    void readEscape(std::string& out, bool inString);
    // After an error inside a string or character literal: the rest of the literal skipped
    // (to its closing `quote`; a character literal also ends at its line), so the parser's
    // recovery resumes after it instead of lexing the literal's text as code.
    void skipRestOfLiteral(char quote);

    // Sigil literal scanning. Called from tryIdentifierOrKeyword after an
    // IDENT was consumed and the next char is a master-table open-delim
    // for which a #literal handler is registered. Position is at the
    // open-delim. Consumes OPEN, body, CLOSE, suffix and returns one
    // SIGIL_LITERAL token. `nestable` is true for bracket pairs (`{}`,
    // `[]`) where the body counts nesting depth, false for non-bracket
    // pairs (`/ /`, `` ` ` ``, `' '`, `" "`) where the body runs to the
    // next unescaped close.
    Token scanSigilLiteralBody(ISymbol prefix, char open, char close, bool nestable,
                               int startLine, int startCol);

    // Shared body+suffix scanner: `pos` must already be just AFTER the open
    // delimiter. Used by scanSigilLiteralBody (after it consumes the open) and
    // by scanNoPrefixSigilBody (where the open was consumed as an operator).
    Token scanSigilBodyAndSuffix(ISymbol prefix, char open, char close,
                                 bool nestable, int startLine, int startCol);

    // From just after a sigil's open delimiter to past its close; the body's length.
    size_t skipSigilBody(char open, char close, bool nestable);
    size_t skipSigilSuffix();
    // Past a registered sigil literal whose prefix, `prefix`, was just read, if one opens here.
    bool skipSigilAfter(std::string_view prefix);

    static size_t measureNumberLength(std::string_view view);
};
