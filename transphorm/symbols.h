#pragma once

#include <transphorm/ISymbol.h>

namespace sym {

// =============================================================================
// Special symbols
// =============================================================================

// Empty symbol for script-local types/functions (no external module)
inline const ISymbol NO_MODULE;

// Built-in types module qualifier (int, bool, void, etc.)
inline const ISymbol BUILTIN = ISYM("__builtin__");

// =============================================================================
// Punctuation symbols (from punctuation_registry.cpp)
// =============================================================================

inline const ISymbol COLON        = ISYM(":");
inline const ISymbol SEMICOLON    = ISYM(";");
inline const ISymbol DOT          = ISYM(".");
inline const ISymbol LPAREN       = ISYM("(");
inline const ISymbol RPAREN       = ISYM(")");
inline const ISymbol LBRACE       = ISYM("{");
inline const ISymbol RBRACE       = ISYM("}");
inline const ISymbol LBRACKET     = ISYM("[");
inline const ISymbol RBRACKET     = ISYM("]");
inline const ISymbol COMMA        = ISYM(",");
inline const ISymbol ARROW        = ISYM("->");
inline const ISymbol DOUBLE_COLON = ISYM("::");
inline const ISymbol EMPTY_BRACKETS = ISYM("[]");
inline const ISymbol RANGE        = ISYM("..");
inline const ISymbol RANGE_INCL   = ISYM("..=");
inline const ISymbol ELLIPSIS     = ISYM("...");

// Macro kernel splice prefixes (only meaningful inside a `quote { ... }`
// body; the parser routes them to SPLICE_EXPR / SPLICE_LIST_EXPR there
// and rejects them elsewhere). Registered as ordinary puncts so the
// lexer doesn't emit ERROR_ tokens.
inline const ISymbol DOLLAR       = ISYM("$");
inline const ISymbol DOLLAR_AT    = ISYM("$@");

// Decorator prefix `@` at decl-start. Tokenized as the standalone
// `AT` punctuation; the parser at top-level recognizes it and routes
// into the decorator expansion path. Outside decl-start, the
// `@`-bearing pointer-arithmetic compound operators (`+@`, `==@`,
// etc.) are recognized first by the lexer's multi-char-op table,
// so the standalone form only fires in unambiguous positions.
inline const ISymbol AT           = ISYM("@");

// Macro kernel — placeholder name for VAR_DECLs whose name is spliced
// (`int $a = 7;` inside a quote). The lexer cannot emit IDENT tokens
// containing `$`, so this ISymbol is structurally unreachable from user
// source — only the parser's quote-body path produces it. fillHolesInPlace
// rewrites VAR_DECL.name from this sentinel to the gensym'd / spliced
// identifier's actual name at instantiate time.
inline const ISymbol SPLICE_NAME  = ISYM("$splice_name");

// =============================================================================
// Keywords (from keyword_registry.cpp)
// =============================================================================

inline const ISymbol KW_CONST       = ISYM("const");
// Global-variable storage modifier. Mutually exclusive with `const`:
// `const threadlocal` is a compile error, not a discouraged spelling.
inline const ISymbol KW_THREADLOCAL = ISYM("threadlocal");
inline const ISymbol KW_TRUE        = ISYM("true");
inline const ISymbol KW_FALSE       = ISYM("false");
inline const ISymbol KW_NULL        = ISYM("null");
inline const ISymbol KW_STRUCT      = ISYM("struct");
inline const ISymbol KW_ENUM        = ISYM("enum");
inline const ISymbol KW_UNION       = ISYM("union");
// inline const ISymbol KW_CLONE    = ISYM("clone");  // Reserved: clone = byte-copy + constructor for now
inline const ISymbol KW_OPERATOR    = ISYM("operator");
inline const ISymbol KW_FUNCTION    = ISYM("function");
inline const ISymbol KW_FUNCTION_PTR = ISYM("function_ptr");
inline const ISymbol KW_LAMBDA      = ISYM("lambda");
inline const ISymbol KW_AUTO        = ISYM("auto");
inline const ISymbol KW_EXTERN      = ISYM("extern");
inline const ISymbol KW_IF          = ISYM("if");
inline const ISymbol KW_UNLESS      = ISYM("unless");
inline const ISymbol KW_ELSE        = ISYM("else");
inline const ISymbol KW_WHILE       = ISYM("while");
inline const ISymbol KW_UNTIL       = ISYM("until");
inline const ISymbol KW_DO          = ISYM("do");
inline const ISymbol KW_FOR         = ISYM("for");
inline const ISymbol KW_BREAK       = ISYM("break");
inline const ISymbol KW_CONTINUE    = ISYM("continue");
inline const ISymbol KW_WITH        = ISYM("with");
inline const ISymbol KW_RETURN      = ISYM("return");
inline const ISymbol KW_SWITCH      = ISYM("switch");
inline const ISymbol KW_CASE        = ISYM("case");
inline const ISymbol KW_DEFAULT     = ISYM("default");
inline const ISymbol KW_FALLTHROUGH = ISYM("fallthrough");
inline const ISymbol KW_COROUTINE   = ISYM("coroutine");
inline const ISymbol KW_YIELD       = ISYM("yield");
inline const ISymbol KW_RECEIVES    = ISYM("receives");
inline const ISymbol KW_CLOSURE     = ISYM("closure");
inline const ISymbol KW_ACTOR       = ISYM("actor");
inline const ISymbol KW_SPAWN       = ISYM("spawn");
inline const ISymbol KW_MOVE        = ISYM("move");
inline const ISymbol KW_SELF        = ISYM("self");
inline const ISymbol KW_THIS        = ISYM("this");
inline const ISymbol KW_DESTRUCTOR  = ISYM("destructor");
inline const ISymbol KW_EXPORT      = ISYM("export");
inline const ISymbol KW_IMPORT      = ISYM("import");
inline const ISymbol KW_AS          = ISYM("as");
inline const ISymbol KW_USING       = ISYM("using");

// Contextual keywords: identifiers everywhere except one position, where the parser reads them
// as a word of the language (KeywordRegistry::contextual()).
inline const ISymbol KW_NOINIT      = ISYM("noinit");   // `T x = noinit;`
inline const ISymbol KW_DELETE      = ISYM("delete");   // `function T(T* src) -> T = delete;`

// =============================================================================
// Operators (from callable_registry.cpp)
// =============================================================================

// Arithmetic
inline const ISymbol OP_PLUS        = ISYM("+");
inline const ISymbol OP_MINUS       = ISYM("-");
inline const ISymbol OP_STAR        = ISYM("*");
inline const ISymbol OP_SLASH       = ISYM("/");
inline const ISymbol OP_PERCENT     = ISYM("%");

// Pointer arithmetic
inline const ISymbol OP_PLUS_AT     = ISYM("+@");
inline const ISymbol OP_MINUS_AT    = ISYM("-@");
inline const ISymbol OP_PERCENT_AT  = ISYM("%@");   // the address modulo n

// Increment/Decrement
inline const ISymbol OP_PLUSPLUS    = ISYM("++");
inline const ISymbol OP_MINUSMINUS  = ISYM("--");
inline const ISymbol OP_PLUSPLUS_AT = ISYM("++@");
inline const ISymbol OP_MINUSMINUS_AT = ISYM("--@");
inline const ISymbol OP_AT_PLUSPLUS = ISYM("@++");
inline const ISymbol OP_AT_MINUSMINUS = ISYM("@--");

// Bitwise
inline const ISymbol OP_AMPERSAND   = ISYM("&");
inline const ISymbol OP_PIPE        = ISYM("|");
inline const ISymbol OP_CARET       = ISYM("^");
inline const ISymbol OP_TILDE       = ISYM("~");
inline const ISymbol OP_LSHIFT      = ISYM("<<");
inline const ISymbol OP_RSHIFT      = ISYM(">>");

// Comparison
inline const ISymbol OP_EQ          = ISYM("==");
inline const ISymbol OP_NE          = ISYM("!=");
inline const ISymbol OP_LT          = ISYM("<");
inline const ISymbol OP_LE          = ISYM("<=");
inline const ISymbol OP_GT          = ISYM(">");
inline const ISymbol OP_GE          = ISYM(">=");

// Pointer comparison (unsigned)
inline const ISymbol OP_EQ_AT       = ISYM("==@");
inline const ISymbol OP_NE_AT       = ISYM("!=@");
inline const ISymbol OP_LT_AT       = ISYM("<@");
inline const ISymbol OP_LE_AT       = ISYM("<=@");
inline const ISymbol OP_GT_AT       = ISYM(">@");
inline const ISymbol OP_GE_AT       = ISYM(">=@");

// Logical
inline const ISymbol OP_NOT         = ISYM("!");
inline const ISymbol OP_AND         = ISYM("&&");
inline const ISymbol OP_OR          = ISYM("||");

// Assignment
inline const ISymbol OP_ASSIGN      = ISYM("=");
inline const ISymbol OP_PLUS_ASSIGN = ISYM("+=");
inline const ISymbol OP_MINUS_ASSIGN = ISYM("-=");
inline const ISymbol OP_STAR_ASSIGN = ISYM("*=");
inline const ISymbol OP_SLASH_ASSIGN = ISYM("/=");
inline const ISymbol OP_PERCENT_ASSIGN = ISYM("%=");
inline const ISymbol OP_AND_ASSIGN  = ISYM("&=");
inline const ISymbol OP_OR_ASSIGN   = ISYM("|=");
inline const ISymbol OP_XOR_ASSIGN  = ISYM("^=");
inline const ISymbol OP_LSHIFT_ASSIGN = ISYM("<<=");
inline const ISymbol OP_RSHIFT_ASSIGN = ISYM(">>=");

// Pointer assignment
inline const ISymbol OP_ASSIGN_AT   = ISYM("=@");
inline const ISymbol OP_PLUS_ASSIGN_AT = ISYM("+=@");
inline const ISymbol OP_MINUS_ASSIGN_AT = ISYM("-=@");

// Is this a comparison that yields a bool from two VALUES?
//
// The six plain ones only. Written out at four sites in irgen_exprs, each
// selecting a compare-and-SETcc lowering (integer-with-immediate, float
// promotion, XMM UCOMIS, and the general integer path).
//
// It deliberately EXCLUDES the `@` pointer comparisons, and that exclusion is
// safe only because genBinary routes every `@` operator to genPointerOp before
// any of those four are reached. Anything asking this question earlier in the
// pipeline wants the pair below instead.
[[nodiscard]] inline bool isValueComparisonOp(ISymbol lexeme) noexcept {
    return lexeme == OP_LT || lexeme == OP_LE || lexeme == OP_GT ||
           lexeme == OP_GE || lexeme == OP_EQ || lexeme == OP_NE;
}

// The same six against POINTER VALUES rather than pointees (`==@`, `<@`, ...).
[[nodiscard]] inline bool isPointerComparisonOp(ISymbol lexeme) noexcept {
    return lexeme == OP_LT_AT || lexeme == OP_LE_AT || lexeme == OP_GT_AT ||
           lexeme == OP_GE_AT || lexeme == OP_EQ_AT || lexeme == OP_NE_AT;
}

// Does this lexeme ASSIGN -- plain, compound, or pointer?
//
// The set above, as a question instead of a list. The parser (right-associativity,
// an lvalue LHS), the type checker and IRGen (read-modify-write lowering) all ask
// it, and every one has to agree for a new compound operator to work end to end:
// miss one and the operator parses and then means something else, quietly.
[[nodiscard]] inline bool isAssignmentOp(ISymbol lexeme) noexcept {
    return lexeme == OP_ASSIGN         || lexeme == OP_PLUS_ASSIGN   ||
           lexeme == OP_MINUS_ASSIGN   || lexeme == OP_STAR_ASSIGN   ||
           lexeme == OP_SLASH_ASSIGN   || lexeme == OP_PERCENT_ASSIGN||
           lexeme == OP_AND_ASSIGN     || lexeme == OP_OR_ASSIGN     ||
           lexeme == OP_XOR_ASSIGN     || lexeme == OP_LSHIFT_ASSIGN ||
           lexeme == OP_RSHIFT_ASSIGN  || lexeme == OP_ASSIGN_AT     ||
           lexeme == OP_PLUS_ASSIGN_AT || lexeme == OP_MINUS_ASSIGN_AT;
}

// The three that assign a POINTER VALUE rather than through it (`=@`, `+=@`, `-=@`):
// the subset above that rebinds.
[[nodiscard]] inline bool isPointerAssignmentOp(ISymbol lexeme) noexcept {
    return lexeme == OP_ASSIGN_AT || lexeme == OP_PLUS_ASSIGN_AT || lexeme == OP_MINUS_ASSIGN_AT;
}

// A step that moves a pointer (`++@`, `--@`, `@++`, `@--`); plain `++` / `--` on a pointer
// step the value it points at.
[[nodiscard]] inline bool isPointerIncDecOp(ISymbol op) noexcept {
    return op == OP_PLUSPLUS_AT || op == OP_MINUSMINUS_AT || op == OP_AT_PLUSPLUS || op == OP_AT_MINUSMINUS;
}

// The incrementing spellings, `++` and its pointer forms.
[[nodiscard]] inline bool isIncrementOp(ISymbol op) noexcept {
    return op == OP_PLUSPLUS || op == OP_PLUSPLUS_AT || op == OP_AT_PLUSPLUS;
}

// An assignment that READS the old value first (`+=`, `+=@`, ...): every assignment but
// the two plain ones, `=` and `=@`.
[[nodiscard]] inline bool isCompoundAssignmentOp(ISymbol lexeme) noexcept {
    return isAssignmentOp(lexeme) && lexeme != OP_ASSIGN && lexeme != OP_ASSIGN_AT;
}

// Ternary
inline const ISymbol OP_QUESTION    = ISYM("?");

// Match operators (user-definable; e.g. re.phorm's `operator =~`)
inline const ISymbol OP_MATCH       = ISYM("=~");
inline const ISymbol OP_NOT_MATCH   = ISYM("!~");

// Index operators (delimited postfix)
inline const ISymbol OP_SUBSCRIPT   = ISYM("[]");
inline const ISymbol OP_CALL_OP     = ISYM("()");

// =============================================================================
// Type names (commonly used)
// =============================================================================

inline const ISymbol TYPE_INT       = ISYM("int");
inline const ISymbol TYPE_FLOAT     = ISYM("float");
inline const ISymbol TYPE_DOUBLE    = ISYM("double");
inline const ISymbol TYPE_BOOL      = ISYM("bool");
inline const ISymbol TYPE_CHAR      = ISYM("char");
inline const ISymbol TYPE_VOID      = ISYM("void");
inline const ISymbol TYPE_SIZE_T    = ISYM("size_t");
inline const ISymbol TYPE_I8        = ISYM("i8");
inline const ISymbol TYPE_I16       = ISYM("i16");
inline const ISymbol TYPE_I32       = ISYM("i32");
inline const ISymbol TYPE_I64       = ISYM("i64");
inline const ISymbol TYPE_U8        = ISYM("u8");
inline const ISymbol TYPE_U16       = ISYM("u16");
inline const ISymbol TYPE_U32       = ISYM("u32");
inline const ISymbol TYPE_U64       = ISYM("u64");
inline const ISymbol TYPE_F32       = ISYM("f32");
inline const ISymbol TYPE_F64       = ISYM("f64");

// C-compatible type aliases
inline const ISymbol TYPE_SHORT     = ISYM("short");
inline const ISymbol TYPE_LONG      = ISYM("long");
inline const ISymbol TYPE_LONGLONG  = ISYM("longlong");
inline const ISymbol TYPE_UCHAR     = ISYM("uchar");
inline const ISymbol TYPE_USHORT    = ISYM("ushort");
inline const ISymbol TYPE_UINT      = ISYM("uint");
inline const ISymbol TYPE_ULONG     = ISYM("ulong");
inline const ISymbol TYPE_ULONGLONG = ISYM("ulonglong");

// =============================================================================
// Special identifiers
// =============================================================================

inline const ISymbol ID_MAIN        = ISYM("main");
inline const ISymbol ID_HASH        = ISYM("hash");
inline const ISymbol ID_TAG         = ISYM("tag");
inline const ISymbol ID_ADD         = ISYM("add");
inline const ISymbol ID_PUSH        = ISYM("push");
inline const ISymbol ID_TRY_GET     = ISYM("try_get");
inline const ISymbol ID_EXECUTABLE_RESULT = ISYM("ExecutableResult");
inline const ISymbol ID_BIT_CAST    = ISYM("bit_cast");

// Iterator protocol identifiers
inline const ISymbol ID_BEGIN       = ISYM("begin");
inline const ISymbol ID_END         = ISYM("end");
inline const ISymbol ID_ADVANCE     = ISYM("advance");
inline const ISymbol ID_KEY         = ISYM("key");
inline const ISymbol ID_VALUE       = ISYM("value");
inline const ISymbol ID_ELEM        = ISYM("elem");

} // namespace sym
