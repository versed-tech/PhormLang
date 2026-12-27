#include <transphorm/lexer.h>

#include <platphorm/profile_scope.h>

#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/ir_core.h>   // CompileContext (ctor derives callables_ from ctx.callables)
#include <transphorm/keyword_registry.h>
#include <transphorm/lexer_simd.h>
#include <transphorm/punctuation_registry.h>
#include <transphorm/symbols.h>

#include <cctype>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

// Helper: translate common escape sequences, returns -1 if not recognized
static int translateEscapeChar(char c) {
    switch (c) {
        case 'n':  return '\n';
        case 't':  return '\t';
        case 'r':  return '\r';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"':  return '"';
        case '0':  return '\0';
        case '`':  return '`';
        case '{':  return '{';
        case '}':  return '}';
        default:   return -1;
    }
}

// A hex digit's value, or -1.
static int hexDigitValue(char c) {
    if (c >= '0' && c <= '9') { return c - '0'; }
    if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
    if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
    return -1;
}

// Scalar `cp` (at most 0x10FFFF, not a surrogate) appended to `out` as UTF-8.
static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// ============================================================================
// Symbolic-token first-byte dispatch cache.
//
// Linear scans of PunctuationRegistry::map() and CallableRegistry::
// operatorLexemes() would cost 100+ string compares per non-alpha token with the
// std library's operators registered. A 256-entry table keyed by lexeme[0]
// makes the per-token probe O(entries-with-that-first-byte). Each bucket is
// sorted by length descending so the first prefix match IS the longest match
// (no candidate-comparison loop).
//
// Cache lifetime: thread_local — survives across module compiles on the same
// thread so we don't rebuild for every imported module. Invalidation: a
// monotonic version counter on each contributing registry; one int compare per
// trySymbolicToken call detects mutation.
// ============================================================================
struct SymbolicDispatchEntry {
    ISymbol     lexeme;
    size_t      len = 0;
    Token::Type type = Token::Type::ERROR_;
    int         priority = 0;        // 100 = punct, 95 = operator
};

// Single-byte fast-path entry. Populated for buckets that have exactly one
// 1-char entry AND whose first byte has no type-context or dot-range override.
// type == ERROR_ means "no fast path — use the full trySymbolicToken bucket
// scan." Lets the lexer skip the bucket scan + type-context check + dot-range
// checks entirely for ~37% of tokens (semi/paren/brace/comma/etc.).
struct SymbolicDispatchFast {
    Token::Type type = Token::Type::ERROR_;
    ISymbol     lexeme;
};

struct SymbolicDispatchTable {
    std::array<std::vector<SymbolicDispatchEntry>, 256> byByte{};
    std::array<SymbolicDispatchFast, 256> singleByteFast{};
    uint64_t lastPunctVersion = ~0ULL;     // sentinel: never built
    uint64_t lastOpVersion    = ~0ULL;
};

static thread_local SymbolicDispatchTable s_symbolicDispatch;

static const SymbolicDispatchTable&
getSymbolicDispatch(const CallableRegistry& callables) {
    const uint64_t pv = PunctuationRegistry::version();
    const uint64_t ov = callables.operatorLexemesVersion();
    SymbolicDispatchTable& d = s_symbolicDispatch;
    if (d.lastPunctVersion == pv && d.lastOpVersion == ov) return d;

    for (auto& bucket : d.byByte) bucket.clear();

    auto addEntry = [&](ISymbol sym, Token::Type ty, int prio) {
        const char* str = sym.c_str();
        if (!str || !*str) return;          // empty lexeme — skip
        unsigned char first = static_cast<unsigned char>(str[0]);
        SymbolicDispatchEntry e;
        e.lexeme = sym;
        e.len = std::char_traits<char>::length(str);
        e.type = ty;
        e.priority = prio;
        d.byByte[first].push_back(e);
    };

    for (const auto& [punct, entry] : PunctuationRegistry::map())
        addEntry(punct, entry.type, 100);
    for (const auto& lexeme : callables.operatorLexemes())
        addEntry(lexeme, Token::Type::OPERATOR, 95);

    // Built-in compound operators, in the dispatch so they share the bucket
    // lookup with punctuation and user-defined operators.
    // Priority 98 : higher than custom-op (95) so a built-in compound and a
    // same-length user op resolve to the built-in.
    struct BuiltinCompound { const char* lex; Token::Type type; };
    static const BuiltinCompound kBuiltinCompounds[] = {
        // 3-char compounds
        {"++@", Token::Type::POINTER_INC_PREFIX},
        {"--@", Token::Type::POINTER_DEC_PREFIX},
        {"@++", Token::Type::POINTER_INC_SUFFIX},
        {"@--", Token::Type::POINTER_DEC_SUFFIX},
        {"==@", Token::Type::OPERATOR},
        {"!=@", Token::Type::OPERATOR},
        {"<=@", Token::Type::OPERATOR},
        {">=@", Token::Type::OPERATOR},
        // 2-char compounds (note: && also has an inTypeContext()-driven
        // RVALUEREF_DECL override applied in trySymbolicToken)
        {"&&",  Token::Type::OPERATOR},
        {"||",  Token::Type::OPERATOR},
        {"<@",  Token::Type::OPERATOR},
        {">@",  Token::Type::OPERATOR},
        {"+@",  Token::Type::OPERATOR},
        {"-@",  Token::Type::OPERATOR},
        {"%@",  Token::Type::OPERATOR},
        {"++",  Token::Type::INCREMENT},
        {"--",  Token::Type::DECREMENT},
    };
    for (const auto& c : kBuiltinCompounds) {
        addEntry(ISymbol::intern(c.lex, std::char_traits<char>::length(c.lex)),
                 c.type, 98);
    }

    // Sort each bucket by (len desc, priority desc). First prefix match is
    // then guaranteed to be the longest match — trySymbolicToken can break
    // the moment it finds one.
    for (auto& bucket : d.byByte) {
        std::sort(bucket.begin(), bucket.end(),
                  [](const SymbolicDispatchEntry& a,
                     const SymbolicDispatchEntry& b) {
                      if (a.len != b.len) return a.len > b.len;
                      return a.priority > b.priority;
                  });
    }

    // Build the single-byte fast-path table. A bucket qualifies when it has
    // EXACTLY one entry of length 1 AND the first byte is not subject to a
    // type-context override (*, <, >, &) or to the dot-range overrides (.).
    // Those four override-bytes need the full trySymbolicToken path even
    // when their bucket would otherwise look single-byte.
    for (auto& fp : d.singleByteFast) fp = {};
    auto needsOverridePath = [](unsigned char c) {
        return c == '*' || c == '<' || c == '>' || c == '&' || c == '.';
    };
    for (size_t i = 0; i < d.byByte.size(); ++i) {
        if (needsOverridePath(static_cast<unsigned char>(i))) continue;
        const auto& bucket = d.byByte[i];
        if (bucket.size() == 1 && bucket[0].len == 1) {
            d.singleByteFast[i] = SymbolicDispatchFast{
                bucket[0].type, bucket[0].lexeme };
        }
    }

    d.lastPunctVersion = pv;
    d.lastOpVersion    = ov;
    return d;
}

// ============================================================================
// First-byte dispatch table for nextTokenImpl. Each input byte maps to a
// handler kind ; nextTokenImpl looks it up once and switches, so identifiers
// and numbers (~47% of tokens) skip trySymbolicToken entirely.
// ============================================================================
enum class FirstByteHandler : uint8_t {
    Symbolic = 0,    // default — punct/operator/etc. ; trySymbolicToken handles
    Identifier,      // [A-Za-z_]
    Number,          // [0-9]
    CharLit,         // '\''
    StringLit,       // '"'
    Backtick,        // '`'
    Directive,       // '#'
};

static constexpr std::array<FirstByteHandler, 256> buildFirstByteTable() {
    std::array<FirstByteHandler, 256> t{};
    // Default-initialise to Symbolic ; std::array of enums is value-init to 0
    // which IS FirstByteHandler::Symbolic. Override the specific cases below.
    t[static_cast<unsigned char>('\'')] = FirstByteHandler::CharLit;
    t[static_cast<unsigned char>('"')]  = FirstByteHandler::StringLit;
    t[static_cast<unsigned char>('`')]  = FirstByteHandler::Backtick;
    t[static_cast<unsigned char>('#')]  = FirstByteHandler::Directive;
    for (int c = 'A'; c <= 'Z'; ++c) t[c] = FirstByteHandler::Identifier;
    for (int c = 'a'; c <= 'z'; ++c) t[c] = FirstByteHandler::Identifier;
    t[static_cast<unsigned char>('_')] = FirstByteHandler::Identifier;
    for (int c = '0'; c <= '9'; ++c) t[c] = FirstByteHandler::Number;
    return t;
}

static constexpr auto kFirstByteHandler = buildFirstByteTable();

bool Token::isKeyword(ISymbol kw) const {
    return type == Type::KEYWORD && lexeme == kw;
}

// Helper: is this token an operator (built-in or custom)?
bool Token::isPunctuation() const {
    return type == Type::SEMICOLON || type == Type::LPAREN || type == Type::RPAREN || type == Type::COMMA ||
        type == Type::LBRACE || type == Type::RBRACE || type == Type::LSQUARE || type == Type::RSQUARE ||
        type == Type::ARROW || type == Type::ARRAY_BRACKETS;
}

bool Token::isOperator() const {
    return type == Type::PLUS || type == Type::MINUS ||
        type == Type::MULTIPLY || type == Type::DIVIDE ||
        type == Type::ASSIGN ||
        type == Type::OPERATOR;
}

// ====================================================================
// Lexer Implementation
// ====================================================================

Lexer::Lexer(std::string_view src, CompileContext& ctx, int sourceId)
    : ctx_(ctx), callables_(ctx.callables), source(src),
      sourceSize_(src.size()), sourceId_(sourceId) {}

char Lexer::peek() const {
    return pos < sourceSize_ ? source.data()[pos] : '\0';
}

char Lexer::peekNext() const {
    return (pos + 1) < sourceSize_ ? source.data()[pos + 1] : '\0';
}

char Lexer::advance() {
    if (pos >= sourceSize_) return '\0';
    char c = source[pos++];
    if (c == '\n') {
        line++;
        column = 1;
    }
    else {
        column++;
    }
    return c;
}

// Bulk advance for spans known to contain no `\n` — identifiers, numbers,
// punctuation, multi-char operators. Avoids the per-char `\n`-branch and
// function-call cost of advance(). Caller must guarantee no newline in the
// span: identifiers (alnum + `_`), numbers, and the dispatch-table lexemes
// all hold this trivially.
void Lexer::advanceNoNewline(size_t n) {
    pos    += n;
    column += static_cast<int>(n);
}


void Lexer::skipWhitespace() {
    while (pos < sourceSize_) {
        char c = source[pos];

        // --- Whitespace ---
        if (c == ' ' || c == '\t' || c == '\r') {
            ++pos;
            ++column;
            continue;
        }

        // --- Newline ---
        if (c == '\n') {
            ++pos;
            ++line;
            column = 1;
            continue;
        }

        // --- Single-line comment: // ---
        if (c == '/' && pos + 1 < sourceSize_ && source[pos + 1] == '/') {
            pos += 2;
            // memchr-backed jump to the next newline (or EOF); column is reset
            // when the newline itself is consumed on the next iteration, so we
            // don't need to track it through the comment body.
            const char* base = source.data();
            const char* nl = static_cast<const char*>(
                std::memchr(base + pos, '\n', sourceSize_ - pos));
            pos = nl ? static_cast<size_t>(nl - base) : sourceSize_;
            continue;
        }

        // --- Block comment: /* ... */ ---
        if (c == '/' && pos + 1 < sourceSize_ && source[pos + 1] == '*') {
            pos += 2;
            while (pos + 1 < sourceSize_) {
                if (source[pos] == '*' && source[pos + 1] == '/') {
                    pos += 2;
                    break;
                }
                if (source[pos] == '\n') {
                    ++line;
                    column = 1;
                }
                else {
                    ++column;
                }
                ++pos;
            }
            continue;
        }

        // --- Not whitespace or comment ---
        break;
    }
}

size_t Lexer::measureIdentifierLength(std::string_view view) {
    if (view.empty()) return 0;
    unsigned char c0 = static_cast<unsigned char>(view[0]);
    // First byte must be alpha or '_' (digits disallowed at start). The
    // ident_continue helper accepts digits, so check the leading byte
    // explicitly and then SIMD-scan from offset 1.
    bool startOk = (c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_';
    if (!startOk) return 0;
    return 1 + lexsimd::scan_ident_continue(view.data() + 1, view.size() - 1);
}

size_t Lexer::measureNumberLength(std::string_view view) {
    if (view.empty()) return 0;
    size_t i = 0;
    bool hasDot = false;

    // Check for hex prefix: 0x or 0X
    if (view.size() >= 2 && view[0] == '0' && (view[1] == 'x' || view[1] == 'X')) {
        i = 2;  // Skip "0x"
        while (i < view.size() && std::isxdigit(view[i])) {
            ++i;
        }
        return i;
    }
    // Binary: 0b or 0B, then 0s and 1s (Lexer::intLiteralText gives the value's hex spelling)
    if (view.size() >= 3 && view[0] == '0' && (view[1] == 'b' || view[1] == 'B') &&
        (view[2] == '0' || view[2] == '1')) {
        i = 2;
        while (i < view.size() && (view[i] == '0' || view[i] == '1')) ++i;
        return i;
    }

    // No leading sign: the parser handles unary operators

    while (i < view.size()) {
        if (lexsimd::scalar::is_digit(static_cast<unsigned char>(view[i]))) {
            ++i;
            continue;
        }
        if (view[i] == '.') {
            if (hasDot || (i + 1 >= view.size())) break;
            if (!lexsimd::scalar::is_digit(static_cast<unsigned char>(view[i + 1]))) break;
            hasDot = true;
            ++i;
            continue;
        }
        // Scientific notation: e/E followed by optional +/- and digits
        if ((view[i] == 'e' || view[i] == 'E') && i > 0) {
            ++i;  // consume 'e'/'E'
            hasDot = true;  // treat as float
            if (i < view.size() && (view[i] == '+' || view[i] == '-')) ++i;
            while (i < view.size() && lexsimd::scalar::is_digit(static_cast<unsigned char>(view[i]))) ++i;
            // Optional trailing 'f' for float
            if (i < view.size() && (view[i] == 'f' || view[i] == 'F')) ++i;
            break;
        }
        if (view[i] == 'f' || view[i] == 'F') {
            ++i;
            break;
        }
        break;
    }
    return i;
}

Token Lexer::trySymbolicToken() {
    std::string_view view(source.data() + pos, sourceSize_ - pos);
    if (view.empty()) return Token(Token::Type::ERROR_, ISymbol(), line, column);
    unsigned char first = static_cast<unsigned char>(view[0]);

    const auto& dispatch = getSymbolicDispatch(callables_);

    // Single-byte fast path : bucket is a single 1-char entry AND the byte
    // doesn't trigger a type-context (*, <, >, &) or dot-range (.) override.
    // Skips the bucket scan, type-context check, and dot-range checks
    // entirely. Hits ~37% of tokens (semi/paren/brace/comma/bracket).
    {
        const auto& fast = dispatch.singleByteFast[first];
        if (fast.type != Token::Type::ERROR_) {
            advanceNoNewline(1);
            return Token(fast.type, fast.lexeme, line, column - 1);
        }
    }

    struct Candidate {
        size_t len = 0;
        Token::Type type = Token::Type::ERROR_;
        ISymbol lexeme;
        int priority = 0;
    };

    Candidate best;

    // Multi-entry bucket scan. Bucket is sorted by length desc, priority desc,
    // so the first prefix match IS the longest match.
    {
        const auto& bucket = dispatch.byByte[first];
        for (const auto& e : bucket) {
            if (view.size() < e.len) continue;
            if (view.compare(0, e.len, e.lexeme.c_str(), e.len) == 0) {
                best = Candidate{ e.len, e.type, e.lexeme, e.priority };
                break;  // sorted: first match is longest
            }
        }
    }

    if (inTypeContext()) {
        // `&&` in type context is rvalue reference (T&&), not logical AND.
        // Must be checked BEFORE the single-char `*`/`<`/`>` cases -- those
        // are 1-char so wouldn't override a 2-char hit, but `&&` is in
        // the dispatch bucket too, and we want this override to take
        // precedence over the bucket's OPERATOR resolution.
        if (view.starts_with("&&")) {
            advanceNoNewline(2);
            return Token(Token::Type::RVALUEREF_DECL, sym::OP_AND,
                         line, column - 2);
        }
        if (view.starts_with("*")) {
            advance();
            return Token(Token::Type::POINTER_DECL, sym::OP_STAR, line, column - 1);
        }
        if (view.starts_with("<")) {
            advance();
            return Token(Token::Type::TYPE_LT, sym::OP_LT, line, column - 1);
        }
        if (view.starts_with(">")) {
            advance();
            return Token(Token::Type::TYPE_GT, sym::OP_GT, line, column - 1);
        }
    }

    // Dot-range / DOT / dot-sigil overrides — gated behind first-byte filter
    // so the dispatch doesn't run for the ~95%+ of tokens that don't start
    // with `.`. After the gate we consume the leading `.` immediately and
    // dispatch on the REMAINING bytes : one cmp per candidate suffix, no
    // starts_with check that re-reads the already-known first byte.
    if (first == '.') {
        advance();   // consume leading '.' (column now +1, pos +1)
        // `..` / `..=` / `...` — second byte determines the family.
        if (pos < sourceSize_ && source[pos] == '.') {
            advance();    // consumed second '.'
            if (pos < sourceSize_) {
                if (source[pos] == '.') {
                    advance();
                    return Token(Token::Type::ELLIPSIS, sym::ELLIPSIS,
                                 line, column - 3);
                }
                if (source[pos] == '=') {
                    advance();
                    return Token(Token::Type::RANGE_INCLUSIVE, sym::RANGE_INCL,
                                 line, column - 3);
                }
            }
            return Token(Token::Type::RANGE, sym::RANGE,
                         line, column - 2);
        }

        // Single `.` — either a plain DOT or the `.OPEN...CLOSE` sigil
        // (`.{}`, `.[]`, `.''`, ...). We already advanced past the dot ;
        // `pos` now points at the candidate open-delim byte.
        if (pos < sourceSize_) {
            char nextC = source[pos];
            const auto* master = CallableRegistry::findMasterSigil(nextC);
            if (master) {
                ISymbol dotSym = ISymbol::intern(".", 1);
                const auto* reg = callables_.findLiteral(
                    dotSym, master->open, master->close);
                if (reg) {
                    return scanSigilLiteralBody(
                        dotSym, master->open, master->close,
                        master->nestable, line, column - 1);
                }
            }
        }
        return Token(Token::Type::DOT, sym::DOT, line, column - 1);
    }

    if (best.len > 0) {
        advanceNoNewline(best.len);    // punct/op lexeme — no '\n'
        return Token(best.type, best.lexeme, line, column - static_cast<int>(best.len));
    }

    return Token(Token::Type::ERROR_, ISymbol(), line, column);
}

Token Lexer::tryIdentifierOrKeyword() {
    std::string_view view(source.data() + pos, sourceSize_ - pos);
    size_t len = measureIdentifierLength(view);
    if (len == 0) return Token(Token::Type::ERROR_, ISymbol(), line, column);

    // Intern ONCE and reuse the ISymbol for both the keyword lookup AND the
    // returned Token's lexeme, so an identifier pays the intern cost once;
    // lookup(ISymbol) hits a tight open-addressing table keyed on
    // ISymbol::index().
    std::string_view lexeme(view.substr(0, len));
    int startCol = column;
    advanceNoNewline(len);    // identifier body — no '\n' possible
    ISymbol nameSym = ISymbol::intern(lexeme.data(), lexeme.size());
    Token::Type type = KeywordRegistry::lookup(nameSym)
        ? Token::Type::KEYWORD : Token::Type::IDENTIFIER;

    // Prefixed sigil literal: IDENT glued to a master-table open-delim
    // whose (prefix, open, close) tuple is registered via #literal scans
    // as one SIGIL_LITERAL token. Without a registration the lookup
    // misses and we return the plain IDENT — `arr[i]` keeps meaning
    // array indexing, etc. Keywords are never sigil prefixes.
    if (type == Token::Type::IDENTIFIER && pos < sourceSize_) {
        char nextC = source[pos];
        const auto* master = CallableRegistry::findMasterSigil(nextC);
        if (master) {
            const auto* reg = callables_.findLiteral(nameSym, master->open, master->close);
            if (reg) {
                return scanSigilLiteralBody(nameSym, master->open, master->close,
                                            master->nestable, line, startCol);
            }
        }
    }

    return Token(type, nameSym, line, column - static_cast<int>(len));
}

ISymbol Lexer::intLiteralText(ISymbol lexeme) {
    const char* s = lexeme.c_str();
    if (s[0] != '0' || (s[1] != 'b' && s[1] != 'B')) return lexeme;
    const size_t digits = std::strlen(s + 2);
    if (digits > 64) {
        throw std::runtime_error(std::string("binary literal '") + s + "' is wider than 64 bits");
    }
    unsigned long long v = 0;
    for (const char* p = s + 2; *p; ++p) v = (v << 1) | static_cast<unsigned long long>(*p - '0');
    char buf[24];
    std::snprintf(buf, sizeof buf, "0x%llX", v);
    return ISymbol::intern(buf);
}

Token Lexer::tryNumber() {
    std::string_view view(source.data() + pos, sourceSize_ - pos);
    size_t len = measureNumberLength(view);
    if (len == 0) return Token(Token::Type::ERROR_, ISymbol(), line, column);

    std::string_view lexeme(view.substr(0, len));
    Token::Type type = Token::Type::INT_LITERAL;

    // Hex literals (`0x...`) can carry `E`/`e` as hex digits — those are
    // NOT a scientific-notation marker. Only check for `.` / `e` / `E`
    // in non-hex literals; a hex lexeme stays an INT_LITERAL.
    bool isHex = lexeme.size() >= 2 && lexeme[0] == '0' &&
                 (lexeme[1] == 'x' || lexeme[1] == 'X');
    if (!isHex && (lexeme.find('.') != std::string::npos ||
                   lexeme.find('e') != std::string::npos ||
                   lexeme.find('E') != std::string::npos)) {
        type = (lexeme.back() == 'f' || lexeme.back() == 'F')
            ? Token::Type::FLOAT_LITERAL
            : Token::Type::DOUBLE_LITERAL;
    }

    advanceNoNewline(len);    // number body — no '\n' possible
    return Token(type, ISymbol::intern(lexeme.data(), lexeme.size()), line, column - static_cast<int>(len));
}

Token Lexer::tryCharLiteral() {
    if (pos >= sourceSize_ || source[pos] != '\'') {
        return Token(Token::Type::ERROR_, ISymbol(), line, column);
    }

    int startLine = line;
    int startCol = column;
    advance(); // consume opening '

    std::string value;
    try {
        if (pos >= sourceSize_) {
            throw std::runtime_error("Unterminated character literal");
        }

        char c = source[pos];

        if (c == '\'') {
            throw std::runtime_error("Empty character literal");
        }

        if (c == '\\') {
            advance(); // consume backslash
            readEscape(value, false);
        } else {
            value += c;
            advance();
        }
        // A char is one byte: \u{...} past U+007F is several.
        if (value.size() != 1) {
            throw std::runtime_error("A character literal is one byte; this escape encodes " +
                                     std::to_string(value.size()) + " (use a string literal)");
        }

        if (pos >= sourceSize_ || source[pos] != '\'') {
            throw std::runtime_error("Unterminated character literal");
        }
    } catch (const std::runtime_error&) {
        skipRestOfLiteral('\'');
        throw;
    }
    advance(); // consume closing '

    return Token(Token::Type::CHAR_LITERAL, ISymbol::intern(value.data(), value.size()), startLine, startCol);
}

void Lexer::skipRestOfLiteral(char quote) {
    while (pos < sourceSize_) {
        const char c = source[pos];
        if (c == '\\') {
            advance();
            if (pos < sourceSize_) advance();
            continue;
        }
        if (c == quote) {
            advance();
            return;
        }
        if (quote == '\'' && c == '\n') return;
        advance();
    }
}

void Lexer::readEscape(std::string& out, bool inString) {
    const char* unterminated = inString ? "Unterminated string literal" : "Unterminated character literal";
    if (pos >= sourceSize_) {
        throw std::runtime_error(unterminated);
    }
    char next = source[pos];
    if (next == 'x') {   // \xHH: one byte, any value -- ill-formed UTF-8 included, on purpose
        advance();
        int v = 0;
        for (int k = 0; k < 2; ++k) {
            int d = pos < sourceSize_ ? hexDigitValue(source[pos]) : -1;
            if (d < 0) {
                throw std::runtime_error("\\x takes exactly two hex digits (\\x00 to \\xFF)");
            }
            v = v * 16 + d;
            advance();
        }
        out += static_cast<char>(v);
        return;
    }
    if (next == 'u') {   // \u{H...}: a Unicode scalar value, UTF-8 encoded
        advance();
        if (pos >= sourceSize_ || source[pos] != '{') {
            throw std::runtime_error("\\u takes its scalar in braces: \\u{41}, \\u{1F600}");
        }
        advance();
        uint32_t cp = 0;
        int digits = 0;
        while (pos < sourceSize_ && source[pos] != '}') {
            int d = hexDigitValue(source[pos]);
            if (d < 0 || digits == 6) {
                throw std::runtime_error("\\u{...} takes 1 to 6 hex digits");
            }
            cp = cp * 16 + static_cast<uint32_t>(d);
            ++digits;
            advance();
        }
        if (pos >= sourceSize_) {
            throw std::runtime_error(unterminated);
        }
        if (digits == 0) {
            throw std::runtime_error("\\u{...} takes 1 to 6 hex digits");
        }
        advance(); // consume '}'
        if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            throw std::runtime_error("\\u{...} must be a Unicode scalar value (not a surrogate, at most 10FFFF)");
        }
        appendUtf8(out, cp);
        return;
    }
    int escaped = translateEscapeChar(next);
    if (escaped < 0) {
        throw std::runtime_error((inString ? "Invalid escape sequence in string: \\" : "Invalid escape sequence: \\") +
                                 std::string(1, next));
    }
    out += static_cast<char>(escaped);
    advance();
}

Token Lexer::tryStringLiteral() {
    if (pos >= sourceSize_ || source[pos] != '"') {
        return Token(Token::Type::ERROR_, ISymbol(), line, column);
    }

    int startLine = line;
    int startCol = column;
    advance(); // consume opening "

    std::string value;
    value.reserve(32); // avoid reallocations

    while (pos < sourceSize_) {
        char c = source[pos];

        if (c == '"') {
            // End of string - return the content, not including quotes
            advance();
            return Token(Token::Type::STRING_LITERAL, ISymbol::intern(value.data(), value.size()), startLine, startCol);
        }

        if (c == '\\') {
            advance(); // consume backslash
            try {
                readEscape(value, true);
            } catch (const std::runtime_error&) {
                skipRestOfLiteral('"');
                throw;
            }
            continue;
        }

        // Normal character
        value += c;
        advance();
    }

    throw std::runtime_error("Unterminated string literal");
}

bool Lexer::parseLiteralDeclHead(ISymbol& outPrefix, char& outOpen, char& outClose) {
    outPrefix = ISymbol();
    outOpen = 0;
    outClose = 0;

    // Skip only inline whitespace — NOT comments. The regular
    // skipWhitespace() also consumes `//`-line and `/* */`-block
    // comments, which is wrong here: `#literal foo //` would have
    // its `//` eaten as a comment instead of as the sigil delim
    // pair we're about to scan.
    auto skipInlineWs = [&]() {
        while (pos < sourceSize_) {
            char c = source[pos];
            if (c == ' ' || c == '\t' || c == '\r') { ++pos; ++column; }
            else if (c == '\n') { ++pos; ++line; column = 1; }
            else break;
        }
    };
    skipInlineWs();

    // Optional IDENT prefix, or `.` for the anonymous-literal slot.
    // `.` has no current meaning at expression-start (member access is
    // always binary with an LHS), so registering `.` + `{}` as a literal
    // lets a library emit Zig-style `.{...}` forms that resolve their
    // type via `expected_type()` at the splice site.
    if (pos < sourceSize_ && source[pos] == '.') {
        outPrefix = ISymbol::intern(".", 1);
        advance();
        skipInlineWs();
    } else if (pos < sourceSize_ &&
        (std::isalpha(static_cast<unsigned char>(source[pos])) || source[pos] == '_')) {
        const char* start = source.data() + pos;
        size_t len = 0;
        while (pos < sourceSize_ &&
               (std::isalnum(static_cast<unsigned char>(source[pos])) || source[pos] == '_')) {
            len++;
            advance();
        }
        outPrefix = ISymbol::intern(start, len);
        skipInlineWs();
    }

    // Two raw bytes for the OPEN+CLOSE delim pair.
    if (pos + 1 >= sourceSize_) return false;
    outOpen = source[pos];
    advance();
    outClose = source[pos];
    advance();

    // Validate against the master sigil table — the (open, close) pair
    // must be one the table holds; the caller emits a diagnostic on false.
    const auto* master = CallableRegistry::findMasterSigil(outOpen);
    if (!master || master->close != outClose) return false;

    return true;
}

Token Lexer::scanSigilLiteralBody(ISymbol prefix, char open, char close, bool nestable,
                                  int startLine, int startCol) {
    // Position is at the open-delim. Consume it, then scan body + suffix.
    if (pos >= sourceSize_ || source[pos] != open) {
        return Token(Token::Type::ERROR_, ISymbol(), startLine, startCol);
    }
    advance();
    return scanSigilBodyAndSuffix(prefix, open, close, nestable, startLine, startCol);
}

// Parser-driven entry for a no-prefix sigil whose open delimiter was ALREADY
// consumed as an operator token (the nud-position case, e.g. `/` scanned as
// DIVIDE before the parser recognised a registered no-prefix `/` literal).
// `pos` is already at the body start, so we skip the open-delim consume and
// scan body + suffix directly. The parser must call nextToken() afterwards
// to re-sync `current` to the token following the suffix.
Token Lexer::scanNoPrefixSigilBody(char open, char close, bool nestable,
                                   int startLine, int startCol) {
    return scanSigilBodyAndSuffix(ISymbol(), open, close, nestable, startLine, startCol);
}

size_t Lexer::skipSigilBody(char open, char close, bool nestable) {
    // The lexer never mutates bytes — body is always a contiguous source
    // slice. For non-bracket pairs `\<close>` and `\\` are recognized
    // only to know NOT to terminate the body; both bytes stay in the
    // view, and the handler (regex engine, etc.) interprets the escape
    // on its own raw view.
    size_t bodyLen = 0;

    // A line break in the body is counted by advance(), as everywhere else.
    if (nestable) {
        // Bracket pair: count nesting depth, no escape recognition.
        int depth = 1;
        while (pos < sourceSize_) {
            char c = source[pos];
            if (c == open) {
                depth++;
            } else if (c == close) {
                depth--;
                if (depth == 0) { advance(); break; }
            }
            bodyLen++;
            advance();
        }
    } else {
        // Non-bracket pair: body runs to next unescaped close. `\<close>`
        // and `\\` keep both bytes in the body but don't end it.
        while (pos < sourceSize_) {
            char c = source[pos];
            if (c == '\\' && pos + 1 < sourceSize_) {
                char n = source[pos + 1];
                if (n == close || n == '\\') {
                    bodyLen += 2;
                    advance(); advance();
                    continue;
                }
            }
            if (c == close) { advance(); break; }
            bodyLen++;
            advance();
        }
    }
    return bodyLen;
}

// Suffix: greedy [A-Za-z0-9]* immediately after CLOSE, no whitespace.
size_t Lexer::skipSigilSuffix() {
    size_t suffixLen = 0;
    while (pos < sourceSize_ &&
           std::isalnum(static_cast<unsigned char>(source[pos]))) {
        suffixLen++;
        advance();
    }
    return suffixLen;
}

// Scan the body + suffix of a sigil literal, assuming `pos` is positioned
// just AFTER the open delimiter. Shared by scanSigilLiteralBody (lexer-driven,
// prefixed) and scanNoPrefixSigilBody (parser-driven, nud-position).
Token Lexer::scanSigilBodyAndSuffix(ISymbol prefix, char open, char close,
                                    bool nestable, int startLine, int startCol) {
    const char* bodyBegin = source.data() + pos;
    const size_t bodyLen = skipSigilBody(open, close, nestable);
    const char* suffixBegin = source.data() + pos;
    const size_t suffixLen = skipSigilSuffix();

    Token tok;
    tok.type = Token::Type::SIGIL_LITERAL;
    tok.lexeme = prefix;  // Empty for no-prefix sigils
    tok.line = startLine;
    tok.column = startCol;
    tok.sigilOpen = open;
    tok.sigilClose = close;
    tok.sigilBody = ISymbol::intern(bodyBegin, bodyLen);
    tok.sigilSuffix = ISymbol::intern(suffixBegin, suffixLen);
    return tok;
}

bool Lexer::skipSigilAfter(std::string_view prefix) {
    const char open = peek();
    for (const auto& lit : callables_.getRegisteredLiterals()) {
        if (lit.open != open || prefix != lit.prefix.c_str()) continue;
        advance();
        skipSigilBody(open, lit.close, CallableRegistry::findMasterSigil(open)->nestable);
        skipSigilSuffix();
        return true;
    }
    return false;
}

Lexer::DeclarationSites Lexer::findDeclarations() {
    const LexerState saved = save();
    restore({0, 1, 1, 0});
    DeclarationSites found;
    int braces = 0, parens = 0, squares = 0, conditionals = 0;
    bool inConst = false;   // between a recorded `const` and the `;` that ends its declaration
    for (skipWhitespace(); pos < sourceSize_; skipWhitespace()) {
        const char c = source[pos];
        const std::string_view rest(source.data() + pos, sourceSize_ - pos);
        switch (kFirstByteHandler[static_cast<unsigned char>(c)]) {
        case FirstByteHandler::Identifier: {
            const std::string_view word = rest.substr(0, measureIdentifierLength(rest));
            const LexerState at = save();
            advanceNoNewline(word.size());
            if (word == "function") {
                skipWhitespace();
                if (peek() == '<') found.generics.push_back(save());
            } else if (word == "const") {
                if (braces == 0 && parens == 0 && conditionals == 0) {
                    found.constants.push_back({at, false});
                    inConst = true;
                }
            } else {
                skipSigilAfter(word);
            }
            break;
        }
        case FirstByteHandler::Number:
            advanceNoNewline(std::max<size_t>(1, measureNumberLength(rest)));
            break;
        case FirstByteHandler::CharLit:
        case FirstByteHandler::StringLit:
            advance();
            skipRestOfLiteral(c);
            break;
        case FirstByteHandler::Backtick:
            advance();
            skipSigilBody('`', '`', false);
            skipSigilSuffix();
            break;
        case FirstByteHandler::Directive: {
            advance();
            const std::string_view after = rest.substr(1);
            const std::string_view word = after.substr(0, measureIdentifierLength(after));
            advanceNoNewline(word.size());
            if (braces == 0 && word == "if") ++conditionals;
            else if (braces == 0 && word == "endif") --conditionals;
            break;
        }
        case FirstByteHandler::Symbolic:
            advanceNoNewline(1);
            switch (c) {
            case '{': ++braces; break;
            case '}': --braces; break;
            case '(': ++parens; break;
            case ')': --parens; break;
            case '[': ++squares; break;
            case ']': --squares; break;
            case ',':
                if (inConst && braces == 0 && parens == 0 && squares == 0)
                    found.constants.back().topLevelComma = true;
                break;
            case ';':
                if (braces == 0 && parens == 0) inConst = false;
                break;
            case '.':
                // `..` and `...` are ranges and packs; one dot may prefix a sigil (`.{ ... }`).
                if (peek() == '.') { while (peek() == '.') advanceNoNewline(1); }
                else skipSigilAfter(".");
                break;
            default: break;   // operators and anything unknown: one byte at a time
            }
            break;
        default: throw std::logic_error("lexer: a first byte with no handler");
        }
    }
    restore(saved);
    return found;
}

Token Lexer::nextToken() {
    Token tok = nextTokenImpl();
    tok.sourceId = sourceId_;
    return tok;
}

Token Lexer::nextTokenImpl() {
    PROFILE("Lexer::nextToken");
    { PROFILE("Lex::skipWhitespace"); skipWhitespace(); }

    if (pos >= sourceSize_)
        return Token(Token::Type::END_OF_FILE, ISymbol(), line, column);

    char c = peek();

    // First-byte dispatch -- one table lookup + jump-table switch. Identifier
    // and Number tokens (~47% of all tokens) skip trySymbolicToken's bucket
    // scan entirely.
    switch (kFirstByteHandler[static_cast<unsigned char>(c)]) {
        case FirstByteHandler::Identifier: {
            PROFILE("Lex::tryIdentifierOrKeyword");
            return tryIdentifierOrKeyword();
        }
        case FirstByteHandler::Number: {
            PROFILE("Lex::tryNumber");
            return tryNumber();
        }
        case FirstByteHandler::CharLit: {
            PROFILE("Lex::tryCharLiteral");
            return tryCharLiteral();
        }
        case FirstByteHandler::StringLit: {
            PROFILE("Lex::tryStringLiteral");
            return tryStringLiteral();
        }
        case FirstByteHandler::Backtick: {
            // Bare `` ` `` is the no-prefix #literal sigil registered by the
            // `string` module (interpolated strings; pulled in by `import std;`).
            // It is a library-defined macro handler, not a compiler builtin.
            // Backtick is
            // uncontended — it has only this nud meaning, never an operator
            // or led form — so the lexer drives it directly (like a prefixed
            // sigil) rather than deferring to the parser's Pratt-position
            // scheme. The body is handed raw to the registered handler ; the
            // {expr} splitting happens in Phorm.
            //
            // Scanned whether or not a handler is registered: the master table
            // says where the literal ends, and a missing handler is reported
            // where the parser lowers the literal (lowerSigilLiteral). A literal
            // in a skipped #if branch is lexed but never lowered, and a top-level
            // branch is skipped by the import preamble before any import loads.
            const auto* master = CallableRegistry::findMasterSigil('`');
            if (!master)
                throw std::logic_error("lexer: the backtick is missing from the master sigil table");
            return scanSigilLiteralBody(ISymbol(), '`', '`', master->nestable, line, column);
        }
        case FirstByteHandler::Directive: {
            // `#` can be one of:
            //   1. Custom user-defined operator starting with `#` (e.g. `##`) —
            //      registered via #operator. Must be checked FIRST because the
            //      dispatch table routes all `#` bytes here, bypassing the
            //      Symbolic case where these would otherwise be caught.
            //   2. Directive (#run, #assert, …) — `#<ident>` form.
            //   3. String-splice sigil `#x` / `#@xs` inside a quote body —
            //      `#@ident` becomes one HASH_AT_IDENT token.
            // trySymbolicToken returns ERROR_ if no `#X` op is registered, in
            // which case we fall through to the directive/sigil handling.
            {
                Token sym = [&]{
                    PROFILE("Lex::trySymbolicToken");
                    return trySymbolicToken();
                }();
                if (sym.type != Token::Type::ERROR_) return sym;
            }
            int startLine = line;
            int startCol = column;
            advance();  // consume '#'
            bool isAt = false;
            if (pos < sourceSize_ && source[pos] == '@') {
                advance();  // consume '@'
                isAt = true;
            }
            std::string_view remaining(source.data() + pos, sourceSize_ - pos);
            size_t idLen = measureIdentifierLength(remaining);
            if (idLen > 0) {
                ISymbol name = ISymbol::intern(source.data() + pos, idLen);
                advanceNoNewline(idLen);
                return Token(isAt ? Token::Type::HASH_AT_IDENT
                                  : Token::Type::DIRECTIVE,
                             name, startLine, startCol);
            }
            return Token(Token::Type::ERROR_,
                         ISymbol::intern(isAt ? "#@" : "#", isAt ? 2 : 1),
                         startLine, startCol);
        }
        case FirstByteHandler::Symbolic:
        default: {
            // Punctuation, built-in compound ops, user-defined ops — all
            // unified through trySymbolicToken's first-byte bucket dispatch.
            Token sym = [&]{
                PROFILE("Lex::trySymbolicToken");
                return trySymbolicToken();
            }();
            if (sym.type != Token::Type::ERROR_) return sym;
            // Unknown character (e.g. non-ASCII byte, control char).
            advance();
            return Token(Token::Type::ERROR_, ISymbol::intern(&c, 1),
                         line, column);
        }
    }
}

const char* Lexer::typeToString(Token::Type type) {
    switch (type) {
    case Token::Type::KEYWORD:          return "KEYWORD";
    case Token::Type::IDENTIFIER:       return "IDENTIFIER";
    case Token::Type::INT_LITERAL:      return "INT_LITERAL";
    case Token::Type::FLOAT_LITERAL:    return "FLOAT_LITERAL";
    case Token::Type::DOUBLE_LITERAL:   return "DOUBLE_LITERAL";
    case Token::Type::CHAR_LITERAL:     return "CHAR_LITERAL";
    case Token::Type::STRING_LITERAL:   return "STRING_LITERAL";
    case Token::Type::PLUS:             return "PLUS";
    case Token::Type::MINUS:            return "MINUS";
    case Token::Type::MULTIPLY:         return "MULTIPLY";
    case Token::Type::DIVIDE:           return "DIVIDE";
    case Token::Type::ASSIGN:           return "ASSIGN";
    case Token::Type::OPERATOR:         return "OPERATOR";
    case Token::Type::SEMICOLON:        return "SEMICOLON";
    case Token::Type::LPAREN:           return "LPAREN";
    case Token::Type::RPAREN:           return "RPAREN";
    case Token::Type::LBRACE:           return "LBRACE";
    case Token::Type::RBRACE:           return "RBRACE";
    case Token::Type::LSQUARE:          return "LSQUARE";
    case Token::Type::RSQUARE:          return "RSQUARE";
    case Token::Type::COMMA:            return "COMMA";
    case Token::Type::ARROW:            return "ARROW";
    case Token::Type::ARRAY_BRACKETS:   return "ARRAY_BRACKETS";
    case Token::Type::RANGE:            return "RANGE";
    case Token::Type::RANGE_INCLUSIVE:  return "RANGE_INCLUSIVE";
    case Token::Type::ELLIPSIS:         return "ELLIPSIS";
    case Token::Type::POINTER_DECL:     return "POINTER_DECL";
    case Token::Type::RVALUEREF_DECL:  return "RVALUEREF_DECL";
    case Token::Type::TYPE_LT:          return "TYPE_LT";
    case Token::Type::TYPE_GT:          return "TYPE_GT";
    case Token::Type::SIGIL_LITERAL:    return "SIGIL_LITERAL";
    case Token::Type::DIRECTIVE:        return "DIRECTIVE";
    case Token::Type::DOLLAR:           return "DOLLAR";
    case Token::Type::DOLLAR_AT:        return "DOLLAR_AT";
    case Token::Type::HASH_AT_IDENT:    return "HASH_AT_IDENT";
    case Token::Type::END_OF_FILE:      return "EOF";
    case Token::Type::ERROR_:           return "ERROR";
    default:                            return "UNKNOWN";
    }
}
