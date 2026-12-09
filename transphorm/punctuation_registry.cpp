#include "punctuation_registry.h"
#include <transphorm/symbols.h>

uint64_t& PunctuationRegistry::versionRef() {
    static uint64_t v = 0;
    return v;
}

uint64_t PunctuationRegistry::version() { return versionRef(); }

PunctuationRegistry::MapType & PunctuationRegistry::getMap() {
    static MapType map = [] {
        MapType m;
        m[sym::COLON] = { Token::Type::COLON, true };
        m[sym::SEMICOLON] = { Token::Type::SEMICOLON, true };
        m[sym::LPAREN] = { Token::Type::LPAREN, true };
        m[sym::RPAREN] = { Token::Type::RPAREN, true };
        m[sym::LBRACE] = { Token::Type::LBRACE, true };
        m[sym::RBRACE] = { Token::Type::RBRACE, true };
        m[sym::LBRACKET] = { Token::Type::LSQUARE, true };
        m[sym::RBRACKET] = { Token::Type::RSQUARE, true };
        m[sym::COMMA] = { Token::Type::COMMA, true };
        m[sym::ARROW] = { Token::Type::ARROW, true };
        m[sym::DOUBLE_COLON] = { Token::Type::SCOPE, true };
        m[sym::EMPTY_BRACKETS] = { Token::Type::ARRAY_BRACKETS, true };
        m[sym::RANGE] = { Token::Type::RANGE, true };
        m[sym::RANGE_INCL] = { Token::Type::RANGE_INCLUSIVE, true };
        // Macro kernel splice prefixes — registered so the lexer's
        // trySymbolicToken doesn't fall through to ERROR_; the parser
        // gates them on quoteDepth_ to keep `$` illegal outside a
        // `quote { ... }` body.
        m[sym::DOLLAR_AT] = { Token::Type::DOLLAR_AT, true };
        m[sym::DOLLAR]    = { Token::Type::DOLLAR, true };
        // Decorator prefix `@` at decl-start. The lexer's multi-char-op
        // table consumes `@`-bearing compound operators (`+@`, `==@`,
        // etc.) first, so this single-char entry only matches a true
        // standalone `@`.
        m[sym::AT]        = { Token::Type::AT, true };
        return m;
    }();
    return map;
}

void PunctuationRegistry::registerPunct(std::string_view punct, Token::Type type, bool isBuiltin) {
    getMap()[ISymbol::intern(punct.data(), punct.size())] = {type, isBuiltin};
    ++versionRef();
}

const PunctuationRegistry::MapType & PunctuationRegistry::map() {
    return getMap();
}

void PunctuationRegistry::clearUserDefined() {
    auto& m = getMap();
    bool changed = false;
    for (auto it = m.begin(); it != m.end(); ) {
        if (!it->second.isBuiltin) {
            it = m.erase(it);
            changed = true;
        }
        else {
            ++it;
        }
    }
    if (changed) ++versionRef();
}