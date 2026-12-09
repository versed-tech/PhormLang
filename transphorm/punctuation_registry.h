#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/lexer.h>

#include <string_view>
#include <unordered_map>

class PunctuationRegistry {
public:
    struct Entry {
        Token::Type type;
        bool isBuiltin = true;
    };

    using MapType = std::unordered_map<ISymbol, Entry>;

    // Register punctuation - isBuiltin defaults to true
    static void registerPunct(std::string_view punct, Token::Type type, bool isBuiltin);

    // For lexer: longest-match access
    static const MapType& map();

    // Monotonic version counter, bumped on every registerPunct() / clear.
    // Used by Lexer's first-byte dispatch cache to detect when a rebuild
    // is needed (cheap one-int compare per lex token).
    static uint64_t version();

    static void clearUserDefined();  // removes only non-builtin

private:
    static MapType& getMap();
    static uint64_t& versionRef();
};
