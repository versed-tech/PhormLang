#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/Strng.h>

#include <string_view>
#include <vector>

namespace KeywordRegistry {
    // Fast path : O(1) lookup against a pre-built open-addressing table keyed
    // on ISymbol::index(). Use this in the lexer hot path — pass the same
    // ISymbol you'd otherwise intern for the token lexeme, no second intern
    // needed. Lazy-builds the table on first call (after symbols.h's static
    // init has assigned indices to all sym::KW_* constants).
    bool lookup(ISymbol sym);

    // Convenience overload : interns then calls lookup(ISymbol). For callers
    // that don't already have the ISymbol on hand. NOT for the lexer hot
    // path (the lexer interns separately for the token anyway).
    bool lookup(std::string_view kw);

    // Every keyword, in a fixed order: the one list the lookup table is built from, and what
    // `phorm --list-keywords` prints for the editor grammars and the language server.
    const std::vector<ISymbol>& all();

    // The contextual keywords: identifiers everywhere but one position, where the parser reads
    // them as a word of the language (`= noinit`, `= delete`). Not in the lookup table, so they
    // stay usable as names, but a name spelled like one is read as the word in its position: a
    // constant named `noinit` is unreadable in an initializer, which is why bindgen skips them.
    const std::vector<ISymbol>& contextual();
};
