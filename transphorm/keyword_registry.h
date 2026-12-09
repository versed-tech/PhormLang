#pragma once

#include <transphorm/ISymbol.h>
#include <transphorm/Strng.h>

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
};
