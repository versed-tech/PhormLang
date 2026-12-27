#pragma once

#include <platphorm/flat_map.h>

#include <transphorm/ISymbol.h>


// The modules code written in `unit` can name: the unit itself, BUILTIN and its transitive
// imports. A module's PRIVATE callables are visible only where that module is the unit,
// which is why the set carries its unit -- or where `openPrivates` holds it: a specialization
// over a type its module did not export sees that module's private functions too
// (argument-dependent lookup), since only that module can name the type, and so only it can
// have asked for the specialization.
struct VisibleSet {
    ISymbol unit;
    FlatSet<ISymbol> modules;
    FlatSet<ISymbol> openPrivates;
    bool count(ISymbol module) const { return modules.count(module) > 0; }
};
