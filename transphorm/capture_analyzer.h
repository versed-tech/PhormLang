#pragma once

#include <transphorm/ast.h>
#include <transphorm/ISymbol.h>
#include <transphorm/type_info.h>
#include <transphorm/visible_set.h>

#include <vector>
#include <unordered_set>
#include <unordered_map>

class CallableRegistry;

// Information about variables captured by a closure
struct CaptureInfo {
    std::vector<ISymbol> names;
    std::vector<TypeInfo::ConstPointer> types;

    bool empty() const { return names.empty(); }
    size_t size() const { return names.size(); }
};

// Analyzes AST to find free variables (variables referenced but not locally defined)
// Used by closures to determine what variables need to be captured from enclosing scope
class CaptureAnalyzer {
public:
    // Type alias for scope map
    using ScopeMap = std::unordered_map<ISymbol, TypeInfo::ConstPointer>;

    // Analyze body to find free variables
    // paramNames: parameters of the closure (not captures)
    // enclosingScope: variables available in enclosing scope with their types
    // callables: callable registry to distinguish function names from variables
    // visible: the modules the body can see (TypeChecker::visibleHere)
    // Returns: CaptureInfo with names and types of variables that need to be captured
    static CaptureInfo analyze(
        const Node& body,
        const std::vector<ISymbol>& paramNames,
        const ScopeMap& enclosingScope,
        const CallableRegistry& callables,
        const VisibleSet& visible);

private:
    // Type alias for symbol set
    using SymbolSet = std::unordered_set<ISymbol>;

    // The identifiers a body references, apart by position: a name in a CALL's
    // callee slot may name a function, any other reference is a value. A name can
    // be in both.
    struct References {
        SymbolSet values;
        SymbolSet callees;
    };

    // Collect all identifiers referenced in the node (recursive)
    static void collectReferencedIdentifiers(
        const Node& node,
        References& referenced);

    // Collect all locally defined variables in the node (VAR_DECL, for loop vars, etc.)
    static void collectLocalDefinitions(
        const Node& node,
        SymbolSet& locals);
};
