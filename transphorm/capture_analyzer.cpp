#include <transphorm/capture_analyzer.h>

#include <transphorm/callable_registry.h>
#include <transphorm/phorm_flags.h>   // kPermuteCaptures
#include <transphorm/type_registry.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

CaptureInfo CaptureAnalyzer::analyze(
    const Node& body,
    const std::vector<ISymbol>& paramNames,
    const ScopeMap& enclosingScope,
    const CallableRegistry& callables,
    const VisibleSet& visible)
{
    CaptureInfo result;

    // Collect all referenced identifiers
    References refs;
    collectReferencedIdentifiers(body, refs);
    SymbolSet referenced = refs.values;
    referenced.insert(refs.callees.begin(), refs.callees.end());

    // Collect all locally defined variables
    SymbolSet locals;
    collectLocalDefinitions(body, locals);

    // Add parameters to locals (they're not captures)
    for (const auto& param : paramNames) {
        locals.insert(param);
    }

    // Free variables = referenced - locals
    // Only capture if in enclosing scope (otherwise it's global or undefined)
    for (const auto& name : referenced) {
        if (locals.find(name) == locals.end()) {
            // Not local - check if in enclosing scope
            auto it = enclosingScope.find(name);
            if (it != enclosingScope.end()) {
                // A LOCAL binding whose value is a closure (a `closure`/lambda
                // parameter or local) must be captured even if a same-named
                // global function exists: the type checker resolved the
                // reference to this local closure VALUE, and invoking it is an
                // indirect call through the captured environment. Without this
                // a `closure body` parameter captured into a nested closure is
                // silently dropped whenever the std library defines a callable
                // named `body` (macro.body), and IRGen then throws "unresolved
                // variable body". A bare global FUNCTION referenced by name is
                // NOT a closure-typed binding, so it still hits the skip below
                // and is resolved via the CallableRegistry at call time.
                bool localClosureValue = it->second && it->second->isClosure();
                // A name only CALLED, where a function of that name is visible, is
                // the function: resolved via the CallableRegistry at call time, not
                // captured. A name used as a VALUE is the local the enclosing scope
                // binds, which shadows the function, so it is captured: otherwise a
                // parameter `price` read in a closure is dropped whenever a function
                // `price` is visible, and IRGen throws "unresolved variable price".
                bool asValue = refs.values.count(name) != 0;
                if (!localClosureValue && !asValue && !callables.overloadsIn(name, visible).empty()) {
                    continue;
                }
                // Skip actor function names — they're declared in scope (so
                // type_checker can resolve `actor<name>` and the lookup here
                // succeeds) but not registered as callables (you can't call
                // an actor body directly; only spawn() consumes the name).
                // Resolved at compile time by spawn(), no capture needed.
                auto actorT = callables.types().resolveIn(name, visible, nullptr);
                if (actorT && actorT->kind == TypeInfo::Kind::ACTOR) {
                    continue;
                }
                result.names.push_back(name);
                result.types.push_back(it->second);
            }
            // If not in enclosing scope, it might be:
            // - A global function (not captured)
            // - An undefined variable (type checker will catch this)
        }
    }

    // Deterministic capture order. `referenced` is a std::unordered_set<ISymbol>
    // whose iteration order depends on ISymbol intern INDICES — and those shift
    // with how many symbols were interned earlier in the SAME process (i.e. how
    // much module code was compiled/loaded before this closure). Unsorted, the
    // closure ENV LAYOUT (capture offsets), and so all downstream regalloc and
    // codegen, would depend on global compilation state: identical source would
    // compile to different machine code under a cold vs warm module cache. Sort
    // captures by name string (intern-index-independent) so the
    // layout is reproducible regardless of what was compiled before.
    if (result.names.size() > 1) {
        std::vector<size_t> order(result.names.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return std::strcmp(result.names[a].c_str(),
                               result.names[b].c_str()) < 0;
        });
        std::vector<ISymbol> sortedNames;
        std::vector<TypeInfo::ConstPointer> sortedTypes;
        sortedNames.reserve(result.names.size());
        sortedTypes.reserve(result.types.size());
        for (size_t i : order) {
            sortedNames.push_back(result.names[i]);
            sortedTypes.push_back(result.types[i]);
        }
        result.names = std::move(sortedNames);
        result.types = std::move(sortedTypes);
    }

    // Debug fuzzing knob: PHORM_PERMUTE_CAPTURES=<seed> deterministically
    // permutes the sorted capture order. Production codegen never sets it, so
    // the layout stays the sorted order. Sweeping seeds + PHORM_VERIFY gives
    // REPRODUCIBLE coverage of the allocator across capture layouts, so a latent
    // allocator bug surfaces from a seed that can be re-run.
    if (result.names.size() > 1) {
        static const int permuteCaptures = kPermuteCaptures.asInt();
        if (permuteCaptures >= 0) {
            unsigned seed = static_cast<unsigned>(permuteCaptures);
            std::mt19937 rng(seed);
            std::vector<size_t> perm(result.names.size());
            for (size_t i = 0; i < perm.size(); ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<ISymbol> permNames;
            std::vector<TypeInfo::ConstPointer> permTypes;
            permNames.reserve(perm.size());
            permTypes.reserve(perm.size());
            for (size_t i : perm) {
                permNames.push_back(result.names[i]);
                permTypes.push_back(result.types[i]);
            }
            result.names = std::move(permNames);
            result.types = std::move(permTypes);
        }
    }

    return result;
}

void CaptureAnalyzer::collectReferencedIdentifiers(
    const Node& node,
    References& referenced)
{
    switch (node.kind) {
    case NodeKind::IDENTIFIER:
        referenced.values.insert(node.identifier.name);
        break;

    case NodeKind::BINARY:
        collectReferencedIdentifiers(*node.binary.left, referenced);
        collectReferencedIdentifiers(*node.binary.right, referenced);
        break;

    case NodeKind::UNARY:
        collectReferencedIdentifiers(*node.unary.operand, referenced);
        break;

    case NodeKind::CALL:
        if (node.call.callee->kind == NodeKind::IDENTIFIER) {
            referenced.callees.insert(node.call.callee->identifier.name);
        } else {
            collectReferencedIdentifiers(*node.call.callee, referenced);
        }
        for (const auto& arg : node.call.args) {
            collectReferencedIdentifiers(*arg, referenced);
        }
        break;

    case NodeKind::INDEX:
        collectReferencedIdentifiers(*node.index.array, referenced);
        for (const auto& idx : node.index.indices)
            collectReferencedIdentifiers(*idx, referenced);
        break;

    case NodeKind::MEMBER_ACCESS:
        collectReferencedIdentifiers(*node.memberAccess.object, referenced);
        // Don't add member name - it's a field, not a variable
        break;

    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        collectReferencedIdentifiers(*node.incDec.operand, referenced);
        break;

    case NodeKind::BUFFER_LITERAL:
        for (const auto& elem : node.bufferLiteral.elements) {
            collectReferencedIdentifiers(*elem, referenced);
        }
        break;

    case NodeKind::STRUCT_LITERAL:
        for (const auto& field : node.structLiteral.fieldValues) {
            collectReferencedIdentifiers(*field, referenced);
        }
        break;

    case NodeKind::CAST_EXPR:
        collectReferencedIdentifiers(*node.castExpr.operand, referenced);
        break;

    // `move(x)` of a captured `x` names it as any read does.
    case NodeKind::MOVE_EXPR:
        collectReferencedIdentifiers(*node.moveExpr.value, referenced);
        break;

    case NodeKind::ENUM_VARIANT_EXPR:
        if (node.enumVariantExpr.payload) {
            collectReferencedIdentifiers(*node.enumVariantExpr.payload, referenced);
        }
        break;

    case NodeKind::IF_EXPR:
        collectReferencedIdentifiers(*node.ifExpr.condition, referenced);
        collectReferencedIdentifiers(*node.ifExpr.thenBranch, referenced);
        collectReferencedIdentifiers(*node.ifExpr.elseBranch, referenced);
        break;

    case NodeKind::SPAWN_EXPR:
        collectReferencedIdentifiers(*node.spawnExpr.actorExpr, referenced);
        for (const auto& arg : node.spawnExpr.args) {
            collectReferencedIdentifiers(*arg, referenced);
        }
        break;

    case NodeKind::COMPTIME_IF:
        collectReferencedIdentifiers(*node.comptimeIf.thenBranch, referenced);
        if (node.comptimeIf.elseBranch) {
            collectReferencedIdentifiers(*node.comptimeIf.elseBranch, referenced);
        }
        break;

    case NodeKind::COMPTIME_SWITCH:
        for (const auto& caseClause : node.comptimeSwitch.cases) {
            for (const auto& stmt : caseClause.body) {
                collectReferencedIdentifiers(*stmt, referenced);
            }
        }
        break;


    case NodeKind::BLOCK:
        for (const auto& stmt : node.block.statements) {
            collectReferencedIdentifiers(*stmt, referenced);
        }
        break;

    case NodeKind::BLOCK_EXPR:
        for (const auto& stmt : node.blockExpr.statements) {
            collectReferencedIdentifiers(*stmt, referenced);
        }
        break;

    case NodeKind::GRAFT_DIRECTIVE:
        // A `#literal` sigil expansion / `#graft` is resolved at
        // type-check time into `resolvedExpr` — the spliced AST the
        // directive expands to. Identifier references (e.g.
        // `to_string(prefix)` inside a backtick interpolation
        // `` `{prefix}` ``) live there, not in the directive's raw
        // handler-call args. Recurse into the resolved expression so a
        // closure/coroutine captures the variables its interpolations
        // reference. (Null before resolution; callers analyze captures
        // after the body is checked.)
        if (node.graftDirective.resolvedExpr) {
            collectReferencedIdentifiers(*node.graftDirective.resolvedExpr, referenced);
        }
        break;

    case NodeKind::VAR_DECL:
        if (node.varDecl.init) {
            collectReferencedIdentifiers(*node.varDecl.init, referenced);
        }
        break;

    case NodeKind::EXPR_STMT:
        collectReferencedIdentifiers(*node.exprStmt.expr, referenced);
        break;

    case NodeKind::IF_STMT:
        collectReferencedIdentifiers(*node.ifStmt.condition, referenced);
        collectReferencedIdentifiers(*node.ifStmt.thenBranch, referenced);
        if (node.ifStmt.elseBranch) {
            collectReferencedIdentifiers(*node.ifStmt.elseBranch, referenced);
        }
        break;

    case NodeKind::WHILE_STMT:
        collectReferencedIdentifiers(*node.whileStmt.condition, referenced);
        collectReferencedIdentifiers(*node.whileStmt.body, referenced);
        break;

    case NodeKind::DO_STMT:
        collectReferencedIdentifiers(*node.doStmt.body, referenced);
        collectReferencedIdentifiers(*node.doStmt.condition, referenced);
        break;

    case NodeKind::FOREACH_STMT:
        if (node.forEachStmt->source) {
            collectReferencedIdentifiers(*node.forEachStmt->source, referenced);
        }
        collectReferencedIdentifiers(*node.forEachStmt->body, referenced);
        break;

    case NodeKind::RANGE_FOR_STMT:
        collectReferencedIdentifiers(*node.rangeForStmt.start, referenced);
        collectReferencedIdentifiers(*node.rangeForStmt.end, referenced);
        collectReferencedIdentifiers(*node.rangeForStmt.body, referenced);
        break;

    case NodeKind::FOR_STMT:
        if (node.forStmt.init) {
            collectReferencedIdentifiers(*node.forStmt.init, referenced);
        }
        if (node.forStmt.condition) {
            collectReferencedIdentifiers(*node.forStmt.condition, referenced);
        }
        if (node.forStmt.increment) {
            collectReferencedIdentifiers(*node.forStmt.increment, referenced);
        }
        collectReferencedIdentifiers(*node.forStmt.body, referenced);
        break;

    case NodeKind::RETURN_STMT:
        if (node.returnStmt.value) {
            collectReferencedIdentifiers(*node.returnStmt.value, referenced);
        }
        break;

    case NodeKind::YIELD_STMT:
        if (node.yieldStmt.value) {
            collectReferencedIdentifiers(*node.yieldStmt.value, referenced);
        }
        break;

    case NodeKind::WITH_STMT:
        collectReferencedIdentifiers(*node.withStmt.object, referenced);
        collectReferencedIdentifiers(*node.withStmt.body, referenced);
        break;

    case NodeKind::SWITCH_STMT:
        collectReferencedIdentifiers(*node.switchStmt.expr, referenced);
        for (const auto& caseClause : node.switchStmt.cases) {
            for (const auto& val : caseClause.values) {
                collectReferencedIdentifiers(*val, referenced);
            }
            for (const auto& stmt : caseClause.body) {
                collectReferencedIdentifiers(*stmt, referenced);
            }
        }
        break;

    case NodeKind::LAMBDA:
        // Lambdas don't capture, so we don't recurse into their bodies
        break;

    case NodeKind::CLOSURE: {
        // A nested closure's FREE names are references of the enclosing closure, so
        // they are captured on the way in. Only its free names: what it binds itself
        // (its locals, loop bindings and parameters) is its own, and counting those
        // made the enclosing closure capture an outer variable of the same name --
        // refused outright when that variable cannot be copied.
        References inner;
        collectReferencedIdentifiers(*node.closure->body, inner);
        SymbolSet own;
        collectLocalDefinitions(*node.closure->body, own);
        own.insert(node.closure->paramNames.begin(), node.closure->paramNames.end());
        for (ISymbol name : inner.values) {
            if (own.count(name) == 0) referenced.values.insert(name);
        }
        for (ISymbol name : inner.callees) {
            if (own.count(name) == 0) referenced.callees.insert(name);
        }
        break;
    }

    case NodeKind::ASM_BLOCK:
        // An `#asm` constraint operand is an ordinary expression, so
        // `in(rcx, p)` references `p` exactly as any other use does. Without
        // this the enclosing closure never captures `p`, and IRGen fails with
        // "unresolved variable ... not a local, parameter, capture, or global"
        // for a variable that is plainly in scope at the closure's definition.
        // Only reachable when the constraint is the variable's ONLY use in the
        // body: any other mention captures it and the asm then resolves.
        //
        // The asm body's own operands need no walk -- they name machine
        // registers and block-local `local` slots, neither of which is a Phorm
        // variable that could be captured.
        for (const auto& c : node.asmBlock->constraints) {
            if (c.valueExpr) collectReferencedIdentifiers(*c.valueExpr, referenced);
        }
        break;

    // Literals and other terminals - nothing to collect
    case NodeKind::LITERAL:
    case NodeKind::STRING_LITERAL:
    case NodeKind::CHAR_LITERAL:
    case NodeKind::NULL_LITERAL:
    case NodeKind::BREAK_STMT:
    case NodeKind::CONTINUE_STMT:
    case NodeKind::FALLTHROUGH_STMT:
        break;

    default:
        // For any other node types, we might miss some references
        // but that's safer than false positives
        break;
    }
}

void CaptureAnalyzer::collectLocalDefinitions(
    const Node& node,
    SymbolSet& locals)
{
    switch (node.kind) {
    case NodeKind::VAR_DECL:
        locals.insert(node.varDecl.name);
        break;

    case NodeKind::BLOCK:
        for (const auto& stmt : node.block.statements) {
            collectLocalDefinitions(*stmt, locals);
        }
        break;

    case NodeKind::BLOCK_EXPR:
        for (const auto& stmt : node.blockExpr.statements) {
            collectLocalDefinitions(*stmt, locals);
        }
        break;

    case NodeKind::IF_STMT:
        collectLocalDefinitions(*node.ifStmt.thenBranch, locals);
        if (node.ifStmt.elseBranch) {
            collectLocalDefinitions(*node.ifStmt.elseBranch, locals);
        }
        break;

    case NodeKind::WHILE_STMT:
        collectLocalDefinitions(*node.whileStmt.body, locals);
        break;

    case NodeKind::DO_STMT:
        collectLocalDefinitions(*node.doStmt.body, locals);
        break;

    case NodeKind::FOREACH_STMT:
        // For-each loop variable is local
        locals.insert(node.forEachStmt->elementName);
        if (!node.forEachStmt->indexName.empty()) {
            locals.insert(node.forEachStmt->indexName);
        }
        collectLocalDefinitions(*node.forEachStmt->body, locals);
        break;

    case NodeKind::RANGE_FOR_STMT:
        // Range-for loop variable is local
        locals.insert(node.rangeForStmt.varName);
        collectLocalDefinitions(*node.rangeForStmt.body, locals);
        break;

    case NodeKind::FOR_STMT:
        // C-style for loop - init may declare a variable
        if (node.forStmt.init) {
            collectLocalDefinitions(*node.forStmt.init, locals);
        }
        collectLocalDefinitions(*node.forStmt.body, locals);
        break;

    case NodeKind::WITH_STMT:
        collectLocalDefinitions(*node.withStmt.body, locals);
        break;

    case NodeKind::SWITCH_STMT:
        for (const auto& caseClause : node.switchStmt.cases) {
            for (const auto& stmt : caseClause.body) {
                collectLocalDefinitions(*stmt, locals);
            }
        }
        break;

    default:
        break;
    }
}
