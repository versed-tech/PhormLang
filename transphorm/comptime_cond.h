#pragma once

// ============================================================================
// Shared compile-time #if / #assert condition evaluator. ONE evaluator for every #if site -- the parser's top-level
// directive, the module-loader import preamble, and the type-checker's
// body/decl #if + #assert -- so they share a single grammar instead of three
// divergent ones:
//   - type ==/!= comparisons (`#if int == int`, `#if T == U`, enum variants)
//   - comptime-define VALUE by bare name (C-preprocessor style)
//   - defined(NAME) presence test
//   - ALL comptime intrinsics via getComptimeIntrinsic (sizeof<T>, hasTrait<T>,
//     is_pointer<T>, needs_cleanup<T>, has_constructor<T>, ...)
//   - the integer arithmetic itself: const_fold.h, the ONE folder code generation
//     uses too, so a condition computes exactly what the program would
// STRICT absence: an #if that references an UNDEFINED define is FALSE regardless
// of the computed value (evalCondition returns 0, not a stray value).
//
// Depends only on CallableRegistry (which exposes .types() + comptime
// intrinsics), DiagnosticEngine, and the process-global ComptimeDefineRegistry,
// so it is callable from the parser and module-loader (their own registries),
// not just the type-checker.
// ============================================================================

#include <transphorm/const_fold.h>  // ConstLeaf, foldConstInt
#include <transphorm/type_info.h>   // TypeInfo, ISymbol
#include <transphorm/visible_set.h>

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

struct Node;
class CallableRegistry;
class DiagnosticEngine;

// Type-parameter substitutions in force while evaluating (generic specialization).
using ComptimeBindings = std::unordered_map<ISymbol, TypeInfo::ConstPointer>;

// The modules a type name in the evaluated text can resolve to.
// Asked only when a name must actually be resolved, so an evaluation that names no
// type never computes it.
using VisibleModulesFn = std::function<const VisibleSet&()>;

class ComptimeCondEval {
public:
    ComptimeCondEval(CallableRegistry& callables, DiagnosticEngine& diag, VisibleModulesFn visible)
        : callables_(callables), diag_(diag), visible_(std::move(visible)) {}

    // 1 (true), 0 (false), kNotEvaluable (the caller keeps the #if unresolved for a later
    // stage, or reports it), kReported (not evaluable, and the evaluator already said why,
    // so a caller adds no second message). Strict-absence aware.
    static constexpr int kNotEvaluable = -1;
    static constexpr int kReported = -2;
    int evalCondition(const Node& cond, const ComptimeBindings& bindings);

    // Raw expression evaluation: {evaluable, value}. Used directly by #assert.
    // Sets the undefined-reference flag as a side effect (see sawUndefined()).
    std::pair<bool, int64_t> evalExpr(const Node& expr, const ComptimeBindings& bindings);

    // Resolve a type-expression node (IDENT / Module::Type) to a TypeInfo, or
    // nullptr. Used by #if type comparisons and #switch.
    TypeInfo::ConstPointer resolveType(const Node& node, const ComptimeBindings& bindings);

    bool sawUndefined() const { return sawUndefined_; }

    // What the types asked about lack for a `hasTrait` that answered no
    // (CallableRegistry::missingForTrait), for the message of an `#assert` that failed.
    const std::string& missingForTraits() const { return missingForTraits_; }

    // Fold an expression to a constant STRICTLY: an identifier that resolved to
    // nothing makes this fail, where evalExpr deliberately yields {true, 0} so an
    // undefined name is falsey in an `#if` (C-preprocessor behaviour, load-bearing).
    // A buffer length cannot live with that rule -- 0 is a legal length, so an
    // unresolved name silently produced a zero-element buffer.
    //
    // A FREE function because two layers need the same rule: the type-checker, and
    // the type registry's substitution pass (via the folder it is handed, since
    // comptime evaluation needs a callable registry and a diagnostic engine that
    // the registry does not own). One implementation, two thin callers.
    static bool foldConstant(CallableRegistry& callables, DiagnosticEngine& diag,
                             VisibleModulesFn visible,
                             const Node& expr, const ComptimeBindings& bindings,
                             int64_t& out);

private:
    // The forms only a comptime condition has -- a bound value parameter or a define
    // by bare name (strict absence), #defined(NAME), a comptime intrinsic, and string
    // equality -- as the shared folder's leaf. Everything else is the folder's.
    ConstLeaf evalLeaf(const Node& expr, const ComptimeBindings& bindings);

    // Whether `len` on buffer type `buf` resolves to the buffer's own intrinsic
    // (CallableRegistry::registerBufferIntrinsics), whose value is the type's element count.
    bool isBufferLen(TypeInfo::ConstPointer buf) const;

    // Resolve a node to a string for #if string equality (`PLATFORM == "Windows"`):
    // a STRING_LITERAL, or an IDENTIFIER naming a char* comptime define. False
    // otherwise (int/bool define, undefined name, non-string node).
    bool tryResolveString(const Node& node, std::string& out);

    CallableRegistry& callables_;
    DiagnosticEngine& diag_;
    VisibleModulesFn visible_;
    bool sawUndefined_ = false;   // an undefined comptime-define was referenced this eval
    std::string missingForTraits_;
};
