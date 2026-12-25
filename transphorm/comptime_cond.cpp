#include <transphorm/comptime_cond.h>

#include <transphorm/ast.h>                 // Node, NodeKind
#include <transphorm/callable_registry.h>   // CallableRegistry, getComptimeIntrinsic, types()
#include <transphorm/compile_context.h>     // CompileContext::concreteBuffer
#include <transphorm/comptime_defines.h>    // ComptimeDefineRegistry
#include <transphorm/diagnostic.h>          // DiagnosticEngine
#include <transphorm/module_format.h>       // TYPE_CHARPTR
#include <transphorm/Strng.h>
#include <transphorm/symbols.h>             // sym::OP_* / KW_TRUE / ISYM
#include <transphorm/type_registry.h>       // TypeRegistry::isIntegral / get

#include <string>

TypeInfo::ConstPointer ComptimeCondEval::resolveType(
    const Node& node, const ComptimeBindings& bindings) {
    if (node.kind == NodeKind::IDENTIFIER) {
        ISymbol name = node.identifier.name;
        auto bit = bindings.find(name);
        if (bit != bindings.end()) return bit->second;
        std::vector<ISymbol> ambiguousModules;
        if (auto t = callables_.types().resolveIn(name, visible_(), &ambiguousModules)) return t;
        if (!ambiguousModules.empty()) {
            std::string msg = "Ambiguous type '" + std::string(name.c_str())
                + "' in comptime directive, found in modules:" + quotedModuleList(ambiguousModules);
            diag_.error(Strng(msg.c_str()), node.getLocation(), "");
        }
        return nullptr;
    }
    if (node.kind == NodeKind::MEMBER_ACCESS &&
        node.memberAccess.object && node.memberAccess.object->kind == NodeKind::IDENTIFIER) {
        ISymbol moduleName = node.memberAccess.object->identifier.name;
        ISymbol typeName = node.memberAccess.member;
        return callables_.types().get(typeName, moduleName);
    }
    return nullptr;
}

bool ComptimeCondEval::foldConstant(CallableRegistry& callables, DiagnosticEngine& diag,
                                    VisibleModulesFn visible,
                                    const Node& expr, const ComptimeBindings& bindings,
                                    int64_t& out) {
    ComptimeCondEval ev(callables, diag, std::move(visible));
    auto [ok, val] = ev.evalExpr(expr, bindings);
    if (!ok || ev.sawUndefined()) return false;
    out = val;
    return true;
}

bool ComptimeCondEval::isBufferLen(TypeInfo::ConstPointer buf) const {
    for (const CallableInfo* info : callables_.getOverloads(ISYM("len"))) {
        if (info->kind == CallableInfo::ImplKind::INTRINSIC && info->signature.size() == 2 &&
            info->signature[1] == buf)
            return true;
    }
    return false;
}

bool ComptimeCondEval::tryResolveString(const Node& node, std::string& out) {
    if (node.kind == NodeKind::STRING_LITERAL) {
        out = std::string(node.stringLiteral.value.c_str());
        return true;
    }
    if (node.kind == NodeKind::IDENTIFIER) {
        const ComptimeDefine* d = ComptimeDefineRegistry::instance().get(
            std::string(node.identifier.name.c_str()));
        if (d && d->hasValue && d->typeId == TYPE_CHARPTR) { out = d->s; return true; }
    }
    return false;
}

int ComptimeCondEval::evalCondition(const Node& cond, const ComptimeBindings& bindings) {
    // First try type comparison (BINARY with two type operands).
    if (cond.kind == NodeKind::BINARY) {
        bool isEq = (cond.binary.lexeme == sym::OP_EQ);
        bool isNe = (cond.binary.lexeme == sym::OP_NE);
        if (isEq || isNe) {
            if (cond.binary.left && cond.binary.right) {
                TypeInfo::ConstPointer leftType = resolveType(*cond.binary.left, bindings);
                TypeInfo::ConstPointer rightType = resolveType(*cond.binary.right, bindings);
                if (leftType && rightType) {
                    bool equal = (leftType == rightType);
                    if (isEq) return equal ? 1 : 0;
                    return equal ? 0 : 1;
                }
            }
        }
    }

    // Fall through to general compile-time expression evaluation. Strict
    // "absence -> not met": a condition that touches an undefined define is FALSE
    // regardless of the computed value.
    bool savedUndef = sawUndefined_;
    sawUndefined_ = false;
    const size_t errorsBefore = diag_.numErrors();
    auto [ok, val] = evalExpr(cond, bindings);
    bool sawUndef = sawUndefined_;
    sawUndefined_ = savedUndef;
    if (!ok) return diag_.numErrors() > errorsBefore ? kReported : kNotEvaluable;
    if (sawUndef) return 0;   // an undefined define reference -> condition not met (strict)
    return val ? 1 : 0;
}

std::pair<bool, int64_t> ComptimeCondEval::evalExpr(
    const Node& expr, const ComptimeBindings& bindings) {
    // The arithmetic is the shared folder's (const_fold.h), so an #if, an #assert and
    // a buffer size compute exactly what the program would; only the forms that exist
    // in comptime conditions alone are this evaluator's, and the folder asks about
    // them at every node, so they work at any depth.
    auto v = foldConstInt(expr, callables_.types(), [this, &bindings](const Node& n) {
        return evalLeaf(n, bindings);
    });
    return {v.has_value(), v.value_or(0)};
}

ConstLeaf ComptimeCondEval::evalLeaf(const Node& expr, const ComptimeBindings& bindings) {
    switch (expr.kind) {
    case NodeKind::BINARY: {
        // String equality: a char* comptime define vs a string literal, either
        // order -- e.g. #if (PLATFORM == "Windows"). Only for == / !=; every other
        // binary is the folder's.
        const ISymbol op = expr.binary.lexeme;
        if ((op != sym::OP_EQ && op != sym::OP_NE) || !expr.binary.left || !expr.binary.right)
            return {false, std::nullopt};
        std::string ls, rs;
        bool lStr = tryResolveString(*expr.binary.left, ls);
        bool rStr = tryResolveString(*expr.binary.right, rs);
        if (lStr && rStr) {
            bool eq = (ls == rs);
            return {true, (op == sym::OP_EQ) ? (eq ? 1 : 0) : (eq ? 0 : 1)};
        }
        // A string against something that is not one. An UNDEFINED bare name is the
        // define-absence rule: recorded, so strict absence forces the whole condition to
        // false (both == and !=). Anything else is an error, not a quiet "unequal": a
        // quiet one would compile e.g. `PLATFORM == OS::Windows` (there is no OS enum)
        // as false and drop the Windows arm silently.
        if (lStr != rStr) {
            const Node& other = lStr ? *expr.binary.right : *expr.binary.left;
            if (other.kind == NodeKind::IDENTIFIER &&
                !ComptimeDefineRegistry::instance().contains(
                    std::string(other.identifier.name.c_str()))) {
                sawUndefined_ = true;
                return {true, (op == sym::OP_EQ) ? 0 : 1};
            }
            diag_.error("comptime condition compares a string with an operand that is not "
                        "one: only a string literal or a string-valued define compares "
                        "with a string",
                        other.getLocation(), "");
            return {true, std::nullopt};
        }
        return {false, std::nullopt};
    }

    case NodeKind::CALL: {
        // #defined(NAME) -> comptime-define presence check. Never poisons (its
        // whole purpose is to test absence). The parser lowers `#defined(NAME)` to
        // a CALL whose callee is the distinguished `#defined` identifier (the
        // leading '#' keeps it distinct from a user function named `defined`), with
        // a single IDENTIFIER argument.
        if (expr.call.callee && expr.call.callee->kind == NodeKind::IDENTIFIER &&
            expr.call.callee->identifier.name == ISYM("#defined") &&
            expr.call.callee->identifier.explicitTypeArgs.empty() &&
            expr.call.args.size() == 1 &&
            expr.call.args[0] && expr.call.args[0]->kind == NodeKind::IDENTIFIER) {
            bool present = ComptimeDefineRegistry::instance().contains(
                std::string(expr.call.args[0]->identifier.name.c_str()));
            return {true, present ? 1 : 0};
        }

        // A buffer's `len`: its element count, which is in its type. The operand's type is the
        // one the parser bound to it (a const buffer global, Parser::bindNamedConstants), and
        // the call must resolve to that buffer type's own `len` intrinsic.
        if (expr.call.callee && expr.call.callee->kind == NodeKind::IDENTIFIER &&
            expr.call.callee->identifier.explicitTypeArgs.empty() &&
            expr.call.callee->identifier.name == ISYM("len") &&
            expr.call.args.size() == 1 && expr.call.args[0]) {
            const TypeInfo::ConstPointer buf =
                CompileContext::concreteBuffer(exprInferredType(*expr.call.args[0], callables_.types()));
            if (buf && buf->base && buf->base->size > 0 && isBufferLen(buf))
                return {true, static_cast<int64_t>(buf->elementCount())};
        }

        // Compile-time intrinsic calls via table lookup (sizeof<T>, hasTrait<T>,
        // is_pointer<T>, needs_cleanup<T>, ...).
        if (expr.call.callee && expr.call.callee->kind == NodeKind::IDENTIFIER &&
            !expr.call.callee->identifier.explicitTypeArgs.empty()) {
            const auto* comptime = callables_.comptimeIntrinsicFor(expr);
            if (!comptime) return {true, std::nullopt};
            if (expr.call.args.size() != comptime->runtimeArgs())
                return {true, std::nullopt};

            // Resolve type args (substitute type parameters via bindings)
            std::vector<TypeInfo::ConstPointer> resolvedTypeArgs;
            for (auto typeArg : expr.call.callee->identifier.explicitTypeArgs) {
                if (typeArg && typeArg->isTypeParam()) {
                    auto it = bindings.find(typeArg->name);
                    if (it != bindings.end()) {
                        typeArg = it->second;
                    } else {
                        // Type param not in bindings — not evaluable yet
                        // (will be resolved during generic specialization)
                        return {true, std::nullopt};
                    }
                }
                if (!typeArg) return {true, std::nullopt};
                resolvedTypeArgs.push_back(typeArg);
            }

            try {
                const bool asksTrait = expr.call.callee->identifier.name == ISYM("hasTrait");
                const VisibleSet* from = asksTrait ? &visible_() : nullptr;
                ComptimeValue v = comptime->eval(resolvedTypeArgs, expr.call.args, from);
                // A string-valued intrinsic (signature_text, module_has_text)
                // has no meaning as a condition -- report not-evaluable rather
                // than coercing a pointer to a truth value, which would make
                // `#if (signature_text<T>())` silently always-true.
                if (v.isStr) return {true, std::nullopt};
                if (v.i == 0 && asksTrait) {
                    const std::string missing = callables_.missingForTrait(
                        resolvedTypeArgs[0], expr.call.args[0]->stringLiteral.value, *from);
                    if (!missing.empty()) missingForTraits_ += (missingForTraits_.empty() ? "" : "; ") + missing;
                }
                return {true, v.i};
            } catch (const std::runtime_error& e) {
                diag_.error(Strng(e.what()), expr.getLocation(), "");
                return {true, std::nullopt};
            }
        }
        return {true, std::nullopt};   // any other call: not a comptime value
    }

    case NodeKind::IDENTIFIER: {
        // A GENERIC VALUE PARAMETER first, if one of that name is bound. `bindings`
        // already carries them by name as VALUE_CONST -- that is the convention
        // `substituteType` reads (`bindings.find(vps[i])->second->valueConst()`) and
        // the one the destructor path relies on -- so this needs no second channel,
        // only to look. Without it, `N` inside a buffer size such as `u64<N + 1>`
        // falls through to the define registry, resolves to nothing, and folds to
        // ZERO: a legal buffer length, hence a zero-element buffer with no
        // diagnostic.
        {
            auto bit = bindings.find(expr.identifier.name);
            if (bit != bindings.end() && bit->second && bit->second->isValueConst())
                return {true, static_cast<int64_t>(bit->second->valueConst())};
        }
        // A bare name in an #if condition is a comptime-define VALUE reference
        // (C-preprocessor style): present -> its value; absent -> strict "not met"
        // (record the undefined reference so the whole condition resolves to false).
        int64_t v = 0;
        if (ComptimeDefineRegistry::instance().resolveCondValue(
                std::string(expr.identifier.name.c_str()), v))
            return {true, v};
        sawUndefined_ = true;
        return {true, 0};
    }

    default:
        return {false, std::nullopt};   // the folder's: literals, casts, operators
    }
}
