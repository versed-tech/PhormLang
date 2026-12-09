#include <transphorm/arg_binding.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>

bool blockExprValueIsTemporary(const TypeRegistry& types, const Node& blockExpr,
                               const TypeInfo* valueType) {
    const auto& statements = blockExpr.blockExpr.statements;
    if (statements.empty() || !statements.back() || statements.back()->kind != NodeKind::EXPR_STMT)
        return false;
    const Node* trailing = statements.back()->exprStmt.expr.get();
    if (!trailing || trailing->kind != NodeKind::IDENTIFIER) return false;
    const Node* first = statements.front().get();
    if (!first || first->kind != NodeKind::VAR_DECL || first->varDecl.name != trailing->identifier.name)
        return false;
    return valueType && types.needsCleanup(valueType) && valueType->returnByAddress();
}

bool argBindsThroughPointee(const TypeRegistry& types, const CallableRegistry& callables,
                            const TypeInfo* paramType, const TypeInfo* argType) {
    if (!paramType || !paramType->isPointer() || !argType) return false;
    auto pointee = paramType->pointee();
    if (!pointee) return false;
    // Already an ADDRESS of the pointee, at ANY depth: auto-deref, handled by the pointer
    // paths. One level is not enough -- `&x` on a for-each element is a `T**` (the element
    // is the cursor), and for a T with a constructor the test below would find the copy ctor
    // `T(T* src)` reachable from it and refuse the element's own address as a temporary.
    for (auto t = argType; t && t->isPointer(); t = t->base) {
        if (t->pointsTo(pointee)) return false;
    }
    // Already a VALUE of the pointee: ordinary auto-ref.
    if (argType->unwrap() == pointee->unwrap()) return true;
    // Convertible to the pointee: a constructor has to run first, and then its
    // result's address is what the callee wants. `charAt("ABCDE", i)` against
    // `const string_view*` is this case -- the argument is a `char*`, so it is a
    // POINTER and every "is the argument a non-pointer" test missed it.
    return types.hasConstructor(pointee) &&
           callables.findConstructor(pointee->unwrap(), {argType}) != nullptr;
}

bool argNeedsConversion(const TypeRegistry& types, const CallableRegistry& callables,
                        const TypeInfo* paramType, const TypeInfo* argType) {
    if (!argType || !paramType || paramType->isPointer()) return false;
    if (argType->unwrap() == paramType->unwrap()) return false;
    // A `T*` for a by-value `T` is auto-deref, not a conversion -- and would otherwise
    // match the copy constructor, whose parameter is exactly `T*`.
    if (argType->pointsTo(paramType)) return false;
    return types.hasConstructor(paramType) &&
           callables.findConstructor(paramType, {argType}) != nullptr;
}

bool argNeedsNumericConversion(const TypeRegistry& types, const TypeInfo* paramType, const TypeInfo* argType) {
    if (!argType || !paramType) return false;
    const TypeInfo* param = paramType->unwrap();
    const TypeInfo* arg = argType->unwrap();
    if (param == arg) return false;
    if (types.isFloatingPoint(param)) return types.isIntegral(arg) || types.isFloatingPoint(arg);
    return types.isIntegral(param) && types.isIntegral(arg) && arg->size < param->size;
}
