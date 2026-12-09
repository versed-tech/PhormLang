#pragma once

// How an argument becomes a parameter, as types decide it: by address (auto-ref) or through
// a converting constructor. IRGen lowers a call by these, and the borrow inference
// (borrow_infer.cpp) reads them to know what the callee is handed, so the two cannot differ.

struct Node;
struct TypeInfo;
class TypeRegistry;
class CallableRegistry;

// A block expression whose value is a temporary of the enclosing statement, built in its own
// owned slot: one that DECLARES its trailing local first (`{ auto __fs = ...; ...; __fs }`, the
// backtick desugar), of a type with cleanup returned by address. Any other block expression's
// value is its trailing expression's. IRGen lowers by this and the borrow check frames by it.
bool blockExprValueIsTemporary(const TypeRegistry& types, const Node& blockExpr,
                               const TypeInfo* valueType);

// The parameter is `P*` and the argument a VALUE that has to become the P: either it already
// IS a P (plain auto-ref) or a converting constructor makes one from it. An argument that is
// already an address of the pointee, at any depth, is auto-deref instead.
bool argBindsThroughPointee(const TypeRegistry& types, const CallableRegistry& callables,
                            const TypeInfo* paramType, const TypeInfo* argType);

// An argument of `argType` becomes a by-value `paramType` only through a CONVERTING
// constructor. Such an argument must be materialized, never aliased or borrowed: its bytes
// are a different type's layout.
bool argNeedsConversion(const TypeRegistry& types, const CallableRegistry& callables,
                        const TypeInfo* paramType, const TypeInfo* argType);

// An argument of `argType` becomes a scalar `paramType` only through a NUMERIC conversion: an
// integer made floating point, a float changing width, or an integer widened (re-extended from its
// own width and signedness). Such an argument must be evaluated and converted, never aliased: the
// alias would read the caller's register as the parameter's type.
bool argNeedsNumericConversion(const TypeRegistry& types, const TypeInfo* paramType, const TypeInfo* argType);
