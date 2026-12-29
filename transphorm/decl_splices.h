#pragma once

#include <memory>

struct Node;   // ast.h

// The splices a VAR_DECL or a FIELD_DECL is written with, each until `__syn_instantiate` time,
// when `fillHolesInPlace` resolves it. Only a declaration inside a quote body has any: ordinary
// user code never does, so the declaration holds one pointer, null when it has neither.
//
// The NAME splice. `int $a = 7;`, or a field `int $a;`, parses with the placeholder
// `sym::SPLICE_NAME` as its `name` and the SPLICE_EXPR for `a` here. The fill is looked up as an
// IDENTIFIER node, and its ISymbol is stamped into `name`.
//
// The TYPE splice. `$T name;` parses with `t_type_splice_placeholder` as its `typeInfo` and the
// SPLICE_EXPR for `T` here (a TYPE_APPLY for `Array<$T> name;`). The slot resolves to a TYPE_REF
// fill, whose `typeRef.type` is lifted into `typeInfo`.
//
// A VAR_DECL rewrapped as a FIELD_DECL, during a struct body's `$@` expansion, hands both over.
struct DeclSplices {
    // Null when the declaration has no such splice.
    Node* name() { return carriers ? carriers->name.get() : nullptr; }
    const Node* name() const { return carriers ? carriers->name.get() : nullptr; }
    Node* type() { return carriers ? carriers->type.get() : nullptr; }
    const Node* type() const { return carriers ? carriers->type.get() : nullptr; }

    // Null takes the splice away.
    void setName(std::unique_ptr<Node> splice);
    void setType(std::unique_ptr<Node> splice);

    DeclSplices clone() const;

    struct Carriers {
        std::unique_ptr<Node> name;
        std::unique_ptr<Node> type;
    };
    std::unique_ptr<Carriers> carriers;   // null when neither is there
};
