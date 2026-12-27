#include <transphorm/stmt_exit.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>   // CallableInfo::noReturn
#include <transphorm/phorm_flags.h>

#include <algorithm>

extern Flag kInlineLoopExit;   // phorm_flags.cpp; read only here

// Does this statement ALWAYS reach a call that cannot return? Used to infer
// `CallableInfo::noReturn` for an ordinary function, so a guard-then-panic helper such as
// `array`'s `_bounds_fail` is known to diverge and its block loses its fall-through edge.
//
// DELIBERATELY CONSERVATIVE AND SYNTACTIC. A wrong answer here deletes live code, so every
// construct that is not proven is `false`: a loop might run zero times, a `switch` might fall
// through a missing case, and anything unrecognised is assumed to return. Only two shapes say
// yes -- a call to a noReturn callee, and a composite whose EVERY path does.
//
// Not a fixpoint over the call graph: one level of inference is what the target shape needs
// (a helper that panics directly), and iterating would have to order module compilation
// around it. If a two-level chain ever matters, that is the point to reconsider.
bool alwaysDiverges(const Node& stmt) {
    switch (stmt.kind) {
    case NodeKind::EXPR_STMT:
        return stmt.exprStmt.expr && alwaysDiverges(*stmt.exprStmt.expr);
    case NodeKind::CALL: {
        const auto* ci = stmt.call.resolvedCallable;
        return ci && ci->noReturn;
    }
    case NodeKind::BLOCK:
        // IN ORDER, AND A STATEMENT THAT CAN RETURN ENDS IT.
        //
        // "Any statement diverging is enough" is true only when nothing before it could
        // have LEFT the function first. In the commonest shape there is,
        //
        //     if (d.tag == allow) { return "allow"; }
        //     ...
        //     panic("not a decision");
        //
        // the trailing `panic` does not make the body diverge. A wrong noReturn makes the
        // caller drop everything after the call INCLUDING its own return-value
        // construction, and with no reachable RETURN the hidden sret slot falls out of its
        // signature: every parameter shifts one register, so a by-value struct argument
        // reads the UNINITIALIZED RETURN SLOT.
        //
        // `mayReturn` is checked FIRST because it is the question that settles the
        // block: if a statement can return, the divergence after it is reached only on
        // the paths that did not, and the function can return.
        for (const auto& s : stmt.block.statements) {
            if (!s) continue;
            if (mayReturn(*s)) return false;
            if (alwaysDiverges(*s)) return true;
        }
        return false;
    case NodeKind::IF_STMT:
        // Both arms, and an `if` with no `else` can always fall through.
        return stmt.ifStmt.thenBranch && stmt.ifStmt.elseBranch &&
               alwaysDiverges(*stmt.ifStmt.thenBranch) &&
               alwaysDiverges(*stmt.ifStmt.elseBranch);
    default:
        return false;
    }
}

// Can executing this statement leave the enclosing function by RETURNING?
//
// CONSERVATIVE IN THE OPPOSITE DIRECTION from `alwaysDiverges`, and deliberately: there
// a wrong YES deletes live code, so anything unproven is no; here a wrong NO lets a
// divergence past a `return` be mistaken for the whole function diverging, which deletes
// live code at every CALL SITE instead. So the default arm is YES, and only shapes that
// demonstrably contain no `return` say no.
//
// An EXPR_STMT is one of them, which is what keeps `_bounds_fail` inferring: a block
// EXPRESSION cannot hold a `return` (the checker rejects it outright -- "return statement
// cannot be used in block expressions"), so an expression is a leaf for this question
// however deeply nested it is. A `return` written inside a CLOSURE belongs to the
// closure, not to this function, but the closure arrives inside an expression and is
// covered by the same leaf rule.
bool mayReturn(const Node& stmt) {
    switch (stmt.kind) {
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        return true;
    // Leaves: no nested STATEMENT, so no `return` inside one.
    case NodeKind::EXPR_STMT:
    case NodeKind::VAR_DECL:
    case NodeKind::BREAK_STMT:
    case NodeKind::CONTINUE_STMT:
        return false;
    case NodeKind::BLOCK:
        for (const auto& s : stmt.block.statements) {
            if (s && mayReturn(*s)) return true;
        }
        return false;
    case NodeKind::IF_STMT:
        return (stmt.ifStmt.thenBranch && mayReturn(*stmt.ifStmt.thenBranch)) ||
               (stmt.ifStmt.elseBranch && mayReturn(*stmt.ifStmt.elseBranch));
    // Loops, switches, and anything this function has not been taught: assume it can
    // return. Losing an inference costs an optimization; a wrong no costs correctness.
    default:
        return true;
    }
}

// Whether any `break` / `continue` in `stmt` answers `pred(jump, inner)`, where `inner` is the
// loops entered between `stmt` and the jump, innermost last. A `switch` is not one of them (a
// `break` in a case leaves the enclosing loop), and closures are expressions, not visited.
template <class Pred>
static bool anyJump(const Node& stmt, std::vector<const Node*>& inner, const Pred& pred) {
    auto in = [&](const Node* n) { return n && anyJump(*n, inner, pred); };
    switch (stmt.kind) {
    case NodeKind::BREAK_STMT:
    case NodeKind::CONTINUE_STMT:
        return pred(stmt, inner);
    case NodeKind::BLOCK:
        for (const auto& s : stmt.block.statements)
            if (in(s.get())) return true;
        return false;
    case NodeKind::IF_STMT:
        return in(stmt.ifStmt.thenBranch.get()) || in(stmt.ifStmt.elseBranch.get());
    case NodeKind::COMPTIME_IF:
        return in(stmt.comptimeIf.thenBranch.get()) || in(stmt.comptimeIf.elseBranch.get());
    case NodeKind::WITH_STMT:
        return in(stmt.withStmt.body.get());
    case NodeKind::SWITCH_STMT:
        for (const auto& c : stmt.switchStmt.cases)
            for (const auto& s : c.body)
                if (in(s.get())) return true;
        return false;
    default:
        if (const Node* body = stmt.loopBody()) {
            inner.push_back(&stmt);
            const bool found = in(body);
            inner.pop_back();
            return found;
        }
        return false;
    }
}

// The jump's label, and whether a loop in `inner` takes it before it gets further out.
static ISymbol jumpLabel(const Node& jump) {
    return jump.kind == NodeKind::BREAK_STMT ? jump.breakStmt.label : jump.continueStmt.label;
}
static bool takenInside(const Node& jump, const std::vector<const Node*>& inner) {
    const ISymbol label = jumpLabel(jump);
    if (label.empty()) return !inner.empty();
    return std::any_of(inner.begin(), inner.end(),
                       [&](const Node* loop) { return loop->loopLabelOf() == label; });
}

// See the declaration: an unlabeled `break` outside any nested loop, or `break label;` at any
// depth.
bool breaksOutOf(const Node& body, ISymbol label) {
    std::vector<const Node*> inner;
    return anyJump(body, inner, [&](const Node& jump, const std::vector<const Node*>& in) {
        if (jump.kind != NodeKind::BREAK_STMT || takenInside(jump, in)) return false;
        const ISymbol to = jumpLabel(jump);
        return to.empty() || to == label;
    });
}

// See the declaration.
bool jumpsOutOf(const Node& stmt) {
    std::vector<const Node*> inner;
    return anyJump(stmt, inner, [](const Node& jump, const std::vector<const Node*>& in) {
        return !takenInside(jump, in);
    });
}

// See the declaration. A block leaves at the first statement that does, provided nothing
// before it could `break` or `continue`: a move made before such an exit travels with it.
bool leavesFunction(const Node& stmt) {
    switch (stmt.kind) {
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        return true;
    case NodeKind::EXPR_STMT:
        return alwaysDiverges(stmt);
    case NodeKind::BLOCK:
        return leavesFunction(stmt.block.statements);
    case NodeKind::IF_STMT:
        return stmt.ifStmt.thenBranch && stmt.ifStmt.elseBranch &&
               leavesFunction(*stmt.ifStmt.thenBranch) && leavesFunction(*stmt.ifStmt.elseBranch);
    default:
        return false;
    }
}

bool leavesFunction(const std::vector<std::unique_ptr<Node>>& stmts) {
    for (const auto& s : stmts) {
        if (!s) continue;
        if (jumpsOutOf(*s)) return false;
        if (leavesFunction(*s)) return true;
    }
    return false;
}

int loopDepthLeftFor(const Node& stmt, const JumpDepths& to) {
    static const bool enabled = kInlineLoopExit.asBool();
    if (!enabled) return -1;
    switch (stmt.kind) {
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        return to.atReturn;
    case NodeKind::BREAK_STMT:
        return to.atBreak(stmt.breakStmt.label);
    case NodeKind::EXPR_STMT:
        return alwaysDiverges(stmt) ? to.atReturn : -1;
    case NodeKind::BLOCK:
        for (const auto& s : stmt.block.statements) {
            if (!s) continue;
            const int depth = loopDepthLeftFor(*s, to);
            if (depth >= 0) return depth;
            // A jump on some path only: it may be the `continue` that brings control back.
            if (jumpsOutOf(*s)) return -1;
        }
        return -1;
    case NodeKind::IF_STMT: {
        if (!stmt.ifStmt.thenBranch || !stmt.ifStmt.elseBranch) return -1;
        const int thenDepth = loopDepthLeftFor(*stmt.ifStmt.thenBranch, to);
        const int elseDepth = loopDepthLeftFor(*stmt.ifStmt.elseBranch, to);
        return thenDepth < 0 || elseDepth < 0 ? -1 : std::max(thenDepth, elseDepth);
    }
    default:
        return -1;
    }
}
