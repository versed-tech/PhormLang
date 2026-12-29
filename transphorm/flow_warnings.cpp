// The flow warnings over a checked function body (TypeChecker::warnFlow):
//
//   * a local declared with no initializer, whose type has no constructor, starts as its zero
//     (universal zero-init). Reading it where a path reaching the read assigned it and another
//     did not is a warning: the zero there is a forgotten branch, not a choice. A local no path
//     assigns is simply zero and is not reported, and neither is one ever updated (`n += x`,
//     `++n`): an accumulator starts from its zero on purpose.
//   * dereferencing a pointer local no path has assigned is a warning: it is null there.
//   * a statement after one that never completes (return, break, continue, a call that cannot
//     return, a loop with no way out) is a warning: it cannot run.
//
// Paths are followed through `bool` locals, as definite assignment is in C# and Java but also
// through a flag set on the way: each bool local carries the locals assigned whenever it is true,
// so `if (found) { use(idx); }` after `if (c) { idx = i; found = true; }` reads an assigned `idx`.
//
// A local whose address is taken (`&x`, an auto-ref'd argument, a closure capturing it) is not
// reported at all: something else may assign it. Nor is one written a field or an element at a
// time: that builds the value piecewise, and only a whole-value assignment assigns it.

#include <platphorm/flat_map.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>   // CallableInfo::signature
#include <transphorm/const_fold.h>          // foldConstInt
#include <transphorm/diagnostic.h>
#include <transphorm/node_list.h>
#include <transphorm/symbols.h>
#include <transphorm/type_checker.h>
#include <transphorm/type_registry.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>   // std::back_inserter
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// A tracked local: still its zero, assigned, or assigned on some paths only.
enum class ZeroState : uint8_t { Zero, Set, Maybe };

// What a bool local's being true says: it is known true or known false here, or where it is true
// the locals in `whenTrue` (sorted) are assigned.
struct BoolGuard {
    enum class Kind : uint8_t { KnownFalse, KnownTrue, Implies };
    Kind kind = Kind::KnownFalse;
    std::vector<int> whenTrue;
};

struct FlowState {
    std::vector<ZeroState> vars;    // per local; meaningful for the tracked ones
    std::vector<BoolGuard> guards;  // per local; meaningful for the bool ones
    bool reachable = true;
};

static FlowState unreachableFlow() { return FlowState{{}, {}, false}; }

// The tracked locals assigned on every path into `s`.
static std::vector<int> assignedIn(const FlowState& s) {
    std::vector<int> out;
    for (size_t i = 0; i < s.vars.size(); ++i)
        if (s.vars[i] == ZeroState::Set) out.push_back(static_cast<int>(i));
    return out;
}

static std::vector<int> intersect(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}

// One bool local's guard where paths `a` and `b` meet.
static BoolGuard joinGuard(const BoolGuard& ga, const FlowState& a, const BoolGuard& gb, const FlowState& b) {
    using K = BoolGuard::Kind;
    if (ga.kind == gb.kind && ga.kind != K::Implies) return ga;
    // What each side says holds when the local is true: everything where it is false there.
    auto implied = [](const BoolGuard& g, const FlowState& s, bool& vacuous) {
        vacuous = g.kind == K::KnownFalse;
        return g.kind == K::KnownTrue ? assignedIn(s) : g.whenTrue;
    };
    bool vacuousA = false, vacuousB = false;
    std::vector<int> ia = implied(ga, a, vacuousA);
    std::vector<int> ib = implied(gb, b, vacuousB);
    BoolGuard out{K::Implies, {}};
    out.whenTrue = vacuousA ? ib : vacuousB ? ia : intersect(ia, ib);
    return out;
}

// `from` joined into `into`; an unreachable side contributes nothing. A local declared on one side
// only is out of scope after the join, so either value serves for it.
static void joinFlow(FlowState& into, const FlowState& from) {
    if (!from.reachable) return;
    if (!into.reachable) { into = from; return; }
    const size_t n = std::max(into.vars.size(), from.vars.size());
    FlowState a = into;
    a.vars.resize(n, ZeroState::Set);
    a.guards.resize(n);
    FlowState b = from;
    b.vars.resize(n, ZeroState::Set);
    b.guards.resize(n);
    into.guards.resize(n);
    for (size_t i = 0; i < n; ++i) into.guards[i] = joinGuard(a.guards[i], a, b.guards[i], b);
    into.vars = std::move(a.vars);
    for (size_t i = 0; i < n; ++i)
        if (into.vars[i] != b.vars[i]) into.vars[i] = ZeroState::Maybe;
}

static bool sameGuard(const BoolGuard& a, const BoolGuard& b) {
    return a.kind == b.kind && a.whenTrue == b.whenTrue;
}

static bool sameFlow(const FlowState& a, const FlowState& b) {
    if (a.reachable != b.reachable) return false;
    if (!a.reachable) return true;
    if (a.vars != b.vars || a.guards.size() != b.guards.size()) return false;
    for (size_t i = 0; i < a.guards.size(); ++i)
        if (!sameGuard(a.guards[i], b.guards[i])) return false;
    return true;
}

// Reports one finding: the message, where, and the suggestion.
using FlowWarn = std::function<void(const Strng&, SourceLocation, const char*)>;
// The initializer of the unit's `const` global an identifier names, or null.
using ConstGlobalFn = std::function<const Node*(const Node&)>;

class FlowWarningWalker {
public:
    FlowWarningWalker(FlowWarn warn, const TypeRegistry& types,
                      std::function<bool(const Node&)> completes,
                      std::function<bool(const Node&)> exhaustive, ConstGlobalFn constGlobal)
        : warn_(std::move(warn)), types_(types), completes_(std::move(completes)),
          exhaustive_(std::move(exhaustive)), constGlobal_(std::move(constGlobal)) {}

    void run(const Node& body) {
        scopes_.emplace_back();
        stmt(body);
        scopes_.pop_back();
        for (const Var& v : vars_) {
            if (v.escaped) continue;
            if (v.maybeRead)
                warn_(Strng("'") + v.name.c_str() + "' may still be zero here: some paths to this read "
                      "assign it and some do not",
                      v.maybeRead->getLocation(), "assign it on every path, or give it a value where it is declared");
            if (v.nullDeref)
                warn_(Strng("'") + v.name.c_str() + "' is null here: no path to this dereference assigns it",
                      v.nullDeref->getLocation(), "point it at something first (`p =@ &value`)");
        }
    }

private:
    struct Var {
        ISymbol name;
        bool tracked = false;   // zero-initialized with no constructor: its assignment is followed
        bool pointer = false;
        bool isBool = false;    // carries a guard
        bool escaped = false;
        const Node* maybeRead = nullptr;   // the first read with the local Maybe
        const Node* nullDeref = nullptr;   // the first dereference with the pointer Zero
    };
    // A loop being walked: the states its `break`s and `continue`s leave with.
    struct Loop {
        ISymbol label;
        FlowState breaks = unreachableFlow();
        FlowState continues = unreachableFlow();
    };

    FlowWarn warn_;
    const TypeRegistry& types_;
    std::function<bool(const Node&)> completes_;
    std::function<bool(const Node&)> exhaustive_;
    ConstGlobalFn constGlobal_;
    std::vector<Var> vars_;
    FlatMap<const Node*, int> declIndex_;        // a declaration walked again keeps its local
    // A name in scope: its local (-1 for one not followed), and its value if it is a `const`
    // local whose initializer folds.
    struct Binding {
        int var = -1;
        std::optional<int64_t> constant;
    };
    std::vector<FlatMap<ISymbol, Binding>> scopes_;
    std::vector<Loop*> loops_;
    FlowState st_;
    // Findings are recorded on the pass that settles a loop, not the ones that find its fixpoint:
    // an early pass sees a local as Zero that a later iteration assigns.
    bool recording_ = true;

    const Binding* binding(ISymbol name) const {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto found = it->find(name);
            if (found != it->end()) return &found->second;
        }
        return nullptr;
    }
    int lookup(ISymbol name) const {
        const Binding* b = binding(name);
        return b ? b->var : -1;
    }
    void declareUntracked(ISymbol name) {
        if (!name.empty()) scopes_.back()[name] = Binding{};
    }

    // The value of an integer expression at compile time: literals, the unit's `const` globals,
    // and `const` locals of this body. A global's initializer folds through globals only: the
    // checker resolved its names where it was declared, not here.
    std::optional<int64_t> foldGlobal(const Node& e) const {
        return foldConstInt(e, types_, [this](const Node& n) -> ConstLeaf {
            if (n.kind != NodeKind::IDENTIFIER) return {false, std::nullopt};
            const Node* init = constGlobal_(n);
            return {true, init ? foldGlobal(*init) : std::nullopt};
        });
    }
    std::optional<int64_t> foldHere(const Node& e) const {
        return foldConstInt(e, types_, [this](const Node& n) -> ConstLeaf {
            if (n.kind != NodeKind::IDENTIFIER) return {false, std::nullopt};
            if (const Node* init = constGlobal_(n)) return {true, foldGlobal(*init)};
            const Binding* b = binding(n.identifier.name);
            return {true, b ? b->constant : std::nullopt};
        });
    }
    // Whether a range loop's body runs at least once: both bounds constant, the range not empty.
    bool runsOnce(const Node& loop) const {
        const RangeForStmtData& r = loop.rangeForStmt;
        if (!r.start || !r.end) return false;
        const std::optional<int64_t> lo = foldHere(*r.start), hi = foldHere(*r.end);
        if (!lo || !hi) return false;
        const bool isSigned = !r.loopVarType || types_.isSigned(r.loopVarType);
        if (isSigned) return loop.rangeInclusive ? *lo <= *hi : *lo < *hi;
        const uint64_t ulo = static_cast<uint64_t>(*lo), uhi = static_cast<uint64_t>(*hi);
        return loop.rangeInclusive ? ulo <= uhi : ulo < uhi;
    }
    // The local `decl` declares, its state reset. A bool with an initializer is followed for its
    // guard only.
    void declare(const Node& decl) {
        const VarDeclData& d = decl.varDecl;
        if (d.name.empty() || !d.typeInfo || d.noInit) { declareUntracked(d.name); return; }
        const TypeInfo* t = d.typeInfo->unwrap();
        const bool isBool = t == types_.builtins().t_bool;
        const bool tracked = !d.init && !types_.needsConstruction(d.typeInfo);
        if (!tracked && !isBool) { declareUntracked(d.name); return; }
        auto [it, fresh] = declIndex_.try_emplace(&decl, static_cast<int>(vars_.size()));
        if (fresh) {
            Var v;
            v.name = d.name;
            v.tracked = tracked;
            v.pointer = t->isPointer();
            v.isBool = isBool;
            vars_.push_back(v);
        }
        const int v = it->second;
        if (st_.vars.size() <= static_cast<size_t>(v)) {
            st_.vars.resize(v + 1, ZeroState::Set);
            st_.guards.resize(v + 1);
        }
        st_.vars[v] = tracked ? ZeroState::Zero : ZeroState::Set;
        st_.guards[v] = BoolGuard{};   // `bool b;` is false
        // Its earlier life said nothing about this one.
        for (BoolGuard& g : st_.guards) {
            auto at = std::find(g.whenTrue.begin(), g.whenTrue.end(), v);
            if (at != g.whenTrue.end()) g.whenTrue.erase(at);
        }
        scopes_.back()[d.name] = Binding{v, std::nullopt};
    }

    bool tracked(int v) const { return v >= 0 && vars_[v].tracked; }
    void read(int v, const Node& at) {
        if (!tracked(v) || !st_.reachable || !recording_) return;
        if (st_.vars[v] == ZeroState::Maybe && !vars_[v].maybeRead) vars_[v].maybeRead = &at;
    }
    void deref(int v, const Node& at) {
        read(v, at);
        if (!tracked(v) || !st_.reachable || !recording_ || !vars_[v].pointer) return;
        if (st_.vars[v] == ZeroState::Zero && !vars_[v].nullDeref) vars_[v].nullDeref = &at;
    }
    // A whole-value store. A bool stored to anything but a condition's outcome says nothing more.
    void write(int v) {
        if (v < 0 || !st_.reachable) return;
        st_.vars[v] = ZeroState::Set;
        if (vars_[v].isBool) st_.guards[v] = BoolGuard{BoolGuard::Kind::Implies, {}};
    }
    void escape(int v) {
        if (v >= 0) vars_[v].escaped = true;
    }

    // ---- conditions: the states where an expression is true and where it is false -----------

    // What `b` being true or false (`truth`) makes known in `s`.
    void assume(FlowState& s, int b, bool truth) {
        if (!s.reachable || b < 0 || !vars_[b].isBool || vars_[b].escaped) return;
        BoolGuard& g = s.guards[b];
        if (g.kind == (truth ? BoolGuard::Kind::KnownFalse : BoolGuard::Kind::KnownTrue)) {
            s.reachable = false;
            return;
        }
        if (truth && g.kind == BoolGuard::Kind::Implies)
            for (int v : g.whenTrue) s.vars[v] = ZeroState::Set;
        g = BoolGuard{truth ? BoolGuard::Kind::KnownTrue : BoolGuard::Kind::KnownFalse, {}};
    }
    // The guard a bool takes from a condition's outcome states.
    static BoolGuard guardOf(const FlowState& whenTrue, const FlowState& whenFalse) {
        if (!whenFalse.reachable) return BoolGuard{BoolGuard::Kind::KnownTrue, {}};
        if (!whenTrue.reachable) return BoolGuard{BoolGuard::Kind::KnownFalse, {}};
        return BoolGuard{BoolGuard::Kind::Implies, assignedIn(whenTrue)};
    }

    void cond(const Node& e, FlowState& whenTrue, FlowState& whenFalse) {
        switch (e.kind) {
        case NodeKind::LITERAL:
            if (e.literal.value == sym::KW_TRUE || e.literal.value == sym::KW_FALSE) {
                const bool value = e.literal.value == sym::KW_TRUE;
                (value ? whenTrue : whenFalse) = st_;
                (value ? whenFalse : whenTrue) = unreachableFlow();
                return;
            }
            break;
        case NodeKind::IDENTIFIER: {
            const int v = lookup(e.identifier.name);
            read(v, e);
            whenTrue = st_;
            whenFalse = st_;
            assume(whenTrue, v, true);
            assume(whenFalse, v, false);
            return;
        }
        case NodeKind::UNARY:
            if (e.unary.lexeme == sym::OP_NOT && e.unary.operand && builtinOp(e.unary.resolvedOp)) {
                cond(*e.unary.operand, whenFalse, whenTrue);
                return;
            }
            break;
        case NodeKind::BINARY: {
            const ISymbol op = e.binary.lexeme;
            const Node* l = e.binary.left.get();
            const Node* r = e.binary.right.get();
            if ((op == sym::OP_AND || op == sym::OP_OR) && l && r && builtinOp(e.binary.resolvedOp)) {
                FlowState lt, lf, rt, rf;
                cond(*l, lt, lf);
                st_ = op == sym::OP_AND ? lt : lf;
                cond(*r, rt, rf);
                if (op == sym::OP_AND) {
                    whenTrue = std::move(rt);
                    whenFalse = std::move(lf);
                    joinFlow(whenFalse, rf);
                } else {
                    whenTrue = std::move(lt);
                    joinFlow(whenTrue, rt);
                    whenFalse = std::move(rf);
                }
                return;
            }
            if ((op == sym::OP_NE_AT || op == sym::OP_EQ_AT) && l && r) {
                expr(e);
                whenTrue = st_;
                whenFalse = st_;
                nullTest(*l, *r, op == sym::OP_NE_AT ? whenTrue : whenFalse);
                return;
            }
            break;
        }
        case NodeKind::IF_EXPR: {
            FlowState ct, cf, tt, tf, et, ef;
            if (e.ifExpr.condition) cond(*e.ifExpr.condition, ct, cf);
            else { ct = st_; cf = st_; }
            st_ = std::move(ct);
            if (e.ifExpr.thenBranch) cond(*e.ifExpr.thenBranch, tt, tf);
            else { tt = st_; tf = st_; }
            st_ = std::move(cf);
            if (e.ifExpr.elseBranch) cond(*e.ifExpr.elseBranch, et, ef);
            else { et = st_; ef = st_; }
            whenTrue = std::move(tt);
            joinFlow(whenTrue, et);
            whenFalse = std::move(tf);
            joinFlow(whenFalse, ef);
            return;
        }
        case NodeKind::BLOCK_EXPR: {
            // The value is the last statement's expression.
            const auto& list = e.blockExpr.statements;
            const Node* last = list.empty() ? nullptr : list.back().get();
            if (!last || last->kind != NodeKind::EXPR_STMT || !last->exprStmt.expr) break;
            scopes_.emplace_back();
            walkList(list, list.size() - 1);
            cond(*last->exprStmt.expr, whenTrue, whenFalse);
            scopes_.pop_back();
            return;
        }
        default:
            break;
        }
        expr(e);
        whenTrue = st_;
        whenFalse = st_;
    }
    // A condition evaluated for its value: both outcomes go on.
    void condValue(const Node& e, BoolGuard* guard) {
        FlowState t, f;
        cond(e, t, f);
        if (guard) *guard = guardOf(t, f);
        st_ = std::move(t);
        joinFlow(st_, f);
    }

    // `p !=@ null` (`nonNull` is its true side) or `p ==@ null` (its false side) assigns p there.
    void nullTest(const Node& l, const Node& r, FlowState& nonNull) const {
        const Node* p = l.kind == NodeKind::NULL_LITERAL ? &r : &l;
        const Node* other = p == &l ? &r : &l;
        if (other->kind != NodeKind::NULL_LITERAL || p->kind != NodeKind::IDENTIFIER) return;
        const int v = lookup(p->identifier.name);
        if (!tracked(v) || !vars_[v].pointer || !nonNull.reachable) return;
        nonNull.vars[v] = ZeroState::Set;
    }

    // ---- lvalues ------------------------------------------------------------------------------

    // The local an lvalue is part of (`x`, `x.f`, `x[i]` on a buffer), or -1. Through a pointer it
    // is the pointer's referent, not the local: `p.f` is a read of `p`.
    int rootOf(const Node& n) const {
        if (n.kind == NodeKind::IDENTIFIER) return lookup(n.identifier.name);
        const Node* object = n.kind == NodeKind::MEMBER_ACCESS ? n.memberAccess.object.get()
                           : n.kind == NodeKind::INDEX         ? n.index.array.get()
                                                               : nullptr;
        if (!object) return -1;
        const int v = rootOf(*object);
        return v >= 0 && vars_[v].pointer ? -1 : v;
    }

    // An argument passed to a pointer parameter where it is not itself a pointer is auto-ref'd:
    // the callee may assign it.
    void argument(const Node& arg, TypeInfo::ConstPointer param) {
        const int v = rootOf(arg);
        const bool byAddress = param && param->unwrap()->isPointer() && v >= 0 &&
                               !(arg.kind == NodeKind::IDENTIFIER && vars_[v].pointer);
        if (byAddress) { escape(v); subscripts(arg); return; }
        expr(arg);
    }
    void subscripts(const Node& n) {
        if (n.kind == NodeKind::INDEX) {
            subscripts(*n.index.array);
            for (const auto& i : n.index.indices) if (i) expr(*i);
        } else if (n.kind == NodeKind::MEMBER_ACCESS) {
            subscripts(*n.memberAccess.object);
        }
    }
    // A resolved operator's operands, each against its parameter.
    void operands(const CallableInfo* op, std::initializer_list<const Node*> args) {
        size_t i = 0;
        for (const Node* a : args) {
            ++i;
            if (!a) continue;
            const bool hasParam = op && i < op->signature.size();
            argument(*a, hasParam ? op->signature[i] : nullptr);
        }
    }

    enum class Store { Value, Rebind, Update, UpdateRebind };
    // An assignment's target. A local updated (`n += x`, `++n`) is an accumulator, whose zero is
    // where it starts on purpose: it is not followed further.
    void target(const Node& t, Store how) {
        if (t.kind == NodeKind::IDENTIFIER) {
            const int v = lookup(t.identifier.name);
            if (v < 0) return;
            const bool rebind = how == Store::Rebind || how == Store::UpdateRebind;
            if (vars_[v].pointer && !rebind) { deref(v, t); return; }   // `p = x` writes through p
            if (how == Store::Update || how == Store::UpdateRebind) escape(v);
            write(v);
            return;
        }
        if (t.kind == NodeKind::MEMBER_ACCESS || t.kind == NodeKind::INDEX) {
            const Node& object = t.kind == NodeKind::MEMBER_ACCESS ? *t.memberAccess.object : *t.index.array;
            if (t.kind == NodeKind::INDEX)
                for (const auto& i : t.index.indices) if (i) expr(*i);
            if (object.kind == NodeKind::IDENTIFIER) {
                const int v = lookup(object.identifier.name);
                if (v >= 0 && vars_[v].pointer) { deref(v, object); return; }
                // A field or an element written: the value is being built piecewise, which says
                // nothing about the whole, so the local is not followed further.
                escape(v);
                return;
            }
            if (object.kind == NodeKind::MEMBER_ACCESS || object.kind == NodeKind::INDEX) {
                target(object, how);
                return;
            }
            expr(object);
            return;
        }
        expr(t);
    }

    // An operator the language defines (or none resolved), not a user's function: `&&` and `||`
    // short-circuit, and an assignment stores.
    static bool builtinOp(const CallableInfo* op) {
        return !op || op->kind == CallableInfo::ImplKind::IR_OP;
    }

    static bool isRebindOp(ISymbol op) {
        const char* s = op.c_str();
        size_t n = 0;
        while (s[n]) ++n;
        return n > 0 && s[n - 1] == '@';
    }

    // ---- statements ---------------------------------------------------------------------------

    // The first `count` statements of a list, in the current scope; the first unreachable one is
    // reported for the rest.
    void walkList(const NodeList& list, size_t count) {
        const Node* before = nullptr;
        bool reported = false;
        for (size_t i = 0; i < count; ++i) {
            const Node* s = list[i].get();
            if (!s) continue;
            // After a statement a resolved `#if` left behind, another build or instantiation
            // takes the other branch and reaches this one.
            if (before && !reported && recording_ && !before->endsComptimeBranch && !completes_(*before)) {
                reported = true;
                warn_("unreachable code: the statement before it never completes", s->getLocation(), "");
            }
            stmt(*s);
            before = s;
        }
    }
    void statements(const NodeList& list) {
        scopes_.emplace_back();
        walkList(list, list.size());
        scopes_.pop_back();
    }

    void branches(const Node* condition, const Node* thenB, const Node* elseB) {
        FlowState thenState, elseState;
        if (condition) cond(*condition, thenState, elseState);
        else { thenState = st_; elseState = st_; }
        st_ = std::move(thenState);
        if (thenB) node(*thenB);
        FlowState afterThen = std::move(st_);
        st_ = std::move(elseState);
        if (elseB) node(*elseB);
        joinFlow(st_, afterThen);
    }

    // A loop: its head is the entry joined with every way back, until that settles; it leaves
    // where its condition is false (a range or for-each loop at its head) and at every `break`.
    void loop(const Node& s, const Node* condition, const Node& body, const Node* increment, bool bodyFirst,
              bool ranged) {
        Loop frame{s.loopLabelOf(), unreachableFlow(), unreachableFlow()};
        loops_.push_back(&frame);
        FlowState exit = unreachableFlow();
        auto test = [&] {
            if (condition) {
                FlowState t, f;
                cond(*condition, t, f);
                joinFlow(exit, f);
                st_ = std::move(t);
            } else if (ranged) {
                joinFlow(exit, st_);
            }
        };
        auto pass = [&](const FlowState& start) {
            st_ = start;
            frame.breaks = unreachableFlow();
            frame.continues = unreachableFlow();
            exit = unreachableFlow();
            if (!bodyFirst) test();
            scopes_.emplace_back();
            stmt(body);
            scopes_.pop_back();
            joinFlow(st_, frame.continues);
            if (increment) node(*increment);
            if (bodyFirst) test();
            joinFlow(exit, frame.breaks);
            return st_;
        };
        const FlowState entry = st_;
        FlowState head = entry;
        const bool wasRecording = recording_;
        recording_ = false;
        for (int iteration = 0;; ++iteration) {
            if (iteration > 64) throw std::logic_error("flow warnings: no fixpoint in a loop");
            FlowState next = entry;
            joinFlow(next, pass(head));
            if (sameFlow(next, head)) break;
            head = std::move(next);
        }
        recording_ = wasRecording;
        pass(head);
        st_ = std::move(exit);
        loops_.pop_back();
    }

    Loop* jumpTarget(ISymbol label) {
        for (auto it = loops_.rbegin(); it != loops_.rend(); ++it)
            if (label.empty() || (*it)->label == label) return *it;
        return nullptr;
    }

    void node(const Node& n) {
        switch (n.kind) {
        case NodeKind::BLOCK: case NodeKind::VAR_DECL: case NodeKind::EXPR_STMT: case NodeKind::RETURN_STMT:
        case NodeKind::CALLER_RETURN_STMT: case NodeKind::IF_STMT: case NodeKind::WHILE_STMT:
        case NodeKind::DO_STMT: case NodeKind::FOR_STMT: case NodeKind::RANGE_FOR_STMT:
        case NodeKind::FOREACH_STMT: case NodeKind::BREAK_STMT: case NodeKind::CONTINUE_STMT:
        case NodeKind::SWITCH_STMT: case NodeKind::WITH_STMT: case NodeKind::YIELD_STMT:
        case NodeKind::COMPTIME_IF: case NodeKind::FALLTHROUGH_STMT: case NodeKind::ASM_BLOCK:
            stmt(n);
            return;
        default:
            expr(n);
            return;
        }
    }

    void stmt(const Node& s) {
        switch (s.kind) {
        case NodeKind::BLOCK:
            statements(s.block.statements);
            break;
        case NodeKind::VAR_DECL: {
            BoolGuard guard;
            if (s.varDecl.init) condValue(*s.varDecl.init, &guard);
            declare(s);
            if (s.varDecl.isConst && s.varDecl.init && !s.varDecl.name.empty())
                scopes_.back()[s.varDecl.name].constant = foldHere(*s.varDecl.init);
            const int v = lookup(s.varDecl.name);
            if (s.varDecl.init && v >= 0 && vars_[v].isBool && st_.reachable) st_.guards[v] = std::move(guard);
            break;
        }
        case NodeKind::EXPR_STMT:
            if (s.exprStmt.expr) expr(*s.exprStmt.expr);
            break;
        case NodeKind::RETURN_STMT:
            if (s.returnStmt.value) expr(*s.returnStmt.value);
            break;
        case NodeKind::IF_STMT:
            branches(s.ifStmt.condition.get(), s.ifStmt.thenBranch.get(), s.ifStmt.elseBranch.get());
            break;
        case NodeKind::COMPTIME_IF:
            branches(nullptr, s.comptimeIf.thenBranch.get(), s.comptimeIf.elseBranch.get());
            break;
        case NodeKind::WHILE_STMT:
            loop(s, s.whileStmt.condition.get(), *s.whileStmt.body, nullptr, false, false);
            break;
        case NodeKind::DO_STMT:
            loop(s, s.doStmt.condition.get(), *s.doStmt.body, nullptr, true, false);
            break;
        case NodeKind::FOR_STMT:
            scopes_.emplace_back();
            if (s.forStmt.init) node(*s.forStmt.init);
            loop(s, s.forStmt.condition.get(), *s.forStmt.body, s.forStmt.increment.get(), false, false);
            scopes_.pop_back();
            break;
        case NodeKind::RANGE_FOR_STMT:
            if (s.rangeForStmt.start) expr(*s.rangeForStmt.start);
            if (s.rangeForStmt.end) expr(*s.rangeForStmt.end);
            scopes_.emplace_back();
            declareUntracked(s.rangeForStmt.varName);
            // A constant non-empty range is tested after its body, as a `do` loop is: no path
            // leaves it before one iteration.
            loop(s, nullptr, *s.rangeForStmt.body, nullptr, runsOnce(s), true);
            scopes_.pop_back();
            break;
        case NodeKind::FOREACH_STMT:
            if (s.forEachStmt->source) expr(*s.forEachStmt->source);
            scopes_.emplace_back();
            declareUntracked(s.forEachStmt->elementName);
            if (s.forEachStmt->hasIndex) declareUntracked(s.forEachStmt->indexName);
            loop(s, nullptr, *s.forEachStmt->body, nullptr, false, true);
            scopes_.pop_back();
            break;
        case NodeKind::BREAK_STMT:
            if (Loop* l = jumpTarget(s.breakStmt.label)) joinFlow(l->breaks, st_);
            st_.reachable = false;
            break;
        case NodeKind::CONTINUE_STMT:
            if (Loop* l = jumpTarget(s.continueStmt.label)) joinFlow(l->continues, st_);
            st_.reachable = false;
            break;
        case NodeKind::SWITCH_STMT: {
            if (s.switchStmt.expr) expr(*s.switchStmt.expr);
            const FlowState before = st_;
            FlowState after = unreachableFlow();
            FlowState fell = unreachableFlow();
            bool hasDefault = false;
            for (const CaseClause& c : s.switchStmt.cases) {
                hasDefault = hasDefault || c.isDefault;
                st_ = before;
                for (const auto& v : c.values) if (v) expr(*v);
                joinFlow(st_, fell);
                scopes_.emplace_back();
                for (const CaseBinding& b : c.bindings) declareUntracked(b.varName);
                statements(c.body);
                scopes_.pop_back();
                if (c.hasFallthrough) {
                    fell = st_;
                } else {
                    joinFlow(after, st_);
                    fell = unreachableFlow();
                }
            }
            joinFlow(after, fell);
            if (!hasDefault && !exhaustive_(s)) joinFlow(after, before);
            st_ = std::move(after);
            break;
        }
        case NodeKind::YIELD_STMT:
            if (s.yieldStmt.value) expr(*s.yieldStmt.value);
            break;
        case NodeKind::ASM_BLOCK:
            for (const AsmConstraint& c : s.asmBlock->constraints) {
                if (!c.valueExpr) continue;
                if (c.kind == AsmConstraintKind::Out) target(*c.valueExpr, Store::Value);
                else if (c.kind == AsmConstraintKind::In) expr(*c.valueExpr);
                else { escape(rootOf(*c.valueExpr)); expr(*c.valueExpr); }
            }
            break;
        default:
            s.forEachChild([&](const Node& c) { node(c); });
            break;
        }
        if (!completes_(s)) st_.reachable = false;
    }

    // ---- expressions --------------------------------------------------------------------------

    // A closure's body is its own function: a local of this one it names is captured.
    void nestedBody(const Node& body) {
        markCaptures(body);
        if (!recording_) return;
        FlowWarningWalker inner(warn_, types_, completes_, exhaustive_, constGlobal_);
        inner.run(body);
    }
    void markCaptures(const Node& n) {
        if (n.kind == NodeKind::IDENTIFIER) escape(lookup(n.identifier.name));
        n.forEachChild([&](const Node& c) { markCaptures(c); });
    }

    void expr(const Node& e) {
        switch (e.kind) {
        case NodeKind::IDENTIFIER:
            read(lookup(e.identifier.name), e);
            return;
        case NodeKind::UNARY: {
            const Node* operand = e.unary.operand.get();
            if (!operand) return;
            if (e.unary.lexeme == sym::OP_AMPERSAND) {
                escape(rootOf(*operand));
                subscripts(*operand);
                return;
            }
            if (e.unary.lexeme == sym::OP_STAR && operand->kind == NodeKind::IDENTIFIER) {
                deref(lookup(operand->identifier.name), *operand);
                return;
            }
            if (e.unary.lexeme == sym::OP_NOT && builtinOp(e.unary.resolvedOp)) { condValue(e, nullptr); return; }
            operands(e.unary.resolvedOp, {operand});
            return;
        }
        case NodeKind::BINARY: {
            const ISymbol op = e.binary.lexeme;
            const Node* l = e.binary.left.get();
            const Node* r = e.binary.right.get();
            if ((op == sym::OP_AND || op == sym::OP_OR) && builtinOp(e.binary.resolvedOp)) {
                condValue(e, nullptr);
                return;
            }
            if (sym::isAssignmentOp(op) && l && builtinOp(e.binary.resolvedOp)) {
                const bool update = sym::isCompoundAssignmentOp(op);
                const bool rebind = isRebindOp(op);
                const int v = l->kind == NodeKind::IDENTIFIER ? lookup(l->identifier.name) : -1;
                if (!update && v >= 0 && vars_[v].isBool && r) {
                    BoolGuard guard;
                    condValue(*r, &guard);
                    write(v);
                    if (st_.reachable) st_.guards[v] = std::move(guard);
                    return;
                }
                if (r) expr(*r);
                target(*l, update ? (rebind ? Store::UpdateRebind : Store::Update)
                                  : (rebind ? Store::Rebind : Store::Value));
                return;
            }
            operands(e.binary.resolvedOp, {l, r});
            return;
        }
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC: {
            const Node* operand = e.incDec.operand.get();
            if (!operand) return;
            if (!builtinOp(e.incDec.resolvedOp)) { operands(e.incDec.resolvedOp, {operand}); return; }
            target(*operand, isRebindOp(e.incDec.op) ? Store::UpdateRebind : Store::Update);
            return;
        }
        case NodeKind::CALL: {
            const CallableInfo* ci = e.call.resolvedCallable;
            const Node* callee = e.call.callee.get();
            if (callee && !(callee->kind == NodeKind::IDENTIFIER && callee->identifier.isFunctionRef)) expr(*callee);
            for (size_t i = 0; i < e.call.args.size(); ++i) {
                if (!e.call.args[i]) continue;
                const bool hasParam = ci && i + 1 < ci->signature.size();
                argument(*e.call.args[i], hasParam ? ci->signature[i + 1] : nullptr);
            }
            return;
        }
        case NodeKind::MEMBER_ACCESS: {
            const Node* object = e.memberAccess.object.get();
            if (object && object->kind == NodeKind::IDENTIFIER) {
                deref(lookup(object->identifier.name), *object);
                return;
            }
            if (object) expr(*object);
            return;
        }
        case NodeKind::INDEX: {
            const Node* array = e.index.array.get();
            if (array && array->kind == NodeKind::IDENTIFIER) deref(lookup(array->identifier.name), *array);
            else if (array) expr(*array);
            for (const auto& i : e.index.indices) if (i) expr(*i);
            return;
        }
        case NodeKind::IF_EXPR:
            condValue(e, nullptr);
            return;
        case NodeKind::BLOCK_EXPR:
            statements(e.blockExpr.statements);
            return;
        case NodeKind::LAMBDA:
            if (e.lambda.body) nestedBody(*e.lambda.body);
            return;
        case NodeKind::CLOSURE:
            if (e.closure->body) nestedBody(*e.closure->body);
            return;
        case NodeKind::COROUTINE_LITERAL:
            if (e.coroutineLiteral->body) nestedBody(*e.coroutineLiteral->body);
            return;
        // Compile time: the body runs in the interpreter, a quote is a template.
        case NodeKind::RUN_EXPR:
        case NodeKind::QUOTE_EXPR:
        case NodeKind::COMPTIME_SWITCH:
            return;
        default:
            e.forEachChild([&](const Node& c) { node(c); });
            return;
        }
    }
};

void TypeChecker::warnFlow(const Node& body) {
    if (diag.hasErrors()) return;   // a body with errors is not the program; its flow says nothing
    // A generic body is checked once per instantiation: a finding is reported once.
    FlowWarn warn = [this](const Strng& message, SourceLocation at, const char* suggestion) {
        std::string key = std::to_string(at.sourceId) + ":" + std::to_string(at.startLine) + ":" +
                          std::to_string(at.startColumn) + ":" + message.c_str();
        if (flowWarnings_.insert(std::move(key)).second) diag.warning(message, at, suggestion);
    };
    FlowWarningWalker walker(warn, types,
                             [this](const Node& s) { return canCompleteNormally(s); },
                             [this](const Node& s) { return exhaustiveSwitches_.count(&s) != 0; },
                             [this](const Node& id) -> const Node* {
                                 auto ref = constGlobalRefs_.find(&id);
                                 return ref == constGlobalRefs_.end() ? nullptr : ref->second;
                             });
    walker.run(body);
}
