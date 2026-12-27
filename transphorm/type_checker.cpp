#include <transphorm/type_checker.h>

#include <inphorm/instr_table.h>  // inline-asm mnemonic resolution + RFLAGS clobber derivation
#include <inphorm/mem_access.h>   // isMemStore: a write mask's {z} on a store
#include <inphorm/phys_reg_set.h>

#include <platphorm/flag_registry.h>      // isExactlyListed (inline-lifecycle-fn)
#include <platphorm/phorm_trace.h>        // getCurrentProcessId: per-process operator-selection trace file
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_stack_headroom (checkExpr's recursion guard)

#include <transphorm/asm_name.h>
#include <transphorm/capture_analyzer.h>
#include <transphorm/compile_context.h>
#include <transphorm/compile_timing.h>    // GraftRecord / recordGraft (measurement probe)
#include <transphorm/comptime_cond.h>      // shared #if/#assert/#switch condition evaluator
#include <transphorm/const_fold.h>         // foldConstInt (the shift-count diagnostic)
#include <transphorm/inline_debug.h>      // INLINE_DEBUG_PRINT, shared with IRGen's per-callsite price
#include <transphorm/interpreter.h>  // Forward-declared in irgen.h; RunBlockResult dtor needs complete type
#include <transphorm/ir_operand_shape.h>   // opshape per-slot Cls for asm-mnemonic disambiguation (MOVD/MOVQ)
#include <transphorm/irgen.h>      // For comptime evaluation (comptimeGen_ compiles + interprets the prefix)
#include <transphorm/lexer.h>      // measureIdentifierLength: the names in a #graft's raw text
#include <transphorm/macro_debug.h>
#include <transphorm/mem_operand.h>        // isMaskedStore: its #asm operand order
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>      // ModuleLoader, ModuleInterface (imports)
#include <transphorm/phorm_flags.h>       // kGraftTimings (per-graft comptime-cost probe)
#include <transphorm/phorm_runtime.h>     // Runtime::activeChecker_
#include <transphorm/registry_debug.h>
#include <transphorm/target_isa.h>        // targetIsa().level: #asm's AVX-512 registers need v4
#include <transphorm/type_registry.h>
#include <transphorm/use_tally.h>          // import-use: mark instantiated templates / selected operators

#include <algorithm>   // std::any_of (a borrow finding said once)
#include <array>
#include <atomic>
#include <cfloat>    // FLT_MAX (a literal's float range)
#include <chrono>    // inline-cost-timings
#include <climits>   // INT_MAX
#include <cmath>
#include <cstdint>
#include <cstdio>    // the lifecycle-debug trace of a converting constructor
#include <cstdlib>   // std::atexit (inline-stats dump), std::strtod
#include <cstring>
#include <iostream>
#include <fstream>
#include <functional>  // std::function (the recursive AST walks)
#include <mutex>     // std::once_flag / call_once (inline-stats init)
#include <optional>  // BodyContextScope held across a body check
#include <string>    // std::to_string in diagnostics
#include <string_view>   // a #graft text's words
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern Flag kInlineOutsideLoopPrice;   // phorm_flags.cpp; read only here
extern Flag kInlineCostTimings;        // phorm_flags.cpp; read only here
extern Flag kInlineCostEarlyStop;      // phorm_flags.cpp; read only here
extern Flag kInlineCostSweep;          // phorm_flags.cpp; read only here
extern Flag kInlineTransportReachable; // phorm_flags.cpp; read only here
extern Flag kInlineCostTempAddr;       // phorm_flags.cpp; read only here

// How many names deep inlineScopeConstants follows a constant made of constants (a cycle stops here).
static constexpr int kScopeConstantDepth = 16;

static Flag kWarnPointerIndex{"warn-pointer-index", FlagTier::Stable, CacheImpact::RuntimeOnly, false,
    "warn where p[i], p a pointer to a struct with an operator [], indexes what p points to rather than stepping p"};
static Flag kWarnPointerOps{"warn-pointer-ops", FlagTier::Stable, CacheImpact::RuntimeOnly, false,
    "warn where a value operator with an @ form (+ - == != < <= > >=) between two pointers works on the values they point to"};

// The pointer type to MATCH POINTER-ARITHMETIC overloads against.
//
// `++@`, `--@`, `+=@` and friends move the POINTER. The pointee's constness is
// not their business -- `*p = x` is what const forbids, and that is checked
// separately at the assignment. Matching on exact type identity would reject
// `(const T)*` outright, which would make a const container API unusable: its
// readers hand back `const T*`, and `for xs : const x` lowers to begin/end plus
// `++@` on exactly that.
//
// Callers keep the ORIGINAL type as the expression's result, so advancing a
// pointer-to-const yields a pointer-to-const rather than laundering it.
// Returns its argument unchanged when there is no pointee const to strip, so it
// can be applied unconditionally.
// Per argument slot of a call, the one parameter type every candidate overload agrees on, or
// null once two disagree: what a context-needing argument (`.{...}` etc.) is checked against
// on its only evaluation.
struct AgreedSlotTypes {
    std::vector<TypeInfo::ConstPointer> types;
    std::vector<bool> seen, diverged;
    // The generic candidates of the call's arity: an argument that takes its type from the
    // slot gets the parameter type the arguments before it deduce, when they all agree.
    std::vector<const CallableInfo*> generics;
    explicit AgreedSlotTypes(size_t n) : types(n, nullptr), seen(n, false), diverged(n, false) {}
    void absorb(TypeInfo::ConstPointer pt, size_t i) {
        if (diverged[i]) return;
        if (!seen[i]) {
            types[i] = pt;
            seen[i] = true;
        } else if (types[i] != pt) {
            diverged[i] = true;
            types[i] = nullptr;
        }
    }
    // A candidate that takes ANY type at slot i (a generic's type parameter there).
    void open(size_t i) {
        diverged[i] = true;
        types[i] = nullptr;
    }
};

// Does `t` name a template parameter -- a TYPE parameter (`T`, `Box<T>`) or a VALUE
// parameter (`int<N>`, a buffer whose length is the generic's N)? A generic's slot of
// such a type is not one concrete type: it is decided by the call. containsTypeParam
// alone misses the value case, and `g(int<N> items)` would offer the unbound `int<N>`
// (length 0) as the expected type of `g([1, 2, 3])`'s literal.
static bool dependsOnTemplateParam(TypeInfo::ConstPointer t,
                                   std::unordered_set<const TypeInfo*>& visited) {
    if (!t) return false;
    const TypeInfo* u = t->unwrap();
    if (u->kind == TypeInfo::Kind::TYPE_PARAM) return true;
    if (u->kind == TypeInfo::Kind::BUFFER && u->valueParamIndex >= 0) return true;
    if (!visited.insert(u).second) return false;   // cycle
    if (dependsOnTemplateParam(u->base, visited)) return true;
    for (auto ga : u->genericTypeArgs)
        if (dependsOnTemplateParam(ga, visited)) return true;
    for (auto ft : u->fields.types)
        if (dependsOnTemplateParam(ft, visited)) return true;
    return false;
}

static bool dependsOnTemplateParam(TypeInfo::ConstPointer t) {
    std::unordered_set<const TypeInfo*> visited;
    return dependsOnTemplateParam(t, visited);
}

static TypeInfo::ConstPointer ptrArithKey(TypeRegistry& types, TypeInfo::ConstPointer t) {
    if (!t || t->kind != TypeInfo::Kind::POINTER || !t->base) return t;
    if (!t->base->isConst()) return t;
    return types.registerPointer(t->base->unwrap());
}

// Whether an integer literal's VALUE fits an integral target of `bits`
// width. Signed targets get one unit of slack past max: `i8 x = -128;`
// is UNARY minus around literal `128` and the sign context is not
// visible at literal depth (C shares this wart: -2147483648 is formally
// -(long)2147483648). Shared by the implicit literal-adaptation
// fits-check and the explicit-cast context decision in CAST_EXPR.
static bool intLiteralFits(const char* text, unsigned bits, bool signedTarget) {
    errno = 0;
    const unsigned long long v = strtoull(text, nullptr, 0);
    unsigned long long maxv;
    if (signedTarget) {
        maxv = (bits >= 64) ? 0x7FFFFFFFFFFFFFFFULL : ((1ULL << (bits - 1)) - 1);
        maxv += 1;   // negated-boundary slack (see above)
    } else {
        maxv = (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1);
    }
    return errno != ERANGE && v <= maxv;
}

// Whether a numeric literal's VALUE is within a floating target of `bytes` width: a double
// holds every literal the lexer reads; a float only those up to FLT_MAX in magnitude.
// Rounding is not a misfit (`float y = 0.1;`) -- an infinity is, and the literal's float
// bits could not even be formed (strtof throws on it).
static bool floatLiteralFits(const char* text, size_t bytes) {
    if (bytes != sizeof(float)) return true;
    const double v = std::strtod(text, nullptr);
    return std::isfinite(v) && std::fabs(v) <= static_cast<double>(FLT_MAX);
}

// The value one arm of `c ? a : b` yields: the parser wraps each arm in a one-statement
// block. Null for any other block (an `if` expression's arm with statements of its own).
static const Node* ternaryArm(const Node* block) {
    if (!block || block->kind != NodeKind::BLOCK_EXPR || block->blockExpr.statements.size() != 1)
        return nullptr;
    const Node& s = *block->blockExpr.statements[0];
    return s.kind == NodeKind::EXPR_STMT ? s.exprStmt.expr.get() : nullptr;
}

// A literal, signed or not: `-2147483648` and `-3.0` parse as UNARY('-') over one, and are
// still the literal the size-polymorphic rule is about -- refusing one context types it at its
// default width (i64, double) where its positive spelling would adapt.
//
// So is a choice between two of them, `c ? 12.0 : 0.0`: it is one of two literals, and typing
// it at the default width beside a float (or as a float argument) refused what either literal
// alone would have taken.
static bool isLiteralish(const Node* n) {
    if (!n) return false;
    if (n->kind == NodeKind::LITERAL) return true;
    if (n->kind == NodeKind::IF_EXPR)
        return isLiteralish(ternaryArm(n->ifExpr.thenBranch.get())) &&
               isLiteralish(ternaryArm(n->ifExpr.elseBranch.get()));
    return n->kind == NodeKind::UNARY &&
           (n->unary.lexeme == sym::OP_MINUS || n->unary.lexeme == sym::OP_PLUS) &&
           n->unary.operand &&
           n->unary.operand->kind == NodeKind::LITERAL;
}

// A literal, or arithmetic over literals alone (`1.0 / 60.0`, `-0.5 * 3.0`): no value in it
// has a type of its own, so like a lone literal it can take the type expected of it.
// Every shape nests in every other: a choice between two values built from literals is one too
// (`c ? 1 + 2 : 4`). The right operand is asked first: a left-deep chain of ordinary values
// (`a + b + c + ...`) is refused at its first step instead of walked to its bottom, which the
// checker's chain reduction asks once per link.
static bool builtFromLiterals(const Node* n) {
    if (isLiteralish(n)) return true;
    if (!n) return false;
    if (n->kind == NodeKind::IF_EXPR)
        return builtFromLiterals(ternaryArm(n->ifExpr.thenBranch.get())) &&
               builtFromLiterals(ternaryArm(n->ifExpr.elseBranch.get()));
    if (n->kind == NodeKind::UNARY)
        return (n->unary.lexeme == sym::OP_MINUS || n->unary.lexeme == sym::OP_PLUS) &&
               builtFromLiterals(n->unary.operand.get());
    if (n->kind != NodeKind::BINARY) return false;
    const ISymbol op = n->binary.lexeme;
    return (op == sym::OP_PLUS || op == sym::OP_MINUS || op == sym::OP_STAR ||
            op == sym::OP_SLASH || op == sym::OP_PERCENT) &&
           builtFromLiterals(n->binary.right.get()) && builtFromLiterals(n->binary.left.get());
}

// Is a node built from literals (builtFromLiterals) all INTEGER literals (both arms, for a
// choice between two; both operands, for arithmetic over literals)?
static bool isIntegerLiteralish(TypeRegistry& types, const Node& n) {
    if (!builtFromLiterals(&n)) return false;
    if (n.kind == NodeKind::IF_EXPR)
        return isIntegerLiteralish(types, *ternaryArm(n.ifExpr.thenBranch.get())) &&
               isIntegerLiteralish(types, *ternaryArm(n.ifExpr.elseBranch.get()));
    if (n.kind == NodeKind::BINARY)
        return isIntegerLiteralish(types, *n.binary.left) && isIntegerLiteralish(types, *n.binary.right);
    if (n.kind == NodeKind::UNARY && n.unary.operand->kind != NodeKind::LITERAL)
        return isIntegerLiteralish(types, *n.unary.operand);
    const Node& lit = n.kind == NodeKind::LITERAL ? n : *n.unary.operand;
    return lit.literal.type && types.isIntegral(lit.literal.type);
}

// The type a literal operand of a binary operator takes from the OTHER operand when no
// numeric type is expected of the expression -- the size-polymorphic literal rule
// (checkExprLiteral) inside an expression, signed literals included (isLiteralish).
//
// Floating: a numeric literal takes a floating operand's type, as it would that type
// expected, when its value is within the type's range. Without it `a * 0.5 - 6.0` on a float
// would type every literal double and the whole expression with it, so `float b = a * 0.5 -
// 6.0;` would be refused as a narrowing while `float b = a * 0.5;` (the literal given float by
// the declaration) is not. Not under a comparison (`op`): `f < 0.1` answers the question about
// the real number, which the literal rounded to a float would not -- IRGen compares in single
// precision where a float literal gives the same answer (floatCompareLiteral).
//
// Integral: that operand's integral type, if it is at least int's width and holds the
// value, with C's result (unsigned + int is unsigned). Without it `k + 3` on a u32 would tie
// (u32, u32) with (int, int), every integral width converting to another of the same width
// at one step, and come out int: a signed `/`, a sum widened with its sign, a sign-extended
// index. A narrower operand keeps C's promotion to int.
static TypeInfo::ConstPointer literalOperandContext(TypeRegistry& types, const Node& litExpr,
                                                    TypeInfo::ConstPointer other, ISymbol op) {
    if (!other || !builtFromLiterals(&litExpr)) return nullptr;
    // A value built from literals takes the type each literal in it would, when they agree: a
    // choice takes it only when both arms would, and arithmetic only when both operands would
    // (`y - (360.0 - 24.0)` on a float is a float, as `y - 336.0` is).
    if (litExpr.kind == NodeKind::IF_EXPR) {
        auto a = literalOperandContext(types, *ternaryArm(litExpr.ifExpr.thenBranch.get()), other, op);
        auto b = literalOperandContext(types, *ternaryArm(litExpr.ifExpr.elseBranch.get()), other, op);
        return a && a == b ? a : nullptr;
    }
    if (litExpr.kind == NodeKind::BINARY) {
        auto a = literalOperandContext(types, *litExpr.binary.left, other, op);
        auto b = literalOperandContext(types, *litExpr.binary.right, other, op);
        return a && a == b ? a : nullptr;
    }
    if (litExpr.kind == NodeKind::UNARY && litExpr.unary.operand->kind != NodeKind::LITERAL)
        return literalOperandContext(types, *litExpr.unary.operand, other, op);
    const Node& lit = litExpr.kind == NodeKind::LITERAL ? litExpr : *litExpr.unary.operand;
    TypeInfo::ConstPointer o = other->unwrap();
    TypeInfo::ConstPointer lt = lit.literal.type;
    if (!lt) return nullptr;
    if (types.isFloatingPoint(o)) {
        if (sym::isValueComparisonOp(op) || !types.isNumeric(lt) || lt->name == sym::TYPE_CHAR ||
            lt->name == sym::TYPE_BOOL)
            return nullptr;
        return floatLiteralFits(lit.literal.value.c_str(), o->size) ? o : nullptr;
    }
    if (!types.isIntegral(lt) || !types.isIntegral(o)) return nullptr;
    // A signed literal's sign is not its value's: `k + -3` on a u32 keeps C's int.
    if (litExpr.kind != NodeKind::LITERAL) return nullptr;
    if (lt->name == sym::TYPE_CHAR || lt->name == sym::TYPE_BOOL ||
        o->name == sym::TYPE_CHAR || o->name == sym::TYPE_BOOL || o->size < 4) {
        return nullptr;
    }
    // A strict fit: intLiteralFits' signed slack (for `-128`) would make `x + 2147483648`
    // on an int wrap, where the literal is i64 and so is the sum.
    const unsigned bits = static_cast<unsigned>(o->size) * 8;
    const bool sgn = types.isSigned(o);
    if (!intLiteralFits(lit.literal.value.c_str(), sgn ? bits - 1 : bits, false)) return nullptr;
    return o;
}

// Macro kernel — comptime syntax arena thread-local (see comptime_arena.h).
// Definition lives in this TU because TypeChecker is the arena's primary
// owner and the only place that sets/clears the thread-local. Comptime
// intrinsic handlers in interpreter_intrinsics.cpp consume it.
thread_local SyntaxArena* g_comptimeSyntaxArena = nullptr;
thread_local TypeInfo::ConstPointer g_comptimeExpectedType = nullptr;
// Companions for the parse_* intrinsics -- see comptime_arena.h.
thread_local CompileContext* g_comptimeCtx = nullptr;
thread_local DiagnosticEngine* g_comptimeDiag = nullptr;
thread_local SourceLocation g_comptimeUseSite;
thread_local size_t g_comptimeUseSiteCursor = 0;
thread_local const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* g_comptimeTypeScope = nullptr;
// Decorator expansion state. See comptime_arena.h.
thread_local int g_currentDecoratee = -1;

// Process-global template store + content hash. See comptime_arena.h for
// rationale.

namespace {
inline void hashCombine(uint64_t& h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}
inline void hashISym(uint64_t& h, ISymbol s) {
    // Hash the symbol's underlying string content (NOT its per-process
    // index), so the hash is stable across processes.
    const char* p = s.c_str();
    if (!p) { hashCombine(h, 0); return; }
    while (*p) { hashCombine(h, static_cast<uint8_t>(*p)); ++p; }
    hashCombine(h, 0xDEAD);  // length delimiter
}
inline void hashI64(uint64_t& h, int64_t v) {
    hashCombine(h, static_cast<uint64_t>(v));
}

void hashRec(uint64_t& h, const Node& n);
void hashChildren(uint64_t& h, const std::vector<std::unique_ptr<Node>>& v) {
    hashCombine(h, v.size());
    for (const auto& c : v) {
        if (c) { hashCombine(h, 1); hashRec(h, *c); }
        else   { hashCombine(h, 0); }
    }
}

// CONTRACT: any TypeInfo*/CallableInfo* field this hash function
// branches on for "null vs set" MUST round-trip null-vs-set faithfully
// through ast_ser_des. Specifically, writing nullptr and writing t_void
// must produce DISTINCT pmod type-ids that the reader maps back to
// nullptr and t_void respectively. See module_format.h's TYPE_NULLPTR
// (for nullptr) and TYPE_VOID (for t_void). Adding a new nullable type
// field to the hash without the sentinel discipline silently
// creates this asymmetry -- the in-memory write-side hash diverges
// from the after-roundtrip load-side hash, and __syn_instantiate
// lookups miss.

void hashRec(uint64_t& h, const Node& n) {
    hashCombine(h, static_cast<uint64_t>(n.kind));
    switch (n.kind) {
    case NodeKind::LITERAL:
        // literal.value is an ISymbol holding the printed form ("42",
        // "3.14"); hashing the string content keeps the hash cross-
        // process stable. type is hashed via its primitive name when
        // set, since TypeInfo* pointers are per-process.
        hashISym(h, n.literal.value);
        if (n.literal.type) hashISym(h, n.literal.type->name);
        else hashCombine(h, 0);
        break;
    case NodeKind::CHAR_LITERAL:
        hashISym(h, n.charLiteral.value);
        break;
    case NodeKind::STRING_LITERAL:
        hashISym(h, n.stringLiteral.value);
        break;
    case NodeKind::NULL_LITERAL:
        break;
    case NodeKind::IDENTIFIER:
        hashISym(h, n.identifier.name);
        break;
    case NodeKind::BINARY:
        hashISym(h, n.binary.lexeme);
        if (n.binary.left)  { hashCombine(h, 1); hashRec(h, *n.binary.left); }
        else                  hashCombine(h, 0);
        if (n.binary.right) { hashCombine(h, 1); hashRec(h, *n.binary.right); }
        else                  hashCombine(h, 0);
        break;
    case NodeKind::UNARY:
        hashISym(h, n.unary.lexeme);
        if (n.unary.operand) hashRec(h, *n.unary.operand);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        hashISym(h, n.incDec.op);
        if (n.incDec.operand) hashRec(h, *n.incDec.operand);
        break;
    case NodeKind::CALL:
        if (n.call.callee) hashRec(h, *n.call.callee);
        hashChildren(h, n.call.args);
        break;
    case NodeKind::INDEX:
        if (n.index.array) hashRec(h, *n.index.array);
        hashChildren(h, n.index.indices);
        break;
    case NodeKind::MEMBER_ACCESS:
        hashISym(h, n.memberAccess.member);
        if (n.memberAccess.object) hashRec(h, *n.memberAccess.object);
        break;
    case NodeKind::CAST_EXPR:
        if (n.castExpr.targetType) hashISym(h, n.castExpr.targetType->name);
        else hashCombine(h, 0);
        if (n.castExpr.operand) hashRec(h, *n.castExpr.operand);
        break;
    case NodeKind::IF_EXPR:
        if (n.ifExpr.condition)  hashRec(h, *n.ifExpr.condition);
        if (n.ifExpr.thenBranch) hashRec(h, *n.ifExpr.thenBranch);
        if (n.ifExpr.elseBranch) hashRec(h, *n.ifExpr.elseBranch);
        break;
    case NodeKind::BLOCK_EXPR:
        hashChildren(h, n.blockExpr.statements);
        break;
    case NodeKind::BLOCK:
        hashChildren(h, n.block.statements);
        break;
    case NodeKind::EXPR_STMT:
        if (n.exprStmt.expr) hashRec(h, *n.exprStmt.expr);
        break;
    case NodeKind::VAR_DECL:
        hashISym(h, n.varDecl.name);
        if (n.varDecl.typeInfo) hashISym(h, n.varDecl.typeInfo->name);
        else hashCombine(h, 0);
        if (n.varDecl.init) hashRec(h, *n.varDecl.init);
        if (n.varDecl.nameExpr) hashRec(h, *n.varDecl.nameExpr);
        if (n.varDecl.typeExpr) hashRec(h, *n.varDecl.typeExpr);
        break;
    case NodeKind::RETURN_STMT:
        if (n.returnStmt.value) hashRec(h, *n.returnStmt.value);
        break;
    // The MODE is part of the hole: `$x` splices a Syntax as-is while `#x` parses a
    // string fill, so `{ $d; $f; }` and `{ $d; #f; }` are different templates. With
    // slot alone they would hash equal and first-wins TemplateStore would hand one the other.
    case NodeKind::SPLICE_EXPR:
        hashI64(h, n.spliceExpr.slot);
        hashCombine(h, static_cast<uint64_t>(n.spliceExpr.mode));
        if (n.spliceExpr.expr) hashRec(h, *n.spliceExpr.expr);
        break;
    case NodeKind::SPLICE_LIST_EXPR:
        hashI64(h, n.spliceListExpr.slot);
        hashCombine(h, static_cast<uint64_t>(n.spliceListExpr.mode));
        if (n.spliceListExpr.expr) hashRec(h, *n.spliceListExpr.expr);
        break;
    case NodeKind::STRUCT_LITERAL:
        hashISym(h, n.structLiteral.typeName);
        hashChildren(h, n.structLiteral.fieldValues);
        break;
    case NodeKind::BUFFER_LITERAL:
        hashChildren(h, n.bufferLiteral.elements);
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        hashISym(h, n.enumVariantExpr.enumName);
        hashISym(h, n.enumVariantExpr.variantName);
        if (n.enumVariantExpr.payload) hashRec(h, *n.enumVariantExpr.payload);
        break;
    case NodeKind::IF_STMT:
        if (n.ifStmt.condition)  hashRec(h, *n.ifStmt.condition);
        if (n.ifStmt.thenBranch) hashRec(h, *n.ifStmt.thenBranch);
        if (n.ifStmt.elseBranch) hashRec(h, *n.ifStmt.elseBranch);
        break;
    case NodeKind::WHILE_STMT:
        if (n.whileStmt.condition) hashRec(h, *n.whileStmt.condition);
        if (n.whileStmt.body)      hashRec(h, *n.whileStmt.body);
        break;
    case NodeKind::TYPE_REF:
        // Hash by type name so the value survives a stripTypeInfo +
        // serialize/deserialize round-trip — TypeInfo* itself is
        // per-process. Matches CAST_EXPR's targetType handling above.
        if (n.typeRef.type) hashISym(h, n.typeRef.type->name);
        else hashCombine(h, 0);
        break;
    case NodeKind::FIELD_DECL:
        hashISym(h, n.fieldDecl.name);
        if (n.fieldDecl.typeInfo) hashISym(h, n.fieldDecl.typeInfo->name);
        else hashCombine(h, 0);
        if (n.fieldDecl.nameExpr) hashRec(h, *n.fieldDecl.nameExpr);
        if (n.fieldDecl.typeExpr) hashRec(h, *n.fieldDecl.typeExpr);
        break;
    case NodeKind::TYPE_APPLY:
        hashISym(h, n.typeApply.templateName);
        for (const auto& a : n.typeApply.typeArgs) {
            if (a) hashRec(h, *a);
        }
        break;
    case NodeKind::FUNCTION_DECL:
        // Without this, every `quote { function ... }` body collides on
        // NodeKind alone (default: break), and the first-registered
        // template wins TemplateStore lookups — breaking chained / multi-
        // decorator scenarios where two distinct quote bodies happen to
        // be FUNCTION_DECLs. Hash name + signature shape + body so the
        // hash actually distinguishes them.
        hashISym(h, n.functionDecl.name);
        if (n.functionDecl.type) hashISym(h, n.functionDecl.type->name);
        else hashCombine(h, 0);
        for (auto pn : n.functionDecl.paramNames) hashISym(h, pn);
        for (auto tp : n.functionDecl.typeParams) hashISym(h, tp);
        for (auto vp : n.functionDecl.valueParams) hashISym(h, vp);
        if (n.functionDecl.nameExpr) hashRec(h, *n.functionDecl.nameExpr);
        if (n.functionDecl.body) hashRec(h, *n.functionDecl.body);
        break;
    case NodeKind::STRUCT_DECL:
        // Hash struct name + the per-field AST nodes. FIELD_DECL's own
        // hash covers name + type + nameExpr (SPLICE_EXPR slot). Both
        // in-process and pmod-deserialized sides carry fieldDecls
        // (STRUCT_DECL serialization round-trips them), so the hash is
        // origin-independent. nameExpr (struct-name splice)
        // also contributes.
        hashISym(h, n.structDecl.name);
        if (n.structDecl.nameExpr) hashRec(h, *n.structDecl.nameExpr);
        for (const auto& fd : n.structDecl.fieldDecls) {
            if (fd) hashRec(h, *fd);
        }
        break;
    case NodeKind::ENUM_DECL:
        // As for FUNCTION_DECL and STRUCT_DECL above: with no case here, EVERY
        // `quote { enum ... }` body collapses to the NodeKind-only hash, they
        // all collide in TemplateStore, and the first one registered wins every
        // later lookup -- a second generated enum comes back carrying the FIRST
        // one's variants and reports "Unknown variant" at the use site.
        hashISym(h, n.enumDecl.name);
        if (n.enumDecl.tagType) hashISym(h, n.enumDecl.tagType->name);
        else hashCombine(h, 0);
        for (auto tp : n.enumDecl.typeParams) hashISym(h, tp);
        for (const auto& v : n.enumDecl.variants) {
            hashISym(h, v.name);
            // Payload by NAME, not pointer, for the same reason TYPE_REF and
            // FIELD_DECL do: TypeInfo* is per-process and the hash has to
            // survive a strip + pmod round-trip.
            if (v.payloadType) hashISym(h, v.payloadType->name);
            else hashCombine(h, 0);
        }
        break;
    default:
        break;  // leaves & uncovered kinds collapse to NodeKind-only hash
    }
}
}  // namespace

uint64_t astHash(const Node& n) {
    uint64_t h = 0xCBF29CE484222325ULL;  // FNV-1a offset basis
    hashRec(h, n);
    return h;
}

TemplateStore& TemplateStore::global() {
    static TemplateStore instance;
    return instance;
}

uint64_t TemplateStore::registerTemplate(const Node& body) {
    // Strip first, hash after. The stored body is stripped (so the
    // load-side re-registration hashes a stripped body too); if we
    // hashed the UNSTRIPPED body here, write-side and load-side hashes
    // would diverge whenever stripping affects any hashed field
    // (CALL.isConstructorCall flips false, CALL.constructedType nulls,
    // etc. — and astHash transitively walks children, so unrelated
    // upstream fields cascade in). With strip-first, the hash matches
    // the cross-process load.
    auto cloned = body.clone();
    cloned->stripTypeInfo();
    uint64_t hash = astHash(*cloned);
    // Guard the shared map: parallel-compile workers register and look up concurrently. The
    // encode runs outside the lock, on a hash not stored yet; two workers encoding the same
    // body write the same bytes, and the first to store them wins.
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (templates_.count(hash)) return hash;
    }
    Stored stored;
    stored.image = std::make_shared<const std::vector<uint8_t>>(encodeQuoteImage(*cloned));
    stored.sourceId = cloned->sourceId;
    std::lock_guard<std::mutex> lk(mutex_);
    templates_.emplace(hash, std::move(stored));
    return hash;
}

const Node* TemplateStore::lookup(uint64_t hash, CompileContext& ctx) const {
    std::lock_guard<std::mutex> ctxLk(ctx.quoteBodiesMutex);
    auto mine = ctx.quoteBodies.find(hash);
    if (mine != ctx.quoteBodies.end()) return mine->second.get();
    Stored stored;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = templates_.find(hash);
        if (it == templates_.end()) return nullptr;
        stored = it->second;
    }
    std::unique_ptr<Node> body = decodeQuoteImage(*stored.image, stored.sourceId, ctx);
    const Node* decoded = body.get();
    ctx.quoteBodies.emplace(hash, std::move(body));
    return decoded;
}

TypeChecker::TypeChecker(Runtime& owner, CompileContext& c, DiagnosticEngine& d)
    : owner_(owner), ctx(c), callables(c.callables), types(c.types), diag(d) {
    scopes.emplace_back();  // global scope
    // Also install it here, for any path that type-checks without having parsed
    // through our own Parser (the parser is the usual installer -- see
    // installComptimeFolder). Same one implementation either way.
    types.installComptimeFolder(ctx, diag);
}

// Out-of-line so the unique_ptr<IRGen>/<IR> comptime-context members are
// destroyed where IRGen/IR are complete types. Also the backstop for error paths
// that bail before checkWithExpansion's finalizeComptimeEvals() runs: null the
// comptime-only ci->function links before the comptime IR frees. Idempotent.
TypeChecker::~TypeChecker() { finalizeComptimeEvals(); }

const TypeChecker::Scope& TypeChecker::currentScope() const { return scopes.back(); }

TypeChecker::Scope& TypeChecker::currentScope() { return scopes.back(); }

void TypeChecker::enterScope() { scopes.emplace_back(); }

// The scope a body transported from ANOTHER UNIT is checked in: a generic
// specialization or an inline body, re-checked at the site that instantiated it.
// See Scope::barrier for what it closes and why the sites can afford it.
void TypeChecker::enterTransportedScope() {
    scopes.emplace_back();
    scopes.back().barrier = true;
}

void TypeChecker::leaveScope() { scopes.pop_back(); }

// The modules a type argument brings into a generic body's view (argument-dependent lookup,
// as C++ associates namespaces): its own module, and those of what it is built from -- its
// pointee or element, its generic type arguments, and a callable's parameter and return
// types. Not its fields, and not its module's imports. NO_MODULE counts: a script's type
// brings the script's operators.
// Each type visited goes to `types` too.
static void addAssociatedModules(TypeInfo::ConstPointer t, std::unordered_set<ISymbol>& out,
                                 std::vector<TypeInfo::ConstPointer>& types) {
    if (!t) return;
    t = t->unwrap();
    out.insert(t->module);
    types.push_back(t);
    if (t->base) addAssociatedModules(t->base, out, types);
    for (auto arg : t->genericTypeArgs) addAssociatedModules(arg, out, types);
    if (t->isFunctionPtr() || t->isLambda() || t->isClosure())
        for (auto f : t->fields.types) addAssociatedModules(f, out, types);
}

void rewriteStructCasts(Node& node);   // a specialization's `T(x)` over a struct T: its ctor

// Checks a TRANSPORTED body (an inline, a specialization) as the module it was written in:
// its names -- that module's private helpers included -- mean what they mean there, not
// what the instantiating unit can see. A specialization's type
// arguments (`typeArgs`) add their associated modules, whose exports only it can also see,
// and its type parameters (`typeParams`, the template's names in order) are what a macro's
// text inside the body may name. Restores on scope exit.
struct CheckedAsModule {
    TypeChecker& checker;
    ISymbol saved;
    CheckedAsModule(TypeChecker& tc, ISymbol module,
                    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* typeArgs,
                    const std::vector<ISymbol>* typeParams)
        : checker(tc), saved(tc.currentModuleName_) {
        if (!module.empty()) checker.currentModuleName_ = module;
        std::unique_ptr<VisibleSet> withArgs;
        if (typeArgs && !typeArgs->empty()) {
            withArgs = std::make_unique<VisibleSet>(checker.ctx.visibleModules(checker.currentModuleName_));
            std::vector<TypeInfo::ConstPointer> types;
            for (const auto& [param, type] : *typeArgs) addAssociatedModules(type, withArgs->modules, types);
            // A struct or enum its module did not export -- the module being compiled, or an
            // import whose private type arrived in a body it carries (an inline): its private
            // functions (a generated `json_read`, an `==`) are what operate on it. Only its
            // own module's code can have brought it here.
            for (auto t : types) {
                if (t->module.empty() || !(t->isStruct() || t->isEnum())) continue;
                const bool ownPrivate = t->module == checker.unitModule_ && !checker.isExported(t->name);
                if (ownPrivate || checker.callables.types().isPrivateType(t))
                    withArgs->openPrivates.insert(t->module);
            }
        }
        checker.transportedVisible_.push_back(std::move(withArgs));
        // Each source name to its argument. Bindings carry the positional `$i` always and the
        // source name only when the arguments were written out, so look up both.
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> scope;
        for (size_t i = 0; typeParams && i < typeParams->size(); ++i) {
            const ISymbol name = (*typeParams)[i];
            if (!typeArgs)
                throw std::logic_error("CheckedAsModule: type parameters without type arguments");
            auto it = typeArgs->find(name);
            if (it == typeArgs->end()) it = typeArgs->find(checker.callables.types().getTypeParam(i)->name);
            if (it == typeArgs->end())
                throw std::logic_error(std::string("CheckedAsModule: type parameter '") + name.c_str() +
                                       "' of a specialization has no argument");
            scope[name] = it->second;
        }
        checker.transportedTypeScope_.push_back(std::move(scope));
    }
    ~CheckedAsModule() {
        checker.transportedTypeScope_.pop_back();
        checker.transportedVisible_.pop_back();
        checker.currentModuleName_ = saved;
    }
};

// Records `stmt` as the instantiation site for the statement's duration, unless it belongs
// to a transported body: a specialization minted in there was still asked for by the
// user statement that led to it.
struct UserSiteScope {
    TypeRegistry& types;
    SourceLocation saved;
    UserSiteScope(TypeChecker& tc, const Node& stmt)
        : types(tc.callables.types()), saved(types.instantiationSite) {
        if (tc.transportedVisible_.empty()) types.instantiationSite = stmt.getLocation();
    }
    ~UserSiteScope() { types.instantiationSite = saved; }
};

// After checking a specialization's body: if that raised errors, say which user line
// asked for the specialization, since the errors themselves point into its module.
static void noteInstantiation(DiagnosticEngine& diag, size_t errorsBefore, const Node& decl,
                              const SourceLocation& site) {
    if (diag.numErrors() == errorsBefore) return;
    std::string what = std::string(decl.functionDecl.name.c_str()) +
                       CallableRegistry::renderSignature(decl.functionDecl.type->fields.types);
    diag.note(Strng("in the instantiation of '") + what.c_str() + "', required here", site, "");
}

// =============================================================================
// Module System Implementation
// =============================================================================

void TypeChecker::setModuleName(ISymbol name) {
    currentModuleName_ = name;
    unitModule_ = name;
}

bool TypeChecker::isExported(ISymbol name) const {
    return exports_.callables.count(name) > 0 ||
           exports_.structs.count(name) > 0 ||
           exports_.enums.count(name) > 0 ||
           exports_.actors.count(name) > 0 ||
           exports_.globals.count(name) > 0;
}

bool TypeChecker::declaredToImporters(ISymbol name) const {
    if (isExported(name) || transportedMentions_.count(name) > 0) return true;
    for (const CallableInfo* ci : callables.getOverloads(name))
        if (operatesOnPrivateType(ci)) return true;
    return false;
}

bool TypeChecker::operatesOnPrivateType(const CallableInfo* ci) const {
    if (!ci || ci->module.empty() || ci->module != unitModule_ || ci->instantiation) return false;
    // A CONSTRUCTOR of a private type counts by the type it builds: a carried body holding
    // the type can construct it through a converting initializer (`PState st = opts;`), which
    // names no function, so no walk of the body's calls would find and declare it.
    const size_t first = CallableRegistry::classifyAsCtor(ci->name, ci->signature) ? 0 : 1;
    for (size_t i = first; i < ci->signature.size(); ++i) {
        TypeInfo::ConstPointer t = ci->signature[i];
        while (t && (t->isPointer() || t->isConst()) && t->base) t = t->base;
        if (t) t = t->unwrap();
        if (t && (t->isStruct() || t->isEnum()) && t->module == unitModule_ && !isExported(t->name))
            return true;
    }
    return false;
}

// Every identifier in a #graft's raw string argument. The handler that expands it (a backtick
// literal's, a regex's) runs only when the body is checked, which for a generic is at its
// instantiation in the importer, so its calls are not nodes yet; each identifier-shaped word of
// the text stands in for them, whatever the handler's syntax.
static void collectTextMentions(ISymbol text, std::unordered_set<ISymbol>& out) {
    const std::string_view s(text.c_str(), text.size());
    for (size_t i = 0; i < s.size();) {
        const size_t len = Lexer::measureIdentifierLength(s.substr(i));
        if (len == 0) { ++i; continue; }
        out.insert(ISymbol::intern(s.data() + i, len));
        i += len;
    }
}

// The names a raw (unchecked) generic body could resolve to a function: what a call or a
// function value names, a UFCS member, an operator's lexeme, a word of a #graft's raw text. A
// name that is not a function costs nothing -- only a function of this module by that name is
// declared.
static void collectMentions(const Node& node, std::unordered_set<ISymbol>& out, bool inGraft) {
    switch (node.kind) {
        case NodeKind::IDENTIFIER:     out.insert(node.identifier.name); break;
        case NodeKind::MEMBER_ACCESS:  out.insert(node.memberAccess.member); break;
        case NodeKind::BINARY:         out.insert(node.binary.lexeme); break;
        case NodeKind::UNARY:          out.insert(node.unary.lexeme); break;
        case NodeKind::STRING_LITERAL: if (inGraft) collectTextMentions(node.stringLiteral.value, out); break;
        case NodeKind::GRAFT_DIRECTIVE: inGraft = true; break;
        default: break;
    }
    node.forEachChild([&](const Node& child) { collectMentions(child, out, inGraft); });
}

bool TypeChecker::loadModule(ISymbol modulePath, ISymbol alias) {
    PMOD_LOG("TypeChecker::loadModule: path='" << modulePath.c_str()
             << "' alias='" << (alias.empty() ? "(none)" : alias.c_str()) << "'");
    // Check if already imported
    ISymbol lookupKey = alias.empty() ? modulePath : alias;
    if (importedModules_.count(lookupKey) > 0) {
        return true; // Already loaded
    }
    // Already imported under ANOTHER name (its own, or an alias): its symbols are declared,
    // under the module's name, so only this name is recorded.
    const bool importedUnderAnotherName = std::any_of(
        importedModules_.begin(), importedModules_.end(),
        [&](const auto& entry) { return entry.second.originalName == modulePath; });
    if (importedUnderAnotherName) {
        importedModules_[lookupKey] = ImportedModule{modulePath, lookupKey};
        return true;
    }

    // Resolve the dependency. A dep is compiled + PUBLISHED in the store before this consumer's
    // typecheck (DAG readiness), so importDependency resolves it by qualifier from the store -- even
    // on a cold compile, where pmods are written only as this run's OUTPUT and no dep pmod is on disk
    // yet. findModule is consulted only for the ImportedModule metadata's disk path (below); the
    // resolve itself needs no path.
    const ModuleInterface* iface;
    {
        compile_timing::RegScope _r(compile_timing::RegPhase::ImpConsume);
        // The MODULE, not the alias: the store knows modules by name, and `lookupKey` is the
        // alias when one is given (`import math as m` asked the store for `m`).
        iface = ModuleLoader::importDependency(modulePath, ctx);     // per-consumer cached (pre-load hit)
    }
    if (!iface) {
        diag.error(Strng("Cannot find module '") + modulePath.c_str() + "'", SourceLocation(), "");
        return false;
    }


    // Register the imported symbols (functions, operators, globals)
    {
        compile_timing::RegScope _r(compile_timing::RegPhase::ImpRegister);
        registerImportedSymbols(*iface, modulePath);
    }

    // Load transitive dependencies so their symbols are available when
    // re-checking init nodes that reference cross-module globals.
    for (const auto& dep : iface->dependencies) {
        if (importedModules_.count(dep.name) == 0) {
            loadModule(dep.name, ISymbol());
        }
    }

    // Type-check module global init nodes so the importing context specializes
    // any std generics they need (e.g., reserve/push for array literals in
    // generateInitFunction). Without this, findExactMatch fails because the
    // generic was never specialized for the concrete element type.
    compile_timing::RegScope _rgi(compile_timing::RegPhase::ImpGlobalInit);
    if (ModuleLoader::ensureGlobalData(modulePath, ctx)) {
        if (const auto* gdata = ModuleLoader::getGlobalData(modulePath)) {
            for (const auto& gv : gdata->variables) {
                if (gv.initNode) {
                    auto initType = checkExpr(*gv.initNode, gv.type);
                    // Ensure a converting ctor (incl. value-param ctors like
                    // Array<int>(int<3>) for `int[] g = [1,2,3]`) is specialized
                    // WITH A BODY in the importing program. A bodyless stub may
                    // have been pre-registered from the module's
                    // internalFunctions (collectInternals filters the
                    // cross-module specialization's body) — findConvertingCtor
                    // alone would just return that stub via findConstructor and
                    // never regenerate it, so drive trySpecializeGeneric
                    // directly (finalizeSpecialization reuses the stub + queues
                    // its body). findConvertingCtor then does the buffer-literal
                    // element re-check for codegen.
                    if (initType && gv.type && initType != gv.type) {
                        // Drive trySpecializeGeneric directly to force the
                        // converting ctor's BODY to exist. A bodyless stub may
                        // have been pre-registered from the module's
                        // internalFunctions (collectInternals filters the
                        // cross-module specialization's body); findConvertingCtor
                        // alone would just return that stub via findConstructor.
                        // The module-deserialized gv.type has empty
                        // genericTypeArgs, so don't gate on that — extract the
                        // base name and let findAllGenerics decide (a no-op for
                        // non-generic bases like string). finalizeSpecialization
                        // reuses the stub and queues its body.
                        ISymbol baseName = CallableRegistry::extractBaseTypeName(gv.type);
                        trySpecializeGeneric(baseName, {initType}, gv.type);
                        // findConvertingCtor then runs the buffer-literal element
                        // re-check so IRGen materialises the literal correctly.
                        findConvertingCtor(gv.type, initType, gv.initNode.get());
                    }
                }
            }
        }
    }

    // Store the imported module metadata (dedup key + alias for member-access resolution)
    ImportedModule imported;
    imported.originalName = modulePath;
    imported.alias = lookupKey;
    importedModules_[lookupKey] = std::move(imported);
    MACRO_LOG("qualdbg: import-registered alias='%s' original='%s' (importedModules_ now %zu)",
              lookupKey.c_str(), modulePath.c_str(), importedModules_.size());
    return true;
}

void TypeChecker::registerImportedSymbols(const ModuleInterface& iface, ISymbol prefix) {
    PMOD_LOG("TypeChecker::registerImportedSymbols: prefix='" << prefix.c_str()
             << "' functions=" << iface.functions.size()
             << " globals=" << iface.globals.size()
             << " structs=" << iface.structs.size()
             << " deps=" << iface.dependencies.size());

    // Helper to create qualified interned name: module.name
    auto makeQualified = [&prefix](ISymbol name) -> ISymbol {
        std::string temp = std::string(prefix.c_str()) + "." + name.c_str();
        return ISymbol::intern(temp);
    };


    // Register imported functions with UNQUALIFIED name + module key in impls.
    // This allows direct calls like len(s) instead of requiring String.len(s).
    // If the same name+signature exists in multiple modules, the CallableInfo
    // will have multiple impls and unqualified calls will be rejected as ambiguous.
    for (size_t fi = 0; fi < iface.functions.size(); ++fi) {
        const auto& func = iface.functions[fi];
        // Re-find the callable that ModuleLoader::applyImportedFunctionRegistrations already
        // registered (importDependency runs before this). Symbol registration lives in the loader;
        // here we only prime the generic-spec cache (below). A module-qualified function used as a
        // VALUE (`string.len` as a function pointer) is resolved lazily at the member-access site
        // (checkExprMemberAccessNode), not eagerly declared here -- building a function_ptr
        // type for every imported function up front was ~half the import cost. For generic
        // specializations the impl key uses the generic's source module.
        ISymbol regModule = func.sourceModule.empty() ? prefix : func.sourceModule;
        CallableInfo* callable = callables.get(func.mangledName, regModule);

        // If this function is a specialization of a generic template from the same module,
        // populate THAT template's specialization cache so trySpecializeGeneric finds it
        // instead of creating a duplicate. The template is the one whose signature, its type
        // parameters bound, IS this function's. Deduction alone does not say so: it ignores a
        // top-level const, so `[]@const Array<V>` deduces T=V against the mutable
        // `[](Array<T>, size_t)` as well, and cached there it answered that template's calls
        // with a `const V*`.
        if (callable) {
            std::vector<TypeInfo::ConstPointer> argTypes;
            for (size_t i = 1; i < callable->signature.size(); ++i) {
                if (callable->signature[i] && callable->signature[i]->name != sym::TYPE_VOID)
                    argTypes.push_back(callable->signature[i]);
            }
            const auto savedValueParams = valueParamBindings_;
            for (auto* generic : callables.genericsOwnedBy(func.name, regModule)) {
                if (!generic->genericAst || generic->signature.size() != callable->signature.size()) continue;
                valueParamBindings_.clear();
                std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
                if (!inferTypeParams(generic->signature, argTypes, bindings)) continue;
                bool produces = true;
                for (size_t i = 0; i < generic->signature.size() && produces; ++i)
                    produces = types.substituteType(generic->signature[i], bindings, generic->module,
                                                    &valueParamBindings_) == callable->signature[i];
                if (!produces) continue;
                const auto& typeParamNames = generic->genericAst->functionDecl.typeParams;
                std::vector<TypeInfo::ConstPointer> concreteTypes;
                for (size_t pi = 0; pi < typeParamNames.size(); pi++) {
                    auto it = bindings.find(callables.types().getTypeParam(pi)->name);
                    if (it == bindings.end()) break;
                    concreteTypes.push_back(it->second);
                }
                if (concreteTypes.size() != typeParamNames.size()) continue;
                generic->specializations[specializationKey(generic->genericAst, concreteTypes)] = callable;
                break;
            }
            valueParamBindings_ = savedValueParams;
        }

        // Track which modules define this unqualified function name. A private declaration
        // is named only by its own module's code, never through the import.
        if (!(func.flags & FN_PRIVATE)) importedFunctionModules_[func.name].insert(prefix);
    }

    // Imported structs/enums are already in the (global) type registry; there is no per-consumer
    // qualified-alias registration to do.

    // Register imported actors. The module reader (via TEK_ACTOR resolution)
    // already registered the actor type with its message type; this loop is
    // just module-qualified renaming, so messageType=nullptr — the existing
    // entry's message type isn't disturbed.
    for (const auto& actor : iface.actors) {
        ISymbol qualifiedName = makeQualified(actor.name);
        callables.types().registerActor(qualifiedName, iface.name, nullptr);   // visible where it is imported
    }

    // Register imported globals (includes constants with isConst=true)
    // Declare both qualified (e.g. string.strlen) and unqualified (strlen) names,
    // matching how functions are registered with unqualified names.
    for (const auto& global : iface.globals) {
        ISymbol qualifiedName = makeQualified(global.name);
        const TypeInfo::ConstPointer type = globalUseType(global.type, global.isConst);
        declare(qualifiedName, type);
        declare(global.name, type);
        importedGlobals_[qualifiedName].push_back({prefix, type});
        importedGlobals_[global.name].push_back({prefix, type});
    }

    // Register extern function declarations from the module
    // These are needed so module global initializers can resolve externInitName
    // for function pointer globals (e.g., math.sin = _c_sin from msvcrt.dll)
    for (const auto& dll : iface.externDlls) {
        for (const auto& fn : dll.functions) {
            // Build signature: [returnType, param1, param2, ...]
            TypeInfo::Signature sig;
            sig.push_back(fn.returnType);
            for (auto pt : fn.paramTypes) sig.push_back(pt);
            callables.types().closeNullarySignature(sig);

            // Build function pointer type for the callable
            auto funcType = callables.types().registerFunctionPointer(sig);

            if (kPmodDebug) {
                std::string probe;
                probe += fn.returnType ? fn.returnType->name.c_str() : "<null>";
                probe += " <-";
                for (auto pt : fn.paramTypes) {
                    probe += " ";
                    probe += pt ? pt->name.c_str() : "<null>";
                }
                PMOD_LOG("  externImport: alias='" << fn.alias.c_str()
                         << "' dll='" << dll.dllPath.c_str() << "' sig=" << probe);
            }
            // Register with CallableRegistry (creates ExternFuncInfo internally)
            CallableInfo* ci = callables.registerExtern(fn.alias, fn.symbol, std::move(sig), funcType,
                                                        dll.dllPath, fn.isVariadic, iface.name);
            if (fn.exported) addModuleOnce(ci->exportedBy, iface.name);
        }
    }

    // Register imported operator syntax (#operator directives) — must come before
    // operator overload registration so fixity detection can find the syntax entries.
    // Identity (sourceModule, declSequenceIndex) is preserved from the .pmod so
    // transitive re-imports of the same #operator decl dedup as Idempotent.
    for (const auto& opsyn : iface.operatorSyntax) {
        auto regStatus = callables.registerDynamicOperator(
            opsyn.lexeme, opsyn.fixity, opsyn.precedence, opsyn.assoc,
            opsyn.sourceModule, opsyn.declSequenceIndex);
        if (regStatus.result == CallableRegistry::RegisterOpResult::Conflict) {
            std::string here = opsyn.sourceModule.empty() ? "(script)" : opsyn.sourceModule.c_str();
            std::string prior = regStatus.existingSourceModule.empty()
                ? "(language built-in)"
                : regStatus.existingSourceModule.c_str();
            diag.error(Strng("Imported #operator '") + opsyn.lexeme.c_str() +
                       "' conflicts with an existing registration: imported from " + here.c_str() +
                       " (decl #" + std::to_string(opsyn.declSequenceIndex).c_str() +
                       "), conflicts with " + prior.c_str() +
                       " (decl #" + std::to_string(regStatus.existingDeclSequenceIndex).c_str() + ")",
                       SourceLocation(), "");
        }
    }

    // Register imported sigil literals (#literal directives). Same identity
    // model as #operator above: silent re-import dedup, real conflicts
    // surface here with a user-facing diagnostic.
    for (const auto& sigil : iface.literalSigils) {
        auto regStatus = callables.registerLiteral(
            sigil.prefix, sigil.open, sigil.close, sigil.handlerName,
            sigil.sourceModule, sigil.declSequenceIndex);
        using RL = CallableRegistry::RegisterLiteralResult;
        if (regStatus.result == RL::Conflict) {
            std::string here = sigil.sourceModule.empty() ? "(script)" : sigil.sourceModule.c_str();
            std::string prior = regStatus.existingSourceModule.empty()
                ? "(language built-in)"
                : regStatus.existingSourceModule.c_str();
            std::string sigilStr = "'";
            if (!sigil.prefix.empty()) sigilStr += sigil.prefix.c_str();
            sigilStr += sigil.open;
            sigilStr += sigil.close;
            sigilStr += "'";
            diag.error(Strng("Imported #literal ") + sigilStr.c_str() +
                       " conflicts with an existing registration: imported from " + here.c_str() +
                       " (decl #" + std::to_string(sigil.declSequenceIndex).c_str() +
                       "), conflicts with " + prior.c_str() +
                       " (decl #" + std::to_string(regStatus.existingDeclSequenceIndex).c_str() + ")",
                       SourceLocation(), "");
        }
    }

    // Register imported user-defined traits (#trait directives)
    for (const auto& traitName : iface.traits) {
        callables.types().registerTrait(traitName);
    }

    // Register imported generic type aliases
    for (const auto& alias : iface.genericTypeAliases) {
        callables.types().registerGenericTypeAlias(alias, iface.name);
    }

    // Operators are stored in iface.functions with the FN_OPERATOR flag
    // and handled by the function loop above.
}

void TypeChecker::checkImportDecl(const Node& import) {
    const auto& decl = import.importDecl;

    if (!loadModule(decl.modulePath, decl.alias)) {
        // Error already reported by loadModule
        return;
    }
}

void TypeChecker::checkExportDecl(Node& exportNode) {
    auto& decl = exportNode.exportDecl;
    if (!decl.declaration) {
        diag.error("Export declaration has no inner declaration", exportNode.getLocation(), "");
        return;
    }

    Node& inner = *decl.declaration;
    if (!recordExport(inner)) {
        diag.error("Cannot export this declaration type", inner.getLocation(), "");
        return;
    }

    // Type-check the inner declaration
    checkStmt(inner);
    checkExportNamesOnlyExported(inner);
}

// A type an exported declaration names is part of the module's interface: Phorm has no
// per-field visibility, so an importer can read, copy and destroy it, which needs its layout and
// its lifecycle functions. A module-defined struct or enum reached that way must itself be
// exported -- otherwise it is hidden in name only, and its lifecycle functions are missing from
// the interface an importer compiles against. Walks what a signature can spell: pointer / const
// bases, generic arguments, function-pointer signatures. A type parameter is not a type.
void TypeChecker::checkExportNamesOnlyExported(const Node& inner) {
    if (currentModuleName_.empty()) return;   // a script has no importers
    std::vector<TypeInfo::ConstPointer> roots;
    const char* kind = nullptr;
    ISymbol declName;
    switch (inner.kind) {
        case NodeKind::FUNCTION_DECL:
            kind = "function"; declName = inner.functionDecl.name;
            if (inner.functionDecl.type)
                for (auto t : inner.functionDecl.type->fields.types) roots.push_back(t);
            break;
        case NodeKind::STRUCT_DECL:
            kind = "struct"; declName = inner.structDecl.name;
            for (const auto& fd : inner.structDecl.fieldDecls)
                if (fd && fd->kind == NodeKind::FIELD_DECL) roots.push_back(fd->fieldDecl.typeInfo);
            break;
        case NodeKind::ENUM_DECL:
            kind = "enum"; declName = inner.enumDecl.name;
            for (const auto& v : inner.enumDecl.variants) roots.push_back(v.payloadType);
            break;
        case NodeKind::GLOBAL_VAR_DECL:
            kind = "global"; declName = inner.globalVarDecl.name;
            roots.push_back(inner.globalVarDecl.typeInfo);
            break;
        default:
            return;
    }
    std::unordered_set<const TypeInfo*> seen;
    std::vector<TypeInfo::ConstPointer> work(roots.begin(), roots.end());
    while (!work.empty()) {
        TypeInfo::ConstPointer t = work.back();
        work.pop_back();
        if (!t || !seen.insert(t).second) continue;
        if (t->kind == TypeInfo::Kind::TYPE_PARAM || t->kind == TypeInfo::Kind::VALUE_PARAM) continue;
        if ((t->kind == TypeInfo::Kind::STRUCT || t->kind == TypeInfo::Kind::ENUM)
            && t->module == currentModuleName_) {
            // A specialization of this module's template counts by the template's name.
            ISymbol base = CallableRegistry::extractBaseTypeName(t);
            if (!exports_.structs.count(base) && !exports_.enums.count(base)) {
                diag.error(Strng("exported ") + kind + " '" + declName.c_str() + "' names type '"
                           + t->name.c_str() + "', which is not exported; an importer needs it, so "
                           "export '" + base.c_str() + "'", inner.getLocation(), "");
                return;
            }
        }
        work.push_back(t->base);
        for (auto ga : t->genericTypeArgs) work.push_back(ga);
        if (t->kind == TypeInfo::Kind::FUNCTION_PTR || t->kind == TypeInfo::Kind::CLOSURE
            || t->kind == TypeInfo::Kind::LAMBDA)
            for (auto ft : t->fields.types) work.push_back(ft);
    }
}

static std::string traceTypeName(TypeInfo::ConstPointer t) {
    return t ? t->traceName() : std::string("null");
}

// Called from the first pass as well as from checkExportDecl, and the first call is the one
// that matters: a body checked before the statement pass reaches a LATER export would
// otherwise read that name as private (the inline visibility census does exactly that).
bool TypeChecker::recordExport(const Node& inner) {
    switch (inner.kind) {
        case NodeKind::FUNCTION_DECL: {
            exports_.callables.insert(inner.functionDecl.name);
            // The signature, [return, params...] on the declaration's function type.
            std::string sig;
            if (TypeInfo::ConstPointer ft = inner.functionDecl.type)
                for (TypeInfo::ConstPointer t : ft->fields.types) sig += " " + traceTypeName(t);
            TYPES_LOG("export function '" << inner.functionDecl.name.c_str() << "' module='"
                      << currentModuleName_.c_str() << "' signature:" << sig);
            break;
        }
        case NodeKind::STRUCT_DECL: {
            exports_.structs.insert(inner.structDecl.name);
            std::string fields;
            for (const auto& fd : inner.structDecl.fieldDecls)
                if (fd && fd->kind == NodeKind::FIELD_DECL)
                    fields += " " + std::string(fd->fieldDecl.name.c_str()) + ":"
                            + traceTypeName(fd->fieldDecl.typeInfo);
            TYPES_LOG("export struct '" << inner.structDecl.name.c_str() << "' module='"
                      << currentModuleName_.c_str() << "' fields:" << fields);
            break;
        }
        case NodeKind::ENUM_DECL:
            exports_.enums.insert(inner.enumDecl.name);
            TYPES_LOG("export enum '" << inner.enumDecl.name.c_str() << "' module='"
                      << currentModuleName_.c_str() << "' (payload types: its finalizeEnum line)");
            break;
        case NodeKind::ACTOR_FUNCTION_DECL:
            // BOTH SETS. `actors` drives `addExportedActor`, which emits the TEK_ACTOR
            // type entry so an importer can resolve `actor<name>` and type-check `spawn()`.
            // That is only half of what an importer needs: the actor's BODY is a callable,
            // and `spawn` looks it up by name at run time. `callables` is the set the pmod's
            // export loop iterates to fill `exportedFunctions_`; an actor left out of it
            // type-checks at the importer and fails at run time with "Function not found:
            // name". A coroutine does the same (the case below). No double export:
            // `addExportedActor` pushes to `exportedActors_`, a separate list from
            // `exportedFunctions_`.
            exports_.actors.insert(inner.actorFunctionDecl.name);
            exports_.callables.insert(inner.actorFunctionDecl.name);
            break;
        case NodeKind::GLOBAL_VAR_DECL:
            exports_.globals.insert(inner.globalVarDecl.name);
            TYPES_LOG("export global '" << inner.globalVarDecl.name.c_str() << "' module='"
                      << currentModuleName_.c_str() << "' type: "
                      << traceTypeName(inner.globalVarDecl.typeInfo));
            break;
        case NodeKind::COROUTINE_FUNCTION_DECL:
            exports_.callables.insert(inner.coroutineFunctionDecl.name);
            break;
        default:
            return false;
    }
    return true;
}

TypeInfo::ConstPointer TypeChecker::globalUseType(TypeInfo::ConstPointer type, bool isConst) {
    return isConst && type && !type->isConst() ? types.registerConst(type) : type;
}

void TypeChecker::declare(const StringType& name, TypeInfo::ConstPointer type) {
    currentScope().symbols[name] = type;
    currentScope().functions.erase(name);   // a variable now, whatever this scope declared before
    currentScope().borrowedParams.erase(name);
}

void TypeChecker::declareFunction(const StringType& name, TypeInfo::ConstPointer type) {
    currentScope().symbols[name] = type;
    currentScope().functions.insert(name);
}

// A named `T&&` is an lvalue of type T (the C++ rule): calls and operators
// resolve on it as on any T, and ownership moves on only through an explicit
// move(). For a parameter the reference itself -- passed by pointer, dropped by
// the callee -- is the signature's, which is what IRGen reads.
TypeInfo::ConstPointer TypeChecker::namedVariableType(TypeInfo::ConstPointer declared) {
    if (!declared || !declared->isRvalueRef()) return declared;
    if (declared->isConst()) return types.registerConst(declared->base->base);
    return declared->base;
}

void TypeChecker::declareParam(ISymbol name, TypeInfo::ConstPointer paramType, bool owned) {
    declare(name, namedVariableType(paramType));
    if (!owned && paramType && !paramType->isPointer() && !paramType->isRvalueRef() &&
        types.needsCleanup(paramType))
        currentScope().borrowedParams.insert(name);
}

// Hygiene: push a (name, scopeSet, type) entry into the
// parallel hygienic binding store. Appended in declaration order;
// later-declared bindings end up later in the vector, so a reverse
// walk in lookupHygienic finds the most-recent first (consistent
// with shadow semantics).
void TypeChecker::declareHygienic(ISymbol name, const ScopeSet& scopeSet,
                                    TypeInfo::ConstPointer type) {
    hygienicBindings_.push_back({name, scopeSet, type});
}

// Subset check: is `sub` a (sorted-unique) subset of `super`? Both are
// sorted ascending — a single merge walk is O(|sub| + |super|).
static bool scopeSetIsSubsetOf(const ScopeSet& sub, const ScopeSet& super) {
    size_t i = 0, j = 0;
    while (i < sub.size() && j < super.size()) {
        if (sub[i] == super[j]) { ++i; ++j; }
        else if (sub[i] > super[j]) ++j;
        else return false;   // element in sub not present in super
    }
    return i == sub.size();
}

TypeInfo::ConstPointer TypeChecker::lookupHygienic(ISymbol name,
                                                    const ScopeSet& refScopeSet) const {
    // Reverse iteration: later-declared wins on tie (mirrors shadow
    // semantics of the legacy scope-stack lookup). Among subset
    // matches, prefer the largest binding scope set (most specific).
    TypeInfo::ConstPointer best = nullptr;
    size_t bestSize = 0;
    bool haveBest = false;
    for (auto it = hygienicBindings_.rbegin(); it != hygienicBindings_.rend(); ++it) {
        if (it->name != name) continue;
        if (!scopeSetIsSubsetOf(it->scopeSet, refScopeSet)) continue;
        if (!haveBest || it->scopeSet.size() > bestSize) {
            best = it->type;
            bestSize = it->scopeSet.size();
            haveBest = true;
        }
    }
    return best;
}

void TypeChecker::markAsMoved(const StringType& name, SourceLocation at) {
    // Mark the variable as moved in the scope that contains it
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        if (it->symbols.find(name) != it->symbols.end()) {
            it->movedVariables.emplace(name, at);
            return;
        }
    }
}

// Asked of the scope the NAME BINDS TO, where markAsMoved recorded it, as the use-of-moved check
// does: an inner variable of the same name is a different variable. Asking every scope read a
// transported body's parameter as moved when the body was checked inside a caller that had
// moved its own variable of that name (json's `set` moves its `v`, then re-checks the inline
// `_member`, whose parameter is also `v`: "Cannot move variable 'v' -- already moved").
bool TypeChecker::isVariableMoved(const StringType& name) const {
    const Scope* s = bindingScope(name);
    return s && s->movedVariables.count(name) != 0;
}

// A local of the body being checked, declared in a scope above its parameters' and above the
// innermost barrier (a transported generic or inline body's, which holds its parameters and
// the globals it is given): so not a parameter (a borrow of the caller's), a global or a
// capture. Of the payload's own type (a conversion is not a move), owning, movable, not const
// and not a for-each binding (a cursor into its container). Whatever is in doubt is copied.
size_t TypeChecker::bodyParamScope() const {
    size_t base = bodyScopeBase_;
    for (size_t i = scopes.size(); i-- > 0;) {
        if (!scopes[i].barrier) continue;
        if (base == SIZE_MAX || i > base) base = i;
        break;
    }
    return base;
}

size_t TypeChecker::scopeDeclaring(ISymbol name) const {
    for (size_t i = scopes.size(); i-- > 0;)
        if (scopes[i].symbols.count(name)) return i;
    return SIZE_MAX;
}

bool TypeChecker::returnedLocalMoves(ISymbol name, TypeInfo::ConstPointer payloadType) const {
    const size_t base = bodyParamScope();
    const size_t i = scopeDeclaring(name);
    if (base == SIZE_MAX || i == SIZE_MAX || i <= base) return false;
    if (scopes[i].forEachBindings.count(name) || scopes[i].functions.count(name)) return false;
    const TypeInfo::ConstPointer type = scopes[i].symbols.at(name);
    if (!type || type != payloadType || type->isConst() || type->isPointer() || type->isRvalueRef())
        return false;
    if ((type->unwrap()->flags & callables.types().bits().NONMOVABLE) != 0) return false;
    return !callables.types().movesByCopy(type) && !isVariableMoved(name);
}

TypeInfo::ConstPointer TypeChecker::resolutionArgType(const Node& arg, TypeInfo::ConstPointer type,
                                                      ISymbol name, std::optional<Fixity> fixity,
                                                      size_t slot, const VisibleSet& scope) {
    if (!type || type->isPointer() || type->isRvalueRef() || type->isConst()) return type;
    if (!effectivelyOwnedExpr(arg) || callables.types().movesByCopy(type)) return type;
    if (!rvalueRefParamAt(name, fixity, slot, scope)) return type;
    return callables.types().registerRvalueRef(type);
}

bool TypeChecker::rvalueRefParamAt(ISymbol name, std::optional<Fixity> fixity, size_t slot,
                                   const VisibleSet& scope) const {
    auto takes = [&](const CallableInfo* c) {
        if (fixity && (!c->isOperator() || c->fixity != *fixity)) return false;
        return slot + 1 < c->signature.size() && c->signature[slot + 1] &&
               c->signature[slot + 1]->isRvalueRef();
    };
    const std::vector<CallableInfo*> plain = fixity
        ? callables.operatorOverloadsIn(name, *fixity, scope)
        : callables.overloadsIn(name, scope);
    for (const CallableInfo* c : plain)
        if (takes(c)) return true;
    for (const CallableInfo* c : callables.genericsIn(name, scope))
        if (takes(c)) return true;
    return false;
}

bool TypeChecker::returnedFieldMoves(const Node& path) const {
    if (path.kind != NodeKind::MEMBER_ACCESS) return false;
    const TypeRegistry& reg = callables.types();
    const TypeInfo::ConstPointer type = exprInferredType(path, reg);
    if (!type || type->isConst() || type->isPointer() || reg.movesByCopy(type)) return false;
    if ((type->unwrap()->flags & reg.bits().NONMOVABLE) != 0) return false;
    const Node* n = &path;
    while (n->kind == NodeKind::MEMBER_ACCESS) {
        const Node& base = *n->memberAccess.object;
        TypeInfo::ConstPointer t = exprInferredType(base, reg);
        if (!t || t->isConst()) return false;
        t = t->unwrap();
        if (t->isPointer() || reg.hasUserDestructor(t)) return false;
        n = &base;
    }
    if (n->kind != NodeKind::IDENTIFIER) return false;
    const ISymbol name = n->identifier.name;
    const size_t base = bodyParamScope();
    const size_t i = scopeDeclaring(name);
    if (base == SIZE_MAX || i == SIZE_MAX || i < base) return false;
    if (scopes[i].borrowedParams.count(name) || scopes[i].forEachBindings.count(name) ||
        scopes[i].functions.count(name))
        return false;
    return !isVariableMoved(name);
}

void TypeChecker::moveReturnedPayload(Node& variantExpr, TypeInfo::ConstPointer payloadType) {
    auto& ev = variantExpr.enumVariantExpr;
    if (&variantExpr != returnValueExpr_ || !ev.payload) return;
    const TypeInfo::ConstPointer type = exprInferredType(*ev.payload, callables.types());
    if (!type || (payloadType && type != payloadType)) return;
    const bool local = ev.payload->kind == NodeKind::IDENTIFIER;
    if (!(local ? returnedLocalMoves(ev.payload->identifier.name, type)
                : returnedFieldMoves(*ev.payload)))
        return;
    if (local) markAsMoved(ev.payload->identifier.name, ev.payload->getLocation());
    const int line = ev.payload->line;
    const int column = ev.payload->column;
    ev.payload = Node::makeMoveExpr(std::move(ev.payload));
    ev.payload->line = line;
    ev.payload->column = column;
    setInferredType(*ev.payload, callables.types().registerRvalueRef(type));
}

bool TypeChecker::isBorrowedParam(ISymbol name) const {
    const size_t i = scopeDeclaring(name);
    return i != SIZE_MAX && scopes[i].borrowedParams.count(name) != 0;
}

TypeChecker::MovedState TypeChecker::movedState() const {
    MovedState out;
    out.reserve(scopes.size());
    for (const auto& s : scopes) out.push_back(s.movedVariables);
    return out;
}

// Only the scopes both the state and the checker still have: a branch's own scopes are popped
// by the time it is merged, and a variable declared in one is gone with it.
void TypeChecker::restoreMoved(const MovedState& state) {
    for (size_t i = 0; i < scopes.size() && i < state.size(); ++i) {
        scopes[i].movedVariables = state[i];
    }
}

void TypeChecker::mergeMoved(const MovedState& state) {
    for (size_t i = 0; i < scopes.size() && i < state.size(); ++i) {
        scopes[i].movedVariables.insert(state[i].begin(), state[i].end());   // a move already here keeps its site
    }
}

// Hygiene: union a fresh expansion scope ID into every
// scopeSet field of a cloned macro-expansion template. After this
// walk, every identifier / binding / parameter introduced by the
// macro body carries `expansionId` in its scope set in addition to
// whatever scope set it had at parse time. Splice fills that have
// already been substituted in carry their use-site scope sets;
// re-walking them adds the expansion scope too — that's the wrong
// direction (use-site identifiers shouldn't be tagged with macro
// scope). For the decorator path this is called BEFORE the
// substitution happens (the cloneTemplate output here is still a
// raw template — splice fills come in via fillHolesInPlace later).
// For the decorator-via-handler-return path the template body has
// no SPLICE_EXPR slots remaining (they were filled when the handler
// constructed the Syntax via quote+$), so this walker just visits
// what the handler produced. That keeps the semantics aligned with
// Flatt's "use-site bindings retain their scopes" rule.
static void scopeSet_unionId(ScopeSet& s, int id) {
    auto it = std::lower_bound(s.begin(), s.end(), id);
    if (it == s.end() || *it != id) s.insert(it, id);
}

static void unionExpansionScopeRec(Node& n, int expansionId) {
    switch (n.kind) {
    case NodeKind::IDENTIFIER:
        scopeSet_unionId(n.identifier.scopeSet, expansionId);
        break;
    case NodeKind::VAR_DECL:
        scopeSet_unionId(n.varDecl.scopeSet, expansionId);
        break;
    case NodeKind::FIELD_DECL:
        scopeSet_unionId(n.fieldDecl.scopeSet, expansionId);
        break;
    case NodeKind::FUNCTION_DECL:
        for (auto& ps : n.functionDecl.paramScopeSets) {
            scopeSet_unionId(ps, expansionId);
        }
        break;
    default:
        break;
    }
    // Recurse into children — node has no generic walk so we do it
    // by kind, covering the structural kinds that hold children: the
    // kinds typical macro output produces (block, function decl body,
    // struct field decls, expressions). The fillHolesInPlace dispatch
    // is the reference shape.
    switch (n.kind) {
    case NodeKind::BLOCK:
        for (auto& c : n.block.statements) if (c) unionExpansionScopeRec(*c, expansionId);
        break;
    case NodeKind::BLOCK_EXPR:
        for (auto& c : n.blockExpr.statements) if (c) unionExpansionScopeRec(*c, expansionId);
        break;
    case NodeKind::EXPR_STMT:
        if (n.exprStmt.expr) unionExpansionScopeRec(*n.exprStmt.expr, expansionId);
        break;
    case NodeKind::VAR_DECL:
        if (n.varDecl.init) unionExpansionScopeRec(*n.varDecl.init, expansionId);
        break;
    case NodeKind::RETURN_STMT:
        if (n.returnStmt.value) unionExpansionScopeRec(*n.returnStmt.value, expansionId);
        break;
    case NodeKind::IF_STMT:
        if (n.ifStmt.condition) unionExpansionScopeRec(*n.ifStmt.condition, expansionId);
        if (n.ifStmt.thenBranch) unionExpansionScopeRec(*n.ifStmt.thenBranch, expansionId);
        if (n.ifStmt.elseBranch) unionExpansionScopeRec(*n.ifStmt.elseBranch, expansionId);
        break;
    case NodeKind::WHILE_STMT:
        if (n.whileStmt.condition) unionExpansionScopeRec(*n.whileStmt.condition, expansionId);
        if (n.whileStmt.body) unionExpansionScopeRec(*n.whileStmt.body, expansionId);
        break;
    case NodeKind::BINARY:
        if (n.binary.left) unionExpansionScopeRec(*n.binary.left, expansionId);
        if (n.binary.right) unionExpansionScopeRec(*n.binary.right, expansionId);
        break;
    case NodeKind::UNARY:
        if (n.unary.operand) unionExpansionScopeRec(*n.unary.operand, expansionId);
        break;
    case NodeKind::CALL:
        if (n.call.callee) unionExpansionScopeRec(*n.call.callee, expansionId);
        for (auto& a : n.call.args) if (a) unionExpansionScopeRec(*a, expansionId);
        break;
    case NodeKind::INDEX:
        if (n.index.array) unionExpansionScopeRec(*n.index.array, expansionId);
        for (auto& a : n.index.indices) if (a) unionExpansionScopeRec(*a, expansionId);
        break;
    case NodeKind::MEMBER_ACCESS:
        if (n.memberAccess.object) unionExpansionScopeRec(*n.memberAccess.object, expansionId);
        break;
    case NodeKind::FUNCTION_DECL:
        if (n.functionDecl.body) unionExpansionScopeRec(*n.functionDecl.body, expansionId);
        break;
    case NodeKind::STRUCT_DECL:
        for (auto& fd : n.structDecl.fieldDecls) if (fd) unionExpansionScopeRec(*fd, expansionId);
        break;
    default:
        break;
    }
}

// When PHORM_HYGIENE_VERIFY is set, cross-check every legacy lookup
// against the hygienic store. Disagreement when both return non-null
// types and they differ is logged with the reference's scope set
// context. The hygienic side returning nullptr is expected (its
// coverage is partial) and not flagged.
static bool hygiene_verify_enabled() {
    static const bool on = kHygieneVerify.asBool();
    return on;
}

TypeInfo::ConstPointer TypeChecker::lookup(const StringType& name, const Node* node, SourceLocation useAt) const {
    compile_timing::bumpBodyCounter(compile_timing::BodyCounter::Lookup);
    // Hygienic primary path. When the reference is an IDENTIFIER
    // node with a non-empty scope set, try the hygienic store
    // first. On a hit, that's the answer (most-specific matching
    // binding by Flatt's algorithm). On a miss, fall back to the
    // legacy scope-stack walk -- the hygienic store's coverage is
    // partial; synthetic bindings, top-level decls, and decls in
    // the legacy-only path are reached only through the fallback.
    if (node && node->kind == NodeKind::IDENTIFIER &&
        !node->identifier.scopeSet.empty()) {
        if (auto hygTy = lookupHygienic(name, node->identifier.scopeSet)) {
            return hygTy;
        }
    }

    const Scope* s = bindingScope(name);
    if (!s) return transportedGlobal(name);   // null: not found, the caller decides on the error
    const TypeInfo::ConstPointer found = s->symbols.at(name);
    // Check if this variable has been moved in the scope where it's declared.
    // Only check THIS scope's movedVariables, not all scopes — a parameter
    // in a nested scope (e.g., generic specialization) with the same name as
    // a moved variable in an outer scope is a different variable.
    // The variable exists; its USE is the error. Its type is returned, so the expression around
    // it checks on and no second error ("Undefined variable") follows from this one.
    if (const auto moved = s->movedVariables.find(name); moved != s->movedVariables.end()) {
        diag.error(Strng("Use of moved variable '") + name.c_str() + "'", useAt,
                   "Value was previously moved. Use clone() if you need to keep a copy.");
        diag.note(Strng("'") + name.c_str() + "' is moved here", moved->second, "");
        return found;
    }
    // Cross-check the legacy result against the hygienic store when
    // PHORM_HYGIENE_VERIFY is set. Only flag a real disagreement (both
    // non-null + different); the hygienic side returning nullptr is
    // expected from its partial coverage and is treated as "defer to
    // legacy."
    if (hygiene_verify_enabled() && node && node->kind == NodeKind::IDENTIFIER) {
        auto hygTy = lookupHygienic(name, node->identifier.scopeSet);
        if (hygTy && hygTy != found) {
            fprintf(stderr,
                "[HYGIENE_VERIFY] disagreement on '%s' at %d:%d  legacy=%s  hygienic=%s\n",
                name.c_str(),
                node->getLocation().startLine, node->getLocation().startColumn,
                found && found->name.c_str() ? found->name.c_str() : "?",
                hygTy->name.c_str() ? hygTy->name.c_str() : "?");
        }
    }
    return found;
}

const TypeChecker::Scope* TypeChecker::bindingScope(const StringType& name) const {
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        if (it->symbols.find(name) != it->symbols.end()) return &*it;
        // A TRANSPORTED BODY SKIPS THE INSTANTIATION SITE'S LOCALS -- and only
        // those. Everything between this scope and the global one belongs to
        // whoever instantiated the body, not to whoever wrote it.
        //
        // THE GLOBAL SCOPE IS STILL VISIBLE (a barrier, not a wall):
        // module-level constants live there (`STACK_CONTENT`, `ARRAY_MIN_CAP`),
        // and a template body referring to one of its own module's constants is
        // not reaching across anything.
        //
        // A BODY ANOTHER MODULE WROTE takes the global scope's binding only where none of the
        // imports it sees has the name: the global scope holds one binding per name, and a
        // program's own `K` there must not stand in for the import's `K` the body means
        // (transportedGlobal answers for that). A name the unit alone has stays visible, as
        // `@json`'s generated key tables are to the readers it generates beside them.
        if (it->barrier) {
            if (scopes.empty()) return nullptr;
            const Scope& globalScope = scopes.front();
            if (globalScope.symbols.find(name) == globalScope.symbols.end()) return nullptr;
            if (checksImportedBody() && transportedGlobal(name)) return nullptr;
            return &globalScope;
        }
    }
    return nullptr;
}

bool TypeChecker::checksImportedBody() const {
    return !currentModuleName_.empty() && currentModuleName_ != unitModule_;
}

TypeInfo::ConstPointer TypeChecker::transportedGlobal(const StringType& name) const {
    if (!checksImportedBody()) return nullptr;
    const auto it = importedGlobals_.find(name);
    if (it == importedGlobals_.end()) return nullptr;
    const VisibleSet& seen = visibleHere();
    for (auto g = it->second.rbegin(); g != it->second.rend(); ++g)
        if (g->first == currentModuleName_ || seen.count(g->first)) return g->second;
    return nullptr;
}

bool TypeChecker::bindsFunction(const StringType& name, const Node* node) const {
    if (node && node->kind == NodeKind::IDENTIFIER && !node->identifier.scopeSet.empty() &&
        lookupHygienic(name, node->identifier.scopeSet))
        return false;
    const Scope* s = bindingScope(name);
    return s && s->functions.count(name) != 0;
}

bool TypeChecker::callsLocalValue(const StringType& name) const {
    const Scope* s = bindingScope(name);
    if (!s || s == &scopes.front() || s->functions.count(name) != 0) return false;
    const TypeInfo::ConstPointer type = s->symbols.at(name);
    if (!type) return false;
    if (types.isCallable(type)) return true;
    const TypeInfo::ConstPointer object = structCallee(type);
    if (!object) return false;
    // By the struct alone: an operator its constness rules out is an error to report, not a
    // reason to call a function instead.
    const ISymbol base = CallableRegistry::extractBaseTypeName(object->unwrap());
    for (const auto* op : callables.getOperatorOverloads(sym::OP_CALL_OP, Fixity::INDEX)) {
        if (op->signature.size() < 2) continue;
        const TypeInfo::ConstPointer receiver = structCallee(op->signature[1]);
        if (receiver && CallableRegistry::extractBaseTypeName(receiver->unwrap()) == base) return true;
    }
    return false;
}

TypeInfo::ConstPointer TypeChecker::structCallee(TypeInfo::ConstPointer type) {
    const TypeInfo::ConstPointer value = type->unwrap();
    if (value->isPointer()) type = value->base;
    return type && type->unwrap()->kind == TypeInfo::Kind::STRUCT ? type : nullptr;
}

const VisibleSet& TypeChecker::visibleHere() const {
    if (!transportedVisible_.empty() && transportedVisible_.back()) return *transportedVisible_.back();
    return ctx.visibleModules(currentModuleName_);
}

const VisibleSet* TypeChecker::askingScope() {
    if (transportedVisible_.empty() || !transportedVisible_.back()) return &ctx.visibleModules(currentModuleName_);
    if (ctx.askingScopes.empty() || ctx.askingScopes.back() != transportedVisible_.back())
        ctx.askingScopes.push_back(transportedVisible_.back());
    return transportedVisible_.back().get();
}

VisibleModulesFn TypeChecker::visibleFn() {
    return [this]() -> const VisibleSet& { return visibleHere(); };
}

std::unordered_map<ISymbol, TypeInfo::ConstPointer> TypeChecker::capturableBindings() const {
    std::unordered_map<ISymbol, TypeInfo::ConstPointer> out;
    // Same walk as `lookup`, minus the global scope it keeps visible past a barrier.
    for (auto it = scopes.rbegin(); it != scopes.rend() && &*it != &scopes.front(); ++it) {
        for (const auto& [name, type] : it->symbols) out.emplace(name, type);
        if (it->barrier) break;
    }
    return out;
}

// Computes cost of widening 'from' type to 'to' type. Returns -1 if not possible.
int TypeChecker::computeWideningCost(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const {
    if (from == to) return 0;  // Exact match, cost 0
    if (!from || !to) return -1;  // Invalid

    // Both integral: allow widening only
    if (types.isIntegral(from) && types.isIntegral(to)) {
        if (from->size <= to->size) return (int)(to->size - from->size);
        return -1;  // Narrowing not allowed
    }
    // Int to float/double: allowed but penalized (prefer int64 over double)
    constexpr int TYPE_FAMILY_PENALTY = 100;
    if (types.isIntegral(from) && types.isFloatingPoint(to)) {
        return TYPE_FAMILY_PENALTY + (int)to->size;
    }
    // Float to double: allowed
    if (types.isFloatingPoint(from) && types.isFloatingPoint(to)) {
        if (from->size <= to->size) return (int)(to->size - from->size);
        return -1;  // Narrowing not allowed
    }
    return -1;  // Incompatible
}

// Use TypeInfo::canImplicitlyWiden for widening checks

// Returns true if 'from' to 'to' would be a narrowing conversion
bool TypeChecker::isNarrowing(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const {
    if (from == to) return false;
    if (!from || !to) return false;

    // Same family narrowing
    if (types.isIntegral(from) && types.isIntegral(to)) {
        return from->size > to->size;
    }
    if (types.isFloatingPoint(from) && types.isFloatingPoint(to)) {
        return from->size > to->size;
    }

    // Float to int (always narrowing - loses fractional part)
    if (types.isFloatingPoint(from) && types.isIntegral(to)) {
        return true;
    }

    return false;
}

// A specialization another module built, whose builder decided it may be expanded, reached
// before this compile holds the checked AST that expansion needs. Resolution does not bind it
// directly: its template is the way in, where finalizeSpecialization checks the AST here and
// takes the builder's verdict.
static bool servedSpecializationAwaitingAst(const CallableInfo* ci) {
    const Function* body = linkedFunction(ci);
    return body && !ci->declAst && body->inlineVerdict != Function::InlineVerdict::None;
}

// How many parameters carry their argument's own top-level const. The tie-break between
// overloads of equal cost: a by-value `const T` parameter and a `T` one both take a `const
// T` argument at cost 0 (a copy drops const freely), which is exactly the const/mutable
// reader pair (`data(const string) -> const char*` beside `data(string) -> char*`). Left to
// list order, a const string would get the WRITABLE pointer whenever the mutable overload
// came first.
// A pointer argument auto-dereffed into a by-value parameter passes its POINTEE, so the
// pointee's const is the one to carry: otherwise a `const omap*` ties `begin(omap)` with
// `begin(const omap)` and takes the mutable one, the pointer itself being non-const.
static int constMatchCount(const std::vector<TypeInfo::ConstPointer>& args,
                           const TypeInfo::Signature& sig) {
    int n = 0;
    for (size_t i = 0; i < args.size() && i + 1 < sig.size(); ++i) {
        TypeInfo::ConstPointer a = args[i];
        const TypeInfo::ConstPointer p = sig[i + 1];
        if (!a || !p) continue;
        if (a->isPointer() && a->base && !p->unwrap()->isPointer()) a = a->base;
        if (a->isConst() == p->isConst()) ++n;
    }
    return n;
}

// How many parameters DROP their argument's const (a const argument, or the pointee of one
// auto-dereffed, into a non-const parameter). Ranked ahead of everything but cost: a const
// argument must take the const overload. Adding const ranks after concrete-over-generic --
// otherwise every const-correct function loses to a generic that matches its mutable argument
// exactly, and `append<T>(string*, T x)` would call itself for T = string.
static int constDropCount(const std::vector<TypeInfo::ConstPointer>& args,
                          const TypeInfo::Signature& sig) {
    int n = 0;
    for (size_t i = 0; i < args.size() && i + 1 < sig.size(); ++i) {
        TypeInfo::ConstPointer a = args[i];
        const TypeInfo::ConstPointer p = sig[i + 1];
        if (!a || !p) continue;
        if (a->isPointer() && a->base && !p->unwrap()->isPointer()) a = a->base;
        if (a->isConst() && !p->isConst()) ++n;
    }
    return n;
}

// How many parameters only ADD const to their argument's pointee (`T*` into `const T*`), the
// conversion TypeRegistry::compatibility charges 1. That 1 orders two concrete overloads (an
// exact `T*` before `const T*`, so `*(out +@ n) = c` on a `char*` stays a write through a
// mutable pointer); counted here so the ranking can take it out of the cost and place it after
// concrete-over-generic, where a top-level const already is (compatibility charges that 0).
static int pointeeConstAddCount(const std::vector<TypeInfo::ConstPointer>& args,
                                const TypeInfo::Signature& sig) {
    int n = 0;
    for (size_t i = 0; i < args.size() && i + 1 < sig.size(); ++i) {
        const TypeInfo::ConstPointer a = args[i];
        const TypeInfo::ConstPointer p = sig[i + 1];
        if (a && p && a->unwrap()->addsOnlyPointeeConst(p->unwrap())) ++n;
    }
    return n;
}

// One overload a call or an operator could bind (collectOverloadCandidates, the operator
// steps, resolveOverload): what overloadCandidateBefore ranks. `sig` is what it is ranked by. A
// generic with no specialization yet for these arguments is `pending` (its template and
// bindings, `info` the template): it is specialized only if it is picked (realizeCandidate),
// since specializing checks its body, and a generic not chosen must not leave a diagnostic.
struct OverloadCandidate {
    CallableInfo* info;
    int cost;
    ISymbol module;
    bool generic;
    TypeInfo::Signature sig;
    TypeChecker::ChosenGeneric pending;
};

// THE overload ranking, for calls and operators alike: cheapest, a pure pointee-const add not
// counted; then fewest dropped consts (a const argument takes the const overload); then a
// concrete overload over a specialization; then fewest pointee-const adds (`T*` before
// `const T*` among concretes); then the one carrying the arguments' own const (a mutable
// argument takes the mutable half of a const/mutable pair).
static bool overloadCandidateBefore(const std::vector<TypeInfo::ConstPointer>& argTypes,
                                    const OverloadCandidate& a, const OverloadCandidate& b) {
    const int addsA = pointeeConstAddCount(argTypes, a.sig);
    const int addsB = pointeeConstAddCount(argTypes, b.sig);
    if (a.cost - addsA != b.cost - addsB) return a.cost - addsA < b.cost - addsB;
    const int da = constDropCount(argTypes, a.sig);
    const int db = constDropCount(argTypes, b.sig);
    if (da != db) return da < db;
    // A minted specialization ranks as the template it came from: whether `at<int>`'s
    // const half was instantiated first must not decide which half a call gets.
    const bool ga = a.generic || a.info->instantiation;
    const bool gb = b.generic || b.info->instantiation;
    if (ga != gb) return !ga;
    if (addsA != addsB) return addsA < addsB;
    return constMatchCount(argTypes, a.sig) > constMatchCount(argTypes, b.sig);
}

// Is there a concrete candidate as good as any generic could be: cost 0, carrying every
// argument's const exactly? Then no generic is tried. Not one that drops a value's top-level
// const (also cost 0): an already-minted mutable `begin<int,int>(omap)` would count as exact for
// a const map and the const template would never be tried, so the pick would depend on whether
// some earlier call had specialized the mutable one. Nor one that only adds const: an already-
// minted `begin<i64>(const Array<i64>)` would score 0 for a mutable array and keep the
// template's exact `begin(Array<T>)` from being tried, so a for-each's cursor would come out
// `const i64*`.
static bool hasExactConcrete(const std::vector<TypeInfo::ConstPointer>& argTypes,
                             const std::vector<OverloadCandidate>& candidates) {
    for (const auto& c : candidates) {
        if (!c.generic && c.cost == 0 &&
            constMatchCount(argTypes, c.info->signature) == static_cast<int>(argTypes.size()))
            return true;
    }
    return false;
}

// `candidates` ranked by overloadCandidateBefore, best first. Returns the candidates tied with
// the best one (it included): one unless two rank alike.
static size_t rankOverloadCandidates(const std::vector<TypeInfo::ConstPointer>& argTypes,
                                     std::vector<OverloadCandidate>& candidates) {
    std::stable_sort(candidates.begin(), candidates.end(),
                     [&argTypes](const OverloadCandidate& a, const OverloadCandidate& b) {
                         return overloadCandidateBefore(argTypes, a, b);
                     });
    size_t tied = candidates.empty() ? 0 : 1;
    while (tied < candidates.size() &&
           !overloadCandidateBefore(argTypes, candidates[0], candidates[tied]))
        ++tied;
    return tied;
}

// Cross-module tie: two definitions match equally well from DIFFERENT modules -- genuinely
// ambiguous (order-dependent otherwise). The `tied` best of `ranked` go to the caller so it can
// emit a precise "Ambiguous -- candidates: ..." error, as resolveIn reports ambiguousModules; the
// resolution itself stays the first best match, so a caller passing nullptr still gets one.
static void reportCrossModuleTie(const std::vector<OverloadCandidate>& ranked, size_t tied,
                                 std::vector<CallableInfo*>* ambiguousOut) {
    if (!ambiguousOut || tied < 2) return;
    for (size_t i = 1; i < tied; ++i) {
        if (ranked[i].module != ranked[0].module) {
            ambiguousOut->clear();
            for (size_t k = 0; k < tied; ++k) ambiguousOut->push_back(ranked[k].info);
            return;
        }
    }
}

// Resolves best matching overload for given argument types (compatibility matching only).
TypeChecker::OverloadMatch TypeChecker::resolveOverload(
    const std::vector<CallableInfo*>& overloads,
    const std::vector<TypeInfo::ConstPointer>& argTypes,
    std::vector<CallableInfo*>* ambiguousOut) {

    std::vector<OverloadCandidate> candidates;
    for (auto* info : overloads) {
        int cost = callables.types().compatibility(argTypes, info->signature);
        OVERLOAD_LOG(info->name.c_str() << CallableRegistry::renderArgTypes(argTypes)
                     << ": candidate " << CallableRegistry::renderSignature(info->signature)
                     << " cost=" << cost);
        if (cost < 0) continue;  // Incompatible
        candidates.push_back({info, cost, info->module, info->isGeneric(), info->signature, {}});
    }
    const size_t tied = rankOverloadCandidates(argTypes, candidates);
    if (candidates.empty()) return {};
    reportCrossModuleTie(candidates, tied, ambiguousOut);
    return { candidates[0].info->signature[0], candidates[0].info };
}

TypeChecker::OverloadMatch TypeChecker::findBestOverloadChecked(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    const char* what, const Node& loc) {
    std::vector<CallableInfo*> ambig;
    auto m = findBestOverload(name, argTypes, &ambig);
    if (!ambig.empty()) reportAmbiguousOverload(what, name, ambig, loc);
    return m;
}

void TypeChecker::reportAmbiguousOverload(const char* what, ISymbol name,
                                          const std::vector<CallableInfo*>& candidates,
                                          const Node& loc) {
    std::string msg = std::string("Ambiguous ") + what + " '" + name.c_str()
                    + "' -- candidates from multiple modules:";
    for (auto* c : candidates) {
        msg += " ";
        msg += c->module.empty() ? "(this unit)" : c->module.c_str();
        msg += ".";
        msg += name.c_str();
    }
    if (std::string_view(what) == "operator") {
        msg += ". Qualify the operator with its module, e.g. `";
        msg += candidates.front()->module.empty() ? "" : candidates.front()->module.c_str();
        msg += ".";
        msg += name.c_str();
        msg += "`; a leading `.";
        msg += name.c_str();
        msg += "` names this unit's own.";
    } else {
        msg += ". Qualify with '.";
        msg += name.c_str();
        msg += "' for the local one or a module prefix for an import.";
    }
    diag.error(Strng(msg.c_str()), loc.getLocation(), "");
}

const char* TypeChecker::overloadRouteName(OverloadRoute route) {
    switch (route) {
        case OverloadRoute::None:    return "no-match";
        case OverloadRoute::Exact:   return "exact";
        case OverloadRoute::Generic: return "generic";
        case OverloadRoute::Scored:  return "scored";
    }
    throw std::runtime_error("overloadRouteName: unhandled OverloadRoute");
}

std::string TypeChecker::describeResolution(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    const char* route, const CallableInfo* info) const {
    std::string out(name.c_str());
    out += CallableRegistry::renderArgTypes(argTypes);
    out += " -> ";
    out += route;
    if (!info) return out;
    out += "  picked ";
    out += info->name.c_str();
    out += CallableRegistry::renderSignature(info->signature);
    if (!info->module.empty()) {
        out += " [";
        out += info->module.c_str();
        out += "]";
    }
    return out;
}

const char* TypeChecker::typeKindName(TypeInfo::Kind kind) {
    switch (kind) {
        case TypeInfo::Kind::PRIMITIVE:         return "PRIMITIVE";
        case TypeInfo::Kind::STRUCT:            return "STRUCT";
        case TypeInfo::Kind::ENUM:              return "ENUM";
        case TypeInfo::Kind::POINTER:           return "POINTER";
        case TypeInfo::Kind::RVALUEREF:         return "RVALUEREF";
        case TypeInfo::Kind::BUFFER:            return "BUFFER";
        case TypeInfo::Kind::CONST_:            return "CONST_";
        case TypeInfo::Kind::FUNCTION_PTR:      return "FUNCTION_PTR";
        case TypeInfo::Kind::LAMBDA:            return "LAMBDA";
        case TypeInfo::Kind::COROUTINE:         return "COROUTINE";
        case TypeInfo::Kind::EXECUTABLE_RESULT: return "EXECUTABLE_RESULT";
        case TypeInfo::Kind::CLOSURE:           return "CLOSURE";
        case TypeInfo::Kind::ACTOR:             return "ACTOR";
        case TypeInfo::Kind::TYPE_PARAM:        return "TYPE_PARAM";
        case TypeInfo::Kind::SCOPED_TYPE_ALIAS: return "SCOPED_TYPE_ALIAS";
        case TypeInfo::Kind::VALUE_CONST:       return "VALUE_CONST";
        case TypeInfo::Kind::VALUE_PARAM:       return "VALUE_PARAM";
        case TypeInfo::Kind::ALIAS_APPLY:       return "ALIAS_APPLY";
        default: throw std::runtime_error("typeKindName: unhandled TypeInfo::Kind");
    }
}

std::string TypeChecker::describeTypeShape(TypeInfo::ConstPointer t) {
    if (!t) return "<null>";
    // Only the wrappers recurse; anything else is named whole (its own name already
    // spells its type arguments).
    switch (t->kind) {
        case TypeInfo::Kind::POINTER:
        case TypeInfo::Kind::CONST_:
        case TypeInfo::Kind::RVALUEREF:
            return std::string(typeKindName(t->kind)) + "(" + describeTypeShape(t->base) + ")";
        default:
            return std::string(t->name.c_str()) + ":" + typeKindName(t->kind);
    }
}

static bool mentionsCallerReturnType(const Node& n) {
    if (n.kind == NodeKind::ENUM_VARIANT_EXPR &&
        n.enumVariantExpr.enumName == ISYM("__caller_return_type"))
        return true;
    bool found = false;
    n.forEachChild([&](const Node& child) {
        if (!found && mentionsCallerReturnType(child)) found = true;
    });
    return found;
}

bool TypeChecker::returnsThroughCaller(const CallableInfo* callee) {
    if (!callee || !callee->isInline) return false;
    auto it = returnsThroughCaller_.find(callee);
    if (it != returnsThroughCaller_.end()) return it->second;
    const Node* body = callee->declAst ? callee->declAst : callee->pendingInlineAst;
    bool uses = false;
    if (body) {
        callables.types().ensureGenericBody(body);   // an imported body decodes here
        uses = mentionsCallerReturnType(*body);
    }
    returnsThroughCaller_[callee] = uses;
    return uses;
}

TypeInfo::ConstPointer TypeChecker::enclosingReturnType() const {
    if (runExprDepth_ > 0) return runExprReturnType_;
    if (closureReturnType) return closureReturnType;
    if (currentFunction && currentFunction->functionDecl.type)
        return currentFunction->functionDecl.type->fields.types[0];
    return nullptr;
}

bool TypeChecker::checkCallerCanPropagate(const CallableInfo* callee, const Node& site) {
    // Inside another #inline body the caller is that body's own caller, checked where it is
    // expanded.
    if (insideInlineFunction_ || !returnsThroughCaller(callee)) return true;
    TypeInfo::ConstPointer ret = enclosingReturnType();
    if (!ret || ret->kind == TypeInfo::Kind::ENUM) return true;
    const char* where = runExprDepth_ > 0 ? "#run block" : (closureReturnType ? "closure" : "function");
    diag.error(Strng("'") + callee->name.c_str() + "' propagates an error by returning it from the "
                   "enclosing " + where + ", which returns '" + ret->name.c_str() +
                   "': it must return a Result (or another enum with an error variant)",
               site.getLocation(), "");
    return false;
}

void TypeChecker::checkRunBlockPropagation(const Node& n, TypeInfo::ConstPointer runType) {
    if (n.kind == NodeKind::LAMBDA || n.kind == NodeKind::CLOSURE ||
        n.kind == NodeKind::COROUTINE_LITERAL || n.kind == NodeKind::RUN_EXPR)
        return;   // their own return types
    const CallableInfo* callee = nullptr;
    if (n.kind == NodeKind::UNARY) callee = n.unary.resolvedOp;
    else if (n.kind == NodeKind::BINARY) callee = n.binary.resolvedOp;
    else if (n.kind == NodeKind::CALL) callee = n.call.resolvedCallable;
    if (callee && returnsThroughCaller(callee)) {
        diag.error(Strng("'") + callee->name.c_str() + "' propagates an error by returning it "
                       "from the enclosing #run block, which returns '" + runType->name.c_str() +
                       "': it must return a Result (or another enum with an error variant)",
                   n.getLocation(), "");
    }
    n.forEachChild([&](const Node& child) { checkRunBlockPropagation(child, runType); });
}

TypeInfo::ConstPointer TypeChecker::commitResolvedCall(
    Node& expr, ISymbol name, CallableInfo* best,
    const std::vector<TypeInfo::ConstPointer>& argTypes, const char* route, ISymbol callQualifier,
    bool callLocalOnly) {
    if (!validateAutoRefArgs(best->signature, expr.call.args, argTypes, 1))
        return nullptr;
    if (!checkCallerCanPropagate(best, expr)) return nullptr;
    warnRedundantArguments(expr, name, best, argTypes, callQualifier, callLocalOnly);
    for (size_t i = 0; i < expr.call.args.size() && i + 1 < best->signature.size(); ++i)
        if (expr.call.args[i]) warnLiteralReadThrough(*expr.call.args[i], best->signature[i + 1]);

    OVERLOAD_LOG(describeResolution(name, argTypes, route, best));

    auto funcType = callables.types().registerFunctionPointer(best->signature);
    expr.call.callee->identifier.inferredType = funcType;
    expr.call.resolvedCallable = ownedCallable(best);
    // Call-site census for the inline price (CallableInfo::inlineCallSites). Counted HERE, at
    // the one choke point every resolved call passes through, rather than by walking the AST
    // afterwards: such a walk has to enumerate every NodeKind, and the one that already exists
    // misses two, so a call reached only through those is invisible and the count comes out
    // LOW. Low is the dangerous direction -- it is what would wrongly grant the called-once
    // shrink to a body with three callers and then expand it at all three.
    //
    // This counts RESOLUTIONS, not surviving lowered calls, so a comptime-discarded arm or a
    // re-checked body can push it HIGH. That bias is the safe one: too high only withholds the
    // shrink and leaves the ordinary growth test in charge.
    if (best->inlineCallSites < 1000000) ++best->inlineCallSites;
    setInferredType(expr, best->returnType());
    return best->returnType();
}

// A built-in operator's pointer operand is the pointer itself. Auto-ref, a value's address passed
// where a function expects T*, is a call's conversion: on `*` it would make `*b` the identity
// `*(&b)`, and on `++@` advance a temporary address.
static bool autoRefsBuiltinOperand(const CallableInfo* info,
                                   const std::vector<TypeInfo::ConstPointer>& argTypes) {
    if (info->kind != CallableInfo::ImplKind::IR_OP) return false;
    for (size_t i = 0; i < argTypes.size() && i + 1 < info->signature.size(); ++i) {
        const TypeInfo::ConstPointer param = info->signature[i + 1];
        if (param && param->isPointer() && argTypes[i] && !argTypes[i]->isPointer()) return true;
    }
    return false;
}

TypeChecker::OverloadResolution TypeChecker::resolveCallableSteps(
    ISymbol name, Fixity fixity, OverloadDomain domain,
    const std::vector<TypeInfo::ConstPointer>& argTypes, bool skipIrOps,
    const VisibleSet& scope, std::vector<CallableInfo*>* ambiguousOut) {
    compile_timing::BodyScope _bs(compile_timing::BodyPhase::Overload);

    // An IR_OP is rejected at EVERY step, not just the scored one: the caller
    // asking to skip them (an assignment operator looking for a user overload)
    // must not be handed one by an earlier step either.
    //
    // FIXITY IS FILTERED AT EVERY STEP FOR THE SAME REASON, and it covers the step
    // the mangled name cannot.
    //
    // Step 1 does not need it: an operator's mangled name carries its side, so a
    // prefix query cannot spell a postfix definition. Step 2 does -- it looks
    // a generic TEMPLATE up by lexeme and argument types, neither of which says
    // which side, and only then mints a specialization. Without this filter the
    // non-generic case passes on the name alone and the GENERIC one fails. Step 2
    // also filters BEFORE minting (it is handed the side): minting checks the
    // template's body, so `!someResult` in a function returning int would report
    // the postfix `!`'s `#return_type` error even though the result is then
    // rejected here.
    //
    // Restricted to the Operator domain because only operators have a fixity to
    // disagree about; a plain function's field is its default and means nothing.
    auto accept = [skipIrOps, domain, fixity](CallableInfo* ci) {
        if (!ci) return false;
        if (skipIrOps && ci->kind == CallableInfo::ImplKind::IR_OP) return false;
        if (domain == OverloadDomain::Operator && ci->isOperator() && ci->fixity != fixity) {
            return false;
        }
        return true;
    };

    // The one exit: every step's result is logged here, and whatever it selected counts as used
    // for `--flag import-use` (a no-op unless the callable is a recorded derived-type operator).
    auto finish = [&](const OverloadResolution& r) {
        OVERLOAD_LOG(describeResolution(name, argTypes, overloadRouteName(r.route), r.match.info));
        selectOperator(r.match.info, name, argTypes);
        return r;
    };
    // A pointer / function-pointer argument's operators are registered on first lookup
    // (CallableRegistry::derivedTypeRegistered): before any step below can list them.
    for (auto t : argTypes) callables.ensureDerivedOps(t);

    OverloadResolution res;

    // Step 1: exact match via mangled name.
    // sig[0] is a return-type placeholder (truly unknown at a call site). A
    // nullary call carries the t_void sentinel so `void f(int)` and `int f()`
    // stay distinguishable; an operator never has zero arguments (prefix takes
    // one, infix two), so that branch is unreachable in the Operator domain.
    TypeInfo::Signature sig = {nullptr};
    sig.insert(sig.end(), argTypes.begin(), argTypes.end());
    callables.types().closeNullarySignature(sig);
    // AN OPERATOR MANGLES WITH ITS SIDE, so this lookup separates prefix from
    // postfix by name rather than by a filter applied afterwards -- the two are
    // different symbols, and a prefix query cannot reach a postfix definition.
    const ISymbol lookupName =
        domain == OverloadDomain::Operator
            ? CallableRegistry::mangleOperatorName(name, fixity, sig)
            : CallableRegistry::mangleName(name, sig);
    std::vector<ISymbol> exactClash;
    if (auto* exact = callables.resolveIn(lookupName, scope, &exactClash)) {
        if (accept(exact) && !servedSpecializationAwaitingAst(exact)) {
            res = { { exact->returnType(), exact }, OverloadRoute::Exact };
            return finish(res);
        }
    }

    // Step 2: every concrete overload the arguments fit and the generic that fits, ranked
    // together as a call's candidates are (overloadCandidateBefore), so a concrete overload that
    // only adds const, or needs the conversion a specialization would too, is not passed over for
    // the generic. A generic specializes to the arguments' exact types, so it still wins over a
    // concrete overload needing a real conversion (char* auto-deref to char -> int). Ties between
    // visible modules surface through ambiguousOut: step 1 returns null on a same-signature clash
    // and falls through here, and the candidates span every VISIBLE module, so the clash
    // re-appears as a tie -- and no generic is added past it, or a generic `operator<T> +` would
    // silently win over two modules' `operator + (V, V)`.
    const std::vector<CallableInfo*> overloads =
        domain == OverloadDomain::Operator
            ? callables.operatorOverloadsIn(name, fixity, scope)
            : callables.overloadsIn(name, scope);
    // `accept` judges the WINNER, not each candidate: when the cheapest overload is an IR_OP and
    // the caller skips those (an assignment looking for a user overload), the answer is none,
    // not a costlier user overload in its place.
    std::vector<OverloadCandidate> candidates;
    for (auto* info : overloads) {
        if (info->isGeneric() || servedSpecializationAwaitingAst(info)) continue;
        if (autoRefsBuiltinOperand(info, argTypes)) continue;
        const int cost = callables.types().compatibility(argTypes, info->signature);
        OVERLOAD_LOG(info->name.c_str() << CallableRegistry::renderArgTypes(argTypes)
                     << ": candidate " << CallableRegistry::renderSignature(info->signature)
                     << " cost=" << cost);
        if (cost >= 0) candidates.push_back({info, cost, info->module, false, info->signature, {}});
    }
    if (exactClash.empty() && !hasExactConcrete(argTypes, candidates)) {
        const std::optional<Fixity> side =
            domain == OverloadDomain::Operator ? std::optional<Fixity>(fixity) : std::nullopt;
        addGenericCandidate(name, argTypes, scope, side, ISymbol(), false, candidates);
    }
    while (!candidates.empty()) {
        const size_t tied = rankOverloadCandidates(argTypes, candidates);
        OverloadCandidate& best = candidates[0];
        const bool generic = best.generic;
        CallableInfo* info = realizeCandidateIfAble(best);
        if (!info) {
            candidates.erase(candidates.begin());
            continue;
        }
        if (!accept(info)) break;
        reportCrossModuleTie(candidates, tied, ambiguousOut);
        res = { { info->returnType(), info }, generic ? OverloadRoute::Generic : OverloadRoute::Scored };
        return finish(res);
    }
    return finish(res);
}

CallableInfo* TypeChecker::selectOperator(CallableInfo* info, ISymbol name,
                                          const std::vector<TypeInfo::ConstPointer>& argTypes) {
    ownedCallable(info);
    useTallyMarkUsed(UseTally::DERIVED_OP, info);
    static const std::string tracePrefix = kOperatorSelectionTrace.asStr();
    if (!tracePrefix.empty()) {
        std::string line = std::string(name.c_str()) + "(";
        for (size_t i = 0; i < argTypes.size(); ++i) {
            if (i) line += ",";
            line += argTypes[i] ? CallableRegistry::renderTypeName(argTypes[i]) : std::string("?");
        }
        line += ") -> ";
        line += info ? info->mangledName.c_str() : "<none>";
        line += "\n";
        static std::mutex mu;
        static FILE* out = std::fopen((tracePrefix + "." + std::to_string(getCurrentProcessId())
                                       + ".txt").c_str(), "ab");
        std::lock_guard<std::mutex> lk(mu);
        if (out) { std::fputs(line.c_str(), out); std::fflush(out); }
    }
    return info;
}

CallableInfo* TypeChecker::tryResolveOperator(
    ISymbol lexeme, Fixity fixity,
    const std::vector<TypeInfo::ConstPointer>& argTypes, bool skipIrOps,
    const VisibleSet& scope, std::vector<CallableInfo*>* ambiguousOut) {
    return resolveCallableSteps(lexeme, fixity, OverloadDomain::Operator,
                                argTypes, skipIrOps, scope, ambiguousOut).match.info;
}

const VisibleSet* TypeChecker::operatorScope(
    OperatorQualifier& q, const Node& at, VisibleSet& storage) {
    if (!q.qualified) return &visibleHere();
    auto alias = importedModules_.find(q.module);
    if (alias != importedModules_.end()) q.module = alias->second.originalName;
    if (!visibleHere().count(q.module)) {
        diag.error(Strng("Operator qualifier '") + q.module.c_str() +
                   "' names no module visible here", at.getLocation(), "");
        return nullptr;
    }
    // Still written FROM this unit: a module's private operator is reachable only from itself.
    storage = VisibleSet{visibleHere().unit, {q.module}, {}};
    return &storage;
}

TypeInfo::ConstPointer TypeChecker::checkQualifiedOperator(
    Node& expr, ISymbol lexeme, Fixity fixity, OperatorQualifier& q,
    const std::vector<TypeInfo::ConstPointer>& argTypes, bool skipIrOps, CallableInfo*& resolvedOp) {
    VisibleSet storage;
    const VisibleSet* scope = operatorScope(q, expr, storage);
    if (!scope) return nullptr;
    // The operands as resolution matches them (resolutionArgType), in THIS scope.
    std::vector<const Node*> operands;
    if (expr.kind == NodeKind::UNARY) operands = {expr.unary.operand.get()};
    else if (expr.kind == NodeKind::BINARY) operands = {expr.binary.left.get(), expr.binary.right.get()};
    std::vector<TypeInfo::ConstPointer> resolveTypes = argTypes;
    for (size_t i = 0; i < resolveTypes.size() && i < operands.size(); ++i)
        if (operands[i])
            resolveTypes[i] = resolutionArgType(*operands[i], argTypes[i], lexeme, fixity, i, *scope);
    std::vector<CallableInfo*> ambig;
    CallableInfo* resolved = tryResolveOperator(lexeme, fixity, resolveTypes, skipIrOps, *scope, &ambig);
    if (!ambig.empty()) {
        reportAmbiguousOverload("operator", lexeme, ambig, expr);
        return nullptr;
    }
    if (!resolved) {
        std::string args;
        for (size_t i = 0; i < argTypes.size(); ++i) {
            if (i) args += ", ";
            args += argTypes[i] ? CallableRegistry::renderTypeName(argTypes[i]) : std::string("?");
        }
        diag.error(Strng("No operator '") + lexeme.c_str() + "' for (" + args.c_str() + ") in " +
                   (q.module.empty() ? "this unit" : (std::string("module '") + q.module.c_str() + "'").c_str()),
                   expr.getLocation(), "");
        return nullptr;
    }
    setInferredType(expr, resolved->returnType());
    resolvedOp = ownedCallable(resolved);
    return resolved->returnType();
}

bool TypeChecker::isForEachBinding(ISymbol name) const {
    for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
        if (it->symbols.count(name)) return it->forEachBindings.count(name) != 0;
        if (it->barrier) break;
    }
    return false;
}

bool TypeChecker::validateAutoRefArgs(
    const TypeInfo::Signature& sig,
    const std::vector<std::unique_ptr<Node>>& args,
    const std::vector<TypeInfo::ConstPointer>& argTypes,
    size_t sigOffset) {
    for (size_t i = 0; i < argTypes.size() && i + sigOffset < sig.size(); ++i) {
        auto paramType = sig[i + sigOffset];
        // A CONTAINER-FOR BINDING WHERE A `u8*` IS WANTED. `for ps : p` binds a cursor into
        // the container, and every T* converts to u8*, so `free(p)` would free the
        // container's slot rather than the element --
        // never what free / memcpy / the alloc family mean. A binding typed u8* itself is the
        // element's address as the caller wrote it, and stays.
        if (paramType && paramType->isPointer() && paramType->base &&
            paramType->base->unwrap() == callables.types().builtins().t_u8 &&
            argTypes[i] && argTypes[i]->isPointer() && argTypes[i]->base &&
            argTypes[i]->base->unwrap() != callables.types().builtins().t_u8 &&
            args[i]->kind == NodeKind::IDENTIFIER && isForEachBinding(args[i]->identifier.name)) {
            const char* b = args[i]->identifier.name.c_str();
            diag.error(Strng("`") + b + "` is a loop binding, a cursor into the container: passed as "
                           "u8* it is the container's slot, not the element -- write `*" + b + "`",
                       args[i]->getLocation(), "");
            return false;
        }
        // `unwrap()` the pointee for the same reason IRGen's auto-ref decision
        // does: `compatibility` scores non-const -> const as 1, so comparing
        // against a `const T*` parameter's raw base would answer "not an auto-ref
        // argument" and skip this check: `f(mk())` into a `const T*` would then fail
        // later as "IRGen: Unsupported lvalue kind for address", with no source
        // location, where the mutable overload says "Cannot take address of
        // temporary expression for auto-& parameter" and points at the argument.
        auto paramBase = paramType && paramType->base ? paramType->base->unwrap() : nullptr;
        if (paramType && paramType->isPointer() && argTypes[i] && !argTypes[i]->isPointer()
            && callables.types().compatibility(argTypes[i]->unwrap(), paramBase) == 0) {
            if (!args[i]->isLValue()) {
                // A CONST pointee MAY bind a temporary. IRGen materialises one into a
                // slot (genAutoRefArgAddr) and nothing can observe that it was a
                // temporary, because the callee cannot write through it -- the same
                // reason a C++ `const&` binds an rvalue. That is what makes
                // `len(subspan(sp, 1))` and `it != end(m)` expressible at all once the
                // receiver becomes a pointer, and without it a pointer receiver silently
                // removes every rvalue call site.
                //
                // A NON-CONST parameter still cannot: the callee's write-back would land
                // in a slot that is then discarded, a silent wrong answer, and that is
                // the case this diagnostic exists for.
                if (paramType->base && paramType->base->isConst()) continue;
                diag.error("Cannot take address of temporary expression for auto-& parameter",
                           args[i]->getLocation(), "");
                return false;
            }
        }
    }
    return true;
}

// Try exact match first via mangled name, then compatibility matching.
// Fixity is meaningless in the Function domain (nothing reads it), so any value
// would do; INFIX is passed as the inert one.
TypeChecker::OverloadMatch TypeChecker::findBestOverload(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    std::vector<CallableInfo*>* ambiguousOut) {
    return resolveCallableSteps(name, Fixity::INFIX, OverloadDomain::Function,
                                argTypes, /*skipIrOps=*/false, visibleHere(), ambiguousOut).match;
}

// ============================================================================
// Auto-inline detection
// ============================================================================

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)
#endif

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// ---- Auto-inline decision stats (PHORM_INLINE_STATS) -------------------------
// Process-global counters bumped from shouldAutoInline (which runs per-module on
// the compile pool -> counters are atomic). Printed once at process exit. The
// aggregator is a leaked singleton so it survives static-destruction order, and
// the flag value is captured ONCE at init (never read at atexit), since a Flag
// may already be torn down then.
namespace {
struct InlineStatsCounters {
    std::atomic<uint64_t> considered{0};   // reached the body analysis
    std::atomic<uint64_t> inlined{0};
    std::atomic<uint64_t> skipCall{0};
    std::atomic<uint64_t> skipStmtCount{0};
    std::atomic<uint64_t> skipLoop{0};
    std::atomic<uint64_t> skipCallerReturn{0};
    std::atomic<uint64_t> skipConstructedVar{0};
    std::atomic<uint64_t> skipAliasRisk{0};
    std::atomic<uint64_t> skipCtorDtorMain{0};
    std::atomic<uint64_t> skipNoInline{0};   // #noinline directive
    // Lever candidates: skipped ONLY because of a call, and it is a small
    // single-call leaf wrapper (the shape a single-call bonus would unlock).
    std::atomic<uint64_t> singleCallLeafWrapper{0};
    // Probe: single-call wrappers blocked ONLY because the callee is not yet
    // marked isInline (forward-reference / source-order dependence). The ceiling
    // of what a second inline-marking pass could unlock. Split by callee module:
    // `local` = same-module forward ref (a fixpoint second pass fixes it),
    // `import` = cross-module callee whose isInline mark isn't propagated on
    // import (a different fix).
    std::atomic<uint64_t> blockedByUninlinedCallee{0};
    std::atomic<uint64_t> blockedByLocalUninlinedCallee{0};
};
InlineStatsCounters* g_inlineStats = nullptr;   // leaked; never destructed
bool g_inlineStatsEnabled = false;

void dumpInlineStats() {
    if (!g_inlineStatsEnabled || !g_inlineStats) return;
    const InlineStatsCounters& s = *g_inlineStats;
    fprintf(stderr,
        "[inline-stats] considered=%llu inlined=%llu (%.0f%%) ctor/dtor/main-skipped=%llu #noinline=%llu\n"
        "[inline-stats]   skips: call=%llu stmts>5=%llu loop=%llu callerReturn=%llu "
        "constructedVar=%llu aliasRisk=%llu\n"
        "[inline-stats]   single-call leaf wrappers (blocked ONLY by the call)=%llu\n"
        "[inline-stats]   blocked by a not-yet-inline callee (single-call wrappers blocked only by it)=%llu (local=%llu import=%llu)\n",
        (unsigned long long)s.considered.load(),
        (unsigned long long)s.inlined.load(),
        s.considered.load() ? 100.0 * double(s.inlined.load()) / double(s.considered.load()) : 0.0,
        (unsigned long long)s.skipCtorDtorMain.load(),
        (unsigned long long)s.skipNoInline.load(),
        (unsigned long long)s.skipCall.load(),
        (unsigned long long)s.skipStmtCount.load(),
        (unsigned long long)s.skipLoop.load(),
        (unsigned long long)s.skipCallerReturn.load(),
        (unsigned long long)s.skipConstructedVar.load(),
        (unsigned long long)s.skipAliasRisk.load(),
        (unsigned long long)s.singleCallLeafWrapper.load(),
        (unsigned long long)s.blockedByUninlinedCallee.load(),
        (unsigned long long)s.blockedByLocalUninlinedCallee.load(),
        (unsigned long long)(s.blockedByUninlinedCallee.load() - s.blockedByLocalUninlinedCallee.load()));
    fflush(stderr);
}

InlineStatsCounters& inlineStats() {
    static std::once_flag once;
    std::call_once(once, [] {
        g_inlineStats = new InlineStatsCounters();   // intentionally leaked
        static const bool inlineStats = kInlineStats.asBool();
        g_inlineStatsEnabled = inlineStats;
        std::atexit(dumpInlineStats);
    });
    return *g_inlineStats;
}
}  // namespace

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
bool TypeChecker::alwaysDiverges(const Node& stmt) const {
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

// See the declaration. The opposite bias from `mayReturn` is deliberate: a wrong NO here
// accepts a function that runs off its end, a wrong YES demands a `return` that cannot run,
// and the second is the one a user can see and fix.
bool TypeChecker::canCompleteNormally(const Node& stmt) const {
    auto isTrue = [](const Node* cond) {
        return !cond || (cond->kind == NodeKind::LITERAL && cond->literal.value == sym::KW_TRUE);
    };
    auto listCompletes = [&](const std::vector<std::unique_ptr<Node>>& stmts) {
        for (const auto& s : stmts)
            if (s && !canCompleteNormally(*s)) return false;
        return true;
    };
    switch (stmt.kind) {
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
    case NodeKind::BREAK_STMT:
    case NodeKind::CONTINUE_STMT:
        return false;
    case NodeKind::EXPR_STMT:
        return !alwaysDiverges(stmt);
    case NodeKind::BLOCK:
        return listCompletes(stmt.block.statements);
    case NodeKind::IF_STMT:
        return !stmt.ifStmt.elseBranch ||
               (stmt.ifStmt.thenBranch && canCompleteNormally(*stmt.ifStmt.thenBranch)) ||
               canCompleteNormally(*stmt.ifStmt.elseBranch);
    case NodeKind::COMPTIME_IF:
        // Only one branch is compiled; complete if either could, so neither is assumed.
        return !stmt.comptimeIf.elseBranch ||
               (stmt.comptimeIf.thenBranch && canCompleteNormally(*stmt.comptimeIf.thenBranch)) ||
               canCompleteNormally(*stmt.comptimeIf.elseBranch);
    case NodeKind::WHILE_STMT:
        return !isTrue(stmt.whileStmt.condition.get()) ||
               (stmt.whileStmt.body && breaksOutOf(*stmt.whileStmt.body, stmt.whileStmt.label));
    case NodeKind::FOR_STMT:
        return !isTrue(stmt.forStmt.condition.get()) ||
               (stmt.forStmt.body && breaksOutOf(*stmt.forStmt.body, stmt.forStmt.label));
    case NodeKind::DO_STMT:
        return !isTrue(stmt.doStmt.condition.get()) ||
               (stmt.doStmt.body && breaksOutOf(*stmt.doStmt.body, stmt.doStmt.label));
    case NodeKind::WITH_STMT:
        return !stmt.withStmt.body || canCompleteNormally(*stmt.withStmt.body);
    case NodeKind::SWITCH_STMT: {
        const auto& cases = stmt.switchStmt.cases;
        const bool hasDefault = std::any_of(cases.begin(), cases.end(),
                                            [](const CaseClause& c) { return c.isDefault; });
        // A value no case takes goes straight past the switch.
        if (!hasDefault && !exhaustiveSwitches_.count(&stmt)) return true;
        for (size_t i = 0; i < cases.size(); ++i) {
            // A fallthrough into the next case continues there, not past the switch.
            if (cases[i].hasFallthrough && i + 1 < cases.size()) continue;
            if (listCompletes(cases[i].body)) return true;
        }
        return false;
    }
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
bool TypeChecker::breaksOutOf(const Node& body, ISymbol label) const {
    std::vector<const Node*> inner;
    return anyJump(body, inner, [&](const Node& jump, const std::vector<const Node*>& in) {
        if (jump.kind != NodeKind::BREAK_STMT || takenInside(jump, in)) return false;
        const ISymbol to = jumpLabel(jump);
        return to.empty() || to == label;
    });
}

// See the declaration.
bool TypeChecker::jumpsOutOf(const Node& stmt) const {
    std::vector<const Node*> inner;
    return anyJump(stmt, inner, [](const Node& jump, const std::vector<const Node*>& in) {
        return !takenInside(jump, in);
    });
}

// See the declaration. A block leaves at the first statement that does, provided nothing
// before it could `break` or `continue`: a move made before such an exit travels with it.
bool TypeChecker::leavesFunction(const Node& stmt) const {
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

bool TypeChecker::leavesFunction(const std::vector<std::unique_ptr<Node>>& stmts) const {
    for (const auto& s : stmts) {
        if (!s) continue;
        if (jumpsOutOf(*s)) return false;
        if (leavesFunction(*s)) return true;
    }
    return false;
}

void TypeChecker::checkReturnsOnAllPaths(const Node& body, TypeInfo::ConstPointer returnType,
                                         const Node& site, const std::string& what) {
    if (!returnType || returnType == callables.types().builtins().t_void) return;
    if (!canCompleteNormally(body)) return;
    diag.error(Strng(what.c_str()) + " can reach the end of its body without returning a '" +
               returnType->name.c_str() + "'", site.getLocation(), "");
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
bool TypeChecker::mayReturn(const Node& stmt) const {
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

// Statements and the expressions every evaluation of them evaluates. An expression counts
// only through what is ALWAYS evaluated: a call's arguments, both operands of an ordinary
// operator, but only the left of `&&` / `||`. `return f(x);` recurses before it returns, so
// a RETURN is checked for the call before it ends the block.
const Node* TypeChecker::findUnconditionalSelfCall(const Node& n, const CallableInfo* self) const {
    auto sub = [&](const std::unique_ptr<Node>& c) -> const Node* {
        return c ? findUnconditionalSelfCall(*c, self) : nullptr;
    };
    switch (n.kind) {
    case NodeKind::CALL:
        if (n.call.resolvedCallable && n.call.resolvedCallable == self) return &n;
        for (const auto& a : n.call.args)
            if (const Node* hit = sub(a)) return hit;
        return nullptr;
    case NodeKind::BINARY:
        if (const Node* hit = sub(n.binary.left)) return hit;
        if (n.binary.lexeme == sym::OP_AND || n.binary.lexeme == sym::OP_OR) return nullptr;
        return sub(n.binary.right);
    case NodeKind::UNARY:
        return sub(n.unary.operand);
    case NodeKind::EXPR_STMT:
        return sub(n.exprStmt.expr);
    case NodeKind::VAR_DECL:
        return sub(n.varDecl.init);
    case NodeKind::RETURN_STMT:
        return sub(n.returnStmt.value);
    case NodeKind::BLOCK:
        // In order: a statement that can leave first (a return not itself recursing, or a
        // call that does not come back) ends the search.
        for (const auto& s : n.block.statements) {
            if (!s) continue;
            if (const Node* hit = sub(s)) return hit;
            if (mayReturn(*s) || alwaysDiverges(*s)) return nullptr;
        }
        return nullptr;
    case NodeKind::IF_STMT: {
        if (const Node* hit = sub(n.ifStmt.condition)) return hit;
        if (!n.ifStmt.elseBranch) return nullptr;
        const Node* a = sub(n.ifStmt.thenBranch);
        return a && sub(n.ifStmt.elseBranch) ? a : nullptr;
    }
    default:
        return nullptr;
    }
}

void TypeChecker::rejectUnconditionalRecursion(const Node& fn, const CallableInfo* self) {
    if (!self || !fn.functionDecl.body) return;
    if (const Node* call = findUnconditionalSelfCall(*fn.functionDecl.body, self)) {
        diag.error(Strng("'") + fn.functionDecl.name.c_str() + "' calls itself on every path "
                   "before it can return: unconditional infinite recursion",
                   call->getLocation(),
                   "check which overload the call resolves to -- a conversion can route a call "
                   "meant for another overload back to this one");
    }
}

// LLVM's InlineCostCallAnalyzer over the AST, in InlineCostUnits. LLVM prices the callee's IR
// after that callee's own simplification, so what that IR no longer holds is free here too: a
// local's scalars and fields are SSA values once SROA has run, constant-offset addressing and
// non-extending casts cost nothing, the one return is free (clang emits one), and a body call
// the bottom-up inliner expanded is that body, simplified WITH its caller -- so it is walked in
// place, its parameters bound to the arguments. Every other operation is one `instr`, and a
// call adds its arguments and the call penalty.
// `expandInlinable`: price a call to an inlinable callee as that callee's body walked in place
// (the bottom-up inliner's view, which the callsite PRICE wants), or as a plain call -- the
// body's size before anything is inlined into it, gcc's self_size, which the growth limit
// wants. Expanding there would count every expansion twice: once in the caller's own size
// and again in the limit's growth tally.
struct InlineCostRun {
    const TypeChecker& tc;
    TypeRegistry& types;
    CallableRegistry& callables;
    const TypeChecker::CostedDecl& fd;
    const bool expandInlinable;
    // The body priced as a site outside any loop emits it (estimateInlineCost).
    const bool outsideLoop;
    // The cost at which no site could admit the body (estimateInlineCost's `stopAt`).
    const int stopAt;
    TypeChecker::InlineCostEstimate& e;
    const bool addrBinding;
    const bool threading;
    const bool probeOps;
    const bool probe;
    const int instr = InlineCostUnits::instr;
    const std::vector<ISymbol>& params = fd.paramNames;
    // SROA candidates (CallAnalyzer::analyze): a parameter holding an address a site may pass
    // as &local -- a pointer the body never rebinds, or a by-value aggregate passed by address.
    std::vector<bool> sroaParam = std::vector<bool>(params.size(), false);
    std::vector<bool> sroaOff = std::vector<bool>(params.size(), false);
    // disableSROA: the address escaped or was indexed variably, so its accesses cost again.

    std::vector<ISymbol> locals{};
    void declared(const Node& n) {
        if (n.kind == NodeKind::VAR_DECL) locals.push_back(n.varDecl.name);
        else if (n.kind == NodeKind::RANGE_FOR_STMT) locals.push_back(n.rangeForStmt.varName);
        else if (n.kind == NodeKind::FOREACH_STMT) {
            locals.push_back(n.forEachStmt.elementName);
            locals.push_back(n.forEachStmt.indexName);
        }
        n.forEachChild([&](const Node& c) { declared(c); });
    }
    std::unordered_set<ISymbol> globalsWritten{};
    bool isLocal(ISymbol name) {
        return std::find(locals.begin(), locals.end(), name) != locals.end();
    }
    bool isPtr(const Node& n) {
        auto t = exprInferredType(n, types);
        return t && t->unwrap()->isPointer();
    }
    bool alwaysDiverges(const Node& s) const { return tc.alwaysDiverges(s); }

    // VALUE NUMBERING -- what the callee's own GVN leaves. Every expression has a value key and
    // a name is only a binding to one: parameter i is "p<i>", a literal "#<text>", a load
    // "ld(<address>)", pure arithmetic "<op>(<a>,<b>)", a local aggregate "L<n>" and its
    // address "&L<n>", an unbound local "l:<name>", a global "g:<name>"; "?<n>" equals nothing
    // else. Keys are values, so rebinding a name invalidates nothing already computed.
    std::unordered_map<ISymbol, std::string> vals{};
    int freshCount = 0;
    std::string fresh() { return std::string("?") + std::to_string(freshCount++); }
    // The fresh keys that are string literals: a constant the site passes, as a "#" literal is
    // (the fast-path limit's second hint; constantKey).
    std::unordered_set<std::string> literalKeys{};
    // Null is no constant here: IRGen's siteArgConstant folds integers and string literals only.
    bool constantKey(const std::string& k) const {
        return (!k.empty() && k[0] == '#' && k != "#null") || literalKeys.count(k);
    }
    // HASH-CONSED ONE LEVEL DEEP. A compound key embedded as an operand of another is replaced
    // by a handle "$<n>" naming its text, so a key is its own shape over its operands' handles.
    // Embedding the full text would double a key per dependent statement (straight-line code
    // where each value combines earlier ones), which is exponential: a 2,000-statement
    // function runs out of memory building one. Equal keys get equal handles, so equality is unchanged; the
    // two readers that take an operand back out of a key (splitGep, the `!(x)` fold) resolve it.
    std::unordered_map<std::string, size_t> handleIds{};
    std::vector<std::string> handleText{};
    std::string opnd(const std::string& k) {
        if (k.find('(') == std::string::npos) return k;
        auto [it, inserted] = handleIds.try_emplace(k, handleText.size());
        if (inserted) handleText.push_back(k);
        return "$" + std::to_string(it->second);
    }
    std::string unhandle(const std::string& k) {
        if (k.size() < 2 || k[0] != '$') return k;
        return handleText.at(std::stoul(k.substr(1)));
    }
    std::string valOf(ISymbol name) {
        auto it = vals.find(name);
        if (it != vals.end()) return it->second;
        return std::string(isLocal(name) ? "l:" : "g:") + name.c_str();
    }
    // Names bound to an ADDRESS: a by-address parameter, of this body or of a callee walked in
    // place. Its key is the address itself -- forwarded unchanged, and accessed as the memory it
    // names -- which is how CallAnalyzer follows an argument GEP into an inlined body.
    std::unordered_set<ISymbol> addrBound{};
    // `sig`: the declaration's signature, [return, params...].
    bool byAddressParam(TypeInfo::ConstPointer sig, size_t i) {
        return addrBinding && sig && i + 1 < sig->fields.types.size() &&
               sig->fields.types[i + 1] && types.passByPointer(sig->fields.types[i + 1]);
    }
    // The SROA parameter a value IS, or -1: the parameter itself, or (address binding) a
    // constant-offset address inside it -- ".field" and "[#literal]" steps only.
    int sroaOfKey(const std::string& k) {
        if (k.size() < 2 || k[0] != 'p') return -1;
        size_t i = 0;
        size_t c = 1;
        for (; c < k.size() && k[c] >= '0' && k[c] <= '9'; ++c)
            i = i * 10 + static_cast<size_t>(k[c] - '0');
        if (c == 1) return -1;
        if (c < k.size()) {
            if (!addrBinding || (k[c] != '.' && k[c] != '[')) return -1;
            for (size_t s = c; s < k.size(); ++s) {
                if (k[s] == '*' || k[s] == '(') return -1;
                if (k[s] == '[' && (s + 1 >= k.size() || k[s + 1] != '#')) return -1;
            }
        }
        return i < sroaParam.size() && sroaParam[i] ? static_cast<int>(i) : -1;
    }
    bool isLocalAddrKey(const std::string& k) { return k.size() > 1 && k[0] == '&' && k[1] == 'L'; }
    bool isLocalKey(const std::string& k) { return k.size() > 1 && k[0] == 'L' && k[1] >= '0' && k[1] <= '9'; }
    bool isParamKey(const std::string& k) { return k.size() > 1 && k[0] == 'p' && k[1] >= '0' && k[1] <= '9'; }
    bool isGlobalKey(const std::string& k) { return k.rfind("g:", 0) == 0; }
    // The address of a named aggregate as a pointer value: a by-address parameter's key already
    // IS its address; a local's is "&L<n>".
    std::string addressOf(ISymbol name) {
        const std::string k = valOf(name);
        if (addrBound.count(name)) return k;
        return isParamKey(k) ? k : "&" + k;
    }

    // KNOWN CONTENTS of memory and of SSA-promoted local fields. A store forgets what it may
    // alias, by BasicAA alone: the reference clang targets MSVC and runs -relaxed-aliasing, so
    // its IR carries no TBAA and type separates nothing. Another base may alias; the same base
    // is disjoint only along constant paths that differ -- a variable index makes an access
    // range unbounded. SSA fields are never aliased by memory, and a call forgets memory only.
    struct Addr {
        std::string base;
        std::vector<std::string> steps;      // ".field", "[#literal]", "[<value key>]", "*"
        std::vector<long long> offsets;      // per step: a field's byte offset, else -1
        TypeInfo::ConstPointer type = nullptr;
        bool ssa = false;
        std::string value;
        // The same bytes at the same width: GVN forwards across a qualifier, so a field read
        // through a `const` view of the object is the one a mutable view stored.
        bool sameAddress(const Addr& o) const {
            static const bool byWidth = kInlineCostAddrBinding.asBool();
            const bool sameType = byWidth
                ? (type == o.type || (type && o.type && type->size == o.type->size))
                : type == o.type;
            return base == o.base && steps == o.steps && sameType && ssa == o.ssa;
        }
        std::string key() const {
            std::string k = base;
            for (const auto& s : steps) k += s;
            return k;
        }
    };
    std::vector<Addr> known{};
    // A loop's dry run records what its body clobbers (see loopRegion).
    struct Clobbers { std::vector<Addr> stores; bool allMemory = false; };
    std::vector<Clobbers> dry{};
    // The body being walked (the probe names it).
    const char* curFn = fd.name.c_str();
    // inline-size-probe, per CHARGE: what each unit was spent on and against what. The
    // statement trace says where the cost is; this says which access or operation it is,
    // and whether SROA can refund it at a site passing a local.
    void opTrace(const char* kind, const std::string& key, int amount, int to) {
        if (!probeOps || !dry.empty()) return;
        const std::string where = to >= 0 ? "sroa:p" + std::to_string(to)
                                : to == -2 ? std::string("free") : std::string("body");
        std::fprintf(stderr, "[size-probe] op fn=%s in=%s %s %s +%d -> %s\n",
                     curFn, fd.name.c_str(), kind, key.c_str(), amount, where.c_str());
    }
    // inline-size-probe, per INNER CALL SITE of a body measured for expansion: whether the
    // estimate counts the callee expanded in place (its cost) or as a call (the callsite's),
    // and the numbers that decided it, both ways.
    void nestedTrace(const CallableInfo* callee, int standalone, int sroaSaved, int callsite,
                     int threshold, bool expands) {
        if (!probeOps || !dry.empty()) return;
        // threshold -1: decided by the outside-loop rule (InlineCostUnits::outsideLoopAdmits).
        std::fprintf(stderr, "[size-probe] nested fn=%s in=%s mode=%s callee=%s inline=%d body=%d sroa=%d "
                     "callsite=%d cost=%d threshold=%d -> %s\n",
                     curFn, fd.name.c_str(), outsideLoop ? "outside-loop" : "loop", callee->name.c_str(),
                     callee->isInline ? 1 : 0, standalone + sroaSaved, sroaSaved, callsite,
                     standalone - callsite, threshold, expands ? "EXPAND" : "call");
    }
    void disableSroa(int p, const std::string& why) {
        if (p < 0 || sroaOff[static_cast<size_t>(p)]) return;
        sroaOff[static_cast<size_t>(p)] = true;
        opTrace("sroa-off", why, 0, p);
    }
    // A value used where an SROA parameter's address would ESCAPE: passed, stored, combined
    // arithmetically, compared against anything but null.
    std::string escape(const std::string& k) { disableSroa(sroaOfKey(k), k); return k; }
    // What an access was charged to, so a transform that merges it can refund it: -2 nothing
    // (an SSA field), -1 the body's cost, p >= 0 SROA parameter p. Keyed by load value.
    void refund(int how) {
        if (how == -1) e.cost -= instr;
        else if (how >= 0) e.sroaByParam[static_cast<size_t>(how)] -= instr;
    }
    std::unordered_map<std::string, int> loadCharge{};
    // The last store on this path with no memory access after it: two paths reaching a join
    // with a store to one address each become one store there
    // (InstCombine::mergeStoreIntoSuccessor).
    bool hasPending = false;
    Addr pending{};
    int pendingHow = -2;
    // Zero stores to adjacent fields of one base, which MemCpyOpt turns into ONE memset once
    // the run is profitable -- 4+ stores or 16+ bytes (isProfitableToUseMemset).
    struct ZeroRun {
        std::string base;
        long long lo = 0;
        long long hi = 0;
        int stores = 0;
        int how = -2;
        bool merged = false;
        bool active = false;
    };
    ZeroRun zeroRun{};
    // A block boundary or an intervening memory access ends both.
    void endStoreMerges() {
        hasPending = false;
        zeroRun.active = false;
    }
    // Is any step from `from` on a variable index?
    bool variablyIndexedFrom(const Addr& a, size_t from) {
        for (size_t k = from; k < a.steps.size(); ++k) {
            const auto& s = a.steps[k];
            for (size_t i = 0; i + 1 < s.size(); ++i)
                if (s[i] == '[' && s[i + 1] != '#') return true;
        }
        return false;
    }
    // A pointer key as (root, constant byte offset): "gep@(R,#o)" is R + o bytes, anything
    // else is itself + 0. Offsets are combined into one, so `(p + 16) - 16` is `p` again.
    void splitGep(const std::string& k, std::string& root, long long& off) {
        root = k;
        off = 0;
        if (k.rfind("gep@(", 0) != 0 || k.back() != ')') return;
        const size_t comma = k.rfind(",#");
        if (comma == std::string::npos || comma < 5) return;
        root = unhandle(k.substr(5, comma - 5));
        off = std::strtoll(k.c_str() + comma + 2, nullptr, 10);
    }
    // Results of malloc / alloc / realloc: a noalias block no pointer that predates it names.
    std::unordered_set<std::string> freshAllocs{};
    bool mayAlias(const Addr& x, const Addr& y) {
        if (x.ssa != y.ssa) return false;
        if (threading && x.base != y.base && !x.ssa) {
            // BasicAA: a noalias call result against an argument, and one object's constant
            // byte ranges that do not overlap.
            std::string rx, ry;
            long long ox = 0, oy = 0;
            splitGep(x.base, rx, ox);
            splitGep(y.base, ry, oy);
            if ((freshAllocs.count(rx) && isParamKey(ry)) || (freshAllocs.count(ry) && isParamKey(rx)))
                return false;
            const bool plainDeref = x.steps.size() == 1 && x.steps[0] == "*" && y.steps == x.steps;
            if (rx == ry && plainDeref && x.type && y.type && x.type->size && y.type->size &&
                (ox + static_cast<long long>(x.type->size) <= oy ||
                 oy + static_cast<long long>(y.type->size) <= ox))
                return false;
        }
        if (x.base != y.base) return !x.ssa;
        for (size_t i = 0; i < x.steps.size() && i < y.steps.size(); ++i) {
            if (x.steps[i] == y.steps[i]) continue;
            if (x.steps[i][0] == '.' && y.steps[i][0] == '.') {
                // Sibling fields. A variable index below one reaches only fields at or above
                // its start -- the GEP is inbounds nuw -- so only there can it meet the other.
                auto reaches = [&](const Addr& a, const Addr& b) {
                    if (!variablyIndexedFrom(a, i + 1)) return false;
                    return a.offsets[i] < 0 || b.offsets[i] < 0 || b.offsets[i] >= a.offsets[i];
                };
                return reaches(x, y) || reaches(y, x);
            }
            // Indices: distinct literals are disjoint; anything variable may meet.
            return !(x.steps[i][1] == '#' && y.steps[i][1] == '#');
        }
        return true;
    }
    void forgetMemory() {
        known.erase(std::remove_if(known.begin(), known.end(),
                                   [](const Addr& k) { return !k.ssa; }), known.end());
        if (!dry.empty()) dry.back().allMemory = true;
        endStoreMerges();
    }
    // Pure operations already computed on this path: GVN's CSE. One bit per distinct
    // operation key, interned once in `pureIds`: the set is copied at every branch and met
    // at every join, and as a vector of key strings both would be linear in the function's
    // length, making this estimate quadratic in it -- 5.2 of a 4,000-statement function's
    // 7.1 s compile.
    using PureBits = std::vector<uint64_t>;
    std::unordered_map<std::string, size_t> pureIds{};
    PureBits pure{};
    bool pureHas(const PureBits& s, size_t id) {
        return id / 64 < s.size() && ((s[id / 64] >> (id % 64)) & 1u) != 0;
    }
    std::string pureOp(const std::string& key) {
        const size_t id = pureIds.emplace(key, pureIds.size()).first->second;
        if (!pureHas(pure, id)) {
            e.cost += instr;
            if (pure.size() <= id / 64) pure.resize(id / 64 + 1, 0);
            pure[id / 64] |= uint64_t(1) << (id % 64);
            opTrace("op", key, instr, -1);
        }
        return key;
    }
    // The value `k` of type `from` converted to `to`, priced as IRGen emits it and so the same
    // whether the source writes the conversion (`size_t(i)`) or a slot of another type makes it
    // (a declaration, return, assignment, argument, operand or arm: applyAutoDeref and
    // genCastIntToInt share widenFromSource). An integer widening or an int <-> float conversion
    // is one instruction (TCC_Basic on x86); a no-op or truncating one is free, and so is a
    // constant, which becomes an immediate of the target's width.
    std::string converted(const std::string& k, TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) {
        if (!from || !to || (!k.empty() && k[0] == '#')) return k;
        const auto numeric = [&](TypeInfo::ConstPointer t) { return types.isIntegral(t) || types.isFloatingPoint(t); };
        if (!numeric(from) || !numeric(to)) return k;
        const TypeInfo* f = TypeRegistry::withoutConst(from);
        const TypeInfo* t = TypeRegistry::withoutConst(to);
        const bool costly = types.isFloatingPoint(t) != types.isFloatingPoint(f) ||
            (types.isIntegral(t) && types.isIntegral(f) && t->size > f->size);
        return costly ? pureOp(std::string("cast:") + t->name.c_str() + "(" + opnd(k) + ")") : k;
    }
    std::string converted(const std::string& k, const Node* value, TypeInfo::ConstPointer to) {
        return value ? converted(k, exprInferredType(*value, types), to) : k;
    }
    // The return type of the body being walked: this function's, or a callee's walked in place.
    TypeInfo::ConstPointer retType = fd.type && !fd.type->fields.types.empty() ? fd.type->fields.types[0] : nullptr;
    // DECIDED CONDITIONS on this path: a condition value an enclosing `if` arm fixed. A later
    // branch on the same value is folded (GVN propagateEquality / CorrelatedValuePropagation).
    std::vector<std::pair<std::string, bool>> decided{};
    // 1 / 0 when `k` is known on this path, else -1. A != test is the negation of its ==.
    int decidedValue(const std::string& k) {
        if (k == "#0" || k == "#false") return 0;
        if (k == "#1" || k == "#true") return 1;
        auto lookup = [&](const std::string& q) -> int {
            for (const auto& [dk, dv] : decided) if (dk == q) return dv ? 1 : 0;
            return -1;
        };
        const int d = lookup(k);
        if (d >= 0) return d;
        for (const char* ne : {"!=@(", "!=("}) {
            const std::string n = ne;
            if (k.rfind(n, 0) != 0) continue;
            const int eq = lookup("==" + k.substr(2));
            if (eq >= 0) return 1 - eq;
        }
        if (k.rfind("!(", 0) == 0 && k.back() == ')') {
            const int inner = lookup(unhandle(k.substr(2, k.size() - 3)));
            if (inner >= 0) return 1 - inner;
        }
        return -1;
    }
    // Everything available at one program point, for the joins of control flow. `ret` is the
    // value a `return` left, for a callee walked in place.
    struct State {
        std::vector<Addr> mem;
        PureBits pure;
        std::unordered_map<ISymbol, std::string> vals;
        bool hasPending = false;
        Addr pending;
        int pendingHow = -2;
        std::vector<std::pair<std::string, bool>> decided;
        std::string ret;
    };
    State save() {
        e.stateCopied += static_cast<long long>(known.size() + vals.size());
        return State{known, pure, vals, hasPending, pending, pendingHow, decided, std::string()};
    }
    void restore(const State& s) {
        known = s.mem;
        pure = s.pure;
        vals = s.vals;
        hasPending = s.hasPending;
        pending = s.pending;
        pendingHow = s.pendingHow;
        decided = s.decided;
        zeroRun.active = false;
    }
    // The meet at a join: what every incoming path has available, and a name whose value
    // differs between paths gets a fresh one (the phi). No path at all: unreachable. Two
    // paths each ending in a store to one address sink it into the join, as one store.
    void meet(const std::vector<State>& paths) {
        known.clear();
        pure.clear();
        decided.clear();
        endStoreMerges();
        if (paths.empty()) return;
        for (const auto& d : paths[0].decided) {
            bool all = true;
            for (size_t j = 1; j < paths.size() && all; ++j)
                all = std::find(paths[j].decided.begin(), paths[j].decided.end(), d) !=
                      paths[j].decided.end();
            if (all) decided.push_back(d);
        }
        for (const auto& k : paths[0].mem) {
            bool all = true;
            for (size_t j = 1; j < paths.size() && all; ++j) {
                bool found = false;
                for (const auto& o : paths[j].mem)
                    if (o.sameAddress(k) && o.value == k.value) found = true;
                all = found;
            }
            if (all) known.push_back(k);
        }
        // Available after the join only if every path computed it.
        pure = paths[0].pure;
        for (size_t j = 1; j < paths.size(); ++j) {
            const PureBits& other = paths[j].pure;
            if (pure.size() > other.size()) pure.resize(other.size());
            for (size_t w = 0; w < pure.size(); ++w) pure[w] &= other[w];
        }
        vals = paths[0].vals;
        for (size_t j = 1; j < paths.size(); ++j) {
            for (const auto& [name, v] : paths[j].vals) {
                auto it = vals.find(name);
                if (it == vals.end() || it->second != v) vals[name] = fresh();
            }
            for (auto& [name, v] : vals)
                if (!paths[j].vals.count(name)) v = fresh();
        }
        if (paths.size() == 2 && paths[0].hasPending && paths[1].hasPending &&
            paths[0].pending.sameAddress(paths[1].pending)) {
            refund(paths[1].pendingHow);
            Addr s = paths[0].pending;
            if (s.value != paths[1].pending.value) s.value = fresh();
            known.erase(std::remove_if(known.begin(), known.end(),
                                       [&](const Addr& k) { return k.sameAddress(s); }), known.end());
            known.push_back(s);
            hasPending = true;
            pending = s;
            pendingHow = paths[0].pendingHow;
        }
    }

    // A pointer an access goes THROUGH, as a value: naming it there is not an escape.
    std::string pointerValue(const Node& p) {
        return p.kind == NodeKind::IDENTIFIER ? valOf(p.identifier.name) : rv(p);
    }

    // Where a member / built-in index / deref goes, charging the computed parts of its address
    // (index values -- a GEP folds into the addressing mode -- and the pointer it goes through).
    // `param`: the SROA parameter the address is a constant offset from.
    struct Access { Addr addr; int param = -1; };
    Access access(const Node& n) {
        Access a;
        std::vector<std::string> steps;
        std::vector<long long> offsets;
        bool constOffset = true;
        const Node* c = &n;
        const Node* ptr = nullptr;
        for (;;) {
            if (c->kind == NodeKind::MEMBER_ACCESS && c->memberAccess.object) {
                steps.push_back(std::string(".") + c->memberAccess.member.c_str());
                const Node& o = *c->memberAccess.object;
                offsets.push_back(-1);
                if (auto ot = exprInferredType(o, types)) {
                    ot = ot->unwrap();
                    if (ot->isPointer() && ot->base) ot = ot->base->unwrap();
                    for (size_t f = 0; f < ot->fields.names.size() && f < ot->fields.offsets.size(); ++f)
                        if (ot->fields.names[f] == c->memberAccess.member)
                            offsets.back() = static_cast<long long>(ot->fields.offsets[f]);
                }
                if (isPtr(o)) { ptr = &o; break; }
                c = &o;
            } else if (c->kind == NodeKind::INDEX && !isCallOperator(c->index.resolvedOp) && c->index.array) {
                offsets.push_back(-1);
                std::string k;
                for (const auto& ix : c->index.indices) {
                    if (ix && (ix->kind == NodeKind::LITERAL || ix->kind == NodeKind::CHAR_LITERAL)) {
                        k += std::string("[#") + (ix->kind == NodeKind::LITERAL
                                 ? ix->literal.value.c_str() : ix->charLiteral.value.c_str()) + "]";
                    } else {
                        constOffset = false;
                        // A signed index under 64 bits is sign-extended (widenSignedIndex); an
                        // unsigned one is trusted to be zero-extended already.
                        std::string ik = ix ? rv(*ix) : fresh();
                        const auto it = ix ? exprInferredType(*ix, types) : nullptr;
                        if (it && types.isIntegral(it) && types.isSigned(it))
                            ik = converted(ik, it, types.builtins().t_i64);
                        k += "[" + opnd(ik) + "]";
                    }
                }
                steps.push_back(k);
                const Node& o = *c->index.array;
                if (isPtr(o)) { ptr = &o; break; }
                c = &o;
            } else if (c->kind == NodeKind::UNARY && c->unary.lexeme == sym::OP_STAR && c->unary.operand) {
                steps.push_back("*");
                offsets.push_back(-1);
                ptr = c->unary.operand.get();
                break;
            } else {
                break;
            }
        }
        std::reverse(steps.begin(), steps.end());
        std::reverse(offsets.begin(), offsets.end());
        std::string base;
        bool local;   // a local aggregate's storage, which SROA splits unless indexed variably
        if (ptr) {
            base = pointerValue(*ptr);
            local = isLocalAddrKey(base);
        } else if (c->kind == NodeKind::IDENTIFIER && addrBound.count(c->identifier.name)) {
            // Bound to an address: the memory it names, unless that is a local's own
            // storage, which is the local itself.
            base = valOf(c->identifier.name);
            local = isLocalAddrKey(base);
            if (local) base = base.substr(1);
        } else if (c->kind == NodeKind::IDENTIFIER) {
            base = valOf(c->identifier.name);
            // A by-address parameter is memory; any other named aggregate -- a local, or a
            // parameter passed in registers -- is not.
            local = sroaOfKey(base) < 0 && !isGlobalKey(base) && !(isParamKey(base) && isPtr(*c));
        } else {
            base = rv(*c);    // an aggregate produced by an expression: a temporary
            local = true;
        }
        const int p = sroaOfKey(base);
        if (p >= 0 && !local) {
            // A variable GEP disables SROA (visitGetElementPtr).
            if (constOffset) a.param = p; else disableSroa(p, base);
        }
        a.addr.base = base;
        a.addr.steps = std::move(steps);
        a.addr.offsets = std::move(offsets);
        a.addr.type = exprInferredType(n, types);
        a.addr.ssa = local && constOffset;
        return a;
    }
    // `*p` for a pointer-typed lvalue: `=` and the compound assignments write THROUGH a
    // pointer rather than rebinding it (`=@` rebinds).
    Access derefAccess(const Node& p) {
        Access a;
        a.addr.base = pointerValue(p);
        a.addr.steps = {"*"};
        a.addr.offsets = {-1};
        auto t = exprInferredType(p, types);
        a.addr.type = t ? t->unwrap()->base : nullptr;
        a.addr.ssa = isLocalAddrKey(a.addr.base);
        if (!a.addr.ssa) a.param = sroaOfKey(a.addr.base);
        return a;
    }
    // Charges one access; returns what it was charged to (see refund).
    int charge(const Access& a) {
        if (a.addr.ssa) { opTrace("mem-ssa", a.addr.key(), 0, -2); return -2; }
        if (a.param >= 0) {
            e.sroaByParam[static_cast<size_t>(a.param)] += instr;
            opTrace("mem", a.addr.key(), instr, a.param);
            return a.param;
        }
        e.cost += instr;
        opTrace("mem", a.addr.key(), instr, -1);
        return -1;
    }
    std::string loadAt(const Access& a) {
        e.knownScanned += static_cast<long long>(known.size());
        if (static_cast<int>(known.size()) > e.knownMax) e.knownMax = static_cast<int>(known.size());
        for (const auto& k : known) if (k.sameAddress(a.addr)) return k.value;
        const int how = charge(a);
        if (how != -2) endStoreMerges();
        Addr rec = a.addr;
        // Numbered: the same address loaded again after a clobber is a different value.
        rec.value = "ld" + std::to_string(freshCount++) + "(" + opnd(a.addr.key()) + ")";
        loadCharge[rec.value] = how;
        known.push_back(rec);
        return rec.value;
    }
    // The byte range a store covers from its base, when its path is constant fields only.
    bool fieldRange(const Addr& a, long long& lo, long long& hi) {
        lo = 0;
        for (size_t i = 0; i < a.steps.size(); ++i) {
            if (a.steps[i][0] != '.' || a.offsets[i] < 0) return false;
            lo += a.offsets[i];
        }
        if (!a.type || a.type->size == 0) return false;
        hi = lo + static_cast<long long>(a.type->size);
        return true;
    }
    void storeAt(const Access& a, const std::string& v) {
        escape(v);
        const int how = charge(a);
        if (!dry.empty()) dry.back().stores.push_back(a.addr);
        e.knownScanned += static_cast<long long>(known.size());
        if (static_cast<int>(known.size()) > e.knownMax) e.knownMax = static_cast<int>(known.size());
        known.erase(std::remove_if(known.begin(), known.end(),
                                   [&](const Addr& k) { return mayAlias(k, a.addr); }), known.end());
        Addr rec = a.addr;
        rec.value = v;
        known.push_back(rec);
        if (how == -2) return;
        hasPending = true;
        pending = rec;
        pendingHow = how;

        long long lo = 0;
        long long hi = 0;
        const bool zero = v == "#0" || v == "#null" || v == "#false";
        if (!zero || !fieldRange(a.addr, lo, hi)) { zeroRun.active = false; return; }
        const bool extends = zeroRun.active && zeroRun.base == a.addr.base && zeroRun.how == how &&
                             (lo == zeroRun.hi || hi == zeroRun.lo);
        if (!extends) {
            zeroRun = ZeroRun{a.addr.base, lo, hi, 1, how, false, true};
            return;
        }
        zeroRun.lo = std::min(zeroRun.lo, lo);
        zeroRun.hi = std::max(zeroRun.hi, hi);
        ++zeroRun.stores;
        if (zeroRun.merged) {
            refund(how);
        } else if (zeroRun.stores >= 4 || zeroRun.hi - zeroRun.lo >= 16) {
            for (int k = 1; k < zeroRun.stores; ++k) refund(how);
            zeroRun.merged = true;
        }
    }
    std::string load(const Node& n) { return loadAt(access(n)); }

    // Can control leave this statement at its end? Not after a jump or a divergence.
    bool fallsThrough(const Node& s) {
        switch (s.kind) {
        case NodeKind::RETURN_STMT: case NodeKind::BREAK_STMT: case NodeKind::CONTINUE_STMT:
            return false;
        case NodeKind::BLOCK:
            for (auto it = s.block.statements.rbegin(); it != s.block.statements.rend(); ++it)
                if (*it) return fallsThrough(**it);
            return true;
        case NodeKind::IF_STMT:
            return !s.ifStmt.thenBranch || !s.ifStmt.elseBranch ||
                   fallsThrough(*s.ifStmt.thenBranch) || fallsThrough(*s.ifStmt.elseBranch);
        default:
            return !alwaysDiverges(s);
        }
    }

    // For a callee walked in place, the states its `return`s leave, joined where its call
    // completes.
    std::vector<std::vector<State>> exits{};
    std::vector<const CallableInfo*> chain{};
    // A callee the bottom-up inliner expands, walked in place with its parameters bound to
    // the argument values. Recursion, or a chain deeper than any real one, charges the
    // callee's own estimate instead.
    std::string expandInPlace(const CallableInfo* callee, const std::vector<std::string>& keys,
                              int standalone) {
        const Node* decl = callee->declAst;
        const bool walkable = decl && decl->kind == NodeKind::FUNCTION_DECL &&
            decl->functionDecl.body && decl->functionDecl.body.get() != fd.body && chain.size() < 8 &&
            std::find(chain.begin(), chain.end(), callee) == chain.end();
        if (!walkable) {
            e.cost += standalone;
            forgetMemory();
            return fresh();
        }
        ++inPlaceWalks;
        const auto& cfd = decl->functionDecl;
        const auto savedVals = vals;
        const auto savedAddrBound = addrBound;
        const size_t savedLocals = locals.size();
        const char* savedFn = curFn;
        const TypeInfo::ConstPointer savedRet = retType;
        retType = cfd.type && !cfd.type->fields.types.empty() ? cfd.type->fields.types[0] : nullptr;
        for (size_t i = 0; i < cfd.paramNames.size(); ++i) {
            vals[cfd.paramNames[i]] = i < keys.size() ? keys[i] : fresh();
            if (byAddressParam(cfd.type, i)) addrBound.insert(cfd.paramNames[i]);
            else addrBound.erase(cfd.paramNames[i]);
        }
        declared(*cfd.body);
        chain.push_back(callee);
        exits.emplace_back();
        curFn = cfd.name.c_str();
        stmt(*cfd.body);
        std::vector<State> paths = std::move(exits.back());
        exits.pop_back();
        chain.pop_back();
        if (fallsThrough(*cfd.body)) paths.push_back(save());
        // GUARD-EXIT THREADING. Two exits split by one condition, one returning a constant --
        // `if (p ==@ null) { return 0; }` in an accessor -- are what JumpThreading duplicates
        // the caller's continuation across: the constant exit's copy folds, so what remains to
        // price is the continuation on the OTHER exit's state, with its condition decided.
        std::string retKey;
        bool threaded = false;
        if (threading && paths.size() == 2) {
            for (int ci = 0; ci < 2 && !threaded; ++ci) {
                const State& c = paths[static_cast<size_t>(ci)];
                const State& o = paths[static_cast<size_t>(1 - ci)];
                if (c.ret.size() < 2 || c.ret[0] != '#' || o.ret.empty()) continue;
                bool split = false;
                for (const auto& [ck, cv] : c.decided)
                    for (const auto& [ok, ov] : o.decided)
                        if (ck == ok && cv != ov) split = true;
                if (!split) continue;
                restore(o);
                endStoreMerges();
                retKey = o.ret;
                threaded = true;
                opTrace("thread", o.ret, 0, -1);
            }
        }
        if (!threaded) {
            meet(paths);
            bool same = threading && !paths.empty() && !paths[0].ret.empty();
            for (const auto& p : paths) if (p.ret != paths[0].ret) same = false;
            if (same) retKey = paths[0].ret;
        }
        vals = savedVals;
        addrBound = savedAddrBound;
        locals.resize(savedLocals);
        curFn = savedFn;
        retType = savedRet;
        sweepUnreachableLocals(retKey);
        return retKey.empty() ? fresh() : retKey;
    }
    // A known entry of a local nothing can reach again is dropped. An aggregate local's storage
    // ("L<n>") is an SSA base: its entries are found and killed only through that base
    // (mayAlias: SSA against memory never, SSA against SSA only on the same base), and the base
    // is reached only through a name bound to it (`vals`, which holds every enclosing frame's
    // names), a pointer to it ("&L<n>", a stored value), the value a callee returns, or a merge
    // in flight (the pending store, the zero run). A callee walked in place leaves its locals
    // behind when it returns; kept, they made `known` -- scanned by every load and store, copied
    // at every exit -- grow with the body, and the walk quadratic in its inlined calls (a body
    // of 800 dd steps: 2.8 s; auto_inline_improvements.md 17). Swept when `known` has doubled
    // since the last sweep, so the sweep is amortized over the entries it removes.
    size_t sweptSize = 0;
    void sweepUnreachableLocals(const std::string& retKey) {
        static const bool sweep = kInlineCostSweep.asBool();
        if (!sweep || known.size() < 64 || known.size() < 2 * sweptSize) return;
        std::unordered_set<std::string> live;
        auto note = [&](const std::string& v) {
            if (v.empty()) return;
            live.insert(v[0] == '&' ? v.substr(1) : v);
        };
        for (const auto& nv : vals) note(nv.second);
        for (const auto& k : known) note(k.value);
        note(retKey);
        if (hasPending) note(pending.base);
        if (zeroRun.active) note(zeroRun.base);
        auto isLocalStorage = [](const std::string& b) {
            return b.size() > 1 && b[0] == 'L' && b[1] >= '0' && b[1] <= '9';
        };
        known.erase(std::remove_if(known.begin(), known.end(),
                                   [&](const Addr& k) {
                                       return k.ssa && isLocalStorage(k.base) && !live.count(k.base);
                                   }),
                    known.end());
        sweptSize = known.size();
    }

    // A body call. A memory intrinsic is one instruction (visitCallBase). A callee the
    // bottom-up inliner expands here -- inline, or passing the loop-site price at this site --
    // is walked in place. Anything else is onLoweredCall's price, and its arguments escape. A
    // null argument is one the lowering supplies (an iterator protocol call).
    const CallableRegistry::Builtins& bi = callables.builtins();
    // `envArgs`: arguments the lowering adds that the source does not show (a closure's
    // environment), which an indirect call still sets up.
    std::string callCost(const CallableInfo* callee, const std::vector<const Node*>& args,
                         size_t envArgs) {
        const bool memIntrinsic = callee &&
            (callee == bi.mem_copy || callee == bi.mem_set || callee == bi.mem_move);
        if (callee && (callee->kind == CallableInfo::ImplKind::IR_OP || memIntrinsic)) {
            e.cost += instr;
            for (size_t i = 0; i < args.size(); ++i)
                if (args[i])
                    converted(rv(*args[i]), args[i],
                              i + 1 < callee->signature.size() ? callee->signature[i + 1] : nullptr);
            if (memIntrinsic) forgetMemory();
            return fresh();
        }
        // Argument values. A name, or a local passed by address, is bound without escaping;
        // whether it escapes depends on what the callee does with it.
        const TypeInfo::Signature* sig = callee ? &callee->signature : nullptr;
        std::vector<std::string> keys(args.size());
        for (size_t i = 0; i < args.size(); ++i) {
            const Node* a = args[i];
            if (!a) { keys[i] = fresh(); continue; }
            const auto pt = sig && i + 1 < sig->size() ? (*sig)[i + 1] : nullptr;
            const bool byAddress = pt && (pt->unwrap()->isPointer() || types.passByPointer(pt));
            if (a->kind == NodeKind::UNARY && a->unary.lexeme == sym::OP_AMPERSAND &&
                a->unary.operand && a->unary.operand->kind == NodeKind::IDENTIFIER)
                keys[i] = addressOf(a->unary.operand->identifier.name);
            else if (a->kind == NodeKind::IDENTIFIER)
                keys[i] = byAddress && !isPtr(*a) ? addressOf(a->identifier.name)
                                                  : converted(valOf(a->identifier.name), a, pt);
            else if (addrBinding && byAddress && !isPtr(*a) &&
                     (a->kind == NodeKind::MEMBER_ACCESS ||
                      (a->kind == NodeKind::INDEX && !isCallOperator(a->index.resolvedOp)) ||
                      (a->kind == NodeKind::UNARY && a->unary.lexeme == sym::OP_STAR))) {
                // An aggregate lvalue passed by address is its ADDRESS, not a load of it: a
                // constant path from a parameter stays that parameter's (sroaOfKey reads it),
                // a local's field is "&L<n>...", anything else is memory reached by value.
                const Access acc = access(*a);
                const std::string k = acc.addr.key();
                keys[i] = acc.addr.ssa || !isParamKey(k) ? "&" + k : k;
            } else {
                keys[i] = converted(rv(*a), a, pt);
                // An aggregate temporary (a call's result, "L<n>") passed by address is its
                // storage's address, as a named local's is: its fields, just stored, are known,
                // and a read of one through the parameter is no load (the result slot of
                // `cross(u, v)` passed to `*` is SROA'd once both expand).
                static const bool tempAddr = kInlineCostTempAddr.asBool();
                if (tempAddr && addrBinding && byAddress && !isPtr(*a) && isLocalKey(keys[i])) keys[i] = "&" + keys[i];
            }
        }
        if (expandInlinable && callee && callee->inlineAtLoop.cost >= 0 && !tc.inInlineCycle(callee) &&
            (callee->isInline || callee->inlineHotOnly)) {
            // The decision this inner site gets, by the rule that will decide it: outside any
            // loop when the body is priced for such a site and no loop of the walk encloses
            // the call, else the loop rule -- each from the callee's price under that rule and
            // the SROA its arguments earn.
            const int innerCallsite = InlineCostUnits::siteCredit(types, callee->signature);
            auto standaloneOf = [&](const InlinePrice& p, int& saved) {
                saved = 0;
                for (size_t i = 0; i < keys.size() && i < p.sroaCost.size(); ++i)
                    if (sroaOfKey(keys[i]) >= 0 || isLocalAddrKey(keys[i])) saved += p.sroaCost[i];
                return p.cost - saved;
            };
            // The site's hints, as IRGen reads them (InlineSiteArgs).
            const bool fastPathCallee = callee->inlineFastPath != CallableInfo::FastPathShape::None;
            bool constantArg = false;
            for (const std::string& k : keys) if (constantKey(k)) constantArg = true;
            auto expandsUnder = [&](bool outside, int standalone) {
                if (callee->isInline) return true;
                if (outside)
                    return InlineCostUnits::outsideLoopAdmits(standalone - innerCallsite, false, fastPathCallee,
                                                             constantArg);
                return standalone - innerCallsite <
                       std::max(1, InlineCostUnits::threshold(callee->inlineAtLoop.singleBlock));
            };
            const bool siteOutside = InlineCostUnits::outsideLoopRule() && loopNest == 0;
            const bool here = outsideLoop && siteOutside;
            int saved = 0;
            const int standalone = standaloneOf(callee->inlinePrice(here), saved);
            const bool expands = expandsUnder(here, standalone);
            // The loop-site walk notes where an outside-loop site would emit this call otherwise:
            // decided the other way, or expanded at another price. Only then does the body need
            // its own outside-loop walk.
            // What the outside-loop rule would charge here instead, when the loop walk expands:
            // the call, or the callee's outside-loop price (what that rule decides by).
            static const bool outsidePrice = kInlineOutsideLoopPrice.asBool();
            const bool noteOutside = outsidePrice && !outsideLoop && siteOutside;
            int outsideCharge = innerCallsite;
            if (noteOutside) {
                int saved0 = 0;
                const int standalone0 = standaloneOf(callee->inlineOutsideLoop, saved0);
                const bool expands0 = expandsUnder(true, standalone0);
                if (expands0 != expands || (expands && standalone0 != standalone)) e.outsideLoopDiffers = true;
                if (expands0) outsideCharge = standalone0;
            }
            const int innerThreshold = here ? -1 : std::max(1, InlineCostUnits::threshold(callee->inlineAtLoop.singleBlock));
            nestedTrace(callee, standalone, saved, innerCallsite, innerThreshold, expands);
            if (expands) {
                std::string bound;
                for (const auto& k : keys) bound += (bound.empty() ? "" : ",") + k;
                opTrace("expand", std::string(callee->name.c_str()) + "(" + bound + ")", 0, -1);
                const int before = e.cost;
                std::string ret = expandInPlace(callee, keys, standalone);
                if (noteOutside) e.outsideLoopSavings += std::max(0, (e.cost - before) - outsideCharge);
                return ret;
            }
        } else if (expandInlinable && callee && probeOps && dry.empty()) {
            std::fprintf(stderr, "[size-probe] nested fn=%s in=%s callee=%s -> call (%s)\n",
                         curFn, fd.name.c_str(), callee->name.c_str(),
                         tc.inInlineCycle(callee) ? "same call cycle"
                         : tc.inlineFactsPending(callee) ? "not measured yet"
                         : !callee->isInline && !callee->inlineHotOnly ? "neither inline nor hot-only"
                         : "cost unknown");
        }
        static const bool indirectPrice = kInlineCostIndirectCall.asBool();
        const int site = callee ? InlineCostUnits::siteCredit(types, callee->signature)
            : indirectPrice ? InlineCostUnits::indirectCallCost(args.size() + envArgs)
            : InlineCostUnits::callsiteCost(args.size());
        e.cost += site;
        opTrace("call", callee ? callee->name.c_str() : "<indirect>", site, -1);
        for (const auto& k : keys) escape(k);
        forgetMemory();
        const std::string result = fresh();
        if (threading && callee &&
            (callee == bi.mem_alloc || callee == bi.mem_heap_alloc || callee == bi.mem_realloc))
            freshAllocs.insert(result);
        return result;
    }
    bool isNull(const Node* n) { return n && n->kind == NodeKind::NULL_LITERAL; }
    // The value into a register.
    std::string rv(const Node& n) {
        switch (n.kind) {
        case NodeKind::IDENTIFIER: {
            // A by-address object used as a value is READ from the memory it names: a load,
            // not an escape of the address (a closure parameter being called, an aggregate
            // being copied).
            if (addrBound.count(n.identifier.name)) return load(n);
            // A pointer used as a value -- passed, stored, returned, compared -- escapes.
            return escape(valOf(n.identifier.name));
        }
        case NodeKind::LITERAL: return std::string("#") + n.literal.value.c_str();
        case NodeKind::CHAR_LITERAL: return std::string("#") + n.charLiteral.value.c_str();
        case NodeKind::NULL_LITERAL: return "#null";
        case NodeKind::STRING_LITERAL: {
            std::string k = fresh();
            literalKeys.insert(k);
            return k;
        }
        case NodeKind::MEMBER_ACCESS:
            return load(n);
        case NodeKind::INDEX:
            if (isCallOperator(n.index.resolvedOp)) {
                std::vector<const Node*> args{n.index.array.get()};
                for (const auto& ix : n.index.indices) args.push_back(ix.get());
                return callCost(n.index.resolvedOp, args, 0);
            }
            return load(n);
        case NodeKind::UNARY:
            if (n.unary.lexeme == sym::OP_AMPERSAND) {
                if (!n.unary.operand) return fresh();
                if (n.unary.operand->kind == NodeKind::IDENTIFIER) {
                    return escape(addressOf(n.unary.operand->identifier.name));
                }
                const Access a = access(*n.unary.operand);
                // A constant-offset address inside an SROA parameter stays that parameter's
                // (visitGetElementPtr -> SROAArgValues): its key is one sroaOfKey maps back,
                // and what is an escape for the parameter disables through it.
                static const bool fieldAddr = kInlineCostFieldAddr.asBool();
                if (fieldAddr && a.param >= 0 && sroaOfKey(a.addr.key()) == a.param) return a.addr.key();
                disableSroa(a.param, a.addr.key());
                return "&" + a.addr.key();
            }
            if (n.unary.lexeme == sym::OP_STAR) return load(n);
            if (isCallOperator(n.unary.resolvedOp))
                return callCost(n.unary.resolvedOp, {n.unary.operand.get()}, 0);
            return pureOp(std::string(n.unary.lexeme.c_str()) + "(" +
                          opnd(escape(n.unary.operand ? rv(*n.unary.operand) : fresh())) + ")");
        case NodeKind::BINARY: {
            const Node* l = n.binary.left.get();
            const Node* r = n.binary.right.get();
            if (isCallOperator(n.binary.resolvedOp))
                return callCost(n.binary.resolvedOp, {l, r}, 0);
            const std::string op = n.binary.lexeme.c_str();
            if (sym::isAssignmentOp(n.binary.lexeme)) {
                std::string v = r ? rv(*r) : fresh();
                if (!l) return v;
                if (n.binary.lexeme != sym::OP_ASSIGN && n.binary.lexeme != sym::OP_ASSIGN_AT) escape(v);
                const bool rebind = n.binary.lexeme == sym::OP_ASSIGN_AT;
                const bool compound = !rebind && n.binary.lexeme != sym::OP_ASSIGN;
                if (!rebind) {
                    // At the target's type (genAssignmentOp), the pointee's through a pointer.
                    auto target = exprInferredType(*l, types);
                    if (target && isPtr(*l)) target = target->unwrap()->base;
                    v = converted(v, r, target);
                }
                if (!rebind && isPtr(*l)) {
                    const Access a = derefAccess(*l);
                    if (compound) v = pureOp(op + "(" + opnd(loadAt(a)) + "," + opnd(v) + ")");
                    storeAt(a, v);
                    return v;
                }
                if (l->kind == NodeKind::IDENTIFIER) {
                    if (compound) v = pureOp(op + "(" + opnd(valOf(l->identifier.name)) + "," + opnd(v) + ")");
                    // A GLOBAL is memory: storing an address there escapes it. Neither a local
                    // nor bound (a parameter, of this body or a callee walked in place) is one.
                    const ISymbol name = l->identifier.name;
                    if (globalsWritten.count(name) || (!isLocal(name) && !vals.count(name))) {
                        globalsWritten.insert(name);
                        escape(v);
                    }
                    vals[l->identifier.name] = v;
                    return v;
                }
                const Access a = access(*l);
                if (compound) v = pureOp(op + "(" + opnd(loadAt(a)) + "," + opnd(v) + ")");
                storeAt(a, v);
                return v;
            }
            if (n.binary.lexeme == sym::OP_PLUS_AT || n.binary.lexeme == sym::OP_MINUS_AT) {
                // Pointer arithmetic is a GEP, free once it folds into the addressing mode
                // (visitGetElementPtr / isGEPFree); a pointer DIFFERENCE is a sub and a shift.
                if (r && isPtr(*r)) e.cost += 2 * instr;
                const std::string kl = escape(l ? rv(*l) : fresh());
                const std::string kr = escape(r ? rv(*r) : fresh());
                // A constant step is a BYTE offset from the root, combined with any before it.
                auto lt = l ? exprInferredType(*l, types) : nullptr;
                if (lt) lt = lt->unwrap();
                if (threading && r && !isPtr(*r) && lt && lt->isPointer() && lt->base &&
                    lt->base->unwrap()->size > 0 && kr.size() > 1 && kr[0] == '#') {
                    char* end = nullptr;
                    const long long lit = std::strtoll(kr.c_str() + 1, &end, 10);
                    if (end && *end == '\0') {
                        std::string root;
                        long long off = 0;
                        splitGep(kl, root, off);
                        off += (n.binary.lexeme == sym::OP_PLUS_AT ? lit : -lit) *
                               static_cast<long long>(lt->base->unwrap()->size);
                        return off == 0 ? root : "gep@(" + opnd(root) + ",#" + std::to_string(off) + ")";
                    }
                }
                return "gep" + op + "(" + opnd(kl) + "," + opnd(kr) + ")";
            }
            if (n.binary.lexeme == sym::OP_AND || n.binary.lexeme == sym::OP_OR) {
                e.singleBlock = false;   // short-circuit: a conditional branch
                e.cost += instr;
                if (l) rv(*l);
                const State skipped = save();
                if (r) rv(*r);           // may not run
                meet({skipped, save()});
                return fresh();
            }
            // A compare against null keeps the address SROA-able (visitCmpInst -> handleSROA).
            auto operand = [&](const Node* o, const Node* other) {
                if (!o) return fresh();
                if (isNull(other) && o->kind == NodeKind::IDENTIFIER) return valOf(o->identifier.name);
                return rv(*o);
            };
            const std::string kl = operand(l, r);
            const std::string kr = operand(r, l);
            if (!isNull(l) && !isNull(r)) { escape(kl); escape(kr); }
            // A nonzero offset into an object is never null (InstSimplify, inbounds GEP), and
            // neither is a local's address.
            if (threading && (op == "==@" || op == "!=@") && (kr == "#null" || kl == "#null")) {
                const std::string p = kr == "#null" ? kl : kr;
                std::string root;
                long long off = 0;
                splitGep(p, root, off);
                if (off != 0 || isLocalAddrKey(p)) return op == "==@" ? "#0" : "#1";
            }
            // Each operand at the type the operation runs at (genBinaryNode): arithmetic at its
            // result type, a comparison at its operands' promoted type (intCompareType), or at
            // the other operand's own when one is a constant (intCompareTypeImm).
            const auto lt = l ? exprInferredType(*l, types) : nullptr;
            const auto rt = r ? exprInferredType(*r, types) : nullptr;
            TypeInfo::ConstPointer at = nullptr;
            if (!sym::isValueComparisonOp(n.binary.lexeme)) {
                at = exprInferredType(n, types);
            } else if (lt && rt && kl.rfind('#', 0) != 0 && kr.rfind('#', 0) != 0) {
                const TypeInfo* a = TypeRegistry::withoutConst(lt);
                const TypeInfo* b = TypeRegistry::withoutConst(rt);
                const bool numeric = (types.isIntegral(a) || types.isFloatingPoint(a)) &&
                                     (types.isIntegral(b) || types.isFloatingPoint(b));
                if (numeric) at = a == b ? a : types.promoteArithmetic(a, b);
            }
            return pureOp(op + "(" + opnd(converted(kl, lt, at)) + "," + opnd(converted(kr, rt, at)) + ")");
        }
        case NodeKind::PREFIX_INC_DEC: case NodeKind::SUFFIX_INC_DEC: {
            const bool prefix = n.kind == NodeKind::PREFIX_INC_DEC;
            const Node* t = n.incDec.operand.get();
            const CallableInfo* op = n.incDec.resolvedOp;
            if (isCallOperator(op)) return callCost(op, {t}, 0);
            if (!t) return fresh();
            // `++x` is `x + 1`, spelled as the binary form so the two meet in the CSE.
            const ISymbol incOp = n.incDec.op;
            const std::string arith = sym::isIncrementOp(incOp) ? "+" : "-";
            // `++p` on a pointer steps the value it points at; `++@p` steps p.
            const bool throughPointer = !sym::isPointerIncDecOp(incOp) && isPtr(*t);
            if (t->kind == NodeKind::IDENTIFIER && !throughPointer) {
                const std::string old = valOf(t->identifier.name);
                const std::string nv = pureOp(arith + "(" + opnd(old) + ",#1)");
                vals[t->identifier.name] = nv;
                return prefix ? nv : old;
            }
            const Access a = throughPointer ? derefAccess(*t) : access(*t);
            const std::string old = loadAt(a);
            const std::string nv = pureOp(arith + "(" + opnd(old) + ",#1)");
            storeAt(a, nv);
            return prefix ? nv : old;
        }
        case NodeKind::CAST_EXPR:
            if (!n.castExpr.operand) return fresh();
            return converted(rv(*n.castExpr.operand), n.castExpr.operand.get(), n.castExpr.targetType);
        case NodeKind::CALL: {
            if (callables.comptimeIntrinsicFor(n)) return fresh();   // folds to a constant
            if (CallableRegistry::isBitCastCall(n))                  // one register move
                return pureOp(std::string("bits:") + n.call.callee->identifier.explicitTypeArgs[0]->name.c_str() +
                              "(" + opnd(rv(*n.call.args[0])) + ")");
            std::vector<const Node*> args;
            for (const auto& a : n.call.args) args.push_back(a.get());
            size_t envArgs = 0;
            if (!n.call.resolvedCallable && n.call.callee) {                       // indirect
                rv(*n.call.callee);
                auto ct = exprInferredType(*n.call.callee, types);
                if (ct) ct = ct->unwrap();
                if (ct && ct->isPointer() && ct->base) ct = ct->base->unwrap();
                if (ct && ct->isClosure()) envArgs = 1;
            }
            return callCost(n.call.resolvedCallable, args, envArgs);
        }
        case NodeKind::IF_EXPR: {
            e.cost += instr;   // a select
            if (n.ifExpr.condition) rv(*n.ifExpr.condition);
            // Each arm at the expression's type (genIfExpr).
            const auto at = exprInferredType(n, types);
            const State before = save();
            if (n.ifExpr.thenBranch) converted(rv(*n.ifExpr.thenBranch), n.ifExpr.thenBranch.get(), at);
            const State afterThen = save();
            restore(before);
            if (n.ifExpr.elseBranch) converted(rv(*n.ifExpr.elseBranch), n.ifExpr.elseBranch.get(), at);
            meet({afterThen, save()});
            return fresh();
        }
        default:
            n.forEachChild([&](const Node& c) { rv(c); });
            return fresh();
        }
    }
    // A conditional branch (visitBranchInst: an unconditional one, or one on a constant, is
    // free), which also ends the single-block bonus (onBlockAnalyzed). Its compare is
    // charged by rv. With `keyOut` (an `if`), the condition's value key is handed back and a
    // condition already decided on this path folds: free, and the result names the arm taken
    // (1 then, 0 else); -1 is a real branch.
    int branch(const Node* c, std::string* keyOut) {
        if (c && c->kind == NodeKind::LITERAL) return -1;
        if (threading && keyOut) {
            *keyOut = c ? rv(*c) : fresh();
            const int d = decidedValue(*keyOut);
            if (d >= 0) {
                opTrace("branch-decided", *keyOut, 0, -1);
                return d;
            }
            e.singleBlock = false;
            e.cost += instr;
            opTrace("branch", *keyOut, instr, -1);
            endStoreMerges();   // the block ends here
            return -1;
        }
        e.singleBlock = false;
        e.cost += instr;
        opTrace("branch", "", instr, -1);
        if (c) rv(*c);
        endStoreMerges();   // the block ends here
        return -1;
    }
    // Is `name` read in `n` before it is assigned there, in evaluation order? Its value on
    // entry is then live into the region -- at a loop head, a phi.
    int firstUse(const Node& n, ISymbol name) {
        // 1 = read first, -1 = written first, 0 = neither
        if (n.kind == NodeKind::IDENTIFIER) return n.identifier.name == name ? 1 : 0;
        if (n.kind == NodeKind::BINARY && sym::isAssignmentOp(n.binary.lexeme) &&
            n.binary.left && n.binary.left->kind == NodeKind::IDENTIFIER &&
            n.binary.left->identifier.name == name) {
            if (sym::isCompoundAssignmentOp(n.binary.lexeme)) return 1;
            return n.binary.right && firstUse(*n.binary.right, name) == 1 ? 1 : -1;
        }
        if (n.kind == NodeKind::VAR_DECL && n.varDecl.name == name)
            return n.varDecl.init && firstUse(*n.varDecl.init, name) == 1 ? 1 : -1;
        int found = 0;
        n.forEachChild([&](const Node& c) { if (found == 0) found = firstUse(c, name); });
        return found;
    }
    // The names a region assigns: their values vary across its iterations.
    void assigned(const Node& n, std::vector<ISymbol>& out) {
        if (n.kind == NodeKind::BINARY && sym::isAssignmentOp(n.binary.lexeme) &&
            n.binary.left && n.binary.left->kind == NodeKind::IDENTIFIER)
            out.push_back(n.binary.left->identifier.name);
        else if ((n.kind == NodeKind::PREFIX_INC_DEC || n.kind == NodeKind::SUFFIX_INC_DEC) &&
                 n.incDec.operand && n.incDec.operand->kind == NodeKind::IDENTIFIER)
            out.push_back(n.incDec.operand->identifier.name);
        else if (n.kind == NodeKind::VAR_DECL) out.push_back(n.varDecl.name);
        else if (n.kind == NodeKind::RANGE_FOR_STMT) out.push_back(n.rangeForStmt.varName);
        n.forEachChild([&](const Node& c) { assigned(c, out); });
        for (size_t i = 0; i < out.size(); ++i)
            for (size_t j = out.size(); j-- > i + 1;)
                if (out[j] == out[i]) out.erase(out.begin() + static_cast<std::ptrdiff_t>(j));
    }
    // The states a `break` / `continue` leaves, per enclosing loop (a switch takes `break` too).
    std::vector<std::vector<State>> breaks{};
    std::vector<std::vector<State>> continues{};
    // Each frame's loop label, beside `breaks` / `continues` (empty for none, and for a switch).
    std::vector<ISymbol> breakLabels{};
    std::vector<ISymbol> continueLabels{};
    // The frame a jump labeled `label` (empty: the innermost) leaves its state in, or null.
    static std::vector<State>* jumpFrame(std::vector<std::vector<State>>& frames,
                                         const std::vector<ISymbol>& labels, ISymbol label) {
        for (size_t i = frames.size(); i > 0; --i)
            if (label.empty() || labels[i - 1] == label) return &frames[i - 1];
        return nullptr;
    }
    void pushJumpFrames(ISymbol label) {
        breaks.emplace_back();
        breakLabels.push_back(label);
        continues.emplace_back();
        continueLabels.push_back(label);
    }
    void popJumpFrames() {
        breaks.pop_back();
        breakLabels.pop_back();
        continues.pop_back();
        continueLabels.pop_back();
    }
    // A switch's cases join in any order: nothing in memory is known entering or leaving it,
    // a name it assigns holds an unknown value after it, and what it computes is not available
    // after it. Pure values computed BEFORE it stay available inside: they dominate.
    void opaqueRegion(const Node& region, const std::function<void()>& walk) {
        std::vector<ISymbol> names;
        assigned(region, names);
        const PureBits pureBefore = pure;
        known.clear();
        breaks.emplace_back();
        breakLabels.emplace_back();
        walk();
        breaks.pop_back();
        breakLabels.pop_back();
        for (ISymbol nm : names) vals[nm] = fresh();
        known.clear();
        pure = pureBefore;
    }
    // A loop as rotation, LICM and GVN leave it. At its head, a value known on entry that
    // nothing in the loop may clobber stays known (LICM hoists the load); one the body stores
    // and still holds at the back edge is carried around it in a register (load PRE: the
    // reload is a phi, free but a new value); everything else reloads each iteration. What
    // the body clobbers comes from a DRY RUN of it, all state restored after. A name the loop
    // assigns holds a new value each iteration; after the loop, what is known is what every
    // exit -- a `break`, or the head / end where the loop can leave -- has in common.
    // Loops of the walk enclosing the statement being walked, the body's own and those of callees
    // walked in place: a call there is at a loop site whatever site the body is priced for.
    int loopNest = 0;
    // Statements walked inside a callee walked in place, and in a loop's dry run; with the
    // in-place walks, added to the compile's counters once, when the walk ends.
    uint64_t stmtsInPlace = 0;
    uint64_t stmtsDry = 0;
    uint64_t inPlaceWalks = 0;
    void loopRegion(const Node& region, const std::function<void()>& head,
                    const std::function<void()>& body, bool exitsAtHead, bool exitsAtEnd) {
        ++loopNest;
        loopRegionWalk(region, head, body, exitsAtHead, exitsAtEnd);
        --loopNest;
    }
    void loopRegionWalk(const Node& region, const std::function<void()>& head,
                        const std::function<void()>& body, bool exitsAtHead, bool exitsAtEnd) {
        std::vector<ISymbol> names;
        assigned(region, names);
        const PureBits pureBefore = pure;
        const std::vector<Addr> entry = known;

        const int savedCost = e.cost;
        const std::vector<int> savedSroa = e.sroaByParam;
        const std::vector<bool> savedOff = sroaOff;
        const bool savedSingle = e.singleBlock;
        const State savedState = save();
        const size_t savedExits = exits.empty() ? 0 : exits.back().size();
        for (ISymbol nm : names) vals[nm] = fresh();
        dry.emplace_back();
        pushJumpFrames(region.loopLabelOf());
        head();
        body();
        const State latch = save();
        const bool soleBackEdge = continues.back().empty();
        std::vector<State> backEdge = std::move(continues.back());
        backEdge.push_back(latch);
        popJumpFrames();
        const Clobbers clobbers = std::move(dry.back());
        dry.pop_back();
        meet(backEdge);
        const std::vector<Addr> atBackEdge = known;
        e.cost = savedCost;
        e.sroaByParam = savedSroa;
        sroaOff = savedOff;
        e.singleBlock = savedSingle;
        restore(savedState);
        if (!exits.empty()) exits.back().resize(savedExits);

        // The head is a join of the entry and the back edge. A store to one address ending
        // both sinks into it as one store (mergeStoreIntoSuccessor), and a name both edges
        // bind to a load becomes one load through a phi of the addresses
        // (InstCombine::foldPHIArgLoadIntoPHI).
        if (soleBackEdge) {
            if (savedState.hasPending && latch.hasPending &&
                savedState.pending.sameAddress(latch.pending))
                refund(savedState.pendingHow);
            for (ISymbol nm : names) {
                if (firstUse(region, nm) != 1) continue;   // dead at the head: no phi
                auto in = savedState.vals.find(nm);
                auto back = latch.vals.find(nm);
                if (in == savedState.vals.end() || back == latch.vals.end()) continue;
                auto inLoad = loadCharge.find(in->second);
                auto backLoad = loadCharge.find(back->second);
                if (inLoad != loadCharge.end() && backLoad != loadCharge.end() &&
                    inLoad->second != -2 && backLoad->second != -2)
                    refund(inLoad->second);
            }
        }

        known.clear();
        for (const auto& k : entry) {
            bool clobbered = clobbers.allMemory && !k.ssa;
            for (const auto& s : clobbers.stores) if (mayAlias(s, k)) clobbered = true;
            if (!clobbered) { known.push_back(k); continue; }
            for (const auto& b : atBackEdge) {
                if (!b.sameAddress(k)) continue;
                Addr phi = k;
                phi.value = fresh();
                known.push_back(phi);
                break;
            }
        }
        for (ISymbol nm : names) vals[nm] = fresh();

        pushJumpFrames(region.loopLabelOf());
        head();
        std::vector<State> outs;
        if (exitsAtHead) outs.push_back(save());
        body();
        if (exitsAtEnd) outs.push_back(save());
        for (auto& b : breaks.back()) outs.push_back(std::move(b));
        popJumpFrames();
        meet(outs);
        for (ISymbol nm : names) vals[nm] = fresh();
        pure = pureBefore;
    }
    // An iterator-protocol call the lowering makes, with no argument nodes of its own.
    void protocolCall(const CallableInfo* ci) {
        if (!ci) return;
        const size_t arity = ci->signature.empty() ? 0 : ci->signature.size() - 1;
        callCost(ci, std::vector<const Node*>(arity, nullptr), 0);
    }
    // inline-size-probe: what each statement adds, so a body's cost can be read line by line.
    void traced(const Node& s, const std::function<void()>& walk) {
        if (!probe || !dry.empty()) { walk(); return; }
        int before = e.cost;
        for (int v : e.sroaByParam) before += v;
        walk();
        int after = e.cost;
        for (int v : e.sroaByParam) after += v;
        std::fprintf(stderr, "[size-probe] stmt fn=%s in=%s line=%d +%d known=%zu\n",
                     curFn, fd.name.c_str(), s.line, after - before, known.size());
    }
    void stmt(const Node& s) {
        // LLVM's shouldStop: once the cost passes what any site could admit, the rest of the
        // body cannot change a decision. Not inside a loop's dry run, whose cost is put back.
        if (!e.stopped && dry.empty() && e.cost >= stopAt) e.stopped = true;
        if (e.stopped) return;
        ++e.stmtsWalked;
        if (!chain.empty()) ++stmtsInPlace;
        if (!dry.empty()) ++stmtsDry;
        switch (s.kind) {
        case NodeKind::BLOCK: for (const auto& c : s.block.statements) if (c) stmt(*c); return;
        case NodeKind::VAR_DECL:
            traced(s, [&] {
                const auto vt = s.varDecl.typeInfo;
                std::string k = s.varDecl.init ? converted(rv(*s.varDecl.init), s.varDecl.init.get(), vt) : fresh();
                if (vt && !vt->unwrap()->isPointer() && vt->isInlineComposite())
                    k = "L" + std::to_string(freshCount++);   // an aggregate's own storage
                vals[s.varDecl.name] = k;
            });
            return;
        case NodeKind::EXPR_STMT: traced(s, [&] { if (s.exprStmt.expr) rv(*s.exprStmt.expr); }); return;
        case NodeKind::RETURN_STMT: {
            std::string rk;
            traced(s, [&] {
                if (s.returnStmt.value)
                    rk = converted(rv(*s.returnStmt.value), s.returnStmt.value.get(), retType);
            });
            if (!exits.empty()) {
                State st = save();
                st.ret = rk;
                exits.back().push_back(st);
            }
            return;
        }
        case NodeKind::IF_STMT: {
            // What is known after the `if` is what every arm that reaches the join knows;
            // an arm ending in a jump or a divergence does not reach it. Inside an arm its
            // condition is decided; a condition already decided walks only the arm taken.
            std::string ck;
            int taken = -1;
            traced(s, [&] { taken = branch(s.ifStmt.condition.get(), &ck); });
            const Node* arms[2] = {s.ifStmt.thenBranch.get(), s.ifStmt.elseBranch.get()};
            if (taken >= 0) {
                const Node* live = arms[taken ? 0 : 1];
                if (live) stmt(*live);
                if (live && !fallsThrough(*live)) meet({});
                return;
            }
            const State before = save();
            std::vector<State> joining;
            for (size_t ai = 0; ai < 2; ++ai) {
                restore(before);
                if (threading && !ck.empty()) decided.push_back({ck, ai == 0});
                if (arms[ai]) stmt(*arms[ai]);
                if (!arms[ai] || fallsThrough(*arms[ai])) joining.push_back(save());
            }
            meet(joining);
            return;
        }
        case NodeKind::WHILE_STMT: {
            const Node* c = s.whileStmt.condition.get();
            loopRegion(s, [&] { traced(s, [&] { branch(c, nullptr); }); },
                       [&] { if (s.whileStmt.body) stmt(*s.whileStmt.body); },
                       !(c && c->kind == NodeKind::LITERAL), false);
            return;
        }
        case NodeKind::DO_STMT:
            loopRegion(s, [] {},
                       [&] {
                           if (s.doStmt.body) stmt(*s.doStmt.body);
                           branch(s.doStmt.condition.get(), nullptr);
                       },
                       false, true);
            return;
        case NodeKind::FOR_STMT: {
            if (s.forStmt.init) stmt(*s.forStmt.init);
            const Node* c = s.forStmt.condition.get();
            loopRegion(s, [&] { branch(c, nullptr); },
                       [&] {
                           if (s.forStmt.body) stmt(*s.forStmt.body);
                           if (s.forStmt.increment) rv(*s.forStmt.increment);
                       },
                       c && c->kind != NodeKind::LITERAL, false);
            return;
        }
        case NodeKind::RANGE_FOR_STMT:
            if (s.rangeForStmt.start) rv(*s.rangeForStmt.start);
            if (s.rangeForStmt.end) rv(*s.rangeForStmt.end);
            loopRegion(s,
                       [&] {
                           branch(nullptr, nullptr);
                           e.cost += 2 * instr;   // the compare and the increment
                       },
                       [&] { if (s.rangeForStmt.body) stmt(*s.rangeForStmt.body); },
                       true, false);
            return;
        case NodeKind::FOREACH_STMT: {
            const auto& f = s.forEachStmt;
            if (f.source) rv(*f.source);
            protocolCall(f.iterBegin);
            protocolCall(f.iterEnd);
            loopRegion(s,
                       [&] {
                           branch(nullptr, nullptr);
                           if (f.iterBegin) {
                               protocolCall(f.iterNeq);
                               protocolCall(f.iterAccess);
                               protocolCall(f.iterValue);
                           } else {
                               e.cost += 3 * instr;   // a pointer cursor: load, compare, increment
                           }
                       },
                       [&] {
                           if (f.body) stmt(*f.body);
                           protocolCall(f.iterAdvance);
                       },
                       true, false);
            return;
        }
        case NodeKind::SWITCH_STMT: {
            // onFinalizeSwitch, with every case a cluster and the default reachable.
            const int cases = static_cast<int>(s.switchStmt.cases.size());
            e.singleBlock = false;
            e.cost += cases <= 3 ? cases * 2 * instr : cases * instr + 4 * instr;
            if (s.switchStmt.expr) rv(*s.switchStmt.expr);
            opaqueRegion(s, [&] {
                for (const auto& c : s.switchStmt.cases) for (const auto& b : c.body) if (b) stmt(*b);
            });
            return;
        }
        case NodeKind::BREAK_STMT:
            if (auto* f = jumpFrame(breaks, breakLabels, s.breakStmt.label)) f->push_back(save());
            return;
        case NodeKind::CONTINUE_STMT:
            if (auto* f = jumpFrame(continues, continueLabels, s.continueStmt.label)) f->push_back(save());
            return;
        case NodeKind::FALLTHROUGH_STMT:
            return;
        case NodeKind::ASM_BLOCK:
            // An inline-asm call: its operand setup and the call (inline-asm-instr-cost is 0).
            e.cost += instr * (1 + static_cast<int>(s.asmBlock.constraints.size()));
            forgetMemory();
            return;
        default:
            s.forEachChild([&](const Node& c) { stmt(c); });
            return;
        }
    }

    void run() {
        for (size_t i = 0; i < params.size() && fd.type && i + 1 < fd.type->fields.types.size(); ++i) {
            auto pt = fd.type->fields.types[i + 1];
            if (!pt) continue;
            if (types.passByPointer(pt)) { sroaParam[i] = true; continue; }
            if (pt->unwrap()->isPointer() && !(fd.body && fd.body->writesParam(params[i], true, types)))
                sroaParam[i] = true;
        }
        e.sroaByParam.assign(params.size(), 0);
        if (fd.body) declared(*fd.body);
        for (size_t i = 0; i < params.size(); ++i) vals[params[i]] = "p" + std::to_string(i);
        for (size_t i = 0; i < params.size(); ++i)
            if (byAddressParam(fd.type, i)) addrBound.insert(params[i]);

        if (fd.body) stmt(*fd.body);
        for (const auto& k : known) (k.ssa ? e.knownSsaEnd : e.knownMemEnd) += 1;
        using compile_timing::BodyCounter;
        compile_timing::bumpBodyCounterBy(BodyCounter::InlineStmt, static_cast<uint64_t>(e.stmtsWalked));
        compile_timing::bumpBodyCounterBy(BodyCounter::InlineStmtInPlace, stmtsInPlace);
        compile_timing::bumpBodyCounterBy(BodyCounter::InlineStmtDry, stmtsDry);
        compile_timing::bumpBodyCounterBy(BodyCounter::InlineInPlace, inPlaceWalks);
        // `cost` is the price at a site passing no local's address; a disabled parameter's
        // accesses stay in it everywhere (onDisableSROA).
        for (size_t i = 0; i < params.size(); ++i) {
            e.cost += e.sroaByParam[i];
            if (sroaOff[i]) e.sroaByParam[i] = 0;
        }
        e.sroaOffByParam = sroaOff;
    }
};

TypeChecker::CostedDecl TypeChecker::costedDecl(const FunctionDeclData& fd) {
    return CostedDecl{fd.name, fd.type, fd.paramNames, fd.body.get()};
}

void TypeChecker::estimateInlineCost(const CostedDecl& fd, bool expandInlinable, bool outsideLoop,
                                     int stopAt, InlineCostEstimate& e) const {
    static const bool addrBinding = kInlineCostAddrBinding.asBool();
    // The callee's own JumpThreading / GVN / InstSimplify, as the simplified IR LLVM prices
    // shows them: see decided conditions, guard-exit threading, the pointer-offset keys.
    static const bool threading = kInlineCostThreading.asBool();
    static const bool probe = kInlineSizeProbe.asBool();
    compile_timing::bumpBodyCounter(compile_timing::BodyCounter::InlineWalk);
    InlineCostRun r{*this, types, callables, fd, expandInlinable, outsideLoop, stopAt, e, addrBinding,
                    threading, probe, probe};
    r.run();
}

// A same-name, same-arity call whose resolved callee takes different parameter
// types is a forwarding overload, not recursion. Types are interned, so pointer
// equality is identity.
static bool resolvesToOtherOverload(const Node& call, const TypeChecker::InlineAnalysis& r) {
    static const bool bySig = kInlineSelfCallBySig.asBool();
    const CallableInfo* callee = call.call.resolvedCallable;
    if (!bySig || !callee || !r.selfSignature) return false;
    const TypeInfo::Signature& mine = *r.selfSignature;
    const TypeInfo::Signature& theirs = callee->signature;
    for (size_t i = 1; i <= r.selfArity; ++i) {
        if (i >= mine.size() || i >= theirs.size()) return true;
        if (mine[i] != theirs[i]) return true;
    }
    return false;
}

// The fast-path shape (CallableInfo::FastPathShape). An ESCAPE is a surviving call into another
// Phorm function; a call to an extern, intrinsic, native or IR op, or to a body that makes no
// call, is a leaf of the path it is on (memcpy, strlen, `len`), not an escape. GUARDED: no loop, no self-call, exactly one escape, the operand
// of a `return`, and another `return` -- the fast arm's early exit. WRAPPER: the one return is a
// call to a guarded or wrapper body (callees are measured first, so its label is already stamped).
CallableInfo::FastPathShape TypeChecker::fastPathShapeOf(const Node& body, const InlineAnalysis& result) const {
    using Shape = CallableInfo::FastPathShape;
    if (result.hasLoop || result.selfCallCount != 0 || result.hasNonCallDisqualifier) return Shape::None;
    int returns = 0;
    int escapes = 0;
    const CallableInfo* tailEscape = nullptr;
    std::function<void(const Node&, bool)> walk = [&](const Node& n, bool returnOperand) {
        if (n.kind == NodeKind::RETURN_STMT) ++returns;
        if (n.kind == NodeKind::CALL) {
            const CallableInfo* ci = n.call.resolvedCallable;
            // A body here that makes no call of its own (string's `len`, `data`: a branch on
            // the inline bit) is part of the path's size, not a way out of it.
            const bool callFree = ci && ci->declAst && (ci->isInline || ci->inlineHotOnly) &&
                                  ci->inlineSurvivingCalls == 0;
            const bool leaf = ci && ((ci->kind != CallableInfo::ImplKind::FUNCTION &&
                                      ci->kind != CallableInfo::ImplKind::GENERIC) || callFree);
            if (!leaf && !(ci && settledInline(ci))) {
                ++escapes;
                if (returnOperand) tailEscape = ci;
            }
        }
        const Node* operand = n.kind == NodeKind::RETURN_STMT ? n.returnStmt.value.get() : nullptr;
        n.forEachChild([&](const Node& c) { walk(c, &c == operand); });
    };
    walk(body, false);
    if (escapes != 1 || !tailEscape) return Shape::None;
    if (returns >= 2) return Shape::Guarded;
    return tailEscape->inlineFastPath != Shape::None ? Shape::Wrapper : Shape::None;
}

void TypeChecker::analyzeForInline(const Node& node, InlineAnalysis& r) const {
    // Early-out on the HARD disqualifiers only. hasCall is not an early-out, so the
    // walk keeps counting calls + recording loops/stmts past the first call (the
    // decision still rejects on hasCall; this only makes the analysis fields -- and
    // thus the inline-stats single-call candidate signal -- accurate for a
    // call-containing body).
    // `hasLoop` is NOT an early-out: the hot-callsite path admits loops, so the walk
    // has to keep counting past the first one or `stmtCount` under-reports the body it is
    // supposed to bound. `hasConstructedVar` is -- it is a hard disqualifier on every
    // path, unless inline-lifecycle (then it is a fact, and the walk goes on counting).
    static const bool inlineLifecycle = kInlineLifecycle.asBool();
    if (r.hasConstructedVar && !inlineLifecycle) return;

    switch (node.kind) {
    // Disqualifying nodes
    case NodeKind::CALL:
        r.hasCall = true;
        if (r.callCount == 0) r.firstCall = &node;
        r.callCount++;
        // Does this call's boundary survive expanding the body? An unresolved callee
        // counts as surviving -- unknown is not free.
        if (!node.call.resolvedCallable || !settledInline(node.call.resolvedCallable)) {
            r.survivingCallCount++;
            const CallableInfo* ci = node.call.resolvedCallable;
            if (!ci || !ci->inlineHotOnly || !ci->inlineLeaf) r.leafBody = false;
        }
        // Is this the function calling ITSELF? Counted separately so the
        // decision can admit a self-recursive body without admitting one that
        // calls something ELSE.
        if (!r.selfName.empty() && node.call.callee &&
            node.call.callee->kind == NodeKind::IDENTIFIER &&
            node.call.callee->identifier.name == r.selfName &&
            node.call.args.size() == r.selfArity &&
            !resolvesToOtherOverload(node, r)) {
            r.selfCallCount++;
            // An ADDRESS argument is what makes TRE decline this call (its
            // trace names the guard `frame-address-arg`), and therefore what
            // makes a lone self-call safe to self-inline. See
            // InlineAnalysis::selfCallTakesAddress.
            for (const auto& a : node.call.args) {
                if (a && a->kind == NodeKind::UNARY &&
                    a->unary.lexeme == sym::OP_AMPERSAND) {
                    r.selfCallTakesAddress = true;
                    break;
                }
            }
        }
        // Keep walking the callee + args so a nested call / later loop is still
        // seen (a plain `return` here would hide them).
        if (node.call.callee) analyzeForInline(*node.call.callee, r);
        for (const auto& a : node.call.args) analyzeForInline(*a, r);
        break;
    case NodeKind::CALLER_RETURN_STMT:
        r.hasCallerReturn = true;
        return;
    // A LOOP IS COUNTED, NOT SKIPPED. The hot-callsite path admits loops, so returning here
    // would be a SIZE HOLE -- a body consisting entirely of a loop would report `stmts=0` and
    // pass every budget no matter how big it is. Walking the loop makes `stmtCount` mean the
    // same thing for every body, so the budget is a real gate.
    case NodeKind::WHILE_STMT:
        r.hasLoop = true;
        r.stmtCount++;
        analyzeForInline(*node.whileStmt.condition, r);
        if (node.whileStmt.body) analyzeForInline(*node.whileStmt.body, r);
        break;
    case NodeKind::DO_STMT:
        r.hasLoop = true;
        r.stmtCount++;
        if (node.doStmt.body) analyzeForInline(*node.doStmt.body, r);
        if (node.doStmt.condition) analyzeForInline(*node.doStmt.condition, r);
        break;
    case NodeKind::FOR_STMT:
        r.hasLoop = true;
        r.stmtCount++;
        if (node.forStmt.init) analyzeForInline(*node.forStmt.init, r);
        if (node.forStmt.condition) analyzeForInline(*node.forStmt.condition, r);
        if (node.forStmt.increment) analyzeForInline(*node.forStmt.increment, r);
        if (node.forStmt.body) analyzeForInline(*node.forStmt.body, r);
        break;
    case NodeKind::RANGE_FOR_STMT:
        r.hasLoop = true;
        r.stmtCount++;
        if (node.rangeForStmt.start) analyzeForInline(*node.rangeForStmt.start, r);
        if (node.rangeForStmt.end) analyzeForInline(*node.rangeForStmt.end, r);
        if (node.rangeForStmt.body) analyzeForInline(*node.rangeForStmt.body, r);
        break;
    case NodeKind::FOREACH_STMT:
        r.hasLoop = true;
        r.stmtCount++;
        if (node.forEachStmt.source) analyzeForInline(*node.forEachStmt.source, r);
        if (node.forEachStmt.body) analyzeForInline(*node.forEachStmt.body, r);
        break;
    // Closures/coroutines capture from enclosing scope — inlining changes that scope.
    //
    // LAMBDA belongs here too: a lambda is still a lifted nested function whose blocks belong
    // to the enclosing one, so expanding its creator elsewhere emits it against the wrong
    // owner (self-emit: "JMP target block not in blockIndex").
    case NodeKind::LAMBDA:
    case NodeKind::CLOSURE:
    case NodeKind::COROUTINE_LITERAL:
        r.hasCall = true;  // reuse hasCall to disqualify
        r.hasNonCallDisqualifier = true;
        return;
    // spawn is actor-context-sensitive: it lowers to a FUNC_ADDR naming the
    // actor entry, resolvable only where the spawn was WRITTEN (its home
    // module). Inlining that spawn into another module leaves a FUNC_ADDR the
    // consumer can neither resolve nor materialize -- the entry never lands in
    // its dispatch table ("target '<actor>' not in dispatch table" at JIT
    // lower time). Never auto-inline a function that carries a spawn. (Modules
    // deliberately localize such spawns in a thin wrapper, e.g.
    // ws_server::ws_handoff -- auto-inlining it cross-module defeats that.)
    case NodeKind::SPAWN_EXPR:
        r.hasCall = true;  // reuse hasCall to disqualify
        r.hasNonCallDisqualifier = true;
        return;

    // Statements — count and recurse
    case NodeKind::VAR_DECL:
        r.stmtCount++;
        r.declaredLocals.push_back(node.varDecl.name);
        if (node.varDecl.typeInfo && types.needsConstruction(node.varDecl.typeInfo))
            r.hasConstructedVar = true;
        if (node.varDecl.init) analyzeForInline(*node.varDecl.init, r);
        break;
    case NodeKind::RETURN_STMT:
        r.stmtCount++;
        // Track whether this return's value is an lvalue. The decision
        // about whether the value needs a copy ctor invocation requires
        // the function's return type, which isn't available here —
        // shouldAutoInline does the type-aware check using r.returnsLvalue.
        if (node.returnStmt.value) {
            if (node.returnStmt.value->isLValue()) {
                r.returnsLvalue = true;
                if (node.returnStmt.value->kind == NodeKind::IDENTIFIER)
                    r.returnedIdents.push_back(node.returnStmt.value->identifier.name);
                else
                    r.returnsNonIdentLvalue = true;
            }
            // Detect `return &IDENT.chain.field` — record the root
            // IDENT name so shouldAutoInline can disqualify when that
            // name binds to a non-pointer value-aggregate parameter
            // (see returnAddrOfRootIdent in type_checker.h).
            const Node& rv = *node.returnStmt.value;
            if (rv.kind == NodeKind::UNARY &&
                rv.unary.lexeme == sym::OP_AMPERSAND &&
                rv.unary.operand) {
                // Shared with the inliner's parameter-write analysis
                // (Node::writesParam) -- both need "which variable
                // does this lvalue ultimately name". Node::lvalueRootIdent
                // walks INDEX as well as MEMBER_ACCESS, so `return &a[i].x`
                // has a root too.
                r.returnAddrOfRootIdent = rv.unary.operand->lvalueRootIdent();
            }
            analyzeForInline(*node.returnStmt.value, r);
        }
        break;
    case NodeKind::EXPR_STMT:
        r.stmtCount++;
        if (node.exprStmt.expr) analyzeForInline(*node.exprStmt.expr, r);
        break;
    case NodeKind::IF_STMT:
        r.stmtCount++;
        r.hasConditional = true;
        if (node.ifStmt.condition) analyzeForInline(*node.ifStmt.condition, r);
        if (node.ifStmt.thenBranch) analyzeForInline(*node.ifStmt.thenBranch, r);
        if (node.ifStmt.elseBranch) analyzeForInline(*node.ifStmt.elseBranch, r);
        break;
    case NodeKind::SWITCH_STMT:
        r.stmtCount++;
        r.hasConditional = true;
        if (node.switchStmt.expr) analyzeForInline(*node.switchStmt.expr, r);
        for (const auto& c : node.switchStmt.cases)
            for (const auto& s : c.body) analyzeForInline(*s, r);
        break;
    case NodeKind::ASM_BLOCK: {
        // Charge asm instructions at ~1/4 of a Phorm statement. The two are
        // different currencies : a Phorm statement is an AST node that lowers
        // to ~several machine instructions (the budget was calibrated on that),
        // but an asm instruction IS one final machine instruction. Charged
        // 1:1, a 6-instruction atom would be rejected while a
        // 5-Phorm-statement (~25-instr) body inlines. At weight 1/4 the <=5
        // budget admits ~20 asm instructions, enough for a small SIMD atom
        // (memchr16 / classify16) to inline and shed the call boundary (whose
        // prolog/epilog/marshal alone exceed the atom).
        //
        // The size ceiling still blocks a real kernel like _simd_memchr (~50
        // instrs -> ~13), so its in/out/clobber pins can't flood the caller's
        // regalloc. Ceil division so a trivial 1-instruction
        // `#asm { MOV rax, rcx; }` wrapper still counts 1.
        const size_t nInstr = node.asmBlock.instructions.size();
        r.stmtCount += static_cast<int>((nInstr + 3) / 4);
        break;
    }

    // Blocks — recurse into children
    case NodeKind::BLOCK:
        for (const auto& s : node.block.statements) analyzeForInline(*s, r);
        break;
    case NodeKind::BLOCK_EXPR:
        for (const auto& s : node.blockExpr.statements) analyzeForInline(*s, r);
        break;

    // Expressions with children — recurse
    case NodeKind::BINARY:
        if (node.binary.left) analyzeForInline(*node.binary.left, r);
        if (node.binary.right) analyzeForInline(*node.binary.right, r);
        break;
    case NodeKind::UNARY:
        if (node.unary.operand) analyzeForInline(*node.unary.operand, r);
        break;
    case NodeKind::MEMBER_ACCESS:
        if (node.memberAccess.object) analyzeForInline(*node.memberAccess.object, r);
        break;
    case NodeKind::INDEX:
        if (node.index.array) analyzeForInline(*node.index.array, r);
        for (const auto& idx : node.index.indices) analyzeForInline(*idx, r);
        break;
    case NodeKind::CAST_EXPR:
        if (node.castExpr.operand) analyzeForInline(*node.castExpr.operand, r);
        break;
    case NodeKind::IF_EXPR:
        if (node.ifExpr.condition) analyzeForInline(*node.ifExpr.condition, r);
        if (node.ifExpr.thenBranch) analyzeForInline(*node.ifExpr.thenBranch, r);
        if (node.ifExpr.elseBranch) analyzeForInline(*node.ifExpr.elseBranch, r);
        break;

    // Everything else: walk the children. A leaf has none; any other expression can hold a
    // call, and one inside an unlisted kind must be seen: `return Result<string,
    // u8>::ok(u8(_value_of(name)));` (an ENUM_VARIANT_EXPR) counted as `call=0` would be
    // inlined into another module, where the module-private `_value_of` cannot resolve.
    default:
        node.forEachChild([&](const Node& c) { analyzeForInline(c, r); });
        break;
    }
}

bool TypeChecker::shouldAutoInline(const Node& funcDecl, bool recordStats, bool askVisibility,
                                   bool alwaysMeasure, InlineSizeFacts& facts) const {
    compile_timing::BodyScope _bs(compile_timing::BodyPhase::InlineDecide);
    assert(funcDecl.kind == NodeKind::FUNCTION_DECL);
    const auto& fd = funcDecl.functionDecl;

    // Not at -O0, nor under no-inline (a kill switch for IR / drop elaboration issues that
    // inlining hides).
    if (!autoInlineAtOptLevel(ModuleLoader::getOptLevel())) return false;
    static const bool statsOn = kInlineStats.asBool();

    // #noinline directive: a per-function opt-out escape hatch. An
    // explicit #inline still forces inlining (that path sets isInline at parse
    // and never consults shouldAutoInline); #noinline suppresses only the
    // heuristic auto path.
    if (fd.noInline) {
        if (recordStats && statsOn) inlineStats().skipNoInline++;
        return false;
    }

    // Don't auto-inline destructors or main, nor constructors unless inline-lifecycle.
    // Constructors are recognized by shape (`function T(args…) -> T`);
    // destructors by name (KW_DESTRUCTOR).
    // inline-lifecycle-fn narrows the relaxation to a comma list of exact names: a bisect handle.
    static const bool lifecycleFlag = kInlineLifecycle.asBool();
    static const std::string lifecycleFn = kInlineLifecycleFn.asStr();
    const bool inlineLifecycle = lifecycleFlag &&
        (lifecycleFn.empty() || isExactlyListed(lifecycleFn, fd.name.c_str()));
    // inline-drops: a destructor is a candidate too, so its body can be expanded at DROP sites.
    static const bool inlineDrops = kInlineDrops.asBool();
    bool isCtorDtorMain =
        (!inlineLifecycle && fd.type && CallableRegistry::classifyAsCtor(fd.name, fd.type->fields.types)) ||
        (!inlineDrops && fd.name == sym::KW_DESTRUCTOR) || fd.name == sym::ID_MAIN;
    if (isCtorDtorMain || !fd.body) {
        if (recordStats && statsOn && isCtorDtorMain) inlineStats().skipCtorDtorMain++;
        // Never auto-inlined, but one inline by its declaration (a keyword `#inline` constructor,
        // math's `dd`) expands wherever it is called, and a caller's price walks it in place:
        // unmeasured, it read there as a plain call.
        if (alwaysMeasure && fd.body && fd.name != sym::ID_MAIN) {
            InlineAnalysis measured;
            measured.selfName = fd.name;
            measured.selfArity = fd.paramNames.size();
            measured.selfSignature = fd.type ? &fd.type->fields.types : nullptr;
            analyzeForInline(*fd.body, measured);
            fillInlineSizeFacts(fd, measured, alwaysMeasure, askVisibility, false, facts);
        }
        return false;
    }

    InlineAnalysis result;
    result.selfName  = fd.name;
    result.selfArity = fd.paramNames.size();
    result.selfSignature = fd.type ? &fd.type->fields.types : nullptr;
    analyzeForInline(*fd.body, result);

    const bool returnAliasRisk = inlineReturnAliasRisk(fd, result, inlineLifecycle);
    const InlineShape shape = inlineShapeOf(result, returnAliasRisk, inlineLifecycle, statsOn);
    const bool selfRecursiveShape = inlineSelfRecursiveShape(result, returnAliasRisk);
    const bool decision = shape.baseInlinable || shape.singleLeafCall || selfRecursiveShape;
    decideHotOnly(result, shape.gatesExceptLoopAndSize, decision, facts);
    reportInlineVerdict(fd, result, recordStats, statsOn, decision, returnAliasRisk,
                        shape.blockedByUninlinedCallee, shape.blockedByLocalUninlinedCallee, facts);
    fillInlineSizeFacts(fd, result, alwaysMeasure, askVisibility, decision, facts);
    return decision;
}

// shouldAutoInline phase: would returning this body's value alias a needsCleanup source or
// a by-value parameter's field?
bool TypeChecker::inlineReturnAliasRisk(const FunctionDeclData& fd, const InlineAnalysis& result,
                                        bool inlineLifecycle) const {
    // Returning an lvalue of a needsCleanup type would require the
    // inliner to synthesize a copy ctor invocation — which it doesn't,
    // so the inlined value would alias the source and produce a
    // double-free at scope exit. Disqualify in that shape; the real
    // call boundary's `return value` IRGen already invokes the ctor.
    // Under inline-lifecycle, returning a body-declared local by name is not that shape: the
    // local is moved out, exactly as NRVO does at the call boundary. A local sharing a
    // parameter's name is refused, since the name no longer says which one is returned.
    auto returnsOnlyOwnLocals = [&]() -> bool {
        if (result.returnsNonIdentLvalue) return false;
        for (ISymbol id : result.returnedIdents) {
            bool local = false;
            for (ISymbol l : result.declaredLocals) if (l == id) local = true;
            for (ISymbol p : fd.paramNames) if (p == id) local = false;
            if (!local) return false;
        }
        return true;
    };
    bool returnAliasRisk = false;
    if (result.returnsLvalue && fd.type && !fd.type->fields.types.empty()) {
        auto retType = fd.type->fields.types[0];
        if (retType && types.needsCleanup(retType) && !(inlineLifecycle && returnsOnlyOwnLocals())) {
            returnAliasRisk = true;
        }
    }
    // ALSO disqualify if any return value has the shape
    // `&IDENT.chain.field` where IDENT names a non-pointer value-
    // aggregate (struct/enum/buffer) parameter. The CALL form passes
    // such params via hidden pointer so `&v.x` aliases the caller, but
    // the inliner materialises a local copy and `&local.x` doesn't —
    // write-through `v[i] = x` silently writes to the discarded copy.
    // Pointer-arithmetic returns like `arr.ptr +@ i` are SAFE and not
    // caught here : `arr.ptr` derefs to a heap pointer that aliases
    // regardless of whether `arr` is copied. Array<T>::operator[]
    // keeps inlining ; Vec3-style `&v.x` does not (conphorm/
    // test_operators.cpp "operator[] - write through subscript").
    if (!returnAliasRisk &&
        result.returnAddrOfRootIdent.index() != 0 &&
        fd.type && fd.type->fields.types.size() >= 2 &&
        !fd.paramNames.empty()) {
        for (size_t i = 0; i < fd.paramNames.size(); ++i) {
            size_t typeIdx = i + 1;   // [0] is return type
            if (typeIdx >= fd.type->fields.types.size()) break;
            if (fd.paramNames[i] != result.returnAddrOfRootIdent) continue;
            auto pt = fd.type->fields.types[typeIdx];
            if (pt && !pt->isPointer() && pt->isInlineComposite()) {
                returnAliasRisk = true;
            }
            break;
        }
    }
    return returnAliasRisk;
}

// shouldAutoInline phase: the gates orthogonal to the call count, then the base, single-leaf-call
// and forward-reference-probe shapes built on them.
TypeChecker::InlineShape TypeChecker::inlineShapeOf(const InlineAnalysis& result, bool returnAliasRisk,
                                                    bool inlineLifecycle, bool statsOn) const {
    // The gates that are orthogonal to HOW MANY calls the body makes. Extracted because three
    // shapes (base, single-leaf-call, hot-only) each need the identical list, and separate
    // copies would come to disagree about the same body.
    //
    // THE LOOP AND SIZE GATES ARE SPLIT OUT because the hot-callsite path answers a different
    // question. `baseInlinable` means "expand at EVERY callsite", where a loop body is a real
    // size risk; hot-only means "expand where this runs per iteration", which is exactly when
    // a compact loop is worth expanding. gcc has no loop prohibition at all -- `stmt_cost` /
    // `max-inline-insns-auto` estimate SIZE, and a loop is not inherently large. Forcing
    // `advance` (omap's B-tree cursor step, stmts=6 loop=1) past the gate with `#inline` makes
    // omap.walk 1.35x faster with the checksum unchanged: an expansion lowers a back edge
    // correctly.
    const bool gatesExceptLoopAndSize = !result.hasCallerReturn &&
                                        (inlineLifecycle || !result.hasConstructedVar) && !returnAliasRisk;
    // Small enough to expand at EVERY callsite.
    auto smallEverywhere = [](const InlineAnalysis& a) { return !a.hasLoop && a.stmtCount <= 5; };
    const bool otherGatesPass = gatesExceptLoopAndSize && smallEverywhere(result);

    bool baseInlinable = !result.hasCall && otherGatesPass;

    // Single-leaf-call allowance. A small wrapper whose ONLY disqualifier is
    // exactly one call to an already-`isInline` callee still inlines --
    // expanding it collapses that call away too (the callee inlines at the
    // expansion site), so the wrapper's whole call boundary disappears. This
    // is the single-call bonus LLVM/Rust reward. Tightly gated: every OTHER
    // gate already passing, exactly one call, callee resolved + inline.
    // Default-ON (`single_call` kernel -28% vs the outlined wrapper;
    // `inline-single-call=0` turns it off). The `[cfg][tco]` tests' helpers
    // stay outlined on price instead: net growth at depth 0, and a second call
    // site so the called-once shrink does not apply.
    static const bool singleCallOn = kInlineSingleCall.asBool();
    // Everything the allowance needs EXCEPT the callee-is-inline check: a small
    // body whose only disqualifier is exactly one resolved call.
    bool singleCallShape = singleCallOn && !baseInlinable &&
        result.hasCall && result.callCount == 1 && otherGatesPass &&
        result.firstCall && result.firstCall->call.resolvedCallable;
    // The premise is that the callee is SMALL: an auto-inline one passed these same gates, so
    // the expansion adds no more than a body already admitted everywhere. A keyword `#inline`
    // callee is inline by fiat, whatever its size, so it must pass them itself -- otherwise a
    // one-line wrapper carries a large `#inline` kernel to every callsite of the wrapper
    // (blas: `ddot` over `reduce`, some 300 instructions at each).
    auto calleeSmallInline = [&](const CallableInfo* callee) {
        if (!settledInline(callee)) return false;
        const Node* decl = callee->declAst;
        if (!decl || decl->kind != NodeKind::FUNCTION_DECL || !decl->functionDecl.isInline ||
            !decl->functionDecl.body)
            return true;
        InlineAnalysis inner;
        inner.selfName = decl->functionDecl.name;
        inner.selfArity = decl->functionDecl.paramNames.size();
        inner.selfSignature = decl->functionDecl.type ? &decl->functionDecl.type->fields.types : nullptr;
        analyzeForInline(*decl->functionDecl.body, inner);
        return smallEverywhere(inner);
    };
    bool singleLeafCall = singleCallShape &&
        calleeSmallInline(result.firstCall->call.resolvedCallable);
    // Probe: single-call wrappers blocked ONLY because the callee is not YET
    // marked isInline (source-order / forward-reference dependence). Split by
    // whether the callee is defined in THIS module (a same-module forward ref a
    // fixpoint second pass would unlock) vs imported (a cross-module callee
    // whose isInline mark is not propagated on import -- a different fix).
    bool blockedByUninlinedCallee = statsOn && singleCallShape &&
        !result.firstCall->call.resolvedCallable->isInline;
    bool blockedByLocalUninlinedCallee = blockedByUninlinedCallee &&
        result.firstCall->call.resolvedCallable->module == currentModuleName_;
    return InlineShape{gatesExceptLoopAndSize, baseInlinable, singleLeafCall, blockedByUninlinedCallee, blockedByLocalUninlinedCallee};
}

// shouldAutoInline phase: the self-recursive admission.
bool TypeChecker::inlineSelfRecursiveShape(const InlineAnalysis& result, bool returnAliasRisk) const {
    // A SELF-recursive body is admitted on its own terms. Every gate that is
    // orthogonal to recursion keeps protecting -- loops, caller-return,
    // constructed vars, the `&param.field` alias rule, the size cap -- and only
    // `hasCall` is relaxed, to "no call OTHER than the self-call(s)". Without
    // it `tre_fp` reads `stmts=3 call=1 -> skip`.
    //
    // Marking a body inline takes effect only through the expansion side's
    // repeat allowance, IRGen's `canExpandInline` depth budget.
    //
    // TWO self-calls, not one -- the ordering constraint against TRE.
    //
    // A body with ONE self-call is what Ssa::TailRecursion already converts to a
    // loop, and that is strictly better than peeling: O(1) frames for every n,
    // against a fixed budget of levels. Worse, inlining it DESTROYS the TRE: on
    // `tre_fact` / `tre_horner` the surviving self-call ends up behind the
    // inlined `if`'s merge, the accumulator pattern stops matching, and
    // `findSelfTailCalls` finds zero candidates -- both kernels go back to real
    // recursion (+49% / +63%). An AST-level inline must not pre-empt an IR-level
    // transform that subsumes it.
    //
    // Two or more self-calls is a genuine recursion TREE, which no loop transform
    // flattens -- TRE declines it outright, and the win is instead the
    // shared-subtree CSE. That is where all three measured wins live (`fib_rec`,
    // `tre_fp`, `tre_sub`).
    // ONE self-call is admitted too, but ONLY when it passes an ADDRESS. The
    // `>= 2` rule above is about not stealing TRE's work, and it has a hole:
    // TRE itself rejects a self-call carrying a frame address (its trace prints
    // `frame-address-arg`) because the callee may still be reading the caller's
    // slot, so the frame cannot be reused. In that shape TRE will not fire, and
    // without this exception NOBODY takes the function.
    //
    // `tre_escape` is that shape. gcc peels it: its call site reads `leal
    // -4(%rcx), %ecx ; call tre_escape`, four levels per real call, with the
    // intermediate base cases as `cmpl $1 / cmpl $3` tests. Hand-peeling four
    // levels in Phorm measures 219.5 -> 55.7 us (3.94x).
    //
    // The discriminator is exact, and TRE's own trace shows both sides of it:
    // `tre_escape` -> `frame-address-arg` (rejected), `tre_gcd` -> `SELF TAIL
    // CALL` -> ELIGIBLE. tre_gcd/tre_fact/tre_horner pass no address, so they
    // stay TRE's.
    static const bool recursiveInline = kInlineRecursive.asBool();
    static const bool addrArgSelfInline = kInlineRecursiveAddrArg.asBool();
    const bool selfCallShape =
        result.selfCallCount >= 2 ||
        (addrArgSelfInline && result.selfCallCount == 1 &&
         result.selfCallTakesAddress);
    bool selfRecursiveShape = recursiveInline &&
        result.hasCall && selfCallShape &&
        result.callCount == result.selfCallCount &&
        !result.hasLoop && !result.hasCallerReturn && !result.hasConstructedVar &&
        !returnAliasRisk && result.stmtCount <= 5;
    return selfRecursiveShape;
}

// shouldAutoInline phase: the hot-callsite-only verdict, written to facts.hotOnly.
void TypeChecker::decideHotOnly(const InlineAnalysis& result, bool gatesExceptLoopAndSize, bool decision,
                                InlineSizeFacts& facts) const {
    // The single-call shape whose callee is NOT itself inline. Expanding the wrapper leaves
    // the inner call behind, so the call BOUNDARY survives -- the right answer at a cold
    // callsite, where all you buy is size, and the wrong one inside a loop, where that
    // boundary is paid every iteration: `at(arr,i).a` runs 19118 us against `arr[i].a`'s 2283
    // on 12.3M element reads, because `at` is stmts=2 call=1 over `_bounds_check`. gcc and
    // clang inline the same checked accessor and pay ~nothing for the check.
    //
    // Recorded as a FACT even though `decision` stays false: false remains the correct
    // GLOBAL answer (the function keeps its out-of-line body), and only a hot callsite
    // overrides it -- which IRGen decides, not this function.
    //
    // Counted on SURVIVING boundaries, not CALL nodes: `if (index >= len(arr)) _bounds_fail()`
    // has two calls and one surviving boundary, because `len` is inline and folds away. Using
    // callCount here would reject exactly the cold-path split this lever exists to reward.
    // `singleCallShape` is NOT reused for the count -- it keys on `firstCall` being THE call,
    // which stops being true once an inline call may precede the surviving one.
    //
    // ZERO surviving boundaries is a SEPARATE admission behind its own flag, default OFF, and
    // the floor below is what expresses it. A body whose every call is itself inline lowers
    // to no call boundary at all, yet `hasCall` is syntactic so `baseInlinable` rejects it:
    // ring_array's unchecked `[]` (`begin` + `len`, both inline) is that shape, and admitting
    // 0 makes it 2.66x faster. It is OFF because `small_array`'s `[]` forwards to `data(sa)`:
    // pure, with a loop-INVARIANT argument, so out of line Pre::LICM hoists the call into the
    // preheader, and expanding it here destroys that hoist (3.08x the other way; see
    // kInlineHotCallsiteZero). The correct gate is per-CALLSITE argument invariance, which is
    // not available at the expansion site: IRGen::canExpandInline holds a CallableInfo and
    // loopStack_, and no view of the arguments.
    //
    // `hasNonCallDisqualifier` carries the whole weight of the lambda/closure/spawn guard once
    // the floor drops to 0: those set `hasCall` without touching either counter. See the
    // field's comment.
    static const bool hotCallsiteOn = kInlineHotCallsite.asBool();
    static const bool hotCallsiteZero = kInlineHotCallsiteZero.asBool();
    // A zero-boundary body need not be branch-free: that test would refuse every branchy
    // probe regardless of size (`uset._us_find`, `surviving=0 loop=1` with three ifs, goes
    // 2.11x -> 1.47x against gcc when let through).
    //
    // This decides ELIGIBILITY, not policy -- whether a body is worth expanding depends on
    // callsite frequency, so `canExpandInline` prices it. Hence a ceiling here rather than a
    // statement budget (gcc and clang inline a 33-statement body while outlining a 21 and a
    // 28).
    //
    // The ceiling is a cap against an open miscompile, not a policy: clean at 16, 46 wrong
    // matches at 20, -O0, both engines.
    const bool zeroAdmitted = hotCallsiteZero;
    const int survivingFloor = zeroAdmitted ? 0 : 1;
    static const int hotStmtCeiling = kInlineHotStmtCeiling.asInt();
    const bool hotGatesPass = gatesExceptLoopAndSize && result.stmtCount <= hotStmtCeiling;
    // Two admissions, each answering a different question about the same body:
    //   - it has surviving call boundaries (at least the floor), paid per iteration;
    //   - it makes NO call at all and was refused globally only for its loop or its size,
    //     which at a per-iteration callsite is a pure size judgement -- gcc's position.
    // The second is what `advance` needs: a cursor step is call-free, so the boundary count
    // says nothing about it ("too big to expand everywhere, worth expanding here").
    // No upper bound: how many calls survive is a size question, and the callsite price
    // charges for each inside the body's cost (estimateInlineCost: onLoweredCall's price).
    const bool hotByBoundary = result.hasCall &&
                               result.survivingCallCount >= survivingFloor;
    const bool hotByCallFree = !result.hasCall;
    facts.hotOnly = hotCallsiteOn && !decision && hotGatesPass &&
                    (hotByBoundary || hotByCallFree) &&
                    result.selfCallCount == 0 && !result.hasNonCallDisqualifier;
}

// shouldAutoInline phase: the PHORM_INLINE_STATS attribution and the PHORM_INLINE_DEBUG line.
void TypeChecker::reportInlineVerdict(const FunctionDeclData& fd, const InlineAnalysis& result,
                                      bool recordStats, bool statsOn, bool decision,
                                      bool returnAliasRisk, bool blockedByUninlinedCallee, bool blockedByLocalUninlinedCallee,
                                      const InlineSizeFacts& facts) const {
    // Stats (PHORM_INLINE_STATS): attribute each skip to its
    // highest-priority blocker, and flag the single-call lever candidates -- bodies that
    // WOULD inline but for a single call (a small single-call leaf wrapper, the
    // shape LLVM/Rust unlock with a single-call bonus).
    if (recordStats && statsOn) {
        InlineStatsCounters& s = inlineStats();
        s.considered++;
        if (decision) s.inlined++;
        else if (result.hasLoop) s.skipLoop++;
        else if (result.hasCallerReturn) s.skipCallerReturn++;
        else if (result.hasConstructedVar) s.skipConstructedVar++;
        else if (returnAliasRisk) s.skipAliasRisk++;
        else if (result.hasCall) {
            s.skipCall++;
            if (result.callCount == 1 && result.stmtCount <= 5) s.singleCallLeafWrapper++;
            if (blockedByUninlinedCallee) s.blockedByUninlinedCallee++;
            if (blockedByLocalUninlinedCallee) s.blockedByLocalUninlinedCallee++;
        }
        else if (result.stmtCount > 5) s.skipStmtCount++;
    }

    // `surviving` is what separates hot-only from skip, so it is printed: without it two
    // bodies reading `stmts=1 call=1` land on opposite verdicts with nothing in the trace
    // accounting for the difference (ring_array's `[]` vs `at`).
    INLINE_DEBUG_PRINT("%s '%s.%s': stmts=%d call=%d calls=%d surviving=%d loop=%d ret=%d ctor=%d aliasRet=%d -> %s\n",
                       fd.isOperator ? "operator" : "function",
                       currentModuleName_.c_str(),
                       fd.name.c_str(), result.stmtCount, result.hasCall, result.callCount,
                       result.survivingCallCount, result.hasLoop,
                       result.hasCallerReturn, result.hasConstructedVar,
                       returnAliasRisk,
                       decision ? "INLINE" : (facts.hotOnly ? "hot-only" : "skip"));
}

// shouldAutoInline phase: hand the size, removability and visibility facts back to the caller.
void TypeChecker::fillInlineSizeFacts(const FunctionDeclData& fd, const InlineAnalysis& result,
                                      bool alwaysMeasure, bool askVisibility, bool decision,
                                      InlineSizeFacts& facts) const {
    // Hand the SIZE facts back. IRGen budgets recursive self-expansion by
    // emitted size the way gcc does, and `canExpandInline` holds only a
    // CallableInfo -- so what the body walk already counted has to travel there
    // rather than be counted a second time from the AST.
    facts.bodyStmts = result.stmtCount;
    facts.selfCalls = result.selfCallCount;
    facts.survivingCalls = result.survivingCallCount;
    facts.leaf = result.leafBody;
    facts.fastPath = fastPathShapeOf(*fd.body, result);
    // An exported body cannot be deleted when its call sites expand -- importers still
    // need it -- so the called-once SHRINK does not apply to it. See
    // CallableInfo::inlineBodyRemovable.
    // A destructor is never declared `export`, yet every importer that drops its type calls it,
    // so its body is as public as the type's and can never be deleted. Nor can a private one a
    // generic body names: an importer re-specializing that generic calls it.
    const bool removable = !declaredToImporters(fd.name) && fd.name != sym::KW_DESTRUCTOR;
    // The callsite price (IRGen's canExpandInline) is the estimate's only reader, and it reads
    // it only for a body marked inline or hot-only -- see `alwaysMeasure`.
    static const bool sizeProbe = kInlineSizeProbe.asBool();
    if (alwaysMeasure || decision || facts.hotOnly || sizeProbe) {
        auto priceOf = [](const InlineCostEstimate& est) {
            return InlinePrice{est.cost, est.sroaByParam, est.sroaOffByParam, est.singleBlock};
        };
        // The loop-site price; the outside-loop one walks the body again only where the loop
        // walk found a call an outside-loop site emits otherwise (17).
        static const bool costTimings = kInlineCostTimings.asBool();
        auto nowUs = [] {
            return std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        // The most any site could admit (LLVM's shouldStop threshold, per body rather than per
        // site): the largest threshold, the call this site removes, and -- where the body might
        // be a removable called-once body (its site count is not final yet) -- the last-call
        // bonus. A site's SROA credit is at most what the walk charged to SROA, which `cost`
        // leaves out. A body expanded regardless of price is charged its stored price where a
        // caller cannot walk it in place, so it is priced in full.
        static const bool earlyStop = kInlineCostEarlyStop.asBool();
        if (!fd.type)
            throw std::runtime_error(std::string("inline price of '") + fd.name.c_str() +
                                     "': the function has no signature type");
        // The credit a site calling this body gets (IRGen prices it the same way).
        const int selfCredit = InlineCostUnits::siteCredit(types, fd.type->fields.types);
        const int stopAt = !earlyStop || decision || fd.isInline
            ? INT_MAX
            : InlineCostUnits::threshold(true) + selfCredit +
                  (removable ? InlineCostUnits::lastCallToStaticBonus : 0);
        const double t0 = costTimings ? nowUs() : 0.0;
        InlineCostEstimate atLoop;
        estimateInlineCost(costedDecl(fd), /*expandInlinable=*/true, /*outsideLoop=*/false, stopAt, atLoop);
        const double tLoop = costTimings ? nowUs() - t0 : 0.0;
        facts.atLoop = priceOf(atLoop);
        facts.outsideLoop = facts.atLoop;
        // No walk where no decision can depend on the outside-loop price: a body expanded
        // regardless of price (#inline, by keyword or verdict) charges its exact price to its
        // callers, but any other is admitted outside loops only at a cost under the small-growth
        // limit or, called once, under the last-call bonus. When even the bound
        // (outsideLoopSavings), less every SROA credit and the call, stays over the limit and the
        // loop price under the bonus, every outside-loop decision on this body comes out as with
        // the loop price -- so that price stands, and callers' walks see no difference: the walk
        // a caller needs only because its callee's price differs stops here.
        // A stopped loop walk saw only part of the body, so its flag and its bound are partial: the
        // outside-loop price, which may be far below the loop price, gets its own walk wherever it
        // exists at all.
        static const bool outsidePrice = kInlineOutsideLoopPrice.asBool();
        // A fast-path body's sites may admit it under the hinted limit (outsideLoopSmallGrowthLimit).
        const bool fastPathBody = facts.fastPath != CallableInfo::FastPathShape::None;
        const bool mayDiffer = atLoop.stopped ? outsidePrice && InlineCostUnits::outsideLoopRule()
                                              : atLoop.outsideLoopDiffers;
        bool decided = false;
        if (mayDiffer && !atLoop.stopped && !decision && !fd.isInline &&
            atLoop.cost < InlineCostUnits::lastCallToStaticBonus) {
            int sroa = 0;
            for (int s : atLoop.sroaByParam) sroa += s;
            const int lowest = atLoop.cost - atLoop.outsideLoopSavings - sroa -
                               selfCredit;
            // The most any site can allow: a fast-path body at a site passing a constant.
            decided = !InlineCostUnits::outsideLoopAdmits(lowest, false, fastPathBody, true);
        }
        double tOutside = 0.0;
        int outsideStmts = 0;
        bool outsideStopped = false;
        if (mayDiffer && !decided) {
            // Outside any loop nothing is admitted above the small-growth limit and the call it
            // removes (plus the last-call bonus where the body is removable), and a caller's
            // outside-loop walk expands a callee by the same rule: so this walk stops sooner.
            const int outsideStopAt = stopAt == INT_MAX ? INT_MAX
                : InlineCostUnits::outsideLoopSmallGrowthLimit(fastPathBody, true) +
                      selfCredit +
                      (removable ? InlineCostUnits::lastCallToStaticBonus : 0);
            const double t1 = costTimings ? nowUs() : 0.0;
            InlineCostEstimate outside;
            estimateInlineCost(costedDecl(fd), /*expandInlinable=*/true, /*outsideLoop=*/true, outsideStopAt,
                               outside);
            facts.outsideLoop = priceOf(outside);
            tOutside = costTimings ? nowUs() - t1 : 0.0;
            outsideStmts = outside.stmtsWalked;
            outsideStopped = outside.stopped;
        }
        if (costTimings)
            std::fprintf(stderr, "[inline-cost-time] fn=%s.%s loop_us=%.1f loop_stmts=%d cost=%d%s "
                         "known_max=%d known_scanned=%lld state_copied=%lld known_end_ssa=%d known_end_mem=%d "
                         "outside=%s outside_us=%.1f outside_stmts=%d%s\n",
                         currentModuleName_.c_str(), fd.name.c_str(), tLoop, atLoop.stmtsWalked,
                         atLoop.cost, atLoop.stopped ? " (stopped)" : "", atLoop.knownMax,
                         atLoop.knownScanned, atLoop.stateCopied, atLoop.knownSsaEnd, atLoop.knownMemEnd,
                         !mayDiffer ? "same" : decided ? "decided" : "walked",
                         tOutside, outsideStmts, outsideStopped ? " (stopped)" : "");
        if (sizeProbe) {
            std::string sig;
            for (size_t i = 1; fd.type && i < fd.type->fields.types.size(); ++i) {
                if (i > 1) sig += ",";
                sig += fd.type->fields.types[i] ? fd.type->fields.types[i]->name.c_str() : "?";
            }
            auto sroaOf = [](const InlinePrice& p) {
                int s = 0;
                for (int c : p.sroaCost) s += c;
                return s;
            };
            std::fprintf(stderr, "[size-probe] ast fn=%s.%s(%s) cost=%d sroa=%d single=%d "
                         "outside-loop cost=%d sroa=%d%s\n",
                         currentModuleName_.c_str(), fd.name.c_str(), sig.c_str(),
                         facts.atLoop.cost, sroaOf(facts.atLoop), facts.atLoop.singleBlock ? 1 : 0,
                         facts.outsideLoop.cost, sroaOf(facts.outsideLoop),
                         !mayDiffer ? ""
                         : decided ? " (no walk: over the limit at its lowest)" : " (own walk)");
        }
    }
    facts.bodyRemovable = removable;
    if (askVisibility) facts.calleesVisible = calleesVisibleToImporter(*fd.body);
    if (askVisibility && !facts.calleesVisible) {
        INLINE_DEBUG_PRINT("[visible] %s.%s: the body above names what importers cannot see "
                           "(exports known: %zu)\n",
                           currentModuleName_.c_str(), fd.name.c_str(), exports_.callables.size());
    }
}

// Helper to register declarations from a statement (handles BLOCK nodes for 'from' blocks)
// Whether `e` is made of literals alone -- numbers, characters, strings, null, and buffer and
// struct literals, enum variants and casts (`i64(2000)`) of those -- so its type depends on no
// declaration after it (a struct literal's struct, a variant's enum and a cast's type are declared
// above it).
static bool literalOnly(const Node& e) {
    switch (e.kind) {
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::NULL_LITERAL:
            return true;
        case NodeKind::BUFFER_LITERAL:
        case NodeKind::STRUCT_LITERAL:
        case NodeKind::ENUM_VARIANT_EXPR:
        case NodeKind::CAST_EXPR: {
            bool all = true;
            e.forEachChild([&all](const Node& c) { if (!literalOnly(c)) all = false; });
            return all;
        }
        default:
            return false;
    }
}

void TypeChecker::registerDeclarations(Node& stmt) {
    compile_timing::TcScope _tc(compile_timing::TcPhase::Register);
    // The whole non-function-decl path (struct/enum/coroutine/actor/using/...) as one bucket, so
    // the report's register "other" isolates the FUNCTION_DECL remainder (sig build is separate).
    std::optional<compile_timing::RegScope> _nf;
    if (stmt.kind != NodeKind::FUNCTION_DECL && stmt.kind != NodeKind::EXPORT_DECL
        && stmt.kind != NodeKind::BLOCK && stmt.kind != NodeKind::STRUCT_DECL
        && stmt.kind != NodeKind::IMPORT_DECL)
        _nf.emplace(compile_timing::RegPhase::NonFunc);   // export/block transparent; struct -> StructCheck; import -> Import
    if (stmt.kind == NodeKind::FUNCTION_DECL && stmt.functionDecl.body &&
        (!stmt.functionDecl.typeParams.empty() || !stmt.functionDecl.valueParams.empty() ||
         stmt.functionDecl.isInline))
        collectMentions(*stmt.functionDecl.body, transportedMentions_, false);
    if (stmt.kind == NodeKind::FUNCTION_DECL) {
        registerFunctionDecl(stmt);
    }
    else if (stmt.kind == NodeKind::COROUTINE_FUNCTION_DECL) {
        // Coroutine functions: build signature and register with CallableRegistry
        // Signature format: [returnType (coroutine<T>), param1, param2, ...] or [returnType, void]
        TypeInfo::Signature sig;
        sig.push_back(stmt.coroutineFunctionDecl.type->fields.types[0]);  // return type (coroutine<T>)
        for (size_t i = 1; i < stmt.coroutineFunctionDecl.type->fields.types.size(); ++i) {
            sig.push_back(stmt.coroutineFunctionDecl.type->fields.types[i]);  // param types
        }

        // Register with CallableRegistry so findBestOverload can find it. A coroutine
        // function owns its owning parameters (its environment outlives the call), so a
        // call moves them in.
        CallableInfo* ci = callables.registerFunction(stmt.coroutineFunctionDecl.name,
                                                      std::move(sig), currentModuleName_);
        if (ci) {
            ci->movesOwningArgs = true;
            // Its result holds every argument, so it points into whatever they do.
            ci->borrowFacts = borrowFactsHoldingParams(stmt.coroutineFunctionDecl.paramNames.size());
        }
        declareFunction(stmt.coroutineFunctionDecl.name, stmt.coroutineFunctionDecl.type);
    }
    else if (stmt.kind == NodeKind::ACTOR_FUNCTION_DECL) {
        // Actor functions are declared with their function type
        declareFunction(stmt.actorFunctionDecl.name, stmt.actorFunctionDecl.type);
        // Register the actor<funcName> type AND the per-actor builtins
        // (send, alive, kill, wait_for_actor) — registerActor with messageType
        // wires both. send is gated on messageType being non-null. Registered in
        // this unit's module, as the parser's forward-use placeholder is, so both
        // calls land on the same registry entry -- the declaration back-fills the
        // messageType and intrinsics onto that placeholder.
        callables.types().registerActor(stmt.actorFunctionDecl.name,
                                        currentModuleName_,
                                        stmt.actorFunctionDecl.messageType);
    }
    else if (stmt.kind == NodeKind::EXTERN_DECL) {
        registerExternDecl(stmt);
    }
    else if (stmt.kind == NodeKind::TYPESUFFIX_DECL) {
        // #typesuffix. The parser registered it for
        // the current file during parsing; re-register here so IMPORTED
        // modules (deserialized from pmod, where the parser never ran)
        // also get their suffix patterns. Idempotent (last-wins dedup).
        auto& ts = stmt.typeSuffixDecl;
        callables.types().registerTypeSuffix(ts.binderName, ts.suffixTokens,
                                             ts.rhsType, ts.module);
    }
    else if (stmt.kind == NodeKind::STRUCT_DECL) {
        // Skip generic struct templates — they're stored by the parser and specialized on use
        if (!stmt.structDecl.typeParams.empty()) return;
        // Structs are already registered by the parser, just validate
        {
            compile_timing::RegScope _r(compile_timing::RegPhase::StructCheck);
            checkStructDecl(const_cast<Node&>(stmt));
        }
    }
    else if (stmt.kind == NodeKind::ENUM_DECL) {
        // Skip generic enum templates — they're stored by the parser and specialized on use
        if (!stmt.enumDecl.typeParams.empty()) return;
        // Enum types are registered during parsing (like structs)
        // Just verify the type exists
        auto& ed = stmt.enumDecl;
        auto enumType = callables.types().get(ed.name, currentModuleName_);   // this unit's own decl
        if (!enumType || enumType->kind != TypeInfo::Kind::ENUM) {
            diag.error(Strng("Enum type not found (should have been registered during parsing): ") + ed.name.c_str(), stmt.getLocation(), "");
            return;
        }
        // A payload's length gets its last chance here, as a struct field's does in checkStructDecl.
        std::vector<ISymbol> names;
        std::vector<TypeInfo::ConstPointer> payloads;
        bool late = false;
        for (auto& v : ed.variants) {
            const std::unordered_map<ISymbol, TypeInfo::ConstPointer> noBindings;
            late = late || (enumType->size == 0 && TypeRegistry::hasUnfoldedLength(v.payloadType));
            resolveDeferredBufferSize(v.payloadType, noBindings, /*lastChance=*/true, v.name, stmt.getLocation());
            names.push_back(v.name);
            payloads.push_back(v.payloadType);
        }
        if (late) types.finalizeEnum(const_cast<TypeInfo*>(enumType), enumType->base, names, payloads);
    }
    else if (stmt.kind == NodeKind::BLOCK) {
        // Recursively scan block contents (for 'from' blocks containing extern declarations)
        for (const auto& inner : stmt.block.statements) {
            registerDeclarations(*inner);
        }
    }
    else if (stmt.kind == NodeKind::GLOBAL_VAR_DECL) {
        // Global variables are declared in global scope
        // For now, just declare with the specified type
        auto& gv = stmt.globalVarDecl;
        if (gv.isConst && gv.init) constGlobalInits_[gv.name] = gv.init.get();
        // A buffer length the parser could not read as a literal (`double<256 * 12>`) is a
        // deferred type of length ZERO until folded. Fold it HERE, before the global is
        // declared: every function body is checked against the declared type and IRGen lays
        // out the global's storage from it, so an unfolded one gave a zero-length global
        // that writes ran past into its neighbours. Locals fold in checkVarDecl. A name in
        // the length resolves when declared above, which is this pass's order too.
        if (gv.typeInfo) {
            const std::unordered_map<ISymbol, TypeInfo::ConstPointer> noBindings;
            if (!resolveDeferredBufferSize(gv.typeInfo, noBindings, /*lastChance=*/true,
                                           gv.name, stmt.getLocation()))
                return;
        }
        if (gv.typeInfo) {
            declare(gv.name, globalUseType(gv.typeInfo, gv.isConst));
        } else if (gv.init && literalOnly(*gv.init)) {
            // An auto global whose initializer is only literals has a type that depends on
            // nothing declared after it, so it is deduced and declared HERE, in order: a later
            // declaration sees it -- a struct field sized `int<len(TABLE)>`, which this pass
            // lays out. Any other auto global waits for checkGlobalVarDecl, when every
            // function is known.
            checkGlobalVarDecl(stmt);
            globalsCheckedEarly_.insert(&stmt);
        }
    }
    else if (stmt.kind == NodeKind::IMPORT_DECL) {
        // Process imports early so their symbols are available
        compile_timing::RegScope _r(compile_timing::RegPhase::Import);
        checkImportDecl(stmt);
    }
    else if (stmt.kind == NodeKind::EXPORT_DECL) {
        // Unwrap and register the inner declaration. An unexportable kind is reported by
        // checkExportDecl, once.
        if (stmt.exportDecl.declaration) {
            recordExport(*stmt.exportDecl.declaration);
            registerDeclarations(*stmt.exportDecl.declaration);
        }
    }
}

// registerDeclarations: a FUNCTION_DECL -- duplicate check, then a generic template, an operator
// or an ordinary function.
void TypeChecker::registerFunctionDecl(Node& stmt) {
    // A buffer length written as an expression in a non-generic signature (`const
    // i64<len(TABLE)> x`) folds here, in declaration order as a struct field's does: left
    // unfolded, the parameter matched no argument ("expected 'i64<expr:...>'"). A generic's
    // folds when it is specialized.
    if (stmt.functionDecl.typeParams.empty() && stmt.functionDecl.valueParams.empty() && stmt.functionDecl.type) {
        TypeInfo::Signature folded;
        bool changed = false;
        const std::unordered_map<ISymbol, TypeInfo::ConstPointer> noBindings;
        for (const auto& t : stmt.functionDecl.type->fields.types) {
            folded.push_back(foldBufferLengths(t, noBindings));
            changed = changed || folded.back() != t;
        }
        if (changed) stmt.functionDecl.type = types.registerFunctionPointer(std::move(folded));
    }

    // Build signature in CallableInfo format: [returnType, param1, param2, ...]
    // For no-param functions: [returnType, void] (parser uses void as sentinel)
    TypeInfo::Signature sig;
    {
        compile_timing::RegScope _r(compile_timing::RegPhase::SigBuild);
        sig.push_back(stmt.functionDecl.type->fields.types[0]);  // return type
        for (size_t i = 1; i < stmt.functionDecl.type->fields.types.size(); ++i) {
            sig.push_back(stmt.functionDecl.type->fields.types[i]);  // param types
        }
    }

    // Check for duplicate function/operator definition
    ISymbol mangledName;
    CallableInfo* existingCallable;
    {
        compile_timing::RegScope _r(compile_timing::RegPhase::Mangle);
        mangledName = callables.mangleName(stmt.functionDecl.name, sig);
        existingCallable = callables.get(mangledName, currentModuleName_);
        // An operator the language already defines on these operand types (`operator + (int,
        // int)`) is a redefinition wherever it is written: the built-ins are BUILTIN's, so the
        // own-module lookup above never meets them, and the clash surfaced only at a use, as an
        // ambiguity between the two.
        if (!existingCallable && stmt.functionDecl.isOperator) {
            CallableInfo* builtin = callables.get(mangledName, sym::BUILTIN);
            if (builtin && builtin->kind == CallableInfo::ImplKind::IR_OP) existingCallable = builtin;
        }
    }
    if (existingCallable) {
        // Build signature string for error message
        std::string sigStr = std::string(stmt.functionDecl.name.c_str()) + "(";
        const auto& paramNames = stmt.functionDecl.type->fields.names;
        const auto& paramTypes = stmt.functionDecl.type->fields.types;
        for (size_t i = 1; i < paramTypes.size(); ++i) {
            if (i > 1) sigStr += ", ";
            sigStr += std::string(paramTypes[i]->name.c_str());
            if (i < paramNames.size()) {
                sigStr += " ";
                sigStr += std::string(paramNames[i].c_str());
            }
        }
        sigStr += ") -> ";
        sigStr += std::string(paramTypes[0]->name.c_str());  // return type is at index 0
        // An IR_OP in a source module is one the compiler registered for that module's
        // own type, so the user wrote it once: say what it collides with.
        if (existingCallable->kind == CallableInfo::ImplKind::IR_OP) {
            Strng msg = Strng("'") + sigStr.c_str() + "' is a built-in operator and cannot be redefined";
            if (sig.size() > 1 && sig[1]->isEnum())
                msg = msg + " (an enum without payloads compares by declaration order; "
                            "reorder its variants to change that order)";
            diag.error(msg, stmt.getLocation(), "");
            return;
        }
        diag.error(Strng("Duplicate definition of '") + sigStr.c_str() + "'", stmt.getLocation(), "");
        return;
    }

    if (!stmt.functionDecl.typeParams.empty() || !stmt.functionDecl.valueParams.empty()) {
        // Generic function/operator - register as template (don't type-check body yet).
        // A value-param-only list (`function<size_t N>`, no type param) is still a
        // template: N is inferred from a buffer arg at the call and injected as a
        // comptime const into the specialized body. Without this, an empty typeParams
        // list would register it as a concrete function, type-check the body now (where
        // N is undeclared -> "Undefined variable N"), and size buffer args against N=0.
        auto astClone = stmt.clone();
        auto* generic = [&]{
            compile_timing::RegScope _r(compile_timing::RegPhase::Insert);
            return callables.registerGeneric(stmt.functionDecl.name, std::move(sig),
                                  std::move(astClone), currentModuleName_);
        }();
        if (generic && stmt.functionDecl.isOperator) {
            generic->operatorFlag = true;
            generic->fixity = stmt.functionDecl.fixity;
        }
        if (generic && stmt.functionDecl.isInline) {
            generic->isInline = true;
            // declAst is set by registerGeneric via genericAst
        }
        // A generic COPY constructor states its source's const for the template type, so
        // every specialization knows it before its own copy constructor is minted.
        if (generic && !stmt.functionDecl.deleted) {
            if (auto tmpl = CallableRegistry::classifyAsCtor(stmt.functionDecl.name,
                                                              generic->signature))
                callables.noteCopyCtorSource(tmpl, generic, generic->signature);
        }
    } else if (stmt.functionDecl.isOperator) {
        // Register operator overload with CallableRegistry
        auto* callable = [&]{
            compile_timing::RegScope _r(compile_timing::RegPhase::Insert);
            return callables.registerOperator(stmt.functionDecl.name, stmt.functionDecl.fixity, std::move(sig), currentModuleName_);
        }();
        if (callable) {
            stmt.functionDecl.mangledName = callable->mangledName;
            callable->declAst = &stmt;
            callable->noDiscard = stmt.functionDecl.noDiscard;
        }
        if (callable && stmt.functionDecl.isInline) {
            callable->isInline = true;
        }
    } else {
        registerPlainFunctionDecl(stmt, sig);
    }
}

// registerDeclarations: an ordinary (non-generic, non-operator) function -- registration, main()
// validation and the constructor/destructor caches.
void TypeChecker::registerPlainFunctionDecl(Node& stmt, TypeInfo::Signature& sig) {
    // Check if this is a template constructor/destructor for a
    // generic struct. Constructors (`function T(args...) -> T`) where
    // T has TYPE_PARAM fields are stored as templates by the parser
    // and specialized later; same for destructors (`destructor T`).
    const auto& paramTypes = stmt.functionDecl.type->fields.types;
    const TypeInfo* tmplStruct = nullptr;
    if (auto ctorStructType = CallableRegistry::classifyAsCtor(
            stmt.functionDecl.name, paramTypes)) {
        tmplStruct = ctorStructType->unwrap();
    } else if (stmt.functionDecl.name == sym::KW_DESTRUCTOR
               && paramTypes.size() >= 2 && paramTypes[1]->isPointer() && paramTypes[1]->base) {
        tmplStruct = paramTypes[1]->base->unwrap();
    }
    if (tmplStruct) {
        for (auto ft : tmplStruct->fields.types) {
            if (ft && ft->containsTypeParam()) return;  // Skip template ctor/dtor
        }
    }

    // Register function with CallableRegistry (for type traits like HASHABLE)
    // `main` is mangled as itself: the entry point is found by that name, and its one
    // callable is the one IRGen binds the body to (mangled as `main@void`, IRGen would find
    // no callable for the body named `main` and register a second).
    auto* callable = [&]{
        compile_timing::RegScope _r(compile_timing::RegPhase::Insert);
        if (stmt.functionDecl.name == sym::ID_MAIN)
            return callables.registerFunction(sym::ID_MAIN, std::move(sig), currentModuleName_,
                                              sym::ID_MAIN);
        return callables.registerFunction(stmt.functionDecl.name, std::move(sig), currentModuleName_);
    }();
    if (callable) {
        stmt.functionDecl.mangledName = callable->mangledName;
        callable->declAst = &stmt;
        callable->noDiscard = stmt.functionDecl.noDiscard;
    }

    // Validate main() signature: must be main() -> int or
    // main(int argc, char** argv) -> int. The args form takes the C
    // argc/argv primitives directly -- no Array<string> magic; user
    // code that wants the ergonomic form builds it from the std library.
    if (stmt.functionDecl.name == sym::ID_MAIN) {
        auto returnType = stmt.functionDecl.type->fields.types[0];
        auto& builtins = callables.types().builtins();
        if (returnType != builtins.t_int) {
            diag.error("main() must return int", stmt.getLocation(), "");
        }
        size_t numParams = stmt.functionDecl.paramNames.size();
        if (numParams != 0 && numParams != 2) {
            diag.error("main() takes either no parameters or (int argc, char** argv)", stmt.getLocation(), "");
        } else if (numParams == 2) {
            auto p0 = stmt.functionDecl.type->fields.types[1];
            auto p1 = stmt.functionDecl.type->fields.types[2];
            auto charPtrPtr = callables.types().registerPointer(builtins.t_char_ptr);
            if (p0 != builtins.t_int || p1 != charPtrPtr) {
                diag.error("main()'s parameters must be (int argc, char** argv)", stmt.getLocation(), "");
            }
        }
    }
    if (callable && stmt.functionDecl.isInline) {
        callable->isInline = true;
    }
    // A deleted declaration still registers, so overload resolution finds it
    // and reports "deleted" rather than "no such function"; populateCtorCaches
    // reads this to derive NONCOPYABLE instead of HAS_COPY_CTOR.
    if (callable && stmt.functionDecl.deleted) {
        callable->deleted = true;
    }
    declareFunction(stmt.functionDecl.name, stmt.functionDecl.type);

    // Detect constructor/destructor and populate `TypeInfo` lifecycle
    // caches + HAS_*  flags. Constructors are classified by shape
    // (`function T(args...) -> T`); destructors by name (KW_DESTRUCTOR).
    {
        compile_timing::RegScope _r(compile_timing::RegPhase::CtorDtor);
        auto ctorStructType = CallableRegistry::classifyAsCtor(
                stmt.functionDecl.name, paramTypes);
        if (ctorStructType) {
            callables.populateCtorCachesNewForm(ctorStructType, callable, paramTypes);
        } else if (stmt.functionDecl.name == sym::KW_DESTRUCTOR
                   && paramTypes.size() >= 2 && paramTypes[1]->isPointer() && paramTypes[1]->base) {
            callables.populateDtorCaches(paramTypes[1]->base, callable);
        }
        // Only the copy ctor may be deleted. Deleting the default or move ctor,
        // or an ordinary function, has separate meaning (and for the
        // destructor, separate machinery) that this does not yet implement, so
        // reject it rather than silently accepting a declaration that does
        // nothing.
        if (stmt.functionDecl.deleted) {
            bool isCopyCtor = ctorStructType && paramTypes.size() == 2 &&
                              paramTypes[1] && paramTypes[1]->isPointer() &&
                              paramTypes[1]->base == ctorStructType;
            if (!isCopyCtor) {
                // Only spell out the expected signature when the name really is
                // a type; for an ordinary function `foo(foo* src) -> foo` would
                // be nonsense advice.
                Strng msg = Strng("`= delete` is only supported on a copy constructor");
                if (ctorStructType) {
                    const char* n = stmt.functionDecl.name.c_str();
                    msg = msg + " (`function " + n + "(" + n + "* src) -> " + n +
                          " = delete;`)";
                }
                diag.error(msg, stmt.getLocation(), "");
            }
        }
    }
}

// registerDeclarations: an EXTERN_DECL -- the enum-reach check, then registration.
void TypeChecker::registerExternDecl(Node& stmt) {
    // Extern functions are callable like regular functions
    // Use localName() which returns alias if set, otherwise the original name
    ISymbol localName = stmt.externDecl.localName();
    ISymbol module = stmt.externDecl.libraryPath;  // Library path is the module
    declareFunction(localName, stmt.externDecl.type);

    // Build signature for CallableRegistry: [returnType, param1, param2, ...]
    TypeInfo::Signature sig;
    const auto& funcType = stmt.externDecl.type;

    // Foreign code can produce any integer, so it must not hand one over AS an enum:
    // not by return, not by writing through a pointer. Take the integer and map it.
    auto reachesEnum = [](TypeInfo::ConstPointer t) {
        while (t && (t->isPointer() || t->isConst()) && t->base) t = t->base;
        return t && t->isEnum() && !t->isUnion();
    };
    const auto& ft = funcType->fields.types;
    for (size_t i = 0; i < ft.size(); ++i) {
        const bool isReturn = i == 0;
        if (!(isReturn ? reachesEnum(ft[i]) : ft[i] && ft[i]->isPointer() && reachesEnum(ft[i])))
            continue;
        diag.error(Strng("extern function '") + stmt.externDecl.name.c_str() + "' " +
                   (isReturn ? "returns" : "takes a pointer to") + " the enum '" +
                   ft[i]->name.c_str() + "'; foreign code can produce a tag that names no "
                   "variant. Use the tag's integer type and convert it.",
                   stmt.getLocation(), "");
    }

    sig.push_back(funcType->fields.types[0]);  // return type
    for (size_t i = 1; i < funcType->fields.types.size(); ++i) {
        sig.push_back(funcType->fields.types[i]);  // param types
    }

    // Register with CallableRegistry - creates and owns ExternFuncInfo
    // symbolName is the actual symbol in the DLL (stmt.externDecl.name)
    // localName is the alias for lookup in Phorm code
    CallableInfo* ci = callables.registerExtern(localName, stmt.externDecl.name, std::move(sig),
                                                funcType, module, stmt.externDecl.isVariadic,
                                                currentModuleName_);
    if (stmt.externDecl.exported) {
        exports_.externs.insert(localName);
        addModuleOnce(ci->exportedBy, currentModuleName_);
    }
}

// Emit a resolution record for `node` when LSP collection is enabled.
// Phorm-side LSP formats hover labels itself using the full AST, so this
// only carries structured fields (kind + module + inferred type name).
static void recordResolution(std::vector<ResolutionRecord>* sink,
                              const Node& node, ResolutionKind kind,
                              ISymbol declModule, ISymbol typeName) {
    if (!sink) return;
    ResolutionRecord rec;
    rec.node       = &node;
    rec.kind       = static_cast<int>(kind);
    rec.declModule = declModule;
    rec.typeName   = typeName;
    sink->push_back(std::move(rec));
}

void TypeChecker::checkWithExpansion(Program& program,
                                      std::vector<ResolutionRecord>* outResolutions,
                                      std::vector<UfcsRecord>* outUfcs) {
    // Install the LSP sinks for the lifetime of this call. Resolution sites
    // pushed to `resolutionOut_` whenever non-null; UFCS is emitted once at
    // the end (see below). `checkWithExpansion` runs the same two-pass logic
    // as `check` but additionally expands `#graft` directives and decorators
    // -- so the LSP-collection path stays correct in the presence of
    // compile-time code generation.
    resolutionOut_ = outResolutions;
    ufcsOut_       = outUfcs;
    checkWithExpansion(program);
    // After typecheck, walk the callable registry once to populate the UFCS
    // index — every callable with at least one user-visible parameter is a
    // candidate for `expr.func()`. Cheap: one pass, no overload re-resolution.
    if (ufcsOut_) {
        for (const auto& ci : callables.allCallables()) {
            if (!ci) continue;
            // Signature is [returnType, param1, param2, ...]; skip if no
            // params or first slot is the void sentinel for nullary functions.
            if (ci->signature.size() < 2) continue;
            auto firstParam = ci->signature[1];
            if (!firstParam) continue;
            if (firstParam == types.builtins().t_void) continue;
            // Skip operators — UFCS completion only surfaces named functions.
            if (ci->isOperator()) continue;
            UfcsRecord rec;
            rec.firstParamType = firstParam;
            rec.funcName       = ci->name;
            rec.declModule     = ci->module;
            ufcsOut_->push_back(std::move(rec));
        }
    }
    resolutionOut_ = nullptr;
    ufcsOut_       = nullptr;
}

void TypeChecker::check(const Program& program) {
    PROFILE("TypeChecker::check");
    // First pass: Register all function, extern, and struct declarations
    // This allows functions to call each other regardless of declaration order
    {
        PROFILE("TypeChecker::pass1_registerDecls");
        for (size_t si = 0; si < program.statements.size(); ++si) {
            auto& stmt = *program.statements[si];
            registerDeclarations(stmt);
        }
    }
    // Every template's ctors are declared: specializations register their whole lifecycle from
    // here on (see TypeRegistry::markDeclarationsRegistered).
    callables.types().markDeclarationsRegistered();

    // Process pending constructor/destructor specializations from generic types
    // These were created during parsing when generic types were specialized
    {
        PROFILE("TypeChecker::pendingCtorDtor");
        processPendingCtorDtorSpecializations();
    }

    // Second pass: Type-check all statements. Parser error-recovery can
    // leave a null slot in the statement list (already reported as parse
    // errors); skip so we still type-check the surrounding well-formed code.
    {
        PROFILE("TypeChecker::pass2_checkStmts");
        for (const auto& stmt : program.statements) {
            if (stmt) checkStmt(*stmt);
        }
    }
    runBorrowInference();
}

// gcc's ipa size summary `self_size` for the inliner's growth limit: the body's size before
// anything is inlined into it, priced by the same estimator as the callsite price so the two
// sides of an edge share a unit. Every function with a body, main and constructors included.
void TypeChecker::stampSelfCost(CallableInfo& ci, const FunctionDeclData& fd) const {
    if (!fd.body) return;
    ci.selfCost = selfCostOf(costedDecl(fd));
}

int TypeChecker::selfCostOf(const CostedDecl& decl) const {
    compile_timing::BodyScope _bs(compile_timing::BodyPhase::SelfCost);
    if (!decl.body) return -1;
    InlineCostEstimate e;
    // The growth limit reads the whole size: never stopped early.
    estimateInlineCost(decl, /*expandInlinable=*/false, /*outsideLoop=*/false, INT_MAX, e);
    return std::max(0, e.cost);
}

void TypeChecker::stampInlineFacts(CallableInfo& ci, const InlineSizeFacts& facts) {
    ci.inlineBodyStmts = facts.bodyStmts;
    ci.inlineSelfCalls = facts.selfCalls;
    ci.inlineSurvivingCalls = facts.survivingCalls;
    ci.inlineLeaf = facts.leaf;
    ci.inlineAtLoop = facts.atLoop;
    ci.inlineOutsideLoop = facts.outsideLoop;
    ci.inlineBodyRemovable = facts.bodyRemovable;
    ci.inlineCalleesVisible = facts.calleesVisible;
    ci.inlineFastPath = facts.fastPath;
}

bool TypeChecker::visibleToImporter(const CallableInfo* callee) const {
    if (callee->module != currentModuleName_) return true;   // the importer loads it too
    if (callee->isInline) return true;                       // transported with the body
    // A built-in operator: a pointer type's (`*p`, `p +@ n`) is owned by the module of the type
    // it points to, but every registry makes it when the type exists, the importer's included.
    if (callee->kind == CallableInfo::ImplKind::IR_OP) return true;
    if (declaredToImporters(callee->name)) return true;
    // A specialization: every template travels, so the importer re-specializes it.
    for (auto* g : callables.genericsOwnedBy(callee->name, currentModuleName_)) {
        for (const auto& [args, spec] : g->specializations)
            if (spec == callee) return true;
    }
    return false;
}

bool TypeChecker::calleesVisibleToImporter(const Node& node) const {
    // A function taken as a VALUE resolves by name in the importer, like a call.
    if (node.kind == NodeKind::IDENTIFIER && node.identifier.isFunctionRef &&
        !declaredToImporters(node.identifier.name)) {
        for (auto* ci : callables.getOverloads(node.identifier.name)) {
            if (ci->module == currentModuleName_ && !ci->isInline) {
                INLINE_DEBUG_PRINT("[visible] %s: function value '%s' is private\n",
                                   currentModuleName_.c_str(), ci->mangledName.c_str());
                return false;
            }
        }
    }
    bool visible = true;
    node.forEachStoredCallable([&](const CallableInfo* ci) {
        if (visible && !visibleToImporter(ci)) {
            // Why, not only that: `visibleToImporter` passed none of its tests, so the callee is
            // this module's, not inline, not a declared export and not a specialization.
            INLINE_DEBUG_PRINT("[visible] %s: callee '%s' (kind=%d, inline=%d) is invisible: "
                               "this module's own, not exported, not a specialization\n",
                               currentModuleName_.c_str(), ci->mangledName.c_str(),
                               static_cast<int>(ci->kind), ci->isInline ? 1 : 0);
            visible = false;
        }
    });
    if (!visible) return false;
    node.forEachChild([&](const Node& child) {
        if (visible && !calleesVisibleToImporter(child)) visible = false;
    });
    return visible;
}

bool TypeChecker::inlineFactsPending(const CallableInfo* callee) const {
    return inlineFactsPending_.count(callee) != 0;
}

// Each pending function `body` calls, measured now, its own pending callees first. Taken off the
// pending list before its callees are visited, so a cycle back to it reads as a call.
void TypeChecker::measurePendingCallees(const Node& body) {
    if (inlineFactsPending_.empty()) return;
    std::function<void(const Node&)> walk = [&](const Node& n) {
        n.forEachStoredCallable([&](CallableInfo* ci) {
            const auto it = inlineFactsPending_.find(ci);
            if (it == inlineFactsPending_.end()) return;
            const Node* fn = it->second;
            inlineFactsPending_.erase(it);
            if (fn->functionDecl.body) measurePendingCallees(*fn->functionDecl.body);
            measureInlineFacts(*fn);
        });
        n.forEachChild(walk);
    };
    walk(body);
}

bool TypeChecker::inInlineCycle(const CallableInfo* callee) const {
    return inlineCycle_.count(callee) != 0;
}

// A callee's inline mark as a caller may read it: a member of the cycle being measured, unless
// keyword `#inline`, is not settled yet and reads as not inline.
bool TypeChecker::settledInline(const CallableInfo* callee) const {
    if (!callee->isInline) return false;
    const auto it = inlineCycle_.find(callee);
    return it == inlineCycle_.end() || it->second;
}

// The unit's own functions, measured callees first: the strongly connected components of their
// call graph (Tarjan), which come out in reverse topological order, as LLVM's CGSCC inliner and
// gcc's ipa_reverse_postorder visit them. A call to a function of another component is priced
// from that function's finished measurement; a call within one is recursion (inlineCycle_).
void TypeChecker::measureInlineFactsBottomUp() {
    const std::vector<const Node*> fns = std::move(deferredInlineFacts_);
    deferredInlineFacts_.clear();
    std::unordered_map<const CallableInfo*, size_t> indexOf;
    std::vector<const CallableInfo*> callableOf(fns.size(), nullptr);
    for (size_t i = 0; i < fns.size(); ++i) {
        const auto& fd = fns[i]->functionDecl;
        if (!fd.mangledName.index()) continue;
        if (const CallableInfo* ci = callables.get(fd.mangledName, currentModuleName_)) {
            callableOf[i] = ci;
            indexOf.emplace(ci, i);
        }
    }
    std::vector<std::vector<size_t>> callees(fns.size());
    for (size_t i = 0; i < fns.size(); ++i) {
        if (!fns[i]->functionDecl.body) continue;
        std::vector<size_t>& out = callees[i];
        std::function<void(const Node&)> walk = [&](const Node& n) {
            n.forEachStoredCallable([&](CallableInfo* ci) {
                const auto it = indexOf.find(ci);
                if (it != indexOf.end() && std::find(out.begin(), out.end(), it->second) == out.end())
                    out.push_back(it->second);
            });
            n.forEachChild(walk);
        };
        walk(*fns[i]->functionDecl.body);
    }

    // Iterative Tarjan: a deep call chain does not grow the native stack.
    std::vector<int> index(fns.size(), -1), low(fns.size(), 0);
    std::vector<bool> onStack(fns.size(), false);
    std::vector<size_t> stack;
    std::vector<std::pair<size_t, size_t>> work;   // (function, next callee to visit)
    int counter = 0;
    auto measureComponent = [&](std::vector<size_t> members) {
        // Not one a specialization's measurement already took (measurePendingCallees).
        members.erase(std::remove_if(members.begin(), members.end(), [&](size_t m) {
            return callableOf[m] && !inlineFactsPending(callableOf[m]);
        }), members.end());
        std::sort(members.begin(), members.end());   // file order within a cycle
        if (members.size() > 1)
            for (size_t m : members)
                if (callableOf[m]) inlineCycle_.emplace(callableOf[m], fns[m]->functionDecl.isInline);
        for (size_t m : members) measureInlineFacts(*fns[m]);
        inlineCycle_.clear();
    };
    for (size_t root = 0; root < fns.size(); ++root) {
        if (index[root] >= 0) continue;
        index[root] = low[root] = counter++;
        stack.push_back(root);
        onStack[root] = true;
        work.push_back({root, 0});
        while (!work.empty()) {
            const size_t u = work.back().first;
            if (work.back().second < callees[u].size()) {
                const size_t w = callees[u][work.back().second++];
                if (index[w] < 0) {
                    index[w] = low[w] = counter++;
                    stack.push_back(w);
                    onStack[w] = true;
                    work.push_back({w, 0});
                } else if (onStack[w]) {
                    low[u] = std::min(low[u], index[w]);
                }
                continue;
            }
            if (low[u] == index[u]) {
                std::vector<size_t> members;
                size_t m;
                do {
                    m = stack.back();
                    stack.pop_back();
                    onStack[m] = false;
                    members.push_back(m);
                } while (m != u);
                measureComponent(std::move(members));
            }
            work.pop_back();
            if (!work.empty()) low[work.back().first] = std::min(low[work.back().first], low[u]);
        }
    }
}

void TypeChecker::recordFunctionRefDemand(CallableInfo* ci) {
    // A callable taken as a function-pointer VALUE (address-take). Recorded so
    // reconcileAddressTakenSpecs() can give an AST-only inlinable spec a real
    // body after the check. Non-inlinable / already-bodied callables are
    // harmless entries (the reconcile pass filters them).
    // An imported #inline function's body is checked here as a call's would be: that is what
    // gives it the declAst the reconcile builds from.
    if (!ci) return;
    recheckConcreteInline(ci);
    functionRefDemand_.insert(ci);
}

void TypeChecker::reconcileAddressTakenSpecs() {
    for (const CallableInfo* ci : functionRefDemand_) {
        // Only an inlinable spec left AST-only (no compiled body)
        // needs promotion; declAst aliases its ownAst'd node.
        if (ci && ci->isInline && !linkedFunction(ci) && ci->declAst) {
            callables.promoteOwnedToPending(ci->declAst, ci->module);
        }
    }
}

void TypeChecker::recheckConcreteInline(CallableInfo* ci) {
    if (!ci || (!ci->isInline && !ci->inlineHotOnly) || ci->declAst || !ci->pendingInlineAst)
        return;

    // Clear the park up front so a re-entrant recheck of the same CI (mutual /
    // self reference during checkBlock below) doesn't recurse forever; declAst
    // becomes authoritative at the end.
    const Node* parked = ci->pendingInlineAst;
    ci->pendingInlineAst = nullptr;
    useTallyMarkUsed(UseTally::IMPORTED_AST, parked);
    callables.types().ensureGenericBody(parked);   // an imported body decodes here

    // Clone + strip + re-type-check the transported body in THIS consumer's
    // registry so every callee/type in it rebinds to consumer symbols.
    // Mirrors finalizeSpecialization's body re-check, minus type substitution.
    auto cloned = parked->clone();
    cloned->stripTypeInfo();
    cloned->functionDecl.mangledName = ci->mangledName;
    auto funcType = cloned->functionDecl.type;
    if (!funcType || !cloned->functionDecl.body) return;

    // Save contextual state so a recheck triggered mid-expression doesn't bleed
    // inline / #run / closure / block-expr context into the body (or vice versa).
    // Restored before the AST is handed over below, while the module identity is still
    // the owner's.
    std::optional<BodyContextScope> bodyContext;
    bodyContext.emplace(*this, cloned.get());
    insideInlineFunction_ = true;

    // AND IT IS CHECKED AS ITS OWN MODULE, which is the seventh thing this block has to
    // restore. The body was WRITTEN in `ci->module`, so its unqualified names mean what they
    // meant there -- and a non-exported symbol of another module is not one of them.
    //
    // Without this, an inline body would resolve its internal calls against the CONSUMER's
    // import set, so two modules each holding a private helper of the same name would make
    // every program importing both fail to compile, with an error naming a call site inside a
    // module the author never touched.
    //
    // The barrier below already closes over the instantiation site's LOCALS. This is the same
    // thought applied to module identity: the body may see what it was written among, and
    // nothing else.
    CheckedAsModule asOwnerModule(*this, ci->module, nullptr, nullptr);

    // TRANSPORTED, for the same reason the specialization path is: an inline
    // body from another module, re-checked inside whatever scope the caller
    // happened to be in. `dependencyGlobals` is exactly the set it may see.
    enterTransportedScope();
    for (const auto& [gname, gtype] : ci->dependencyGlobals) declare(gname, gtype);
    for (size_t i = 0; i < cloned->functionDecl.paramNames.size(); ++i) {
        declareParam(cloned->functionDecl.paramNames[i], funcType->fields.types[i + 1], false);
    }
    checkBlock(*cloned->functionDecl.body);
    leaveScope();

    // The SIZE facts IRGen's callsite price reads, measured here against this consumer's
    // registry since the expansion happens here. The policy stays the owner's (the returned
    // verdict is ignored), and the body is never removable: the owner keeps it.
    {
        InlineSizeFacts facts;
        measurePendingCallees(*cloned->functionDecl.body);
        // NOT the visibility census: it asks what an importer of the OWNER can see, and this
        // checker holds the consumer's export set. The body is here, rechecked: its callees
        // resolved in this program, which is the answer by construction.
        shouldAutoInline(*cloned, false, false, /*alwaysMeasure=*/true, facts);
        facts.bodyRemovable = false;
        facts.calleesVisible = true;
        stampInlineFacts(*ci, facts);
        stampSelfCost(*ci, cloned->functionDecl);
    }

    bodyContext.reset();

    ci->declAst = cloned.get();
    ci->noDiscard = cloned->functionDecl.noDiscard;
    ci->pendingInlineAst = nullptr;         // rechecked; declAst now authoritative
    noteBorrowBody(ci, cloned.get());
    callables.ownAst(std::move(cloned));
}

// Rechecks a node's imported concrete inline body once its callee is FINAL. Every node kind
// that resolves to a callable needs it -- call, index, binary, unary -- and a destructor
// because each of those checkers returns from many paths. Holds a reference to the node's
// field so it reads the value resolution settled on, not the one at construction.
struct TransportedInlineRecheck {
    TypeChecker* self;
    CallableInfo* const& resolved;
    ~TransportedInlineRecheck() {
        if (resolved) self->recheckConcreteInline(resolved);
    }
};

// A by-value argument of a non-copyable type is a copy, whichever node kind applies the
// callable: the same every-kind, every-return-path, final-callee need as the recheck above
// (checking during resolution would filter candidates instead of diagnosing the chosen
// one). It covers operators too, or a named non-copyable value passed to a by-value
// operator parameter would be copied in silence.
struct ByValueArgCopyCheck {
    TypeChecker* self;
    CallableInfo* const& resolved;
    std::vector<const Node*> args;
    ~ByValueArgCopyCheck() {
        if (resolved) self->checkByValueArgsCopyable(resolved, args);
    }
};

void TypeChecker::wrapAutoProfile(Program& program) {
    for (auto& stmt : program.statements) {
        if (!stmt || stmt->kind != NodeKind::FUNCTION_DECL) continue;
        const auto& fd = stmt->functionDecl;
        if (!fd.typeParams.empty()) continue;     // generic
        if (!fd.valueParams.empty()) continue;    // NTTP generic
        if (fd.name == sym::KW_DESTRUCTOR) continue;
        // Constructor detection -- function whose name matches a
        // struct type AND whose return type is that struct.
        // CallableRegistry::classifyAsCtor returns non-null for ctors.
        const auto& paramTypes = fd.type->fields.types;
        if (CallableRegistry::classifyAsCtor(fd.name, paramTypes)) continue;

        // Synthesised nodes inherit the wrapped function's
        // location; diagnostics fired during expansion point at
        // it via the decorator-attribution path the substrate
        // already plumbs for `@<expr>`.
        int line = stmt->line, col = stmt->column;
        auto decoratorExpr = Node::makeIdentifier(ISYM("profile"));
        decoratorExpr->line = line;
        decoratorExpr->column = col;
        auto wrapped = Node::makeDecoratorDecl(std::move(decoratorExpr),
                                                std::move(stmt));
        wrapped->line = line;
        wrapped->column = col;
        stmt = std::move(wrapped);
    }
}

void TypeChecker::preExpandImportedDecorators(Program& program) {
    struct PreExpanding {
        bool& flag;
        explicit PreExpanding(bool& f) : flag(f) { flag = true; }
        ~PreExpanding() { flag = false; }
    } preExpanding(preExpanding_);
    size_t pre_i = 0;
    while (pre_i < program.statements.size()) {
        auto& stmt = program.statements[pre_i];
        if (!stmt) { ++pre_i; continue; }
        if (stmt->kind != NodeKind::DECORATOR_DECL) {
            ++pre_i;
            continue;
        }
        // Identify the handler name. Skip non-identifier callees
        // (member access, computed expressions) -- those wait for
        // pass 2's normal path.
        const Node* expr = stmt->decoratorDecl.decoratorExpr.get();
        const Node* nameNode = nullptr;
        if (expr) {
            if (expr->kind == NodeKind::IDENTIFIER) {
                nameNode = expr;
            } else if (expr->kind == NodeKind::CALL &&
                       expr->call.callee &&
                       expr->call.callee->kind == NodeKind::IDENTIFIER) {
                nameNode = expr->call.callee.get();
            }
        }
        if (!nameNode) { ++pre_i; continue; }
        // Check whether any overload of this name is from a
        // different module than the current one (i.e., imported).
        // If at least one is imported, pre-expand; the decorator
        // path will pick the best match.
        const auto overloads = callables.overloadsIn(nameNode->identifier.name, visibleHere());
        bool hasImported = false;
        for (auto* info : overloads) {
            if (!info->module.empty() && info->module != currentModuleName_) {
                hasImported = true;
                break;
            }
        }
        if (!hasImported) { ++pre_i; continue; }
        currentTopLevelIndex_ = pre_i;
        bool ok = expandDecoratorAtIndex(program, pre_i);
        if (!ok) { ++pre_i; }
        drainAfterDecoration(program);
        // On success pre_i stays put -- spliced output re-walked
        // next iteration but skipped (not DECORATOR_DECL anymore).
    }
    // Nothing above the last decorator is checked yet: an evaluation before pass 2 has no prefix.
    currentTopLevelIndex_ = 0;
}

void TypeChecker::checkTopLevelStatements(Program& program) {
    size_t i = 0;
    while (i < program.statements.size()) {
        auto& stmt = program.statements[i];
        if (!stmt) { ++i; continue; }
        // Spliced by an expansion, which checked it (checkTopLevelSplice).
        if (checkedSplices_.erase(stmt.get())) { ++i; continue; }

        if (stmt->kind == NodeKind::GRAFT_DIRECTIVE) {
            currentTopLevelIndex_ = i;
            bool ok = expandGraftAtIndex(program, i);
            if (!ok) {
                // Skip the directive and move on; errors are in `diag`.
                ++i;
            }
            // On success, i now points at the first spliced node (or
            // past the splice site if the spliced fragment was empty);
            // the loop re-checks program.statements[i] next iteration.
            continue;
        }

        if (stmt->kind == NodeKind::DECORATOR_DECL) {
            currentTopLevelIndex_ = i;
            bool ok = expandDecoratorAtIndex(program, i);
            if (!ok) {
                ++i;
            }
            drainAfterDecoration(program);
            continue;
        }

        currentTopLevelIndex_ = i;
        checkStmt(*stmt);
        ++i;
    }
}

void TypeChecker::checkWithExpansion(Program& program) {
    PROFILE("TypeChecker::checkWithExpansion");
    // Check the program AS the module it was parsed as. The parser has already registered
    // its types under that module; registering its functions under another would split them
    // (`string(char*)` in the script's module while `string` is in module `string`). A checker
    // told a DIFFERENT name than its program's is a caller contradicting itself -- and a
    // program parsed as a script (no module) checked as a module is the same contradiction:
    // the parser recorded the script as the compile unit, so the module's names would
    // resolve in a world nobody declared.
    if (!currentModuleName_.empty() && currentModuleName_ != program.module)
        throw std::runtime_error(std::string("TypeChecker: told module '")
            + currentModuleName_.c_str() + "' but the program was parsed as '"
            + (program.module.empty() ? "(script)" : program.module.c_str()) + "'");
    currentModuleName_ = program.module;
    unitModule_ = program.module;
    // Expose the program to expression-context comptime evaluation for the
    // whole pass — `GRAFT_DIRECTIVE` (the substrate `#literal` sigils lower
    // to) needs `currentProgram_` set so the comptime evaluator can
    // IR-gen the prefix [0, currentTopLevelIndex_) into a temporary
    // Program. Module-global initializers that lower to a sigil graft (e.g.
    // `export umap M = {1: "a"};` → the `{}` map handler) get expanded
    // during pass-1 registration / ctor-dtor specialization, before pass 2
    // runs — currentProgram_ must be live for that case too.
    currentProgram_ = &program;
    // The registry's hook runs find this unit's own handlers through its checker.
    struct ActiveChecker {
        Runtime& owner;
        TypeChecker* outer;
        ~ActiveChecker() { owner.activeChecker_ = outer; }
    } active{owner_, std::exchange(owner_.activeChecker_, this)};

    // Pass 0: auto-instrument when `PHORM_AUTO_PROFILE=1`. Synthesizes
    // a `@profile`-style DECORATOR_DECL wrapper around every bare
    // top-level FUNCTION_DECL in the current module. This gives JIT-mode
    // per-function profiling, which the C++ side's `PROFILE_ENTER` /
    // `PROFILE_EXIT` macros (interpreter CALL/RET only) do not: the
    // synthesised decorator expands in the type-checker pipeline and the
    // JIT compiles the resulting wrapper like any other Phorm function.
    //
    // The `profile` module's own functions are skipped (would otherwise
    // infinite-recurse through `ProfileZone`'s own ctor calling itself).
    // Generic functions, constructors, and destructors are skipped: the
    // current `@profile` handler doesn't synthesise the type-param
    // plumbing or the receiver-by-pointer ctor shape, so wrapping them
    // would error at expansion. Functions already inside a
    // DECORATOR_DECL stay as-is — the user's existing decorator chain
    // is preserved and the outer decorator decides whether profiling
    // composes.
    //
    // The env var is read once per process (static), so flipping it
    // requires a fresh process.
    // Script-only: imported library modules don't import `profile`,
    // so an auto-wrap there would fail expansion ("no function with
    // that name is in scope"). Manual `@profile` on library functions
    // still works.
    static const bool autoProfile = kAutoProfile.asBool();
    if (autoProfile && currentModuleName_.empty()) wrapAutoProfile(program);

    // Pass 1: register declarations for non-GRAFT, non-DECORATOR statements.
    // Top-level GRAFT_DIRECTIVE and DECORATOR_DECL nodes contribute no decls
    // until expanded; their generated decls are registered during expansion
    // in pass 2.
    for (auto& stmt : program.statements) {
        if (stmt
            && stmt->kind != NodeKind::GRAFT_DIRECTIVE
            && stmt->kind != NodeKind::DECORATOR_DECL) {
            registerDeclarations(*stmt);
        }
    }
    // Every template's ctors are declared: specializations register their whole lifecycle from
    // here on. BEFORE pass 1.5, whose decorator handlers run comptime evaluations that publish.
    callables.types().markDeclarationsRegistered();
    checkOwnHookHandlers(program);

    // Pass 1.5: pre-expand top-level DECORATOR_DECLs whose handler is
    // imported from another module BEFORE the parser-queued pending
    // ctor/dtor specializations fire below.
    //
    // The parser eagerly registers structs and queues ctor specs when
    // it sees `Foo<X, Y>` at any type position — including inside a
    // function body whose owning function is declared AFTER a decorator
    // on `X` itself. Without this pre-pass, a spec like
    // `umap<Point, string>::umap()` (queued at parse time, asserting
    // `hasTrait<K>("HASHABLE")` in its body) would specialize at the
    // pass-1-end drain below, before the `@derive struct Point { ... }`
    // decorator runs — so Point has no `hash` / `operator ==`
    // registered yet, HASHABLE is false, and the assertion fails.
    // Running the decorator first registers the emitted impls and
    // propagates the trait bits; the subsequent drain then specializes
    // the ctor against a fully-traited Point.
    //
    // Restricted to imported-handler decorators because in-source
    // handlers haven't had their function bodies type-checked yet
    // (pass 1 only registers signatures). The comptime-eval that runs
    // the handler IR-gens a prefix of the program; that IR-gen needs
    // checked bodies for any function it touches. Imported handlers
    // are already fully type-checked at module-load time, so they're
    // safe to call from here. In-source handlers wait for pass 2.
    preExpandImportedDecorators(program);

    drainAfterDecoration(program);

    // Pass 2: walk in source order, expanding each top-level
    // GRAFT_DIRECTIVE in place. The index-based loop is intentional —
    // `expandGraftAtIndex` mutates `program.statements`, so we can't hold
    // an iterator across the call. `currentTopLevelIndex_` is exposed so
    // expression-context GRAFT_DIRECTIVE (sigil-literal lowering inside a
    // function body) can compute its prefix boundary — the comptime eval
    // needs IR for every top-level decl above the current statement.
    deferInlineFacts_ = true;
    checkTopLevelStatements(program);
    deferInlineFacts_ = false;
    // Before the drains below: a specialization they make is measured against callees whose
    // own measurements are done.
    measureInlineFactsBottomUp();

    // Drain ctor/dtor specializations created DURING pass 2.
    //
    // Pass 2 is where generic FUNCTIONS get specialized, and specializing one
    // instantiates the generic TYPES in its body: `function<T> f(...) { T[] xs; }`
    // called at T=int mints `Array<int>`, whose ctor/dtor templates
    // specializeGenericType queues via pushCtorDtorTemplates. The pass-1 drain has
    // already run and cleared the queue, so without this those entries are never
    // processed: populateDtorCaches never runs, `Array<int>` never gets
    // HAS_DESTRUCTOR, and every downstream decision keyed on needsCleanup comes out
    // wrong -- the aggregate is passed BY VALUE instead of by reference (so `_grow`
    // reallocates a copy and push writes through the caller's stale null pointer),
    // and no DROP is emitted (so it leaks). Only a specialization whose ONLY demand
    // comes from inside a generic body is affected: any non-generic use of the same
    // `T[]` mints it during pass 1, where the pass-1 drain covers it.
    //
    // Must run BEFORE finalizeComptimeEvals: processing a queued ctor/dtor
    // type-checks its body, which may still need the live comptime context.
    // One call is enough -- the drain loop re-reads pending.size() each iteration,
    // so entries queued while draining are picked up before it clears. Every decorator has
    // run, so nothing is held back any more.
    drainSpecializationsExcept({});

    // An imported lifecycle member's transported body is parked until a checker meets a site
    // that names it, and an implicit call is no such site. A constructor is called where a
    // declaration, argument, return or store converts a value (`dd e = 0.0;`), or default- or
    // copy-constructs one, and borrow inference needs the body's facts there: an #inline
    // constructor has no out-of-line body, so its module exports none. A destructor's call, a
    // DROP, exists only after IRGen (inline-drops: its templates need a body to expand). Recheck
    // every such parked member.
    static const bool inlineDrops = kInlineDrops.asBool();
    std::vector<CallableInfo*> parkedLifecycle;
    for (const auto& ci : callables.allCallables()) {
        if (!ci || !ci->pendingInlineAst) continue;
        const bool dtor = ci->name == sym::KW_DESTRUCTOR;
        if ((dtor && inlineDrops) || (!dtor &&CallableRegistry::classifyAsCtor(ci->name, ci->signature)))
            parkedLifecycle.push_back(ci.get());
    }
    for (CallableInfo* ci : parkedLifecycle) recheckConcreteInline(ci);

    // Every function of the unit is registered: the #on_register hooks no trait query has run.
    if (!diag.hasErrors()) callables.runHooksForUnit(unitModule_);

    // Tear down the persistent comptime context now that every
    // graft in this module has run -- BEFORE the artifact generate() (Pass 3.5) so no
    // comptime-compiled body dangles into the freed comptime IR. See
    // TypeChecker::finalizeComptimeEvals.
    finalizeComptimeEvals();

    // An address-taken inlinable spec (kept AST-only) cannot be
    // inlined — a function pointer needs a real body. Promote any such still-
    // bodyless spec into the pending-compile queue, before IRGen drains it.
    reconcileAddressTakenSpecs();

    // Every body of the unit is checked: infer what each function's result and stores point
    // into, before the interface that carries those facts is published. Not for a unit with
    // errors: it produces no code and no pmod, and its bodies may hold what the check refused
    // (an unexpanded graft, an unresolved call).
    runBorrowInference();
}

void TypeChecker::noteBorrowBody(CallableInfo* ci, const Node* decl) {
    borrowBodies_.push_back({ci, decl});
    callables.recordBorrowBody(ci, decl);
}

void TypeChecker::runBorrowInference() {
    if (diag.numErrors() == 0) {
        inferBorrowFacts(borrowBodies_, callables.types(), callables);
        // Then the check, every callee's facts now known. A body specialized from one template
        // twice reports a site once.
        std::vector<std::pair<SourceLocation, std::string>> said;
        for (const BorrowFinding& f : checkBorrows(borrowBodies_, callables.types(), callables)) {
            const bool repeat = std::any_of(said.begin(), said.end(), [&](const auto& s) {
                return s.first.startLine == f.loc.startLine && s.first.startColumn == f.loc.startColumn &&
                       s.first.sourceId == f.loc.sourceId && s.second == f.message;
            });
            if (repeat) continue;
            said.push_back({f.loc, f.message});
            if (f.warning) warn(f.message.c_str(), f.loc, f.help.c_str());
            else diag.error(f.message.c_str(), f.loc, f.help.c_str());
            diag.note(f.note.c_str(), f.noteLoc, "");
        }
    }
    // Inferred, or never needed (a unit with errors compiles no further): either way the
    // registry no longer waits on them, and their ASTs may die with the program.
    for (const BorrowBody& b : borrowBodies_) callables.forgetBorrowBody(b.callable);
    borrowBodies_.clear();
}

// Expand a single top-level GRAFT_DIRECTIVE at program.statements[i].
// Comptime-evaluates the operand to a SyntaxArena handle, clones the
// referenced AST, and splices it in place of the directive. Top-level
// position expects the cloned AST to be either a single statement /
// declaration or a sequence (BLOCK / BLOCK_EXPR's statements); for any
// other kind we splice the single node.
//
// On success: program.statements[i..i+1] is replaced with the spliced
// nodes; their declarations are registered + each is type-checked. The
// outer loop re-checks from i on the next iteration. Returns true.
// On failure: leaves the directive in place; the caller skips it.
// Convert any VAR_DECL nodes in a spliced-at-top-level fragment to
// GLOBAL_VAR_DECL. `parse_stmt("T name;")` always returns a VAR_DECL
// regardless of where the result will eventually be spliced; when a
// macro handler splices its output into program.statements (top
// level), a local-style VAR_DECL there is malformed — registerDecls
// doesn't put it in the global symbol table, and IRGen fails with
// "Unknown variable" on references. This promotes by transferring
// the core fields (typeInfo, name, isConst, init) into a freshly-
// constructed GLOBAL_VAR_DECL node, dropping VAR_DECL-only fields
// (nameExpr, typeExpr, scopeSet) — they have no
// meaning at module-global scope. Caller invokes this before
// registerDeclarations / checkStmt so the type checker sees the
// global form throughout.
void TypeChecker::promoteVarDeclsToGlobals(
    std::vector<std::unique_ptr<Node>>& stmts) {
    for (auto& s : stmts) {
        if (!s || s->kind != NodeKind::VAR_DECL) continue;
        auto& vd = s->varDecl;
        auto promoted = Node::makeGlobalVarDecl(vd.typeInfo, vd.name,
                                                  vd.isConst,
                                                  /*isThreadlocal=*/false,
                                                  std::move(vd.init));
        // Preserve source location for diagnostics.
        promoted->line = s->line;
        promoted->column = s->column;
        s = std::move(promoted);
    }
}

// Unwrap a macro / graft / decorator handler's output into the statement list
// to splice in its place. BLOCK and BLOCK_EXPR contribute their inner
// statements; anything else is a single replacement node.
std::vector<std::unique_ptr<Node>> TypeChecker::unwrapSplicedStatements(
    std::unique_ptr<Node> cloned) {
    std::vector<std::unique_ptr<Node>> spliced;
    if (cloned->kind == NodeKind::BLOCK) {
        for (auto& s : cloned->block.statements) {
            if (s) spliced.push_back(std::move(s));
        }
    } else if (cloned->kind == NodeKind::BLOCK_EXPR) {
        for (auto& s : cloned->blockExpr.statements) {
            if (s) spliced.push_back(std::move(s));
        }
    } else {
        spliced.push_back(std::move(cloned));
    }
    return spliced;
}

// Whether `t` is, or is built from, one of `awaiting`: the type itself or a specialization of
// it, through what it wraps (`T*`, `const T`, `T<N>`) and its type arguments
// (`umap<Point,int>`, `Array<UMapBucket<Point,int>>`).
static bool typeMentionsAny(TypeInfo::ConstPointer t,
                            const std::vector<TypeChecker::AwaitingDecoration>& awaiting) {
    if (!t) return false;
    for (const auto& a : awaiting) {
        if (t->module == a.unit && (t->name == a.name || t->genericBase == a.name)) return true;
    }
    if (typeMentionsAny(t->base, awaiting)) return true;
    for (auto arg : t->genericTypeArgs) {
        if (typeMentionsAny(arg, awaiting)) return true;
    }
    return false;
}

// Whether tearing `t` down reaches a type in `awaiting`: `t` names one, or a field, element or
// payload does, at any depth. A struct whose own name is innocent (`World`) still drops a field
// (`Holder<Rec>`) whose destructor is held back over `Rec`. A specialization's destructor is
// its template's instantiated over its type arguments, so it reaches their teardown however
// it holds them: `Array<At<Item>>` keeps its elements behind a pointer, which the field walk
// does not follow, and destroys each one.
bool teardownMentionsAny(TypeInfo::ConstPointer t,
                         const std::vector<TypeChecker::AwaitingDecoration>& awaiting,
                         std::unordered_set<TypeInfo::ConstPointer>& seen) {
    if (!t || !seen.insert(t).second) return false;
    if (typeMentionsAny(t, awaiting)) return true;
    auto* u = t->unwrap();
    for (auto arg : u->genericTypeArgs) {
        if (teardownMentionsAny(arg, awaiting, seen)) return true;
    }
    if (u->kind == TypeInfo::Kind::STRUCT || u->kind == TypeInfo::Kind::ENUM) {
        for (auto f : u->fields.types) {
            if (teardownMentionsAny(f, awaiting, seen)) return true;
        }
    } else if (u->kind == TypeInfo::Kind::BUFFER) {
        return teardownMentionsAny(u->base, awaiting, seen);
    }
    return false;
}

bool teardownMentionsAny(TypeInfo::ConstPointer t,
                         const std::vector<TypeChecker::AwaitingDecoration>& awaiting) {
    std::unordered_set<TypeInfo::ConstPointer> seen;
    return teardownMentionsAny(t, awaiting, seen);
}

// What a decorator returned for an exported declaration, each declaration in it exported:
// the declaration itself and what was generated beside it (`@json`'s `json_read` and
// `to_json`, `@derive`'s `==` and `hash`), which an importer of the type needs as much as the
// type. A statement that is not a declaration, or is already exported, is left as it is.
bool exportableDeclaration(NodeKind k) {
    return k == NodeKind::FUNCTION_DECL || k == NodeKind::STRUCT_DECL || k == NodeKind::ENUM_DECL
        || k == NodeKind::COROUTINE_FUNCTION_DECL || k == NodeKind::ACTOR_FUNCTION_DECL
        || k == NodeKind::GLOBAL_VAR_DECL;
}

void exportDecorated(std::vector<std::unique_ptr<Node>>& spliced) {
    for (auto& stmt : spliced) {
        if (!stmt || !exportableDeclaration(stmt->kind)) continue;
        const SourceLocation loc = stmt->getLocation();
        const int sourceId = stmt->sourceId;
        stmt = Node::makeExportDecl(std::move(stmt));
        stmt->setLocation(loc.startLine, loc.startColumn, loc.endLine, loc.endColumn);
        stmt->sourceId = sourceId;
    }
}

// The types a decorator at or after `from` has yet to finish: each one's decorated struct or
// enum. A decorator may give its type the functions a trait is inferred from (`@derive` emits
// `hash` and `==`, which is HASHABLE), so nothing may be specialized over the type before it
// runs.
static std::vector<TypeChecker::AwaitingDecoration> typesAwaitingDecoration(
        const Program& program, size_t from, ISymbol unit) {
    std::vector<TypeChecker::AwaitingDecoration> awaiting;
    for (size_t k = from; k < program.statements.size(); ++k) {
        const Node* stmt = program.statements[k].get();
        if (!stmt || stmt->kind != NodeKind::DECORATOR_DECL) continue;
        const Node* decl = stmt->decoratorDecl.decoratedDecl.get();
        while (decl && decl->kind == NodeKind::DECORATOR_DECL) {
            decl = decl->decoratorDecl.decoratedDecl.get();
        }
        if (decl && decl->kind == NodeKind::EXPORT_DECL) decl = decl->exportDecl.declaration.get();
        if (!decl) continue;
        ISymbol name;
        if (decl->kind == NodeKind::STRUCT_DECL) {
            name = decl->structDecl.name;
        } else if (decl->kind == NodeKind::ENUM_DECL) {
            name = decl->enumDecl.name;
        } else {
            continue;
        }
        awaiting.push_back(TypeChecker::AwaitingDecoration{name, unit});
    }
    return awaiting;
}

// What is held back waits in the registry's own list, never on the queue: a drain clears the
// queue when it ends, and one running around this one (a `#literal` operand inside a body an
// outer drain is checking) would clear the held entries with it, so a specialization over a
// decorated type lost its destructor (`Stage<SpawnSpec>` dropping an Array with none). Entries
// held back earlier are weighed again first, as their type's decorator may have finished.
void TypeChecker::drainSpecializationsExcept(const std::vector<AwaitingDecoration>& awaiting) {
    auto& pendingSpecs = types.getPendingCtorDtorSpecializations();
    auto& heldBack = types.heldBackCtorDtorSpecializations();
    for (auto& spec : heldBack) pendingSpecs.push_back(std::move(spec));
    heldBack.clear();
    if (!awaiting.empty()) {
        std::vector<TypeRegistry::PendingCtorDtor> drainNow;
        for (auto& spec : pendingSpecs) {
            bool mentions = false;
            for (const auto& binding : spec.bindings) {
                if (teardownMentionsAny(binding.second, awaiting)) { mentions = true; break; }
            }
            (mentions ? heldBack : drainNow).push_back(std::move(spec));
        }
        pendingSpecs = std::move(drainNow);
    }
    CTORDTOR_LOG("drainSpecializationsExcept drains " << pendingSpecs.size() << ", holds back "
                 << heldBack.size() << " over " << awaiting.size() << " awaiting type(s)");
    processPendingCtorDtorSpecializations();
}

// A drain once a top-level decorator has run: everything but what is over a type whose
// decorator has not (an in-source one still to come in pass 2, or a later one).
void TypeChecker::drainAfterDecoration(const Program& program) {
    drainSpecializationsExcept(typesAwaitingDecoration(program, 0, visibleHere().unit));
}

// Bring a handler-produced fragment up to the same state a top-level source
// statement is in after checkWithExpansion's two passes, and report whether it
// checked clean. Callers own the failure path (a graft just bails; a decorator
// first appends an attribution NOTE), so this returns a bool rather than
// deciding for them.
//
// The three steps are ORDER-CRITICAL, which is the reason this is a named
// helper rather than three lines pasted at each splice site:
//
//   1. promote  -- parse_stmt("T name;") in a handler yields a VAR_DECL wherever
//      it will land. Spliced at top level that is malformed: IRGen rejects it
//      with "Unknown variable" because the var was never registered as a global.
//
//   2. register -- declarations in the fragment must exist before anything
//      references them, exactly as pass 1 precedes pass 2 for source statements.
//
//   3. DRAIN, then check -- registerDeclarations can specialize a generic type
//      (an `Array<int>` field or local in the handler's output), which only
//      QUEUES its ctor/dtor templates. checkStmtSlot's callees consult
//      needsCleanup / hasDestructor. Check before draining and those read false:
//      the aggregate gets passed by value instead of by reference and no DROP is
//      emitted, so `push()` on it writes through a stale null pointer and it
//      leaks. Silent in both engines at every -O.
bool TypeChecker::checkTopLevelSplice(std::vector<std::unique_ptr<Node>>& spliced) {
    promoteVarDeclsToGlobals(spliced);

    size_t errorsBefore = diag.numErrors();
    for (auto& s : spliced) {
        if (s) registerDeclarations(*s);
    }
    // Inside a decorator expansion, not over a type still awaiting one: of two stacked
    // decorators, the first's output (`hash`) is registered here before the second has emitted
    // `==`, and a umap ctor specialized now would find no HASHABLE.
    drainSpecializationsExcept(awaitingDecoration_);
    for (auto& s : spliced) {
        if (s) checkStmtSlot(s);   // desugar node-swap (foreach -> for) in place
    }
    if (diag.numErrors() == errorsBefore) return true;
    forgetInlineFactsUnder(spliced);
    return false;
}

// See the declaration. A recorded declaration left behind would be read after the fragment
// is freed: measureInlineFactsBottomUp walked a decorator's failed output (an access violation
// in the gate's interpreter leg, a stale read elsewhere).
void TypeChecker::forgetInlineFactsUnder(const std::vector<std::unique_ptr<Node>>& roots) {
    std::unordered_set<const Node*> under;
    std::function<void(const Node&)> collect = [&](const Node& n) {
        under.insert(&n);
        n.forEachChild(collect);
    };
    for (const auto& r : roots)
        if (r) collect(*r);
    std::erase_if(deferredInlineFacts_, [&](const Node* fn) { return under.count(fn) != 0; });
    std::erase_if(inlineFactsPending_, [&](const auto& kv) { return under.count(kv.second) != 0; });
}

// A checked fragment (checkTopLevelSplice) replaces program.statements[i]. All of it is checked
// but a graft or decorator, which checkStmt cannot expand: the top-level walk expands those when
// it reaches them and passes over the rest. Recorded only here, where the nodes enter the program
// and stay until the walk reaches them, so no recorded node is freed first.
void TypeChecker::spliceIntoProgram(Program& program, size_t i, std::vector<std::unique_ptr<Node>>& spliced) {
    for (const auto& s : spliced)
        if (s && s->kind != NodeKind::GRAFT_DIRECTIVE && s->kind != NodeKind::DECORATOR_DECL)
            checkedSplices_.insert(s.get());
    program.statements.erase(program.statements.begin() + i);
    program.statements.insert(program.statements.begin() + i,
                              std::make_move_iterator(spliced.begin()),
                              std::make_move_iterator(spliced.end()));
}

static const char* const kGraftRefusal = "#graft: operand must produce 'Syntax'";

bool TypeChecker::expandGraftAtIndex(Program& program, size_t i) {
    PROFILE("TypeChecker::expandGraftAtIndex");
    compile_timing::TcScope _tc(compile_timing::TcPhase::Expansion);
    auto& graftNode = *program.statements[i];
    auto& g = graftNode.graftDirective;
    if (!g.sourceExpr) {
        diag.error("#graft: missing operand", graftNode.getLocation(), "");
        return false;
    }

    if (!checkSyntaxOperand(*g.sourceExpr, kGraftRefusal, g.sourceExpr->getLocation())) return false;
    size_t prefixEnd = i;
    auto handleOpt = evaluateSyntaxOperand(*g.sourceExpr, program, prefixEnd, nullptr,
                                           graftNode.getLocation());
    // The comptime-eval lift may shift indices forward; track i with it.
    i = prefixEnd;
    if (!handleOpt) return false;   // includes compile_error, already reported
    auto cloned = syntaxArena_.cloneTemplate(*handleOpt);
    if (!cloned) {
        diag.error("#graft: invalid Syntax handle returned by comptime eval",
                   g.sourceExpr->getLocation(), "");
        return false;
    }

    // Type-alias form: `using IDENT = #graft <expr>;`. The parser
    // registered a forward-declared struct under `aliasName`; the
    // handler returned a Syntax wrapping either a STRUCT_DECL (we
    // finalize the placeholder with its fields) or a TYPE_REF
    // (deferred to a follow-up — placeholder-retargeting needs more
    // design). Either way we do NOT splice statements at this site;
    // the directive's only effect is the type binding.
    if (g.boundTypePlaceholder) {
        return finalizeUsingGraft(program, i, g, *cloned);
    }

    std::vector<std::unique_ptr<Node>> spliced = unwrapSplicedStatements(std::move(cloned));

    if (!checkTopLevelSplice(spliced)) return false;
    spliceIntoProgram(program, i, spliced);
    return true;
}

// The name a decorator is written with, bare or called; null for any other expression.
static const Node* decoratorName(const DecoratorDeclData& d) {
    const Node* e = d.decoratorExpr.get();
    if (e && e->kind == NodeKind::CALL) e = e->call.callee.get();
    return e && e->kind == NodeKind::IDENTIFIER ? e : nullptr;
}

static Strng decoratorLabel(const DecoratorDeclData& d) {
    const Node* name = decoratorName(d);
    return name ? Strng("@") + name->identifier.name.c_str() : Strng("(unnamed decorator)");
}

bool TypeChecker::failDecorator(Node& wrapper) {
    wrapper.decoratorDecl.failed = true;
    registerDeclarations(*wrapper.decoratorDecl.decoratedDecl);
    return false;
}

// Expand `@<expr> <decl>`. Comptime-evaluates the synthesized
// CALL `decoratorExpr(__decoratee())` (or, when decoratorExpr is
// already a CALL, the same call with the decorated decl prepended to
// its args). The handler returns a Syntax whose cloned AST replaces
// the wrapper in `program.statements`.
//
// The decorated decl flows into the handler via the `__decoratee()`
// intrinsic, which reads `g_currentDecoratee` — a thread-local arena
// handle this routine sets immediately before comptime eval and
// resets afterward. The decoratedDecl is registered in the comptime
// arena via `registerNode(clone)` so the handle stays valid for the
// duration of the eval and the original AST remains owned by the
// wrapper (in case eval fails and we need to leave the AST intact).
bool TypeChecker::expandDecoratorAtIndex(Program& program, size_t i) {
    PROFILE("TypeChecker::expandDecoratorAtIndex");
    compile_timing::TcScope _tc(compile_timing::TcPhase::Expansion);
    // The OUTERMOST expansion records what awaits decoration, before a stacked decorator moves
    // its decl out of the wrapper, and keeps it until the expansion is over.
    struct AwaitingScope {
        int& depth;
        std::vector<AwaitingDecoration>& awaiting;
        ~AwaitingScope() { if (--depth == 0) awaiting.clear(); }
    };
    if (decoratorDepth_ == 0)
        awaitingDecoration_ = typesAwaitingDecoration(program, i, visibleHere().unit);
    ++decoratorDepth_;
    AwaitingScope awaitingScope{decoratorDepth_, awaitingDecoration_};
    // CRITICAL: never hold references to program.statements[*] or
    // their internals across mutating ops. The recursive chained-
    // decorator path inserts / erases, which can reallocate the
    // underlying vector and invalidate references. Re-acquire
    // program.statements[i] by index after every mutation.
    {
        auto& wrapper0 = *program.statements[i];
        auto& d0 = wrapper0.decoratorDecl;
        if (d0.failed) return false;
        if (!d0.decoratorExpr || !d0.decoratedDecl) {
            diag.error("@<expr>: missing decorator expression or decorated decl",
                       wrapper0.getLocation(), "");
            return false;
        }
    }

    // Chained decorators: `@a @b decl` parses as
    // DECORATOR_DECL(a, DECORATOR_DECL(b, decl)). Conceptually `b`
    // runs first, then `a` sees `b`'s output. Recursively rewrite
    // the inner DECORATOR_DECL in place so `a` receives `b`'s
    // expansion as its decoratee.
    if (program.statements[i]->decoratorDecl.decoratedDecl->kind == NodeKind::DECORATOR_DECL) {
        // Move the inner DECORATOR_DECL out, expand it at position
        // i+1, then move the single resulting statement back into
        // the (now-fresh-pointer) wrapper's decoratedDecl.
        program.statements.insert(program.statements.begin() + i + 1,
                                   std::move(program.statements[i]->decoratorDecl.decoratedDecl));
        bool ok = expandDecoratorAtIndex(program, i + 1);
        if (!ok) {
            // Restore consistency: put the (unexpanded) inner back so
            // d.decoratedDecl isn't null. Caller skips and surfaces
            // diagnostics from the inner expansion.
            program.statements[i]->decoratorDecl.decoratedDecl
                = std::move(program.statements[i + 1]);
            program.statements.erase(program.statements.begin() + i + 1);
            program.statements[i]->decoratorDecl.failed = true;   // the inner one registered the declaration
            return false;
        }
        if (i + 1 >= program.statements.size()) {
            diag.error("@<expr>: inner decorator produced no output",
                       program.statements[i]->getLocation(), "");
            return false;
        }
        program.statements[i]->decoratorDecl.decoratedDecl
            = std::move(program.statements[i + 1]);
        program.statements.erase(program.statements.begin() + i + 1);
    }

    // Re-acquire after any chained-expansion mutation.
    auto& wrapper = *program.statements[i];
    auto& d = wrapper.decoratorDecl;

    // Surface a decorator-aware diagnostic before we let the
    // synthesized call's typechecker error fan out as "undefined
    // variable" + "cannot resolve function name" + cascade. Catches
    // the common shapes (bare @foo, with-args @foo(...)) where the
    // handler name resolves to nothing. Other shapes (member access,
    // computed expressions) fall through to the existing path.
    {
        const Node* calleeNode = decoratorName(d);
        if (calleeNode && callables.overloadsIn(calleeNode->identifier.name, visibleHere()).empty()) {
            diag.error(
                Strng("Decorator @") + Strng(calleeNode->identifier.name.c_str()) +
                ": no function with that name is in scope. Decorator handlers "
                "must be exported by the current module or imported from another. "
                "Check the spelling and `import` list.",
                calleeNode->getLocation(), "");
            return failDecorator(wrapper);
        }
    }

    // Synthesize the CALL to evaluate. If decoratorExpr is already a
    // CALL, prepend the decoratee arg; otherwise wrap it. (Synthetic
    // nodes inherit no source location — diagnostics from comptime
    // eval point at the user-written expressions inside.)
    std::unique_ptr<Node> decoratee = Node::makeCall(
        Node::makeIdentifier(ISYM("__decoratee")),
        std::vector<std::unique_ptr<Node>>{});

    std::unique_ptr<Node> synthesized;
    if (d.decoratorExpr->kind == NodeKind::CALL) {
        // Clone the CALL with the decoratee prepended.
        auto& origCall = d.decoratorExpr->call;
        std::vector<std::unique_ptr<Node>> newArgs;
        newArgs.reserve(origCall.args.size() + 1);
        newArgs.push_back(std::move(decoratee));
        for (auto& a : origCall.args) {
            newArgs.push_back(a ? a->clone() : nullptr);
        }
        synthesized = Node::makeCall(origCall.callee->clone(), std::move(newArgs));
    } else {
        // Wrap the bare expr in a CALL with the decoratee as the only arg.
        std::vector<std::unique_ptr<Node>> args;
        args.push_back(std::move(decoratee));
        synthesized = Node::makeCall(d.decoratorExpr->clone(), std::move(args));
    }

    // Register a clone of the decorated decl in the type-checker's
    // own SyntaxArena (the same arena `evaluateSyntaxOperand` will
    // install as `g_comptimeSyntaxArena` for the duration of the
    // eval). Use clone (not move) so a failed eval leaves the
    // wrapper's decoratedDecl intact for re-tries / diagnostics.
    //
    // An exported declaration reaches the decorator unwrapped, as it was written after
    // `export`, so `is_struct()` and the rest answer for it; everything the decorator returns
    // is exported in turn (exportDecorated, below).
    const bool exported = d.decoratedDecl->kind == NodeKind::EXPORT_DECL;
    const Node& decoratedNode = exported ? *d.decoratedDecl->exportDecl.declaration : *d.decoratedDecl;
    int decorateeHandle = syntaxArena_.registerNode(decoratedNode.clone());
    int savedDecoratee = g_currentDecoratee;
    g_currentDecoratee = decorateeHandle;

    size_t prefixEnd = i;
    std::optional<int> handleOpt;
    const Strng refusal = Strng("Decorator ") + decoratorLabel(d) + " must return 'Syntax'";
    if (checkSyntaxOperand(*synthesized, refusal.c_str(), wrapper.getLocation()))
        handleOpt = evaluateSyntaxOperand(*synthesized, program, prefixEnd, nullptr,
                                          wrapper.getLocation());
    i = prefixEnd;

    g_currentDecoratee = savedDecoratee;

    if (!handleOpt) return failDecorator(wrapper);

    auto cloned = syntaxArena_.cloneTemplate(*handleOpt);
    if (!cloned) {
        diag.error("@<expr>: invalid Syntax handle returned by decorator",
                   wrapper.getLocation(), "");
        return failDecorator(wrapper);
    }

    // Hygiene: tag the cloned template with a fresh
    // expansion scope ID. Every identifier / binding / parameter
    // introduced by the macro body gets this ID unioned into its
    // scope set. The decoratee that was spliced back in (via
    // `$decl;` in the handler's quote) already had its use-site
    // scope sets baked in by the parser when the user wrote the
    // wrapped decl; those scope sets are preserved through clone,
    // and the union here adds the expansion scope alongside them.
    // The hygienic lookup will then prefer bindings whose scope set
    // is the most specific subset of the reference's scope set —
    // macro-introduced locals match macro references; user-original
    // identifiers (from $decl) match user references.
    int expansionId = freshExpansionScopeId();
    unionExpansionScopeRec(*cloned, expansionId);

    // Splice the handler's output in place of the wrapper.
    std::vector<std::unique_ptr<Node>> spliced = unwrapSplicedStatements(std::move(cloned));
    if (exported) exportDecorated(spliced);

    if (!checkTopLevelSplice(spliced)) {
        // Expansion attribution. Diagnostics fired inside the
        // spliced nodes point at the synthesized source — useful for
        // debugging the handler but opaque to a user who just wrote
        // `@foo` and got a confusing error. Append a NOTE pointing at
        // the original decorator site so the user sees both the inner
        // error AND the `@<expr>` call that produced it. Best-effort:
        // we use the wrapper's stored location (set by the parser
        // from the `@` token).
        diag.note(Strng("error(s) above came from expanding decorator ") +
                  decoratorLabel(d) + " applied here",
                  wrapper.getLocation(), "");
        d.failed = true;   // what it returned is registered, the declaration with it
        return false;
    }
    spliceIntoProgram(program, i, spliced);
    return true;
}

// `using IDENT = #graft <expr>;` finalize. The placeholder TypeInfo
// was registered at parse time; here we fill in its fields from the
// handler's returned Syntax. The GRAFT_DIRECTIVE is consumed (erased
// from program.statements) — its only output is the type binding.
//
// Supported handler returns:
//   - STRUCT_DECL: copy its fieldDecls into a TypeInfo::Fields and
//     call finalizeStruct(placeholder, fields). The placeholder
//     identity is preserved (parser-side references still resolve).
//   - TYPE_REF: deferred. Retargeting a placeholder to point at a
//     different existing type is delicate (callers hold the placeholder
//     pointer); design needed before wiring. Emit a clear error.
//   - Anything else: error.
bool TypeChecker::finalizeUsingGraft(Program& program, size_t i,
                                      GraftDirectiveData& g,
                                      Node& clonedIn) {
    // `quote { struct Foo { ... } }` returns its body as a BLOCK with
    // one STRUCT_DECL inside, whereas `parse_stmt("struct ...")`
    // returns the STRUCT_DECL directly. Unwrap so both handler shapes
    // work uniformly.
    Node* effective = &clonedIn;
    if (effective->kind == NodeKind::BLOCK
        && effective->block.statements.size() == 1
        && effective->block.statements[0]) {
        effective = effective->block.statements[0].get();
    } else if (effective->kind == NodeKind::BLOCK_EXPR
               && effective->blockExpr.statements.size() == 1
               && effective->blockExpr.statements[0]) {
        effective = effective->blockExpr.statements[0].get();
    }
    Node& cloned = *effective;
    if (cloned.kind == NodeKind::STRUCT_DECL) {
        TypeInfo::Fields fields;
        for (const auto& fd : cloned.structDecl.fieldDecls) {
            if (!fd) continue;
            fields.push_back(fd->fieldDecl.name, fd->fieldDecl.typeInfo, 0);
        }
        types.finalizeStruct(g.boundTypePlaceholder, fields);
        // Propagate scoped type aliases if the handler supplied any.
        if (!cloned.structDecl.typeAliases.empty()) {
            const_cast<TypeInfo*>(g.boundTypePlaceholder)->typeAliases =
                cloned.structDecl.typeAliases;
        }
    } else if (cloned.kind == NodeKind::ENUM_DECL) {
        // Counterpart of the STRUCT_DECL branch. The placeholder was
        // registered by the parser as a variant-less (incomplete) enum because
        // the `using enum` keyword said so; this fills in its variants,
        // payloads and tag, exactly as finalizeStruct fills in fields.
        std::vector<ISymbol> variantNames;
        std::vector<TypeInfo::ConstPointer> payloadTypes;
        variantNames.reserve(cloned.enumDecl.variants.size());
        payloadTypes.reserve(cloned.enumDecl.variants.size());
        for (const auto& v : cloned.enumDecl.variants) {
            variantNames.push_back(v.name);
            payloadTypes.push_back(v.payloadType);
        }
        // The parser could not know the tag -- `enum X : u16` is the handler's
        // choice -- so the placeholder carries none and the real one arrives
        // here. Default u8, matching an ordinary source enum with no `: T`.
        auto tagType = cloned.enumDecl.tagType;
        if (!tagType) { tagType = types.builtins().t_u8; }
        types.finalizeEnum(const_cast<TypeInfo*>(g.boundTypePlaceholder),
                           tagType, variantNames, payloadTypes);
    } else if (cloned.kind == NodeKind::TYPE_REF) {
        diag.error(Strng("`using ") + g.aliasName.c_str()
                   + " = #graft ...;`: handlers returning a TYPE_REF are "
                     "not yet supported (placeholder retargeting needs "
                     "design). Wrap the type in a struct, or wait for "
                     "the follow-up.",
                   program.statements[i]->getLocation(), "");
        return false;
    } else {
        diag.error(Strng("`using ") + g.aliasName.c_str()
                   + " = #graft ...;`: handler must return a Syntax wrapping "
                     "a STRUCT_DECL (got a different node kind)",
                   program.statements[i]->getLocation(), "");
        return false;
    }

    // Drain pending ctor/dtor specializations triggered during the
    // comptime eval of the handler body. The sub-parser inside
    // `parse_stmt` may have specialized field types (e.g. `Array<int>`)
    // and queued their ctor/dtor for specialization; without this
    // drain, those specializations never materialize and the
    // generated IR for users of the alias gets the field types
    // without their ctor/dtor wiring — push() on a default-state
    // Array<int> field segfaults because the array's heap header
    // was never allocated. Mirrors the call in
    // expandGraftAtIndex's statement-splice path.
    processPendingCtorDtorSpecializations();

    // Consume the directive — no statement output. The forward struct
    // was registered at parse-time; finalizeStruct above filled in its
    // fields, so any subsequent reference to `g.aliasName` resolves.
    program.statements.erase(program.statements.begin() + i);
    return true;
}

size_t TypeChecker::failuresAccounted() const {
    return diag.numErrors() + skippedComptimeEvals_;
}

bool TypeChecker::checkSyntaxOperand(Node& operand, const char* refusal, const SourceLocation& at) {
    const size_t failuresBefore = failuresAccounted();
    auto type = checkExpr(operand, nullptr);
    if (type == callables.types().builtins().t_syntax) return true;
    if (type || failuresAccounted() == failuresBefore)
        diag.error(Strng(refusal) + " (got " + (type ? type->name.c_str() : "<unresolved>") + ")", at, "");
    return false;
}

// Macro kernel — comptime-eval a Syntax-typed expression (the operand of
// `#graft`, or the handler call wrapped by a sigil-literal lowering).
// Moves the prefix [0, prefixEnd) into a temp Program, IR-gens it, runs
// the comptime evaluator on `{ return sourceExpr; }`, reads the int64
// result (a SyntaxArena handle). Returns nullopt on diagnostic / eval
// failure, and when the handler returned compile_error.
void TypeChecker::noteExpansionSite(const Node& sourceExpr, const SourceLocation& useSite) {
    const CallableInfo* handler = sourceExpr.kind == NodeKind::CALL ? sourceExpr.call.resolvedCallable : nullptr;
    Strng what("a macro");
    if (handler && std::string(handler->name.c_str()).rfind("__sigil__", 0) == 0)
        what = Strng("a `#literal` handler of module `") + handler->module.c_str() + "`";
    else if (handler)
        what = Strng("`") + handler->name.c_str() + "` (module `" + handler->module.c_str() + "`)";
    expansionSites_.push_back({useSite, what});
}

void TypeChecker::warn(const Strng& msg, const SourceLocation& loc, const Strng& suggestion) {
    diag.warning(msg, loc, suggestion);
    for (const auto& [site, what] : expansionSites_) {
        if (site.sourceId == loc.sourceId && site.startLine == loc.startLine &&
            site.startColumn == loc.startColumn && site.endLine == loc.endLine &&
            site.endColumn == loc.endColumn) {
            diag.note(Strng("in code generated by ") + what + ", which has no source of its own: "
                      "the fix belongs in the generator", loc, "");
            return;
        }
    }
}

// The top-level statements [from, to) of `program`, moved into `part` for a generator that takes a
// Program, and moved back when this goes, a throw included.
struct LentStatements {
    Program part;
    LentStatements(Program& program, size_t from, size_t to) : owner(program), first(from) {
        part.statements.reserve(to - from);
        for (size_t k = from; k < to; ++k) part.statements.push_back(std::move(owner.statements[k]));
    }
    ~LentStatements() {
        for (size_t k = 0; k < part.statements.size(); ++k)
            owner.statements[first + k] = std::move(part.statements[k]);
    }
    LentStatements(const LentStatements&) = delete;
    LentStatements& operator=(const LentStatements&) = delete;

private:
    Program& owner;
    size_t first;
};

// Whether evaluating `source` at compile time can read a global of `unit`, the unit being
// compiled. Another module's handler, given literals (a sigil's text) or the decorated
// declaration, cannot name one.
static bool canReadUnitGlobals(const Node& source, ISymbol unit) {
    switch (source.kind) {
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::NULL_LITERAL:
            return false;
        case NodeKind::CALL: {
            const CallableInfo* callee = source.call.resolvedCallable;
            if (!callee || callee->module == unit) return true;
            return std::any_of(source.call.args.begin(), source.call.args.end(),
                               [&](const auto& arg) { return arg && canReadUnitGlobals(*arg, unit); });
        }
        default:
            return true;
    }
}

// The persistent comptime context (comptimeGen_, comptimeIR_), seeded with `prefix`'s
// declarations.
void TypeChecker::startComptimeContext(Program& prefix, bool buildsQueuedLifecycle) {
    comptimeGen_ = std::make_unique<IRGen>(&owner_, ctx);
    comptimeGen_->role_ = "the persistent comptime evaluator";
    // Run comptime at the BUILD opt level, not a special-cased -O0. A module spec instantiated/pipelined
    // during a comptime eval (e.g. len@Array<u8> reached from __phorm_init) is the SAME body the module
    // backend serializes; building it at -O0 here (framed) while the backend is -O2 (frameless) ships a
    // body whose frame mode disagrees with the module -- and WHICH specs a comptime touches varies with
    // parallel build timing, so the pmod's frameless bit would differ between builds. A small body is
    // cheap at any level, and a large one runs FASTER on the comptime interpreter when optimized. ModuleLoader::optLevel_ is the process-global build level.
    comptimeGen_->setOptLevel(ModuleLoader::getOptLevel());
    comptimeGen_->setComptimeEval(true);
    comptimeGen_->setComptimeUnit(currentModuleName_);
    comptimeGen_->setComptimeBaseIR(comptimeBaseIR_);
    comptimeGen_->setBaseHasLifecycle(!buildsQueuedLifecycle);
    // Reuse one comptime Interpreter across this module's grafts.
    comptimeGen_->setUsePersistentComptimeInterp(true);
    comptimeIR_ = comptimeGen_->generate(prefix, false);
}

ComptimeEvalScope::ComptimeEvalScope(SyntaxArena& arena, CompileContext& ctx, DiagnosticEngine& diag,
                                     TypeInfo::ConstPointer expectedType, const SourceLocation& useSite,
                                     const std::unordered_map<ISymbol, TypeInfo::ConstPointer>* typeScope)
    : arena_(std::exchange(g_comptimeSyntaxArena, &arena)),
      ctx_(std::exchange(g_comptimeCtx, &ctx)),
      diag_(std::exchange(g_comptimeDiag, &diag)),
      expected_(std::exchange(g_comptimeExpectedType, expectedType)),
      useSite_(std::exchange(g_comptimeUseSite, useSite)),
      cursor_(std::exchange(g_comptimeUseSiteCursor, 0)),
      typeScope_(std::exchange(g_comptimeTypeScope, typeScope)) {}

ComptimeEvalScope::~ComptimeEvalScope() {
    g_comptimeSyntaxArena = arena_;
    g_comptimeCtx = ctx_;
    g_comptimeDiag = diag_;
    g_comptimeExpectedType = expected_;
    g_comptimeUseSite = useSite_;
    g_comptimeUseSiteCursor = cursor_;
    g_comptimeTypeScope = typeScope_;
}

std::optional<int> TypeChecker::evaluateSyntaxOperand(Node& sourceExpr,
                                                       Program& program,
                                                       size_t& prefixEnd,
                                                       TypeInfo::ConstPointer expectedType,
                                                       SourceLocation useSite) {
    noteExpansionSite(sourceExpr, useSite);

    // Bail if there are already diagnostics — IRGenning a prefix that
    // contains a typecheck error would deref null type pointers.
    if (diag.hasErrors()) {
        ++skippedComptimeEvals_;
        return std::nullopt;
    }

    // Per-graft comptime-cost probe (kGraftTimings). Sub-phase accumulators; the
    // timestamp reads are cheap and always run, but nothing is recorded unless the
    // flag is on. See compile_timing::GraftRecord.
    static const bool kGraft = kGraftTimings.asBool();
    compile_timing::GraftRecord gr;
    gr.module = currentModuleName_;
    gr.prefixStmts = static_cast<uint32_t>(prefixEnd);
    uint64_t tGraft = compile_timing::now_ns();

    // Settle queued ctor/dtor specializations BEFORE any comptime lowering.
    //
    // Comptime eval lowers the whole reachable function set into comptimeIR_, and
    // IRGen bakes the aggregate calling convention at that moment: passByPointer is
    // needsCleanup(T) || size > 8, and needsCleanup keys on HAS_DESTRUCTOR. A
    // generic type minted during pass 2 (`T[]` in a generic body specialized at
    // T=int mints `Array<int>`) only has its ctor/dtor templates QUEUED by
    // specializeGenericType. Lower before draining that queue and the whole chain --
    // push@Array<int>, _grow, _grow_uninit -- is compiled with needsCleanup=0, so
    // the array is passed BY VALUE: _grow reallocates a copy and push writes through
    // the caller's stale null pointer.
    //
    // finalizeComptimeEvals nulls comptime-owned bodies so the artifact recompiles
    // them, but the imported module specializations underneath keep their comptime
    // bodies, so those must be compiled right the first time.
    //
    // Cheap: the queue is empty on the common path, and this runs once per graft.
    //
    // EXCEPT what is queued over a type a decorator has yet to finish. The parser queues
    // `umap<Point,int>`'s ctor wherever `main` names it, and that ctor asserts HASHABLE: drained
    // here, ahead of `@derive struct Point`, it would fire before `@derive` emits `hash`. Those
    // entries go back on the queue for the drain that follows the decorators. The prefix this
    // eval lowers ends before the decorator, so it cannot reach them.
    std::vector<AwaitingDecoration> awaiting = awaitingDecoration_;
    for (const auto& a : typesAwaitingDecoration(program, prefixEnd, visibleHere().unit))
        awaiting.push_back(a);
    drainSpecializationsExcept(awaiting);

    // Ensure every enum finalized so far has its synthesized lifecycle resident in
    // the persistent base IR (module-compile path), so the comptime eval links to it
    // via callable->function rather than synthesizing its own copy.
    // Held back the same way: glue for `umap<Point,int>` drops the `Array<UMapBucket<Point,int>>`
    // whose destructor waits on the queue above, so built now it finds nothing to call.
    std::vector<TypeInfo::ConstPointer> lifecycleHeldBack;
    if (!awaiting.empty()) {
        std::vector<TypeInfo::ConstPointer> lifecycleNow;
        for (auto t : callables.takePendingLifecycle()) {
            const bool hold = teardownMentionsAny(t, awaiting);
            CTORDTOR_LOG("graft lifecycle " << (hold ? "HOLDS " : "builds ") << t->traceName());
            (hold ? lifecycleHeldBack : lifecycleNow).push_back(t);
        }
        callables.requeuePendingLifecycle(lifecycleNow);
    }
    CTORDTOR_LOG("graft lifecycle: lifecycleGen_=" << (lifecycleGen_ ? "yes" : "no") << ", requeues "
                 << lifecycleHeldBack.size() << " held back before the eval; comptimeGen_="
                 << (comptimeGen_ ? "exists" : "new"));
    if (lifecycleGen_) lifecycleGen_->synthesizePendingLifecycle();
    callables.requeuePendingLifecycle(lifecycleHeldBack);

    // Persistent comptime context. Create the comptime IRGen +
    // IR on the FIRST graft (seeding the prefix's globals + init via generate), then
    // REUSE it for every later graft: the handler closure materialises + O0-pipelines
    // ONCE and later grafts reuse it (the demand-BFS + pipeline already skip already-
    // linked/pipelined functions). No throwaway IR, no per-graft re-pipeline, no
    // per-graft dangling scan; ci->function into comptimeIR_ stays valid until
    // finalizeComptimeEvals() nulls + frees it at end-of-typecheck, before generate()'s
    // Pass 3.5.
    if (!comptimeGen_) {
        uint64_t tCompile = compile_timing::now_ns();
        // generate() consumes a Program; move the prefix in and back (AST nodes reused).
        // NOTHING during pass 1.5 (preExpanding_): the prefix is not checked yet, and
        // generate() lowers its globals' initializers, which an unchecked one cannot be (an
        // array global's literal has no type). An imported handler needs none of it -- its
        // module is checked, and no comptime code reads this unit's globals.
        comptimeSeededEnd_ = preExpanding_ ? 0 : prefixEnd;
        LentStatements prefix(program, 0, comptimeSeededEnd_);
        startComptimeContext(prefix.part, lifecycleGen_ == nullptr);
        gr.prefixCompileNs += compile_timing::now_ns() - tCompile;
    } else if (comptimeIR_ && !preExpanding_ && prefixEnd > comptimeSeededEnd_ &&
               canReadUnitGlobals(sourceExpr, unitModule_)) {
        // Seeded further up the file: the globals declared since, which this handler can name.
        uint64_t tCompile = compile_timing::now_ns();
        LentStatements since(program, comptimeSeededEnd_, prefixEnd);
        comptimeGen_->extendComptimePrefix(since.part, *comptimeIR_);
        comptimeSeededEnd_ = prefixEnd;
        gr.prefixCompileNs += compile_timing::now_ns() - tCompile;
    }
    (void)tGraft;

    size_t _arenaSzBefore = syntaxArena_.size();
    std::optional<int64_t> handleOpt;
    if (comptimeIR_) {
        ComptimeEvalScope scope(syntaxArena_, ctx, diag, expectedType, useSite,
                                transportedTypeScope_.empty() ? nullptr : &transportedTypeScope_.back());
        compile_timing::RunBlockPhases rbBefore = compile_timing::g_runBlockPhases;
        uint64_t tEval = compile_timing::now_ns();
        handleOpt = comptimeGen_->evaluateSyntaxSource(sourceExpr, *comptimeIR_, diag);
        gr.syntaxEvalNs += compile_timing::now_ns() - tEval;
        const compile_timing::RunBlockPhases& rbA = compile_timing::g_runBlockPhases;
        gr.seWrapperNs   += rbA.wrapperNs   - rbBefore.wrapperNs;
        gr.seDemandNs    += rbA.demandNs    - rbBefore.demandNs;
        gr.sePipelineNs  += rbA.pipelineNs  - rbBefore.pipelineNs;
        gr.seInterpCtorNs+= rbA.interpCtorNs- rbBefore.interpCtorNs;
        gr.seRunInitNs   += rbA.runInitNs   - rbBefore.runInitNs;
        gr.seBuildRpNs   += rbA.buildRpNs   - rbBefore.buildRpNs;
        gr.seCallNs      += rbA.callNs      - rbBefore.callNs;
    }

    if (kGraft) compile_timing::recordGraft(gr);

    MACRO_LOG("evalSyntaxOperand: module='%s' tc=%p arena=%p sizeBefore=%zu sizeAfter=%zu handle=%s comptimeGen=%p",
              currentModuleName_.empty() ? "(none)" : currentModuleName_.c_str(),
              (void*)this, (void*)&syntaxArena_, _arenaSzBefore, syntaxArena_.size(),
              handleOpt ? std::to_string(*handleOpt).c_str() : "(none)", (void*)comptimeGen_.get());

    if (!handleOpt) return std::nullopt;
    // Negative is compile_error's sentinel: the handler reported, and its diagnostic is the
    // final word, so every expansion ends here without adding one about the handle.
    if (*handleOpt < 0) return std::nullopt;
    return static_cast<int>(*handleOpt);
}

// End-of-typecheck teardown for the persistent comptime context. Runs
// ONCE per module (from checkWithExpansion), AFTER the last graft and BEFORE the
// artifact generate(): null every callable whose body lives in the comptime IR so
// (1) a comptime-compiled specialization (e.g. push@Array<Syntax>) does not survive
// into generate()'s Pass-3.5 skip-if-linked check and dangle into the freed comptime
// IR, and (2) the artifact re-materialises anything it genuinely needs. Then free the
// comptime IR + gen. Idempotent; no-op when no graft ran.
void TypeChecker::finalizeComptimeEvals() {
    if (!comptimeIR_) { comptimeGen_.reset(); return; }
    comptimeRanModules_.insert(comptimeIR_->comptimeRanModules.begin(), comptimeIR_->comptimeRanModules.end());
    // Tear down the persistent comptime interpreter (runFini) FIRST, while
    // comptimeIR_ and the ci->function links its destructors dispatch through are still
    // live -- nulling them first would leave runFini with unlinked destructors.
    if (comptimeGen_) comptimeGen_->finalizeComptimeInterp();
    std::unordered_set<Function*> deadFns;
    for (auto& f : comptimeIR_->functions) if (f) deadFns.insert(f.get());

    // NULLING THE LINK IS ONLY HALF THE REPAIR for a type's LIFECYCLE GLUE.
    //
    // The comptime IRGen shares this Runtime's TypeRegistry and CallableRegistry
    // (it is constructed from the same CompileContext), so a glue body it built
    // is recorded in state that outlives the IR holding it. Two fields end up
    // referring to the dead IR: `ci->function`, which the loop below clears, and
    // the registry's pending-lifecycle QUEUE, which synthesizeLifecycle already
    // consumed with takePendingLifecycle. Clearing the link without restoring the
    // queue entry leaves the type with no body and nothing left to rebuild it
    // from -- and because a glue callable is compiler-generated, the failure
    // surfaces much later out of compileAll as "unlinked call target 'S@S*' ...
    // no code and no trampoline", naming a function nobody wrote.
    //
    // Whether a type's glue lands here at all is pure ordering luck: a type
    // queued before the first #run has its dtor built into the artifact IR and
    // survives, while the copy/move pair the post-typecheck sweep queues after it
    // is drained by the comptime pipeline and does not.
    //
    // Collected BEFORE the nulling loop, because afterwards a lost body and one
    // that was never built are indistinguishable. Requeueing is safe when the
    // artifact happens to have the body already: synthesizeLifecycle resolves
    // each member through linkOrBuild, which links an existing body by funcId
    // rather than building a second one.
    std::vector<TypeInfo::ConstPointer> requeue;
    auto glueDied = [&](const CallableInfo* ci) {
        if (!ci) return false;
        Function* fn = linkedFunction(const_cast<CallableInfo*>(ci));
        return fn && deadFns.count(fn) > 0;
    };
    callables.types().forEachType(
        [&](ISymbol name, ISymbol module, TypeInfo::ConstPointer t) {
            (void)name; (void)module;
            if (!t) return;
            // SCRIPT-LOCAL TYPES ONLY. A module-owned type's glue is published as a
            // spec and re-served on demand, so it is not at risk -- and putting
            // it back on the queue is actively harmful in a Runtime that compiles
            // more than once, where the same types recur across compiles: the glue is rebuilt every time
            // and `ci->function` re-linked to each new body, while code already
            // compiled against the previous one keeps calling that. The drop then
            // dispatches somewhere nothing runs and the value is never freed.
            //
            // This requeue exists for the opposite shape: a SCRIPT-local struct's
            // synthesized copy ctor (`S@S*`, reported with module '(none)'), which no
            // spec store can serve because the script is not a module. That is the
            // whole population this needs to cover.
            if (t->module != sym::NO_MODULE) return;
            // The user's own destructor is not glue -- it has a declaration and
            // gets rebuilt from its AST like any other function.
            const CallableInfo* dtor =
                (t->destructor_ && t->destructor_ != t->userDestructor_) ? t->destructor_ : nullptr;
            if (glueDied(dtor) || glueDied(t->copyCtor) ||
                glueDied(t->moveCtor) || glueDied(t->defaultCtor))
                requeue.push_back(t);
        });

    // linkedFunction, not the raw arm: this walks EVERY callable, so it reads
    // the union for externs and intrinsics too. Their arm reinterpreted as a
    // `Function*` is a garbage address, and a garbage address that happened to
    // collide with a dead body would null out an intrinsic's handler here.
    for (const auto& ci : callables.allCallables())
        if (Function* fn = linkedFunction(ci.get()); fn && deadFns.count(fn)) {
            CALLABLES_LOG("comptime-IR teardown UNLINKS '" << ci->mangledName.c_str()
                          << "' module='" << (ci->module.empty() ? "(none)" : ci->module.c_str())
                          << "' kind=" << (int)ci->kind);
            ci->function = nullptr;
        }
    callables.requeuePendingLifecycle(requeue);
    comptimeIR_.reset();
    comptimeGen_.reset();
    comptimeSeededEnd_ = 0;
}

// Is a specialization's parameters-only name held by a SIBLING, one returning another type? The
// parameters alone do not tell apart two specializations whose return types differ:
// `function<T> span(span<remove_const<T>> src) -> span<T>` gives T = double and T = const double
// each a `span(span<double>)`. Whichever registers second takes the type-args name, whichever of
// the two paths registers it: the eager constructor drain (processPendingCtorDtorSpecializations)
// or the on-demand one (specializationMangledName).
static bool siblingHoldsName(const CallableInfo* holder, const TypeInfo::Signature& sig) {
    return holder && !holder->signature.empty() && !sig.empty() && holder->signature[0] != sig[0];
}

void TypeChecker::processPendingCtorDtorSpecializations() {
    compile_timing::TcScope _tc(compile_timing::TcPhase::CtorDtor);
    static thread_local int recursionDepth = 0;   // per-thread: concurrent module front-ends
    recursionDepth++;
    if (recursionDepth > 1000) {
        auto& pending = callables.types().getPendingCtorDtorSpecializations();
        std::string msg = "processPendingCtorDtorSpecializations: recursion depth " +
            std::to_string(recursionDepth) + " exceeded limit. pending=" +
            std::to_string(pending.size()) + " entries:\n";
        for (size_t i = 0; i < pending.size() && i < 20; i++) {
            auto& p = pending[i];
            msg += "  [" + std::to_string(i) + "] " +
                   p.ast->functionDecl.name.c_str() + " " +
                   p.ast->functionDecl.type->name.c_str() + " module=" +
                   p.module.c_str() + "\n";
        }
        throw std::runtime_error(msg);
    }

    auto& pending = callables.types().getPendingCtorDtorSpecializations();
    CTORDTOR_LOG("enter depth=" << recursionDepth << " pending=" << pending.size());

    for (size_t si = 0; si < pending.size(); ++si) {
        // Copy entry — processing may add to pending, invalidating references
        auto spec = std::move(pending[si]);
        auto& ast = spec.ast;
        auto& bindings = spec.bindings;
        // A drain entered from inside a body this one is checking (drainSpecializationsExcept,
        // for a `#literal` operand) walks the same queue from its start: the entries an outer
        // drain already took are empty here, and are that drain's to finish.
        if (!ast) continue;

        // NTTP: a generic ctor with value (non-type) params (e.g. the
        // `Array(T<N> buf)` converting ctor) cannot be eagerly
        // specialized by type-args alone — N is bound from a call
        // argument, not from the constructed type. Skip it here; the
        // on-demand call path (trySpecializeGeneric →
        // finalizeSpecialization) infers N and injects the const.
        if (ast && ast->kind == NodeKind::FUNCTION_DECL
            && !ast->functionDecl.valueParams.empty()) {
            CTORDTOR_LOG("SKIP value-param ctor '"
                         << ast->functionDecl.name.c_str() << "' (valueParams="
                         << ast->functionDecl.valueParams.size() << ")");
            continue;
        }

        CTORDTOR_LOG("depth=" << recursionDepth << " [" << si << "/" << pending.size()
                     << "] " << ast->functionDecl.name.c_str()
                     << " " << ast->functionDecl.type->name.c_str()
                     << " module=" << spec.module.c_str());

        // Check for null types in signature before proceeding
        {
            bool hasNull = false;
            for (size_t ti = 0; ti < ast->functionDecl.type->fields.types.size(); ti++) {
                auto t = ast->functionDecl.type->fields.types[ti];
                if (!t) {
                    CTORDTOR_LOG("  ERROR: sig[" << ti << "] is NULL in "
                                 << ast->functionDecl.name.c_str() << " "
                                 << ast->functionDecl.type->name.c_str());
                    hasNull = true;
                }
            }
            if (hasNull) continue;  // skip this broken specialization
        }

        // The const-source copy constructor of a specialization that may not be copied from
        // const (`Array<Node>` for a Node copied only from mutable, C++'s `T(T&)`) is never
        // called -- such a copy is refused where it is written -- and its body does not
        // compile for it, so it is not specialized. Asked HERE, when the pending list drains,
        // not when the type was specialized: `Array<Node>` is minted inside `Node`'s own
        // declaration, before `Node(Node* src)` registers and says how Node copies.
        if (TypeInfo::ConstPointer src = callables.types().copyCtorSource(*ast);
            src && src->base->isConst() &&
            !callables.types().copyMayDropConst(ast->functionDecl.type->fields.types[0])) {
            continue;
        }

        // Substitute types in the function body
        substituteTypesInNode(*ast, bindings, spec.module);
        rewriteStructCasts(*ast);

        // Build the specialized function signature
        TypeInfo::Signature sig;
        for (auto t : ast->functionDecl.type->fields.types) {
            sig.push_back(t);
        }

        // Register with CallableRegistry under the template's source module. A parameter that
        // names a module's own type bare (`Array(Row* ptr, size_t n)`) takes the type-args prefix,
        // spelled qualified: the specialization lives under the template's home, where two
        // modules' `Row` would otherwise share one name and one body.
        // AND A SIBLING'S NAME. The parameters alone do not tell apart two constructors whose
        // return types differ: `function<T> span(Array<remove_const<T>> a) -> span<T>` gives
        // `span<int>` and `span<const int>` each a `span(Array<int>)`, and the second to
        // register was handed the first ("already exists"), so `span<int> s = xs` found only
        // the one returning `span<const int>`. As the on-demand path does (specializationMangledName),
        // the parameters-only name stays canonical wherever it still distinguishes.
        const bool nameTaken =
            sig[0] && !sig[0]->genericTypeArgs.empty() &&
            siblingHoldsName(callables.get(CallableRegistry::mangleName(ast->functionDecl.name, sig), spec.module),
                             sig);
        CallableInfo* callable = nullptr;
        if ((CallableRegistry::paramsNameBareModuleType(sig) || nameTaken) && sig[0] &&
            !sig[0]->genericTypeArgs.empty()) {
            ISymbol mangled = CallableRegistry::mangleName(ast->functionDecl.name,
                                                           sig[0]->genericTypeArgs, sig);
            callable = callables.registerFunction(ast->functionDecl.name, sig, spec.module, mangled);
        } else {
            callable = callables.registerFunction(ast->functionDecl.name, sig, spec.module);
        }
        if (callable) {
            ast->functionDecl.mangledName = callable->mangledName;
            callable->instantiation = true;
        }

        // Register constructor/destructor flags with TypeRegistry and
        // populate `TypeInfo` lifecycle caches. Constructors are classified
        // by shape (`function T(args…) -> T`); destructors by name
        // (KW_DESTRUCTOR), with the struct type extracted from the first
        // pointer param.
        if (auto ctorStructType = CallableRegistry::classifyAsCtor(
                ast->functionDecl.name, sig)) {
            callables.populateCtorCachesNewForm(ctorStructType, callable, sig);
        } else if (ast->functionDecl.name == sym::KW_DESTRUCTOR
                   && sig.size() >= 2 && sig[1] && sig[1]->isPointer() && sig[1]->base) {
            auto structType = sig[1]->base;
            if (kDropDebug) {
                fprintf(stderr, "SET destructor_: type='%s' callable='%s' funcId=%u callable=%p\n",
                        structType->name.c_str(),
                        callable ? callable->mangledName.c_str() : "(null)",
                        callable ? callable->funcId : 0,
                        (const void*)callable);
            }
            callables.populateDtorCaches(structType, callable);
        }

        // Type-check the function body
        auto funcType = ast->functionDecl.type;
        // If specialization is triggered from inside a closure/lambda body,
        // checkReturnStmt would otherwise check this function's own returns
        // against the *enclosing closure's* return type. Stash and clear so
        // returns inside the specialization body bind to currentFunction.
        // AND THE SAME ARGUMENT FOR BLOCK-EXPRESSION DEPTH.
        //
        // `checkReturnStmt` refuses a `return` whenever `blockExprDepth > 0`. That is
        // right for a block expression and nonsense for a TRANSPORTED BODY that merely
        // happens to be instantiated while the checker is inside one -- the body is its
        // own function and its returns are its own.
        //
        // A specialization is triggered WHEREVER THE INSTANTIATING SITE HAPPENS TO BE, so
        // a `cond ? `text {x}` : y` anywhere is enough: a backtick is the `string`
        // module's `#literal` handler and expands to a block expression, and a generic
        // first instantiated inside one would have every `return` in it rejected.
        //
        // Transported bodies need EVERY piece of checker context reset (module identity
        // included, on the same `enterTransportedScope` call below), which is why it is
        // one guard, shared with the two sibling specialization paths.
        std::optional<BodyContextScope> bodyContext;
        bodyContext.emplace(*this, ast.get());
        // TRANSPORTED: this body was written in the template's module and is
        // being checked here, at the site that instantiated it, with that site's
        // locals still on the scope stack. It must not see them -- everything it
        // may legitimately reach is injected immediately below.
        enterTransportedScope();
        CheckedAsModule asTemplateModule(*this, spec.module, &bindings, &ast->functionDecl.typeParams);

        // Inject module globals needed by template body (e.g., non-exported globals from defining module)
        for (const auto& [gname, gtype] : spec.globals) {
            declare(gname, gtype);
        }

        for (size_t i = 0; i < ast->functionDecl.paramNames.size(); ++i) {
            declareParam(ast->functionDecl.paramNames[i], funcType->fields.types[i + 1], false);
        }

        // No body when the specialized declaration is `= delete`.
        if (ast->functionDecl.body) {
            size_t errorsBefore = diag.numErrors();
            checkBlock(*ast->functionDecl.body);
            checkReturnsOnAllPaths(*ast->functionDecl.body, funcType->fields.types[0], *ast,
                                   "function '" + std::string(ast->functionDecl.name.c_str()) + "'");
            warnFlow(*ast->functionDecl.body);
            noteInstantiation(diag, errorsBefore, *ast, spec.site);
            stampSelfCost(*callable, ast->functionDecl);
            noteBorrowBody(callable, ast.get());
        }

        leaveScope();
        bodyContext.reset();

        // Queue for IRGen compilation, or just keep the AST alive for declAst.
        if (linkedFunction(callable)) {
            callables.ownAst(std::move(ast));
        } else {
            callables.addPendingSpecialization(std::move(ast), spec.module, false);
        }
    }
    pending.clear();
    recursionDepth--;
    // The queue is drained: the specializations whose hand-written ctors were waiting in it can
    // now have their whole lifecycle registered (TypeRegistry::completeSettledSpecializations).
    if (recursionDepth == 0) callables.types().completeSettledSpecializations();
}

// ============================================================================
// Macro kernel: splice substitution
// ============================================================================
// When the graft handler extracts a body from a `quote { ... }` template, it
// walks the cloned body and replaces every SPLICE_EXPR with its inner
// expression (the "identifier substitution" model -- `$n` becomes `n`, which
// then resolves in the use-site scope at type-check time).
//
// SPLICE_LIST_EXPR is intentionally rejected here: a list splice must
// expand into a sequence (statements / call args), not into a single node,
// so it cannot be substituted by this walker.
//
// Coverage: every node kind. The ones named below are walked in reading order (the slots follow
// it); the rest through Node::forEachChildSlot. A nested quote is left to number its own.
// Walk a quote body in pre-order and harvest its splice placeholders into
// the fills vector. Each SPLICE_EXPR / SPLICE_LIST_EXPR gets:
//   - its `slot` set to its index in fills (0, 1, 2, ...)
//   - its inner expr MOVED into fills[slot]
//   - left in the AST as a marker so __syn_instantiate can find and fill
//     the same positions at comptime.
// Pre-order traversal so a quote body's splice numbering matches the
// reading order — `quote { $a * $b }` → fills = [a, b].
void TypeChecker::collectSplices(Node& node,
                                 std::vector<std::unique_ptr<Node>>& fills,
                                 std::vector<bool>& isList,
                                 std::vector<SpliceMode>& modes) {
    if (node.kind == NodeKind::SPLICE_EXPR) {
        node.spliceExpr.slot = static_cast<int>(fills.size());
        fills.push_back(std::move(node.spliceExpr.expr));
        isList.push_back(false);
        modes.push_back(node.spliceExpr.mode);
        return;
    }
    if (node.kind == NodeKind::SPLICE_LIST_EXPR) {
        node.spliceListExpr.slot = static_cast<int>(fills.size());
        fills.push_back(std::move(node.spliceListExpr.expr));
        isList.push_back(true);
        modes.push_back(node.spliceListExpr.mode);
        return;
    }
    switch (node.kind) {
    case NodeKind::BINARY:
        if (node.binary.left)  collectSplices(*node.binary.left,  fills, isList, modes);
        if (node.binary.right) collectSplices(*node.binary.right, fills, isList, modes);
        break;
    case NodeKind::UNARY:
        if (node.unary.operand) collectSplices(*node.unary.operand, fills, isList, modes);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        if (node.incDec.operand) collectSplices(*node.incDec.operand, fills, isList, modes);
        break;
    case NodeKind::CALL:
        if (node.call.callee) collectSplices(*node.call.callee, fills, isList, modes);
        for (auto& a : node.call.args) if (a) collectSplices(*a, fills, isList, modes);
        break;
    case NodeKind::INDEX:
        if (node.index.array) collectSplices(*node.index.array, fills, isList, modes);
        for (auto& i : node.index.indices) if (i) collectSplices(*i, fills, isList, modes);
        break;
    case NodeKind::MEMBER_ACCESS:
        if (node.memberAccess.object) collectSplices(*node.memberAccess.object, fills, isList, modes);
        // Member-name-position splice carrier:
        // `obj.$field` / `obj.#field` parses with member=SPLICE_NAME and
        // a SPLICE_EXPR on memberExpr. Walk it so the slot gets stamped.
        if (node.memberAccess.memberExpr) collectSplices(*node.memberAccess.memberExpr, fills, isList, modes);
        break;
    case NodeKind::CAST_EXPR:
        if (node.castExpr.operand) collectSplices(*node.castExpr.operand, fills, isList, modes);
        break;
    case NodeKind::IF_EXPR:
        if (node.ifExpr.condition)  collectSplices(*node.ifExpr.condition,  fills, isList, modes);
        if (node.ifExpr.thenBranch) collectSplices(*node.ifExpr.thenBranch, fills, isList, modes);
        if (node.ifExpr.elseBranch) collectSplices(*node.ifExpr.elseBranch, fills, isList, modes);
        break;
    case NodeKind::BLOCK_EXPR:
        for (auto& s : node.blockExpr.statements) if (s) collectSplices(*s, fills, isList, modes);
        break;
    case NodeKind::BLOCK:
        for (auto& s : node.block.statements) if (s) collectSplices(*s, fills, isList, modes);
        break;
    case NodeKind::BUFFER_LITERAL:
        for (auto& e : node.bufferLiteral.elements) if (e) collectSplices(*e, fills, isList, modes);
        break;
    case NodeKind::EXPR_STMT:
        if (node.exprStmt.expr) collectSplices(*node.exprStmt.expr, fills, isList, modes);
        break;
    case NodeKind::VAR_DECL:
        // Name-position splice: VAR_DECL.nameExpr holds the SPLICE_EXPR
        // for `int $a = ...;` patterns. Recurse so its slot gets stamped
        // alongside expression-position splices.
        if (node.varDecl.nameExpr) collectSplices(*node.varDecl.nameExpr, fills, isList, modes);
        // Type-position splice carrier (`$T name;`).
        if (node.varDecl.typeExpr) collectSplices(*node.varDecl.typeExpr, fills, isList, modes);
        if (node.varDecl.init) collectSplices(*node.varDecl.init, fills, isList, modes);
        break;
    case NodeKind::FUNCTION_DECL:
        // Name-position splice: `function $name(...) -> T { ... }`.
        // The body is also walked so splices inside the function body
        // (statements, return values, etc.) get their slots stamped too.
        if (node.functionDecl.nameExpr) collectSplices(*node.functionDecl.nameExpr, fills, isList, modes);
        // Parallel per-param-name splice carrier.
        for (auto& pe : node.functionDecl.paramNameExprs) {
            if (pe) collectSplices(*pe, fills, isList, modes);
        }
        // The signature's type splices (`-> $T`, `($T a)`).
        if (node.functionDecl.returnTypeExpr) collectSplices(*node.functionDecl.returnTypeExpr, fills, isList, modes);
        for (auto& te : node.functionDecl.paramTypeExprs) {
            if (te) collectSplices(*te, fills, isList, modes);
        }
        if (node.functionDecl.body) collectSplices(*node.functionDecl.body, fills, isList, modes);
        break;
    case NodeKind::STRUCT_DECL:
        // Struct-field-name splice: `struct Foo { int $a; }` carries
        // SPLICE_EXPRs on each FIELD_DECL's `nameExpr`. Walk every
        // field decl so its slot gets stamped at quote-eval time.
        // Struct-name splice: `struct $name { ... }` carries
        // a SPLICE_EXPR on `nameExpr`; walk it too.
        if (node.structDecl.nameExpr) collectSplices(*node.structDecl.nameExpr, fills, isList, modes);
        for (auto& fd : node.structDecl.fieldDecls) {
            if (fd) collectSplices(*fd, fills, isList, modes);
        }
        break;
    case NodeKind::FIELD_DECL:
        if (node.fieldDecl.nameExpr) collectSplices(*node.fieldDecl.nameExpr, fills, isList, modes);
        if (node.fieldDecl.typeExpr) collectSplices(*node.fieldDecl.typeExpr, fills, isList, modes);
        break;
    case NodeKind::TYPE_APPLY:
        for (auto& a : node.typeApply.typeArgs) {
            if (a) collectSplices(*a, fills, isList, modes);
        }
        break;
    case NodeKind::RETURN_STMT:
        if (node.returnStmt.value) collectSplices(*node.returnStmt.value, fills, isList, modes);
        break;
    case NodeKind::IF_STMT:
        if (node.ifStmt.condition)  collectSplices(*node.ifStmt.condition,  fills, isList, modes);
        if (node.ifStmt.thenBranch) collectSplices(*node.ifStmt.thenBranch, fills, isList, modes);
        if (node.ifStmt.elseBranch) collectSplices(*node.ifStmt.elseBranch, fills, isList, modes);
        break;
    case NodeKind::WHILE_STMT:
        if (node.whileStmt.condition) collectSplices(*node.whileStmt.condition, fills, isList, modes);
        if (node.whileStmt.body)      collectSplices(*node.whileStmt.body,      fills, isList, modes);
        break;
    // A quote inside this one numbers its own splices when it is checked; an `#asm` block's
    // operands are not filled (fillHolesInPlace's ASM_BLOCK note says why).
    case NodeKind::QUOTE_EXPR:
    case NodeKind::ASM_BLOCK:
        break;
    default:
        // Every other kind: its children, as Node::forEachChildSlot lists them (leaves have
        // none). This arm used to stop here, so a `$x` inside a struct literal, a loop, a `move`
        // or a lambda kept no slot and reached the checker unfilled ("Unknown expression
        // type"). The cases above stay for their reading order, which the slots follow.
        node.forEachChildSlot([&](std::unique_ptr<Node>& c) {
            if (c) collectSplices(*c, fills, isList, modes);
        });
        break;
    }
}

// The message the whole family shares, so a new entry point cannot drift into
// giving different advice for the same situation.
static Strng nonCopyableMessage(TypeRegistry& types, TypeInfo::ConstPointer type,
                                const char* verbPhrase, const char* pointerRemedy) {
    // Deleted and "has a destructor, never defined a copy ctor" both land here and
    // need different advice: deletion is a deliberate choice by the type's author,
    // so telling the reader to define a copy ctor sends them to undo it.
    bool deleted = (type->unwrap()->flags & types.bits().NONCOPYABLE) != 0;
    Strng msg = Strng("Cannot ") + verbPhrase + " type '" + type->name.c_str() + "': ";
    // A pinned type refuses a move as well, whatever move constructor its fields
    // give it, so move() is never the advice for one.
    if ((type->unwrap()->flags & types.bits().NONMOVABLE) != 0) {
        return msg + "it is PINNED, so it is neither copied nor moved. Pass it by pointer instead.";
    }
    // A composite that cannot be copied only because of a MEMBER: it has no copy
    // constructor to define, so the advice is the member's -- move, or a pointer.
    if (!deleted && !types.hasUserDestructor(type)) {
        if (TypeInfo::ConstPointer member = types.nonCopyableMember(type->unwrap())) {
            // The chain of non-copyable members down to the one that is non-copyable itself.
            for (TypeInfo::ConstPointer m = member; m; m = types.nonCopyableMember(m->unwrap()))
                CTORDTOR_LOG("non-copyable member of " << type->traceName() << ": " << m->traceName()
                             << " hasCopyConstructor=" << types.hasCopyConstructor(m)
                             << " copyCtor=" << (const void*)m->unwrap()->copyCtor
                             << " HAS_COPY_CTOR=" << ((m->unwrap()->flags & types.bits().HAS_COPY_CTOR) != 0)
                             << " USER_DESTRUCTOR=" << types.hasUserDestructor(m)
                             << " needsCleanup=" << types.needsCleanup(m));
            return msg + "it holds a '" + member->name.c_str() +
                   "', which cannot be copied. Use move() to transfer it, or pass it by pointer.";
        }
    }
    msg = msg + (deleted ? "its copy constructor is deleted."
                         : "it has a destructor but no copy constructor.");
    if (types.hasMoveConstructor(type)) {
        msg = msg + " Use move() to transfer ownership.";
    } else if (deleted) {
        msg = msg + " Pass it by pointer instead of copying.";
    } else {
        msg = msg + pointerRemedy;
    }
    return msg;
}

bool TypeChecker::rejectNonCopyableCopy(TypeInfo::ConstPointer type, const Node* src,
                                        const char* verbPhrase, SourceLocation loc) {
    if (!type || !src) return false;
    if (types.isCopyable(type)) return false;
    // An rvalue is a move, not a copy. See the header note.
    if (!src->isLValue()) return false;

    diag.error(nonCopyableMessage(types, type, verbPhrase,
        " Define a copy or move constructor, or use move() if the rhs is an owned temporary."),
        loc, "");
    return true;
}

bool TypeChecker::rejectNonCopyableCapture(TypeInfo::ConstPointer type, ISymbol name,
                                           SourceLocation loc) {
    if (!type) return false;
    if (types.isCopyable(type)) return false;

    // No lvalue test: a capture names a variable, which is always an lvalue, so
    // the copy is unconditional.
    //
    // The remedy differs from the assignment case. `move()` is wrong advice here
    // -- moving a local INTO a closure would leave the enclosing scope holding a
    // gutted value it will still destroy. The right answer is to capture a pointer.
    Strng msg = nonCopyableMessage(types, type, "capture",
        " Capture a pointer to it instead: closures copy what they capture.");
    msg = msg + " (capturing '" + name.c_str() + "')";
    diag.error(msg, loc, "");
    return true;
}

void TypeChecker::consumeArgument(const Node& arg, TypeInfo::ConstPointer type,
                                  const char* into) {
    if (!type || types.movesByCopy(type)) return;
    // An owning argument is taken only as an rvalue: a
    // temporary, which nothing else owns, or `move(x)`, the author giving `x` up (move()
    // marks it). A place someone keeps -- a variable, an element, a field, `*p`, a for-each
    // binding, a parameter -- is refused, so a move out of live storage is always written.
    // POD arguments never get here: they are copied.
    if (effectivelyOwnedExpr(arg)) return;
    // A value of ANOTHER type reaches the parameter through a converting constructor (a
    // `char*` sent as a `string`): what is passed is the conversion's fresh result, and the
    // source stays. A pointer read through to the parameter's type (a for-each binding) is
    // no conversion: it names the container's element.
    const TypeInfo::ConstPointer argType = exprInferredType(arg, types);
    if (!argType) {
        throw std::runtime_error(std::string("consumeArgument: an argument of ") + into +
                                 " was never type-checked");
    }
    const TypeInfo::ConstPointer bare = argType->unwrap();
    const bool readThrough = bare->isPointer() && bare->base && bare->base->unwrap() == type->unwrap();
    if (bare != type->unwrap() && !readThrough) return;
    const Strng named = arg.kind == NodeKind::IDENTIFIER ? Strng(arg.identifier.name.c_str()) : Strng("...");
    const Strng orCopy = types.isCopyable(type) ? Strng(", or clone(") + named + ") to pass a copy" : Strng("");
    diag.error(Strng(into) + " takes its '" + type->name.c_str() + "' argument: write move(" + named +
                   ") to give it up" + orCopy,
               arg.getLocation(), "");
}

bool TypeChecker::isGlobalName(ISymbol name) const {
    return !scopes.empty() && scopes.front().symbols.find(name) != scopes.front().symbols.end();
}

Strng TypeChecker::globalMoveError(ISymbol argName, const char* into) {
    return Strng("Cannot move global '") + argName.c_str() + "' into " + into +
           ": globals are shared and persistent, moving would zero them for all "
           "future readers. Use clone(" + argName.c_str() + ") to pass a copy, or "
           "pass a pointer to share it.";
}

const Node* TypeChecker::movedPlaceRoot(const Node& place) const {
    const TypeRegistry& reg = callables.types();
    const Node* n = &place;
    while (n->kind == NodeKind::MEMBER_ACCESS || n->kind == NodeKind::INDEX) {
        const Node* base = n->kind == NodeKind::MEMBER_ACCESS ? n->memberAccess.object.get()
                                                              : n->index.array.get();
        if (!base) return nullptr;
        const TypeInfo::ConstPointer t = exprInferredType(*base, reg);
        if (!t || t->unwrap()->isPointer()) return nullptr;
        n = base;
    }
    return n->kind == NodeKind::IDENTIFIER ? n : nullptr;
}

Strng TypeChecker::constRefusalNote(const Node& call, const CallableInfo* info,
                                    const std::vector<TypeInfo::ConstPointer>& argTypes) {
    const auto& sig = info->signature;
    if (sig.size() != argTypes.size() + 1) return Strng();
    size_t at = argTypes.size();
    for (size_t i = 0; i < argTypes.size(); ++i) {
        TypeInfo::ConstPointer arg = argTypes[i], param = sig[i + 1];
        if (!arg || !param) return Strng();
        if (at == argTypes.size() && arg->isConst() && !param->isConst() &&
            TypeRegistry::withoutConst(arg) == param && types.needsCleanup(param)) {
            at = i;
            continue;
        }
        if (types.argumentCompatibility(arg, param) < 0) return Strng();
    }
    if (at == argTypes.size()) return Strng();
    const Node* argNode = at < call.call.args.size() ? call.call.args[at].get() : nullptr;
    const bool named = argNode && argNode->kind == NodeKind::IDENTIFIER;
    if (info->movesOwningArgs) {
        if (named && isGlobalName(argNode->identifier.name))
            return globalMoveError(argNode->identifier.name, info->name.c_str());
        return Strng("'") + info->name.c_str() + "' moves argument " + std::to_string(at + 1).c_str()
             + ", and a const '" + sig[at + 1]->name.c_str() + "' cannot be moved: pass a copy, clone(...)";
    }
    return Strng("'") + info->name.c_str() + "' borrows argument " + std::to_string(at + 1).c_str()
         + " as a mutable '" + sig[at + 1]->name.c_str()
         + "', and a const argument binds only a const parameter";
}

void TypeChecker::checkByValueArgsCopyable(const CallableInfo* ci,
                                           const std::vector<const Node*>& args) {
    if (!ci) return;
    const auto& sig = ci->signature;
    if (ci->movesOwningArgs) {
        for (size_t i = 0; i < args.size() && i + 1 < sig.size(); ++i)
            if (args[i]) consumeArgument(*args[i], sig[i + 1], ci->name.c_str());
        return;
    }
    for (size_t i = 0; i < args.size(); ++i) {
        if (i + 1 >= sig.size()) break;
        auto paramType = sig[i + 1];
        const Node* arg = args[i];
        if (!paramType || !arg) continue;
        // By value only. A `T*` param takes the address (auto-&) and a `T&&` param
        // is an explicit move; neither duplicates the value. Nor does a by-value
        // parameter a Phorm function's calling convention passes by pointer
        // (IRGen::genParamArgument): that is a BORROW of the caller's value (reference
        // ch06), so an `Array<Node>` with no copy constructor still passes to
        // `_grow(Array<T> arr, ...)`. An intrinsic is lowered with the value itself.
        if (paramType->isPointer() || paramType->isRvalueRef()) continue;
        if (ci->kind == CallableInfo::ImplKind::FUNCTION && types.passByPointer(paramType)) continue;
        // Restricted to a plain named variable whose declared type IS the parameter
        // type. When the two differ a converting constructor bridged them, and what
        // gets copied into the parameter is that ctor's result (an rvalue), not the
        // argument, so rejecting there would be wrong. Field / element arguments are
        // left to IRGen's backstop rather than re-deriving their types here.
        if (arg->kind != NodeKind::IDENTIFIER) continue;
        // Top-level const aside: a named value bound to a `const T` parameter is the same copy
        // (result's `!` takes a `const Result`, and `r!` on a named one copies its payload).
        const TypeInfo::ConstPointer argType = lookup(arg->identifier.name, arg, arg->getLocation());
        if (!argType || argType->unwrap() != paramType->unwrap()) continue;
        rejectNonCopyableCopy(paramType, arg, "pass by value an lvalue of",
                              arg->getLocation());
    }
}

// Whether `decl` declares a name this scope already declared, reporting it if so. Two
// declarations of one name conflict when their hygienic scope sets are equal: a macro's
// expansion carries its own, so two expansions of one macro in a block do not. The same node
// checked again is not a second declaration.
bool TypeChecker::rejectRedeclaration(const Node& decl) {
    std::vector<std::pair<const Node*, ScopeSet>>& seen = currentScope().localDecls[decl.varDecl.name];
    for (const auto& [node, scopeSet] : seen) {
        if (node == &decl) return false;
        if (scopeSet != decl.varDecl.scopeSet) continue;
        diag.error(Strng("'") + decl.varDecl.name.c_str() + "' is already declared in this scope (line " +
                       std::to_string(node->getLocation().startLine).c_str() + ")",
                   decl.getLocation(), "");
        return true;
    }
    seen.push_back({&decl, decl.varDecl.scopeSet});
    return false;
}

void TypeChecker::checkVarDecl(Node& decl) {
    if (rejectRedeclaration(decl)) return;
    // Resolve a deferred buffer-size expression *before* anything else
    // touches `typeInfo` — for non-generic code we never go through
    // substituteTypesInNode, so this is the only place that folds
    // `u8<sizeof<int>()>` (and similar) to a concrete `u8<4>`.
    // THE LAST CHANCE for a deferred buffer size. Substitution has already run and
    // folded whatever bindings it had, so anything still deferred here cannot be
    // resolved later -- and the parser's sentinel is a buffer of length ZERO, a
    // legal length, so left alone the declaration would silently become a
    // zero-element buffer.
    {
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> emptyBindings;
        if (!resolveDeferredBufferSize(decl.varDecl.typeInfo,
                                       emptyBindings, /*lastChance=*/true,
                                       decl.varDecl.name, decl.getLocation()))
            return;
    }

    TypeInfo::ConstPointer type = decl.varDecl.typeInfo;

    // auto deduction. The deducing check IS the initializer's check: running it again
    // below would report every diagnostic in the initializer twice.
    const bool deduced = !type;
    if (!type) {
        if (!decl.varDecl.init) {
            // A bare `auto x;` only reaches here when its type was NOT supplied
            // by context (a block-expr result var gets typeInfo set in
            // checkBlockExpr before this runs). With no initializer there is
            // nothing to deduce from — report and bail (don't deref the null
            // init below).
            diag.error(Strng("auto variable '") + decl.varDecl.name.c_str() + "' must have initializer", decl.getLocation(), "");
            return;
        }
        type = checkExpr(*decl.varDecl.init, nullptr);
        if (!type) {
            diag.error(Strng("Cannot deduce type for variable '") + decl.varDecl.name.c_str() + "'", decl.getLocation(), "");
            return;
        }
        // A deduced variable is a COPY (copiedType). Kept const, `auto n = node` over a const
        // tree would be a cursor that cannot advance, and `auto x = c` over a `const double`
        // could not be assigned.
        type = copiedType(type);
        // `const auto`: the copy, made const (the parser marks the declaration; no type was
        // written to carry it).
        if (decl.varDecl.isConst) type = types.registerConst(type);
        decl.varDecl.typeInfo = type;
        decl.varDecl.typeDeduced = true;
    }

    // `T&&` is a parameter type only (reference ch03, Rvalue Reference Types). `auto`
    // deduced from move() drops the reference, as a C++ `auto` does: the variable is an
    // owned T, initialized by moving.
    if (type->isRvalueRef()) {
        if (!deduced) {
            diag.error(Strng("'") + type->name.c_str() + "' cannot be a variable type -- only a "
                       "parameter's. Declare the variable as '" + namedVariableType(type)->name.c_str() +
                       "' and initialize it with move().", decl.getLocation(), "");
            return;
        }
        type = namedVariableType(type);
        decl.varDecl.typeInfo = type;
    }

    // `= noinit` — opt out of the universal-init zero fill for a scratch
    // buffer/value the program fully assigns before reading (Zig `= undefined`
    // / C# SkipLocalsInit model). Rejected for types that need cleanup: a
    // destructor would otherwise run on uninitialized memory at scope exit
    // (this also bars payload-cleanup enums like Result<string,int> — a
    // garbage tag could drive a destructor over a garbage payload). There is
    // no initializer to type-check; fall through to declare() below so the
    // variable still binds (NEEDS_INIT types are caught by the check that
    // follows — you cannot noinit a type that mandates construction).
    if (decl.varDecl.noInit && type && types.needsCleanup(type)) {
        diag.error(Strng("'noinit' cannot be used with type '") + type->name.c_str() +
            "': it has a destructor (or fields that do), which would run on "
            "uninitialized memory. Use 'noinit' only for scratch buffers / "
            "values you fully assign before reading.",
            decl.getLocation(), "");
    }

    // Macro kernel escape rule. `Syntax` is COMPTIME_ONLY: it lives in the
    // SyntaxArena and has no runtime representation past its handle value.
    // The rule is "no storage that escapes to runtime" — script-author code
    // (functions with non-COMPTIME_ONLY return types) cannot hold a
    // `Syntax`, but a macro-author handler (a function whose return type
    // *does* carry COMPTIME_ONLY, so the body only ever runs during
    // compilation) can hold them in locals freely. The handle dies with the
    // arena, which dies with the type-checker, so it never reaches runtime.
    //
    // Wider comptime contexts (literal handlers returning LiteralResult,
    // #run block bodies, etc.) are not recognised here yet.
    if (type == callables.types().builtins().t_syntax) {
        bool inComptimeFunction = false;
        if (currentFunction && currentFunction->functionDecl.type &&
            !currentFunction->functionDecl.type->fields.types.empty()) {
            auto retType = currentFunction->functionDecl.type->fields.types[0];
            if (retType && (retType->unwrap()->flags
                            & callables.types().bits().COMPTIME_ONLY) != 0) {
                inComptimeFunction = true;
            }
        }
        if (!inComptimeFunction) {
            diag.error(Strng("'Syntax' is comptime-only and cannot be stored in "
                             "variable '") + decl.varDecl.name.c_str()
                           + "' inside a runtime function. Either return Syntax "
                             "from this function (making its body a comptime "
                             "context) or use the Syntax only as the operand of "
                             "`#graft <expr>` / the result of `quote { … }`.",
                       decl.getLocation(), "");
            return;
        }
        // Fall through to the standard init-checking path below — the
        // escape rule is gated on the variable's *type*, not on whether
        // it has an initializer. Without this fall-through, the init
        // expression (e.g. `gensym("acc")`) goes un-type-checked and
        // reaches IRGen with a null resolvedCallable.
    }
    // Bring the variable into scope. Hygienic parallel store: only populated
    // when the parser actually tagged this VAR_DECL; synthetic decls (e.g. generic
    // specialization injected consts) have empty scope sets and would shadow user
    // references with empty scope at every site.
    auto declareVariable = [&]() {
        declare(decl.varDecl.name, type);
        if (!decl.varDecl.scopeSet.empty())
            declareHygienic(decl.varDecl.name, decl.varDecl.scopeSet, type);
        if (forEachBindingDecls_.count(&decl))
            currentScope().forEachBindings.insert(decl.varDecl.name);
    };
    // NEEDS_INIT trait: bare `T x;` is rejected when T (or any transitively
    // inline field of T) is marked NEEDS_INIT. The user must explicitly
    // initialize: `T x = T(args);`.
    if (!decl.varDecl.init && type && types.needsInit(type)
        && type != callables.types().builtins().t_syntax) {
        diag.error(Strng("type '") + type->name.c_str() +
            "' is marked NEEDS_INIT — bare declarations are forbidden. Initialize explicitly: '" +
            type->name.c_str() + " " + decl.varDecl.name.c_str() + " = " + type->name.c_str() + "(args);'",
            decl.getLocation(), "");
    }
    else if (decl.varDecl.init) {
        // Pass expected type for context-sensitive type checking
        const size_t failuresBefore = failuresAccounted();
        auto initType = deduced ? type : checkExpr(*decl.varDecl.init, type);
        if (!initType) {
            // The initializer's own error names the cause; repeating it here only when it
            // reported none. The variable is still DECLARED (below) when its type is known,
            // as a mismatched initializer's is: left undeclared, every later use of it -- a
            // for-each's synthesized cursor, or the user's own variable -- would pile on
            // "Undefined variable", burying the one real error under a cascade.
            if (failuresAccounted() == failuresBefore)
                diag.error(Strng("Invalid initializer for variable '") + decl.varDecl.name.c_str() + "'", decl.getLocation(), "");
            if (type) declareVariable();
            return;
        }
        // `T b = a;` copy-constructs. Gated on initType (not the declared type) so a
        // converting ctor from some other type isn't mistaken for a copy of `a`.
        if (initType == type &&
            rejectNonCopyableCopy(type, decl.varDecl.init.get(), "copy-construct",
                                  decl.getLocation())) {
            return;
        }
        if (!typesCompatible(initType, type)) {
            // Converting constructor (incl. value-param ctors like
            // Array<int>(int<3>), specialized on demand) — IRGen will call it.
            if (findConvertingCtor(type, initType, decl.varDecl.init.get())) {
                // Valid — converting constructor exists.
            } else if (isNarrowing(initType, type)) {
                diag.error(Strng("Cannot implicitly narrow '") + initType->name.c_str() +
                    "' to '" + type->name.c_str() + "'. Use explicit cast: " +
                    type->name.c_str() + "(value)", decl.getLocation(), "");
            } else {
                diag.error(Strng("Cannot initialize variable '") + decl.varDecl.name.c_str() +
                    "' of type '" + type->name.c_str() + "' with value of type '" + initType->name.c_str() + "'", decl.getLocation(), "");
            }
        }
        if (!deduced && !decl.varDecl.typeDeduced) warnValueIntoSlot(*decl.varDecl.init, type);
    }

    declareVariable();
}

void TypeChecker::checkGlobalVarDecl(Node& decl) {
    TypeInfo::ConstPointer type = decl.globalVarDecl.typeInfo;

    // `const threadlocal` is rejected outright, not merely discouraged. Three
    // independent reasons, any one sufficient:
    // `const` on an integral global buys compile-time FOLDING, and a
    // per-thread value has no single constant to fold to -- so the combination
    // would quietly weaken what `const` means; zero-initialized it is inert
    // (a per-thread copy of zero nobody may write); and it inverts the reason
    // threadlocal exists, since data that is genuinely immutable wants to be
    // SHARED rather than duplicated N times. Rejecting now is additive --
    // allowing it and removing it later would be a breaking change.
    if (decl.globalVarDecl.isThreadlocal && decl.globalVarDecl.isConst) {
        diag.error(Strng("'const threadlocal' is not a valid combination for '")
                       + decl.globalVarDecl.name.c_str()
                       + "'. For a shared immutable value use a plain 'const' "
                         "global (one instance, folded at compile time); for "
                         "per-thread state use a non-const 'threadlocal'.",
                   decl.getLocation(), "");
        return;
    }

    // auto deduction; as for locals, the deducing check is the initializer's only check.
    const bool deduced = !type;
    if (!type) {
        if (!decl.globalVarDecl.init) {
            diag.error(Strng("auto global variable '") + decl.globalVarDecl.name.c_str() + "' must have initializer", decl.getLocation(), "");
            return;
        }
        type = checkExpr(*decl.globalVarDecl.init, nullptr);
        if (!type) {
            diag.error(Strng("Cannot deduce type for global variable '") + decl.globalVarDecl.name.c_str() + "'", decl.getLocation(), "");
            return;
        }
        decl.globalVarDecl.typeInfo = type;
    }

    // Threadlocals have a per-thread destructor (__tls_dtor at thread exit)
    // and a per-thread CONSTRUCTOR, run lazily on first touch behind a
    // per-thread guard, so an initializer is accepted.
    //
    // What is rejected is a NEEDS_INIT type WITHOUT an initializer: the
    // block is zero-filled and a NEEDS_INIT type cannot safely take all-zero
    // bytes, and with no initializer there is nothing for the lazy path to
    // run. (With one, the guard guarantees it runs before any read, so the
    // zero state is never observed.)
    if (decl.globalVarDecl.isThreadlocal && type
        && !decl.globalVarDecl.init && types.needsInit(type)) {
        diag.error(Strng("threadlocal global '") + decl.globalVarDecl.name.c_str()
                       + "' has type '" + type->name.c_str()
                       + "', which is marked NEEDS_INIT: every thread's block is "
                         "zero-filled, and a NEEDS_INIT type cannot safely take "
                         "all-zero bytes. Give it an initializer -- it runs "
                         "per thread, before the first read.",
                   decl.getLocation(), "");
        return;
    }

    // Macro kernel escape rule — globals are inherently runtime storage
    // (the __phorm_init data segment), so any COMPTIME_ONLY type at global
    // scope is an unconditional error. See checkVarDecl for the analogue
    // at function scope; this branch has no "comptime context" relaxation
    // because globals don't live inside a function.
    if (type && (type->unwrap()->flags
                 & callables.types().bits().COMPTIME_ONLY) != 0) {
        diag.error(Strng("'") + type->name.c_str()
                       + "' is comptime-only and cannot be stored in global '"
                       + decl.globalVarDecl.name.c_str() + "'. Globals live in "
                         "the runtime data segment.",
                   decl.getLocation(), "");
        return;
    }
    // NEEDS_INIT trait: same rule as locals — bare globals of a NEEDS_INIT
    // type are rejected. Reason: __phorm_init zero-fills the static segment,
    // and a NEEDS_INIT type can't safely take all-zero bytes.
    else if (!decl.globalVarDecl.init && type && types.needsInit(type)) {
        diag.error(Strng("type '") + type->name.c_str() +
            "' is marked NEEDS_INIT — bare global declarations are forbidden. Initialize explicitly: '" +
            type->name.c_str() + " " + decl.globalVarDecl.name.c_str() + " = " + type->name.c_str() + "(args);'",
            decl.getLocation(), "");
    }
    else if (decl.globalVarDecl.init) {
        // Pass expected type for context-sensitive type checking
        auto initType = deduced ? type : checkExpr(*decl.globalVarDecl.init, type);
        if (!initType) {
            diag.error(Strng("Invalid initializer for global variable '") + decl.globalVarDecl.name.c_str() + "'", decl.getLocation(), "");
            return;
        }
        if (!typesCompatible(initType, type)) {
            // Converting constructor (incl. value-param ctors like
            // Array<int>(int<3>), specialized on demand) — IRGen will call it.
            if (findConvertingCtor(type, initType, decl.globalVarDecl.init.get())) {
                // Valid — converting constructor exists.
            } else if (isNarrowing(initType, type)) {
                diag.error(Strng("Cannot implicitly narrow '") + initType->name.c_str() +
                    "' to '" + type->name.c_str() + "'. Use explicit cast: " +
                    type->name.c_str() + "(value)", decl.getLocation(), "");
            } else {
                diag.error(Strng("Cannot initialize global variable '") + decl.globalVarDecl.name.c_str() +
                    "' of type '" + type->name.c_str() + "' with value of type '" + initType->name.c_str() + "'", decl.getLocation(), "");
            }
        }

        // IRGen handles static vs runtime init: tryStaticInit() for constexpr,
        // __phorm_init for everything else (function calls, etc.)
    }

    // registerDeclarations() declared every global with a written type; an auto one is
    // declared here, now its type is known. By `deduced`, not by a null typeInfo: the
    // deduction above already stored the type in the node, so a null test never fired and
    // an auto global was declared nowhere ("Undefined variable" at its first use).
    if (deduced) {
        declare(decl.globalVarDecl.name, globalUseType(type, decl.globalVarDecl.isConst));
    }

    // A const integer global the parser could not fold, as its initializer reads the length of
    // an auto table typed only here (`const size_t BUY_INS = len(BUY_IN_EDGES) + 1`), folds
    // now, and is recorded as the parser records the others: the module's interface carries its
    // value, so an importer's `double<BUY_INS>` folds too.
    if (decl.globalVarDecl.isConst && decl.globalVarDecl.init && type && types.isIntegral(type->unwrap())) {
        auto& named = ctx.namedConstants[ctx.compileUnit];
        if (!named.count(decl.globalVarDecl.name)) {
            const std::unordered_map<ISymbol, TypeInfo::ConstPointer> noBindings;
            const auto mark = diag.mark();
            const auto [ok, value] = foldComptimeConstant(*decl.globalVarDecl.init, noBindings);
            diag.rewind(mark);
            if (ok) named[decl.globalVarDecl.name] = CompileContext::NamedConstant{value, type->unwrap()};
        }
    }
}

// A second field of one name could never be reached: `p.x` finds the first. A generic's fields
// under a `#if` are not looked at, since two branches may each declare the name.
static void reportRepeatedFields(const Node& sd, DiagnosticEngine& diag) {
    std::unordered_set<ISymbol> seen;
    for (const auto& fd : sd.structDecl.fieldDecls) {
        if (!fd || fd->kind != NodeKind::FIELD_DECL) continue;
        if (seen.insert(fd->fieldDecl.name).second) continue;
        diag.error(Strng("struct '") + sd.structDecl.name.c_str() + "' already has a field '"
                   + fd->fieldDecl.name.c_str() + "'", fd->getLocation(), "");
    }
}

void TypeChecker::checkStructDecl(const Node& sd) {
    if (structFieldNamesChecked_.insert(&sd).second) reportRepeatedFields(sd, diag);

    // Skip generic struct templates — specialized on use
    if (!sd.structDecl.typeParams.empty()) return;

    // Validate field types. A buffer field whose length did not fold at registration
    // (`int<n>` of a variable `n`) left the struct DEFERRED with no
    // size and no word said: a 16-byte struct read sizeof 0 and every write to it went
    // out of bounds. The variable form gets its last chance in checkVarDecl; the field
    // form gets the same one here (once: structBufferLengthsChecked_), so either folds or is
    // reported.
    const bool lengthsUnchecked = structBufferLengthsChecked_.insert(&sd).second;
    for (const auto& fd : sd.structDecl.fieldDecls) {
        if (!fd) continue;
        if (!fd->fieldDecl.typeInfo) {
            diag.error(Strng("Struct ") + sd.structDecl.name.c_str()
                       + " field " + fd->fieldDecl.name.c_str()
                       + " has invalid type", fd->getLocation(), "");
            continue;
        }
        if (!lengthsUnchecked) continue;
        TypeInfo::ConstPointer fieldType = fd->fieldDecl.typeInfo;
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> noBindings;
        // A length that folds only now (`int<len(TABLE)>` of an auto global, typed in this
        // pass) is written back, and the re-finalize below lays the struct out with it.
        if (resolveDeferredBufferSize(fieldType, noBindings, /*lastChance=*/true, fd->fieldDecl.name,
                                      fd->getLocation()))
            fd->fieldDecl.typeInfo = fieldType;
    }

    // Re-finalize the struct's flat field table if any
    // field's typeInfo was resolved post parse-time (via the splice
    // substrate: fieldDecl.typeExpr → fieldDecl.typeInfo was rewritten
    // by fillHolesInPlace's resolveTypeExpr). The parser eagerly
    // called `finalizeStruct` with the sentinel type at parse time;
    // re-finalizing here syncs the registered TypeInfo's `fields`
    // table with the resolved AST. Detect by comparing each field's
    // AST typeInfo against the corresponding registered field type;
    // if any differ, re-finalize. Cheap when no splice was involved
    // (the comparisons all succeed and we exit early).
    auto resolved = callables.types().get(sd.structDecl.name, currentModuleName_);   // this unit's own decl
    if (resolved && resolved->kind == TypeInfo::Kind::STRUCT) {
        bool needsRefinalize = false;
        const auto& flat = resolved->fields;
        if (flat.size() == sd.structDecl.fieldDecls.size()) {
            for (size_t i = 0; i < sd.structDecl.fieldDecls.size(); ++i) {
                auto& fd = sd.structDecl.fieldDecls[i];
                if (!fd) continue;
                // Type rewrites (field-type splice).
                if (fd->fieldDecl.typeInfo
                    && flat.types[i] != fd->fieldDecl.typeInfo) {
                    needsRefinalize = true;
                    break;
                }
                // Field-name splice: parser registered the
                // struct with `sym::SPLICE_NAME` placeholders before
                // fillHolesInPlace resolved them; sync the flat name
                // table with the post-fill AST names.
                if (flat.names[i] != fd->fieldDecl.name) {
                    needsRefinalize = true;
                    break;
                }
            }
        }
        if (needsRefinalize) {
            TypeInfo::Fields newFields;
            for (auto& fd : sd.structDecl.fieldDecls) {
                if (!fd) continue;
                newFields.push_back(fd->fieldDecl.name, fd->fieldDecl.typeInfo, 0);
            }
            callables.types().finalizeStruct(resolved, std::move(newFields));
        }
    }

    // Type checking for struct usage (instantiation, member access) happens when structs are used
    // No further action needed here
}

// The plain overload, in terms of the hygiene-aware one: an empty scope-set vector
// already means "skip hygienic tagging" there, so a second copy of the body would be two
// places to add the next piece of per-body state to.
void TypeChecker::checkCallableBody(const std::vector<ISymbol>& paramNames,
                                    TypeInfo::ConstPointer funcType,
                                    Node& body, bool paramsOwned) {
    static const std::vector<ScopeSet> kNoScopeSets;
    checkCallableBody(paramNames, kNoScopeSets, funcType, body, paramsOwned);
}

// Hygiene-aware overload. `paramScopeSets` must either be empty (skip
// hygienic tagging) or have the same length as `paramNames`.
//
// A FUNCTION BODY STARTS AT BLOCK-EXPRESSION DEPTH ZERO, ALWAYS, and this is the ONE
// place that can promise it for every body -- ordinary functions, coroutines and actors
// all funnel through here. `checkReturnStmt` refuses a `return` whenever
// `blockExprDepth > 0`, which is right for a block expression and nonsense for a body
// that merely happens to be CHECKED while the checker is inside one.
//
// DEFENSIVE: a transported generic body (the `enterTransportedScope` path in
// `instantiate`) does NOT come through here. It is kept because the invariant is real, the
// two sibling specialization paths assert it for themselves, and this is the only place
// that covers every ordinary body.
void TypeChecker::checkCallableBody(const std::vector<ISymbol>& paramNames,
                                    const std::vector<ScopeSet>& paramScopeSets,
                                    TypeInfo::ConstPointer funcType,
                                    Node& body, bool paramsOwned) {
    auto savedBlockExprDepth = blockExprDepth;
    blockExprDepth = 0;

    enterScope();
    const size_t savedBodyScopeBase = bodyScopeBase_;
    bodyScopeBase_ = scopes.size() - 1;
    bool tagHygienic = (paramScopeSets.size() == paramNames.size());
    for (size_t i = 0; i < paramNames.size(); ++i) {
        auto paramType = funcType->fields.types[i + 1];
        declareParam(paramNames[i], paramType, paramsOwned);
        if (tagHygienic && !paramScopeSets[i].empty()) {
            declareHygienic(paramNames[i], paramScopeSets[i], namedVariableType(paramType));
        }
    }
    checkBlock(body);
    bodyScopeBase_ = savedBodyScopeBase;
    leaveScope();

    blockExprDepth = savedBlockExprDepth;
}

void TypeChecker::checkFunctionDecl(const Node& fn) {
    // `= delete` declares a signature with no body. There is nothing to check, and
    // checkCallableBody below dereferences `body` unconditionally.
    if (fn.functionDecl.deleted) return;

    // Generic functions are not type-checked until specialized. A value-param-only
    // generic (`function<size_t N>`, empty typeParams) is equally a template — its
    // body references N, which only exists once specialized.
    if (!fn.functionDecl.typeParams.empty() || !fn.functionDecl.valueParams.empty()) return;

    // Template ctor/dtor for generic structs: skip — specialized later via
    // processPendingCtorDtorSpecializations. Constructors are recognized by
    // shape (`function T(args…) -> T` with T containing TYPE_PARAM fields);
    // destructors by name (KW_DESTRUCTOR).
    {
        const auto& paramTypes = fn.functionDecl.type->fields.types;
        const TypeInfo* tmplStruct = nullptr;
        if (auto ctorStructType = CallableRegistry::classifyAsCtor(
                fn.functionDecl.name, paramTypes)) {
            tmplStruct = ctorStructType->unwrap();
        } else if (fn.functionDecl.name == sym::KW_DESTRUCTOR
                   && paramTypes.size() >= 2 && paramTypes[1]->isPointer() && paramTypes[1]->base) {
            tmplStruct = paramTypes[1]->base->unwrap();
        }
        if (tmplStruct) {
            for (auto ft : tmplStruct->fields.types) {
                if (ft && ft->containsTypeParam()) return;
            }
        }
    }

    // #on_entry / #on_exit hooks must be nullary and return void — they are
    // invoked with no arguments and no result from __phorm_init / __phorm_fini.
    if (fn.functionDecl.onEntry || fn.functionDecl.onExit) {
        const char* dir = fn.functionDecl.onEntry ? "#on_entry" : "#on_exit";
        if (!fn.functionDecl.paramNames.empty())
            diag.error(Strng(dir) + " function must take no parameters", fn.getLocation(), "");
        if (fn.functionDecl.type->fields.types[0] != callables.types().builtins().t_void)
            diag.error(Strng(dir) + " function must return void", fn.getLocation(), "");
    }

    currentFunction = &fn;
    bool prevInsideInline = insideInlineFunction_;
    if (fn.functionDecl.isInline) {
        insideInlineFunction_ = true;
    }

    checkCallableBody(fn.functionDecl.paramNames, fn.functionDecl.paramScopeSets,
                       fn.functionDecl.type, *fn.functionDecl.body, false);
    checkReturnsOnAllPaths(*fn.functionDecl.body, fn.functionDecl.type->fields.types[0], fn,
                           "function '" + std::string(fn.functionDecl.name.c_str()) + "'");
    warnFlow(*fn.functionDecl.body);

    insideInlineFunction_ = prevInsideInline;
    currentFunction = nullptr;

    // DIVERGENCE: a body that always reaches a call that cannot return cannot return either.
    // Inferred here rather than declared, so a guard-then-panic helper needs no annotation --
    // and set independently of the inline decision below, because it is a fact about the
    // function, not a policy about expanding it.
    if (fn.functionDecl.mangledName.index() && fn.functionDecl.body) {
        if (auto* ci = callables.get(fn.functionDecl.mangledName, currentModuleName_)) {
            if (alwaysDiverges(*fn.functionDecl.body)) ci->noReturn = true;
            rejectUnconditionalRecursion(fn, ci);
        }
    }

    if (fn.functionDecl.mangledName.index())
        if (auto* ci = callables.callableForDecl(fn, currentModuleName_)) {
            stampSelfCost(*ci, fn.functionDecl);
            noteBorrowBody(ci, &fn);
        }

    // Measured once every body of the unit is checked, callees first (measureInlineFactsBottomUp).
    // A generic template is measured per specialization instead.
    if (!fn.functionDecl.typeParams.empty()) return;
    if (!deferInlineFacts_) { measureInlineFacts(fn); return; }
    deferredInlineFacts_.push_back(&fn);
    if (fn.functionDecl.mangledName.index())
        if (const CallableInfo* ci = callables.get(fn.functionDecl.mangledName, currentModuleName_))
            inlineFactsPending_.emplace(ci, &fn);
}

void TypeChecker::measureInlineFacts(const Node& fn) {
    if (fn.functionDecl.mangledName.index())
        if (const CallableInfo* ci = callables.get(fn.functionDecl.mangledName, currentModuleName_))
            inlineFactsPending_.erase(ci);
    // A keyword `#inline` body expands everywhere, so its verdict is never asked -- but a
    // CALLER's price expands it in place (estimateInlineCost), and an unmeasured callee reads
    // there as a plain call: a one-line wrapper over a large `#inline` kernel priced as tiny.
    if (fn.functionDecl.isInline && fn.functionDecl.typeParams.empty() &&
        fn.functionDecl.mangledName.index())
        if (auto* callable = callables.get(fn.functionDecl.mangledName, currentModuleName_)) {
            InlineSizeFacts facts;
            shouldAutoInline(fn, false, true, /*alwaysMeasure=*/true, facts);
            stampInlineFacts(*callable, facts);
        }

    // Auto-inline: after body is type-checked, all types have constructors registered.
    // Skip if already marked inline or if it's a generic template (handled during specialization).
    if (!fn.functionDecl.isInline && fn.functionDecl.typeParams.empty()) {
        auto* callable = fn.functionDecl.mangledName.index()
            ? callables.get(fn.functionDecl.mangledName, currentModuleName_)
            : nullptr;
        InlineSizeFacts facts;
        if (callable && !callable->isInline &&
            shouldAutoInline(fn, true, true, /*alwaysMeasure=*/false, facts)) {
            callable->isInline = true;
            callable->declAst = &fn;
            stampInlineFacts(*callable, facts);
        } else if (callable && !callable->isInline && facts.hotOnly) {
            // Expandable at a HOT callsite only -- see the generic path in
            // specializeGeneric for why `isInline` must stay false (the out-of-line body is
            // still needed for the cold callsites) while `declAst` must be set regardless.
            callable->inlineHotOnly = true;
            callable->declAst = &fn;
            static const bool reachable = kInlineTransportReachable.asBool();
            if (reachable && !facts.bodyRemovable && !facts.calleesVisible) declareReachableFromTransport(fn, facts);
            stampInlineFacts(*callable, facts);
        }
    }
}

// An exported hot-only body travels to importers, which expand it at their hot sites and call
// what it calls. A private function of this module it calls is then reachable from the importer:
// declared to importers as a transported body's mentions are (FN_PRIVATE, `privateToModule`:
// callable, not nameable there), and its body stays. rustc's reachability rule, for the same case
// (an `#[inline]` public function calling a private one). Without it the fast path of a
// fast-path/slow-path pair never left its module: string's `append` stayed a call in every
// importer because `_append_slow` is private (auto_inline_improvements.md 18.10).
// Exactly the callees the body reaches, in one walk: not every name it mentions (a local or a
// member sharing a private function's name would declare that function and keep its body).
void TypeChecker::declareReachableFromTransport(const Node& fn, InlineSizeFacts& facts) {
    bool blocked = false;
    auto declare = [&](CallableInfo* ci) {
        transportedMentions_.insert(ci->name);
        ci->inlineBodyRemovable = false;
    };
    std::function<void(const Node&)> walk = [&](const Node& n) {
        if (n.kind == NodeKind::IDENTIFIER && n.identifier.isFunctionRef)
            for (auto* ci : callables.getOverloads(n.identifier.name))
                if (ci->module == currentModuleName_ && !ci->isInline) declare(ci);
        n.forEachStoredCallable([&](CallableInfo* ci) {
            if (visibleToImporter(ci)) return;
            // A private SOURCE function is declared; a specialization or synthesized callable has
            // no interface entry to give it, so the body stays home.
            if (ci->kind == CallableInfo::ImplKind::FUNCTION && !ci->instantiation && !ci->synthesized)
                declare(ci);
            else blocked = true;
        });
        n.forEachChild(walk);
    };
    walk(*fn.functionDecl.body);
    facts.calleesVisible = !blocked;
    INLINE_DEBUG_PRINT("[visible] %s.%s: its private callees are declared to importers -> %s\n",
                       currentModuleName_.c_str(), fn.functionDecl.name.c_str(),
                       facts.calleesVisible ? "travels" : "still blocked");
}

void TypeChecker::checkCoroutineFunctionDecl(const Node& fn) {
    currentFunction = &fn;
    bool prevInCoroutine = inCoroutine;
    TypeInfo::ConstPointer prevYieldType = currentYieldType;
    TypeInfo::ConstPointer prevMessageType = currentMessageType;
    inCoroutine = true;
    currentYieldType = fn.coroutineFunctionDecl.yieldType;
    currentMessageType = fn.coroutineFunctionDecl.messageType;

    checkCallableBody(fn.coroutineFunctionDecl.paramNames, fn.coroutineFunctionDecl.type,
                      *fn.coroutineFunctionDecl.body, true);
    warnFlow(*fn.coroutineFunctionDecl.body);
    // Its own size, for the inliner's growth limit (see checkActorFunctionDecl).
    const auto& cd = fn.coroutineFunctionDecl;
    cd.selfCost = selfCostOf(CostedDecl{cd.name, cd.type, cd.paramNames, cd.body.get()});

    inCoroutine = prevInCoroutine;
    currentYieldType = prevYieldType;
    currentMessageType = prevMessageType;
    currentFunction = nullptr;
}

void TypeChecker::checkYieldStmt(const Node& stmt) {
    if (!inCoroutine) {
        diag.error("'yield' statement can only be used inside coroutine or generator functions", stmt.getLocation(), "");
        return;
    }

    if (!currentYieldType) {
        diag.error("Internal error: yield type not set in coroutine", stmt.getLocation(), "");
        return;
    }

    if (stmt.yieldStmt.value) {
        TypeInfo::ConstPointer actual = checkExpr(*stmt.yieldStmt.value, nullptr);
        if (!typesCompatible(actual, currentYieldType)) {
            diag.error(Strng("Yield type mismatch: expected '") + currentYieldType->name.c_str() + "', got '" +
                     (actual ? actual->name.c_str() : "NULL") + "'", stmt.getLocation(), "");
        }
    } else {
        // yield; without value - only allowed if yield type is void
        if (currentYieldType != callables.types().builtins().t_void) {
            diag.error(Strng("Coroutine with yield type '") + currentYieldType->name.c_str() + "' must yield a value", stmt.getLocation(), "");
        }
    }
}

void TypeChecker::checkActorFunctionDecl(const Node& fn) {
    currentFunction = &fn;
    bool prevInActor = inActor;
    TypeInfo::ConstPointer prevMessageType = currentMessageType;
    inActor = true;
    currentMessageType = fn.actorFunctionDecl.messageType;

    // Message type is bound to the actor type (and the per-actor send
    // overload registered) by registerActor(name, module, messageType) at
    // declaration time — see the registerDeclarations branch for
    // ACTOR_FUNCTION_DECL. Nothing to wire here.

    checkCallableBody(fn.actorFunctionDecl.paramNames, fn.actorFunctionDecl.type,
                      *fn.actorFunctionDecl.body, true);
    warnFlow(*fn.actorFunctionDecl.body);
    // Its own size, so inlining into it is bounded as into a function: without one the growth
    // limit read "no size" as "no limit", and webserver's `_connection` grew to 19,050 IR
    // instructions from seven called-once helpers, a second to compile, twice.
    const auto& ad = fn.actorFunctionDecl;
    ad.selfCost = selfCostOf(CostedDecl{ad.name, ad.type, ad.paramNames, ad.body.get()});

    inActor = prevInActor;
    currentMessageType = prevMessageType;
    currentFunction = nullptr;
}

bool TypeChecker::returnEndsCoroutine() const {
    if (closureReturnType) return literalIsCoroutine_;
    return currentFunction && currentFunction->kind == NodeKind::COROUTINE_FUNCTION_DECL;
}

void TypeChecker::checkReturnStmt(const Node& ret) {
    if (!currentFunction && !closureReturnType && runExprDepth_ == 0) {
        diag.error("'return' statement can only be used in function bodies", ret.getLocation(), "");
        return;
    }

    // Return not allowed in block expressions (even inside functions)
    if (blockExprDepth > 0) {
        diag.error("'return' statement cannot be used in block expressions", ret.getLocation(), "");
        return;
    }

    // #run block: infer return type from first return, validate subsequent returns
    if (runExprDepth_ > 0) {
        runExprSawReturn_ = true;
        if (ret.returnStmt.value) {
            const size_t failuresBefore = failuresAccounted();
            auto actual = checkExpr(*ret.returnStmt.value, runExprReturnType_);
            if (!actual && failuresAccounted() != failuresBefore) return;  // already reported
            if (!runExprReturnType_) {
                runExprReturnType_ = actual;  // First return sets the type
            } else if (!typesCompatible(actual, runExprReturnType_) &&
                       !(actual && findConvertingCtor(runExprReturnType_, actual, ret.returnStmt.value.get()))) {
                // A converting constructor on the expected type (incl. value-
                // param ctors like Array<int>(int<3>), specialized on demand)
                // makes the return valid — same as the normal return path.
                diag.error(Strng("Inconsistent return types in #run block: expected '") +
                          runExprReturnType_->name.c_str() + "', got '" +
                          (actual ? actual->name.c_str() : "NULL") + "'", ret.getLocation(), "");
            }
        } else {
            if (!runExprReturnType_) {
                runExprReturnType_ = callables.types().builtins().t_void;
            } else if (runExprReturnType_ != callables.types().builtins().t_void) {
                diag.error("Inconsistent return types in #run block: expected value but got void return", ret.getLocation(), "");
            }
        }
        return;
    }

    // Use closureReturnType if inside a closure/lambda, otherwise use function's return type
    TypeInfo::ConstPointer expected = closureReturnType
        ? closureReturnType
        : currentFunction->functionDecl.type->fields.types[0];
    TypeInfo::ConstPointer actual = expected;  // void by default
    const size_t failuresBefore = failuresAccounted();

    if (ret.returnStmt.value) {
        // A variant that is the whole value may move a returned local into its payload
        // (checkExprEnumVariant). Not in a closure, whose body can name what it captured.
        const Node* savedReturnValue = returnValueExpr_;
        returnValueExpr_ = closureReturnType ? nullptr : ret.returnStmt.value.get();
        // Pass expected type to allow context-sensitive expressions (e.g., =~ returning Match)
        actual = checkExpr(*ret.returnStmt.value, expected);
        returnValueExpr_ = savedReturnValue;
    }
    else if (expected != callables.types().builtins().t_void && !returnEndsCoroutine()) {
        diag.error("Non-void function must return a value", ret.getLocation(), "");
    }

    // A value that failed to check has reported its own error; a mismatch against its
    // missing type would only repeat it.
    const bool valueFailed = !actual && failuresAccounted() != failuresBefore;
    if (!valueFailed && !typesCompatible(actual, expected)) {
        // A converting constructor on the return type (incl. value-param
        // ctors like Array<int>(int<3>), specialized on demand) makes the
        // return valid — IRGen materialises it into the return slot.
        if (actual && findConvertingCtor(expected, actual, ret.returnStmt.value.get())) {
            // Valid — converting constructor exists.
        } else {
            diag.error(Strng("Return type mismatch: expected '") + expected->name.c_str() + "', got '" + (actual ? actual->name.c_str() : "NULL") + "'", ret.getLocation(), "");
        }
    }
    if (!valueFailed && ret.returnStmt.value) warnValueIntoSlot(*ret.returnStmt.value, expected);

    // Returning a sub-object by value duplicates it. Two shapes are NOT copies and
    // must not be rejected here:
    //
    //   1. `return result;` for a local. NRVO writes straight into the caller's
    //      slot; this is the normal shape of a constructor, so rejecting it would
    //      make a non-copyable type impossible to build. Not a MEMBER_ACCESS /
    //      INDEX, so it never reaches this check.
    //   2. Reading a field or element out of a TEMPORARY, which consumes it -- a
    //      move. `Cleaned c = mk_err()!;` desugars to exactly this (the `!`
    //      operator pulls the ok payload out of an owned Result temporary);
    //      try_unwrap_selftest covers it.
    //
    // The discriminator is therefore the OBJECT, not the node kind: a field read is
    // a copy only when the thing it reads from is an lvalue that outlives the
    // return. Keying on the kind alone also misfires because MEMBER_ACCESS covers
    // scope resolution (`R::error(...)`) as well as `obj.field`; requiring the
    // object to be an lvalue with a real value type excludes that too.
    const Node* rv = ret.returnStmt.value.get();
    // Const aside: a field read through a const object (result's `!` takes a `const Result`) is
    // `const T` against a `T` return, and is the same copy.
    if (rv && actual && expected && actual->unwrap() == expected->unwrap()) {
        const Node* obj = nullptr;
        if (rv->kind == NodeKind::MEMBER_ACCESS)  obj = rv->memberAccess.object.get();
        else if (rv->kind == NodeKind::INDEX)     obj = rv->index.array.get();
        // Reject when the object OUTLIVES the return: it is reached through a pointer,
        // or it is a by-value parameter of a type needing cleanup -- a BORROW of the
        // caller's value (reference ch06), which the caller goes on using. What dies
        // at the return may be moved out of:
        //
        //   - a local:            `Box b; ... return b.h;`
        //   - a `T&&` parameter:  result.phorm's `operator !` on a temporary or a
        //                         `move(r)` does `return r.ok;` with `r` a
        //                         `Result<E,T>&&`
        //   - a type name:        `R::error(...)` parses as a member access whose
        //                         object is the type, not a value
        //
        // The by-value `!` takes a NAMED Result, so for a non-copyable payload its
        // `return r.ok;` is refused here: it would empty the caller's Result in place.
        if (obj && obj->kind == NodeKind::IDENTIFIER) {
            auto objType = lookup(obj->identifier.name, obj, obj->getLocation());
            if (objType && objType->isPointer()) {
                rejectNonCopyableCopy(expected, rv, "return by value an lvalue of",
                                      ret.getLocation());
            } else if (isBorrowedParam(obj->identifier.name) && !types.isCopyable(expected)) {
                // The remedy is the CALLER's, so say so: the error is reported in this body,
                // with the call it was instantiated from beside it.
                diag.error(Strng("Cannot move a '") + expected->name.c_str() + "' out of '" +
                           obj->identifier.name.c_str() +
                           "': a by-value parameter is borrowed from the caller, who keeps it, "
                           "and a '" + expected->name.c_str() + "' cannot be copied. Pass a "
                           "temporary or move(...) to a `T&&` overload instead.",
                           ret.getLocation(), "");
            }
        }
    }
}

void TypeChecker::checkExprStmt(const Node& stmt) {
    if (!stmt.exprStmt.expr) {
        // Parser error-recovery produced an expression statement with no
        // expression; the parse error has already been reported. Nothing to
        // check here.
        return;
    }
    warnDiscardedResult(*stmt.exprStmt.expr, checkExpr(*stmt.exprStmt.expr, nullptr));
}

void TypeChecker::warnDiscardedResult(const Node& expr, TypeInfo::ConstPointer type) {
    if (!type || type->unwrap() == callables.types().builtins().t_void) return;
    const CallableInfo* fn = nullptr;
    Strng name;
    SourceLocation at = expr.getLocation();
    if (expr.kind == NodeKind::CALL) {
        fn = expr.call.resolvedCallable;
        const Node* callee = expr.call.callee.get();
        name = callee && callee->kind == NodeKind::IDENTIFIER ? Strng(callee->identifier.name.c_str()) : Strng("the call");
        if (callee && callee->line > 0) {
            at.startLine = callee->line;
            at.startColumn = callee->column;
        }
    } else if (expr.kind == NodeKind::BINARY || expr.kind == NodeKind::UNARY) {
        // An operator is a call written another way, but only a DECLARED one: a built-in (the
        // `=` of `r = attempt();`) is lowered in place, and its value is the assignment's own.
        // Not `declAst`: an imported operator has none unless its body was transported.
        fn = expr.kind == NodeKind::BINARY ? expr.binary.resolvedOp : expr.unary.resolvedOp;
        if (!isCallOperator(fn)) return;
        name = Strng("operator ") + (expr.kind == NodeKind::BINARY ? expr.binary.lexeme : expr.unary.lexeme).c_str();
    } else {
        return;
    }
    const bool marked = fn && fn->noDiscard;
    const bool mustUse = (type->unwrap()->flags & callables.types().bits().MUST_USE) != 0;
    if (!marked && !mustUse) return;
    // The type's own name without its arguments (`Result`, not `Result<string,bool>` again).
    std::string base = type->unwrap()->name.c_str();
    base = base.substr(0, base.find('<'));
    warn(Strng("'") + name + "' returns a '" + type->name.c_str() + "' that nothing uses" +
             (marked ? Strng(": it is #nodiscard") : Strng(": a ") + base.c_str() + " must be used"),
         at, "");
}

void TypeChecker::checkBlock(Node& block) {
    if (block.kind == NodeKind::ERROR_NODE) {
        // Parser returned an ERROR_NODE where a block was expected (e.g.
        // function body with missing '{'). Nothing to type-check; the
        // parse error was already reported.
        return;
    }
    enterScope();
    for (size_t i = 0; i < block.block.statements.size(); ) {
        auto& stmt = block.block.statements[i];
        if (!stmt) {
            // Parser error-recovery left a hole; parse errors were already
            // reported. Skip so surrounding well-formed code still type-checks.
            ++i;
            continue;
        }
        // Resolve #if with compile-time evaluable conditions. Splice the
        // chosen branch's statements INLINE into this block so their
        // declarations belong to the enclosing scope — a comptime #if is a
        // transparent conditional (like the C preprocessor), not a nested
        // block scope. (Replacing statements[i] with the branch BLOCK node
        // would re-run checkStmt on it as a fresh scope, so e.g. `#if (..)
        // int n = ..; #else int n = ..; #endif` would leave `n` invisible to
        // the statements that follow the #if.)
        if (resolveStatementDirective(block.block.statements, i)) {
            continue;  // re-process from i (the first spliced statement, or the one after)
        }
        checkStmtSlot(stmt);   // checks the statement; applies a desugar node-swap (e.g. foreach -> while)
        ++i;
    }
    leaveScope();
}

// The bare `auto x;` a block expression yields (its last statement names it), whose type only
// the context can give, or null.
static Node* bareAutoResult(Node& blockExpr) {
    if (blockExpr.kind != NodeKind::BLOCK_EXPR || blockExpr.blockExpr.statements.empty()) return nullptr;
    const Node& last = *blockExpr.blockExpr.statements.back();
    if (last.kind != NodeKind::EXPR_STMT || !last.exprStmt.expr ||
        last.exprStmt.expr->kind != NodeKind::IDENTIFIER)
        return nullptr;
    const ISymbol yielded = last.exprStmt.expr->identifier.name;
    for (auto& s : blockExpr.blockExpr.statements) {
        if (s->kind == NodeKind::VAR_DECL && s->varDecl.name == yielded && !s->varDecl.typeInfo &&
            !s->varDecl.init)
            return s.get();
    }
    return nullptr;
}

// An argument whose type comes from the slot it is passed in: a `#graft` (its handler asks
// expected_type(), as a comprehension does) or a block yielding a bare `auto`.
static bool takesContextType(Node& arg) {
    return arg.kind == NodeKind::GRAFT_DIRECTIVE || bareAutoResult(arg) != nullptr;
}

TypeInfo::ConstPointer TypeChecker::checkBlockExpr(Node& blockExpr, TypeInfo::ConstPointer expectedType) {
    enterScope();
    ++blockExprDepth;  // Entering block expression

    // A block expression's expected type informs the type of a bare,
    // uninitialized local it yields: if the trailing value is an identifier
    // naming a local declared earlier in this block with no type and no
    // initializer (`auto x;`), propagate the expected type to that declaration
    // so the statements that build it (assignments, push(), …) type-check.
    // Fully general — no name matching, no container knowledge. (This is what
    // lets a comprehension's desugar `{ auto r; … push(r, …) …; r }` resolve
    // its result type from the binding context, e.g. `int[] a = [ … ];`.)
    if (expectedType) {
        if (Node* result = bareAutoResult(blockExpr)) result->varDecl.typeInfo = expectedType;
    }

    TypeInfo::ConstPointer resultType = callables.types().builtins().t_void;

    for (size_t i = 0; i < blockExpr.blockExpr.statements.size(); ++i) {
        while (i < blockExpr.blockExpr.statements.size() && resolveStatementDirective(blockExpr.blockExpr.statements, i)) {}
        if (i == blockExpr.blockExpr.statements.size()) break;
        auto& stmt = blockExpr.blockExpr.statements[i];
        bool isLast = (i == blockExpr.blockExpr.statements.size() - 1);

        if (isLast && stmt->kind == NodeKind::EXPR_STMT) {
            // Last statement is an expression — this becomes the block's value
            resultType = checkExpr(*stmt->exprStmt.expr, expectedType);
        } else {
            checkStmtSlot(stmt);   // desugar node-swap if requested (foreach -> while)
        }
    }

    --blockExprDepth;  // Leaving block expression
    leaveScope();

    // Store result type in AST for IR generation
    blockExpr.blockExpr.resultType = resultType;

    // Block expressions MUST produce a value (non-void)
    if (resultType == callables.types().builtins().t_void) {
        diag.error("Block expression must end with an expression that produces a value", blockExpr.getLocation(), "");
        return nullptr;
    }

    return resultType;
}

// `bool`, or a pointer to one (auto-deref), under any number of `const` wrappers.
// Const is transparent to a read and a condition only reads.
//
// Shared by if / if-expression / while / do-while / for so the five cannot drift.
static bool isConditionType(TypeInfo::ConstPointer t, TypeInfo::ConstPointer boolTy) {
    while (t && t->isConst()) t = t->base;
    if (t == boolTy) return true;
    if (!t || !t->isPointer()) return false;
    TypeInfo::ConstPointer pointee = t->base;
    while (pointee && pointee->isConst()) pointee = pointee->base;
    return pointee == boolTy;
}

// A condition that failed to check has already explained itself; "must be bool"
// against its missing type would only repeat that error.
void TypeChecker::checkCondition(Node& cond, const char* construct) {
    const size_t failuresBefore = failuresAccounted();
    auto condType = checkExpr(cond, nullptr);
    if (!condType && failuresAccounted() != failuresBefore) return;
    if (!isConditionType(condType, callables.types().builtins().t_bool)) {
        diag.error(Strng(construct) + " condition must be bool", cond.getLocation(), "");
    }
}

// EACH BRANCH IS CHECKED FROM THE STATE BEFORE THE `if`, and only the branches that fall
// through carry their moves past it. So `if (found) { return ok(move(e)); } e.field = ...;` is
// accepted -- nothing moved on the path that reaches the use -- and a move in the then-branch
// does not make a use in the else-branch an error.
void TypeChecker::checkIfStmt(const Node& stmt) {
    checkCondition(*stmt.ifStmt.condition, "if");
    const MovedState before = movedState();
    checkStmt(*stmt.ifStmt.thenBranch);
    const MovedState afterThen = movedState();
    const bool thenLeaves = leavesFunction(*stmt.ifStmt.thenBranch);
    restoreMoved(before);
    MovedState afterElse = before;
    bool elseLeaves = false;
    if (stmt.ifStmt.elseBranch) {
        checkStmt(*stmt.ifStmt.elseBranch);
        afterElse = movedState();
        elseLeaves = leavesFunction(*stmt.ifStmt.elseBranch);
        restoreMoved(before);
    }
    if (!thenLeaves) mergeMoved(afterThen);
    if (!elseLeaves) mergeMoved(afterElse);
}

// A LOOP BODY THAT ALWAYS LEAVES THE FUNCTION carries none of its moves past the loop, as an `if`
// branch that does carries none past the `if`: in `for xs : x { ...; return ok(out); }
// return ok(out);` the first return's move of `out` is on a path that never reaches the second.
// A body leaving only after a `break` or `continue` could take (leavesFunction says not) keeps
// its moves, as any other body does.
void TypeChecker::checkLoopBody(Node& body, ISymbol label) {
    const MovedState before = movedState();
    loopLabels_.push_back(label);
    checkStmt(body);
    loopLabels_.pop_back();
    if (leavesFunction(body)) restoreMoved(before);
}

// `break name;` / `continue name;` must name a loop around it.
void TypeChecker::checkLoopLabelRef(ISymbol label, const char* what, const Node& stmt) {
    if (label.empty()) return;
    for (ISymbol l : loopLabels_) {
        if (l == label) return;
    }
    diag.error(Strng("'") + what + " " + label.c_str() + "' names no enclosing loop: label a loop around it `" +
                   label.c_str() + ": for ...`",
               stmt.getLocation(), "");
}

// A ternary arm (`c ? a : b`, a one-expression block) of type `from` that a converting constructor
// of `target` builds: the arm becomes that explicit constructor call, `target(a)`, checked as one,
// so `const int[] e = c ? [x] : xs;` takes the buffer arm as the declaration alone would. The other
// consumers of a converting constructor (a declaration, a return, an argument) convert where they
// bind; an arm has no binding of its own, so its value must already be the ternary's type. False,
// and the arm untouched, when the arm is not a single expression or no such constructor exists.
bool TypeChecker::convertTernaryArm(Node& block, TypeInfo::ConstPointer from, TypeInfo::ConstPointer target) {
    if (!ternaryArm(&block) || !from || !target) return false;
    TypeInfo::ConstPointer built = TypeRegistry::withoutConst(target);
    if (!findConvertingCtor(built, from, block.blockExpr.statements[0]->exprStmt.expr.get())) return false;
    std::unique_ptr<Node>& slot = block.blockExpr.statements[0]->exprStmt.expr;
    const Node& at = *slot;
    auto callee = Node::makeIdentifier(CallableRegistry::extractBaseTypeName(built));
    callee->setLocation(at.line, at.column, at.line, at.column);
    callee->sourceId = at.sourceId;
    std::vector<std::unique_ptr<Node>> args;
    args.push_back(std::move(slot));
    auto call = Node::makeCall(std::move(callee), std::move(args));
    call->call.isConstructorCall = true;
    call->call.constructedType = built;
    call->setLocation(call->call.args[0]->line, call->call.args[0]->column, call->call.args[0]->line,
                      call->call.args[0]->column);
    call->sourceId = call->call.args[0]->sourceId;
    slot = std::move(call);
    const TypeInfo::ConstPointer got = checkBlockExpr(block, built);
    return got && TypeRegistry::withoutConst(got) == built;
}

TypeInfo::ConstPointer TypeChecker::checkIfExpr(Node& expr, TypeInfo::ConstPointer expectedType) {
    checkCondition(*expr.ifExpr.condition, "if expression");

    // With no type expected, a literal arm takes the other arm's type by the rule a literal
    // operand of a binary operator follows (literalOperandContext): otherwise `q < 0.5 ? 0.5 : q`
    // on a float q unifies at the literal's default double, and `1.0 / (q < 0.5 ? 0.5 : q)` is
    // refused as a narrowing where `q < 0.5 ? 0.5 : q` given float by a declaration is not.
    Node* thenBlock = expr.ifExpr.thenBranch.get();
    Node* elseBlock = expr.ifExpr.elseBranch.get();
    const bool thenLit = !expectedType && isLiteralish(ternaryArm(thenBlock));
    const bool elseLit = !expectedType && isLiteralish(ternaryArm(elseBlock));
    TypeInfo::ConstPointer thenType = nullptr;
    TypeInfo::ConstPointer elseType = nullptr;
    if (thenLit && !elseLit) {
        elseType = checkBlockExpr(*elseBlock, expectedType);
        // An arm is not a comparison operand: OP_PLUS asks for the arithmetic rule.
        auto litType = literalOperandContext(types, *ternaryArm(thenBlock), elseType, sym::OP_PLUS);
        thenType = checkBlockExpr(*thenBlock, litType);
    } else if (elseLit && !thenLit) {
        thenType = checkBlockExpr(*thenBlock, expectedType);
        auto litType = literalOperandContext(types, *ternaryArm(elseBlock), thenType, sym::OP_PLUS);
        elseType = checkBlockExpr(*elseBlock, litType);
    } else {
        thenType = checkBlockExpr(*thenBlock, expectedType);
        elseType = checkBlockExpr(*elseBlock, expectedType);
    }

    // Unify types - find common type for both branches
    TypeInfo::ConstPointer resultType = nullptr;
    if (thenType && elseType) {
        if (thenType == elseType) {
            resultType = thenType;
        } else if (typesCompatible(thenType, elseType)) {
            // then can convert to else type
            resultType = elseType;
        } else if (typesCompatible(elseType, thenType)) {
            // else can convert to then type
            resultType = thenType;
        } else if (convertTernaryArm(*thenBlock, thenType, elseType)) {
            // then is built as else's type by a converting constructor: `c ? [x] : xs`
            resultType = elseType;
        } else if (convertTernaryArm(*elseBlock, elseType, thenType)) {
            resultType = thenType;
        } else if (expectedType && [&] {
                       // Neither arm builds the other's type, but each may build the type wanted:
                       // `const string[] o = c ? ["a", "b"] : ["c"];`, two buffers of two lengths.
                       const TypeInfo::ConstPointer target = TypeRegistry::withoutConst(expectedType);
                       auto fits = [&](Node& arm, TypeInfo::ConstPointer t) {
                           return TypeRegistry::withoutConst(t) == target || typesCompatible(t, target) ||
                                  convertTernaryArm(arm, t, target);
                       };
                       return fits(*thenBlock, thenType) && fits(*elseBlock, elseType);
                   }()) {
            resultType = TypeRegistry::withoutConst(expectedType);
        } else {
            diag.error(Strng("if expression branches have incompatible types: '") +
                      thenType->name.c_str() + "' and '" + elseType->name.c_str() + "'", expr.getLocation(), "");
        }
    }

    expr.ifExpr.resultType = resultType;
    return resultType;
}

void TypeChecker::checkWhileStmt(const Node& stmt) {
    checkCondition(*stmt.whileStmt.condition, "while");
    ++loopDepth;
    checkLoopBody(*stmt.whileStmt.body, stmt.whileStmt.label);
    --loopDepth;
}

void TypeChecker::checkDoStmt(const Node& stmt) {
    checkCondition(*stmt.doStmt.condition, "do-while");
    ++loopDepth;
    checkLoopBody(*stmt.doStmt.body, stmt.doStmt.label);
    --loopDepth;
}

void TypeChecker::checkForStmt(const Node& stmt) {
    enterScope();

    // Check init (in new scope so variable is visible in loop)
    if (stmt.forStmt.init) {
        checkStmt(*stmt.forStmt.init);
    }

    // Check condition - must be bool (if present)
    if (stmt.forStmt.condition) {
        checkCondition(*stmt.forStmt.condition, "for loop");
    }

    // Check increment (just type check, result unused)
    if (stmt.forStmt.increment) {
        checkStmt(*stmt.forStmt.increment);
    }

    // Check body
    ++loopDepth;
    checkLoopBody(*stmt.forStmt.body, stmt.forStmt.label);
    --loopDepth;

    leaveScope();
}

void TypeChecker::checkRangeForStmt(const Node& stmt) {
    // Loop-variable type rule:
    //   1. both bounds are literals      -> size_t (indexing default)
    //   2. exactly one bound is a variable -> that variable's type
    //   3. both bounds are variables     -> larger of the two types
    //                                       (ties keep end's type)
    // Bounds must be integral; start widens to the chosen type
    // implicitly under Phorm's no-widening-casts rule.
    // A bound that is a pointer auto-derefs, as a value does everywhere: the type it is
    // read as is its pointee, and a literal on the other side adopts that type.
    auto startType = checkExpr(*stmt.rangeForStmt.start, nullptr);
    auto endType = checkExpr(*stmt.rangeForStmt.end, nullptr);
    if (startType) startType = startType->readAs();
    if (endType) endType = endType->readAs();

    if (endType && !types.isIntegral(endType)) {
        diag.error("range end must be integral", stmt.rangeForStmt.end->getLocation(), "");
    }
    if (startType && !types.isIntegral(startType)) {
        diag.error("range start must be integral", stmt.rangeForStmt.start->getLocation(), "");
    }

    auto sizeType = callables.types().builtins().t_size_t;
    auto intType = callables.types().builtins().t_int;
    bool startIsLit = stmt.rangeForStmt.start->kind == NodeKind::LITERAL;
    bool endIsLit = stmt.rangeForStmt.end->kind == NodeKind::LITERAL;
    bool startInt = startType && types.isIntegral(startType);
    bool endInt = endType && types.isIntegral(endType);

    TypeInfo::ConstPointer loopType = intType;
    if (startIsLit && endIsLit) {
        // Both literal: size_t is the indexing default.
        loopType = sizeType ? sizeType : intType;
    } else if (startIsLit && endInt) {
        loopType = endType;
    } else if (endIsLit && startInt) {
        loopType = startType;
    } else if (startInt && endInt) {
        // Both variables: pick the larger size; ties go to end.
        loopType = (endType->size >= startType->size) ? endType : startType;
    } else if (endInt) {
        loopType = endType;
    } else if (startInt) {
        loopType = startType;
    }

    // Stash on the node so IRGen can read it without re-running checks.
    const_cast<Node&>(stmt).rangeForStmt.loopVarType = loopType;

    // Check body with loop variable in scope
    enterScope();
    declare(stmt.rangeForStmt.varName, loopType);
    ++loopDepth;
    checkLoopBody(*stmt.rangeForStmt.body, stmt.rangeForStmt.label);
    --loopDepth;
    leaveScope();
}

void TypeChecker::checkBreakStmt(const Node& stmt) {
    if (loopDepth == 0) {
        diag.error("'break' statement outside loop", stmt.getLocation(), "");
        return;
    }
    checkLoopLabelRef(stmt.breakStmt.label, "break", stmt);
}

void TypeChecker::checkContinueStmt(const Node& stmt) {
    if (loopDepth == 0) {
        diag.error("'continue' statement outside loop", stmt.getLocation(), "");
        return;
    }
    checkLoopLabelRef(stmt.continueStmt.label, "continue", stmt);
}

// See the declaration.
TypeInfo::ConstPointer TypeChecker::enumOfTagAccess(const Node& expr) const {
    if (expr.kind != NodeKind::MEMBER_ACCESS || expr.memberAccess.member != ISYM("tag") ||
        !expr.memberAccess.object) {
        return nullptr;
    }
    // Read the type the member-access check already stored on the object.
    // NOT a second checkExpr: that would re-run an arbitrary expression,
    // and for `get_msg().tag` re-running overload resolution can
    // re-instantiate a generic.
    auto objType = exprInferredType(*expr.memberAccess.object, types);
    // Look through a pointer/const wrapper the same way the member-access
    // handler does, so `WidgetTree* t` -> `t.nodes[i].tag` still resolves.
    if (objType && objType->isPointer() && objType->base) {
        objType = objType->base;
    }
    if (objType && objType->isConst() && objType->base) {
        objType = objType->base;
    }
    return objType && objType->isEnum() && !objType->isUnion() ? objType : nullptr;
}

// Whether two enum types are the same enum: one interned type, or the same name in the same
// module (a specialization reached by two paths).
static bool sameEnum(TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
    return a == b || (a->name == b->name && a->module == b->module);
}

void TypeChecker::checkSwitchStmt(Node& stmt) {
    auto subjectType = checkExpr(*stmt.switchStmt.expr, nullptr);
    if (!subjectType) {
        return;  // Error already reported
    }
    // A payload binding is the payload IN the subject (IRGen::genSwitchStmt), so it is const
    // when the subject is: a const value, or the pointee of a pointer to const.
    auto subjectBare = subjectType->unwrap();
    const bool subjectConst = subjectType->isConst() ||
                              (subjectBare->kind == TypeInfo::Kind::POINTER && subjectBare->base &&
                               subjectBare->base->isConst());
    auto exprType = subjectType->readAs();

    // Switch expression must be integral or enum type
    if (!types.isIntegral(exprType) && exprType->kind != TypeInfo::Kind::ENUM) {
        diag.error(Strng("Switch expression must be integral or enum type, got '") + exprType->name.c_str() + "'", stmt.switchStmt.expr->getLocation(), "");
        return;
    }

    ++switchDepth;

    // EACH CASE IS CHECKED FROM THE STATE BEFORE THE `switch`, as an if's arms are
    // (checkIfStmt); a case entered by `fallthrough` goes on from the state the case before it
    // ended in. Only a case that can leave the switch normally carries its moves past it, so a
    // case that returns a moved value leaves it owned on every other path.
    const MovedState before = movedState();
    std::vector<MovedState> leaving;
    bool fallingThrough = false;
    bool hasDefault = false;
    for (auto& clause : stmt.switchStmt.cases) {
        if (clause.isDefault) {
            if (hasDefault) {
                diag.error("Multiple 'default' clauses in switch statement", stmt.getLocation(), "");
            }
            hasDefault = true;
        }

        // Type-check case values and detect destructuring bindings
        clause.bindings.resize(clause.values.size());
        for (size_t vi = 0; vi < clause.values.size(); ++vi) {
            auto& val = clause.values[vi];

            // Detect destructuring: case Enum::Variant(binding)
            // The payload is an IDENTIFIER used as a binding name, not a value
            if (val->kind == NodeKind::ENUM_VARIANT_EXPR &&
                val->enumVariantExpr.payload &&
                val->enumVariantExpr.payload->kind == NodeKind::IDENTIFIER &&
                exprType->kind == TypeInfo::Kind::ENUM) {
                auto& ev = val->enumVariantExpr;
                int tag = exprType->getVariantTag(ev.variantName);
                if (tag >= 0) {
                    auto payloadType = exprType->getVariantPayload(ev.variantName);
                    if (TypeInfo::isRealPayload(payloadType)) {
                        clause.bindings[vi].varName = ev.payload->identifier.name;
                        clause.bindings[vi].payloadType =
                            subjectConst && !payloadType->isConst() ? types.registerConst(payloadType)
                                                                    : payloadType;
                        // Don't type-check the payload as an expression — it's a binding pattern
                        // Still set the variant's inferred type for IRGen tag comparison
                        val->enumVariantExpr.inferredType = exprType;
                        val->enumVariantExpr.enumType = exprType;
                        continue;
                    }
                }
            }

            const bool enumLabel = val->kind == NodeKind::ENUM_VARIANT_EXPR &&
                                   exprType->kind == TypeInfo::Kind::ENUM;
            // A variant named BARE -- no parentheses, so nothing bound -- matches its tag:
            // destructuring a payload is optional. It is checked with no expected type, so a
            // payload enum's bare variant resolves as its tag instead of drawing the "use
            // Variant()" diagnostic meant for a value position, and it is a case of this switch
            // only if it names a variant of this switch's enum.
            if (enumLabel && !val->enumVariantExpr.payload) {
                if (!checkExpr(*val, nullptr)) continue;
                auto labelEnum = val->enumVariantExpr.enumType;
                if (labelEnum && sameEnum(labelEnum, exprType)) {
                    val->enumVariantExpr.inferredType = exprType;
                    val->enumVariantExpr.enumType = exprType;
                } else {
                    diag.error(Strng("Case '") + val->enumVariantExpr.enumName.c_str() + "::" +
                               val->enumVariantExpr.variantName.c_str() +
                               "' is not a variant of the switch's enum '" + exprType->name.c_str() + "'",
                               val->getLocation(), "");
                }
                continue;
            }

            // Normal case value -- type-check as expression. A variant label with a payload
            // expression is checked as a value of the switch's enum.
            auto valType = checkExpr(*val, enumLabel ? exprType : nullptr);
            if (!valType) {
                continue;
            }
            if (!typesCompatible(valType, exprType)) {
                diag.error(Strng("Case value type '") + valType->name.c_str() + "' does not match switch expression type '" + exprType->name.c_str() + "'", val->getLocation(), "");
            }
        }

        // Type-check body statements with destructured bindings in scope
        if (!fallingThrough) restoreMoved(before);
        enterScope();
        for (size_t vi = 0; vi < clause.bindings.size(); ++vi) {
            auto& binding = clause.bindings[vi];
            if (binding.varName.index()) {
                declare(binding.varName, binding.payloadType);
            }
        }
        for (size_t bi = 0; bi < clause.body.size(); ) {
            if (resolveStatementDirective(clause.body, bi)) continue;
            auto& bodyStmt = clause.body[bi++];
            checkStmtSlot(bodyStmt);   // desugar node-swap (foreach -> for) in place
        }
        leaveScope();
        fallingThrough = clause.hasFallthrough;
        if (!fallingThrough && !leavesFunction(clause.body)) leaving.push_back(movedState());
    }
    if (fallingThrough) leaving.push_back(movedState());
    restoreMoved(before);
    for (const MovedState& s : leaving) mergeMoved(s);

    // Enum exhaustiveness checking: if switching on an enum without a default case,
    // all variants must be covered.
    //
    // `exprType` alone is NOT enough to find the enum. `switch (e.tag)` on an
    // enum WITH PAYLOADS types as the tag's integer (u8/u16/...), deliberately,
    // so that `.tag` cannot be assigned to an enum variable -- see the
    // MEMBER_ACCESS handler. Only a payload-FREE enum's `.tag` types as the
    // enum itself. So keying the check on exprType would silently skip every
    // payload enum, which is precisely where a missed variant hurts most: those
    // arms destructure.
    //
    // Recover the enum from the scrutinee: if it is `<expr>.tag` and <expr> is
    // an enum, that enum is what must be covered.
    TypeInfo::ConstPointer enumType =
        exprType->kind == TypeInfo::Kind::ENUM ? exprType : enumOfTagAccess(*stmt.switchStmt.expr);

    if (enumType) {
        // Collect all variant names covered by case clauses
        std::unordered_set<ISymbol> coveredVariants;
        for (const auto& clause : stmt.switchStmt.cases) {
            if (clause.isDefault) continue;
            for (const auto& val : clause.values) {
                if (val->kind == NodeKind::ENUM_VARIANT_EXPR) {
                    coveredVariants.insert(val->enumVariantExpr.variantName);
                }
            }
        }

        // Check for missing variants
        std::vector<ISymbol> missingVariants;
        for (const auto& variantName : enumType->fields.names) {
            if (coveredVariants.find(variantName) == coveredVariants.end()) {
                missingVariants.push_back(variantName);
            }
        }

        // Emit error if any variants are missing
        if (!hasDefault && !missingVariants.empty()) {
            Strng msg = Strng("Switch on enum '") + enumType->name.c_str() +
                        "' is not exhaustive. Missing variants: ";
            for (size_t i = 0; i < missingVariants.size(); ++i) {
                if (i > 0) msg = msg + ", ";
                msg = msg + "'" + missingVariants[i].c_str() + "'";
            }
            msg = msg + ". Add a default case or handle all variants.";
            diag.error(msg, stmt.getLocation(), "");
        }
        if (!hasDefault && missingVariants.empty()) {
            exhaustiveSwitches_.insert(&stmt);
        }
        // Every variant has a case, so no tag selects the default: it runs only when the
        // case before it falls into it (a Duff's-device shape).
        if (hasDefault && missingVariants.empty()) {
            const auto& cases = stmt.switchStmt.cases;
            for (size_t i = 0; i < cases.size(); ++i) {
                if (!cases[i].isDefault) continue;
                if (i == 0 || !cases[i - 1].hasFallthrough) {
                    diag.error(Strng("The 'default' of this switch on enum '") +
                               enumType->name.c_str() +
                               "' is unreachable: every variant has a case. Remove it, or "
                               "reach it with 'fallthrough' from the case before it.",
                               stmt.getLocation(), "");
                }
            }
        }
    }

    --switchDepth;
}

void TypeChecker::checkFallthroughStmt(const Node& stmt) {
    if (switchDepth == 0) {
        diag.error("'fallthrough' statement outside switch", stmt.getLocation(), "");
    }
}

void TypeChecker::checkStmtSlot(std::unique_ptr<Node>& slot) {
    stmtReplacement_.reset();
    checkStmt(*slot);
    if (stmtReplacement_) {   // desugar swapped the node (e.g. foreach -> while block)
        // What the desugar built has no position of its own: it is located at the statement.
        stmtReplacement_->locateUnlocated(slot->getLocation());
        slot = std::move(stmtReplacement_);
    }
}

// A desugared for-each's owned source, bound once: `<sourceType> __foreach_src = <source>;`.
// The source's own temporaries live as long as the loop, not the declaration: the
// elements may be views into them (`for split(make(), ';') : v`).
static std::unique_ptr<Node> makeForEachSource(TypeInfo::ConstPointer sourceType,
                                               std::unique_ptr<Node> source) {
    auto decl = Node::makeVarDecl(sourceType, ISYM("__foreach_src"), false, std::move(source));
    decl->varDecl.extendTemporaries = true;
    return decl;
}

// The source a desugared for-each reads twice, once for begin() and once for end(). An owned
// rvalue is bound once into `__foreach_src`; storage that re-evaluates to itself is written
// twice; anything else -- a borrow reached through a call, like `opt().value` -- has its
// ADDRESS bound once into `__foreach_ref`, with the temporaries it hangs from kept for the loop.
// Writing that last kind twice would evaluate it twice: begin pointing into a temporary
// already dropped and end into another.
static void bindForEachSource(TypeRegistry& types, TypeInfo::ConstPointer sourceType,
                              std::unique_ptr<Node> source,
                              std::vector<std::unique_ptr<Node>>& stmts,
                              std::unique_ptr<Node>& srcBegin, std::unique_ptr<Node>& srcEnd) {
    if (effectivelyOwnedExpr(*source)) {
        stmts.push_back(makeForEachSource(sourceType, std::move(source)));
        srcBegin = Node::makeIdentifier(ISYM("__foreach_src"));
        srcEnd   = Node::makeIdentifier(ISYM("__foreach_src"));
        return;
    }
    if (reevaluableStorage(*source)) {
        srcBegin = source->clone();
        srcEnd   = std::move(source);
        return;
    }
    auto ref = Node::makeVarDecl(types.registerPointer(sourceType), ISYM("__foreach_ref"), false,
                                 Node::makeUnary(sym::OP_AMPERSAND, std::move(source)));
    ref->varDecl.extendTemporaries = true;
    stmts.push_back(std::move(ref));
    srcBegin = Node::makeUnary(sym::OP_STAR, Node::makeIdentifier(ISYM("__foreach_ref")));
    srcEnd   = Node::makeUnary(sym::OP_STAR, Node::makeIdentifier(ISYM("__foreach_ref")));
}

// A desugared foreach's increment, plus `++indexName` when it counts an index: both must
// advance on `continue`, so the pair is a BLOCK increment (genCStyleFor genStmt's the
// increment node in the advance block).
static std::unique_ptr<Node> foreachIncrement(std::unique_ptr<Node> advance, bool withIndex, ISymbol indexName) {
    if (!withIndex) return advance;
    std::vector<std::unique_ptr<Node>> incrs;
    incrs.push_back(std::move(advance));
    incrs.push_back(Node::makeExprStmt(
        Node::makePrefixIncDec(sym::OP_PLUSPLUS, Node::makeIdentifier(indexName))));
    return Node::makeBlock(std::move(incrs));
}

void TypeChecker::checkForEachStmt(Node& stmt) {
    // `for move(v): x` -- a CONSUMING loop: the loop takes ownership of
    // the container (`v` is moved-from), MOVES each element into `x`, and destroys the
    // container -- with whatever the body did not take, an early `break` included -- when
    // it ends. Supported over sequence containers (a pointer iterator); refused, not
    // copied, anywhere else. Only the moved OPERAND is checked here, for its type: the
    // move itself happens once, in the desugar's `<T> __foreach_src = move(v);` (checking
    // it here too would make that second check a use of a moved variable).
    const bool consuming = stmt.forEachStmt.source->kind == NodeKind::MOVE_EXPR;

    // Check the source expression (container)
    auto sourceType = checkExpr(consuming ? *stmt.forEachStmt.source->moveExpr.value
                                          : *stmt.forEachStmt.source, nullptr);
    if (!sourceType) {
        return;  // Error already reported
    }

    // A generic container specialization can reach here without an
    // iteratorType when it was obtained as a deserialized type (e.g. a
    // .pmod operator's return type) — iteratorType isn't serialized and
    // the type never went through specializeGenericType in this process.
    // Materialize it now from the (by-now-iterable) generic template so
    // the structurally-known fast path below applies.  Name-agnostic;
    // no-op if already set or no iterable template owns it.
    if (!sourceType->iteratorType) {
        callables.types().deriveSpecializationIteratorType(sourceType);
    }
    if (consuming && !(types.isIterable(sourceType) && sourceType->iteratorType &&
                       sourceType->iteratorType->isPointer() && !sourceType->isBuffer())) {
        diag.error(Strng("a consuming for-each (`for move(v): x`) iterates a sequence container "
                         "(one with a pointer iterator, like an array); '") +
                   sourceType->name.c_str() + "' is not one", stmt.getLocation(), "");
        return;
    }

    // A pointer to a container iterates the container: `for p : x` means what
    // `for *p : x` means, like auto-deref everywhere else in the language.
    // Rewrite to the explicit dereference so the iterable path below sees the
    // container type itself.
    //
    // Without this a pointer receiver fails isIterable() and falls through to
    // the begin()/end() overload fallback at the bottom of this function, which
    // supports ONLY the two-binding key/value form, so the binding shapes
    // would disagree by receiver: `for m : e` (single entry binding) would
    // compile for a value map and be rejected for a map pointer. Routing
    // pointers through the same path keeps them one rather than teaching the
    // fallback a second form.
    //
    // The test reads the container UNDER a const: a `const Array<int>*` points at a const
    // wrapper, which has no iterator type of its own. The dereference keeps the const, so
    // the const path below iterates it read-only.
    if (sourceType->isPointer() && sourceType->base) {
        TypeInfo::ConstPointer pointee = sourceType->base->unwrap();
        if (!pointee->iteratorType) {
            callables.types().deriveSpecializationIteratorType(pointee);
        }        if (types.isIterable(pointee) && pointee->iteratorType) {
            auto& src = stmt.forEachStmt.source;
            const int srcLine = src->line;
            const int srcColumn = src->column;
            src = Node::makeUnary(sym::OP_STAR, std::move(src));
            src->line = srcLine;
            src->column = srcColumn;
            sourceType = checkExpr(*src, nullptr);
            if (!sourceType) return;   // error already reported
        }
    }

    enterScope();
    ++loopDepth;

    auto& forEach = stmt.forEachStmt;

    // A CONST container iterates read-only through the same protocol: its iterator type is
    // the unwrapped container's, the element binds const, and the source stays const so
    // `begin` / `end` resolve to the const pair (`begin(const Array<T>) -> const T*`). The
    // const wrapper itself has no iterator type, and the begin()/end() fallback wants elem(),
    // which would refuse every const array.
    TypeInfo::ConstPointer iterSource = sourceType;
    const bool constSource = sourceType->isConst() && sourceType->base;
    if (constSource) {
        iterSource = sourceType->unwrap();
        if (!iterSource->iteratorType) callables.types().deriveSpecializationIteratorType(iterSource);
        forEach.isConst = true;
    }

    if (sourceType->isCoroutine()) {
        checkForEachCoroutine(stmt, sourceType);
    }
    else if (types.isIterable(iterSource) && iterSource->iteratorType) {
        auto iterType = iterSource->iteratorType;

        if (iterType && iterType->isPointer()) {
            checkForEachPointerIter(stmt, sourceType, iterSource, iterType, constSource, consuming);
        }
        else if (iterType) {
            checkForEachStructIter(stmt, sourceType, iterType, constSource);
        }
        else {
            diag.error(Strng("Iterable type '") + sourceType->name.c_str() + "' has no iterator type", stmt.getLocation(), "");
        }
    }
    else {
        checkForEachBeginEndFallback(stmt, sourceType);
    }

    --loopDepth;
    leaveScope();
}

// for-each over a coroutine; the caller owns the loop scope and loopDepth.
void TypeChecker::checkForEachCoroutine(Node& stmt, TypeInfo::ConstPointer sourceType) {
    auto& forEach = stmt.forEachStmt;
    // Coroutine iteration: for coro: elem { } or for coro: elem, idx { }.
    // Iterating is a property of yielding, which every coroutine does, so
    // this is not conditioned on the message type: a `coroutine<T, M>` in a
    // for-each is resumed and consumed like any other, it just never
    // receives.
    auto elemType = sourceType->yieldType();
    if (!elemType) {
        diag.error("Cannot determine element type for coroutine iteration", stmt.getLocation(), "");
        return;
    }

    // Element variable is the yield type directly (not a pointer)
    declare(forEach.elementName, elemType);

    if (forEach.hasIndex) {
        declare(forEach.indexName, callables.types().builtins().t_size_t);
    }

    checkLoopBody(*forEach.body, forEach.label);
}

// The pointer-iterator accessor `fn`: the pointer receiver first, then the by-value form.
TypeChecker::OverloadMatch TypeChecker::resolveIterAccessor(ISymbol fn, TypeInfo::ConstPointer iterPtrType,
                                                            TypeInfo::ConstPointer iterType, const Node& stmt) {
    auto asPtr = findBestOverloadChecked(fn, {iterPtrType}, "iterator function", stmt);
    if (asPtr) return asPtr;
    return findBestOverloadChecked(fn, {iterType}, "iterator function", stmt);
}

// for-each over a pointer-iterator container (arrays, buffers, user T*-iterator containers);
// the caller owns the loop scope and loopDepth.
void TypeChecker::checkForEachPointerIter(Node& stmt, TypeInfo::ConstPointer sourceType,
                                          TypeInfo::ConstPointer iterSource, TypeInfo::ConstPointer iterType,
                                          bool constSource, bool consuming) {
    auto& forEach = stmt.forEachStmt;
    // Pointer-based iteration (arrays, buffers)
    auto elemType = iterType->base;  // T* -> T
    // A const source's begin/end hand back `const T*`, so the cursor and the end
    // marker hold that.
    if (constSource && elemType && !elemType->isConst())
        iterType = callables.types().registerPointer(callables.types().registerConst(elemType));
    if (!elemType) {
        diag.error("Cannot determine element type for iteration", stmt.getLocation(), "");
        return;
    }

    // Resolve begin/end functions for heap containers; a fixed buffer
    // has none (IRGen computes its begin/end inline), so skip it. No
    // array/name special-case -- any non-buffer iterable that provides
    // begin/end overloads (Array, user containers) is resolved here.
    // (Buffers are skipped rather than relying on overload-miss because
    // a buffer would otherwise match Array's begin via the buffer->Array
    // converting ctor.)
    forEach.iteratorType = iterType;

    // Element variable is a pointer to the element (for auto-deref/mutation)
    TypeInfo::ConstPointer elemPtrType;
    if (forEach.isConst) {
        auto constElemType = callables.types().registerConst(elemType);
        elemPtrType = callables.types().registerPointer(constElemType);
    } else {
        elemPtrType = callables.types().registerPointer(elemType);
    }

    if (!iterSource->isBuffer()) {
        desugarPointerForEach(stmt, sourceType, iterType, elemType, elemPtrType, consuming);
    } else {
        // Fixed buffer: no begin/end callables -- genContainerFor computes base/end inline.
        declare(forEach.elementName, elemPtrType);
        if (forEach.hasIndex) {
            declare(forEach.indexName, callables.types().builtins().t_size_t);
        }
        checkLoopBody(*forEach.body, forEach.label);
    }
}

// Desugar heap-pointer container-for (Array / user T*-iterator) to a C-style `for` over
// begin()/end() and type-check the substituted form; hands the result up via stmtReplacement_.
void TypeChecker::desugarPointerForEach(Node& stmt, TypeInfo::ConstPointer sourceType,
                                        TypeInfo::ConstPointer iterType, TypeInfo::ConstPointer elemType,
                                        TypeInfo::ConstPointer elemPtrType, bool consuming) {
    // Desugar heap-pointer container-for (Array / user T*-iterator) to a canonical
    // `while` over begin()/end(). Build ORDINARY AST and type-check the SUBSTITUTED form:
    // the checker resolves begin/end/!=@/++@ and checks the (moved) body exactly as if the
    // user hand-wrote the loop, so protocol accessors go through genCall (inlining) and the
    // loop through every CFG pass. genContainerFor's pointer emitter runs only for buffers
    // + generators.
    auto& fe = stmt.forEachStmt;
    std::vector<std::unique_ptr<Node>> stmts;

    // Source: a variable is referenced directly (by-ref ABI -> no copy, idempotent); an
    // owned rvalue (`for makeArray(): x`) is bound once into a loop-scope local so drop
    // elaboration drops it exactly once.
    // A consuming loop's `move(v)` is owned: `v` moves into the local, which drop
    // elaboration destroys when the loop ends -- with the elements the body did not take.
    std::unique_ptr<Node> srcBegin, srcEnd;
    bindForEachSource(callables.types(), sourceType, std::move(fe.source), stmts,
                      srcBegin, srcEnd);
    // Consuming: the cursor is its own local, and each iteration opens with
    // `<elemType> <elem> = move(*cursor);` -- the element moves out of the container
    // into the binding, which the body owns.
    const ISymbol cursorName = consuming ? ISYM("__foreach_cur") : fe.elementName;
    if (consuming) {
        std::vector<std::unique_ptr<Node>> iteration;
        iteration.push_back(Node::makeVarDecl(elemType, fe.elementName, fe.isConst,
            Node::makeMoveExpr(Node::makeUnary(sym::OP_STAR, Node::makeIdentifier(cursorName)))));
        iteration.push_back(std::move(fe.body));
        fe.body = Node::makeBlock(std::move(iteration));
    }

    // <iterType> __foreach_end = end(<src>);
    {
        std::vector<std::unique_ptr<Node>> a; a.push_back(std::move(srcEnd));
        stmts.push_back(Node::makeVarDecl(iterType, ISYM("__foreach_end"), false,
            Node::makeCall(Node::makeIdentifier(sym::ID_END), std::move(a))));
    }
    // [ size_t <idx> = 0; ] -- before the loop so it survives; advanced in the increment.
    if (fe.hasIndex) {
        stmts.push_back(Node::makeVarDecl(callables.types().builtins().t_size_t,
            fe.indexName, false,
            Node::makeLiteral(ISYM("0"), callables.types().builtins().t_size_t)));
    }

    // Desugar to a C-STYLE for -- NOT a while -- so `continue` runs the cursor advance
    // (continue -> the for's advance block), mirroring genContainerFor's
    // pushLoop(end, advance). A while would point continue at the condition and skip the
    // advance -> infinite loop.
    //   for (<elemPtrType> <elem> = begin(<src>); <elem> !=@ __foreach_end; ++@<elem> [+ ++<idx>])
    //       { <body> }
    std::vector<std::unique_ptr<Node>> beginArgs; beginArgs.push_back(std::move(srcBegin));
    // NOT `fe.isConst` for the cursor's own const flag: `elemPtrType`
    // ALREADY carries the element's constness as POINTER(CONST(T))
    // (built above), so passing it again marks the POINTER const as
    // well and yields CONST(POINTER(CONST(T))) -- a cursor that
    // cannot advance. The loop's own `++@<elem>` then has no viable
    // overload, and the error names `const int*` at a loop the user
    // wrote with no pointer in sight.
    //
    // The two constnesses are at different levels and only one is
    // wanted: the ELEMENT is read-only, the CURSOR is what moves.
    // Anything that hands the loop a const pointer -- a container
    // exposing a const `begin` -- reaches this.
    auto init = Node::makeVarDecl(elemPtrType, cursorName, /*isConst=*/false,
        Node::makeCall(Node::makeIdentifier(sym::ID_BEGIN), std::move(beginArgs)));
    // Not consuming: the cursor IS the user's binding (cursorName == elementName).
    if (!consuming) forEachBindingDecls_.insert(init.get());
    auto cond = Node::makeBinary(sym::OP_NE_AT,
        Node::makeIdentifier(cursorName), Node::makeIdentifier(ISYM("__foreach_end")));
    std::unique_ptr<Node> incr = foreachIncrement(Node::makeExprStmt(
        Node::makePrefixIncDec(sym::OP_PLUSPLUS_AT, Node::makeIdentifier(cursorName))),
        fe.hasIndex, fe.indexName);
    stmts.push_back(Node::makeForStmt(std::move(init), std::move(cond), std::move(incr),
        std::move(fe.body)));
    stmts.back()->forStmt.label = fe.label;   // `name: for xs : x` stays the named loop

    // Build the desugared block as a NEW node, type-check it, and hand it up via
    // stmtReplacement_. The owning block loop (checkStmtSlot in checkBlock/checkBlockExpr)
    // swaps it into this statement's slot -- a FOREACH can only appear in a block's
    // statement vector (grammar: every control-flow body is a block), so that single site
    // owns the swap. This replaces the whole node cleanly (old FOREACH freed via its
    // unique_ptr) with NO in-place union reconstruction; every downstream walker then sees
    // an ordinary BLOCK. fe.source/body were already moved/cloned into `stmts`.
    auto desugared = Node::makeBlock(std::move(stmts));
    checkStmt(*desugared);   // declares synth locals + checks the while + moved body, once
    stmtReplacement_ = std::move(desugared);
}

// for-each over a struct-iterator container (uset/oset/umap/omap): desugar to a C-style `for`
// over the begin/end/advance/!=/key|value|elem protocol; the caller owns the loop scope and loopDepth.
void TypeChecker::checkForEachStructIter(Node& stmt, TypeInfo::ConstPointer sourceType,
                                         TypeInfo::ConstPointer iterType, bool constSource) {
    auto& forEach = stmt.forEachStmt;
    // A const source iterates with what its CONST `begin` returns (a container's
    // const_iterator, whose accessors hand out const pointers); the declared iterator
    // type is the mutable one. A container without a const `begin` is refused here
    // rather than iterated through the mutable iterator.
    if (constSource) {
        auto constBegin = findBestOverloadChecked(sym::ID_BEGIN, {sourceType},
                                                  "iterator function", stmt);
        const TypeInfo::ConstPointer constIter =
            constBegin && constBegin.info ? constBegin.info->returnType() : nullptr;
        if (!constIter || constIter == iterType) {
            diag.error(Strng("Type '") + sourceType->name.c_str() +
                       "' has no const begin()/end(), so a for-each over it cannot be read-only",
                       stmt.getLocation(), "");
            return;
        }
        iterType = constIter;
    }
    // Struct iterator (uset/oset/umap/omap) -- desugar to a canonical `while` over the
    // begin/end/advance/!=/key|value|elem protocol, built as ordinary
    // AST and type-checked on the substituted form. Minimal shape analysis: resolve the
    // accessors to pick the binding shape (key-value / elem / raw iterator) and their return
    // types; the desugared CALLs re-resolve in checkStmt below.
    // POINTER RECEIVER FIRST, then by value. A large iterator wants the pointer form
    // (a by-value param of a cleanup-free type is copied), as `advance` is. The
    // generated calls below pass whichever form actually matched, via
    // `iterAccessorTakesPointer`, so resolution and lowering cannot drift apart.
    auto iterPtrType = callables.types().registerPointer(iterType);
    auto keyMatch = resolveIterAccessor(sym::ID_KEY, iterPtrType, iterType, stmt);
    auto valueMatch = resolveIterAccessor(sym::ID_VALUE, iterPtrType, iterType, stmt);
    auto elemMatch = resolveIterAccessor(sym::ID_ELEM, iterPtrType, iterType, stmt);
    bool isKeyValue = (keyMatch && valueMatch);

    if (!isKeyValue && !elemMatch) {
        diag.error(Strng("Iterable type '") + sourceType->name.c_str() + "' is missing elem() or key()/value() access functions on its iterator", stmt.getLocation(), "");
        return;
    }
    auto& fe = forEach;
    std::vector<std::unique_ptr<Node>> stmts;

    auto call1 = [&](ISymbol fn, std::unique_ptr<Node> arg) {
        std::vector<std::unique_ptr<Node>> a; a.push_back(std::move(arg));
        return Node::makeCall(Node::makeIdentifier(fn), std::move(a));
    };
    auto iterId = [&]() { return Node::makeIdentifier(ISYM("__foreach_iter")); };
    // The receiver in the form the resolved accessor DECLARES: `&iter` for a pointer
    // parameter, the bare cursor for a by-value one. Auto-ref would cover the lvalue
    // case on its own, but spelling it here keeps the generated call honest for the
    // reader and matches what `advance` emits.
    auto iterRecv = [&](const OverloadMatch& m) {
        return iterAccessorTakesPointer(m.info)
                 ? Node::makeUnary(sym::OP_AMPERSAND, iterId())
                 : iterId();
    };

    std::unique_ptr<Node> srcBegin, srcEnd;
    bindForEachSource(callables.types(), sourceType, std::move(fe.source), stmts,
                      srcBegin, srcEnd);

    // <iterType> __foreach_end = end(<src>);  (the cursor itself is the for-init below)
    stmts.push_back(Node::makeVarDecl(iterType, ISYM("__foreach_end"), false,
        call1(sym::ID_END, std::move(srcEnd))));
    // [ size_t <idx> = 0; ] -- elem-based only; key-value reuses indexName as the VALUE.
    if (fe.hasIndex && !isKeyValue) {
        stmts.push_back(Node::makeVarDecl(callables.types().builtins().t_size_t,
            fe.indexName, false,
            Node::makeLiteral(ISYM("0"), callables.types().builtins().t_size_t)));
    }

    // Loop body: just the per-iteration bindings + the user body. The cursor advance
    // (and the elem-index bump) live in the for's INCREMENT, not here, so `continue`
    // runs them (continue -> the for's advance block), mirroring genContainerFor's
    // pushLoop(end, advance). A while would skip the advance on continue -> infinite loop.
    std::vector<std::unique_ptr<Node>> loopBody;
    if (isKeyValue && fe.hasIndex) {
        // KeyT <elem> = key(iter);  ValueT <idx> = value(iter);  (indexName = value)
        loopBody.push_back(Node::makeVarDecl(keyMatch.info->returnType(), fe.elementName,
            false, call1(sym::ID_KEY, iterRecv(keyMatch))));
        loopBody.push_back(Node::makeVarDecl(valueMatch.info->returnType(), fe.indexName,
            false, call1(sym::ID_VALUE, iterRecv(valueMatch))));
    } else if (isKeyValue) {
        // Single binding over a kv container: Iter* <elem> = &iter; (UFCS .key/.value).
        loopBody.push_back(Node::makeVarDecl(iterPtrType, fe.elementName, false,
            Node::makeUnary(sym::OP_AMPERSAND, iterId())));
    } else {
        // Set: ElemT <elem> = elem(iter);
        loopBody.push_back(Node::makeVarDecl(elemMatch.info->returnType(), fe.elementName,
            false, call1(sym::ID_ELEM, iterRecv(elemMatch))));
    }
    loopBody.push_back(std::move(fe.body));

    // for (<iterType> __foreach_iter = begin(<src>); __foreach_iter != __foreach_end;
    //      advance(&__foreach_iter) [+ ++<idx>]) { loopBody }
    auto init = Node::makeVarDecl(iterType, ISYM("__foreach_iter"), false,
        call1(sym::ID_BEGIN, std::move(srcBegin)));
    auto cond = Node::makeBinary(sym::OP_NE, iterId(),
        Node::makeIdentifier(ISYM("__foreach_end")));
    std::unique_ptr<Node> incr = foreachIncrement(Node::makeExprStmt(
        call1(sym::ID_ADVANCE, Node::makeUnary(sym::OP_AMPERSAND, iterId()))),
        fe.hasIndex && !isKeyValue, fe.indexName);
    stmts.push_back(Node::makeForStmt(std::move(init), std::move(cond), std::move(incr),
        Node::makeBlock(std::move(loopBody))));
    stmts.back()->forStmt.label = fe.label;   // `name: for xs : x` stays the named loop

    auto desugared = Node::makeBlock(std::move(stmts));
    checkStmt(*desugared);
    stmtReplacement_ = std::move(desugared);
}

// for-each over a type with only begin()/end() overloads: record the resolved callables for
// IRGen's genContainerFor; the caller owns the loop scope and loopDepth.
void TypeChecker::checkForEachBeginEndFallback(Node& stmt, TypeInfo::ConstPointer sourceType) {
    auto& forEach = stmt.forEachStmt;
    // Fallback: check if the type has begin()/end() overloads (std container structs)
    auto beginMatch = findBestOverloadChecked(sym::ID_BEGIN, {sourceType}, "iterator function", stmt);
    auto endMatch = findBestOverloadChecked(sym::ID_END, {sourceType}, "iterator function", stmt);

    if (!(beginMatch && endMatch)) {
        diag.error(Strng("for-each loop requires an iterable or generator type, got '") + sourceType->name.c_str() + "'", stmt.getLocation(), "");
        return;
    }
    // Determine iterator type from begin() return type
    auto iterType = beginMatch.info->returnType();
    if (!iterType) {
        diag.error(Strng("begin() for type '") + sourceType->name.c_str() + "' returns void", stmt.getLocation(), "");
        return;
    }

    auto iterPtrType = callables.types().registerPointer(iterType);
    auto advMatch = findBestOverloadChecked(sym::ID_ADVANCE, {iterPtrType}, "iterator function", stmt);
    // POINTER RECEIVER FIRST here too. This path does NOT desugar -- it stores the
    // resolved callables and IRGen's genContainerFor builds the calls -- so the form
    // recorded here is the form that side must pass; `iterAccessorTakesPointer` is how
    // it reads it back off the same CallableInfo.
    auto neqMatch = [&]() -> CallableInfo* {
        std::vector<CallableInfo*> a;
        auto* m = tryResolveOperator(sym::OP_NE, Fixity::INFIX, {iterPtrType, iterPtrType}, false,
                                     visibleHere(), &a);
        if (!m) m = tryResolveOperator(sym::OP_NE, Fixity::INFIX, {iterType, iterType}, false,
                                       visibleHere(), &a);
        if (!a.empty()) reportAmbiguousOverload("operator", sym::OP_NE, a, stmt);
        return m;
    }();
    auto keyMatch = resolveIterAccessor(sym::ID_KEY, iterPtrType, iterType, stmt);
    auto valueMatch = resolveIterAccessor(sym::ID_VALUE, iterPtrType, iterType, stmt);
    auto elemMatch = resolveIterAccessor(sym::ID_ELEM, iterPtrType, iterType, stmt);

    if (keyMatch && valueMatch) {
        // Key-value container iteration (umap, omap)
        forEach.iteratorType = iterType;
        forEach.iterBegin = beginMatch.info;
        forEach.iterEnd = endMatch.info;
        forEach.iterAdvance = advMatch ? advMatch.info : nullptr;
        forEach.iterNeq = neqMatch;
        forEach.iterAccess = keyMatch.info;
        forEach.iterValue = valueMatch.info;

        if (forEach.hasIndex) {
            declare(forEach.elementName, keyMatch.info->returnType());
            declare(forEach.indexName, valueMatch.info->returnType());
        } else {
            // SINGLE binding over a kv container binds the CURSOR, exactly as the
            // desugaring path above does, so `key(e)` / `value(e)` work by UFCS. Refusing
            // it HERE would make one protocol behave two ways: `[key(e) for m: e]` would
            // compile or not depending on whether an earlier loop had already given `m`'s
            // type its iterator, i.e. on statement ORDER. A comprehension is a macro
            // emitting `for ... { }` text (comprehension.phorm), so it lands wherever that
            // text lands, and it is the shape that hits this most.
            declare(forEach.elementName, iterPtrType);
        }

        checkLoopBody(*forEach.body, forEach.label);
    }
    else if (elemMatch) {
        // Set-like container iteration (uset, oset)
        forEach.iteratorType = iterType;
        forEach.iterBegin = beginMatch.info;
        forEach.iterEnd = endMatch.info;
        forEach.iterAdvance = advMatch ? advMatch.info : nullptr;
        forEach.iterNeq = neqMatch;
        forEach.iterAccess = elemMatch.info;

        declare(forEach.elementName, elemMatch.info->returnType());

        if (forEach.hasIndex) {
            declare(forEach.indexName, callables.types().builtins().t_size_t);
        }

        checkLoopBody(*forEach.body, forEach.label);
    }
    else {
        diag.error(Strng("Type '") + sourceType->name.c_str() + "' has begin()/end() but its iterator lacks elem() or key()/value() access functions", stmt.getLocation(), "");
    }
}

// Expressions
TypeInfo::ConstPointer TypeChecker::checkExpr(Node& expr, TypeInfo::ConstPointer expectedType) {
    PROFILE("TypeChecker::checkExpr");
    compile_timing::bumpBodyCounter(compile_timing::BodyCounter::CheckExpr);

    // RECURSION GUARD. Deep expressions would otherwise exhaust the stack and
    // die with no diagnostic at all -- a raw 0xC0000005 that the crash reporter
    // cannot even report, because reporting needs stack it no longer has.
    // Report it instead. checkExpr is the single dispatch point every expression
    // recursion passes through, so guarding here covers all of them.
    //
    // Measured in BYTES REMAINING, not depth. Capacity is ~193 nested calls in
    // Release but ~55 under ASan, and conphorm.exe links a 16 MiB stack against
    // phorm.exe's 1 MiB, so no single depth constant is right in more than one
    // config -- which is exactly how clang's own depth guard ends up not firing.
    // Headroom adapts to all of it: fatter frames spend the budget faster.
    //
    // The reserve has to cover reporting AND unwinding out through every frame
    // below, so it is generous relative to the ~5 KB one checkExprCall level
    // costs. `phorm_stack_headroom` answers SIZE_MAX where the platform cannot
    // report its bounds, making this a no-op rather than a false positive.
    constexpr size_t kStackReserveBytes = 256u * 1024u;
    if (phorm_stack_headroom() < kStackReserveBytes) [[unlikely]] {
        diag.error("expression nesting too deep -- the compiler ran out of stack "
                   "checking this expression; simplify it or split it into "
                   "statements", expr.getLocation(), "");
        return nullptr;
    }

    // DISPATCH ONLY. Every body that owns locals lives in its own noinline
    // function (declared in type_checker.h, which carries the full reasoning).
    // checkExpr is recursive, so this frame is paid once per level of
    // expression nesting: anything landing here is multiplied by the deepest
    // expression the compiler can accept before it runs out of stack.
    switch (expr.kind) {
    case NodeKind::LITERAL:           return checkExprLiteral(expr, expectedType);
    case NodeKind::STRING_LITERAL:    return callables.types().builtins().t_char_ptr;
    case NodeKind::CHAR_LITERAL:      return callables.types().builtins().t_char;
    case NodeKind::QUOTE_EXPR:        return checkExprQuote(expr, expectedType);
    case NodeKind::GRAFT_DIRECTIVE:   return checkExprGraftDirective(expr, expectedType);
    case NodeKind::CAST_EXPR:         return checkExprCast(expr, expectedType);
    case NodeKind::NULL_LITERAL:      return checkExprNullLiteral(expr, expectedType);
    case NodeKind::IDENTIFIER:        return checkExprIdentifier(expr, expectedType);
    case NodeKind::BINARY:            return checkExprBinary(expr, expectedType);
    case NodeKind::LAMBDA:            return checkExprLambda(expr, expectedType);
    case NodeKind::CLOSURE:           return checkExprClosure(expr, expectedType);
    case NodeKind::COROUTINE_LITERAL: return checkExprCoroutineLiteral(expr, expectedType);
    case NodeKind::CALL:              return checkExprCall(expr, expectedType);
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:    return checkExprIncDec(expr, expectedType);
    case NodeKind::INDEX:             return checkExprIndex(expr, expectedType);
    case NodeKind::MEMBER_ACCESS:     return checkExprMemberAccessNode(expr, expectedType);
    case NodeKind::UNARY:             return checkExprUnary(expr, expectedType);
    case NodeKind::BUFFER_LITERAL:    return checkExprBufferLiteral(expr, expectedType);
    case NodeKind::STRUCT_LITERAL:    return checkExprStructLiteral(expr, expectedType);
    case NodeKind::ENUM_VARIANT_EXPR: return checkExprEnumVariant(expr, expectedType);
    case NodeKind::BLOCK_EXPR:        return checkBlockExpr(expr, expectedType);
    case NodeKind::RUN_EXPR:          return checkExprRun(expr, expectedType);
    case NodeKind::IF_EXPR:           return checkIfExpr(expr, expectedType);
    case NodeKind::SPAWN_EXPR:        return checkExprSpawn(expr, expectedType);
    case NodeKind::SELF_EXPR:         return checkExprSelf(expr, expectedType);
    case NodeKind::MOVE_EXPR:         return checkExprMove(expr, expectedType);

    case NodeKind::ERROR_NODE:
        // Parse-time placeholder -- already reported. Return nullptr so the
        // surrounding expression treats its operand as type-less and emits
        // its own cascading errors sparingly.
        return nullptr;

    default:
        diag.error("Unknown expression type", expr.getLocation(), "");
        return nullptr;
    }
}

TypeInfo::ConstPointer TypeChecker::checkExprLiteral(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Context-sensitive numeric literal typing. Phorm treats integer
    // and floating-point literals as size-polymorphic within their
    // own family: an integer literal adapts to any integral expected
    // type (`int x = 5;`, `size_t y = 5;`, `i16 z = 3;`); a float
    // literal adapts to any floating expected type (`f32 y = 3.14;`).
    // Cross-family adaptation is one-way only: an integer literal
    // adapts to a floating expected type (`double d = 1;`) because
    // every int value is representable as a float; the reverse
    // (`int x = 1.5;`) is a real narrowing conversion that drops
    // the fractional part and must be made explicit by the caller.
    if (expectedType && types.isNumeric(expectedType) && types.isNumeric(expr.literal.type)) {
        bool litIsFloat = types.isFloatingPoint(expr.literal.type);
        bool expIsInt   = types.isIntegral(expectedType);
        if (litIsFloat && expIsInt) {
            // Disallowed: silent float-literal → int narrowing.
            // Fall through to return the literal's native type;
            // the caller's type-compat check produces the diagnostic.
            return expr.literal.type;
        }
        // Integer literal -> integral expected type: the VALUE must fit.
        // With magnitude typing (parser: {int, i64, u64} by C's rule) a
        // big literal arrives i64/u64-typed; blindly stamping a narrower
        // expected type would silently truncate it right back. C errors on
        // brace-init narrowing;
        // Phorm errors here across the board.
        //
        // The slack for signed targets (see intLiteralFits) admits the
        // negated boundary value; the unnegated `i8 x = 128;` slips
        // through as the two's-complement bit pattern, same as C's
        // warning-only treatment of that corner.
        if (!litIsFloat && expIsInt) {
            const unsigned bits = expectedType->size
                ? static_cast<unsigned>(expectedType->size) * 8 : 64;
            if (!intLiteralFits(expr.literal.value.c_str(), bits,
                                types.isSigned(expectedType))) {
                diag.error(Strng("integer literal ") +
                           Strng(expr.literal.value.c_str()) +
                           Strng(" does not fit type ") +
                           Strng(expectedType->name.c_str()),
                           expr.getLocation(), "");
                return nullptr;
            }
        }
        // Into a floating type: within its range (floatLiteralFits).
        if (!expIsInt && !floatLiteralFits(expr.literal.value.c_str(), expectedType->size)) {
            diag.error(Strng(litIsFloat ? "floating-point literal " : "integer literal ") +
                           Strng(expr.literal.value.c_str()) + Strng(" does not fit type ") +
                           Strng(expectedType->name.c_str()),
                       expr.getLocation(), "");
            return nullptr;
        }
        expr.literal.type = expectedType;
        return expectedType;
    }
    return expr.literal.type;
}

// Macro kernel: `quote { ... }`.
TypeInfo::ConstPointer TypeChecker::checkExprQuote(Node& expr,
                            [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    if (!expr.quoteExpr.body) {
        diag.error("quote: empty body", expr.getLocation(), "");
        return nullptr;
    }
    // Gate on whether collection HAS RUN, not on whether the node carries
    // an inferred type. Those are different questions, and the second one
    // answers wrong wherever an already-checked body is revisited without
    // its types: a pmod round-trip restores neither inferredType nor the
    // fills, so an inferredType gate would let collectSplices re-harvest a
    // body whose operands it had already moved out, pushing nulls into
    // fillExprs for IRGen's lift loop to dereference.
    if (!expr.quoteExpr.splicesCollected) {
        // Walk the body in place: collectSplices moves each splice's
        // inner expression into `fillExprs` and stamps the in-place
        // SPLICE_EXPR with `slot >= 0`. The body itself becomes the
        // hole-marked template that IRGen registers in the active
        // SyntaxArena at each emit (per-compile arena; no
        // cross-compile stamping). The splice walk is destructive:
        // running it twice would yield empty fillExprs the second
        // time.
        std::vector<std::unique_ptr<Node>> fills;
        std::vector<bool> isList;
        std::vector<SpliceMode> modes;
        collectSplices(*expr.quoteExpr.body, fills, isList, modes);

        // List splices: rewrite fills[k] from `xs` to a CALL of the
        // `__syn_list_lit(begin(xs), len(xs))` shape, so the rest of
        // the pipeline sees a Syntax-typed fill and the IRGen lift
        // path can pass it through unchanged. begin() / len() are the
        // public Array<T> accessors — the compiler doesn't poke into
        // Array<T>'s layout; type-check resolves them like any other
        // user code would.
        for (size_t k = 0; k < fills.size(); ++k) {
            if (!isList[k] || !fills[k]) continue;
            auto inner = std::move(fills[k]);
            auto innerForBegin = inner->clone();
            auto innerForLen   = inner->clone();
            std::vector<std::unique_ptr<Node>> beginArgs;
            beginArgs.push_back(std::move(innerForBegin));
            auto beginCall = Node::makeCall(
                Node::makeIdentifier(ISYM("begin")), std::move(beginArgs));
            beginCall->line = inner->line;
            beginCall->column = inner->column;
            std::vector<std::unique_ptr<Node>> lenArgs;
            lenArgs.push_back(std::move(innerForLen));
            auto lenCall = Node::makeCall(
                Node::makeIdentifier(ISYM("len")), std::move(lenArgs));
            lenCall->line = inner->line;
            lenCall->column = inner->column;
            std::vector<std::unique_ptr<Node>> listLitArgs;
            listLitArgs.push_back(std::move(beginCall));
            listLitArgs.push_back(std::move(lenCall));
            // Identity (`$@xs`) → __syn_list_lit (expects Syntax[]).
            // ParseStmt (`#@xs`) → __syn_str_list_lit (expects
            // char*[]; each element lifted to STRING_LITERAL, then
            // parse_stmt'd at apply time via resolveSpliceFill on
            // the SPLICE_LIST_EXPR's mode).
            ISymbol litName = (modes[k] == SpliceMode::ParseStmt)
                ? ISYM("__syn_str_list_lit")
                : ISYM("__syn_list_lit");
            auto listLitCall = Node::makeCall(
                Node::makeIdentifier(litName),
                std::move(listLitArgs));
            listLitCall->line = inner->line;
            listLitCall->column = inner->column;
            fills[k] = std::move(listLitCall);
        }

        // Type-check each fill at the quote site — its identifiers
        // resolve in the macro-author's scope (the current function /
        // block).
        for (auto& f : fills) {
            if (f) checkExpr(*f, nullptr);
        }
        expr.quoteExpr.fillExprs    = std::move(fills);
        expr.quoteExpr.isListSplice = std::move(isList);
        expr.quoteExpr.modes        = std::move(modes);
        expr.quoteExpr.splicesCollected = true;
    }
    auto syntaxType = callables.types().builtins().t_syntax;
    expr.quoteExpr.inferredType = syntaxType;
    return syntaxType;
}

TypeInfo::ConstPointer TypeChecker::checkExprGraftDirective(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Structural splice. The operand is any Syntax-typed expression
    // (a direct `quote { … }`, a function call returning Syntax, a
    // chain of those). It's comptime-evaluated to produce a
    // SyntaxArena handle; we then clone the arena entry and splice
    // the resulting AST in place.
    //
    // Pure-lift semantics for `$x` (uniform across operand shapes):
    // a splice's inner expression is evaluated at QUOTE-EVAL TIME
    // and its value is lifted to a literal Syntax. For an inline
    // `#graft quote { $n * 10 }`, "quote-eval time" is the comptime
    // evaluator's run of `{ return quote{…}; }` — which sees ONLY
    // the prefix + the operand, not the surrounding function's
    // locals. So `$n` where `n` is a runtime local in the
    // surrounding scope fails (the comptime IRGen can't resolve
    // `n`). For a free-variable reference that resolves in the
    // SPLICE-SITE scope (the more common "splice this name in
    // verbatim" pattern), write `n` without `$`.
    auto& g = expr.graftDirective;
    if (g.resolvedExpr) {
        return checkExpr(*g.resolvedExpr, expectedType);  // idempotent
    }
    if (!g.sourceExpr) {
        diag.error("#graft: missing operand", expr.getLocation(), "");
        return nullptr;
    }
    if (!checkSyntaxOperand(*g.sourceExpr, kGraftRefusal, g.sourceExpr->getLocation())) return nullptr;
    if (!currentProgram_) {
        diag.error("#graft: comptime-eval needs a current program "
                   "(internal compiler error)",
                   expr.getLocation(), "");
        return nullptr;
    }
    size_t prefixEnd = currentTopLevelIndex_;
    auto handleOpt = evaluateSyntaxOperand(*g.sourceExpr, *currentProgram_, prefixEnd, expectedType,
                                           expr.getLocation());
    if (prefixEnd != currentTopLevelIndex_) {
        currentTopLevelIndex_ = prefixEnd;
    }
    if (!handleOpt) return nullptr;
    if (kMacroDebug) {
        const SyntaxArena::Entry* e = syntaxArena_.entry(*handleOpt);
        MACRO_LOG("graft handle=%d arenaSize=%zu inRange=%d isList=%d node=%p tc=%p arena=%p",
                  *handleOpt, syntaxArena_.size(),
                  (int)(*handleOpt >= 0 && *handleOpt < (int)syntaxArena_.size()),
                  e ? (int)e->isList : -1, e ? (void*)e->node.get() : nullptr,
                  (void*)this, (void*)&syntaxArena_);
    }
    g.resolvedExpr = syntaxArena_.cloneTemplate(*handleOpt);
    if (!g.resolvedExpr) {
        diag.error("#graft: invalid Syntax handle returned by comptime eval",
                   g.sourceExpr->getLocation(), "");
        return nullptr;
    }
    // What the handler built has no position of its own: it is located at this use.
    g.resolvedExpr->locateUnlocated(expr.getLocation());
    return checkExpr(*g.resolvedExpr, expectedType);
}

// The alias class a pointer cast's pointee falls in: FP, integer-or-pointer, or Other
// (a byte type, which may view any object, an aggregate, or anything else).
ScalarAliasClass TypeChecker::scalarAliasClass(TypeInfo::ConstPointer t) {
    if (!t) return ScalarAliasClass::Other;
    if (t->isConst() && t->base) t = t->base;
    if (types.isFloatingPoint(t)) return ScalarAliasClass::Fp;
    if (t->isPointer()) return ScalarAliasClass::IntOrPointer;
    if (types.isIntegral(t) && t->size > 1) return ScalarAliasClass::IntOrPointer;
    return ScalarAliasClass::Other;
}

// The pointer a const pointer VALUE holds: `T* const` (a field read through a const
// struct) is a `T*` -- const is shallow, so the copy is a new pointer to the same,
// still writable, pointee. Anything else is returned as it is.
TypeInfo::ConstPointer TypeChecker::pointerValueOf(TypeInfo::ConstPointer t) {
    if (!t || !t->isConst() || !t->base || t->base->kind != TypeInfo::Kind::POINTER) return t;
    return t->base;
}

// The type a pointer cast from `from` to `to` yields: `to`, with const put back on every
// pointee level that `from` only reads. A cast changes what the bytes are viewed as,
// never whether they may be written. Const is shallow, so each level keeps its own.
TypeInfo::ConstPointer TypeChecker::keepPointeeConst(TypeInfo::ConstPointer from,
                                                     TypeInfo::ConstPointer to) {
    from = pointerValueOf(from);
    if (!from->isPointer() || !to->isPointer() || !from->base || !to->base) return to;
    auto kept = keepPointeeConst(TypeRegistry::withoutConst(from->base),
                                 TypeRegistry::withoutConst(to->base));
    if (from->base->isConst() || to->base->isConst()) kept = types.registerConst(kept);
    return kept == to->base ? to : types.registerPointer(kept);
}

// A container-for's BINDING (`for r : v`) is a cursor that reads as its element wherever a
// value is wanted (`row += v`), so converting it converts the ELEMENT: `i64(v)` widens the
// int, `bit_cast<u64>(v)` reads the double's bits. Left at the cursor's type, a conversion takes
// it for POINTER -> INTEGER and reads the element's ADDRESS as the number. A real pointer
// variable is untouched.
TypeInfo::ConstPointer TypeChecker::readBindingElement(Node& operand, TypeInfo::ConstPointer type) {
    if (operand.kind != NodeKind::IDENTIFIER || !type->isPointer() || !type->pointee() ||
        !isForEachBinding(operand.identifier.name)) return type;
    setInferredType(operand, type->pointee());
    return type->pointee();
}

// The built-in `bit_cast<T>(v)`: v's bits as a T (TypeRegistry::isBitCast has the pairs).
TypeInfo::ConstPointer TypeChecker::checkBitCast(Node& expr,
                                                 const std::vector<TypeInfo::ConstPointer>& argTypes) {
    if (!CallableRegistry::isBitCastCall(expr)) {
        diag.error("bit_cast takes the type to read the bits as and one value: bit_cast<T>(v)",
                   expr.getLocation(), "");
        return nullptr;
    }
    const TypeInfo::ConstPointer to = expr.call.callee->identifier.explicitTypeArgs[0]->unwrap();
    if (!argTypes[0]) return nullptr;
    const TypeInfo::ConstPointer from = readBindingElement(*expr.call.args[0], argTypes[0]);
    if (!types.isBitCast(from, to)) {
        diag.error(Strng("bit_cast: '") + from->name.c_str() + "' " +
                       (to->isPointer()
                            ? Strng("does not become a pointer")
                            : Strng("has no bits to read as '") + to->name.c_str() + "'") +
                       ". It converts a double and a 64-bit integer, or a float and a 32-bit one, "
                       "either way, and a pointer to a 64-bit integer, never back (an integer has "
                       "no provenance)",
                   expr.getLocation(), "");
        return nullptr;
    }
    setInferredType(expr, to);
    return to;
}

TypeInfo::ConstPointer TypeChecker::checkExprCast(Node& expr,
                           [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    auto& cast = expr.castExpr;
    // Pass target type only for direct literals — avoids changing types of
    // sub-expressions in binary ops (e.g., double(x >> 11) would make 11 a double)
    auto castContext = (cast.operand->kind == NodeKind::LITERAL) ? cast.targetType : nullptr;
    // An explicit narrowing cast is the sanctioned truncation request:
    // `u8(1001)` means "low byte of 1001". When the literal's value
    // does not fit the integral target, drop the adaptation context so
    // the literal keeps its magnitude type and the cast itself performs
    // the truncation — the fits-check guards IMPLICIT adaptation only.
    if (castContext && types.isIntegral(castContext) &&
        types.isNumeric(cast.operand->literal.type) &&
        !types.isFloatingPoint(cast.operand->literal.type)) {
        const unsigned bits = castContext->size
            ? static_cast<unsigned>(castContext->size) * 8 : 64;
        if (!intLiteralFits(cast.operand->literal.value.c_str(), bits,
                            types.isSigned(castContext))) {
            castContext = nullptr;
        }
    }
    auto operandType = checkExpr(*cast.operand, castContext);

    if (!operandType) {
        return nullptr;
    }
    if (!cast.targetType->isPointer() && !cast.targetType->isFunctionPtr())
        operandType = readBindingElement(*cast.operand, operandType);
    warnIdentityConversion(expr, operandType);

    // Allow casts between numeric types
    if (types.isNumeric(operandType) && types.isNumeric(cast.targetType)) {
        return cast.targetType;
    }

    // A PAYLOAD-LESS enum to an integer: its value IS its tag ("simple enums define named
    // integer constants", ch03), held in the tag type. A payload enum's `.tag` already
    // reads as that integer; this is the payload-less enum's way to the number, its value
    // and tag being one.
    if (operandType->isEnum() && !operandType->hasPayload() && types.isIntegral(cast.targetType)) {
        return cast.targetType;
    }

    // Allow pointer-to-pointer casts -- except one that reinterprets a float as an
    // integer or pointer, or the reverse: the alias rule assumes those never overlap
    // so the read through it is undefined. A byte pointee
    // (u8, i8, char, bool) may view anything, as in C. The result keeps the operand's
    // const (keepPointeeConst): `u64*(p)` reads a `const char* p` as a `const u64*`.
    if (operandType->isPointer() && cast.targetType->isPointer()) {
        const ScalarAliasClass from = scalarAliasClass(operandType->unwrap()->base);
        const ScalarAliasClass to = scalarAliasClass(cast.targetType->base);
        if (from != ScalarAliasClass::Other && to != ScalarAliasClass::Other && from != to) {
            diag.error(Strng("Cast from '") + operandType->name.c_str() + "' to '" +
                       cast.targetType->name.c_str() +
                       "' reinterprets a float as an integer (or the reverse) through memory, "
                       "which is undefined; use bit_cast<T>(v)",
                       expr.getLocation(), "");
            return nullptr;
        }
        return keepPointeeConst(operandType, cast.targetType);
    }

    // ADDRESS -> FOREIGN FUNCTION POINTER. `u8*` only, and it REGISTERS rather
    // than reinterprets.
    //
    // A `function_ptr` holds a funcId into the callable registry, not a machine
    // address, so reinterpreting the bits is exactly wrong. What `F(addr)` does
    // instead is bind `addr` to a dispatch slot reserved for this cast site and
    // evaluate to that slot's funcId, which is an ordinary `function_ptr` value
    // every existing call site already knows how to dispatch. IRGen::genCast
    // does the binding.
    //
    // `u8*` is required rather than any pointer because this is Phorm's `void*`
    // and is what a symbol lookup hands back. Allowing `int*` here would let a
    // typed data pointer become callable, which is the provenance hole the
    // integer-to-pointer rule below refuses for the same reason.
    if (operandType == types.registerPointer(types.builtins().t_u8) &&
        cast.targetType->isFunctionPtr()) {
        return cast.targetType;
    }

    // The REVERSE stays refused. A funcId genuinely is not an address, so there
    // is nothing to hand a C API that expects a callback; that needs a real
    // emitted thunk (`c_callback`), not a cast.
    if (operandType->isFunctionPtr() && cast.targetType->isPointer()) {
        diag.error(Strng("Cannot cast '") + operandType->name.c_str() +
                       "' to '" + cast.targetType->name.c_str() +
                       "': a function_ptr holds a dispatch id, not an address, "
                       "so there is nothing to reinterpret. Handing a Phorm "
                       "function to a C API needs a generated thunk.",
                   expr.getLocation(), "");
        return nullptr;
    }

    // POINTER -> INTEGER is refused (Marc, 2026-12-09). A numeric cast reads as a conversion
    // of a value, and of a pointer it silently gave the ADDRESS: `size_t(key(it))` summed
    // addresses into a checksum where the key was meant. What an address is needed for has
    // its own spelling: `p %@ n` for alignment, `q -@ p` for the distance between two
    // pointers, and `bit_cast<size_t>(p)` where the number itself is the point --
    // handing a pointer to C as an integer, hashing by identity, tagging.
    //
    // The REVERSE is refused too, and stays so: int -> pointer fabricates a pointer with no
    // provenance, which defeats escape analysis and the runtime's provenance tracking (Rust's
    // strict provenance draws the same line). bit_cast has no reverse for the same reason.
    if (operandType->isPointer() && types.isIntegral(cast.targetType)) {
        diag.error(Strng("Cannot cast '") + operandType->name.c_str() + "' to '" +
                       cast.targetType->name.c_str() +
                       "': a pointer does not convert to a number. For the value it points to "
                       "write '" + cast.targetType->name.c_str() + "(*p)'; for its alignment "
                       "'p %@ n'; for the distance between two pointers 'q -@ p'; for its "
                       "address as a number 'bit_cast<" + cast.targetType->name.c_str() +
                       ">(p)'",
                   expr.getLocation(), "");
        return nullptr;
    }

    // INTEGER -> POINTER is intentionally NOT allowed; name that rather
    // than falling through to the generic message, so the asymmetry reads
    // as a decision instead of an oversight.
    //
    // The message points at pointer arithmetic because that is the
    // provenance-PRESERVING way to reach a computed address, and it covers
    // most of what people reach for this cast to do. `base +@ n` derives
    // from a pointer the compiler can still see; a fabricated integer
    // derives from nothing.
    if (types.isIntegral(operandType) && cast.targetType->isPointer()) {
        diag.error(Strng("Cannot cast '") + operandType->name.c_str() +
                       "' to '" + cast.targetType->name.c_str() +
                       "': integer-to-pointer is not allowed, because an "
                       "address with no provenance defeats escape analysis. "
                       "If you want an offset from a pointer you already "
                       "have, use pointer arithmetic ('base +@ n', which is "
                       "element-scaled) and cast the result with "
                       "'" + cast.targetType->name.c_str() + "(base +@ n)'. "
                       "Pointer-to-integer (e.g. 'size_t(p)') is allowed.",
                   expr.getLocation(), "");
        return nullptr;
    }

    diag.error(Strng("Cannot cast '") + operandType->name.c_str() + "' to '" + cast.targetType->name.c_str() + "'", expr.getLocation(), "");
    return nullptr;
}

TypeInfo::ConstPointer TypeChecker::checkExprNullLiteral(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Use expectedType if provided and it's a pointer-shaped
    // type. function_ptr / lambda / closure all hold a single
    // pointer-sized value at runtime so taking on `null` for
    // comparison-against-unset is the natural semantics.
    TypeInfo::ConstPointer nullType;
    if (expectedType && (expectedType->isPointer() || expectedType->isCallable())) {
        nullType = expectedType;
    }
    else {
        // Otherwise default to void*
        nullType = callables.types().registerPointer(callables.types().builtins().t_void);
    }
    // Store the type in the AST node for IR generation
    expr.nullLiteral.type = nullType;
    return nullType;
}

TypeInfo::ConstPointer TypeChecker::checkExprIdentifier(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Track what we resolve to so a single recordResolution call at the
    // end of this case emits exactly one record for this node. `resKind`
    // stays None if nothing resolved.
    ResolutionKind resKind = ResolutionKind::None;
    ISymbol         resModule;
    const CallableInfo* resCallable = nullptr;

    // Handle explicit type args: name<Type1, Type2> as value expression
    if (!expr.identifier.explicitTypeArgs.empty()) {
        auto match = specializeGenericExplicit(expr.identifier.name, expr.identifier.explicitTypeArgs,
                                               scopeOfName(expr.identifier, ISymbol()));
        if (match) {
            auto funcPtrType = callables.types().registerFunctionPointer(match.info->signature);
            expr.identifier.inferredType = funcPtrType;
            expr.identifier.isFunctionRef = true;
            expr.identifier.resolvedFunction = match.info;
            recordFunctionRefDemand(match.info);  // address-take needs a body
            setInferredType(expr, funcPtrType);
            if (resolutionOut_) {
                recordResolution(resolutionOut_, expr, ResolutionKind::Function,
                                 match.info ? match.info->module : ISymbol(),
                                 funcPtrType ? funcPtrType->name : ISymbol());
            }
            return funcPtrType;
        }
        diag.error(Strng("Cannot specialize '") + expr.identifier.name.c_str() + "' with given type arguments",
                   expr.getLocation(), "");
        return nullptr;
    }

    // Check callable registry for function pointer resolution.
    // This must happen before lookup() to avoid spurious "Undefined variable"
    // Variable lookup (no error — we may resolve via callable registry below)
    ISymbol lookupName = expr.identifier.name;
    if (!expr.identifier.module.empty()) {
        Strng q = Strng(expr.identifier.module.c_str()) + "." + expr.identifier.name.c_str();
        lookupName = ISymbol::intern(q.c_str());
    }
    // Honor an already-resolved function reference. `isFunctionRef` +
    // `inferredType` round-trip through ast_ser_des, so when a module's
    // global-init AST is re-checked in an IMPORTING context (the
    // module-global re-check in loadModule drives generic
    // specialization), the module's INTERNAL functions are not visible
    // here — re-resolving would throw a spurious "Undefined variable".
    // The serialized resolution is authoritative; trust it. On a fresh
    // compile the flag defaults false, so this is a no-op there.
    if (expr.identifier.isFunctionRef && expr.identifier.inferredType) {
        // The serialized type names the overload; resolve it where the body was written.
        ISymbol mangled = CallableRegistry::mangleFunctionRef(
            expr.identifier.name, expr.identifier.explicitTypeArgs, expr.identifier.inferredType);
        expr.identifier.resolvedFunction = expr.identifier.module.empty()
            ? callables.resolveIn(mangled, visibleHere(), nullptr)
            : callables.get(mangled, expr.identifier.module);
        if (expr.identifier.resolvedFunction) {
            recordFunctionRefDemand(expr.identifier.resolvedFunction);
        } else if (currentModuleName_ != ctx.compileUnit) {
            // A body written in another module, naming a function of it this unit never
            // registered (a private one): qualify it by its owner, and IRGen serves it.
            if (expr.identifier.module.empty()) expr.identifier.module = currentModuleName_;
        } else {
            diag.error(Strng("Function reference '") + expr.identifier.name.c_str() +
                       "' names no function visible in module '" + currentModuleName_.c_str() + "'",
                       expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, expr.identifier.inferredType);
        return expr.identifier.inferredType;
    }

    auto type = lookup(lookupName, nullptr, expr.getLocation());

    // The global scope a transported body keeps holds the UNIT's functions too, which the body's
    // module does not see: such a name is undefined there.
    const CallableInfo* hiddenFunction = nullptr;
    if (type && checksImportedBody() && bindsFunction(lookupName, nullptr) &&
        callables.overloadsIn(expr.identifier.name, visibleHere()).empty()) {
        const auto& all = callables.getOverloads(expr.identifier.name);
        if (!all.empty()) {
            hiddenFunction = all.front();
            type = nullptr;
        }
    }

    if (type && type->isFunctionPtr()) {
        // Variable in scope with function_ptr type — check if it's a function
        // declaration (needs FUNC_ADDR at runtime, not memory load)
        //
        // MATCHED BY SIGNATURE, NOT BY NAME ALONE. A function declaration is `declare`d
        // into scope under its own name, which is why this check exists at all -- but a
        // PARAMETER or local holding a function_ptr is a different binding that merely
        // shares the name, and taking the first same-named overload would let an import win:
        // a `run` parameter would die at RUNTIME with "Function not found: run@u8*" as soon
        // as any module exporting a `run` joined the unit.
        //
        // The scope says which: a binding declared as a function (Scope::functions), or a
        // variable. Comparing types cannot tell -- a parameter of EXACTLY a same-named
        // function's type would be taken for it, so a constructor storing such a parameter
        // into a field would store the function itself, and the call would recurse until the
        // stack ran out. A function binding's overload is then the one whose interned
        // function-pointer type is the binding's.
        std::vector<CallableInfo*> fns;
        CallableInfo* declared = nullptr;
        if (bindsFunction(lookupName, nullptr)) {
            for (auto* ov : callables.overloadsIn(expr.identifier.name, visibleHere()))
                if (ov->kind == CallableInfo::ImplKind::FUNCTION || ov->kind == CallableInfo::ImplKind::EXTERN)
                    fns.push_back(ov);
            for (auto* ov : fns)
                if (types.registerFunctionPointer(ov->signature) == type) { declared = ov; break; }
        }
        // The scope holds ONE binding per name, the last overload declared, so a function
        // with several overloads is chosen here as the registry branch below chooses it: the
        // overload the expected function_ptr names, else only an unambiguous name (a call
        // disambiguates the rest by its arguments). Taking the binding's own overload would
        // make `function_ptr(double) -> int p = f` the float `f` whenever that is declared last.
        if (declared && fns.size() > 1) {
            declared = nullptr;
            if (expectedType && expectedType->isFunctionPtr())
                for (auto* ov : fns)
                    if (types.registerFunctionPointer(ov->signature) == expectedType) { declared = ov; break; }
            type = declared ? expectedType : nullptr;
        }
        if (declared) {
            expr.identifier.isFunctionRef = true;
            expr.identifier.resolvedFunction = declared;
            resCallable = declared;
            recordFunctionRefDemand(declared);  // address-take needs a body
        }
        resKind = expr.identifier.isFunctionRef ? ResolutionKind::Function
                                                 : ResolutionKind::Local;
    }
    else if (type) {
        // In-scope non-function: covers locals, params, globals.
        resKind = ResolutionKind::Local;
        if (currentModuleName_ == unitModule_ && !scopes.empty() && bindingScope(lookupName) == &scopes.front()) {
            auto init = constGlobalInits_.find(lookupName);
            if (init != constGlobalInits_.end()) constGlobalRefs_[&expr] = init->second;
        }
    }
    else if (!type) {
        // Not in variable scope — check callable registry for function
        // pointer resolution (imported module functions, etc.)
        CallableInfo* funcInfo = nullptr;
        std::vector<CallableInfo*> funcOverloads;

        if (expectedType && expectedType->isFunctionPtr()) {
            // Exact match by signature — but only if all types are resolved
            bool allResolved = true;
            for (auto t : expectedType->fields.types) {
                if (!t) { allResolved = false; break; }
            }
            if (allResolved) {
                ISymbol mangledName = CallableRegistry::mangleName(
                    expr.identifier.name, expectedType->fields.types);
                if (expr.identifier.localScoped) {
                    // `.name` — resolve the script-local (NO_MODULE) function only.
                    funcInfo = callables.get(mangledName, sym::NO_MODULE);
                } else if (!expr.identifier.module.empty()) {
                    // `module.name`: that module's function, if it exports it.
                    funcInfo = callables.get(mangledName, expr.identifier.module);
                    if (funcInfo && funcInfo->privateToModule) funcInfo = nullptr;
                } else {
                    std::vector<ISymbol> ambiguousModules;
                    funcInfo = callables.resolveIn(mangledName, visibleHere(), &ambiguousModules);
                    if (!funcInfo && !ambiguousModules.empty()) {
                        std::string msg = "Ambiguous function '" + std::string(expr.identifier.name.c_str())
                            + "' — defined in modules: ";
                        for (size_t i = 0; i < ambiguousModules.size(); i++) {
                            if (i > 0) msg += ", ";
                            msg += ambiguousModules[i].c_str();
                        }
                        msg += ". Qualify with '.name' for the local or a module prefix for an import.";
                        diag.error(Strng(msg.c_str()), expr.getLocation(), "");
                    }
                }
            }
        } else {
            // No function_ptr context — resolve only if unambiguous
            const auto overloads = callables.overloadsIn(expr.identifier.name, visibleHere());
            for (auto* ov : overloads) {
                if (ov->kind == CallableInfo::ImplKind::FUNCTION ||
                    ov->kind == CallableInfo::ImplKind::EXTERN) {
                    if (!expr.identifier.module.empty() &&
                        ov->module != expr.identifier.module) continue;
                    if (expr.identifier.localScoped && !ov->module.empty()) continue;  // `.name` — local only
                    funcOverloads.push_back(ov);
                }
            }
            if (funcOverloads.size() == 1) {
                funcInfo = funcOverloads[0];
            }
        }

        if (funcInfo) {
            type = callables.types().registerFunctionPointer(funcInfo->signature);
            expr.identifier.isFunctionRef = true;
            expr.identifier.resolvedFunction = funcInfo;
            resKind     = ResolutionKind::Function;
            resCallable = funcInfo;
            recordFunctionRefDemand(funcInfo);  // address-take needs a body
        } else if (funcOverloads.empty() && !funcInfo) {
            // Not a variable and not a function — undefined
            if (hiddenFunction) {
                diag.error(Strng("Function '") + lookupName.c_str() + "' is not visible in module '" +
                               currentModuleName_.c_str() + "'",
                    expr.getLocation(),
                    "a generic body sees its own module's imports and the exports of its type arguments' "
                    "modules: define the function in the type's module");
            } else if (expr.identifier.fromUfcs) {
                // The user wrote `obj.name(...)`, which the UFCS rewrite turned
                // into `name(obj, ...)`. Reporting that as an undefined VARIABLE
                // names neither the source text nor the failure: there is no
                // variable in what they wrote, and "declare it first" is advice
                // for a different mistake entirely.
                diag.error(Strng("No member or function '") + lookupName.c_str() +
                    "' for this member call",
                    expr.getLocation(),
                    "`obj.name(args)` resolves EITHER to a callable field `name` "
                    "on obj, OR to a free function `name(obj, args)` (UFCS). "
                    "Neither exists here.");
            } else {
                // A GENERIC function by that name is no undefined variable: its `<...>` did
                // not parse as template arguments, so the parser read a comparison and left
                // the bare name. Say so, rather than advising a declaration that exists.
                bool genericOfThatName = false;
                for (auto* ov : callables.overloadsIn(expr.identifier.name, visibleHere()))
                    if (ov->kind == CallableInfo::ImplKind::GENERIC) genericOfThatName = true;
                if (genericOfThatName)
                    diag.error(Strng("'") + lookupName.c_str() + "' is a generic function, used without "
                               "template arguments",
                        expr.getLocation(),
                        "its `<...>` did not parse as template arguments (a value argument is an "
                        "integer literal or a value parameter); --flag overload-debug says which");
                else
                    diag.error(Strng("Undefined variable '") + lookupName.c_str() + "'",
                        expr.getLocation(), "Did you mean to declare it first?");
            }
        }
        // funcOverloads.size() > 1: ambiguous function name — return nullptr
        // without error. The CALL case may disambiguate via parameter types.
    }
    setInferredType(expr, type);
    if (resolutionOut_ && resKind != ResolutionKind::None) {
        resModule = resCallable ? resCallable->module : ISymbol();
        recordResolution(resolutionOut_, expr, resKind, resModule,
                         type ? type->name : ISymbol());
    }
    return type;
}

// Reduce a LEFT-DEEP binary chain iteratively. `a+b+c+...+z` parses as
// ((a+b)+c)+...  so type-checking it by recursion would nest once per term, and
// each frame is the whole (large) binary body -- an unbounded stack cost that
// lets ordinary source exhaust the stack. Here the spine is collected into a
// heap vector and reduced bottom-up, so the per-node frames are SEQUENTIAL
// rather than nested and a chain of any length costs one.
//
// Why supplying the left operand is order-preserving: a node is on the spine
// only when its left child is a BINARY that is NOT built from literals alone, and
// in that case none of the four operand-checking branches below can treat the
// left specially -- the null-swap branches need a NULL_LITERAL and the
// literal-context path needs a value built from literals (builtFromLiterals). So
// for every spine node the left is checked FIRST and with NO expected type,
// which is exactly what the driver precomputes. The expected type belongs to the
// OUTERMOST node only; inner ones are left children and get none, matching what
// a recursion would give them. A binary whose left is not on the spine (not a
// BINARY, or built from literals: `(2 * 3) - 3` into a u8, `(1.5 + 1.0) + a`)
// takes the ordinary path with hasPreLeft=false, which gives that left its
// literal context.
TypeInfo::ConstPointer TypeChecker::checkExprBinary(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Collect the spine outermost-first. The last entry is the deepest node,
    // whose left child is NOT a binary and is therefore checked normally.
    std::vector<Node*> spine;
    Node* cur = &expr;
    while (cur->binary.left && cur->binary.left->kind == NodeKind::BINARY &&
           !builtFromLiterals(cur->binary.left.get())) {
        spine.push_back(cur);
        cur = cur->binary.left.get();
    }
    spine.push_back(cur);

    // Deepest node first, with no precomputed left and (unless it IS the
    // outermost node) no expected type.
    const bool deepestIsOutermost = (spine.size() == 1);
    TypeInfo::ConstPointer acc = checkExprBinaryNode(
        *spine.back(), deepestIsOutermost ? expectedType : nullptr, nullptr, false);

    // Then outward, each node consuming the accumulated left type.
    for (size_t i = spine.size() - 1; i-- > 0; ) {
        acc = checkExprBinaryNode(*spine[i], (i == 0) ? expectedType : nullptr, acc, true);
    }
    return acc;
}

TypeInfo::ConstPointer TypeChecker::checkExprBinaryNode(Node& expr,
                                                        TypeInfo::ConstPointer expectedType,
                                                        TypeInfo::ConstPointer preLeft,
                                                        bool hasPreLeft) {
    TransportedInlineRecheck _binaryOpRecheck{this, expr.binary.resolvedOp};
    ByValueArgCopyCheck _binaryOpArgCopyCheck{this, expr.binary.resolvedOp,
                                              {expr.binary.left.get(), expr.binary.right.get()}};
    // Detect assignment operators early -- they need different sub-expression handling
    bool isAssignment = sym::isAssignmentOp(expr.binary.lexeme);

    TypeInfo::ConstPointer l, r;
    checkBinaryOperands(expr, expectedType, preLeft, hasPreLeft, isAssignment, l, r);

    // Null check to avoid segfault
    if (!l || !r) {
        // One or both operands failed type checking
        return nullptr;
    }

    if (expr.binary.qualifier.qualified) {
        return checkQualifiedOperator(expr, expr.binary.lexeme, Fixity::INFIX, expr.binary.qualifier,
                                      {l, r}, isAssignment, expr.binary.resolvedOp);
    }

    if (!checkBinaryWidthRules(expr, l, r)) return nullptr;

    // --- Assignment operators (=, +=, -=, etc.) ---
    if (isAssignment) return checkBinaryAssignment(expr, l, r);
    return checkBinaryValueOp(expr, l, r);
}

// Type both operands, in the order that gives a literal or a null the other side's type
// as its context.
void TypeChecker::checkBinaryOperands(Node& expr, TypeInfo::ConstPointer expectedType,
                                      TypeInfo::ConstPointer preLeft, bool hasPreLeft,
                                      bool isAssignment, TypeInfo::ConstPointer& l,
                                      TypeInfo::ConstPointer& r) {
    // Special handling for null in comparisons/assignments
    // Check if either side is a null literal
    bool leftIsNull = expr.binary.left->kind == NodeKind::NULL_LITERAL;
    bool rightIsNull = expr.binary.right->kind == NodeKind::NULL_LITERAL;

    if (leftIsNull && !rightIsNull) {
        // null on left, type it based on right
        r = checkExpr(*expr.binary.right, nullptr);
        l = checkExpr(*expr.binary.left, r);  // Pass right's type as expected
    }
    else if (rightIsNull && !leftIsNull) {
        // null on right, type it based on left
        l = hasPreLeft ? preLeft : checkExpr(*expr.binary.left, nullptr);
        r = checkExpr(*expr.binary.right, l);  // Pass left's type as expected
    }
    else if (isAssignment) {
        // For assignments, pass target type as context for RHS (helps with literal inference)
        l = hasPreLeft ? preLeft : checkExpr(*expr.binary.left, nullptr);
        // Pointer-LHS auto-deref: `=` (and the built-in compound ops)
        // store THROUGH the pointer, so the RHS is checked as a value of
        // the POINTEE, exactly as it would be assigned to one -- `buf +@ i
        // = 7` means `*(buf +@ i) = u8(7)`, and `p = p > dt ? p - dt : 0.0`
        // on a float* types its literal arm float as `v = ...` does.
        // Without this, a literal would stay `int` or `double`, Case 2
        // (`T* = T`) below would not fire, and the store would be refused
        // as narrowing -- while the explicitly-typed form is accepted. A
        // pointer RHS (`p = q`, Case 1) is unaffected: an expected type is
        // context for literals, never a conversion of the RHS. The
        // @-ops are excluded: `=@` rebinds the pointer itself and
        // `+=@`/`-=@` take an element COUNT, so neither wants the
        // pointee as literal context.
        TypeInfo::ConstPointer rhsCtx = l;
        if (l && l->isPointer() && l->base && types.isNumeric(l->base) &&
            !sym::isPointerAssignmentOp(expr.binary.lexeme)) {
            rhsCtx = l->base;
        }
        r = checkExpr(*expr.binary.right, rhsCtx);
    }
    else {
        // Normal case (or both null)
        // Propagate expected type context to literal operands for numeric type inference
        TypeInfo::ConstPointer literalContext = (expectedType && types.isNumeric(expectedType)) ? expectedType : nullptr;
        // Without one, a literal operand takes the other operand's type
        // (literalOperandContext), so that operand is checked first. Arithmetic over literals
        // alone counts as one (builtFromLiterals): `y - (360.0 - 24.0)` as `y - 336.0`.
        const bool leftLit = builtFromLiterals(expr.binary.left.get());
        const bool rightLit = builtFromLiterals(expr.binary.right.get());
        // An INTEGER literal beside an integral operand is that operation's, not the
        // destination's: in `double d = i % 7` the 7 takes i's type, where the expected
        // double would leave `%` with no overload (and make `i + 7` a double sum). Where a result
        // goes does not turn an integer operation floating. Every other literal keeps the
        // expected type: `float b = a * 0.5`, `float f = n * 0.5` (a float literal cannot
        // take an integer's type), `u8 b = a + 1`.
        auto beside = [&](const Node& lit, TypeInfo::ConstPointer other) -> TypeInfo::ConstPointer {
            if (!literalContext) return literalOperandContext(types, lit, other, expr.binary.lexeme);
            const bool intLiteral = isIntegerLiteralish(types, lit);
            const bool intOperand = other && types.isIntegral(other->unwrap());
            if (intLiteral && intOperand && types.isFloatingPoint(literalContext))
                return literalOperandContext(types, lit, other, expr.binary.lexeme);
            return literalContext;
        };

        if (!hasPreLeft && leftLit && !rightLit) {
            r = checkExpr(*expr.binary.right, nullptr);
            l = checkExpr(*expr.binary.left, beside(*expr.binary.left, r));
        } else {
            if (hasPreLeft) {
                // Spine node: the driver already checked this left operand, and it
                // cannot have been the LITERAL case (a BINARY left is not a LITERAL).
                l = preLeft;
            } else if (literalContext && leftLit) {
                l = checkExpr(*expr.binary.left, literalContext);
            } else {
                l = checkExpr(*expr.binary.left, nullptr);
            }

            if (rightLit && !leftLit) {
                r = checkExpr(*expr.binary.right, beside(*expr.binary.right, l));
            } else if (literalContext && rightLit) {
                r = checkExpr(*expr.binary.right, literalContext);
            } else {
                r = checkExpr(*expr.binary.right, nullptr);
            }
        }
    }
}

bool TypeChecker::checkBinaryWidthRules(Node& expr, TypeInfo::ConstPointer l,
                                        TypeInfo::ConstPointer r) {
    // C-aligned shift-width rule: a shift's width is the LEFT operand's
    // type (context does NOT flow in -- `f | (1 << 40)` is an `int` shift
    // no matter what consumes it), and a CONSTANT count outside [0, width)
    // is a compile ERROR (C calls it UB and warns; Phorm rejects it).
    // Runtime counts stay legal and are masked to the operand width at
    // execution, exactly like x86 (count & 31 for 32-bit ops, & 63 for
    // 64-bit). The escape hatch is the same as C's `1ULL << 40`: widen
    // the BASE -- `u64(1) << 40`, or a 64-bit-typed variable. Note
    // `size_t a = 1 << 40;` stays legal: the decl context adapts the
    // size-polymorphic literal to size_t BEFORE this check, making it a
    // 64-bit shift.
    if (types.isIntegral(l) &&
        (expr.binary.lexeme == sym::OP_LSHIFT ||
         expr.binary.lexeme == sym::OP_RSHIFT ||
         expr.binary.lexeme == sym::OP_LSHIFT_ASSIGN ||
         expr.binary.lexeme == sym::OP_RSHIFT_ASSIGN)) {
        if (auto cnt = foldConstInt(*expr.binary.right, types, ConstLeafFn())) {
            const int64_t width = l->size
                ? static_cast<int64_t>(l->size) * 8 : 64;
            if (*cnt < 0 || *cnt >= width) {
                diag.error(Strng("shift count ") +
                           Strng(std::to_string(*cnt).c_str()) +
                           Strng(" out of range for ") +
                           Strng(std::to_string(width).c_str()) +
                           Strng("-bit operand type ") +
                           Strng(l->name.c_str()),
                           expr.getLocation(), "");
                return false;
            }
        }
    }

    // MIXED SIGNEDNESS OF ONE WIDTH: refused, asking for a cast. Every integral converts
    // to another of the same width at one step, so `u32 + int` would tie (u32, u32) with
    // (int, int) and come out int by the tie. A literal operand is not a mix -- it
    // adopts the other operand's type (literalOperandContext) -- nor is a shift (the count's
    // sign does not change the result) or a plain `=` (a conversion, not two operands). Nor
    // is a pair narrower than int: both promote to int without loss (C's rule), so there is
    // one arithmetic and nothing to choose -- `u8 - i8` is 255 - (-1) = 256.
    const ISymbol op = expr.binary.lexeme;
    // Comparisons are not refused: they never had the tie, comparing unsigned-wins as C
    // does ("Operators: a mixed-width integer comparison compares at the promoted type").
    const bool mixable =
        op == sym::OP_PLUS || op == sym::OP_MINUS || op == sym::OP_STAR ||
        op == sym::OP_SLASH || op == sym::OP_PERCENT || op == sym::OP_AMPERSAND ||
        op == sym::OP_PIPE || op == sym::OP_CARET ||
        op == sym::OP_PLUS_ASSIGN || op == sym::OP_MINUS_ASSIGN || op == sym::OP_STAR_ASSIGN ||
        op == sym::OP_SLASH_ASSIGN || op == sym::OP_PERCENT_ASSIGN ||
        op == sym::OP_AND_ASSIGN || op == sym::OP_OR_ASSIGN || op == sym::OP_XOR_ASSIGN;
    TypeInfo::ConstPointer lu = l->unwrap(), ru = r->unwrap();
    auto plainIntegral = [&](TypeInfo::ConstPointer t) {
        return types.isIntegral(t) && t->name != sym::TYPE_CHAR && t->name != sym::TYPE_BOOL;
    };
    // A constant folded from literals alone (`3 + 4`) is a literal for this rule.
    auto literalValued = [&](const Node* n) {
        return isLiteralish(n) || foldConstInt(*n, types, ConstLeafFn()).has_value();
    };
    if (mixable && !literalValued(expr.binary.left.get()) &&
        !literalValued(expr.binary.right.get()) && plainIntegral(lu) && plainIntegral(ru) &&
        lu->size == ru->size && lu->size >= 4 && types.isSigned(lu) != types.isSigned(ru)) {
        diag.error(Strng("`") + op.c_str() + "` on `" + lu->name.c_str() + "` and `" +
                       ru->name.c_str() + "`: one width, different signedness -- cast one "
                       "operand (`" + lu->name.c_str() + "(...)` or `" + ru->name.c_str() +
                       "(...)`) to say which arithmetic is meant",
                   expr.getLocation(), "");
        return false;
    }
    if (mixable) warnRedundantOperandCasts(expr, nullptr);
    return true;
}

// A write through `target` -- an assignment's or a ++ / --'s -- to a const pointee: refused, true.
// `p =@ q`, `p +=@ k` and `++@p` change which value a `const T*` points at and are not one.
bool TypeChecker::refusedWriteThroughConst(TypeInfo::ConstPointer target, const Node& at) {
    if (!target->isPointer() || !target->base || !target->base->isConst()) return false;
    diag.error("Cannot assign to const value (through auto-dereference)", at.getLocation(), "");
    return true;
}

// What the left side of an assignment may not be: const, a const pointee written
// through auto-deref, an enum's tag.
bool TypeChecker::checkAssignmentTarget(Node& expr, TypeInfo::ConstPointer l) {
    // Check for assignment to const variable
    if (l->isConst()) {
        // Name the type: when the target's own declaration is not const, the const came from
        // how the left side was typed (an overload's return, a read through a const value),
        // and the type is what says which.
        diag.error(Strng("Cannot assign to const variable (the target's type is '") +
                       l->name.c_str() + "')",
                   expr.getLocation(), "");
        return false;
    }

    // Check for assignment to const value via auto-deref (e.g., elem = 10 where elem is (const int)*).
    // NOT a rebind: `p =@ q`, `p +=@ k` and `p -=@ k` change which value a `const T*`
    // points at and write none.
    if (!sym::isPointerAssignmentOp(expr.binary.lexeme) && refusedWriteThroughConst(l, expr)) return false;

    // A tag is only ever set by constructing a variant: writing one directly could
    // name no variant, or pair a variant with another variant's payload.
    if (expr.binary.left && enumOfTagAccess(*expr.binary.left)) {
        diag.error("Cannot assign to an enum's '.tag'; assign a whole variant instead",
                   expr.getLocation(), "");
        return false;
    }

    return true;
}

// `p = q` between two pointers, whatever they point to: under the uniform auto-deref rule it
// assigns the value q points at to the value p points at, and p keeps pointing where it did.
// Only `=@` rebinds. The read-through is admitted where IRGen completes it in place
// (TypeRegistry::derefLoadsInPlace: the same pointee, an integer widening, a pointer read as
// a pointer); anything else is refused with the `=@` it most likely meant. Before this the
// rule asked for the same pointee on both sides, so a `u8*` (converting to any `T*`) slipped
// past it and REBOUND silently -- `p = alloc(...)` rebinding while `p = q` copied -- and
// `int* = const int*` was refused although it copies an int.
//
// Every assignment admitted here is warned, so the author decides between `=@` (rebind) and
// `=` (copy the pointee): it catches the realloc-style typo and the handle-pointer typo (a
// handle's value copy is never meaningful) with one rule. A declaration's initializer never
// comes here -- `T* p = e` is a VAR_DECL -- so `T* p = alloc(...)` binds as before.
TypeInfo::ConstPointer TypeChecker::checkAssignBetweenPointers(Node& expr, TypeInfo::ConstPointer l,
                                                               TypeInfo::ConstPointer r) {
    if (expr.binary.right->kind == NodeKind::NULL_LITERAL) {
        diag.error("'=' through a pointer assigns the value it points at, and null points at "
                   "nothing. Use '=@ null' to set the pointer to null.", expr.getLocation(), "");
        return nullptr;
    }
    TypeInfo::ConstPointer target = l->pointee();
    if (!types.derefLoadsInPlace(r, target)) {
        TypeInfo::ConstPointer source = r->pointee();
        if (source && isNarrowing(source, target)) {
            diag.error(Strng("Cannot implicitly narrow '") + source->name.c_str() + "' to '" +
                       target->name.c_str() + "'. Use explicit cast: " + target->name.c_str() +
                       "(value), or '=@' to rebind the pointer", expr.getLocation(), "");
            return nullptr;
        }
        diag.error(Strng("'=' between two pointers assigns the value one points at to the value "
                         "the other points at, and '") + (source ? source->name.c_str() : "?") +
                   "' does not assign to '" + target->name.c_str() +
                   "'. Use '=@' to rebind the pointer.", expr.getLocation(), "");
        return nullptr;
    }
    warn(Strng("Likely typo: '=' against pointer lvalue auto-derefs and copy-assigns the "
               "pointee. Use '=@' if you meant pointer rebind."), expr.getLocation(), "");
    setInferredType(expr, l->base);
    return l->base;
}

// Pointer assignment operators (=@, +=@, -=@) - resolve via CallableRegistry
TypeInfo::ConstPointer TypeChecker::checkPointerAssignmentOp(Node& expr,
                                                             TypeInfo::ConstPointer l,
                                                             TypeInfo::ConstPointer r) {
    auto lKey = ptrArithKey(types, l);
    // A REBIND copies the right side's pointer VALUE: `n =@ n.next` through a `const N*`
    // reads an `N* const` field, and that value rebinds a `const N*` like any other. What
    // it may not do is DROP the pointee's const -- the keys below strip pointee const on
    // both sides, so `N* =@ const N*` would match `(N*, N*)` and hand a writable pointer
    // to read-only data. An `N* const` holds an `N*`, so `N* =@ N* const` drops nothing.
    TypeInfo::ConstPointer rVal = expr.binary.lexeme == sym::OP_ASSIGN_AT ? pointerValueOf(r) : r;
    if (expr.binary.lexeme == sym::OP_ASSIGN_AT && l->isPointer() && rVal->isPointer() &&
        l->base && rVal->base && rVal->base->isConst() && !l->base->isConst()) {
        diag.error(Strng("Cannot rebind '") + l->name.c_str() + "' to a '" +
                   r->name.c_str() + "': it would drop the const of what it points to",
                   expr.getLocation(), "");
        return nullptr;
    }
    auto rKey = ptrArithKey(types, rVal);
    // Matched below by exact signature: against the keys, and (the u8* case) against `l`.
    for (auto t : {l, r, lKey, rKey}) callables.ensureDerivedOps(t);
    auto overloads = callables.getOperatorOverloads(expr.binary.lexeme, Fixity::INFIX);
    for (auto* info : overloads) {
        const auto& sig = info->signature;
        if (sig.size() == 3 && sig[1] == lKey && sig[2] == rKey) {
            // The receiver's own type, so a pointer-to-const stays one
            // across `+=@` / `-=@`.
            setInferredType(expr, l);
            expr.binary.resolvedOp = selectOperator(info, expr.binary.lexeme, {l, r});
            return l;
        }
    }
    // Try widening for integral RHS
    for (auto* info : overloads) {
        const auto& sig = info->signature;
        if (sig.size() == 3 && sig[1] == l &&
            types.isIntegral(r) && types.isIntegral(sig[2]) && r->size <= sig[2]->size) {
            setInferredType(expr, sig[0]);
            expr.binary.resolvedOp = selectOperator(info, expr.binary.lexeme, {l, r});
            return sig[0];
        }
    }
    // u8* is the void*-equivalent: it converts to/from any T*
    // implicitly. A pointer `=@` (store/rebind) must accept that
    // conversion just as `=` and argument binding do -- otherwise
    // `T* =@ alloc()` (alloc returns u8*) wrongly fails, forcing the
    // inconsistent "same-type =@, cross-type =" split. The =@
    // overloads are registered per pointer type as {P,P,P}; when one
    // side is u8* use the LHS-typed overload -- the stored value is
    // the same 8-byte pointer (the u8*<->T* conversion is
    // representation-free). Compared through the keys, which strip
    // the pointee's const: a `const u8*` is the read-only void*, and
    // `const u8* =@ const char*` converts as `u8* =@ char*` does (the
    // check above has already refused a rebind that drops const).
    if (expr.binary.lexeme == sym::OP_ASSIGN_AT &&
        l->isPointer() && rVal->isPointer() &&
        (rKey == types.builtins().t_byte_ptr ||
         lKey == types.builtins().t_byte_ptr)) {
        for (auto* info : overloads) {
            const auto& sig = info->signature;
            if (sig.size() == 3 && sig[1] == lKey) {
                setInferredType(expr, l);
                expr.binary.resolvedOp = selectOperator(info, expr.binary.lexeme, {l, r});
                return l;
            }
        }
    }
    diag.error(Strng("No matching overload for pointer operator '") + expr.binary.lexeme.c_str() + "' with " + l->name.c_str() + " and " + r->name.c_str(), expr.getLocation(), "");
    return nullptr;
}

TypeInfo::ConstPointer TypeChecker::checkBinaryAssignment(Node& expr, TypeInfo::ConstPointer l,
                                                          TypeInfo::ConstPointer r) {
    if (!checkAssignmentTarget(expr, l)) return nullptr;
    if (sym::isPointerAssignmentOp(expr.binary.lexeme))
        return checkPointerAssignmentOp(expr, l, r);
    // Plain `=` into a value: the target's type is the slot. Through a pointer it writes the
    // pointee, whose type the cases below work out.
    if (expr.binary.lexeme == sym::OP_ASSIGN && !l->isPointer()) warnValueIntoSlot(*expr.binary.right, l);

    // Try resolving user-defined operator= / operator+= overloads (skip IR_OP)
    std::vector<CallableInfo*> asgnAmbig;
    if (auto* resolved = tryResolveOperator(expr.binary.lexeme, Fixity::INFIX,
                                            {l, resolutionArgType(*expr.binary.right, r, expr.binary.lexeme,
                                                                  Fixity::INFIX, 1, visibleHere())},
                                            true, visibleHere(), &asgnAmbig)) {
        if (!asgnAmbig.empty()) {
            reportAmbiguousOverload("operator", expr.binary.lexeme, asgnAmbig, expr);
            return nullptr;
        }
        setInferredType(expr, resolved->returnType());
        expr.binary.resolvedOp = ownedCallable(resolved);
        return resolved->returnType();
    }

    // Auto-deref for assignment through pointers
    // With regular `=`, pointers auto-deref. Use `=@` for explicit pointer assignment.

    // Case 1: T* = U* -> auto-deref both, assign values (*lhs = *rhs); a compound assignment
    // (`p += q`) reads through both when they point to one type
    if (expr.binary.lexeme == sym::OP_ASSIGN && l->isPointer() && r->isPointer() && l->base && r->base)
        return checkAssignBetweenPointers(expr, l, r);
    if (l->isPointer() && r->isPointer() && l->base == r->base) {
        setInferredType(expr, l->base);
        return l->base;
    }

    // Case 2: T* = T -> auto-deref LHS, assign value (*lhs = rhs)
    if (l->isPointer() && l->base == r) {
        setInferredType(expr, l->base);
        return l->base;
    }

    // Case 2b: T* = U, U a non-pointer value that converts to T as an assignment to a T
    // would (`u16* p; p = some_u8`) -> auto-deref LHS, under the same rules: implicit
    // widening is accepted, narrowing gets the explicit-cast diagnostic. Without this a
    // value of any type but exactly T would fall through to a pointer-vs-value comparison
    // and be refused as "Cannot assign 'u8' to 'u16*'". IRGen generates the rhs with the
    // pointee as its expected type, which is where the widening happens.
    if (l->isPointer() && l->base && r && !r->isPointer()) {
        if (typesCompatible(r, l->base)) {
            setInferredType(expr, l->base);
            return l->base;
        }
        if (isNarrowing(r, l->base)) {
            diag.error(Strng("Cannot implicitly narrow '") + r->name.c_str() +
                "' to '" + l->base->name.c_str() + "'. Use explicit cast: " +
                l->base->name.c_str() + "(value)", expr.getLocation(), "");
            return nullptr;
        }
    }

    // Case 3: T = T* -> auto-deref RHS, assign value (lhs = *rhs).
    // Unwrap const on the pointee: `s = v` where v is a `const T*`
    // container binder assigns the derefed const-T value into s.
    if (r->pointsTo(l)) {
        r = l;  // Update for subsequent type compatibility check
    }

    if (!typesCompatible(r, l)) {
        // A converting constructor on the LHS type (incl. value-param
        // ctors like Array<int>(int<3>), specialized on demand) makes
        // the assignment valid -- IRGen materialises it.
        if (r && findConvertingCtor(l, r, expr.binary.right.get())) {
            // Valid -- converting constructor exists.
        } else if (isNarrowing(r, l)) {
            diag.error(Strng("Cannot implicitly narrow '") + r->name.c_str() +
                "' to '" + l->name.c_str() + "'. Use explicit cast: " +
                l->name.c_str() + "(value)", expr.getLocation(), "");
            return nullptr;
        } else {
            diag.error(Strng("Cannot assign '") + (r ? r->name.c_str() : "unknown type") + "' to '" + (l ? l->name.c_str() : "unkown type") + "'", expr.getLocation(), "");
            return nullptr;
        }
    }

    // Reject copy-assignment of types that manage heap
    // resources (have pointer/needsCleanup fields) with a
    // destructor but no copy constructor. Without a copy ctor,
    // the default ctor would clobber the memcpy'd pointer
    // fields with fresh allocations, leaking the copied data.
    //
    // Same rule extends to handle types (actor, coroutine,
    // generator): each handle value owns a runtime resource and
    // the runtime's destructor frees it. Copying the handle
    // produces two slots that both call the destructor, double-
    // freeing the underlying actor/coroutine/generator. Require
    // an explicit `move()` for ownership transfer; callers can
    // still pass by reference (T*) for non-owning access.
    // Closure is the exception: it has a real copy constructor
    // (phorm_copy_closure) that deep-clones the environment.
    //
    // Move-only types (have move ctor but no copy ctor) also get
    // this error -- move-only is the whole point. The diagnostic
    // names the right remedy: move() the rhs.
    // Ask the ONE predicate (types.isCopyable) rather than re-deriving the
    // answer from its constituents: a second encoding here can diverge from
    // TypeRegistry's, and a type that passes this gate but fails IRGen's
    // backstop gets "ICE: emitCloneValue reached for non-implicitly-copyable
    // type" instead of the diagnostic below.
    //
    // isCopyable covers every case above: a synthesized glue destructor does
    // NOT make a type non-copyable (it keys on userDestructor_, not
    // HAS_DESTRUCTOR); handle kinds (actor/coroutine/generator) set
    // userDestructor_ precisely so they read as move-only; and closure has a
    // real copy ctor (hasCopyConstructor).
    //
    // Only an LVALUE rhs is a copy. `o = CD(2)` assigns a TEMPORARY, which
    // is a move (the temporary dies at the end of the statement, so its
    // resource can be stolen rather than duplicated) and stays legal for a
    // non-copyable type -- ctor_dtor_selftest's "dtor on reassignment" case.
    // Node::isLValue is the same classifier the auto-& "address of
    // temporary" check uses.
    if (expr.binary.lexeme == sym::OP_ASSIGN &&
        rejectNonCopyableCopy(l, expr.binary.right.get(), "copy-assign",
                              expr.getLocation())) {
        return nullptr;
    }

    setInferredType(expr, l);
    return l;
}

// `==@` (or another pointer comparison) of a char pointer and a string literal compares addresses,
// and where a literal is stored is unspecified: the same text can be at two addresses. `==` reads
// both as what they point to and compares first characters. Neither compares the text, which is
// what the literal says was meant. One without a literal can be an identity check, and is not
// warned here.
bool TypeChecker::warnedLiteralComparison(const Node& expr, TypeInfo::ConstPointer l,
                                          TypeInfo::ConstPointer r) {
    const ISymbol op = expr.binary.lexeme;
    const bool byAddress = sym::isPointerComparisonOp(op);
    if (!byAddress && !sym::isValueComparisonOp(op)) return false;
    const bool leftLiteral = expr.binary.left->kind == NodeKind::STRING_LITERAL;
    const bool rightLiteral = expr.binary.right->kind == NodeKind::STRING_LITERAL;
    if (leftLiteral == rightLiteral) return false;
    TypeInfo::ConstPointer other = pointerValueOf(leftLiteral ? r : l);
    if (!other || !other->isPointer()) return false;
    TypeInfo::ConstPointer pointee = other->unwrap()->base;
    if (!pointee || pointee->unwrap() != types.builtins().t_char) return false;
    const Strng what = Strng("'") + op.c_str() + "' ";
    warn(byAddress
        ? what + "compares the address of a '" + other->name.c_str() + "' with a string literal's, "
          "and where a literal is stored is unspecified: the same text can be at two addresses. "
          "Compare the text, as a `string`"
        : what + "on a '" + other->name.c_str() + "' and a string literal compares their first "
          "characters (a pointer operand reads as what it points to), not the text. Compare the "
          "text, as a `string`",
        expr.getLocation(), "");
    return true;
}

// A string literal is a `char*`, and a pointer where its pointee is wanted reads through, so
// `int x = "text"` is 116, the 't'. Auto-dereference decides by type, and the literal's type is
// that of any `char*`, so this is warned rather than refused: the literal's text says something
// other than one character was meant. Whatever the slot's type: a number, or a type built from a
// `char` (`Rune r = "x"` through `Rune(char)`). Not one built from the text, whose converting
// constructor takes the `char*` itself (`string s = "x"`): every route that dereferences costs
// kDerefTier, so the literal reads through exactly when its cheapest route costs that much. A
// pointer slot never reads through (a cast to the generic `u8*` costs as much, and reads nothing).
void TypeChecker::warnLiteralReadThrough(const Node& value, TypeInfo::ConstPointer slot) {
    if (inTransportedBody() || value.kind != NodeKind::STRING_LITERAL || !slot) return;
    if (slot->unwrap()->isPointer()) return;
    if (types.compatibility(types.builtins().t_char_ptr, slot) < TypeRegistry::kDerefTier) return;
    const char* text = value.stringLiteral.value.c_str();
    const Strng first = text[0] ? Strng("its first character, '") + Strng(text, 1) + "'"
                                : Strng("its terminating 0");
    warn(Strng("a string literal given for a value of type '") + slot->name.c_str() + "' reads as " + first +
             " (a pointer reads as what it points to): write a character literal, or the text as "
             "a `string`",
         value.getLocation(), "");
}

void TypeChecker::warnValueIntoSlot(const Node& value, TypeInfo::ConstPointer slot) {
    warnLiteralReadThrough(value, slot);
    warnRedundantConversion(value, slot);
}

bool TypeChecker::inTransportedBody() const { return !transportedTypeScope_.empty(); }

void TypeChecker::warnIdentityConversion(const Node& cast, TypeInfo::ConstPointer operandType) {
    // A literal's type is what the conversion around it says (`i64(0)` beside an `auto`), so a
    // literal is never converted to its own type.
    if (inTransportedBody() || cast.castExpr.operand->kind == NodeKind::LITERAL) return;
    TypeInfo::ConstPointer target = cast.castExpr.targetType;
    if (!operandType || !target || operandType->unwrap() != target->unwrap()) return;
    warn(Strng("'") + target->name.c_str() + "(...)' converts a '" + operandType->name.c_str() +
                     "' to its own type: write the value",
                 cast.getLocation(), "");
}

// `i64 x = i64(n)` for an int `n`, `return size_t(k)`, `u8* b = u8*(p)`: the value lands in a slot of
// the conversion's type, which it converts to by itself (overload resolution's compatibility,
// the rule the slot applies). Not a conversion inside an expression (`i64(a) * b` makes the
// multiplication 64-bit), nor a pointer read as an integer (`size_t(p)` is its address, where
// `size_t n = p` would read through it).
// The type `value` converts FROM when it is a conversion to `slot`'s type that the slot would
// make by itself, else null: a cast (`size_t(k)`), or a constructor call the slot's converting
// constructor is (`string("x")` where a string is wanted). Not a cast around an operator, a
// pointer read as an address, a value of the cast's own type (warnIdentityConversion's), nor an
// unsigned into a signed type no wider.
TypeInfo::ConstPointer TypeChecker::redundantConversionSource(const Node& value, TypeInfo::ConstPointer slot) {
    if (!slot || inTransportedBody()) return nullptr;
    if (value.kind == NodeKind::CALL) {
        const CallableInfo* ctor = value.call.resolvedCallable;
        if (!ctor || value.call.args.size() != 1 || !value.call.args[0] || ctor->signature.empty() ||
            !ctor->signature[0] || ctor->signature[0]->unwrap() != slot->unwrap() ||
            !CallableRegistry::classifyAsCtor(ctor->name, ctor->signature))
            return nullptr;
        TypeInfo::ConstPointer from = exprInferredType(*value.call.args[0], types);
        if (!from || from->unwrap() == slot->unwrap()) return nullptr;   // a copy, not a conversion
        // Nor the copy constructor, `string(&t)`: written, it says a copy is made; left out, a
        // pointer would stand where a string is wanted.
        if (from->unwrap()->isPointer() && from->unwrap()->base &&
            from->unwrap()->base->unwrap() == slot->unwrap())
            return nullptr;
        return callables.findConvertingConstructor(slot, from) == ctor ? from : nullptr;
    }
    return selfMadeCastSource(value, slot);
}

// The cast half of redundantConversionSource: the type a CAST_EXPR `value` converts from when it
// is a conversion to `slot`'s type that the slot makes by itself, else null.
TypeInfo::ConstPointer TypeChecker::selfMadeCastSource(const Node& value, TypeInfo::ConstPointer slot) {
    if (value.kind != NodeKind::CAST_EXPR) return nullptr;
    TypeInfo::ConstPointer target = value.castExpr.targetType;
    if (!target || target->unwrap() != slot->unwrap()) return nullptr;
    const Node& operand = *value.castExpr.operand;
    // An operand computed by an operator is typed by what it lands in: `size_t mp = m - 3`
    // subtracts in 64 bits, `size_t(m - 3)` in 32 and widens after, and the two differ where the
    // 32-bit arithmetic wraps. The conversion there fixes the arithmetic's width.
    if (operand.kind == NodeKind::BINARY || operand.kind == NodeKind::IF_EXPR ||
        (operand.kind == NodeKind::UNARY && operand.unary.lexeme != sym::OP_STAR)) return nullptr;
    TypeInfo::ConstPointer from = exprInferredType(operand, types);
    if (!from || (from->isPointer() && !target->isPointer())) return nullptr;
    if (operand.kind != NodeKind::LITERAL && from->unwrap() == target->unwrap()) return nullptr;
    // A `u32` into an `int` converts implicitly but not all of it fits, and the conversion written
    // says so (Marc, 2026-11-05: kept until the implicit rule itself is settled).
    if (!typesCompatible(from, slot) || types.dropsUnsignedRange(from, slot)) return nullptr;
    return from;
}

void TypeChecker::warnRedundantConversion(const Node& value, TypeInfo::ConstPointer slot) {
    // `i64 x = i64(k) + 1`: the operator with a literal operand takes the slot's type, so the
    // operand widens with or without the conversion. Only the operator the slot holds: in
    // `k * 2 + 1` the inner `k * 2` is an int multiplication.
    if (value.kind == NodeKind::BINARY && slot) {
        warnRedundantOperandCasts(value, slot);
        return;
    }
    TypeInfo::ConstPointer from = redundantConversionSource(value, slot);
    if (!from) return;
    // A call is placed at its `(` (a deduced generic's `GB(4)` among them); the conversion
    // starts at the type's name.
    SourceLocation at = value.getLocation();
    if (value.kind == NodeKind::CALL && value.call.callee && value.call.callee->line > 0) {
        at.startLine = value.call.callee->line;
        at.startColumn = value.call.callee->column;
    }
    warn(Strng("'") + slot->unwrap()->name.c_str() + "(...)' converts a '" + from->name.c_str() + "' to '" +
             slot->unwrap()->name.c_str() + "' where it becomes one by itself: write the value",
         at, "");
}

// A widening conversion of an arithmetic operator's operand that the operator makes by itself:
// - the other operand, not a literal nor a conversion, already has the conversion's type
//   (`i64(a) * b`, `b` an i64: an int operand of an i64 operator widens either way), checked
//   for every operator (`slot` null); or
// - the other operand is a literal and the operator's value lands in a slot of the
//   conversion's type (`i64 x = i64(k) + 1`), checked where it lands (`slot` given).
// Strictly wider only, after a narrower-than-int operand's promotion to int: dropping `i64(u)`
// of a u64 leaves `u64 + i64`, one width of two signednesses, which is refused, and so does
// dropping `u32(b)` of a u8 (`int | u32`). A conversion that decides the arithmetic's width is not
// warned: `i64(a) + b` with two int operands adds in 64 bits where `a + b` would wrap at 32.
void TypeChecker::warnRedundantOperandCasts(const Node& binary, TypeInfo::ConstPointer slot) {
    if (inTransportedBody()) return;
    const ISymbol op = binary.binary.lexeme;
    const bool arithmetic =
        op == sym::OP_PLUS || op == sym::OP_MINUS || op == sym::OP_STAR || op == sym::OP_SLASH ||
        op == sym::OP_PERCENT || op == sym::OP_AMPERSAND || op == sym::OP_PIPE || op == sym::OP_CARET ||
        (!slot && (op == sym::OP_PLUS_ASSIGN || op == sym::OP_MINUS_ASSIGN || op == sym::OP_STAR_ASSIGN ||
                   op == sym::OP_SLASH_ASSIGN || op == sym::OP_PERCENT_ASSIGN || op == sym::OP_AND_ASSIGN ||
                   op == sym::OP_OR_ASSIGN || op == sym::OP_XOR_ASSIGN));
    if (!arithmetic || !binary.binary.left || !binary.binary.right) return;
    auto plainIntegral = [&](TypeInfo::ConstPointer t) {
        return t && types.isIntegral(t) && t->name != sym::TYPE_CHAR && t->name != sym::TYPE_BOOL;
    };
    const Node* sides[2] = {binary.binary.left.get(), binary.binary.right.get()};
    for (int i = 0; i < 2; ++i) {
        const Node& cast = *sides[i];
        const Node& other = *sides[1 - i];
        if (cast.kind != NodeKind::CAST_EXPR || !cast.castExpr.targetType) continue;
        TypeInfo::ConstPointer target = cast.castExpr.targetType->unwrap();
        const bool otherIsLiteral = other.kind == NodeKind::LITERAL;
        if (slot) {
            if (!otherIsLiteral || slot->unwrap() != target) continue;
        } else {
            // Not when the other operand's type is another conversion's: each of
            // `size_t(a) + size_t(b)` is redundant beside the other, but without both, two ints
            // add at 32 bits.
            TypeInfo::ConstPointer otherType = exprInferredType(other, types);
            if (otherIsLiteral || other.kind == NodeKind::CAST_EXPR || !otherType || otherType->unwrap() != target)
                continue;
        }
        // A literal's conversion widens no operand, and a value of the target's own type is
        // warnIdentityConversion's.
        if (!cast.castExpr.operand || cast.castExpr.operand->kind == NodeKind::LITERAL) continue;
        TypeInfo::ConstPointer from = selfMadeCastSource(cast, target);
        if (!plainIntegral(from) || !plainIntegral(target) || from->unwrap() == target) continue;
        // An operand narrower than int is promoted to int before it meets the other one (C's
        // rule), so it widens to the target only from there: `u32(b) | w` of a u8 `b` and a u32
        // `w` without the conversion is `int | u32`, refused; a u16 target gets an int.
        TypeInfo::ConstPointer promoted = from->size < 4 ? types.builtins().t_int : from->unwrap();
        if (promoted != target && promoted->size >= target->size) continue;
        if (target->size < 4) continue;
        warn(Strng("'") + target->name.c_str() + "(...)' converts a '" + from->name.c_str() + "' operand of '" +
                 op.c_str() + "' to '" + target->name.c_str() +
                 "', which the operator widens it to by itself: write the value",
             cast.getLocation(), "");
    }
}

TypeInfo::ConstPointer TypeChecker::bareLiteralArgType(const Node& lit, TypeInfo::ConstPointer hint) const {
    if (!types.isNumeric(lit.literal.type)) return lit.literal.type;
    const TypeInfo::ConstPointer own = types.numericLiteralType(lit.literal.value.c_str());
    if (!own || !hint || !types.isNumeric(hint)) return own;
    const bool ownFloat = types.isFloatingPoint(own);
    if (types.isIntegral(hint)) {
        if (ownFloat) return own;
        const unsigned bits = hint->size ? static_cast<unsigned>(hint->size) * 8 : 64;
        return intLiteralFits(lit.literal.value.c_str(), bits, types.isSigned(hint)) ? hint : nullptr;
    }
    return floatLiteralFits(lit.literal.value.c_str(), hint->size) ? hint : nullptr;
}

// An argument converted to its parameter's type, which it would convert to by itself: warned when
// the call, with EVERY such argument at its own type at once, still resolves to this function
// and no other ties with it, since the written conversions can be what picks an overload. All at
// once, because the warnings are acted on together: `fmod(double(x), double(y))` of floats keeps
// fmod(double, double) with either conversion gone, and picks fmod(float, float) -- itself, in
// its own body -- with both. Not where a generic of that name is visible (an argument's own type
// could pick a specialization), nor for a callee minted from one.
void TypeChecker::warnRedundantArguments(Node& call, ISymbol name, const CallableInfo* best,
                                         const std::vector<TypeInfo::ConstPointer>& argTypes,
                                         ISymbol callQualifier, bool callLocalOnly) {
    const auto& args = call.call.args;
    if (inTransportedBody() || !best || best->instantiation || args.size() != argTypes.size() ||
        best->signature.size() != args.size() + 1)
        return;
    const VisibleSet scope = visibleHere();
    if (!callables.genericsIn(name, scope).empty()) return;
    std::vector<CallableInfo*> overloads;
    for (CallableInfo* c : callables.overloadsIn(name, scope)) {
        if (!callQualifier.empty() && !belongsToModule(c, callQualifier)) continue;
        if (callLocalOnly && !c->module.empty()) continue;
        overloads.push_back(c);
    }
    std::vector<TypeInfo::ConstPointer> without = argTypes;
    std::vector<size_t> redundant;
    std::optional<AgreedSlotTypes> agreed;
    for (size_t i = 0; i < args.size(); ++i) {
        if (!args[i]) continue;
        TypeInfo::ConstPointer from = redundantConversionSource(*args[i], best->signature[i + 1]);
        if (!from) continue;
        // A literal is typed by the conversion around it (`u8(200)`'s 200 is a u8). Written bare,
        // it takes the slot type the overloads agree on, or keeps its own: `take8(200)` against
        // take8(u8) and take8(i16) is an int, which neither takes.
        const Node& operand = args[i]->kind == NodeKind::CAST_EXPR ? *args[i]->castExpr.operand : *args[i];
        if (operand.kind == NodeKind::LITERAL && operand.literal.type) {
            if (!agreed) agreed.emplace(peekAgreedSlotTypes(call, name, callQualifier, callLocalOnly));
            from = bareLiteralArgType(operand, agreed->types[i]);
            if (!from) continue;
        }
        without[i] = from;
        redundant.push_back(i);
    }
    if (redundant.empty()) return;
    const CallableInfo* cheapest = nullptr;
    int bestCost = INT_MAX;
    int tied = 0;
    for (const CallableInfo* c : overloads) {
        const int cost = callables.types().compatibility(without, c->signature);
        if (cost < 0) continue;
        if (cost < bestCost) { bestCost = cost; cheapest = c; tied = 1; }
        else if (cost == bestCost) ++tied;
    }
    if (cheapest != best || tied != 1) return;
    for (size_t i : redundant) warnRedundantConversion(*args[i], best->signature[i + 1]);
}

// A value-context operator: auto-deref, integer promotion, then operator resolution and
// the built-in numeric fallbacks.
TypeInfo::ConstPointer TypeChecker::checkBinaryValueOp(Node& expr, TypeInfo::ConstPointer l,
                                                       TypeInfo::ConstPointer r) {
    const bool literalWarned = warnedLiteralComparison(expr, l, r);
    // Auto-dereference pointers in value contexts
    // For arithmetic and comparison operators, if one operand is a pointer, auto-dereference it
    // A pointer operator reads a const pointer value as the pointer it holds, so
    // `b.p +@ 1` through a const struct is a pointer to what `p` points to.
    if (sym::isPointerComparisonOp(expr.binary.lexeme) ||
        expr.binary.lexeme == sym::OP_PLUS_AT || expr.binary.lexeme == sym::OP_MINUS_AT ||
        expr.binary.lexeme == sym::OP_PERCENT_AT) {
        l = pointerValueOf(l);
        r = pointerValueOf(r);
    }
    // A comparison only reads a closure's handle, so a const closure compares as it is; the
    // operator's by-value signature would otherwise ask for a copy of what it owns.
    if (sym::isPointerComparisonOp(expr.binary.lexeme)) {
        if (l->isClosure()) l = l->unwrap();
        if (r->isClosure()) r = r->unwrap();
    }
    TypeInfo::ConstPointer l_deref = l;
    TypeInfo::ConstPointer r_deref = r;

    static std::vector<ISymbol> value_ops = {
        ISYM("+"), ISYM("-"), ISYM("*"), ISYM("/"), ISYM("%"), ISYM("=="), ISYM("!="),
        ISYM("<"), ISYM("<="), ISYM(">"), ISYM(">="), ISYM("&"), ISYM("|"), ISYM("^"), ISYM("<<"), ISYM(">>")
    };
    if (std::find(value_ops.begin(), value_ops.end(), expr.binary.lexeme) != value_ops.end()) {
        // Check if user explicitly dereferenced (e.g., *p != *q)
        bool leftExplicitDeref = expr.binary.left->kind == NodeKind::UNARY &&
                                  expr.binary.left->unary.lexeme == sym::OP_STAR;
        bool rightExplicitDeref = expr.binary.right->kind == NodeKind::UNARY &&
                                   expr.binary.right->unary.lexeme == sym::OP_STAR;
        bool explicitDeref = leftExplicitDeref || rightExplicitDeref;

        // Auto-dereference so a pointer operand (including a `const T*`
        // `for c : const v` container binder) reads as its value type. The
        // three-way decision (one/other/both pointer) lives in
        // TypeRegistry::reconcileDeref; here `pointerOp` is always false --
        // the @-suffix pointer operators are separate lexemes that never
        // reach this value-op path.
        TypeRegistry::DerefPair dp = types.reconcileDeref(l, r, /*pointerOp=*/false);
        l_deref = dp.left;
        r_deref = dp.right;
        // Comparing two pointers by value is easy to write by accident --
        // warn under warn-pointer-ops (opt-in), unless the user showed intent with an
        // explicit `*`.
        //
        // ONLY for the operators that actually HAVE an @-suffix counterpart,
        // because that counterpart is the remedy the message offers. The
        // @-forms are `+@ -@ ==@ !=@ <@ <=@ >@ >=@`; there is no `<<@`, `*@`,
        // `&@` and so on, so on those the warning would advertise a fix that
        // does not exist.
        //
        // `<<` is the common case: it is the string-building idiom and it
        // CHAINS, because `operator<<(string*, string)` returns `string*` so
        // links compose. So every link after the first has a pointer LHS, and
        // a container-for binding on the right (itself a `T*`) makes both
        // sides pointers. The auto-deref is correct there -- generated output
        // is byte-identical with and without an explicit `*`.
        static const std::vector<ISymbol> at_form_ops = {
            ISYM("+"), ISYM("-"), ISYM("=="), ISYM("!="),
            ISYM("<"), ISYM("<="), ISYM(">"), ISYM(">=")
        };
        const bool hasAtForm =
            std::find(at_form_ops.begin(), at_form_ops.end(), expr.binary.lexeme)
                != at_form_ops.end();
        if (hasAtForm && dp.derefLeft && dp.derefRight &&
            l->isPointer() && r->isPointer() && !explicitDeref && !literalWarned && kWarnPointerOps.asBool()) {
            // Types are named because a synthesized node carries no location, and
            // without either the warning identifies nothing.
            // Two char* are the common way to hit this unintentionally: `"a" + "b"`
            // reads as concatenation and adds the two first characters instead.
            // Only a comparison has an @-form that takes two pointers; `+@` / `-@`
            // take a pointer and an integer, so for those the warning names the
            // explicit dereference alone.
            const bool isComparison = sym::isValueComparisonOp(expr.binary.lexeme);
            const bool bothCharPtr =
                l->pointee() && l->pointee()->name == sym::TYPE_CHAR &&
                r->pointee() && r->pointee()->name == sym::TYPE_CHAR;
            warn(
                Strng("Using value operator '") + expr.binary.lexeme.c_str() +
                "' with two pointers ('" + l->name.c_str() + "' and '" + r->name.c_str() +
                "') operates on the values they point to, not on the pointers. " +
                (isComparison
                     ? Strng("Use '") + expr.binary.lexeme.c_str() + "@' to compare the pointer addresses, or use"
                     : Strng("Use")) +
                " explicit dereference (e.g., '*p " + expr.binary.lexeme.c_str() + " *q') to suppress this warning." +
                (bothCharPtr && expr.binary.lexeme == ISYM("+")
                     ? Strng(" '+' does not join two 'char*' strings: build a string, e.g. string(a) + b.")
                     : Strng("")),
                expr.getLocation(), ""
            );
        }

        // Update l and r to use dereferenced types for the rest of type checking
        l = l_deref;
        r = r_deref;

        // Top-level value const is transparent in a value-context op: the
        // operands are READ, not mutated, so `const int + 1` is an `int`
        // rvalue. Strip it before operator resolution so the result type is
        // a plain value, not `const int` (which would then fail to bind a
        // non-const return / target). Writing THROUGH a const lvalue is a
        // separate assignment-target check, unaffected by this.
        if (l && l->isConst()) l = l->unwrap();
        if (r && r->isConst()) r = r->unwrap();

        // NOTE: We do NOT update child expressions' inferredType here.
        // IRGen's lowerValue handles auto-deref when it sees T* but expected is T.
        // Updating inferred type would cause double-deref issues.
    }

    // C-style integer promotion (C11 6.3.1.1), applied selectively:
    // for value-context operators (arithmetic / comparison / bitwise /
    // shift) where the two operands are integral but of *different*
    // types, promote any narrow operand (size < int) to int before
    // built-in operator matching. This catches the C "u8 - i8 == 256"
    // shape that would otherwise resolve to a same-narrow-type built-
    // in via numeric-widening cost (one operand widens to the other)
    // and produce 0 at u8/i8 width. Same-type cases (u8 - u8, u32 |
    // u32) keep their natural type so callers don't need an explicit
    // narrowing cast on every bitwise op (`s.info = u8(n) | flag` —
    // common in `string.phorm`'s SSO bookkeeping). Mixed FP / pointer
    // / struct cases still go through normal resolution.
    bool isValueOp =
        std::find(value_ops.begin(), value_ops.end(), expr.binary.lexeme) != value_ops.end();
    if (isValueOp && types.isIntegral(l) && types.isIntegral(r) && l != r) {
        l = types.integerPromote(l);
        r = types.integerPromote(r);
    }

    // Three-step operator resolution: exact → generic → compatibility
    std::vector<CallableInfo*> opAmbig;
    if (auto* resolved = tryResolveOperator(expr.binary.lexeme, Fixity::INFIX,
                                            {resolutionArgType(*expr.binary.left, l, expr.binary.lexeme,
                                                               Fixity::INFIX, 0, visibleHere()),
                                             resolutionArgType(*expr.binary.right, r, expr.binary.lexeme,
                                                               Fixity::INFIX, 1, visibleHere())},
                                            false, visibleHere(), &opAmbig)) {
        if (!opAmbig.empty()) {
            reportAmbiguousOverload("operator", expr.binary.lexeme, opAmbig, expr);
            return nullptr;
        }
        setInferredType(expr, resolved->returnType());
        expr.binary.resolvedOp = ownedCallable(resolved);
        return resolved->returnType();
    }
    // The one built-in comparison not REGISTERED as an operator: a FUNCTION POINTER
    // compares by its address, which is its whole value -- there is no pointee to
    // auto-deref, so the `==@` split does not apply -- and only for equality, having no
    // meaningful order. (A plain enum's six comparisons are registered operators, see
    // CallableRegistry::registerEnumIntrinsics, and resolve above like any other.)
    //
    // NO SAME-TYPE FALLBACK. Accepting ==, !=, <, <=, >, >= (or ^, &&, ||) for ANY two
    // operands of one type would lower them to a compare of the two values' registers --
    // which for a struct over 8 bytes or any buffer is the ADDRESS, and for a small struct
    // its raw bytes (padding and float fields included). An aggregate needs a user-defined
    // operator.
    const bool isEquality = expr.binary.lexeme == sym::OP_EQ || expr.binary.lexeme == sym::OP_NE;
    if (l == r && l->kind == TypeInfo::Kind::FUNCTION_PTR && isEquality) {
        setInferredType(expr, callables.types().builtins().t_bool);
        return callables.types().builtins().t_bool;
    }

    // Automatic type coercion for numeric types in comparison operators
    static std::vector<ISymbol> comparison_ops = {ISYM("=="), ISYM("!="), ISYM("<"), ISYM("<="), ISYM(">"), ISYM(">=")};
    if (std::find(comparison_ops.begin(), comparison_ops.end(), expr.binary.lexeme) != comparison_ops.end()
        && types.isNumeric(l) && types.isNumeric(r)) {
        setInferredType(expr, callables.types().builtins().t_bool);
        return callables.types().builtins().t_bool;
    }

    // Automatic type coercion for numeric types in arithmetic operators
    static std::vector<ISymbol> arithmetic_ops = { ISYM("+"), ISYM("-"), ISYM("*"), ISYM("/") };
    if (std::find(arithmetic_ops.begin(), arithmetic_ops.end(), expr.binary.lexeme) != arithmetic_ops.end()
        && types.isNumeric(l) && types.isNumeric(r)) {
        auto resultType = types.promoteArithmetic(l, r);
        setInferredType(expr, resultType);
        return resultType;
    }

    // Modulo and bitwise operators require integral types (no auto-coercion to float/double)
    static std::vector<ISymbol> integral_ops = { ISYM("%"), ISYM("&"), ISYM("|"), ISYM("^"), ISYM("<<"), ISYM(">>") };
    if (std::find(integral_ops.begin(), integral_ops.end(), expr.binary.lexeme) != integral_ops.end()
        && types.isIntegral(l) && types.isIntegral(r)) {
        auto resultType = types.promoteArithmetic(l, r);   // both integral: FP never decides
        setInferredType(expr, resultType);
        return resultType;
    }

    diag.error(Strng("Could not find overload for binary operator '") + expr.binary.lexeme.c_str() + "' that takes " + l->name.c_str() + " and " + r->name.c_str() + " operands", expr.getLocation(), "");
    return nullptr;
}

TypeInfo::ConstPointer TypeChecker::checkExprLambda(Node& expr,
                             [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // A lambda captures nothing, so a name its body takes from an enclosing scope is refused
    // here. The bindings are the ones visible where the lambda is written.
    const CaptureAnalyzer::ScopeMap enclosingScope = capturableBindings();

    // Type-check lambda body with parameters in scope
    enterScope();
    auto lambdaType = expr.lambda.type;
    if (lambdaType) {
        // Add parameters to scope
        // lambdaType->fields.types[0] is return type, [1..] are params
        for (size_t i = 0; i < expr.lambda.names.size(); ++i) {
            if (i + 1 < lambdaType->fields.types.size()) {
                declare(expr.lambda.names[i], lambdaType->fields.types[i + 1]);
            }
        }
    }
    {
        CallableLiteralScope literal(*this, lambdaType ? lambdaType->fields.types[0] : nullptr, false);
        checkStmt(*expr.lambda.body);
        checkReturnsOnAllPaths(*expr.lambda.body, closureReturnType, expr, "lambda");
    }
    leaveScope();

    // After the body check, so a name inside a backtick interpolation (resolved during the
    // check) is seen as well.
    const CaptureInfo captured = CaptureAnalyzer::analyze(
        *expr.lambda.body, expr.lambda.names, enclosingScope, callables, visibleHere());
    for (ISymbol name : captured.names) {
        diag.error(Strng("a lambda cannot capture '") + name.c_str() +
                       "': it belongs to an enclosing scope, and a lambda captures nothing -- use a closure",
                   expr.getLocation(), "");
    }
    return lambdaType;
}

TypeInfo::ConstPointer TypeChecker::checkExprClosure(Node& expr,
                              [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    const CaptureAnalyzer::ScopeMap enclosingScope = capturableBindings();

    // Analyze captures
    CaptureInfo captures = CaptureAnalyzer::analyze(
        *expr.closure.body,
        expr.closure.paramNames,
        enclosingScope,
        callables,
        visibleHere());

    // Store capture info in AST node (non-const access)
    expr.closure.capturedNames = std::move(captures.names);
    expr.closure.capturedTypes = std::move(captures.types);

    // A capture is a COPY, so it is subject to the same rule as every other copy
    // in the language. Without this the copy would happen anyway and shallowly:
    // a struct with a destructor and an owning field would end up with two
    // owners of one buffer.
    for (size_t i = 0; i < expr.closure.capturedNames.size(); ++i) {
        if (i < expr.closure.capturedTypes.size()) {
            rejectNonCopyableCapture(expr.closure.capturedTypes[i],
                                     expr.closure.capturedNames[i],
                                     expr.getLocation());
        }
    }

    // Type-check closure body with parameters and captured vars in scope
    enterScope();
    auto closureType = expr.closure.type;
    if (closureType) {
        // Add parameters to scope
        for (size_t i = 0; i < expr.closure.paramNames.size(); ++i) {
            // closureType->fields.types[0] is return type, [1..] are params
            if (i + 1 < closureType->fields.types.size()) {
                declareParam(expr.closure.paramNames[i], closureType->fields.types[i + 1], false);
            }
        }
    }
    // Add captured variables to scope so nested closures can see them
    for (size_t i = 0; i < expr.closure.capturedNames.size(); ++i) {
        declare(expr.closure.capturedNames[i], expr.closure.capturedTypes[i]);
    }
    // closureType->fields.types[0] is the return type
    {
        CallableLiteralScope literal(*this, closureType ? closureType->fields.types[0] : nullptr, false);
        checkStmt(*expr.closure.body);
        checkReturnsOnAllPaths(*expr.closure.body, closureReturnType, expr, "closure");
    }
    leaveScope();

    // Re-analyze captures now that the body is checked: a `#literal` sigil
    // in the body (backtick interpolation `` `{x}` ``, lowered to a `#graft`)
    // is resolved during the body check, and the capture analyzer recurses
    // into its `resolvedExpr` to find referenced variables that were buried
    // in unexpanded sigil text on the first pass above. The second pass
    // sees a superset of the first, so overwriting is loss-free. (The first
    // pass still runs so the body check can declare captured vars in scope
    // for nested closures.)
    CaptureInfo captures2 = CaptureAnalyzer::analyze(
        *expr.closure.body,
        expr.closure.paramNames,
        enclosingScope,
        callables,
        visibleHere());
    expr.closure.capturedNames = std::move(captures2.names);
    expr.closure.capturedTypes = std::move(captures2.types);

    return closureType;
}

TypeInfo::ConstPointer TypeChecker::checkExprCoroutineLiteral(
    Node& expr, [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // Type-check coroutine body with parameters in scope
    // Set coroutine context for yield/recv validation
    bool prevInCoroutine = inCoroutine;
    TypeInfo::ConstPointer prevYieldType = currentYieldType;
    TypeInfo::ConstPointer prevMessageType = currentMessageType;
    inCoroutine = true;
    currentYieldType = expr.coroutineLiteral.yieldType;
    currentMessageType = expr.coroutineLiteral.messageType;

    // A `return` in the body belongs to the COROUTINE, not to the function that
    // lexically contains it -- the same reason checkExprLambda and
    // checkExprClosure set this around their bodies. Without it the body would
    // be checked against the ENCLOSING function's return type, invisible
    // whenever the two agree and wrong the moment they differ:
    // `coroutine() -> int { return 0; }` inside an actor, or any void
    // function, would fail with "expected 'void', got 'int'".
    {
        CallableLiteralScope literal(*this, expr.coroutineLiteral.yieldType, true);
        enterScope();
        checkStmt(*expr.coroutineLiteral.body);
        leaveScope();
    }

    // Restore previous context
    inCoroutine = prevInCoroutine;
    currentYieldType = prevYieldType;
    currentMessageType = prevMessageType;

    // Analyze captures AFTER the body is checked: a `#literal` sigil in the
    // body (e.g. backtick interpolation `` `{x}` ``, lowered to a `#graft`) is
    // resolved during the body check, populating its `resolvedExpr`. The
    // capture analyzer recurses into that resolved expression to find the
    // variables the interpolation references (e.g. `x`), so they're
    // captured. Analyzing before the body check would miss them (the
    // directive's references are still buried in unexpanded sigil text).
    // The body check itself doesn't depend on capture info (identifiers
    // resolve via the still-present enclosing scope stack).
    const CaptureAnalyzer::ScopeMap enclosingScope = capturableBindings();
    CaptureInfo captures = CaptureAnalyzer::analyze(
        *expr.coroutineLiteral.body,
        expr.coroutineLiteral.paramNames,
        enclosingScope,
        callables,
        visibleHere());
    expr.coroutineLiteral.capturedNames = std::move(captures.names);
    expr.coroutineLiteral.capturedTypes = std::move(captures.types);

    return expr.coroutineLiteral.type;  // coroutine<T> or coroutine<T, M>
}
    
CallableInfo* TypeChecker::functionArgFor(const Node& arg, TypeInfo::ConstPointer paramType) {
    CallableInfo* match = nullptr;
    int bestCost = INT_MAX;
    for (auto* argOv : callables.overloadsIn(arg.identifier.name, visibleHere())) {
        auto argFpType = callables.types().registerFunctionPointer(argOv->signature);
        int cost = callables.types().compatibility(argFpType, paramType);
        if (cost >= 0 && cost < bestCost) {
            bestCost = cost;
            match = argOv;
        }
    }
    return match;
}

void TypeChecker::bindFunctionArg(Node& arg, CallableInfo* fn, TypeInfo::ConstPointer fpType) {
    if (arg.kind != NodeKind::IDENTIFIER || arg.identifier.isFunctionRef) return;
    arg.identifier.isFunctionRef = true;
    arg.identifier.resolvedFunction = fn;
    arg.identifier.inferredType = fpType;
    setInferredType(arg, fpType);
}

// Resolve arguments that are bare function NAMES (`sort(xs, compare)`) against
// each candidate overload's parameter types. Split out of checkExprCall; see
// type_checker.h.
//
// Returns TRUE when it produced checkExprCall's result (an error, with `out`
// nullptr); FALSE to carry on to overload resolution. `argTypes` is in/out --
// the unambiguous case rewrites it with the resolved function-pointer types.
bool TypeChecker::isUnresolvedFunctionName(const Node& arg) {
    return arg.kind == NodeKind::IDENTIFIER && !callables.overloadsIn(arg.identifier.name, visibleHere()).empty();
}

bool TypeChecker::checkExprCallResolveFuncArgs(Node& expr, ISymbol name,
                                               TypeInfo::ConstPointer constructs,
                                               std::vector<TypeInfo::ConstPointer>& argTypes,
                                               TypeInfo::ConstPointer& out) {
    const auto calleeOverloads = callables.overloadsIn(name, visibleHere());
    int argc = static_cast<int>(argTypes.size());
    const ISymbol constructsBase = constructs ? CallableRegistry::extractBaseTypeName(constructs) : ISymbol();

    struct ViableCallee {
        CallableInfo* info;
        std::vector<TypeInfo::ConstPointer> resolvedArgTypes;
        std::vector<CallableInfo*> argFunctions;   // the function each name argument resolved to
        int cost;                                  // the arguments' conversions to its parameters
    };
    std::vector<ViableCallee> viableCallees;

    for (auto* calleeOv : calleeOverloads) {
        if (calleeOv->arity() != argc) continue;
        if (constructs && CallableRegistry::extractBaseTypeName(calleeOv->returnType()->unwrap()) != constructsBase)
            continue;
        // A generic's parameters, with what the typed arguments bind substituted: a function
        // name's parameter (`function_ptr(T) -> int`) is a context its T is not deduced from
        // (C++'s non-deduced context), so `call(f, 1.0)` takes T = double from `1.0` and then
        // the double `f`. A T the typed arguments leave unbound leaves the name unresolved.
        TypeInfo::Signature params = calleeOv->signature;
        if (calleeOv->isGeneric()) {
            if (calleeOv->kind != CallableInfo::ImplKind::GENERIC) continue;
            std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
            bool bound = true;
            for (size_t i = 0; i < argTypes.size() && bound; ++i)
                if (argTypes[i] && !inferArgument(calleeOv->signature[i + 1], argTypes[i], bindings)) bound = false;
            if (!bound) continue;
            for (size_t i = 1; i < params.size(); ++i)
                params[i] = callables.types().substituteType(params[i], bindings, calleeOv->module, &valueParamBindings_);
        }

        // Try to resolve all unresolved args against this overload's params
        std::vector<TypeInfo::ConstPointer> resolved = argTypes;
        std::vector<CallableInfo*> argFunctions(resolved.size(), nullptr);
        bool allResolved = true;
        for (size_t i = 0; i < resolved.size(); i++) {
            if (resolved[i]) continue;  // already resolved

            // Arg is an unresolved function name — find a callable
            // whose signature is compatible with the parameter type
            CallableInfo* match = functionArgFor(*expr.call.args[i], params[i + 1]);
            if (match) {
                resolved[i] = callables.types().registerFunctionPointer(match->signature);
                argFunctions[i] = match;
            } else {
                allResolved = false;
                break;
            }
        }
        if (allResolved) {
            int cost = 0;
            for (size_t i = 0; i < resolved.size() && cost >= 0; ++i) {
                const int c = callables.types().argumentCompatibility(resolved[i], params[i + 1]);
                cost = c < 0 ? -1 : cost + c;
            }
            if (cost >= 0) viableCallees.push_back({calleeOv, std::move(resolved), std::move(argFunctions), cost});
        }
    }
    // The cheapest conversions win; on a tie a function beats a generic, which it is an
    // instantiation of when the two take the same types (`call<double>`, minted by an
    // earlier `call(f, 1.0)`, against `call` itself), as C++ prefers a non-template.
    if (viableCallees.size() > 1) {
        auto rank = [](const ViableCallee& v) { return std::make_pair(v.cost, v.info->isGeneric() ? 1 : 0); };
        std::stable_sort(viableCallees.begin(), viableCallees.end(),
                         [&](const ViableCallee& a, const ViableCallee& b) { return rank(a) < rank(b); });
        if (rank(viableCallees[0]) != rank(viableCallees[1])) viableCallees.resize(1);
    }

    if (viableCallees.size() == 1) {
        // Unambiguous — apply the resolved arg types and set isFunctionRef
        argTypes = std::move(viableCallees[0].resolvedArgTypes);
        const auto& argFunctions = viableCallees[0].argFunctions;
        for (size_t i = 0; i < expr.call.args.size(); i++)
            if (argFunctions[i]) bindFunctionArg(*expr.call.args[i], argFunctions[i], argTypes[i]);
    } else if (viableCallees.empty()) {
        diag.error(Strng("No matching overload for '") + name.c_str() +
            "' — could not resolve function argument(s)", expr.getLocation(), "");
        out = nullptr;
        return true;
    } else {
        diag.error(Strng("Ambiguous call to '") + name.c_str() +
            "' — multiple viable overloads", expr.getLocation(), "");
        out = nullptr;
        return true;
    }
    return false;
}

TypeInfo::ConstPointer TypeChecker::checkExprCallConstructor(Node& expr) {
    auto structType = expr.call.constructedType;
    // The constructed type AS IT ARRIVED. Logged unconditionally rather than only on
    // failure: a `$N` in this name means the call carried an UNSUBSTITUTED type parameter
    // in from somewhere upstream, and the mismatch error that follows names both sides
    // without saying which one is the stale one.
    CTORDTOR_LOG("ctor-call constructedType="
                 << (structType ? structType->name.c_str() : "<null>")
                 << " genericBase="
                 << (structType && !structType->genericBase.empty()
                         ? structType->genericBase.c_str() : "<none>"));
    // `T()` in a generic body (the only way a non-struct reaches here): at a number, bool,
    // char, an enum without payloads or a pointer it is the zero value `T x;` gives (an
    // enum's first variant), which IRGen emits with no constructor to call (genZeroValue).
    // Unspecialized, it waits for its type.
    if (structType && structType->kind != TypeInfo::Kind::STRUCT && expr.call.args.empty()) {
        if (structType->kind == TypeInfo::Kind::TYPE_PARAM) return structType;
        if (types.hasScalarZero(structType)) {
            expr.call.resolvedCallable = nullptr;
            return structType;
        }
        diag.error(Strng("'") + Strng(structType->name.c_str()) + "()' has no default value: only a struct, a "
                   "number, bool, char, an enum without payloads or a pointer does (a variable "
                   "declared `T x;` is zero-initialized for any T)",
                   expr.getLocation(), "");
        return nullptr;
    }
    std::vector<TypeInfo::ConstPointer> argTypes;
    // The types the constructor is LOOKED UP by. An argument is a by-value copy, whose
    // top-level const is transparent: compatibilityBase strips it before any call's
    // conversion lookup, and so does this one. Kept, `P(t, k)` over two const locals would
    // find no `P(bool, i64)` where `f(t, k)` runs -- findConstructor's exact pass only ADDS const,
    // and must not drop it itself, since it also answers "is this a converting constructor"
    // for every call's overload resolution. `argTypes` keeps the const for the auto-ref
    // check (a const value bound to a `T*` is a write through it) and the diagnostic.
    std::vector<TypeInfo::ConstPointer> lookupTypes;
    // A function name with overloads (`F(dbl)`) has no type of its own: the constructor
    // parameter it is passed to chooses, as for any call (checkExprCallResolveFuncArgs).
    ISymbol baseName = CallableRegistry::extractBaseTypeName(structType);
    bool hasUnresolvedFuncArgs = false;
    // Each argument typed as an ordinary call types it: a literal from the slot type the
    // constructors agree on (an integer literal is the parameter's width, a buffer literal's
    // elements its element type). With no hint `Box([4])` would see an `int<1>` where `g([4])`
    // sees the `i64<1>` its `i64[]` parameter converts from.
    const AgreedSlotTypes agreed = peekAgreedSlotTypes(expr, baseName, ISymbol(), false);
    for (size_t i = 0; i < expr.call.args.size(); ++i) {
        auto& arg = expr.call.args[i];
        auto argType = checkExpr(*arg, argSlotHint(agreed, i, arg.get()));
        if (!argType && isUnresolvedFunctionName(*arg)) hasUnresolvedFuncArgs = true;
        else if (!argType) return nullptr;
        argTypes.push_back(argType);
    }
    if (!structType->genericBase.empty()) adaptGenericLiteralArgs(expr, baseName, structType, argTypes);
    if (hasUnresolvedFuncArgs) {
        TypeInfo::ConstPointer failed = nullptr;
        if (checkExprCallResolveFuncArgs(expr, baseName, structType, argTypes, failed)) return failed;
    }
    // A temporary is looked up as the `T&&` a move constructor takes (resolutionArgType).
    for (size_t i = 0; i < argTypes.size(); ++i) {
        auto argType = argTypes[i];
        auto byValue = argType->isConst() && argType->base ? argType->base : argType;
        lookupTypes.push_back(i < expr.call.args.size() && expr.call.args[i]
            ? resolutionArgType(*expr.call.args[i], byValue, baseName, std::nullopt, i, visibleHere())
            : byValue);
    }
    auto* ctor = callables.findConstructor(structType, lookupTypes);
    // A specialization is one that records the template it came from (a
    // deserialized one included: the arguments cross a .pmod).
    bool isGenericSpecialization = !structType->genericBase.empty();
    if (!ctor && isGenericSpecialization) {
        // Generic constructor: drive specialization through the same
        // overload-resolution + best-score path any other generic
        // call uses. The constructed type acts as the expected-return
        // hint so inference binds T even when arg types don't pin it
        // (e.g. zero-arg `Array<int>()`) or genericTypeArgs is empty
        // (deserialized specialization -> field-wise inference). Re-lookup
        // finds the freshly registered specialization.
        auto specMatch = trySpecializeGeneric(baseName, lookupTypes, structType);
        ctor = callables.findConstructor(structType, lookupTypes);
        if (!ctor && specMatch && specMatch.info
            && !specMatch.info->signature.empty()
            && specMatch.info->signature[0] == structType) {
            // findConstructor matches arg types EXACTLY, so it
            // misses a converting-ctor specialization whose param
            // differs from the arg (e.g. `Array<string>(<"a">)`:
            // char*<1> arg vs the specialized string<1> param via
            // the element converting ctor). trySpecializeGeneric
            // already did value-param + compatibility-aware
            // resolution and produced the correct ctor -- use it.
            ctor = specMatch.info;
        }
    }
    // `T()` on a struct that declares no zero-arg ctor: synthesize one and
    // re-resolve, the same materialize-then-re-lookup shape the generic
    // specialization above uses. `T x;` already zero-initializes, so the
    // value is well-defined; without this it would be reachable only in a
    // declaration and never in expression position, leaving no way to
    // reset a variable to zero mid-loop. Refused for NEEDS_INIT types, whose
    // whole point is that all-zero bytes are not a valid value -- those fall
    // through to the error below.
    if (!ctor && argTypes.empty()) {
        callables.synthesizeDefaultCtor(structType);
        ctor = callables.findConstructor(structType, lookupTypes);
        if (!ctor) {
            const CallableInfo* made = structType->unwrap()->defaultCtor;
            CTORDTOR_LOG("T() of " << structType->traceName() << " (constructors named '" << baseName.c_str()
                         << "') in unit '" << currentModuleName_.c_str()
                         << "': no constructor found after synthesis, which "
                         << (made ? std::string("cached ") + made->mangledName.c_str() : std::string("cached none")));
        }
    }
    // A CONSTRUCTOR CALL RESOLVES AS ANY CALL DOES: a constructor is an ordinary function named
    // after its type, so past the exact lookup it takes the same conversions a call of any
    // other function would -- here, among the overloads returning the type. findConstructor's
    // own fallback stays narrow on purpose (it also answers "is this a converting constructor"
    // for every call), so the call's conversions are applied here and only here. Without this,
    // `g([4])` would bind `g(i64[] const)` while `Box([4])` found no `Box(i64[] const)`.
    // NOT for a T made from a T: `string(s)` of a `string s` has nothing to convert -- a copy or
    // a move is the type's own path, never a conversion (the auto-ref'd copy constructor, or a
    // round trip through `string_view`, would otherwise resolve it), findConvertingCtor's rule.
    const bool fromItself = argTypes.size() == 1 && argTypes[0] &&
        TypeRegistry::withoutConst(argTypes[0]->isPointer() ? argTypes[0]->unwrap()->base : argTypes[0]) ==
            structType->unwrap();
    if (!ctor && !argTypes.empty() && !fromItself) {
        TypeInfo::ConstPointer built = structType->unwrap();
        std::vector<CallableInfo*> ctors;
        for (CallableInfo* info : callables.getOverloads(baseName)) {
            if (info->signature.empty() || info->signature[0] != built) continue;
            if (!built->module.empty() && info->module != built->module) continue;
            ctors.push_back(info);
        }
        // The candidates an ordinary call would collect (plain compatibility, then the
        // converting constructors that lift a buffer literal into a container parameter),
        // among the constructors; the cheapest, a concrete one before a specialization.
        std::vector<OverloadCandidate> candidates;
        collectOverloadCandidates(baseName, ctors, argTypes, ISymbol(), false, candidates);
        OverloadCandidate* best = nullptr;
        for (OverloadCandidate& c : candidates) {
            if (c.sig.empty() || c.sig[0] != built) continue;
            if (!best || c.cost < best->cost || (c.cost == best->cost && best->generic && !c.generic)) best = &c;
        }
        if (best) ctor = realizeCandidate(*best);
    }
    if (!ctor) {
        Strng msg = Strng("No matching constructor for '") + structType->name.c_str() + "' with argument types (";
        for (size_t i = 0; i < argTypes.size(); ++i) {
            if (i > 0) msg = msg + ", ";
            msg = msg + (argTypes[i] ? argTypes[i]->name.c_str() : "?");
        }
        msg = msg + ")";
        diag.error(msg, expr.getLocation(), "");
        return nullptr;
    }
    // Validate auto-ref arguments are lvalues. New-form ctor sig is
    // [returnT, ...userArgs], so sigOffset=1.
    if (!validateAutoRefArgs(ctor->signature, expr.call.args, argTypes, 1))
        return nullptr;
    expr.call.resolvedCallable = ownedCallable(ctor);
    // Re-check each arg against the resolved ctor's param type so
    // literals coerce to it -- esp. buffer/array literals, which
    // per-element converting-construct (`Array<string>(<"a","bb">)`:
    // the char*<2> arg becomes the string<2> param). Without this
    // IRGen would materialise the arg at its standalone type and
    // pass mismatched bytes. ctor sig is [retT, p1, ...] -> +1.
    for (size_t i = 0; i < expr.call.args.size()
                       && i + 1 < ctor->signature.size(); ++i) {
        // Only buffer/array literals need the re-check (per-element
        // converting construction to the param type). Re-checking
        // arbitrary already-checked arg exprs is unnecessary and
        // unsafe (re-entrant double-processing).
        if (expr.call.args[i]->kind == NodeKind::BUFFER_LITERAL)
            checkExpr(*expr.call.args[i], ctor->signature[i + 1]);
    }
    setInferredType(expr, structType);
    return structType;
}

ISymbol TypeChecker::resolveCallQualifier(Node& expr) {
    // Detect module-qualified calls upfront: Module.func(args)
    // Rewrite callee to plain IDENTIFIER and record the qualifier for filtering.
    // Locals shadow module names: skip if the object identifier is a local var
    // (in which case obj.func(args) falls through to the UFCS rewrite).
    ISymbol callQualifier;
    if (expr.call.callee->kind == NodeKind::MEMBER_ACCESS) {
        auto& ma = expr.call.callee->memberAccess;
        if (ma.object->kind == NodeKind::IDENTIFIER) {
            auto modIt = importedModules_.find(ma.object->identifier.name);
            bool known = (modIt != importedModules_.end());
            bool shadowed = lookup(ma.object->identifier.name, nullptr, ma.object->getLocation()) != nullptr;
            MACRO_LOG("qualdbg: CALL member-access obj='%s' member='%s' "
                      "inImportedModules=%d shadowedByLocal=%d imports=%zu",
                      ma.object->identifier.name.c_str(), ma.member.c_str(),
                      known ? 1 : 0, shadowed ? 1 : 0, importedModules_.size());
            if (known && !shadowed) {
                // The MODULE the name was imported as: candidates are filtered by their
                // module, which an alias (`import math as m`) is not.
                callQualifier = modIt->second.originalName;
                // RECORDED ON THE CALL, because the rewrite below DESTROYS the evidence:
                // it replaces the MEMBER_ACCESS with a bare identifier, and a bare
                // identifier cannot say which module named it. A node type-checked twice --
                // which grafted source is, once at comptime and again after splicing --
                // would otherwise arrive with nothing left to distinguish `mod.fn()` from
                // an unqualified `fn()`, and a name exported by several modules reads as
                // ambiguous. Stored rather than re-derived: guessing it back from "some
                // overload lives in that module" would also claim a module-qualified
                // GLOBAL (`math.sqrt`, a function_ptr value), which must be called THROUGH
                // rather than resolved against that module's functions.
                expr.call.moduleQualifier = callQualifier;
                expr.call.callee = Node::makeIdentifier(ma.member);
            }
        }
    } else if (expr.call.callee->kind == NodeKind::IDENTIFIER) {
        // The OTHER shape a qualified call can arrive in: the parser already folded
        // `Module.name` into a plain identifier carrying `.module`. If a spliced call
        // lands here with an EMPTY module while a hand-written one carries it, the
        // qualification was lost before type-check rather than inside it.
        MACRO_LOG("qualdbg: CALL ident='%s' module='%s' localScoped=%d",
                  expr.call.callee->identifier.name.c_str(),
                  expr.call.callee->identifier.module.empty()
                      ? "(none)" : expr.call.callee->identifier.module.c_str(),
                  expr.call.callee->identifier.localScoped ? 1 : 0);
    }

    // A CONSTRUCTOR call `Module.Type(args)` never had a MEMBER_ACCESS callee to
    // strip: the parser recognised `Module.Type` as a type and emitted a plain
    // identifier carrying the module. Seed the qualifier from it, so ctor calls
    // filter by module exactly like function calls do.
    //
    // Gated on the name actually being a TYPE in that module. A module-qualified
    // GLOBAL carries `identifier.module` too (`math.sqrt`, a function_ptr global),
    // and that is a value to be called THROUGH, not a name to resolve against the
    // module's functions -- qualifying it sends the lookup hunting for a function
    // `sqrt` in `math`, which does not exist.
    if (callQualifier.empty() && expr.call.callee->kind == NodeKind::IDENTIFIER
        && !expr.call.callee->identifier.module.empty()
        && callables.types().get(expr.call.callee->identifier.name,
                                 expr.call.callee->identifier.module) != nullptr) {
        callQualifier = expr.call.callee->identifier.module;
    }

    // A NODE CHECKED BEFORE ALREADY DECIDED THIS. Read the recorded answer rather than
    // working it out again from a shape the rewrite above deliberately flattened.
    if (callQualifier.empty() && !expr.call.moduleQualifier.empty()) {
        callQualifier = expr.call.moduleQualifier;
    }
    return callQualifier;
}

void TypeChecker::rewriteUfcsCall(Node& expr) {
    // Applied when callee is still MEMBER_ACCESS (not module-qualified).
    // Exception: if the member is a CALLABLE field, this is an indirect call
    // through that field, not UFCS.
    if (expr.call.callee->kind == NodeKind::MEMBER_ACCESS) {
        auto& ma = expr.call.callee->memberAccess;
        bool isCallableField = false;

        // Check if the object has a struct type with a callable field.
        // Type-check the object expression to get its type, then look up
        // the member. Works for identifiers, index expressions, nested
        // member access, pointer-to-struct, etc.
        {
            auto objType = checkExpr(*ma.object, nullptr);
            if (objType) {
                // unwrap / pointee, never the raw `base`: a const struct, or a pointer to
                // one, is a CONST_ wrapper whose `base` is not what it looks through.
                auto structType = objType->unwrap();
                while (structType->isPointer()) {
                    structType = structType->pointee();
                }
                if (structType->kind == TypeInfo::Kind::STRUCT) {
                    for (size_t fi = 0; fi < structType->fields.size(); ++fi) {
                        if (structType->fields.names[fi] == ma.member &&
                            structType->fields.types[fi] &&
                            // `isCallable` rather than `kind == FUNCTION_PTR`:
                            // the CALLABLE trait bit is set by registerFunctionPointer,
                            // registerLambda AND registerClosure, and a kind test
                            // covers one of the three callable field types: a
                            // closure field would lose to UFCS and produce
                            // "Undefined variable '<field>'" for the ordinary
                            // `pq.less(a, b)` on a struct that stores its comparator.
                            // Ask the ONE predicate instead of re-deriving it from a
                            // kind list that a fourth callable kind would silently
                            // outdate.
                            types.isCallable(structType->fields.types[fi])) {
                            isCallableField = true;
                            break;
                        }
                    }
                }
            }
        }

        if (!isCallableField) {
            ISymbol funcName = ma.member;
            int maLine = expr.call.callee->line;
            int maColumn = expr.call.callee->column;
            // Move the object expression out before replacing callee
            auto objExpr = std::move(ma.object);
            // Prepend object as first argument
            expr.call.args.insert(expr.call.args.begin(), std::move(objExpr));
            // Replace callee with plain identifier
            expr.call.callee = Node::makeIdentifier(funcName);
            expr.call.callee->identifier.fromUfcs = true;
            // Carry the member access's position onto the synthesized node.
            // `makeIdentifier` leaves line/column at 0, and a later failure
            // reports THIS node's location -- so without it an unresolvable UFCS
            // call would point at "line 1, column 0" (rendered as the file's first
            // line, typically a comment) instead of the call the user wrote.
            expr.call.callee->line = maLine;
            expr.call.callee->column = maColumn;
        }
    }
}

TypeInfo::ConstPointer TypeChecker::checkExprCall(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Emit a Function-kind resolution for the CALL node and (when the
    // callee is a plain IDENTIFIER) for the callee node too. The CALL
    // case has many return paths; using a destructor guarantees we
    // record exactly once regardless of which branch returned, and
    // it captures the final value of `expr.call.resolvedCallable`.
    //
    // The IDENTIFIER record is the one `find_node_at` actually lands
    // on for cursor-on-name (smaller range than the enclosing CALL),
    // so without it goto-def / hover refinement would miss every
    // function call site -- the regular IDENTIFIER case at the
    // `checkExpr` switch above is bypassed when the IDENTIFIER is
    // the callee of a CALL.
    struct CallResolutionGuard {
        std::vector<ResolutionRecord>* sink;
        const Node& node;
        ~CallResolutionGuard() {
            if (!sink) return;
            auto* ci = node.call.resolvedCallable;
            if (!ci) return;
            ISymbol typeName = node.call.inferredType ? node.call.inferredType->name : ISymbol();
            ResolutionRecord rec;
            rec.node       = &node;
            rec.kind       = static_cast<int>(ResolutionKind::Function);
            rec.declModule = ci->module;
            rec.typeName   = typeName;
            sink->push_back(rec);
            if (node.call.callee && node.call.callee->kind == NodeKind::IDENTIFIER) {
                rec.node = node.call.callee.get();
                sink->push_back(std::move(rec));
            }
        }
    };
    CallResolutionGuard _callResEmit{resolutionOut_, expr};

    // An imported concrete inlinable arrives with its body parked off
    // declAst. Once the call is fully resolved, re-type-check that body in
    // this consumer (clone+strip+check*) so its callees rebind and declAst
    // is set -- then IRGen splices instead of emitting a CALL. A destructor
    // runs this on every return path against the final resolvedCallable;
    // the recheck is transitive (a rechecked body's own calls hit this same
    // CALL case and recurse) and idempotent.
    TransportedInlineRecheck _concreteInlineRecheck{this, expr.call.resolvedCallable};

    std::vector<const Node*> callArgs;
    for (const auto& a : expr.call.args) callArgs.push_back(a.get());
    ByValueArgCopyCheck _byValueArgCopyCheck{this, expr.call.resolvedCallable, std::move(callArgs)};

    // Handle explicit constructor call: Type(args...)
    if (expr.call.isConstructorCall) return checkExprCallConstructor(expr);

    ISymbol callQualifier = resolveCallQualifier(expr);

    // `.name(args)` -- script-local qualifier at the call site: resolve `name` in the
    // current unit (NO_MODULE) ONLY -- the escape hatch for a local that collides with
    // an import. The peer of the `Module.func(args)` path above; distinct from an
    // unqualified call (which searches every module and errors on a cross-module tie).
    bool callLocalOnly = (expr.call.callee->kind == NodeKind::IDENTIFIER
                          && expr.call.callee->identifier.localScoped);

    // UFCS: obj.func(args) -> func(obj, args)
    rewriteUfcsCall(expr);

    const Node& callee = *expr.call.callee;
    const bool asksForFunction = callLocalOnly || !callQualifier.empty() ||
        (callee.kind == NodeKind::IDENTIFIER && !callee.identifier.explicitTypeArgs.empty());
    if (callee.kind == NodeKind::IDENTIFIER &&
        (asksForFunction || !callsLocalValue(callee.identifier.name))) {
        bool fellThrough = false;
        TypeInfo::ConstPointer identResult =
            checkExprCallIdentifier(expr, callQualifier, callLocalOnly, fellThrough);
        if (!fellThrough) return identResult;
    }
    return checkExprCallVariableCallee(expr, expectedType);
}

// Resolve a call whose callee is a plain IDENTIFIER: the actor/coroutine
// intrinsics that need context-dependent typing, explicit type arguments,
// function-valued arguments, and finally unified overload resolution.
//
// Returns checkExprCall's result directly, so the 30 `return` statements in the
// body below keep their original meaning. `fellThrough` is the out-of-band
// signal for "identifier resolution did not claim this call, try the
// variable-based path" -- the one exit that is NOT a return.
TypeInfo::ConstPointer TypeChecker::checkExprCallIdentifier(
    Node& expr, ISymbol callQualifier, bool callLocalOnly, bool& fellThrough) {
    ISymbol name = expr.call.callee->identifier.name;

    TypeInfo::ConstPointer claimed = nullptr;
    if (checkExprCallContextIntrinsics(expr, name, claimed)) return claimed;

    AgreedSlotTypes agreed = peekAgreedSlotTypes(expr, name, callQualifier, callLocalOnly);

    std::vector<TypeInfo::ConstPointer> argTypes;
    bool hasUnresolvedFuncArgs = false;
    if (!checkExprCallIdentifierArgs(expr, name, agreed, argTypes, hasUnresolvedFuncArgs)) return nullptr;

    adaptOpenSlotLiteralArgs(expr, name, agreed, callQualifier, callLocalOnly, argTypes);
    adaptGenericLiteralArgs(expr, name, nullptr, argTypes);

    // Handle compile-time type intrinsics via table lookup
    if (const auto* comptime = callables.comptimeIntrinsicFor(expr)) {
        if (expr.call.args.size() == comptime->runtimeArgs()) {
            auto returnType = comptime->signature[0];
            setInferredType(expr, returnType);
            // Folded after the check is over, when the traits this unit's functions give a type
            // must be there already: asked for now.
            if (name == ISYM("hasTrait") && expr.call.args[0]->kind == NodeKind::STRING_LITERAL) {
                TypeInfo::ConstPointer asked = expr.call.callee->identifier.explicitTypeArgs[0];
                expr.call.askedFrom = askingScope();
                if (asked && !asked->hasUnresolvedTypeParams()) {
                    try {
                        callables.typeHasTrait(asked, expr.call.args[0]->stringLiteral.value, *expr.call.askedFrom);
                    } catch (const std::runtime_error& e) {
                        diag.error(e.what(), expr.getLocation(), "");
                    }
                }
            }
            return returnType;
        }
    }

    // Handle destroy(T* ptr) intrinsic -- calls destructor on pointed-to value
    if (name == ISYM("destroy") && expr.call.args.size() == 1) {
        if (argTypes[0] && argTypes[0]->isPointer()) {
            auto& b = callables.types().builtins();
            setInferredType(expr, b.t_void);
            return b.t_void;
        }
    }

    if (name == sym::ID_BIT_CAST) return checkBitCast(expr, argTypes);

    // Handle explicit type args in call: name<Type>(args)
    if (!expr.call.callee->identifier.explicitTypeArgs.empty()) {
        return checkExprCallExplicitTypeArgs(expr, name, callQualifier, argTypes);
    }

    // --- Resolve unresolved function-name arguments ---
    // When an argument is an ambiguous function name (multiple overloads),
    // use each callee overload's parameter type to disambiguate.
    if (hasUnresolvedFuncArgs) {
        TypeInfo::ConstPointer resolvedResult = nullptr;
        if (checkExprCallResolveFuncArgs(expr, name, nullptr, argTypes, resolvedResult))
            return resolvedResult;
    }

    // --- Unified overload resolution --- (its own function; see below)
    return checkExprCallOverloadResolve(expr, name, argTypes, callQualifier,
                                        callLocalOnly, fellThrough);
}

// checkExprCallIdentifier phase: the intrinsics whose typing depends on context (recv, send,
// receive, on_signal). Returns true when it decided the call, with the result in `out`.
bool TypeChecker::checkExprCallContextIntrinsics(Node& expr, ISymbol name,
                                                 TypeInfo::ConstPointer& out) {
    // Special handling for recv() - context-dependent return type
    if (name == ISYM("recv") && expr.call.args.empty()) {
        auto recvType = intrinsic_recv(expr);
        if (recvType) {
            // Build function type: () -> recvType
            TypeInfo::Signature sig = {recvType, callables.types().builtins().t_void};
            auto funcType = callables.types().registerFunctionPointer(sig);
            expr.call.callee->identifier.inferredType = funcType;
            // Find or create CallableInfo for recv with the determined return type
            // The internal __coro_recv is registered; use it as the resolved callable
            expr.call.resolvedCallable = ownedCallable(callables.builtins().coro_recv);
            setInferredType(expr, recvType);
        }
        out = recvType;
        return true;
    }

    // send / alive / kill / wait_for_actor for actors are NOT special-cased here.
    // registerActorIntrinsics installs per-actor (actor<X>*, ...) overloads at
    // actor declaration time, so normal overload resolution finds them -- including
    // standard auto-ref / auto-deref bridging actor<X>** -> actor<X>* etc. IRGen
    // recognises the resolved per-actor callable by name + actor-pointer first
    // arg and lowers to the underlying __actor_send / __actor_alive / __actor_kill
    // / __actor_wait builtin. Coroutine `send` is registered analogously by
    // registerCoroutineIntrinsics and falls through to the same overload path.
    //
    // Pre-resolution check for "actor has no receives clause" -- the per-actor
    // `send` overload is gated on messageType in registerActorIntrinsics, so
    // without it resolution falls through to a generic "Undefined function"
    // error. Emit a focused diagnostic. Move-tracking on the message arg is
    // the resolved send's movesOwningArgs (checkByValueArgsCopyable).
    if (name == ISYM("send") && expr.call.args.size() == 2) {
        auto t0 = checkExpr(*expr.call.args[0], nullptr);
        if (isActorPtr(t0)) {
            auto* actorT = t0->base;
            if (!actorT->messageType()) {
                diag.error(Strng("send() target actor '") + actorT->name.c_str() +
                           "' does not accept messages (no 'receives' clause)",
                           expr.getLocation(), "");
                out = nullptr;
                return true;
            }
        }
    }

    // `receive(&t)` and `receive(&t, timeout)` are registered per-actor
    // via registerActorIntrinsics, so they're globally visible whenever
    // any actor receives type T. Without a guard here, a regular
    // non-actor function calling `receive(&t)` would type-check fine
    // and only fail at runtime ("not in actor context"). Gate at
    // compile time: must be inside an actor function whose `receives`
    // clause matches the destination type.
    // `receive()` and `receive(&t, timeout)` both register per-actor
    // callables (registerActorIntrinsics). Without a guard, a non-
    // actor function calling `receive()` would type-check fine
    // (since the registry has overloads) and only fail at runtime.
    // Gate at compile time: must be inside an actor function whose
    // `receives` clause matches.
    //
    // The 0-arg overload's return type IS the message type. With
    // multiple actors that have *different* receives types, we'd
    // have several `receive() -> M_i` overloads -- overload
    // resolution by arg types alone can't pick one (all have zero
    // args). Resolve manually here by matching each candidate's
    // return type against `currentMessageType`. Standard overload
    // resolution still handles the timed (M*, i64) form because
    // its first param is M*, which is unique per actor.
    if (name == ISYM("receive")) {
        if (!inActor) {
            diag.error("receive() can only be used inside actor functions",
                       expr.getLocation(), "");
            out = nullptr;
            return true;
        }
        if (!currentMessageType) {
            diag.error("receive() requires actor declared with 'receives' clause",
                       expr.getLocation(), "");
            out = nullptr;
            return true;
        }
        if (expr.call.args.size() == 0) {
            // Pick the per-actor `receive() -> currentMessageType`.
            const auto overloads = callables.overloadsIn(ISYM("receive"), visibleHere());
            CallableInfo* match = nullptr;
            for (auto* c : overloads) {
                if (c->signature.size() != 2) continue;        // [ret, void]
                if (c->signature[1] != callables.types().builtins().t_void) continue;
                if (c->signature[0] != currentMessageType) continue;
                match = c;
                break;
            }
            if (!match) {
                diag.error("internal: no per-actor receive() overload registered for the current message type",
                           expr.getLocation(), "");
                out = nullptr;
                return true;
            }
            expr.call.resolvedCallable = ownedCallable(match);
            setInferredType(expr, currentMessageType);
            if (expr.call.callee->kind == NodeKind::IDENTIFIER) {
                expr.call.callee->identifier.inferredType = currentMessageType;
            }
            out = currentMessageType;
            return true;
        }
        if (expr.call.args.size() != 2) {
            diag.error("receive() expects either no arguments (block until message) or (M* out, int timeout_ms)",
                       expr.getLocation(), "");
            out = nullptr;
            return true;
        }
        // 2-arg form: validate destination type matches receives type.
        // Standard overload resolution will pick the timed overload.
        auto outArgType = checkExpr(*expr.call.args[0], nullptr);
        if (outArgType && outArgType->isPointer() &&
            outArgType->base != currentMessageType) {
            diag.error(Strng("receive() destination must be ") +
                       currentMessageType->name.c_str() +
                       "* (the actor's `receives` type)",
                       expr.getLocation(), "");
            out = nullptr;
            return true;
        }
    }

    // Special handling for on_signal(Signal, closure) -- registers signal handler
    if (name == ISYM("on_signal") && expr.call.args.size() == 2) {
        auto sigType = checkExpr(*expr.call.args[0], nullptr);
        auto closureType = checkExpr(*expr.call.args[1], nullptr);

        if (sigType && sigType->name != ISYM("Signal")) {
            diag.error("on_signal() first argument must be a Signal value", expr.getLocation(), "");
        }
        if (closureType && !closureType->isClosure()) {
            diag.error("on_signal() second argument must be a closure", expr.getLocation(), "");
        }

        auto& b = callables.types().builtins();
        TypeInfo::Signature sig = {b.t_void, b.t_int, b.t_byte_ptr};
        auto funcType = callables.types().registerFunctionPointer(sig);
        expr.call.callee->identifier.inferredType = funcType;
        expr.call.resolvedCallable = ownedCallable(callables.get(ISYM("on_signal@int@u8*"), sym::BUILTIN));
        setInferredType(expr, b.t_void);
        out = b.t_void;
        return true;
    }
    return false;
}

// The value type of the generics' parameter `i` as the arguments before it deduce it, when
// every generic candidate deduces the same one: `push(__comp_result, [...])` (`push(Array<T>,
// const T)` and `push(Array<T>, T&&)`) gives the nested comprehension the element type of the
// Array its first argument is. A candidate the earlier arguments do not fit is not one. A
// top-level const and `&&` are dropped: the argument builds a value. Null when a candidate
// cannot deduce it yet, or two disagree.
TypeInfo::ConstPointer TypeChecker::deducedSlotType(const AgreedSlotTypes& agreed,
                                                    const std::vector<TypeInfo::ConstPointer>& argTypes,
                                                    size_t i) {
    TypeInfo::ConstPointer agreedType = nullptr;
    for (const CallableInfo* generic : agreed.generics) {
        const auto& sig = generic->signature;
        if (i + 1 >= sig.size() || !dependsOnTemplateParam(sig[i + 1])) return nullptr;
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
        bool viable = true;   // the arguments before slot i fit this candidate's parameters
        for (size_t j = 0; j < argTypes.size() && j < i && j + 1 < sig.size() && viable; ++j) {
            if (argTypes[j]) viable = inferArgument(sig[j + 1], argTypes[j], bindings);
        }
        if (!viable) continue;
        if (bindings.empty()) return nullptr;
        TypeInfo::ConstPointer t = callables.types().substituteType(sig[i + 1], bindings, generic->module, nullptr);
        if (!t || dependsOnTemplateParam(t)) return nullptr;
        if (t->isConst()) t = t->base;
        if (t->kind == TypeInfo::Kind::RVALUEREF) t = t->base;
        if (t->isConst()) t = t->base;
        if (agreedType && agreedType != t) return nullptr;
        agreedType = t;
    }
    return agreedType;
}

TypeInfo::ConstPointer TypeChecker::argSlotHint(const AgreedSlotTypes& agreed, size_t i, const Node* arg) const {
    auto slotT = agreed.types[i];
    // A numeric slot's type is withheld from a computed argument, which keeps its own type. A
    // `#graft` is not computed: its handler asks for the slot's type (expected_type()), and
    // withheld it saw none at `take(#graft h())` while `int x = #graft h();` saw int.
    const bool graft = arg && arg->kind == NodeKind::GRAFT_DIRECTIVE;
    if (slotT && !graft && !builtFromLiterals(arg) && callables.types().isNumeric(slotT)) slotT = nullptr;
    return slotT;
}

// checkExprCallIdentifier phase: the per-slot types every viable overload agrees on.
AgreedSlotTypes TypeChecker::peekAgreedSlotTypes(Node& expr, ISymbol name, ISymbol callQualifier,
                                                 bool callLocalOnly) {
    // Per-slot expected type, peeked from the callable's non-generic
    // overload set BEFORE the arg loop runs. A slot gets a concrete
    // expected type only when every viable candidate (matching name,
    // arity, and call qualifier) agrees on its param type. The arg
    // loop passes this into `checkExpr` so a context-needing splice
    // (`.{...}` and friends -- anything reading `expected_type()`)
    // sees the real type on its first and only evaluation. Slots
    // where candidates diverge stay null and follow the existing
    // no-context behaviour: at a `.{...}` slot the handler emits
    // its "requires a context type" diagnostic, and the user has
    // to disambiguate (e.g., `f(RunOpts{...})` with the prefix).
    //
    // Cheap when there are no candidates / no `.{...}` arg / param
    // types diverge; the only real work is one pass over the
    // overload set up front.
    size_t nargs = expr.call.args.size();
    AgreedSlotTypes agreed(nargs);
    {
        const auto overloads = callables.overloadsIn(name, visibleHere());
        auto t_void = callables.types().builtins().t_void;
        // A GENERIC candidate counts too: at a slot naming one of its type parameters
        // it takes any type, so nothing is agreed there. Skipping generics would make the
        // agreement depend on which SPECIALIZATIONS had been instantiated -- they
        // register as ordinary overloads -- so after `push(double[], 1.5)` the slot
        // would agree on `double`, and `push(int[], 0)` would type its literal as a double
        // and match nothing: the order-dependence the arg loop below excludes for computed
        // arguments, reaching literals through this table.
        for (auto* info : overloads) {
            if (!callQualifier.empty() && !belongsToModule(info, callQualifier)) continue;
            if (callLocalOnly && !info->module.empty()) continue;   // `.name` -- local only
            size_t pcount = info->signature.size() - 1;
            if (pcount == 1 && info->signature[1] == t_void) pcount = 0;
            if (pcount != nargs) continue;
            if (info->isGeneric()) agreed.generics.push_back(info);
            for (size_t i = 0; i < nargs; ++i) {
                const auto pt = info->signature[i + 1];
                if (info->isGeneric() && dependsOnTemplateParam(pt)) agreed.open(i);
                else agreed.absorb(pt, i);
            }
        }
        // No function overloads -- peek a callable-variable's signature
        // (function pointer in a local) so a `.{...}` arg sees the right
        // expected_type() on its only eval. Operator()-on-struct callers
        // are handled in the STRUCT-callable fallback below; this arm
        // covers function-pointer variables, which would otherwise hit
        // pass-1 with `agreed.types` all-null and early-return.
        if (overloads.empty()) {
            auto varType = lookup(name, nullptr, expr.getLocation());
            if (varType && types.isCallable(varType)) {
                const auto& sig = varType->fields.types;
                if (sig.size() >= 2) {
                    size_t pcount = sig.size() - 1;
                    if (pcount == 1 && sig[1] == t_void) pcount = 0;
                    if (pcount == nargs) {
                        for (size_t i = 0; i < nargs; ++i) agreed.absorb(sig[i + 1], i);
                    }
                }
            } else if (varType && varType->kind == TypeInfo::Kind::STRUCT) {
                // Struct value being called -> user-defined operator()
                // resolves it. Peek the `OP_CALL_OP` overloads whose
                // receiver type matches `varType` and intersect param
                // types at slot i+2 (sig is [ret, receiver, arg1, ...]).
                auto opcallOvls = callables.getOperatorOverloads(sym::OP_CALL_OP, Fixity::INDEX);
                for (auto* info : opcallOvls) {
                    const auto& sig = info->signature;
                    if (sig.size() < 2) continue;
                    if (sig.size() - 2 != nargs) continue;
                    if (callables.types().compatibility(varType, sig[1]) < 0) continue;
                    for (size_t i = 0; i < nargs; ++i) agreed.absorb(sig[i + 2], i);
                }
            }
        }
    }
    return agreed;
}

// checkExprCallIdentifier phase: type-check the arguments. Args that are ambiguous function names
// (multiple callable overloads) return nullptr without error -- the overload resolution
// afterwards disambiguates via parameter types. Returns false on a real argument error.
bool TypeChecker::checkExprCallIdentifierArgs(Node& expr, ISymbol name, const AgreedSlotTypes& agreed,
                                              std::vector<TypeInfo::ConstPointer>& argTypes,
                                              bool& hasUnresolvedFuncArgs) {
    // Type-check arguments. Args that are ambiguous function names
    // (multiple callable overloads) return nullptr without error -- the
    // overload resolution below will disambiguate via parameter types.
    for (size_t i = 0; i < expr.call.args.size(); ++i) {
        auto& arg = expr.call.args[i];
        // A NUMERIC EXPECTED TYPE REACHES A LITERAL AND NOTHING ELSE.
        //
        // A literal has no type of its own, so giving it one here is the
        // size-polymorphism of literals (`f(1011)` binding a `u16` param)
        // and it cannot be circular -- a literal constrains no overload
        // either way.
        //
        // A computed argument DOES have a type, and pushing one in retypes
        // it (`m | 126` on a `u8` slot would become u8, literal and all).
        // That is circular -- choosing an overload needs the argument's
        // type, and this would make the argument's type depend on the
        // candidates -- and ORDER-DEPENDENT, because `agreed.types` is built
        // from the already-registered NON-GENERIC overloads, a set that grows
        // as generic specializations are instantiated: `push(out, m | 126)`
        // on a `u8[]` would compile or not depending on whether an earlier
        // call had instantiated push(Array<u8>,u8).
        //
        // So a narrowing of a computed expression must be written --
        // `u8(m | 126)` -- per "narrowing is explicit". Literals are
        // untouched.
        // A SIGNED literal is still a literal (isLiteralish): refusing
        // `-2147483648` context would type it i64 (the value does not fit a
        // positive int) and break every `f(-2147483648)` against an `int` param.
        // So is arithmetic over literals alone (builtFromLiterals): `1.0 / 60.0`
        // has no typed value in it either, and takes a float parameter as the
        // same expression takes a float declaration.
        auto slotT = argSlotHint(agreed, i, arg.get());
        if (!slotT && takesContextType(*arg)) slotT = deducedSlotType(agreed, argTypes, i);
        auto argType = checkExpr(*arg, slotT);
        // The argument half of the resolution trace. The route the resolver
        // reports says WHICH candidate won; this says why the argument had
        // the type it was matched on.
        OVERLOAD_LOG("  " << name.c_str() << " arg" << i << ": slot="
            << (agreed.types[i] ? CallableRegistry::renderTypeName(agreed.types[i])
                                     : std::string("<none>"))
            << (slotT != agreed.types[i] ? " (withheld: computed numeric)" : "")
            << " -> " << (argType ? CallableRegistry::renderTypeName(argType)
                                  : std::string("<unresolved>")));
        if (!argType) {
            if (isUnresolvedFunctionName(*arg)) {
                hasUnresolvedFuncArgs = true;
                argTypes.push_back(nullptr);  // placeholder
                continue;
            }
            return false;  // real error
        }
        argTypes.push_back(resolutionArgType(*arg, argType, name, std::nullopt, i, visibleHere()));
    }
    return true;
}

// checkExprCallIdentifier phase: a literal argument whose slot the overloads did not agree on
// takes the parameter type the overloads its OTHER arguments allow agree on.
//
// peekAgreedSlotTypes runs before any argument is typed, so it counts every overload of the
// call's arity, and a generic taking any type at a slot leaves it open -- deliberately, so a
// literal is not typed from whichever specializations happen to exist. An open slot gave a
// literal its default type, and a `0.0` to a `float` parameter (or a `5` to a `u16`) matched
// nothing once a generic of the same arity existed, even one its other arguments rule out
// (`sprite(b, layer, tex, src, dst, tint, 0.0)` beside a generic `sprite(..., const Atlas*,
// Id, ...)`). With the other arguments typed, the overloads they allow are known: where those
// agree on a numeric type the literal's default type does not convert to, the literal takes it
// (the size-polymorphism of literals, as a hint would have given it). A generic still allowed
// that takes any type there keeps the slot open, for adaptGenericLiteralArgs to bind.
void TypeChecker::adaptOpenSlotLiteralArgs(Node& expr, ISymbol name, const AgreedSlotTypes& agreed,
                                           ISymbol callQualifier, bool callLocalOnly,
                                           std::vector<TypeInfo::ConstPointer>& argTypes) {
    const size_t nargs = argTypes.size();
    std::vector<bool> open(nargs, false);
    bool anyOpen = false;
    for (size_t i = 0; i < nargs; ++i) {
        open[i] = !agreed.types[i] && argTypes[i] && builtFromLiterals(expr.call.args[i].get()) &&
                  callables.types().isNumeric(argTypes[i]);
        anyOpen = anyOpen || open[i];
    }
    if (!anyOpen) return;

    const auto t_void = callables.types().builtins().t_void;
    AgreedSlotTypes left(nargs);
    for (auto* info : callables.overloadsIn(name, visibleHere())) {
        if (!callQualifier.empty() && !belongsToModule(info, callQualifier)) continue;
        if (callLocalOnly && !info->module.empty()) continue;   // `.name` -- local only
        size_t pcount = info->signature.size() - 1;
        if (pcount == 1 && info->signature[1] == t_void) pcount = 0;
        if (pcount != nargs) continue;
        bool allowed = true;
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> bound;
        for (size_t j = 0; j < nargs && allowed; ++j) {
            if (open[j] || !argTypes[j]) continue;   // a literal here, or a name resolved later
            const auto pt = info->signature[j + 1];
            if (info->isGeneric())
                allowed = inferArgument(pt, argTypes[j], bound);
            else
                allowed = callables.types().argumentCompatibility(argTypes[j], pt) >= 0 ||
                          findConvertingCtor(pt, argTypes[j], nullptr);
        }
        if (!allowed) continue;
        for (size_t i = 0; i < nargs; ++i) {
            if (!open[i]) continue;
            const auto pt = info->signature[i + 1];
            if (info->isGeneric() && dependsOnTemplateParam(pt)) left.open(i);
            else left.absorb(pt, i);
        }
    }
    for (size_t i = 0; i < nargs; ++i) {
        const auto pt = left.types[i];
        if (!open[i] || !pt || !callables.types().isNumeric(pt) ||
            callables.types().compatibility(argTypes[i], pt) >= 0)
            continue;
        if (auto adapted = checkExpr(*expr.call.args[i], pt)) {
            OVERLOAD_LOG("  " << name.c_str() << " arg" << i << ": open slot, the overloads the other "
                         "arguments allow agree on " << CallableRegistry::renderTypeName(pt)
                         << ": the literal takes it");
            argTypes[i] = adapted;
        }
    }
}

// checkExprCallIdentifier phase: re-check literal arguments against a generic callee's bound
// parameter types.
void TypeChecker::adaptGenericLiteralArgs(Node& expr, ISymbol name, TypeInfo::ConstPointer constructed,
                                          std::vector<TypeInfo::ConstPointer>& argTypes) {
    // Generic literal adaptation. A numeric literal arg to a generic
    // callee was checked against the abstract type-param `$0` (not a
    // concrete numeric type), so it kept its default `int`/`double` --
    // even though another arg pins `$0` to e.g. `u16`. That would leave
    // `push(Array<u16>, 0)` unresolvable without a `u16(0)` cast. Bind
    // the type params from the NON-literal args, then re-check each
    // literal arg with the substituted concrete param type so it
    // adapts via the size-polymorphic-literal rule (see the LITERAL
    // case in checkExpr). This also updates the literal node's own
    // type, so IRGen emits it at the param width.
    //
    // A BUFFER literal adapts the same way: `push(rows, ["a", "bb"])` on a
    // `string[][]` would check the literal with no context, as `char*<2>`, and no
    // container converts from that. Against the bound `const Array<string>` its
    // elements become strings (checkExprBufferLiteral takes the element type from
    // the container's `element_type`), so it is the `string<2>` Array<string> is
    // made from. Without this the call would be refused, or, once something else had
    // made that constructor, accepted here and refused by IRGen.
    //
    // A numeric literal is anything builtFromLiterals accepts, as for a non-generic callee
    // (argSlotHint): a signed `-1`, a choice `c ? 255 : 0`, a sum `200 + 55`. Only a bare
    // LITERAL node used to adapt, so `push(Array<u8>, c ? 255 : 0)` stayed `int` and matched
    // nothing.
    auto isLiteralArg = [](const Node& a) {
        return builtFromLiterals(&a) || a.kind == NodeKind::BUFFER_LITERAL;
    };
    bool anyLit = false;
    for (auto& a : expr.call.args)
        if (isLiteralArg(*a)) { anyLit = true; break; }
    if (anyLit) {
        for (auto* g : callables.genericsIn(name, visibleHere())) {
            if (g->arity() != static_cast<int>(argTypes.size())) continue;
            std::unordered_map<ISymbol, TypeInfo::ConstPointer> b;
            // A constructor call names the type it builds, which binds the template's
            // parameters before any argument does: `Vf(0.5, 0.25)` with `using Vf = V<float>`
            // is `V<float>`'s constructor, so its literals are floats, as in `V<float>(0.5, 0.25)`.
            bool ok = !constructed || inferArgument(g->signature[0], constructed, b);
            for (size_t i = 0; ok && i < argTypes.size(); ++i) {
                if (isLiteralArg(*expr.call.args[i])) continue;
                if (!argTypes[i] ||
                    !inferArgument(g->signature[i + 1], argTypes[i], b)) {
                    ok = false; break;
                }
            }
            if (!ok) continue;
            bool adaptedAny = false;
            for (size_t i = 0; i < argTypes.size(); ++i) {
                if (expr.call.args[i]->kind == NodeKind::BUFFER_LITERAL) {
                    // This call's bindings only: valueParamBindings_ holds the value parameters
                    // the LAST call inferred, and through it `int<N>` would become that call's
                    // `int<4>`, whose size the literal would then take.
                    auto pt = types.substituteType(g->signature[i + 1], b, g->module, nullptr);
                    // A parameter the other arguments did not bind (`int<N>` with N free, or
                    // a bare T) is the literal's to bind, by deduction, not to adapt to.
                    if (!pt || !argTypes[i] || !argTypes[i]->isBuffer() || pt->hasUnresolvedParams() ||
                        callables.types().compatibility(argTypes[i], pt) >= 0)
                        continue;
                    // Only where each element converts to the container's element type, so a
                    // generic this call does not choose cannot leave a diagnostic behind.
                    auto target = pt->unwrap();
                    auto targetElem = target->isBuffer() ? target->base : target->getTypeAlias(ISYM("element_type"));
                    auto elem = argTypes[i]->base;
                    if (!targetElem || !elem ||
                        !(typesCompatible(elem, targetElem) || findConvertingCtor(targetElem, elem, nullptr)))
                        continue;
                    if (auto adapted = checkExpr(*expr.call.args[i], pt)) {
                        argTypes[i] = adapted;
                        adaptedAny = true;
                    }
                    continue;
                }
                if (!builtFromLiterals(expr.call.args[i].get())) continue;
                auto pt = types.substituteType(g->signature[i + 1], b, g->module, &valueParamBindings_);
                // Adapt ONLY when the literal's default type does not
                // already convert to the bound param -- i.e. a genuine
                // narrowing (int -> u16) where the literal's
                // size-polymorphism is load-bearing. A widening case
                // (int -> size_t) converts implicitly, so leave it be.
                if (pt && callables.types().isNumeric(pt) &&
                    callables.types().compatibility(argTypes[i], pt) < 0) {
                    if (auto adapted = checkExpr(*expr.call.args[i], pt)) {
                        argTypes[i] = adapted;
                        adaptedAny = true;
                    }
                }
            }
            if (adaptedAny) break;  // first generic whose non-lit args bind wins
        }
    }
}

// checkExprCallIdentifier phase: a call written with explicit type arguments, name<Type>(args).
TypeInfo::ConstPointer TypeChecker::checkExprCallExplicitTypeArgs(
    Node& expr, ISymbol name, ISymbol callQualifier, const std::vector<TypeInfo::ConstPointer>& argTypes) {
    const auto& explicitArgs = expr.call.callee->identifier.explicitTypeArgs;
    const VisibleSet scope = scopeOfName(expr.call.callee->identifier, callQualifier);
    auto match = explicitArgsChooseByArguments(name, explicitArgs, scope)
        ? trySpecializeGeneric(name, argTypes, nullptr, scope, std::nullopt, explicitArgs)
        : specializeGenericExplicit(name, explicitArgs, scope);
    if (match) {
        // A SPECIALIZATION, NOT THE TEMPLATE. If the mangle cannot separate
        // the two, `callables.get` hands back the GENERIC and every check
        // below passes -- the call is emitted against an uninstantiated
        // template and dies in the interpreter with "CALL: GENERIC cannot be
        // called directly", naming an instruction index and no source line.
        // This check makes such a mangle hole report itself here, against
        // the call the user wrote, instead of there.
        if (match.info && match.info->kind == CallableInfo::ImplKind::GENERIC) {
            diag.error(Strng("Call to '") + name.c_str() +
                       "' resolved to the uninstantiated generic rather than a "
                       "specialization -- its type arguments cannot be told apart "
                       "in the mangled name", expr.getLocation(), "");
            return nullptr;
        }
        if (match.returnType != match.info->returnType())
            throw std::logic_error(std::string("explicit specialization of '") + name.c_str() +
                                   "': the match's return type is not its callable's");
        // A bare function name an overload set left unresolved takes the overload this
        // specialization's parameter names (checkExprCallResolveFuncArgs skips generics,
        // which is every callee of this path).
        std::vector<TypeInfo::ConstPointer> args = argTypes;
        for (size_t i = 0; i < args.size() && i < expr.call.args.size(); ++i) {
            Node& arg = *expr.call.args[i];
            if (args[i] || arg.kind != NodeKind::IDENTIFIER || i + 1 >= match.info->signature.size()) continue;
            CallableInfo* fn = functionArgFor(arg, match.info->signature[i + 1]);
            if (!fn) {
                diag.error(Strng("No overload of '") + arg.identifier.name.c_str() + "' fits parameter " +
                           std::to_string(i + 1).c_str() + " of '" + name.c_str() + "'",
                           arg.getLocation(), "");
                return nullptr;
            }
            args[i] = callables.types().registerFunctionPointer(fn->signature);
            bindFunctionArg(arg, fn, args[i]);
        }
        // The type arguments chose the specialization, not the arguments, so nothing has yet
        // held the arguments to its parameters. A literal argument first takes its parameter's
        // type, as for any generic callee (adaptGenericLiteralArgs): `V<float>(0.5, 0.25)`.
        for (size_t i = 0; i < args.size() && i + 1 < match.info->signature.size(); ++i) {
            if (!args[i]) continue;
            Node& arg = *expr.call.args[i];
            const auto param = match.info->signature[i + 1];
            if (builtFromLiterals(&arg))
                if (auto adapted = checkExpr(arg, param)) args[i] = adapted;
            if (!checkArgumentBinds(args[i], param, arg, expr)) return nullptr;
        }
        return commitResolvedCall(expr, name, match.info, args, "explicit-type-args", ISymbol(), false);
    }
    diag.error(Strng("Cannot specialize '") + name.c_str() + "' with given type arguments",
               expr.getLocation(), "");
    return nullptr;
}

void TypeChecker::logOverloadCandidates(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                        const std::vector<OverloadCandidate>& candidates) const {
    OVERLOAD_LOG(name.c_str() << CallableRegistry::renderArgTypes(argTypes) << ": "
                 << candidates.size() << " candidate(s)");
    for (const auto& c : candidates) {
        OVERLOAD_LOG("  " << (c.generic ? "generic  " : "concrete ") << c.info->name.c_str()
                     << CallableRegistry::renderSignature(c.sig) << " cost=" << c.cost
                     << " constMatch=" << constMatchCount(argTypes, c.sig)
                     << " [" << (c.module.empty() ? "-" : c.module.c_str()) << "]");
        for (size_t i = 0; i < argTypes.size() && i + 1 < c.info->signature.size(); ++i) {
            OVERLOAD_LOG("    arg" << i << " " << describeTypeShape(argTypes[i]) << " -> "
                         << describeTypeShape(c.info->signature[i + 1]) << " cost="
                         << callables.types().argumentCompatibility(argTypes[i], c.info->signature[i + 1]));
        }
    }
}

// A call written `mod.name(...)` binds only `mod`'s callables, and `.name(...)` only the script's own.
static bool admittedByQualifier(const CallableInfo* info, ISymbol callQualifier, bool callLocalOnly) {
    return (callQualifier.empty() || belongsToModule(info, callQualifier))
        && (!callLocalOnly || info->module.empty());
}

// `scope` narrowed to the one module `mod.name` names, or to the script's own for `.name`.
static VisibleSet qualifiedScope(const VisibleSet& scope, ISymbol qualifier, bool localOnly) {
    VisibleSet narrowed{scope.unit, {}, scope.openPrivates};
    const ISymbol module = localOnly ? ISymbol() : qualifier;
    if (scope.count(module)) narrowed.modules.insert(module);
    return narrowed;
}

VisibleSet TypeChecker::scopeOfName(const IdentifierData& id, ISymbol callQualifier) const {
    const ISymbol qualifier = callQualifier.empty() ? id.module : callQualifier;
    if (qualifier.empty() && !id.localScoped) return visibleHere();
    return qualifiedScope(visibleHere(), qualifier, id.localScoped);
}

void TypeChecker::collectOverloadCandidates(
        ISymbol name, const std::vector<CallableInfo*>& overloads,
        const std::vector<TypeInfo::ConstPointer>& argTypes, ISymbol callQualifier,
        bool callLocalOnly, std::vector<OverloadCandidate>& candidates) {
    auto qualifierOk = [&](CallableInfo* info) { return admittedByQualifier(info, callQualifier, callLocalOnly); };

    // Pass 1 -- plain compatibility over the non-generic overloads. Cheap (no ctor
    // search). Track the best plain cost: a converting-ctor match always costs >= 5
    // (below), so any plain candidate with cost < 5 already beats every possible
    // fallback candidate -- making the expensive Pass 2 unnecessary.
    int bestPlainCost = INT_MAX;
    // Which overloads Pass 1 found compatible, kept rather than asked again in Pass 2: Pass 2's
    // converting-ctor probe specializes ctors as it goes (Array<T>(T<N>) for a buffer literal),
    // after which compatibility() accepts an overload Pass 1 refused, and asking again would skip
    // it as already scored though it never was.
    std::vector<bool> plainCompatible(overloads.size(), false);
    for (size_t k = 0; k < overloads.size(); ++k) {
        CallableInfo* info = overloads[k];
        if (info->isGeneric() || servedSpecializationAwaitingAst(info)) continue;
        int cost = callables.types().compatibility(argTypes, info->signature);
        plainCompatible[k] = cost >= 0;
        if (cost >= 0 && qualifierOk(info)) {
            PMOD_LOG("  candidate[non-generic]: '" << name.c_str()
                     << "' cost=" << cost
                     << " module='" << (info->module.empty() ? "(none)" : info->module.c_str()) << "'");
            candidates.push_back({info, cost, info->module, false, info->signature, {}});
            if (cost < bestPlainCost) bestPlainCost = cost;
        }
    }

    // Pass 2 -- converting-ctor fallback, ONLY when no plain candidate can already win
    // (best plain cost >= 5, or none). compatibility() only sees exact / already-
    // specialized converting ctors; a *generic* converting ctor (e.g. Array<T>(T<N>)
    // lifting a buffer literal `[a,b]`) is specialized lazily and is invisible to it,
    // so a buffer arg fails every array overload in Pass 1. Re-score per arg via
    // findConvertingCtor (the same check used at var-decl / return / call-arg coercion)
    // to drive that lazy specialization. Container-agnostic; the >= 5 gate keeps this
    // off the hot path (a cheaper plain match makes a cost->=5 converting candidate a
    // guaranteed loser), so findConvertingCtor is not paid per mismatched candidate on
    // every ordinary call.
    if (bestPlainCost >= 5) {
        for (size_t k = 0; k < overloads.size(); ++k) {
            CallableInfo* info = overloads[k];
            if (info->isGeneric() || servedSpecializationAwaitingAst(info)) continue;
            if (plainCompatible[k]) continue;   // scored in Pass 1
            size_t pcount = info->signature.size() - 1;
            if (pcount == 1 && info->signature[1] == callables.types().builtins().t_void)
                pcount = 0;
            if (argTypes.size() != pcount) continue;
            int total = 0;
            bool ok = true;
            for (size_t i = 0; i < argTypes.size(); ++i) {
                int c = callables.types().argumentCompatibility(argTypes[i], info->signature[i + 1]);
                if (c < 0) {
                    // Scoring only, so no source expression: given one, findConvertingCtor
                    // re-checks a buffer literal against THIS candidate's element type, and
                    // probing each candidate would leave the literal typed for the last one
                    // probed whatever won. The winner's arguments are re-checked once it is chosen.
                    CallableInfo* conv = argTypes[i] && info->signature[i + 1]
                        ? findConvertingCtor(info->signature[i + 1], argTypes[i], nullptr)
                        : nullptr;
                    if (!conv) { ok = false; break; }
                    c = callables.types().convertingCtorCost(argTypes[i], conv);   // as compatibility() scores one
                    OVERLOAD_LOG("    convctor arg" << i << " via "
                                 << CallableRegistry::renderTypeName(conv->signature[1]) << " cost=" << c);
                }
                total += c;
            }
            if (ok && qualifierOk(info)) {
                PMOD_LOG("  candidate[non-generic,convctor]: '" << name.c_str()
                         << "' cost=" << total
                         << " module='" << (info->module.empty() ? "(none)" : info->module.c_str()) << "'");
                candidates.push_back({info, total, info->module, false, info->signature, {}});
            }
        }
    }

    // Concrete functions win over generic specializations at equal cost, avoiding ambiguity
    // between e.g. built-in clone(umap<K,V>) and std clone<T>; no generic is tried past an exact
    // concrete match (hasExactConcrete).
    if (!hasExactConcrete(argTypes, candidates))
        addGenericCandidate(name, argTypes, visibleHere(), std::nullopt, callQualifier, callLocalOnly,
                            candidates);
}

void TypeChecker::addGenericCandidate(ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
                                      const VisibleSet& scope, std::optional<Fixity> operatorSide,
                                      ISymbol callQualifier, bool callLocalOnly,
                                      std::vector<OverloadCandidate>& candidates) {
    // The generic that fits, NOT YET SPECIALIZED: specializing checks its body, and it may lose
    // to a concrete overload. An existing specialization is reused as is. A qualified call chooses
    // among the module it names only: chosen among all and then held to the qualifier, another
    // module's generic would hide the named one's.
    std::optional<VisibleSet> named;
    if (!callQualifier.empty() || callLocalOnly)
        named = qualifiedScope(scope, callQualifier, callLocalOnly);
    ChosenGeneric chosen = chooseGeneric(name, argTypes, nullptr, named ? *named : scope, operatorSide, {});
    if (!chosen.generic) return;
    std::vector<ChosenGeneric> ties = std::move(chosen.ties);
    auto add = [&](ChosenGeneric one) {
        CallableInfo* minted = mintedSpecialization(one);
        CallableInfo* info = minted ? minted : one.generic;
        for (const auto& c : candidates) {
            if (c.info == info) return;
        }
        valueParamBindings_ = one.valueBindings;   // specializedSignature reads them
        TypeInfo::Signature sig = minted ? minted->signature
                                         : specializedSignature(one.generic, one.bindings);
        // Scored like every other candidate. A flat 0 would let a specialization that needs the
        // same auto-ref as a concrete overload beat it.
        const int genericCost = callables.types().compatibility(argTypes, sig);
        if (genericCost < 0)
            throw std::runtime_error(std::string("overload resolution: '") + name.c_str() +
                                     "' specializes to a signature its own arguments are not compatible with");
        PMOD_LOG("  candidate[generic]: '" << name.c_str() << "' cost=" << genericCost << " module='"
                 << (info->module.empty() ? "(none)" : info->module.c_str()) << "'");
        candidates.push_back({info, genericCost, info->module, true, std::move(sig),
                              minted ? ChosenGeneric{} : std::move(one)});
    };
    add(std::move(chosen));
    for (auto& tie : ties) add(std::move(tie));
}

// The specialization `chosen` names if one was already made, else null.
CallableInfo* TypeChecker::mintedSpecialization(const ChosenGeneric& chosen) {
    auto key = specializationKey(chosen.generic->genericAst, chosen.concreteTypes);
    auto it = chosen.generic->specializations.find(key);
    return it == chosen.generic->specializations.end() ? nullptr : it->second;
}

// The candidate's callable, specializing a pending generic now that it is the one chosen.
CallableInfo* TypeChecker::realizeCandidate(OverloadCandidate& c) {
    CallableInfo* info = realizeCandidateIfAble(c);
    if (!info)
        throw std::logic_error(std::string("overload resolution: '") + c.info->name.c_str() +
                               "' was chosen but does not specialize");
    return info;
}

// As realizeCandidate, but null when a pending generic specializes to nothing (its body does not
// check for these types): the operator steps then take the next candidate, as they always did.
CallableInfo* TypeChecker::realizeCandidateIfAble(OverloadCandidate& c) {
    if (!c.pending.generic) return c.info;
    valueParamBindings_ = c.pending.valueBindings;
    OverloadMatch m = finalizeSpecialization(c.pending.generic, c.pending.concreteTypes,
                                             c.pending.bindings);
    if (!m.info) return nullptr;
    if (m.info->signature != c.sig)
        throw std::logic_error(std::string("overload resolution: '") + c.info->name.c_str() +
                               "' specialized to a signature other than the one it was ranked by");
    c.info = m.info;
    c.pending = ChosenGeneric{};
    return c.info;
}

TypeInfo::ConstPointer TypeChecker::pickOverloadCandidate(
        Node& expr, ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
        ISymbol callQualifier, bool callLocalOnly, std::vector<OverloadCandidate>& candidates) {
    if (kOverloadDebug) logOverloadCandidates(name, argTypes, candidates);
    if (candidates.empty())
        throw std::runtime_error("pickOverloadCandidate: no candidates");
    // overloadCandidateBefore decides; a tie among one module's overloads goes to the first.
    const size_t tied = rankOverloadCandidates(argTypes, candidates);
    std::vector<CallableInfo*> crossModuleTie;
    reportCrossModuleTie(candidates, tied, &crossModuleTie);
    if (crossModuleTie.empty()) {
        return commitResolvedCall(expr, name, realizeCandidate(candidates[0]), argTypes,
                                  candidates.size() == 1 ? "sole-candidate" : "lowest-cost",
                                  callQualifier, callLocalOnly);
    }

    // Tied best candidates from different modules -- truly ambiguous
    MACRO_LOG("qualdbg: AMBIGUOUS name='%s' callQualifier='%s' localOnly=%d "
              "candidates=%zu",
              name.c_str(),
              callQualifier.empty() ? "(empty)" : callQualifier.c_str(),
              callLocalOnly ? 1 : 0, candidates.size());
    Strng msg = Strng("Ambiguous call to '") + name.c_str() + "' with argument types (";
    for (size_t i = 0; i < argTypes.size(); ++i) {
        if (i > 0) msg = msg + ", ";
        msg = msg + (argTypes[i] ? argTypes[i]->name.c_str() : "?");
    }
    msg = msg + "). Candidates:\n";
    for (auto& c : candidates) {
        msg = msg + "  " + name.c_str() + "(";
        const auto& sig = c.sig;
        for (size_t i = 1; i < sig.size(); ++i) {
            if (i > 1) msg = msg + ", ";
            if (sig[i] && sig[i]->name != sym::TYPE_VOID)
                msg = msg + sig[i]->name.c_str();
        }
        msg = msg + ") -> " + (sig[0] ? sig[0]->name.c_str() : "void");
        if (!c.module.empty())
            msg = msg + " [" + c.module.c_str() + "]";
        msg = msg + "\n";
    }
    diag.error(msg, expr.call.callee->getLocation(), "");
    return nullptr;
}

// 0 candidates -- check for qualified function pointer global (declared under the
// module's own name, which callQualifier is). The callee becomes `name` in that
// module, the identifier the member-access rewrite builds. Failing that, a module
// that exports `name` under signatures the arguments do not fit lists them, as an
// unqualified call does; only a module with no such export reports it missing.
TypeInfo::ConstPointer TypeChecker::checkQualifiedCallableGlobal(
        Node& expr, ISymbol name, ISymbol callQualifier,
        const std::vector<TypeInfo::ConstPointer>& argTypes,
        const std::vector<CallableInfo*>& overloads) {
    std::string temp = std::string(callQualifier.c_str()) + "." + name.c_str();
    ISymbol qualifiedName = ISymbol::intern(temp);
    auto varType = lookup(qualifiedName, nullptr, expr.getLocation());
    if (varType && types.isCallable(varType)) {
        auto newCallee = Node::makeIdentifier(name);
        newCallee->identifier.module = callQualifier;
        newCallee->identifier.inferredType = varType;
        expr.call.callee = std::move(newCallee);

        const auto& params = varType->fields.types;
        size_t expectedArgs = params.size() - 1;
        if (expectedArgs == 1 && params[1] == callables.types().builtins().t_void)
            expectedArgs = 0;

        if (expr.call.args.size() != expectedArgs) {
            Strng errMsg = Strng("Wrong number of arguments for '") + qualifiedName.c_str() + "': expected ";
            errMsg = errMsg + std::to_string(expectedArgs).c_str() + ", got " + std::to_string(expr.call.args.size()).c_str();
            diag.error(errMsg, expr.getLocation(), "");
            return nullptr;
        }

        for (size_t i = 0; i < expr.call.args.size(); ++i) {
            auto expectedParamType = params[i + 1];
            auto argType = checkExpr(*expr.call.args[i], expectedParamType);
            if (!argType) return nullptr;
            if (callables.types().argumentCompatibility(argType, expectedParamType) < 0) {
                Strng errMsg = Strng("Argument ") + std::to_string(i + 1).c_str() + " type mismatch in call to '" + qualifiedName.c_str() + "': expected '" + expectedParamType->name.c_str() + "' but got '" + argType->name.c_str() + "'";
                diag.error(errMsg, expr.getLocation(), "");
                return nullptr;
            }
        }

        setInferredType(expr, params[0]);
        return params[0];
    }

    std::vector<CallableInfo*> exported;
    for (auto* info : overloads) {
        if (belongsToModule(info, callQualifier)) exported.push_back(info);
    }
    if (!exported.empty()) {
        reportNoMatchingOverload(expr, name, argTypes, exported);
        return nullptr;
    }
    diag.error(Strng("Module '") + callQualifier.c_str() + "' has no exported function or callable '" + name.c_str() + "'",
        expr.call.callee->getLocation(), "");
    return nullptr;
}

void TypeChecker::reportNoMatchingOverload(
        Node& expr, ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
        const std::vector<CallableInfo*>& overloads) {
    // Both halves render through the CallableRegistry renderers,
    // so an argument type and the parameter it is being compared
    // against can never print differently. That also module-
    // qualifies both: two modules exporting a `State` otherwise
    // print identical text for different types, which is the
    // confusion the message exists to resolve.
    Strng msg = Strng("No matching overload for '") + name.c_str()
              + "' with argument types "
              + CallableRegistry::renderArgTypes(argTypes).c_str()
              + ". Available overloads:\n";
    for (auto* info : overloads) {
        msg = msg + "  " + name.c_str()
            + CallableRegistry::renderSignature(info->signature).c_str();
        if (!info->module.empty()) msg = msg + " [" + info->module.c_str() + "]";
        msg = msg + "\n";
        // A refusal that is only a const argument says so: the signature alone reads as a match.
        Strng note = constRefusalNote(expr, info, argTypes);
        if (!note.empty()) msg = msg + "    " + note + "\n";
    }
    diag.error(msg, expr.call.callee->getLocation(), "");
}

// Unified overload resolution. Collect all compatible (signature, module)
// candidates, filtered by callQualifier if the call was module-qualified. Then:
//   0 candidates -> error listing available overloads
//   1 candidate  -> use it
//   >1 candidates -> ambiguity error listing all with module info
//
// `fellThrough` has the same meaning as in checkExprCallIdentifier: set when no
// overload claimed the call and the variable-based path should run.
TypeInfo::ConstPointer TypeChecker::checkExprCallOverloadResolve(
        Node& expr, ISymbol name,
        const std::vector<TypeInfo::ConstPointer>& argTypes,
        ISymbol callQualifier, bool callLocalOnly, bool& fellThrough) {
    const auto overloads = callables.overloadsIn(name, visibleHere());
    std::vector<OverloadCandidate> candidates;
    collectOverloadCandidates(name, overloads, argTypes, callQualifier, callLocalOnly, candidates);

    if (!candidates.empty())
        return pickOverloadCandidate(expr, name, argTypes, callQualifier, callLocalOnly,
                                     candidates);

    if (!callQualifier.empty())
        return checkQualifiedCallableGlobal(expr, name, callQualifier, argTypes, overloads);

    // Unqualified call with no candidates -- check if name is a local
    // callable variable before reporting error (local vars shadow functions).
    // The binding a function declaration makes of its own name (bindsFunction) goes
    // there too while it is the only overload: the callable-value path types the
    // arguments against its parameters, which is how `take(b + 32)` reaches
    // `+(u8, u8)` for a `take(u8)`. An OVERLOADED name has no single value to take,
    // so that path could only say "Cannot resolve function name" and bury this report.
    TypeInfo::ConstPointer varType = nullptr;
    if (!overloads.empty()) {
        varType = lookup(name, nullptr, expr.getLocation());
        if (varType && types.isCallable(varType) &&
            (!bindsFunction(name, nullptr) || overloads.size() == 1)) {
            // Fall through to variable-based call resolution at line below
        }
        else {
            reportNoMatchingOverload(expr, name, argTypes, overloads);
            return nullptr;
        }
    }
    // Fall through to variable-based call resolution
    OVERLOAD_LOG(name.c_str() << CallableRegistry::renderArgTypes(argTypes)
                 << ": no candidate among " << overloads.size()
                 << " visible overload(s), falling through to the callable-value path (a value '"
                 << name.c_str() << "': " << (varType ? varType->name.c_str() : "none") << ")");
    // Identifier resolution did not claim this call: tell the caller to carry on
    // to the variable-based path. Every OTHER exit above is an ordinary
    // `return`, which is why this function returns the result type directly and
    // signals fall-through out of band -- 30 return statements keep their
    // meaning untouched.
    fellThrough = true;
    return nullptr;
}

// Whether an argument of `argType` binds to a parameter of `paramType`: as overload resolution
// scored it (argumentCompatibility, which covers auto-deref -- a separate auto-deref test through
// `pointee()`, which strips const, would let a `const P*` into a `P` parameter), or through a
// converting constructor on the parameter type (incl. value-param ctors like Array<int>(int<3>),
// specialized on demand). Reports why not and returns false otherwise.
bool TypeChecker::checkArgumentBinds(TypeInfo::ConstPointer argType, TypeInfo::ConstPointer paramType,
                                     Node& arg, const Node& call) {
    if (callables.types().argumentCompatibility(argType, paramType) >= 0) return true;
    if (findConvertingCtor(paramType, argType, &arg)) return true;
    if (isNarrowing(argType, paramType)) {
        diag.error(Strng("Cannot implicitly narrow argument from '") + argType->name.c_str() +
            "' to '" + paramType->name.c_str() + "'. Use explicit cast: " +
            paramType->name.c_str() + "(value)", call.getLocation(), "");
        return false;
    }
    Strng msg = Strng("Argument type mismatch: expected '") + paramType->name.c_str() +
                "' but got '" + argType->name.c_str() + "'";
    // TypeRegistry::compatibility: a closure carries its environment, a function_ptr or lambda
    // is a funcId, and nothing converts one into the other.
    if (argType->isCallable() && paramType->isCallable() && argType->isClosure() != paramType->isClosure())
        msg = msg + ". " + (paramType->isClosure()
                                ? "A function is not a closure: wrap it in one, `closure(...) -> T { return f(...); }`"
                                : "A closure is not a function pointer: it carries the variables it captured");
    diag.error(msg, call.getLocation(), "");
    return false;
}

// The variable-based call path: the callee is an expression rather than a
// resolvable function name (a function pointer, a closure, a struct with
// operator()). Reached when the callee is not an identifier at all, or when
// checkExprCallIdentifier falls through. Split out of checkExprCall; see
// type_checker.h.
TypeInfo::ConstPointer TypeChecker::checkExprCallVariableCallee(
    Node& expr, [[maybe_unused]] TypeInfo::ConstPointer expectedType) {

    const size_t failuresBefore = failuresAccounted();
    auto calleeType = checkExpr(*expr.call.callee, nullptr);
    if (!calleeType) {
        // The callee's own error ("Undefined variable 'f'") already names the cause.
        if (failuresAccounted() == failuresBefore)
            diag.error("Cannot resolve function name", expr.getLocation(), "");
        return nullptr;
    }
    if (!types.isCallable(calleeType)) {
        // Check for user-defined operator() on struct types
        if (const auto resolveCallee = structCallee(calleeType)) {
            // Type-check arguments. Same peek-then-pass shape as the
            // unqualified-call path: for each user-arg slot $i$,
            // intersect signature[i+2] across viable `operator()`
            // overloads (sig is [ret, receiver, arg1, ...]) so a
            // context-needing splice (`.{...}` etc.) at the slot
            // sees the right `expected_type()` on its only eval.
            size_t nargs = expr.call.args.size();
            AgreedSlotTypes agreed(nargs);
            {
                auto opcallOvls = callables.getOperatorOverloads(sym::OP_CALL_OP, Fixity::INDEX);
                for (auto* info : opcallOvls) {
                    const auto& sig = info->signature;
                    if (sig.size() < 2) continue;
                    if (sig.size() - 2 != nargs) continue;
                    if (callables.types().compatibility(resolveCallee, sig[1]) < 0) continue;
                    for (size_t i = 0; i < nargs; ++i) agreed.absorb(sig[i + 2], i);
                }
            }
            std::vector<TypeInfo::ConstPointer> argTypes;
            for (size_t i = 0; i < expr.call.args.size(); ++i) {
                auto argType = checkExpr(*expr.call.args[i], agreed.types[i]);
                if (!argType) return nullptr;
                argTypes.push_back(argType);
            }
            // Build signature: [nullptr(ret), calleeType, arg1Type, ...]
            TypeInfo::Signature argSig;
            argSig.push_back(nullptr);
            argSig.push_back(resolveCallee);
            for (auto t : argTypes) argSig.push_back(t);

            if (auto* exact = callables.get(
                CallableRegistry::mangleName(sym::OP_CALL_OP, argSig), sym::NO_MODULE)) {
                expr.call.resolvedCallable = ownedCallable(exact);
                setInferredType(expr, exact->returnType());
                return exact->returnType();
            }
            auto overloads = callables.getOperatorOverloads(sym::OP_CALL_OP, Fixity::INDEX);
            std::vector<TypeInfo::ConstPointer> opCallArgs{ resolveCallee };
            opCallArgs.insert(opCallArgs.end(), argTypes.begin(), argTypes.end());
            std::vector<CallableInfo*> callOpAmbig;
            if (auto match = resolveOverload(overloads, opCallArgs, &callOpAmbig)) {
                if (!callOpAmbig.empty()) {
                    reportAmbiguousOverload("call operator", sym::OP_CALL_OP, callOpAmbig, expr);
                    return nullptr;
                }
                expr.call.resolvedCallable = ownedCallable(match.info);
                setInferredType(expr, match.returnType);
                return match.returnType;
            }
        }
        diag.error("Called object is not a callable object", expr.getLocation(), "");
        return nullptr;
    }

    // `isCallable` looks THROUGH a const wrapper, so a `const closure(...)` --
    // which is exactly what reading a callable FIELD through a const receiver
    // yields -- passes the gate above as CONST_(CLOSURE). Its own `fields` is
    // empty, so `params[1]` below would index an empty vector.
    // Unwrap once here, so every read of the signature past this point sees the
    // callable itself rather than the wrapper.
    calleeType = calleeType->unwrap();

    auto& params = calleeType->fields.types;
    if (expr.call.args.size() + 1 != (params.size() - (params[1] == callables.types().builtins().t_void ? 1 : 0))) {  // +1 for return type, -1 if first param is void
        diag.error("Wrong number of arguments", expr.getLocation(), "");
        return nullptr;
    }

    for (size_t i = 0; i < expr.call.args.size(); ++i) {
        auto expectedParamType = params[i + 1];
        // Pass expected parameter type for contextual literal inference
        auto argType = checkExpr(*expr.call.args[i], expectedParamType);
        if (!argType) {
            // Argument had errors - already reported
            return nullptr;
        }
        if (!checkArgumentBinds(argType, expectedParamType, *expr.call.args[i], expr)) return nullptr;
        // NOTE: We do NOT update argument's inferredType - IRGen handles auto-deref.
    }
    auto returnType = calleeType->fields.types[0];
    setInferredType(expr, returnType);
    return returnType;
}

// ++x / --x / x++ / x-- (PREFIX_INC_DEC / SUFFIX_INC_DEC: the kind is the fixity).
TypeInfo::ConstPointer TypeChecker::checkExprIncDec(
    Node& expr, [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    IncDecData& id = expr.incDec;
    TransportedInlineRecheck _incDecOpRecheck{this, id.resolvedOp};
    auto type = checkExpr(*id.operand, nullptr);
    if (!type) {
        return nullptr;
    }

    // Pointer operators (++@, --@, @++, @--) - resolve via CallableRegistry
    if (sym::isPointerIncDecOp(id.op)) {
        auto key = ptrArithKey(types, type);
        callables.ensureDerivedOps(key);   // matched below by exact signature
        const Fixity fixity = expr.kind == NodeKind::PREFIX_INC_DEC ? Fixity::PREFIX : Fixity::POSTFIX;
        auto overloads = callables.getOperatorOverloads(id.op, fixity);
        for (auto* info : overloads) {
            const auto& sig = info->signature;
            if (sig.size() == 2 && sig[1] == key) {
                // The ORIGINAL type, not `sig[0]`: advancing a pointer-to-const
                // yields a pointer-to-const.
                setInferredType(expr, type);
                id.resolvedOp = selectOperator(info, id.op, {type});
                return type;
            }
        }
        diag.error(Strng("No matching overload for pointer operator '") + id.op.c_str() + "' with " + type->name.c_str(), expr.getLocation(), "");
        return nullptr;
    }

    // Regular operators (++, --) step a number, or through a pointer the number it points at,
    // as `p += 1` does: moving the pointer is `++@`.
    if (type->isPointer()) {
        auto pointee = type->base;
        if (refusedWriteThroughConst(type, expr)) return nullptr;
        if (!pointee || !types.isNumeric(pointee)) {
            diag.error(Strng("++/-- through '") + type->name.c_str() + "' needs a numeric pointee; "
                       "step the pointer itself with ++@ / --@", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, pointee);
        return pointee;
    }
    if (!types.isNumeric(type)) {
        diag.error("++/-- requires numeric or pointer type", expr.getLocation(), "");
        return nullptr;
    }
    setInferredType(expr, type);
    return type;
}

TypeInfo::ConstPointer TypeChecker::checkExprIndex(Node& expr,
                            [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // Recheck an imported concrete-inline index operator (e.g.
    // Box[]) on every return path, so its parked AST becomes an inlinable
    // declAst before IRGen. Mirrors the CALL case's finalizer.
    TransportedInlineRecheck _indexOpRecheck{this, expr.index.resolvedOp};
    std::vector<const Node*> indexOpArgs = {expr.index.array.get()};
    for (const auto& idx : expr.index.indices) indexOpArgs.push_back(idx.get());
    ByValueArgCopyCheck _indexOpArgCopyCheck{this, expr.index.resolvedOp, std::move(indexOpArgs)};

    auto baseType = checkExpr(*expr.index.array, nullptr);

    // Type-check all index expressions
    std::vector<TypeInfo::ConstPointer> indexTypes;
    for (const auto& idx : expr.index.indices) {
        auto t = checkExpr(*idx, nullptr);
        if (!t) return nullptr;
        indexTypes.push_back(t);
    }

    if (!baseType) return nullptr;

    // User-defined operator[] lookup (std containers umap/omap,
    // json's JsonValue, custom types, etc.).
    //
    // Cost reasoning — equivalent to one unified overload resolution
    // with primitive indexing as a synthetic cost-0 candidate:
    //   - raw pointer / buffer / built-in array base: primitive cost 0
    //   - user-defined operator [](Struct*, int) matched against a
    //     u8* (or any T*) base: needs u8*→Struct* universal-pointer
    //     conversion (cost 2 per type_registry.cpp) → primitive wins
    //   - pointer-to-struct matched against the same struct pointer:
    //     identity, cost 0 — tie with primitive, user-defined wins
    //     because primitive pointer arithmetic on struct pointers is
    //     almost always a bug
    //   - plain struct base: primitive doesn't apply, only user-defined
    //
    // One gate captures all four: run the user-defined lookup only
    // when baseType is a user-defined type (struct or enum) or a
    // pointer-to-such. For everything else (raw T*, T<N>, T[]), skip
    // straight to the primitive path below so a module defining
    // `operator [](SomeStruct*, int)` can't silently hijack primitive
    // pointer indexing just by being imported.
    auto isUserKind = [](TypeInfo::Kind k) {
        return k == TypeInfo::Kind::STRUCT || k == TypeInfo::Kind::ENUM;
    };
    // Test the kind THROUGH any const wrapper. A `const Array<T>` has kind
    // CONST_, not STRUCT, so reading `->kind` raw would skip this whole lookup and
    // fall through to primitive indexing, which rejects a struct -- reporting
    // "Subscripted value is not array, buffer, pointer, or map" for a type that
    // plainly is one. `resolveBase` below deliberately KEEPS the const, so the
    // signature built from it selects the `const` overload rather than laundering
    // it away: unwrapping here and resolving unwrapped would bind a const
    // receiver to the mutable `operator []` and hand back a writable `T*`.
    auto* baseUnwrapped = baseType->unwrap();
    bool baseIsUserType = isUserKind(baseUnwrapped->kind);
    bool baseIsPtrToUserType = baseUnwrapped->kind == TypeInfo::Kind::POINTER &&
                               baseUnwrapped->base &&
                               isUserKind(baseUnwrapped->base->unwrap()->kind);
    if (baseIsUserType || baseIsPtrToUserType) {
        auto resolveBase = baseType;
        // Auto-deref pointer-to-struct/enum for operator lookup:
        // these are passed as borrowed pointers at the CC level but
        // are declared as value types in operator signatures.
        if (baseIsPtrToUserType) {
            // Through the const wrapper, since `const T*` is CONST_(POINTER(T))
            // and `resolveBase->base` on the wrapper would yield the pointer
            // itself rather than its pointee.
            resolveBase = baseUnwrapped->base;
        }
        // Build argument signature: [nullptr(ret placeholder), baseType, idx1Type, idx2Type, ...]
        TypeInfo::Signature argSig;
        argSig.push_back(nullptr);  // return type placeholder
        argSig.push_back(resolveBase);
        for (auto t : indexTypes) argSig.push_back(t);

        // Try the value receiver, then the POINTER receiver (auto-ref).
        //
        // An operator that hands back a pointer INTO its receiver has to
        // take `T*`, because a POD aggregate parameter is a copy
        // (reference/ch06-functions.tex) whose address dies with the call.
        // Auto-ref is what lets the call site still read `m[0, 0]` on a
        // plain lvalue. The resolveOverload fallback below is gated on
        // `indexTypes.size() == 1`, so without this a MULTI-index operator
        // declared with a pointer receiver (`operator [] (Mat2* m, int r,
        // int c)`) would resolve to nothing at all. Trying it here covers
        // every arity in one place.
        // A CONST receiver must not bind to a mutable `operator []`. That
        // operator hands back a writable pointer INTO a value the caller
        // promised not to modify, so accepting it would launder the const
        // away silently: `function f(const Box b) { b[0] = 99; }` would
        // compile clean.
        //
        // The exact lookup above is const-safe by construction, because the
        // mangled name carries the const in the type's own name. The generic
        // and cost-based fallbacks below are permissive, so the check lives here, where every accepted match passes through it,
        // rather than at the three separate accept sites.
        auto constReceiverOk = [&](CallableInfo* info) -> bool {
            if (!baseType->isConst()) return true;
            if (!info || info->signature.size() < 2) return true;
            auto recv = info->signature[1];
            if (!recv) return true;
            if (recv->isConst()) return true;
            // The auto-ref form takes `(const T)*`.
            if (recv->kind == TypeInfo::Kind::POINTER && recv->base && recv->base->isConst()) {
                return true;
            }
            return false;
        };
        auto reportConstReceiver = [&]() -> void { reportNoConstIndexOp(baseUnwrapped, expr); };
        // The chosen `operator []`: refused for a const receiver it cannot take; else recorded,
        // and auto-deref'd -- an operator returning T* makes the INDEX expression a T (matching
        // built-in array indexing, which yields the element, not a pointer to it).
        auto acceptIndexOp = [&](CallableInfo* info, TypeInfo::ConstPointer retType, const char* route) -> TypeInfo::ConstPointer {
            if (kOverloadDebug)
                std::fprintf(stderr, "[OVERLOAD] [](%s) -> %s  picked %s [%s]\n", resolveBase->traceName().c_str(),
                             route, info ? info->mangledName.c_str() : "?", info ? info->module.c_str() : "?");
            if (!constReceiverOk(info)) { reportConstReceiver(); return nullptr; }
            // `a[i]` on a pointer is `*(a +@ i)`, but on a pointer to a struct with an `operator []`
            // it reads through the pointer instead, the same syntax meaning the other thing: said
            // under warn-pointer-index (opt-in, as the natural code indexes through such pointers),
            // unless the dereference is written.
            if (baseIsPtrToUserType && kWarnPointerIndex.asBool()) {
                warn(Strng("Indexing '") + baseType->name.c_str() + "' indexes the '" +
                     baseUnwrapped->base->name.c_str() + "' it points to with its operator [], not the " +
                     "pointer (as a pointer's '[]' would, '*(p +@ i)'). Write '(*p)[i]' to say so.",
                     expr.getLocation(), "");
            }
            expr.index.resolvedOp = ownedCallable(info);
            // An index is an argument of the operator ([ret, receiver, index...]), and a string
            // literal for it reads as its first character, as for a call's (`arr["i"]` is
            // arr[105]): warned the same way.
            for (size_t i = 0; i < expr.index.indices.size() && i + 2 < info->signature.size(); ++i) {
                if (expr.index.indices[i]) warnLiteralReadThrough(*expr.index.indices[i], info->signature[i + 2]);
            }
            expr.index.resultIsValue = !retType->isPointer();
            if (retType->isPointer() && retType->base) {
                retType = retType->base;
            }
            setInferredType(expr, retType);
            return retType;
        };

        CallableInfo* exact = callables.get(
            CallableRegistry::mangleName(sym::OP_SUBSCRIPT, argSig), sym::NO_MODULE);
        if (!exact && !resolveBase->isPointer()) {
            TypeInfo::Signature refSig = argSig;
            refSig[1] = types.registerPointer(resolveBase);
            exact = callables.get(
                CallableRegistry::mangleName(sym::OP_SUBSCRIPT, refSig), sym::NO_MODULE);
        }
        if (exact) return acceptIndexOp(exact, exact->returnType(), "exact");
        // Try generic operator specialization (e.g., operator<T> [] (Array<T>, size_t))
        if (indexTypes.size() == 1) {
            if (auto genericMatch = trySpecializeGeneric(sym::OP_SUBSCRIPT, { resolveBase, indexTypes[0] })) {
                return acceptIndexOp(genericMatch.info, genericMatch.returnType, "generic");
            }
        }
        auto overloads = callables.getOperatorOverloads(sym::OP_SUBSCRIPT, Fixity::INDEX);
        // FILTER BEFORE RESOLVING, rather than rejecting a bad pick afterwards.
        //
        // The exact lookup above usually misses here for an ordinary reason: an
        // index literal types as `int` while the operator declares `size_t`, so
        // `b[0]` builds the key `[]@const Box@int` against a registered
        // `[]@const Box@size_t`. Resolution therefore falls to the cost-based
        // path for the widening -- and that path ranks on convertibility, where
        // const-to-mutable scores as a viable receiver conversion. With both
        // overloads present it would choose the MUTABLE one for a const receiver.
        //
        // Removing the illegal candidates first means the winner is chosen among
        // legal ones, so the const overload is FOUND rather than the mutable one
        // being caught and refused.
        if (baseType->isConst()) {
            std::vector<CallableInfo*> constOnly;
            for (auto* cand : overloads) {
                if (constReceiverOk(cand)) constOnly.push_back(cand);
            }
            if (constOnly.empty()) { reportConstReceiver(); return nullptr; }
            overloads = std::move(constOnly);
        }
        std::vector<CallableInfo*> idxAmbig;
        if (auto match = resolveOverload(overloads, { resolveBase, indexTypes[0] }, &idxAmbig)) {
            if (!idxAmbig.empty()) {
                reportAmbiguousOverload("index operator", sym::OP_SUBSCRIPT, idxAmbig, expr);
                return nullptr;
            }
            // Only for single-index overloads
            if (indexTypes.size() == 1) return acceptIndexOp(match.info, match.returnType, "scored");
        }
    }

    // Built-in indexing for arrays, buffers, pointers
    expr.index.resultIsValue = false;
    auto indexType = indexTypes[0];

    // Track if base type is const before unwrapping. A const POINTER (`T* const`) is not:
    // const is shallow, so its element is const only when the pointee is, which the
    // pointer type itself carries (`const T*`).
    bool isConstBase = baseType->isConst() && !baseType->isPointer();

    if (!types.isIndexable(baseType) && !baseType->isPointer()) {
        // A const user type that reached here has an `operator []` -- the lookup
        // above simply found no CONST overload of it. Saying "not subscriptable"
        // about a type that plainly is sends the reader hunting for the wrong
        // thing; name the actual gap instead.
        if (isConstBase && (baseUnwrapped->kind == TypeInfo::Kind::STRUCT ||
                            baseUnwrapped->kind == TypeInfo::Kind::ENUM)) {
            reportNoConstIndexOp(baseUnwrapped, expr);
            return nullptr;
        }
        // A struct with an `operator []` that refused this index: say that, not "not subscriptable".
        if ((baseIsUserType || baseIsPtrToUserType) && reportNoIndexOpFor(baseUnwrapped, indexTypes, expr)) {
            return nullptr;
        }
        diag.error("Subscripted value is not array, buffer, pointer, or map", expr.getLocation(), "");
        return nullptr;
    }
    if (!indexType || !types.isIntegral(indexType->readAs())) {
        // A pointer to a struct with an `operator []` that refused this index: built-in
        // pointer indexing was never what was meant, so name the operator.
        if (baseIsPtrToUserType && reportNoIndexOpFor(baseUnwrapped, indexTypes, expr)) {
            return nullptr;
        }
        diag.error("Array index must be integral type", expr.getLocation(), "");
        return nullptr;
    }
    // A string literal index passes as its first character (a pointer reads as what it points
    // to), as through an operator [] above: warned the same way.
    if (expr.index.indices[0]) warnLiteralReadThrough(*expr.index.indices[0], types.builtins().t_size_t);

    // Get element type - unwrap const/rvalue-ref if needed to access the array's base
    auto unwrappedBase = baseType->unwrap();
    auto elemType = unwrappedBase->base;

    // Propagate const: indexing a const array yields a const element
    if (isConstBase && elemType && !elemType->isConst()) {
        elemType = callables.types().registerConst(elemType);
    }
    setInferredType(expr, elemType);
    return elemType;
}

TypeInfo::ConstPointer TypeChecker::checkExprMemberAccessNode(
    Node& expr, TypeInfo::ConstPointer expectedType) {
    // Check for module global/constant access: module.globalName
    // Locals shadow module names: only treat `IDENT.member` as module
    // access when `IDENT` does NOT resolve to a local variable.
    if (expr.memberAccess.object->kind == NodeKind::IDENTIFIER) {
        ISymbol moduleName = expr.memberAccess.object->identifier.name;
        auto modIt = importedModules_.find(moduleName);
        if (modIt != importedModules_.end() && !lookup(moduleName, nullptr, expr.getLocation())) {
            // Build qualified name for scope lookup. The MODULE the name was imported as:
            // imported globals are declared under the module's own name, never an alias.
            moduleName = modIt->second.originalName;
            std::string temp = std::string(moduleName.c_str()) + "." + expr.memberAccess.member.c_str();
            ISymbol qualifiedName = ISymbol::intern(temp);

            // Look up in current scope (where imported globals/constants are declared)
            auto varType = lookup(qualifiedName, nullptr, expr.getLocation());
            PMOD_LOG("TypeChecker: module global lookup: " << qualifiedName.c_str()
                << " found=" << (varType ? "yes" : "no"));
            if (varType) {
                // Rewrite as IDENTIFIER with separate module + name for IRGen
                ISymbol memberName = expr.memberAccess.member;
                expr.kind = NodeKind::IDENTIFIER;
                new (&expr.identifier) IdentifierData(memberName);
                expr.identifier.module = moduleName;
                expr.identifier.inferredType = varType;
                return varType;
            }

            // Not a declared global/constant. The module may export a FUNCTION referenced as a
            // VALUE (e.g. `auto f = string.len;`): it is the module-qualified identifier, which
            // picks an overload as the bare name does -- by the function_ptr it is bound to.
            size_t exported = 0;
            for (auto* o : callables.getOverloads(expr.memberAccess.member))
                if (o && o->module == moduleName && !o->privateToModule &&
                    (o->kind == CallableInfo::ImplKind::FUNCTION || o->kind == CallableInfo::ImplKind::EXTERN))
                    ++exported;
            if (exported > 0) {
                ISymbol memberName = expr.memberAccess.member;
                expr.kind = NodeKind::IDENTIFIER;
                new (&expr.identifier) IdentifierData(memberName);
                expr.identifier.module = moduleName;
                const size_t errorsBefore = diag.numErrors();
                auto fnType = checkExprIdentifier(expr, expectedType);
                if (!fnType && diag.numErrors() == errorsBefore)
                    diag.error(Strng("'") + moduleName.c_str() + "." + memberName.c_str() + "' names " +
                               std::to_string(exported).c_str() + " functions; bind it to a function_ptr "
                               "type to say which", expr.getLocation(), "");
                return fnType;
            }

            // Not found - emit error
            diag.error(Strng("Module '") + moduleName.c_str() + "' has no exported member '" + expr.memberAccess.member.c_str() + "'", expr.getLocation(), "");
            return nullptr;
        }
    }

    auto objType = checkExpr(*expr.memberAccess.object, nullptr);
    if (!objType) {
        // Object expression had errors - already reported
        return nullptr;
    }

    // Track const status before auto-deref. Through a pointer it is the POINTEE's const:
    // (const S)* means we can't modify through it, and an `S* const` (a pointer field of
    // something const) may be -- const is shallow.
    bool objIsConst = objType->isPointer()
        ? objType->unwrap()->base && objType->unwrap()->base->isConst()
        : objType->isConst();

    // Auto-deref pointer-to-struct: S* -> S
    // Handle const wrappers: const(S*) has base=S*, need to look through
    // NOTE: We do NOT update the child's inferred type here. IRGen handles
    // pointer-to-struct by unwrapping the pointer type for field access.
    // Updating inferred type would cause double-deref issues with IRGen's auto-deref.
    if (objType->isPointer()) {
        // Get the actual pointer type (unwrap const/rvalue-ref if needed)
        auto ptrType = objType->unwrap();
        auto pointeeType = ptrType ? ptrType->base : nullptr;
        // Unwrap const/rvalue-ref from pointee to check if it's a struct
        auto unwrappedPointee = pointeeType ? pointeeType->unwrap() : nullptr;
        if (unwrappedPointee && (unwrappedPointee->kind == TypeInfo::Kind::STRUCT ||
                                unwrappedPointee->kind == TypeInfo::Kind::ENUM)) {
            // Set objType to the pointee for field lookup, with the pointee's own const
            objType = pointeeType;
            // Do NOT setInferredType - let IRGen handle pointer unwrapping
        }
    }

    // Handle enum member access (includes ExecutableResult<T> which is an enum)
    if (objType->isEnum()) {
        if (expr.memberAccess.member == ISYM("tag")) {
            if (objType->isUnion()) {
                diag.error("Unions do not have a tag", expr.getLocation(), "");
                return nullptr;
            }
            // For enums with payloads: .tag returns the tag type (u8, u16, etc.)
            // For simple enums (no payloads): .tag returns the enum type (since tag IS the full value)
            if (objType->hasPayload()) {
                // .tag returns tag type - cannot be assigned to enum variable. `tagType()`, not
                // `base`: a const enum's `base` is the enum (the const wrapper's), so the tag of a
                // `const Result` came back as the Result itself. A const value's tag is const.
                TypeInfo::ConstPointer tag = objType->tagType();
                if (objType->isConst()) tag = callables.types().registerConst(tag);
                setInferredType(expr, tag);
                return tag;
            }
            else {
                // Simple enum - .tag IS the full enum value
                setInferredType(expr, objType);
                return objType;
            }
        }

        // Check if member is a variant name
        int variantTag = objType->getVariantTag(expr.memberAccess.member);
        if (variantTag >= 0) {
            auto payloadType = objType->getVariantPayload(expr.memberAccess.member);
            if (!TypeInfo::isRealPayload(payloadType)) {
                diag.error(Strng("Variant '") + expr.memberAccess.member.c_str() + "' has no payload", expr.getLocation(), "");
                return nullptr;
            }
            // A const value's payload is const, as a const struct's field is: without it the
            // payload of a `const JsonValue` bound to a mutable borrow (umap's `get`).
            if (objIsConst && !payloadType->isConst()) {
                payloadType = callables.types().registerConst(payloadType);
            }
            setInferredType(expr, payloadType);
            return payloadType;
        }

        diag.error(Strng("Unknown enum member: '") + expr.memberAccess.member.c_str() + "'", expr.getLocation(), "");
        return nullptr;
    }

    // Check if it's a struct (look through const/rvalue-ref via unwrap())
    auto unwrappedObj = objType->unwrap();
    if (!unwrappedObj || unwrappedObj->kind != TypeInfo::Kind::STRUCT) {
        diag.error("Member access on non-struct", expr.getLocation(), "");
        return nullptr;
    }

    auto fields = unwrappedObj->fields;
    auto b = fields.names.begin();
    auto e = fields.names.end();
    auto field = std::find(b, e, expr.memberAccess.member);
    if (field == e) {
        diag.error(Strng("No member named '") + expr.memberAccess.member.c_str() + "'", expr.getLocation(), "");
        return nullptr;
    }
    auto fieldType = fields.types[std::distance(b, field)];

    // Propagate const: accessing a field of a const struct yields a const field
    if (objIsConst && fieldType && !fieldType->isConst()) {
        fieldType = callables.types().registerConst(fieldType);
    }
    setInferredType(expr, fieldType);
    return fieldType;
}

TypeInfo::ConstPointer TypeChecker::checkExprUnary(Node& expr, TypeInfo::ConstPointer expectedType) {
    TransportedInlineRecheck _unaryOpRecheck{this, expr.unary.resolvedOp};
    ByValueArgCopyCheck _unaryOpArgCopyCheck{this, expr.unary.resolvedOp, {expr.unary.operand.get()}};
    // For unary minus, propagate expected type to operand for literal inference
    // This allows: i8 x = -10; (where -10 infers as i8, not int)
    TypeInfo::ConstPointer operandExpectedType = nullptr;
    if (expr.unary.lexeme == sym::OP_MINUS && expectedType && types.isNumeric(expectedType)) {
        operandExpectedType = expectedType;
    }

    auto operandType = checkExpr(*expr.unary.operand, operandExpectedType);
    if (!operandType) {
        return nullptr;
    }
    // `&fn` ON A FUNCTION: refused, naming the bare form (one spelling).
    // A function's name already is its value as a function_ptr; there is no object to take
    // the address of, and IRGen would fail on it as an internal "unresolved variable" error. `&`
    // of a VARIABLE holding a function_ptr stays what it is, a pointer to that variable.
    if (expr.unary.lexeme == sym::OP_AMPERSAND && !expr.unary.postfix &&
        expr.unary.operand->kind == NodeKind::IDENTIFIER &&
        expr.unary.operand->identifier.isFunctionRef) {
        const char* fn = expr.unary.operand->identifier.name.c_str();
        diag.error(Strng("`&") + fn + "`: a function is named without `&` -- write `" + fn +
                       "`, which is already its function_ptr value",
                   expr.getLocation(), "");
        return nullptr;
    }

    // Try user-defined operator overloads: exact → generic → compatibility
    //
    // THE POSITION IT WAS WRITTEN IN, not PREFIX unconditionally. `!` is declared on
    // both sides and means different things there, so asking for the wrong one would
    // resolve `!someResult` to the propagation operator.
    const Fixity writtenAs = expr.unary.postfix ? Fixity::POSTFIX : Fixity::PREFIX;
    if (expr.unary.qualifier.qualified) {
        return checkQualifiedOperator(expr, expr.unary.lexeme, writtenAs, expr.unary.qualifier,
                                      { operandType }, false, expr.unary.resolvedOp);
    }
    const TypeInfo::ConstPointer operandArg = resolutionArgType(
        *expr.unary.operand, operandType, expr.unary.lexeme, writtenAs, 0, visibleHere());
    std::vector<CallableInfo*> unAmbig;
    if (auto* resolved = tryResolveOperator(expr.unary.lexeme, writtenAs, { operandArg }, false,
                                            visibleHere(), &unAmbig)) {
        if (!unAmbig.empty()) {
            reportAmbiguousOverload("operator", expr.unary.lexeme, unAmbig, expr);
            return nullptr;
        }
        if (!checkCallerCanPropagate(resolved, expr)) return nullptr;
        setInferredType(expr, resolved->returnType());
        expr.unary.resolvedOp = ownedCallable(resolved);
        return resolved->returnType();
    }

    // Fall back to built-in operator handling
    if (expr.unary.lexeme == sym::OP_PLUS) {
        if (!types.isNumeric(operandType)) {
            diag.error("Unary + requires numeric type or user-defined operator", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, operandType);
        return operandType;
    }
    if (expr.unary.lexeme == sym::OP_MINUS) {
        if (!types.isNumeric(operandType)) {
            diag.error("Unary - requires numeric type or user-defined operator", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, operandType);
        return operandType;
    }
    if (expr.unary.lexeme == sym::OP_NOT) {
        // POSTFIX `!` IS NEVER LOGICAL NOT. With no propagation operator for the operand's
        // type it is an error, not a negation the writer did not ask for.
        if (expr.unary.postfix) {
            diag.error(Strng("Postfix ! (error propagation) has no operator for '") +
                       operandType->name.c_str() + "': a type supports it by declaring "
                       "`operator postfix !` for it",
                       expr.getLocation(), "");
            return nullptr;
        }
        if (operandType != callables.types().builtins().t_bool) {
            diag.error("Unary ! requires bool", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, callables.types().builtins().t_bool);
        return callables.types().builtins().t_bool;
    }
    if (expr.unary.lexeme == sym::OP_TILDE) {
        if (!types.isIntegral(operandType)) {
            diag.error("Unary ~ (bitwise NOT) requires integral type", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, operandType);
        return operandType;
    }
    if (expr.unary.lexeme == sym::OP_AMPERSAND) {
        // Special case: taking address of a function
        //
        // THE NAME OF A FUNCTION, NOT A VARIABLE THAT HAPPENS TO HOLD ONE, and
        // `lookup` alone cannot tell those apart: every function declaration
        // binds its name in the ORDINARY variable scope with its function type
        // (see `declare(stmt.functionDecl.name, ...)`), which is what lets a bare
        // name be used as a value. Asking "is this identifier's type callable?"
        // would answer yes for a `function_ptr` / closure / lambda VARIABLE,
        // making `&fp` yield the function-pointer type instead of a pointer to
        // the variable (and `validateAutoRefArgs` would then reject the
        // explicit `&fp` as "Cannot take address of temporary expression").
        // The registry is what knows "does this identifier name a function?",
        // so ask it.
        if (expr.unary.operand->kind == NodeKind::IDENTIFIER) {
            ISymbol name = expr.unary.operand->identifier.name;
            auto declaredType = lookup(name, &expr, expr.getLocation());
            if (declaredType && types.isCallable(declaredType)
                && !callables.overloadsIn(name, visibleHere()).empty()) {
                // Function types are already callable - return as-is
                // &functionName returns the function's own type (which is callable)
                setInferredType(expr, declaredType);
                return declaredType;
            }
        }
        // Regular lvalue check for variables
        if (!expr.unary.operand->isLValue()) {
            diag.error("Cannot take address of rvalue", expr.getLocation(), "");
            return nullptr;
        }
        auto ptrType = callables.types().registerPointer(operandType);
        setInferredType(expr, ptrType);
        return ptrType;
    }
    if (expr.unary.lexeme == sym::OP_STAR) {
        if (operandType->kind != TypeInfo::Kind::POINTER) {
            diag.error("Cannot dereference non-pointer", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, operandType->base);
        return operandType->base;
    }
    if (expr.unary.lexeme == sym::OP_PLUSPLUS || expr.unary.lexeme == sym::OP_MINUSMINUS) {
        if (operandType->kind != TypeInfo::Kind::POINTER && !types.isNumeric(operandType)) {
            diag.error("Cannot increment/decrement non-pointer, non-numeric type", expr.getLocation(), "");
            return nullptr;
        }
        setInferredType(expr, operandType);
        return operandType;
    }
    diag.error("Unknown unary operator", expr.getLocation(), "");
    return nullptr;
}

TypeInfo::ConstPointer TypeChecker::checkExprBufferLiteral(Node& expr, TypeInfo::ConstPointer expectedType) {
    auto& elems = expr.bufferLiteral.elements;
    if (elems.empty()) {
        diag.error("Cannot infer type of empty buffer literal (use explicit type annotation)", expr.getLocation(), "");
        return nullptr;
    }

    // Contextual element type. A buffer target gives it directly (T<N> →
    // T); otherwise a container target exposes it via its `element_type`
    // scoped alias (Array<T>/uset<T>/… auto-define it) — using the alias
    // keeps this container-agnostic, with no Array-name special-case. The
    // expected type IS known here (e.g. the declared `umap<int,int>[]`), so
    // leverage it: with an expected element type, each literal element is
    // checked/coerced against IT (so e.g. each `{}`→buffer-of-Pair lifts to
    // umap via the per-element converting ctor, and heterogeneous element
    // *shapes* are fine as long as each converts). Without one, the element
    // type is inferred from the first element and the rest must match it.
    TypeInfo::ConstPointer expectedElemType = nullptr;
    if (expectedType && expectedType->isBuffer()) {
        expectedElemType = expectedType->base;
    } else if (expectedType) {
        expectedElemType = expectedType->getTypeAlias(ISYM("element_type"));
    }

    TypeInfo::ConstPointer elemType;
    if (expectedElemType) {
        // Each element must equal or convert to the expected element type.
        elemType = expectedElemType;
        for (size_t i = 0; i < elems.size(); ++i) {
            auto t = checkExpr(*elems[i], expectedElemType);
            // A value-param/generic converting ctor (e.g. umap<K,V,N>(Pair<K,V><N>)
            // for each {}→buffer-of-Pair element) is specialized on demand, so
            // typesCompatible can't see it — findConvertingCtor drives the
            // specialization and confirms the per-element lift.
            if (t != expectedElemType && !typesCompatible(t, expectedElemType) &&
                !findConvertingCtor(expectedElemType, t, nullptr)) {
                diag.error(Strng("Buffer literal element type mismatch: expected '") + expectedElemType->name.c_str() +
                          "', got '" + (t ? t->name.c_str() : "NULL") + "'", expr.getLocation(), "");
                return nullptr;
            }
        }
    } else {
        // No context: infer the element type from the first element; the
        // remaining elements must match it. The elements are COPIES, so the type is what
        // the first one copies as (copiedType): `[a, b]` of two `const string`s is a
        // `string<2>`, as C++'s `{a, b}` is. Kept, the const would mint a `const string<2>`
        // and its glue only where the caller's constness happens to reach the literal.
        elemType = checkExpr(*elems[0], nullptr);
        if (elemType) elemType = copiedType(elemType);
        for (size_t i = 1; i < elems.size(); ++i) {
            // Expected to be of that type, as under a declared buffer: a literal takes it. Left at
            // its own, the `0.1f` or the `1` of `[0.25, 0.1f, 1]` was a float and an int in a
            // buffer of doubles, and a global's bytes were stored as those.
            auto t = checkExpr(*elems[i], elemType);
            // A first element that did not type-check gives no type to compare with:
            // the rest are still checked for their own diagnostics, and the literal is
            // reported below.
            if (!elemType) continue;
            if (t != elemType && !typesCompatible(t, elemType)) {
                diag.error(Strng("Buffer literal element type mismatch: expected '") + elemType->name.c_str() +
                          "', got '" + (t ? t->name.c_str() : "NULL") + "'", expr.getLocation(), "");
                return nullptr;
            }
        }
    }

    // Buffer size: a buffer literal initializing a declared buffer adopts
    // that buffer's full size (int<5> buf = [1,2] → int<5>, trailing slots
    // zeroed by genBufferLiteral). Element count must not exceed it. With
    // no buffer target the size is just the element count (e.g. feeding a
    // converting ctor like Array<T>(T<N>) where N = the literal's length).
    size_t bufCount = elems.size();
    if (expectedType && expectedType->isBuffer()) {
        size_t declCount = expectedType->elementCount();
        if (elems.size() > declCount) {
            diag.error(Strng("Too many elements for buffer of size ") + std::to_string(declCount).c_str() +
                      " (got " + std::to_string(elems.size()).c_str() + ")", expr.getLocation(), "");
            return nullptr;
        }
        bufCount = declCount;
    }
    if (!elemType) {
        // An element failed to type-check (e.g. it references an ambiguous
        // type — the element's own diagnostic was already emitted). Report
        // and bail rather than feeding null to registerBuffer.
        diag.error("Cannot infer buffer literal element type", expr.getLocation(), "");
        return nullptr;
    }
    auto bufType = callables.types().registerBuffer(elemType, bufCount);
    expr.bufferLiteral.inferredType = bufType;
    return bufType;
}

TypeInfo::ConstPointer TypeChecker::checkExprStructLiteral(
    Node& expr, [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // The type the parser resolved (a specialization), substituted by instantiation;
    // only a node without one is looked up by name.
    auto structType = expr.structLiteral.inferredType;
    if (!structType)
        structType = callables.types().get(expr.structLiteral.typeName, expr.structLiteral.module);
    if (!structType && expr.structLiteral.module.empty()) {
        std::vector<ISymbol> ambiguousModules;
        structType = callables.types().resolveIn(expr.structLiteral.typeName, visibleHere(), &ambiguousModules);
        if (!structType && !ambiguousModules.empty()) {
            std::string msg = "Ambiguous struct type '" + std::string(expr.structLiteral.typeName.c_str())
                + "' defined in modules:" + quotedModuleList(ambiguousModules);
            diag.error(Strng(msg.c_str()), expr.getLocation(), "");
            return nullptr;
        }
    }
    if (!structType) {
        diag.error(Strng("Unknown struct type: ") + expr.structLiteral.typeName.c_str(), expr.getLocation(), "");
        return nullptr;
    }

    if (structType->kind != TypeInfo::Kind::STRUCT) {
        diag.error(Strng("'") + expr.structLiteral.typeName.c_str() + "' is not a struct type", expr.getLocation(), "");
        return nullptr;
    }

    // Validate field count
    size_t expectedFields = structType->fields.size();
    size_t providedFields = expr.structLiteral.fieldValues.size();

    if (providedFields != expectedFields) {
        Strng msg = "Struct '";
        msg += expr.structLiteral.typeName.c_str();
        msg += "' expects ";
        msg += std::to_string(expectedFields).c_str();
        msg += " fields, but got ";
        msg += std::to_string(providedFields).c_str();
        diag.error(msg, expr.getLocation(), "");
        return nullptr;
    }

    // Type-check each field value with expected field type for context
    bool typeMismatch = false;
    for (size_t i = 0; i < expr.structLiteral.fieldValues.size(); ++i) {
        auto expectedFieldType = structType->fields.types[i];
        auto valueType = checkExpr(*expr.structLiteral.fieldValues[i], expectedFieldType);

        // A converting ctor on the field type (incl. value-param ctors like
        // Array<T>(T<N>), specialized on demand) makes the field init valid —
        // e.g. `Team{["a","b"]}` where `members` is Array<string> and the
        // literal is `string<2>`. IRGen materialises it via the ctor.
        if (valueType && valueType != expectedFieldType &&
            !typesCompatible(valueType, expectedFieldType) &&
            findConvertingCtor(expectedFieldType, valueType,
                               expr.structLiteral.fieldValues[i].get())) {
            continue;
        }

        if (!valueType || (valueType != expectedFieldType && !typesCompatible(valueType, expectedFieldType))) {
            Strng msg = "Field ";
            msg += std::to_string(i).c_str();
            msg += " ('";
            msg += structType->fields.names[i].c_str();
            msg += "') of struct '";
            msg += expr.structLiteral.typeName.c_str();
            msg += "' expects type '";
            msg += expectedFieldType->name.c_str();
            msg += "' but got '";
            msg += valueType ? valueType->name.c_str() : "<unresolved>";
            msg += "'";
            diag.error(msg, expr.getLocation(), "");
            typeMismatch = true;
        }
    }

    if (typeMismatch) {
        return nullptr;
    }

    // Set the inferred type on the AST node
    expr.structLiteral.inferredType = structType;
    return structType;
}

TypeInfo::ConstPointer TypeChecker::checkExprEnumVariant(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Same RAII pattern as CALL -- `inferredType` carries the enum type
    // once any path succeeds. typeName encodes "EnumName::Variant" via
    // the enum's name; declModule comes from the enum type itself.
    struct VariantResolutionGuard {
        std::vector<ResolutionRecord>* sink;
        const Node& node;
        ~VariantResolutionGuard() {
            if (!sink) return;
            auto t = node.enumVariantExpr.inferredType;
            if (!t) return;
            ResolutionRecord rec;
            rec.node       = &node;
            rec.kind       = static_cast<int>(ResolutionKind::EnumVariant);
            rec.declModule = t->module;
            rec.typeName   = t->name;
            sink->push_back(std::move(rec));
        }
    };
    VariantResolutionGuard _variantResEmit{resolutionOut_, expr};

    auto& ev = expr.enumVariantExpr;

    // #return_type::Variant(payload) — placeholder for caller's return type in #inline bodies
    if (ev.enumName == ISYM("__caller_return_type")) {
        if (!insideInlineFunction_) {
            diag.error("#return_type can only be used inside #inline function bodies", expr.getLocation(), "");
            return nullptr;
        }
        // Whether the caller returns an enum is a property of each CALL, checked there
        // (checkCallerCanPropagate), not of this body, which is checked once for all callers.
        // Type-check payload if present, but leave type resolution to IRGen
        if (ev.payload) {
            checkExpr(*ev.payload, nullptr);
            moveReturnedPayload(expr, nullptr);
        }
        setInferredType(expr, callables.types().builtins().t_caller_return_type);
        return callables.types().builtins().t_caller_return_type;
    }

    // Look up enum type
    PMOD_LOG("ENUM_VARIANT_EXPR: enumName='" << ev.enumName.c_str() << "' module='"
             << (ev.module.empty() ? "(none)" : ev.module.c_str()) << "' variant='"
             << ev.variantName.c_str() << "'");
    // The type the parser resolved (a specialization), substituted by instantiation;
    // only a node without one is looked up by name.
    auto enumType = ev.enumType;
    if (!enumType) enumType = callables.types().get(ev.enumName, ev.module);
    // Not a script-local enum: resolve among the modules this body can see
    if ((!enumType || enumType->kind != TypeInfo::Kind::ENUM) && ev.module.empty()) {
        std::vector<ISymbol> ambiguousModules;
        enumType = callables.types().resolveIn(ev.enumName, visibleHere(), &ambiguousModules);
        if (!enumType && !ambiguousModules.empty()) {
            std::string msg = "Ambiguous enum type '" + std::string(ev.enumName.c_str())
                + "' defined in modules:" + quotedModuleList(ambiguousModules);
            diag.error(Strng(msg.c_str()), expr.getLocation(), "");
            return nullptr;
        }
    }
    if (!enumType || enumType->kind != TypeInfo::Kind::ENUM) {
        diag.error(Strng("Unknown enum type: ") + ev.enumName.c_str(), expr.getLocation(), "");
        return nullptr;
    }
    ev.enumType = enumType;

    // Find variant using TypeInfo helper methods
    int variantTag = enumType->getVariantTag(ev.variantName);
    if (variantTag < 0) {
        diag.error(Strng("Unknown variant: ") + ev.enumName.c_str() + "::" + ev.variantName.c_str(), expr.getLocation(), "");
        return nullptr;
    }

    // Get payload type for this variant (t_void if no payload)
    auto payloadType = enumType->getVariantPayload(ev.variantName);

    // Check payload
    if (TypeInfo::isRealPayload(payloadType)) {
        if (ev.payload) {
            // A LOCAL RETURNED AS THE PAYLOAD MOVES INTO IT (`return Result<E, T>::ok(v)`), as
            // a local returned bare does (reference ch07: "Returning a local moves it"), rather
            // than being deep-copied into the Result. The move is checkMove's own, so its rules
            // hold.
            if (&expr == returnValueExpr_ && ev.payload->kind == NodeKind::IDENTIFIER
                && returnedLocalMoves(ev.payload->identifier.name, payloadType)) {
                const int line = ev.payload->line;
                const int column = ev.payload->column;
                ev.payload = Node::makeMoveExpr(std::move(ev.payload));
                ev.payload->line = line;
                ev.payload->column = column;
            }
            // Variant with payload provided - full enum construction
            auto actualPayloadType = checkExpr(*ev.payload, payloadType);
            if (!actualPayloadType) {
                return nullptr;  // Error already reported
            }
            // A FIELD of storage dying at the return moves too (a local was wrapped above).
            moveReturnedPayload(expr, payloadType);
            // A converting ctor on the payload type (incl. value-param ctors
            // like Array<T>(T<N>), specialized on demand) makes the payload
            // valid — e.g. `E::items(["a","b"])` where the payload is
            // Array<string> and the literal is `string<2>`.
            if (!typesCompatible(actualPayloadType, payloadType) &&
                !findConvertingCtor(payloadType, actualPayloadType, ev.payload.get())) {
                diag.error(Strng("Payload type mismatch: expected '") + payloadType->name.c_str() +
                         "', got '" + actualPayloadType->name.c_str() + "'", expr.getLocation(), "");
                return nullptr;
            }
            // Full enum value - returns enum type
            setInferredType(expr, enumType);
            return enumType;
        } else {
            // Variant expects payload but none provided - this is a tag reference for comparison
            if (enumType->isUnion()) {
                diag.error("Union variant requires a payload", expr.getLocation(), "");
                return nullptr;
            }
            // Contextual: bare `Enum::Some` where an Enum value is expected
            // (init/assign/return). Tag compares pass no enum expectedType.
            auto want = expectedType ? expectedType->unwrap() : nullptr;
            if (want && want->isEnum() && sameEnum(want, enumType)) {
                diag.error(Strng("'") + ev.enumName.c_str() + "::" + ev.variantName.c_str() +
                           "' requires a payload; use '" + ev.enumName.c_str() + "::" +
                           ev.variantName.c_str() + "(...)' to construct a value",
                           expr.getLocation(), "");
                // Recover as the enum value so the enclosing init/assign
                // doesn't cascade a second "Invalid initializer" / mismatch.
                setInferredType(expr, enumType);
                return enumType;
            }
            // Returns tag type (u8, u16, etc.) NOT enum type
            // This means `Option opt = Option::Some` will fail type checking (Option != u8)
            // But `opt.tag == Option::Some` will work (u8 == u8)
            setInferredType(expr, enumType->base);
            return enumType->base;
        }
    } else if (ev.payload) {
        diag.error(Strng("Variant '") + ev.enumName.c_str() + "::" + ev.variantName.c_str() + "' does not take a payload", expr.getLocation(), "");
        return nullptr;
    }

    // Variant without payload (like Option::None or Color::Red)
    // Enum::Variant  → tag type (for comparison: x.tag == Enum::Variant)
    // Enum::Variant() → enum type (explicit value construction)
    if (ev.emptyConstruct) {
        // Explicit construction: Enum::Variant()
        setInferredType(expr, enumType);
        return enumType;
    }

    if (enumType->hasPayload()) {
        // Enum has payloads - bare reference returns tag type to match .tag access.
        // When a value of the enum is expected, point at the missing `()`.
        auto want = expectedType ? expectedType->unwrap() : nullptr;
        if (want && want->isEnum() && sameEnum(want, enumType)) {
            diag.error(Strng("'") + ev.enumName.c_str() + "::" + ev.variantName.c_str() +
                       "' is a tag ('" + enumType->base->name.c_str() +
                       "'), not a value; use '" + ev.enumName.c_str() + "::" +
                       ev.variantName.c_str() + "()' to construct",
                       expr.getLocation(), "");
            // Recover as the enum value — see payload-missing path above.
            setInferredType(expr, enumType);
            return enumType;
        }
        setInferredType(expr, enumType->base);
        return enumType->base;
    }

    // Simple enum (no variant has payload) - returns enum type
    setInferredType(expr, enumType);
    return enumType;
}

TypeInfo::ConstPointer TypeChecker::checkExprRun(Node& expr, TypeInfo::ConstPointer expectedType) {
    // Save return type state (each nesting level has its own)
    auto prevRunExprReturnType = runExprReturnType_;
    auto prevRunExprSawReturn = runExprSawReturn_;
    ++runExprDepth_;
    // Propagate expected type for contextual typing of return values
    // (e.g., string[] a = #run { return ["a","b"]; } needs char*[] -> string[])
    runExprReturnType_ = expectedType;
    runExprSawReturn_ = false;

    // Type-check the body block (return stmts will set runExprReturnType_)
    enterScope();
    for (auto& stmt : expr.runExpr.body->block.statements) {
        checkStmtSlot(stmt);   // desugar node-swap (foreach -> for) in place
    }
    leaveScope();

    // What the block YIELDS -- which is what a return said, not what the
    // seed above says.
    //
    // `if (!runExprReturnType_) -> void` can never fire once expectedType is
    // non-null: the seed is already there. A body with no return at all
    // would be typed as the expected type, IRGen would build a wrapper for
    // that type with no RETURN in it, and the caller would read whatever was
    // left in RAX -- with a destructor in the block, whose DROP scratches RAX
    // to take the address of the dying local, `#run { string s = ...; n }`
    // hands back &s reinterpreted as an int.
    //
    // The body is a STATEMENT block (parseBlock), not a block expression,
    // so a trailing bare expression is an expression statement whose value
    // is discarded. Saying so is better than silently returning it: the
    // two forms mean different things about drop ordering.
    if (!runExprSawReturn_) {
        auto t_void = callables.types().builtins().t_void;
        if (expectedType && expectedType != t_void) {
            diag.error(
                Strng("#run block produces no value: it needs a `return`, and this "
                      "one has none. The body is a statement block, so a trailing "
                      "expression is discarded rather than returned. Expected '") +
                    expectedType->name.c_str() + "'",
                expr.getLocation(), "");
            // Error recovery: leave the seeded expected type in place. The
            // caller is mid-initialization, and reporting void here would
            // add a second, derived "cannot initialize T with void" that
            // points at the same mistake from further away.
        } else {
            runExprReturnType_ = t_void;
        }
    }
    expr.runExpr.inferredType = runExprReturnType_;
    auto result = runExprReturnType_;
    // With no expected type the block's type came from its first `return`, after any `!` in
    // that return had been checked against "not known yet".
    if (!expectedType && result && result->kind != TypeInfo::Kind::ENUM && !insideInlineFunction_)
        checkRunBlockPropagation(*expr.runExpr.body, result);

    // Restore state
    --runExprDepth_;
    runExprReturnType_ = prevRunExprReturnType;
    runExprSawReturn_ = prevRunExprSawReturn;
    return result;
}

TypeInfo::ConstPointer TypeChecker::checkExprSpawn(Node& expr,
                            [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // Validate `spawn<N>(...)` stack size. Range mirrors actor_runtime's
    // accepted [4, 1024] KB; allocator rounds up to next power of 2.
    if (expr.spawnExpr.stackSizeKB != 0) {
        int32_t kb = expr.spawnExpr.stackSizeKB;
        if (kb < 4 || kb > 1024) {
            diag.error(
                Strng("spawn<N>: stack size ") + std::to_string(kb).c_str() +
                " KB is outside the accepted range [4, 1024]",
                expr.getLocation(), "");
        }
    }

    // For spawn(actorName, args...), get the actor type directly
    if (expr.spawnExpr.actorExpr->kind != NodeKind::IDENTIFIER) {
        diag.error("spawn() requires an actor function name", expr.getLocation(), "");
        return callables.types().getActorType();
    }

    ISymbol actorFuncName = expr.spawnExpr.actorExpr->identifier.name;

    // Check that this is actually an actor function (type must already be registered)
    auto actorT = callables.types().resolveIn(actorFuncName, visibleHere(), nullptr);
    if (!actorT || actorT->kind != TypeInfo::Kind::ACTOR) {
        // Which mistake it is: a type that is no actor, a function, or a name nothing defines.
        const Strng quoted = Strng("'") + actorFuncName.c_str() + "'";
        if (actorT)
            diag.error(Strng("spawn(): ") + quoted + " is a type, not an actor", expr.getLocation(), "");
        else if (!callables.overloadsIn(actorFuncName, visibleHere()).empty())
            diag.error(Strng("spawn(): ") + quoted + " is a function, not an actor", expr.getLocation(),
                "declare it `actor name(params) { ... }` to spawn it");
        else
            diag.error(Strng("spawn(): no actor named ") + quoted, expr.getLocation(), "");
        return callables.types().getActorType();
    }

    // IRGen addresses the actor body in the module that declares the actor.
    expr.spawnExpr.actorExpr->identifier.module = actorT->module;

    // The actor function's type, set on the identifier for IRGen. An actor this unit
    // declares is in scope (registerDeclarations declares it); an imported one is not, so
    // its type comes from its body's callable in the module that declares it.
    TypeInfo::ConstPointer actorFuncType = nullptr;
    if (actorT->module == currentModuleName_) {
        actorFuncType = lookup(actorFuncName, nullptr, expr.getLocation());
    } else {
        const CallableInfo* body = nullptr;
        for (const CallableInfo* ci : callables.overloadsIn(actorFuncName, visibleHere())) {
            if (ci->module != actorT->module || ci->operatorFlag) continue;
            if (body)
                throw std::logic_error(std::string("checkExprSpawn: two bodies for actor '") +
                                       actorFuncName.c_str() + "' in its module");
            body = ci;
        }
        if (body) actorFuncType = callables.types().registerFunctionPointer(body->signature);
    }
    if (!actorFuncType)
        throw std::logic_error(std::string("checkExprSpawn: resolved actor '") + actorFuncName.c_str() +
                               "' has no function type (not declared here, no body callable in '" +
                               actorT->module.c_str() + "')");
    setInferredType(*expr.spawnExpr.actorExpr, actorFuncType);
    if (kActorDebug) {
        fprintf(stderr, "[TC SPAWN] actorFuncType=%s kind=%d fields=%zu\n",
                actorFuncType->name.c_str(), (int)actorFuncType->kind,
                actorFuncType->fields.types.size());
        for (size_t fi = 0; fi < actorFuncType->fields.types.size(); ++fi) {
            auto ft = actorFuncType->fields.types[fi];
            fprintf(stderr, "[TC SPAWN]   field[%zu] = %s size=%zu\n",
                    fi, ft ? ft->name.c_str() : "null", ft ? ft->size : 0);
        }
    }

    // The arguments are checked as a call's are: one per parameter, each one the parameter's
    // type or converting to it (a `char*` to a `string`). They were not, so `spawn(w, 1)` of a
    // two-parameter actor compiled and ran, and a wrong type failed in IRGen.
    // `[void, void]` is no parameters (the signature's sentinel for an empty list).
    const auto& sig = actorFuncType->fields.types;
    const bool noParams = sig.size() == 2 && (!sig[1] || sig[1]->name == sym::TYPE_VOID);
    const size_t paramCount = noParams ? 0 : sig.size() - 1;
    if (expr.spawnExpr.args.size() != paramCount) {
        diag.error(Strng("spawn(): actor '") + actorFuncName.c_str() + "' takes " +
                       std::to_string(paramCount).c_str() + " argument" + (paramCount == 1 ? "" : "s") +
                       ", " + std::to_string(expr.spawnExpr.args.size()).c_str() + " given",
                   expr.getLocation(), "");
    }
    // Spawn arguments are *owned* by the actor: each owning one is
    // consumed -- transferable, not a global, and a named local is marked moved
    // (IRGen moves it into the actor's heap cell). One rule with send's.
    for (size_t ai = 0; ai < expr.spawnExpr.args.size(); ++ai) {
        const TypeInfo::ConstPointer paramType =
            ai < paramCount ? actorFuncType->fields.types[ai + 1] : nullptr;
        auto argType = checkExpr(*expr.spawnExpr.args[ai], paramType);
        if (!argType || !paramType) continue;
        if (callables.types().compatibility(argType, paramType) < 0) {
            diag.error(Strng("spawn(): argument ") + std::to_string(ai + 1).c_str() + " of actor '" +
                           actorFuncName.c_str() + "' is '" + argType->name.c_str() +
                           "', and its parameter is '" + paramType->name.c_str() + "'",
                       expr.spawnExpr.args[ai]->getLocation(), "");
            continue;
        }
        consumeArgument(*expr.spawnExpr.args[ai], paramType, "spawn");
    }

    // spawn() returns a POINTER to the actor (actor<T>*), not an owning
    // handle. Actors self-manage their lifetime — the body runs until
    // it returns, at which point the actor destroys itself. The pointer
    // is a weak reference (no destructor, drop is a no-op), matching
    // Erlang PIDs / Akka ActorRefs / Tokio JoinHandles. Fire-and-forget
    // `spawn(...)` as a statement works naturally — the discarded
    // pointer has no cleanup. Callers who want to force termination
    // before the body returns must invoke kill() explicitly.
    auto actorPtrT = callables.types().registerPointer(actorT);
    setInferredType(expr, actorPtrT);
    return actorPtrT;
}

TypeInfo::ConstPointer TypeChecker::checkExprSelf(Node& expr,
                           [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    // self() is only valid inside an actor function
    if (!inActor) {
        diag.error("self() can only be used inside actor functions", expr.getLocation(), "");
    }

    // self() returns actor<currentActor>* — the canonical handle form.
    // We never produce bare actor<T> values; everything goes through
    // pointers (matching what spawn() returns). If we can't identify
    // the enclosing actor for some reason, fall back to a generic
    // actor* — still a pointer, no value-form leak.
    TypeInfo::ConstPointer actorT = nullptr;
    if (currentFunction && currentFunction->kind == NodeKind::ACTOR_FUNCTION_DECL) {
        actorT = callables.types().get(currentFunction->actorFunctionDecl.name,
                                       currentModuleName_);   // the body's own actor
    }
    if (!actorT) actorT = callables.types().getActorType();
    auto actorPtrT = callables.types().registerPointer(actorT);
    setInferredType(expr, actorPtrT);
    return actorPtrT;
}

TypeInfo::ConstPointer TypeChecker::checkExprMove(Node& expr,
                           [[maybe_unused]] TypeInfo::ConstPointer expectedType) {
    auto& moveData = expr.moveExpr;
    if (!moveData.value) {
        diag.error("move() requires an argument", expr.getLocation(), "");
        return nullptr;
    }
    // move() needs an lvalue — something with a stable address whose
    // bytes IRGen can memcpy out and zero. IDENTIFIER, MEMBER_ACCESS
    // (`obj.field`), INDEX (`arr[i]`) and `*ptr` all qualify.
    if (!moveData.value->isLValue()) {
        diag.error("move() requires an lvalue (variable, field, or index expression)",
                   moveData.value->getLocation(), "");
        return nullptr;
    }
    auto argType = checkExpr(*moveData.value, nullptr);
    if (!argType) return nullptr;

    // A move IS a relocation: IRGen memcpys the bytes to the destination and
    // zeroes the source, so the value ends up at a different address. That is
    // exactly what PINNED forbids, and it is the one relocation path the
    // container-side isRelocatable guards never see, because it goes through
    // the language rather than through realloc / memmove / memcpy in a module.
    // Checked BEFORE the needsCleanup test below so the diagnostic names the
    // real reason: a pinned type with no ownership would otherwise be told
    // "move() is not meaningful", which sends the reader somewhere unhelpful.
    if ((argType->unwrap()->flags & callables.types().bits().NONMOVABLE) != 0) {
        // NONMOVABLE is currently only ever derived from PINNED, but it is a
        // separate trait precisely so a type can be non-movable WITHOUT being
        // pinned (a deleted move ctor). Report which one actually
        // applies rather than assuming, so this message does not become wrong
        // the moment a second producer exists.
        bool pinned = (argType->unwrap()->flags & callables.types().bits().PINNED) != 0;
        Strng msg = Strng("Cannot move type '") + argType->name.c_str() + "': ";
        msg = msg + (pinned
            ? "it is PINNED, and a move relocates the bytes to a new address."
            : "it is not movable.");
        msg = msg + " Pass it by pointer instead.";
        diag.error(msg, expr.getLocation(), "");
        return nullptr;
    }

    // A POD's move is a plain copy: nothing is given up, so the
    // source is neither marked moved nor emptied, and the result is the value itself, which
    // binds a T&& as any POD value does. Not one whose copy is forbidden (movesByCopy).
    //
    // A generic specialization answers needsCleanup correctly even before its destructor has
    // been instantiated: ownership is DECLARED from the template when the specialization is
    // created (see pushCtorDtorTemplates). Otherwise `move()` on a `T[]` local inside a
    // generic function would be taken for a POD's -- the pending ctor/dtor queue is drained at
    // statement boundaries, so the mid-body specialization has no HAS_DESTRUCTOR yet, and for
    // a container of raw pointers and sizes that flag is the only evidence of ownership.
    if (callables.types().movesByCopy(argType)) {
        setInferredType(expr, argType);
        return argType;
    }

    // A PLAIN BY-VALUE PARAMETER IS A BORROW, so moving out of one transfers
    // ownership the callee does not have. A non-POD parameter declared `T` is passed
    // by hidden pointer and ALIASES the caller's object -- the inliner's own
    // `returnAddrOfRootIdent` guard is built on that fact -- so the memcpy-and-zero a
    // move performs lands in the CALLER's storage. The caller wrote an ordinary
    // argument, has no syntactic marker that it was consumed, and goes on using a
    // value that is now zeroed.
    //
    // `T&&` is the declared form for a callee that owns its argument (reference
    // ch07: "T&& parameters are passed by address (like borrowed T) but the callee
    // OWNS the data"), and it enforces the contract the plain form cannot: overload
    // resolution only binds an explicit `move(...)`, so the relinquishing is visible
    // at every call site.
    //
    // Rejected here beside the POD and PINNED cases because it is the same kind of
    // question -- "is this thing movable at all" -- and because the failure is
    // otherwise SILENT: the caller's value degrades as it goes on being used, which
    // presents as a bug somewhere else.
    //
    // The rule is the SCOPE's fact (borrowedParams, declareParam), so it holds for a
    // function's, a closure's and a lambda's parameters alike, and not for an actor's or a
    // coroutine function's, which own theirs. A local shadowing the name is not one: `declare`
    // clears the fact. It holds for a part of the parameter too (`move(s.name)`, `move(xs[0])`),
    // which lies in the caller's storage as well.
    if (const Node* root = movedPlaceRoot(*moveData.value)) {
        const ISymbol moved = root->identifier.name;
        if (isBorrowedParam(moved)) {
            diag.error(Strng("Cannot move parameter '") + moved.c_str()
                       + "': a by-value parameter is BORROWED, so moving it empties the "
                         "caller's own variable. Declare it '"
                       + exprInferredType(*root, callables.types())->name.c_str()
                       + "&&' to take ownership (callers then write move(...) at the "
                         "call site), or copy out of it instead.",
                       expr.getLocation(), "");
            return nullptr;
        }
    }
    // A const value is not given up: its owner promised not to change it, and a move empties
    // it. Refused here, with its location, rather than reaching IRGen as a move it cannot make.
    if (argType->isConst()) {
        diag.error(Strng("Cannot move a const '") + TypeRegistry::withoutConst(argType)->name.c_str()
                   + "': a move empties its source. Use clone(...) to pass a copy.",
                   expr.getLocation(), "");
        return nullptr;
    }

    // Use-after-move tracking is name-based (markAsMoved keys off an
    // ISymbol), so it only applies when the moved-from is a plain
    // identifier. For container-slot or struct-field moves we rely on
    // the IRGen-side memcpy + memset zeroing the slot — any later
    // destructor walk through the container/struct sees a nulled-out
    // slot and skips cleanup. The user gives up the use-after-move
    // diagnostic in exchange for the partial-move ergonomics; the
    // runtime is still safe (no double-free, no UAF).
    //
    // A GLOBAL moved out is left zeroed, its valid empty value, and every function may go on
    // reading it: it is not marked, since a name marked here
    // would follow into later functions as a false "use of moved variable".
    const bool global = moveData.value->kind == NodeKind::IDENTIFIER &&
                        isGlobalName(moveData.value->identifier.name) &&
                        scopeDeclaring(moveData.value->identifier.name) == 0;
    if (moveData.value->kind == NodeKind::IDENTIFIER && !global) {
        ISymbol varName = moveData.value->identifier.name;
        if (isVariableMoved(varName)) {
            diag.error(Strng("Cannot move variable '") + varName.c_str() + "' — already moved",
                       moveData.value->getLocation(), "");
            return nullptr;
        }
        markAsMoved(varName, moveData.value->getLocation());
    }

    // Produce T&& type so overload resolution can pick move-aware overloads
    auto rvalueRefType = callables.types().registerRvalueRef(argType);
    setInferredType(expr, rvalueRefType);
    return rvalueRefType;
}

bool TypeChecker::signaturesMatch(TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
    if (a->fields.types.size() != b->fields.types.size())
        return false;
    for (size_t i = 0; i < a->fields.types.size(); ++i) {
        if (!typesCompatible(a->fields.types[i], b->fields.types[i]))
            return false;
    }
    return true;
}

void TypeChecker::checkWithStmt(const Node& w) {
    auto objExpr = w.withStmt.object.get();
    if (!objExpr) {
        diag.error("'with' requires an object expression", w.getLocation(), "");
        if (w.withStmt.body) checkStmt(*w.withStmt.body);
        return;
    }
    if (objExpr->kind == NodeKind::IDENTIFIER) {
        ISymbol name = objExpr->identifier.name;

        // Verify it exists and is a struct
        auto type = lookup(name, nullptr, objExpr->getLocation());  // normal lookup -- finds variable type
        if (!type) {
            diag.error(Strng("'with' object '") + name.c_str() + "' is not declared",
                       w.getLocation(), "");
            if (w.withStmt.body) checkStmt(*w.withStmt.body);
            return;
        }
        if (type->kind != TypeInfo::Kind::STRUCT) {
            diag.error("'with' requires a struct object", w.getLocation(), "");
            if (w.withStmt.body) checkStmt(*w.withStmt.body);
            return;
        }

        // The parser wrote each `.field` of the body as `name.field`.
        if (w.withStmt.body) checkStmt(*w.withStmt.body);
    }
    else {
        diag.error("'with' only supports direct identifiers (e.g. with obj { ... })", w.getLocation(), "");
        if (w.withStmt.body) checkStmt(*w.withStmt.body);
    }
}

// =============================================================================
// Inline assembly (#asm)
// =============================================================================
//
// Validates the parsed ASM_BLOCK AST :
//   1. Inner instructions must not write RBP or RSP (preserve unwind
//      state). THIS is the invariant unwind correctness actually depends on:
//      the unwind info describes the PROLOGUE, and the body's contract is that
//      RSP is stable across it (see cc_lowering's note on the outgoing-arg
//      area). An RSP write breaks that; a balanced CALL does not.
//   2. Each input expression is type-checked normally so its `inferredType`
//      lands -- vreg allocation and the width check consume it.
//
// A `pin` block, block-local labels with JMP/Jcc, and a CALL operand are all
// accepted; there is no leaf-only (no CALL/RET) check in this path.
//
// CALL / JMP ACCEPT A FUNCTION NAME. `CALL cp_step;` is the ordinary
// direct call the compiler already emits everywhere, reached from asm: the
// name resolves against the callable registry here, IRGen turns it into
// CALL_R + FLAG_CALL_DIRECT_REL32 with the funcId in `imm` (exactly what
// lower_call_direct builds), and the emitter's direct-call path writes
// `E8 <rel32>` plus a relocation. No new opcode and no new encoding -- a
// direct call IS `call rd` whose target is known at link time.
//
// The host reserves the callee's Win64 shadow space on the block's behalf
// (frame_layout.cpp), because the block cannot: reserving it would mean
// writing RSP, which invariant 1 forbids.
// Does `op`'s operand shape accept the user's operand list? resolveAsmMnemonic's per-row test.
bool asmRowMatchesOperands(Op op, const std::vector<AsmOperand>& ops) {
    const auto sh = opshape::operandShape(op);
    // The parser emits MEM operands for `[reg]` syntax, so route :
    //   sh.disp / sh.scale set (mem-form row) + no MEM operand
    //     -> reject (the RR row is the correct match ; falling
    //        through would let Dynamic slots on VMOVAPS_RM /
    //        VBROADCASTSS_RM eat two REG operands and shadow the
    //        RR row's win).
    //   sh.disp / sh.scale set + MEM operand present -> proceed
    //     with the walk, letting the MEM branch below consume
    //     rs2/rs3 as documented.
    //   Neither sh.disp/scale nor a MEM operand -> proceed
    //     (register-only RR path).
    //   MEM operand present but row has no disp/scale -> the MEM
    //     branch below returns false, correctly rejecting.
    const bool rowIsMem = (sh.disp || sh.scale);
    bool opsHaveMem = false;
    for (const auto& opi : ops) {
        if (opi.kind == AsmOperandKind::MEM) { opsHaveMem = true; break; }
    }
    if (rowIsMem && !opsHaveMem) return false;
    // Collect the row's register-slot classes in left-to-right order.
    // Note : for cmp/test the rd slot is absent ; the first user
    // operand maps to rs1. We mirror the IRGen routing : if rd
    // slot is present, it's the first ; otherwise rs1 is.
    struct SlotCls { opshape::Cls cls; uint8_t width; bool present; };
    SlotCls slots[4];
    int nSlots = 0;
    auto addSlot = [&](const opshape::Slot& s) {
        if (s.role == opshape::Role::None) return;
        slots[nSlots++] = { s.cls, s.width, true };
    };
    // A masked store is written `[mem], mask, value`: the base, then the mask (rs3),
    // then the value (rs1); its index rides in the memory operand.
    if (isMaskedStore(op)) {
        addSlot(sh.rd);
        addSlot(sh.rs3);
        addSlot(sh.rs1);
    } else {
        addSlot(sh.rd);
        addSlot(sh.rs1);
        addSlot(sh.rs2);
        addSlot(sh.rs3);
    }

    // Walk operands. Each IMM operand requires `sh.imm == true` ;
    // each REG operand consumes the next slot and must match its Cls ;
    // each MEM operand requires `sh.disp == true` and consumes TWO
    // consecutive slots (base + index) both of which must be Cls::Gpr.
    int slotIdx = 0;
    bool sawImm = false;
    for (const auto& opi : ops) {
        if (opi.kind == AsmOperandKind::IMM) {
            if (!sh.imm) return false;
            if (sawImm) return false;   // at most one imm
            sawImm = true;
            continue;
        }
        // A LABEL operand is only valid on jump rows
        // (JMP_REL32 / JCC_REL32), which have zero register slots
        // and take the target as rel32 baked into the instruction.
        // Rejecting LABEL on non-jump rows here (rather than in
        // the later checkAsmBlock LABEL pass) surfaces the error
        // at row match time so `MOVSD label` fails as "no matching
        // row" rather than resolving spuriously.
        if (opi.kind == AsmOperandKind::LABEL) {
            using FK = InstrDesc::FasmKind;
            const FK fk = kInstrTable[static_cast<size_t>(op)].fasm_kind;
            // INDIRECT_BR_R (CALL_R / JMP_R) takes a NAME as well as a
            // register. `CALL foo` is the same instruction as `CALL rax`
            // with a link-time-known target: the emitter already expresses
            // exactly that as CALL_R + FLAG_CALL_DIRECT_REL32 (callee
            // funcId in `imm`) and turns it into `E8 <rel32>` plus a
            // relocation (jit_emitter_self.cpp, the direct-call path).
            // So there is no direct-call opcode to invent -- a direct call
            // IS `call rd` with the target resolved statically.
            if (fk != FK::JCC_REL32 && fk != FK::JMP_REL32 &&
                fk != FK::INDIRECT_BR_R) {
                return false;
            }
            continue;
        }
        if (opi.kind == AsmOperandKind::MEM) {
            // A memory operand routes to the
            // ARITH_RM shape's rs2 (mem base) + rs3 (mem index).
            // Row must have `sh.disp` set (marks it as a memory-form
            // row). Skip any leading XMM slots (they're the RMW
            // mirror or accumulator source that IRGen auto-fills
            // from the preceding REG operand) and consume the next
            // Gpr / Dynamic slot for the base ; if the operand has
            // an index register (hasIndex), also consume the next
            // slot for it. A memory operand without an index
            // (`[base + disp]`) should only consume ONE slot ;
            // eating two shadows the value-register slot of MR
            // (store) rows like MOVSD_MR / MOV_MR (rd=base,
            // rs1=value_xmm) and makes them un-selectable.
            if (!sh.disp) return false;
            while (slotIdx < nSlots &&
                   slots[slotIdx].cls == opshape::Cls::Xmm) {
                ++slotIdx;
            }
            // Consume ONE opshape slot for the memory base. The
            // encoder writes the index register into instr.rs2 /
            // rs3 via the auto-SIB path (see irgen_stmts.cpp @
            // MemBasePos routing) regardless of whether the row's
            // opshape declared a matching slot -- LEA_R declares
            // rd + rs1 only, but supports `[base + index * scale]`
            // through the extra Instruction fields. Requiring a
            // second opshape slot for the index would falsely
            // reject legitimate 2-slot memory forms.
            if (slotIdx + 1 > nSlots) return false;
            const auto& baseSlot = slots[slotIdx++];
            if (baseSlot.cls != opshape::Cls::Gpr &&
                baseSlot.cls != opshape::Cls::Dynamic) return false;
            continue;
        }
        if (slotIdx >= nSlots) return false;  // more reg operands than slots
        const auto& slot = slots[slotIdx++];
        opshape::Cls want = slot.cls;
        // opshape::Cls::Dynamic means the row resolves the class
        // per-instance from the register -- accept either GPR or XMM
        // (the only op currently using Dynamic is COPY).
        if (want == opshape::Cls::Dynamic) continue;
        // The operand's register file against the slot's: GPR, vector or mask (a k register --
        // KMOVQ k, r64 and KMOVQ r64, k share a mnemonic and differ only here).
        const opshape::Cls got = opi.reg.regClass == AsmRegClass::XMM    ? opshape::Cls::Xmm
                               : opi.reg.regClass == AsmRegClass::MASK   ? opshape::Cls::Mask
                                                                         : opshape::Cls::Gpr;
        if (want != got) return false;
        // Slot width preference (GPR, and XMM/YMM) : if the row's
        // Slot specifies a specific width,
        // the user's operand must match. Distinguishes rows sharing
        // a mnemonic that differ only by operand size --
        // CVTSI2SS_R32_RR (r32) vs CVTSI2SS_RR (r64) for GPR ;
        // VCVTDQ2PS_XMM_RR (xmm, w=16) vs VCVTDQ2PS_RR (ymm, w=32)
        // for XMM. Width=0 = "any".
        if (slot.width != 0 && slot.width != opi.reg.width) {
            return false;
        }
    }
    // A memory-form row that declares an immediate but NO register
    // source slot (`sh.disp && sh.imm && !rs1`) is the
    // memory-destination-immediate shape -- MOV_MI / CMP_MI, whose
    // only source IS the immediate. Such a row must not match an
    // operand list that carries no immediate.
    //
    // Without this, `CMP [slot], edx` matches CMP_MI: the walk is
    // positional, the MEM operand takes the base slot (rd), and the
    // register then lands in rs2 -- which on this shape is a memory
    // INDEX slot, not a value slot. The row would encode a compare
    // against an immediate the source never wrote, and quietly reindex
    // the address by the value register.
    //
    // Scoped to the shape rather than to op names: every other
    // imm-declaring row either has a register source (MOV_RM, LEA) or
    // no memory operand at all (MOV_RI, the shift-imm rows), and the
    // jump rows carry their target in `imm` via a LABEL with no `disp`.
    if (sh.imm && sh.disp && !sh.rs1.present() && !sawImm) return false;
    // Must have consumed at least the required register slots up
    // to the count of REG operands ; extra unfilled slots are
    // tolerated (some ops have an RMW mirror in rs1 that the asm
    // body doesn't surface as a separate operand).
    //
    // Not the multi-operand `imul` forms: the two-operand `imul rd, rs1`
    // has a real source in rs1, no mirror, and the three-operand
    // `imul rd, rs1, imm32` means nothing without its immediate. One
    // register is the one-operand widening `imul r` (IMUL_R, RDX:RAX =
    // RAX * r), the last row of that mnemonic; tolerated, `IMUL r9`
    // encoded `imul r9, r9, 0`.
    using FKind = InstrDesc::FasmKind;
    const FKind kind = kInstrTable[static_cast<size_t>(op)].fasm_kind;
    if (kind == FKind::IMUL_RR_2OP && slotIdx < 2) return false;
    if (kind == FKind::IMUL_RI_3OP && !sawImm) return false;
    // Nor a shift or rotate: it names its count, an immediate (`shr r, 1`, the imm row) or CL
    // (`shr r, cl`, the by-CL row, whose count is CL and only CL). Tolerated, `SHR r14d` --
    // AT&T's shift by one, transcribed without its implied 1 -- matched the by-CL row and
    // shifted by whatever CL held, and `SHR eax, edx` shifted by CL too.
    if (kind == FKind::SHIFT_BY_SIZE_IMM && !sawImm) return false;
    if (kind == FKind::SHIFT_BY_SIZE) {
        int regOperands = 0;
        const AsmOperand* count = nullptr;
        for (const auto& opi : ops)
            if (opi.kind == AsmOperandKind::REG && ++regOperands == 2) count = &opi;
        if (!count || count->reg.regClass != AsmRegClass::GPR || count->reg.index != 1 || count->reg.width != 1)
            return false;
    }
    return true;
}

// Resolve an asm-source opcode mnemonic (case-insensitive) against
// `kInstrTable`: -1 if no row has the same fasm_mnemonic.
// Pick the kInstrTable row whose mnemonic matches AND whose operand
// shape (per-slot register class : GPR vs XMM) is consistent with the
// user's actual operand-class sequence.
//
// Why disambiguation matters : ops like MOVD have TWO rows with the
// same mnemonic -- MOVD_XR (XMM <- GPR : rd=XMM, rs1=GPR) and MOVD_RX
// (GPR <- XMM : rd=GPR, rs1=XMM). A pure mnemonic-only resolver picks
// whichever row comes first in the table, so `MOVD rax, xmm1` (a
// XMM->GPR move) would resolve to MOVD_XR and the encoder would emit
// `movd xmm0, ecx` (the wrong direction). Same pattern for
// MOVQ_XR/MOVQ_RX, etc.
//
// Disambiguation walks the operand list left-to-right :
//   1. IMM operands are accepted only if the op's opshape declares
//      `imm = true` (i.e. it actually takes an immediate). They match
//      no register slot.
//   2. REG operands match successive non-Imm register slots in opshape
//      order (rd -> rs1 -> rs2 -> rs3), checking the slot's `Cls`
//      against the operand's AsmRegClass (GPR / XMM).
//   3. CMP/TEST-shape ops have rd absent ; the first REG operand maps
//      to rs1 in that case.
// The first row that consistently matches the whole operand sequence
// wins ; on no match we return -1 (caller surfaces an "unknown opcode
// for these operand types" diagnostic).
int resolveAsmMnemonic(ISymbol mnemonic, const std::vector<AsmOperand>& ops) {
    if (!mnemonic.c_str() || !*mnemonic.c_str()) return -1;
    // Lowercase compare for the source mnemonic.
    const std::string lowerStr = asmNameLower(mnemonic.c_str());
    const char* lower = lowerStr.c_str();

    // MOVX_RR is a compiler-internal parent op with 6 sub-rows keyed by
    // (source-size, signed). The kInstrTable stores its fasm_mnemonic
    // as "movx" -- a tag for diagnostics, not a real x86 mnemonic.
    // Users typing #asm write the actual x86 mnemonics : "movsxd",
    // "movsx", "movzx". Translate those to "movx" for the row match ;
    // #asm's IRGen (irgen_stmts.cpp) then reads the original user
    // mnemonic to populate instr.size + FLAG_SIGNED so the encoder
    // picks the right sub-row.
    const char* rowMatchMnemonic = lower;
    if (std::strcmp(lower, "movsxd") == 0 ||
        std::strcmp(lower, "movsx")  == 0 ||
        std::strcmp(lower, "movzx")  == 0) {
        // Register-source form -> MOVX_RR (fasm_mnemonic="movx").
        // Memory-source form -> MOVX_RM, the memory-source sibling. Both
        // MOVX ops carry (source-size, signed) that IRGen (irgen_stmts.cpp)
        // populates from the user mnemonic + operand widths. Both carry the
        // tag "movx", so the walk below cannot tell them apart by mnemonic --
        // a memory operand returns MOVX_RM's row directly. kInstrTable
        // indexes static Ops by value, so the row index IS the Op value.
        bool hasMem = false;
        for (const auto& opi : ops) {
            if (opi.kind == AsmOperandKind::MEM) { hasMem = true; break; }
        }
        if (hasMem) return static_cast<int>(Op::MOVX_RM);
        rowMatchMnemonic = "movx";
    }
    // An EVEX lane-width spelling (`vmovdqa32`) names its row's instruction; under a write mask
    // checkAsmAvx512 holds its lane width to the row's.
    if (const AsmEvexLaneAlias* alias = asmEvexLaneAlias(lower)) rowMatchMnemonic = alias->row;
    // Standard x86 condition-code alias spellings : jz/jnz, jc/jnc,
    // jnae/jnb/jna/jnbe/jnge/jnl/jng/jnle (and the same suffixes on
    // setcc / cmovcc) name the exact same condition bits as a mnemonic
    // the table stores (e/ne/b/ae/be/a/l/ge/le/g). Hand-ported asm uses
    // either spelling interchangeably ; normalize the suffix so both
    // resolve. The condition comes from the resolved row's Op, so no
    // downstream consumer sees the alias.
    char ccAliasBuf[16];
    {
        const char* prefix = nullptr;
        const char* suffix = nullptr;
        if (lower[0] == 'j' && lower[1]) { prefix = "j"; suffix = lower + 1; }
        else if (std::strncmp(lower, "set", 3) == 0 && lower[3]) { prefix = "set"; suffix = lower + 3; }
        else if (std::strncmp(lower, "cmov", 4) == 0 && lower[4]) { prefix = "cmov"; suffix = lower + 4; }
        if (prefix) {
            static const char* const kCcAlias[][2] = {
                {"z", "e"}, {"nz", "ne"}, {"c", "b"}, {"nc", "ae"},
                {"nae", "b"}, {"nb", "ae"}, {"na", "be"}, {"nbe", "a"},
                {"nge", "l"}, {"nl", "ge"}, {"ng", "le"}, {"nle", "g"},
            };
            for (const auto& alias : kCcAlias) {
                if (std::strcmp(suffix, alias[0]) == 0) {
                    std::snprintf(ccAliasBuf, sizeof(ccAliasBuf), "%s%s", prefix, alias[1]);
                    rowMatchMnemonic = ccAliasBuf;
                    break;
                }
            }
        }
    }

    int firstMnemonicMatch = -1;
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        const InstrDesc& row = kInstrTable[i];
        if (!row.fasm_mnemonic) continue;
        // The self-emitter's own rows, bar the few #asm can spell.
        if (isEmitTimeOnly(static_cast<Op>(i)) && !isAsmSurfaced(static_cast<Op>(i))) continue;
        if (std::strcmp(row.fasm_mnemonic, rowMatchMnemonic) != 0) continue;
        if (firstMnemonicMatch < 0) firstMnemonicMatch = (int)i;
        // Disambiguate load-form (RM, memory-base in rs1 / rs2) from
        // store-form (MR, memory-base in rd) using the row's MemBasePos tag.
        // Both share the ENC_ARITH_RM opshape so matchOperands accepts both
        // for either operand order ; without this check `MOVSD [mem], xmm`
        // silently resolves to MOVSD_RM (the load row, listed first) and
        // the encoder drops the memory operand -- emits a reg-reg MOVSD.
        // The rule reads directly off the row :
        //   MemBasePos::Rd            -> store : first operand must be MEM
        //   MemBasePos::Rs1 / ::Rs2   -> load  : first operand must be REG
        //   MemBasePos::None          -> not a memory-form row ; the walk's
        //                                rowIsMem check above already handled it
        if (row.mem_base_pos == MemBasePos::Rd) {
            if (ops.empty() || ops[0].kind != AsmOperandKind::MEM) continue;
        } else if (row.mem_base_pos == MemBasePos::Rs1 ||
                   row.mem_base_pos == MemBasePos::Rs2) {
            if (!ops.empty() && ops[0].kind == AsmOperandKind::MEM) continue;
        }
        if (asmRowMatchesOperands(row.op, ops)) return (int)i;
    }
    // Mnemonic known but no row accepted this operand shape. Return
    // -2 as a distinct sentinel from -1 ("unknown opcode") so the
    // caller can surface a precise "no matching form" diagnostic
    // rather than silently falling through to the first mnemonic
    // match (whose operand classes don't fit the user's operands,
    // producing wrong bytes downstream). Example : `MOVZX r32,
    // [mem]` -- the parser accepts the operand shape, but instr_table
    // has no MOVX_RM row, so we MUST reject here instead of picking
    // MOVX_RR and pretending the MEM operand is a register.
    if (firstMnemonicMatch >= 0) return -2;
    return -1;
}

// May an #asm block define this register? RSP never -- it is the stack
// pointer and, frameless, the base of every local and spill. RBP only when the
// compile omits the frame pointer (-O1/-O2), where it is an ordinary CSR. Empty
// when allowed, else the diagnostic. ONE rule for instruction destinations and
// for in/out/clobber constraints: a constraint defines the register as surely
// as an instruction does (`in` writes it before the block), and checking only
// destinations would let `in(rbp, v)` through at -O0.
// The immediates an x86 op whose destination is `width` bytes wide can encode EXACTLY. At
// 1/2/4 bytes an immediate is written at the operand's own width, so any bit pattern of
// that width is exact (signed or unsigned spelling). At 8 bytes the imm32 forms are
// SIGN-EXTENDED, so only [INT32_MIN, INT32_MAX] is exact -- `ADD rax, 4294967295` encodes
// as -1, and the interpreter adds the literal -- unless the op has a true imm64 form (MOV).
static void asmImmRange(uint8_t width, bool hasImm64, int64_t& lo, int64_t& hi) {
    switch (width) {
        case 1: lo = INT8_MIN;  hi = 0xFF;        return;
        case 2: lo = INT16_MIN; hi = 0xFFFF;      return;
        case 4: lo = INT32_MIN; hi = 0xFFFFFFFFLL; return;
        case 8:
            lo = hasImm64 ? INT64_MIN : INT32_MIN;
            hi = hasImm64 ? INT64_MAX : INT32_MAX;
            return;
        default:
            throw std::logic_error("asmImmRange: destination width " + std::to_string(width) +
                                   " is not a GPR / memory width");
    }
}

// The width of an #asm destination operand: a register's own, or a memory operand's size
// prefix. 0 when neither pins it (a memory destination without a prefix, which the checker
// rejects separately for the immediate forms).
static uint8_t asmDestWidth(const AsmOperand& op) {
    if (op.kind == AsmOperandKind::REG) return op.reg.width;
    if (op.kind == AsmOperandKind::MEM) return op.mem.width;
    return 0;
}

static Strng asmFrameRegViolation(const AsmPhysReg& r) {
    if (r.regClass != AsmRegClass::GPR) return Strng("");
    const bool frameless = framelessAtOptLevel(ModuleLoader::getOptLevel());
    if (r.index == 4) {
        return Strng("#asm: writes to RSP are forbidden ; the block must not "
                     "perturb unwind-relevant state");
    }
    if (r.index == 5 && !frameless) {
        return Strng("#asm: writes to RBP are forbidden ; the block must not "
                     "perturb unwind-relevant state -- RBP is the frame "
                     "pointer at -O0 ; it is writable at -O1/-O2, where the "
                     "frame pointer is omitted");
    }
    return Strng("");
}

// What an asm block's instructions write beyond its declared registers: the user's
// in/out masks the derivation is measured against, then the derived clobbers and flags.
struct AsmClobberDerivation {
    // Declared out(): written, and the write surfaces. An in()-only register is loaded before
    // the block and nothing after it assumes it written, so a block writing one clobbers it.
    PhysRegSet outputs;
    PhysRegSet clobbers;   // written and not declared out(): implicit clobbers
    bool flags = false;
};

// The operand shape the user actually wrote, for the "no encoder form" diagnostic (e.g.
// "r32, [mem]" for a MOVZX with no MOVX_RM form).
Strng asmOperandShapeDesc(const std::vector<AsmOperand>& operands) {
    Strng shapeDesc;
    for (size_t i = 0; i < operands.size(); ++i) {
        if (i) shapeDesc = shapeDesc + Strng(", ");
        const auto& opi = operands[i];
        switch (opi.kind) {
            case AsmOperandKind::REG: {
                char buf[16];
                const char* cls = (opi.reg.regClass == AsmRegClass::XMM)
                    ? (opi.reg.width == 32 ? "ymm" : "xmm")
                    : "r";
                if (opi.reg.regClass == AsmRegClass::GPR) {
                    std::snprintf(buf, sizeof(buf), "r%d", int(opi.reg.width) * 8);
                } else {
                    std::snprintf(buf, sizeof(buf), "%s", cls);
                }
                shapeDesc = shapeDesc + Strng(buf);
                break;
            }
            case AsmOperandKind::IMM:   shapeDesc = shapeDesc + Strng("imm"); break;
            case AsmOperandKind::MEM:   shapeDesc = shapeDesc + Strng("[mem]"); break;
            case AsmOperandKind::LABEL: shapeDesc = shapeDesc + Strng("label"); break;
        }
    }
    return shapeDesc;
}

bool TypeChecker::checkAsmConstraintRegs(const Node& stmt) {
    const auto& data = stmt.asmBlock;
    for (const auto& c : data.constraints) {
        if (c.kind != AsmConstraintKind::In && c.kind != AsmConstraintKind::Out &&
            c.kind != AsmConstraintKind::Clobber) continue;   // memread/memwrite name no register
        Strng bad = asmFrameRegViolation(c.physReg);
        if (bad.empty()) continue;
        diag.error(bad + Strng(" (named by a constraint: ") + c.physReg.name.c_str() +
                   Strng(")"), stmt.getLocation(), "");
        return false;
    }

    // `#asm pin ...` accepts the same operand shapes as shim. The
    // mode flag is threaded into the AsmBlockPayload so the post-
    // copy-elim verifier can enforce "0 marshal MOVs at the boundary
    // or clean error" -- IRGen still emits the marshal COPYs, and
    // the guarantee comes from the verifier refusing a block whose
    // COPYs failed to coalesce into self-moves.
    //
    // Detect trivially-impossible cases here : two `in()` or two
    // `out()` constraints naming the SAME phys reg with distinct
    // value expressions can never be satisfied (a phys reg holds
    // one value at a time). Surface as a type-check diagnostic
    // rather than a mysterious post-regalloc failure.
    if (data.mode == AsmMode::PIN) {
        auto isDistinctExpr = [](const Node* a, const Node* b) -> bool {
            if (!a || !b) return true;
            if (a->kind != b->kind) return true;
            if (a->kind == NodeKind::IDENTIFIER)
                return a->identifier.name != b->identifier.name;
            return true;  // conservative : nested exprs treated as distinct
        };
        for (size_t i = 0; i < data.constraints.size(); ++i) {
            const auto& ci = data.constraints[i];
            if (ci.kind != AsmConstraintKind::In &&
                ci.kind != AsmConstraintKind::Out) continue;
            for (size_t j = i + 1; j < data.constraints.size(); ++j) {
                const auto& cj = data.constraints[j];
                if (ci.kind != cj.kind) continue;
                if (ci.physReg.regClass != cj.physReg.regClass) continue;
                if (ci.physReg.index != cj.physReg.index) continue;
                if (!isDistinctExpr(ci.valueExpr.get(), cj.valueExpr.get())) continue;
                diag.error(Strng("#asm pin: two ") +
                           (ci.kind == AsmConstraintKind::In ? "in()" : "out()") +
                           Strng(" constraints both pin ") +
                           ci.physReg.name.c_str() +
                           Strng(" to distinct values ; one physical register cannot hold two"),
                           stmt.getLocation(), "");
                return false;
            }
        }
    }
    return true;
}

// Stack-local declarations : validate type name is one we support,
// check for duplicates, and populate a name set so operand-side
// `[localname]` references can be resolved / rejected here rather
// than surfacing later as an IRGen exception.
bool TypeChecker::checkAsmLocals(const Node& stmt) {
    const auto& data = stmt.asmBlock;
    std::unordered_set<uint32_t> declaredLocals;
    for (const auto& L : data.locals) {
        const char* ts = L.typeName.c_str();
        const bool typeOk =
            std::strcmp(ts, "i8")   == 0 ||
            std::strcmp(ts, "i16")  == 0 ||
            std::strcmp(ts, "i32")  == 0 ||
            std::strcmp(ts, "i64")  == 0 ||
            std::strcmp(ts, "m128") == 0 ||
            std::strcmp(ts, "m256") == 0;
        if (!typeOk) {
            diag.error(Strng("#asm: unknown local type '") + ts +
                       Strng("' -- supported : i8 / i16 / i32 / i64 / m128 / m256"),
                       stmt.getLocation(), "");
            return false;
        }
        if (!declaredLocals.insert(L.name.index()).second) {
            diag.error(Strng("#asm: duplicate local '") + L.name.c_str() + Strng("'"),
                       stmt.getLocation(), "");
            return false;
        }
    }
    for (const auto& in : data.instructions) {
        for (const auto& op : in.operands) {
            if (op.kind == AsmOperandKind::MEM &&
                op.mem.localName.index() != 0) {
                if (declaredLocals.find(op.mem.localName.index()) ==
                    declaredLocals.end()) {
                    diag.error(Strng("#asm: undefined local '") +
                               op.mem.localName.c_str() +
                               Strng("' -- declare with `local <type> ") +
                               op.mem.localName.c_str() +
                               Strng(";` at top of block"),
                               stmt.getLocation(), "");
                    return false;
                }
            }
        }
    }
    return true;
}

// Whether `#asm` register `r` exists only at x86-64-v4: a zmm, a vector register above 15, a k.
static bool asmRegNeedsV4(const AsmPhysReg& r) {
    return r.regClass == AsmRegClass::MASK ||
           (r.regClass == AsmRegClass::XMM && (r.width == 64 || r.index > 15));
}

// Type-check each input/output expression and validate the value's
// size fits the named register's width.
//
// Width rule :
//   - GPR : strict equality (`out(eax) i64_var` rejected -- eax is
//           4 bytes but i64 is 8).
//   - XMM : value size <= register width (scalar `double` in xmm0
//           is fine ; full 16-byte vector is fine ; YMM / AVX
//           constraint operands aren't surfaced).
bool TypeChecker::checkAsmConstraintValues(Node& stmt) {
    auto& data = stmt.asmBlock;
    for (auto& c : data.constraints) {
        // A zmm, a vector register above 15 or a k, bound by in() / out(). Not a clobber: one of
        // a register the target lacks changes nothing, and a re-checked body (inlined, imported)
        // carries clobbers derived from its instructions, an #asm CALL's k registers among them.
        if ((c.kind == AsmConstraintKind::In || c.kind == AsmConstraintKind::Out) && asmRegNeedsV4(c.physReg) &&
            !requireAsmV4(stmt, std::string(c.physReg.name.c_str())))
            return false;
        if (c.kind == AsmConstraintKind::Clobber) continue;
        if (!c.valueExpr) continue;
        auto t = checkExpr(*c.valueExpr, nullptr);
        if (!t) continue;  // earlier diagnostic already reported ; don't pile on.
        // A memread / memwrite base must be a pointer type -- MSSA
        // uses the base vreg for alias reasoning. Reject non-pointers here
        // so the resolveAddr walker can trust every memread/memwrite it
        // sees. `AsmPhysReg{}` on these constraints keeps the register-
        // width machinery below dormant ; skip that check.
        if (c.kind == AsmConstraintKind::MemRead ||
            c.kind == AsmConstraintKind::MemWrite) {
            if (!t->isPointer()) {
                const char* kindStr =
                    (c.kind == AsmConstraintKind::MemRead ? "memread" : "memwrite");
                diag.error(Strng("#asm: ") + kindStr +
                           Strng("(base, ...) : base must be a pointer, got '") +
                           t->name.c_str() + Strng("'"),
                           c.valueExpr->getLocation(), "");
                return false;
            }
            continue;
        }
        size_t valueSize = t->size;
        const char* kindStr = (c.kind == AsmConstraintKind::In ? "in" : "out");
        // A k register's value is marshalled through no Phorm type: move it through a GPR.
        if (c.physReg.regClass == AsmRegClass::MASK) {
            diag.error(Strng("#asm: ") + kindStr + Strng("(") + c.physReg.name.c_str() +
                           Strng(", ...) : a k register is not bound to a value; move it through a GPR "
                                 "with KMOVQ inside the block"),
                       c.valueExpr->getLocation(), "");
            return false;
        }
        if (c.physReg.regClass == AsmRegClass::XMM) {
            if (valueSize > c.physReg.width) {
                diag.error(Strng("#asm: ") + kindStr + Strng("(") +
                           c.physReg.name.c_str() +
                           Strng(", ...) : value type '") + t->name.c_str() +
                           Strng("' has width ") + std::to_string(valueSize).c_str() +
                           Strng(" > register width ") + std::to_string(c.physReg.width).c_str(),
                           c.valueExpr->getLocation(), "");
                return false;
            }
        } else {
            if (valueSize != c.physReg.width) {
                diag.error(Strng("#asm: ") + kindStr + Strng("(") +
                           c.physReg.name.c_str() +
                           Strng(", ...) : register has width ") +
                           std::to_string(c.physReg.width).c_str() +
                           Strng(", value type '") + t->name.c_str() +
                           Strng("' has width ") + std::to_string(valueSize).c_str(),
                           c.valueExpr->getLocation(), "");
                return false;
            }
        }
    }
    return true;
}

// Collect label definitions BEFORE the main instruction
// walk so LABEL operands can be validated in the same pass. Small
// block sizes (typically <=20 defs) make a linear-scan vector cheap
// and avoids needing a std::hash<ISymbol> specialisation.
bool TypeChecker::collectAsmLabels(const Node& stmt, std::vector<ISymbol>& labelDefs) {
    for (const auto& inst : stmt.asmBlock.instructions) {
        if (!inst.isLabelDef) continue;
        for (ISymbol prior : labelDefs) {
            if (prior == inst.opMnemonic) {
                diag.error(Strng("#asm: duplicate label '") +
                           inst.opMnemonic.c_str() + Strng("'"),
                           stmt.getLocation(), "");
                return false;
            }
        }
        labelDefs.push_back(inst.opMnemonic);
    }
    return true;
}

// One inner instruction: resolve its row, validate its operands, and add what it writes
// to the derived clobbers.
bool TypeChecker::checkAsmInstr(const Node& stmt, AsmInstr& instr,
                                const std::vector<ISymbol>& labelDefs,
                                AsmClobberDerivation& derived) {
    if (instr.isLabelDef) return true;  // no opcode resolution
    if (asmNameIs(instr.opMnemonic.c_str(), "align")) return checkAsmAlignDirective(stmt, instr);
    const int rowIdx = resolveAsmRowOrReport(stmt, instr);
    if (rowIdx < 0) return false;
    instr.opTableIdx = rowIdx;
    const InstrDesc& row = kInstrTable[rowIdx];
    if (!checkAsmMemOperandWidths(stmt, instr, row)) return false;
    if (!checkAsmAvx512(stmt, instr, row)) return false;
    // An immediate setting a bit the op reserves (VROUND's 7:4, VRNDSCALE's scale at EVEX).
    for (const AsmOperand& o : instr.operands)
        if (o.kind == AsmOperandKind::IMM && !immWithinDefinedBits(row.op, o.imm)) {
            diag.error(Strng(("#asm: '" + std::string(instr.opMnemonic.c_str()) + "' defines only the low " +
                              std::to_string(row.imm_defined_bits) + " bits of its immediate; " +
                              std::to_string(o.imm) + " sets a reserved one").c_str()),
                       stmt.getLocation(), "");
            return false;
        }
    if (!checkAsmLabelOperands(stmt, instr, row, labelDefs)) return false;

    // Derivation: writes_flags, and the registers the row writes beyond its
    // operands (`cdq`'s RDX, `idiv`'s RDX:RAX, a `call`'s volatiles) -- clobbers
    // unless declared out, like a destination operand below.
    if (row.opcode_flag_defs != 0) derived.flags = true;
    derived.clobbers |= row.clobbers - derived.outputs;

    if (!checkAsmImmediates(stmt, instr, row)) return false;

    // First-operand-is-dest rule + RBP/RSP backstop. Skipped when
    // operand[0] is an immediate -- no x86 op currently surfaced for
    // asm puts an immediate in operand[0] (PSHUFD has dst-reg first).
    // Guarding here keeps the rule's narrow scope visible.
    if (instr.operands.empty()) return true;
    if (instr.operands[0].kind != AsmOperandKind::REG) return true;
    const auto& dst = instr.operands[0].reg;
    // Frameless, RBP is an ordinary callee-saved GPR that the rest of the
    // compiler already treats as one: `x64::gprPhysToColor` hands it out
    // as a colour when `useRsp`, the `#asm` clobber mask promotes it into
    // the function's CSR set (ssa_pipeline.cpp's companion check,
    // `physreg == RBP && !useRspAddressing`), and the prologue pushes it
    // with its UWOP_PUSH_NONVOL code derived from `frameBuilder.gprCsr`.
    Strng bad = asmFrameRegViolation(dst);
    if (!bad.empty()) {
        diag.error(bad, stmt.getLocation(), "");
        return false;
    }
    // A row whose first slot is only READ (`idiv r`'s divisor) has no destination
    // operand; what it writes is in gpr_clobbers, derived above.
    const opshape::Slot firstSlot = opshape::operandShape(row.op).rd;
    if (firstSlot.role == opshape::Role::Use) return true;
    // Destination not declared out -> implicit clobber (an in()-only one included: the
    // block changes it, and the reference's `+` form is in() and out() both).
    if (const VReg d = asmPhysReg(dst); !derived.outputs.contains(d)) derived.clobbers.add(d);
    return true;
}

// `ALIGN n[, budget]` -- an assembler DIRECTIVE (FASM/NASM `align`, GAS's
// `.p2align` with max-skip), not an instruction: no encoder row resolves
// it. It becomes the Op::ASM_ALIGN payload marker; the limits are
// MachBuffer::align's (a power of two up to 64, a budget below n).
bool TypeChecker::checkAsmAlignDirective(const Node& stmt, AsmInstr& instr) {
    const auto& ops = instr.operands;
    const bool shapeOk = (ops.size() == 1 || ops.size() == 2) &&
                         ops[0].kind == AsmOperandKind::IMM &&
                         (ops.size() == 1 || ops[1].kind == AsmOperandKind::IMM);
    const int64_t n = shapeOk ? ops[0].imm : 0;
    const int64_t budget = shapeOk && ops.size() == 2 ? ops[1].imm : n - 1;
    if (!shapeOk || n < 2 || n > 64 || (n & (n - 1)) != 0 || budget < 0 || budget >= n) {
        diag.error(Strng("#asm: ALIGN takes `ALIGN n` or `ALIGN n, budget`, with n a "
                         "power of two from 2 to 64 and 0 <= budget < n"),
                   stmt.getLocation(), "");
        return false;
    }
    instr.opTableIdx = static_cast<int>(Op::ASM_ALIGN);
    return true;
}

int TypeChecker::resolveAsmRowOrReport(const Node& stmt, const AsmInstr& instr) {
    int rowIdx = resolveAsmMnemonic(instr.opMnemonic, instr.operands);
    // Defer to the LABEL-specific check below if any operand is a
    // label -- it emits a more informative "does not accept a
    // label operand ; label references are only valid on ..."
    // diagnostic than the generic "no encoder form for shape (...)"
    // -2 path. Fall back to the first mnemonic match so the walker
    // can reach the label check.
    if (rowIdx == -2) {
        for (const auto& op : instr.operands) {
            if (op.kind == AsmOperandKind::LABEL) {
                for (size_t i = 0; i < kInstrTableSize; ++i) {
                    const InstrDesc& row = kInstrTable[i];
                    if (!row.fasm_mnemonic) continue;
                    if (asmNameIs(instr.opMnemonic.c_str(), row.fasm_mnemonic)) {
                        rowIdx = (int)i;
                        break;
                    }
                }
                break;
            }
        }
    }
    if (rowIdx == -2) {
        // Mnemonic recognized but no encoder row accepts these
        // operand kinds/widths, so the diagnostic names the shape
        // the user actually wrote.
        diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                   Strng("' has no encoder form for operand shape (") +
                   asmOperandShapeDesc(instr.operands) +
                   Strng(") ; check the operand widths / memory-form "
                         "support in inphorm/instr_table.cpp"),
                   stmt.getLocation(), "");
        return -1;
    }
    if (rowIdx < 0) {
        diag.error(Strng("#asm: unknown opcode '") + instr.opMnemonic.c_str() + Strng("'"),
                   stmt.getLocation(), "");
        return -1;
    }
    return rowIdx;
}

// "#asm: <what> needs x86-64-v4", with the target's level, when the target is below it.
bool TypeChecker::requireAsmV4(const Node& stmt, const std::string& what) {
    if (targetIsa().level >= 4) return true;
    diag.error(Strng(("#asm: " + what + " needs x86-64-v4 (AVX-512); the target is x86-64-v" +
                      std::to_string(targetIsa().level)).c_str()),
               stmt.getLocation(), "");
    return false;
}

// An instruction's AVX-512 parts: a zmm, a register above 15, a k register or a write mask need
// x86-64-v4; a write mask needs an op with a masked form (maskLaneBytes: the ones the interpreter
// and the encoder mask by lane), and zeroing a destination that is a register.
bool TypeChecker::checkAsmAvx512(const Node& stmt, const AsmInstr& instr, const InstrDesc& row) {
    for (const AsmOperand& o : instr.operands)
        if (o.kind == AsmOperandKind::REG && asmRegNeedsV4(o.reg) &&
            !requireAsmV4(stmt, std::string("'") + instr.opMnemonic.c_str() + "' names " + o.reg.name.c_str() + ", which"))
            return false;
    if (instr.writeMask <= 0) return true;
    if (!requireAsmV4(stmt, std::string("the write mask on '") + instr.opMnemonic.c_str() + "'")) return false;
    if (maskLaneBytes(row.op) == 0) {
        diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' takes no write mask here (the masked ops: moves, add / sub / mul, min / max, "
                             "the FMAs and the blends)"),
                   stmt.getLocation(), "");
        return false;
    }
    if (instr.zeroMasking && isMemStore(row.op)) {
        diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' stores to memory: a store's write mask merges, {z} does not apply"),
                   stmt.getLocation(), "");
        return false;
    }
    const AsmEvexLaneAlias* alias = asmEvexLaneAlias(asmNameLower(instr.opMnemonic.c_str()).c_str());
    if (alias && alias->laneBytes != maskLaneBytes(row.op)) {
        diag.error(Strng(("#asm: a write mask on '" + std::string(instr.opMnemonic.c_str()) + "' selects " +
                          std::to_string(alias->laneBytes) + "-byte lanes, and this instruction is " +
                          "masked by " + std::to_string(maskLaneBytes(row.op)) + "-byte lanes").c_str()),
                   stmt.getLocation(), "");
        return false;
    }
    return true;
}

bool TypeChecker::checkAsmMemOperandWidths(const Node& stmt, const AsmInstr& instr,
                                           const InstrDesc& row) {
    // LOCK is only architecturally valid on a read-modify-write whose
    // DESTINATION is memory. On anything else the CPU raises #UD, so
    // catching it here turns a runtime fault into a compile error that
    // names the instruction.
    if (instr.hasLockPrefix && row.mem_base_pos != MemBasePos::Rd) {
        diag.error(Strng("#asm: 'lock' requires an instruction with a "
                         "memory destination (add/sub/and/or/xor/xadd/"
                         "cmpxchg/xchg with a '[...]' destination); '")
                       + instr.opMnemonic.c_str()
                       + Strng("' has none"),
                   stmt.getLocation(), "");
        return false;
    }

    // MOVZX / MOVSX / MOVSXD from a memory source : the source
    // width isn't derivable from either the destination register
    // (r32/r64 both accept byte/word source for MOVZX) or the
    // memory operand itself. Enforce that the user wrote an
    // explicit size prefix (`byte [mem]` / `word [mem]` / `dword
    // [mem]`) and that the width is compatible with the mnemonic :
    //   movzx : byte or word only (movzx r*, dword is not a real
    //           x86 form ; use MOV_RM r32, [mem] for implicit
    //           zero-ext)
    //   movsx : byte or word only (dword-source uses MOVSXD)
    //   movsxd: dword only
    const char* mn = instr.opMnemonic.c_str();
    const bool isMovsxd = asmNameIs(mn, "movsxd");
    const bool isMovsx  = asmNameIs(mn, "movsx");
    const bool isMovzx  = asmNameIs(mn, "movzx");
    if ((isMovsxd || isMovsx || isMovzx) &&
        instr.operands.size() >= 2 &&
        instr.operands[1].kind == AsmOperandKind::MEM) {
        uint8_t w = instr.operands[1].mem.width;
        if (w == 0) {
            diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' with a memory source requires an "
                             "explicit size prefix on the memory "
                             "operand (`byte [...]` / `word [...]` / "
                             "`dword [...]`)"),
                       stmt.getLocation(), "");
            return false;
        }
        bool ok = false;
        if (isMovsxd)      ok = (w == 4);
        else if (isMovsx)  ok = (w == 1 || w == 2);
        else /* movzx */   ok = (w == 1 || w == 2);
        if (!ok) {
            const char* widthName =
                (w == 1) ? "byte" :
                (w == 2) ? "word" :
                (w == 4) ? "dword" :
                (w == 8) ? "qword" : "?";
            const char* accepts =
                isMovsxd ? "only `dword [mem]`" :
                "either `byte [mem]` or `word [mem]`";
            Strng suggest;
            if ((isMovsx || isMovzx) && w == 4) {
                suggest = Strng(" ; for a dword-source signed "
                                "extend use `movsxd r*, dword "
                                "[mem]` (no unsigned form -- "
                                "write `mov r32d, [mem]` for "
                                "implicit zero-extend)");
            }
            diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' with memory source accepts ") +
                       accepts + Strng(" ; got `") + widthName +
                       Strng(" [...]`") + suggest,
                       stmt.getLocation(), "");
            return false;
        }
    }

    // Memory-destination immediate (`mov qword [slot], 0`). This is
    // the other shape with no register operand to pin the width --
    // and unlike MOVX there is no second operand at all, only an
    // immediate, whose value says nothing about how many bytes the
    // store touches. So the size prefix is MANDATORY here, exactly
    // as it is in every reference assembler (`mov qword ptr [rbp-32],
    // 0`). Defaulting to qword instead would silently widen a
    // byte-slot store into its neighbours.
    using FK = InstrDesc::FasmKind;
    const bool rowIsMemImm =
        (row.fasm_kind == FK::MI_BY_SIZE ||
         row.fasm_kind == FK::MI_BY_SIZE_GROUP1);
    if (rowIsMemImm) {
        for (const auto& op : instr.operands) {
            if (op.kind != AsmOperandKind::MEM) continue;
            if (op.mem.width == 0) {
                diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                           Strng("' with a memory destination and an "
                                 "immediate source requires an explicit "
                                 "size prefix on the memory operand "
                                 "(`byte [...]` / `word [...]` / "
                                 "`dword [...]` / `qword [...]`) -- "
                                 "nothing else pins the store width"),
                           stmt.getLocation(), "");
                return false;
            }
        }
    }

    // The `byte [mem]` / `word [mem]` / `dword [mem]` / `qword [mem]`
    // size prefix only has a meaning where the paired register
    // operand doesn't pin down the source width (MOVX, and the
    // memory-destination-immediate rows above). For every other
    // memory-form op (MOV/ADD/LEA/VMOVDQU/...), the source width is
    // implicit in the row + register widths. Reject a stray prefix
    // so it doesn't silently confuse the encoder.
    const bool isMovx = isMovsxd || isMovsx || isMovzx;
    if (!isMovx && !rowIsMemImm) {
        for (const auto& op : instr.operands) {
            if (op.kind == AsmOperandKind::MEM && op.mem.width != 0) {
                diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                           Strng("' does not accept a size prefix on "
                                 "its memory operand ; the operand's "
                                 "width is implied by the mnemonic + "
                                 "paired register width"),
                           stmt.getLocation(), "");
                return false;
            }
        }
    }
    return true;
}

// LABEL operands are only valid on jumps (JCC_REL32 /
// JMP_REL32), and the referenced label must be defined in this
// block. Done before the per-operand code (IMM range,
// first-operand-is-dest) so that code doesn't have to reason about
// LABEL.
bool TypeChecker::checkAsmLabelOperands(const Node& stmt, const AsmInstr& instr,
                                        const InstrDesc& row,
                                        const std::vector<ISymbol>& labelDefs) {
    const bool isJump = (row.fasm_kind == InstrDesc::FasmKind::JCC_REL32 ||
                         row.fasm_kind == InstrDesc::FasmKind::JMP_REL32);
    // A name on CALL / JMP-through-register names a FUNCTION, not a
    // block-local label: `CALL cp_step` is the ordinary direct call the
    // compiler already emits everywhere, reached from asm. Resolved against
    // the callable registry rather than `labelDefs`.
    const bool isNamedCall =
        (row.fasm_kind == InstrDesc::FasmKind::INDIRECT_BR_R);
    for (const auto& op : instr.operands) {
        if (op.kind != AsmOperandKind::LABEL) continue;
        if (isNamedCall) {
            if (callables.overloadsIn(op.label, visibleHere()).empty()) {
                diag.error(Strng("#asm: '") + op.label.c_str() +
                           Strng("' is not a known function ; a name "
                                 "operand on CALL/JMP must name a function "
                                 "the program defines or imports"),
                           stmt.getLocation(), "");
                return false;
            }
            continue;
        }
        if (!isJump) {
            diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' does not accept a label operand ; "
                             "label references are only valid on "
                             "unconditional / conditional jumps"),
                       stmt.getLocation(), "");
            return false;
        }
        bool found = false;
        for (ISymbol def : labelDefs) if (def == op.label) { found = true; break; }
        if (!found) {
            diag.error(Strng("#asm: undefined label '") +
                       op.label.c_str() + Strng("' ; labels must "
                       "be defined in the SAME asm block"),
                       stmt.getLocation(), "");
            return false;
        }
    }
    return true;
}

// Asm-body operands can be IMM (PSHUFD imm8 etc.). Validate :
//   - At most one IMM operand, and if present it MUST be the
//     LAST operand (matches every imm-taking x86 op the table
//     surfaces).
//   - IMM value range is per-op : shifts + SSE-imm rows are
//     imm8-only ; GPR arith (AND/OR/XOR/ADD/SUB/CMP/TEST) via
//     RI_BY_SIZE_GROUP1 accepts imm8 sign-extended AND imm32
//     (encoder picks the shorter variant automatically) ; MOV
//     imm64 accepts the full 64-bit range on r64 dests.
//   - For other operand positions, IMM is rejected.
bool TypeChecker::checkAsmImmediates(const Node& stmt, const AsmInstr& instr,
                                     const InstrDesc& row) {
    using FK = InstrDesc::FasmKind;
    int64_t immMin = -128, immMax = 255;
    const uint8_t destWidth =
        instr.operands.empty() ? 0 : asmDestWidth(instr.operands[0]);
    switch (row.fasm_kind) {
        case FK::RI_BY_SIZE_GROUP1:
        case FK::IMUL_RI_3OP:
        case FK::RI_BY_SIZE:
        case FK::MI_BY_SIZE:
        case FK::MI_BY_SIZE_GROUP1:
            // imm32 families (Group 1 arith, IMUL's 3-op form, the
            // generic RI slot, memory destinations -- x86 has no imm64
            // memory form). The imm8 short form is a code-size shortcut
            // the encoder picks on its own, not a range limit; the range
            // is the destination WIDTH's (asmImmRange).
            asmImmRange(destWidth, false, immMin, immMax);
            break;
        case FK::MOV_RI_REG_IMM:
        case FK::MOV_RI_REG_IMM_WITH_IMM32SX:
            // MOV r, imm : the imm at r8/r16/r32 width (an r32 write
            // zero-extends to r64), and a true imm64 for r64.
            asmImmRange(destWidth, true, immMin, immMax);
            break;
        default:
            // SHIFT_BY_SIZE_IMM, PSHUFD_RI, PALIGNR_RI, VROUNDPS
            // imm8 selector, VBLENDVPS Is4, etc. -- all imm8.
            break;
    }
    bool sawImm = false;
    for (size_t i = 0; i < instr.operands.size(); ++i) {
        const auto& opi = instr.operands[i];
        if (opi.kind != AsmOperandKind::IMM) {
            if (sawImm) {
                diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                           Strng("' : integer-literal operand must be the LAST "
                                 "operand ; saw a register after it"),
                           stmt.getLocation(), "");
                return false;
            }
            continue;
        }
        sawImm = true;
        if (opi.imm < immMin || opi.imm > immMax) {
            diag.error(Strng("#asm: '") + instr.opMnemonic.c_str() +
                       Strng("' : immediate ") + std::to_string(opi.imm).c_str() +
                       Strng(" out of range [") + std::to_string(immMin).c_str() +
                       Strng(", ") + std::to_string(immMax).c_str() + Strng("]"),
                       stmt.getLocation(), "");
            return false;
        }
    }
    return true;
}

// One synthetic CLOBBER constraint per register set in `mask`, named as the parser names
// a user-written one so the AST printer / serializer treats it the same.
void appendAsmClobberRegs(AsmBlockData& data, PhysRegSet regs) {
    static constexpr std::array<const char*, 16> gpr64 = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi",
                                                          "r8","r9","r10","r11","r12","r13","r14","r15"};
    regs.forEach([&](VReg r) {
        const bool vec = r.cls == RegCls::Vec;
        const bool mask = r.cls == RegCls::Mask;
        const int idx = hwIndex(r);
        AsmConstraint c;
        c.kind = AsmConstraintKind::Clobber;
        c.physReg.regClass = mask ? AsmRegClass::MASK : vec ? AsmRegClass::XMM : AsmRegClass::GPR;
        c.physReg.index    = static_cast<uint8_t>(idx);
        c.physReg.width    = vec ? uint8_t(16) : uint8_t(8);
        char buf[8];
        if (mask)     std::snprintf(buf, sizeof(buf), "k%d", idx);
        else if (vec) std::snprintf(buf, sizeof(buf), "xmm%d", idx);
        else          std::snprintf(buf, sizeof(buf), "%s", gpr64.at(static_cast<size_t>(idx)));
        c.physReg.name = ISymbol::intern(buf);
        c.valueExpr = nullptr;
        data.constraints.push_back(std::move(c));
    });
}

// Stash the derived clobber masks on the AST so genAsmBlock can OR
// them into the user-supplied clobber clause when building the
// payload. We piggy-back on the existing AST shape rather than
// adding new fields : the derived clobbers are surfaced by adding
// synthetic CLOBBER constraints at the end of the constraint list.
void appendDerivedAsmClobbers(AsmBlockData& data, const AsmClobberDerivation& derived) {
    appendAsmClobberRegs(data, derived.clobbers);
    // Synthesize a RFLAGS clobber too if any inner instr writes flags.
    // RFLAGS isn't a register class we can name as a GPR/XMM index, so
    // stash a side-flag on the AST that genAsmBlock reads: a sentinel
    // marker -- a GPR Clobber with the RFLAGS-tag width 0 (regular
    // registers always have width >= 1, so 0 is unambiguous).
    if (derived.flags) {
        AsmConstraint c;
        c.kind = AsmConstraintKind::Clobber;
        c.physReg.regClass = AsmRegClass::GPR;
        c.physReg.index    = 0;
        c.physReg.width    = 0;  // sentinel : RFLAGS
        c.physReg.name     = ISymbol::intern("rflags");
        c.valueExpr        = nullptr;
        data.constraints.push_back(std::move(c));
    }
}

void TypeChecker::checkAsmBlock(Node& stmt) {
    auto& data = stmt.asmBlock;  // non-const : we'll stash opTableIdx + inferred clobber
    if (!checkAsmConstraintRegs(stmt)) return;
    if (!checkAsmLocals(stmt)) return;
    if (!checkAsmConstraintValues(stmt)) return;

    // Inner-instruction validation + clobber derivation. Walk every
    // inner instruction :
    //   1. Resolve its mnemonic against kInstrTable. Unknown -> error.
    //   2. Stash the row idx on the AsmInstr (IRGen reads it).
    //   3. Auto-add RFLAGS to the clobber set if the row writes flags.
    //   4. Auto-add any DESTINATION register (first operand) to the
    //      derived-clobber mask UNLESS the user already named it as
    //      `out()`. (Derived clobbers are additive with the
    //      user-supplied `clobber(...)` clause ; genAsmBlock lowers
    //      the union.)
    //   5. Backstop : reject RBP / RSP writes (the parser doesn't
    //      enforce this; this pass does).
    AsmClobberDerivation derived;
    for (const auto& c : data.constraints)
        if (c.kind == AsmConstraintKind::Out) derived.outputs.add(asmPhysReg(c.physReg));
    std::vector<ISymbol> labelDefs;
    if (!collectAsmLabels(stmt, labelDefs)) return;
    for (auto& instr : data.instructions)
        if (!checkAsmInstr(stmt, instr, labelDefs, derived)) return;
    appendDerivedAsmClobbers(data, derived);
}

void TypeChecker::checkStmt(Node& stmt) {
    PROFILE("TypeChecker::checkStmt");
    compile_timing::TcScope _tc(compile_timing::TcPhase::Body);
    compile_timing::bumpBodyCounter(compile_timing::BodyCounter::CheckStmt);
    UserSiteScope site(*this, stmt);
    switch (stmt.kind) {
    case NodeKind::VAR_DECL:
        checkVarDecl(stmt);
        break;
    case NodeKind::STRUCT_DECL:
        checkStructDecl(stmt);
        break;
    case NodeKind::FUNCTION_DECL:
        checkFunctionDecl(stmt);
        break;
    case NodeKind::COROUTINE_FUNCTION_DECL:
        checkCoroutineFunctionDecl(stmt);
        break;
    case NodeKind::YIELD_STMT:
        checkYieldStmt(stmt);
        break;
    case NodeKind::RETURN_STMT: {
        // Nothing runs after a return, so what the statement itself moves (a returned local,
        // moved into its variant by moveReturnedPayload) is moved on no path that reaches later
        // code: in a loop whose body `continue`s past some elements and returns `ok(out)` at
        // the end, `out` is still there after the loop. Moves made before the return stand.
        const MovedState before = movedState();
        checkReturnStmt(stmt);
        restoreMoved(before);
        break;
    }
    case NodeKind::CALLER_RETURN_STMT:
        if (!insideInlineFunction_) {
            diag.error("'#return' can only be used inside #inline function bodies", stmt.getLocation(), "");
        } else {
            // Type-check the return expression if present (accept placeholder types). It is
            // the caller's return value, so a variant built as it may move its payload in, as
            // a `return`'s does (moveReturnedPayload).
            if (stmt.returnStmt.value) {
                const Node* savedReturnValue = returnValueExpr_;
                returnValueExpr_ = stmt.returnStmt.value.get();
                checkExpr(*stmt.returnStmt.value, nullptr);
                returnValueExpr_ = savedReturnValue;
            }
        }
        break;
    case NodeKind::EXPR_STMT:
        checkExprStmt(stmt);
        break;
    case NodeKind::BLOCK:
        checkBlock(stmt);
        break;
    case NodeKind::IF_STMT:
        checkIfStmt(stmt);
        break;
    case NodeKind::WHILE_STMT:
        checkWhileStmt(stmt);
        break;
    case NodeKind::DO_STMT:
        checkDoStmt(stmt);
        break;
    case NodeKind::FOR_STMT:
        checkForStmt(stmt);
        break;
    case NodeKind::RANGE_FOR_STMT:
        checkRangeForStmt(stmt);
        break;
    case NodeKind::WITH_STMT:
        checkWithStmt(stmt);
        break;
    case NodeKind::BREAK_STMT:
        checkBreakStmt(stmt);
        break;
    case NodeKind::CONTINUE_STMT:
        checkContinueStmt(stmt);
        break;
    case NodeKind::FOREACH_STMT:
        checkForEachStmt(stmt);
        break;
    case NodeKind::SWITCH_STMT:
        checkSwitchStmt(stmt);
        break;
    case NodeKind::FALLTHROUGH_STMT:
        checkFallthroughStmt(stmt);
        break;
    case NodeKind::ENUM_DECL:
        // Already handled in first pass during check()
        break;
    case NodeKind::EXTERN_DECL:
        // Already handled in first pass during check()
        break;
    case NodeKind::GLOBAL_VAR_DECL:
        // One the registration pass deduced (a literal-only auto) is checked already.
        if (!globalsCheckedEarly_.count(&stmt)) checkGlobalVarDecl(stmt);
        break;
    case NodeKind::ACTOR_FUNCTION_DECL:
        checkActorFunctionDecl(stmt);
        break;
    case NodeKind::IMPORT_DECL:
        // Already handled in first pass (registerDeclarations)
        break;
    case NodeKind::EXPORT_DECL:
        checkExportDecl(stmt);
        break;
    case NodeKind::ASSERT_DIRECTIVE: {
        if (!stmt.assertDirective.condition) {
            diag.error("#assert requires a boolean expression", stmt.getLocation(), "");
            break;
        }
        auto condType = checkExpr(*stmt.assertDirective.condition, nullptr);
        if (condType && condType != callables.types().builtins().t_bool) {
            diag.error("#assert condition must be a boolean expression", stmt.getLocation(), "");
        }
        break;
    }
    case NodeKind::COMPTIME_IF:
    case NodeKind::COMPTIME_SWITCH:
        // Resolved during checkBlock (COMPTIME_IF) or generic specialization.
        break;
    case NodeKind::ERROR_NODE:
        // Parse-time error placeholder. The parse error was already reported
        // when the placeholder was produced; no further diagnostic needed.
        break;
    case NodeKind::TYPESUFFIX_DECL:
        // Parse-time directive -- already registered
        // (parser for the current file, registerDeclarations for imports).
        // No statement-level semantics and no codegen.
        break;
    case NodeKind::ASM_BLOCK:
        checkAsmBlock(stmt);
        break;
    default:
        diag.error("Unknown statement type", stmt.getLocation(), "");
    }
}

bool TypeChecker::typesCompatible(TypeInfo::ConstPointer actualType, TypeInfo::ConstPointer expectedType) {
    return types.isCompatibleWith(actualType, expectedType);
}

void TypeChecker::setInferredType(Node& expr, TypeInfo::ConstPointer type) {
    switch (expr.kind) {
    case NodeKind::IDENTIFIER:
        expr.identifier.inferredType = type;
        break;
    case NodeKind::UNARY:
        expr.unary.inferredType = type;
        break;
    case NodeKind::BINARY:
        expr.binary.inferredType = type;
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        expr.incDec.inferredType = type;
        break;
    case NodeKind::CALL:
        expr.call.inferredType = type;
        break;
    case NodeKind::INDEX:
        expr.index.inferredType = type;
        break;
    case NodeKind::MEMBER_ACCESS:
        expr.memberAccess.inferredType = type;
        break;
    case NodeKind::BUFFER_LITERAL:
        expr.bufferLiteral.inferredType = type;
        break;
    case NodeKind::STRUCT_LITERAL:
        expr.structLiteral.inferredType = type;
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        expr.enumVariantExpr.inferredType = type;
        break;
    case NodeKind::SPAWN_EXPR:
        expr.spawnExpr.inferredType = type;
        break;
    case NodeKind::SELF_EXPR:
        expr.selfExpr.inferredType = type;
        break;
    case NodeKind::MOVE_EXPR:
        expr.moveExpr.inferredType = type;
        break;
    default:
        // Other node types (LITERAL, STRING_LITERAL, NULL_LITERAL, LAMBDA, BLOCK_EXPR)
        // already have their type stored differently or don't need it
        break;
    }
}

// =============================================================================
// Intrinsic Handler Implementations
// =============================================================================

TypeInfo::ConstPointer TypeChecker::intrinsic_recv(Node& expr) {
    // recv() takes no arguments - used inside coroutine to receive sent value
    if (!inCoroutine) {
        diag.error("recv() can only be used inside a coroutine", expr.getLocation(), "");
        return nullptr;
    }

    // recv() requires the coroutine to be declared with 'receives' clause
    if (!currentMessageType) {
        diag.error("recv() requires coroutine declared with 'receives' clause", expr.getLocation(), "");
        return nullptr;
    }

    return currentMessageType;
}

// send / alive / kill have no intrinsic handler: per-actor
// overloads installed by registerActorIntrinsics + per-coroutine overloads
// from registerCoroutineIntrinsics let normal overload resolution handle
// these calls (with auto-ref / auto-deref bridging). IRGen lowers the
// resolved per-actor / per-coroutine callable to the underlying __actor_*
// / __coro_* builtin at the call site.

// =========================================================================
// Generic function specialization
// =========================================================================

TypeInfo::ConstPointer TypeChecker::copiedType(TypeInfo::ConstPointer type) {
    if (!type->isConst() || !type->base) return type;
    // The one rule for when a copy may drop const, shared with compatibility().
    return types.copyMayDropConst(type->base) ? type->base : type;
}

bool TypeChecker::inferArgument(TypeInfo::ConstPointer expected, TypeInfo::ConstPointer actual,
                                std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    // The raw kind, as inferSingleParam asks it: a `T&&` is not a by-value parameter.
    // A by-value `T` is a COPY of the argument -- unless T needs cleanup, which a by-value
    // parameter BORROWS (by address, writes reaching the caller): then T keeps the
    // argument's const, `const string`, so the parameter it instantiates cannot write the
    // caller's value (argumentCompatibility). A real copy, a buffer literal's element, takes
    // copiedType without this exception.
    if (expected && actual && expected->kind == TypeInfo::Kind::TYPE_PARAM &&
        !(actual->isConst() && actual->base && types.needsCleanup(actual->base)))
        actual = copiedType(actual);
    // A by-value POINTER parameter (`S* src`) is a copy of the pointer, so the argument's own
    // const goes as a copy's does: `S*` deduces S=u64 from a `u64* const` (a const struct's
    // pointer field), as C++'s does. Only the top level: the pointee keeps its const, and a
    // `const u64*` still deduces S = const u64.
    if (expected && actual && expected->isPointer() && actual->isConst() && actual->base &&
        actual->base->isPointer())
        actual = copiedType(actual);
    // A by-value parameter of a template (`Optional<T>`) deduces from the argument without
    // its top-level const, whose wrapper carries no template arguments to match. Whether the
    // const argument may bind -- a copy of a type needing no cleanup, not a borrow of one
    // that does -- is then compatibility()'s question on the deduced signature (the overload
    // scorer's), the rule a non-generic parameter follows.
    if (expected && actual && !expected->genericTypeArgs.empty() && !expected->isConst() &&
        actual->isConst() && actual->base && !actual->base->isPointer())
        actual = actual->base;
    return inferSingleParam(expected, actual, bindings);
}

bool TypeChecker::inferSingleParam(TypeInfo::ConstPointer expected, TypeInfo::ConstPointer actual,
                                   std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    if (!expected || !actual) return false;

    // A parameter that names no type parameter binds nothing, so it accepts what the same
    // parameter of a plain function does. Matched structurally instead, a `u8*` parameter
    // would compare u8 against the argument's pointee and refuse the T* -> u8* conversion.
    if (!expected->hasUnresolvedParams())
        return expected == actual || callables.types().compatibility(actual, expected) >= 0;

    // A BY-VALUE parameter deduces from a `X&&` argument (a `move(x)`, a temporary) as
    // from `X`: the reference decays. Deduced as `X&&`, `function<T> f(T x)` would become a
    // `T&&` overload of itself and outrank the by-value overload it decays to -- a temporary
    // passed to `append` would resolve to the generic `append<string&&>`, which calls itself.
    if (actual->isRvalueRef() && actual->base && !expected->isRvalueRef())
        return inferSingleParam(expected, namedVariableType(actual), bindings);

    // TOP-LEVEL CONST ON THE PARAMETER DOES NOT PARTICIPATE IN DEDUCTION.
    // `function<T> f(const View<T> v)` called with a `View<int>` has to deduce
    // T=int; without this the two types never structurally match (the actual has
    // no CONST_ wrapper, so every branch below compares a const against a
    // non-const and fails) and the call reports "No matching overload" naming a
    // candidate that reads identical to the argument.
    //
    // This is the rule the NON-generic path follows: a `const Box` parameter
    // accepts a plain `Box`. Without it `const T` would be unusable as a
    // generic parameter.
    //
    // ONE DIRECTION ONLY. Adding const to an argument is safe; dropping it is
    // not, so a non-const parameter must keep rejecting a const argument -- that
    // stays with `compatibility()`, which is untouched here.
    if (expected->isConst() && expected->base) {
        auto strippedActual = (actual->isConst() && actual->base) ? actual->base : actual;
        // AUTO-DEREF INTO THE CONST PARAMETER reads a pointer to const as its pointee, the
        // parameter's const covering the pointee's: `const G<T>` from a `const G<int>*`.
        // Stripping the parameter's const first and leaving the pointee's on would send
        // `G<T>` against a wrapped `const G<int>` to the auto-deref below, and the template
        // match would refuse the wrapper. Here, where the parameter's const is still known, and not
        // there: a MUTABLE parameter keeps refusing a const pointee, or a const map's
        // `begin(m)` deduces the mutable `begin`. Not for a bare `const T` either, which
        // binds T to the pointer itself.
        const TypeInfo::ConstPointer param = expected->base;
        if (strippedActual->isPointer() && strippedActual->base && strippedActual->base->isConst() &&
            strippedActual->base->base && !param->isPointer() &&
            param->kind != TypeInfo::Kind::TYPE_PARAM) {
            return inferSingleParam(param, strippedActual->base->base, bindings);
        }
        return inferSingleParam(param, strippedActual, bindings);
    }

    // Use the raw kind — NOT isTypeParam() — because isTypeParam() calls
    // unwrap() which strips RVALUEREF, and we need to route T&& through
    // the rvalue-ref branches below (not bind T&& as if it were a plain
    // type param). With unwrap, `expected = T&&` would match here and
    // register a stray binding keyed on the RVALUEREF type's name, which
    // leaks through generic specialization and selects the T&& push
    // overload for plain T-value arguments -- a sizeof<T>-byte memcpy
    // through a parameter slot that holds only 8 bytes of the
    // converted-from arg.
    if (expected->kind == TypeInfo::Kind::TYPE_PARAM) {
        auto it = bindings.find(expected->name);
        if (it != bindings.end()) {
            // Consistency: T must bind to same type everywhere. Also accept
            // implicit conversions (e.g., char* -> string via a registered
            // converting constructor).
            if (it->second == actual || callables.types().compatibility(actual, it->second) >= 0)
                return true;
            // …and converting constructors specialized on demand, which
            // compatibility() can't see until they exist — e.g. `set(map, k,
            // [1,2,3])` where the value param is already bound to Array<int>
            // (from the map arg) but the arg is the buffer int<3>. Calling
            // findConvertingCtor registers the Array(int<3>) specialization as
            // a side effect, so the later overload scorer's compatibility()
            // then finds it via findConstructor and accepts the candidate.
            return findConvertingCtor(it->second, actual, nullptr) != nullptr;
        }
        bindings[expected->name] = actual;
        return true;
    }

    // SCOPED_TYPE_ALIAS: $0::alias_name — resolve if base type param is already bound
    if (expected->kind == TypeInfo::Kind::SCOPED_TYPE_ALIAS) {
        auto baseIt = bindings.find(expected->base->name);
        if (baseIt != bindings.end()) {
            // Base is bound — resolve the alias and check compatibility
            auto resolved = types.registerScopedTypeAlias(baseIt->second, expected->scopedAliasName);
            if (resolved == actual) return true;
            return callables.types().compatibility(actual, resolved) >= 0;
        }
        // Base not yet bound — accept for now, will verify during substitution
        return true;
    }

    // Alias<args> deferred for its specialization (`remove_const<$0>`). With every parameter
    // its arguments name already bound (by the expected return type, an earlier argument),
    // it expands and is compared. Otherwise the argument is read through the alias's own
    // target, the primary, whose placeholders bind in a map of their own (they share the
    // spelling $0, $1 with the function's): `double` against `remove_const<$0>` binds the
    // alias's $0 to `double`, and its argument `$0` is inferred from that. A specialization
    // is not deduced through, as in C++.
    if (expected->kind == TypeInfo::Kind::ALIAS_APPLY) {
        const auto expanded = types.substituteType(expected, bindings, expected->module, nullptr);
        if (expanded && !expanded->hasUnresolvedParams()) {
            if (expanded == actual) return true;
            return callables.types().compatibility(actual, expanded) >= 0;
        }
        const GenericTypeAlias* alias = types.genericTypeAliasOf(expected->genericBase, expected->module);
        if (!alias || !alias->target) return true;   // verified during substitution
        std::unordered_map<ISymbol, TypeInfo::ConstPointer> aliasBindings;
        if (!TypeRegistry::matchTypePattern(alias->target, actual, aliasBindings)) return true;
        for (size_t i = 0; i < expected->genericTypeArgs.size(); ++i) {
            auto it = aliasBindings.find(types.getTypeParam(i)->name);
            if (it != aliasBindings.end() && !inferSingleParam(expected->genericTypeArgs[i], it->second, bindings))
                return false;
        }
        return true;
    }

    // Same generic template (Array<T> vs Array<int>, Box<T> vs Box<int>, any
    // user generic): recurse on the stored type arguments, so nested generics
    // (Array<Array<int>>) infer correctly.
    //
    // "Same template" is settled by comparing the recorded `genericBase`, not by
    // matching the two names up to their first '<', which would equate two
    // same-named templates from different modules.
    if (!expected->genericTypeArgs.empty() &&
        expected->genericTypeArgs.size() == actual->genericTypeArgs.size() &&
        !expected->genericBase.empty() &&
        expected->genericBase == actual->genericBase) {
        for (size_t i = 0; i < expected->genericTypeArgs.size(); ++i) {
            if (!inferSingleParam(expected->genericTypeArgs[i],
                                  actual->genericTypeArgs[i], bindings))
                return false;
        }
        return true;
    }

    // Pointer<T> vs Pointer<int>
    if (expected->isPointer() && actual->isPointer()) {
        // `null` (a void*) converts to every pointer, so it settles no type parameter: it binds
        // nothing and T comes from the other arguments. Unified with its pointee, it would bind T
        // to void, or conflict with the T another argument had bound.
        if (actual->base && actual->base->name == sym::TYPE_VOID) return true;
        return inferSingleParam(expected->base, actual->base, bindings);
    }

    // T&& vs actor<_worker>&& — unwrap both RVALUEREFs and infer on the base.
    // Without this, the move-aware overload of push/send/etc. (whose param
    // is T&&) never successfully infers T for any call, so overload
    // resolution silently falls back to the by-value overload and copies
    // a non-copyable handle.
    if (expected->isRvalueRef() && actual->isRvalueRef()) {
        return inferSingleParam(expected->base, actual->base, bindings);
    }
    // T&& expected with non-rvalueref actual — do NOT infer here. The
    // move-aware overload must only match actual rvalue-refs produced
    // by move() / spawn-arg-ownership paths. Scoring (compatibility)
    // returns -1 for T → T&&, but if inference also accepts this case
    // (binding T to actual), the T&& overload gets registered and may
    // be selected when scoring ties. Returning false here keeps T&&
    // strictly a move-only overload -- for an owning argument. A POD one deduces as from
    // `T`: it binds a T&& as a copy, and scores one more than
    // a by-value overload, so the pair never ties.
    if (expected->isRvalueRef() && !actual->isRvalueRef()) {
        if (expected->base && callables.types().movesByCopy(actual))
            return inferSingleParam(expected->base, actual, bindings);
        return false;
    }

    // NTTP: the value parameter named directly as a generic ARGUMENT --
    // `Box<T, N>` deducing against `Box<int, 4>`. The recursion over
    // genericTypeArgs below pairs them up and arrives here, so binding N is all
    // this has to do. Distinct from the buffer case just below, which recovers N
    // from an argument's LENGTH; here the argument states it.
    if (expected->isValueParam() && actual->isValueConst()) {
        valueParamBindings_[static_cast<size_t>(expected->unwrap()->valueParamIndex)] =
            static_cast<int64_t>(actual->valueConst());
        return true;
    }

    // NTTP: value-param buffer `T<N>` vs concrete buffer `int<3>`.
    // Bind N := actual's element count, then infer the element type.
    // Must precede the elementCount-equality branch below — `T<N>` is
    // unresolved (count 0) so that branch would reject `int<3>`.
    {
        size_t vpIdx = 0;
        if (expected->isBuffer() && actual->isBuffer()
            && types.valueParamBufferIndex(expected, vpIdx)) {
            valueParamBindings_[vpIdx] = static_cast<int64_t>(actual->elementCount());
            return inferSingleParam(expected->base, actual->base, bindings);
        }
    }

    // Buffer<T,N> vs Buffer<int,N>
    size_t stated = 0;
    if (expected->isBuffer() && actual->isBuffer()
        && TypeRegistry::statedLength(expected, stated) && stated == actual->elementCount()) {
        return inferSingleParam(expected->base, actual->base, bindings);
    }

    // Auto-ref: expected is T* but actual is T (e.g., Array<T>* vs Array<int>)
    // Unwrap the pointer and infer from the base type.
    if (expected->isPointer() && !actual->isPointer()) {
        return inferSingleParam(expected->base, actual, bindings);
    }

    // A CONVERTING CONSTRUCTOR BEATS AUTO-DEREF, and must be asked first.
    //
    // `string` accepting a `char*` literal is a converting ctor, `string(char*)`
    // -- but to the auto-deref branch below it is just "expected is not a
    // pointer, actual is", so it would strip the pointer and ask whether `char`
    // makes a `string`, and the call would be refused against a candidate whose
    // parameter reads `string`. A NON-generic `f(string)` takes a literal;
    // nothing about the parameter here depends on T, so the ordinary conversion
    // is the whole question.
    //
    // ASKED ONLY WHEN A CONVERSION ACTUALLY EXISTS, so auto-deref keeps every
    // case it was written for: `Array<T>` against `Array<int>*` has no
    // constructor from the pointer, falls through, and derefs.
    if (!expected->isPointer() && actual->isPointer()
        && callables.types().compatibility(actual, expected) >= 0) {
        return true;
    }

    // Auto-deref: expected is T but actual is T* (e.g., Array<T> vs Array<int>*)
    // Unwrap the pointer from actual and infer from the base type.
    if (!expected->isPointer() && actual->isPointer()) {
        return inferSingleParam(expected, actual->base, bindings);
    }

    // umap/omap/uset/oset are generic struct types -- handled by the generic struct path below.

    // function_ptr / closure: match return type and param types
    if ((expected->isFunctionPtr() && actual->isFunctionPtr()) ||
        (expected->isClosure() && actual->isClosure())) {
        if (expected->fields.types.size() != actual->fields.types.size()) return false;
        for (size_t i = 0; i < expected->fields.types.size(); ++i) {
            if (!inferSingleParam(expected->fields.types[i], actual->fields.types[i], bindings)) {
                TYPES_LOG("inferSingleParam: callable field " << i << " expected='"
                          << expected->fields.types[i]->traceName() << "' kind="
                          << (int)expected->fields.types[i]->kind << " actual='"
                          << actual->fields.types[i]->traceName() << "' kind="
                          << (int)actual->fields.types[i]->kind);
                return false;
            }
        }
        return true;
    }

    // NO FIELD-SHAPE FALLBACK (inferring the parameters of a generic with empty
    // `genericTypeArgs` by walking FIELD types pairwise). Inferring arguments from
    // field shapes only works while every parameter is reachable from some field
    // -- false for a non-type parameter, which is bound positionally and appears
    // in no field at all -- and it makes an EMPTY `genericTypeArgs` look like a
    // working configuration, hiding every site that fails to populate it.
    //
    // The structural path above is the only path, so a specialization that
    // reaches deduction without its arguments fails LOUDLY at the call site
    // instead of being silently reconstructed.

    // Non-generic types: allow exact match or compatible types (numeric widening, etc.)
    return expected == actual || callables.types().compatibility(actual, expected) >= 0;
}

bool TypeChecker::inferTypeParams(const TypeInfo::Signature& genericSig,
                                  const std::vector<TypeInfo::ConstPointer>& argTypes,
                                  std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    // genericSig[0] = return type, genericSig[1..] = param types
    size_t paramCount = genericSig.size() - 1;
    if (paramCount == 1 && (!genericSig[1] || genericSig[1]->name == sym::TYPE_VOID)) {
        paramCount = 0;
    }
    if (argTypes.size() != paramCount) {
        TYPES_LOG("inferTypeParams: paramCount mismatch: sig=" << paramCount << " args=" << argTypes.size());
        return false;
    }

    for (size_t i = 0; i < paramCount; ++i) {
        if (!inferArgument(genericSig[i + 1], argTypes[i], bindings)) {
            TYPES_LOG("inferTypeParams: failed at param " << i
                << " expected='" << (genericSig[i+1] ? genericSig[i+1]->name.c_str() : "null")
                << "' kind=" << (genericSig[i+1] ? (int)genericSig[i+1]->kind : -1)
                << " actual='" << (argTypes[i] ? argTypes[i]->name.c_str() : "null")
                << "' kind=" << (argTypes[i] ? (int)argTypes[i]->kind : -1)
                << " expFieldCount=" << (genericSig[i+1] ? genericSig[i+1]->fields.types.size() : 0)
                << " actFieldCount=" << (argTypes[i] ? argTypes[i]->fields.types.size() : 0));
            return false;
        }
    }
    return true;
}


bool TypeChecker::resolveComptimeSwitchStmt(
    std::vector<std::unique_ptr<Node>>& stmts, size_t i,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    auto& stmt = stmts[i];
    auto& switchExpr = *stmt->comptimeSwitch.expr;
    TypeInfo::ConstPointer switchType = resolveComptimeType(switchExpr, bindings);

    if (!switchType) return false;

    // Find matching case or default
    std::vector<std::unique_ptr<Node>>* matchedBody = nullptr;
    std::vector<std::unique_ptr<Node>>* defaultBody = nullptr;

    for (auto& c : stmt->comptimeSwitch.cases) {
        if (c.isDefault) {
            defaultBody = &c.body;
            continue;
        }
        for (auto& val : c.values) {
            TypeInfo::ConstPointer caseType = resolveComptimeType(*val, bindings);
            if (caseType && caseType == switchType) {
                matchedBody = &c.body;
                break;
            }
        }
        if (matchedBody) break;
    }

    auto* body = matchedBody ? matchedBody : defaultBody;
    if (body) {
        // Replace switch with a block containing the matched case body
        auto block = Node::makeBlock({});
        for (auto& s : *body) {
            block->block.statements.push_back(std::move(s));
        }
        stmts[i] = std::move(block);
    } else {
        // No match and no default: remove switch entirely
        stmts.erase(stmts.begin() + i);
    }
    return true;
}

void TypeChecker::substituteTypesInStatements(
    std::vector<std::unique_ptr<Node>>& stmts,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
    ISymbol module) {
    for (size_t i = 0; i < stmts.size(); ) {
        auto& stmt = stmts[i];
        // The directives first, from the bindings: substituting into an `#if` first walked both
        // branches, and a nested block there resolved its `#assert`s -- the dead branch's
        // included, so `#if (is_pointer<T>()) #assert(false, ...)` fired for every T. Only the
        // directive's own condition is substituted ahead: it may name `T::element_type`.
        //
        // It asks as the template's module, like the body it stands in: substitution runs before
        // the body's check enters that module, with the instantiating site's still current.
        std::optional<CheckedAsModule> asTemplateModule;
        if (stmt->kind == NodeKind::COMPTIME_IF || stmt->kind == NodeKind::COMPTIME_SWITCH ||
            stmt->kind == NodeKind::ASSERT_DIRECTIVE)
            asTemplateModule.emplace(*this, module, &bindings, nullptr);
        if (stmt->kind == NodeKind::COMPTIME_IF && stmt->comptimeIf.condition)
            substituteTypesInNode(*stmt->comptimeIf.condition, bindings, module);
        else if (stmt->kind == NodeKind::COMPTIME_SWITCH && stmt->comptimeSwitch.expr)
            substituteTypesInNode(*stmt->comptimeSwitch.expr, bindings, module);
        else if (stmt->kind == NodeKind::ASSERT_DIRECTIVE && stmt->assertDirective.condition)
            substituteTypesInNode(*stmt->assertDirective.condition, bindings, module);

        // #if TYPE == TYPE: prune dead branches for type comparisons.
        // Splice the chosen branch's statements INLINE (transparent
        // scope) so declarations leak to the enclosing scope -- mirrors
        // the checkBlock path; replacing statements[i] with the branch
        // BLOCK would scope its declarations to that block (e.g. an
        // `int n` in an #else branch would be invisible afterwards).
        if (spliceResolvedComptimeIf(stmts, i, bindings)) {
            continue;  // re-process from i (first spliced statement)
        }

        // #switch (TYPE): compile-time type dispatch
        if (stmt->kind == NodeKind::COMPTIME_SWITCH && stmt->comptimeSwitch.expr) {
            // Re-process the replacement block, or the statement that followed a removed switch
            if (resolveComptimeSwitchStmt(stmts, i, bindings)) continue;
        }

        // #assert(expr) or #assert(expr, "msg"): evaluate compile-time assertion
        if (resolveComptimeAssert(stmts, i, bindings)) {
            continue;
        }

        substituteTypesInNode(*stmt, bindings, module);
        ++i;
    }
}

void TypeChecker::substituteTypesInNode(
    Node& node,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
    ISymbol module) {

    switch (node.kind) {
    case NodeKind::FUNCTION_DECL:
        node.functionDecl.type = types.substituteType(node.functionDecl.type, bindings, module, &valueParamBindings_);
        if (node.functionDecl.body)
            substituteTypesInNode(*node.functionDecl.body, bindings, module);
        break;

    case NodeKind::VAR_DECL:
        if (node.varDecl.typeInfo)
            node.varDecl.typeInfo = types.substituteType(node.varDecl.typeInfo, bindings, module, &valueParamBindings_);

        // Resolve a deferred buffer's element count: the type is a sentinel
        // `u8<0>` (or similar) at this point and carries the length expression
        // itself. Evaluate under the current type-param bindings and replace the
        // typeInfo with the concrete buffer. The folder handles any compile-time
        // integral form (literals, sizeof<T>(), arithmetic on those, intrinsic
        // CALLs).
        // QUIET on failure: this can run before every binding is known, so an
        // unresolved size is left for the next pass. `checkDeclaration` is the site
        // that reports.
        resolveDeferredBufferSize(node.varDecl.typeInfo,
                                  bindings, /*lastChance=*/false,
                                  node.varDecl.name, node.getLocation());

        if (node.varDecl.init)
            substituteTypesInNode(*node.varDecl.init, bindings, module);
        break;

    case NodeKind::CAST_EXPR:
        node.castExpr.targetType = types.substituteType(node.castExpr.targetType, bindings, module, &valueParamBindings_);
        node.castExpr.inferredType = node.castExpr.targetType;
        if (node.castExpr.operand)
            substituteTypesInNode(*node.castExpr.operand, bindings, module);
        break;

    case NodeKind::BLOCK:
        substituteTypesInStatements(node.block.statements, bindings, module);
        break;

    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        if (node.returnStmt.value)
            substituteTypesInNode(*node.returnStmt.value, bindings, module);
        break;

    case NodeKind::EXPR_STMT:
        if (node.exprStmt.expr)
            substituteTypesInNode(*node.exprStmt.expr, bindings, module);
        break;

    case NodeKind::CALL:
        // AN EXPLICIT CONSTRUCTOR CALL CARRIES ITS TYPE, and that type has to be substituted
        // here like any other. The parser resolves `Name<Args>(...)` to a type at PARSE time
        // and bakes it into `constructedType` (parser.cpp, the LPAREN + STRUCT arm), so inside
        // a generic it bakes the PLACEHOLDER: `priority_queue<T>()` in a function<T> stores
        // `priority_queue<$0>`. Nothing downstream re-derives it -- checkExprCall reads the
        // field as authoritative -- so without this, specializing at T=int would produce a
        // variable of `priority_queue<int>` initialized from `priority_queue<$0>`.
        //
        // The same treatment CAST_EXPR's targetType and VAR_DECL's typeInfo get a few cases
        // above. Harmless for a non-generic ctor, where substituteType returns a concrete
        // type unchanged.
        //
        // Only reachable for an IMPORTED generic in practice: a generic declared in the same
        // file is not yet a specializable type when the parser reaches the call, so
        // `specializedType` is null, no constructor call is built, and the ordinary
        // generic-call path handles it with bindings in hand.
        if (node.call.constructedType)
            node.call.constructedType =
                types.substituteType(node.call.constructedType, bindings, module, &valueParamBindings_);
        if (node.call.callee)
            substituteTypesInNode(*node.call.callee, bindings, module);
        for (auto& arg : node.call.args)
            substituteTypesInNode(*arg, bindings, module);
        break;

    case NodeKind::BINARY:
        if (node.binary.left) substituteTypesInNode(*node.binary.left, bindings, module);
        if (node.binary.right) substituteTypesInNode(*node.binary.right, bindings, module);
        break;

    case NodeKind::UNARY:
        if (node.unary.operand) substituteTypesInNode(*node.unary.operand, bindings, module);
        break;

    case NodeKind::IF_STMT:
        if (node.ifStmt.condition) substituteTypesInNode(*node.ifStmt.condition, bindings, module);
        if (node.ifStmt.thenBranch) substituteTypesInNode(*node.ifStmt.thenBranch, bindings, module);
        if (node.ifStmt.elseBranch) substituteTypesInNode(*node.ifStmt.elseBranch, bindings, module);
        break;

    case NodeKind::IF_EXPR:
        if (node.ifExpr.condition) substituteTypesInNode(*node.ifExpr.condition, bindings, module);
        if (node.ifExpr.thenBranch) substituteTypesInNode(*node.ifExpr.thenBranch, bindings, module);
        if (node.ifExpr.elseBranch) substituteTypesInNode(*node.ifExpr.elseBranch, bindings, module);
        break;

    case NodeKind::BLOCK_EXPR:
        substituteTypesInStatements(node.blockExpr.statements, bindings, module);
        break;

    case NodeKind::WHILE_STMT:
        if (node.whileStmt.condition) substituteTypesInNode(*node.whileStmt.condition, bindings, module);
        if (node.whileStmt.body) substituteTypesInNode(*node.whileStmt.body, bindings, module);
        break;

    case NodeKind::FOR_STMT:
        if (node.forStmt.init) substituteTypesInNode(*node.forStmt.init, bindings, module);
        if (node.forStmt.condition) substituteTypesInNode(*node.forStmt.condition, bindings, module);
        if (node.forStmt.increment) substituteTypesInNode(*node.forStmt.increment, bindings, module);
        if (node.forStmt.body) substituteTypesInNode(*node.forStmt.body, bindings, module);
        break;

    case NodeKind::RANGE_FOR_STMT:
        if (node.rangeForStmt.start) substituteTypesInNode(*node.rangeForStmt.start, bindings, module);
        if (node.rangeForStmt.end) substituteTypesInNode(*node.rangeForStmt.end, bindings, module);
        if (node.rangeForStmt.body) substituteTypesInNode(*node.rangeForStmt.body, bindings, module);
        break;

    case NodeKind::FOREACH_STMT:
        if (node.forEachStmt.source) substituteTypesInNode(*node.forEachStmt.source, bindings, module);
        if (node.forEachStmt.body) substituteTypesInNode(*node.forEachStmt.body, bindings, module);
        break;

    case NodeKind::INDEX:
        if (node.index.array) substituteTypesInNode(*node.index.array, bindings, module);
        for (auto& idx : node.index.indices)
            if (idx) substituteTypesInNode(*idx, bindings, module);
        break;

    case NodeKind::MEMBER_ACCESS:
        if (node.memberAccess.object) substituteTypesInNode(*node.memberAccess.object, bindings, module);
        break;


    case NodeKind::BUFFER_LITERAL:
        for (auto& elem : node.bufferLiteral.elements)
            substituteTypesInNode(*elem, bindings, module);
        break;

    case NodeKind::STRUCT_LITERAL: {
        // A specialization's literal (`HMIter<K,V>{...}`) carries the TYPE the parser
        // resolved, as an explicit constructor call does (see CALL above): substitute
        // the type, and the name follows from it.
        if (node.structLiteral.inferredType) {
            node.structLiteral.inferredType =
                types.substituteType(node.structLiteral.inferredType, bindings, module, &valueParamBindings_);
            node.structLiteral.typeName = node.structLiteral.inferredType->name;
        }
        for (auto& fv : node.structLiteral.fieldValues)
            substituteTypesInNode(*fv, bindings, module);
        break;
    }

    case NodeKind::SWITCH_STMT: {
        if (node.switchStmt.expr) substituteTypesInNode(*node.switchStmt.expr, bindings, module);
        for (auto& c : node.switchStmt.cases) {
            for (auto& v : c.values) substituteTypesInNode(*v, bindings, module);
            substituteTypesInStatements(c.body, bindings, module);
        }
        break;
    }

    case NodeKind::ASSERT_DIRECTIVE:
        if (node.assertDirective.condition) substituteTypesInNode(*node.assertDirective.condition, bindings, module);
        break;

    case NodeKind::COMPTIME_IF:
        if (node.comptimeIf.condition) substituteTypesInNode(*node.comptimeIf.condition, bindings, module);
        if (node.comptimeIf.thenBranch) substituteTypesInNode(*node.comptimeIf.thenBranch, bindings, module);
        if (node.comptimeIf.elseBranch) substituteTypesInNode(*node.comptimeIf.elseBranch, bindings, module);
        break;

    case NodeKind::COMPTIME_SWITCH: {
        if (node.comptimeSwitch.expr) substituteTypesInNode(*node.comptimeSwitch.expr, bindings, module);
        for (auto& c : node.comptimeSwitch.cases) {
            for (auto& v : c.values) substituteTypesInNode(*v, bindings, module);
            for (auto& s : c.body) substituteTypesInNode(*s, bindings, module);   // resolved once the case is chosen: an untaken one may #assert(false)
        }
        break;
    }

    case NodeKind::IDENTIFIER:
        // Substitute type parameters in explicit type args (e.g., sizeof<T>() → sizeof<int>())
        for (auto& ta : node.identifier.explicitTypeArgs) {
            if (ta) ta = types.substituteType(ta, bindings, module, &valueParamBindings_);
        }
        break;

    case NodeKind::LAMBDA:
        // Substitute type params in lambda type (param types and return type)
        if (node.lambda.type) {
            node.lambda.type = types.substituteType(node.lambda.type, bindings, module, &valueParamBindings_);
        }
        if (node.lambda.body) substituteTypesInNode(*node.lambda.body, bindings, module);
        break;

    case NodeKind::CLOSURE:
        // Substitute type params in closure type (param types and return type)
        if (node.closure.type) {
            node.closure.type = types.substituteType(node.closure.type, bindings, module, &valueParamBindings_);
        }
        if (node.closure.body) substituteTypesInNode(*node.closure.body, bindings, module);
        break;

    case NodeKind::ENUM_VARIANT_EXPR: {
        auto& ev = node.enumVariantExpr;
        // A specialization's variant (`Result<T>::error`) carries the TYPE the parser
        // resolved, as an explicit constructor call does (see CALL above): substitute
        // the type, and the name follows from it.
        if (ev.enumType) {
            ev.enumType = types.substituteType(ev.enumType, bindings, module, &valueParamBindings_);
            ev.enumName = ev.enumType->name;
        }
        if (ev.payload) substituteTypesInNode(*ev.payload, bindings, module);
        break;
    }

    default:
        break;
    }
}

// The comptime #if / #switch / #assert condition evaluator lives in the shared
// ComptimeCondEval (comptime_cond.{h,cpp}) so the parser and module-loader use
// the SAME grammar. These three are thin TypeChecker wrappers for its
// callers here (#switch, #assert, generic-body #if).
TypeInfo::ConstPointer TypeChecker::resolveComptimeType(
    const Node& node,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    return ComptimeCondEval(callables, diag, visibleFn()).resolveType(node, bindings);
}

TypeChecker::BodyContextScope::BodyContextScope(TypeChecker& checker, const Node* body)
    : tc(checker), function(checker.currentFunction), blockExprDepth(checker.blockExprDepth),
      runExprReturnType(checker.runExprReturnType_), runExprDepth(checker.runExprDepth_),
      closureReturnType(checker.closureReturnType), insideInline(checker.insideInlineFunction_),
      loopDepth(checker.loopDepth), loopLabels(std::move(checker.loopLabels_)) {
    tc.currentFunction = body;
    tc.blockExprDepth = 0;
    tc.runExprReturnType_ = nullptr;
    tc.runExprDepth_ = 0;
    tc.closureReturnType = nullptr;
    tc.loopDepth = 0;
    tc.loopLabels_.clear();
}

TypeChecker::CallableLiteralScope::CallableLiteralScope(TypeChecker& checker, TypeInfo::ConstPointer returnType,
                                                        bool isCoroutine)
    : tc(checker), closureReturnType(checker.closureReturnType), literalIsCoroutine(checker.literalIsCoroutine_),
      blockExprDepth(checker.blockExprDepth), runExprReturnType(checker.runExprReturnType_),
      runExprDepth(checker.runExprDepth_), loopDepth(checker.loopDepth), loopLabels(std::move(checker.loopLabels_)) {
    tc.closureReturnType = returnType;
    tc.literalIsCoroutine_ = isCoroutine;
    tc.blockExprDepth = 0;
    tc.runExprReturnType_ = nullptr;
    tc.runExprDepth_ = 0;
    tc.loopDepth = 0;
    tc.loopLabels_.clear();
}

TypeChecker::CallableLiteralScope::~CallableLiteralScope() {
    tc.closureReturnType = closureReturnType;
    tc.literalIsCoroutine_ = literalIsCoroutine;
    tc.blockExprDepth = blockExprDepth;
    tc.runExprReturnType_ = runExprReturnType;
    tc.runExprDepth_ = runExprDepth;
    tc.loopDepth = loopDepth;
    tc.loopLabels_ = std::move(loopLabels);
}

TypeChecker::BodyContextScope::~BodyContextScope() {
    tc.currentFunction = function;
    tc.blockExprDepth = blockExprDepth;
    tc.runExprReturnType_ = runExprReturnType;
    tc.runExprDepth_ = runExprDepth;
    tc.closureReturnType = closureReturnType;
    tc.insideInlineFunction_ = insideInline;
    tc.loopDepth = loopDepth;
    tc.loopLabels_ = std::move(loopLabels);
}

void TypeChecker::reportNoConstIndexOp(TypeInfo::ConstPointer base, const Node& expr) {
    diag.error(Strng("No const 'operator []' for '") + base->name.c_str() + "'",
               expr.getLocation(),
               "The receiver is const, so a mutable `operator []` cannot be used: "
               "it hands back a writable pointer, which would discard the const. "
               "Add an overload taking `const T` and returning `const <element>*`.");
}

// The type an `operator []` receiver names, generic or not: `umap<string, int>` and the
// template's `umap<K, V>` are both `umap`.
static ISymbol indexReceiverName(TypeInfo::ConstPointer t) {
    t = t->unwrap();
    if (t->kind == TypeInfo::Kind::POINTER && t->base) t = t->base->unwrap();
    return t->genericBase.empty() ? t->name : t->genericBase;
}

bool TypeChecker::reportNoIndexOpFor(TypeInfo::ConstPointer base,
                                     const std::vector<TypeInfo::ConstPointer>& indexTypes,
                                     const Node& expr) {
    const ISymbol receiver = indexReceiverName(base);
    std::vector<CallableInfo*> own;
    for (auto* info : callables.getOperatorOverloads(sym::OP_SUBSCRIPT, Fixity::INDEX)) {
        if (info->signature.size() >= 2 && info->signature[1] &&
            indexReceiverName(info->signature[1]) == receiver) {
            own.push_back(info);
        }
    }
    if (own.empty()) return false;
    Strng msg = Strng("No 'operator []' of '") + receiver.c_str() + "' takes an index of type "
              + CallableRegistry::renderArgTypes(indexTypes).c_str() + ". Available overloads:\n";
    for (auto* info : own) {
        msg = msg + "  []" + CallableRegistry::renderSignature(info->signature).c_str();
        if (!info->module.empty()) msg = msg + " [" + info->module.c_str() + "]";
        msg = msg + "\n";
        // The refusal that reads as a match: a const index at a mutable parameter of its type
        // (or a type parameter), which borrows it -- a const argument binds only a const one.
        const auto& sig = info->signature;
        for (size_t i = 0; i < indexTypes.size() && i + 2 < sig.size(); ++i) {
            auto arg = indexTypes[i];
            auto param = sig[i + 2];
            if (!arg || !param || !arg->isConst() || param->isConst()) continue;
            auto bare = TypeRegistry::withoutConst(arg);
            if (!types.needsCleanup(bare)) continue;
            if (param->kind != TypeInfo::Kind::TYPE_PARAM && bare != param) continue;
            msg = msg + "    index " + std::to_string(i + 1).c_str() + " is a const '" + bare->name.c_str()
                + "', and this parameter borrows it mutably: a const argument binds only a const parameter\n";
        }
    }
    diag.error(msg, expr.getLocation(), "");
    return true;
}

// The `#if` or `#assert` at `i` of a statement list resolved in place: the taken branch spliced
// in, an assertion checked and removed. Every statement list is resolved so -- a block's, a
// switch case's, a block expression's -- so the passes after the checker never meet one.
bool TypeChecker::resolveStatementDirective(std::vector<std::unique_ptr<Node>>& stmts, size_t i) {
    static const std::unordered_map<ISymbol, TypeInfo::ConstPointer> none;
    return spliceResolvedComptimeIf(stmts, i, none) || resolveComptimeAssert(stmts, i, none);
}

bool TypeChecker::spliceResolvedComptimeIf(
    std::vector<std::unique_ptr<Node>>& stmts, size_t i,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    Node* stmt = stmts[i].get();
    if (stmt->kind != NodeKind::COMPTIME_IF || !stmt->comptimeIf.condition) return false;
    const int result = tryEvalComptimeCondition(*stmt->comptimeIf.condition, bindings);
    if (result != 1 && result != 0) return false;
    Node* branch = (result == 1) ? stmt->comptimeIf.thenBranch.get()
                                 : stmt->comptimeIf.elseBranch.get();
    std::vector<std::unique_ptr<Node>> spliced;
    if (branch && branch->kind == NodeKind::BLOCK)
        spliced = std::move(branch->block.statements);
    // A nested `#if` or `#assert` ending the branch is resolved in its turn and marks its own.
    if (!spliced.empty() && spliced.back() && spliced.back()->kind != NodeKind::COMPTIME_IF &&
        spliced.back()->kind != NodeKind::ASSERT_DIRECTIVE)
        spliced.back()->endsComptimeBranch = true;
    stmts.erase(stmts.begin() + i);
    stmts.insert(stmts.begin() + i,
                 std::make_move_iterator(spliced.begin()),
                 std::make_move_iterator(spliced.end()));
    return true;
}

bool TypeChecker::resolveComptimeAssert(
    std::vector<std::unique_ptr<Node>>& stmts, size_t i,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    Node* stmt = stmts[i].get();
    if (stmt->kind != NodeKind::ASSERT_DIRECTIVE || !stmt->assertDirective.condition) return false;
    ComptimeCondEval evaluator(callables, diag, visibleFn());
    const auto result = evaluator.evalExpr(*stmt->assertDirective.condition, bindings);
    if (!result.first) return false;
    if (result.second == 0) {
        // Assertion failed -- emit compile error
        const ISymbol message = stmt->assertDirective.message;
        std::string error = message.empty() ? "#assert failed" : message.c_str();
        if (!evaluator.missingForTraits().empty()) error += ". " + evaluator.missingForTraits();
        diag.error(Strng(error.c_str()), stmt->getLocation(), "");
    }
    stmts.erase(stmts.begin() + i);
    return true;
}

int TypeChecker::tryEvalComptimeCondition(
    const Node& cond,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    return ComptimeCondEval(callables, diag, visibleFn()).evalCondition(cond, bindings);
}

void TypeChecker::bindScopeBufferLens(Node& e) {
    if (e.kind == NodeKind::CALL && e.call.callee && e.call.callee->kind == NodeKind::IDENTIFIER &&
        e.call.callee->identifier.name == ISYM("len") && e.call.args.size() == 1 && e.call.args[0] &&
        e.call.args[0]->kind == NodeKind::IDENTIFIER && !e.call.args[0]->identifier.inferredType) {
        Node& operand = *e.call.args[0];
        const TypeInfo::ConstPointer t = lookup(operand.identifier.name, &operand, operand.getLocation());
        if (CompileContext::concreteBuffer(t)) operand.identifier.inferredType = t;
        return;
    }
    e.forEachChildSlot([this](std::unique_ptr<Node>& c) { if (c) bindScopeBufferLens(*c); });
}

void TypeChecker::inlineScopeConstants(std::unique_ptr<Node>& e, int depth,
                                       const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    if (!e) return;
    if (e->kind == NodeKind::IDENTIFIER && e->identifier.explicitTypeArgs.empty() && depth > 0) {
        // A generic's value parameter, or a local, of the same name is the one meant.
        if (bindings.count(e->identifier.name)) return;
        for (size_t s = 1; s < scopes.size(); ++s) {
            if (scopes[s].symbols.count(e->identifier.name)) return;
        }
        const auto init = constGlobalInits_.find(e->identifier.name);
        if (init == constGlobalInits_.end() || !init->second) return;
        const TypeInfo::ConstPointer t = lookup(e->identifier.name, e.get(), e->getLocation());
        if (!t || !types.isIntegral(t->unwrap())) return;
        e = init->second->clone();
        inlineScopeConstants(e, depth - 1, bindings);
        return;
    }
    // `len(NAME)`'s operand is a buffer, never a constant to inline.
    if (e->kind == NodeKind::CALL) {
        const bool isLen = e->call.callee && e->call.callee->kind == NodeKind::IDENTIFIER && e->call.callee->identifier.name == ISYM("len");
        if (!isLen) {
            for (auto& a : e->call.args) inlineScopeConstants(a, depth, bindings);
        }
        return;
    }
    e->forEachChildSlot([this, depth, &bindings](std::unique_ptr<Node>& c) { inlineScopeConstants(c, depth, bindings); });
}

std::pair<bool, int64_t> TypeChecker::foldComptimeConstant(
    const Node& expr,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    int64_t val = 0;
    // The parser typed every buffer it could name and folded every constant (bindNamedConstants);
    // an `auto` global's length (`int<len(TABLE)>`), and a constant made of one, need the type the
    // checker deduced, so a copy carries it.
    std::unique_ptr<Node> scoped = expr.clone();
    inlineScopeConstants(scoped, kScopeConstantDepth, bindings);
    bindScopeBufferLens(*scoped);
    if (!ComptimeCondEval::foldConstant(callables, diag, visibleFn(), *scoped, bindings, val)) return {false, 0};
    return {true, val};
}

bool TypeChecker::resolveDeferredBufferSize(
    TypeInfo::ConstPointer& type,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
    bool lastChance,
    ISymbol declName,
    const SourceLocation& loc) {
    // DRIVEN OFF THE TYPE, which is where the expression lives. Any declaration
    // form that can hold a buffer is therefore covered by one call.
    // The expression stays in the registry's storage (other types may share the slot); only
    // THIS declaration's type becomes concrete.
    type = foldBufferLengths(type, bindings);
    if (!TypeRegistry::hasUnfoldedLength(type)) return true;
    if (!lastChance) return true;   // may still resolve once more bindings are known
    diag.error(Strng("Buffer size for '") + declName.c_str() +
               "' is not a compile-time constant. A buffer length must fold to a "
               "constant; a name is resolved when it is a generic value "
               "parameter in scope or a const global of integer type, and len() of "
               "a const buffer global declared above it.", loc, "");
    return false;
}

TypeInfo::ConstPointer TypeChecker::foldBufferLengths(
    TypeInfo::ConstPointer type,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    return types.foldBufferLengths(type, [&](const Node& e, int64_t& n) {
        const auto [ok, val] = foldComptimeConstant(e, bindings);
        n = val;
        return ok;
    });
}

CallableInfo* TypeChecker::findConvertingCtor(TypeInfo::ConstPointer targetType,
                                              TypeInfo::ConstPointer argType,
                                              Node* sourceExpr) {
    // A `const T` target is built as a T: const is a qualifier, never a constructible type,
    // and adding it is implicit (IRGen looks the ctor up on the unwrapped type too).
    if (targetType) targetType = targetType->unwrap();
    if (!targetType || targetType->kind != TypeInfo::Kind::STRUCT) return nullptr;
    // An argument that already IS the target type (or points at it) has nothing to
    // convert: what findConstructor would hand back is the COPY constructor, and taking it
    // as a conversion would turn a refused binding -- a `const string` into a borrowed
    // `string` parameter -- into an accepted one. Whether a T may become a T is
    // compatibility's question (copyMayDropConst, argumentCompatibility), not this one.
    if (argType) {
        // Up to const only: a `T&&` argument converts through the MOVE constructor.
        TypeInfo::ConstPointer held = argType->isPointer() ? argType->unwrap()->base : argType;
        if (held && TypeRegistry::withoutConst(held) == targetType) return nullptr;
    }
    CallableInfo* ctor = nullptr;
    // Already-registered ctor (non-generic, e.g. string(char*), or a
    // previously-materialised specialization) — exact-arg match.
    if (auto* c = callables.findConstructor(targetType, {argType})) {
        ctor = c;
    } else if (!targetType->genericTypeArgs.empty()) {
        // Value-param / generic converting ctor (e.g. Array<T,N>(T<N>)): its
        // specialization is lazy, so findConstructor can't see it until we
        // drive trySpecializeGeneric — mirror the explicit `Type(arg)` path.
        ISymbol baseName = CallableRegistry::extractBaseTypeName(targetType);
        auto m = trySpecializeGeneric(baseName, {argType}, targetType);
        if (auto* specialized = callables.findConstructor(targetType, {argType})) {
            ctor = specialized;
        } else if (m && m.info && !m.info->signature.empty()
                   && m.info->signature[0] == targetType
                   && !(m.info->signature.size() == 2 && m.info->signature[1] &&
                        m.info->signature[1]->unwrap()->isPointer() && argType && !argType->unwrap()->isPointer())) {
            // Not through auto-ref: an implicit conversion hands the constructor its VALUE
            // (IRGen's findConvertingConstructor matches the argument as it is), so a
            // `T(const U* src)` reached only by taking a value's address converts nothing.
            // Accepted here, it failed at IRGen ("No converting constructor").
            ctor = m.info;
        }
        if (kLifecycleDebug)
            std::fprintf(stderr, "[LIFECYCLE] converting ctor %s from %s: specialized=%s returns=%s target=%s -> %s\n",
                         targetType->traceName().c_str(), argType ? argType->traceName().c_str() : "?",
                         m && m.info ? m.info->mangledName.c_str() : "none",
                         m && m.info && !m.info->signature.empty() && m.info->signature[0]
                             ? m.info->signature[0]->traceName().c_str() : "-",
                         targetType->traceName().c_str(), ctor ? "found" : "NONE");
    }
    // A NUMBER BUILT FROM LITERALS (`1.0 / 60.0`) takes the type it is converted to, as it does
    // as an explicit call's argument: `T x = 1.0 / 60.0;` reaches `T(float)` when `T(float)` is
    // T's one constructor from a number and the literal fits it. Typed standalone it is a
    // double, which no `T(double)` takes, and the declaration was refused -- while the
    // redundant-conversion warning had just suggested writing it without `T(...)`.
    if (!ctor && sourceExpr && argType && types.isNumeric(argType) && builtFromLiterals(sourceExpr)) {
        ISymbol baseName = CallableRegistry::extractBaseTypeName(targetType);
        CallableInfo* numeric = nullptr;
        int numericCtors = 0;
        for (CallableInfo* info : callables.getOverloads(baseName)) {
            if (info->signature.size() != 2 || info->signature[0] != targetType) continue;
            if (!info->signature[1] || !types.isNumeric(info->signature[1])) continue;
            numeric = info;
            ++numericCtors;
        }
        if (numericCtors == 1 && checkExpr(*sourceExpr, numeric->signature[1]) == numeric->signature[1])
            ctor = numeric;
    }
    if (!ctor) return nullptr;

    // Re-check a buffer-literal source against the resolved ctor's parameter
    // type so its elements coerce to the param's element type. The literal was
    // typed standalone (e.g. `char*<2>`) because its declared target — the
    // container struct — isn't a buffer, so the BUFFER_LITERAL check couldn't
    // pick up an element type from context. The ctor's param (signature[1]) IS
    // a buffer (e.g. `string<2>`); re-checking against it drives the existing
    // buffer-element coercion (char* -> string), so IRGen materialises the
    // literal as `string<2>` instead of feeding char* bytes into string slots
    // (which the Array dtor would later free as garbage). This mirrors the
    // explicit `Type(arg)` ctor-call path's per-arg re-check, with no knowledge
    // of any specific container type. Only buffer literals need it — re-checking
    // an arbitrary already-checked expr is unnecessary and re-entrant-unsafe.
    if (sourceExpr && sourceExpr->kind == NodeKind::BUFFER_LITERAL
        && ctor->signature.size() >= 2 && ctor->signature[1]
        && ctor->signature[1] != argType) {
        checkExpr(*sourceExpr, ctor->signature[1]);
    }
    return ctor;
}

// Template specificity, for breaking overload ties. When two generic
// candidates substitute to the SAME concrete signature they get identical
// compatibility scores, so the tie must be decided by which template is more
// SPECIALIZED -- not by findAllGenerics iteration order (registration/import
// order), which a first-match-wins tie-break would silently use. Example :
// for an `int[]` (Array<int>*) argument both `swap<T>(T*, T*)` (T=Array<int>)
// and `swap<T>(Array<T>*, Array<T>*)` (T=int) match exactly ; the second must
// win because `Array<T>*` constrains a shape `T*` leaves open. Score walks the
// concrete type constructors of each param (a bare type param contributes 0 --
// it matches anything ; each pointer / array / generic layer +1, recursing
// through `base` so `Array<T>*` (2) beats `T*` (1) and `Array<Array<T>>*` (3)
// beats `Array<T>*`). Summed over the signature ; higher = more specialized.
// `constPointees`: a const pointee counts as the more specialized, for a parameter whose ARGUMENT
// is a pointer to const: `const T*` takes only what `T*` takes with T deduced const, so it wins
// their tie (a const pointer gets a const/mutable pair's const half). Nowhere else: in the return
// type the const half's `const T*` would win every tie its parameters leave, and for a mutable
// argument (a pointer, or a value auto-ref'd, which reaches `T*` and `const T*` at one cost) the
// const was never asked for. A parameter's own top-level const counts for nothing: it takes no
// part in deduction.
static int typeSpecificity(TypeInfo::ConstPointer t, bool constPointees) {
    if (!t) return 0;
    t = t->unwrap();
    if (t->isTypeParam()) return 0;
    int s = 1;
    if (t->base) {
        s += typeSpecificity(t->base, constPointees);
        if (constPointees && t->isPointer() && t->base->isConst()) ++s;
    }
    return s;
}
static int genericSpecificity(const TypeInfo::Signature& sig,
                              const std::vector<TypeInfo::ConstPointer>& argTypes) {
    int s = 0;
    for (size_t i = 0; i < sig.size(); ++i) {
        const TypeInfo::ConstPointer arg = i > 0 && i - 1 < argTypes.size() ? argTypes[i - 1] : nullptr;
        const bool constPointee = arg && arg->unwrap()->isPointer() && arg->unwrap()->base &&
                                  arg->unwrap()->base->isConst();
        s += typeSpecificity(sig[i], constPointee);
    }
    return s;
}

TypeChecker::OverloadMatch TypeChecker::trySpecializeGeneric(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes) {
    return trySpecializeGeneric(name, argTypes, nullptr);
}

TypeChecker::OverloadMatch TypeChecker::trySpecializeGeneric(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    TypeInfo::ConstPointer expectedReturnType) {
    return trySpecializeGeneric(name, argTypes, expectedReturnType, visibleHere(), std::nullopt, {});
}

TypeChecker::OverloadMatch TypeChecker::trySpecializeGeneric(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    TypeInfo::ConstPointer expectedReturnType, const VisibleSet& scope,
    std::optional<Fixity> operatorSide,
    const std::vector<TypeInfo::ConstPointer>& leadingTypeArgs) {
    const ChosenGeneric chosen = chooseGeneric(name, argTypes, expectedReturnType, scope, operatorSide, leadingTypeArgs);
    if (!chosen.generic) return {};
    // A call that gives leading type arguments has no candidate list to show a tie in.
    if (!leadingTypeArgs.empty() && !chosen.ties.empty()) {
        std::vector<CallableInfo*> tied{chosen.generic};
        for (const auto& tie : chosen.ties) tied.push_back(tie.generic);
        reportAmbiguousGeneric(name, tied);
        return {};
    }
    return finalizeSpecialization(chosen.generic, chosen.concreteTypes, chosen.bindings);
}

void TypeChecker::reportAmbiguousGeneric(ISymbol name, const std::vector<CallableInfo*>& generics) {
    std::string msg = "Ambiguous generic function '" + std::string(name.c_str()) + "' defined in modules: ";
    for (size_t i = 0; i < generics.size(); i++) {
        if (i > 0) msg += ", ";
        msg += generics[i]->module.empty() ? "(local)" : generics[i]->module.c_str();
    }
    msg += ". Use qualified name to disambiguate.";
    diag.error(Strng(msg.c_str()), {}, "");
}

TypeChecker::ChosenGeneric TypeChecker::chooseGeneric(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& argTypes,
    TypeInfo::ConstPointer expectedReturnType, const VisibleSet& scope,
    std::optional<Fixity> operatorSide,
    const std::vector<TypeInfo::ConstPointer>& leadingTypeArgs) {

    auto allGenerics = callables.genericsIn(name, scope);
    if (allGenerics.empty()) return {};

    // Score each candidate where inference succeeds; pick the best.
    // First-match-wins would be wrong when the move-aware overload `T&&`
    // matches better than the by-value `T` overload: the scorer prefers
    // exact-rvalue-ref matches over the T&& -> T decay that by-value also
    // accepts.
    // NTTP: valueParamBindings_ is rebuilt per candidate, so each choice keeps its own
    // (without this, finalizeSpecialization would see the LAST candidate's values
    // for multi-overload generics).
    ChosenGeneric best;
    int bestScore = INT_MAX;
    int bestSpecificity = -1;   // tie-break: more-specialized template wins (import-order-independent)

    for (auto* candidate : allGenerics) {
        if (candidate->arity() != static_cast<int>(argTypes.size())) continue;  // arity mismatch
        if (operatorSide && candidate->isOperator() && candidate->fixity != *operatorSide) continue;

        std::unordered_map<ISymbol, TypeInfo::ConstPointer> candidateBindings;
        valueParamBindings_.clear();   // NTTP: fresh per candidate
        // Explicit arguments bind the leading type parameters before deduction,
        // which then checks the arguments against them (C++'s rule). A candidate
        // they bind completely is checked the same way: that is how one of several
        // overloads is chosen (explicitArgsChooseByArguments).
        if (!leadingTypeArgs.empty()) {
            if (candidate->kind != CallableInfo::ImplKind::GENERIC || !candidate->genericAst) continue;
            if (candidate->genericAst->functionDecl.typeParams.size() < leadingTypeArgs.size()) continue;
            for (size_t pi = 0; pi < leadingTypeArgs.size(); ++pi)
                candidateBindings[callables.types().getTypeParam(pi)->name] = leadingTypeArgs[pi];
        }
        // Ctor-style call: seed bindings from the constructed-type / return-type
        // hint before param-based inference. Lets zero-arg `Array<int>()` bind
        // T=int (no args to deduce from), and lets multi-overload ctor lookup
        // (default/copy/from-raw) share the same scoring loop ordinary calls
        // use — picking by overall arg + return-type fit, not by a side path.
        // lifecycle-debug: why a candidate is rejected (the converting-constructor trace's other half).
        auto rejected = [&](const char* why) {
            if (!kLifecycleDebug) return;
            std::string params;
            for (size_t si = 1; si < candidate->signature.size(); ++si)
                params += std::string(si > 1 ? ", " : "") +
                          (candidate->signature[si] ? candidate->signature[si]->traceName() : std::string("?"));
            std::string args;
            for (size_t ai = 0; ai < argTypes.size(); ++ai)
                args += std::string(ai ? ", " : "") + (argTypes[ai] ? argTypes[ai]->traceName() : std::string("?"));
            std::fprintf(stderr, "[LIFECYCLE] generic %s(%s) rejected for (%s): %s\n", name.c_str(), params.c_str(),
                         args.c_str(), why);
        };
        if (expectedReturnType && !candidate->signature.empty()) {
            if (!inferSingleParam(candidate->signature[0], expectedReturnType, candidateBindings)) {
                rejected("the return-type hint does not deduce");
                continue;
            }
        }
        if (!inferTypeParams(candidate->signature, argTypes, candidateBindings)) {
            rejected("the arguments do not deduce");
            continue;
        }

        // Verify all type params were inferred (check by synthetic name $0, $1, ...)
        if (candidate->kind != CallableInfo::ImplKind::GENERIC || !candidate->genericAst) {
            rejected("not a generic with a template");
            continue;
        }
        const auto& typeParamNames = candidate->genericAst->functionDecl.typeParams;
        bool allInferred = true;
        for (size_t pi = 0; pi < typeParamNames.size(); pi++) {
            auto tpName = callables.types().getTypeParam(pi)->name;
            if (candidateBindings.find(tpName) == candidateBindings.end()) {
                allInferred = false;
                break;
            }
        }
        if (!allInferred) {
            rejected("a type parameter is not deduced");
            continue;
        }

        // NTTP: every value-param buffer in the signature must have
        // had its N inferred (inferSingleParam fills valueParamBindings_).
        // An unbound value-param means the call can't pin the size — skip
        // this candidate, same posture as an uninferred type param.
        bool allValueInferred = true;
        for (auto sigT : candidate->signature) {
            size_t vpIdx = 0;
            if (callables.types().valueParamBufferIndex(sigT, vpIdx)
                && valueParamBindings_.find(vpIdx) == valueParamBindings_.end()) {
                allValueInferred = false;
                break;
            }
        }
        if (!allValueInferred) {
            rejected("a value parameter is not deduced");
            continue;
        }
        // And by NAME, as explicit value arguments are (the `$vp:i` substitution matches and the
        // user's own): an expression over N in the body (`int<N + 1>`) folds against these as
        // the body is substituted, so no constant of N's name is taken for it there.
        const auto& valueParamNames = candidate->genericAst->functionDecl.valueParams;
        for (size_t vi = 0; vi < valueParamNames.size(); ++vi) {
            const auto vit = valueParamBindings_.find(vi);
            if (vit == valueParamBindings_.end()) continue;
            const auto bound = callables.types().registerValueConst(static_cast<size_t>(vit->second));
            candidateBindings[callables.types().registerValueParam(vi)->name] = bound;
            candidateBindings[valueParamNames[vi]] = bound;
        }

        // Score this candidate: substitute bindings into the generic sig
        // and compute total compatibility cost vs the call's argTypes.
        // Lower score = better match. Exact T&& → T&& scores 0; the
        // T&& → T (by-value) decay scores 1 per arg.
        TypeInfo::Signature concreteSig;
        for (auto t : candidate->signature) {
            concreteSig.push_back(types.substituteType(t, candidateBindings, candidate->module, &valueParamBindings_));
        }
        int score = callables.types().compatibility(argTypes, concreteSig);
        if (score < 0) {
            if (kLifecycleDebug) {
                std::string sub;
                for (size_t si = 1; si < concreteSig.size(); ++si)
                    sub += std::string(si > 1 ? ", " : "") + (concreteSig[si] ? concreteSig[si]->traceName() : "?");
                rejected(("incompatible after substitution, as (" + sub + ")").c_str());
            }
            continue;
        }
        // Better compatibility always wins. On a TIE (two candidates that
        // substitute to the same concrete signature -> identical score), the
        // more-specialized template wins, so resolution is independent of
        // findAllGenerics iteration (registration/import) order. Specificity is
        // measured on the ORIGINAL generic signature (T* vs Array<T>*). As specialized
        // too: one module's first stands, and another module's is a tie the caller
        // reports, since only the import order would tell them apart.
        int spec = genericSpecificity(candidate->signature, argTypes);
        if (score > bestScore) continue;
        if (score == bestScore && spec < bestSpecificity) continue;
        const bool tie = score == bestScore && spec == bestSpecificity;
        if (tie && candidate->module == best.generic->module) continue;

        // Add user-name entries alongside synthetic entries (for tryEvalComptimeCondition)
        for (size_t pi = 0; pi < typeParamNames.size(); pi++) {
            auto tpName = callables.types().getTypeParam(pi)->name;
            auto it = candidateBindings.find(tpName);
            if (it != candidateBindings.end())
                candidateBindings[typeParamNames[pi]] = it->second;
        }

        // Its type arguments, in declaration order: every one is inferred by here.
        ChosenGeneric fits;
        fits.generic = candidate;
        for (auto paramName : typeParamNames) fits.concreteTypes.push_back(candidateBindings.at(paramName));
        fits.bindings = std::move(candidateBindings);
        fits.valueBindings = valueParamBindings_;
        if (tie) {
            best.ties.push_back(std::move(fits));
            continue;
        }
        best = std::move(fits);
        bestScore = score;
        bestSpecificity = spec;
    }

    const CallableInfo* generic = best.generic;
    if (!generic) return {};
    if (kLifecycleDebug) {
        std::string params;
        for (size_t si = 1; si < generic->signature.size(); ++si)
            params += std::string(si > 1 ? ", " : "") +
                      (generic->signature[si] ? generic->signature[si]->traceName() : std::string("?"));
        std::string args;
        for (size_t ai = 0; ai < argTypes.size(); ++ai)
            args += std::string(ai ? ", " : "") + (argTypes[ai] ? argTypes[ai]->traceName() : std::string("?"));
        std::fprintf(stderr, "[LIFECYCLE] generic %s(%s) chosen for (%s): score %d, specificity %d\n", name.c_str(),
                     params.c_str(), args.c_str(), bestScore, bestSpecificity);
    }

    valueParamBindings_ = best.valueBindings;
    return best;
}

const Node* TypeChecker::specializedAstFor(CallableInfo* served) {
    if (!served->instantiation) return nullptr;
    std::vector<TypeInfo::ConstPointer> args;
    if (served->arity() > 0) args.assign(served->signature.begin() + 1, served->signature.end());
    const VisibleSet templateModule{served->module, {served->module}, {}};
    // The template is the one whose parameters have the served signature's shape, not the one a
    // call with those argument types would choose. Scoring a call tries every overload, and a
    // template taking `Array<T>` deduced `T = const i64` from a served `const Array<i64>`
    // parameter, minting `Array<const i64>` (its lifecycle queued and checked later, failing)
    // though the `const Array<T>` template won. A parameter's top-level const and reference must
    // be the served one's, and deduction from the signature does the rest. A template with no
    // parameters is chosen by its return type, as a call would.
    ChosenGeneric chosen;
    if (args.empty()) {
        chosen = chooseGeneric(served->name, args, served->signature[0], templateModule, std::nullopt, {});
    } else {
        for (CallableInfo* candidate : callables.genericsIn(served->name, templateModule)) {
            if (candidate->module != served->module || candidate->signature.size() != served->signature.size()) continue;
            bool shaped = true;
            for (size_t i = 1; i < served->signature.size() && shaped; ++i) {
                const TypeInfo::ConstPointer g = candidate->signature[i];
                const TypeInfo::ConstPointer s = served->signature[i];
                shaped = g && s && g->isConst() == s->isConst() && g->isRvalueRef() == s->isRvalueRef();
            }
            if (!shaped) continue;
            std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
            valueParamBindings_.clear();
            if (!inferTypeParams(candidate->signature, args, bindings)) continue;
            chosen.generic = candidate;
            chosen.bindings = std::move(bindings);
            break;
        }
    }
    if (!chosen.generic) return nullptr;
    BuiltSpecialization built = buildSpecialization(chosen.generic, chosen.bindings);
    if (built.signature != served->signature) return nullptr;   // another specialization of that name
    // A macro in the body (a backtick string's `#literal` handler, a sigil) is a comptime
    // evaluation, which needs a program to seed it. This checker compiles none, so it is given an
    // empty one of the template's module: no prefix, the handler found among the modules the body
    // sees as that module. Without it the graft failed ("needs a current program"), the error was
    // never shown, and IRGen met the call left unresolved (`panic` in `must`'s `T&&` form, its
    // `$actor` version built for another module's glue).
    Program none;
    none.module = served->module;
    currentProgram_ = &none;
    currentTopLevelIndex_ = 0;
    const size_t errorsBefore = diag.numErrors();
    checkSpecializedBody(chosen.generic, served, built.funcType, chosen.bindings, built.ast.get());
    currentProgram_ = nullptr;
    // Its template checked when it was written, so an error here is the rebuild's own: said, not
    // left in a diagnostic nobody prints while IRGen meets what it left unresolved.
    if (diag.numErrors() > errorsBefore) {
        std::string why;
        size_t seen = 0;
        for (const auto& d : diag.all()) {
            if (d.severity == DiagnosticSeverity::ERROR) ++seen;
            if (d.severity == DiagnosticSeverity::WARNING || seen <= errorsBefore) continue;
            const int src = d.location.sourceId;
            why += std::string(why.empty() ? "" : "; ") + d.message.c_str() + " (line " +
                   std::to_string(d.location.startLine) + " of " +
                   (SourceLocation::isModuleSourceId(src) ? std::string(SourceLocation::moduleOfSourceId(src).c_str())
                                                          : std::string("buffer ") + std::to_string(src)) + ")";
        }
        throw std::runtime_error(std::string("specializing '") + served->mangledName.c_str() +
                                 "' again for its actor version: " + why);
    }
    const Node* ast = built.ast.get();
    callables.ownAst(std::move(built.ast));
    return ast;
}

// Whether a call's arguments, not its explicit type arguments alone, decide the
// specialization. Types only, and either
//   PARTIAL: fewer than every visible generic of that name takes, so the call names
//     the leading type parameters and its arguments supply the rest
//     (`function<T, S> bit_cast(S v) -> T` called `bit_cast<u64>(d)`); or
//   OVERLOADED: several generics of that name in ONE module, so the arguments choose
//     among them (`function<T> Net(i64 n)` beside the converting
//     `function<T, U> Net(const Net<U>*)`, called `Net<double>(4)` and `Net<float>(&a)`).
//     Generics from DIFFERENT modules stay ambiguous:
//     specializeGenericExplicit asks for the qualified name.
bool TypeChecker::explicitArgsChooseByArguments(ISymbol name,
                                                const std::vector<TypeInfo::ConstPointer>& explicitTypes,
                                                const VisibleSet& scope) {
    for (auto arg : explicitTypes)
        if (arg && arg->isValueConst()) return false;
    auto generics = callables.genericsIn(name, scope);
    std::erase_if(generics, [](auto* ci) { return ci->kind != CallableInfo::ImplKind::GENERIC; });
    if (generics.empty()) return false;
    bool partial = true;
    bool oneModule = true;
    for (auto* g : generics) {
        if (!g->genericAst) return false;
        const auto& decl = g->genericAst->functionDecl;
        if (!decl.valueParams.empty()) return false;
        if (decl.typeParams.size() <= explicitTypes.size()) partial = false;
        if (g->module != generics[0]->module) oneModule = false;
    }
    return partial || (generics.size() > 1 && oneModule);
}

TypeChecker::OverloadMatch TypeChecker::specializeGenericExplicit(
    ISymbol name, const std::vector<TypeInfo::ConstPointer>& explicitTypes, const VisibleSet& scope) {

    auto allGenerics = callables.genericsIn(name, scope);
    // Filter to only GENERIC kind
    std::erase_if(allGenerics, [](auto* ci) { return ci->kind != CallableInfo::ImplKind::GENERIC; });
    if (allGenerics.empty()) return {};
    if (allGenerics.size() > 1) {
        reportAmbiguousGeneric(name, allGenerics);
        return {};
    }
    CallableInfo* generic = allGenerics[0];
    auto* astTemplate = generic->genericAst;
    if (!astTemplate) return {};
    // A GENERIC'S ARGUMENTS ARE TYPE ARGUMENTS **AND** VALUE ARGUMENTS. Comparing
    // `explicitTypes` against `typeParams` alone, an NTTP generic -- which has ZERO
    // type params -- would report "expected 0, got 1" for a well-formed `f<7>(x)`,
    // including the constructor of a generic struct, since `T<N>(...)` arrives here
    // like any other explicit specialization.
    const auto& typeParamNames = astTemplate->functionDecl.typeParams;
    const auto& valueParamNames = astTemplate->functionDecl.valueParams;
    const size_t expectedArgs = typeParamNames.size() + valueParamNames.size();
    if (explicitTypes.size() != expectedArgs) {
        diag.error(Strng("Wrong number of generic arguments for '") + name.c_str() +
            "': expected " + std::to_string(expectedArgs).c_str() +
            ", got " + std::to_string(explicitTypes.size()).c_str(), {}, "");
        return {};
    }

    // Pre-bind: explicitTypes provide both synthetic ($0, $1) and user-name
    // entries directly — there's nothing to infer. The finalizer doesn't
    // need synthetic-name bindings (substituteType handles TYPE_PARAMs by
    // their own name, which is the synthetic), but we populate both for
    // consistency with the inference path.
    //
    // CLASSIFIED BY THE ARGUMENT, not by position in a merged list. `typeParams`
    // and `valueParams` are two lists on the declaration with no record of how
    // they interleaved in the source, so `<T, size_t N>` and `<size_t N, T>` are
    // indistinguishable from them alone. The ARGUMENT knows: a value argument is
    // carried as a VALUE_CONST. Walking the arguments in source order and taking
    // the next slot of the matching kind therefore reconstructs the pairing for
    // any interleaving, because argument order must follow parameter order.
    std::unordered_map<ISymbol, TypeInfo::ConstPointer> bindings;
    std::vector<TypeInfo::ConstPointer> typeArgsOnly;
    size_t tpi = 0;
    size_t vpi = 0;
    for (auto arg : explicitTypes) {
        if (arg && arg->isValueConst()) {
            if (vpi >= valueParamNames.size()) {
                diag.error(Strng("Too many value arguments for '") + name.c_str() + "'", {}, "");
                return {};
            }
            // Keyed by index within valueParams, which is what finalizeSpecialization
            // reads back. Every index 0..n-1 is written here (the count check above
            // guarantees it), so a binding left over from an earlier specialization
            // cannot be read in place of one of ours.
            valueParamBindings_[vpi] = static_cast<int64_t>(arg->valueConst());
            // AND into `bindings` BY NAME, which is the channel everything
            // downstream actually reads: `substituteType` looks value params up
            // there (`bindings.find(vps[i])->second->valueConst()`), and so does the
            // comptime evaluator when folding a buffer size like `u64<N + 1>`.
            // `valueParamBindings_` alone reaches neither, so an expression
            // over N would fold to zero.
            //
            // Both spellings, matching the type-param arm: the synthetic `$vp:i`
            // that substitution matches on, and the user's own name that appears in
            // the source expression.
            bindings[callables.types().registerValueParam(vpi)->name] = arg;
            bindings[valueParamNames[vpi]] = arg;
            ++vpi;
        } else {
            if (tpi >= typeParamNames.size()) {
                diag.error(Strng("Too many type arguments for '") + name.c_str() + "'", {}, "");
                return {};
            }
            bindings[callables.types().getTypeParam(tpi)->name] = arg;
            bindings[typeParamNames[tpi]] = arg;
            typeArgsOnly.push_back(arg);
            ++tpi;
        }
    }
    // TYPE args only, because `concreteTypes` is the mangling/return vector and
    // "stays clean" of values -- finalizeSpecialization builds its own value-aware
    // cache key from valueParamBindings_.
    return finalizeSpecialization(generic, typeArgsOnly, bindings);
}

// Collect the distinct TYPE_PARAM placeholders reachable inside a type
// (recursively through base, generic type args, and fields). Identity is by
// pointer — type params are interned ($0, $1, …), so the same placeholder maps
// to one pointer. Used to detect type params the PARAMETERS never mention --
// whether they appear in the return type or nowhere at all -- which is what
// decides whether the params-only mangle can tell two specializations apart
// (see finalizeSpecialization's mangle disambiguation).
static void collectTypeParamPtrs(TypeInfo::ConstPointer t,
                                 std::unordered_set<const TypeInfo*>& out,
                                 std::unordered_set<const TypeInfo*>& seen) {
    if (!t) return;
    t = t->unwrap();
    if (t->kind == TypeInfo::Kind::TYPE_PARAM) { out.insert(t); return; }
    if (!seen.insert(t).second) return;  // cycle guard
    if (t->base) collectTypeParamPtrs(t->base, out, seen);
    for (auto ga : t->genericTypeArgs) collectTypeParamPtrs(ga, out, seen);
    for (auto ft : t->fields.types) collectTypeParamPtrs(ft, out, seen);
}

std::vector<TypeInfo::ConstPointer> TypeChecker::specializationKey(
    const Node* astTemplate,
    const std::vector<TypeInfo::ConstPointer>& concreteTypes) {

    // NTTP: two calls that differ solely in a value-param (same type args) must NOT
    // collide, so the cache key -- and the mangled name built from it below -- carries each
    // bound value as a type. concreteTypes itself stays type args only (the return type
    // uses it). With no value params specKey == concreteTypes -- identical behaviour.
    std::vector<TypeInfo::ConstPointer> specKey = concreteTypes;
    size_t nVp = astTemplate->functionDecl.valueParams.size();
    for (size_t vi = 0; vi < nVp; ++vi) {
        int64_t v = 0;
        auto vit = valueParamBindings_.find(vi);
        if (vit != valueParamBindings_.end()) v = vit->second;
        // The value itself, interned as a VALUE_CONST named by its digits, as a struct's
        // value argument is (`pool<int,4>`), so a `<..., 16>` specialization's name reads
        // `$16` in a dump rather than a stand-in buffer type `int<17>`.
        specKey.push_back(callables.types().registerValueConst(static_cast<size_t>(v)));
    }
    return specKey;
}

// `T(x)` in a generic body is T's constructor when the specialization makes T a struct: the
// parser, not knowing which T is, built a cast, and a cast to a struct is refused. Each such cast
// becomes the constructor call the parser builds for a struct it knows (parseConstructorCall).
void rewriteStructCasts(Node& node) {
    node.forEachChildSlot([](std::unique_ptr<Node>& slot) {
        if (!slot) return;
        if (slot->kind == NodeKind::CAST_EXPR && slot->castExpr.targetType &&
            slot->castExpr.targetType->unwrap()->isStruct()) {
            const TypeInfo::ConstPointer type = slot->castExpr.targetType;
            auto callee = Node::makeIdentifier(CallableRegistry::extractBaseTypeName(type));
            callee->setLocation(slot->line, slot->column, slot->line, slot->column);
            callee->sourceId = slot->sourceId;
            std::vector<std::unique_ptr<Node>> args;
            args.push_back(std::move(slot->castExpr.operand));
            auto call = Node::makeCall(std::move(callee), std::move(args));
            call->call.isConstructorCall = true;
            call->call.constructedType = type;
            call->setLocation(slot->line, slot->column, slot->line, slot->column);
            call->sourceId = slot->sourceId;
            slot = std::move(call);
        }
        rewriteStructCasts(*slot);
    });
}

std::unique_ptr<Node> TypeChecker::buildSpecializedAst(
    CallableInfo* generic,
    TypeInfo::ConstPointer funcType,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {

    ISymbol name = generic->name;
    ISymbol genericModule = generic->module;
    auto* astTemplate = generic->genericAst;

    // Clone AST, substitute types, update metadata
    auto specializedAst = astTemplate->clone();
    substituteTypesInNode(*specializedAst, bindings, genericModule);
    rewriteStructCasts(*specializedAst);
    specializedAst->functionDecl.type = funcType;
    specializedAst->functionDecl.typeParams.clear();
    specializedAst->functionDecl.name = name;

    // NTTP: realise each value-param as an injected `size_t <name> =
    // <bound value>;` const at the TOP of the specialized body. The
    // body then uses N as an ordinary compile-time-constant local —
    // no AST identifier rewriting (Node has no move-assign), reuses
    // normal local-var handling, and folds in IRGen. Signature
    // value-param buffer types were already folded to concrete sizes
    // by substituteType above.
    if (!specializedAst->functionDecl.valueParams.empty()
        && specializedAst->functionDecl.body
        && specializedAst->functionDecl.body->kind == NodeKind::BLOCK) {
        const auto& vps = specializedAst->functionDecl.valueParams;
        std::vector<int64_t> values;
        for (size_t vi = 0; vi < vps.size(); ++vi) {
            // EVERY ONE BOUND, or the specialization is wrong: an unbound value parameter would
            // become 0 here, a buffer length nobody wrote compiled without a word.
            auto vit = valueParamBindings_.find(vi);
            if (vit == valueParamBindings_.end())
                throw std::runtime_error(std::string("specializing '")
                    + specializedAst->functionDecl.name.c_str() + "': value parameter '"
                    + vps[vi].c_str() + "' was never bound");
            values.push_back(vit->second);
        }
        prependValueParamConsts(*specializedAst->functionDecl.body, vps, values,
                                callables.types().builtins().t_size_t);
    }
    specializedAst->functionDecl.valueParams.clear();
    return specializedAst;
}

ISymbol TypeChecker::specializationMangledName(
    CallableInfo* generic,
    const std::vector<TypeInfo::ConstPointer>& concreteTypes,
    const TypeInfo::Signature& concreteSig,
    const std::vector<TypeInfo::ConstPointer>& specKey,
    bool* typeArgsInName) {

    ISymbol name = generic->name;
    ISymbol genericModule = generic->module;

    // Mangle: include the bound type args only when the param signature
    // alone can't disambiguate (zero-arg generics where sig[1] is the
    // void sentinel — `Array<int>()`, `Array<string>()` and the template
    // all collide on `Array@void` without the `$T` prefix). Non-zero-arg
    // generics already have T encoded in the substituted param types
    // (`reserve@Array<int>*@size_t` ≠ `reserve@Array<string>*@size_t`),
    // and many lookup sites rebuild the mangle from the param signature
    // alone with no typeArgs in scope — so the params-only form stays
    // canonical there.
    // A type param that appears in the return type (signature[0]) but in NONE
    // of the parameter types is "return-only": the params-only mangle can't
    // tell two such specializations apart (e.g. the map converting ctor
    // `umap<K1,V1>(Pair<K2,V2><N>)` — K1,V1 are in the constructed type but not
    // the params, so `umap<int,string>` and `umap<size_t,string>` built from the
    // same `Pair<int,char*>` collide in the registry and the second never
    // registers). Force the $typeArgs-prefixed mangle so each concreteTypes
    // vector gets a distinct name. (findConstructor matches by signature[0], so
    // the lookup side is unaffected by the mangle shape.)
    // The test is "unreachable from the PARAMETERS", the question the params-only
    // mangle actually asks, and return-only is one case of it. A type param the
    // parameter types never mention cannot be recovered from that mangle, so two
    // specializations differing only in it collide -- and worse, the specialization
    // collides with its own TEMPLATE, which is registered under that same
    // params-only name. `callables.get` then returns the template, `linkedFunction`
    // accepts it, and the call binds to a GENERIC. The other case is a param
    // reachable from NEITHER -- `function<T> f(int x) -> int`, where T is pure
    // dispatch: `f<foo>(1)` and `f<bar>(1)` would both mangle `f@int`.
    //
    // STILL CONDITIONAL, deliberately. The params-only form stays canonical because
    // many lookup sites rebuild it from a signature with no typeArgs in scope;
    // prefixing unconditionally would rename every specialization and those sites
    // would stop finding them. This only adds names for the shapes that have no
    // working name otherwise.
    bool hasUnreachableTypeParam = false;
    if (generic->signature.size() >= 2) {
        std::unordered_set<const TypeInfo*> paramTPs, seen;
        for (size_t i = 1; i < generic->signature.size(); ++i)
            collectTypeParamPtrs(generic->signature[i], paramTPs, seen);
        // The bound type params are the interned placeholders $0..$n-1, which is
        // what `specializeGenericExplicit` binds and what `collectTypeParamPtrs`
        // compares by pointer.
        for (size_t i = 0; i < concreteTypes.size(); ++i) {
            TypeInfo::ConstPointer tp = callables.types().getTypeParam(i);
            if (tp && !paramTPs.count(tp)) { hasUnreachableTypeParam = true; break; }
        }
    }

    bool needsTypeArgsPrefix = (generic->signature.size() >= 2 &&
                                generic->signature[1] &&
                                generic->signature[1]->name == sym::TYPE_VOID)
                               || hasUnreachableTypeParam;
    // A parameter naming a module's own type BARE (`Row*`) does not say which module's: the
    // specialization lives under the template's home, where every importer's types meet, and
    // two modules' `Array(Row* ptr, size_t n)` would share one name, the second served the
    // first one's body. The prefix spells the type args qualified.
    if (CallableRegistry::paramsNameBareModuleType(concreteSig)) needsTypeArgsPrefix = true;

    // THE DIRECT TEST, which covers what the two structural ones above cannot: a
    // VALUE parameter the parameters never mention. `concreteTypes` carries type
    // args only -- deliberately, it is the mangling vector -- so the reachability
    // walk above cannot see an NTTP at all, and `function<size_t N> f(int x)`
    // specialized as `f<7>(1)` would produce the params-only name `f@int`, which is
    // the name the TEMPLATE is registered under.
    //
    // Rather than teach the walk about value params, ask the question the mangle
    // actually has to answer: would this name BE the template's? That cannot
    // over-trigger -- it fires only when the name genuinely aliases -- and it
    // covers any shape where the parameters fail to distinguish a specialization.
    // AN OPERATOR SPECIALIZATION CARRIES ITS SIDE TOO, or it registers under a name
    // the exact-match step does not ask for -- and a generic `!` is exactly the
    // case this distinction exists for.
    ISymbol paramsOnlyName =
        generic->isOperator()
            ? CallableRegistry::mangleOperatorName(name, generic->fixity, concreteSig)
            : CallableRegistry::mangleName(name, concreteSig);
    if (!needsTypeArgsPrefix) {
        auto* clash = callables.get(paramsOnlyName, genericModule);
        if (clash && clash->kind == CallableInfo::ImplKind::GENERIC) {
            needsTypeArgsPrefix = true;
        } else if (clash) {
            // ALIASING A SIBLING SPECIALIZATION, not the template. The test above asks only
            // whether the params-only name is still the TEMPLATE's, which is true for the
            // FIRST specialization and false ever after -- once `f<int, 4>(7)` has been
            // registered under `f@int`, the next call would find a FUNCTION there, decline
            // to prefix, and `existingCallable` below would hand back the N=4
            // specialization: `function<T, size_t N> f(T v) -> size_t { return N; }` would
            // answer one N for `f<int,4>(7)`, `f<int,16>(7)` and `f<int,64>(7)`. It needs a
            // value argument AND an inferrable parameter: with no parameters the signature
            // differs per specialization.
            //
            // Asking whether THIS generic already has a specialization under that name keeps
            // the params-only form canonical everywhere it still distinguishes (the comment
            // above explains why that matters: many lookup sites rebuild it with no typeArgs
            // in scope). It adds a name only where the existing one is already taken.
            bool clashIsOwnSpec = false;
            for (const auto& kv : generic->specializations) {
                if (kv.second != clash) continue;
                clashIsOwnSpec = true;
                if (kv.first != specKey) { needsTypeArgsPrefix = true; break; }
            }
            // A CONCRETE OVERLOAD of the same shape, not a specialization: it has its own
            // declaration (`declAst`, set for every top-level non-generic function), which a
            // bodyless import stub does not. Reusing it would queue the template's body onto
            // the overload -- `append<string>` taking over `append(string*, string)`.
            if (!clashIsOwnSpec && clash->declAst) needsTypeArgsPrefix = true;
            // A SIBLING THE EAGER CONSTRUCTOR DRAIN REGISTERED, which this generic's
            // `specializations` never records: `span<double>` named in a unit drains its
            // constructors, `span(span<double>) -> span<double>` among them, and the later
            // conversion to `span<const double>` was handed that one, returning `span<double>`.
            if (siblingHoldsName(clash, concreteSig)) needsTypeArgsPrefix = true;
        }
    }

    // `specKey`, not `concreteTypes`, so a VALUE argument reaches the name. It is
    // the type args plus one sentinel per bound value and is already built above
    // for the cache, so the two cannot encode a specialization's identity
    // differently. For a template with no value params the two vectors are equal.
    ISymbol mangledName =
        needsTypeArgsPrefix
            ? (generic->isOperator()
                   ? CallableRegistry::mangleOperatorName(name, generic->fixity,
                                                          specKey, concreteSig)
                   : CallableRegistry::mangleName(name, specKey, concreteSig))
            : paramsOnlyName;
    *typeArgsInName = needsTypeArgsPrefix;
    return mangledName;
}

CallableInfo* TypeChecker::registerSpecialization(
    CallableInfo* generic,
    const TypeInfo::Signature& concreteSig,
    const std::vector<TypeInfo::ConstPointer>& specKey,
    ISymbol mangledName,
    CallableInfo* existingCallable,
    Node* specializedAst) {

    ISymbol name = generic->name;
    ISymbol genericModule = generic->module;

    PMOD_LOG("finalizeSpecialization: '" << name.c_str()
             << "' mangled='" << mangledName.c_str()
             << "' module='" << (genericModule.empty() ? "(none)" : genericModule.c_str()) << "'");
    CallableInfo* specializedCallable;
    if (existingCallable) {
        // A bodyless stub was pre-registered from an imported module's
        // internalFunctions — a cross-module specialization (e.g. Array@int<3>
        // used only by that module's global init) whose body collectInternals
        // filtered out of the .pmod. Reuse the stub and fall through to
        // type-check + queue its body, instead of returning it unlinked.
        PMOD_LOG("finalizeSpecialization: REUSE existing '" << mangledName.c_str()
                 << "' declAst=" << (existingCallable->declAst ? 1 : 0)
                 << " isInline=" << existingCallable->isInline
                 << " hotOnly=" << existingCallable->inlineHotOnly
                 << " currentModule='" << currentModuleName_.c_str()
                 << "' inFunction='" << (currentFunction ? currentFunction->functionDecl.name.c_str() : "")
                 << "'");
        specializedCallable = existingCallable;
    } else if (generic->operatorFlag) {
        specializedCallable = callables.registerOperator(name, generic->fixity, concreteSig, genericModule, mangledName);
    } else {
        specializedCallable = callables.registerFunction(name, concreteSig, genericModule, mangledName);
    }
    specializedAst->functionDecl.mangledName = specializedCallable->mangledName;
    specializedCallable->instantiation = true;
    specializedCallable->noDiscard = specializedAst->functionDecl.noDiscard;
    specializedCallable->specializationArgs = specKey;
    // A private template's instance is as private as the template.
    specializedCallable->privateToModule = generic->privateToModule;
    generic->specializations[specKey] = specializedCallable;
    return specializedCallable;
}

void TypeChecker::checkSpecializedBody(
    CallableInfo* generic,
    CallableInfo* specializedCallable,
    TypeInfo::ConstPointer funcType,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings,
    Node* specializedAst) {

    ISymbol genericModule = generic->module;

    // Type-check the specialized function body. Save the full set of
    // contextual state — closure return type, inline depth markers,
    // run-expression return type — so a specialization triggered from
    // inside a closure / inline body / `#run` block doesn't bleed the
    // outer context into the inner body's type-checking.
    // The #run DEPTH is reset too, not just its return type. A specialization
    // instantiated while type-checking a `#run` block (e.g. the uset ctor
    // behind `#run { return <1,2,3>; }`) must validate its OWN returns
    // against its declared return type -- not have them counted as `#run`
    // returns (checkReturnStmt keys on runExprDepth_ > 0). Without this, a
    // helper like `_us_find -> size_t` with a `return 0` (int, coerces to
    // size_t under its declared type) would be flagged "Inconsistent return
    // types in #run block" whenever its returns aren't all literally the
    // same type.
    std::optional<BodyContextScope> bodyContext;
    bodyContext.emplace(*this, specializedAst);
    if (generic->isInline) insideInlineFunction_ = true;
    // TRANSPORTED. This body was written in the template's module and is being
    // checked HERE, at the site that instantiated it, with that site's locals
    // still on the scope stack -- which is why the injection below exists at
    // all. The barrier is the other half of the same thought: the body may see
    // what is handed to it, and nothing else.
    //
    // What it closes: an application local `int status = ...` would shadow the
    // `status` MODULE for every generic instantiated from that scope, so
    // `status.set_spans(s, text)` inside the template's module would become
    // UFCS on an int, an error naming a function the application never called.
    enterTransportedScope();
    CheckedAsModule asTemplateModule(*this, genericModule, &bindings, &generic->genericAst->functionDecl.typeParams);

    // Inject module globals the body relies on (e.g., ARRAY_MIN_CAP from
    // the array module). Without these, bodies that reference module-
    // internal constants fail to type-check in the caller's scope.
    for (const auto& [gname, gtype] : generic->dependencyGlobals) {
        declare(gname, gtype);
    }

    for (size_t i = 0; i < specializedAst->functionDecl.paramNames.size(); ++i) {
        auto paramType = funcType->fields.types[i + 1];
        declareParam(specializedAst->functionDecl.paramNames[i], paramType, false);
    }
    size_t errorsBefore = diag.numErrors();
    SourceLocation site = callables.types().instantiationSite;
    checkBlock(*specializedAst->functionDecl.body);
    checkReturnsOnAllPaths(*specializedAst->functionDecl.body, funcType->fields.types[0],
                           *specializedAst,
                           "function '" + std::string(specializedAst->functionDecl.name.c_str()) + "'");
    warnFlow(*specializedAst->functionDecl.body);
    noteInstantiation(diag, errorsBefore, *specializedAst, site);

    leaveScope();
    bodyContext.reset();

    // DIVERGENCE, per specialization: `_bounds_fail<T>` is generic, so the concrete body is
    // only available here. Same inference as the non-generic path.
    if (specializedAst && specializedAst->functionDecl.body &&
        alwaysDiverges(*specializedAst->functionDecl.body)) {
        specializedCallable->noReturn = true;
    }
    if (specializedAst) rejectUnconditionalRecursion(*specializedAst, specializedCallable);
    if (specializedAst && specializedAst->functionDecl.body)
        noteBorrowBody(specializedCallable, specializedAst);
}

void TypeChecker::chooseSpecializationInline(
    CallableInfo* generic,
    CallableInfo* specializedCallable,
    bool servedExpandable,
    bool servedVerdictInline,
    Node* specializedAst) {

    // Propagate inline flag from generic template — but check per-
    // specialization for return-alias risk. The generic-level isInline
    // says "the body shape is small enough to inline"; whether this
    // specific specialization is safe depends on its concrete return
    // type (clone<int> safe; clone<string> would alias data_ptr).
    // shouldAutoInline prints only from inside itself, so a specialization that never
    // reaches it prints nothing and "no line" reads the same as "evaluated and declined".
    // `facts` is hoisted out of the else-if init-statement so the trace can read it on
    // every path.
    InlineSizeFacts facts;
    // A specialization's body is never removable, whatever shouldAutoInline says for a
    // non-exported template: it is published to the spec store for every module. Treating it as
    // removable would hand the called-once SHRINK to this module's call-site census, so the same
    // specialization would compile differently depending on which module built it, and a
    // parallel compile would embed whichever builder won the race.
    auto stampSpecFacts = [&]() {
        facts.bodyRemovable = false;
        stampInlineFacts(*specializedCallable, facts);
    };
    stampSelfCost(*specializedCallable, specializedAst->functionDecl);
    if (specializedAst->functionDecl.body) measurePendingCallees(*specializedAst->functionDecl.body);
    const char* inlineArm = "out-of-line";
    if (servedExpandable) {
        // The builder's verdict, not a re-derivation (as recheckConcreteInline): only the
        // SIZE facts the callsite price reads are measured here, where the expansion happens.
        inlineArm = "served-verdict";
        shouldAutoInline(*specializedAst, true, false, /*alwaysMeasure=*/true, facts);
        if (servedVerdictInline)
            specializedCallable->isInline = true;
        else
            specializedCallable->inlineHotOnly = true;
        specializedCallable->declAst = specializedAst;
        stampSpecFacts();
    } else if (generic->isInline) {
        inlineArm = "generic-isInline";
        specializedCallable->isInline = true;
        specializedCallable->declAst = specializedAst;
        // Measured though the verdict is fixed: a caller's price expands it in place (see the
        // keyword `#inline` case in checkFunctionDecl).
        shouldAutoInline(*specializedAst, false, false, /*alwaysMeasure=*/true, facts);
        stampSpecFacts();
    } else if (!specializedCallable->isInline &&
               shouldAutoInline(*specializedAst, true, false, /*alwaysMeasure=*/false, facts)) {
        inlineArm = "auto";
        generic->isInline = true;  // propagate to future specializations
        specializedCallable->isInline = true;
        specializedCallable->declAst = specializedAst;
        stampSpecFacts();
    } else if (facts.hotOnly) {
        // Expandable at a HOT callsite only. `isInline` stays FALSE deliberately -- that
        // is what sends this spec to addPendingSpecialization below and gives it a real
        // out-of-line body for the cold callsites, which a hot-only function still needs.
        // `declAst` is required either way: canExpandInline cannot expand without it, and the
        // Node keeps its address across the unique_ptr move below.
        //
        // NOT propagated to `generic->isInline`: that flag means "every specialization
        // inlines everywhere", which is the opposite of a per-callsite decision. Each
        // specialization re-evaluates, as it already does for return-alias risk.
        inlineArm = "hot-only";
        specializedCallable->inlineHotOnly = true;
        specializedCallable->declAst = specializedAst;
        stampSpecFacts();
    } else if (specializedCallable->isInline) {
        // Served from an import: shouldAutoInline was never consulted, so this case would
        // otherwise look like a silent decline.
        inlineArm = "already-isInline";
    }
    INLINE_DEBUG_PRINT("[spec] '%s': arm=%s stmts=%d hotOnly=%d isInline=%d\n",
                       specializedCallable->name.c_str(), inlineArm,
                       facts.bodyStmts, facts.hotOnly ? 1 : 0,
                       specializedCallable->isInline ? 1 : 0);
}

void TypeChecker::queueSpecialization(CallableInfo* specializedCallable,
                                      ISymbol genericModule,
                                      std::unique_ptr<Node> specializedAst) {
    // Queue for IRGen compilation, or just keep the AST alive for inline
    // expansion. An inlinable spec is kept AST-only (never lowered as a
    // standalone callable): callers expand it at the call site instead of
    // CALLing a baked body, so a cross-module consumer inlines it locally
    // rather than binding the producer's baked spec.
    // An already-compiled spec (function != null, e.g. served from an import)
    // is also kept AST-only for lifetime. Out-of-line demand that genuinely
    // needs a body — an address-take, which cannot inline — is reconciled
    // after the check by reconcileAddressTakenSpecs(), which promotes
    // the AST-only spec back into the pending-compile queue.
    //
    // A CONSTRUCTOR is the exception under inline-lifecycle: it is reached by IRGen paths that
    // emit a plain CALL without asking the inliner (a struct literal, a conversion, a copy), so
    // an inlinable ctor spec still needs its out-of-line body, as a hot-only spec does. Its
    // `declAst` survives the move into the pending queue (the Node keeps its address).
    // A DESTRUCTOR under inline-drops likewise: a DROP without a template still calls it.
    static const bool inlineLifecycle = kInlineLifecycle.asBool();
    static const bool inlineDrops = kInlineDrops.asBool();
    const bool ctorNeedsBody = inlineLifecycle && specializedAst->functionDecl.type &&
        CallableRegistry::classifyAsCtor(specializedAst->functionDecl.name,
                                         specializedAst->functionDecl.type->fields.types);
    const bool dtorNeedsBody = inlineDrops && specializedAst->functionDecl.name == sym::KW_DESTRUCTOR;
    if (linkedFunction(specializedCallable) ||
        (specializedCallable->isInline && !ctorNeedsBody && !dtorNeedsBody)) {
        callables.ownAst(std::move(specializedAst));
    } else {
        callables.addPendingSpecialization(std::move(specializedAst), genericModule,
                                           ctorNeedsBody || dtorNeedsBody);
    }
}

// `generic`'s signature at `bindings`: what a specialization will be, known without one.
TypeInfo::Signature TypeChecker::specializedSignature(
    CallableInfo* generic, const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    TypeInfo::Signature sig;
    for (auto t : generic->signature)
        sig.push_back(types.substituteType(t, bindings, generic->module, &valueParamBindings_));
    return sig;
}

TypeChecker::BuiltSpecialization TypeChecker::buildSpecialization(
    CallableInfo* generic, const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {
    BuiltSpecialization built;
    callables.types().ensureGenericBody(generic->genericAst);   // an imported body decodes here
    built.signature = specializedSignature(generic, bindings);
    built.funcType = callables.types().registerFunctionPointer(built.signature);
    built.ast = buildSpecializedAst(generic, built.funcType, bindings);
    return built;
}

TypeChecker::OverloadMatch TypeChecker::finalizeSpecialization(
    CallableInfo* generic,
    const std::vector<TypeInfo::ConstPointer>& concreteTypes,
    const std::unordered_map<ISymbol, TypeInfo::ConstPointer>& bindings) {

    ISymbol genericModule = generic->module;
    auto* astTemplate = generic->genericAst;
    useTallyMarkUsed(UseTally::IMPORTED_AST, astTemplate);

    std::vector<TypeInfo::ConstPointer> specKey = specializationKey(astTemplate, concreteTypes);

    // Check specialization cache
    auto cacheIt = generic->specializations.find(specKey);
    if (cacheIt != generic->specializations.end()) {
        auto* specialized = cacheIt->second;
        return { specialized->returnType(), specialized };
    }

    BuiltSpecialization built = buildSpecialization(generic, bindings);
    const TypeInfo::Signature& concreteSig = built.signature;
    auto funcType = built.funcType;
    std::unique_ptr<Node> specializedAst = std::move(built.ast);

    bool typeArgsInName = false;
    ISymbol mangledName = specializationMangledName(generic, concreteTypes, concreteSig, specKey, &typeArgsInName);
    auto* existingCallable = callables.get(mangledName, genericModule);
    if (kLifecycleDebug)
        std::fprintf(stderr, "[LIFECYCLE] specialization %s in %s: %s\n", mangledName.c_str(), genericModule.c_str(),
                     existingCallable ? existingCallable->mangledName.c_str() : "(new)");
    // A body another module built arrives linked with its BUILDER's inline verdict. With
    // nothing to expand it is reused as is; an expandable one falls through to be checked
    // here, since expanding needs this consumer's checked AST, and keeps that verdict below.
    const Function* servedBody = linkedFunction(existingCallable);
    const bool servedExpandable = servedSpecializationAwaitingAst(existingCallable);
    if (servedBody && !servedExpandable) {
        // Already compiled/linked (e.g. an imported specialization whose body
        // the module did serialize) -- reuse, no recompile.
        generic->specializations[specKey] = existingCallable;
        existingCallable->typeArgsInName = typeArgsInName;
        return { concreteSig[0], existingCallable };
    }

    CallableInfo* specializedCallable =
        registerSpecialization(generic, concreteSig, specKey, mangledName, existingCallable,
                               specializedAst.get());
    specializedCallable->typeArgsInName = typeArgsInName;
    checkSpecializedBody(generic, specializedCallable, funcType, bindings, specializedAst.get());
    const bool servedVerdictInline = servedExpandable &&
        servedBody->inlineVerdict == Function::InlineVerdict::Inline;
    chooseSpecializationInline(generic, specializedCallable, servedExpandable,
                               servedVerdictInline, specializedAst.get());
    queueSpecialization(specializedCallable, genericModule, std::move(specializedAst));

    return { concreteSig[0], specializedCallable };
}
