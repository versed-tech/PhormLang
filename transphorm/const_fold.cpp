#include <transphorm/const_fold.h>

#include <transphorm/ast.h>             // Node, NodeKind, exprInferredType
#include <transphorm/symbols.h>         // sym::OP_* / KW_TRUE
#include <transphorm/type_registry.h>   // TypeRegistry::isIntegral / isSigned / builtins

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

int64_t evalIntLiteral(const Node& node, const TypeRegistry& types) {
    const auto& lit = node.literal;
    // By its text, not by `t_bool` identity: an AST can carry another registry's
    // builtins (a cross-Runtime AST), and a pointer test would miss those.
    if (lit.value == sym::KW_TRUE) return 1;
    if (lit.value == sym::KW_FALSE) return 0;
    const char* text = lit.value.c_str();
    if (types.isSigned(lit.type)) {
        try {
            return std::stoll(text, nullptr, 0);
        } catch (const std::exception&) {
            // A large-but-u64-valid literal parses as its bit pattern; a genuine
            // out-of-u64 value errors WITH its location instead of an opaque throw.
            try {
                return static_cast<int64_t>(std::stoull(text, nullptr, 0));
            } catch (const std::exception&) {
                throw std::runtime_error("invalid or out-of-range integer literal '" +
                                         std::string(text) + "' at line " +
                                         std::to_string(node.line) + ":" +
                                         std::to_string(node.column));
            }
        }
    }
    return static_cast<int64_t>(std::stoull(text, nullptr, 0));
}

// The value of a floating-point literal's text, `end` after its last character. Rounded to float
// where `single`, and where it is written with an `f`, as in C: 0.1f is the float nearest 0.1 even
// where a double is expected. A hex literal's `f` is a digit.
static double fpLiteralValue(const char* text, bool single, const char** end) {
    char* stop = nullptr;
    double v = std::strtod(text, &stop);
    const bool hex = text[0] == '0' && (text[1] == 'x' || text[1] == 'X');
    const bool suffixed = !hex && stop != text && (*stop == 'f' || *stop == 'F');
    // From the text again, not from `v`: rounding twice can miss the nearest float.
    if (single || suffixed) v = static_cast<double>(std::strtof(text, &stop));
    *end = stop + (suffixed ? 1 : 0);
    return v;
}

double evalFpLiteral(const Node& node) {
    const char* text = node.literal.value.c_str();
    const bool single = node.literal.type && node.literal.type->size == 4;
    // strtod / strtof, not std::stod: glibc flags an underflow to a subnormal with ERANGE,
    // which std::stod throws on, though the rounded result is the literal's value.
    errno = 0;
    const char* end = nullptr;
    const double v = fpLiteralValue(text, single, &end);
    const std::string at = " at line " + std::to_string(node.line) + ":" + std::to_string(node.column);
    if (end == text) throw std::runtime_error("malformed floating-point literal '" + std::string(text) + "'" + at);
    if (errno == ERANGE && std::isinf(v))
        throw std::runtime_error("floating-point literal '" + std::string(text) + "' is too large for its type" + at);
    return v;
}

int64_t normalizeToType(int64_t v, TypeInfo::ConstPointer t, const TypeRegistry& types) {
    if (!t) return v;
    if (t == types.builtins().t_bool) return v != 0 ? 1 : 0;
    if (!types.isIntegral(t) || t->size == 0 || t->size >= 8) return v;
    const unsigned bits = static_cast<unsigned>(t->size) * 8;
    const uint64_t mask = (uint64_t(1) << bits) - 1;
    const uint64_t low = static_cast<uint64_t>(v) & mask;
    if (types.isSigned(t) && (low >> (bits - 1)) != 0) return static_cast<int64_t>(low | ~mask);
    return static_cast<int64_t>(low);
}

// An operand's type decides the signedness of `>>`, `/`, `%` and a comparison: the
// LEFT operand's when known, else the right's. Unknown on both sides is signed i64.
static TypeInfo::ConstPointer operandType(const Node& l, const Node& r, const TypeRegistry& types) {
    if (auto t = exprInferredType(l, types); t && types.isIntegral(t)) return t;
    if (auto t = exprInferredType(r, types); t && types.isIntegral(t)) return t;
    return nullptr;
}

static bool isUnsignedType(TypeInfo::ConstPointer t, const TypeRegistry& types) {
    return t && types.isIntegral(t) && !types.isSigned(t) && t != types.builtins().t_bool;
}

std::optional<int64_t> foldConstInt(const Node& expr, const TypeRegistry& types,
                                    const ConstLeafFn& leaf) {
    if (leaf) {
        ConstLeaf own = leaf(expr);
        if (own.handled) return own.value;
    }
    const TypeInfo::ConstPointer self = exprInferredType(expr, types);
    switch (expr.kind) {
    case NodeKind::LITERAL: {
        const auto t = expr.literal.type;
        const bool isBoolText = expr.literal.value == sym::KW_TRUE || expr.literal.value == sym::KW_FALSE;
        if (!isBoolText && !(t && types.isIntegral(t))) return std::nullopt;
        return evalIntLiteral(expr, types);
    }
    case NodeKind::CHAR_LITERAL: {
        if (expr.charLiteral.value.empty()) return std::nullopt;
        return normalizeToType(static_cast<unsigned char>(expr.charLiteral.value.c_str()[0]),
                               types.builtins().t_char, types);
    }
    case NodeKind::CAST_EXPR: {
        if (!expr.castExpr.operand) return std::nullopt;
        auto v = foldConstInt(*expr.castExpr.operand, types, leaf);
        if (!v) return std::nullopt;
        const auto target = expr.castExpr.targetType;
        // A pointer cast keeps the bits (`u8*(0)`); a floating-point target is not an
        // integer constant.
        if (target && target->isPointer()) return v;
        if (!target || !(types.isIntegral(target) || target == types.builtins().t_bool))
            return std::nullopt;
        return normalizeToType(*v, target, types);
    }
    case NodeKind::UNARY: {
        if (expr.unary.qualifier.qualified || !expr.unary.operand) return std::nullopt;
        auto v = foldConstInt(*expr.unary.operand, types, leaf);
        if (!v) return std::nullopt;
        const ISymbol op = expr.unary.lexeme;
        int64_t r;
        if (op == sym::OP_MINUS) {
            if (*v == INT64_MIN) return std::nullopt;
            r = -*v;
        } else if (op == sym::OP_PLUS) {
            r = *v;
        } else if (op == sym::OP_TILDE) {
            r = ~*v;
        } else if (op == sym::OP_NOT) {
            r = *v == 0 ? 1 : 0;
        } else {
            return std::nullopt;
        }
        return normalizeToType(r, self, types);
    }
    case NodeKind::BINARY: {
        if (expr.binary.qualifier.qualified || !expr.binary.left || !expr.binary.right)
            return std::nullopt;
        const ISymbol op = expr.binary.lexeme;
        // Short-circuit, so a right side that is never evaluated is never asked about
        // (the #if evaluator's strict-absence rule depends on that).
        if (op == sym::OP_AND || op == sym::OP_OR) {
            auto l = foldConstInt(*expr.binary.left, types, leaf);
            if (!l) return std::nullopt;
            if (op == sym::OP_AND && *l == 0) return 0;
            if (op == sym::OP_OR && *l != 0) return 1;
            auto r = foldConstInt(*expr.binary.right, types, leaf);
            if (!r) return std::nullopt;
            return *r != 0 ? 1 : 0;
        }
        auto l = foldConstInt(*expr.binary.left, types, leaf);
        if (!l) return std::nullopt;
        auto r = foldConstInt(*expr.binary.right, types, leaf);
        if (!r) return std::nullopt;
        const TypeInfo::ConstPointer opnd = operandType(*expr.binary.left, *expr.binary.right, types);
        const bool unsig = isUnsignedType(opnd, types);
        const uint64_t ul = static_cast<uint64_t>(*l), ur = static_cast<uint64_t>(*r);
        const int64_t width = (opnd && opnd->size) ? static_cast<int64_t>(opnd->size) * 8 : 64;
        int64_t v;
        if (op == sym::OP_PLUS)            v = static_cast<int64_t>(ul + ur);
        else if (op == sym::OP_MINUS)      v = static_cast<int64_t>(ul - ur);
        else if (op == sym::OP_STAR)       v = static_cast<int64_t>(ul * ur);
        else if (op == sym::OP_SLASH || op == sym::OP_PERCENT) {
            if (*r == 0) return std::nullopt;
            if (unsig) {
                v = static_cast<int64_t>(op == sym::OP_SLASH ? ul / ur : ul % ur);
            } else {
                if (*l == INT64_MIN && *r == -1) return std::nullopt;
                v = op == sym::OP_SLASH ? *l / *r : *l % *r;
            }
        }
        else if (op == sym::OP_AMPERSAND)  v = *l & *r;
        else if (op == sym::OP_PIPE)       v = *l | *r;
        else if (op == sym::OP_CARET)      v = *l ^ *r;
        else if (op == sym::OP_LSHIFT || op == sym::OP_RSHIFT) {
            if (*r < 0 || *r >= width) return std::nullopt;
            if (op == sym::OP_LSHIFT)      v = static_cast<int64_t>(ul << *r);
            else if (unsig)                v = static_cast<int64_t>(ul >> *r);
            else                           v = *l >> *r;
        }
        else if (op == sym::OP_EQ)         v = *l == *r;
        else if (op == sym::OP_NE)         v = *l != *r;
        else if (op == sym::OP_LT)         v = unsig ? ul <  ur : *l <  *r;
        else if (op == sym::OP_LE)         v = unsig ? ul <= ur : *l <= *r;
        else if (op == sym::OP_GT)         v = unsig ? ul >  ur : *l >  *r;
        else if (op == sym::OP_GE)         v = unsig ? ul >= ur : *l >= *r;
        else return std::nullopt;
        return normalizeToType(v, self, types);
    }
    default:
        return std::nullopt;
    }
}

// `v` rounded to the floating type `t` (a float, or a double unchanged).
static double roundToFp(double v, TypeInfo::ConstPointer t) {
    return t && t->size == 4 ? static_cast<double>(static_cast<float>(v)) : v;
}

// An operand of a floating-point fold: a floating constant, or an integer one converted as the
// program converts it (an unsigned 64-bit value as unsigned).
static std::optional<double> foldFpOperand(const Node& e, const TypeRegistry& types, const ConstFpLeafFn& leaf) {
    if (auto v = foldConstFp(e, types, leaf)) return v;
    const TypeInfo::ConstPointer t = exprInferredType(e, types);
    if (!t || !types.isIntegral(t)) return std::nullopt;
    auto i = foldConstInt(e, types, ConstLeafFn{});
    if (!i) return std::nullopt;
    return isUnsignedType(t, types) ? static_cast<double>(static_cast<uint64_t>(*i)) : static_cast<double>(*i);
}

std::optional<double> foldConstFp(const Node& expr, const TypeRegistry& types, const ConstFpLeafFn& leaf) {
    if (leaf) {
        ConstFpLeaf own = leaf(expr);
        if (own.handled) return own.value;
    }
    const TypeInfo::ConstPointer self = exprInferredType(expr, types);
    switch (expr.kind) {
    case NodeKind::LITERAL: {
        const auto t = expr.literal.type;
        if (!t || !types.isFloatingPoint(t)) return std::nullopt;
        return evalFpLiteral(expr);
    }
    case NodeKind::CAST_EXPR: {
        const auto target = expr.castExpr.targetType;
        if (!expr.castExpr.operand || !target || !types.isFloatingPoint(target)) return std::nullopt;
        auto v = foldFpOperand(*expr.castExpr.operand, types, leaf);
        if (!v) return std::nullopt;
        return roundToFp(*v, target);
    }
    case NodeKind::UNARY: {
        if (expr.unary.qualifier.qualified || !expr.unary.operand || expr.unary.postfix) return std::nullopt;
        if (!self || !types.isFloatingPoint(self)) return std::nullopt;
        auto v = foldFpOperand(*expr.unary.operand, types, leaf);
        if (!v) return std::nullopt;
        if (expr.unary.lexeme == sym::OP_MINUS) return roundToFp(-*v, self);
        if (expr.unary.lexeme == sym::OP_PLUS) return roundToFp(*v, self);
        return std::nullopt;
    }
    case NodeKind::BINARY: {
        if (expr.binary.qualifier.qualified || !expr.binary.left || !expr.binary.right) return std::nullopt;
        if (!self || !types.isFloatingPoint(self)) return std::nullopt;
        const ISymbol op = expr.binary.lexeme;
        if (op != sym::OP_PLUS && op != sym::OP_MINUS && op != sym::OP_STAR && op != sym::OP_SLASH) return std::nullopt;
        auto l = foldFpOperand(*expr.binary.left, types, leaf);
        if (!l) return std::nullopt;
        auto r = foldFpOperand(*expr.binary.right, types, leaf);
        if (!r) return std::nullopt;
        if (self->size == 4) {
            const float a = static_cast<float>(*l), b = static_cast<float>(*r);
            const float v = op == sym::OP_PLUS ? a + b : op == sym::OP_MINUS ? a - b : op == sym::OP_STAR ? a * b : a / b;
            return static_cast<double>(v);
        }
        return op == sym::OP_PLUS ? *l + *r : op == sym::OP_MINUS ? *l - *r : op == sym::OP_STAR ? *l * *r : *l / *r;
    }
    default:
        return std::nullopt;
    }
}

// The value of a constant FLOATING element of an array literal: a number literal, or one
// negated, rounded to float where the elements are (`single`). Nullopt for anything else.
static std::optional<double> constFloatElement(const Node& e, bool single) {
    const Node* lit = &e;
    bool neg = false;
    if (e.kind == NodeKind::UNARY && e.unary.lexeme == sym::OP_MINUS && !e.unary.postfix) {
        lit = e.unary.operand.get();
        neg = true;
    }
    if (!lit || lit->kind != NodeKind::LITERAL) return std::nullopt;
    const char* s = lit->literal.value.c_str();
    const char* end = nullptr;
    // An infinity is a literal too large for its type, which evalFpLiteral reports.
    const double v = fpLiteralValue(s, single, &end);
    if (end == s || *end != '\0' || std::isinf(v)) return std::nullopt;
    return neg ? -v : v;
}

bool constBufferLiteralImage(const TypeRegistry& types, const Node& literal, std::vector<char>* image,
                             const char** why) {
    auto refuse = [&](const char* reason) {
        if (why) *why = reason;
        return false;
    };
    if (literal.kind != NodeKind::BUFFER_LITERAL) return refuse("not a buffer literal");
    if (!literal.bufferLiteral.inferredType) return refuse("the literal has no inferred type");
    TypeInfo::ConstPointer buf = literal.bufferLiteral.inferredType->unwrap();
    if (!buf->isBuffer() || !buf->base) return refuse("its inferred type is not a buffer");
    TypeInfo::ConstPointer elem = buf->base->unwrap();
    const bool isFloat = types.isFloatingPoint(elem);
    if (!isFloat && !types.isIntegral(elem)) return refuse("its element type is not a number type");
    const size_t esz = elem->size;
    if (esz != 1 && esz != 2 && esz != 4 && esz != 8) return refuse("its element size is not 1, 2, 4 or 8");
    const auto& elems = literal.bufferLiteral.elements;
    const size_t n = elems.size();
    if (n == 0) return refuse("it has no elements");
    if (n > buf->elementCount()) return refuse("it has more elements than its buffer type");
    std::vector<char> scratch;
    std::vector<char>& out = image ? *image : scratch;
    out.assign(buf->size, 0);
    for (size_t i = 0; i < n; ++i) {
        if (!elems[i]) return refuse("an element is missing");
        char* dst = out.data() + i * esz;
        if (isFloat) {
            std::optional<double> v = constFloatElement(*elems[i], esz == 4);
            if (!v) return refuse("an element is not a floating-point constant");
            if (esz == 4) { float f = static_cast<float>(*v); std::memcpy(dst, &f, 4); }
            else std::memcpy(dst, &*v, 8);
        } else {
            std::optional<int64_t> v = foldConstInt(*elems[i], types, ConstLeafFn());
            if (!v) return refuse("an element is not an integer constant");
            std::memcpy(dst, &*v, esz);   // little-endian: the low `esz` bytes
        }
    }
    return true;
}
