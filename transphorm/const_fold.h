#pragma once
// ============================================================================
// const_fold.h -- THE integer constant folder for AST expressions.
//
// Used by code generation (static init, immediates), the type checker (the
// shift-count diagnostic) and the comptime evaluator (#if, #assert, buffer sizes),
// because separate folders drift, and here drift is a miscompile: a folder that takes
// `>>` as a logical shift and ignores casts bakes `const i64 X = -8 >> 1` as
// 9223372036854775804 and `const int Y = u8(300) + 1` as 301, where the program
// computes -4 and 45 (const_fold_selftest).
//
// This folder computes what the program would: every result is normalized to its
// node's integral type (width, sign), a cast truncates and sign- or zero-extends,
// `>>` / `/` / `%` / comparisons follow the operands' signedness, `&&` / `||`
// short-circuit, and a qualified operator (`a m.+ b`) is a module's overload, never
// arithmetic. What cannot be computed exactly -- a shift count outside [0, width),
// division by zero, INT64_MIN / -1, a non-integral cast -- is not a constant.
//
// Each caller's own leaves (a const global, a comptime define, #defined(...), a
// comptime intrinsic, #if string equality) arrive through `leaf`, which is asked
// about EVERY node before it is folded structurally, so a leaf form works at any
// depth of an expression.
// ============================================================================
#include <transphorm/type_info.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

struct Node;
class TypeRegistry;

// A caller's answer for one node: `handled` says the caller owns this node, and then
// `value` is its value (nullopt = owned but not a constant). Not handled = fold it
// structurally.
struct ConstLeaf {
    bool handled;
    std::optional<int64_t> value;
};
using ConstLeafFn = std::function<ConstLeaf(const Node&)>;

// The value of an integer or bool LITERAL node, parsed the way code generation parses
// it (one parser, so a compile-time value can never differ from the run-time one).
// Throws on a malformed or out-of-range literal, naming its location.
int64_t evalIntLiteral(const Node& literal, const TypeRegistry& types);

// The value of a floating-point LITERAL node, rounded to its type's width (a float literal's
// double is exact), parsed the way code generation parses it. A subnormal literal is its
// correctly rounded value; one too large for its type throws, naming its location.
double evalFpLiteral(const Node& literal);

// `v` as a value of integral type `t`: truncated to its width and sign- or
// zero-extended; bool is 0/1. A null or 64-bit type leaves it unchanged.
int64_t normalizeToType(int64_t v, TypeInfo::ConstPointer t, const TypeRegistry& types);

// The integer `expr` evaluates to at compile time, or nullopt. `leaf` may be empty.
std::optional<int64_t> foldConstInt(const Node& expr, const TypeRegistry& types,
                                    const ConstLeafFn& leaf);

// A caller's answer for one node of a floating-point fold, as ConstLeaf's.
struct ConstFpLeaf {
    bool handled;
    std::optional<double> value;
};
using ConstFpLeafFn = std::function<ConstFpLeaf(const Node&)>;

// The floating-point value `expr` evaluates to at compile time, or nullopt: a number literal
// (code generation's parse: stof for a float, stod for a double; an integer literal converted),
// unary minus or plus, + - * /, a cast to float or double of such or of an integer constant
// (foldConstInt's). Each result is rounded to its node's type, one operation at a time -- a
// float expression computes in float, as the program does. `leaf` as foldConstInt's.
std::optional<double> foldConstFp(const Node& expr, const TypeRegistry& types, const ConstFpLeafFn& leaf);

// A buffer literal `[c0, c1, ...]` (typed T<N> by the checker) whose T is a number type and
// whose elements are all compile-time constants, as the bytes of its T<N>: each element
// little-endian at its index, any trailing ones zero. True when `literal` is that shape,
// filling `image` when it is not null. Such a literal is read-only DATA where its consumer
// cannot write it (IRGen::genConvertSource), not a temporary built one store per element.
// When false, `why` (when not null) names the first condition the literal failed.
bool constBufferLiteralImage(const TypeRegistry& types, const Node& literal, std::vector<char>* image,
                             const char** why);

// A global initialized from such a literal by a converting constructor (`T[] g = [...]`): its
// init runs in its own module's __phorm_init, so the module writers carry no init AST for it --
// nothing an importer would do with one applies, and a 100,000-element literal was 3.5 MB of
// a pmod around 400 KB of data, re-type-checked on every import.
bool constBufferConversionInit(const TypeRegistry& types, TypeInfo::ConstPointer type, const Node* init);
