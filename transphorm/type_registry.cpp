#include <transphorm/type_registry.h>

#include <platphorm/flat_map.h>

#include <transphorm/ast.h>               // For Node (GenericTypeTemplate AST storage)
#include <transphorm/builtin_enums.h>     // For X-macro enum definitions
#include <transphorm/callable_registry.h>  // For intrinsic registration callbacks
#include <transphorm/compile_context.h>
#include <transphorm/comptime_arena.h> // astHash -- content key for an expression-sized buffer
#include <transphorm/comptime_cond.h>  // ComptimeCondEval::foldConstant -- the buffer-length folder
#include <transphorm/ir_core.h>        // CompileContext::visibleModules -- the folder's name scope
#include <transphorm/memory_layout.h>  // For layout constants
#include <transphorm/module_format.h>     // FIRST_CUSTOM_TYPE, BuiltinTypeId
#include <transphorm/phorm_flags.h>    // kEnumNaturalAlign
#include <transphorm/registry_debug.h> // For TYPES_LOG
#include <transphorm/Strng.h>          // For sizeof(Strng)
#include <transphorm/use_tally.h>         // import-use: mark instantiated generic type templates

#include <algorithm>
#include <cstring>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

void throwImageTripwire(const char* accessor) {
    std::fprintf(stderr, "[image-tripwire] %s read after the run's ProgramImage took over\n", accessor);
    std::fflush(stderr);
    throw std::runtime_error(std::string(accessor) + " read after the run's ProgramImage took over");
}

std::string quotedModuleList(const std::vector<ISymbol>& modules) {
    std::string out;
    for (ISymbol mod : modules) {
        out += " '";
        out += mod.empty() ? "(local)" : mod.c_str();
        out += "'";
    }
    return out;
}

TypeInfo::ConstPointer TypeRegistry::getById(uint32_t id) const {
    if (quarantined_) throwImageTripwire("TypeRegistry::getById");
    if (id < byId_.size()) {
        return byId_[id];
    }
    return nullptr;
}


TypeInfo* TypeRegistry::findInterned(ISymbol name, ISymbol module) {
    auto it = typeMap_.find(name);
    if (it == typeMap_.end()) return nullptr;
    auto mit = it->second.find(module);
    return mit == it->second.end() ? nullptr : &mit->second;
}

std::pair<TypeInfo*, bool> TypeRegistry::internNew(ISymbol name, ISymbol module, TypeInfo&& type) {
    auto [it, inserted] = typeMap_[name].try_emplace(module, std::move(type));
    if (inserted) {
        it->second.typeId = nextTypeId_++;
        registerById(&it->second);
    }
    return {&it->second, inserted};
}

TypeInfo TypeRegistry::bufferOf(ISymbol key, TypeInfo::ConstPointer elemType, size_t size) {
    TypeInfo buf = TypeInfo::create(TypeInfo::Kind::BUFFER);
    buf.name = key;
    buf.module = elemType->module;
    buf.base = elemType;
    buf.size = size;
    buf.alignment = elemType->alignment;
    buf.flags = traitBit(ISYM("ITERABLE")) | traitBit(ISYM("INDEXABLE"));
    return buf;
}

std::pair<TypeInfo*, bool> TypeRegistry::internBuffer(TypeInfo&& buffer) {
    TypeInfo::ConstPointer elemType = buffer.base;
    const ISymbol key = buffer.name, mod = buffer.module;
    auto [t, inserted] = internNew(key, mod, std::move(buffer));
    if (inserted) {
        // Pointer-based iteration (T<N> -> T*), and T::element_type for generic code.
        t->iteratorType = registerPointer(elemType);
        t->typeAliases.emplace_back(ISYM("element_type"), elemType);
    }
    return {t, inserted};
}

void TypeRegistry::registerById(TypeInfo::ConstPointer type) {
    if (!type || type->typeId == 0) return;
    type->owner = this;
    uint32_t id = type->typeId;
    if (id >= byId_.size()) {
        byId_.resize(id + 1, nullptr);
    }
    byId_[id] = type;
}

TypeInfo::ConstPointer TypeRegistry::numericLiteralType(std::string_view lexeme) const {
    // A hex literal's `E`/`e` is a digit, not an exponent.
    const bool hex = lexeme.size() >= 2 && lexeme[0] == '0' && (lexeme[1] == 'x' || lexeme[1] == 'X');
    if (!hex && lexeme.find_first_of(".eE") != std::string_view::npos)
        return lexeme.back() == 'f' || lexeme.back() == 'F' ? builtins_.t_float : builtins_.t_double;
    const std::string text(lexeme);
    errno = 0;
    const unsigned long long v = strtoull(text.c_str(), nullptr, 0);
    if (errno == ERANGE) return nullptr;
    if (v <= 0x7FFFFFFFULL) return builtins_.t_int;
    if (v <= 0x7FFFFFFFFFFFFFFFULL) return builtins_.t_i64;
    return builtins_.t_u64;
}

bool TypeRegistry::canImplicitlyWiden(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const {
    if (from == to) return true;
    if (!from || !to) return false;

    // Same family: size must not decrease
    if (isIntegral(from) && isIntegral(to)) {
        return from->size <= to->size;
    }
    if (isFloatingPoint(from) && isFloatingPoint(to)) {
        return from->size <= to->size;
    }

    // Cross-family: int to float (allowed, may lose precision)
    if (isIntegral(from) && isFloatingPoint(to)) {
        return true;
    }

    return false;
}

bool TypeRegistry::dropsUnsignedRange(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const {
    if (!from || !to || !isIntegral(from) || !isIntegral(to)) return false;
    return !isSigned(from) && isSigned(to) && to->unwrap()->size <= from->unwrap()->size;
}

// See the header. Deliberately small: it answers only "would a deref get there", and each
// caller adds what it needs -- `compatibilityBase` adds the deref's own cost of 2, and
// `applyAutoDeref` emits the load.
// Into a POINTER it is a pointer to a pointer's (a for-each binder over pointer elements, a
// `const char**` over a `char*` buffer, read as its element): never into the generic u8* /
// void*, which takes the pointer itself, and the pointee bound by the pointer rules alone
// (compatibilityBase), adding const and never dropping it. Without it such a binder reached
// `to_string(const char*)` only through a pointee comparison tied with `to_string(u8*)`, and
// printed its address (2026-11-14).
int TypeRegistry::derefCost(TypeInfo::ConstPointer actual,
                            TypeInfo::ConstPointer expected) const {
    if (!actual || !expected || !actual->isPointer()) return -1;
    TypeInfo::ConstPointer pointee = actual->pointee();
    if (!pointee) return -1;
    if (expected->isPointer()) {
        if (!pointee->unwrap()->isPointer() || isGenericPointer(expected)) return -1;
        // Nor from a `u8**` into a pointer to a u8* that adds const (`operator []`'s `const T*`
        // over an Array<u8*>): that is the pointer itself. The u8* it points at converts to any
        // pointer, this one included, so the rule below would read it.
        if (isGenericPointer(pointee) && isGenericPointer(expected->base)) return -1;
        return compatibilityBase(pointee, expected);
    }
    return compatibility(pointee, expected);
}

// See the header. DELIBERATELY NARROW: derefCost admits a deref wherever the pointee converts
// at all, through a converting constructor included, and following it that far in place would
// change which conversion a call resolves to. Widening one integer to another needs no
// conversion beyond the load's own sign/zero extension, so it is the one conversion completed
// in place; the target must be a register width.
bool TypeRegistry::derefLoadsInPlace(TypeInfo::ConstPointer actual,
                                     TypeInfo::ConstPointer expected) const {
    if (!actual || !expected || !actual->isPointer()) return false;
    // A u8* or void*, const or not, takes the pointer itself (`u8** -> const u8*` is a pointer
    // cast, not a deref), as derefCost has it: read through here, memmove's source in an
    // Array<u8*>'s erase was the element and not its slot.
    if (isGenericPointer(expected)) return false;
    if (actual->pointsTo(expected)) return true;
    TypeInfo::ConstPointer pointee = actual->pointee();
    if (!pointee || derefCost(actual, expected) < 0) return false;
    if (expected->isPointer()) return true;
    return expected->size <= 8 && isIntegral(pointee) && isIntegral(expected);
}

bool TypeRegistry::isGenericPointer(TypeInfo::ConstPointer t) const {
    if (!t) return false;
    t = t->unwrap();
    if (!t->isPointer() || !t->base) return false;
    const TypeInfo::ConstPointer b = t->base->unwrap();
    return b->name == sym::TYPE_U8 || b->name == sym::TYPE_VOID;
}

bool TypeRegistry::hasScalarZero(TypeInfo::ConstPointer type) const {
    if (!type) return false;
    if (type->isConst()) return hasScalarZero(type->base);
    return isNumeric(type) || type == builtins().t_bool || type == builtins().t_char
        || type->isPointer() || (type->isEnum() && !type->hasPayload());
}

bool TypeRegistry::isBitCast(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const {
    if (!from || !to) return false;
    from = from->unwrap();
    to = to->unwrap();
    if (from->isPointer()) return isIntegral(to) && to->size == 8;
    if (from->size != to->size || (from->size != 4 && from->size != 8)) return false;
    return (isFloatingPoint(from) && isIntegral(to)) || (isIntegral(from) && isFloatingPoint(to));
}

bool TypeRegistry::isPlainData(TypeInfo::ConstPointer type) const {
    if (!type) return false;
    if (type->isConst()) return isPlainData(type->base);
    if (isNumeric(type) || type == builtins().t_bool || type == builtins().t_char) return true;
    if (type->isEnum()) return !type->hasPayload();
    if (type->isBuffer()) return isPlainData(type->base);
    if (!type->isStruct() || needsCleanup(type)) return false;
    for (TypeInfo::ConstPointer f : type->fields.types)
        if (!isPlainData(f)) return false;
    return true;
}

bool TypeRegistry::isCompatibleWith(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const {
    if (!actual || !expected) return false;
    return compatibility(actual, expected) >= 0;
}

int TypeRegistry::compatibility(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const {
    // Full check = base conversions + top-level converting-ctor lift.
    // Split : callable_registry.cpp:findConstructor's
    // narrow overload-resolution fallback uses `compatibilityBase`
    // directly to avoid re-entering findConstructor through the ctor-
    // lift branch. Every other caller wants the full search.
    int base = compatibilityBase(actual, expected);
    if (base >= 0 && base < kDerefTier) return base;
    // Converting constructor : `expected` has a constructor that
    // accepts `actual`. More expensive than auto-ref since it
    // constructs a new object.
    if (actual && expected && hasConstructor(expected) && callables_) {
        // A `T*` reaching a `T&&` would go through T's own copy constructor, as if a temporary
        // were built. None is: the call passes the pointer's object, and the move empties the
        // caller's. A `T&&` takes a temporary or `move()`; a pointer to T is neither.
        if (expected->isRvalueRef() && actual->isPointer() && actual->pointee() && expected->base &&
            actual->pointee()->unwrap() == expected->base->unwrap())
            return base;
        if (const CallableInfo* ctor = callables_->findConstructor(expected, {actual})) {
            const int lift = convertingCtorCost(actual, ctor);
            if (base < 0) return lift;
            // The base route dereferences. A constructor taking `actual` as it is (`Small(char*)`
            // beside `Small(int)`, which a `char*` reaches only through its `char`) is the one
            // resolution runs, so it is the price. Not a `T*` into a `T`: that is the pointee
            // copied, a dereference however it is built.
            const bool pointeeCopy = actual->isPointer() && actual->pointee() &&
                actual->pointee()->unwrap() == expected->unwrap();
            if (lift < kDerefTier && !pointeeCopy) return lift;
        }
    }
    return base;
}

int TypeRegistry::convertingCtorCost(TypeInfo::ConstPointer actual, const CallableInfo* ctor) const {
    if (ctor->signature.size() < 2) throw std::logic_error("convertingCtorCost: a converting constructor without a parameter");
    const int bind = compatibilityBase(actual, ctor->signature[1]);
    return 5 + (bind > 0 ? bind : 0);
}

int TypeRegistry::pointeeCompatibility(TypeInfo::ConstPointer actual,
                                       TypeInfo::ConstPointer expected) const {
    // `const R**` into `const R* const*` strips the pointees' const to compare `R` with
    // `const R*`: the consts sit at different depths, and compatibilityBase would take the
    // value-to-pointer auto-ref. The conversion then ranked as a dereference, and the argument
    // was loaded once too often (a const container of pointers' `[]`, 2026-11-18).
    if (actual->unwrap()->isPointer() != expected->unwrap()->isPointer()) return -1;
    return compatibilityBase(actual, expected);
}

int TypeRegistry::compatibilityBase(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const {
    // Exact match
    if (actual == expected) return 0;

    // Handle void sentinel for no-args
    assert(actual && "Type must not be nullptr — use t_void for void semantics");
    assert(expected && "Type must not be nullptr — use t_void for void semantics");
    bool actualIsVoid = actual->name == sym::TYPE_VOID;
    bool expectedIsVoid = expected->name == sym::TYPE_VOID;
    if (actualIsVoid && expectedIsVoid) return 0;
    if (actualIsVoid || expectedIsVoid) return -1;

    // Const correctness. This handles TOP-LEVEL const on a VALUE; pointer/
    // reference const is enforced in the pointer arm below. Const is shallow, as in C
    // and C++: a top-level `const T` value copies into a `T`, unless a copy constructor
    // on the way refuses a const source (copyMayDropConst, C++'s `T(T&)`). A const
    // POINTER value (`T* const`, a field read through a const struct) copies into a `T*`.
    // NOT transparent for AUTO-REF: a const value bound by address to a `T*` hands the
    // callee write access to it, so only a `const T*` pointee may take it.
    if (actual->isConst() && !expected->isConst()) {
        if (expected->isPointer() && actual->base && !actual->base->isPointer() &&
            !(expected->base && expected->base->isConst()))
            return -1;
        if (!expected->isPointer() && actual->base && !copyMayDropConst(actual->base))
            return -1;
        return compatibility(actual->base, expected);
    }
    // The same at a BUFFER's elements, where a const buffer's const lives (registerConst folds
    // it there, as C does): a buffer of `const T` copies into one of `T`, elementwise, unless
    // T's copy constructor refuses a const source. Without it `u8<256> t = TABLE;` from a
    // `const` table, and Array<int<2>>'s `push` storing its `const T val`, would be refused.
    if (expected->addsOnlyElementConst(actual))
        return copyMayDropConst(expected->base) ? 1 : -1;
    if (expected->isConst() && !actual->isConst()) {
        // A pointer AUTO-DEREFFED into a const value passes its pointee, and a pointee that
        // is const already adds nothing: `const omap*` into `const omap` is the deref alone.
        // Charged the +1 below, it would cost more than dropping the const into `omap`.
        TypeInfo::ConstPointer pointee = actual->isPointer() ? actual->unwrap()->base : nullptr;
        if (pointee && pointee->isConst() && !expected->base->isPointer()) {
            int baseCost = compatibility(pointee, expected);
            return baseCost >= 0 ? kDerefTier + 2 + baseCost : -1;
        }
        // Passing non-const to a const parameter is an EXACT match, as C++ ranks the
        // qualification adjustment. At cost 1 every const-correct reader would lose to a
        // generic matching its mutable argument exactly: `append<T>(string*, T)` would beat
        // `append(string*, const string)` for a string and call itself. Which of a
        // const/mutable pair a mutable argument takes is the overload tie-break's
        // (constMatchCount), not a cost.
        return compatibility(actual, expected->base);
    }
    if (actual->isConst() && expected->isConst()) {
        // Both const - compare base types
        return compatibility(actual->base, expected->base);
    }

    // Pointer to pointer: check base types
    if (actual->isPointer() && expected->isPointer()) {
        // A pointer to a pointer auto-derefs into its pointee's pointer type, in the deref tier as
        // a T* into a T below (derefCost, the emitter's test too): ahead of the generic u8*, which
        // derefCost never derefs into.
        if (const int d = derefCost(actual, expected); d >= 0) return kDerefTier + 2 + d;
        // u8* and void* act as generic pointers - compatible with any T*.
        // Costs:
        //   void* ↔ u8*           : 1 (both generic, equivalent)
        //   generic ↔ specific T* : kDerefTier + 4 (loses or fabricates type info)
        // The generic↔specific cost is intentionally above auto-deref (kDerefTier + 2),
        // and above an auto-deref that adds const (+ 1), so that for an actual T*, an
        // overload taking T (via auto-deref) beats one taking u8* — e.g. `print(\`{p}\`)`
        // for `string* p` picks `to_string(string)` (deref + format) over `to_string(u8*)`
        // (raw hex), and a `char**` binder over a buffer of string literals (char*) picks
        // `to_string(const char*)`: at + 3 the two tied and u8* won (2026-11-14).
        // Generic conversion is what u code reaches for when it
        // really wants a void*-style escape hatch; user-facing calls that
        // happen to also accept u8* shouldn't silently win the overload.
        // Const through a pointer is the REAL borrow contract: you may add const
        // (T* -> const T*) but never remove it (const T* -/-> T*), else a
        // read-only borrow could be mutated. Enforce it explicitly here -- the
        // top-level value-const rule below is deliberately transparent (a const
        // *value* copies freely), so it can't do this pointee check for us.
        // BEFORE the generic-pointer arm, which a `const T*` reached a mutable `u8*`
        // through (C++ refuses `const T*` -> `void*` the same way); a `const u8*`
        // parameter is the generic that takes it.
        // A buffer pointee is read-only when its ELEMENTS are, where a const buffer's const lives
        // (registerConst): reading its own const alone would let a `const int<4>*` reach an `int<4>*`
        // through the elementwise copy rule above, which is for values, never pointees.
        auto readOnly = [](TypeInfo::ConstPointer t) {
            while (t && t->isBuffer() && !t->isConst()) t = t->base;
            return t && t->isConst();
        };
        if (readOnly(actual->base) && expected->base && !readOnly(expected->base)) {
            return -1;
        }
        bool actualGeneric = isGenericPointer(actual);
        bool expectedGeneric = isGenericPointer(expected);
        if (actualGeneric && expectedGeneric) return 1;  // u8* ↔ void*
        if (actualGeneric || expectedGeneric) return kDerefTier + 4;  // generic ↔ specific T*
        // Pointees convert by identity / const / generic ONLY -- never via a
        // value-level converting constructor. Route the pointee check through
        // compatibilityBase (not the full compatibility, which does the
        // top-level ctor lift): a `string*` is not a `string_view*` just
        // because `string_view(string)` exists. Allowing that reinterprets one
        // layout as another through the pointer -- e.g. binding `&string out`
        // to a `umap<_,string_view>`'s `string_view* out` in try_get, which
        // then writes a string_view's {ptr,len} over the string, corrupting it.
        // ADDING const to the POINTEE costs 1, though a parameter's own top-level const is
        // free (the value arm above): an exact `T*` beats `const T*`. Free here, `out +@ n` on
        // a `char*` would tie the `const char*` form of `+@` and could take it, making
        // `*(out +@ n) = c` a write through a const pointer. The 1 only orders CONCRETE
        // overloads: the overload ranking (overloadCandidateBefore in type_checker.cpp) takes it
        // out of the cost and places it after concrete-over-generic, or every literal (a
        // `char*`) would pass a concrete `const char*` overload over for a generic.
        if (expected->base->isConst() && !actual->base->isConst()) {
            int c = pointeeCompatibility(actual->base, expected->base->base);
            return c >= 0 ? 1 + c : -1;
        }
        // Both pointees const: compared without it, here and not by the value arm above,
        // which recurses through the full compatibility and its constructor lift. That
        // would make a `const string*` a `const string_view*`.
        if (actual->base->isConst() && expected->base->isConst()) {
            return pointeeCompatibility(actual->base->base, expected->base->base);
        }
        return pointeeCompatibility(actual->base, expected->base);
    }

    // Rvalue ref matching: T&& → T&& (exact on base)
    if (actual->isRvalueRef() && expected->isRvalueRef()) {
        return compatibility(actual->base, expected->base);
    }
    // Rvalue ref decay: T&& → T (cost 1, callee gets borrowed copy). An incompatible
    // base must stay incompatible: `1 + -1` would score every overload the referent cannot
    // convert to as an EXACT match, so `len(move(s))` would tie every buffer `len`.
    if (actual->isRvalueRef() && !expected->isRvalueRef() && !expected->isPointer()) {
        int baseCost = compatibility(actual->base, expected);
        return baseCost >= 0 ? 1 + baseCost : -1;
    }
    // Rvalue ref to pointer: T&& → T* (auto-ref, cost 3)
    if (actual->isRvalueRef() && expected->isPointer()) {
        int baseCost = compatibility(actual->base, expected->base);
        return baseCost >= 0 ? 3 + baseCost : -1;
    }
    // Value to rvalue ref: T → T&& is incompatible (must use move()), except for a POD: nothing
    // is given up by passing one, so any POD value binds its T&& (movesByCopy).
    // Asked here, at the use, because a type's cleanup is only known once declarations are
    // complete. One more than binding T, so a by-value overload beside a T&& one (`push`'s
    // pair) still wins for a POD rather than tying.
    if (!actual->isRvalueRef() && expected->isRvalueRef()) {
        if (expected->base && !expected->base->containsTypeParam() && movesByCopy(expected->base)) {
            const int c = compatibility(actual, expected->base);
            return c >= 0 ? 1 + c : -1;
        }
        return -1;
    }

    // Buffer element compatibility (e.g., char*<N> -> string<N>): a buffer
    // literal of convertible elements binds an expected buffer type (drives the
    // per-element converting ctor, e.g. `Array<string>(<"a","bb">)`). Same
    // count + same element-size class
    // required: only allow when the conversion is an exact element type
    // (cost 0) or a converting-constructor (the literal-coercion case);
    // do NOT let arbitrary buffer types alias (that mis-scores overloads
    // and can select a ctor whose memcpy reads a mismatched layout).
    if (actual->isBuffer() && expected->isBuffer()
        && actual->elementCount() == expected->elementCount()
        && actual->base && expected->base) {
        if (actual->base == expected->base) return 0;
        // Const added to the elements is const added, C++'s qualification conversion through
        // an array (`int (*)[4]` -> `const int (*)[4]`): the elements are inline, so
        // `const int<4>` and `int<4> const` are the same read-only bytes. Never removed:
        // `const int` elements reaching `int` ones fall through to the refusal below.
        if (actual->addsOnlyElementConst(expected)) return 1;
        // Only via a real converting constructor on the element type.
        if (hasConstructor(expected->base) && callables_
            && callables_->findConstructor(expected->base, {actual->base}))
            return 5;
        return -1;
    }

    // Auto-deref: actual is pointer to what expected wants. Unwrap const on
    // the pointee -- dereferencing a `const T*` yields a `const T` VALUE, and
    // copying that into a by-value `T` is safe (the const-strip aliasing
    // concern only applies to pointer->pointer, handled by the arm above). This
    // is what makes a `for c : const v` container binder (a `const T*`) usable
    // as `T` in value contexts.
    // The pointee is scored WITH its const, which the value rule just above then strips
    // for a `T`: through `pointee()` (const already gone) a `const omap*` would reach
    // `begin(const omap)` as an ADDED const, costlier than `begin(omap)`, and the mutable
    // overload would win.
    // In the deref tier: a string literal reached an `int` this way (its first char,
    // widened), and tied the converting constructor to `string` (kDerefTier).
    if (actual->isPointer() && !expected->isPointer()) {
        int baseCost = compatibility(actual->unwrap()->base, expected);
        if (baseCost >= 0) return kDerefTier + 2 + baseCost;
        // Fall through to check converting constructor (e.g. char* -> string)
    }

    // Closure -> u8* (closures are pointer-sized handles, castable to generic pointer)
    if (actual->isClosure() && expected->isPointer() &&
        expected->base && expected->base->name == sym::TYPE_U8) {
        return 2;  // Same cost as generic pointer conversion
    }

    // Auto-ref: actual is value, expected is pointer to that value (cost 3)
    // Only for non-primitive types (structs, enums) — never for numeric/bool/char
    // to avoid spurious matches with pointer operator overloads.
    // Lvalue check is enforced at the call site, not here.
    if (!actual->isPointer() && expected->isPointer()
        && !isNumeric(actual) && actual->name != sym::TYPE_BOOL && actual->name != sym::TYPE_CHAR) {
        int baseCost = compatibility(actual, expected->base);
        return baseCost >= 0 ? 3 + baseCost : -1;
    }

    // (The converting-constructor lift lives in the wrapper `compatibility()`.
    // Keeping `compatibilityBase` free of the direct findConstructor call
    // at THIS level is what makes it safe for callable_registry.cpp's
    // findConstructor fallback to call. Internal recursion in this
    // function still routes back through `compatibility` -- see the
    // callable branch and the various T-stripping recursions above --
    // so const-drop / pointer-strip / auto-deref etc. still pick up the
    // ctor lift on the reduced type. Recursion depth is bounded by
    // type-tree depth.)

    // Numeric widening
    if (isNumeric(actual) && isNumeric(expected)) {
        if (!canImplicitlyWiden(actual, expected)) return -1;
        // Crossing families (int -> floating) costs most, and ranks the WIDER floating type
        // first: what an integer keeps is precision, so double beats float (sqrt(3) is the
        // double sqrt). Ranked by growth, float won.
        if (isIntegral(actual) && isFloatingPoint(expected)) {
            return 100 + (8 - static_cast<int>(expected->size));
        }
        return static_cast<int>(expected->size) - static_cast<int>(actual->size) + 1;
    }

    // Function pointer / lambda / closure compatibility: match return type and param types.
    // A function_ptr and a lambda are both a funcId, so either stands for the other. A closure
    // is a heap handle carrying its environment, and its target takes that environment first:
    // nothing converts a funcId into one or back, so the two sides of that line never mix.
    if (actual->isCallable() && expected->isCallable()) {
        if (actual->isClosure() != expected->isClosure()) return -1;
        if (actual->fields.types.size() != expected->fields.types.size()) return -1;
        int totalCost = 0;
        for (size_t i = 0; i < actual->fields.types.size(); ++i) {
            if (actual->fields.types[i] != expected->fields.types[i]) {
                int c = compatibility(actual->fields.types[i], expected->fields.types[i]);
                if (c < 0) return -1;
                totalCost += c;
            }
        }
        return (actual->kind != expected->kind) ? 1 + totalCost : totalCost;
    }

    return -1;
}

TypeRegistry::DerefPair TypeRegistry::reconcileDeref(TypeInfo::ConstPointer l,
                                                     TypeInfo::ConstPointer r,
                                                     bool pointerOp) const {
    DerefPair out{ l, r, false, false };
    if (!l || !r) return out;
    // A pointee is compatible with the other operand in either direction.
    auto compat = [this](TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
        return isCompatibleWith(a, b) || isCompatibleWith(b, a);
    };
    if (l->isPointer() && !r->isPointer()) {
        auto lb = l->pointee();
        if (compat(lb, r)) { out.left = lb; out.derefLeft = true; }
    } else if (r->isPointer() && !l->isPointer()) {
        auto rb = r->pointee();
        if (compat(rb, l)) { out.right = rb; out.derefRight = true; }
    } else if (l->isPointer() && r->isPointer() && !pointerOp) {
        // Both pointers, value comparison: dereference each to its own pointee.
        if (compat(l->pointee(), r->pointee())) {
            out.left = l->pointee();
            out.right = r->pointee();
            out.derefLeft = out.derefRight = true;
        }
    }
    return out;
}

bool TypeRegistry::copyMayDropConst(TypeInfo::ConstPointer type) const {
    std::vector<const TypeInfo*> inside;
    return copyMayDropConst(type, inside);
}

TypeInfo::ConstPointer TypeRegistry::copyCtorSource(const Node& fn) const {
    if (fn.kind != NodeKind::FUNCTION_DECL) return nullptr;
    const auto& fd = *fn.functionDecl;
    if (!fd.type || fd.isOperator || fd.deleted) return nullptr;
    const auto& sig = fd.type->fields.types;
    if (sig.size() != 2 || !CallableRegistry::classifyAsCtor(fd.name, sig)) return nullptr;
    TypeInfo::ConstPointer p = sig[1];
    if (!p || !p->isPointer() || !p->base || p->base->unwrap() != sig[0]->unwrap()) return nullptr;
    return p;
}

bool TypeRegistry::copyMayDropConst(TypeInfo::ConstPointer type,
                                    std::vector<const TypeInfo*>& inside) const {
    const TypeInfo* t = type->unwrap();
    for (const TypeInfo* seen : inside)
        if (seen == t) return true;
    inside.push_back(t);
    struct Pop { std::vector<const TypeInfo*>& v; ~Pop() { v.pop_back(); } } pop{inside};
    if (t->flags & bits_.COPY_FROM_CONST) {
        // A generic's const-source copy constructor copies its elements from const too:
        // `const Node[]` -> `Node[]` needs a const Node to copy, which a `Node(Node* src)`
        // refuses, though every `Array<T>` inherits the template's COPY_FROM_CONST.
        for (TypeInfo::ConstPointer arg : t->genericTypeArgs)
            if (arg && !copyMayDropConst(arg, inside)) return false;
        return true;
    }
    if (t->flags & bits_.COPY_FROM_MUTABLE) return false;
    switch (t->kind) {
        case TypeInfo::Kind::PRIMITIVE:
        case TypeInfo::Kind::POINTER:       // const is shallow: the copy is a new pointer
        case TypeInfo::Kind::FUNCTION_PTR:
        case TypeInfo::Kind::LAMBDA:        // a funcId: code, no environment
        case TypeInfo::Kind::COROUTINE:     // a handle copies as its pointer does
        case TypeInfo::Kind::EXECUTABLE_RESULT:
        case TypeInfo::Kind::CLOSURE:
        case TypeInfo::Kind::ACTOR:
        case TypeInfo::Kind::VALUE_CONST:   // a type argument that is a number: no storage
            return true;
        case TypeInfo::Kind::BUFFER:
            return t->base && copyMayDropConst(t->base, inside);
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM:          // its fields are the variants' payloads (void for none)
            for (TypeInfo::ConstPointer f : t->fields.types)
                if (!f || !copyMayDropConst(f, inside)) return false;
            return true;
        case TypeInfo::Kind::TYPE_PARAM:    // unresolved: the specialization answers
        case TypeInfo::Kind::SCOPED_TYPE_ALIAS:
        case TypeInfo::Kind::VALUE_PARAM:
        case TypeInfo::Kind::ALIAS_APPLY:
            return false;
        case TypeInfo::Kind::CONST_:        // unwrap() stripped both
        case TypeInfo::Kind::RVALUEREF:
            break;
    }
    throw std::logic_error("copyMayDropConst: a const or T&& survived unwrap()");
}

int TypeRegistry::argumentCompatibility(TypeInfo::ConstPointer actual,
                                        TypeInfo::ConstPointer param) const {
    if (actual && param && !param->isConst() && !param->isPointer() && !param->isRvalueRef() &&
        needsCleanup(param)) {
        TypeInfo::ConstPointer held = actual->isPointer() ? actual->unwrap()->base : actual;
        if (held && held->isConst() && held->unwrap() == param->unwrap()) return -1;
    }
    return compatibility(actual, param);
}

int TypeRegistry::compatibility(const std::vector<TypeInfo::ConstPointer>& argTypes, const TypeInfo::Signature& sigTypes) const {
    // sigTypes[0] is return type, sigTypes[1..] are param types
    size_t paramCount = sigTypes.size() - 1;

    // Handle t_void sentinel for no-param functions
    assert(sigTypes[1] && "signature[1] must not be nullptr — use t_void for no-param functions");
    if (paramCount == 1 && sigTypes[1]->name == sym::TYPE_VOID) {
        paramCount = 0;
    }

    // Handle empty argTypes or t_void sentinel for no-arg calls
    size_t argCount = argTypes.size();
    if (argCount == 0) {
        // Empty vector = no args (from resolveOverload/compatibility matching)
    } else {
        assert(argTypes[0] && "argTypes[0] must not be nullptr — use t_void for no-param calls");
        if (argCount == 1 && argTypes[0]->name == sym::TYPE_VOID) {
            argCount = 0;
        }
    }

    if (argCount != paramCount) return -1;

    int totalCost = 0;
    for (size_t i = 0; i < argCount; ++i) {
        int cost = argumentCompatibility(argTypes[i], sigTypes[i + 1]);
        if (cost < 0) return -1;
        totalCost += cost;
    }
    return totalCost;
}

// Compile-time verification of platform assumptions
static_assert(sizeof(void*) == 4 || sizeof(void*) == 8,
              "Phorm requires 32-bit or 64-bit pointers");
static_assert(sizeof(size_t) == sizeof(void*),
              "size_t and pointers must be same size");
static_assert(sizeof(float) == 4,
              "Phorm requires IEEE 754 32-bit float");
static_assert(sizeof(double) == 8,
              "Phorm requires IEEE 754 64-bit double");
static_assert(sizeof(ISymbol) == 4,
              "ISymbol size changed - update if intentional");

TypeInfo::ConstPointer TypeRegistry::createType(TypeInfo::Kind kind, const std::string& name, size_t size, size_t align, uint64_t typeFlags, uint32_t typeId) {
    TypeInfo ptr = TypeInfo::create(kind);
    ptr.name = ISymbol::intern(name.c_str(), name.size());
    ptr.module = sym::BUILTIN;
    ptr.size = size;
    ptr.alignment = align;
    ptr.flags = typeFlags;
    ptr.typeId = typeId;
    ISymbol key = ptr.name;
    auto& moduleMap = typeMap_[std::move(key)];
    auto [it, inserted] = moduleMap.try_emplace(sym::BUILTIN, std::move(ptr));
    TypeInfo::ConstPointer result = &it->second;
    if (inserted) registerById(result);
    return result;
}

// Built-in trait names, in order matching TypeInfo::Flags bit positions 0..N
static const ISymbol BUILTIN_TRAIT_NAMES[] = {
    ISYM("BUILTIN"), ISYM("SIGNED"), ISYM("NUMERIC"), ISYM("INTEGRAL"),
    ISYM("FLOATING_POINT"), ISYM("HANDLE"), ISYM("CONTAINER"),
    ISYM("CALLABLE"), ISYM("ITERABLE"), ISYM("KEY_VALUE"), ISYM("SET_LIKE"),
    ISYM("MATCH"), ISYM("HAS_CONSTRUCTOR"), ISYM("HAS_DESTRUCTOR"),
    // Structural properties. These have a NAME here so `hasTrait<T>("...")` and the
    // module format can refer to them, but the bit is not the answer: needsCleanup /
    // needsConstruction are recomputed from the field graph on demand, because a
    // cached bit would go stale the moment any struct in a nested chain gained a
    // ctor or dtor. Ask the predicate, not the flag.
    ISYM("NEEDS_CLEANUP"), ISYM("NEEDS_CONSTRUCTION"), ISYM("INLINE_COMPOSITE"),
    ISYM("INDEXABLE"), ISYM("CONTAINS_TYPE_PARAM"),
    // Constructor flags
    ISYM("HAS_COPY_CTOR"),
    ISYM("HAS_DEFAULT_CTOR"),
    ISYM("HAS_MOVE_CTOR"),
    // Opt-out of zero-init for bare declarations
    //   `T x;` is rejected when T (or any field, recursively) is NEEDS_INIT;
    //   the user must write `T x = T(args);` instead.
    ISYM("NEEDS_INIT"),
    // Macro kernel.
    //   `Syntax` carries this; the type-checker rejects storing a Syntax
    //   in a variable / global / struct field whose lifetime escapes the
    //   comptime context. Allowed inside comptime-context functions
    //   (those whose return type also carries COMPTIME_ONLY).
    ISYM("COMPTIME_ONLY"),
    // Copying this type is explicitly FORBIDDEN by its author. An input to
    // isCopyable / isMemberwiseCopyable, never a cache of them: the structural
    // "can the compiler copy this" answer stays computed (see those predicates),
    // and this bit is the separate, user-driven veto ANDed with it.
    //
    // Set by DELETING the copy constructor, never by `#addTrait` -- the derivation
    // runs one way (declaration -> trait), matching HAS_COPY_CTOR. A hand-settable
    // mark would make "NONCOPYABLE and has a copy ctor" reachable in two
    // declaration orders, each needing its own error path.
    ISYM("NONCOPYABLE"),
    // This object's bytes may never appear at a different address: something has
    // observed its address and will keep using it. Distinct from NONCOPYABLE, and
    // not implied by it: the paths that RELOCATE in Phorm call no constructor at
    // all (Array growth is a realloc, insert / erase are memmoves, swap is three
    // memcpys), so deleting every ctor a type has would not stop any of them.
    //
    // Unlike NONCOPYABLE this IS an `#addTrait` mark, because there is no
    // "relocation constructor" to delete and therefore nothing to derive it from.
    // Setting it also sets NONCOPYABLE: an object whose address is observed cannot
    // meaningfully be duplicated either.
    ISYM("PINNED"),
    // Moving this value is forbidden. Separate from NONCOPYABLE (which is about
    // duplication) and from PINNED (which is about the bytes never changing
    // address by ANY route, including paths that call nothing). A move is the one
    // relocation that DOES go through the language rather than through realloc /
    // memmove / memcpy, so it needs its own gate at move(); the isRelocatable
    // checks in the containers never see it.
    //
    // Derived from PINNED only (`= delete` on a move ctor is not implemented).
    ISYM("NONMOVABLE"),
    // Which source a HAND-WRITTEN copy constructor takes: `T(const T* src)` (C++'s
    // `T(const T&)`) or `T(T* src)` (C++'s `T(T&)`). Derived from the declaration, as
    // HAS_COPY_CTOR is, and inherited by a generic's specializations. Read by
    // copyMayDropConst: a const value may become a `T` through the first, never the
    // second, which is checked as free to write through its source.
    ISYM("COPY_FROM_CONST"),
    ISYM("COPY_FROM_MUTABLE"),
    // The type has a destructor OF ITS OWN -- a user-written `destructor T { ... }` (a generic
    // specialization's, from its template) or a handle's native one -- as opposed to only the
    // synthesized glue that tears down its fields, which HAS_DESTRUCTOR also counts. Set when
    // the type is created (a specialization: when its template's destructor is queued), so the
    // answer never waits on the destructor's callable being registered (userDestructor_), which
    // happens lazily, on first demand.
    ISYM("USER_DESTRUCTOR"),
    // A type whose destructor does NOT own what its pointer fields point at: they are views
    // (thread's LockGuard, unlocking the mutex it points at), so a copy shares them. The borrow
    // check takes any other type with a destructor of its own to own them (managesStorage), and
    // a copy of it to point into nothing of its source's. Set by the library, as PINNED is:
    // `#addTrait LockGuard "NON_OWNING";` (a generic's specializations inherit it).
    ISYM("NON_OWNING"),
    // A value of the type is never thrown away unread: a statement that is only a call
    // returning one is warned (a Result, whose error would vanish). Set by the library:
    // `#addTrait<E, T> Result<E, T> "MUST_USE";`.
    ISYM("MUST_USE"),
};
static constexpr size_t BUILTIN_TRAIT_COUNT = std::size(BUILTIN_TRAIT_NAMES);

// NEVER DESTROYED, on purpose: registries die during static destruction too (the
// module store's Runtimes), in an order across translation units that nothing
// fixes, so a plain static set can already be gone when the last one unregisters.
struct LiveRegistries {
    std::mutex mu;
    FlatSet<const TypeRegistry*> set;
};
static LiveRegistries& liveRegistries() {
    static LiveRegistries* live = new LiveRegistries();
    return *live;
}

TypeRegistry::~TypeRegistry() {
    LiveRegistries& live = liveRegistries();
    std::lock_guard<std::mutex> lk(live.mu);
    live.set.erase(this);
}

void TypeRegistry::liveTypeOwners(FlatMap<const TypeInfo*, const TypeRegistry*>& out) {
    LiveRegistries& live = liveRegistries();
    std::lock_guard<std::mutex> lk(live.mu);
    for (const TypeRegistry* r : live.set) {
        for (const TypeInfo* t : r->byId_) { out.emplace(t, r); }
    }
}

const std::vector<ISymbol>& TypeRegistry::primitiveTypeNames() {
    static const std::vector<ISymbol> names = [] {
        const TypeRegistry fresh;
        std::vector<ISymbol> out;
        fresh.forEachType([&](ISymbol name, ISymbol, TypeInfo::ConstPointer t) {
            if (t->kind == TypeInfo::Kind::PRIMITIVE) out.push_back(name);
        });
        std::sort(out.begin(), out.end(),
                  [](ISymbol a, ISymbol b) { return std::strcmp(a.c_str(), b.c_str()) < 0; });
        return out;
    }();
    return names;
}

bool TypeRegistry::isPrimitiveTypeName(ISymbol name) {
    const std::vector<ISymbol>& names = primitiveTypeNames();
    return std::find(names.begin(), names.end(), name) != names.end();
}

TypeRegistry::TypeRegistry() : nextTypeId_(FIRST_CUSTOM_TYPE) {
    {
        LiveRegistries& live = liveRegistries();
        std::lock_guard<std::mutex> lk(live.mu);
        live.set.insert(this);
    }
    // Seed trait table with built-in traits
    for (size_t i = 0; i < BUILTIN_TRAIT_COUNT; ++i) {
        traitTable_[BUILTIN_TRAIT_NAMES[i]] = 1ULL << i;
    }

    // Cache built-in trait bit values to avoid unordered_map lookup on hot paths
    bits_.BUILTIN            = traitBit(ISYM("BUILTIN"));
    bits_.SIGNED             = traitBit(ISYM("SIGNED"));
    bits_.NUMERIC            = traitBit(ISYM("NUMERIC"));
    bits_.INTEGRAL           = traitBit(ISYM("INTEGRAL"));
    bits_.FLOATING_POINT     = traitBit(ISYM("FLOATING_POINT"));
    bits_.HANDLE             = traitBit(ISYM("HANDLE"));
    bits_.CONTAINER          = traitBit(ISYM("CONTAINER"));
    bits_.CALLABLE           = traitBit(ISYM("CALLABLE"));
    bits_.ITERABLE           = traitBit(ISYM("ITERABLE"));
    bits_.KEY_VALUE          = traitBit(ISYM("KEY_VALUE"));
    bits_.SET_LIKE           = traitBit(ISYM("SET_LIKE"));
    bits_.MATCH              = traitBit(ISYM("MATCH"));
    bits_.HAS_CONSTRUCTOR    = traitBit(ISYM("HAS_CONSTRUCTOR"));
    bits_.HAS_DESTRUCTOR     = traitBit(ISYM("HAS_DESTRUCTOR"));
    bits_.NEEDS_CLEANUP      = traitBit(ISYM("NEEDS_CLEANUP"));
    bits_.NEEDS_CONSTRUCTION = traitBit(ISYM("NEEDS_CONSTRUCTION"));
    bits_.INLINE_COMPOSITE   = traitBit(ISYM("INLINE_COMPOSITE"));
    bits_.INDEXABLE          = traitBit(ISYM("INDEXABLE"));
    bits_.CONTAINS_TYPE_PARAM = traitBit(ISYM("CONTAINS_TYPE_PARAM"));
    bits_.HAS_COPY_CTOR      = traitBit(ISYM("HAS_COPY_CTOR"));
    bits_.HAS_DEFAULT_CTOR   = traitBit(ISYM("HAS_DEFAULT_CTOR"));
    bits_.HAS_MOVE_CTOR      = traitBit(ISYM("HAS_MOVE_CTOR"));
    bits_.NEEDS_INIT         = traitBit(ISYM("NEEDS_INIT"));
    bits_.COMPTIME_ONLY      = traitBit(ISYM("COMPTIME_ONLY"));
    bits_.NONCOPYABLE        = traitBit(ISYM("NONCOPYABLE"));
    bits_.PINNED             = traitBit(ISYM("PINNED"));
    bits_.NONMOVABLE         = traitBit(ISYM("NONMOVABLE"));
    bits_.COPY_FROM_CONST    = traitBit(ISYM("COPY_FROM_CONST"));
    bits_.COPY_FROM_MUTABLE  = traitBit(ISYM("COPY_FROM_MUTABLE"));
    bits_.USER_DESTRUCTOR    = traitBit(ISYM("USER_DESTRUCTOR"));
    bits_.NON_OWNING         = traitBit(ISYM("NON_OWNING"));
    bits_.MUST_USE           = traitBit(ISYM("MUST_USE"));

    //using F = TypeInfo::Flags;
    using K = TypeInfo::Kind;
    // BuiltinTypeId constants from module_format.h

    // Common flag combinations (using cached bits). What a primitive can be compared, hashed or
    // printed with is not here: it earns HASHABLE, ORDERED, EQUATABLE and PRINTABLE as a struct
    // does, from the functions and operators registered for it (the `#trait ... requires` of the
    // `hash`, `btree` and `string` modules).
    const uint64_t SIGNED_INT = bits_.BUILTIN | bits_.NUMERIC | bits_.INTEGRAL | bits_.SIGNED;
    const uint64_t UNSIGNED_INT = bits_.BUILTIN | bits_.NUMERIC | bits_.INTEGRAL;
    const uint64_t FLOAT_TYPE = bits_.BUILTIN | bits_.NUMERIC | bits_.FLOATING_POINT;

    // Special types
    createType(K::PRIMITIVE, "size_t", sizeof(size_t), alignof(size_t), UNSIGNED_INT, TYPE_SIZE_T);
    createType(K::PRIMITIVE, "bool", sizeof(bool), alignof(bool), bits_.BUILTIN, TYPE_BOOL);
    createType(K::PRIMITIVE, "void", 0, 1, bits_.BUILTIN, TYPE_VOID);

    // Fixed-size signed integer types
    createType(K::PRIMITIVE, "i8", sizeof(int8_t), alignof(int8_t), SIGNED_INT, TYPE_I8);
    createType(K::PRIMITIVE, "i16", sizeof(int16_t), alignof(int16_t), SIGNED_INT, TYPE_I16);
    createType(K::PRIMITIVE, "i32", sizeof(int32_t), alignof(int32_t), SIGNED_INT, TYPE_I32);
    createType(K::PRIMITIVE, "i64", sizeof(int64_t), alignof(int64_t), SIGNED_INT, TYPE_I64);

    // Fixed-size unsigned integer types
    createType(K::PRIMITIVE, "u8", sizeof(uint8_t), alignof(uint8_t), UNSIGNED_INT, TYPE_U8);
    createType(K::PRIMITIVE, "u16", sizeof(uint16_t), alignof(uint16_t), UNSIGNED_INT, TYPE_U16);
    createType(K::PRIMITIVE, "u32", sizeof(uint32_t), alignof(uint32_t), UNSIGNED_INT, TYPE_U32);
    createType(K::PRIMITIVE, "u64", sizeof(uint64_t), alignof(uint64_t), UNSIGNED_INT, TYPE_U64);

    // Fixed-size floating point types
    createType(K::PRIMITIVE, "f32", sizeof(float), alignof(float), FLOAT_TYPE, TYPE_F32);
    createType(K::PRIMITIVE, "f64", sizeof(double), alignof(double), FLOAT_TYPE, TYPE_F64);

    // C types - signed integers (aliases to fixed-size based on platform)
    createType(K::PRIMITIVE, "char", sizeof(char), alignof(char), SIGNED_INT, TYPE_CHAR);
    createType(K::PRIMITIVE, "short", sizeof(short), alignof(short), SIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "int", sizeof(int), alignof(int), SIGNED_INT, TYPE_INT);
    createType(K::PRIMITIVE, "long", sizeof(long), alignof(long), SIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "longlong", sizeof(long long), alignof(long long), SIGNED_INT, nextTypeId_++);

    // C types - unsigned integers
    createType(K::PRIMITIVE, "uchar", sizeof(unsigned char), alignof(unsigned char), UNSIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "ushort", sizeof(unsigned short), alignof(unsigned short), UNSIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "uint", sizeof(unsigned int), alignof(unsigned int), UNSIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "ulong", sizeof(unsigned long), alignof(unsigned long), UNSIGNED_INT, nextTypeId_++);
    createType(K::PRIMITIVE, "ulonglong", sizeof(unsigned long long), alignof(unsigned long long), UNSIGNED_INT, nextTypeId_++);

    // C floating point types (aliases to f32/f64)
    createType(K::PRIMITIVE, "float", sizeof(float), alignof(float), FLOAT_TYPE, TYPE_FLOAT);
    createType(K::PRIMITIVE, "double", sizeof(double), alignof(double), FLOAT_TYPE, TYPE_DOUBLE);

    // Syntax: opaque 8-byte handle into the comptime SyntaxArena. The macro
    // kernel's irreducible primitive. Carries
    // COMPTIME_ONLY so the type-checker rejects any path that would let the
    // handle leak into runtime storage. Representation matches int64_t so the
    // interpreter's int-slot machinery hands it around without a separate path.
    createType(K::PRIMITIVE, "Syntax", sizeof(int64_t), alignof(int64_t),
               bits_.BUILTIN | bits_.HANDLE | bits_.COMPTIME_ONLY,
               TYPE_SYNTAX);

    // Regex/Match types — defined in the re module, set via setBuiltinRegex()/setBuiltinMatch() after it loads

    // Initialize builtins cache using qualified lookup into BUILTIN slot
    auto getBuiltin = [this](const char* name) -> TypeInfo::ConstPointer {
        return get(ISymbol::intern(name), sym::BUILTIN);
    };

    builtins_.t_size_t = getBuiltin("size_t");
    builtins_.t_bool = getBuiltin("bool");
    builtins_.t_void = getBuiltin("void");

    builtins_.t_i8 = getBuiltin("i8");
    builtins_.t_i16 = getBuiltin("i16");
    builtins_.t_i32 = getBuiltin("i32");
    builtins_.t_i64 = getBuiltin("i64");
    builtins_.t_u8 = getBuiltin("u8");
    builtins_.t_u16 = getBuiltin("u16");
    builtins_.t_u32 = getBuiltin("u32");
    builtins_.t_u64 = getBuiltin("u64");

    builtins_.t_f32 = getBuiltin("f32");
    builtins_.t_f64 = getBuiltin("f64");

    builtins_.t_char = getBuiltin("char");
    builtins_.t_short = getBuiltin("short");
    builtins_.t_int = getBuiltin("int");
    builtins_.t_long = getBuiltin("long");
    builtins_.t_longlong = getBuiltin("longlong");

    builtins_.t_uchar = getBuiltin("uchar");
    builtins_.t_ushort = getBuiltin("ushort");
    builtins_.t_uint = getBuiltin("uint");
    builtins_.t_ulong = getBuiltin("ulong");
    builtins_.t_ulonglong = getBuiltin("ulonglong");

    builtins_.t_float = getBuiltin("float");
    builtins_.t_double = getBuiltin("double");

    builtins_.t_byte_ptr = registerPointer(builtins_.t_u8);
    builtins_.t_char_ptr = registerPointer(builtins_.t_char);
    builtins_.t_const_byte_ptr = registerPointer(registerConst(builtins_.t_u8));
    builtins_.t_const_char_ptr = registerPointer(registerConst(builtins_.t_char));
    builtins_.t_map = getBuiltin("omap");
    builtins_.t_syntax = getBuiltin("Syntax");
    // builtins_.t_regex and builtins_.t_match are set after the re module loads

    // ExecutableStatus enum for coroutine/generator status
    // Must match the C++ enum in executable_status.h: Created=0, Running=1, Suspended=2, Dead=3
    std::vector<ISymbol> statusVariants = {
        ISymbol::intern("Created"),
        ISymbol::intern("Running"),
        ISymbol::intern("Suspended"),
        ISymbol::intern("Dead")
    };
    std::vector<TypeInfo::ConstPointer> statusPayloads = { builtins_.t_void, builtins_.t_void, builtins_.t_void, builtins_.t_void };
    builtins_.t_executable_status = registerEnum("ExecutableStatus", builtins_.t_u8, statusVariants, statusPayloads, sym::BUILTIN, ISymbol());

    // (No builtin OS enum: conditional compilation gates on the host-injected
    // `PLATFORM` comptime define, e.g. `#if (PLATFORM == "Windows")`. See
    // comptime_defines.h.)

    // Signal enum: enum Signal : u8 { _0, HUP, INT, ..., TERM }
    // Tag values match POSIX signal numbers directly
    auto signalNames = getSignalVariantNames();
    std::vector<TypeInfo::ConstPointer> signalPayloads(signalNames.size(), builtins_.t_void);
    builtins_.t_signal = registerEnum("Signal", builtins_.t_u8, signalNames, signalPayloads, sym::BUILTIN, ISymbol());

    // ExitReason enum: enum ExitReason : u8 { Unknown, Normal, Killed,
    // Exception, StackOverflow }. Variant order in lockstep with C++
    // `ExitReason` (platphorm/actor_runtime.h) — the runtime stamps the
    // u8 value directly into ActorState and the actor_exit_reason
    // intrinsic copies it back, so the on-the-wire encoding is the
    // tag value with no remap.
    std::vector<ISymbol> exitReasonVariants = {
        ISymbol::intern("Unknown"),
        ISymbol::intern("Normal"),
        ISymbol::intern("Killed"),
        ISymbol::intern("Exception"),
        ISymbol::intern("StackOverflow"),
    };
    std::vector<TypeInfo::ConstPointer> exitReasonPayloads(
        exitReasonVariants.size(), builtins_.t_void);
    builtins_.t_exit_reason = registerEnum("ExitReason", builtins_.t_u8,
        exitReasonVariants, exitReasonPayloads, sym::BUILTIN, ISymbol());

    // #return_type placeholder — resolved to caller's return type during inline expansion
    builtins_.t_caller_return_type = registerTypeParam(ISYM("__caller_return_type"));

    // Type-position splice placeholder — quote-body FIELD_DECLs with
    // `$T` at type position carry this sentinel as their typeInfo
    // until fillHolesInPlace stamps in the resolved type. Reusing
    // registerTypeParam (size=0, alignment=0, kind=TYPE_PARAM) keeps
    // the sentinel benign to walkers — it can't accidentally satisfy
    // any concrete-type predicate.
    builtins_.t_type_splice_placeholder = registerTypeParam(ISYM("__type_splice_placeholder"));
}

TypeInfo::ConstPointer TypeRegistry::get(ISymbol name, ISymbol module) const {
    if (quarantined_) throwImageTripwire("TypeRegistry::get");
    // An alias counts only in the module that declared it.
    if (auto ait = aliasMap_.find(name); ait != aliasMap_.end())
        if (auto mit = ait->second.find(module); mit != ait->second.end()) return mit->second;
    const auto it = typeMap_.find(name);
    if (it == typeMap_.end()) return nullptr;
    const auto& moduleMap = it->second;
    const auto mit = moduleMap.find(module);
    return mit != moduleMap.end() ? &mit->second : nullptr;
}

// Every definition of `name` -- types and aliases -- in a module `inScope` accepts. One
// TYPE (several entries that are the same type, e.g. an alias and its target, count
// once) -> it; none -> null; several -> null with their modules in `ambiguousModules`.
template <typename InScope>
TypeInfo::ConstPointer TypeRegistry::resolveWhere(ISymbol name, InScope inScope,
                                                  std::vector<ISymbol>* ambiguousModules) const {
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> candidates;
    // An alias is nameable wherever its module is visible, whatever its target is: the
    // alias is what the module published.
    if (auto ait = aliasMap_.find(name); ait != aliasMap_.end())
        for (const auto& [mod, target] : ait->second)
            if (inScope(mod, nullptr)) candidates.emplace_back(mod, target);
    if (auto it = typeMap_.find(name); it != typeMap_.end())
        for (const auto& [mod, ti] : it->second)
            if (inScope(mod, &ti)) candidates.emplace_back(mod, &ti);
    if (candidates.empty()) return nullptr;
    TypeInfo::ConstPointer first = candidates.front().second;
    bool distinct = false;
    for (const auto& [mod, t] : candidates) distinct = distinct || t != first;
    if (!distinct) return first;
    if (ambiguousModules)
        for (const auto& [mod, t] : candidates) ambiguousModules->push_back(mod);
    return nullptr;
}

TypeInfo::ConstPointer TypeRegistry::resolveIn(ISymbol name,
                                               const VisibleSet& visible,
                                               std::vector<ISymbol>* ambiguousModules) const {
    return resolveWhere(name,
                        [this, &visible](ISymbol mod, TypeInfo::ConstPointer t) {
                            return visible.count(mod) && typeNameableIn(t, visible);
                        },
                        ambiguousModules);
}

TypeInfo::ConstPointer TypeRegistry::registerPointer(TypeInfo::ConstPointer base) {
    // Null base guarded as in `registerConst` (see the note there): this family
    // all builds its name from `base->name`.
    if (!base) throw std::runtime_error("registerPointer: null base type");
    std::string temp = std::string(base->name.c_str()) + "*";
    ISymbol name = ISymbol::intern(temp.c_str(), temp.size());
    // Existing type first, as the buffer and value-const registrars do: this runs for
    // every `T*` the compiler resolves, and nearly always finds it, so the TypeInfo
    // built below is only worth building for a new one.
    if (TypeInfo* existing = findInterned(name, base->module)) return existing;
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::POINTER);
    ptr.name = name;
    ptr.module = base->module;
    ptr.base = base;
    ptr.size = sizeof(void*);
    ptr.alignment = alignof(void*);
    auto [t, inserted] = internNew(name, base->module, std::move(ptr));
    if (inserted) {
        // Add element_type scoped alias so generic code can use T::element_type
        t->typeAliases.emplace_back(ISYM("element_type"), base);
        if (callables_) callables_->derivedTypeRegistered(t);
    }
    return t;
}

TypeInfo::ConstPointer TypeRegistry::registerRvalueRef(TypeInfo::ConstPointer base) {
    if (!base) throw std::runtime_error("registerRvalueRef: null base type");
    // REFERENCE COLLAPSING: `T&& &&` IS `T&&`. Wrapping is idempotent, which is the
    // rule every language with rvalue-refs has, and it is load-bearing for overload
    // resolution rather than cosmetic.
    //
    // `move(x)` produces T&& unconditionally, so moving a parameter that is ALREADY
    // T&& would build a `T&&&&` that matches nothing: the exact-arg loop in
    // findConstructor fails, and the conversion-aware fallback then bridges to whatever
    // else is registered -- for `string` that is `string(string*)`, the COPY
    // constructor. So `arr[i] = move(s)` inside a function taking `string&& s` would
    // silently copy and leak the source (nothing owns it after the caller's
    // MOVE_OWNERSHIP).
    //
    // Collapsing here rather than at the `move()` type-check site so the invariant
    // holds for every caller: no other path can mint a doubled reference either.
    if (base->isRvalueRef()) return base;
    std::string temp = std::string(base->name.c_str()) + "&&";
    ISymbol name = ISymbol::intern(temp.c_str(), temp.size());
    // Existing type first (see registerPointer).
    if (TypeInfo* existing = findInterned(name, base->module)) return existing;
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::RVALUEREF);
    ptr.name = name;
    ptr.module = base->module;
    ptr.base = base;
    ptr.size = sizeof(void*);
    ptr.alignment = alignof(void*);
    return internNew(name, base->module, std::move(ptr)).first;
}

void TypeRegistry::installComptimeFolder(CompileContext& ctx, DiagnosticEngine& diag) {
    comptimeFolder_ = [&ctx, &diag](const Node& e,
                                    const FlatMap<ISymbol, TypeInfo::ConstPointer>& b,
                                    ISymbol writtenIn, int64_t& out) {
        auto visible = [&ctx, writtenIn]() -> const VisibleSet& {
            return ctx.visibleModules(writtenIn);
        };
        return ComptimeCondEval::foldConstant(ctx.callables, diag, visible, e, b, out);
    };
}

// A buffer's name as it is written: outermost length first, so 3 of `double<5>` is
// `double<3><5>`, the new length going before the element's own.
static std::string bufferName(TypeInfo::ConstPointer elemType, const std::string& length) {
    TypeInfo::ConstPointer root = elemType;
    while (root->kind == TypeInfo::Kind::BUFFER) root = root->base;
    std::string name = elemType->name.c_str();
    name.insert(std::string_view(root->name.c_str()).size(), "<" + length + ">");
    return name;
}

TypeInfo::ConstPointer TypeRegistry::registerBuffer(TypeInfo::ConstPointer elemType,
                                                   std::unique_ptr<Node> sizeExpr) {
    // THE REGISTRY TAKES OWNERSHIP. An interned TypeInfo outlives any particular
    // AST, so a borrowed `const Node*` on one dangles; registry-owned storage ties
    // the expression's lifetime to the type's.
    //
    // KEYED BY THE EXPRESSION'S CONTENT, via astHash, not by the storage INDEX:
    // such a type crosses a `.pmod`, and `ModuleReader::resolveTypeSection` is
    // deliberately RE-RUNNABLE, so an index key would mint a NEW type for the same
    // buffer on every re-resolve. A type's identity cannot depend on how many times
    // it was built.
    //
    // `astHash` rather than a new hash: it is the codebase's existing AST identity
    // and is asserted STABLE ACROSS AN ast_ser_des ROUNDTRIP (conphorm "Macro M5"),
    // which is the property this needs -- the consumer's copy of the expression
    // arrives deserialized, so a hash that changed across the wire would defeat the
    // point. Same trust level it already carries for macro template bodies.
    const uint64_t exprKey = astHash(*sizeExpr);
    std::string temp = bufferName(elemType, "expr:" + std::to_string(exprKey));
    ISymbol key = ISymbol::intern(temp.c_str(), temp.size());
    ISymbol mod = elemType->module;

    // Before taking ownership: an equivalent expression already interned means the
    // type exists, and pushing this copy would grow the storage for every repeat.
    if (TypeInfo* existing = findInterned(key, mod)) return existing;

    size_t exprIdx = bufferSizeExprs_.size();
    bufferSizeExprs_.push_back(std::move(sizeExpr));
    TYPES_LOG("registerBuffer(sizeExpr): elem='" << (elemType ? elemType->name.c_str() : "null")
              << "' exprKey=" << exprKey << " exprIdx=" << exprIdx);

    TypeInfo buf = bufferOf(key, elemType, 0);   // size 0: unresolved
    // Into the vector's element, not the vector: a later push_back can move the
    // unique_ptr but never the node it owns.
    buf.bufferSizeExpr = bufferSizeExprs_[exprIdx].get();
    // No registerBufferIntrinsics -- len()/begin()/end() etc. all rely on a concrete
    // elementCount; they'd produce wrong IR against this sentinel-size type. Generic-buffer
    // values only flow through address-of / memcpy, never through these intrinsics in
    // practice (IRGen sees the type only after substitution materialises it).
    return internBuffer(std::move(buf)).first;
}

TypeInfo::ConstPointer TypeRegistry::registerValueParamBuffer(
    TypeInfo::ConstPointer elemType, size_t vpIndex) {
    // Value-param buffer: `T<N>`. Distinct interned entry per
    // (elemType, value-param index). The index lives in the dedicated
    // TypeInfo::valueParamIndex field; size 0 = unresolved.
    std::string temp = bufferName(elemType, "vp:" + std::to_string(vpIndex));
    ISymbol key = ISymbol::intern(temp.c_str(), temp.size());
    ISymbol mod = elemType->module;

    if (TypeInfo* existing = findInterned(key, mod)) return existing;

    TypeInfo buf = bufferOf(key, elemType, 0);   // size 0: unresolved
    buf.valueParamIndex = static_cast<int>(vpIndex);   // dedicated NTTP field
    // No registerBufferIntrinsics -- same rationale as the sizeExpr overload: intrinsics
    // need a concrete elementCount; this type only flows through inference/substitution
    // until materialised.
    return internBuffer(std::move(buf)).first;
}

TypeInfo::ConstPointer TypeRegistry::registerValueConst(size_t value) {
    // An NTTP argument's value, interned as a type. The name is the digits, so a
    // specialization's mangled name reads `pool<int,4>` and needs no separate
    // rendering path -- specializeGenericType builds names from its type
    // arguments' names, and this one already spells itself correctly.
    std::string temp = std::to_string(value);
    ISymbol key = ISymbol::intern(temp.c_str(), temp.size());

    if (TypeInfo* existing = findInterned(key, sym::BUILTIN)) return existing;

    TypeInfo vc = TypeInfo::create(TypeInfo::Kind::VALUE_CONST);
    vc.name = key;
    vc.module = sym::BUILTIN;      // a constant belongs to no module, like a primitive
    vc.size = value;               // the payload; see TypeInfo::valueConst()
    vc.alignment = 0;              // no layout: this never describes storage
    return internNew(key, sym::BUILTIN, std::move(vc)).first;
}

TypeInfo::ConstPointer TypeRegistry::registerValueParam(size_t vpIndex) {
    // Named `$vp:N` so it can never collide with a user identifier or with the
    // `$N` synthetic TYPE_PARAMs, and so a signature that leaks one into a
    // diagnostic is self-describing rather than mysterious.
    std::string temp = "$vp:" + std::to_string(vpIndex);
    ISymbol key = ISymbol::intern(temp.c_str(), temp.size());

    if (TypeInfo* existing = findInterned(key, sym::BUILTIN)) return existing;

    TypeInfo vp = TypeInfo::create(TypeInfo::Kind::VALUE_PARAM);
    vp.name = key;
    vp.module = sym::BUILTIN;
    vp.size = 0;
    vp.alignment = 0;
    vp.valueParamIndex = static_cast<int>(vpIndex);
    return internNew(key, sym::BUILTIN, std::move(vp)).first;
}

void TypeRegistry::registerTypeSuffix(ISymbol binder, std::vector<ISymbol> suffixTokens,
                                      TypeInfo::ConstPointer rhsType, ISymbol module) {
    // A suffix token sequence may be registered ONCE. Re-registration from the
    // same module -- or from any module binding it to the SAME type -- is
    // idempotent (modules re-import across compiles/tests). But two DIFFERENT
    // modules binding the same suffix to DIFFERENT types is a genuine conflict:
    // findTypeSuffix resolves last-wins, so `int!` would mean Array<int> or
    // Result<string,int> depending on nondeterministic warm/parallel load order.
    // Reject it loudly at the origin instead of silently overwriting.
    const std::string conflict = typeSuffixConflict(suffixTokens, rhsType, module);
    if (!conflict.empty()) throw std::runtime_error(conflict);
    for (auto& e : typeSuffixes_) {
        if (e.suffixTokens != suffixTokens) continue;
        e.binderName = binder; e.rhsType = rhsType; e.module = module;
        return;   // idempotent re-registration
    }
    typeSuffixes_.push_back({binder, std::move(suffixTokens), rhsType, module});
}

// Who registered a suffix, as the conflict message names it: the program's own source has no
// module name.
static std::string suffixOwner(ISymbol module) {
    if (module == sym::NO_MODULE) return "the program";
    return "module '" + std::string(module.c_str()) + "'";
}

std::string TypeRegistry::typeSuffixConflict(const std::vector<ISymbol>& suffixTokens,
                                             TypeInfo::ConstPointer rhsType, ISymbol module) const {
    for (const auto& e : typeSuffixes_) {
        if (e.suffixTokens != suffixTokens) continue;
        bool sameRhs = e.rhsType == rhsType ||
                       (e.rhsType && rhsType &&
                        e.rhsType->name == rhsType->name &&
                        e.rhsType->module == rhsType->module);
        if (e.module == module || sameRhs) return "";
        std::string suf;
        for (ISymbol t : suffixTokens) suf += t.c_str();
        return "conflicting #typesuffix '" + suf + "': " + suffixOwner(e.module) + " binds it to '" +
               (e.rhsType ? std::string(e.rhsType->name.c_str()) : "?") + "', but " + suffixOwner(module) +
               " binds it to '" + (rhsType ? std::string(rhsType->name.c_str()) : "?") +
               "' -- a typesuffix may be registered only once";
    }
    return "";
}

const TypeRegistry::TypeSuffixEntry* TypeRegistry::findTypeSuffix(ISymbol tok) const {
    const TypeSuffixEntry* found = nullptr;
    for (auto& e : typeSuffixes_) {
        if (e.suffixTokens.size() == 1 && e.suffixTokens[0] == tok)
            found = &e;   // last wins
    }
    return found;
}

TypeInfo::ConstPointer TypeRegistry::applyTypeSuffix(const TypeSuffixEntry& suffix, TypeInfo::ConstPointer base) {
    FlatMap<ISymbol, TypeInfo::ConstPointer> b{ { getTypeParam(0)->name, base } };
    return substituteType(suffix.rhsType, b, suffix.module, nullptr);
}

static bool isIncompleteMemberType(TypeInfo::ConstPointer t);

TypeInfo::ConstPointer TypeRegistry::registerBuffer(TypeInfo::ConstPointer elemType, size_t count) {
    // The count is read back as size / element size, so over an element of no size yet
    // (`double<N + 1><3>`, `T<N><3>`) it is kept as a length to fold: dropped, the buffer
    // folded to a ZERO-LENGTH one once its element had a size.
    if (isUnsizedBuffer(elemType))
        return registerBuffer(elemType, Node::makeLiteral(ISymbol::intern(std::to_string(count).c_str()), builtins_.t_int));
    std::string temp = bufferName(elemType, std::to_string(count));
    ISymbol key = ISymbol::intern(temp.c_str(), temp.size());
    ISymbol mod = elemType->module;

    // Check cache
    if (TypeInfo* existing = findInterned(key, mod)) return existing;

    auto [buf, inserted] = internBuffer(bufferOf(key, elemType, count * elemType->size));
    if (inserted) {
        if (isIncompleteMemberType(elemType)) unsizedBuffers_.push_back({ buf, count });
        TYPES_LOG("registerBuffer: '" << key.c_str() << "' module='"
                  << (mod.empty() ? "(none)" : mod.c_str()) << "'");
    }
    if (inserted && callables_) callables_->registerBufferIntrinsics(buf, elemType);
    return buf;
}

bool TypeRegistry::isUnsizedBuffer(TypeInfo::ConstPointer type) {
    if (!type || !type->isBuffer()) return false;
    const TypeInfo::ConstPointer t = type->unwrap();
    return t->bufferSizeExpr || t->valueParamIndex >= 0;
}

bool TypeRegistry::statedLength(TypeInfo::ConstPointer type, size_t& n) {
    if (!isUnsizedBuffer(type)) { n = type->elementCount(); return true; }
    const Node* e = type->unwrap()->bufferSizeExpr;
    if (!e || e->kind != NodeKind::LITERAL) return false;
    n = std::stoull(e->literal.value.c_str(), nullptr, 0);
    return true;
}

TypeInfo::ConstPointer TypeRegistry::rebuffer(TypeInfo::ConstPointer buf, TypeInfo::ConstPointer elem) {
    if (elem == buf->base) return buf;
    size_t vpIdx = 0;
    if (valueParamBufferIndex(buf, vpIdx)) return registerValueParamBuffer(elem, vpIdx);
    if (buf->bufferSizeExpr) return registerBuffer(elem, buf->bufferSizeExpr->clone());
    return registerBuffer(elem, buf->elementCount());
}

void TypeRegistry::setCallableRegistry(CallableRegistry* callables) {
    callables_ = callables;
    if (!callables) return;

    // Register intrinsics for container/pointer types that were created before callables was set
    for (auto& [name, moduleMap] : typeMap_) {
        for (auto& [module, type] : moduleMap) {
            switch (type.kind) {
                case TypeInfo::Kind::POINTER:
                    callables_->derivedTypeRegistered(&type);
                    break;
                case TypeInfo::Kind::ENUM:
                    callables_->registerEnumIntrinsics(&type);
                    break;
                default:
                    break;
            }
        }
    }
}

ISymbol TypeRegistry::constNameOf(TypeInfo::ConstPointer base) {
    std::string temp;
    if (base->kind == TypeInfo::Kind::POINTER || base->isRvalueRef()) {
        temp = std::string(base->name.c_str()) + " const";
    } else {
        temp = "const " + std::string(base->name.c_str());
    }
    return ISymbol::intern(temp.c_str(), temp.size());
}

void TypeRegistry::refreshDerivedLayouts(TypeInfo::ConstPointer base) {
    TypeInfo::ConstPointer c = get(constNameOf(base), base->module);
    if (c && c->isConst() && c->base == base) {
        TypeInfo* mut = const_cast<TypeInfo*>(c);
        mut->size = base->size;
        mut->alignment = base->alignment;
        refreshDerivedLayouts(c);
    }
    // Taken out first: a buffer's own derived types are refreshed in turn.
    std::vector<UnsizedBuffer> sized;
    std::erase_if(unsizedBuffers_, [&](const UnsizedBuffer& b) {
        if (b.type->base != base) return false;
        sized.push_back(b);
        return true;
    });
    for (const UnsizedBuffer& b : sized) {
        b.type->size = b.count * base->size;
        b.type->alignment = base->alignment;
        refreshDerivedLayouts(b.type);
    }
}

TypeInfo::ConstPointer TypeRegistry::registerConst(TypeInfo::ConstPointer base) {
    // A null base is a BROKEN INVARIANT in the caller, so say which one broke
    // rather than null-dereferencing on the next line: a caller that wraps before
    // its own null check would otherwise leave the compiler dying in
    // `ISymbol::c_str` with no error and no location. A thrown message names the
    // site while a null deref names nothing.
    if (!base) throw std::runtime_error("registerConst: null base type");
    // A REPEATED CONST IS ONE CONST, as a repeated cv-qualifier is in C and C++. Written on both
    // sides of a typesuffix array (`const double[] const`), wrapping would put a const in a const,
    // a type one `unwrap()` does not see through: the subscript's lookup would find no struct and
    // call the array "not array, buffer, pointer, or map".
    if (base->kind == TypeInfo::Kind::CONST_) return base;
    // A CONST BUFFER IS A BUFFER OF CONST ELEMENTS, as in C and C++ (a cv-qualifier on an
    // array type applies to its element type): one type, not two. `const T<N>` (const binds
    // to T) and a const `T<N>` (a `const` global table, `const B` with B a buffer) as two
    // interned types for the same read-only bytes would make a lookup comparing them by identity
    // find no Array(const T<N>) for a const table and copy-construct an Array from its bytes.
    if (base->isBuffer())
        return base->base->isConst() ? base : rebuffer(base, registerConst(base->base));
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::CONST_);
    // A CONST POINTER is spelled POSTFIX, and that is a correctness requirement
    // rather than a style choice: the type map is keyed by NAME, and the prefix
    // form collides with the pointer-to-const one.
    //
    //   registerPointer(CONST(int))  names itself base + "*"    -> "const int*"
    //   registerConst(POINTER(int))  prefixed, "const " + base   -> "const int*"
    //
    // Two structurally different types, one registry slot: whichever was built
    // first would win for BOTH spellings, and the loser would silently become the
    // winner's structure -- `POINTER(CONST(int))` coming back as
    // CONST_(POINTER(int)), so a container's const `begin` hands the
    // container-for desugar a const CURSOR, and the loop's own `++@` is refused
    // with "No matching overload for pointer operator '++@' with const int*" at
    // a loop containing no pointer the user wrote.
    //
    // `T* const` is C's spelling for it and the parser accepts the postfix form
    // (`int[] const`), so the two names differ the same way the source does.
    //
    // An `&&` reference wraps a type the same way, and takes the postfix too. (A buffer
    // is never wrapped at all: see above.)
    ptr.name = constNameOf(base);
    ptr.module = base->module;
    ptr.base = base;
    ptr.size = base->size;
    ptr.alignment = base->alignment;
    const ISymbol key = ptr.name;
    return internNew(key, base->module, std::move(ptr)).first;
}


TypeInfo::ConstPointer TypeRegistry::registerScopedTypeAlias(
    TypeInfo::ConstPointer typeParam, ISymbol aliasName) {
    // If the type is already concrete, resolve immediately
    if (typeParam->kind != TypeInfo::Kind::TYPE_PARAM &&
        typeParam->kind != TypeInfo::Kind::SCOPED_TYPE_ALIAS) {
        auto alias = typeParam->getTypeAlias(aliasName);
        if (alias) return alias;
    }
    // Otherwise create a deferred SCOPED_TYPE_ALIAS wrapper
    TypeInfo sta = TypeInfo::create(TypeInfo::Kind::SCOPED_TYPE_ALIAS);
    std::string temp = std::string(typeParam->name.c_str()) + "::" + std::string(aliasName.c_str());
    sta.name = ISymbol::intern(temp.c_str(), temp.size());
    sta.module = typeParam->module;
    sta.base = typeParam;
    sta.scopedAliasName = aliasName;
    sta.size = 0;
    const ISymbol key = sta.name;
    return internNew(key, typeParam->module, std::move(sta)).first;
}

std::string moduleQualifiedSpelling(TypeInfo::ConstPointer t) {
    if (!t->module.empty() && t->module != sym::BUILTIN)
        return std::string(t->module.c_str()) + "." + t->name.c_str();
    return std::string(t->name.c_str());
}

std::string specializationSpelling(ISymbol base, const std::vector<TypeInfo::ConstPointer>& args) {
    std::string name(base.c_str());
    name += '<';
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) name += ',';
        name += moduleQualifiedSpelling(args[i]);
    }
    name += '>';
    return name;
}

// A callable value's shape (a function_ptr's or a lambda's): named `name`, the signature its
// fields, pointer-sized, CALLABLE, and BUILTIN -- a structural type no module declares, its
// name already qualifying each component.
static void setCallableValueShape(TypeInfo& t, const std::string& name,
                                  TypeInfo::Signature&& fields, uint64_t callableBit) {
    t.name = ISymbol::intern(name.c_str(), name.size());
    t.fields.types = std::move(fields);
    t.size = sizeof(void*);
    t.alignment = alignof(void*);
    t.flags = callableBit;
    t.module = sym::BUILTIN;
}

TypeInfo::ConstPointer TypeRegistry::registerFunctionPointer(TypeInfo::Signature fields) {
    // Empty signature shouldn't reach us — well-formed parser output
    // always carries the return type — but the parser has historical
    // error paths that hand back `{}` after reporting an error
    // upstream (e.g. unresolved identifier in a struct-field
    // function_ptr type like `function_ptr(Unknown) -> int`). Bail
    // cleanly instead of dereferencing fields[0]; the upstream
    // diagnostic already told the user what went wrong.
    if (fields.empty()) return nullptr;
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::FUNCTION_PTR);

    // Key the function-pointer type by MODULE-QUALIFIED field names. Two types with
    // the same simple name but different owning modules (a script-local `.Time` and
    // datetime's `Time`) are DISTINCT types and must not collapse onto one interned
    // function_ptr: otherwise a local function's signature silently reuses an import's
    // cached function_ptr — and thus the import's return TypeInfo* — producing a
    // spurious "expected Time, got Time" mismatch against the local type (and making
    // the result depend on which module interned the shape first — an order time bomb).
    std::string name = "function_ptr(";
    for (size_t i = 1; i < fields.size(); ++i) {
        if (!fields[i])
            return nullptr;
        if (i > 1) name += ",";
        name += moduleQualifiedSpelling(fields[i]);
    }
    name += ")->";
    name += moduleQualifiedSpelling(fields[0]);

    // BUILTIN: one type everywhere -- and so are the operators derived from it (a `fn*`'s
    // `*` must be visible in generic code of any module).
    setCallableValueShape(ptr, name, std::move(fields), traitBit(ISYM("CALLABLE")));
    const ISymbol key = ptr.name;
    auto [t, inserted] = internNew(key, sym::BUILTIN, std::move(ptr));
    if (inserted) {
        // Function pointers are pointer-sized values; expose ==@ / !=@
        // so user code can `fn !=@ null`. Without this overload, the
        // only pointer-equality overloads are registered against
        // POINTER kind, not FUNCTION_PTR. The binary-op null-context
        // propagation in type_checker.cpp types the null literal as
        // the function_ptr itself when one operand is a function_ptr,
        // so a single (fn, fn) overload covers both fn-vs-fn and
        // fn-vs-null comparisons.
        if (callables_) {
            callables_->derivedTypeRegistered(t);
        }
    }
    return t;
}

TypeInfo::ConstPointer TypeRegistry::registerLambda(TypeInfo::Signature fields) {
    // See registerFunctionPointer for why we tolerate an empty
    // signature instead of asserting — the parser can hand us one
    // after an upstream type-resolution failure. Mirror the null-
    // guard the closure path already does for individual entries.
    if (fields.empty()) return nullptr;
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::LAMBDA);

    // Spelled and owned like a function_ptr (see there): module-qualified components,
    // BUILTIN ownership, so `lambda(Shape)->int` from two modules are two types.
    auto fieldName = [](TypeInfo::ConstPointer t) -> std::string {
        return (t && !t->name.empty()) ? moduleQualifiedSpelling(t) : std::string("<error>");
    };
    std::string name = "lambda(";
    for (size_t i = 1; i < fields.size(); ++i) {
        if (i > 1) name += ",";
        name += fieldName(fields[i]);
    }
    name += ")->";
    name += fieldName(fields[0]);

    setCallableValueShape(ptr, name, std::move(fields), traitBit(ISYM("CALLABLE")));
    const ISymbol key = ptr.name;
    return internNew(key, sym::BUILTIN, std::move(ptr)).first;
}

TypeInfo::ConstPointer TypeRegistry::registerClosure(TypeInfo::Signature fields, ISymbol module) {
    // No signature at all (not even a return type) comes from a parse that already failed,
    // `int closure = 1;` among them: no type, as registerLambda answers. An assert here vanished
    // in a release build and registered a closure type with no return type, which the checker's
    // `fields.types[0]` then read past the end of (compile() crashed on it).
    if (fields.empty()) return nullptr;
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::CLOSURE);

    // Null-guard each field: on malformed input (e.g. `closure(,) -> ...`
    // or a closure with no '->' clause), the parser may hand us a signature
    // with holes. Use `<error>` in the synthesized name instead of
    // dereferencing a null TypeInfo pointer.
    // Components module-qualified, as a function_ptr's are: the name is the key.
    auto fieldName = [](TypeInfo::ConstPointer t) -> std::string {
        return (t && !t->name.empty()) ? moduleQualifiedSpelling(t) : std::string("<error>");
    };
    std::string name = "closure(";
    for (size_t i = 1; i < fields.size(); ++i) {
        if (i > 1) name += ",";
        name += fieldName(fields[i]);
    }
    name += ")->";
    name += fieldName(fields[0]);

    ptr.name = ISymbol::intern(name.c_str(), name.size());
    ptr.module = module;
    ptr.fields.types = std::move(fields);
    ptr.size = sizeof(void*);  // Variable holds pointer to heap-allocated closure struct
    ptr.alignment = alignof(void*);
    ptr.flags = traitBit(ISYM("CALLABLE")) | traitBit(ISYM("HANDLE")) | traitBit(ISYM("HAS_CONSTRUCTOR")) | traitBit(ISYM("HAS_DESTRUCTOR")) | traitBit(ISYM("USER_DESTRUCTOR"));
    const ISymbol key = ptr.name;
    auto [t, inserted] = internNew(key, module, std::move(ptr));
    if (inserted && callables_) callables_->registerBuiltinLifecycle(t);
    return t;
}

// The ONE place a specialization's template name is derived from its spelling.
//
// Consumers (finding the template, asking "same template?") read
// `TypeInfo::genericBase` rather than deriving it themselves. Deriving it here,
// rather than having each creation site assign it, is deliberate: a field every
// caller must remember to set is a field somebody forgets. registerStruct and
// registerEnum are the only two functions
// that mint a STRUCT or ENUM TypeInfo, so setting it here covers every path that
// exists or will exist, including ones that build a specialization by hand.
//
// The name is a safe source HERE because this is where the name is being
// established; nothing is being recovered after the fact. `Array<int>` -> `Array`,
// `string` -> empty (not a specialization).
// Is this member type (a struct FIELD or an enum PAYLOAD) still unfinished, so
// that the aggregate holding it cannot be sized yet?
//
// Size 0 is not the answer on its own, because size 0 is overloaded three ways:
// a forward-declared type that has no layout yet, a placeholder that will be
// substituted (TYPE_PARAM, or a buffer whose length is an unresolved value
// parameter / comptime expression), and a `T<0>` buffer that is COMPLETE and
// genuinely occupies no bytes. Only the first two are reasons to defer.
//
// The discriminators are the marks the placeholder forms carry:
// `valueParamIndex >= 0` for an unresolved NTTP buffer `T<N>`, and a non-null
// `bufferSizeExpr` for a comptime-expression length.
//
// Shared by finalizeStruct and finalizeEnum because getting it wrong defers the
// aggregate FOREVER: it never receives a size, and it sits in `deferredTypes_`
// past the end of the compile as a raw TypeInfo* the next registry reset frees.
//
// A buffer of a stated length (`T<2>`) is as unfinished as its element: it takes its size
// when the element gets one (refreshDerivedLayouts). A struct or an enum that has been laid
// out has an alignment, though it may take no bytes (`struct Empty {}`).
static bool isIncompleteMemberType(TypeInfo::ConstPointer t) {
    if (!t || t->size != 0) return false;
    t = t->unwrap();
    switch (t->kind) {
        case TypeInfo::Kind::TYPE_PARAM: return false;
        case TypeInfo::Kind::BUFFER:
            return t->valueParamIndex >= 0 || t->bufferSizeExpr || isIncompleteMemberType(t->base);
        case TypeInfo::Kind::STRUCT:
        case TypeInfo::Kind::ENUM: return t->alignment == 0;
        default: return true;
    }
}

TypeInfo::ConstPointer TypeRegistry::registerStruct(std::string_view name, ISymbol module,
                                                    ISymbol genericBase) {
    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::STRUCT);
    ptr.name = ISymbol::intern(name.data(), name.size());
    ptr.module = module;
    ptr.flags = 0;
    ptr.genericBase = genericBase;

    const ISymbol key = ptr.name;
    auto [t, inserted] = internNew(key, module, std::move(ptr));
    TYPES_LOG("registerStruct: '" << name << "' module='" << (module.empty() ? "(none)" : module.c_str())
              << "' genericBase='" << (genericBase.empty() ? "(none)" : genericBase.c_str())
              << "' ptr=" << t << (inserted ? " (new)" : " (existing)")
              << " typeMap_addr=" << (void*)this << " moduleMap.size=" << typeMap_.at(key).size());
    return t;
}

// Fold an expression-sized buffer to a concrete one, or null when the expression
// cannot be evaluated under `bindings` yet. Extracted because THREE places need
// exactly this -- substitution, struct finalization, enum finalization -- and the
// consequence of them disagreeing is an aggregate deferred forever.
// Flatten a struct's field list, resolving any field-position `#if` under
// `bindings` and yielding only the declarations that survive.
//
// The construct arrives as a COMPTIME_IF because a field-position `#if` reuses the
// statement `parseComptimeIf` verbatim rather than growing a struct-body twin of
// it, so its branches are BLOCKs of statements and the declarations inside them are
// VAR_DECLs. Callers read through `Node::declName`/`declType`, which is why nothing
// needs rewriting to FIELD_DECL here.
//
// Evaluated with the SAME folder the deferred buffer length uses. A condition like
// `N <= 8` is an ordinary comptime integral expression -- `ComptimeCondEval` folds
// `<`/`<=`/`>=` to 1/0 -- so there is no second evaluator and no new plumbing: if a
// length can be folded under these bindings then so can a condition over the same
// parameters.
//
// NOTE the parser hands back a COMPTIME_IF even when it resolved the condition
// ITSELF (a concrete, non-generic struct): the taken branch is populated and the
// other is empty or null. Re-evaluating here is therefore correct for both cases
// and needs no flag distinguishing them -- a concrete condition folds to the same
// answer it folded to at parse time.
void TypeRegistry::flattenFieldDecls(
        const NodeList& decls,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        ISymbol writtenIn,
        std::vector<const Node*>& out,
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& outAliases) {
    for (const auto& d : decls) {
        if (!d) continue;
        if (d->kind == NodeKind::COMPTIME_IF) {
            int64_t taken = 0;
            const bool folded = d->comptimeIf.condition && comptimeFolder_
                && comptimeFolder_(*d->comptimeIf.condition, bindings, writtenIn, taken);
            // UNFOLDABLE IS LOUD-BY-OMISSION rather than silently picking a branch:
            // emitting the `then` side on a guess would give the struct a plausible
            // layout that is wrong. Dropping the fields instead surfaces
            // as "no member named X" at the use site, which names the struct.
            if (!folded) continue;
            const Node* branch = (taken != 0) ? d->comptimeIf.thenBranch.get()
                                              : d->comptimeIf.elseBranch.get();
            if (!branch) continue;
            for (const auto& a : branch->block.typeAliases) outAliases.push_back(a);
            flattenFieldDecls(branch->block.statements, bindings, writtenIn, out, outAliases);
            continue;
        }
        if (Node::isDeclaring(*d)) out.push_back(d.get());
    }
}

void TypeRegistry::applyTemplateAliases(
        const GenericTypeTemplate* tmpl,
        TypeInfo::ConstPointer result,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings) {
    if (!tmpl || !result || !tmpl->astTemplate || tmpl->kind != TypeInfo::Kind::STRUCT) return;
    // The decls are the flatten's real product; here only the aliases are wanted. Both
    // come out of the one walk because the same condition decides them: a
    // width-selecting `#if` whose fields survive while the alias naming their type
    // does not is exactly the split this feature exists to avoid.
    std::vector<const Node*> unusedDecls;
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> armAliases;
    flattenFieldDecls(tmpl->astTemplate->structDecl->fieldDecls, bindings, tmpl->module,
                      unusedDecls, armAliases);

    const auto& ownAliases = tmpl->astTemplate->structDecl->typeAliases;
    if (ownAliases.empty() && armAliases.empty()) return;
    auto* mut = const_cast<TypeInfo*>(result);
    using AliasList = std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>;
    const AliasList* lists[2] = { &ownAliases, &armAliases };
    for (const AliasList* list : lists) {
        for (const auto& [aliasName, aliasType] : *list) {
            mut->typeAliases.emplace_back(
                aliasName, substituteType(aliasType, bindings, tmpl->module, nullptr));
        }
    }
}

TypeInfo::ConstPointer TypeRegistry::tryFoldBufferSize(
    TypeInfo::ConstPointer type,
    TypeInfo::ConstPointer elemType,
    const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
    ISymbol writtenIn) {
    if (!type || !type->bufferSizeExpr) return nullptr;
    if (!comptimeFolder_) return nullptr;
    int64_t folded = 0;
    if (!comptimeFolder_(*type->bufferSizeExpr, bindings, writtenIn, folded) || folded < 0) return nullptr;
    return registerBuffer(elemType ? elemType : type->base, static_cast<size_t>(folded));
}

bool TypeRegistry::hasUnfoldedLength(TypeInfo::ConstPointer type) {
    for (; type; type = type->base) {
        if (type->kind == TypeInfo::Kind::BUFFER) {
            if (type->bufferSizeExpr) return true;
        } else if (type->kind != TypeInfo::Kind::CONST_ && type->kind != TypeInfo::Kind::POINTER
                   && type->kind != TypeInfo::Kind::RVALUEREF) {
            return false;
        }
    }
    return false;
}

TypeInfo::ConstPointer TypeRegistry::foldBufferLengths(TypeInfo::ConstPointer type, const LengthFolder& fold) {
    if (!hasUnfoldedLength(type)) return type;
    const auto base = foldBufferLengths(type->base, fold);
    if (type->kind == TypeInfo::Kind::CONST_) return registerConst(base);
    if (type->kind == TypeInfo::Kind::POINTER) return registerPointer(base);
    if (type->kind == TypeInfo::Kind::RVALUEREF) return registerRvalueRef(base);
    int64_t n = 0;
    if (type->bufferSizeExpr && fold(*type->bufferSizeExpr, n) && n >= 0)
        return registerBuffer(base, static_cast<size_t>(n));
    return rebuffer(type, base);
}

TypeInfo::ConstPointer TypeRegistry::foldWrittenLengths(TypeInfo::ConstPointer type, ISymbol writtenIn) {
    const FlatMap<ISymbol, TypeInfo::ConstPointer> noBindings;
    return foldBufferLengths(type, [&](const Node& e, int64_t& n) {
        return comptimeFolder_ && comptimeFolder_(e, noBindings, writtenIn, n);
    });
}

void TypeRegistry::finalizeStruct(TypeInfo::ConstPointer type, TypeInfo::Fields fields) {
    auto* mut = const_cast<TypeInfo*>(type);

    // FOLD BEFORE JUDGING COMPLETENESS. A NON-generic struct with an
    // expression-sized field (`u64<sizeof<int>()> f;`) never goes through
    // substitution -- there is nothing to substitute -- so without this the member
    // stays marked unresolved, the struct defers, and `finalizeDeferredTypes` only
    // retries finalization without re-folding: deferred forever. Empty bindings are
    // the right ones here; an expression needing a type or value parameter belongs
    // to a template and folds during its specialization instead.
    for (auto& t : fields.types) t = foldWrittenLengths(t, type->module);

    // Check for incomplete field types (forward-declared enums with size=0).
    // TYPE_PARAMs have size=0 but are placeholders, not incomplete types.
    bool hasIncompleteField = false;
    for (size_t i = 0; i < fields.types.size(); ++i) {
        if (isIncompleteMemberType(fields.types[i])) {
            hasIncompleteField = true;
            break;
        }
    }

    // THESE FIELDS SUPERSEDE ANY STILL DEFERRED. A struct first finalized with a field it
    // could not size (`int<len(TABLE)>` before TABLE's type is known) waits in deferredTypes_
    // holding THOSE fields, and finalizeDeferredTypes replays them: without dropping the entry,
    // the replay put back the unsized field after the type checker had re-finalized it sized.
    std::erase_if(deferredTypes_, [mut](const DeferredType& d) { return !d.isEnum && d.type == mut; });

    if (hasIncompleteField) {
        mut->fields = std::move(fields);
        DeferredType dt;
        dt.type = mut;
        dt.fields = mut->fields;
        dt.isEnum = false;
        deferredTypes_.push_back(std::move(dt));
        TYPES_LOG("finalizeStruct: DEFERRED '" << mut->name.c_str()
                  << "' — has incomplete field type");
        return;
    }

    mut->fields = std::move(fields);

    bool hasExplicitOffsets = false;
    for (size_t i = 1; i < mut->fields.offsets.size(); ++i) {
        if (mut->fields.offsets[i] > 0) { hasExplicitOffsets = true; break; }
    }

    size_t offset = 0;
    size_t maxAlignment = 1;
    for (size_t i = 0; i < mut->fields.size(); ++i) {
        auto fieldType = mut->fields.types[i];
        size_t align = fieldType->alignment ? fieldType->alignment : fieldType->size;
        if (!hasExplicitOffsets) {
            offset = (offset + align - 1) & ~(align - 1);
            mut->fields.offsets[i] = offset;
            offset += fieldType->size;
        } else {
            offset = mut->fields.offsets[i] + fieldType->size;
        }
        if (align > maxAlignment) maxAlignment = align;
    }
    mut->alignment = maxAlignment;
    mut->size = (offset + maxAlignment - 1) & ~(maxAlignment - 1);
    refreshDerivedLayouts(mut);

    TYPES_LOG("finalizeStruct: '" << mut->name.c_str() << "' module='"
              << (mut->module.empty() ? "-" : mut->module.c_str()) << "' size=" << mut->size
              << " fields=" << mut->fields.size() << [&] {
                  std::string s;
                  for (size_t i = 0; i < mut->fields.size(); ++i) {
                      TypeInfo::ConstPointer ft = mut->fields.types[i];
                      s += std::string(" ") + mut->fields.names[i].c_str() + ":"
                         + (ft ? ft->traceName() : std::string("null"));
                  }
                  return s;
              }());

    // A struct with managed fields but no user destructor still needs cleanup: give
    // it a synthesized glue destructor now (mirrors the finalizeEnum hook below). A
    // struct WITH a user destructor registers its glue in populateDtorCaches when the
    // dtor is seen (declared after the struct). registerStructLifecycle is idempotent
    // and aliases destructor_ to the user dtor for the no-managed-fields case.
    if (callables_ && needsCleanup(mut)) {
        // synthesizeCtors=false: dtor only here. Copy/move ctors carry the regular type
        // name and are synthesized at the post-typecheck sweep, when any hand-written
        // copy/move ctor (often declared after the struct) is already registered.
        callables_->registerStructLifecycle(mut, /*synthesizeCtors=*/false);
    }

    finalizeDeferredTypes();
}

void TypeRegistry::finalizeDeferredTypes() {
    if (deferredTypes_.empty()) return;

    // Move the list out — re-finalization may add new deferred entries
    auto pending = std::move(deferredTypes_);
    deferredTypes_.clear();

    for (auto& dt : pending) {
        if (dt.isEnum) {
            finalizeEnum(dt.type, dt.tagType, dt.variantNames, dt.payloadTypes);
        } else {
            finalizeStruct(dt.type, std::move(dt.fields));
        }
    }
}

TypeInfo::ConstPointer TypeRegistry::registerEnum(
    std::string_view name,
    TypeInfo::ConstPointer tagType,
    const std::vector<ISymbol>& variantNames,
    const std::vector<TypeInfo::ConstPointer>& payloadTypes,
    ISymbol module,
    ISymbol genericBase) {

    assert(variantNames.size() == payloadTypes.size() && "Variant names and payload types must match");

    ISymbol key = ISymbol::intern(name.data(), name.size());
    if (TypeInfo* existing = findInterned(key, module)) {
        // If forward-declared (no variants yet), finalize now
        if (existing->fields.names.empty() && !variantNames.empty()) {
            finalizeEnum(existing, tagType, variantNames, payloadTypes);
        }
        return existing;
    }

    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::ENUM);
    ptr.name = key;
    ptr.module = module;
    ptr.base = tagType;
    ptr.flags = TypeInfo::NONE;
    ptr.genericBase = genericBase;

    auto [t, inserted] = internNew(key, module, std::move(ptr));

    // Finalize immediately if variants are provided (normal path)
    if (!variantNames.empty()) {
        finalizeEnum(t, tagType, variantNames, payloadTypes);
    }

    TYPES_LOG("registerEnum: '" << name << "' module='" << (module.empty() ? "(none)" : module.c_str())
              << "' size=" << t->size << " ptr=" << t
              << (inserted ? " (new)" : " (existing)"));
    return t;
}

void TypeRegistry::finalizeEnum(TypeInfo* mut, TypeInfo::ConstPointer tagType,
    const std::vector<ISymbol>& variantNames,
    const std::vector<TypeInfo::ConstPointer>& writtenTypes) {

    // As finalizeStruct folds its fields': a non-generic payload's length has no other chance.
    std::vector<TypeInfo::ConstPointer> payloadTypes = writtenTypes;
    for (auto& t : payloadTypes) t = foldWrittenLengths(t, mut->module);

    // Check for incomplete payload types
    bool hasIncompletePayload = false;
    for (auto pt : payloadTypes) {
        if (pt && TypeInfo::isRealPayload(pt) && isIncompleteMemberType(pt)) {
            hasIncompletePayload = true;
            break;
        }
    }

    // RECORD THE VARIANTS BEFORE ANY DEFERRAL DECISION, exactly as
    // `finalizeStruct` assigns `mut->fields` before it defers.
    //
    // Deferring means "I cannot compute the SIZE yet", not "I do not know what
    // the variants are" -- those are separate facts and the variants are known
    // right here. Returning without them would leave a permanently variant-less
    // type, and everything downstream reads that as an empty enum: member lookup
    // fails with "Unknown enum member", and the module writer serializes
    // fieldCount 0 so every importer gets a variant-less, size-0 type and any
    // struct holding one is itself deferred forever.
    //
    // It only bites a type that is deferred and STAYS deferred: a generic
    // template instance whose payload is an unresolved value-param buffer
    // (`$0<vp:1>`).
    //
    // Assigned, not appended: a deferred type is re-finalized later through this
    // same function, and appending would duplicate every variant.
    mut->fields.names.clear();
    mut->fields.types.clear();
    mut->fields.offsets.clear();
    for (size_t i = 0; i < variantNames.size(); ++i) {
        mut->fields.names.push_back(variantNames[i]);
        mut->fields.types.push_back(payloadTypes[i]);
        mut->fields.offsets.push_back(i);
    }

    // These payloads supersede any still deferred, as finalizeStruct's fields do.
    std::erase_if(deferredTypes_, [mut](const DeferredType& d) { return d.isEnum && d.type == mut; });

    if (hasIncompletePayload) {
        for (size_t pi = 0; pi < payloadTypes.size(); pi++) {
            auto pt = payloadTypes[pi];
            if (pt && TypeInfo::isRealPayload(pt) && isIncompleteMemberType(pt)) {
                TYPES_LOG("  incomplete payload[" << pi << "]: '"
                          << pt->name.c_str() << "' kind=" << (int)pt->kind
                          << " size=" << pt->size << " ptr=" << (void*)pt);
            }
        }
        DeferredType dt;
        dt.type = mut;
        dt.tagType = tagType;
        dt.variantNames = variantNames;
        dt.payloadTypes = payloadTypes;
        dt.isEnum = true;
        deferredTypes_.push_back(std::move(dt));
        TYPES_LOG("finalizeEnum: DEFERRED '" << mut->name.c_str()
                  << "' — has incomplete payload type");
        return;
    }

    // (Variants were recorded above, before the deferral check.)

    size_t maxPayloadSize = 0;
    bool hasAnyPayload = false;
    for (auto payloadType : payloadTypes) {
        if (!payloadType) {
            throw std::runtime_error("finalizeEnum('" + std::string(mut->name.c_str()) +
                "'): variant payload is nullptr — use t_void for no-payload variants");
        }
        if (TypeInfo::isRealPayload(payloadType)) {
            hasAnyPayload = true;
            if (payloadType->size > maxPayloadSize) {
                maxPayloadSize = payloadType->size;
            }
        }
    }

    if (tagType) {
        // `base` IS the tag fact (tagType()/tagBytes() read it). Re-stamp it
        // here as well as in registerEnum: a forward declaration may have been
        // registered without one, and this is where the real tag arrives.
        mut->base = tagType;
        if (hasAnyPayload) {
            // Natural alignment (reference ch03): the payload at its own alignment after
            // the tag (TypeInfo::payloadOffset), the enum aligned to the wider of tag and
            // payload, its size a multiple of that so an array's every element is aligned.
            // enum-natural-align=0 restores the packed layout for an A/B: the tag's
            // alignment, the payload straight after it, small sizes rounded to a power of two.
            static const bool natural = kEnumNaturalAlign.asBool();
            if (natural) {
                mut->alignment = std::max(tagType->alignment, mut->maxPayloadAlignment());
                const size_t end = mut->payloadOffset() + maxPayloadSize;
                mut->size = (end + mut->alignment - 1) / mut->alignment * mut->alignment;
            } else {
                const size_t raw = tagType->size + maxPayloadSize;
                size_t rounded = raw;
                if (raw <= 8) {
                    rounded = 1;
                    while (rounded < raw) rounded <<= 1;
                }
                mut->size = rounded;
                mut->alignment = tagType->alignment;
            }
        } else {
            mut->size = tagType->size;
            mut->alignment = tagType->alignment;
        }
    } else {
        // tagType stays null -- tagBytes() reads 0 from that.
        mut->size = maxPayloadSize;
        size_t maxPayloadAlign = 1;
        for (auto payloadType : payloadTypes) {
            if (TypeInfo::isRealPayload(payloadType) && payloadType->alignment > maxPayloadAlign) {
                maxPayloadAlign = payloadType->alignment;
            }
        }
        mut->alignment = maxPayloadAlign;
    }
    refreshDerivedLayouts(mut);

    if (callables_) callables_->registerEnumIntrinsics(mut);

    // Enums cannot have a user destructor, so synthesize one for needsCleanup
    // enums here (at finalization — before any function body's IRGen reads
    // destructor_). This turns every enum-drop site into a single CALL instead
    // of the open-coded per-variant teardown. Fires for generic specializations
    // too: they all route through finalizeEnum. registerEnumLifecycle only
    // forward-declares the callables + sets destructor_ ; the bodies are synthesized
    // later by IRGen::synthesizeLifecycle. Computed before the call so we
    // check the payloads, not the HAS_DESTRUCTOR the call is about to set.
    if (callables_ && needsCleanup(mut)) {
        callables_->registerEnumLifecycle(mut);
    }

    {
        std::string varInfo;
        for (size_t vi = 0; vi < variantNames.size(); vi++) {
            if (vi > 0) varInfo += ", ";
            varInfo += std::string(variantNames[vi].c_str()) + "=" + std::to_string(vi);
            if (payloadTypes[vi] && TypeInfo::isRealPayload(payloadTypes[vi])) {
                varInfo += "(" + payloadTypes[vi]->traceName() +
                           " sz=" + std::to_string(payloadTypes[vi]->size) + ")";
            }
        }
        TYPES_LOG("finalizeEnum: '" << mut->name.c_str() << "' module='"
                  << (mut->module.empty() ? "-" : mut->module.c_str()) << "' size=" << mut->size
                  << " tagBytes=" << mut->tagBytes() << " alignment=" << mut->alignment
                  << " variants=" << variantNames.size() << " [" << varInfo << "]"
                  << " ptr=" << (void*)mut);
    }

    finalizeDeferredTypes();
}

TypeInfo::ConstPointer TypeRegistry::registerCoroutine(TypeInfo::ConstPointer yieldType, TypeInfo::ConstPointer messageType) {
    // Components module-qualified and BUILTIN ownership, as a function_ptr's: the name is the
    // key, and resume(), dead() and the rest, registered with the type, are visible to every unit.
    std::string name = "coroutine<";
    name += moduleQualifiedSpelling(yieldType);
    if (messageType) {
        name += ", ";
        name += moduleQualifiedSpelling(messageType);
    }
    name += ">";

    ISymbol key = ISymbol::intern(name.c_str(), name.size());
    if (TypeInfo* existing = findInterned(key, sym::BUILTIN)) return existing;

    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::COROUTINE);
    ptr.name = std::move(key);
    ptr.module = sym::BUILTIN;
    ptr.base = yieldType;
    ptr.size = sizeof(void*);
    ptr.alignment = alignof(void*);
    ptr.flags = traitBit(ISYM("HANDLE")) | traitBit(ISYM("HAS_CONSTRUCTOR")) | traitBit(ISYM("HAS_DESTRUCTOR")) | traitBit(ISYM("USER_DESTRUCTOR"));

    // Store message type in fields.types[0] if provided
    if (messageType) {
        ptr.fields.types.push_back(messageType);
    }

    const ISymbol coroKey = ptr.name;
    auto [t, inserted] = internNew(coroKey, sym::BUILTIN, std::move(ptr));
    if (inserted && callables_) callables_->registerCoroutineIntrinsics(t, yieldType);
    return t;
}

TypeInfo::ConstPointer TypeRegistry::registerExecutableResult(TypeInfo::ConstPointer yieldType) {
    const ISymbol base = sym::ID_EXECUTABLE_RESULT;
    std::string name = specializationSpelling(base, {yieldType});

    ISymbol key = ISymbol::intern(name.c_str(), name.size());
    if (TypeInfo* existing = findInterned(key, sym::BUILTIN)) return existing;

    std::vector<ISymbol> variantNames = {
        ISymbol::intern("Value"),
        ISymbol::intern("Done")
    };
    std::vector<TypeInfo::ConstPointer> payloadTypes = {
        yieldType,
        builtins_.t_void
    };

    return registerEnum(name, builtins_.t_u8, variantNames, payloadTypes, sym::BUILTIN, base);
}

TypeInfo::ConstPointer TypeRegistry::registerActor(const ISymbol& actorFuncName,
                                                    ISymbol module,
                                                    TypeInfo::ConstPointer messageType) {
    // Actor types share the same name namespace as functions, structs,
    // and enums (no two top-level decls can share a name in Phorm), so
    // the typeMap_ key is simply the function name.
    ISymbol key = actorFuncName;
    TYPES_LOG("registerActor: '" << actorFuncName.c_str()
              << "' module='" << (module.empty() ? "(none)" : module.c_str())
              << "' messageType=" << (const void*)messageType);
    auto it = typeMap_.find(key);
    if (it != typeMap_.end()) {
        // Specific-module match wins (cross-module register/declare path).
        auto mit = it->second.find(module);
        if (mit != it->second.end()) {
            // Already registered. If we now have a message type and the
            // existing entry doesn't, fill it in and register the per-actor
            // intrinsics that depend on it (parser-driven type-use sites
            // call with messageType=nullptr; the declaration-site call
            // populates it later).
            auto* existing = const_cast<TypeInfo*>(&mit->second);
            if (messageType && !existing->base) {
                existing->base = messageType;
                if (callables_) callables_->registerActorIntrinsics(existing, messageType);
            }
            return existing;
        }
        // `module` is always the declaring (or, for a forward use, the using) unit:
        // a type-use site resolves an imported actor itself,
        // so no "any module" match is needed here.
    }

    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::ACTOR);
    ptr.name = key;
    ptr.module = module;
    ptr.base = messageType;
    ptr.size = sizeof(void*);
    ptr.alignment = alignof(void*);
    ptr.flags = traitBit(ISYM("HANDLE")) | traitBit(ISYM("HAS_CONSTRUCTOR")) | traitBit(ISYM("HAS_DESTRUCTOR")) | traitBit(ISYM("USER_DESTRUCTOR"));

    auto [t, inserted] = internNew(key, module, std::move(ptr));
    if (inserted && callables_) {
        callables_->registerBuiltinLifecycle(t);
        // Register the per-actor send/alive/kill/wait_for_actor
        // overloads. send is gated on messageType inside
        // registerActorIntrinsics; the rest always register.
        callables_->registerActorIntrinsics(t, messageType);
    }
    return t;
}

TypeInfo::ConstPointer TypeRegistry::getActorType() {
    static const char* actorName = "actor";
    ISymbol key = ISymbol::intern(actorName, strlen(actorName));

    if (TypeInfo* existing = findInterned(key, sym::BUILTIN)) return existing;

    TypeInfo ptr = TypeInfo::create(TypeInfo::Kind::ACTOR);
    ptr.name = std::move(key);
    ptr.module = sym::BUILTIN;
    ptr.base = nullptr;
    ptr.size = sizeof(void*);
    ptr.alignment = alignof(void*);
    ptr.flags = traitBit(ISYM("BUILTIN"));

    const ISymbol actorTypeKey = ptr.name;
    return internNew(actorTypeKey, sym::BUILTIN, std::move(ptr)).first;
}

TypeInfo::ConstPointer TypeRegistry::getTypeParam(size_t index) {
    if (index < typeParamPool_.size())
        return typeParamPool_[index];

    // Create TYPE_PARAMs up to the requested index
    for (size_t i = typeParamPool_.size(); i <= index; i++) {
        // Synthetic name "$0", "$1", etc. — can't collide with user identifiers
        std::string synName = "$" + std::to_string(i);
        ISymbol sym = ISymbol::intern(synName);

        TypeInfo tp = TypeInfo::create(TypeInfo::Kind::TYPE_PARAM);
        tp.name = sym;
        tp.base = nullptr;
        tp.size = 1;        // Placeholder size (non-zero so buffer count arithmetic works)
        tp.alignment = 1;
        tp.flags = TypeInfo::NONE;
    
        typeParamPool_.push_back(internNew(sym, sym::NO_MODULE, std::move(tp)).first);
    }
    return typeParamPool_[index];
}

// Legacy named TYPE_PARAM — only for special placeholders like __caller_return_type
TypeInfo::ConstPointer TypeRegistry::registerTypeParam(ISymbol name) {
    auto it = typeMap_.find(name);
    if (it != typeMap_.end()) {
        auto mit = it->second.find(sym::NO_MODULE);
        if (mit != it->second.end() && mit->second.kind == TypeInfo::Kind::TYPE_PARAM)
            return &mit->second;
    }

    TypeInfo tp = TypeInfo::create(TypeInfo::Kind::TYPE_PARAM);
    tp.name = name;
    tp.base = nullptr;
    tp.size = 1;
    tp.alignment = 1;
    tp.flags = TypeInfo::NONE;

    return internNew(name, sym::NO_MODULE, std::move(tp)).first;
}

TypeInfo::ConstPointer TypeRegistry::registerSOB(TypeInfo::ConstPointer structType, size_t count) {
    // Build name: "StructName__SOB_1024"
    std::string name = std::string(structType->name.c_str()) + "__SOB_" + std::to_string(count);
    ISymbol mod = structType->module;

    // Check cache
    ISymbol key = ISymbol::intern(name.c_str(), name.size());
    if (TypeInfo* existing = findInterned(key, mod)) return existing;

    // Build fields: for each field T → T<count>
    TypeInfo::Fields newFields;
    for (size_t i = 0; i < structType->fields.size(); ++i) {
        auto bufferType = registerBuffer(structType->fields.types[i], count);
        newFields.push_back(structType->fields.names[i], bufferType, 0);
    }

    auto result = registerStruct(name, mod, ISymbol());
    finalizeStruct(result, std::move(newFields));
    return result;
}

void TypeRegistry::registerTypeAlias(ISymbol alias, ISymbol module, TypeInfo::ConstPointer target) {
    aliasMap_[alias][module] = target;
}

void TypeRegistry::registerGenericTypeAlias(GenericTypeAlias alias, ISymbol module) {
    alias.module = module;
    ISymbol name = alias.name;
    genericAliasMap_[name].insert_or_assign(module, std::move(alias));
}

bool TypeRegistry::addGenericAliasSpecialization(ISymbol name, ISymbol module,
                                                 GenericTypeAliasSpecialization spec) {
    auto byName = genericAliasMap_.find(name);
    if (byName == genericAliasMap_.end()) return false;
    auto inModule = byName->second.find(module);
    if (inModule == byName->second.end()) return false;
    GenericTypeAlias& alias = inModule->second;
    if (alias.typeParams.empty() || spec.pattern.size() != alias.typeParams.size()) return false;
    alias.specializations.push_back(std::move(spec));
    return true;
}

const GenericTypeAlias* TypeRegistry::genericTypeAliasOf(ISymbol name, ISymbol module) const {
    auto byName = genericAliasMap_.find(name);
    if (byName == genericAliasMap_.end()) return nullptr;
    auto inModule = byName->second.find(module);
    return inModule == byName->second.end() ? nullptr : &inModule->second;
}

const GenericTypeAlias* TypeRegistry::findGenericTypeAliasIn(ISymbol name,
                                                             const VisibleSet& visible,
                                                             std::vector<ISymbol>* ambiguousModules) const {
    auto it = genericAliasMap_.find(name);
    if (it == genericAliasMap_.end()) return nullptr;
    const GenericTypeAlias* found = nullptr;
    size_t matches = 0;
    for (const auto& [mod, alias] : it->second) {
        if (!visible.count(mod)) continue;
        found = &alias;
        ++matches;
    }
    if (matches <= 1) return found;
    if (ambiguousModules)
        for (const auto& [mod, alias] : it->second)
            if (visible.count(mod)) ambiguousModules->push_back(mod);
    return nullptr;
}

std::vector<const GenericTypeAlias*> TypeRegistry::genericTypeAliasesOf(ISymbol module) const {
    std::vector<const GenericTypeAlias*> out;
    for (const auto& [name, byModule] : genericAliasMap_)
        if (auto mit = byModule.find(module); mit != byModule.end()) out.push_back(&mit->second);
    // Canonical order: the map's iteration order varies run to run, and the export
    // interns the names in this order.
    std::sort(out.begin(), out.end(), [](const GenericTypeAlias* a, const GenericTypeAlias* b) {
        return symbolNameLess(a->name, b->name);
    });
    return out;
}

// A template is nameable from `visible` when its module is visible and it is not another
// module's private one (the template counterpart of a callable's privateToModule).
bool templateVisible(ISymbol module, const GenericTypeTemplate& tmpl, const VisibleSet& visible) {
    return visible.count(module) && (!tmpl.privateToModule || module == visible.unit);
}

bool TypeRegistry::isTypeNameIn(ISymbol name, const VisibleSet& visible) const {
    auto anyVisible = [&visible](const auto& byModule) {
        for (const auto& [mod, v] : byModule)
            if (visible.count(mod)) return true;
        return false;
    };
    if (auto it = typeMap_.find(name); it != typeMap_.end())
        for (const auto& [mod, ti] : it->second)
            if (visible.count(mod) && typeNameableIn(&ti, visible)) return true;
    if (hasGenericTemplateIn(name, visible)) return true;
    if (auto it = aliasMap_.find(name); it != aliasMap_.end() && anyVisible(it->second)) return true;
    if (auto it = genericAliasMap_.find(name); it != genericAliasMap_.end() && anyVisible(it->second)) return true;
    return false;
}


// Clone registration commented out: clone = byte-copy + constructor call.
// Custom clone can be re-enabled if the constructor approach proves insufficient.
// void TypeRegistry::setStructClone(TypeInfo::ConstPointer type, const ISymbol& functionName) {
//     if (type && type->kind == TypeInfo::Kind::STRUCT) {
//         structClones_[type] = functionName;
//     }
// }
//
// bool TypeRegistry::hasClone(TypeInfo::ConstPointer type) const {
//     if (!type || type->kind != TypeInfo::Kind::STRUCT) return false;
//     return structClones_.find(type) != structClones_.end();
// }
//
// ISymbol TypeRegistry::getCloneName(TypeInfo::ConstPointer type) const {
//     auto it = structClones_.find(type);
//     return (it != structClones_.end()) ? it->second : ISymbol();
// }

bool TypeRegistry::hasUserDestructor(TypeInfo::ConstPointer type) const noexcept {
    return (type->unwrap()->flags & bits_.USER_DESTRUCTOR) != 0;
}

TypeRegistry::ConstructorFacts TypeRegistry::constructorFacts(TypeInfo::ConstPointer type,
                                                              const TypeInfo::Signature& sig,
                                                              bool deleted, bool synthesized) const {
    ConstructorFacts f;
    // A SYNTHESIZED copy/move ctor is not a declared constructor: its home registers it
    // with only HAS_COPY_CTOR / HAS_MOVE_CTOR, so an importer must too, or the type's
    // flags (has_constructor<T>, converting-ctor lookup) differ by module.
    if (!synthesized) f.flags |= bits_.HAS_CONSTRUCTOR;
    // Signature convention: sig[0] is the return type T; sig[1..] are user args; a no-parameter
    // function is encoded as [T, void], the void at sig[1] being a sentinel that disambiguates
    // "T-returning, no params" from "no-return, T param". A bare [T] of size 1 is never produced.
    if (sig.size() != 2 || !sig[1]) return f;   // any other parameterized ctor: HAS_CONSTRUCTOR alone
    const TypeInfo* p = sig[1];
    if (p == builtins().t_void) {
        // Default ctor: T() -> T
        f.hasSlot = true;
        f.slot = TypeInfo::LifecycleSlot::DefaultCtor;
        f.flags |= bits_.HAS_DEFAULT_CTOR;
    // `unwrap()` on the pointee, because `T(const T* src)` is a copy constructor
    // too -- and the better spelling, since a copy has no business mutating its
    // source. Compared raw, `const T*` has a pointee of `CONST_(T)`, which never
    // equals the bare type, so the declaration would register as an ordinary
    // overload and `T b = a;` silently do a FIELD COPY instead of calling it -- for
    // a type that owns a resource, a double free.
    } else if (p->isPointer() && p->base && p->base->unwrap() == type) {
        // Copy ctor: T(T* src) -> T
        if (deleted) {
            // Deleted: derive NONCOPYABLE and leave copyCtor / HAS_COPY_CTOR unset.
            // Both matter. Caching the pointer would hand emitFieldCopy something to
            // call, and setting the trait would satisfy isCopyable's hasCopyConstructor
            // arm -- either one would quietly re-permit the copy the author forbade.
            // The declaration still registers as a callable, so overload resolution
            // finds it; it just never becomes THE copy ctor.
            f.flags |= bits_.NONCOPYABLE;
            return f;
        }
        f.hasSlot = true;
        f.slot = TypeInfo::LifecycleSlot::CopyCtor;
        f.flags |= bits_.HAS_COPY_CTOR;
        // Which source a hand-written one takes; a synthesized one is the memberwise copy, which
        // copyMayDropConst reads off the fields.
        if (!synthesized) f.flags |= p->base->isConst() ? bits_.COPY_FROM_CONST : bits_.COPY_FROM_MUTABLE;
        if (kLifecycleDebug)
            std::fprintf(stderr, "[LIFECYCLE] copy-source %s: src=%s synthesized=%d -> %s\n", type->traceName().c_str(),
                         p->traceName().c_str(), (int)synthesized,
                         synthesized ? "fields decide" : p->base->isConst() ? "COPY_FROM_CONST" : "COPY_FROM_MUTABLE");
    } else if (p->isRvalueRef() && p->base == type) {
        // Move ctor: T(T&& src) -> T
        f.hasSlot = true;
        f.slot = TypeInfo::LifecycleSlot::MoveCtor;
        f.flags |= bits_.HAS_MOVE_CTOR;
    }
    return f;
}

uint64_t TypeRegistry::traitBit(ISymbol name) const {
    auto it = traitTable_.find(name);
    return (it != traitTable_.end()) ? it->second : 0;
}

uint64_t TypeRegistry::registerTrait(ISymbol name) {
    if (traitTable_.count(name)) return 0;  // Already exists
    if (traitTable_.size() >= 64) return 0; // Out of bits
    uint64_t bit = 1ULL << traitTable_.size();
    traitTable_[name] = bit;
    return bit;
}

std::vector<ISymbol> TypeRegistry::getUserDefinedTraits() const {
    std::vector<ISymbol> result;
    for (const auto& [name, bit] : traitTable_) {
        if (bit >= (1ULL << BUILTIN_TRAIT_COUNT)) {
            result.push_back(name);
        }
    }
    std::sort(result.begin(), result.end(), symbolNameLess);   // traitTable_ is hashed
    return result;
}

std::vector<ISymbol> TypeRegistry::getUserTraitNames(TypeInfo::ConstPointer type) const {
    return getUserTraitNamesForFlags(type->flags);
}

std::vector<ISymbol> TypeRegistry::getUserTraitNamesForFlags(uint64_t flags) const {
    std::vector<ISymbol> result;
    uint64_t userBits = flags & ~builtinTraitMask();
    if (userBits == 0) return result;
    for (const auto& [name, bit] : traitTable_) {
        if ((userBits & bit) != 0) {
            result.push_back(name);
        }
    }
    std::sort(result.begin(), result.end(), symbolNameLess);   // traitTable_ is hashed
    return result;
}

bool TypeRegistry::addGenericTemplateTraits(ISymbol name, ISymbol module, uint64_t bits) {
    auto* tmpl = findGenericTemplate(name, module);
    if (!tmpl) return false;
    genericTemplateTraits_[name][module] |= bits;
    // Retro-apply. specializeGenericType ORs the marks in as it mints each
    // specialization, which covers everything created after this call -- but a
    // module can easily use `Array<int>` before the `#addTrait<T>` line is
    // reached, and a mark whose effect depended on source order would be a worse
    // trap than no mark at all.
    for (const auto& [args, specialized] : tmpl->specializations) {
        (void)args;
        if (specialized) addTypeFlags(specialized, bits);
    }
    return true;
}

uint64_t TypeRegistry::genericTemplateTraits(ISymbol name, ISymbol module) const {
    auto it = genericTemplateTraits_.find(name);
    if (it == genericTemplateTraits_.end()) return 0;
    auto mit = it->second.find(module);
    return mit == it->second.end() ? 0 : mit->second;
}


uint64_t TypeRegistry::builtinTraitMask() const {
    return (1ULL << BUILTIN_TRAIT_COUNT) - 1;
}

void TypeRegistry::addTypeFlags(TypeInfo::ConstPointer type, uint64_t flags) {
    // We own the types in typeMap_, so const_cast is safe here
    auto* mutableType = const_cast<TypeInfo*>(type);
    mutableType->flags |= flags;
    if (auto derived = derivedTraits_.find(type); derived != derivedTraits_.end()) derived->second &= ~flags;

    propagateTemplateFlagsToSpecializations(type, flags);
}

std::string TypeRegistry::settableTraitBits(ISymbol traitName, uint64_t& bits) const {
    bits = traitBit(traitName);
    if (bits == 0) return "unknown trait '" + std::string(traitName.c_str()) + "'";
    // NONCOPYABLE is DERIVED from a deleted copy constructor, never marked by hand.
    // Allowing the mark would reintroduce the contradiction the derivation exists to
    // rule out -- a type both marked non-copyable and carrying a copy ctor, reachable
    // in either declaration order.
    if (bits == bits_.NONCOPYABLE)
        return "'NONCOPYABLE' is derived from the type's constructors and "
               "cannot be set by hand; delete the copy constructor instead";
    if (isTraitDerived(bits))
        return "'" + std::string(traitName.c_str()) + "' is declared with `requires` and cannot be "
               "set by hand; define the functions it requires";
    // PINNED implies NONCOPYABLE and NONMOVABLE. An object whose address has been
    // observed can be neither duplicated nor relocated, and a move IS a relocation
    // (memcpy the bytes to the destination, zero the source). So `#addTrait T
    // "PINNED"` is the single mark an address-sensitive type carries. Both are
    // derived here rather than hand-set, so the guard above still holds.
    if (bits == bits_.PINNED) bits |= bits_.NONCOPYABLE | bits_.NONMOVABLE;
    return {};
}

void TypeRegistry::addDerivedTraits(TypeInfo::ConstPointer type, uint64_t bits) {
    const uint64_t fresh = bits & ~type->flags;
    const uint64_t before = derivedTraitsOf(type);
    addTypeFlags(type, bits);
    if (before | fresh) derivedTraits_[type] = before | fresh;
}

uint64_t TypeRegistry::derivedTraitsOf(TypeInfo::ConstPointer type) const {
    const auto own = derivedTraits_.find(type);
    uint64_t bits = own == derivedTraits_.end() ? 0 : own->second;
    if (!type->genericBase.empty())
        if (const auto* tmpl = findGenericTemplate(type->genericBase, type->module))
            if (const auto shared = derivedTraits_.find(tmpl->templateTypeInfo); shared != derivedTraits_.end())
                bits |= shared->second;
    return bits;
}

void TypeRegistry::propagateTemplateFlagsToSpecializations(
    TypeInfo::ConstPointer templateType, uint64_t flags) {
    if (!templateType || !flags) return;

    for (auto& [name, moduleMap] : genericTemplates_) {
        for (auto& [mod, tmpl] : moduleMap) {
            if (tmpl.templateTypeInfo == templateType) {
                for (auto& [typeArgs, specType] : tmpl.specializations) {
                    if (specType && specType != templateType) {
                        auto* mut = const_cast<TypeInfo*>(specType);
                        uint64_t before = mut->flags;
                        mut->flags |= flags;
                        if (mut->flags != before) {
                            TYPES_LOG("propagateFlags: '"
                                      << specType->name.c_str() << "' flags 0x"
                                      << std::hex << before << " -> 0x" << mut->flags << std::dec);
                        }
                    }
                }
            }
        }
    }
}

void TypeRegistry::propagateTemplateIteratorTypeToSpecializations(
    TypeInfo::ConstPointer templateType, TypeInfo::ConstPointer templateIterType) {
    if (!templateType || !templateIterType) return;
    TYPES_LOG("propagateIter: template '" << templateType->name.c_str() << "' ptr=" << templateType
              << " iter '" << templateIterType->name.c_str() << "'");

    for (auto& [name, moduleMap] : genericTemplates_) {
        for (auto& [mod, tmpl] : moduleMap) {
            if (tmpl.templateTypeInfo != templateType) continue;
            TYPES_LOG("propagateIter:   owner '" << name.c_str() << "' with " << tmpl.specializations.size()
                      << " specialization(s)");
            for (auto& [typeArgs, specType] : tmpl.specializations) {
                if (!specType || specType == templateType) continue;
                if (specType->iteratorType) {   // already substituted
                    TYPES_LOG("propagateIter:   '" << specType->name.c_str() << "' already has iterator '"
                              << specType->iteratorType->name.c_str() << "'");
                    continue;
                }
                if (typeArgs.size() != tmpl.typeParams.size()) continue;

                // Rebuild bindings exactly as specializeGenericType does:
                // both synthetic ($0) and user-facing (T) keys.
                FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;
                for (size_t i = 0; i < typeArgs.size(); ++i) {
                    bindings[getTypeParam(i)->name] = typeArgs[i];
                    bindings[tmpl.typeParams[i]] = typeArgs[i];
                }
                // The traits too, as deriveSpecializationIteratorType gives them: given only
                // the iterator type, a `Run<int>` specialized before `begin`/`end` were
                // registered read as not iterable, and since its iterator type was already
                // set the derivation never ran to supply them.
                adoptTemplateIteration(specType, templateType,
                                       substituteType(templateIterType, bindings, tmpl.module, nullptr));
                TYPES_LOG("propagateIter: '" << specType->name.c_str()
                          << "' iteratorType -> '"
                          << (specType->iteratorType ? specType->iteratorType->name.c_str() : "null")
                          << "'");
            }
        }
    }
}

// Structural unification of a generic template's parameterized TypeInfo
// (e.g. Array<$0>, whose TYPE_PARAM leaves are named $0/$1/…) against a
// concrete specialization (e.g. Array<ReMatch>).  Records $N -> concrete
// bindings.  Best-effort: walks pointers, const, buffers, genericTypeArgs,
// and struct fields pairwise; an unmatched leaf is simply not bound.
// Name-agnostic — works for any generic struct, not just Array/string.
static void unifyTemplateBindings(
    TypeInfo::ConstPointer paramType, TypeInfo::ConstPointer concreteType,
    FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings) {
    if (!paramType || !concreteType) return;
    if (paramType == concreteType) return;

    if (paramType->kind == TypeInfo::Kind::TYPE_PARAM) {
        bindings[paramType->name] = concreteType;
        return;
    }
    if (paramType->base && concreteType->base) {
        // pointer / const / buffer / rvalue-ref all carry base
        unifyTemplateBindings(paramType->base, concreteType->base, bindings);
    }
    if (!paramType->genericTypeArgs.empty() &&
        paramType->genericTypeArgs.size() == concreteType->genericTypeArgs.size()) {
        for (size_t i = 0; i < paramType->genericTypeArgs.size(); ++i)
            unifyTemplateBindings(paramType->genericTypeArgs[i],
                                  concreteType->genericTypeArgs[i], bindings);
    }
    // Fall back to field-wise unification (the concrete side of a
    // deserialized specialization has empty genericTypeArgs, so its
    // element type is only recoverable through its fields).
    if (paramType->fields.size() == concreteType->fields.size()) {
        for (size_t i = 0; i < paramType->fields.size(); ++i)
            unifyTemplateBindings(paramType->fields.types[i],
                                  concreteType->fields.types[i], bindings);
    }
}

static bool typeHasTypeParam(TypeInfo::ConstPointer t,
                             FlatSet<const TypeInfo*>& seen) {
    if (!t || !seen.insert(t).second) return false;
    if (t->kind == TypeInfo::Kind::TYPE_PARAM) return true;
    if (typeHasTypeParam(t->base, seen)) return true;
    for (auto* a : t->genericTypeArgs)
        if (typeHasTypeParam(a, seen)) return true;
    for (auto* f : t->fields.types)
        if (typeHasTypeParam(f, seen)) return true;
    return false;
}

void TypeRegistry::deriveSpecializationIteratorType(TypeInfo::ConstPointer specType) {
    if (!specType || specType->iteratorType) return;
    ISymbol baseName = specType->genericBase;
    if (baseName.empty()) return;  // not a generic specialization

    // A specialization lives in its template's module, which names the template exactly.
    const GenericTypeTemplate* tmpl = findGenericTemplate(baseName, specType->module);
    if (!tmpl) return;
    auto* ti = tmpl->templateTypeInfo;
    if (!ti || ti == specType || !ti->iteratorType) return;

    FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;
    unifyTemplateBindings(ti, specType, bindings);
    if (bindings.empty()) return;

    auto derived = substituteType(ti->iteratorType, bindings, tmpl->module, nullptr);
    FlatSet<const TypeInfo*> seen;
    if (!derived || typeHasTypeParam(derived, seen)) return;

    adoptTemplateIteration(specType, ti, derived);
    TYPES_LOG("deriveSpecIter: '" << specType->name.c_str()
              << "' iteratorType -> '" << derived->name.c_str()
              << "' (template '" << ti->name.c_str() << "')");
}

void TypeRegistry::adoptTemplateIteration(TypeInfo::ConstPointer specType, TypeInfo::ConstPointer templateType,
                                          TypeInfo::ConstPointer iterType) {
    const_cast<TypeInfo*>(specType)->iteratorType = iterType;
    const uint64_t inherited = templateType->flags & ~bits_.BUILTIN;
    if (inherited) addTypeFlags(specType, inherited);
}

// Static type predicate: can this type potentially require cleanup?
bool TypeRegistry::needsDrop(TypeInfo::ConstPointer type) {
    if (!type) return false;

    // Unwrap const
    if (type->isConst() && type->base) {
        type = type->base;
    }

    // Primitives and pointers (size <= 8) never need drop
    // Coroutines and actors are handle types (int64_t IDs)
    // but they have associated state that needs cleanup
    if (type->isCoroutine()) return true;
    if (type->kind == TypeInfo::Kind::ACTOR) return true;

    // A type with a destructor needs drop regardless of size — e.g. ThinArray<T>
    // is one 8-byte pointer but owns heap, and any small struct with a
    // user/synthesized destructor must run it. Checked before the size<=8
    // early-out below. (No Array-name special-case.)
    if (hasDestructor(type)) return true;

    // Note: pointers themselves don't need drop - they just hold addresses
    if (type->size <= 8) return false;

    // Strings (the string module's String) have heap buffers — handled by hasDestructor() check
    // (no special case needed: String is the string module's struct with a destructor)

    // Closures have environment pointers that may need cleanup
    if (type->kind == TypeInfo::Kind::CLOSURE) return true;

    // Structs need drop if any field potentially needs drop
    if (type->kind == TypeInfo::Kind::STRUCT) {
        for (const auto& fieldType : type->fields.types) {
            if (needsDrop(fieldType)) return true;
        }
        return false;
    }

    // Enums need drop if any payload potentially needs drop
    if (type->isEnum()) {
        for (const auto& payloadType : type->fields.types) {
            if (payloadType && needsDrop(payloadType)) return true;
        }
        return false;
    }

    return false;
}

// --- Generic type template management ---

void TypeRegistry::registerGenericType(ISymbol name, std::vector<ISymbol> typeParams,
                                        std::unique_ptr<Node> astTemplate, TypeInfo::Kind kind,
                                        ISymbol module) {
    GenericTypeTemplate tmpl;
    tmpl.name = name;
    tmpl.module = module;
    tmpl.typeParams = std::move(typeParams);
    tmpl.astTemplate = std::move(astTemplate);
    tmpl.kind = kind;
    TYPES_LOG("registerGenericType: '" << name.c_str() << "' module='" << (module.empty() ? "(none)" : module.c_str())
              << "' kind=" << (kind == TypeInfo::Kind::STRUCT ? "STRUCT" : "ENUM")
              << " typeParams=" << tmpl.typeParams.size());
    if (const auto* replaced = findGenericTemplate(name, module)) forgetDeferredBodies(*replaced);
    genericTemplates_[name].insert_or_assign(module, std::move(tmpl));
}

GenericTypeTemplate* TypeRegistry::findGenericTemplate(ISymbol name, ISymbol module) {
    auto it = genericTemplates_.find(name);
    if (it == genericTemplates_.end()) return nullptr;
    auto mit = it->second.find(module);
    return mit != it->second.end() ? &mit->second : nullptr;
}

const GenericTypeTemplate* TypeRegistry::findGenericTemplate(ISymbol name, ISymbol module) const {
    auto it = genericTemplates_.find(name);
    if (it == genericTemplates_.end()) return nullptr;
    auto mit = it->second.find(module);
    return mit != it->second.end() ? &mit->second : nullptr;
}

GenericTypeTemplate* TypeRegistry::findGenericTemplateIn(ISymbol name,
                                                         const VisibleSet& visible,
                                                         std::vector<ISymbol>* ambiguousModules) {
    auto it = genericTemplates_.find(name);
    if (it == genericTemplates_.end()) return nullptr;
    GenericTypeTemplate* found = nullptr;
    size_t matches = 0;
    for (auto& [mod, tmpl] : it->second) {
        if (!templateVisible(mod, tmpl, visible)) continue;
        found = &tmpl;
        ++matches;
    }
    if (matches <= 1) return found;
    if (ambiguousModules)
        for (auto& [mod, tmpl] : it->second)
            if (templateVisible(mod, tmpl, visible)) ambiguousModules->push_back(mod);
    return nullptr;
}

bool TypeRegistry::hasGenericTemplateIn(ISymbol name, const VisibleSet& visible) const {
    auto it = genericTemplates_.find(name);
    if (it == genericTemplates_.end()) return false;
    for (const auto& [mod, tmpl] : it->second)
        if (templateVisible(mod, tmpl, visible)) return true;
    return false;
}

std::vector<const GenericTypeTemplate*> TypeRegistry::genericTemplatesOf(ISymbol module) const {
    std::vector<const GenericTypeTemplate*> out;
    for (const auto& [name, byModule] : genericTemplates_)
        if (auto mit = byModule.find(module); mit != byModule.end()) out.push_back(&mit->second);
    // Canonical order, as genericTypeAliasesOf: the export interns names in this order.
    std::sort(out.begin(), out.end(), [](const GenericTypeTemplate* a, const GenericTypeTemplate* b) {
        return symbolNameLess(a->name, b->name);
    });
    return out;
}

Node* TypeRegistry::addGenericCtor(ISymbol genericName, ISymbol module, std::unique_ptr<Node> ctorAst) {
    auto* tmpl = findGenericTemplate(genericName, module);
    if (!tmpl) return nullptr;
    tmpl->ctorTemplates.push_back(std::move(ctorAst));
    return tmpl->ctorTemplates.back().get();
}

Node* TypeRegistry::addGenericDtor(ISymbol genericName, ISymbol module, std::unique_ptr<Node> dtorAst) {
    auto* tmpl = findGenericTemplate(genericName, module);
    if (!tmpl) return nullptr;
    tmpl->dtorTemplates.push_back(std::move(dtorAst));
    return tmpl->dtorTemplates.back().get();
}

void TypeRegistry::deferGenericBody(Node* decl, std::shared_ptr<AstDeserializeContext> ctx,
                                    std::vector<uint8_t> bodyBytes) {
    // insert_or_assign: a node freed with its registry entry left behind could share an
    // address with this one, and the fresh registration is the truth.
    deferredBodies_.insert_or_assign(decl, DeferredBody{decl, decl->functionDecl->name, std::move(ctx),
                                                        std::move(bodyBytes)});
}

// A template's ctor / dtor ASTs are about to be freed. Their deferred entries must go with
// them: a later declaration allocated at a freed address would otherwise decode the dead
// function's body (e.g. a deleted `atomic(atomic<T>* src)` overload reusing the address
// of `atomic(T initial)` would decode its body and fail on `initial`).
void TypeRegistry::forgetDeferredBodies(const GenericTypeTemplate& tmpl) {
    for (const auto& ctor : tmpl.ctorTemplates) deferredBodies_.erase(ctor.get());
    for (const auto& dtor : tmpl.dtorTemplates) deferredBodies_.erase(dtor.get());
}

void TypeRegistry::releaseGenericTemplateAsts() {
    for (auto& [name, moduleMap] : genericTemplates_) {
        for (auto& [module, tmpl] : moduleMap) {
            tmpl.astTemplate.reset();
            tmpl.ctorTemplates.clear();
            tmpl.dtorTemplates.clear();
        }
    }
    pendingCtorDtors_.clear();
    heldBackCtorDtors_.clear();
    deferredBodies_.clear();
}

void TypeRegistry::ensureGenericBody(const Node* decl) {
    if (!decl || decl->functionDecl->body) return;
    // Nothing deferred means the pmod recorded no body: a declaration that has none, such
    // as a deleted overload (`function<T> atomic(atomic<T>* src) -> atomic<T> = delete;`).
    auto it = deferredBodies_.find(decl);
    if (it == deferredBodies_.end()) return;
    DeferredBody deferred = std::move(it->second);
    deferredBodies_.erase(it);
    // An entry that outlived its declaration (a free point that skipped forgetDeferredBodies)
    // would decode another function's body into this one.
    if (deferred.name != decl->functionDecl->name) {
        throw std::runtime_error(std::string("ensureGenericBody: stale deferred body -- entry for '")
            + deferred.name.c_str() + "' found at the address of '" + decl->functionDecl->name.c_str() + "'");
    }
    size_t offset = 0;
    deferred.decl->functionDecl->body =
        Node::deserialize(deferred.bytes.data(), offset, deferred.bytes.size(), *deferred.ctx);
    if (!deferred.decl->functionDecl->body || offset != deferred.bytes.size()) {
        throw std::runtime_error(std::string("ensureGenericBody: '") + decl->functionDecl->name.c_str()
            + "' deferred body did not decode to exactly its " + std::to_string(deferred.bytes.size())
            + " bytes (decoded " + std::to_string(offset) + ")");
    }
}

// ONE WALK, for TypeChecker's function signatures and for struct bodies alike, so neither can
// lack a case the other has (a generic struct's `const T*` field, its `T::element_type` field).
// The checker passes its function-side value parameters in `fnValueParams`; everyone else nullptr.
TypeInfo::ConstPointer TypeRegistry::substituteType(
    TypeInfo::ConstPointer type,
    const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
    ISymbol module, const FlatMap<size_t, int64_t>* fnValueParams) {
    static thread_local int subst_depth = 0;   // per-thread: concurrent module front-ends
    subst_depth++;
    if (subst_depth > 100) {
        TYPES_LOG("substituteType: ABORTING — infinite recursion detected, type='"
                  << (type ? type->name.c_str() : "null") << "'");
        subst_depth--;
        return type;
    }
    struct DepthGuard { ~DepthGuard() { subst_depth--; } } guard;

    if (!type) return type;
    auto sub = [&](TypeInfo::ConstPointer t) {
        return substituteType(t, bindings, module, fnValueParams);
    };

    // The RAW kind, never isTypeParam(): that unwraps const and T&&, so `const T` and `T&&` would
    // be taken for T and looked up under their wrapped names, which miss -- and the wrappers
    // below would never be reached. Each wrapper substitutes its base and re-wraps.
    if (type->kind == TypeInfo::Kind::TYPE_PARAM) {
        auto it = bindings.find(type->name);
        return it != bindings.end() ? it->second : type;
    }

    if (type->kind == TypeInfo::Kind::RVALUEREF) {
        auto newBase = sub(type->base);
        return (newBase == type->base) ? type : registerRvalueRef(newBase);
    }

    // Without this a const parameter substitutes to ITSELF: `const View<$0>` stays generic in a
    // concrete signature, and the scorer drops a candidate deduction had already accepted.
    if (type->isConst()) {
        auto newBase = sub(type->base);
        return (newBase == type->base) ? type : registerConst(newBase);
    }

    // Array<T> is a generic struct — handled by the struct substitution path below.

    if (type->isPointer()) {
        auto newBase = sub(type->base);
        return (newBase == type->base) ? type : registerPointer(newBase);
    }

    // An NTTP value parameter folds to the constant it was bound to, through TWO channels. By
    // NAME, out of `bindings`: a TYPE-side value parameter, aliased in as `$vp:i` by
    // bindTypeValueParams (a generic struct's ctor/dtor sees its own PREALLOC this way; missed,
    // `pool<string,4>` would leak every heap shelf). By INDEX, out of
    // `fnValueParams`: a FUNCTION-side value parameter, inferred from an argument's buffer
    // length at the call site.
    if (type->kind == TypeInfo::Kind::VALUE_PARAM) {
        auto bit = bindings.find(type->name);
        if (bit != bindings.end() && bit->second) return bit->second;
        if (fnValueParams) {
            auto vit = fnValueParams->find(static_cast<size_t>(type->valueParamIndex));
            if (vit != fnValueParams->end())
                return registerValueConst(static_cast<size_t>(vit->second));
        }
        return type;   // not bound yet; stays foldable
    }

    if (type->isBuffer()) {
        auto newBase = sub(type->base);
        // A value-param buffer `T<N>`. Its element count is not carried on the type (size 0 =
        // unresolved); it comes from what N was bound to. Two sources, as for a bare value
        // parameter above: in a generic STRUCT body the type's Nth argument, a VALUE_CONST in
        // `bindings`; in a generic FUNCTION, N inferred from an argument's buffer length, in
        // `fnValueParams`. This is where a non-type parameter becomes a concrete layout.
        size_t vpIdx = 0;
        if (valueParamBufferIndex(type, vpIdx)) {
            if (fnValueParams) {
                auto vit = fnValueParams->find(vpIdx);
                if (vit != fnValueParams->end())
                    return registerBuffer(newBase, static_cast<size_t>(vit->second));
            }
            auto it = bindings.find(getTypeParam(vpIdx)->name);
            if (it != bindings.end() && it->second && it->second->isValueConst()) {
                return registerBuffer(newBase, it->second->valueConst());
            }
            // Still unbound (a partially-applied or nested template): keep it
            // unresolved rather than folding to a bogus zero-length buffer.
            return rebuffer(type, newBase);
        }

        // An EXPRESSION length (`u64<(N + 63) / 64>`, `T<SOME_CONST>`), the general case of the
        // bare value parameter above, folded under these same bindings by the folder the
        // type-checker installed -- comptime evaluation is its job, not the registry's.
        //
        // A DEFERRED SIZE CARRIES ITS EXPRESSION ACROSS SUBSTITUTION, never its sentinel length:
        // `elementCount()` on an unresolved buffer is 0, so re-registering with it would bake a
        // legal ZERO-LENGTH buffer -- `T<SOME_CONST>` inside a generic would become `int<0>`, a
        // silent wrong answer where the same spelling outside a generic is an error. Unfolded,
        // it stays unresolved on the SUBSTITUTED element
        // type, so `isIncompleteMemberType` still defers a struct holding it and checkVarDecl's
        // last-chance pass can fold it or report it.
        if (type->bufferSizeExpr) {
            if (auto folded = tryFoldBufferSize(type, newBase, bindings, module)) return folded;
        }
        return rebuffer(type, newBase);
    }

    // T::alias_name -- resolve after substituting the type parameter
    if (type->kind == TypeInfo::Kind::SCOPED_TYPE_ALIAS) {
        auto resolved = sub(type->base);
        if (resolved == type->base) return type;  // no substitution happened
        auto alias = resolved->getTypeAlias(type->scopedAliasName);
        if (alias) return alias;
        // Still unresolved -- re-wrap with new base
        return registerScopedTypeAlias(resolved, type->scopedAliasName);
    }

    // Alias<args> deferred for its specialization -- expanded with the arguments substituted,
    // or deferred again while they still hold parameters.
    if (type->kind == TypeInfo::Kind::ALIAS_APPLY) {
        std::vector<TypeInfo::ConstPointer> args;
        bool changed = false;
        for (TypeInfo::ConstPointer a : type->genericTypeArgs) {
            args.push_back(sub(a));
            changed = changed || args.back() != a;
        }
        if (!changed) return type;
        const GenericTypeAlias* alias = genericTypeAliasOf(type->genericBase, type->module);
        if (!alias) {
            throw std::runtime_error("type alias '" + std::string(type->genericBase.c_str()) + "' of module '" +
                                     type->module.c_str() + "' is not registered where '" + type->name.c_str() +
                                     "' is expanded");
        }
        return specializeGenericAlias(*alias, args);
    }

    // Callable types: substitute param types and return type
    if (type->kind == TypeInfo::Kind::CLOSURE || type->kind == TypeInfo::Kind::LAMBDA ||
        type->kind == TypeInfo::Kind::FUNCTION_PTR) {
        TypeInfo::Signature newFields;
        bool changed = false;
        for (auto ft : type->fields.types) {
            auto s = sub(ft);
            newFields.push_back(s);
            if (s != ft) changed = true;
        }
        if (!changed) return type;
        if (type->kind == TypeInfo::Kind::CLOSURE) return registerClosure(std::move(newFields), type->module);
        if (type->kind == TypeInfo::Kind::LAMBDA) return registerLambda(std::move(newFields));
        return registerFunctionPointer(std::move(newFields));
    }

    // Handle struct/enum types from generic templates (e.g., Box<T> → Box<int>). NOT gated on
    // hasUnresolvedTypeParams(): that sees TYPE_PARAMs only, and a struct whose open argument is
    // a value parameter must substitute too; a concrete one comes back unchanged from the walk.
    if (type->kind == TypeInfo::Kind::STRUCT || type->kind == TypeInfo::Kind::ENUM) {
        {
            ISymbol baseName = type->genericBase;
            if (!baseName.empty()) {
                // A specialization lives in its template's module (specializeGenericType
                // registers it there), so that module names the template exactly.
                ISymbol resolvedModule = type->module;
                GenericTypeTemplate* tmpl = findGenericTemplate(baseName, resolvedModule);
                std::vector<TypeInfo::ConstPointer> probeArgs;
                if (!tmpl && !type->genericTypeArgs.empty() &&
                    substituteGenericArgs(type->genericTypeArgs, probeArgs,
                                          [&](TypeInfo::ConstPointer a) { return sub(a); })) {
                    // Substituting needs the template: returning the type unchanged would leave a
                    // body specialized over `S<$0>` (fields of the bare parameter) whenever
                    // the template had not reached this compile.
                    throw std::runtime_error(std::string("substituteType: '") + type->name.c_str() +
                                             "' needs template '" + baseName.c_str() + "' of module '" +
                                             resolvedModule.c_str() + "', which this compile does not have");
                }
                if (tmpl && !type->genericTypeArgs.empty()) {
                    // STRUCTURAL: substitute the stored type arguments, never ones
                    // re-derived by parsing the type's name.
                    //
                    // `genericTypeArgs` is the authoritative list and is
                    // carried across a `.pmod`, so it is populated for imported
                    // specializations too. Recursion handles nesting at any depth
                    // for free, because a nested generic argument takes this
                    // same branch.
                    std::vector<TypeInfo::ConstPointer> newTypeArgs;
                    bool changed = substituteGenericArgs(
                        type->genericTypeArgs, newTypeArgs,
                        [&](TypeInfo::ConstPointer a) { return sub(a); });
                    if (!changed) return type;
                    if (newTypeArgs.size() == tmpl->typeParams.size()) {
                        auto result = specializeGenericType(baseName, resolvedModule, newTypeArgs);
                        if (result) return result;
                    }
                }
            }
        }
    }

    return type;
}

// Bind a ctor/dtor template's value params from the SPECIALIZED TYPE's arguments
// and realise them as comptime consts at the top of the cloned body, exactly as
// function specialization does. Returns false if any value param is not bound to
// a VALUE_CONST here, meaning this template is not specializable from the type
// alone and the caller should leave it for the on-demand call-site path.
//
// The distinction is which SIDE the value param belongs to. `Array(T<N> buf)` is
// a value param of the CONSTRUCTOR: N comes from a call argument, is unknowable
// from `Array<char>`, and eagerly substituting it collapses `T<N>` to `<0>` and
// strands a bare `N` in the body. A `pool<T, PREALLOC>` ctor/dtor's PREALLOC is a
// value param of the TYPE: it is already in `bindings` as the specialization's
// own argument, so it can and must be bound right here -- without this a generic
// destructor over an NTTP struct never specializes at all, and the type silently
// gets only the compiler's automatic field cleanup (a pool destroys only its
// inline segment and leaks every heap shelf).
static bool bindTypeValueParams(
    Node* cloned,
    const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
    TypeInfo::ConstPointer t_size_t,
    TypeRegistry& types,
    FlatMap<ISymbol, TypeInfo::ConstPointer>& outBindings) {
    outBindings = bindings;
    auto& vps = cloned->functionDecl->valueParams;
    if (vps.empty()) return true;
    for (auto vp : vps) {
        auto it = bindings.find(vp);
        if (it == bindings.end() || !it->second || !it->second->isValueConst()) {
            CTORDTOR_LOG("  bindTypeValueParams FAIL vp='" << vp.c_str() << "' "
                         << (it == bindings.end() ? "(not in bindings)"
                             : (it->second ? it->second->name.c_str() : "(null)")));
            return false;
        }
    }
    // Bridge the two spellings of the same parameter. The BODY names it
    // `PREALLOC`, but the SIGNATURE carries it as the placeholder type `$vp:0`
    // (`pool<$0, $vp:0>*`), and substituteType resolves a generic's arguments by
    // looking their names up in exactly this map. Without the alias the signature
    // substitutes to `pool<Tracked, $vp:0>*` -- a partial type -- and the
    // destructor gets registered against that instead of `pool<Tracked, 4>`, so
    // the real specialization silently has no user destructor at all.
    for (size_t i = 0; i < vps.size(); ++i) {
        outBindings[types.registerValueParam(i)->name] = bindings.find(vps[i])->second;
    }
    if (cloned->functionDecl->body && cloned->functionDecl->body->kind == NodeKind::BLOCK) {
        std::vector<int64_t> values;
        for (auto vp : vps) values.push_back(static_cast<int64_t>(bindings.find(vp)->second->valueConst()));
        prependValueParamConsts(*cloned->functionDecl->body, vps, values, t_size_t);
    }
    vps.clear();
    return true;
}

void TypeRegistry::pushCtorDtorTemplates(
    GenericTypeTemplate* tmpl,
    const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
    TypeInfo::ConstPointer specialized) {

    // Skip if any binding contains unresolved type params — these are partial
    // specializations from generic struct bodies (e.g., Array<UMapBucket<$0,$1>>).
    // Ctor/dtor will be re-pushed when real types are provided.
    for (const auto& [name, type] : bindings) {
        if (type && type->hasUnresolvedTypeParams()) return;
    }

    for (auto& ctorAst : tmpl->ctorTemplates) {
        useTallyMarkUsed(UseTally::IMPORTED_AST, ctorAst.get());
        // (A const-source copy constructor that cannot compile for this specialization is
        // dropped when the pending list drains, TypeChecker::processPendingCtorDtor-
        // Specializations: whether it can is only known once every constructor is declared.)
        ensureGenericBody(ctorAst.get());
        // NTTP: a value-param ctor (e.g. the `Array(T<N> buf)`
        // converting ctor) cannot be specialized from the constructed
        // type alone — N is bound from a call argument, not from
        // `Array<char>`. Eager type-only substitution here would
        // collapse `T<N>` to `<0>` and leave a bare `N` in the body
        // ("Undefined variable 'N'"). It specializes on-demand at the
        // call site (trySpecializeGeneric → finalizeSpecialization,
        // which infers N and injects the `size_t <name> = <v>;` const).
        auto cloned = ctorAst->clone();
        // A value param of the TYPE (`pool<T, PREALLOC>`) is bound here from the
        // specialization's own arguments; one belonging to the CONSTRUCTOR is
        // not, and still defers to the call site as described above.
        FlatMap<ISymbol, TypeInfo::ConstPointer> ctorBindings;
        if (!bindTypeValueParams(cloned.get(), bindings, builtins().t_size_t,
                                 *this, ctorBindings)) {
            CTORDTOR_LOG("SKIP value-param ctor template '"
                         << ctorAst->functionDecl->name.c_str() << "'");
            continue;
        }
        // The cloned AST's `name` is already the type's base name (set by
        // parseFunctionDecl when the constructor was originally parsed —
        // `function<T> Array(…) -> Array<T>` has name `Array`). Don't
        // overwrite it.
        auto oldFuncType = cloned->functionDecl->type;
        // THE CONSTRUCTOR'S PARAMETERS ARE ITS OWN, bound by what it returns, not by position
        // from the type's: `function<T> span(const Array<T> a) -> span<const T>` builds
        // `span<const int>` with T = int, and cannot build `span<int>` at all. Bound by
        // position, `span<const int>` gave it T = const int and formed `Array<const int>`,
        // whose copy and destructor cannot compile, at every mention of the type.
        if (specialized && !oldFuncType->fields.types.empty()) {
            const TypeInfo::ConstPointer ret = oldFuncType->fields.types[0];
            const TypeInfo::ConstPointer built = specialized->unwrap();
            if (ret && !ret->genericTypeArgs.empty() &&
                ret->genericTypeArgs.size() == built->genericTypeArgs.size()) {
                FlatMap<ISymbol, TypeInfo::ConstPointer> byReturn;
                if (!matchTypePattern(ret, built, byReturn)) {
                    CTORDTOR_LOG("SKIP ctor template returning '" << ret->name.c_str()
                                 << "', which is not '" << built->name.c_str() << "'");
                    continue;
                }
                for (const auto& [param, type] : byReturn) ctorBindings[param] = type;
            }
        }
        TypeInfo::Signature newSig;
        bool ownTypeParam = false;
        for (auto t : oldFuncType->fields.types) {
            // ctorBindings, not bindings: it carries the `$vp:i` aliases so a
            // value param in the SIGNATURE resolves to its constant.
            auto sub = substituteType(t, ctorBindings, tmpl->module, nullptr);
            CTORDTOR_LOG("  push ctor sig: " << (t ? t->name.c_str() : "NULL")
                         << " -> " << (sub ? sub->name.c_str() : "NULL"));
            if (sub && sub->hasUnresolvedTypeParams()) ownTypeParam = true;
            newSig.push_back(sub);
        }
        // A TYPE param of the constructor's own is the value-param case again: the
        // converting `function<T, U> Net(const Net<U>* src) -> Net<T>` takes U from its
        // argument, which `Net<double>` does not name. Substituted from the type alone it
        // would keep `$1`, and its body would be checked -- and fail -- at every `Net<...>`
        // in the program. It specializes on demand at the call site, which deduces U.
        if (ownTypeParam) {
            CTORDTOR_LOG("SKIP ctor template with its own type param '"
                         << ctorAst->functionDecl->name.c_str() << "'");
            continue;
        }
        cloned->functionDecl->type = registerFunctionPointer(newSig);
        cloned->functionDecl->typeParams.clear();
        CTORDTOR_LOG("push ctor: " << cloned->functionDecl->type->name.c_str()
                     << " module=" << tmpl->module.c_str());
        // A specialization knows all its facts from inception: its template declares them. So
        // the traits this constructor gives it are set NOW, by the one rule (constructorFacts),
        // as the destructor's are below; the callable is registered when the queue drains. Set
        // only then, a type whose USER_DESTRUCTOR was already known read as not copyable (no
        // copy ctor, and not memberwise), and so did everything holding it.
        if (specialized)
            addTypeFlags(specialized, constructorFacts(specialized->unwrap(), newSig, cloned->functionDecl->deleted,
                                                       /*synthesized=*/false).flags);
        pendingCtorDtors_.push_back({std::move(cloned), ctorBindings, tmpl->dependencyGlobals, tmpl->module,
                                     instantiationSite});
    }

    pushDtorTemplates(tmpl, bindings, specialized, 0);
}

// A preceding alias can have cached a concrete type before the parser reaches
// its destructor. Queue only the new declaration for such types. Imported ASTs
// are different: the reader still has to attach their deferred bodies.
void TypeRegistry::addParsedGenericDtor(GenericTypeTemplate* tmpl, std::unique_ptr<Node> dtorAst) {
    const size_t first = tmpl->dtorTemplates.size();
    tmpl->dtorTemplates.push_back(std::move(dtorAst));
    std::vector<TypeInfo::ConstPointer> existing;
    for (const auto& [args, spec] : tmpl->specializations) {
        if (spec && spec != tmpl->templateTypeInfo && !spec->hasUnresolvedTypeParams() &&
            spec->genericTypeArgs.size() == tmpl->typeParams.size())
            existing.push_back(spec);
    }
    std::sort(existing.begin(), existing.end(), [](TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
        return a->traceName() < b->traceName();
    });
    for (auto spec : existing) {
        FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;
        for (size_t i = 0; i < tmpl->typeParams.size(); ++i) {
            bindings[getTypeParam(i)->name] = spec->genericTypeArgs[i];
            bindings[tmpl->typeParams[i]] = spec->genericTypeArgs[i];
        }
        pushDtorTemplates(tmpl, bindings, spec, first);
    }
}

void TypeRegistry::pushDtorTemplates(GenericTypeTemplate* tmpl,
    const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
    TypeInfo::ConstPointer specialized, size_t first) {
    for (size_t i = first; i < tmpl->dtorTemplates.size(); ++i) {
        auto& dtorAst = tmpl->dtorTemplates[i];
        useTallyMarkUsed(UseTally::IMPORTED_AST, dtorAst.get());
        ensureGenericBody(dtorAst.get());
        auto cloned = dtorAst->clone();
        FlatMap<ISymbol, TypeInfo::ConstPointer> dtorBindings;
        if (!bindTypeValueParams(cloned.get(), bindings, builtins().t_size_t,
                                 *this, dtorBindings)) {
            CTORDTOR_LOG("SKIP value-param dtor template");
            continue;
        }
        // The cloned AST's `name` is already KW_DESTRUCTOR (set by
        // parseDestructorDecl). Don't overwrite.
        auto oldFuncType = cloned->functionDecl->type;
        TypeInfo::Signature newSig;
        for (auto t : oldFuncType->fields.types) {
            auto sub = substituteType(t, dtorBindings, tmpl->module, nullptr);
            CTORDTOR_LOG("  push dtor sig: " << (t ? t->name.c_str() : "NULL")
                         << " -> " << (sub ? sub->name.c_str() : "NULL"));
            newSig.push_back(sub);
        }
        cloned->functionDecl->type = registerFunctionPointer(newSig);
        cloned->functionDecl->typeParams.clear();
        CTORDTOR_LOG("push dtor: " << cloned->functionDecl->type->name.c_str()
                     << " module=" << tmpl->module.c_str());
        pendingCtorDtors_.push_back({std::move(cloned), dtorBindings, tmpl->dependencyGlobals, tmpl->module,
                                     instantiationSite});

        // DECLARE OWNERSHIP NOW, rather than letting it be discovered when the queue is
        // drained. A destructor template means every specialization of this type owns,
        // and `needsCleanup` is asked that question long before the drain happens.
        //
        // Why it matters: the queue is drained at statement and splice BOUNDARIES, but a
        // specialization can be created MID-BODY -- `T[] a;` inside a generic function
        // materializes `Array<int>` while pass 2 is already running, after the boundary
        // drain. Without this flag such a type answers needsCleanup=false, and
        // `needsCleanup` is the ONLY evidence of ownership for a container whose fields are
        // raw pointers and sizes (`Array<T>`: a `T*`, a length, a capacity), so the field
        // recursion finds nothing: `move()` inside a generic function would reject
        // `Array<int>` as having no ownership semantics.
        // (A type owning via a MANAGED FIELD needs no flag -- the recursion answers for it.)
        //
        // The flag is set only when a dtor specialization is actually QUEUED, so the
        // invariant stays "flag set => a destructor is queued or already registered"; the
        // NTTP-skip path above deliberately leaves it alone.
        // USER_DESTRUCTOR too, at the same moment: the type has a destructor of its own (the
        // template's), which managesStorage and memberwise-copyability ask about. Known only
        // when the destructor's callable was first registered, the answer depended on what a
        // compile had served or drained by then -- the borrow inference asked before it in one
        // compile and after it in another, and inferred different facts for the same body.
        if (specialized) addTypeFlags(specialized, traitBit(ISYM("HAS_DESTRUCTOR")) | traitBit(ISYM("USER_DESTRUCTOR")));
    }
}

TypeInfo::ConstPointer TypeRegistry::specializeGenericAlias(
    const GenericTypeAlias& alias, const std::vector<TypeInfo::ConstPointer>& args) {
    if (args.size() != alias.typeParams.size()) {
        throw std::runtime_error("specializeGenericAlias: '" + std::string(alias.name.c_str()) + "' takes "
            + std::to_string(alias.typeParams.size()) + " type arguments, given " + std::to_string(args.size()));
    }
    // Which specialization applies is settled by the arguments' shapes, so it waits for them.
    if (!alias.specializations.empty()) {
        for (TypeInfo::ConstPointer a : args)
            if (a && a->hasUnresolvedParams()) return registerAliasApply(alias.name, alias.module, args);
    }
    // The most specific matching specialization: the one whose pattern has the most structure
    // (nodes that are not placeholders), as C++ orders partial specializations for the common
    // case of one more specific than another.
    auto structure = [](TypeInfo::ConstPointer t) {
        int n = 0;
        std::vector<TypeInfo::ConstPointer> work{t};
        while (!work.empty()) {
            TypeInfo::ConstPointer x = work.back();
            work.pop_back();
            if (!x || x->kind == TypeInfo::Kind::TYPE_PARAM) continue;
            ++n;
            if (x->base) work.push_back(x->base);
            for (TypeInfo::ConstPointer g : x->genericTypeArgs) work.push_back(g);
            if (x->kind == TypeInfo::Kind::FUNCTION_PTR || x->kind == TypeInfo::Kind::CLOSURE ||
                x->kind == TypeInfo::Kind::LAMBDA)
                for (TypeInfo::ConstPointer f : x->fields.types) work.push_back(f);
        }
        return n;
    };
    const GenericTypeAliasSpecialization* best = nullptr;
    FlatMap<ISymbol, TypeInfo::ConstPointer> bestBindings;
    int bestScore = -1;
    bool tie = false;
    for (const GenericTypeAliasSpecialization& spec : alias.specializations) {
        FlatMap<ISymbol, TypeInfo::ConstPointer> b;
        bool matches = true;
        for (size_t i = 0; i < args.size() && matches; ++i) matches = matchTypePattern(spec.pattern[i], args[i], b);
        if (!matches) continue;
        int score = 0;
        for (TypeInfo::ConstPointer p : spec.pattern) score += structure(p);
        if (score > bestScore) {
            best = &spec;
            bestBindings = std::move(b);
            bestScore = score;
            tie = false;
        } else if (score == bestScore) {
            tie = true;
        }
    }
    if (best && tie) {
        std::string spelled;
        for (size_t i = 0; i < args.size(); ++i) spelled += (i ? ", " : "") + moduleQualifiedSpelling(args[i]);
        throw std::runtime_error("type alias '" + std::string(alias.name.c_str()) + "<" + spelled +
                                 ">' matches two of its specializations, neither more specific");
    }
    // A specialization whose target names its own alias (`using<T> X<T*> = X<T**>;`) would
    // expand without end.
    thread_local int depth = 0;
    struct Depth {
        int& d;
        explicit Depth(int& x) : d(x) { ++d; }
        ~Depth() { --d; }
    } nested(depth);
    if (depth > 64) {
        throw std::runtime_error("type alias '" + std::string(alias.name.c_str()) +
                                 "' expands through itself without end");
    }
    if (best) return substituteType(best->target, bestBindings, alias.module, nullptr);
    // The alias's own target. A target that is itself a generic alias (`using<T> SqliteResult =
    // SqlResult<T>;`) was expanded when it was parsed, or deferred, and substitution expands it.
    FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;
    for (size_t i = 0; i < args.size(); ++i) bindings[getTypeParam(i)->name] = args[i];
    return substituteType(alias.target, bindings, alias.module, nullptr);
}

TypeInfo::ConstPointer TypeRegistry::registerAliasApply(ISymbol aliasName, ISymbol module,
                                                        const std::vector<TypeInfo::ConstPointer>& args) {
    TypeInfo app = TypeInfo::create(TypeInfo::Kind::ALIAS_APPLY);
    const std::string spelled = specializationSpelling(aliasName, args);
    app.name = ISymbol::intern(spelled.c_str(), spelled.size());
    app.module = module;
    app.genericBase = aliasName;
    app.genericTypeArgs = args;
    app.size = 0;
    const ISymbol key = app.name;
    return internNew(key, module, std::move(app)).first;
}

bool TypeRegistry::matchTypePattern(TypeInfo::ConstPointer pattern, TypeInfo::ConstPointer concrete,
                                    FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings) {
    if (!pattern || !concrete) return pattern == concrete;
    // A value parameter (`$vp:0` in `pool<$0, $vp:0>`) binds its constant as a type
    // parameter binds its type.
    if (pattern->kind == TypeInfo::Kind::TYPE_PARAM ||
        (pattern->kind == TypeInfo::Kind::VALUE_PARAM && concrete->kind == TypeInfo::Kind::VALUE_CONST)) {
        auto [it, inserted] = bindings.emplace(pattern->name, concrete);
        return inserted || it->second == concrete;
    }
    if (pattern == concrete) return true;
    if (pattern->kind != concrete->kind) return false;
    switch (pattern->kind) {
        case TypeInfo::Kind::CONST_:
        case TypeInfo::Kind::POINTER:
        case TypeInfo::Kind::RVALUEREF:
            return matchTypePattern(pattern->base, concrete->base, bindings);
        case TypeInfo::Kind::BUFFER:
            return pattern->size / std::max<size_t>(pattern->base ? pattern->base->size : 1, 1) ==
                       concrete->size / std::max<size_t>(concrete->base ? concrete->base->size : 1, 1) &&
                   matchTypePattern(pattern->base, concrete->base, bindings);
        case TypeInfo::Kind::FUNCTION_PTR:
        case TypeInfo::Kind::CLOSURE:
        case TypeInfo::Kind::LAMBDA:
            if (pattern->fields.types.size() != concrete->fields.types.size()) return false;
            for (size_t i = 0; i < pattern->fields.types.size(); ++i)
                if (!matchTypePattern(pattern->fields.types[i], concrete->fields.types[i], bindings)) return false;
            return true;
        default:
            // A generic's specialization: the same template, its arguments matched pairwise.
            // Any other type matches only itself, which `pattern == concrete` answered.
            if (pattern->genericBase.empty() || pattern->genericBase != concrete->genericBase ||
                pattern->module != concrete->module ||
                pattern->genericTypeArgs.size() != concrete->genericTypeArgs.size())
                return false;
            for (size_t i = 0; i < pattern->genericTypeArgs.size(); ++i)
                if (!matchTypePattern(pattern->genericTypeArgs[i], concrete->genericTypeArgs[i], bindings))
                    return false;
            return true;
    }
}

void TypeRegistry::recordTemplateTypeInfo(GenericTypeTemplate* tmpl, ISymbol name, ISymbol module,
                                          const std::vector<TypeInfo::ConstPointer>& concreteTypes,
                                          TypeInfo::ConstPointer result) {
    if (tmpl->templateTypeInfo) return;
    for (auto t : concreteTypes)
        if (!t || t->kind != TypeInfo::Kind::TYPE_PARAM) return;
    // Normalized to the canonical params ($0, $1, ...), so that Array<$1> from an outer
    // HMap<K,V> context becomes Array<$0>, Array's own first param.
    bool canonical = true;
    for (size_t i = 0; i < concreteTypes.size(); ++i) {
        if (concreteTypes[i] != getTypeParam(i)) { canonical = false; break; }
    }
    if (canonical) {
        tmpl->templateTypeInfo = result;
        return;
    }
    std::vector<TypeInfo::ConstPointer> canonicalParams;
    for (size_t i = 0; i < concreteTypes.size(); ++i) canonicalParams.push_back(getTypeParam(i));
    if (auto canonicalResult = specializeGenericType(name, module, canonicalParams))
        tmpl->templateTypeInfo = canonicalResult;
}

TypeInfo::ConstPointer TypeRegistry::specializeGenericType(
    ISymbol name, ISymbol module,
    const std::vector<TypeInfo::ConstPointer>& concreteTypes) {

    auto* tmpl = findGenericTemplate(name, module);
    if (!tmpl) {
        TYPES_LOG("specializeGenericType: '" << name.c_str() << "' module='" << (module.empty() ? "(none)" : module.c_str())
                  << "' — template not found");
        return nullptr;
    }

    if (concreteTypes.size() != tmpl->typeParams.size()) return nullptr;
    useTallyMarkUsed(UseTally::IMPORTED_AST, tmpl->astTemplate.get());

    // Check specialization cache
    auto cacheIt = tmpl->specializations.find(concreteTypes);
    if (cacheIt != tmpl->specializations.end()) {
        TYPES_LOG("specializeGenericType: '" << name.c_str() << "' — cache hit, ptr=" << cacheIt->second);
        return cacheIt->second;
    }

    // Build type bindings: both synthetic ($0) and user-facing (T) keys
    FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;
    for (size_t i = 0; i < tmpl->typeParams.size(); ++i) {
        bindings[getTypeParam(i)->name] = concreteTypes[i];        // $0 → concrete
        bindings[tmpl->typeParams[i]] = concreteTypes[i];          // T → concrete
    }

    // Result<int,moda.Thing> and Result<int,modb.Thing> are two types.
    std::string specializedName = specializationSpelling(name, concreteTypes);

    TypeInfo::ConstPointer result = nullptr;

    // Reuse an existing specialization -- made here, or imported from a module that
    // already specialized it (a user module exporting umap<int,string>): pointer
    // equality depends on it. Every specialization lives in its TEMPLATE's module (made
    // here below, or read from a pmod entry carrying type->module), so that is where to look.
    {
        auto specSym = ISymbol::intern(specializedName);
        result = get(specSym, tmpl->module);
        if (result) {
            TYPES_LOG("specializeGenericType: '" << specializedName << "' — reusing existing, ptr=" << result);
            if (result->genericTypeArgs.empty()) {
                const_cast<TypeInfo*>(result)->genericTypeArgs = concreteTypes;
            }
            tmpl->specializations[concreteTypes] = result;

            // Re-push templates so the type checker registers this specialization's
            // ctor/dtor callables if they are not registered yet.
            pushCtorDtorTemplates(tmpl, bindings, result);

            recordTemplateTypeInfo(tmpl, name, module, concreteTypes, result);

            // A reused specialization (e.g. one deserialized from a .pmod via
            // registerStruct) never went through the new-specialization path
            // below, so it may be missing the template's ITERABLE flag and
            // iteratorType.  Re-derive them now that the template's traits are
            // established, so it hits the fast for-loop path instead of the
            // begin/end fallback.  Mirror of the new-specialization block below.
            if (tmpl->templateTypeInfo && tmpl->templateTypeInfo != result) {
                uint64_t inherited = tmpl->templateTypeInfo->flags & ~bits_.BUILTIN;
                if (inherited) addTypeFlags(result, inherited);
                if (tmpl->templateTypeInfo->iteratorType && !result->iteratorType) {
                    const_cast<TypeInfo*>(result)->iteratorType =
                        substituteType(tmpl->templateTypeInfo->iteratorType, bindings, tmpl->module, nullptr);
                }
            }

            // A reused specialization that came in via the .pmod deserializer
            // (module_reader's registerStruct path) is missing the template's
            // scoped type aliases (e.g. Array<T>'s `using element_type = T;`),
            // because typeAliases are not serialized into .pmod. Without these,
            // generic code that says `T::element_type` cannot resolve once T
            // is bound to the reused specialization, and silently falls back
            // to a deferred SCOPED_TYPE_ALIAS that fails var-init type checks
            // (e.g. `sort(string[])` -> "Cannot initialize ... of type
            // 'Array<string>::element_type' with value of type 'string'").
            if (result->typeAliases.empty()) applyTemplateAliases(tmpl, result, bindings);

            return result;
        }
    }

    if (tmpl->kind == TypeInfo::Kind::STRUCT) {
        if (!tmpl->astTemplate) {
            // Null AST means forward-declared template — cannot specialize yet
            return nullptr;
        }
        // Register struct entry BEFORE substituting fields so self-referential
        // types (e.g., Node<int>* next) can find Node<int> in the registry.
        TYPES_LOG("specializeGenericType: '" << specializedName << "' — new specialization, module='" << tmpl->module.c_str() << "'");
        result = registerStruct(specializedName, tmpl->module, name);
        tmpl->specializations[concreteTypes] = result;

        // Clone and substitute struct fields. Walk the AST-side
        // `fieldDecls` (the source of truth post FIELD_DECL rewrite);
        // the registered TypeInfo's flat `fields` table will be filled
        // in by finalizeStruct from the substituted entries we hand it.
        auto& origDecls = tmpl->astTemplate->structDecl->fieldDecls;
        TypeInfo::Fields substitutedFields;
        // A field-position `#if` arrives as a COMPTIME_IF whose branches hold the
        // fields, so the list is flattened under THESE bindings before it is walked:
        // that is the point at which `N` has a value and the condition can be
        // decided. `u8<1> words;` inside a branch parsed as a statement, so the
        // flatten also normalises VAR_DECL to FIELD_DECL.
        std::vector<const Node*> flatDecls;
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> ignoredAliases;
        flattenFieldDecls(origDecls, bindings, tmpl->module, flatDecls, ignoredAliases);
        for (const Node* fd : flatDecls) {
            // Node::declName/declType rather than `fd->fieldDecl.*`: a branch of a
            // field-position `#if` was parsed as statements, so its declarations are
            // VAR_DECLs, and asking is cheaper than rewriting them.
            substitutedFields.names.push_back(Node::declName(*fd));
            // A deferred BUFFER LENGTH (`u64<(N + 63) / 64> words;`) folds inside
            // this call: the expression lives on the TYPE, and `substituteType`'s
            // buffer arm evaluates it under these same bindings. The field needs no
            // say in it, which is the point -- a length on a local, a parameter or an
            // alias folds through the identical path.
            auto ft = substituteType(Node::declType(*fd), bindings, tmpl->module, nullptr);
            substitutedFields.types.push_back(ft);
            substitutedFields.offsets.push_back(0);  // computed in finalizeStruct
        }
        finalizeStruct(result, std::move(substitutedFields));

        // Propagate and substitute scoped type aliases (e.g., using element_type = T;),
        // including any declared inside a surviving arm of a field-position `#if`.
        applyTemplateAliases(tmpl, result, bindings);
    }
    else if (tmpl->kind == TypeInfo::Kind::ENUM) {
        // Clone and substitute enum variant payloads
        auto& origVariants = tmpl->astTemplate->enumDecl->variants;
        std::vector<ISymbol> variantNames;
        std::vector<TypeInfo::ConstPointer> payloadTypes;
        for (auto& v : origVariants) {
            variantNames.push_back(v.name);
            payloadTypes.push_back(TypeInfo::isRealPayload(v.payloadType)
                ? substituteType(v.payloadType, bindings, tmpl->module, nullptr)
                : v.payloadType);  // Preserve t_void as-is
        }
        result = registerEnum(specializedName, tmpl->astTemplate->enumDecl->tagType,
                              variantNames, payloadTypes, tmpl->module, name);
    }

    if (!result) return nullptr;

    // Store generic type arguments on the specialized type for later lookup
    const_cast<TypeInfo*>(result)->genericTypeArgs = concreteTypes;
    const_cast<TypeInfo*>(result)->genericBase = name;

    // (No Array-name special-case here: Array<T> indexing is resolved through its
    // std container `operator[]`; the `isIndexable` flag is only consulted for the
    // built-in buffer/pointer index path, and buffers get it from registerBuffer.)

    // Cache the specialization (structs already cached above before field substitution)
    TYPES_LOG("specializeGenericType: '" << specializedName << "' — new specialization, ptr=" << result);
    if (tmpl->kind != TypeInfo::Kind::STRUCT) {
        tmpl->specializations[concreteTypes] = result;
    }

    recordTemplateTypeInfo(tmpl, name, module, concreteTypes, result);

    // Copy all flags from the parameterized type to this concrete specialization.
    // e.g., umap<K,V> has ITERABLE|KEY_VALUE → copy to umap<int,int>
    if (tmpl->templateTypeInfo && tmpl->templateTypeInfo != result) {
        // Inherit flags from template but NOT BUILTIN: a specialization is never a builtin type.
        uint64_t inherited = tmpl->templateTypeInfo->flags & ~bits_.BUILTIN;
        TYPES_LOG("  flag inheritance: templateTypeInfo='" << tmpl->templateTypeInfo->name.c_str()
                  << "' flags=0x" << std::hex << tmpl->templateTypeInfo->flags
                  << " inherited=0x" << inherited << std::dec);
        if (inherited) {
            addTypeFlags(result, inherited);
        }
        // Substitute the iterator type (e.g., HMapIter<K,V> → HMapIter<int,int>)
        if (tmpl->templateTypeInfo->iteratorType) {
            result->iteratorType = substituteType(tmpl->templateTypeInfo->iteratorType, bindings, tmpl->module, nullptr);
        }
    }

    // Inherit the template's `#addTrait<T>` marks. Here rather than in the struct
    // branch so the ENUM path gets them too, and after the templateTypeInfo flag
    // inheritance above so an explicit mark is never clobbered by it. That path
    // is not a substitute for this one: templateTypeInfo is optional (the guard
    // above tests it), and a mark that silently did nothing for templates lacking
    // one would be worse than no mark.
    if (uint64_t marked = genericTemplateTraits(name, tmpl->module)) {
        addTypeFlags(result, marked);
    }

    CTORDTOR_LOG("specialize -> pushCtorDtor for '" << result->name.c_str()
                 << "' module=" << tmpl->module.c_str() << " " << static_cast<const void*>(result));
    const size_t queuedBefore = pendingCtorDtors_.size();
    pushCtorDtorTemplates(tmpl, bindings, result);

    // Complete now only if the template queued no ctor/dtor of its own for this specialization
    // (UMapBucket<K,V> has none). One that did -- Array<T>'s hand-written deep copy -- is
    // completed by completeSettledSpecializations once the checker has registered it: until
    // then copyCtor is null, an IMPORTED template does not pass HAS_COPY_CTOR down, and the
    // synthesis step would register a memberwise copy that shadows the deep one.
    if (declarationsRegistered_ && pendingCtorDtors_.size() == queuedBefore)
        completeSpecializationLifecycle(result);

    return result;
}

// Why a specialization's lifecycle is registered when it is created. Otherwise its copy and
// move ctors are registered by whatever needs them first -- a copy site, or IRGen's
// lifecycle sweep -- and a spec-store payload serialized before that carries the type with
// HAS_DESTRUCTOR alone; across a parallel compile the entry a consumer receives would depend
// on which builder got there first, and the reader ORs those flags into the consumer's type.
// Registering at creation makes the flags a function of the type.
//
// Two conditions, each load-bearing:
//  - Not before the unit's declarations are registered: until then a template declared in this
//    unit may not have its ctors. Specializations minted before that (the parser mints every
//    one a type annotation names) are caught up by markDeclarationsRegistered.
//  - Not while one of the specialization's OWN ctor/dtor specializations is still queued: its
//    hand-written copy ctor is not registered yet, and the synthesis step would register a
//    memberwise one in its place (see specializeGenericType).
void TypeRegistry::markDeclarationsRegistered() {
    if (declarationsRegistered_) return;
    declarationsRegistered_ = true;
    completeSettledSpecializations();
}

void TypeRegistry::completeSettledSpecializations() {
    if (!declarationsRegistered_) return;
    // The specializations a queued ctor/dtor belongs to: a ctor returns its type, a destructor
    // takes a pointer to it.
    std::unordered_set<TypeInfo::ConstPointer> awaiting;
    for (const PendingCtorDtor& p : pendingCtorDtors_) {
        if (!p.ast || p.ast->kind != NodeKind::FUNCTION_DECL || !p.ast->functionDecl->type) continue;
        const auto& sig = p.ast->functionDecl->type->fields.types;
        if (!sig.empty() && sig[0]) awaiting.insert(sig[0]->unwrap());
        if (sig.size() >= 2 && sig[1] && sig[1]->isPointer() && sig[1]->base)
            awaiting.insert(sig[1]->base->unwrap());
    }
    std::vector<TypeInfo::ConstPointer> specs;
    for (auto& [name, moduleMap] : genericTemplates_)
        for (auto& [mod, tmpl] : moduleMap)
            for (auto& [args, spec] : tmpl.specializations)
                if (spec && spec != tmpl.templateTypeInfo && !awaiting.count(spec) &&
                    !lifecycleCompleted_.count(spec))
                    specs.push_back(spec);
    // Registration mints callables: in NAME order, so it does not follow hash-map iteration.
    std::sort(specs.begin(), specs.end(), [](TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
        return a->traceName() < b->traceName();
    });
    for (TypeInfo::ConstPointer spec : specs) completeSpecializationLifecycle(spec);
}

void TypeRegistry::completeSpecializationLifecycle(TypeInfo::ConstPointer spec) {
    if (!spec || !lifecycleCompleted_.insert(spec).second) return;
    if (!callables_ || spec->kind != TypeInfo::Kind::STRUCT || !needsCleanup(spec)) return;
    callables_->registerStructLifecycle(spec, /*synthesizeCtors=*/true);
}

TypeInfo::ConstPointer TypeRegistry::promoteFp(
        TypeInfo::ConstPointer l, TypeInfo::ConstPointer r) const noexcept {
    if (!l || !r) return nullptr;
    const bool lf = isFloatingPoint(l);
    const bool rf = isFloatingPoint(r);
    if (!lf && !rf) return nullptr;
    if (lf && rf) return (l->size >= r->size) ? l : r;
    return lf ? l : r;
}

TypeInfo::ConstPointer TypeRegistry::integerPromote(TypeInfo::ConstPointer t) const noexcept {
    if (!t || isFloatingPoint(t) || t->kind != TypeInfo::Kind::PRIMITIVE) return t;
    return t->size < 4 ? builtins().t_int : t;
}

TypeInfo::ConstPointer TypeRegistry::promoteArithmetic(
        TypeInfo::ConstPointer l, TypeInfo::ConstPointer r) const noexcept {
    if (auto fp = promoteFp(l, r)) return fp;
    // Narrow types promote first, so `u8 - i8` computes at int: 255 - (-1) is 256, not 0.
    l = integerPromote(l);
    r = integerPromote(r);
    if (l->size != r->size) return l->size > r->size ? l : r;
    if (!isSigned(l) && isSigned(r)) return l;
    if (!isSigned(r) && isSigned(l)) return r;
    return l;
}
