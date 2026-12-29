#pragma once

#include <platphorm/flat_map.h>

#include <transphorm/symbols.h>

#include <string>
#include <vector>
#include <stdexcept>
#include <cstring>
#include <cassert>

// Forward declarations
class TypeRegistry;
struct CallableInfo;
struct Node;  // ast.h -- opaque here; only used as `const Node*` in TypeInfo::bufferSizeExpr

// Alignment constants and utilities
inline constexpr size_t kStackAlignment = 8;

// Align value up to kStackAlignment boundary
inline constexpr size_t alignTo(size_t value) {
    return (value + kStackAlignment - 1) & ~(kStackAlignment - 1);
}

struct TypeInfo {
public:
    using ConstPointer = const TypeInfo*;
    using Signature = std::vector<ConstPointer>;

    // === DELETE ALL DIRECT CONSTRUCTION ===
    TypeInfo() = delete;
    TypeInfo(const TypeInfo&) = delete;
    TypeInfo& operator=(const TypeInfo&) = delete;
    TypeInfo(TypeInfo&&) = default;
    TypeInfo& operator=(TypeInfo&&) = default;
    ~TypeInfo() = default;

    enum class Kind {
        PRIMITIVE,
        STRUCT,
        ENUM,
        POINTER,
        RVALUEREF,  // Rvalue reference (T&&) — base = underlying type, used for move semantics
        BUFFER,     // Fixed-size stack-allocated array (size = total bytes, base = element type)
        CONST_,
        FUNCTION_PTR,
        LAMBDA,
        COROUTINE,
        EXECUTABLE_RESULT,
        CLOSURE,
        ACTOR,
        TYPE_PARAM,     // Placeholder for generic type parameter (e.g., "T" in function<T>)
        SCOPED_TYPE_ALIAS, // Deferred: T::alias_name where T is a type parameter
        // An integral CONSTANT standing in a type-argument position: the `4` in
        // `pool<int, 4>`. It is a type so that a generic's identity can depend on
        // a value without the specialization machinery having to grow a second
        // argument channel. Every specialization key, cache, mangled name and
        // `genericTypeArgs` list is a `vector<TypeInfo::ConstPointer>`, and this
        // keeps them all exactly that -- the same reason C++ has
        // `std::integral_constant` and Zig passes `comptime` values as ordinary
        // arguments. The value lives in `size`. Never a storage type: it has no
        // layout and no runtime representation, and reaching one in codegen is a
        // bug in the substituting caller, not something to lower.
        VALUE_CONST,
        // The other half of the NTTP pair: a PLACEHOLDER for a value parameter
        // named in a signature, the `N` in `function<T, size_t N> cap(Box<T, N>*)`.
        // VALUE_CONST is the argument, this is the parameter. It exists so that
        // ordinary generic-argument unification can land on it and bind -- pairing
        // `Box<$0, VALUE_PARAM(0)>` against `Box<int, VALUE_CONST(4)>` walks the
        // same `genericTypeArgs` loop every other generic uses. The value-param
        // index lives in `valueParamIndex`, shared with value-param buffers.
        VALUE_PARAM,
        // Deferred: a specialized generic alias applied to arguments that still hold type
        // parameters (`remove_const<$0>`), whose answer depends on which specialization the
        // arguments will match. `genericBase` names the alias, `module` its module and
        // `genericTypeArgs` the arguments; substitution expands it once they are concrete.
        ALIAS_APPLY
    };

    static const uint64_t NONE = 0;
    // `flags` is a bitset over the trait table, NOT a fixed enum: bit positions are
    // assigned at runtime by TypeRegistry's constructor, so that `#trait` can add
    // user-defined traits in the same word. The authoritative list of built-ins and
    // their order is BUILTIN_TRAIT_NAMES in type_registry.cpp; read bits through the
    // cached TypeRegistry::bits() rather than hardcoding a shift. Don't mirror that
    // list here: a second copy drifts from it.
    //
    // A trait bit records something DECLARED about a type. Structural properties that
    // depend on the whole field graph -- "does this need cleanup", "can this be copied"
    // -- are NOT cached here; they are recomputed on demand by the TypeRegistry
    // predicates (needsCleanup, isCopyable, ...). Caching them would mean invalidating
    // every type transitively containing a struct at the moment that struct gains a
    // ctor or dtor, which is both order-sensitive and easy to miss. The recursion is
    // cheap and always right; a stale bit is neither.

    ISymbol name;
    ISymbol module;  // Defining module (sym::BUILTIN, sym::NO_MODULE for script-local, or module name)
    ISymbol scopedAliasName;  // For SCOPED_TYPE_ALIAS: the alias name (e.g., "element_type" in T::element_type)
    Kind kind = Kind::PRIMITIVE;
    // THE SIZE AUDIT: build with PHORM_SIZE_AUDIT defined and every read of `size`
    // becomes a C4996 warning with its location -- the complete list of sites asking a
    // question of a type's width, including through a local, which no text search can
    // give. `/sdl-` keeps C4996 a warning (under /sdl it is an error, capped at 100 per
    // file). CL flags are not dependency-tracked, so touch every .cpp before and after:
    //   $env:_CL_ = '/DPHORM_SIZE_AUDIT /sdl-'; then build Release
    //   $env:_CL_ = ''; (touch all .cpp) then build Release again
#ifdef PHORM_SIZE_AUDIT
    [[deprecated("SIZE-AUDIT")]]
#endif
    size_t size = 0;
    size_t alignment = 0;
    ConstPointer base = nullptr;
    uint64_t flags = NONE;
    uint32_t typeId = 0;  // Stable runtime ID (see module_format.h BuiltinTypeId)

    // For BUFFER types whose length is a compile-time EXPRESSION rather than a
    // literal or a bare value parameter (e.g. `u64<(N + 63) / 64>`). Non-null means
    // `size` is 0 and the buffer is UNRESOLVED: substitution folds it to a concrete
    // buffer once the bindings make the expression evaluable.
    //
    // POINTS INTO REGISTRY-OWNED STORAGE (`TypeRegistry::bufferSizeExprs_`), so it
    // has exactly the registry's lifetime -- which is the interned type's lifetime.
    // That ownership is what makes a plain pointer safe here; the hazard a pointer
    // would carry is a node owned by some particular AST, which a TypeInfo outlives.
    //
    // A POINTER RATHER THAN AN INDEX because the one consumer that cannot be given a
    // registry is the module WRITER: `buildSpecPayload` serializes a function
    // through a throwaway staging CompileContext and depends on the writer reading
    // type information off the `TypeInfo*` alone. An index would have been read
    // against the wrong registry's table there -- silently, and as a wrong length.
    const Node* bufferSizeExpr = nullptr;

    // For BUFFER types of the form `T<N>` where N is a non-type (value)
    // template parameter (NTTP). >= 0 is the value-param index; -1 means
    // "not a value-param buffer". When >= 0, `size` is 0 (unresolved) and
    // substitution (substituteType) folds it to a concrete buffer once
    // the value-param is bound (TypeChecker::valueParamBindings_).
    // The simpler sibling of `bufferSizeExpr`: a bare parameter needs no
    // expression at all, only which parameter it is.
    int valueParamIndex = -1;

    // Generic type arguments: populated for specialized generic types (e.g., umap<int,string> → [int, string])
    std::vector<ConstPointer> genericTypeArgs;

    // Which TEMPLATE this is a specialization of: `umap` for `umap<int,string>`.
    // Empty for a non-specialization.
    //
    // Recorded rather than re-derived from the substring of `name` before its
    // first '<': a fact reconstructed from a rendered string is a fact nobody has
    // to maintain.
    //
    // The template's MODULE is not stored beside it because it is already
    // `this->module`: specializeGenericType registers the result under
    // `tmpl->module`, so a specialization and its template always share one.
    ISymbol genericBase;

    mutable const TypeInfo* iteratorType = nullptr;   // Iterator type for ITERABLE containers (set by updateTypeTraits)

    // The registry that holds this type (set by TypeRegistry::registerById).
    mutable const TypeRegistry* owner = nullptr;

    // Lifecycle callable pointers (populated when ctors/dtors are registered). WRITE them only
    // through cacheLifecycle: a lifecycle cache may hold only a callable of this type's OWN
    // Runtime, since a registry frees only its own callables -- another Runtime's would dangle
    // the moment that Runtime resets or dies.
    enum class LifecycleSlot { DefaultCtor, CopyCtor, MoveCtor, Destructor, UserDestructor };
    void cacheLifecycle(LifecycleSlot slot, const CallableInfo* ci) const;   // callable_registry.cpp
    mutable const CallableInfo* defaultCtor = nullptr;  // constructor(T* this_)
    mutable const CallableInfo* copyCtor = nullptr;     // constructor(T* this_, T* src)
    mutable const CallableInfo* moveCtor = nullptr;     // constructor(T* this_, T&& src)
    mutable const CallableInfo* destructor_ = nullptr;  // COMPLETE teardown (glue): user dtor + managed-field/variant/element cleanup. Every teardown site calls this.
    mutable const CallableInfo* userDestructor_ = nullptr;  // the user-written `destructor T { ... }` body only, if any. Called first by the glue. Drives HAS_DESTRUCTOR / isMemberwiseCopyable.

    struct Fields {
        std::vector<ISymbol> names;
        Signature types;
        std::vector<size_t> offsets;

        void push_back(ISymbol n, ConstPointer t, size_t o) {
            names.push_back(std::move(n));
            types.push_back(t);
            offsets.push_back(o);
        }
        [[nodiscard]] size_t size() const noexcept { return names.size(); }
    } fields;

    // Scoped type aliases (e.g., using element_type = T; inside struct body)
    std::vector<std::pair<ISymbol, ConstPointer>> typeAliases;

    [[nodiscard]] ConstPointer getTypeAlias(ISymbol alias) const {
        auto* t = unwrap();
        for (const auto& [n, ty] : t->typeAliases) {
            if (n == alias) return ty;
        }
        return nullptr;
    }

    size_t payloadSize = 0;

    // An ENUM's declared tag TYPE (`enum E : u8 { ... }`) is its `base` -- the
    // same slot a pointer uses for its pointee and an array for its element,
    // set by registerEnum. There is deliberately NO separate tagType or tagSize
    // field: one source of truth, so nothing can drift from it, and a consumer
    // that wants a TYPE (IRGen's allocGprFor) gets one instead of a bare byte
    // count. Null for an enum with no declared tag.
    //
    // (The .pmod wire format still carries a byte, since a pointer cannot be
    // serialized; module_reader rebuilds the type from it.)
    [[nodiscard]] ConstPointer tagType() const noexcept {
        return unwrap()->base;
    }

    // Byte width of the enum's tag, 0 when there is no declared tag.
    [[nodiscard]] size_t tagBytes() const noexcept {
        auto* t = tagType();
        return t ? t->size : 0;
    }

    // Is a value of this type carried by ADDRESS rather than in a register?
    //
    // The question every "size > 8" test in IRGen is really asking. A BUFFER is
    // address-carried at every size -- eight bytes fits a register,
    // but a buffer's value IS its address, so `size > 8` alone misclassifies
    // every buffer of eight bytes or fewer.
    [[nodiscard]] bool isAddressCarried() const noexcept {
        return unwrap()->size > 8 || isBuffer();
    }

    // isAddressCarried for the value AS DECLARED: a `T&&` is a reference, one
    // pointer held in a register whatever T is, where isAddressCarried answers
    // for T. The question for code that binds, stores or copies the parameter
    // itself rather than reading the T it refers to.
    [[nodiscard]] bool isAddressCarriedAsDeclared() const noexcept {
        return !isRvalueRef() && isAddressCarried();
    }

    // Does a value of this type come back from a call (or an inlined body, or an
    // initializer offered a destination) through caller-provided MEMORY -- a hidden
    // return pointer, or the destination (IRGen::Dest) that mirrors it -- rather
    // than in RAX / XMM0?
    //
    // NOT isAddressCarried, and the difference is load-bearing: a buffer of eight
    // bytes or fewer is address-carried but returns its CONTENTS in RAX, re-homed by
    // the caller. Returning its address would return the callee's dead frame.
    // (On SysV a 9..16-byte aggregate returns in a register pair; the call lowering
    // re-homes it into a slot, so for IRGen it is still a by-memory result.)
    //
    // The type's OWN size, not unwrap()'s: a `T&&` result is a reference, eight bytes
    // in RAX whatever T is. (A const wrapper carries its base's size already.)
    [[nodiscard]] bool returnByAddress() const noexcept {
        return size > 8;
    }

    // A 9..16-byte aggregate (struct or buffer, by its own kind): what SysV returns in a
    // REGISTER PAIR -- RAX:RDX, XMM0:XMM1, or one of each. Recognised from the SHAPE alone:
    // which halves are INTEGER and which SSE needs the registry, which the callers do not
    // have and do not need (whichever register a call did not use is dead).
    [[nodiscard]] bool isPairSizedAggregate() const noexcept {
        return size > 8 && size <= 16 && (kind == Kind::STRUCT || kind == Kind::BUFFER);
    }

    // Kind checks (all look through const wrappers via unwrap())
    [[nodiscard]] bool isBuffer() const noexcept { return unwrap()->kind == Kind::BUFFER; }
    [[nodiscard]] bool isPointer() const noexcept { return unwrap()->kind == Kind::POINTER; }
    [[nodiscard]] bool isRvalueRef() const noexcept { auto* t = isConst() ? base : this; return t && t->kind == Kind::RVALUEREF; }
    [[nodiscard]] bool isConst() const noexcept { return kind == Kind::CONST_; }
    [[nodiscard]] bool isStruct() const noexcept { return unwrap()->kind == Kind::STRUCT; }
    [[nodiscard]] bool isEnum() const noexcept { return unwrap()->kind == Kind::ENUM; }
    [[nodiscard]] bool isUnion() const noexcept { return unwrap()->kind == Kind::ENUM && !unwrap()->base; }
    [[nodiscard]] bool isClosure() const noexcept { return unwrap()->kind == Kind::CLOSURE; }
    [[nodiscard]] bool isLambda() const noexcept { return unwrap()->kind == Kind::LAMBDA; }
    [[nodiscard]] bool isFunctionPtr() const noexcept { return unwrap()->kind == Kind::FUNCTION_PTR; }
    [[nodiscard]] bool isCallable() const noexcept { auto k = unwrap()->kind; return k == Kind::CLOSURE || k == Kind::LAMBDA || k == Kind::FUNCTION_PTR; }
    [[nodiscard]] bool isCoroutine() const noexcept { return unwrap()->kind == Kind::COROUTINE; }
    [[nodiscard]] bool isExecutableResult() const noexcept { return unwrap()->kind == Kind::EXECUTABLE_RESULT; }
    [[nodiscard]] bool isActor() const noexcept { return unwrap()->kind == Kind::ACTOR; }
    [[nodiscard]] bool isTypeParam() const noexcept { return unwrap()->kind == Kind::TYPE_PARAM; }
    [[nodiscard]] bool isValueConst() const noexcept { return unwrap()->kind == Kind::VALUE_CONST; }
    [[nodiscard]] bool isValueParam() const noexcept { return unwrap()->kind == Kind::VALUE_PARAM; }

    // The integral value an NTTP argument carries. Only meaningful when
    // `isValueConst()`; stored in `size` because a VALUE_CONST has no layout of
    // its own and the field is otherwise dead for this kind.
    [[nodiscard]] size_t valueConst() const noexcept { return unwrap()->size; }

    // Returns true if this type or any of its fields/base contains unresolved
    // type parameters ($0, $1, etc.). Used to prevent serializing pre-specialized
    // generic types during module compilation.
    [[nodiscard]] bool hasUnresolvedTypeParams() const noexcept {
        FlatSet<const TypeInfo*> visited;
        return hasUnresolvedParamsImpl(visited, false);
    }

    // The same with value parameters counted too: whether deduction can bind anything
    // through this type.
    [[nodiscard]] bool hasUnresolvedParams() const noexcept {
        FlatSet<const TypeInfo*> visited;
        return hasUnresolvedParamsImpl(visited, true);
    }

    [[nodiscard]] bool hasUnresolvedParamsImpl(FlatSet<const TypeInfo*>& visited, bool values) const noexcept {
        auto* t = unwrap();
        if (t->kind == Kind::TYPE_PARAM) return true;
        // A value parameter: named as a generic argument, or a buffer's length (`T<N>`).
        if (values && (t->kind == Kind::VALUE_PARAM || (t->kind == Kind::BUFFER && t->valueParamIndex >= 0)))
            return true;
        if (!visited.insert(t).second) return false;  // cycle
        if (t->base && t->base->hasUnresolvedParamsImpl(visited, values)) return true;
        for (auto ga : t->genericTypeArgs) {
            if (ga && ga->hasUnresolvedParamsImpl(visited, values)) return true;
        }
        // fields.types, not fields.size(): that counts NAMES, and a callable type's parameter
        // types have none.
        for (auto ft : t->fields.types) {
            if (ft && ft->hasUnresolvedParamsImpl(visited, values)) return true;
        }
        return false;
    }

    // Does this type's NAME spell a script-local (NO_MODULE) struct or enum anywhere: itself,
    // a pointee or element, a generic argument, a callable's signature? moduleQualifiedSpelling
    // leaves such a type bare, so the name is unique within ONE program only, and anything keyed
    // by it must not outlive that program -- two programs' `struct S` both spell `Array<S>`.
    [[nodiscard]] bool mentionsScriptLocalType() const noexcept {
        return mentionsTypeFrom(sym::NO_MODULE);
    }

    [[nodiscard]] bool mentionsTypeFrom(ISymbol unit) const noexcept {
        FlatSet<const TypeInfo*> visited;
        return mentionsTypeFromImpl(unit, visited);
    }

    [[nodiscard]] bool mentionsTypeFromImpl(ISymbol unit, FlatSet<const TypeInfo*>& visited) const noexcept {
        auto* t = unwrap();
        if (!visited.insert(t).second) return false;  // cycle
        if ((t->kind == Kind::STRUCT || t->kind == Kind::ENUM) && t->module == unit) return true;
        if (t->base && t->base->mentionsTypeFromImpl(unit, visited)) return true;
        for (auto ga : t->genericTypeArgs) {
            if (ga && ga->mentionsTypeFromImpl(unit, visited)) return true;
        }
        // A callable type's name is its signature; a nominal type's fields are not in its name.
        const bool signatureNamed = t->kind == Kind::FUNCTION_PTR || t->kind == Kind::LAMBDA ||
                                    t->kind == Kind::CLOSURE || t->kind == Kind::COROUTINE ||
                                    t->kind == Kind::ACTOR;
        if (signatureNamed) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                auto* ft = t->fields.types[i];
                if (ft && ft->mentionsTypeFromImpl(unit, visited)) return true;
            }
        }
        return false;
    }

    /// Composite value type: data stored inline (not behind a pointer).
    /// Structs, enums, and buffers store their fields/elements inline on the stack. A
    /// container (`Array<T>`, a map, a set) is a struct like any other: its pointer field is
    /// inline, what it points at is not.
    [[nodiscard]] bool isInlineComposite() const noexcept {
        auto k = unwrap()->kind;
        return k == Kind::STRUCT || k == Kind::ENUM || k == Kind::BUFFER;
    }

    /// `name@module`, plus the generic arguments as `[arg@module,...]` -- for the types trace,
    /// where a line must say which module owns every type it names (`Array<Hidden>@array`
    /// alone does not say where `Hidden` lives).
    [[nodiscard]] std::string traceName() const {
        std::string s = std::string(name.c_str()) + "@" + (module.empty() ? "-" : module.c_str());
        if (!genericTypeArgs.empty()) {
            s += "[";
            for (size_t i = 0; i < genericTypeArgs.size(); ++i) {
                if (i) s += ",";
                s += genericTypeArgs[i] ? genericTypeArgs[i]->traceName() : std::string("null");
            }
            s += "]";
        }
        return s;
    }

    /// Check if this type contains any type parameter placeholders (directly or nested).
    /// Used to detect generic signatures.
    [[nodiscard]] bool containsTypeParam() const noexcept {
        FlatSet<const TypeInfo*> visited;
        return containsTypeParamImpl(visited);
    }

    [[nodiscard]] bool containsTypeParamImpl(FlatSet<const TypeInfo*>& visited) const noexcept {
        auto* t = unwrap();
        if (t->kind == Kind::TYPE_PARAM) return true;
        if (!visited.insert(t).second) return false;  // cycle
        if (t->base && t->base->containsTypeParamImpl(visited)) return true;
        for (auto ft : t->fields.types) {
            if (!ft) continue;
            if (ft->containsTypeParamImpl(visited)) return true;
        }
        return false;
    }

    // =========================================================================
    // Type Unwrapping and Element Access
    // =========================================================================

    /// Returns the type with CONST_ and RVALUEREF wrappers removed (if present).
    [[nodiscard]] ConstPointer unwrap() const noexcept {
        auto* t = this;
        if (t->kind == Kind::CONST_ && t->base) t = t->base;
        if (t->kind == Kind::RVALUEREF && t->base) t = t->base;
        return t;
    }

    /// The value type reached by auto-dereferencing this pointer, with any
    /// const/rvalue-ref wrapper on the pointee stripped: `int*`->`int`,
    /// `const int*`->`int` (a `for c : const v` container binder is a
    /// `const T*`). Auto-deref reads the pointee, so the const-strip is safe
    /// here -- the pointer->pointer const rule is enforced separately. Returns
    /// nullptr if this is not a pointer.
    [[nodiscard]] ConstPointer pointee() const noexcept {
        // Unwrap THIS type before reading `base`, not just the pointee.
        // `isPointer()` already looks through a const wrapper, so a CONST
        // POINTER (`T* const`, kind CONST_ wrapping POINTER) passes the guard,
        // and its RAW `base` is the POINTER itself: the pointee of `int* const`
        // would come back as `int*`, and `+@` on a const receiver's `a.ptr`
        // would advance by sizeof(int*), reading every SECOND element.
        auto* self = unwrap();
        return self->kind == Kind::POINTER && self->base ? self->base->unwrap() : nullptr;
    }

    /// The type a context that needs a VALUE reads this as: a pointer auto-derefs to its
    /// pointee, anything else is itself with const stripped. For the contexts that test a
    /// value's kind with no target type to convert to (a range bound, a built-in index, a
    /// switch subject). Reading a const value does not write it, and a `const E` has the
    /// kind of its base only once unwrapped: returning the wrapper would refuse a switch on
    /// a const enum as "not integral or enum".
    [[nodiscard]] ConstPointer readAs() const noexcept {
        ConstPointer p = pointee();
        return p ? p : unwrap();
    }

    /// True when this is a pointer whose pointee (const/rvalue-ref stripped) is
    /// `value` -- i.e. this is a `value*` modulo const. The single predicate
    /// behind every pointer-meets-pointee check the compiler makes: auto-deref
    /// (a `T*` arg feeding a `T` param) and auto-ref (a `T` value feeding a `T*`
    /// param). Centralizing it here is what makes a `const T*` (a `for c :
    /// const v` container binder) deref/ref uniformly instead of being missed
    /// per-site by an open-coded `x->base == y`.
    ///
    /// Also when the pointee is a `T*` and `value` a `const T*`: what the dereference
    /// yields only GAINS const on its way into a `value` (a `char**` cursor feeding a
    /// `const char*` parameter). Not the other way round -- a `const char**` read where a
    /// `char*` is wanted would drop it.
    [[nodiscard]] bool pointsTo(ConstPointer value) const noexcept {
        if (!value) return false;
        ConstPointer p = pointee();
        return p == value->unwrap() || (p && p->addsOnlyPointeeConst(value));
    }

    /// True when this is a `T*` and `p` a `const T*`: the same pointee, `p` only adding
    /// const to it -- the one pointer conversion as safe as an exact match.
    [[nodiscard]] bool addsOnlyPointeeConst(ConstPointer p) const noexcept {
        return p && isPointer() && p->isPointer() && base && p->base && p->base->isConst() &&
               !base->isConst() && pointee() == p->pointee();
    }

    /// This buffer as `p`, the buffer of the same count whose elements are this one's made
    /// const (`T<N>` to `const T<N>`), at whatever depth they lie
    /// (`T<N><M>` to `const T<N><M>`): adding const, the same bytes read-only.
    [[nodiscard]] bool addsOnlyElementConst(ConstPointer p) const noexcept {
        if (!isBuffer() || !p || !p->isBuffer() || !base || !p->base) return false;
        if (elementCount() != p->elementCount()) return false;
        if (base->isBuffer()) return base->addsOnlyElementConst(p->base);
        return !base->isConst() && p->base->isConst() && p->base->base == base;
    }

    /// Returns the element type for containers and pointers.
    /// For arrays: the element type (T from the T* ptr field)
    /// For buffers, pointers: the base type
    /// Works through CONST_ wrappers.
    /// Returns nullptr if not a container/pointer type.

    /// Returns element count for BUFFER types (size / base->size). Returns 0 for non-buffers.
    [[nodiscard]] size_t elementCount() const noexcept {
        auto* t = unwrap();
        if (t->kind == Kind::BUFFER && t->base && t->base->size > 0) return t->size / t->base->size;
        return 0;
    }

    /// Returns the yield type for coroutines and executable results.
    /// Returns nullptr if not applicable.
    [[nodiscard]] ConstPointer yieldType() const noexcept {
        auto* t = unwrap();
        if (t->kind != Kind::COROUTINE && t->kind != Kind::EXECUTABLE_RESULT)
            return nullptr;
        return t->base;
    }

    /// Returns the message type for coroutines and actors.
    /// Returns nullptr if no message type specified.
    [[nodiscard]] ConstPointer messageType() const noexcept {
        auto* t = unwrap();
        if (t->kind == Kind::ACTOR)
            return t->base;
        if (t->kind == Kind::COROUTINE && !t->fields.types.empty())
            return t->fields.types[0];
        return nullptr;
    }

    [[nodiscard]] size_t getFieldOffset(size_t index) const {
        if (index >= fields.size()) {
            throw std::runtime_error(std::string("Field index ") + std::to_string(index) + " out of bounds in struct '" + name.c_str() + "'");
        }
        return fields.offsets[index];
    }

    [[nodiscard]] size_t getFieldOffset(const char* fieldName) const {
        for (size_t i = 0; i < fields.size(); ++i) {
            if (strcmp(fields.names[i].c_str(), fieldName) == 0) {
                return fields.offsets[i];
            }
        }
        std::string msg = "Field '";
        msg += fieldName;
        msg += "' not found in struct '";
        msg += name.c_str();
        msg += "'";
        throw std::runtime_error(msg);
    }

    /// Look THROUGH a const wrapper, as `isEnum()` and `getTypeAlias()` already
    /// do. Testing the raw `kind` would make a `const E` (or a `const E*`'s
    /// pointee) answer -1 for every variant, so member access on one would report
    /// "Unknown enum member: '<name>'", a diagnostic that never mentions const.
    [[nodiscard]] int getVariantTag(const ISymbol& variantName) const {
        auto* t = unwrap();
        if (t->kind != Kind::ENUM) return -1;
        for (size_t i = 0; i < t->fields.names.size(); i++) {
            if (t->fields.names[i] == variantName) return static_cast<int>(i);
        }
        return -1;
    }

    /// Returns true if this type represents real payload data (not void).
    /// Payload types must never be nullptr — use t_void for no-payload variants.
    static bool isRealPayload(ConstPointer type) noexcept {
        assert(type && "Payload type must not be nullptr — use t_void for no-payload variants");
        return type->name != sym::TYPE_VOID;
    }

    [[nodiscard]] ConstPointer getVariantPayload(const ISymbol& variantName) const {
        auto* self = unwrap();
        int tag = getVariantTag(variantName);
        if (tag < 0 || tag >= static_cast<int>(self->fields.types.size())) return nullptr;
        auto t = self->fields.types[tag];
        assert(t && "Enum variant type must not be nullptr — use t_void for no-payload");
        return t;  // Returns t_void for no-payload variants
    }

    [[nodiscard]] bool hasPayload() const noexcept {
        auto* self = unwrap();
        if (self->kind != Kind::ENUM) return false;
        for (auto t : self->fields.types) {
            assert(t && "Enum variant type must not be nullptr");
            if (t->name != sym::TYPE_VOID) return true;
        }
        return false;
    }

    // Where an enum's payload starts: after the tag, padded to the payloads' widest alignment
    // (reference ch03, natural alignment as C and Rust lay out a tagged union). A payload
    // directly after a 1-byte tag would be misaligned -- a string at offset 1, an i64
    // straddling eight-byte boundaries -- and a load of such a field stalls on the stores
    // that wrote it.
    // The enum's alignment (finalizeEnum: the wider of tag and payloads) is the rounding: a tag
    // is a multiple of its own alignment, so it is also exact under enum-natural-align=0, where
    // the enum takes the tag's alignment and the payload follows the tag directly.
    [[nodiscard]] size_t payloadOffset() const {
        if (kind != Kind::ENUM || !base) return 0;
        if (alignment == 0) return base->size;   // not yet finalized
        return (base->size + alignment - 1) / alignment * alignment;
    }

    // The widest alignment among an enum's real payloads (1 when none).
    [[nodiscard]] size_t maxPayloadAlignment() const {
        size_t align = 1;
        for (auto t : fields.types)
            if (isRealPayload(t) && t->alignment > align) align = t->alignment;
        return align;
    }

    // =========================================================================
    // Type ID Lookup — managed by TypeRegistry (per-instance, not global)
    // =========================================================================

    // =========================================================================
    // Type Compatibility (shared by TypeChecker and CallableRegistry)
    // =========================================================================

    /// Check if 'from' type can implicitly widen to 'to' type.
    /// Handles: int -> larger int, float -> larger float, int -> float

    // isCompatibleWith, compatibility(type,type), compatibility(args,sig) are on TypeRegistry

private:
    explicit TypeInfo(Kind k) : kind(k) {}

    friend class TypeRegistry;
    static TypeInfo create(Kind k) {
        return TypeInfo(k);
    }

};
