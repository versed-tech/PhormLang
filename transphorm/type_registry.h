    #pragma once

#include <platphorm/flat_map.h>

#include <transphorm/ISymbol.h>
#include <transphorm/node_list.h>
#include <transphorm/source_location.h>   // SourceLocation (held by value)
#include <transphorm/symbols.h>
#include <transphorm/type_info.h>
#include <transphorm/visible_set.h>

#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <string_view>
#include <memory>
#include <functional>
#include <cstdint>

// Forward declarations to avoid circular dependencies
class CallableRegistry;
struct CallableInfo;
class DiagnosticEngine;
struct Node;
struct CompileContext;
struct AstDeserializeContext;

// Generic type alias: `using<T> Name = Type;`, the type built from the alias's parameters
// (`Result<string, T>`, `omap<K, V[]>`, `T*`), which hold their positional placeholders.
//
// One specialization of a generic alias, C++'s partial specialization of an alias template:
// `using<T> remove_const<const T> = T;`. Its own parameters are the placeholders $0, $1, ...
// of `pattern` and `target`; `pattern` holds one type per parameter of the alias, which the
// alias's arguments must match for this target to apply.
struct GenericTypeAliasSpecialization {
    size_t paramCount = 0;
    std::vector<TypeInfo::ConstPointer> pattern;
    TypeInfo::ConstPointer target = nullptr;
};

struct GenericTypeAlias {
    ISymbol name;                               // e.g., "OdbcResult"
    std::vector<ISymbol> typeParams;            // e.g., ["T"]
    // The aliased type, built from the alias's parameters as the placeholders $0, $1, ...
    // (`Result<string, $0>`, `$0*`, `$0`); a non-generic alias's is concrete. A type rather
    // than a name and arguments, so any type is a target and it round-trips by structure (a
    // function pointer has no registered name for an importer to look up).
    TypeInfo::ConstPointer target = nullptr;
    // The most specific one whose pattern the arguments match is expanded instead of `target`.
    std::vector<GenericTypeAliasSpecialization> specializations;
    ISymbol module;                             // the DECLARING module (set on registration,
                                                // not serialized: an importer knows it)
};

// Template storage for generic struct/enum declarations (e.g., struct<T> Box { T value; })
struct GenericTypeTemplate {
    ISymbol name;                          // e.g., "Box", "Option"
    ISymbol module;                        // Source module (NO_MODULE for local definitions)
    std::vector<ISymbol> typeParams;       // e.g., ["T"] or ["T", "E"]
    std::unique_ptr<Node> astTemplate;     // Cloned STRUCT_DECL or ENUM_DECL
    TypeInfo::Kind kind;                   // STRUCT or ENUM

    // Template constructors/destructors associated with this generic type
    NodeList ctorTemplates;
    NodeList dtorTemplates;

    // Non-exported module globals that template bodies may reference
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> dependencyGlobals;

    // Imported, not exported by its module: carried so a transported body can specialize it,
    // nameable only where `module` is the unit (set by the module reader; the owning
    // module's own compile never sets it, so a re-registration there cannot lose it).
    bool privateToModule = false;

    // NOTE: `#addTrait<T>` marks are deliberately NOT stored here. A template is
    // re-registered during a module compile (the same GenericTypeTemplate slot is
    // reassigned between the interface publish and the pmod serialize), which
    // resets every field to its default -- a mark stored on the template would
    // silently become 0 before it reached the pmod. They live in
    // TypeRegistry::genericTemplateTraits_, keyed by (name, module), which
    // re-registration cannot clobber.

    // Hash for vectors of TypeInfo pointers (for specialization cache)
    struct TypeTupleHash {
        size_t operator()(const std::vector<TypeInfo::ConstPointer>& v) const {
            size_t h = 0;
            for (auto t : v) h ^= std::hash<const void*>{}(t) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };

    // Specialization cache: [int] -> TypeInfo*, [string] -> TypeInfo*, etc.
    std::unordered_map<std::vector<TypeInfo::ConstPointer>,
                       TypeInfo::ConstPointer,
                       TypeTupleHash> specializations;

    // The parameterized TypeInfo (e.g., HMap<K,V>) — set when the template is first
    // specialized with TYPE_PARAM arguments (local scripts) or linked during module loading.
    // Used to propagate type trait flags (ITERABLE, KEY_VALUE, SET_LIKE) to concrete specializations.
    TypeInfo::ConstPointer templateTypeInfo = nullptr;
};

// A registry or IR lookup reached after the run's ProgramImage took over. Printed as well
// as thrown: some readers are reached from native code, where the throw
// cannot unwind, and the name must survive the crash that follows.
[[noreturn]] void throwImageTripwire(const char* accessor);

// The modules a name is ambiguous among (resolveIn's `ambiguousModules`), for a diagnostic:
// " 'a' 'b' '(local)'", each quoted and led by a space, the unit's own as "(local)".
std::string quotedModuleList(const std::vector<ISymbol>& modules);

class TypeRegistry {
public:
    // For `mem-report`: every module keeps a live registry, so this multiplies.
    size_t typeCount() const { return byId_.size(); }
    const std::vector<TypeInfo::ConstPointer>& allTypes() const { return byId_; }

    // The names of the primitive types every registry starts with, sorted: what
    // `phorm --list-keywords` and the compiler module's builtin_types() report.
    static const std::vector<ISymbol>& primitiveTypeNames();
    // One of those names: reserved, so no declaration may take it (reference ch. 2, the keyword
    // table's Types column).
    static bool isPrimitiveTypeName(ISymbol name);

    // Builtins struct holds cached pointers to common types
    struct Builtins {
        TypeInfo::ConstPointer t_size_t = nullptr;
        TypeInfo::ConstPointer t_bool = nullptr;
        TypeInfo::ConstPointer t_void = nullptr;

        // Fixed-size integer types
        TypeInfo::ConstPointer t_i8 = nullptr;
        TypeInfo::ConstPointer t_i16 = nullptr;
        TypeInfo::ConstPointer t_i32 = nullptr;
        TypeInfo::ConstPointer t_i64 = nullptr;
        TypeInfo::ConstPointer t_u8 = nullptr;
        TypeInfo::ConstPointer t_u16 = nullptr;
        TypeInfo::ConstPointer t_u32 = nullptr;
        TypeInfo::ConstPointer t_u64 = nullptr;

        // Fixed-size floating point types
        TypeInfo::ConstPointer t_f32 = nullptr;
        TypeInfo::ConstPointer t_f64 = nullptr;

        // C types - signed
        TypeInfo::ConstPointer t_char = nullptr;
        TypeInfo::ConstPointer t_short = nullptr;
        TypeInfo::ConstPointer t_int = nullptr;
        TypeInfo::ConstPointer t_long = nullptr;
        TypeInfo::ConstPointer t_longlong = nullptr;

        // C types - unsigned
        TypeInfo::ConstPointer t_uchar = nullptr;
        TypeInfo::ConstPointer t_ushort = nullptr;
        TypeInfo::ConstPointer t_uint = nullptr;
        TypeInfo::ConstPointer t_ulong = nullptr;
        TypeInfo::ConstPointer t_ulonglong = nullptr;

        // C floating point types
        TypeInfo::ConstPointer t_float = nullptr;
        TypeInfo::ConstPointer t_double = nullptr;

        // Utility types
        TypeInfo::ConstPointer t_byte_ptr = nullptr;
        TypeInfo::ConstPointer t_char_ptr = nullptr;
        // `const u8*`: the parameter type of an intrinsic that only READS through a pointer
        // (memcpy's source), so a `const T*` reaches it and a mutable `u8*` cannot.
        TypeInfo::ConstPointer t_const_byte_ptr = nullptr;
        // `const char*`: the same for an intrinsic that only reads a C string (print).
        TypeInfo::ConstPointer t_const_char_ptr = nullptr;

        // Container types
        TypeInfo::ConstPointer t_map = nullptr;


        // Coroutine/Generator status type
        TypeInfo::ConstPointer t_executable_status = nullptr;

        TypeInfo::ConstPointer t_signal = nullptr;    // enum Signal : u8 { _0, HUP, INT, ... TERM }

        // Macro kernel: opaque comptime handle into the SyntaxArena.
        // Carries the COMPTIME_ONLY trait -- values cannot escape to runtime.
        TypeInfo::ConstPointer t_syntax = nullptr;

        // Actor exit reason — surfaced via actor_exit_reason(handle).
        // Variant order MUST match C++ ExitReason in platphorm/actor_runtime.h:
        //   0=Unknown 1=Normal 2=Killed 3=Exception 4=StackOverflow
        // The runtime stamps this on the dying actor's ActorState; the
        // intrinsic copies the u8 value back into Phorm code.
        TypeInfo::ConstPointer t_exit_reason = nullptr;

        // Inline expansion placeholder
        TypeInfo::ConstPointer t_caller_return_type = nullptr;  // #return_type — resolved at expansion time

        // Macro kernel: type-position splice placeholder.
        // `quote { struct Foo { $T x; } }` parses with the field's
        // typeInfo set to this sentinel and a `typeExpr` SPLICE_EXPR
        // carrying the slot. `fillHolesInPlace` resolves the slot to
        // a TYPE_REF fill, lifts its typeInfo into the field, and
        // clears typeExpr. The sentinel never reaches type-checking
        // of real (non-template) code; if it does, that's an
        // unresolved-splice bug, and the type-checker surfaces it.
        TypeInfo::ConstPointer t_type_splice_placeholder = nullptr;
    };

    // Constructor - initializes built-in types
    TypeRegistry();
    ~TypeRegistry();

    // Code generated against this registry passes every aggregate over 8 bytes by address and
    // a smaller one in a general-purpose register, on every host (the sysv:: rules then answer
    // as they do on Windows). For a target without the native convention: its bodies and the
    // host's call each other during #run. Here, because IRGen, the register allocator and
    // cc_lowering must all apply one rule, and this is what they share.
    bool aggregatesByAddress = false;

    // For `mem-report`: every TypeInfo owned by a registry alive right now, with its
    // registry. A type a program references but no live registry owns is dangling.
    static void liveTypeOwners(FlatMap<const TypeInfo*, const TypeRegistry*>& out);

    // Non-copyable, movable
    TypeRegistry(const TypeRegistry&) = delete;
    TypeRegistry& operator=(const TypeRegistry&) = delete;
    TypeRegistry(TypeRegistry&&) = default;
    TypeRegistry& operator=(TypeRegistry&&) = default;

    // Module-scoped type map: for each type name, maps module → TypeInfo
    // sym::NO_MODULE is used for local/builtin types not from any module
    using TypeModuleMap = FlatMap<ISymbol, TypeInfo>;

    // Compatibility checks (here, not on TypeInfo, to access builtins_)
    bool canImplicitlyWiden(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const;
    // An unsigned integer into a signed one no wider (u32 to int, u64 to i64): implicit, but the
    // top half of the unsigned range does not fit.
    bool dropsUnsignedRange(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const;
    bool isCompatibleWith(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;

    // Does DEREFERENCING `actual` reach `expected`, and at what cost? -1 for no.
    //
    // THE ONE QUESTION THE CHECKER AND THE EMITTER MUST ANSWER IDENTICALLY, which is why
    // it is a function and not a condition written twice. If `compatibility` approves a
    // pointer wherever its POINTEE converts -- deref, then convert -- while IRGen's
    // `applyAutoDeref` dereferences only on an EXACT pointee match, `size_t n = p`
    // type-checks as "deref an `int*`, widen to `size_t`" and then emits the ADDRESS,
    // because `int` is not identically `size_t`.
    int derefCost(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;
    // Whether reading through `actual` gives an `expected` with nothing but the load: the
    // same pointee (const ignored), an integer widened by the load's own extension, or a
    // pointer read as a pointer. What `applyAutoDeref` emits in place, and so what an
    // assignment between two pointers may read through.
    bool derefLoadsInPlace(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;
    // A u8* or void* (under any const): the generic pointer every T* converts to as itself.
    bool isGenericPointer(TypeInfo::ConstPointer t) const;
    // Full compatibility check : recursion-safe base conversions PLUS the
    // top-level converting-constructor lift (`expected` has a `T(actual)`
    // constructor -> cost 5). Callers who need to avoid re-entering the
    // converting-ctor lookup path (notably `findConstructor`'s fallback)
    // should use `compatibilityBase` directly.
    int compatibility(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;
    // Added to the cost of every route that auto-dereferences the argument, and of a cast to
    // or from the generic pointer, which ranks above it. A candidate that takes the argument
    // without either outranks every one that needs them, as Java considers unboxing only
    // after every overload that needs none; among such candidates the costs still order.
    static constexpr int kDerefTier = 1000;
    // What converting `actual` through `ctor` costs: 5 for building the object, plus what
    // `actual` costs to bind the ctor's own parameter -- a `char*<3>` is 5 into `Array<char*>`
    // and 10 into `Array<string>`, whose elements convert too. One that binds only once a
    // literal is retyped to the parameter (an `int<1>` for an `i64<1>`) is a literal's own
    // typing and adds nothing. Overload resolution's single converting-ctor cost.
    int convertingCtorCost(TypeInfo::ConstPointer actual, const CallableInfo* ctor) const;
    // Compatibility MINUS the converting-constructor lift branch.
    // Handles const, pointers, rvalue-ref, buffer, auto-deref, auto-ref,
    // closure, numeric widening, callable signature -- everything that
    // doesn't route through `CallableRegistry::findConstructor`. Safe to
    // call from findConstructor's own overload-resolution fallback
    // without infinite recursion.
    int compatibilityBase(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;
    // Two POINTEES, one pointer level below a pointer-to-pointer conversion: compatibilityBase,
    // except that a pointer pointee never meets a non-pointer one. Between pointees that would
    // be an auto-ref or an auto-deref one level down, reading the memory at the wrong depth.
    int pointeeCompatibility(TypeInfo::ConstPointer actual, TypeInfo::ConstPointer expected) const;

    // Outcome of auto-deref reconciliation between two value-context operands.
    struct DerefPair {
        TypeInfo::ConstPointer left;   // value type to operate the left operand as
        TypeInfo::ConstPointer right;  // value type to operate the right operand as
        bool derefLeft;                // left was a pointer that got dereferenced
        bool derefRight;               // right was a pointer that got dereferenced
    };
    // The single home for the "one pointer / other pointer / both pointer"
    // auto-deref decision the compiler applies wherever a pointer meets a value
    // in a value-context binary op or comparison (type checker + cond-branch
    // lowering). Whichever side is a pointer meeting the other's value type is
    // dereferenced to its const-stripped pointee (so a `for c : const v` binder,
    // a `const T*`, reads as `T`); when both are pointers both deref for a value
    // comparison unless `pointerOp` (==@, <@, ...). A side only dereferences
    // when its pointee is compatible with the other operand, so `Foo* < 3` is
    // left untouched for normal overload resolution to reject.
    DerefPair reconcileDeref(TypeInfo::ConstPointer l, TypeInfo::ConstPointer r,
                             bool pointerOp) const;
    int compatibility(const std::vector<TypeInfo::ConstPointer>& argTypes, const TypeInfo::Signature& sigTypes) const;

    // Qualified lookup: returns type from a specific module (nullptr if not found)
    // Use sym::NO_MODULE for local/builtin types. An alias counts only in the module
    // that declared it.
    TypeInfo::ConstPointer get(ISymbol name, ISymbol module) const;

    // An unqualified type name as the code that WROTE it sees it: only definitions in
    // `visible` (CompileContext::visibleModules) count. One -> it; none -> null; several ->
    // null with the modules in `ambiguousModules`.
    TypeInfo::ConstPointer resolveIn(ISymbol name, const VisibleSet& visible,
                                     std::vector<ISymbol>* ambiguousModules) const;

    // An imported struct or enum its module did not export: registered so the module's
    // carried bodies and layouts can use it, nameable only where its module is the unit (the
    // type counterpart of a callable's privateToModule). Set by the module reader.
    void markTypePrivate(TypeInfo::ConstPointer type) { privateTypes_.insert(type); }
    bool isPrivateType(TypeInfo::ConstPointer type) const { return privateTypes_.count(type) > 0; }
    // `type` as a name written in `visible`'s unit: false for another module's private type.
    bool typeNameableIn(TypeInfo::ConstPointer type, const VisibleSet& visible) const {
        return !isPrivateType(type) || type->module == visible.unit;
    }

    // Type registration
    TypeInfo::ConstPointer registerPointer(TypeInfo::ConstPointer base);
    TypeInfo::ConstPointer registerRvalueRef(TypeInfo::ConstPointer base);
    TypeInfo::ConstPointer registerBuffer(TypeInfo::ConstPointer elemType, size_t count);
    // Buffer `buf`'s shape -- a value-parameter length, an expression length, or a count --
    // around element type `elem`. Folds nothing: a deferred length stays deferred.
    TypeInfo::ConstPointer rebuffer(TypeInfo::ConstPointer buf, TypeInfo::ConstPointer elem);

    // Generic buffer: size given by a compile-time integral expression that can't
    // be evaluated yet (e.g. `u64<(N + 63) / 64>` before N is bound). The returned
    // TypeInfo has `size == 0` and points `bufferSizeExpr` at this registry's own
    // expression storage. Substitution folds it to the concrete
    // `registerBuffer(elemType, count)` form once the bindings make it evaluable.
    //
    // TAKES OWNERSHIP of the node. An interned TypeInfo outlives any particular
    // AST, so a borrowed pointer on one dangles; owning the expression here ties
    // its lifetime to the type's. Uniqueness is keyed by the expression's storage
    // slot, so two parses of the same text get distinct entries -- harmless, since
    // they collapse to one concrete buffer post-substitution.
    TypeInfo::ConstPointer registerBuffer(TypeInfo::ConstPointer elemType,
                                          std::unique_ptr<Node> sizeExpr);

    // How substitution EVALUATES one, supplied by the type-checker at startup.
    // Inverted deliberately: comptime evaluation lives in the checker (it needs the
    // callable registry and the diagnostic engine), and the registry must not grow
    // a dependency on it just to fold a length. Reuses
    // TypeChecker::foldComptimeConstant rather than reimplementing folding here,
    // which would be the same evaluator twice.
    // The ISymbol is the module the expression was WRITTEN in, whose visible set any type
    // name in it resolves against.
    using ComptimeFolder = std::function<bool(const Node&,
                                              const FlatMap<ISymbol, TypeInfo::ConstPointer>&,
                                              ISymbol, int64_t&)>;
    void setComptimeFolder(ComptimeFolder f) { comptimeFolder_ = std::move(f); }

    // Install the standard folder from the two things comptime evaluation needs.
    // Called by whoever gets there FIRST, which is the parser: resolving `fe<65>`
    // as a type specializes the struct during PARSING, long before a TypeChecker
    // exists, and a folder installed only by the checker would still be null then --
    // a field's length could not fold and the struct would finalize with a
    // zero-length member. Idempotent; a later install replaces an equivalent one.
    void installComptimeFolder(CompileContext& ctx, DiagnosticEngine& diag);

    // Flatten a struct's field list, resolving a field-position `#if` under
    // `bindings`. Yields borrowed pointers into `decls`, which must outlive `out`.
    // Read them with Node::declName/declType: a branch's declarations are VAR_DECLs.
    //
    // `outAliases` collects the scoped `using`s on each surviving arm block. They come
    // out of the same walk as the fields because they are decided by the same
    // condition: a width-selecting `#if` is useless if the arm's fields survive and
    // the alias naming their type does not.
    // `writtenIn` is the module whose source holds `decls` (the template's).
    void flattenFieldDecls(
        const NodeList& decls,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        ISymbol writtenIn,
        std::vector<const Node*>& out,
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& outAliases);

    // Give `result` the scoped type aliases its template declares, substituted under
    // `bindings`: the struct's own `using`s plus those on whichever arms of a
    // field-position `#if` survive.
    //
    // One function because both specialization paths need it -- a fresh
    // specialization, and a REUSED one that arrived through the .pmod deserializer
    // with no aliases at all (they are not serialized, so generic code saying
    // `T::element_type` would otherwise fall back to a deferred SCOPED_TYPE_ALIAS and
    // fail its var-init check).
    void applyTemplateAliases(
        const GenericTypeTemplate* tmpl,
        TypeInfo::ConstPointer result,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings);

    // Whether `type` is a buffer whose length is not a number yet: an expression, or a value
    // parameter. Its size is 0 and elementCount() reads 0.
    static bool isUnsizedBuffer(TypeInfo::ConstPointer type);
    // The length a buffer type states as a number, though its element may have no size yet
    // (`T<N><3>` states 3). False when it states an expression or a value parameter.
    static bool statedLength(TypeInfo::ConstPointer type, size_t& n);
    // Whether any length in `type`, through its elements, const, pointers and `&&`, is an
    // expression still to fold.
    static bool hasUnfoldedLength(TypeInfo::ConstPointer type);
    // `type` with each of those folded by `fold`; one it cannot evaluate stays as it is.
    using LengthFolder = std::function<bool(const Node&, int64_t&)>;
    TypeInfo::ConstPointer foldBufferLengths(TypeInfo::ConstPointer type, const LengthFolder& fold);
    // The same for a member declared in module `writtenIn`, with nothing bound: a non-generic
    // struct's field, an enum's payload.
    TypeInfo::ConstPointer foldWrittenLengths(TypeInfo::ConstPointer type, ISymbol writtenIn);

    // Fold an expression-sized buffer to a concrete one under `bindings`, or null if
    // it cannot be evaluated yet. `elemType` overrides the element type (for
    // substitution, whose base may itself have changed); null keeps the original's.
    // `writtenIn` is the module whose source holds the length expression.
    TypeInfo::ConstPointer tryFoldBufferSize(
        TypeInfo::ConstPointer type,
        TypeInfo::ConstPointer elemType,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        ISymbol writtenIn);

    // Value-param buffer: `T<N>` where N is a non-type (value) template
    // parameter. No AST sizeExpr (no node-lifetime
    // hazard), no var-decl coupling. The value-param index lives in the
    // BUFFER's dedicated `TypeInfo::valueParamIndex` field. `size == 0`
    // (unresolved); substitution folds it to a concrete
    // `registerBuffer(elem, count)` once the value-param is bound.
    TypeInfo::ConstPointer registerValueParamBuffer(TypeInfo::ConstPointer elemType,
                                                    size_t vpIndex);

    // An integral constant in a type-argument position: the `4` in
    // `pool<int, 4>`. Interned per value, so two `pool<int, 4>` name the same
    // specialization by pointer equality exactly as two `pool<int, char>` do,
    // and every specialization cache / mangled name / genericTypeArgs list keeps
    // working on `vector<TypeInfo::ConstPointer>` unchanged.
    TypeInfo::ConstPointer registerValueConst(size_t value);

    // The parameter side of the same pair: the `N` in `Box<T, N>` written inside
    // a generic signature. Interned per value-param index.
    TypeInfo::ConstPointer registerValueParam(size_t vpIndex);

    // Substitute every generic argument of a specialization through `subst`,
    // writing the results to `out` and returning whether any changed.
    //
    // A template because the two substituteType implementations (this registry's
    // and TypeChecker's, which additionally consults its NTTP value bindings)
    // recurse into different functions while doing the identical walk.
    template <typename SubstFn>
    static bool substituteGenericArgs(const std::vector<TypeInfo::ConstPointer>& args,
                                      std::vector<TypeInfo::ConstPointer>& out,
                                      SubstFn subst) {
        out.clear();
        out.reserve(args.size());
        bool changed = false;
        for (auto a : args) {
            auto s = subst(a);
            out.push_back(s);
            if (s != a) changed = true;
        }
        return changed;
    }

    // If `t` is a value-param buffer, returns true and writes the
    // value-param index to `outIdx`. False otherwise.
    static bool valueParamBufferIndex(TypeInfo::ConstPointer t, size_t& outIdx) {
        if (!t) return false;
        auto* u = t->unwrap();
        if (u->kind == TypeInfo::Kind::BUFFER && u->valueParamIndex >= 0) {
            outIdx = static_cast<size_t>(u->valueParamIndex);
            return true;
        }
        return false;
    }

    // Type-suffix registry: `#typesuffix T <toks> = <rhs>;`. rhsType carries
    // the binder as TYPE_PARAM[0]; at a use site the parser substitutes
    // binder -> base. Single-binder postfix.
    struct TypeSuffixEntry {
        ISymbol binderName;
        std::vector<ISymbol> suffixTokens;
        TypeInfo::ConstPointer rhsType;
        ISymbol module;
    };
    // Throws on a conflict (typeSuffixConflict); a caller holding the directive's location
    // asks typeSuffixConflict first and reports there instead.
    void registerTypeSuffix(ISymbol binder, std::vector<ISymbol> suffixTokens,
                            TypeInfo::ConstPointer rhsType, ISymbol module);
    // Why registering `suffixTokens` -> `rhsType` for `module` would conflict with an earlier
    // registration (another module, another type), or "" when it would not.
    std::string typeSuffixConflict(const std::vector<ISymbol>& suffixTokens,
                                   TypeInfo::ConstPointer rhsType, ISymbol module) const;
    // Find a registered suffix whose token sequence is exactly {tok}
    // (single-token form — the only one supported for now). Returns
    // nullptr if none. Last registration wins on duplicate token.
    const TypeSuffixEntry* findTypeSuffix(ISymbol tok) const;
    // `base` with `suffix` applied: its right-hand side with the binder replaced by `base`
    // (`int` with `!` is `Result<string, int>`).
    TypeInfo::ConstPointer applyTypeSuffix(const TypeSuffixEntry& suffix, TypeInfo::ConstPointer base);

    // All registered #typesuffix entries (module export → .pmod interface).
    const std::vector<TypeSuffixEntry>& getRegisteredTypeSuffixes() const { return typeSuffixes_; }

    TypeInfo::ConstPointer registerConst(TypeInfo::ConstPointer base);
    // The name registerConst interns `base`'s const wrapper under (a pointer's const postfix).
    static ISymbol constNameOf(TypeInfo::ConstPointer base);
    // `base`'s layout is final: the types registered over it before take theirs from it, and the
    // types over those. Its const wrapper (an interface naming `const T` ahead of a recursive T's
    // sizing): registerConst copies the size it sees, and a buffer of the wrapper is sized from
    // it, so a stale 0 made `const T<N>` 0 bytes and no `T<N>` converted to it. Its buffers
    // (`T<2>` written while T waited for the length of a table): left at 0 bytes, a struct
    // holding one laid the next field over it.
    void refreshDerivedLayouts(TypeInfo::ConstPointer base);
    TypeInfo::ConstPointer registerScopedTypeAlias(TypeInfo::ConstPointer typeParam, ISymbol aliasName);
    TypeInfo::ConstPointer registerFunctionPointer(TypeInfo::Signature fields);
    // `sig` is [returnType, params...]; a NULLARY one gets the void sentinel, so every
    // signature is [returnType, void] or [returnType, param1, ...]. CallableInfo::arity
    // reads that convention back.
    void closeNullarySignature(TypeInfo::Signature& sig) const {
        if (sig.size() == 1) sig.push_back(builtins_.t_void);
    }
    TypeInfo::ConstPointer registerLambda(TypeInfo::Signature fields);
    TypeInfo::ConstPointer registerClosure(TypeInfo::Signature fields, ISymbol module);
    // `genericBase`: the template a specialization was made from, empty for any
    // other struct. Passed, never derived from `name`.
    TypeInfo::ConstPointer registerStruct(std::string_view name, ISymbol module, ISymbol genericBase);
    // Set a registered struct's fields and compute size/offsets
    void finalizeStruct(TypeInfo::ConstPointer type, TypeInfo::Fields fields);

    // Register an enum type (forward-declares if variantNames is empty)
    TypeInfo::ConstPointer registerEnum(
        std::string_view name,
        TypeInfo::ConstPointer tagType,
        const std::vector<ISymbol>& variantNames,
        const std::vector<TypeInfo::ConstPointer>& payloadTypes,
        ISymbol module,
        ISymbol genericBase);   // as registerStruct's

    // Finalize a forward-declared enum with variants and compute size
    void finalizeEnum(TypeInfo* mut, TypeInfo::ConstPointer tagType,
        const std::vector<ISymbol>& variantNames,
        const std::vector<TypeInfo::ConstPointer>& payloadTypes);

    // Get or create a coroutine<YieldType> or coroutine<YieldType, MessageType> type
    TypeInfo::ConstPointer registerCoroutine(TypeInfo::ConstPointer yieldType, TypeInfo::ConstPointer messageType);

    // Get or create an ExecutableResult<T> type
    TypeInfo::ConstPointer registerExecutableResult(TypeInfo::ConstPointer yieldType);

    // Register/get an actor type parameterized by actor function name. If
    // messageType is non-null and the actor type doesn't already carry one,
    // it's stored on actorType->base and the per-actor user-facing intrinsics
    // (send, alive, kill, wait_for_actor) are registered with the
    // CallableRegistry — so normal overload resolution finds them, no
    // type-checker special-case needed. Idempotent on the intrinsic
    // registration; safe to call from the type-use parser path with
    // messageType=nullptr (later declaration-site call sets it).
    TypeInfo::ConstPointer registerActor(const ISymbol& actorFuncName,
                                          ISymbol module,
                                          TypeInfo::ConstPointer messageType);

    // Get a positional type parameter placeholder for generics.
    // TYPE_PARAM #0 is shared by all generics' first parameter, #1 by second, etc.
    // They have synthetic names ("$0", "$1") that can't collide with user identifiers.
    TypeInfo::ConstPointer getTypeParam(size_t index);

    // Legacy: register a named type param (only used for special placeholders like __caller_return_type)
    TypeInfo::ConstPointer registerTypeParam(ISymbol name);

    // #SOB transform: create a struct with each field T -> T<count> (a buffer).
    TypeInfo::ConstPointer registerSOB(TypeInfo::ConstPointer structType, size_t count);

    // Type alias: `alias`, declared in `module`, names `target`. Visible where that module is.
    void registerTypeAlias(ISymbol alias, ISymbol module, TypeInfo::ConstPointer target);

    // Generic type alias: using<T> Name = Type; declared in `module`.
    void registerGenericTypeAlias(GenericTypeAlias alias, ISymbol module);
    // `using<U> Name<pattern> = Type;`: a specialization of `module`'s alias `name`. False when
    // `module` declares no generic alias of that name, or one of another arity.
    bool addGenericAliasSpecialization(ISymbol name, ISymbol module, GenericTypeAliasSpecialization spec);
    // `module`'s own generic alias `name`, or null: what a deferred application names.
    const GenericTypeAlias* genericTypeAliasOf(ISymbol name, ISymbol module) const;
    // One visible template alias of that name; null for none, or for several with the
    // modules in `ambiguousModules`.
    const GenericTypeAlias* findGenericTypeAliasIn(ISymbol name, const VisibleSet& visible,
                                                   std::vector<ISymbol>* ambiguousModules) const;
    // The template aliases `module` itself declares, name-sorted (its export set).
    std::vector<const GenericTypeAlias*> genericTypeAliasesOf(ISymbol module) const;

    // Get a generic actor type (for internal use when specific type unknown)
    TypeInfo::ConstPointer getActorType();

    // Whether `name` is a type, alias, template or template alias in a visible module:
    // a parse-shape question (does the name start a type here).
    bool isTypeNameIn(ISymbol name, const VisibleSet& visible) const;

    // Generic type template management
    void registerGenericType(ISymbol name, std::vector<ISymbol> typeParams,
                             std::unique_ptr<Node> astTemplate, TypeInfo::Kind kind,
                             ISymbol module);

    // Module-scoped generic template map: for each name, maps module → GenericTypeTemplate
    using GenericModuleMap = FlatMap<ISymbol, GenericTypeTemplate>;

    // Qualified lookup: returns template from a specific module (nullptr if not found)
    GenericTypeTemplate* findGenericTemplate(ISymbol name, ISymbol module);
    const GenericTypeTemplate* findGenericTemplate(ISymbol name, ISymbol module) const;

    // A template name as the code that WROTE it sees it: only
    // templates in `visible` count. One -> it; none -> null; several -> null with the
    // modules in `ambiguousModules`.
    GenericTypeTemplate* findGenericTemplateIn(ISymbol name, const VisibleSet& visible,
                                               std::vector<ISymbol>* ambiguousModules);
    // Whether any visible module has a template of that name (a parse-shape question:
    // does `Name<` open type arguments here).
    bool hasGenericTemplateIn(ISymbol name, const VisibleSet& visible) const;
    // The templates `module` itself declares, name-sorted (what its .pmod carries).
    std::vector<const GenericTypeTemplate*> genericTemplatesOf(ISymbol module) const;

    TypeInfo::ConstPointer specializeGenericType(ISymbol name, ISymbol module,
        const std::vector<TypeInfo::ConstPointer>& concreteTypes);
    // A specialization whose arguments are all type parameters (`HMap<K, V>`) is, spelled in
    // the canonical $0, $1, ..., the template's parameterized type, which traits and the
    // iterator type propagate from: recorded once, whether the specialization is new or one
    // already registered (a script-local struct registers its own `Run<$0>` as it is parsed).
    void recordTemplateTypeInfo(GenericTypeTemplate* tmpl, ISymbol name, ISymbol module,
        const std::vector<TypeInfo::ConstPointer>& concreteTypes, TypeInfo::ConstPointer result);
    // `Alias<args>`: the target of the most specific specialization whose pattern `args` match,
    // or the alias's own, with its parameters replaced (one argument per parameter; throws
    // otherwise, and on two equally specific matches). An alias with specializations applied to
    // arguments that still hold type parameters is deferred (an ALIAS_APPLY), since the match
    // waits for them.
    TypeInfo::ConstPointer specializeGenericAlias(const GenericTypeAlias& alias,
        const std::vector<TypeInfo::ConstPointer>& args);
    // The deferred `Alias<args>` of `module`'s alias, interned by its spelling.
    TypeInfo::ConstPointer registerAliasApply(ISymbol aliasName, ISymbol module,
        const std::vector<TypeInfo::ConstPointer>& args);
    // Whether `concrete` has `pattern`'s shape, its placeholders bound in `bindings` (each to one
    // type throughout; a value parameter to its constant). Strict, unlike unifyTemplateBindings: a const, a pointer, a generic's
    // template or a leaf that differs is a mismatch.
    static bool matchTypePattern(TypeInfo::ConstPointer pattern, TypeInfo::ConstPointer concrete,
                                 FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings);

    // Push specialized ctor/dtor templates to pendingCtorDtors_ for type checker processing.
    // Called both when creating a new specialization and when reusing an existing one.
    //
    // `specialized` is the type those bindings describe, taken so OWNERSHIP can be
    // DECLARED here instead of discovered later: if the template carries a destructor
    // template then every specialization of it owns, and that is knowable now without
    // instantiating anything. The pending queue is drained at statement/splice
    // boundaries, so a specialization created MID-BODY (a `T[]` local inside a generic
    // function) would otherwise read as non-owning until the next drain.
    void pushCtorDtorTemplates(GenericTypeTemplate* tmpl,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        TypeInfo::ConstPointer specialized);

    // Add a template constructor/destructor to a generic type. Returns the stored node, or
    // null when the template does not exist here (the AST is then dropped).
    Node* addGenericCtor(ISymbol genericName, ISymbol module, std::unique_ptr<Node> ctorAst);
    Node* addGenericDtor(ISymbol genericName, ISymbol module, std::unique_ptr<Node> dtorAst);
    void addParsedGenericDtor(GenericTypeTemplate* tmpl, std::unique_ptr<Node> dtorAst);
    void pushDtorTemplates(GenericTypeTemplate* tmpl,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        TypeInfo::ConstPointer specialized, size_t first);

    // Deferred generic bodies. A generic imported from a pmod keeps
    // its declaration; its body stays serialized until something needs it. `ctx` decodes it
    // with the type resolutions frozen at import. `decl` must already be owned by a registry.
    void deferGenericBody(Node* decl, std::shared_ptr<AstDeserializeContext> ctx,
                          std::vector<uint8_t> bodyBytes);
    // Decode `decl`'s deferred body into it; a no-op when it already has one or never had one
    // (a deleted overload). Throws if a deferred body does not decode to exactly its bytes.
    void ensureGenericBody(const Node* decl);
    // Drop the deferred bodies of a template's ctor / dtor ASTs before those are freed.
    void forgetDeferredBodies(const GenericTypeTemplate& tmpl);
    // The compile is over: free every generic template's declaration and ctor / dtor ASTs, the
    // pending ctor / dtor specializations, and every deferred body. Nothing can instantiate after.
    void releaseGenericTemplateAsts();

    // Pending ctor/dtor specializations produced by specializeGenericType()
    // The type checker processes these (type-check body, register callable, generate IR)
    struct PendingCtorDtor {
        std::unique_ptr<Node> ast;       // Cloned FUNCTION_DECL with substituted param types
        FlatMap<ISymbol, TypeInfo::ConstPointer> bindings;  // TYPE_PARAM -> concrete
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> globals;  // Module globals for template body scope
        ISymbol module;                  // Source module of the generic template
        SourceLocation site;             // instantiationSite when queued
    };
    // The user-written statement or type currently being parsed or checked, so an error
    // inside a specialization it mints can name the line that asked for it. Set by the
    // parser per type and by the checker per statement, never inside a transported body,
    // so it stays at the outermost user site.
    SourceLocation instantiationSite;
    std::vector<PendingCtorDtor>& getPendingCtorDtorSpecializations() { return pendingCtorDtors_; }
    // Entries a drain held back because they are over a type whose decorator has not finished
    // (TypeChecker::drainSpecializationsExcept). Kept apart from the queue, which every drain
    // clears when it ends -- an outer drain, after an inner one held entries back, among them.
    std::vector<PendingCtorDtor>& heldBackCtorDtorSpecializations() { return heldBackCtorDtors_; }

    // Type substitution: TYPE_PARAMs and value parameters replaced through `bindings`, every
    // wrapper and generic re-registered around them. THE ONE WALK, for a generic struct's body
    // and a generic function's signature alike.
    // module: source module of the template being specialized (for nested generic lookup, and
    // where a buffer-size expression was written).
    // fnValueParams: a generic FUNCTION's own value parameters by index -- the ones inferred at
    // a call site from an argument's buffer length -- which only the checker has; else nullptr.
    TypeInfo::ConstPointer substituteType(TypeInfo::ConstPointer type,
        const FlatMap<ISymbol, TypeInfo::ConstPointer>& bindings,
        ISymbol module, const FlatMap<size_t, int64_t>* fnValueParams);

    // Access the builtins
    const Builtins& builtins() const { return builtins_; }

    // Type ID lookup (per-instance)
    TypeInfo::ConstPointer getById(uint32_t id) const;

    // The run's ProgramImage has taken over: the lookups throw from now on.
    void quarantine() { quarantined_ = true; }
    void registerById(TypeInfo::ConstPointer type);
    // The type interned at (name, module), or null. Not get(): no alias resolution, which a
    // registrar checking for its own existing entry must not do.
    TypeInfo* findInterned(ISymbol name, ISymbol module);
    // Intern `type` at (name, module): the entry, and whether this call inserted it. A new
    // entry gets the next id and is indexed by it, here and only here, so no registrar can
    // insert one without its id; and a register-or-get call that finds its type already
    // present spends no id. An existing
    // entry is returned as it is and `type` is dropped.
    std::pair<TypeInfo*, bool> internNew(ISymbol name, ISymbol module, TypeInfo&& type);
    // A BUFFER `key` of `elemType`, `size` bytes (0 = not yet known), in elemType's module:
    // the fields every buffer registrar sets. internBuffer interns it and, on first
    // registration, gives it its iterator type (T*) and `element_type` alias.
    TypeInfo bufferOf(ISymbol key, TypeInfo::ConstPointer elemType, size_t size);
    std::pair<TypeInfo*, bool> internBuffer(TypeInfo&& buffer);

    // THE SAME TYPE, AS THIS REGISTRY KNOWS IT.
    //
    // Registries are per-Runtime, so a TypeInfo* arriving from a module can be a
    // DIFFERENT OBJECT describing the same type, carrying that module's
    // `destructor_` whose funcId indexes that module's dispatch table. Asking by
    // name+module returns the object THIS registry owns.
    //
    // Two sites have to agree on this or they silently mean different things:
    // the DROP lowering, which dispatches through `destructor_`, and the import
    // materializer, which decides what gets a body. If they disagree, the
    // materializer gives a body to one object's destructor while lowering calls
    // the other's -- an unlinked call target, intermittent because it depends
    // on which object a given compile happens to hand over.
    //
    // Returns the input unchanged when the lookup finds nothing, so a
    // script-local or builtin type is never lost.
    TypeInfo::ConstPointer canonical(TypeInfo::ConstPointer type) const {
        if (!type) return type;
        TypeInfo::ConstPointer local = get(type->name, type->module);
        return local ? local : type;
    }

    // Set the callable registry for intrinsic registration callbacks
    // Also registers intrinsics for any container types that were created before this was set
    void setCallableRegistry(CallableRegistry* callables);

    // The unit's declarations are all registered (end of type-check pass 1): from here on a
    // struct specialization's full lifecycle -- copy and move included -- is registered as soon
    // as nothing it depends on is still queued, instead of when something first needs it.
    // Completes every specialization already settled. Idempotent. Reasoning at the definition.
    void markDeclarationsRegistered();
    // Complete every struct specialization none of whose ctor/dtor specializations is still
    // queued. Called by the type checker when it has drained that queue.
    void completeSettledSpecializations();

    // Type predicate: can this type potentially require cleanup?
    // Returns true for a type that MAY own heap allocations: one with a destructor, a
    // closure, a coroutine or actor handle, or a struct or enum with such a field.
    // Actual DROP emission depends on per-variable allocation strategy
    // (e.g., small stack-inline arrays don't need DROP even though needsDrop() is true).
    bool needsDrop(TypeInfo::ConstPointer type);

    // Clone registration for structs
    // Currently clone = byte-copy + constructor call. Custom clone can be added if
    // the constructor approach proves insufficient (e.g., types needing fundamentally
    // different init vs copy logic).
    // void setStructClone(TypeInfo::ConstPointer type, const ISymbol& functionName);
    // bool hasClone(TypeInfo::ConstPointer type) const;
    // ISymbol getCloneName(TypeInfo::ConstPointer type) const;

    // Trait table: data-driven trait name -> bit position mapping
    uint64_t traitBit(ISymbol name) const;
    uint64_t registerTrait(ISymbol name);
    std::vector<ISymbol> getUserDefinedTraits() const;
    std::vector<ISymbol> getUserTraitNames(TypeInfo::ConstPointer type) const;
    // Same, for a raw flags word -- a generic template carries trait bits without
    // being a TypeInfo, and the pmod writer needs its user-trait names too.
    std::vector<ISymbol> getUserTraitNamesForFlags(uint64_t flags) const;
    uint64_t builtinTraitMask() const;

    // Mark a generic TEMPLATE so every specialization inherits `bits`. Applies to
    // specializations already in the template's cache as well, so the directive
    // works regardless of whether it is written before or after the first use.
    // Returns false iff no template of that name/module exists.
    bool addGenericTemplateTraits(ISymbol name, ISymbol module, uint64_t bits);

    // Trait bits marked on a generic template, 0 if none.
    uint64_t genericTemplateTraits(ISymbol name, ISymbol module) const;

    // Iterate every (templateName, module, traitBits) mark. Only marked
    // templates appear, so this is also the export list.
    template<typename Fn>
    void forEachGenericTemplateTrait(Fn&& fn) const {
        for (const auto& [name, byModule] : genericTemplateTraits_) {
            for (const auto& [module, bits] : byModule) {
                fn(name, module, bits);
            }
        }
    }
    const FlatMap<ISymbol, uint64_t>& traitTable() const { return traitTable_; }

    // Add flags to a type, and to every specialization of a template's own type.
    void addTypeFlags(TypeInfo::ConstPointer type, uint64_t flags);

    // The bits source code may set for `traitName` (`#addTrait`, an `#on_register` body's
    // `_type_add_trait`), into `bits`; returns why it may not, or empty.
    std::string settableTraitBits(ISymbol traitName, uint64_t& bits) const;

    // Traits an `#on_register` body gave a type. Every compile derives them again and a module's
    // interface leaves them out (derivedTraitsOf); a bit the type also has from a written
    // `#addTrait` is not one of them.
    void addDerivedTraits(TypeInfo::ConstPointer type, uint64_t bits);
    uint64_t derivedTraitsOf(TypeInfo::ConstPointer type) const;

    // The traits declared with `requires` (trait_requirements.h). No type's flags hold one.
    void setTraitDerived(uint64_t bit) { requiresBits_ |= bit; }
    bool isTraitDerived(uint64_t bit) const { return (requiresBits_ & bit) != 0; }

    // Propagate flags from a template's templateTypeInfo to all existing concrete
    // specializations.  Specializations created before a flag was set on the
    // template (e.g., Array<char> created before begin<T>/end<T> set ITERABLE)
    // need this retroactive update.
    void propagateTemplateFlagsToSpecializations(TypeInfo::ConstPointer templateType, uint64_t flags);

    // Counterpart of the above for iteratorType.  When checkIterableProtocol
    // establishes a generic template's iterator (e.g. Array<$0> -> $0*) AFTER
    // some concrete specializations already exist (e.g. Array<ReMatch> built
    // before begin<T>/end<T> were registered), those specializations never get
    // an iteratorType from specializeGenericType's substitution path.  This
    // retroactively substitutes the template iterator under each existing
    // specialization's bindings so they hit the fast for-loop path.
    void propagateTemplateIteratorTypeToSpecializations(
        TypeInfo::ConstPointer templateType, TypeInfo::ConstPointer templateIterType);

    // Derive iteratorType for a concrete generic specialization that was
    // created OUTSIDE specializeGenericType (e.g. deserialized from a .pmod
    // via registerStruct — iteratorType/genericTypeArgs are not serialized).
    // Finds the owning generic template by base name across all modules and,
    // if that template is iterable, structurally unifies the template's
    // parameterized TypeInfo against `specType` to recover bindings, then
    // substitutes the template iteratorType.  No-op if already set or no
    // iterable template is found.
    void deriveSpecializationIteratorType(TypeInfo::ConstPointer specType);
    // What a specialization takes from its iterable template, by either path above: the
    // iterator type substituted under its bindings, and the template's traits (ITERABLE
    // among them), without which the iterator type alone leaves it read as not iterable.
    void adoptTemplateIteration(TypeInfo::ConstPointer specType, TypeInfo::ConstPointer templateType,
                                TypeInfo::ConstPointer iterType);

    // Cached bit values for built-in traits — populated once in constructor.
    // Eliminates unordered_map lookup on every flag check (hot path optimization).
    struct BuiltinBits {
        uint64_t BUILTIN = 0;
        uint64_t SIGNED = 0;
        uint64_t NUMERIC = 0;
        uint64_t INTEGRAL = 0;
        uint64_t FLOATING_POINT = 0;
        uint64_t HANDLE = 0;
        uint64_t CONTAINER = 0;
        uint64_t CALLABLE = 0;
        uint64_t ITERABLE = 0;
        uint64_t KEY_VALUE = 0;
        uint64_t SET_LIKE = 0;
        uint64_t MATCH = 0;
        uint64_t HAS_CONSTRUCTOR = 0;
        uint64_t HAS_DESTRUCTOR = 0;
        uint64_t NEEDS_CLEANUP = 0;
        uint64_t NEEDS_CONSTRUCTION = 0;
        uint64_t INLINE_COMPOSITE = 0;
        uint64_t INDEXABLE = 0;
        uint64_t CONTAINS_TYPE_PARAM = 0;
        uint64_t HAS_COPY_CTOR = 0;
        uint64_t HAS_DEFAULT_CTOR = 0;
        uint64_t HAS_MOVE_CTOR = 0;
        uint64_t NEEDS_INIT = 0;
        // Comptime-only: a value of this type is a handle into a
        // compiler-owned arena that exists only during
        // compilation. Storing one in a runtime position (global, struct field,
        // non-comptime return) is a type error. Set on `Syntax`.
        uint64_t COMPTIME_ONLY = 0;
        // Copying is explicitly forbidden by the type's author (deleted copy
        // ctor). Consulted by isCopyable / isMemberwiseCopyable as a veto over
        // the structural answer; never set from those predicates.
        uint64_t NONCOPYABLE = 0;
        // The bytes may never move to a different address. Consulted by
        // isRelocatable, which the byte-moving container paths ask.
        uint64_t PINNED = 0;
        // move() is forbidden. Implied by PINNED, since a move relocates.
        uint64_t NONMOVABLE = 0;
        // A hand-written copy constructor takes `const T* src` / `T* src`.
        uint64_t COPY_FROM_CONST = 0;
        uint64_t COPY_FROM_MUTABLE = 0;
        uint64_t USER_DESTRUCTOR = 0;     // a destructor of its own, not only field glue
        uint64_t NON_OWNING = 0;          // that destructor does not own its pointer fields' targets
        uint64_t MUST_USE = 0;            // a call returning one, its value unused, is warned
    };
    const BuiltinBits& bits() const { return bits_; }

    // Flag-based checks (fast single-bit tests via cached bit values)
    [[nodiscard]] bool isCallable(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.CALLABLE) != 0; }
    [[nodiscard]] bool isContainer(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.CONTAINER) != 0; }
    [[nodiscard]] bool isIterable(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.ITERABLE) != 0; }
    [[nodiscard]] bool isKeyValueContainer(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.KEY_VALUE) != 0; }
    [[nodiscard]] bool isSetContainer(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.SET_LIKE) != 0; }
    [[nodiscard]] bool hasConstructor(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HAS_CONSTRUCTOR) != 0; }
    [[nodiscard]] bool hasDefaultConstructor(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HAS_DEFAULT_CTOR) != 0; }
    [[nodiscard]] bool hasCopyConstructor(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HAS_COPY_CTOR) != 0; }
    [[nodiscard]] bool hasMoveConstructor(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HAS_MOVE_CTOR) != 0; }
    // Whether a copy of a `const T` may be a mutable `T`: C++'s rule, const being shallow.
    // Yes unless a copy constructor on the way refuses a const source -- T's own taking
    // `T* src` (C++'s `T(T&)`), or, copied memberwise, a field's (C++'s implicit
    // `T(T&)` for a class with such a member). A pointer always copies.
    [[nodiscard]] bool copyMayDropConst(TypeInfo::ConstPointer type) const;
    // `t` without a top-level `const` -- and only that: unlike `unwrap()` it keeps a `T&&`,
    // which is a move, never the same type as a `T` for the purpose of "is this a copy".
    [[nodiscard]] static TypeInfo::ConstPointer withoutConst(TypeInfo::ConstPointer t) noexcept {
        return t && t->isConst() && t->base ? t->base : t;
    }
    // A copy constructor declaration's source parameter, `T* src` or `const T* src`, or null
    // when `fn` is not one (an operator, a deleted declaration, another constructor).
    [[nodiscard]] TypeInfo::ConstPointer copyCtorSource(const Node& fn) const;
    // The walk, with the types it is inside: a recursive type (`JsonValue` holding a
    // `JsonValue[]`) reaches itself through a generic argument, and re-entering one answers
    // yes -- it may drop const unless something else in it forbids it.
    [[nodiscard]] bool copyMayDropConst(TypeInfo::ConstPointer type,
                                        std::vector<const TypeInfo*>& inside) const;
    // The cost of binding an ARGUMENT to a parameter: compatibility, plus C++'s reference
    // rule for a parameter the calling convention BORROWS. A by-value parameter of a type
    // that needs cleanup is passed by address and the callee's writes reach the caller
    // (reference ch06), so it binds like C++'s `T&`: never a const T argument, nor a pointer
    // to one auto-dereffed into it -- only a `const T` parameter takes those. A conversion
    // (a `const char*` into a `string`) builds a fresh temporary and is not a borrow.
    [[nodiscard]] int argumentCompatibility(TypeInfo::ConstPointer actual,
                                            TypeInfo::ConstPointer param) const;
    [[nodiscard]] bool hasDestructor(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HAS_DESTRUCTOR) != 0; }
    // A destructor of its own (USER_DESTRUCTOR), not only the glue for its fields; known from
    // the moment the type exists.
    [[nodiscard]] bool hasUserDestructor(TypeInfo::ConstPointer type) const noexcept;
    // What declaring a constructor `sig` (`[T, args...]`, `[T, void]` for none) tells about `type`:
    // the lifecycle slot it fills (`hasSlot`), and the traits it gives the type. ONE rule, for an
    // ordinary type's constructors as each is encountered and for a specialization's, which its
    // template gives it all at once when it is created (pushCtorDtorTemplates). `deleted`: the
    // declaration is `= delete`; `synthesized`: the compiler made it (the memberwise copy).
    struct ConstructorFacts {
        bool hasSlot = false;
        TypeInfo::LifecycleSlot slot = TypeInfo::LifecycleSlot::DefaultCtor;
        uint64_t flags = 0;
    };
    [[nodiscard]] ConstructorFacts constructorFacts(TypeInfo::ConstPointer type, const TypeInfo::Signature& sig,
                                                    bool deleted, bool synthesized) const;
    [[nodiscard]] bool hasOwningFields(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                auto ft = t->fields.types[i];
                if (ft && (ft->isPointer() || needsCleanup(ft))) return true;
            }
        } else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.types.size(); ++i) {
                auto pt = t->fields.types[i];
                if (pt && TypeInfo::isRealPayload(pt) &&
                    (pt->isPointer() || needsCleanup(pt))) return true;
            }
        }
        return false;
    }
    /// Returns true if this type forbids zero-init (`T x;` with no initializer):
    /// either T itself has NEEDS_INIT, or T transitively contains an inline
    /// NEEDS_INIT field. Pointer fields stop the recursion (`T*` bytes can
    /// be null; the pointee isn't laid out inline). Generic containers
    /// (Array, umap, etc.) hold T via a pointer in their storage, so
    /// `Array<NEEDS_INIT_T>` is fine — the field walk only sees `T*`.
    [[nodiscard]] bool needsInit(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type ? type->unwrap() : nullptr;
        if (!t) return false;
        if (t->flags & bits_.NEEDS_INIT) return true;
        if (t->kind == TypeInfo::Kind::POINTER || t->kind == TypeInfo::Kind::RVALUEREF) {
            return false;  // pointer bytes can be null; pointee not inline
        }
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (t->fields.types[i] && needsInit(t->fields.types[i])) return true;
            }
        }
        else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (t->base && needsInit(t->base)) return true;
        }
        else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (TypeInfo::isRealPayload(t->fields.types[i]) && needsInit(t->fields.types[i])) return true;
            }
        }
        return false;
    }
    /// Freeze policy: a comptime `#run` result must be a fully-owned RAII value that
    /// can be serialized to a static image and reconstructed at program startup. A
    /// code-bearing HANDLE — closure / function_ptr / coroutine / generator / actor —
    /// carries an identity meaningful only inside the compiling process (an interpreter
    /// funcId, a heap-allocated capture environment, a scheduler fiber), so it cannot
    /// cross the comptime->runtime boundary. Return the first such handle type found
    /// anywhere in `type`'s owned value graph (the root itself, struct fields, enum
    /// payloads, buffer/array elements), or nullptr if the value is freezable.
    ///
    /// This is TYPE-driven on purpose. The runtime freeze barrier (phorm_freeze_error)
    /// only rejects a stored *pointer* whose value is a non-owned address; but under the
    /// interpreter (where comptime runs) a closure's code identity is a small funcId
    /// integer, not an address, so it slips past the pointer check and the value
    /// silently miscompiles. A structural type walk catches the handle regardless of how
    /// its runtime representation happens to encode the code reference. Raw pointers are
    /// NOT followed (a borrowed pointee is not owned by the frozen value; the pointer
    /// itself is handled by the class-2/class-3 reloc machinery).
    [[nodiscard]] TypeInfo::ConstPointer findNonFreezableHandle(TypeInfo::ConstPointer type) const {
        FlatSet<const TypeInfo*> visited;
        return findNonFreezableHandleImpl(type, visited);
    }
    [[nodiscard]] TypeInfo::ConstPointer findNonFreezableHandleImpl(
            TypeInfo::ConstPointer type, FlatSet<const TypeInfo*>& visited) const {
        if (!type) return nullptr;
        auto* t = type->unwrap();
        if (!visited.insert(t).second) return nullptr;
        if (type->isClosure() || type->isFunctionPtr() || type->isCoroutine() ||
            type->isActor())
            return type;
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i)
                if (auto h = findNonFreezableHandleImpl(t->fields.types[i], visited)) return h;
            // Owned container elements (Array<T>, uset<T>, ...) live behind a backing
            // pointer field, so the fields loop above sees the pointer, not T. Follow the
            // element_type alias the container defines to reach T (e.g. Array<closure>).
            if (auto elem = t->getTypeAlias(ISYM("element_type")))
                if (auto h = findNonFreezableHandleImpl(elem, visited)) return h;
        }
        else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (auto h = findNonFreezableHandleImpl(t->base, visited)) return h;
        }
        else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.size(); ++i)
                if (TypeInfo::isRealPayload(t->fields.types[i]))
                    if (auto h = findNonFreezableHandleImpl(t->fields.types[i], visited)) return h;
        }
        return nullptr;
    }
    /// Returns true if this type needs cleanup: has a user destructor, or recursively
    /// contains fields/elements/payloads that need cleanup.
    [[nodiscard]] bool needsCleanup(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (t->flags & bits_.HAS_DESTRUCTOR) return true;
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (t->fields.types[i] && needsCleanup(t->fields.types[i])) return true;
            }
        }
        else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (t->base && needsCleanup(t->base)) return true;
        }
        else if (t->kind == TypeInfo::Kind::ENUM) {
            // A UNION is an enum with NO TAG, and that makes it inert here: with
            // nothing recording which arm is live, no generated code can pick one
            // to destroy, so the compiler destroys NEITHER and the owner's own
            // destructor does the work. `string` is the canonical example -- its
            // `stringData` overlays `Array<char>` with an inline buffer, and
            // `destructor string` decides from its own SSO bit.
            //
            // Saying "needs cleanup" while refusing to generate cleanup is a
            // contradiction with two failure modes: a struct whose only managed
            // member is a union field would get a drop expanded with no synthesized
            // glue destructor to call, and a bare union local would get
            // `registerEnumLifecycle`'s per-variant teardown -- code that switches
            // on a tag byte the type does not have, and so destroys whichever arm
            // the live bytes happen to select.
            //
            // A union with an EXPLICIT destructor is unaffected: HAS_DESTRUCTOR is
            // checked above this, and writing one is the author stating they know
            // which arm is live.
            if (t->isUnion()) return false;
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (TypeInfo::isRealPayload(t->fields.types[i]) && needsCleanup(t->fields.types[i])) return true;
            }
        }
        return false;
    }
    /// Canonical "materialize this value through its address, not a register"
    /// classification, shared by every site that flows a whole value of type T
    /// into a slot: call-argument passing, and ternary/merge result placement.
    /// A value goes by address when it either does not fit in a general register
    /// (`size > 8`) OR owns a resource (`needsCleanup`, so the placement must
    /// deep-copy/move and the slot participates in drop tracking). Keep this the
    /// ONE definition: a merge site with a weaker `needsCleanup`-only gate sends a
    /// 16-byte non-cleanup string_view through the scalar (single-register) path,
    /// corrupting the destination slot. Callers that only care about the ABI struct-return
    /// question (a <=8 needsCleanup handle returns in RAX) keep their own
    /// `size > 8` check -- that is a different question, do not fold it in here.
    ///
    /// A BUFFER of any size, and a `T&&`, go by address too: that is how the callee
    /// binds them (setupParams), so every call site, inline binder and merge must say
    /// the same. Without the buffer term a plain `u8<8>` argument would be sent as its
    /// VALUE -- for a buffer, the caller's own address -- so no copy would be made and
    /// the by-value callee would write straight into the caller's storage.
    [[nodiscard]] bool passByPointer(TypeInfo::ConstPointer type) const noexcept {
        return type && (needsCleanup(type) || type->size > 8 || type->isBuffer() ||
                        type->isRvalueRef());
    }
    /// gcc's estimate_move_cost (tree-inline.cc) in its size units: one per 8-byte piece, and
    /// an aggregate too large to move piecewise is a memcpy call, 4. The inline price's unit.
    [[nodiscard]] static int insnMoveCost(TypeInfo::ConstPointer type) noexcept {
        if (!type || type->size == 0) return 1;
        const int pieces = static_cast<int>((type->size + 7) / 8);
        return pieces > 4 ? 4 : pieces;
    }
    /// Returns true if a value of this type may be copied AT ALL, by any means:
    /// a user-written copy ctor, or the compiler's structural (memcpy + recursive
    /// field-wise) copy. THE legality predicate, the one every copy site should
    /// ask (assignment, copy-construction, by-value param, by-value return).
    ///
    /// Mirrors the Rust "Drop ⇒ not Copy" discipline: a type that owns a resource
    /// (has its own destructor) without telling the compiler how to duplicate it
    /// can't be copied. POD and managed-field composites without their own
    /// destructor stay copyable, since emitFieldCopy can deep-copy their fields
    /// via the fields' own copy ctors (Array, string, etc.).
    ///
    /// The genuinely-implicit question (may the compiler SYNTHESIZE a memberwise
    /// copy?) is `isMemberwiseCopyable` below; the two differ exactly on a
    /// hand-written copy ctor, which makes a type copyable but must NOT get a
    /// synthesized one.
    ///
    /// NONCOPYABLE vetoes both arms, and is checked BEFORE hasCopyConstructor:
    /// the veto has to outrank an existing copy ctor, or a type that acquires one
    /// (synthesis, or a template's inherited HAS_COPY_CTOR) would silently become
    /// copyable again.
    [[nodiscard]] bool isCopyable(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (t->flags & bits_.NONCOPYABLE) return false;  // author forbade it
        if (hasCopyConstructor(t)) return true;   // user told the compiler how
        return isMemberwiseCopyable(t);
    }
    /// Returns true if the compiler can generate a correct STRUCTURAL copy of this
    /// type without a user-written copy ctor. This is the synthesis question, and
    /// the reason it is separate from `isCopyable`: a type with a hand-written copy
    /// ctor is copyable but must not receive a synthesized one.
    ///
    ///   1. a member that is not copyable -> neither is the whole: a field, a buffer's
    ///                         element or an enum payload (Outer { Inner i; } where
    ///                         Inner owns a resource without a copy ctor, or holds a
    ///                         member whose copy ctor is deleted).
    ///   2. !needsCleanup(T) -> POD-like, structural copy is trivially correct.
    ///   3. userDestructor_  -> a USER-written destructor owns raw state with no
    ///                         paired copy ctor; memcpy would alias the resource and
    ///                         double-free at destruct. Reject. (Keyed on the user
    ///                         dtor, NOT HAS_DESTRUCTOR: the latter also covers
    ///                         compiler-synthesized glue destructors, whose types are
    ///                         memberwise-copyable when their members are.)
    ///
    /// The recursion asks `isCopyable` of each member, NOT isMemberwiseCopyable: a
    /// field carrying its own copy ctor (Array, string) is exactly what makes the
    /// parent structurally copyable, because emitFieldCopy calls that ctor. It runs
    /// before the needsCleanup test, which says nothing about copying: a composite of a
    /// type that owns nothing but has a deleted copy ctor owns nothing either, and
    /// copying it would duplicate the member its author forbade copying (`Box b = a;` for
    /// `Box { Handle h; }`, a `Result<int, Handle>`, and so the `!` on a named one).
    [[nodiscard]] bool isMemberwiseCopyable(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        // Before the !needsCleanup early-out, which would otherwise wave through a
        // NONCOPYABLE type that owns nothing -- the shape atomic<T> has. This also
        // keeps the synthesis gate from handing such a type a copy ctor, which would
        // then satisfy isCopyable's hasCopyConstructor arm and undo the veto.
        if (t->flags & bits_.NONCOPYABLE) return false;
        if (nonCopyableMember(t))   return false;
        if (!needsCleanup(t))   return true;
        return (t->flags & bits_.USER_DESTRUCTOR) == 0;
    }
    /// Whether giving a value of this type up is the same as copying it: `move(x)` leaves the
    /// source as it was, and any value binds a `T&&`. A type with nothing to clean up, unless
    /// its copy is forbidden: a move of that one leaves its source empty, as an owner's does,
    /// or it would make the second value its author ruled out.
    [[nodiscard]] bool movesByCopy(TypeInfo::ConstPointer type) const noexcept {
        return !needsCleanup(type) && isCopyable(type);
    }
    /// The first member of a composite that is not copyable (isCopyable) -- a struct's
    /// field, a buffer's element, an enum's payload -- else nullptr. What makes the whole
    /// non-copyable, and what its diagnostic names.
    [[nodiscard]] TypeInfo::ConstPointer nonCopyableMember(const TypeInfo* t) const noexcept {
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                auto ft = t->fields.types[i];
                if (ft && !isCopyable(ft)) return ft;
            }
        } else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (t->base && !isCopyable(t->base)) return t->base;
        } else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.types.size(); ++i) {
                auto pt = t->fields.types[i];
                if (pt && TypeInfo::isRealPayload(pt) && !isCopyable(pt)) return pt;
            }
        }
        return nullptr;
    }
    /// Returns true if this type's bytes may be moved to a different address by a
    /// path that calls NOTHING: `realloc` (Array growth), `memmove` (Array insert /
    /// erase), `memcpy` (swap). False for a PINNED type, and for anything that
    /// transitively CONTAINS one inline, since relocating the outer object
    /// relocates the inner bytes with it.
    ///
    /// Separate from isCopyable on purpose. Deleting every constructor a type has
    /// does not make it non-relocatable, because none of the relocating paths call
    /// a constructor. Rust draws the same line (everything is memcpy-movable; `Pin`
    /// is a distinct layer); C++ only appears to conflate them because vector
    /// growth happens to require a move or copy ctor, which Phorm's does not.
    ///
    /// Pointer fields stop the recursion: relocating a `T*` moves the pointer, not
    /// the pointee, so `Array<PinnedThing*>` is fine.
    [[nodiscard]] bool isRelocatable(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (!t) return true;
        if (t->flags & bits_.PINNED) return false;
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                auto ft = t->fields.types[i];
                if (ft && !ft->isPointer() && !isRelocatable(ft)) return false;
            }
        } else if (t->kind == TypeInfo::Kind::BUFFER) {
            // A buffer relocates its elements with it, so `Pinned<N>` as a FIELD of
            // something that moves is still a problem. The buffer standing on its
            // own is fine and stays legal: it never reallocs, which is the shape
            // the Chase-Lev ring needs.
            if (t->base && !t->base->isPointer() && !isRelocatable(t->base)) return false;
        } else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.types.size(); ++i) {
                auto pt = t->fields.types[i];
                if (pt && TypeInfo::isRealPayload(pt) && !pt->isPointer() &&
                    !isRelocatable(pt)) return false;
            }
        }
        return true;
    }

    /// Returns true if COPYING this type needs non-trivial (deep) work -- i.e.
    /// `emitFieldCopy` would emit a copy-ctor call rather than rely on the bulk
    /// memcpy: the type has a copy ctor, or (recursively) a field / element /
    /// payload does. This is the correct filter for "does this enum variant need
    /// a per-variant copy branch" -- NOT `needsCleanup` (has a destructor), which
    /// is true for MOVE-ONLY types (destructor, no copy ctor) whose copy is a
    /// plain shallow memcpy, so filtering copy branches on it emits an empty
    /// branch that folds to a degenerate `je M ; jmp M` (see emitEnumVariantCopy).
    /// `needsCleanup` stays correct for the
    /// symmetric DESTROY filter.
    [[nodiscard]] bool needsDeepCopy(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (hasCopyConstructor(t)) return true;
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i)
                if (t->fields.types[i] && needsDeepCopy(t->fields.types[i])) return true;
        } else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (t->base && needsDeepCopy(t->base)) return true;
        } else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.types.size(); ++i) {
                auto pt = t->fields.types[i];
                if (pt && TypeInfo::isRealPayload(pt) && needsDeepCopy(pt)) return true;
            }
        }
        return false;
    }
    /// Returns true if this type needs copy construction: has a user constructor, or recursively
    /// contains fields/elements/payloads that need copy construction.
    [[nodiscard]] bool needsConstruction(TypeInfo::ConstPointer type) const noexcept {
        auto* t = type->unwrap();
        if (t->flags & bits_.HAS_CONSTRUCTOR) return true;
        if (t->kind == TypeInfo::Kind::STRUCT) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (t->fields.types[i] && needsConstruction(t->fields.types[i])) return true;
            }
        }
        else if (t->kind == TypeInfo::Kind::BUFFER) {
            if (t->base && needsConstruction(t->base)) return true;
        }
        else if (t->kind == TypeInfo::Kind::ENUM) {
            for (size_t i = 0; i < t->fields.size(); ++i) {
                if (TypeInfo::isRealPayload(t->fields.types[i]) && needsConstruction(t->fields.types[i])) return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool isHandle(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.HANDLE) != 0; }
    [[nodiscard]] bool isBuiltin(TypeInfo::ConstPointer type) const noexcept {
        if (type->base) return isBuiltin(type->base);
        return (type->flags & bits_.BUILTIN) != 0;
    }

    [[nodiscard]] bool isSigned(TypeInfo::ConstPointer type) const noexcept {
        if (type->isConst()) return isSigned(type->base);
        return (type->flags & bits_.SIGNED) != 0;
    }

    [[nodiscard]] bool isNumeric(TypeInfo::ConstPointer type) const noexcept {
        if (type->isConst()) return isNumeric(type->base);
        return (type->flags & bits_.NUMERIC) != 0;
    }

    // A number literal's own type, from its text: the first of {int, i64, u64} holding its value
    // (C's rule), or float / double by an `f` suffix. nullptr for an integer too large for u64.
    TypeInfo::ConstPointer numericLiteralType(std::string_view lexeme) const;

    [[nodiscard]] bool isIntegral(TypeInfo::ConstPointer type) const noexcept {
        if (type->isConst()) return isIntegral(type->base);
        return (type->flags & bits_.INTEGRAL) != 0;
    }

    [[nodiscard]] bool isFloatingPoint(TypeInfo::ConstPointer type) const noexcept {
        if (type->isConst()) return isFloatingPoint(type->base);
        return (type->flags & bits_.FLOATING_POINT) != 0;
    }

    // Whether `bit_cast<to>(v)` of a `from` reads v's bits: a float or double and an integer of
    // its size, either way, or a pointer as a 64-bit integer. Never an integer as a pointer: it
    // carries no provenance.
    [[nodiscard]] bool isBitCast(TypeInfo::ConstPointer from, TypeInfo::ConstPointer to) const;

    // A number, bool, char, enum without payloads (zero: its first variant) or pointer: a type
    // whose zero is one register's worth, so `T()` at it is that zero (a constructor call with
    // no constructor, IRGen::genZeroValue).
    [[nodiscard]] bool hasScalarZero(TypeInfo::ConstPointer type) const;

    // A value that is its bytes and nothing else: numbers, bools, chars, payload-free enums,
    // and buffers and structs of them with nothing to drop. A constructor does not disqualify:
    // it ran when the value was made, and plain fields own nothing. No pointer anywhere,
    // so the bytes mean the same in any process -- a compile-time value of this type can be
    // the segment's initial data (a `#run` initializer).
    [[nodiscard]] bool isPlainData(TypeInfo::ConstPointer type) const;

    // FP-side of arithmetic promotion : if either operand is floating-
    // point, return the wider FP type (double > float). Returns nullptr
    // when neither operand is FP -- caller falls back to integer
    // promotion. Shared by promoteArithmeticTypes (type_checker.cpp) and
    // IRGen's branch-context comparison fast path, so neither re-derives
    // the rule.
    [[nodiscard]] TypeInfo::ConstPointer promoteFp(
            TypeInfo::ConstPointer l, TypeInfo::ConstPointer r) const noexcept;

    // C's integer promotion (C11 6.3.1.1): an integral primitive narrower than `int`
    // (u8, i8, u16, i16, char, bool) is `int`, which holds every value of each.
    [[nodiscard]] TypeInfo::ConstPointer integerPromote(TypeInfo::ConstPointer t) const noexcept;

    // C's usual arithmetic conversions (C11 6.3.1.8), the type a binary arithmetic op
    // computes in and an integer comparison compares at: FP wins (promoteFp); else both
    // sides promoted (integerPromote), the wider wins, and at one width unsigned wins.
    [[nodiscard]] TypeInfo::ConstPointer promoteArithmetic(
            TypeInfo::ConstPointer l, TypeInfo::ConstPointer r) const noexcept;

    /// Indexable container: supports operator[] with integer index.
    [[nodiscard]] bool isIndexable(TypeInfo::ConstPointer type) const noexcept { return (type->unwrap()->flags & bits_.INDEXABLE) != 0; }

    // Type ID watermark for save/restore between shared tests
    uint32_t getNextTypeId() const { return nextTypeId_; }
    void setNextTypeId(uint32_t id) { nextTypeId_ = id; }

    // Iterate all types (name → module → TypeInfo)
    template<typename Fn>
    void forEachType(Fn&& fn) const {
        for (const auto& [name, moduleMap] : typeMap_) {
            for (const auto& [module, typeInfo] : moduleMap) {
                fn(name, module, &typeInfo);
            }
        }
    }


private:
    // Internal type map: name → (module → TypeInfo)
    using PointerMap = FlatMap<ISymbol, TypeModuleMap>;
    PointerMap typeMap_;
    Builtins builtins_;

    // addDerivedTraits' record: the bits each type has only by what is registered.
    std::unordered_map<TypeInfo::ConstPointer, uint64_t> derivedTraits_;
    uint64_t requiresBits_ = 0;   // setTraitDerived's

    // Callback for intrinsic registration (set by CallableRegistry)
    CallableRegistry* callables_ = nullptr;
    // Set by markDeclarationsRegistered: settled struct specializations register their whole
    // lifecycle then, instead of waiting for a copy site or the IRGen sweep.
    bool declarationsRegistered_ = false;
    // Specializations already completed, so the repeated settle passes do no work twice.
    std::unordered_set<TypeInfo::ConstPointer> lifecycleCompleted_;
    // One struct specialization's full lifecycle (copy and move synthesized as the sweep would),
    // for a type that needs cleanup. The shared step of every path above.
    void completeSpecializationLifecycle(TypeInfo::ConstPointer spec);

    // Positional TYPE_PARAM pool: index → TypeInfo (stored in typeMap_ under synthetic names "$0", "$1", ...)
    // Shared across all generics — struct<A> and struct<B> both use typeParamPool_[0].
    std::vector<TypeInfo::ConstPointer> typeParamPool_;

    // Registered `#typesuffix` patterns.
    std::vector<TypeSuffixEntry> typeSuffixes_;

    // std::unordered_map<TypeInfo::ConstPointer, ISymbol> structClones_;  // Reserved for custom clone

    // Helper to create and register a type (typeId from module_format.h BuiltinTypeId or nextTypeId_++)
    TypeInfo::ConstPointer createType(TypeInfo::Kind kind, const std::string& name, size_t size, size_t align, uint64_t typeFlags, uint32_t typeId);

    // Types deferred because a field/payload has size=0 (incomplete forward-declared type).
    // Re-finalized when the incomplete type gets its real size via finalizeStruct/finalizeEnum.
    struct DeferredType {
        TypeInfo* type;
        // Struct finalization data
        TypeInfo::Fields fields;
        // Enum finalization data
        TypeInfo::ConstPointer tagType = nullptr;
        std::vector<ISymbol> variantNames;
        std::vector<TypeInfo::ConstPointer> payloadTypes;
        bool isEnum = false;
    };
    std::vector<DeferredType> deferredTypes_;

    // The buffers of a stated length whose element had no layout when they were registered:
    // sized by refreshDerivedLayouts. elementCount() is size / element size, so the length is
    // kept here until then.
    struct UnsizedBuffer {
        TypeInfo* type;
        size_t count;
    };
    std::vector<UnsizedBuffer> unsizedBuffers_;

    // Process deferred types — called after any type finalization completes
    void finalizeDeferredTypes();

    // Next type ID for custom types. Starts at FIRST_CUSTOM_TYPE, set in the
    // constructor so this header need not include module_format.h.
    uint32_t nextTypeId_;

    // Per-instance type ID lookup table: typeId -> TypeInfo*
    std::vector<TypeInfo::ConstPointer> byId_;

    // Type aliases: alias name → target type pointer
    // Buffer-length expressions this registry OWNS; each buffer type's
    // TypeInfo::bufferSizeExpr points at one of these. Owned rather than borrowed so
    // an interned buffer type cannot outlive the expression that gives it a length.
    NodeList bufferSizeExprs_;

    // Installed by the type-checker; see setComptimeFolder.
    ComptimeFolder comptimeFolder_;

    // Type aliases: name -> (declaring module -> target), like every other type name.
    FlatMap<ISymbol, FlatMap<ISymbol, TypeInfo::ConstPointer>> aliasMap_;

    // See markTypePrivate.
    std::unordered_set<TypeInfo::ConstPointer> privateTypes_;

    // resolveIn: definitions of `name` that `inScope(module, type)` accepts (`type` null
    // for an alias).
    template <typename InScope>
    TypeInfo::ConstPointer resolveWhere(ISymbol name, InScope inScope,
                                        std::vector<ISymbol>* ambiguousModules) const;

    // Generic type aliases: name -> (declaring module -> GenericTypeAlias)
    FlatMap<ISymbol, FlatMap<ISymbol, GenericTypeAlias>> genericAliasMap_;

    // Trait table: maps trait name (ISymbol) -> bit mask in TypeInfo::flags
    FlatMap<ISymbol, uint64_t> traitTable_;

    // Cached built-in trait bits (populated once in constructor, avoids map lookup on hot paths)
    BuiltinBits bits_;

    // Generic type templates: name → (module → GenericTypeTemplate)
    FlatMap<ISymbol, GenericModuleMap> genericTemplates_;
    struct DeferredBody {
        Node* decl;
        ISymbol name;   // the declaration's name at deferral: a stale entry fails loudly
        std::shared_ptr<AstDeserializeContext> ctx;
        std::vector<uint8_t> bytes;
    };
    FlatMap<const Node*, DeferredBody> deferredBodies_;
    bool quarantined_ = false;

    // `#addTrait<T> Name<T> "X"` marks: templateName -> module -> trait bits.
    // Deliberately NOT a field on GenericTypeTemplate -- see the note there.
    FlatMap<ISymbol, FlatMap<ISymbol, uint64_t>> genericTemplateTraits_;

    // Pending ctor/dtor specializations from specializeGenericType()
    std::vector<PendingCtorDtor> pendingCtorDtors_;
    std::vector<PendingCtorDtor> heldBackCtorDtors_;
};

// A type's spelling inside another type's name (a function_ptr's components, a
// specialization's arguments): module-qualified, so two same-named types from
// different modules give distinct names. Builtins and script-local (NO_MODULE)
// types stay bare: unique within a unit.
std::string moduleQualifiedSpelling(TypeInfo::ConstPointer t);

// The registered name of `base` specialized over `args`: `Result<int,moda.Thing>`.
// The ONE spelling of a specialization; the name is the registry key, so a second
// copy of the rule is a second key for the same type.
std::string specializationSpelling(ISymbol base, const std::vector<TypeInfo::ConstPointer>& args);
