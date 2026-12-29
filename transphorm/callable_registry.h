#pragma once

#include <platphorm/flat_map.h>
#include <platphorm/foreign_bind.h>   // ForeignBindSlots

#include <transphorm/borrow_facts.h>   // BorrowFacts (held by value)
#include <transphorm/freeze_reloc.h>   // FreezeReloc — shared freeze-image relocation struct
#include <transphorm/ISymbol.h>
#include <transphorm/node_list.h>
#include <transphorm/operator_fixity.h>   // Assoc, Fixity
#include <transphorm/registry_hooks.h>   // RegistryHook, HookRun
#include <transphorm/stack_summary.h>   // StackSummary (held by value)
#include <transphorm/Strng.h>
#include <transphorm/symbols.h>
#include <transphorm/trait_requirements.h>   // TraitRequirements, SignaturePattern
#include <transphorm/type_info.h>
#include <transphorm/validation_registry.h>
#include <transphorm/visible_set.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <memory>
#include <functional>
#include <string>
#include <mutex>

// Forward declarations
enum class Op : uint16_t;
class TypeRegistry;
class CallableRegistry;
class Interpreter;
struct BorrowTempFrame;   // borrow_frame_audit.h
struct ExecutionContext;
struct Instruction;
struct Function;
struct Node;
enum class DerivedOpKind : uint8_t;   // use_tally.h

// Compile-time intrinsic metadata (table-driven)
// Describes intrinsics like sizeof<T>(), has_constructor<T>(), hasTrait<T>("NAME")
// Signature format: [returnType, param1, ...] or [returnType, void] for no runtime args
// The constant a comptime intrinsic folds to: an integer, or a string.
//
// Integer covers sizeof<T>() and the trait predicates -- a number that is the
// same in every process, so IRGen bakes it as an immediate and it survives
// serialization into a .pmod unchanged.
//
// A string CANNOT be baked the same way: a `char*` immediate would be a host
// address, valid only in the process that folded it. It goes through the same
// rodata path a string literal uses (genStringLiteral -> rodata_addr), which
// stores an OFFSET and therefore round-trips. Hence a tagged value rather than
// a bare int64.
//
// Implicitly constructible from an integer so the predicate intrinsics can
// return `0` / `x ? 1 : 0`.
struct ComptimeValue {
    bool isStr = false;
    int64_t i = 0;
    ISymbol s;      // valid when isStr; may legitimately be the EMPTY string
    ComptimeValue(int64_t v) : i(v) {}
    ComptimeValue(ISymbol str) : isStr(true), s(str) {}
};

struct ComptimeIntrinsicInfo {
    size_t numTypeArgs;                 // Number of explicit type args (e.g., 1 for sizeof<T>)
    TypeInfo::Signature signature;      // [returnType, argType1, ...] or [returnType, void]
    // Evaluator: given resolved type args, call arg AST nodes and what the call's code can name
    // (Node::askedFrom; only hasTrait reads it), returns the compile-time constant
    using EvalFn = std::function<ComptimeValue(std::span<const TypeInfo::ConstPointer> typeArgs,
                                               const NodeList& callArgs,
                                               const VisibleSet* from)>;
    EvalFn eval;
    // How many runtime (non-type) arguments a call passes: 0 for the `[returnType, void]` form.
    size_t runtimeArgs() const;
    ~ComptimeIntrinsicInfo() = default;
};

// Information about an external function
struct ExternFuncInfo {
    ISymbol name;         // Local name for lookup (alias if provided)
    ISymbol symbolName;   // Actual symbol name in DLL (for dlsym/GetProcAddress)
    TypeInfo::ConstPointer type;
    Strng libraryPath;    // File path to the DLL/so
    // Every module that registered it: the one whose `#from` declared it, and any whose pmod
    // carries it. Their directories are searched for the library first, in this order.
    std::vector<ISymbol> heldBy;
    void* funcPtr = nullptr;  // Set when library is loaded and symbol resolved
    uint32_t funcId = UINT32_MAX;  // Cached dispatch table index
    bool isVariadic = false;       // Uses variadic calling convention (... in decl)
};

// Interpreter handler for intrinsic execution.
//
// MSVC sizes a pointer-to-member by what it knows of the class WHERE THE POINTER TYPE IS
// DECLARED: 8 bytes for a complete single-inheritance class, up to 24 for an incomplete one.
// CallableInfo stores one, so a TU that saw Interpreter complete before this line would lay
// CallableInfo out differently from every other TU -- an ODR violation that reads jitCode
// from the wrong offset. Naming the inheritance model makes the
// size independent of include order; the assert holds every TU to it.
#ifdef _MSC_VER
class __single_inheritance Interpreter;
#endif
using IntrinsicHandler = void (Interpreter::*)(ExecutionContext& ctx, Instruction& instr);
#ifdef _MSC_VER
static_assert(sizeof(IntrinsicHandler) == sizeof(void*),
              "IntrinsicHandler must use the single-inheritance representation in every TU");
#endif


// Operator syntax metadata - defines which positions an operator can appear in
// and its precedence/associativity in each position.
// Use -1 to indicate operator is not valid in that position.
struct OperatorSyntax {
    int prefixPrecedence = -1;   // -1 = not valid as prefix
    int infixPrecedence = -1;    // -1 = not valid as infix
    int postfixPrecedence = -1;  // -1 = not valid as postfix
    Assoc infixAssociativity = Assoc::LEFT;

    bool validAsPrefix() const { return prefixPrecedence >= 0; }
    bool validAsInfix() const { return infixPrecedence >= 0; }
    bool validAsPostfix() const { return postfixPrecedence >= 0; }
};

// Precedence levels (higher = tighter binding)
namespace Precedence {
    constexpr int INVALID = -1;
    constexpr int ASSIGNMENT = 1;
    constexpr int TERNARY = 2;
    constexpr int LOGICAL_OR = 3;
    constexpr int LOGICAL_AND = 5;
    constexpr int BITWISE_OR = 7;
    constexpr int BITWISE_XOR = 8;
    constexpr int BITWISE_AND = 9;
    constexpr int EQUALITY = 10;
    constexpr int RELATIONAL = 11;
    constexpr int SHIFT = 12;
    constexpr int ADDITIVE = 13;
    constexpr int MULTIPLICATIVE = 20;
    constexpr int UNARY = 40;
    constexpr int POSTFIX = 50;
}

using OperatorTable = FlatMap<ISymbol, OperatorSyntax>;

// Callable metadata — each CallableInfo is a self-contained, unique callable
// identified by (mangledName, module).  Mirrors TypeInfo's (name, module) uniqueness.
// Signature format: [returnType, param1, param2, ...] or [returnType, void] for no params
// Signature always has size >= 2. signature[1] is t_void for no-param functions, never nullptr.
// `--flag callable-liveness`: a CallableInfo member that registers its own address while alive
// (copies included), so code about to emit or execute a CALL can ask whether its target is
// still a live CallableInfo rather than jump through reused memory.
struct CallableLivenessToken {
    CallableLivenessToken();
    CallableLivenessToken(const CallableLivenessToken&);
    CallableLivenessToken& operator=(const CallableLivenessToken&) { return *this; }
    ~CallableLivenessToken();
};
struct CallableInfo;
bool callableLivenessOn();
bool callableIsLive(const CallableInfo* ci);
// Throws (naming `site` and `ci`'s address) when the liveness check is on and `ci` is dead.
void requireLiveCallable(const CallableInfo* ci, const char* site);
// A dead CallableInfo's address and, when the liveness check recorded it, who it was.
std::string describeDeadCallable(const CallableInfo* ci);
// A callable's ONE name, everywhere a callable is named by a string (IR instructions,
// Function::name, the JIT's tables): `module.mangled`, or `mangled` for no module.
// CallableRegistry::resolveCallName is its exact inverse.
ISymbol qualifiedCallName(const CallableInfo* ci);
// A CallableInfo may be stored (on a syntax node, in an instruction) only by the registry that
// owns it: every registry frees only its own entries, at the points its own syntax trees and IR
// die, so an owned pointer cannot outlive its target. A foreign one -- another Runtime's, or a
// freed slot another registry reused -- is the stale-pointer class, refused where it is stored.
bool callableOwnedBy(const CallableInfo* ci, const CallableRegistry& reg);
[[noreturn]] void throwForeignCallable(const CallableInfo* ci, const CallableRegistry& reg,
                                       const std::string& where);

// The inline price's units, LLVM's (InlineCost.cpp: inline-instr-cost, inline-call-penalty,
// getInliningLastCallToStaticBonus, the single-block bonus). Shared by the body estimate
// (TypeChecker::estimateInlineCost) and the call-site credit (IRGen::canExpandInline), which
// must agree on what one call costs.
struct InlineCostUnits {
    static constexpr int instr = 5;
    static constexpr int callPenalty = 25;
    static constexpr int lastCallToStaticBonus = 15000;
    static constexpr int singleBlockBonusPercent = 50;
    // getCallsiteCost: one instruction per argument's setup, the call, and the call penalty.
    // Phorm passes an aggregate by address, so no argument is LLVM's byval.
    static int callsiteCost(size_t args) {
        return instr * (static_cast<int>(args) + 1) + callPenalty;
    }
    // The same credit as the ABI emits the call (SysV): an aggregate argument passed in
    // memory is LLVM's byval, a load and a store a word (at most 8 words); a MEMORY-class
    // result adds its hidden pointer and the copy out of the result slot, priced the same
    // way. On Win64 the count-only credit above (not yet measured there).
    static int abiCallsiteCost(const TypeRegistry& types, const TypeInfo::Signature& sig);
    // The credit for a call to a function of signature `sig` ([return, params...]), as
    // inline-callsite-abi selects: abiCallsiteCost, or the count-only callsiteCost. Every
    // site credit and the estimator's bounds take it from here, so they agree.
    static int siteCredit(const TypeRegistry& types, const TypeInfo::Signature& sig);
    // visitCallBase on an INDIRECT call whose target is unknown: argument setup and the call,
    // and no call penalty (that is charged only in onLoweredCall, for a known callee).
    static int indirectCallCost(size_t args) {
        return instr * (static_cast<int>(args) + 1);
    }
    // inline-threshold, plus the single-block bonus for a body with no conditional branch.
    static int threshold(bool singleBlock);
    // Whether a site outside any loop has its own rule: gcc's, below (inline-straight-line off).
    // With the flag on it is priced against the threshold as a loop site is.
    static bool outsideLoopRule();
    // The rule at a site outside any loop (decision 15, relaxed by inline-auto-max-insns): no
    // cost, or growth under the small-function limit for a call that is not recursive. IRGen's
    // site price and the estimator's nested sites both decide by it, so a body is priced as the
    // site's own rule will emit it (auto_inline_improvements.md 17).
    // `fastPath`: the callee has the fast-path shape; `constantArg`: the site passes a constant.
    // Each raises the limit as one of gcc's hints does (outsideLoopSmallGrowthLimit).
    static bool outsideLoopAdmits(int cost, bool recursive, bool fastPath, bool constantArg);
    static bool outsideLoopSmallGrowth(int cost, bool recursive, bool fastPath, bool constantArg);
    // The cost below which outsideLoopSmallGrowth admits (0: only a cost of zero or less).
    static int outsideLoopSmallGrowthLimit(bool fastPath, bool constantArg);
};

// One inline price of a body (TypeChecker::estimateInlineCost), in InlineCostUnits. Cost -1 =
// never estimated, read as unknown; 0 is a real cost. sroaCost[i]: the part of the cost that is
// loads/stores through parameter i, free where a call site passes &local. sroaOff[i]: parameter
// i disables SROA (it escapes, or is indexed variably), so once the body is inlined, SROA is off
// for the caller's value passed there too. singleBlock: no conditional control flow, which earns
// LLVM's single-block bonus.
struct InlinePrice {
    int cost = -1;
    std::vector<int> sroaCost;
    std::vector<bool> sroaOff;
    bool singleBlock = false;
};

struct CallableInfo {
    CallableLivenessToken livenessToken_;
    const CallableRegistry* owner = nullptr;   // the registry holding it (set by finalizeCallable)
    ISymbol name;                            // Function name or operator lexeme
    ISymbol mangledName;                     // Unique name: "name@Type1@Type2"
    ISymbol module;                          // Defining module (empty = builtin/script-local)
    TypeInfo::Signature signature;           // (ret, param1, ...) or (ret, void)

    // Implementation kind
    enum class ImplKind {
        IR_OP,          // Built-in operator -> direct IR op
        FUNCTION,       // User-defined -> has Function body
        EXTERN,         // FFI function
        INTRINSIC,      // Built-in intrinsic (len, push, etc.)
        NATIVE,         // Direct extern "C" function (handle type destructors, etc.)
        GENERIC         // Generic function template (not yet specialized)
    };

    // Implementation fields (absorbed from former ImplData)
    ImplKind kind = ImplKind::FUNCTION;
    uint32_t funcId = UINT32_MAX;            // Dispatch table index (assigned by CallableRegistry)
    union {
        Function* function;                  // For FUNCTION kind
        ExternFuncInfo* externFunc;          // For EXTERN kind
        IntrinsicHandler intrinsicHandler;   // For INTRINSIC kind
        void* nativeFunc;                    // For NATIVE kind (extern "C" function address)
        Node* genericAst;                    // For GENERIC kind (AST template, owned by CallableRegistry)
    };
    // Native code pointer used by JIT-emitted code to invoke this callable.
    //   FUNCTION:  set by the JIT compiler to the emitted body bytes.
    //   INTRINSIC: set at registration time to the C runtime helper
    //              (e.g. &phorm_coro_yield).
    //   NATIVE:    same as nativeFunc.
    void* jitCode = nullptr;

    // Operator metadata
    bool operatorFlag = false;
    // A foreign-pointer binding site -- one `F(addr)` cast, holding the
    // dispatch slot reserved for it. Distinguishes those from every other
    // NATIVE (handle destructors, __bind_foreign itself), which matters when a
    // module is written out: a site has no body, so it must be carried
    // explicitly and re-registered in the consumer, while the others are the
    // host's own and must NOT be.
    bool isForeignBindSite = false;
    Fixity fixity = Fixity::INFIX;

    bool isInline = false;

    // This callable cannot return to its caller: `panic` (which throws), and any function
    // whose body always reaches one. Without it a guard-then-panic block keeps a
    // fall-through edge back into its loop, and a call that "may return" clobbers memory --
    // so `at`'s hot loop would reload `arr.ptr` after the never-taken bounds-failure call and
    // the invariant pointer load could not be hoisted. Consumed when the CFG is built: such a
    // block gets NO successors.
    //
    // A wrong `noReturn` deletes live code, so it is set
    // only from `panic` (verified: `phorm_panic` ends in `throw`) and from a body the
    // syntactic check proves always reaches one. Nothing infers it from a name.
    bool noReturn = false;

    // Declared `#nodiscard`: a call whose value nothing uses is warned. An interface fact
    // (FN_NO_DISCARD): an importer has no declaration for most of what it calls, so the
    // mark cannot be read off one.
    bool noDiscard = false;

    // The callee OWNS what it is handed: each owning argument is moved in, so a named
    // one is marked moved at the call and a temporary is retired there, not dropped.
    // Set on a coroutine function's wrapper (its environment outlives the call). An
    // interface fact (FN_MOVES_OWNING_ARGS): an importer's call site needs it.
    bool movesOwningArgs = false;

    // What the result and the body's stores may point into, per parameter (borrow_infer.h).
    // An interface fact: an importer's borrow check maps it onto its own arguments.
    BorrowFacts borrowFacts;

    // The deepest stack a call to it reaches, its frame included (actor stack analysis): a
    // backend fact of its module's compile, read by a dependent's analysis for a call into it.
    StackSummary stackSummary;

    // PHORM_VERIFY only: the borrow check's frame for each temporary of this body, which IRGen's
    // audit compares with what it emits (borrow_frame_audit.h). Held by the callable, so a record
    // can be neither another program's same-named body nor a freed callable's reused address.
    std::shared_ptr<const std::vector<BorrowTempFrame>> borrowTempFrames;

    // A FUNCTION whose code is only in a static library's archive:
    // its module's pmod carries no IR for it, so nothing materializes a body -- an image calls it
    // by symbol, and running it at compile time is refused. Set at import, with the facts a
    // caller's analysis would otherwise read from the body (computeMaySuspendAttributes).
    bool inStaticLibrary = false;
    bool libraryMaySuspend = false;
    bool libraryMaySuspendInActor = false;

    // This function's charging version, linked into the program for actor code's indirect calls:
    // a function pointer holds the plain id, and FLAG_ACTOR_DISPATCH maps it to this.
    // Null where there is none.
    const CallableInfo* actorCharging = nullptr;

    // A charging version of ANOTHER module's function that this compile's actor code was pointed
    // at (its charging build's `f$actor`). Read only through opaqueChargingCallee: every builder
    // treats a call to it as an opaque external, whatever body it has linked.
    bool chargingStub = false;

    // Set on a body that is small and whose ONLY disqualifier is exactly one call to a
    // callee that is NOT itself inline. Auto-inline declines that shape because expanding
    // the wrapper leaves the inner call behind, so the call BOUNDARY does not disappear --
    // the right answer at a cold callsite, where all you buy is size, and the wrong one
    // inside a loop, where the boundary is paid every iteration.
    //
    // Deliberately SEPARATE from `isInline`, because that flag carries a second meaning:
    // "no out-of-line body needs emitting" (irgen skips bodies for it, and the pmod writer
    // follows). A hot-only function is expanded at SOME callsites and called at others, so it
    // must keep its real body -- which it does precisely because `isInline` stays false.
    // The per-callsite decision lives in IRGen::canExpandInline.
    bool inlineHotOnly = false;

    // The expansion policy IRGen decides against, per callsite. DERIVED, not stored, so the
    // writers of `isInline` (auto-inline, `#inline`, module import) need not know of it and
    // no duplicate field can fall out of step with them. HotOnly is the state that says
    // "expandable here, but still needs an out-of-line body".
    enum class InlinePolicy : uint8_t { Never, HotOnly, Auto, Always };

    // Body size and self-call count, for IRGen's recursive self-inline budget.
    // gcc meters emitted SIZE (param_max_inline_insns_recursive_auto) and keeps
    // depth only as a backstop, and size is what tells a LINEAR self-call chain
    // apart from a TREE: one self-call adds one copy per level, two multiply,
    // so a tree blows any size budget on its own while a chain keeps going. A
    // single depth constant cannot serve both: depth 6 measured -35% for a
    // 1-self-call kernel and +166% / +90% for two 2-self-call ones.
    //
    // Zero on anything the auto-inline walk never analysed (an explicit
    // `#inline`, a builtin), which the budget reads as "unknown, do not use the
    // size test" rather than "free".
    int inlineBodyStmts = 0;
    int inlineSelfCalls = 0;

    // Call boundaries that SURVIVE expanding this body (the callee is not itself inline), and
    // how many distinct call sites in the program reach this callable. Both are inputs to the
    // per-callsite price in IRGen::canExpandInline, and neither is a correctness fact.
    //
    // `inlineCallSites` is what makes a 33-statement body admissible where a 12-statement one
    // is not: a callable with exactly ONE call site is DELETED when that site expands, so the
    // net size change is negative however large the body -- gcc's stated reason for the same
    // accept ("net change of -19", against an early-pass "code would grow at least by 14").
    //
    // 0 means NOT COUNTED (an import, a builtin, a body the census never walked) and must read
    // as unknown, never as "called once" -- reading it as one would expand every imported body
    // at every site on the strength of a field nobody filled in.
    int inlineSurvivingCalls = 0;
    // Expanded at a site in a loop, does this body leave no call there? Every callee is inline
    // or a hot-only leaf itself, as `*` of two quaternions is, whose one call builds the
    // result. The growth limit gives such a body more room (IRGen::inlineGrowthExceeded).
    bool inlineLeaf = false;
    // The fast-path shape (auto_inline_improvements.md 18.12): a guard and a short common path,
    // the rare path ONE call in return position (`append` over `_append_slow`), or a wrapper
    // returning a call to such a body (`append_cstr`). Labelled, not yet acted on.
    enum class FastPathShape : uint8_t { None, Guarded, Wrapper };
    static const char* fastPathShapeName(FastPathShape s);
    FastPathShape inlineFastPath = FastPathShape::None;
    int inlineCallSites = 0;
    // The body's inline price as it is emitted at a site inside a loop (its own calls decided
    // by the loop rule), and at a site outside any loop (calls outside its own loops decided by
    // the outside-loop rule, InlineCostUnits::outsideLoopAdmits). The two differ only where a
    // call in the body is expanded under one rule and not the other; the estimator walks the
    // body a second time only then. auto_inline_improvements.md 17.
    InlinePrice inlineAtLoop;
    InlinePrice inlineOutsideLoop;
    const InlinePrice& inlinePrice(bool outsideLoop) const {
        return outsideLoop ? inlineOutsideLoop : inlineAtLoop;
    }
    // The body's own size in the same LLVM units, for EVERY function with a body -- main and
    // constructors included, which the price never estimates. The inliner's growth limit
    // reads it on both sides of an edge (gcc's ipa size summary `self_size`). -1 = no body
    // estimated.
    int selfCost = -1;

    // Can the out-of-line body be DELETED once every call site has expanded? Only when
    // nothing outside this module can reach it, i.e. the name is not exported.
    //
    // This is what makes `inlineCallSites == 1` mean "expanding is a net SHRINK". On an
    // EXPORTED callable it does not: the body has to stay for importers, so the expansion
    // is pure growth however few call sites this module has (granting the shrink to an
    // exported, once-called 12-statement body measured 25.3% slower). gcc's
    // -finline-functions-called-once likewise requires local linkage.
    //
    // Default FALSE so anything the census never classified is priced as not removable.
    bool inlineBodyRemovable = false;

    // The called-once shrink expanded this at its one call site and IRGen::dropCalledOnceBodies
    // then removed its out-of-line body. A body that expansion sits in can still be expanded
    // again after that -- a script's hot-only `app_key`, reached from an imported generic, is
    // expanded into the specialization served for the script after the script's IR is done --
    // and every copy reaches this callee once more. With no body to call, each of those sites
    // must expand it; canExpandInlineAtDepth makes that so.
    bool bodyDroppedCalledOnce = false;

    // Can a program importing this module resolve every callee the body names? A hot-only
    // body keeps calls to non-inline callees, and a PRIVATE one is not visible to an
    // importer, so transporting that body fails the importer's re-check. Default FALSE:
    // anything never classified does not travel.
    bool inlineCalleesVisible = false;

    // Compiler-synthesized body: a lifecycle special member (the copy, move and
    // default ctors) whose IR IRGen builds directly rather than from source. It is
    // still registered exactly like a hand-written ctor — regular type name, found
    // by findConstructor — so synthesized and hand-written ctors are
    // indistinguishable at every call site. The flag is how synthesizeLifecycle
    // knows whose body it still has to build. It crosses modules as FN_SYNTHESIZED.
    bool synthesized = false;

    // Registered from its home module's EXPORTED interface, so the body lives in the
    // home's pmod. For a synthesized member this decides who owns it: the importer never
    // builds one into its own IR, and a served copy stays `imported` whichever module
    // happened to build it.
    bool homeExport = false;

    // Registered from its module's interface as NOT exported (an inline-candidate body or a
    // generic template the importer needs only to expand that module's own code): visible
    // to that module's code alone.
    bool privateToModule = false;

    // EXTERN only: the modules whose source declared it. An extern's `module` names its
    // library and symbol, and one entry is shared by every module that declares it the
    // same way, so this -- not `module` -- is where it is visible.
    std::vector<ISymbol> declaredIn;
    // EXTERN only: the modules that export it (`export #from`). Visible wherever one of
    // them is; otherwise an extern is private to `declaredIn`.
    std::vector<ISymbol> exportedBy;

    // A generic SPECIALIZATION: its body is built from a type-substituted clone by whichever
    // module instantiates it, so no module's pmod reliably holds it and every user keeps a
    // copy. IRGen reads it to decide whether a body is its module's own source.
    bool instantiation = false;
    // Its type arguments, when finalizeSpecialization made it. A zero-argument generic's
    // arguments appear in its name but not its signature, so this is the one place they
    // can be read back (the module store asks whether a name is program-local).
    std::vector<TypeInfo::ConstPointer> specializationArgs;
    // A specialization its signature does not identify (it would alias its template, a sibling
    // or a concrete overload of the same shape), so its mangled name carries its type arguments
    // (TypeChecker::specializationMangledName). An importer reaches it by that name only
    // (FN_SPECIALIZATION) and sets this again, so a module re-publishing it flags it too.
    bool typeArgsInName = false;
    // In the overloads of its name (CallableRegistry::listOverload).
    bool listed = false;

    // Declared `= delete`: the signature exists and participates in overload
    // resolution, but calling it is an error. Registering it (rather than simply
    // omitting the declaration) is what lets the diagnostic come from resolution
    // FINDING a deleted function instead of from a missing one, and stops a
    // synthesized replacement being generated behind the author's back.
    // Copy constructors only.
    bool deleted = false;

    // Inferred purity. A per-CALLEE fact, unlike the per-OPCODE `desc(op).is_pure`
    // in ir_operand_shape, which has to call every CALL opaque because it cannot
    // see who is being called.
    //
    // BOTH FIELDS ARE ENCODED SO THAT ZERO IS THE CONSERVATIVE ANSWER. The pmod
    // boundary is the hazard: a fact that fails to round-trip degrades every
    // imported module while script-compiled code keeps working. The failure has
    // two directions and they are NOT symmetric -- losing the fact makes std
    // functions look impure, so the optimization silently does nothing, while
    // INVENTING it is a miscompile. `NEITHER = 0` and `alwaysTerminates = false`
    // put a dropped or zero-filled field on the harmless side.
    //
    // Termination is deliberately SEPARATE from purity, as in gcc (`looping`) and
    // LLVM (`willreturn`). Conflating them is how a pure call gets deleted out of
    // an infinite loop: the RESULT stays reusable (CSE) while the CALL itself is
    // not removable (DCE).
    // CONSTANT, not CONST: `windef.h` has `#define CONST const`, so the obvious
    // spelling expands to `const = 2` inside the enum and the error lands pages
    // away, on the struct's closing brace. gcc's own enumerators are prefixed
    // (IPA_CONST / IPA_PURE / IPA_NEITHER) for the same reason.
    enum class Purity : uint8_t {
        NEITHER  = 0,   // writes memory, or calls something that might
        PURE     = 1,   // reads memory, writes none
        CONSTANT = 2,   // reads nothing but its arguments
    };
    Purity purity = Purity::NEITHER;
    bool alwaysTerminates = false;
    // Its pipelined body is inert for actors (Function::ActorFact::InertForActors): actor code may
    // call it plain. A backend fact like purity, carried as FN_INERT_FOR_ACTORS.
    bool inertForActors = false;
    // The same fact as a finished module's image states it (applyBackendFacts), which no pipeline of
    // this compile writes: what a caller may read for a callee whose body is not here.
    bool inertInImage = false;
    // Has anything published a fact here yet? Distinguishes "inferred NEITHER"
    // from "never asked", which the values alone cannot -- both are the
    // conservative default, deliberately.
    //
    // Needed because inferPurity runs TWICE per IR (once pre-flood so the
    // Ssa::CsePureCalls consumer has the fact, once at the end of the backend
    // for the .pmod) and the second run may only WEAKEN the first, never
    // strengthen it. Without this marker that rule reads the default NEITHER as
    // a published answer and nothing ever becomes pure.
    bool purityComputed = false;

    // FUNCTION_DECL AST back-pointer. Set during pass-1
    // registerDeclarations for every top-level non-generic function
    // (inline or not), and on generic specializations to point at the
    // type-substituted clone. Used for:
    //   - inline expansion at call sites (`isInline` gates this),
    //   - demand-compilation of callees during compile-time
    //     evaluation (`evaluateRunBlock` walks call targets and
    //     `genFunction(*declAst, module)`s any unlinked one),
    //   - re-codegen of generic specializations.
    // Owned by the Program or by `ownedGenericAsts_`; nulled when
    // the owning AST is released.
    const Node* declAst = nullptr;

    // Transported source AST of an imported CONCRETE inlinable, parked here
    // (deliberately NOT on declAst) until the consumer re-type-checks it. The
    // deserialized AST has resolved TYPES but unresolved callees, so it is not
    // yet inline-usable; TypeChecker::recheckConcreteInline does the
    // clone+stripTypeInfo+check* that rebinds callees in this consumer and
    // then sets declAst. Owned by `ownedGenericAsts_`. Null for everything
    // except an un-rechecked imported concrete inline.
    const Node* pendingInlineAst = nullptr;

    // Default constructor
    CallableInfo() : function(nullptr) {}

    bool isOperator() const { return operatorFlag; }

    TypeInfo::ConstPointer returnType() const {
        return signature[0];
    }

    // Returns number of parameters (0 if signature[1] is t_void)
    int arity() const {
        if (signature.size() < 2 || !signature[1])
            throw std::runtime_error(std::string("CallableInfo::arity: '") + name.c_str() +
                "' has no [returnType, param/void] signature -- build it with "
                "TypeRegistry::closeNullarySignature");
        if (signature[1]->name == sym::TYPE_VOID) return 0;
        return static_cast<int>(signature.size()) - 1;
    }

    const TypeInfo::Signature& paramTypes() const {
        return signature;
    }

    // === Generic function support ===

    // Check if this callable is a generic template
    bool isGeneric() const {
        return kind == ImplKind::GENERIC;
    }

    // Specialization cache: maps concrete type tuple -> specialized CallableInfo*
    struct TypeTupleHash {
        size_t operator()(const std::vector<TypeInfo::ConstPointer>& v) const {
            size_t h = 0;
            for (auto t : v) h ^= std::hash<const void*>{}(t) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<std::vector<TypeInfo::ConstPointer>, CallableInfo*, TypeTupleHash> specializations;

    // Module dependency globals needed for generic function body specialization
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> dependencyGlobals;
};

// Does this for-each iterator accessor take its receiver BY POINTER rather than
// by value? `key` / `value` / `elem` / `!=` may be written either way -- `advance`
// is always a pointer -- and a large iterator wants the pointer form, because a
// by-value param of a type needing no cleanup is COPIED (a 328-byte omap iterator,
// twice per walk step).
//
// ONE definition because FOUR sites consult it -- the two type-checker resolution
// paths and the two IRGen call sites -- and the resolution and the lowering must
// agree. A disagreement produces no diagnostic: resolution scores auto-ref as
// compatible, so a pointer accessor MATCHES while the lowering passes the value
// form, and the mismatch shows up as a null deref in JIT'd code. Deriving the form
// from the callee's own signature keeps the two halves in step.
inline bool iterAccessorTakesPointer(const CallableInfo* ci) {
    if (!ci) return false;
    const auto& sig = ci->paramTypes();
    return sig.size() >= 2 && sig[1] && sig[1]->isPointer();
}

// Whether `mod.name` can mean `ci`: its module is `module`. An extern's module names its
// library and symbol, so for one it is a module that declares or exports it.
inline bool belongsToModule(const CallableInfo* ci, ISymbol module) {
    if (ci->kind != CallableInfo::ImplKind::EXTERN) return ci->module == module;
    return std::find(ci->declaredIn.begin(), ci->declaredIn.end(), module) != ci->declaredIn.end() ||
           std::find(ci->exportedBy.begin(), ci->exportedBy.end(), module) != ci->exportedBy.end();
}

// Record `module` in an extern's module list (declaredIn / exportedBy) at most once: every
// import of a module re-registers its externs.
inline void addModuleOnce(std::vector<ISymbol>& modules, ISymbol module) {
    if (std::find(modules.begin(), modules.end(), module) == modules.end()) modules.push_back(module);
}

// The Function body of a callable, or nullptr -- for a null ci, for a callable
// that is not a FUNCTION, or for one not yet linked.
//
// `CallableInfo::function` is ONE ARM of a five-way union keyed by `kind`.
// Reading it for an EXTERN / INTRINSIC / NATIVE / GENERIC reinterprets
// `externFunc`, `intrinsicHandler`, `nativeFunc` or `genericAst` as a
// `Function*`. That does not crash: it yields a plausible-looking pointer whose
// `blocks.size()` is garbage, so the symptom is a walk over billions of blocks
// -- a HANG, at a site far from the mistake.
//
// A FREE function rather than a member, and it takes the ci by pointer, so the
// null check folds in too: callers ask one question, `linkedFunction(ci)`,
// instead of restating `ci && ci->...` at every site.
//
// NOT for asking "is this callable linked to anything callable at all" -- a
// handle type's destructor is legitimately NATIVE, and this returns nullptr for
// it. That question is about the union's other arms and has to read them.
[[nodiscard]] inline Function* linkedFunction(const CallableInfo* ci) noexcept {
    return (ci && ci->kind == CallableInfo::ImplKind::FUNCTION) ? ci->function : nullptr;
}

// Is this a callable that CAN have a body, and does not have it yet?
//
// The question every materialization site is asking. `!ci->function` reads the
// wrong union arm for an intrinsic or extern, whose arm is non-null; an intrinsic
// has no body to materialize, and saying so directly keeps that true. Treating a
// non-FUNCTION as "materialization FAILED" instead of "nothing to do" makes the
// callers build the function locally and put it into the pmod (a locally-built
// `Array<char>()` breaks every module that imports array).
[[nodiscard]] inline bool needsBody(const CallableInfo* ci) noexcept {
    return ci && ci->kind == CallableInfo::ImplKind::FUNCTION && !ci->function &&
           !ci->inStaticLibrary;   // its body is in an archive, never here
}

// Is this callable linked to ANYTHING callable -- a Phorm body, an FFI entry, an
// intrinsic handler, a native address? The question a lifecycle serve asks: a handle
// type's destructor is NATIVE, and must count as served. It reads the arm that belongs
// to `kind` rather than relying on the union's arms sharing storage. An IR_OP or a
// GENERIC is never linked.
[[nodiscard]] inline bool isLinked(const CallableInfo* ci) {
    if (!ci) return false;
    switch (ci->kind) {
        // A static library's function is linked -- to its archive, by symbol.
        case CallableInfo::ImplKind::FUNCTION:  return ci->function != nullptr || ci->inStaticLibrary;
        case CallableInfo::ImplKind::EXTERN:    return ci->externFunc != nullptr;
        case CallableInfo::ImplKind::INTRINSIC: return ci->intrinsicHandler != nullptr;
        case CallableInfo::ImplKind::NATIVE:    return ci->nativeFunc != nullptr;
        case CallableInfo::ImplKind::IR_OP:
        case CallableInfo::ImplKind::GENERIC:   return false;
    }
    throw std::runtime_error("isLinked: unhandled CallableInfo::ImplKind");
}

// The kind's NAME, for a diagnostic, rather than an int to look up in a header -- the
// same reason op traces render a mnemonic instead of `op=%d`. Throws
// on an unhandled kind rather than defaulting, so a new one cannot print as a silent blank.
[[nodiscard]] inline const char* implKindName(CallableInfo::ImplKind kind) {
    switch (kind) {
        case CallableInfo::ImplKind::IR_OP:     return "IR_OP";
        case CallableInfo::ImplKind::FUNCTION:  return "FUNCTION";
        case CallableInfo::ImplKind::EXTERN:    return "EXTERN";
        case CallableInfo::ImplKind::INTRINSIC: return "INTRINSIC";
        case CallableInfo::ImplKind::NATIVE:    return "NATIVE";
        case CallableInfo::ImplKind::GENERIC:   return "GENERIC";
    }
    throw std::runtime_error("implKindName: unhandled ImplKind");
}

// Does this callable EXIST and have nothing further to serve?
//
// The question the specialization-serving sites ask, and it is deliberately not
// "does it have a body". It is satisfied two ways: the body is already there,
// or the ci is a TEMPLATE (kind GENERIC) and therefore has no specialization
// body to build here at all. linkedFunction() is the wrong question: it says
// "no body, go build one" for a GENERIC, which builds `Array@void` into the
// module and produces a pmod whose nullary ctor cannot be read back.
[[nodiscard]] inline bool specServed(const CallableInfo* ci) noexcept {
    return ci && !needsBody(ci);
}

// Is this resolved operator a REAL call, rather than a builtin lowered in place?
//
// A built-in IR_OP operator -- deref `*ptr`, unary `-`, `!`, `~` -- carries a
// non-null resolvedOp just like a user-defined one, so testing the pointer alone
// treats it as a call -- and so marks `*ptr` an OWNED rvalue, which skips the
// clone and lets storeToLValue shallow-memcpy the pointee into the target,
// aliasing it into a double free.
[[nodiscard]] inline bool isCallOperator(const CallableInfo* ci) noexcept {
    return ci && ci->kind != CallableInfo::ImplKind::IR_OP;
}

// Unified registry for all callables (functions and operators)
// Storage: two-level map mangledName → (module → CallableInfo*), mirroring TypeRegistry
class CallableRegistry : public ForeignBindSlots {
public:
    using CallableModuleMap = FlatMap<ISymbol, CallableInfo*>;

    // ForeignBindSlots over CallableInfo (a run that still reads this registry).
    bool isNativeSite(uint32_t funcId) override;
    void* boundAddress(uint32_t funcId) override;
    void bindAddress(uint32_t funcId, void* addr) override;
    uint32_t mintSlot(uint32_t siteFuncId, size_t ordinal) override;

    // Sizes, for `mem-report`: every module keeps a live registry for the life of
    // the process, so what one holds is multiplied by the module count.
    size_t callableCount() const { return allCallables_.size(); }
    size_t ownedGenericAstCount() const { return ownedGenericAsts_.size(); }

    // Pending specialization: AST + defining module for IRGen to compile. Owning; because
    // the AST dies with the queue, `clearPendingSpecializations` nulls every
    // `CallableInfo::declAst` that points into one first.
    //
    // Explicit destructor body (not `= default`) needed for MSVC to generate
    // proper unwind info — without it, Catch2+ASan reports false
    // stack-buffer-overflow during exception unwinding.
    struct PendingSpecialization {
        std::unique_ptr<Node> ast;
        ISymbol module;
        // Queued for an out-of-line body an `#inline` declaration would otherwise not get: an
        // address-take, or a constructor / destructor a plain CALL reaches.
        bool needsBody = false;
        // A function IRGen builds a body for: not an `#inline` declaration, unless needsBody
        bool compiles() const;
        PendingSpecialization() = default;
        ~PendingSpecialization();
        PendingSpecialization(PendingSpecialization&&) noexcept;
        PendingSpecialization& operator=(PendingSpecialization&&) noexcept;
    };

    // Constructor - initializes operator syntax table and built-in operators
    explicit CallableRegistry(TypeRegistry& types);
    ~CallableRegistry();

    // Non-copyable, non-movable (contains reference member)
    CallableRegistry(const CallableRegistry&) = delete;
    CallableRegistry& operator=(const CallableRegistry&) = delete;
    CallableRegistry(CallableRegistry&&) = delete;
    CallableRegistry& operator=(CallableRegistry&&) = delete;

    // Access to type registry
    TypeRegistry& types() { return types_; }
    const TypeRegistry& types() const { return types_; }

    // The consumer's per-import state -- the imported-MODULE-INTERFACE cache
    // AND the imported globals -- lives on CompileContext (importedInterface / importedGlobals), NOT here.
    // CallableRegistry is callables-only: it owns no module-import state and knows nothing of
    // ModuleInterface or dependency globals.

    // Compile-time destructor zero-safety validation queue. The
    // classification sites call populateDtorCaches -> enqueue T here;
    // IRGen flushes the queue at end-of-pass.
    ValidationRegistry& validationRegistry() { return validationRegistry_; }
    const ValidationRegistry& validationRegistry() const { return validationRegistry_; }

    // Operator syntax lookup (from static table)
    const OperatorSyntax* getOperatorSyntax(ISymbol lexeme) const;
    bool isOperatorLexeme(ISymbol lexeme) const;
    int getPrecedence(ISymbol lexeme, Fixity fixity) const;
    Assoc getAssociativity(ISymbol lexeme) const;
    bool isValidFixity(ISymbol lexeme, Fixity fixity) const;

    // Get all operator lexemes (for lexer tokenization)
    const std::vector<ISymbol>& operatorLexemes() const { return operatorLexemes_; }

    // Monotonic version counter bumped on every operatorLexemes_ mutation.
    // The lexer caches its first-byte dispatch table against this version
    // and rebuilds when it changes (i.e. when a new operator decl was just
    // typechecked / a module-loader import added a new lexeme).
    uint64_t operatorLexemesVersion() const { return operatorLexemesVersion_; }

    // Registration
    // module parameter: empty ISymbol = intrinsic/current module, non-empty = library path/module name
    CallableInfo* registerFunction(ISymbol name, TypeInfo::Signature signature, ISymbol module, ISymbol mangledName);
    CallableInfo* registerFunction(ISymbol name, TypeInfo::Signature signature, ISymbol module);
    // Synthesize + register the compiler-generated lifecycle functions for a
    // needsCleanup enum (enums can't have user ctors/dtors): forward-declares
    // __dtor_<name>(Enum*), __copy_<name>(Enum*)->Enum and __move_<name>(Enum&&)->Enum
    // (copy if copyable, move if relocatable) through registerGlueLifecycle, and sets enumType->destructor_ / copyCtor / moveCtor
    // (+ HAS_DESTRUCTOR/HAS_COPY_CTOR/HAS_MOVE_CTOR). This makes every DROP and every
    // copy site emit a single CALL instead of open-coding the per-variant
    // teardown/deep-copy tree. IR bodies are filled in later by
    // IRGen::synthesizeLifecycle. Idempotent per member (each is registered only
    // while its slot is empty).
    CallableInfo* registerEnumLifecycle(TypeInfo::ConstPointer enumType);

    // A fixed buffer's `__dtor_`/`__copy_`/`__move_` glue, for a buffer whose
    // elements need cleanup. A POD buffer gets none: a bulk copy is already the
    // whole copy and there is nothing to destroy.
    CallableInfo* registerBufferLifecycle(TypeInfo::ConstPointer bufType);

    // The glue registration shared by the two aggregate kinds with no constructor
    // FORM of their own (enum, buffer): `__dtor_`/`__copy_`/`__move_` under the same
    // prefixes struct glue uses, guarded per member so a type that already has one
    // still acquires the others. See the definition for why that matters.
    // `bodies` says whether the new members' bodies are queued for the next drain.
    enum class GlueBodies { Queue, OnDemand };
    CallableInfo* registerGlueLifecycle(TypeInfo::ConstPointer type, GlueBodies bodies);
    // Structs get a synthesized GLUE destructor in destructor_ (the Rust "drop
    // glue" model): it runs the user destructor (userDestructor_, if any) then
    // drops managed fields. Every teardown site calls destructor_, so field
    // cleanup is never re-derived per drop site. A struct with a user dtor but no
    // managed fields needs no glue — destructor_ just aliases userDestructor_.
    // ONLY the destructor is synthesized. Struct COPY is untouched: it already
    // uses the complete existing path — the user copy ctor if one is defined,
    // else memberwise copy that deep-copies each managed field via its own copy
    // ctor. (Enums are the special case that also needs a synthesized copy ctor,
    // since they can't have a user-written one and a shallow copy would double-free.)
    // Body filled in later by IRGen::synthesizeStructDestructor. Idempotent.
    // synthesizeCtors: also synthesize the copy + move ctors (regular-named, so a
    // hand-written one of the same signature would collide). MUST be false at the
    // per-finalizeStruct / populateDtorCaches hooks (a hand-written ctor is often
    // declared after the struct, so the !copyCtor/!moveCtor guards would misfire and
    // register a duplicate); true only at the post-typecheck registerAllLifecycle
    // sweep, when every hand-written ctor is registered. The destructor is synthesized
    // regardless (it has a distinct name / is looked up by field, so it never collides).
    CallableInfo* registerStructLifecycle(TypeInfo::ConstPointer structType, bool synthesizeCtors);
    // Sweep every finalized enum and register lifecycle fns for each needsCleanup
    // one lacking them. Called at IRGen::generate start — after typecheck has
    // settled all types + payload destructors, so needsCleanup is reliable and
    // every subsequent enum drop/copy site sees destructor_/copyCtor. Idempotent ;
    // the per-finalizeEnum hook still covers generic enums specialized mid-IRGen.
    void registerAllLifecycle();
    // drop-explicit only. A specialization this registry received already built (an imported
    // type) comes without its destructor, which only a module that instantiated the type holds.
    // The DROP arm names it late, in whichever registry runs the code; explicit IR emits a CALL
    // in the backend, which runs in parallel and must not register anything. So, at IRGen start,
    // register the user-form `destructor@T*` of each such type BY NAME, homed in its template's
    // module: the body then resolves by that name exactly as the DROP arm's does.
    void nameSpecializationDestructors();
    // `t`'s user-form destructor signature, `(T*) -> void`; its mangled name is
    // mangleName(sym::KW_DESTRUCTOR, destructorSignature(t)).
    TypeInfo::Signature destructorSignature(TypeInfo::ConstPointer t);
    // Drain (move out) the enums registered above that still need IR bodies.
    // Called by synthesizeLifecycle.
    std::vector<TypeInfo::ConstPointer> takePendingLifecycle() { return std::move(pendingLifecycle_); }
    bool hasPendingLifecycle() const { return !pendingLifecycle_.empty(); }
    // Put types back on the queue after a drain whose bodies did not survive.
    // A `#run` pipelines into a THROWAWAY IR, so glue synthesized during it dies
    // with that IR while the CallableInfo it linked -- per-Runtime -- does not.
    // The real compile then holds a callable with no body and, because the drain
    // consumed the queue, nothing left to rebuild it from. evaluateRunBlock hands
    // the drained types back here so the outer compile builds its own copies.
    void requeuePendingLifecycle(const std::vector<TypeInfo::ConstPointer>& types) {
        pendingLifecycle_.insert(pendingLifecycle_.end(), types.begin(), types.end());
    }
    CallableInfo* registerMangledFunction(ISymbol mangledName, TypeInfo::Signature signature, ISymbol module);
    CallableInfo* registerOperator(ISymbol lexeme, Fixity fixity, TypeInfo::Signature signature, ISymbol module);
    CallableInfo* registerOperator(ISymbol lexeme, Fixity fixity, TypeInfo::Signature signature, ISymbol module, ISymbol mangledName);
    // A function reached by (mangled name, module) only, not listed among the overloads of its
    // name (an imported FN_SPECIALIZATION entry) unless this compile instantiates it too
    // (listOverload). `fixity` is read only for an operator.
    CallableInfo* registerUnlisted(ISymbol name, TypeInfo::Signature signature, ISymbol module,
                                   ISymbol mangledName, bool isOperator, Fixity fixity);
    // Lists `ci` among the overloads of its name, once. A specialization this compile
    // instantiates is listed whether it was built here or served by a module: findConstructor
    // sees only listed overloads.
    void listOverload(CallableInfo* ci, bool updateTraits);
    CallableInfo* registerBuiltinOp(ISymbol lexeme, Fixity fixity, TypeInfo::Signature signature);
    // A built-in (inline-lowered) operator OWNED by `module`, as a user operator on a
    // module's type is: a plain enum's comparisons live in the enum's module.
    CallableInfo* registerBuiltinOpIn(ISymbol module, ISymbol lexeme, Fixity fixity,
                                      TypeInfo::Signature signature);
    // An INTRINSIC (`handler`, null when IRGen lowers it) or NATIVE (`nativeFn`) callable
    // owned by `module`, or the one already registered there. `module` is that of the type
    // the callable is FOR: a mangled name spells types by bare name, so two same-named
    // types in different modules must not share one BUILTIN entry.
    CallableInfo* registerIntrinsicIn(ISymbol module, ISymbol name, ISymbol mangledName,
                                      TypeInfo::Signature signature, CallableInfo::ImplKind kind,
                                      IntrinsicHandler handler, void* nativeFn);

    // Register extern function - creates and owns ExternFuncInfo
    // name: local name for lookup (alias if provided)
    // symbolName: actual symbol in DLL (original name)
    // `library` is the path its `#from` names; `heldBy` the module whose source declares it or
    // whose pmod carries it. Two registrations are one callable when all but `heldBy` agree: its
    // `module` is made of the library, the symbol and the return type. Where it is visible is the
    // caller's to add (CallableInfo::declaredIn, exportedBy).
    CallableInfo* registerExtern(ISymbol name, ISymbol symbolName, TypeInfo::Signature signature,
                                  TypeInfo::ConstPointer funcType, ISymbol library, bool isVariadic,
                                  ISymbol heldBy);

    // Extern function resolution
    // Resolve the function pointer by loading the library (lazy, called on first use)
    bool resolveExtern(ExternFuncInfo* info);

    // The file an extern's library is loaded from: a relative `#from` name that exists beside
    // the declaring module's source (or pmod) is loaded from there; any other is handed to the
    // OS search as written.
    static Strng externLibraryPath(const ExternFuncInfo& info);

    // Library loading helpers: a library is loaded once per path, a missing one included
    void* loadLibrary(const Strng& path);
    void* getSymbol(void* handle, const char* name);

    // Library handle cache (path -> handle, nullptr for a library that failed to load)
    std::unordered_map<Strng, void*> libraryCache_;

    // Get all registered extern functions
    std::vector<const ExternFuncInfo*> getAllExternFuncs() const;

    // Iterate all registered callables (functions, operators, intrinsics,
    // externs, generics). Used by the LSP UFCS-index pass to enumerate
    // candidate functions for `expr.f()` completion.
    const std::vector<std::unique_ptr<CallableInfo>>& allCallables() const {
        return allCallables_;
    }

    // === Builtin intrinsics (mirror TypeRegistry::Builtins) ===
    //
    // Direct pointers to internal intrinsics that IRGen and runtime code emit
    // by identity, not by name (some intrinsics carry argument mangling,
    // others do not). Populated by
    // registerStandaloneIntrinsics() and reset by clear().
    struct Builtins {
        // Memory ops (used by IRGen for value copies, zero-init, and heap ops).
        // Renamed to avoid collision with libc memcpy/memset/malloc/free symbols.
        CallableInfo* mem_copy = nullptr;
        CallableInfo* mem_set = nullptr;
        CallableInfo* mem_move = nullptr;
        // Their charging forms, which actor code calls instead (the pipeline's chargeRuntimeCopies retargets):
        // each charges the running actor for the length, then copies.
        CallableInfo* mem_copy_charging = nullptr;
        CallableInfo* mem_set_charging = nullptr;
        CallableInfo* mem_move_charging = nullptr;
        // Runtime half of the `F(addr)` foreign-pointer cast: binds a reserved
        // funcId to an address and returns the funcId.
        CallableInfo* bind_foreign = nullptr;
        CallableInfo* mem_alloc = nullptr;   // malloc
        CallableInfo* mem_free = nullptr;    // free
        // `alloc` / `realloc`: with malloc, the calls returning a fresh (noalias) block.
        CallableInfo* mem_heap_alloc = nullptr;
        CallableInfo* mem_realloc = nullptr;

        // Closure / environment runtime
        CallableInfo* env_alloc = nullptr;
        CallableInfo* closure_create = nullptr;
        CallableInfo* destroy_closure = nullptr;

        // Coroutine / generator runtime
        CallableInfo* coro_create = nullptr;
        CallableInfo* coro_resume = nullptr;
        CallableInfo* coro_resume_marked = nullptr;   // a resume with its set-suspend bracket folded in
        CallableInfo* coro_yield = nullptr;
        CallableInfo* coro_status = nullptr;
        CallableInfo* coro_send = nullptr;
        CallableInfo* coro_recv = nullptr;
        // Per-suspend-point bookkeeping for coroutines. Drop-elab inserts
        // a CALL to this immediately before every CORO_YIELD so
        // phorm_coro_destroy can run the body's frame destructor against
        // the right suspend ID's live-slot set.
        CallableInfo* coro_set_suspend = nullptr;

        // Actor runtime
        CallableInfo* actor_spawn = nullptr;
        CallableInfo* actor_send = nullptr;
        CallableInfo* actor_receive = nullptr;
        CallableInfo* actor_receive_tmo = nullptr;
        CallableInfo* actor_self = nullptr;
        CallableInfo* actor_alive = nullptr;
        CallableInfo* actor_kill = nullptr;
        CallableInfo* actor_wait = nullptr;
        CallableInfo* actor_sleep = nullptr;   // actor_sleep_ms: parks an actor on a timer
        CallableInfo* actor_exit_reason = nullptr;
        // Scheduler introspection: how many times the runtime preempted this
        // actor. Exists so a test can assert that preemption HAPPENS -- the
        // reduction accounting has no other observable output, and a busy
        // loop's final value is the same with preemption disabled.
        CallableInfo* actor_preemption_count = nullptr;
        CallableInfo* actor_monitor_install = nullptr;
        CallableInfo* actor_demonitor = nullptr;
        CallableInfo* check_preempt = nullptr;
        // Reached only from PREEMPT_CHECK's expansion: the slow
        // path (phorm_actor_preempt_cold), and the register-preserving thunk the cold block calls
        // it through.
        CallableInfo* preempt_slow = nullptr;
        CallableInfo* preserve_thunk = nullptr;      // saves the 16 ymm (below x86-64-v4)
        CallableInfo* preserve_thunk_v4 = nullptr;   // saves the 32 zmm (a v4 target)
        // Per-suspend-point bookkeeping for actors. Drop-elab inserts a
        // CALL to this immediately before every actor suspend op so the
        // death-cleanup path can run the body's frame destructor against
        // the right suspend ID's live-slot set.
        CallableInfo* actor_set_suspend = nullptr;

        // Network I/O intrinsics that the actor runtime intercepts
        CallableInfo* accept = nullptr;
        CallableInfo* io_read = nullptr;
        CallableInfo* io_read_tmo = nullptr;
        CallableInfo* io_park_prepare = nullptr;
        CallableInfo* io_park_wait = nullptr;
        CallableInfo* io_park_release = nullptr;
        CallableInfo* io_park_cancel = nullptr;
        CallableInfo* io_write = nullptr;
        CallableInfo* connect = nullptr;
        // Multiplex primitive -- actor waits on (socket bytes |
        // mailbox message | idle timer). See phorm_actor_select_read
        // in runtime_io.cpp for the return encoding.
        CallableInfo* actor_select_read = nullptr;


        // Enum runtime
        CallableInfo* enum_wrong_variant = nullptr;

        // Macro kernel — comptime syntax-arena intrinsics (no Phorm-user-
        // visible signature; IRGen synthesizes the CALLs as part of
        // QUOTE_EXPR lowering). __syn_instantiate is variadic at the
        // call-site level — the registered signature is a placeholder
        // and the actual CALL carries however many fills the template
        // needs.
        CallableInfo* syn_int_lit = nullptr;
        CallableInfo* syn_str_lit = nullptr;
        CallableInfo* syn_float_lit = nullptr;
        CallableInfo* syn_bool_lit = nullptr;
        CallableInfo* syn_instantiate = nullptr;
        // `$@xs` payload: takes (Syntax* buf, size_t n) and registers
        // a list entry in the arena. The TypeChecker synthesizes the CALL
        // around list-splice inner exprs (`__syn_list_lit(xs.ptr, len(xs))`)
        // so user code never names this directly.
        CallableInfo* syn_list_lit = nullptr;
    };

    const Builtins& builtins() const { return builtins_; }

    // === Lookup methods (mirror TypeRegistry) ===

    // Qualified lookup: returns callable for specific (mangledName, module) pair
    CallableInfo* get(ISymbol mangledName, ISymbol module) const;

    // The callable a function DECLARATION registered, by node identity. `main`'s declaration
    // carries the plain name `main` while its callable is keyed by the full mangled name, so
    // `get(decl.mangledName, module)` misses it; the overload whose declAst is this node does
    // not. nullptr if no callable was registered for the node.
    CallableInfo* callableForDecl(const Node& decl, ISymbol module) const;

    // A mangled name as the code that WROTE it sees it: only callables whose module is in
    // `visible` (CompileContext::visibleModules). One -> it; none -> null; several -> null
    // with the modules in `ambiguousModules`.
    CallableInfo* resolveIn(ISymbol mangledName, const VisibleSet& visible,
                            std::vector<ISymbol>* ambiguousModules) const;
    // The callable a canonical name (qualifiedCallName) names: `mod.mangled` -> (mangled,
    // mod), a bare name -> (name, NO_MODULE). Null when no such callable is registered.
    CallableInfo* resolveCallName(ISymbol name) const;
    // Whether code whose visible modules are `visible` can name `ci`.
    static bool visibleFrom(const CallableInfo* ci, const VisibleSet& visible);
    // getOverloads restricted to callables whose module is in `visible`.
    std::vector<CallableInfo*> overloadsIn(ISymbol name, const VisibleSet& visible) const;
    // getOperatorOverloads restricted the same way.
    std::vector<CallableInfo*> operatorOverloadsIn(ISymbol lexeme, Fixity fixity,
                                                   const VisibleSet& visible) const;

    // Get the module map for a mangled name (nullptr if not found)
    const CallableModuleMap* getModuleMap(ISymbol mangledName) const;

    // Dispatch table lookup: funcId -> CallableInfo*
    CallableInfo* getByFuncId(uint32_t funcId) const;
    uint32_t numFuncIds() const { return static_cast<uint32_t>(byFuncId_.size()); }

    // Renumber the dispatch ids registered after the registry's own construction (the compile's:
    // imports, specializations, synthesized members): the slots of the program's `live` callables
    // first, then the rest, each in (module, mangled name) order. So a program's ids depend
    // neither on which thread registered a callable first nor on what else the registry holds --
    // a cached module brings its types, and with them members the program never reaches. Every
    // callable sharing a slot moves with it. Returns old id -> new id (identity below the fixed
    // prefix); the caller rewrites what holds an id outside the registry -- a Function's copy, an
    // #asm call's `imm`. Only at the link barrier: nothing may have consumed an id's VALUE yet.
    std::vector<uint32_t> canonicalizeFuncIds(const FlatSet<const CallableInfo*>& live);
    // The ids below which every live callable sits, once canonicalizeFuncIds ran: what an image's
    // dispatch table holds. numFuncIds() until then.
    uint32_t liveFuncIds() const { return liveFuncIds_ == UINT32_MAX ? numFuncIds() : liveFuncIds_; }

    // Overload lookup. Returns a reference into byName_ (or a shared empty vector on miss) -- callers
    // only read the candidate list, so this avoids copying the whole overload vector per call. The
    // reference is valid until the next mutation of byName_ (registration), which never overlaps a
    // resolution query. Bind with `const auto&`; `auto` still compiles but re-copies.
    const std::vector<CallableInfo*>& getOverloads(ISymbol name) const;
    std::vector<CallableInfo*> getOperatorOverloads(ISymbol lexeme, Fixity fixity) const;

    // Render a signature as `(A, B) -> R`. THE one formatter: every side of a
    // "needs / found" diagnostic goes through it, so the two can never differ
    // cosmetically and produce a message that reads "needs X, found X".
    //
    // Types are named module-qualified where they have a module, because the
    // case this exists for is two plugins that both export a `State` -- an
    // unqualified rendering would print the same text for different types,
    // which is the exact confusion the diagnostic is meant to resolve.
    static std::string renderSignature(const TypeInfo::Signature& sig);

    // One type, module-qualified where it has a module. The atom both renderers
    // are built from, so a type can never print one way in a candidate list and
    // another in the argument list it is being compared against.
    static std::string renderTypeName(TypeInfo::ConstPointer t);

    // A bare argument list, "(A, B)" -- no return type, because a CALL SITE has
    // no return type yet; that is exactly what resolution is trying to find.
    static std::string renderArgTypes(const std::vector<TypeInfo::ConstPointer>& argTypes);

    // The whole of the module_has query: does module `mod` export `fn` with
    // signature `sig`? `qualified` is "module.function".
    //
    // Returns "" on a match, else the ready-composed diagnostic; `code` gets
    //   0 MATCH    the export exists with exactly this signature
    //   1 MISMATCH the name is exported, but no overload has this signature
    //   2 MISSING  the module exports nothing by that name
    // -- because "no such export" and "wrong signature" send the reader to
    // different places: a missing/misspelled function versus a type error in
    // one that is plainly there. Same reason resolveIn distinguishes
    // not-found from ambiguous.
    //
    // ONE implementation behind FOUR entry points -- the comptime folds
    // `module_has<Sig>` / `module_has_text<Sig>`, which take the signature as a
    // literal TYPE ARGUMENT, and the macro intrinsics `module_has_sig` /
    // `module_has_sig_text`, which take it as a parsed `Syntax`. The split is
    // not redundancy: a fold needs a literal type and so is unusable from a
    // GENERATOR, which necessarily builds the signature as comptime text.
    // Hand-written checks take the first pair, generated ones the second.
    //
    // Comparison is pointer equality over interned types, so nothing here
    // depends on how a signature is spelled.
    std::string describeModuleHas(TypeInfo::ConstPointer sig,
                                  const char* qualified,
                                  int& code) const;

    // Find exact match - module parameter for qualified calls
    // If module is empty: unqualified call - succeeds only if single module defines it
    // If module is non-empty: qualified call - exact module match required
    CallableInfo* findExactMatch(ISymbol name,
                                  const TypeInfo::Signature& argTypes,
                                  ISymbol module) const;

    // Find a parameterized constructor for a struct type.
    // `extraArgTypes` are the user-visible args.
    //
    // Constructor form: `function T(args…) -> T` — signature `[T, ...args]`,
    // callable name is the type's base name (`Array<int>` → `Array`,
    // `string` → `string`).
    // Default form : full search (exact + generic-pointer + converting-
    // ctor bridge). Every existing caller uses this shape.
    CallableInfo* findConstructor(TypeInfo::ConstPointer structType,
                                  const TypeInfo::Signature& extraArgTypes) const;
    // `exactOnly` : when true, skip BOTH the generic-pointer
    // fallback AND the converting-ctor bridge fallback ; only exact-
    // arg matches count. Used by the bridge itself when probing "does
    // p have a T(actual)-shape ctor?" -- prevents infinite recursion
    // (copy-ctor `T(T)` would otherwise loop forever). The one-arg
    // overload above delegates to this with exactOnly=false.
    CallableInfo* findConstructor(TypeInfo::ConstPointer structType,
                                  const TypeInfo::Signature& extraArgTypes,
                                  bool exactOnly) const;
    // The CONVERTING constructor an initializer of `initType` runs to make a `type`, or null.
    // Null when the initializer is the same type up to const: that is a copy, the copy
    // constructor's job, not a conversion. findConstructor, asked for a `const string`
    // initializer of a `string`, would find `string(string_view)` through string_view's
    // `(const string)` constructor and hand it the string.
    CallableInfo* findConvertingConstructor(TypeInfo::ConstPointer type,
                                            TypeInfo::ConstPointer initType) const;

    // The name a type's constructors are declared under: the template for a
    // specialization (`Array` for `Array<int>`, read from the recorded
    // `genericBase`), the type's own name otherwise. Used by the new-form
    // constructor classifier: a `function T(...) -> T` declaration is a
    // constructor for `T` when its callable name equals this. Never split from the
    // name: a specialization's name is a spelling, with module-qualified arguments.
    static ISymbol extractBaseTypeName(TypeInfo::ConstPointer type);

    // New-form constructor classification.
    //
    // Returns the struct return type `T` when `(callableName, sig)` has shape
    // `function T(args…) -> T` (`sig[0]` is a STRUCT and `callableName` equals
    // its base name). Returns nullptr otherwise — including for destructors
    // (which return void) and ordinary factory functions whose name doesn't
    // match the return type's base name.
    static TypeInfo::ConstPointer classifyAsCtor(ISymbol callableName,
                                                  const TypeInfo::Signature& sig);

    // Populate `TypeInfo::{defaultCtor, copyCtor, moveCtor}` + HAS_*  flags
    // for a new-form constructor `function T(args…) -> T`. Distinguishes:
    //   - default ctor: sig == [T]                              (no args)
    //   - copy ctor   : sig == [T, T* src]
    //   - move ctor   : sig == [T, T&& src]
    //   - other ctors : any other signature returning T  → HAS_CONSTRUCTOR only
    void populateCtorCachesNewForm(TypeInfo::ConstPointer structType,
                                    CallableInfo* callable,
                                    const TypeInfo::Signature& sig);
    // COPY_FROM_CONST / COPY_FROM_MUTABLE on `structType` when `sig` is a hand-written,
    // non-deleted copy constructor `T(const T* src)` / `T(T* src)`. Called for a concrete
    // constructor and for a GENERIC one's template type, whose flags every specialization
    // inherits -- a specialization's own copy constructor is minted only on demand, after
    // TypeRegistry::copyMayDropConst has already been asked about it.
    void noteCopyCtorSource(TypeInfo::ConstPointer structType, const CallableInfo* callable,
                            const TypeInfo::Signature& sig);

    // Synthesize `function T() -> T` for a struct that declares no zero-arg
    // constructor, so `T()` resolves like any other ctor. ON DEMAND: called
    // from the one site that failed to resolve a zero-arg ctor, so a struct
    // nobody default-constructs never grows one. Returns the existing default
    // ctor if there already is one, and nullptr when synthesis is refused --
    // a NEEDS_INIT type (whose whole point is that all-zero bytes are NOT a
    // valid value) or an unresolved generic.
    CallableInfo* synthesizeDefaultCtor(TypeInfo::ConstPointer structType);


    // Populate a type's destructor caches (userDestructor_ + HAS_DESTRUCTOR, and
    // destructor_ via registerStructLifecycle for structs / directly for handles).
    // Called for user `destructor T { … }` structs AND for the native destructor of
    // handle types (closure/coroutine/generator), so `type` is not always a struct.
    void populateDtorCaches(TypeInfo::ConstPointer type,
                              CallableInfo* callable);

    // Info needed to populate the JIT dispatch table for intrinsics.
    struct CallableDispatchInfo {
        ISymbol shortName;      // e.g., "alloc"
        ISymbol mangledName;    // e.g., "alloc@size_t"
        ISymbol module;         // owning module — used to register the qualified
                                //   "<module>.<mangledName>" form in the dispatch
                                //   table so JIT name lookups match Instr::call's
                                //   funcName composition.
        uint32_t funcId;        // dispatch table index
        void* nativeFn = nullptr; // Direct function address (NATIVE kind only)
        // NATIVE vs INTRINSIC, which decides what a NULL nativeFn MEANS. An
        // intrinsic with no address is one this build has no native for, and
        // skipping it is correct. A NATIVE with no address is a foreign pointer
        // awaiting bindNative, and its slot must get a trap instead of staying
        // null -- otherwise an unbound call jumps to address 0.
        bool isNative = false;
    };

    // Return dispatch info for all intrinsic callables that have funcIds.
    std::vector<CallableDispatchInfo> getIntrinsicDispatchInfo() const;

    // Foreign-pointer binding sites owned by `module`, for the module writer.
    // Sorted by mangled name so a pmod is reproducible.
    std::vector<CallableInfo*> getForeignBindSites(ISymbol module) const;
    // Every foreign-pointer binding site, imported or own, in registration order: the sites an
    // AOT image traps until bound.
    std::vector<CallableInfo*> allForeignBindSites() const;

    // Each extern with a funcId, paired with its library binding: the funcIds come from the
    // canonical CallableInfo, not ExternFuncInfo::funcId. What a run's dispatch table and an AOT
    // image's extern list are both built from.
    std::vector<std::pair<uint32_t, ExternFuncInfo*>> externsByFuncId();

    // Generate a callable's mangled name.
    //
    // Format: "name[$T1$T2…]@Param1@Param2…" (or "@void" for no params).
    // The return type is intentionally NOT in the mangle — many lookup sites
    // (operator dispatch, module-qualified calls) rebuild signatures with a
    // placeholder return type and rely on the mangle being driven by params.
    // The optional `$T…` prefix disambiguates specializations that share a
    // param signature but differ by bound type args (e.g. `Array<int>()` vs
    // `Array<string>()` — both have the `void` param sentinel; the per-actor
    // `receive() -> M` family).
    //
    // The 3-arg form is canonical. The 2-arg form is a convenience for the
    // common non-specialization case where typeArgs is empty; it forwards.
    static ISymbol mangleName(ISymbol name,
                              std::span<const TypeInfo::ConstPointer> typeArgs,
                              const TypeInfo::Signature& signature);
    static ISymbol mangleName(ISymbol name, const TypeInfo::Signature& signature);
    // A type argument as the `$` region spells it: module-qualified for a module's own
    // struct or enum, so a specialization's name says WHICH `Row` it is for.
    static std::string mangleTypeArgName(TypeInfo::ConstPointer t);
    // A module's own (non-generic) struct or enum, whose bare name another module may share.
    static bool isBareModuleType(TypeInfo::ConstPointer t);
    // Does a parameter (signature[1..], through pointers, const and `&&`) name one bare? Then a
    // specialization's params-only name does not say which module's type it is for.
    static bool paramsNameBareModuleType(const TypeInfo::Signature& sig);
    // The mangled name a function reference `name<explicitTypeArgs>` of function_ptr type
    // `fnPtr` names. The typeArgs prefix only disambiguates a zero-arg generic (its
    // signature is the void sentinel); any other specialization is registered under the
    // params-only mangle.
    static ISymbol mangleFunctionRef(ISymbol name,
                                     std::span<const TypeInfo::ConstPointer> explicitTypeArgs,
                                     TypeInfo::ConstPointer fnPtr);
    // Is `mangled` a name mangleName produced for base name `base` (a plain overload,
    // `base@params...`), or `base` itself? The one place outside mangleName that knows
    // the parameter separator.
    static bool mangledBaseIs(ISymbol mangled, ISymbol base);

    // AN OPERATOR'S NAME CARRIES THE SIDE IT BINDS, so the two forms of a lexeme
    // that is valid on both are DIFFERENT SYMBOLS rather than one symbol with an
    // attribute beside it.
    //
    // This is what C++ gets from the dummy `int` on postfix `++`: fixity is part of
    // the signature there, so the forms mangle differently and ordinary overload
    // resolution separates them -- no parallel field, and no lookup path that can
    // forget to consult one. Resolution steps that match on a mangled name or on
    // generic argument types would otherwise not see the side, and a postfix `!`
    // could answer a prefix use (`!someResult` silently meaning "unwrap or
    // propagate").
    //
    // ONLY POSTFIX IS DECORATED. Prefix and postfix are the only pair that can
    // collide -- infix and index differ in arity and could never mangle alike -- so
    // decorating one side is sufficient, and leaves the other side's names in a
    // .pmod unchanged.
    static ISymbol mangleOperatorName(ISymbol lexeme, Fixity fixity,
                                      std::span<const TypeInfo::ConstPointer> typeArgs,
                                      const TypeInfo::Signature& signature);
    static ISymbol mangleOperatorName(ISymbol lexeme, Fixity fixity,
                                      const TypeInfo::Signature& signature);

    // Initialize built-in operators with type information
    void initBuiltinOperators();

    // Register a user-defined operator at parse time via #operator directive.
    //
    // `sourceModule` and `declSequenceIndex` together form the registration's
    // identity — the per-decl token used to distinguish "the same #operator
    // directive reappearing via a transitive re-import" (idempotent) from
    // "two unrelated modules both registered the same lexeme" (conflict).
    // For local in-file decls: `sourceModule` is the parser's currentModuleName
    // (empty for scripts), `declSequenceIndex` is a per-module counter the
    // parser increments for each #operator it parses. For imports: both
    // fields are read from the .pmod and preserved unchanged.
    enum class RegisterOpResult {
        Registered,        // new entry added
        IdempotentRedup,   // same identity already present — silent no-op
        Conflict,          // same lexeme, different identity — caller errors
        InvalidFixity,
        InvalidPrecedence,
    };
    struct RegisterOpStatus {
        RegisterOpResult result = RegisterOpResult::Registered;
        // Valid when result == Conflict; identifies the prior registration
        // for diagnostic messages.
        ISymbol existingSourceModule;
        uint32_t existingDeclSequenceIndex = 0;
        // True when the conflicting prior registration is a language
        // built-in (no dynamic-op entry exists for it). Distinguishes
        // built-in conflicts from in-script conflicts where the
        // sourceModule is also empty.
        bool existingIsBuiltin = false;
    };
    RegisterOpStatus registerDynamicOperator(ISymbol lexeme, Fixity fixity, int precedence, Assoc assoc,
                                             ISymbol sourceModule, uint32_t declSequenceIndex);

    // Dynamic operator registrations (for module serialization). The
    // `sourceModule` / `declSequenceIndex` pair preserves the identity of
    // each operator so importers can dedup correctly across re-imports.
    struct DynamicOpReg {
        ISymbol lexeme;
        Fixity fixity;
        int precedence;
        Assoc assoc;
        ISymbol sourceModule;
        uint32_t declSequenceIndex;
    };
    const std::vector<DynamicOpReg>& getDynamicOperators() const { return dynamicOps_; }

    // ============================================================================
    // Sigil literal registry (#literal directive)
    // ============================================================================
    //
    // Each #literal decl binds (prefix, open, close) to a handler function
    // (the lambda body desugared to a standalone callable). The lexer
    // consults this table when it sees an IDENT glued to a master-table
    // open-delim: a registered (prefix, open, close) → SIGIL_LITERAL token;
    // otherwise → fall through to normal tokenization (so `arr[i]` keeps
    // meaning array indexing). The bare-no-prefix slot of `/ /`, `` ` ` ``
    // is also keyed on (empty-ISymbol, '/', '/') / (empty-ISymbol, '`',
    // '`'), populated by the `re` / `string` modules' `#literal` handlers.

    // Master sigil table -- the closed set of (open, close) pairs the
    // lexer can scan as a sigil. Reserved no-prefix slots are bare-form
    // language built-ins (array literal, struct literal, char literal,
    // string literal); user `#literal` decls can register prefixed forms
    // on those pairs but never the no-prefix slot.
    struct MasterSigilEntry {
        char open;
        char close;
        bool nestable;             // brackets count nesting; non-brackets don't
        bool noPrefixReserved;     // true → bare <open>...<close> is built-in syntax, no #literal allowed there
    };
    static const std::vector<MasterSigilEntry>& masterSigilTable();
    static const MasterSigilEntry* findMasterSigil(char open);

    // A registered #literal entry. Identity = (sourceModule, declSequenceIndex)
    // mirrors #operator's identity for transitive-import dedup.
    struct LiteralReg {
        ISymbol prefix;            // Empty for no-prefix sigil
        char open;
        char close;
        ISymbol handlerName;       // Short (unmangled) name of the synthesized handler
                                   // function — the use-site lowering builds an
                                   // IDENTIFIER with this name and lets normal
                                   // overload resolution find the function.
        ISymbol sourceModule;
        uint32_t declSequenceIndex;
    };

    enum class RegisterLiteralResult {
        Registered,
        IdempotentRedup,
        Conflict,
        ReservedNoPrefixSlot,      // Tried to register no-prefix on a reserved pair
        OperatorDelimNeedsPrefix,  // No-prefix on an operator-char delim (e.g. `//`) — ambiguous with the operator
        NotInMasterTable,           // (open, close) isn't a recognized sigil pair
    };
    struct RegisterLiteralStatus {
        RegisterLiteralResult result = RegisterLiteralResult::Registered;
        ISymbol existingSourceModule;
        uint32_t existingDeclSequenceIndex = 0;
    };
    RegisterLiteralStatus registerLiteral(ISymbol prefix, char open, char close,
                                          ISymbol handlerName,
                                          ISymbol sourceModule, uint32_t declSequenceIndex);

    // Look up a registered sigil entry for the lexer / lowering. Returns
    // nullptr when no entry matches. `prefix` is empty-ISymbol for the
    // no-prefix case.
    const LiteralReg* findLiteral(ISymbol prefix, char open, char close) const;

    // All registered #literal entries, in registration order. Used by
    // module export to write the .pmod's literalSigils section.
    const std::vector<LiteralReg>& getRegisteredLiterals() const { return literals_; }

    // `#on_register` hooks (registry_hooks.h; the bodies are in registry_hooks.cpp). The same
    // directive met again through another import is the hook already here.
    void registerHook(RegistryHook hook);
    const std::vector<std::unique_ptr<RegistryHook>>& registryHooks() const { return registryHooks_; }
    // Runs the matches' handlers: the owning Runtime's.
    using HookRunner = std::function<void(const std::vector<HookRun>&)>;
    void setHookRunner(HookRunner runner) { hookRunner_ = std::move(runner); }
    // The file being compiled: a trait its code gives a type in a variable (an `#addTrait` in
    // or under an `#on_register`), and its own hooks being able to run.
    void noteTraitGivenHere(ISymbol trait) { traitsGivenHere_.insert(trait); }
    void setOwnHooksReady() { ownHooksReady_ = true; }
    // Whether `type` has `trait`, asked by code that can name `from`: the one answer behind
    // hasTrait<T> and has_trait. A trait declared with `requires` counts the functions that code
    // could call, so a generic body gets the same answer in every program that specializes it.
    // Throws std::runtime_error for a name that is no trait.
    bool typeHasTrait(TypeInfo::ConstPointer type, ISymbol trait, const VisibleSet& from);

    // `#trait<T> "NAME" requires ...` (trait_requirements.h; the bodies are in
    // trait_requirements.cpp). Identity as a hook's.
    void registerTraitRequirements(TraitRequirements requirements);
    const std::vector<std::unique_ptr<TraitRequirements>>& traitRequirements() const { return traitRequirements_; }
    // Why `type` lacks a trait declared so: "'Point' is not HASHABLE: it has no `hash(Point) ->
    // size_t`", or that the function is one `from` cannot call. Empty for a type that has it and
    // for any other trait.
    std::string missingForTrait(TypeInfo::ConstPointer type, ISymbol trait, const VisibleSet& from) const;
    // The end of `unit`'s check: the hooks over the functions `unit` declares, asked about or not.
    void runHooksForUnit(ISymbol unit);

    // Register pointer-specific operators for a pointer type
    void registerPointerOperators(TypeInfo::ConstPointer ptrType);

    // A pointer or function-pointer type was just registered. Its OPERATORS (`+@`, `==@`, ...)
    // are registered on first lookup (ensureDerivedOps), not here: almost none are ever
    // selected. `--flag derived-op-eager` registers them here instead,
    // for differential checks. A function_ptr's `c_callback` is registered here always.
    void derivedTypeRegistered(TypeInfo::ConstPointer type);
    // Register `type`'s operators if it is a pointer, function-pointer or closure type whose
    // operators are not registered yet. Called with every argument type of a lookup that could select
    // one. Idempotent.
    void ensureDerivedOps(TypeInfo::ConstPointer type);

    // Register ==@ / !=@ overloads for a function_ptr or closure type so user
    // code can null-check one (`fn !=@ null`). Pointer
    // arithmetic, ordering comparisons, and ++@/--@ aren't registered
    // -- those don't have meaningful semantics on a callable. A closure compares by its
    // handle: a copy is another closure, so only a null test says anything about it.
    void registerCallableEqualityOps(TypeInfo::ConstPointer callableType);
    // c_callback(f) for a function_ptr type: registered with the type itself, never deferred.
    void registerFunctionPtrCallback(TypeInfo::ConstPointer fnPtrType);
    // import-use: record the callables registered since `firstNew` as `type`'s operators.
    void recordDerivedOps(size_t firstNew, TypeInfo::ConstPointer type, DerivedOpKind kind);

    // Register intrinsics for container types with mangled names
    void registerBufferIntrinsics(TypeInfo::ConstPointer type, TypeInfo::ConstPointer elemType);
    void registerEnumIntrinsics(TypeInfo::ConstPointer enumType);
    void registerCoroutineIntrinsics(TypeInfo::ConstPointer coroType, TypeInfo::ConstPointer yieldType);
    // Register per-actor user-facing intrinsics: send (only if messageType
    // is non-null), alive, kill, wait_for_actor. All take actor<X>* — bare
    // actor<X> never appears in user code. Idempotent. Lowered to the
    // underlying __actor_* builtins by IRGen.
    void registerActorIntrinsics(TypeInfo::ConstPointer actorType, TypeInfo::ConstPointer messageType);
    // Register lifecycle intrinsics for built-in types based on TypeInfo::Kind.
    void registerBuiltinLifecycle(TypeInfo::ConstPointer type);

    // ---- Late-bound foreign functions ----
    //
    // A NATIVE callable whose address is not known when it is registered. The
    // funcId is allocated HERE, at registration time, because the JIT dispatch table is sized from numFuncIds() and its base is baked
    // into every emitted CALL_INDIRECT, so a funcId that appears after the table
    // is built has nowhere to live. Reserving the slot up front and filling it
    // later is the GOT discipline, and it is why this needs no second table.
    //
    // Until bindNative runs, nativeFunc is null: the interpreter's NATIVE arm
    // throws and the JIT's table entry holds phorm_unbound_foreign_trap, so an
    // unbound call fails with a diagnostic rather than jumping to address 0.
    CallableInfo* registerLateBoundNative(ISymbol name, TypeInfo::Signature signature,
                                          ISymbol module);

    // The runtime half of `F(addr)`. Binds into the SITE's reserved slot the
    // first time; a second DISTINCT address through the same site mints a new
    // funcId and grows the dispatch table, which is what lets one site in a loop
    // hold N live plugin addresses. Returns
    // the funcId the cast evaluates to. Deduped by address, so re-binding the
    // same one is free and a loop cannot mint without bound.
    uint32_t bindForeign(uint32_t siteFuncId, void* addr);

    // Bind (or re-bind) a late-bound NATIVE's address. Writes BOTH stores the
    // two engines read: CallableInfo::nativeFunc for the interpreter, and the
    // live JIT dispatch-table entry for emitted code. Returns false if funcId
    // names no callable or names one that is not NATIVE. Re-binding an
    // already-bound slot is allowed and replaces it.
    //
    // This binds BEFORE the run. A running program binds its own pointers with
    // an `F(addr)` cast (phorm_bind_foreign_ptr), because once a JIT run's image
    // is complete this registry no longer exists.
    bool bindNative(uint32_t funcId, void* addr);

    // Register a generic function template (function<T>)
    CallableInfo* registerGeneric(ISymbol name, TypeInfo::Signature signature,
                                   std::unique_ptr<Node> astTemplate, ISymbol module);


    // The generic overloads of `name` the code that WROTE the name can see (candidates for
    // resolution).
    std::vector<CallableInfo*> genericsIn(ISymbol name, const VisibleSet& visible) const;

    // The generic overloads of `name` that `module` itself defines.
    std::vector<CallableInfo*> genericsOwnedBy(ISymbol name, ISymbol module) const;

    // Collect all unique names that have at least one generic overload
    std::vector<ISymbol> allGenericNames() const;

    // Store a specialized function AST for IRGen to compile later; `needsBody`: see
    // PendingSpecialization
    void addPendingSpecialization(std::unique_ptr<Node> ast, ISymbol module, bool needsBody);

    // Get all pending specializations (for IRGen)
    const std::vector<PendingSpecialization>& getPendingSpecializations() const;

    // Free the queued specialization ASTs, first nulling every surviving callable's
    // declAst / pendingInlineAst that points into one. Never clear the vector directly:
    // a surviving CallableInfo pointing at a freed AST is read by the inliner.
    void clearPendingSpecializations();

    // The compile is over: free every AST this registry owns (generic templates, specialization
    // and inline bodies, the pending queue) and null each CallableInfo's pointer into one. The
    // callables themselves stay -- the running program dispatches through them.
    void releaseCompileOnlyAsts();

    // The run's ProgramImage has taken over: every read accessor now
    // throws, naming itself, so a reader the image does not yet cover is found rather than kept.
    // `bindSuccessor` is the store that now holds the running program's foreign-bind slots, so
    // bindNative / bindForeign -- documented as safe mid-run -- bind there.
    void quarantine(ForeignBindSlots* bindSuccessor) { quarantined_ = true; bindSuccessor_ = bindSuccessor; }
    void requireNotQuarantined(const char* accessor) const;

    // Take ownership of an AST without queueing it for compilation
    // (keeps declAst pointers valid for already-compiled specializations)
    void ownAst(std::unique_ptr<Node> ast);

    // Give an imported concrete inlinable its transported body, owned here and not yet checked.
    void parkInlineBody(CallableInfo* ci, std::unique_ptr<Node> body);
    // The callables parked since the last call, in the order they were parked.
    std::vector<CallableInfo*> takeParkedInlines();

    // Checked bodies whose borrow facts have not been inferred yet (borrow_infer.h). A check's
    // own pass infers its bodies and forgets them; one checked after that pass -- a
    // specialization a later stage asked for, or another checker of this Runtime -- stays
    // here until something needs its facts (ensureBorrowFacts).
    void recordBorrowBody(CallableInfo* ci, const Node* decl);
    void forgetBorrowBody(const CallableInfo* ci);
    bool hasRecordedBorrowBody(const CallableInfo* ci) const {
        return borrowBodies_.count(const_cast<CallableInfo*>(ci)) != 0;
    }
    std::vector<std::pair<CallableInfo*, const Node*>> unresolvedBorrowBodies() const;
    // Infer every recorded body still without facts, as one unit (a cycle among them settles
    // as one), and forget them all. Const: it fills in the callables' facts, which a reader
    // holding only a const registry (the inference, the module writer) asks for.
    void resolveBorrowBodies() const;
    // Only `need` and the recorded bodies it reaches through its resolved calls -- what one
    // caller or one written function needs, while other bodies may still be unchecked.
    void resolveBorrowBody(const CallableInfo* need) const;

    // Promote a previously ownAst'd specialization (identified by its declAst
    // node pointer) into the pending-compile queue, so it gets a real body.
    // Used for out-of-line demand on an AST-only inlinable spec (an address-
    // take). Returns true if the owned AST was found and moved.
    bool promoteOwnedToPending(const Node* declAst, ISymbol module);

    // Register standalone intrinsics (print, timer, random, file I/O, memory, etc.)
    void registerStandaloneIntrinsics();
    // registerStandaloneIntrinsics' groups, in registration (so funcId) order, and the one
    // registration each of them makes per intrinsic.
    CallableInfo* regStandaloneIntrinsic(ISymbol name, TypeInfo::Signature sig,
                                         IntrinsicHandler handler);
    void registerIoIntrinsics();
    void registerMemoryIntrinsics();
    void registerHostIntrinsics();
    void registerCompilerIntrinsics();
    void registerFileAndNetIntrinsics();
    void registerRuntimeInternals();
    void registerMacroIntrinsics();

    // Compile-time intrinsic lookup (table-driven)
    const ComptimeIntrinsicInfo* getComptimeIntrinsic(ISymbol name) const;
    // The comptime intrinsic a CALL node folds to (`sizeof<T>()`, `hasTrait<T>(...)`): a
    // named callee with explicit type arguments, as many as the intrinsic takes. Null if not.
    const ComptimeIntrinsicInfo* comptimeIntrinsicFor(const Node& call) const;
    // Whether a CALL node is the built-in `bit_cast<T>(v)`: the name, one type argument, one value.
    static bool isBitCastCall(const Node& call);
    const FlatMap<ISymbol, ComptimeIntrinsicInfo>& getComptimeIntrinsics() const { return comptimeIntrinsics_; }

    // Cache of compile-time `#run` evaluations, shared across IRGen passes.
    //
    // The same RUN_EXPR is evaluated by every IRGen that processes its
    // enclosing scope: the throwaway IRGen built inside expandGraftAtIndex
    // (so the directive's source can read the global it depends on), the
    // parent IRGen that builds the final program, and any other transient
    // IRGen the typechecker spins up. Without dedup, each pass calls
    // `evaluateRunBlock` independently, allocates its own backing heap for
    // the captured value, and bakes that pointer into its own rodata. Only
    // the parent runtime's __phorm_fini frees its allocation; the others
    // leak because their IRs (and rodata) get torn down without fini.
    //
    // The cache key is the source-level location of the RUN_EXPR. Direct
    // Node-pointer keying doesn't work because `genGlobalVarDecl` clones
    // the init AST into the IR's globals, so each IRGen sees a different
    // clone for the same `#run`. Locations are preserved by `Node::clone`
    // and unique per source site, which gives us a single key shared
    // across the original AST and every clone descended from it.
    struct RunBlockCacheKey {
        int sourceId;
        int line;
        int column;
        bool operator==(const RunBlockCacheKey& o) const {
            return sourceId == o.sourceId && line == o.line && column == o.column;
        }
    };
    struct RunBlockCacheKeyHash {
        size_t operator()(const RunBlockCacheKey& k) const noexcept {
            return std::hash<uint64_t>{}(
                (static_cast<uint64_t>(static_cast<uint32_t>(k.sourceId)) << 40) ^
                (static_cast<uint64_t>(static_cast<uint32_t>(k.line)) << 16) ^
                static_cast<uint64_t>(static_cast<uint32_t>(k.column)));
        }
    };
    struct RunBlockCacheEntry {
        // For primitives / bool / char: the result loaded into RAX by the
        // wrapper. For floats / doubles: the bit pattern from XMM0. For
        // composite return types: empty here; bytes is what's used.
        int64_t scalarValue = 0;
        // For composite return types (size > 8 or needsCleanup): a copy of
        // the captured bytes from the wrapper interpreter's globalMemory.
        // emitCapturedValue reads through this buffer and stores the bytes
        // into the current IR's rodata. The buffer also holds heap pointers
        // produced during evaluation; reusing those pointers across IRGens
        // is exactly the point — one allocation per `#run`, freed once at
        // program exit by the parent's __phorm_fini.
        std::vector<uint8_t> bytes;
        // When the #run took the freeze path, the value is a relocatable
        // rodata image (already appended; relocs applied once at startup
        // by __phorm_thaw). A cache hit re-materialises by copy-constructing
        // from the same image -- `bytes` is unused. imaged=false ->
        // emitCapturedValue.
        bool   imaged = false;
        size_t imageOff = 0;
        size_t imageRootOff = 0;
        // Relocs for this image, so a cache HIT in a global-init context can re-register
        // the FreezeImage in the consuming gen and defer to __phorm_thaw (instead of
        // materializing the un-relocated image at the init site). Mirrors the cache-miss
        // freeze-global path.
        std::vector<FreezeReloc> imageRelocs;
    };
    std::unordered_map<RunBlockCacheKey, RunBlockCacheEntry, RunBlockCacheKeyHash>& runBlockCache() { return runBlockCache_; }

private:
    // Type registry reference
    TypeRegistry& types_;

    // Destructor zero-safety validation queue.
    ValidationRegistry validationRegistry_;
    // Types whose synthesized lifecycle members (struct glue and ctors, enum
    // __dtor_/__copy_/__move_) were forward-declared but whose IR bodies IRGen has
    // not synthesized yet.
    std::vector<TypeInfo::ConstPointer> pendingLifecycle_;

    // Operator syntax table
    OperatorTable operatorTable_;

    // Cached list of operator lexemes for lexer
    std::vector<ISymbol> operatorLexemes_;
    // Bumped every time operatorLexemes_ gains/loses an entry. See
    // operatorLexemesVersion().
    uint64_t operatorLexemesVersion_ = 0;

    // Dynamic operator registrations (#operator directives) for module export
    std::vector<DynamicOpReg> dynamicOps_;

    // Sigil literal registrations (#literal directives). Same shape as
    // dynamicOps_: ordered list with per-decl identity for transitive-
    // import dedup; lexer consults via findLiteral, module exports the
    // current process's set.
    std::vector<LiteralReg> literals_;

    std::vector<std::unique_ptr<RegistryHook>> registryHooks_;
    HookRunner hookRunner_;
    // Runs every match that has not run, each once in a compile.
    void runOutstandingHooks();
    bool ownHooksReady_ = true;                       // false from an own hook's registration on
    FlatSet<ISymbol> traitsGivenHere_;

    std::vector<std::unique_ptr<TraitRequirements>> traitRequirements_;
    // A function `pattern` asks for on `type`, among those `from` can call (null: any at all).
    const CallableInfo* functionFor(const SignaturePattern& pattern, TypeInfo::ConstPointer type,
                                    const VisibleSet* from) const;
    bool meetsTraitRequirements(TypeInfo::ConstPointer type, ISymbol trait, const VisibleSet& from) const;

    // Adds a directive with an identity (sourceModule, declSequenceIndex), unless it is a
    // re-import of one that is known. A script has no name to tell it from the one before it in
    // the same registry, so an own directive replaces what holds its place.
    template <typename Directive>
    static void placeDirective(std::vector<std::unique_ptr<Directive>>& known, Directive declared) {
        for (auto& at : known) {
            if (at->sourceModule != declared.sourceModule || at->declSequenceIndex != declared.declSequenceIndex)
                continue;
            if (declared.ownUnit) *at = std::move(declared);
            return;
        }
        known.push_back(std::make_unique<Directive>(std::move(declared)));
    }

    // All registered callables (owns the memory)
    std::vector<std::unique_ptr<CallableInfo>> allCallables_;
    // Pointer / function-pointer types whose operators ensureDerivedOps registered.
    std::unordered_set<TypeInfo::ConstPointer> derivedOpsRegistered_;

    // Index by name for fast lookup (name -> vector of overloads)
    FlatMap<ISymbol, std::vector<CallableInfo*>> byName_;

    // Two-level index by mangled name: mangledName -> (module -> CallableInfo*)
    // Mirrors TypeRegistry::typeMap_
    FlatMap<ISymbol, CallableModuleMap> byMangledName_;

    // Direct pointers to builtin intrinsics (populated by registerStandaloneIntrinsics)
    Builtins builtins_;

    // Owned extern function info (ExternFuncInfo instances created by registerExtern)
    std::vector<std::unique_ptr<ExternFuncInfo>> ownedExternFuncs_;

    // Dispatch table: funcId -> CallableInfo* (reverse lookup, stable pointers)
    std::vector<CallableInfo*> byFuncId_;
    // The ids the constructor registered (operators, standalone intrinsics), in a fixed order:
    // canonicalizeFuncIds leaves them where they are.
    size_t fixedFuncIds_ = 0;
    // The fixed prefix and the live slots after it (canonicalizeFuncIds); UINT32_MAX before.
    uint32_t liveFuncIds_ = UINT32_MAX;

    // The foreign-bind dedup map and lock live in ForeignBindSlots (this registry is one of its
    // stores). bindForeign is the ONE registry path reachable from a running program, and
    // therefore from two actor workers at once; minting appends to byFuncId_ and the name maps,
    // which is what the lock serializes. Readers of the dispatch table are unaffected by growth on
    // purpose: the base is stable, and growth only commits new pages and writes slots past the old
    // end, so a concurrent CALL_INDIRECT indexing an existing slot never observes a torn state.
    bool quarantined_ = false;
    ForeignBindSlots* bindSuccessor_ = nullptr;

    // Owned generic AST templates (raw pointers stored in CallableInfo::genericAst)
    NodeList ownedGenericAsts_;

    // parkInlineBody's callables, until takeParkedInlines.
    std::vector<CallableInfo*> parkedInlines_;

    // Specialized function ASTs ready for IRGen to compile
    std::vector<PendingSpecialization> pendingSpecializations_;

    // recordBorrowBody's bodies, by callable. Mutable for resolveBorrowBodies.
    mutable FlatMap<CallableInfo*, const Node*> borrowBodies_;

    // Compile-time intrinsic table (name -> metadata)
    FlatMap<ISymbol, ComptimeIntrinsicInfo> comptimeIntrinsics_;

    // See runBlockCache() public accessor above for semantics.
    std::unordered_map<RunBlockCacheKey, RunBlockCacheEntry, RunBlockCacheKeyHash> runBlockCache_;

    void initOperatorTable();

    // Update type flags when operator/function is registered
    void updateTypeTraits(const CallableInfo* info);

    // Iterator protocol detection (called from updateTypeTraits)
    void checkIterableProtocol(TypeInfo::ConstPointer containerType, TypeInfo::ConstPointer iterType);
    void checkKeyValueProtocol(TypeInfo::ConstPointer iterType);
    void checkElemProtocol(TypeInfo::ConstPointer iterType);
    // Whether a one-argument `name(Iter)` overload takes iterType (key / value / elem).
    bool hasIteratorAccessor(ISymbol name, TypeInfo::ConstPointer iterType);
    // The iterator a protocol function's parameter receives: the iterator itself or a
    // pointer to it, const or not -- the receiver forms for-each resolves.
    TypeInfo::ConstPointer iteratorParam(TypeInfo::ConstPointer param) const;
    // The container a begin() / end() parameter receives: the container itself, or the
    // pointee of a pointer receiver (`begin(span<T>* sp)`, which spares a small value type
    // the copy), its const kept -- a `const C` receiver's own container, as by value.
    TypeInfo::ConstPointer containerReceiver(TypeInfo::ConstPointer param) const;
    // checkIterableProtocol for every container whose begin() returns iterType.
    void recheckContainersIteratingWith(TypeInfo::ConstPointer iterType);
    // `trait` set on every iterable container whose begin() returns iterType.
    void flagContainersIteratingWith(TypeInfo::ConstPointer iterType, const char* trait);

    // Common finalization for all registration methods
    CallableInfo* finalizeCallable(std::unique_ptr<CallableInfo> info, bool updateTraits);
    // finalizeCallable without the by-name listing.
    CallableInfo* adoptCallable(std::unique_ptr<CallableInfo> info, bool updateTraits);
    // The unregistered callable every registration path starts from, and its FUNCTION form.
    static std::unique_ptr<CallableInfo> newCallableInfo(ISymbol name, TypeInfo::Signature signature,
                                                         ISymbol module, ISymbol mangledName,
                                                         CallableInfo::ImplKind kind);
    static std::unique_ptr<CallableInfo> newFunctionInfo(ISymbol name, TypeInfo::Signature signature,
                                                         ISymbol module, ISymbol mangledName,
                                                         bool isOperator, Fixity fixity);

    // Assign a funcId to a CallableInfo and register it in the dispatch table
    void assignFuncId(CallableInfo& info);
};
