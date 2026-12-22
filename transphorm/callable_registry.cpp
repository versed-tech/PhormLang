#include <transphorm/callable_registry.h>

#include <transphorm/type_registry.h>

#include <filesystem>
#include <functional>
#include <unordered_set>
//#include "intrinsic_registry.h"
#include <inphorm/ir_ops.h>  // For Op enum

#include <platphorm/actor_runtime.h>  // For phorm_actor_kill (kill intrinsic)
#include <platphorm/coroutine_runtime.h>  // For phorm_coro_destroy
#include <platphorm/native_library.h> // loadLibrary / getSymbol: the extern binding a run shares with an image
#include <platphorm/runtime_flags.h>    // kFfiDebug: which file an extern's library loads from
#include <platphorm/runtime_helpers.h>  // For phorm_destroy_closure, phorm_copy_closure

#include <transphorm/ast.h>          // For Node (generic AST templates)
#include <transphorm/borrow_infer.h> // inferBorrowFacts: resolveBorrowBodies
#include <transphorm/interpreter.h>  // For IntrinsicHandler pointers
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>  // findSource / findModule: where an extern's module lives
#include <transphorm/module_reader.h>  // ModuleInterface (complete type for the v2 import cache dtor)
#include <transphorm/phorm_flags.h>
#include <transphorm/registry_debug.h>
#include <transphorm/symbols.h>
#include <transphorm/sysv_abi.h>   // argInMemory / returnsInRegisters: the ABI's call protocol, priced
#include <transphorm/use_tally.h>      // import-use: record derived-type operator entries

#include <algorithm>
#include <atomic>
#include <climits>   // INT_MAX
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

extern Flag kInlineHintPercent;
extern Flag kInlineCallsiteAbi;   // phorm_flags.cpp; read only here

// Extern / FFI calls marshal through the self-emitted stub
// (JitCompiler::generateMarshalStub).

static std::mutex g_liveCallablesMu;
static std::unordered_set<const void*>& liveCallableTokens() {
    static auto* s = new std::unordered_set<const void*>();   // never destroyed: dtors run late
    return *s;
}

// Proof the check ran: a silent detector is only evidence if it demonstrably looked.
static std::atomic<uint64_t> g_livenessTokens{0};
static std::atomic<uint64_t> g_livenessChecks{0};

bool callableLivenessOn() {
    static const bool on = [] {
        bool v = kCallableLiveness.asBool();
        if (v) std::atexit([] {
            std::fprintf(stderr, "[callable-liveness] %llu CallableInfos tracked, %llu call targets checked\n",
                         (unsigned long long)g_livenessTokens.load(), (unsigned long long)g_livenessChecks.load());
        });
        return v;
    }();
    return on;
}

CallableLivenessToken::CallableLivenessToken() {
    if (!callableLivenessOn()) return;
    g_livenessTokens.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_liveCallablesMu);
    liveCallableTokens().insert(this);
}
// Who a finalized CallableInfo was, kept past its death so a report on a dead pointer can name it.
// Recorded at finalizeCallable (the one point `owner` is set); moved to the graveyard when the token
// dies. The token is CallableInfo's first member, so its address is the CallableInfo's.
struct CallableIdentity { ISymbol mangledName; ISymbol module; const CallableRegistry* owner; };
static std::unordered_map<const void*, CallableIdentity>& finalizedIdentities() {
    static auto* s = new std::unordered_map<const void*, CallableIdentity>();
    return *s;
}
static std::unordered_map<const void*, CallableIdentity>& deadIdentities() {
    static auto* s = new std::unordered_map<const void*, CallableIdentity>();
    return *s;
}
// offsetof on a non-standard-layout type is conditionally supported: MSVC, GCC and clang all
// support it and answer correctly, but GCC/clang warn, which -Werror makes fatal on Linux.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
static_assert(offsetof(CallableInfo, livenessToken_) == 0, "the token's address must be its CallableInfo's");
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static void noteFinalizedIdentity(const CallableInfo* ci) {
    if (!callableLivenessOn()) return;
    std::lock_guard<std::mutex> lk(g_liveCallablesMu);
    finalizedIdentities()[ci] = CallableIdentity{ci->mangledName, ci->module, ci->owner};
}

std::string describeDeadCallable(const CallableInfo* ci) {
    char buf[160];
    std::lock_guard<std::mutex> lk(g_liveCallablesMu);
    auto it = deadIdentities().find(ci);
    if (it == deadIdentities().end()) {
        std::snprintf(buf, sizeof(buf), "%p (never finalized, or liveness off)", static_cast<const void*>(ci));
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "%p was '%s' module '%s' owned by registry %p", static_cast<const void*>(ci),
                  it->second.mangledName.c_str(), it->second.module.c_str(),
                  static_cast<const void*>(it->second.owner));
    return buf;
}

CallableLivenessToken::CallableLivenessToken(const CallableLivenessToken&) : CallableLivenessToken() {}
CallableLivenessToken::~CallableLivenessToken() {
    if (!callableLivenessOn()) return;
    std::lock_guard<std::mutex> lk(g_liveCallablesMu);
    liveCallableTokens().erase(this);
    auto it = finalizedIdentities().find(this);
    if (it != finalizedIdentities().end()) {
        deadIdentities()[this] = it->second;
        finalizedIdentities().erase(it);
    }
}

bool callableIsLive(const CallableInfo* ci) {
    if (!callableLivenessOn() || !ci) return true;
    g_livenessChecks.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_liveCallablesMu);
    return liveCallableTokens().count(&ci->livenessToken_) != 0;
}

void requireLiveCallable(const CallableInfo* ci, const char* site) {
    if (callableIsLive(ci)) return;
    throw std::runtime_error(std::string(site) + ": CALL target " + describeDeadCallable(ci)
        + " is a FREED CallableInfo -- a stale callable pointer reached a CALL");
}

void TypeInfo::cacheLifecycle(LifecycleSlot slot, const CallableInfo* ci) const {
    if (ci && !(ci->owner && &ci->owner->types() == owner)) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), " (type registry %p, callable's %p)", static_cast<const void*>(owner),
                      ci->owner ? static_cast<const void*>(&ci->owner->types()) : nullptr);
        throw std::runtime_error(std::string("cacheLifecycle: '") + qualifiedCallName(ci).c_str()
            + "' belongs to another Runtime than type '" + name.c_str() + "'" + buf
            + " -- a lifecycle cache may hold only its own Runtime's callable");
    }
    CTORDTOR_LOG("cacheLifecycle " << traceName() << " " << static_cast<const void*>(this)
                 << " slot=" << static_cast<int>(slot) << " <- "
                 << (ci ? ci->mangledName.c_str() : "(none)"));
    switch (slot) {
        case LifecycleSlot::DefaultCtor:    defaultCtor = ci; return;
        case LifecycleSlot::CopyCtor:       copyCtor = ci; return;
        case LifecycleSlot::MoveCtor:       moveCtor = ci; return;
        case LifecycleSlot::Destructor:     destructor_ = ci; return;
        case LifecycleSlot::UserDestructor: userDestructor_ = ci; return;
    }
    throw std::runtime_error("cacheLifecycle: unknown slot");
}

bool callableOwnedBy(const CallableInfo* ci, const CallableRegistry& reg) {
    return !ci || ci->owner == &reg;
}

void throwForeignCallable(const CallableInfo* ci, const CallableRegistry& reg, const std::string& where) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), " (ci %p, owner %p, this registry %p)", static_cast<const void*>(ci),
                  static_cast<const void*>(ci->owner), static_cast<const void*>(&reg));
    throw std::runtime_error(where + ": stores callable '" + qualifiedCallName(ci).c_str()
        + "' that this registry does not own" + buf
        + " -- another Runtime's entry, or a freed slot another registry reused");
}

ISymbol qualifiedCallName(const CallableInfo* ci) {
    // Only a module name may hold the qualifier dot, or resolveCallName could not read it back.
    if (moduleQualifierDot(ci->mangledName.c_str()))
        throw std::runtime_error(std::string("qualifiedCallName: mangled name '") + ci->mangledName.c_str()
            + "' carries a module-qualifier dot of its own");
    if (ci->module.empty()) return ci->mangledName;
    return ISymbol::intern(std::string(ci->module.c_str()) + "." + ci->mangledName.c_str());
}

int InlineCostUnits::threshold(bool singleBlock) {
    static const int base = kInlineThreshold.asInt();
    return base + (singleBlock ? base * singleBlockBonusPercent / 100 : 0);
}

#ifndef _WIN32
// A copy of `t` as LLVM's getCallsiteCost prices a byval argument: a load and a store per
// eightbyte, at most 8 (beyond that it becomes a memcpy).
static int wordCopyCost(TypeInfo::ConstPointer t) {
    const int words = static_cast<int>(std::min<uint32_t>(sysv::memoryArgSlots(t), 8u));
    return 2 * words * InlineCostUnits::instr;
}
#endif

// The runtime arguments a signature ([return, params...]) passes: none for the [return, void]
// form.
static size_t signatureArgCount(const TypeRegistry& types, const TypeInfo::Signature& sig) {
    if (sig.empty())
        throw std::runtime_error("inline site credit: a signature without its return type");
    const size_t n = sig.size() - 1;
    return n == 1 && sig[1] == types.builtins().t_void ? 0 : n;
}

int InlineCostUnits::abiCallsiteCost(const TypeRegistry& types, const TypeInfo::Signature& sig) {
    const size_t n = signatureArgCount(types, sig);
#ifdef _WIN32
    return callsiteCost(n);
#else
    int cost = instr + callPenalty;                              // the call
    for (size_t i = 1; i <= n; ++i)
        cost += sysv::argInMemory(types, sig[i]) ? wordCopyCost(sig[i]) : instr;
    const TypeInfo::ConstPointer ret = sig[0];
    if (sysv::isAggregate(ret) && !sysv::returnsInRegisters(types, ret) && !types.needsCleanup(ret))
        cost += instr + wordCopyCost(ret);                       // hidden pointer, copy out
    return cost;
#endif
}

int InlineCostUnits::siteCredit(const TypeRegistry& types, const TypeInfo::Signature& sig) {
    static const bool abi = kInlineCallsiteAbi.asBool();
    return abi ? abiCallsiteCost(types, sig) : callsiteCost(signatureArgCount(types, sig));
}

const char* CallableInfo::fastPathShapeName(FastPathShape s) {
    switch (s) {
        case FastPathShape::None:    return "none";
        case FastPathShape::Guarded: return "guarded";
        case FastPathShape::Wrapper: return "wrapper";
    }
    throw std::logic_error("fastPathShapeName: unknown FastPathShape");
}

bool InlineCostUnits::outsideLoopRule() {
    static const bool straightLine = kInlineStraightLine.asBool();
    return !straightLine;
}

// gcc's limit for a callee not declared inline (want_inline_small_function_p): it inlines while
// the growth stays under max-inline-insns-auto; gcc counts instructions, the price is in these
// units. A RECURSIVE call is not one of these: gcc sends it to recursive_inlining, never to the
// small-function limit.
//
// Raised by HINTS as gcc's inline_insns_auto raises it: by inline-heuristics-hint-percent for one,
// by its square for two (2x and 4x at the default 200). Here the first is the fast-path shape
// (CallableInfo::inlineFastPath: a guard, a short common path, the rare path one call), the second
// a constant argument at the site -- the analog of gcc's builtin_constant_p hint, since a literal
// is what makes the body's strlen fold and its memcpy a MEM_COPY once it is expanded. The second
// applies only with the first: a constant argument to any other callee is not this rule
// (auto_inline_improvements.md 18.14).
int InlineCostUnits::outsideLoopSmallGrowthLimit(bool fastPath, bool constantArg) {
    static const int autoMaxInsns = kInlineAutoMaxInsns.asInt();
    static const int64_t hintPercent = kInlineHintPercent.asInt();
    const int64_t base = autoMaxInsns > 0 ? int64_t(autoMaxInsns) * instr : 0;
    if (!fastPath) return static_cast<int>(base);
    if (!constantArg) return static_cast<int>(base * hintPercent / 100);
    // The percentage squared is a scale in units of 1/10000. gcc divides it by 100 (spd * spd,
    // capped at 1000000, then / 100), which at the default 200 is 400x -- no limit at all; the
    // square of a 2x hint is 4x.
    return static_cast<int>(base * std::min<int64_t>(hintPercent * hintPercent, 1000000) / 10000);
}

bool InlineCostUnits::outsideLoopSmallGrowth(int cost, bool recursive, bool fastPath, bool constantArg) {
    return !recursive && cost < outsideLoopSmallGrowthLimit(fastPath, constantArg);
}

bool InlineCostUnits::outsideLoopAdmits(int cost, bool recursive, bool fastPath, bool constantArg) {
    return cost <= 0 || outsideLoopSmallGrowth(cost, recursive, fastPath, constantArg);
}

CallableRegistry::~CallableRegistry() {
    // import-use keys derived-type operators by address; a later registry reuses these.
    if (useTallyOn())
        for (const auto& ci : allCallables_) useTallyForget(UseTally::DERIVED_OP, ci.get());
}

// import-use: record every callable registered since `firstNew` as an operator entry
// for the derived type `type`. Size is the entry and its signature, not the index maps.
void CallableRegistry::recordDerivedOps(size_t firstNew, TypeInfo::ConstPointer type,
                                        DerivedOpKind kind) {
    if (!useTallyOn()) return;
    for (size_t i = firstNew; i < allCallables_.size(); ++i) {
        const CallableInfo* ci = allCallables_[i].get();
        int64_t bytes = static_cast<int64_t>(sizeof(CallableInfo)
            + ci->signature.capacity() * sizeof(TypeInfo::ConstPointer));
        useTallyRecord(ci, this, type->module, ci->mangledName, kind, bytes);
    }
}

CallableRegistry::PendingSpecialization::~PendingSpecialization() = default;
CallableRegistry::PendingSpecialization::PendingSpecialization(PendingSpecialization&&) noexcept = default;
CallableRegistry::PendingSpecialization& CallableRegistry::PendingSpecialization::operator=(PendingSpecialization&&) noexcept = default;

bool CallableRegistry::PendingSpecialization::compiles() const {
    return ast->kind == NodeKind::FUNCTION_DECL && (!ast->functionDecl.isInline || needsBody);
}

std::string CallableRegistry::renderTypeName(TypeInfo::ConstPointer t) {
    if (!t) return "<null>";
    std::string n(t->name.c_str());
    if (!t->module.empty() && t->module != sym::BUILTIN) {
        return std::string(t->module.c_str()) + "." + n;
    }
    return n;
}

std::string CallableRegistry::renderArgTypes(const std::vector<TypeInfo::ConstPointer>& argTypes) {
    std::string out = "(";
    for (size_t i = 0; i < argTypes.size(); ++i) {
        if (i > 0) out += ", ";
        out += renderTypeName(argTypes[i]);
    }
    out += ")";
    return out;
}

std::string CallableRegistry::renderSignature(const TypeInfo::Signature& sig) {
    auto typeName = renderTypeName;
    std::string out = "(";
    // [returnType, param1, ...]; a lone `void` in slot 1 is the nullary
    // sentinel, not a parameter.
    bool nullary = sig.size() < 2
                || (sig.size() == 2 && sig[1] && sig[1]->name == sym::TYPE_VOID);
    if (!nullary) {
        for (size_t i = 1; i < sig.size(); ++i) {
            if (i > 1) out += ", ";
            out += typeName(sig[i]);
        }
    }
    out += ") -> ";
    out += sig.empty() ? "<none>" : typeName(sig[0]);
    return out;
}

std::string CallableRegistry::describeModuleHas(TypeInfo::ConstPointer sig,
                                                const char* qualified,
                                                int& code) const {
    code = 2;
    if (!sig || sig->kind != TypeInfo::Kind::FUNCTION_PTR)
        throw std::runtime_error("module_has: the signature must be a function_ptr type, e.g. "
                                 "function_ptr(int) -> void");
    if (!qualified)
        throw std::runtime_error("module_has: null \"module.function\"");
    // "module.function" -- split at the LAST dot, so a dotted module name keeps
    // working if one ever exists.
    std::string q(qualified);
    size_t dot = q.rfind('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= q.size())
        throw std::runtime_error(
            std::string("module_has: expected \"module.function\", got \"") + q + "\"");
    ISymbol modName = ISymbol::intern(q.substr(0, dot).c_str());
    ISymbol fnName  = ISymbol::intern(q.substr(dot + 1).c_str());

    std::vector<std::string> found;
    for (auto* ci : getOverloads(fnName)) {
        // A private one is registered for its module's own transported code; it is no export.
        if (!ci || ci->module != modName || ci->privateToModule) continue;
        if (ci->signature == sig->fields.types) { code = 0; return std::string(); }
        found.push_back(renderSignature(ci->signature));
    }
    code = found.empty() ? 2 : 1;
    std::string msg = "'" + q + "' needs " + renderSignature(sig->fields.types);
    if (found.empty()) {
        msg += ", but module '" + std::string(modName.c_str())
             + "' exports no '" + std::string(fnName.c_str()) + "'";
    } else {
        // ALL overloads, not a closest guess -- a "did you mean" that picks
        // wrong is worse than the list.
        for (const auto& f : found) msg += "\n  found " + f;
    }
    return msg;
}

CallableRegistry::CallableRegistry(TypeRegistry& types)
    : types_(types) {
    initOperatorTable();
    initBuiltinOperators();
    // Set up callback for intrinsic registration
    types_.setCallableRegistry(this);
    // Register intrinsics at startup
    registerStandaloneIntrinsics();
    fixedFuncIds_ = byFuncId_.size();

    // Seed compile-time intrinsic table
    auto& b = types_.builtins();
    comptimeIntrinsics_[ISYM("sizeof")] = {1, {b.t_size_t, b.t_void},
        [](const auto& typeArgs, const auto&) -> int64_t {
            return static_cast<int64_t>(typeArgs[0]->size);
        }};
    comptimeIntrinsics_[ISYM("has_constructor")] = {1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.hasConstructor(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("has_default_constructor")] = {1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.hasDefaultConstructor(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("has_copy_constructor")] = {1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.hasCopyConstructor(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("has_move_constructor")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.hasMoveConstructor(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("has_destructor")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.hasDestructor(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("needs_cleanup")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.needsCleanup(typeArgs[0]) ? 1 : 0;
        } };
    comptimeIntrinsics_[ISYM("needs_construction")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.needsConstruction(typeArgs[0]) ? 1 : 0;
        }};
    // needs_init<T>() — true iff T is marked NEEDS_INIT. Thin alias over
    // `hasTrait<T>("NEEDS_INIT")`. A NEEDS_INIT type rejects bare `T x;`
    // declarations; the user must write `T x = T(args);`.
    // Used by generic code that wants to distinguish init-required types.
    comptimeIntrinsics_[ISYM("needs_init")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return (typeArgs[0]->flags & types_.bits().NEEDS_INIT) ? 1 : 0;
        }};
    // is_relocatable<T>() — false iff T is PINNED, or transitively contains a
    // PINNED value inline. The question the byte-moving container paths ask
    // (Array growth reallocs, insert / erase memmove, swap memcpys), and the
    // recursive counterpart of `hasTrait<T>("PINNED")`, which only sees the mark
    // on T itself and would miss `struct Holder { atomic<i64> a; }`.
    comptimeIntrinsics_[ISYM("is_relocatable")] = { 1, {b.t_bool, b.t_void},
        [this](const auto& typeArgs, const auto&) -> int64_t {
            return types_.isRelocatable(typeArgs[0]) ? 1 : 0;
        }};
    // is_pointer<T>() — true iff T is any pointer type (T*, T**, etc.).
    // Used by generic containers that need to switch between `=` (value
    // semantics, auto-deref) and `=@` (pointer-rebind) based on whether
    // their type parameter is a pointer.
    comptimeIntrinsics_[ISYM("is_pointer")] = { 1, {b.t_bool, b.t_void},
        [](const auto& typeArgs, const auto&) -> int64_t {
            return typeArgs[0] && typeArgs[0]->isPointer() ? 1 : 0;
        }};
    // signature_text<Sig>() -- the rendering of Sig, as a compile-time string.
    // The "needs" half of a contract diagnostic, produced by the same formatter
    // as the "found" half below.
    comptimeIntrinsics_[ISYM("signature_text")] = {1, {b.t_char_ptr, b.t_void},
        [](const auto& typeArgs, const auto&) -> ComptimeValue {
            auto sig = typeArgs[0];
            if (!sig || sig->kind != TypeInfo::Kind::FUNCTION_PTR)
                throw std::runtime_error(
                    "signature_text<Sig>(): Sig must be a function_ptr type");
            return ISymbol::intern(renderSignature(sig->fields.types).c_str());
        }};

    // module_has_text<Sig>("mod.fn") -- the whole diagnostic, or "" on a match.
    //
    // One call rather than a match code plus a separate overload list, because
    // a comptime fold yields ONE constant: there is no way to hand back a list.
    // Composing the message here is what makes both halves come from renderSig,
    // which is the property that matters -- see the note there.
    comptimeIntrinsics_[ISYM("module_has_text")] = {1, {b.t_char_ptr, b.t_char_ptr},
        [this](const auto& typeArgs, const auto& callArgs) -> ComptimeValue {
            if (callArgs.size() != 1 || callArgs[0]->kind != NodeKind::STRING_LITERAL)
                throw std::runtime_error(
                    "module_has_text<Sig>(\"module.function\") requires a string literal argument");
            auto sig = typeArgs[0];
            if (!sig || sig->kind != TypeInfo::Kind::FUNCTION_PTR)
                throw std::runtime_error(
                    "module_has_text<Sig>(...): Sig must be a function_ptr type");
            int code = 0;
            std::string msg = describeModuleHas(
                sig, callArgs[0]->stringLiteral.value.c_str(), code);
            return ISymbol::intern(msg.c_str());
        }};

    // module_has<Sig>("mod.fn") -- does module `mod` export `fn` with signature
    // `Sig`? The query a plugin kit asks of a module it discovered rather than
    // was written against: a directory of widget modules is only a widget set
    // if each one actually provides the contract. Outcome codes and the shared
    // implementation are documented on `describeModuleHas`.
    //
    // Returns an int rather than an enum because a comptime intrinsic folds to
    // a raw immediate (see IRGen's mov_ri on the eval result), and the enum
    // that would name these lives in a module the registry is built before.
    // macro.phorm spells the codes.
    comptimeIntrinsics_[ISYM("module_has")] = {1, {b.t_int, b.t_char_ptr},
        [this](const auto& typeArgs, const auto& callArgs) -> int64_t {
            if (callArgs.size() != 1 || callArgs[0]->kind != NodeKind::STRING_LITERAL)
                throw std::runtime_error(
                    "module_has<Sig>(\"module.function\") requires a string literal argument");
            auto sig = typeArgs[0];
            if (!sig || sig->kind != TypeInfo::Kind::FUNCTION_PTR)
                throw std::runtime_error(
                    "module_has<Sig>(...): Sig must be a function_ptr type, e.g. "
                    "module_has<function_ptr(int) -> void>(\"m.f\")");
            int code = 0;
            describeModuleHas(sig, callArgs[0]->stringLiteral.value.c_str(), code);
            return code;
        }};
    comptimeIntrinsics_[ISYM("hasTrait")] = {1, {b.t_bool, b.t_char_ptr},
        [this](const auto& typeArgs, const auto& callArgs) -> int64_t {
            if (callArgs.size() != 1 || callArgs[0]->kind != NodeKind::STRING_LITERAL)
                throw std::runtime_error("hasTrait<T>(\"NAME\") requires a string literal argument");
            ISymbol traitName = callArgs[0]->stringLiteral.value;
            uint64_t bit = types_.traitBit(traitName);
            if (bit == 0)
                throw std::runtime_error(std::string("Unknown trait name '") + traitName.c_str() + "'");
            return (typeArgs[0]->flags & bit) ? 1 : 0;
        }};
}

const ComptimeIntrinsicInfo* CallableRegistry::getComptimeIntrinsic(ISymbol name) const {
    auto it = comptimeIntrinsics_.find(name);
    return (it != comptimeIntrinsics_.end()) ? &it->second : nullptr;
}

size_t ComptimeIntrinsicInfo::runtimeArgs() const {
    return signature.size() >= 2 && signature[1]->name != sym::TYPE_VOID ? signature.size() - 1 : 0;
}

const ComptimeIntrinsicInfo* CallableRegistry::comptimeIntrinsicFor(const Node& call) const {
    if (call.kind != NodeKind::CALL || !call.call.callee ||
        call.call.callee->kind != NodeKind::IDENTIFIER) return nullptr;
    const auto& id = call.call.callee->identifier;
    if (id.explicitTypeArgs.empty()) return nullptr;
    const ComptimeIntrinsicInfo* info = getComptimeIntrinsic(id.name);
    if (!info || id.explicitTypeArgs.size() != info->numTypeArgs) return nullptr;
    return info;
}

// Canonical mangle: "name[$T1$T2…]@Param1@Param2…" or "@void" for no params.
// Two specializations sharing a param signature but differing by bound type
// args (zero-param ctors of `Array<T>`, the per-actor `receive() -> M`
// family) coexist as distinct callables via the `$T…` prefix. Return type
// is intentionally NOT in the mangle — many lookup sites rebuild signatures
// with a placeholder return type and rely on param-driven mangling.
// A type argument as the `$` region spells it: a module's own struct or enum QUALIFIED
// (`rowa.Row`), through any pointer, const or `&&` around it. A specialization is published
// under its template's home module, where types from every importer meet, so a bare `Row` would
// name two different types: two modules each instantiating `Array(T* ptr, size_t n)` for their
// own `Row` would produce one name, and the second be served the first one's body. A generic type's
// own name already carries its arguments qualified (`Array<rowa.Row>`).
std::string CallableRegistry::mangleTypeArgName(TypeInfo::ConstPointer t) {
    if (!t) return std::string("?");
    if ((t->isPointer() || t->isRvalueRef() || t->isConst()) && t->base) {
        const std::string inner = mangleTypeArgName(t->base);
        if (t->isPointer())    return inner + "*";
        if (t->isRvalueRef())  return inner + "&&";
        return "const " + inner;
    }
    if (isBareModuleType(t))
        return std::string(t->module.c_str()) + "." + t->name.c_str();
    return std::string(t->name.c_str());
}

bool CallableRegistry::isBareModuleType(TypeInfo::ConstPointer t) {
    return t && (t->kind == TypeInfo::Kind::STRUCT || t->kind == TypeInfo::Kind::ENUM) &&
           t->genericTypeArgs.empty() && t->module != sym::BUILTIN && !t->module.empty() &&
           std::strchr(t->name.c_str(), '.') == nullptr;
}

bool CallableRegistry::paramsNameBareModuleType(const TypeInfo::Signature& sig) {
    for (size_t i = 1; i < sig.size(); ++i) {
        TypeInfo::ConstPointer leaf = sig[i];
        while (leaf && (leaf->isPointer() || leaf->isRvalueRef() || leaf->isConst()) && leaf->base)
            leaf = leaf->base;
        if (isBareModuleType(leaf)) return true;
    }
    return false;
}

ISymbol CallableRegistry::mangleName(ISymbol name,
                                     const std::vector<TypeInfo::ConstPointer>& typeArgs,
                                     const TypeInfo::Signature& signature) {
    // A well-formed signature is [returnType, firstParam, ...] -- always >= 2
    // ([returnType, void] for no-param functions). Throw (not assert): asserts
    // are stripped under -DNDEBUG, so an undersized vector would otherwise read
    // signature[1] out of bounds and SIGSEGV in release instead of reporting.
    if (signature.size() < 2) {
        throw std::runtime_error(
            "mangleName('" + std::string(name.c_str()) + "'): signature has " +
            std::to_string(signature.size()) + " element(s), need >= 2 "
            "[returnType, firstParam]");
    }
    if (!signature[1]) {
        std::string msg = "mangleName('" + std::string(name.c_str()) + "'): signature[1] is null. sig=[";
        for (size_t i = 0; i < signature.size(); i++) {
            if (i > 0) msg += ", ";
            msg += signature[i] ? signature[i]->name.c_str() : "NULL";
        }
        msg += "]";
        throw std::runtime_error(msg);
    }
    std::string result = name.c_str();
    for (const auto& t : typeArgs) {
        result += '$';
        result += mangleTypeArgName(t);
    }
    if (signature[1]->name == sym::TYPE_VOID) {
        result += "@void";
    } else {
        result += '@';
        result += signature[1]->name.c_str();
        for (size_t i = 2; i < signature.size(); ++i) {
            if (signature[i]) {
                result += '@';
                result += signature[i]->name.c_str();
            }
        }
    }
    return ISymbol::intern(result.c_str(), result.size());
}

// Forwarding shim for the common non-specialization case (empty typeArgs).
bool CallableRegistry::mangledBaseIs(ISymbol mangled, ISymbol base) {
    if (mangled == base) return true;
    const std::string_view m(mangled.c_str());
    const std::string_view b(base.c_str());
    return m.size() > b.size() && m.substr(0, b.size()) == b && m[b.size()] == '@';
}

ISymbol CallableRegistry::mangleName(ISymbol name, const TypeInfo::Signature& signature) {
    return mangleName(name, {}, signature);
}

ISymbol CallableRegistry::mangleFunctionRef(ISymbol name,
                                            const std::vector<TypeInfo::ConstPointer>& explicitTypeArgs,
                                            TypeInfo::ConstPointer fnPtr) {
    const auto& sig = fnPtr->fields.types;
    bool needsTypeArgsPrefix = !explicitTypeArgs.empty() && sig.size() >= 2 && sig[1] &&
                               sig[1]->name == sym::TYPE_VOID;
    return needsTypeArgsPrefix ? mangleName(name, explicitTypeArgs, sig) : mangleName(name, sig);
}

ISymbol CallableRegistry::mangleOperatorName(ISymbol lexeme, Fixity fixity,
                                             const std::vector<TypeInfo::ConstPointer>& typeArgs,
                                             const TypeInfo::Signature& signature) {
    ISymbol base = mangleName(lexeme, typeArgs, signature);
    if (fixity != Fixity::POSTFIX) return base;
    // `#` appears nowhere else in a mangled name (the scheme uses `$` for type
    // args and `@` for parameters), so the suffix cannot collide with a type or
    // lexeme spelling.
    return ISymbol::intern((std::string(base.c_str()) + "#postfix").c_str());
}

ISymbol CallableRegistry::mangleOperatorName(ISymbol lexeme, Fixity fixity,
                                             const TypeInfo::Signature& signature) {
    return mangleOperatorName(lexeme, fixity, {}, signature);
}

void CallableRegistry::initOperatorTable() {
    using namespace Precedence;

    // Arithmetic (prefix: unary plus/minus/deref, infix: add/sub/mul)
    operatorTable_[sym::OP_PLUS] = {UNARY, ADDITIVE, -1, Assoc::LEFT};
    operatorTable_[sym::OP_MINUS] = {UNARY, ADDITIVE, -1, Assoc::LEFT};
    operatorTable_[sym::OP_STAR] = {UNARY, MULTIPLICATIVE, -1, Assoc::LEFT};  // deref + multiply
    operatorTable_[sym::OP_SLASH] = {-1, MULTIPLICATIVE, -1, Assoc::LEFT};
    operatorTable_[sym::OP_PERCENT] = {-1, MULTIPLICATIVE, -1, Assoc::LEFT};

    // Pointer arithmetic
    operatorTable_[sym::OP_PLUS_AT] = {-1, ADDITIVE, -1, Assoc::LEFT};
    operatorTable_[sym::OP_MINUS_AT] = {-1, ADDITIVE, -1, Assoc::LEFT};

    // Increment/decrement (prefix AND postfix)
    operatorTable_[sym::OP_PLUSPLUS] = {UNARY, -1, POSTFIX, Assoc::LEFT};
    operatorTable_[sym::OP_MINUSMINUS] = {UNARY, -1, POSTFIX, Assoc::LEFT};
    operatorTable_[sym::OP_PLUSPLUS_AT] = {UNARY, -1, -1, Assoc::LEFT};
    operatorTable_[sym::OP_MINUSMINUS_AT] = {UNARY, -1, -1, Assoc::LEFT};
    operatorTable_[sym::OP_AT_PLUSPLUS] = {-1, -1, POSTFIX, Assoc::LEFT};
    operatorTable_[sym::OP_AT_MINUSMINUS] = {-1, -1, POSTFIX, Assoc::LEFT};

    // Bitwise (prefix: address-of/bitnot, infix: bitops)
    operatorTable_[sym::OP_AMPERSAND] = {UNARY, BITWISE_AND, -1, Assoc::LEFT};  // address-of + bitand
    operatorTable_[sym::OP_PIPE] = {-1, BITWISE_OR, -1, Assoc::LEFT};
    operatorTable_[sym::OP_CARET] = {-1, BITWISE_XOR, -1, Assoc::LEFT};
    operatorTable_[sym::OP_TILDE] = {UNARY, -1, -1, Assoc::LEFT};
    operatorTable_[sym::OP_LSHIFT] = {-1, SHIFT, -1, Assoc::LEFT};
    operatorTable_[sym::OP_RSHIFT] = {-1, SHIFT, -1, Assoc::LEFT};

    // Comparison
    operatorTable_[sym::OP_EQ] = {-1, EQUALITY, -1, Assoc::LEFT};
    operatorTable_[sym::OP_NE] = {-1, EQUALITY, -1, Assoc::LEFT};
    operatorTable_[sym::OP_LT] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_LE] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_GT] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_GE] = {-1, RELATIONAL, -1, Assoc::LEFT};

    // Pointer comparison
    operatorTable_[sym::OP_EQ_AT] = {-1, EQUALITY, -1, Assoc::LEFT};
    operatorTable_[sym::OP_NE_AT] = {-1, EQUALITY, -1, Assoc::LEFT};
    operatorTable_[sym::OP_LT_AT] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_LE_AT] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_GT_AT] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_GE_AT] = {-1, RELATIONAL, -1, Assoc::LEFT};

    // Logical (! has both prefix NOT and postfix error propagation)
    operatorTable_[sym::OP_NOT] = {UNARY, -1, POSTFIX, Assoc::LEFT};
    operatorTable_[sym::OP_AND] = {-1, LOGICAL_AND, -1, Assoc::LEFT};
    operatorTable_[sym::OP_OR] = {-1, LOGICAL_OR, -1, Assoc::LEFT};

    // Assignment (right-associative)
    operatorTable_[sym::OP_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_PLUS_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_MINUS_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_STAR_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_SLASH_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_PERCENT_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_AND_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_OR_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_XOR_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_LSHIFT_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_RSHIFT_ASSIGN] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_ASSIGN_AT] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_PLUS_ASSIGN_AT] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};
    operatorTable_[sym::OP_MINUS_ASSIGN_AT] = {-1, ASSIGNMENT, -1, Assoc::RIGHT};

    // Ternary (parser handles : specially)
    operatorTable_[sym::OP_QUESTION] = {-1, TERNARY, -1, Assoc::RIGHT};

    // Regex
    operatorTable_[sym::OP_MATCH] = {-1, RELATIONAL, -1, Assoc::LEFT};
    operatorTable_[sym::OP_NOT_MATCH] = {-1, RELATIONAL, -1, Assoc::LEFT};

    // Index operators (delimited postfix: [] and ())
    // No precedence values needed — parsed at POSTFIX precedence by parsePostfix()
    operatorTable_[sym::OP_SUBSCRIPT] = {-1, -1, -1, Assoc::LEFT};
    operatorTable_[sym::OP_CALL_OP] = {-1, -1, -1, Assoc::LEFT};

    // Build lexeme list for lexer (exclude INDEX operators — [] and () are
    // parsed as punctuation by the lexer, not as operator tokens)
    operatorLexemes_.reserve(operatorTable_.size());
    for (const auto& [lexeme, _] : operatorTable_) {
        if (lexeme == sym::OP_SUBSCRIPT || lexeme == sym::OP_CALL_OP)
            continue;
        operatorLexemes_.push_back(lexeme);
    }
    // Initial build counts as one mutation; the lexer's dispatch table
    // version starts at 0, so first lookup will rebuild.
    ++operatorLexemesVersion_;
}

const OperatorSyntax* CallableRegistry::getOperatorSyntax(ISymbol lexeme) const {
    auto it = operatorTable_.find(lexeme);
    if (it != operatorTable_.end()) {
        return &it->second;
    }
    return nullptr;
}

bool CallableRegistry::isOperatorLexeme(ISymbol lexeme) const {
    return operatorTable_.find(lexeme) != operatorTable_.end();
}

int CallableRegistry::getPrecedence(ISymbol lexeme, Fixity fixity) const {
    const OperatorSyntax* syntax = getOperatorSyntax(lexeme);
    if (!syntax) return Precedence::INVALID;

    switch (fixity) {
        case Fixity::PREFIX: return syntax->prefixPrecedence;
        case Fixity::INFIX: return syntax->infixPrecedence;
        case Fixity::POSTFIX: return syntax->postfixPrecedence;
        case Fixity::INDEX: return Precedence::INVALID;
    }
    return Precedence::INVALID;
}

Assoc CallableRegistry::getAssociativity(ISymbol lexeme) const {
    const OperatorSyntax* syntax = getOperatorSyntax(lexeme);
    if (!syntax) return Assoc::LEFT;
    return syntax->infixAssociativity;
}

bool CallableRegistry::isValidFixity(ISymbol lexeme, Fixity fixity) const {
    const OperatorSyntax* syntax = getOperatorSyntax(lexeme);
    if (!syntax) return false;

    switch (fixity) {
        case Fixity::PREFIX: return syntax->validAsPrefix();
        case Fixity::INFIX: return syntax->validAsInfix();
        case Fixity::POSTFIX: return syntax->validAsPostfix();
        case Fixity::INDEX: return false;
    }
    return false;
}

void CallableRegistry::assignFuncId(CallableInfo& info) {
    info.funcId = static_cast<uint32_t>(byFuncId_.size());
    byFuncId_.push_back(&info);
}

std::vector<uint32_t> CallableRegistry::canonicalizeFuncIds(const std::unordered_set<const CallableInfo*>& live) {
    const size_t n = byFuncId_.size();
    std::vector<uint32_t> remap(n);
    for (size_t i = 0; i < n; ++i) remap[i] = static_cast<uint32_t>(i);
    if (n <= fixedFuncIds_) {
        liveFuncIds_ = static_cast<uint32_t>(n);
        return remap;
    }
    // A slot is live when any callable sharing it is.
    std::vector<char> liveSlot(n, 0);
    for (const auto& ci : allCallables_)
        if (ci->funcId != UINT32_MAX && ci->funcId < n && live.count(ci.get())) liveSlot[ci->funcId] = 1;
    std::vector<uint32_t> order;
    order.reserve(n - fixedFuncIds_);
    for (size_t i = fixedFuncIds_; i < n; ++i) order.push_back(static_cast<uint32_t>(i));
    // Stable: a duplicate registration of one (module, mangled name) keeps its old relative
    // order -- the one case left to timing, and traced as a duplicate (kLazyIrDebug [ci-reg]).
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (liveSlot[a] != liveSlot[b]) return liveSlot[a] > liveSlot[b];
        const CallableInfo* x = byFuncId_[a];
        const CallableInfo* y = byFuncId_[b];
        const int m = std::strcmp(x->module.c_str(), y->module.c_str());
        if (m != 0) return m < 0;
        return std::strcmp(x->mangledName.c_str(), y->mangledName.c_str()) < 0;
    });
    size_t liveCount = fixedFuncIds_;
    for (uint32_t old : order) liveCount += liveSlot[old] ? 1 : 0;
    liveFuncIds_ = static_cast<uint32_t>(liveCount);
    std::vector<CallableInfo*> renumbered(byFuncId_.begin(), byFuncId_.begin() + fixedFuncIds_);
    for (uint32_t old : order) {
        remap[old] = static_cast<uint32_t>(renumbered.size());
        renumbered.push_back(byFuncId_[old]);
    }
    for (auto& ci : allCallables_)
        if (ci->funcId != UINT32_MAX && ci->funcId < n) ci->funcId = remap[ci->funcId];
    byFuncId_ = std::move(renumbered);
    for (size_t i = 0; i < byFuncId_.size(); ++i)
        if (byFuncId_[i]->funcId != i)
            throw std::runtime_error(std::string("canonicalizeFuncIds: '") +
                byFuncId_[i]->mangledName.c_str() + "' holds slot " + std::to_string(i) +
                " but its funcId is " + std::to_string(byFuncId_[i]->funcId) +
                " (a callable outside allCallables_)");
    return remap;
}

void CallableRegistry::requireNotQuarantined(const char* accessor) const {
    if (quarantined_) throwImageTripwire(accessor);
}

CallableInfo* CallableRegistry::getByFuncId(uint32_t funcId) const {
    requireNotQuarantined("CallableRegistry::getByFuncId");
    if (funcId >= byFuncId_.size()) return nullptr;
    return byFuncId_[funcId];
}

CallableInfo* CallableRegistry::get(ISymbol mangledName, ISymbol module) const {
    requireNotQuarantined("CallableRegistry::get");
    auto it = byMangledName_.find(mangledName);
    if (it == byMangledName_.end()) return nullptr;
    auto mit = it->second.find(module);
    return (mit != it->second.end()) ? mit->second : nullptr;
}

CallableInfo* CallableRegistry::callableForDecl(const Node& decl, ISymbol module) const {
    const FunctionDeclData& fd = decl.functionDecl;
    if (CallableInfo* ci = get(fd.mangledName, module)) return ci;
    for (CallableInfo* ci : getOverloads(fd.name))
        if (ci && ci->declAst == &decl) return ci;
    return nullptr;
}

// Whether `ci` can be named from code whose visible modules are `visible`: its module is
// among them -- and, if that module did not export it, is the unit itself or one whose
// privates the set opens (VisibleSet::openPrivates). An extern's
// module is its library path, so it goes by its modules instead: the unit declared it, or
// a visible module exports it (`export #from`).
static bool visibleFrom(const CallableInfo* ci, const VisibleSet& visible) {
    if (ci->kind != CallableInfo::ImplKind::EXTERN)
        return visible.count(ci->module)
            && (!ci->privateToModule || ci->module == visible.unit
                || visible.openPrivates.count(ci->module) > 0);
    for (ISymbol m : ci->declaredIn)
        if (m == visible.unit) return true;
    for (ISymbol m : ci->exportedBy)
        if (visible.count(m)) return true;
    return false;
}

CallableInfo* CallableRegistry::resolveIn(ISymbol mangledName, const VisibleSet& visible,
                                          std::vector<ISymbol>* ambiguousModules) const {
    requireNotQuarantined("CallableRegistry::resolveIn");
    auto it = byMangledName_.find(mangledName);
    if (it == byMangledName_.end()) return nullptr;
    CallableInfo* found = nullptr;
    size_t matches = 0;
    for (const auto& [mod, ci] : it->second) {
        if (!visibleFrom(ci, visible)) continue;
        found = ci;
        ++matches;
    }
    if (matches <= 1) return found;
    if (ambiguousModules)
        for (const auto& [mod, ci] : it->second)
            if (visibleFrom(ci, visible)) ambiguousModules->push_back(mod);
    return nullptr;
}

CallableInfo* CallableRegistry::resolveCallName(ISymbol name) const {
    ISymbol module, mangled;
    if (splitModuleQualified(name, module, mangled)) return get(mangled, module);
    return get(name, sym::NO_MODULE);
}

std::vector<CallableInfo*> CallableRegistry::overloadsIn(ISymbol name,
                                                         const VisibleSet& visible) const {
    std::vector<CallableInfo*> out;
    for (CallableInfo* ci : getOverloads(name))
        if (visibleFrom(ci, visible)) out.push_back(ci);
    return out;
}

std::vector<CallableInfo*> CallableRegistry::operatorOverloadsIn(ISymbol lexeme, Fixity fixity,
                                                                 const VisibleSet& visible) const {
    std::vector<CallableInfo*> out;
    for (CallableInfo* ci : getOperatorOverloads(lexeme, fixity))
        if (visibleFrom(ci, visible)) out.push_back(ci);
    return out;
}

const CallableRegistry::CallableModuleMap* CallableRegistry::getModuleMap(ISymbol mangledName) const {
    auto it = byMangledName_.find(mangledName);
    return (it != byMangledName_.end()) ? &it->second : nullptr;
}

CallableInfo* CallableRegistry::finalizeCallable(std::unique_ptr<CallableInfo> info,
                                                   bool updateTraits) {
    // LISTED BEFORE ITS TRAITS ARE DERIVED: updateTypeTraits reads the overloads of a name
    // (a type is iterable once its `begin` and `elem` are there), this one among them.
    CallableInfo* ptr = adoptCallable(std::move(info), false);
    byName_[ptr->name].push_back(ptr);
    if (updateTraits) updateTypeTraits(ptr);
    return ptr;
}

CallableInfo* CallableRegistry::adoptCallable(std::unique_ptr<CallableInfo> info,
                                                bool updateTraits) {
    CallableInfo* ptr = info.get();
    ptr->owner = this;
    noteFinalizedIdentity(ptr);
    // Duplicate-registration trace: a (mangledName, module) already present is
    // overwritten in byMangledName_ while the old ci lingers in allCallables_ (and
    // in any baked callTarget). This is the foreign/duplicate-ci class behind cold
    // "function body not linked" (a served body's CALL bakes one ci; a later
    // duplicate supersedes it). Low-noise: only fires on an actual duplicate.
    if (kLazyIrDebug && !ptr->mangledName.empty()) {
        auto mit = byMangledName_.find(ptr->mangledName);
        if (mit != byMangledName_.end() && mit->second.count(ptr->module))
            fprintf(stderr, "[ci-reg] DUP '%s' mod='%s' new=%p old=%p (allCallables=%zu)\n",
                    ptr->mangledName.c_str(), ptr->module.empty() ? "(none)" : ptr->module.c_str(),
                    (void*)ptr, (void*)mit->second[ptr->module], allCallables_.size());
    }
    allCallables_.push_back(std::move(info));
    byMangledName_[ptr->mangledName][ptr->module] = ptr;
    // Assign funcId if not already assigned
    if (ptr->funcId == UINT32_MAX) {
        assignFuncId(*ptr);
    }
    if (updateTraits) {
        updateTypeTraits(ptr);
    }
    return ptr;
}

CallableInfo* CallableRegistry::registerFunction(ISymbol name, TypeInfo::Signature signature, ISymbol module) {
    // Compute the mangled name BEFORE moving `signature`: argument evaluation
    // order is unspecified, so passing std::move(signature) and
    // mangleName(name, signature) in the same call unsequences the move against
    // the read: a compiler that empties the vector first would hand mangleName an
    // empty signature.
    ISymbol mangled = mangleName(name, signature);
    return registerFunction(name, std::move(signature), module, mangled);
}

CallableInfo* CallableRegistry::registerFunction(ISymbol name, TypeInfo::Signature signature, ISymbol module, ISymbol mangledName) {
    PMOD_LOG("registerFunction: name='" << name.c_str()
             << "' mangled='" << mangledName.c_str()
             << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");
    CALLABLES_LOG("registerFunction: '" << name.c_str() << "' mangled='" << mangledName.c_str()
                  << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");

    // Check if this exact (mangledName, module) pair already exists
    if (auto* existing = get(mangledName, module)) {
        PMOD_LOG("  -> already exists, returning existing");
        return existing;
    }

    PMOD_LOG("  -> new callable created");
    return finalizeCallable(newFunctionInfo(name, std::move(signature), module, mangledName, false, Fixity::INFIX),
                            true);
}

// A callable not yet registered: the identity every registration path starts from. What its
// kind adds (a body, a handler, an extern, an AST) is the caller's.
std::unique_ptr<CallableInfo> CallableRegistry::newCallableInfo(ISymbol name, TypeInfo::Signature signature,
                                                                ISymbol module, ISymbol mangledName,
                                                                CallableInfo::ImplKind kind) {
    auto info = std::make_unique<CallableInfo>();
    info->name = name;
    info->mangledName = mangledName;
    info->module = module;
    info->signature = std::move(signature);
    info->kind = kind;
    return info;
}

// A FUNCTION callable not yet registered, its body linked later by IRGen. `fixity` is read
// only for an operator.
std::unique_ptr<CallableInfo> CallableRegistry::newFunctionInfo(ISymbol name, TypeInfo::Signature signature,
                                                                ISymbol module, ISymbol mangledName,
                                                                bool isOperator, Fixity fixity) {
    auto info = newCallableInfo(name, std::move(signature), module, mangledName, CallableInfo::ImplKind::FUNCTION);
    info->function = nullptr;  // Will be set by IRGen
    info->operatorFlag = isOperator;
    if (isOperator) info->fixity = fixity;
    return info;
}

CallableInfo* CallableRegistry::registerMangledFunction(ISymbol mangledName, TypeInfo::Signature signature, ISymbol module) {
    // The `module` is the function's home. Load-bearing for closures/lambdas/generators synthesized
    // inside a MODULE: an empty module makes maybePublishSpec skip them (home.empty()), so a consumer
    // could never serve a module-internal closure a published function takes the address of (e.g.
    // parallel's worker __closure_thread_0). Program-local synthesized functions still pass
    // an empty module (they stay local, never imported), so both cases stay correct.
    CallableInfo* reg = finalizeCallable(
        newFunctionInfo(mangledName, std::move(signature), module, mangledName, false, Fixity::INFIX), false);
    CALLABLES_LOG("registerMangledFunction '" << mangledName.c_str() << "' module='"
                  << (module.empty() ? "(none)" : module.c_str())
                  << "' -> ci=" << (const void*)reg);
    return reg;
}

CallableInfo* CallableRegistry::registerGeneric(ISymbol name, TypeInfo::Signature signature,
                                                  std::unique_ptr<Node> astTemplate, ISymbol module) {
    ISymbol mangledName = mangleName(name, signature);
    PMOD_LOG("registerGeneric: name='" << name.c_str()
             << "' mangled='" << mangledName.c_str()
             << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");

    // Check for existing generic with same name, module, AND arity (avoids duplicates
    // from transitive imports while allowing overloads with different param counts)
    if (auto* existing = get(mangledName, module)) {
        if (existing->isGeneric()) {
            CALLABLES_LOG("registerGeneric: '" << name.c_str()
                          << "' mangled='" << mangledName.c_str()
                          << "' module='" << (module.empty() ? "(none)" : module.c_str())
                          << "' already exists, returning existing");
            return existing;
        }
    }
    CALLABLES_LOG("registerGeneric: '" << name.c_str()
                  << "' mangled='" << mangledName.c_str()
                  << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");

    auto info = newCallableInfo(name, std::move(signature), module, mangledName, CallableInfo::ImplKind::GENERIC);
    // Own the AST template; store raw pointer on CallableInfo
    Node* astRaw = astTemplate.get();
    ownedGenericAsts_.push_back(std::move(astTemplate));
    info->genericAst = astRaw;
    info->operatorFlag = astRaw->functionDecl.isOperator;
    if (info->operatorFlag) {
        info->fixity = astRaw->functionDecl.fixity;
    }
    info->isInline = astRaw->functionDecl.isInline;
    return finalizeCallable(std::move(info), true);
}

std::vector<CallableInfo*> CallableRegistry::genericsIn(ISymbol name,
                                                        const VisibleSet& visible) const {
    std::vector<CallableInfo*> result;
    auto it = byName_.find(name);
    if (it == byName_.end()) return result;
    for (auto* ci : it->second)
        if (ci->isGeneric() && visibleFrom(ci, visible)) result.push_back(ci);
    return result;
}

std::vector<CallableInfo*> CallableRegistry::genericsOwnedBy(ISymbol name, ISymbol module) const {
    std::vector<CallableInfo*> result;
    auto it = byName_.find(name);
    if (it == byName_.end()) return result;
    for (auto* ci : it->second)
        if (ci->isGeneric() && ci->module == module) result.push_back(ci);
    return result;
}

std::vector<ISymbol> CallableRegistry::allGenericNames() const {
    std::vector<ISymbol> names;
    for (const auto& [name, overloads] : byName_) {
        for (const auto* ci : overloads) {
            if (ci->isGeneric()) {
                names.push_back(name);
                break;
            }
        }
    }
    return names;
}

void CallableRegistry::addPendingSpecialization(std::unique_ptr<Node> ast, ISymbol module, bool needsBody) {
    PendingSpecialization spec;
    spec.ast = std::move(ast);
    spec.module = module;
    spec.needsBody = needsBody;
    pendingSpecializations_.push_back(std::move(spec));
}

void CallableRegistry::clearPendingSpecializations() {
    // These ASTs are about to be freed, and a callable can still point at one through
    // `declAst` (set by finalizeSpecialization for every arm that
    // needs inline expansion, including hot-only, whose `isInline` is deliberately false
    // so its AST lands in this queue rather than in `ownedGenericAsts_`), and
    // `genInlineExpansion` sizes a vector from `declAst->functionDecl.paramNames.size()`.
    // Collect what is being freed, then null every pointer into it.
    std::unordered_set<const Node*> freed;
    for (const auto& spec : pendingSpecializations_)
        if (spec.ast) freed.insert(spec.ast.get());
    if (!freed.empty()) {
        for (auto& ci : allCallables_) {
            if (ci->declAst && freed.count(ci->declAst)) ci->declAst = nullptr;
            if (ci->pendingInlineAst && freed.count(ci->pendingInlineAst))
                ci->pendingInlineAst = nullptr;
        }
        // A body still waiting for its borrow facts is about to lose its AST: infer them now.
        std::vector<const CallableInfo*> waiting;
        for (const auto& [ci, decl] : borrowBodies_)
            if (freed.count(decl)) waiting.push_back(ci);
        for (const CallableInfo* ci : waiting) resolveBorrowBody(ci);
        for (const CallableInfo* ci : waiting) borrowBodies_.erase(const_cast<CallableInfo*>(ci));
    }
    pendingSpecializations_.clear();
}

void CallableRegistry::releaseCompileOnlyAsts() {
    for (auto& ci : allCallables_) {
        ci->declAst = nullptr;
        ci->pendingInlineAst = nullptr;
        if (ci->kind == CallableInfo::ImplKind::GENERIC) ci->genericAst = nullptr;
    }
    clearPendingSpecializations();
    if (!borrowBodies_.empty()) resolveBorrowBodies();   // the remaining ASTs go below
    ownedGenericAsts_.clear();
}

void CallableRegistry::recordBorrowBody(CallableInfo* ci, const Node* decl) {
    if (ci && decl) borrowBodies_[ci] = decl;
}

void CallableRegistry::forgetBorrowBody(const CallableInfo* ci) {
    borrowBodies_.erase(const_cast<CallableInfo*>(ci));
}

std::vector<std::pair<CallableInfo*, const Node*>> CallableRegistry::unresolvedBorrowBodies() const {
    std::vector<std::pair<CallableInfo*, const Node*>> out;
    for (const auto& [ci, decl] : borrowBodies_)
        if (!ci->borrowFacts.known) out.push_back({ci, decl});
    return out;
}

void CallableRegistry::resolveBorrowBodies() const {
    std::vector<BorrowBody> unit;
    for (const auto& [ci, decl] : unresolvedBorrowBodies()) unit.push_back({ci, decl});
    if (!unit.empty()) inferBorrowFacts(unit, types_, *this);
    borrowBodies_.clear();
}

// `need` and the recorded, still-unresolved bodies it reaches through the callables its AST
// resolved (calls, operators, iterator protocols), inferred as one unit. Only those: this runs
// while other bodies of a check may still be unchecked (a payload written mid-check), and they
// are not this function's to infer.
void CallableRegistry::resolveBorrowBody(const CallableInfo* need) const {
    std::vector<BorrowBody> unit;
    std::unordered_set<const CallableInfo*> seen;
    std::vector<const CallableInfo*> stack{need};
    while (!stack.empty()) {
        const CallableInfo* ci = stack.back();
        stack.pop_back();
        if (!seen.insert(ci).second || ci->borrowFacts.known) continue;
        auto it = borrowBodies_.find(const_cast<CallableInfo*>(ci));
        if (it == borrowBodies_.end()) continue;
        unit.push_back({it->first, it->second});
        std::function<void(const Node&)> visit = [&](const Node& n) {
            n.forEachStoredCallable([&](const CallableInfo* c) { if (c) stack.push_back(c); });
            n.forEachChild(visit);
        };
        visit(*it->second);
    }
    if (unit.empty()) return;
    inferBorrowFacts(unit, types_, *this);
    for (const BorrowBody& b : unit) borrowBodies_.erase(b.callable);
}

const std::vector<CallableRegistry::PendingSpecialization>& CallableRegistry::getPendingSpecializations() const {
    return pendingSpecializations_;
}

void CallableRegistry::ownAst(std::unique_ptr<Node> ast) {
    ownedGenericAsts_.push_back(std::move(ast));
}

bool CallableRegistry::promoteOwnedToPending(const Node* declAst, ISymbol module) {
    // Move an AST-only (ownAst'd) specialization into the pending-compile
    // queue so IRGen gives it a real body — for out-of-line demand such as an
    // address-take (function pointer), which cannot inline. The CI's declAst
    // aliases the owned node (finalizeSpecialization sets declAst =
    // specializedAst.get() before ownAst), so match by pointer identity.
    //
    // This moves the node from the never-cleared store into the per-compile queue, so the
    // promoted spec's `declAst` now has the queue's lifetime -- which is exactly what
    // clearPendingSpecializations nulls, so the transfer is safe in both directions.
    for (auto it = ownedGenericAsts_.begin(); it != ownedGenericAsts_.end(); ++it) {
        if (it->get() == declAst) {
            addPendingSpecialization(std::move(*it), module, true);
            ownedGenericAsts_.erase(it);
            return true;
        }
    }
    return false;
}

CallableInfo* CallableRegistry::registerOperator(ISymbol lexeme, Fixity fixity,
                                                  TypeInfo::Signature signature, ISymbol module) {
    ISymbol mangled = mangleOperatorName(lexeme, fixity, signature);
    return registerOperator(lexeme, fixity, std::move(signature), module, mangled);
}

CallableInfo* CallableRegistry::registerOperator(ISymbol lexeme, Fixity fixity,
                                                  TypeInfo::Signature signature, ISymbol module,
                                                  ISymbol mangledName) {
    PMOD_LOG("registerOperator: name='" << lexeme.c_str()
             << "' mangled='" << mangledName.c_str()
             << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");
    // If this exact (mangledName, module) already exists, return it (avoids
    // duplicates from multiple registration paths)
    if (auto* existing = get(mangledName, module)) {
        return existing;
    }
    return finalizeCallable(newFunctionInfo(lexeme, std::move(signature), module, mangledName, true, fixity),
                            true);
}

CallableInfo* CallableRegistry::registerUnlisted(ISymbol name, TypeInfo::Signature signature, ISymbol module,
                                                 ISymbol mangledName, bool isOperator, Fixity fixity) {
    CALLABLES_LOG("registerUnlisted: '" << name.c_str() << "' mangled='" << mangledName.c_str()
                  << "' module='" << (module.empty() ? "(none)" : module.c_str()) << "'");
    if (auto* existing = get(mangledName, module)) return existing;
    auto info = newFunctionInfo(name, std::move(signature), module, mangledName, isOperator, fixity);
    info->typeArgsInName = true;
    // No type traits from it either: they are derived from a callable's name and signature
    // (updateTypeTraits), and a specialization's are its generic's, set where that registers.
    return adoptCallable(std::move(info), false);
}

// ============================================================================
// Sigil literal registry (#literal)
// ============================================================================

const std::vector<CallableRegistry::MasterSigilEntry>& CallableRegistry::masterSigilTable() {
    // Closed set. () and <> are deliberately excluded (would
    // collide with calls / generic instantiation when prefixed). Reserved
    // no-prefix slots: '' "" — the language built-in char/string literal
    // semantics there can't be displaced. Open no-prefix slots: `` and / and []
    // and {} — `[` and `{` are dispatched by the parser's speculative scheme: `[`
    // tries the buffer-literal primitive first, `{` tries a block expression
    // first (only a top-level `expr : …` body — a map literal — routes to the
    // `{` handler), so neither displaces a built-in form. The comprehension
    // handler registers on `[`, the map-literal handler on `{`.
    static const std::vector<MasterSigilEntry> kTable = {
        {'[',  ']',  /*nestable=*/true,  /*noPrefixReserved=*/false},
        {'{',  '}',  /*nestable=*/true,  /*noPrefixReserved=*/false},
        {'\'', '\'', /*nestable=*/false, /*noPrefixReserved=*/true},
        {'"',  '"',  /*nestable=*/false, /*noPrefixReserved=*/true},
        {'`',  '`',  /*nestable=*/false, /*noPrefixReserved=*/false},
        {'/',  '/',  /*nestable=*/false, /*noPrefixReserved=*/false},
    };
    return kTable;
}

const CallableRegistry::MasterSigilEntry* CallableRegistry::findMasterSigil(char open) {
    for (const auto& e : masterSigilTable()) {
        if (e.open == open) return &e;
    }
    return nullptr;
}

CallableRegistry::RegisterLiteralStatus CallableRegistry::registerLiteral(
    ISymbol prefix, char open, char close,
    ISymbol handlerName,
    ISymbol sourceModule, uint32_t declSequenceIndex) {
    RegisterLiteralStatus status;

    const MasterSigilEntry* master = findMasterSigil(open);
    if (!master || master->close != close) {
        status.result = RegisterLiteralResult::NotInMasterTable;
        return status;
    }

    // Reserved no-prefix slot: `#literal "" ...` etc. is a compile error;
    // the language owns the bare-form semantics. Prefixed forms (`re""`,
    // `json{}`) on those pairs are fine.
    if (prefix.empty() && master->noPrefixReserved) {
        status.result = RegisterLiteralResult::ReservedNoPrefixSlot;
        return status;
    }

    // NOTE: a no-prefix sigil whose open delimiter is also a binary operator
    // (`/`) is legal: dispatch happens in the *parser* by Pratt position, not
    // in the lexer. A `/` in nud (operand-expected) position is the sigil; a
    // `/` in led position is division -- the two never collide. The parser
    // drives the body scan via Lexer::scanNoPrefixSigilBody.

    // Dedup by per-decl identity, mirroring registerDynamicOperator. Same
    // (sourceModule, declSequenceIndex) reappearing via transitive re-
    // import → silent no-op; same (prefix, open, close) with a different
    // identity → conflict, caller emits a diagnostic naming both source
    // modules.
    for (const auto& existing : literals_) {
        if (existing.prefix == prefix && existing.open == open && existing.close == close) {
            if (existing.sourceModule == sourceModule &&
                existing.declSequenceIndex == declSequenceIndex) {
                status.result = RegisterLiteralResult::IdempotentRedup;
            } else {
                status.result = RegisterLiteralResult::Conflict;
                status.existingSourceModule = existing.sourceModule;
                status.existingDeclSequenceIndex = existing.declSequenceIndex;
            }
            return status;
        }
    }

    literals_.push_back({prefix, open, close, handlerName, sourceModule, declSequenceIndex});
    return status;  // result == Registered (default)
}

const CallableRegistry::LiteralReg* CallableRegistry::findLiteral(
    ISymbol prefix, char open, char close) const {
    for (const auto& e : literals_) {
        if (e.prefix == prefix && e.open == open && e.close == close) return &e;
    }
    return nullptr;
}

CallableRegistry::RegisterOpStatus CallableRegistry::registerDynamicOperator(
    ISymbol lexeme, Fixity fixity, int precedence, Assoc assoc,
    ISymbol sourceModule, uint32_t declSequenceIndex) {
    RegisterOpStatus status;

    // Don't allow INDEX fixity via #operator (use operator[] / operator() syntax)
    if (fixity == Fixity::INDEX) {
        status.result = RegisterOpResult::InvalidFixity;
        return status;
    }

    // Validate precedence range
    if (precedence < 1 || precedence > 50) {
        status.result = RegisterOpResult::InvalidPrecedence;
        return status;
    }

    // Dedup by per-decl identity: same (sourceModule, declSequenceIndex)
    // reappearing via transitive re-import → silent no-op.
    //
    // For lexemes that are already in operatorTable_ (built-in or a
    // prior dynamic registration), we merge into the empty fixity
    // slot when possible. The OperatorSyntax struct holds three
    // independent precedence slots (prefix / infix / postfix); the
    // language built-ins commonly populate one or two and leave the
    // rest at the sentinel -1. A user-defined `#operator "<lex>"
    // <fixity> ...` that targets an empty slot is not a conflict —
    // it's filling in an unused fixity. Only when the target slot is
    // already filled do we treat it as a conflict.
    //
    // Per-fixity-slot conflict semantics keep the existing dedup
    // story intact: a second registration of the SAME (lexeme,
    // fixity) from a different source still conflicts.
    auto slotPrecedence = [&](const OperatorSyntax& syn, Fixity fx) -> int {
        switch (fx) {
        case Fixity::PREFIX:  return syn.prefixPrecedence;
        case Fixity::INFIX:   return syn.infixPrecedence;
        case Fixity::POSTFIX: return syn.postfixPrecedence;
        default:              return -1;
        }
    };
    auto it = operatorTable_.find(lexeme);
    if (it != operatorTable_.end()) {
        // Dedup against an identical prior dynamic registration.
        for (const auto& existing : dynamicOps_) {
            if (existing.lexeme != lexeme) continue;
            if (existing.sourceModule == sourceModule &&
                existing.declSequenceIndex == declSequenceIndex &&
                existing.fixity == fixity) {
                status.result = RegisterOpResult::IdempotentRedup;
                return status;
            }
        }
        // Slot already filled (by built-in or prior dynamic op
        // targeting the same fixity) — that's the real conflict.
        if (slotPrecedence(it->second, fixity) != -1) {
            bool foundDynamic = false;
            for (const auto& existing : dynamicOps_) {
                if (existing.lexeme != lexeme || existing.fixity != fixity) continue;
                status.existingSourceModule = existing.sourceModule;
                status.existingDeclSequenceIndex = existing.declSequenceIndex;
                foundDynamic = true;
                break;
            }
            status.existingIsBuiltin = !foundDynamic;
            status.result = RegisterOpResult::Conflict;
            return status;
        }
        // Empty slot — merge by filling it.
        switch (fixity) {
        case Fixity::PREFIX:
            it->second.prefixPrecedence = precedence;
            break;
        case Fixity::INFIX:
            it->second.infixPrecedence = precedence;
            it->second.infixAssociativity = assoc;
            break;
        case Fixity::POSTFIX:
            it->second.postfixPrecedence = precedence;
            break;
        default:
            break;
        }
        // operatorLexemes_ already contains the lexeme; don't double-add.
        dynamicOps_.push_back({lexeme, fixity, precedence, assoc, sourceModule, declSequenceIndex});
        return status;  // Registered
    }

    OperatorSyntax syntax;
    switch (fixity) {
    case Fixity::PREFIX:
        syntax.prefixPrecedence = precedence;
        break;
    case Fixity::INFIX:
        syntax.infixPrecedence = precedence;
        syntax.infixAssociativity = assoc;
        break;
    case Fixity::POSTFIX:
        syntax.postfixPrecedence = precedence;
        break;
    default:
        break;
    }

    operatorTable_[lexeme] = syntax;
    operatorLexemes_.push_back(lexeme);
    ++operatorLexemesVersion_;
    dynamicOps_.push_back({lexeme, fixity, precedence, assoc, sourceModule, declSequenceIndex});
    return status;  // result == Registered (default)
}

CallableInfo* CallableRegistry::registerExtern(ISymbol name, ISymbol symbolName,
                                                TypeInfo::Signature signature,
                                                TypeInfo::ConstPointer funcType, ISymbol module,
                                                bool isVariadic, ISymbol declaredIn) {
    // Existing registration first. This runs for every imported extern each time its
    // module's symbols are registered, and nearly always finds it: building the
    // ExternFuncInfo before this check would leave one orphan per call in
    // ownedExternFuncs_ for the registry's lifetime.
    ISymbol mangledName = mangleName(name, signature);
    if (auto* existing = get(mangledName, module)) {
        addModuleOnce(existing->declaredIn, declaredIn);
        if (existing->kind == CallableInfo::ImplKind::EXTERN && existing->externFunc)
            addModuleOnce(existing->externFunc->declaredIn, declaredIn);
        return existing;
    }

    // Create and own the ExternFuncInfo
    auto externFunc = std::make_unique<ExternFuncInfo>();
    externFunc->name = name;
    externFunc->symbolName = symbolName;
    externFunc->type = funcType;
    externFunc->libraryPath = Strng(module.c_str());
    addModuleOnce(externFunc->declaredIn, declaredIn);
    externFunc->funcPtr = nullptr;
    externFunc->isVariadic = isVariadic;

    ExternFuncInfo* externPtr = externFunc.get();
    ownedExternFuncs_.push_back(std::move(externFunc));

    // Register callable with the extern impl
    auto info = newCallableInfo(name, std::move(signature), module, mangledName, CallableInfo::ImplKind::EXTERN);
    info->externFunc = externPtr;
    info->declaredIn.push_back(declaredIn);
    info->operatorFlag = false;
    CallableInfo* result = finalizeCallable(std::move(info), true);
    externPtr->funcId = result->funcId;
    return result;
}

CallableInfo* CallableRegistry::registerBuiltinOp(ISymbol lexeme, Fixity fixity, TypeInfo::Signature signature) {
    // Idempotent, like registerFunction. Builtin pointer operators are registered along two paths that
    // BOTH run for every fresh registry: initBuiltinOperators (byte_ptr/char_ptr directly) and
    // TypeRegistry::setCallableRegistry's sweep over already-created pointer types. Without a dedup each
    // pass would mint a DUPLICATE ci -- byMangledName_ pointing at the new one while the old one lingers
    // in allCallables_ (and in any already-baked callTarget), the dangling-superseded-ci hazard
    // finalizeCallable warns about. Return the canonical existing op instead.
    return registerBuiltinOpIn(sym::BUILTIN, lexeme, fixity, std::move(signature));
}

CallableInfo* CallableRegistry::registerBuiltinOpIn(ISymbol module, ISymbol lexeme, Fixity fixity,
                                                    TypeInfo::Signature signature) {
    ISymbol mangled = mangleOperatorName(lexeme, fixity, signature);
    if (auto* existing = get(mangled, module)) return existing;
    auto info = newCallableInfo(lexeme, std::move(signature), module, mangled, CallableInfo::ImplKind::IR_OP);
    info->function = nullptr;
    info->operatorFlag = true;
    info->fixity = fixity;
    // updateTraits TRUE, as for a user-defined operator: an operator derives its type's
    // traits however it is lowered (see updateTypeTraits).
    return finalizeCallable(std::move(info), true);
}

CallableInfo* CallableRegistry::registerIntrinsicIn(ISymbol module, ISymbol name, ISymbol mangledName,
                                                    TypeInfo::Signature signature,
                                                    CallableInfo::ImplKind kind,
                                                    IntrinsicHandler handler, void* nativeFn) {
    if (auto* existing = get(mangledName, module)) return existing;
    auto info = newCallableInfo(name, std::move(signature), module, mangledName, kind);
    switch (kind) {
    case CallableInfo::ImplKind::INTRINSIC: info->intrinsicHandler = handler; break;
    case CallableInfo::ImplKind::NATIVE:    info->nativeFunc = nativeFn;      break;
    default:
        throw std::logic_error("registerIntrinsicIn: kind must be INTRINSIC or NATIVE");
    }
    info->operatorFlag = false;
    return finalizeCallable(std::move(info), false);
}

ExternFuncInfo* CallableRegistry::getExternFunc(ISymbol name) const {
    const auto& overloads = getOverloads(name);
    for (CallableInfo* info : overloads) {
        if (info->kind == CallableInfo::ImplKind::EXTERN && info->externFunc) {
            return info->externFunc;
        }
    }
    return nullptr;
}

std::vector<const ExternFuncInfo*> CallableRegistry::getAllExternFuncs() const {
    std::vector<const ExternFuncInfo*> result;
    result.reserve(ownedExternFuncs_.size());
    for (const auto& ef : ownedExternFuncs_) {
        result.push_back(ef.get());
    }
    return result;
}

std::vector<ExternFuncInfo*> CallableRegistry::getAllExternFuncs() {
    std::vector<ExternFuncInfo*> result;
    result.reserve(ownedExternFuncs_.size());
    for (const auto& ef : ownedExternFuncs_) {
        result.push_back(ef.get());
    }
    return result;
}

std::vector<CallableRegistry::CallableDispatchInfo> CallableRegistry::getIntrinsicDispatchInfo() const {
    std::vector<CallableDispatchInfo> result;
    for (const auto& callable : allCallables_) {
        if (callable->kind != CallableInfo::ImplKind::INTRINSIC && callable->kind != CallableInfo::ImplKind::NATIVE) continue;
        if (callable->funcId == UINT32_MAX) continue;
        const bool isNative = (callable->kind == CallableInfo::ImplKind::NATIVE);
        void* native = isNative ? callable->nativeFunc : nullptr;
        result.push_back({callable->name, callable->mangledName, callable->module, callable->funcId,
                          native, isNative});
    }
    return result;
}

std::vector<CallableInfo*> CallableRegistry::allForeignBindSites() const {
    std::vector<CallableInfo*> result;
    for (const auto& callable : allCallables_)
        if (callable->isForeignBindSite) result.push_back(callable.get());
    return result;
}

std::vector<CallableInfo*> CallableRegistry::getForeignBindSites(ISymbol module) const {
    std::vector<CallableInfo*> result;
    for (CallableInfo* site : allForeignBindSites())
        if (site->module == module) result.push_back(site);
    // Reproducible pmod output: registration order follows IRGen's walk, which
    // is stable today but is not a property the format should depend on.
    std::sort(result.begin(), result.end(), [](CallableInfo* a, CallableInfo* b) {
        return symbolNameLess(a->mangledName, b->mangledName);
    });
    return result;
}

std::vector<CallableRegistry::CallableDispatchInfo> CallableRegistry::getExternDispatchInfo() const {
    std::vector<CallableDispatchInfo> result;
    for (const auto& callable : allCallables_) {
        if (callable->kind != CallableInfo::ImplKind::EXTERN) continue;
        if (callable->funcId == UINT32_MAX) continue;
        result.push_back({callable->name, callable->mangledName, callable->module, callable->funcId, nullptr});
    }
    return result;
}

std::vector<std::pair<uint32_t, ExternFuncInfo*>> CallableRegistry::externsByFuncId() {
    std::unordered_map<uint32_t, ExternFuncInfo*> byName;   // ISymbol index -> binding
    for (auto* ext : getAllExternFuncs()) byName[ext->name.index()] = ext;
    std::vector<std::pair<uint32_t, ExternFuncInfo*>> result;
    for (const auto& info : getExternDispatchInfo()) {
        auto it = byName.find(info.shortName.index());
        if (it != byName.end()) result.push_back({info.funcId, it->second});
    }
    return result;
}

const std::vector<CallableInfo*>& CallableRegistry::getOverloads(ISymbol name) const {
    requireNotQuarantined("CallableRegistry::getOverloads");
    static const std::vector<CallableInfo*> kEmpty;
    auto it = byName_.find(name);
    if (it != byName_.end()) {
        return it->second;
    }
    return kEmpty;
}

std::vector<CallableInfo*> CallableRegistry::getOperatorOverloads(ISymbol lexeme, Fixity fixity) const {
    std::vector<CallableInfo*> result;
    auto it = byName_.find(lexeme);
    if (it != byName_.end()) {
        for (CallableInfo* info : it->second) {
            if (info->isOperator() && info->fixity == fixity) {
                result.push_back(info);
            }
        }
    }
    return result;
}

CallableInfo* CallableRegistry::findExactMatch(ISymbol name,
                                                const TypeInfo::Signature& argTypes,
                                                ISymbol module) const {
    const auto& overloads = getOverloads(name);
    for (CallableInfo* info : overloads) {
        const auto& sigTypes = info->signature;
        // sigTypes[0] is return type, sigTypes[1..] are param types
        // argTypes should just be the argument types (no return type)
        // argTypes = [t_void] or empty for no-arg calls
        int expectedArity = info->arity();
        int actualArity = static_cast<int>(argTypes.size());

        // Handle t_void sentinel or empty vector for no-arg calls
        if (actualArity == 0) {
            // Empty vector = no args
        } else if (actualArity == 1 && argTypes[0] && argTypes[0]->name == sym::TYPE_VOID) {
            actualArity = 0;
        }

        if (expectedArity != actualArity) continue;

        bool match = true;
        for (size_t i = 0; i < static_cast<size_t>(actualArity); ++i) {
            assert(argTypes[i] && "argTypes entry must not be nullptr");
            if (sigTypes[i + 1] != argTypes[i]) {
                match = false;
                break;
            }
        }
        if (match) {
            // Signature matches - now check module
            if (!module.empty()) {
                // Qualified call: exact module match required
                if (info->module == module) {
                    return info;
                }
            } else {
                // Unqualified call: check that this mangled name isn't ambiguous
                auto* modMap = getModuleMap(info->mangledName);
                if (!modMap || modMap->size() <= 1) {
                    return info;
                }
                // Multiple modules with same mangled name - ambiguous, skip
            }
        }
    }
    return nullptr;
}

ISymbol CallableRegistry::extractBaseTypeName(TypeInfo::ConstPointer type) {
    if (!type) return ISymbol();
    auto* u = type->unwrap();
    return u->genericBase.empty() ? u->name : u->genericBase;
}

TypeInfo::ConstPointer CallableRegistry::classifyAsCtor(ISymbol callableName,
                                                         const TypeInfo::Signature& sig) {
    if (sig.empty() || !sig[0]) return nullptr;
    auto ret = sig[0];
    auto unwrapped = ret->unwrap();
    if (!unwrapped || unwrapped->kind != TypeInfo::Kind::STRUCT) return nullptr;
    if (extractBaseTypeName(unwrapped) != callableName) return nullptr;
    return ret;
}

void CallableRegistry::populateCtorCachesNewForm(TypeInfo::ConstPointer structType,
                                                  CallableInfo* callable,
                                                  const TypeInfo::Signature& sig) {
    // The traits the declaration gives the type, by the one rule (TypeRegistry::constructorFacts),
    // and the lifecycle slot it fills.
    const TypeRegistry::ConstructorFacts f = types_.constructorFacts(
        structType, sig, callable && callable->deleted, callable && callable->synthesized);
    types_.addTypeFlags(structType, f.flags);
    if (f.hasSlot) structType->cacheLifecycle(f.slot, callable);
}

void CallableRegistry::noteCopyCtorSource(TypeInfo::ConstPointer structType,
                                          const CallableInfo* callable,
                                          const TypeInfo::Signature& sig) {
    if (!structType) return;
    // The copy-source half of the one rule (TypeRegistry::constructorFacts): set only for a
    // hand-written copy ctor, not a synthesized or deleted one.
    const uint64_t source = types_.bits().COPY_FROM_CONST | types_.bits().COPY_FROM_MUTABLE;
    const TypeRegistry::ConstructorFacts f = types_.constructorFacts(
        structType->unwrap(), sig, callable && callable->deleted, callable && callable->synthesized);
    if (f.flags & source) types_.addTypeFlags(structType, f.flags & source);
}

// Wires a type's user/native destructor into its lifecycle caches. Called for
// user-`destructor T` structs (from type_checker import/internal passes) AND for the
// NATIVE destructor of handle types (closure/coroutine/generator — registerHandleLifecycle),
// so `type` is NOT always a struct.
void CallableRegistry::populateDtorCaches(TypeInfo::ConstPointer type,
                                            CallableInfo* callable) {
    // borrow-trace-fn: when a type learns its user destructor, against the inference's lines
    // (managesStorage reads it), by registry.
    static const bool lifecycleTrace = !kBorrowTraceFn.asStr().empty();
    if (lifecycleTrace)
        std::fprintf(stderr, "[lifecycle] userDestructor_ of %s set (was %s) registry=%p\n", type->traceName().c_str(),
                     type->userDestructor_ ? "set" : "null", (const void*)this);
    types_.addTypeFlags(type, types_.traitBit(ISYM("HAS_DESTRUCTOR")) | types_.traitBit(ISYM("USER_DESTRUCTOR")));
    // The user-written destructor body only. The COMPLETE teardown lives in a
    // synthesized glue (destructor_) that calls this first, then drops the
    // managed fields — see registerStructLifecycle. HAS_DESTRUCTOR + userDestructor_
    // (NOT destructor_) drive isMemberwiseCopyable: a user dtor without a paired copy
    // ctor makes the type non-implicitly-copyable.
    type->cacheLifecycle(TypeInfo::LifecycleSlot::UserDestructor, callable);
    // Queue this type for compile-time zero-safe-destructor
    // validation. IRGen flushes the queue at end-of-pass.
    validationRegistry_.registerDtorType(type, types_);
    // For a struct: register the glue destructor now that the user dtor is known. The
    // struct's fields are already finalized (a `destructor T` is declared after
    // `struct T`), so registerStructLifecycle can decide glue-vs-alias. Non-structs
    // (handle types) are skipped by it (kind != STRUCT). synthesizeCtors=false: the
    // copy/move ctors are synthesized only at the post-typecheck sweep (a hand-written
    // one may still be undeclared here).
    registerStructLifecycle(type, /*synthesizeCtors=*/false);

    // Handle types (closure / coroutine / generator) are not structs, so
    // registerStructLifecycle leaves destructor_ null — which would make every DROP of
    // a handle a silent no-op and leak its heap. A handle has no managed-field glue:
    // the native dtor IS the complete teardown, so point destructor_ straight at it.
    // (userDestructor_ stays set above so isCopyable treats move-only handles as
    // non-copyable.)
    if (!type->destructor_) {
        type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, callable);
    }
}

// Glue lifecycle for the two aggregate kinds that have NO constructor form of
// their own. A struct's synthesized members carry the regular type name (`T@T*`,
// `T@T&&`) because `T(...)` is something you can write; an enum's constructors are
// `E::V(...)` and a fixed buffer has no nominal name at all, so theirs are mangled
// `__dtor_` / `__copy_` / `__move_` glue -- the same prefixes the drop-glue serve
// and local-rebuild paths already key on, where the type's KIND selects which body
// gets built.
//
// ONE function for both kinds because the three registrations differ only in the
// prefix; separate copies drift (a dtor and a copy ctor but no move).
//
// Per-MEMBER idempotency, not an early-out on `destructor_`: an early-out would
// keep the move glue from ever reaching an aggregate whose dtor was already
// registered -- an imported one, or one the finalize hook got to first.
CallableInfo* CallableRegistry::registerGlueLifecycle(TypeInfo::ConstPointer type, GlueBodies bodies) {
    auto ptrType = types_.registerPointer(type);
    bool queued = false;
    auto glueName = [&](const char* prefix) {
        return ISymbol::intern(std::string(prefix) + std::string(type->name.c_str()));
    };

    // Destructor: __dtor_<name>(T*) -> void.
    if (!type->destructor_) {
        TypeInfo::Signature sig = { types_.builtins().t_void, ptrType };
        ISymbol nameSym = glueName("__dtor_");
        CallableInfo* dtor = registerFunction(nameSym, std::move(sig), type->module, nameSym);
        types_.addTypeFlags(type, types_.traitBit(ISYM("HAS_DESTRUCTOR")));
        type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, dtor);
        queued = true;
    }

    // Copy: __copy_<name>(T* src) -> T. Gated on isCopyable, because a buffer of a
    // NONCOPYABLE element must not acquire one -- the trait it sets would satisfy
    // isCopyable's own hasCopyConstructor arm and quietly re-permit the copy the
    // author forbade, the same reason a deleted copy ctor leaves both the pointer
    // and the trait unset.
    if (!type->copyCtor && types_.isCopyable(type)) {
        TypeInfo::Signature sig = { type, ptrType };
        ISymbol nameSym = glueName("__copy_");
        CallableInfo* copyC = registerFunction(nameSym, std::move(sig), type->module, nameSym);
        types_.addTypeFlags(type, types_.traitBit(ISYM("HAS_COPY_CTOR")));
        type->cacheLifecycle(TypeInfo::LifecycleSlot::CopyCtor, copyC);
        queued = true;
    }

    // Move: __move_<name>(T&& src) -> T, a byte-steal (bulk copy + zero the source),
    // the same shape as a struct's synthesized move ctor. Deliberately NOT behind the
    // copy gate: moving is how a non-copyable owning value gets handed on, so the two
    // questions are independent. Gated on isRelocatable instead -- a PINNED type
    // cannot be byte-stolen at all.
    if (!type->moveCtor && types_.isRelocatable(type)) {
        TypeInfo::Signature sig = { type, types_.registerRvalueRef(type) };
        ISymbol nameSym = glueName("__move_");
        CallableInfo* moveC = registerFunction(nameSym, std::move(sig), type->module, nameSym);
        types_.addTypeFlags(type, types_.traitBit(ISYM("HAS_MOVE_CTOR")));
        type->cacheLifecycle(TypeInfo::LifecycleSlot::MoveCtor, moveC);
        queued = true;
    }

    if (queued && bodies == GlueBodies::Queue) pendingLifecycle_.push_back(type);
    return const_cast<CallableInfo*>(type->destructor_);
}

// A fixed buffer's lifecycle glue. Only for a buffer that needs cleanup: for a POD
// buffer a bulk copy IS the whole copy and there is nothing to destroy, so glue
// would be a call that does nothing.
CallableInfo* CallableRegistry::registerBufferLifecycle(TypeInfo::ConstPointer bufType) {
    // The buffer itself, not a `const` / `&&` wrapper of it (isBuffer sees through those):
    // lifecycle belongs to the value type, and glue minted for a wrapper is named for and
    // flagged on the wrapper -- an empty `__dtor_string<9>&&` that every importer would
    // then rebuild because the pmod carries the flags.
    if (!bufType || bufType->kind != TypeInfo::Kind::BUFFER) return nullptr;
    if (!types_.needsCleanup(bufType)) return nullptr;
    auto* elem = bufType->base;
    // No concrete element layout, no body to synthesize -- mirrors the
    // unspecialized-generic filter the enum path has.
    if (!elem || elem->hasUnresolvedTypeParams()) return nullptr;
    if (bufType->elementCount() == 0) return nullptr;
    // ON DEMAND: a buffer has no home module, so a queued body would be built by every module
    // whose registry held the type at its lifecycle sweep -- one that merely probed `string<2>`
    // while typing a literal included -- and which image carried the glue would follow compile
    // order. The body is built where an IR calls or drops
    // it: IRGen::buildLifecycleClosure, and a serve's build-on-miss.
    return registerGlueLifecycle(bufType, GlueBodies::OnDemand);
}

// Enums cannot have user-written ctors/dtors, so a needsCleanup enum gets a
// SYNTHESIZED destructor, copy constructor (if copyable) and move constructor
// (if relocatable). The destructor and copy do the tag-dispatched per-variant
// teardown/deep-copy ONCE, so every DROP and every copy site emits a single CALL
// instead of open-coding the whole tree at each site. Storing them in
// destructor_/copyCtor routes emitFieldOp/expandDrop (drop) and
// emitCopyConstruct (copy) through the normal call path. Bodies are filled in
// later by synthesizeLifecycle, which drains pendingLifecycle_ ; here we only
// forward-declare the callables.
CallableInfo* CallableRegistry::registerEnumLifecycle(TypeInfo::ConstPointer enumType) {
    // Only enums get the synthesized tag-dispatched dtor/copy. Guard so a non-enum
    // (which synthesizeLifecycle would mis-dispatch to the enum path) can never be
    // queued -- nor a `const` / `&&` wrapper of one, as for buffers above.
    if (enumType->kind != TypeInfo::Kind::ENUM) return nullptr;
    // Unions have no tag, so there's no way to know which member is live — they
    // can't be safely auto-destroyed or deep-copied. Their container owns cleanup
    // via its own user destructor (e.g. `string` for the `stringData` union). The
    // finalizeEnum hook doesn't pre-filter these, so guard here (the single choke
    // point) rather than at each caller.
    if (enumType->isUnion()) return nullptr;
    // Unspecialized generic templates (Result<string,$0> etc.) carry unbound type
    // params — there's no concrete layout to synthesize a dtor/copy body for, and
    // attempting it recurses on the $0 payload and crashes. Only the concrete
    // specializations (Result<string,int>, ...) get lifecycle fns; the template
    // itself is never dropped/copied directly. Mirrors collectInternals' filter.
    if (enumType->hasUnresolvedTypeParams()) return nullptr;
    // The `__dtor_` / `__copy_` / `__move_` glue itself is registerGlueLifecycle,
    // shared with buffers. It uses the SAME `__dtor_` prefix as struct destructors
    // (not a separate `__enum_dtor_`), so the drop-glue serve / local-rebuild paths
    // (materializeImportedFunction's glue-local fast path, buildTypeLifecycleLocally)
    // treat enum and struct destructors uniformly -- the type's KIND, not its name,
    // selects the enum-vs-struct lifecycle build.
    return registerGlueLifecycle(enumType, GlueBodies::Queue);
}

CallableInfo* CallableRegistry::registerStructLifecycle(TypeInfo::ConstPointer structType,
                                                        bool synthesizeCtors) {
    if (!structType || structType->kind != TypeInfo::Kind::STRUCT) return nullptr;
    if (structType->hasUnresolvedTypeParams()) return nullptr;
    if (!types_.needsCleanup(structType)) return nullptr;

    // Does the struct own a managed field the glue would have to drop? Union fields
    // are excluded: a union has no tag, so it can't be auto-dropped — its cleanup is
    // owned by the container's own destructor (e.g. `string`'s user dtor frees the
    // `stringData` union's heap). This keeps containers (string/Array/...) on their
    // complete hand-written dtor instead of wrapping them in a redundant glue, and
    // is purely structural (no dependency on other types' destructor_ being set yet).
    bool hasManagedField = false;
    for (auto* ft : structType->fields.types) {
        if (ft && !ft->isUnion() && types_.needsCleanup(ft)) { hasManagedField = true; break; }
    }
    auto ptrType = types_.registerPointer(structType);
    bool needsBody = false;   // did we register any callable whose body IRGen must build?

    // --- COPY + MOVE ctor synthesis (sweep-only) -----------------------------------
    // Done here, BEFORE the dtor's early returns, and only when synthesizeCtors is set
    // (the post-typecheck sweep). Both are registered as NORMAL constructors -- regular
    // type name, signatures (T,T*) and (T,T&&) -- so findConstructor resolves a
    // synthesized and a hand-written copy/move ctor identically; the `synthesized` flag
    // is the only marker, for IRGen to build the body. Gating to the sweep is REQUIRED:
    // a hand-written copy/move ctor is often declared after the struct, so at the
    // per-finalizeStruct hook !copyCtor/!moveCtor reads true even though a hand-written
    // one is coming, and -- since these carry the regular name -- we would register a
    // duplicate overload that collides with it.
    // Copy: only when memberwise-copyable (isMemberwiseCopyable). Move: always (every
    // needsCleanup struct is movable via a byte-steal).
    if (synthesizeCtors) {
        // Skip synthesis when the type ALREADY has a copy ctor. isMemberwiseCopyable, not
        // isCopyable: this is the SYNTHESIS question, and the two differ exactly on a
        // hand-written copy ctor (copyable, but must not get a synthesized one).
        //
        // THE TRAIT TERM APPLIES TO A SPECIALIZATION ONLY. Under the per-module
        // (interface-consume) compile `Array<Pt>` inherits HAS_COPY_CTOR from its template
        // (propagateTemplateFlagsToSpecializations) while its real (deep) copy ctor -- a
        // regular function owned by whichever module instantiated it -- is not yet linked
        // here and is materialized on demand at its call sites (emitFieldCopy).
        // Synthesizing a memberwise one there would shadow the real deep copy and alias
        // the heap buffer -> double free.
        //
        // A NON-GENERIC struct has no template to inherit from, so a set trait with a
        // null pointer means the OPPOSITE thing: the producer's SYNTHESIZED body did
        // not cross the module boundary (a type flag does, a per-Runtime body does
        // not). Skipping there would leave the type with no copy ctor at all -- a store
        // of an imported 8-byte struct with nothing to call.
        // Reading the POINTER alone is safe here for the same reason the sweep exists
        // at all: it runs POST-TYPECHECK, so a hand-written copy ctor has already
        // registered itself and set that pointer.
        const bool traitCouldBeInherited = !structType->genericTypeArgs.empty();
        if (!structType->copyCtor &&
            (!traitCouldBeInherited || !types_.hasCopyConstructor(structType)) &&
            types_.isMemberwiseCopyable(structType)) {
            // C++'s implicit copy constructor, `T(const T&)`. Always: whether a const value
            // may be copied at all is the checker's question (copyMayDropConst, C++'s
            // `T(T&)` member case), and answering it HERE would make the signature -- the
            // mangled name -- depend on whether the members' copy traits were known yet.
            TypeInfo::Signature copySig = {
                structType, types_.registerPointer(types_.registerConst(structType))};
            ISymbol ctorName = extractBaseTypeName(structType);
            // Mangle by (name, signature) -- e.g. `Route@Route*` -- so it matches what
            // call sites resolve and how the Function serialises/relinks across modules.
            // The bare base name would give mangledName=`Route`, which never matches the
            // `Route@Route*` a cross-module copy looks up ("body not linked").
            ISymbol copyMangled = mangleName(ctorName, copySig);
            CallableInfo* copyCtor = registerFunction(ctorName, std::move(copySig),
                                                      structType->module, copyMangled);
            copyCtor->synthesized = true;
            structType->cacheLifecycle(TypeInfo::LifecycleSlot::CopyCtor, copyCtor);
            types_.addTypeFlags(structType, types_.traitBit(ISYM("HAS_COPY_CTOR")));
            needsBody = true;
        }
        // Same asymmetry as the copy ctor above, and kept symmetric deliberately: the
        // two are synthesized side by side, so a difference between their gates is a
        // difference nobody would look for.
        if (!structType->moveCtor &&
            (!traitCouldBeInherited || !types_.hasMoveConstructor(structType))) {
            auto rvRef = types_.registerRvalueRef(structType);
            TypeInfo::Signature moveSig = { structType, rvRef };
            ISymbol ctorName = extractBaseTypeName(structType);
            // Mangle by (name, signature) -- e.g. `M@M&&` -- same reason as the copy ctor.
            ISymbol moveMangled = mangleName(ctorName, moveSig);
            CallableInfo* moveCtor = registerFunction(ctorName, std::move(moveSig),
                                                      structType->module, moveMangled);
            moveCtor->synthesized = true;
            structType->cacheLifecycle(TypeInfo::LifecycleSlot::MoveCtor, moveCtor);
            types_.addTypeFlags(structType, types_.traitBit(ISYM("HAS_MOVE_CTOR")));
            needsBody = true;
        }
    }

    // --- DESTRUCTOR glue / alias (idempotent + alias UPGRADE) -----------------------
    // dtorDone when destructor_ is already:
    //   - a real synthesized glue (destructor_ != userDestructor_), OR
    //   - the user-dtor alias (== userDestructor_) AND the struct has no managed field.
    // The remaining case -- alias but hasManagedField -- is a STALE alias set by an
    // earlier call when a field's Array<T> dtor wasn't registered yet (hasManagedField
    // read false); fall through and upgrade it to a real glue, else the field is never
    // dropped.
    bool dtorDone = structType->destructor_ &&
        (structType->destructor_ != structType->userDestructor_ || !hasManagedField);
    if (!dtorDone) {
        if (!hasManagedField) {
            // A user destructor with no managed fields is already the complete teardown
            // -- point destructor_ straight at it, no glue wrapper needed.
            if (structType->userDestructor_)
                structType->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, structType->userDestructor_);
            // else: needsCleanup but no managed fields and no user dtor -- nothing.
        } else {
            // Forward-declare the glue; IRGen::synthesizeStructDestructor fills the body
            // (CALL userDestructor_ if any, then drop managed fields LIFO). Storing it
            // in destructor_ routes every teardown site through a single CALL, and
            // HAS_DESTRUCTOR keeps hasDestructor() accurate (isMemberwiseCopyable keys on
            // userDestructor_, not the trait, so a memberwise-copyable struct stays so).
            TypeInfo::Signature sig = { types_.builtins().t_void, ptrType };
            ISymbol nameSym = ISymbol::intern("__dtor_" + std::string(structType->name.c_str()));
            CallableInfo* glue = registerFunction(nameSym, std::move(sig), structType->module, nameSym);
            structType->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, glue);
            types_.addTypeFlags(structType, types_.traitBit(ISYM("HAS_DESTRUCTOR")));
            needsBody = true;
        }
    }

    if (needsBody) {
        CTORDTOR_LOG("registerStructLifecycle queues " << structType->traceName() << " "
                     << static_cast<const void*>(structType));
        pendingLifecycle_.push_back(structType);
    }
    return structType->destructor_ ? const_cast<CallableInfo*>(structType->destructor_) : nullptr;
}

// `function T() -> T` for a struct that declares no zero-arg ctor.
//
// `T x;` is universal zero-initialization and calls nothing, while `T x = T();`
// runs the default constructor. Without this a struct that declares no
// constructor has none, so the zero value is reachable only in a declaration,
// never in expression position -- and there is no other way to say "reset this
// to zero" (you cannot re-declare a variable mid-loop).
//
// It is synthesized rather than special-cased in the checker so `T()` is an
// ordinary constructor everywhere downstream: findConstructor resolves it,
// overload resolution ranks it, and it (de)serializes across modules on the
// same path as the synthesized copy/move ctors beside it.
//
// ON DEMAND, from the single failed-resolution site, so a struct nobody
// default-constructs never grows a body in every pmod.
CallableInfo* CallableRegistry::synthesizeDefaultCtor(TypeInfo::ConstPointer structType) {
    if (!structType || structType->kind != TypeInfo::Kind::STRUCT) return nullptr;
    if (structType->hasUnresolvedTypeParams()) return nullptr;
    if (structType->defaultCtor) return const_cast<CallableInfo*>(structType->defaultCtor);
    // NEEDS_INIT is the opt-out from zero-initialization, so a zero-arg ctor
    // returning all-zero bytes is precisely the value that trait forbids. Refuse,
    // and let the caller report the original unresolved-constructor error.
    if (types_.needsInit(structType)) return nullptr;

    // Signature [T, void]: the no-parameter encoding populateCtorCachesNewForm
    // recognises as the default ctor (a bare [T] is never produced).
    TypeInfo::Signature sig = { structType, types_.builtins().t_void };
    ISymbol ctorName = extractBaseTypeName(structType);
    // Mangle by (name, signature), as the synthesized copy/move ctors do: a bare
    // base name is ambiguous across overloads and never lands in the pmod, so a
    // cross-module `T()` would hit "function body not linked".
    //
    // A SPECIALIZATION'S TYPE ARGUMENTS GO IN THE NAME TOO, as a zero-parameter
    // generic function's do (`Box$int@void`). The copy/move ctors are told apart by
    // their `T*` parameter; this one has none, so `Handle<A>()` and `Handle<B>()`
    // both mangled `Handle@void` and the second registration returned the first's
    // constructor -- its `T()` then reported "no matching constructor".
    if (!structType->genericBase.empty() && structType->genericTypeArgs.empty())
        throw std::logic_error(std::string("synthesizeDefaultCtor: specialization '") +
                               structType->name.c_str() + "' carries no type arguments");
    ISymbol mangled = mangleName(ctorName, structType->genericTypeArgs, sig);
    CallableInfo* ci = registerFunction(ctorName, std::move(sig), structType->module, mangled);
    if (!ci) return nullptr;
    ci->synthesized = true;
    structType->cacheLifecycle(TypeInfo::LifecycleSlot::DefaultCtor, ci);
    types_.addTypeFlags(structType, types_.traitBit(ISYM("HAS_DEFAULT_CTOR")));
    types_.addTypeFlags(structType, types_.traitBit(ISYM("HAS_CONSTRUCTOR")));
    pendingLifecycle_.push_back(structType);
    return ci;
}

TypeInfo::Signature CallableRegistry::destructorSignature(TypeInfo::ConstPointer t) {
    return { types_.builtins().t_void, types_.registerPointer(t) };
}

void CallableRegistry::nameSpecializationDestructors() {
    // Collect first: registering a pointer type below mutates the type map being walked.
    std::vector<TypeInfo::ConstPointer> todo;
    types_.forEachType([&](ISymbol, ISymbol, TypeInfo::ConstPointer t) {
        if (!t || t->kind != TypeInfo::Kind::STRUCT || t->genericTypeArgs.empty()) return;
        if (t->userDestructor_ || t->hasUnresolvedTypeParams()) return;
        const GenericTypeTemplate* tmpl = types_.findGenericTemplate(extractBaseTypeName(t), t->module);
        if (tmpl && !tmpl->dtorTemplates.empty()) todo.push_back(t);
    });
    for (TypeInfo::ConstPointer t : todo) {
        CTORDTOR_LOG("nameSpecializationDestructors: " << t->traceName());
        TypeInfo::Signature sig = destructorSignature(t);
        ISymbol mangled = mangleName(sym::KW_DESTRUCTOR, sig);
        CallableInfo* ci = get(mangled, t->module);
        if (!ci) ci = registerFunction(sym::KW_DESTRUCTOR, std::move(sig), t->module, mangled);
        // An instance of the template's destructor<T>, as the checker marks one it registers: a
        // served body of it is a specialization (actor code's drop takes its charging version).
        ci->instantiation = true;
        populateDtorCaches(t, ci);
    }
}

void CallableRegistry::registerAllLifecycle() {
    // needsCleanup(enum) can be false at an enum's own finalizeEnum (its payloads'
    // Array<T> specializations may not have their destructors registered yet), so
    // the per-finalize hook misses non-generic enums like NodeBody. Sweep once at
    // IRGen::generate start, when typecheck has settled every type + payload dtor,
    // so all eager emitFieldOp / emitFieldCopy / expandDrop enum sites see
    // destructor_/copyCtor. Collect first, then register : registerEnumLifecycle ->
    // registerPointer can mutate typeMap_, invalidating the forEachType iteration.
    // Also covers needsCleanup structs whose glue destructor the per-finalizeStruct
    // hook missed (e.g. a field's Array<T> specialization got its dtor registered
    // only after the struct finalized). Collect both, then register.
    std::vector<TypeInfo::ConstPointer> todoEnums;
    std::vector<TypeInfo::ConstPointer> todoStructs;
    std::vector<TypeInfo::ConstPointer> todoBuffers;
    types_.forEachType([&](ISymbol, ISymbol, TypeInfo::ConstPointer t) {
        if (!t) return;
        if (t->isEnum()) {
            // NOT gated on `!t->destructor_`: the move glue is registered
            // by the same call, and an enum that already had a dtor (imported, or
            // registered by the finalize hook) would never come back for it.
            if (!t->isUnion() && types_.needsCleanup(t))
                todoEnums.push_back(t);
        } else if (t->isBuffer() && types_.needsCleanup(t)) {
            // A buffer of managed elements: glue keeps its copy and teardown from
            // being open-coded inline at every site, fully unrolled over the elements.
            todoBuffers.push_back(t);
        } else if (t->kind == TypeInfo::Kind::STRUCT && types_.needsCleanup(t)) {
            // Collect EVERY needsCleanup struct. This sweep is the sole place the copy
            // and move ctors are synthesized (see registerStructLifecycle: they carry
            // the regular type name and must only be created once all hand-written ctors
            // are registered), so it must visit structs that already have a dtor glue
            // too -- not just those still needing dtor work. registerStructLifecycle is
            // idempotent (dtor short-circuits; copy/move guarded by !copyCtor/!moveCtor),
            // and also upgrades any stale user-dtor alias to a real glue.
            todoStructs.push_back(t);
        }
    });
    // In NAME order, not the type map's: forEachType walks an unordered_map keyed by
    // ISymbol, whose order is the interning order, and the parallel front end interns in a
    // different order each run. The registrations queue the bodies (pendingLifecycle_), so
    // that order would become the order of the synthesized functions in the IR and, through
    // the JIT's placement, their layout (program_determinism_selftest checks it).
    auto byName = [](TypeInfo::ConstPointer a, TypeInfo::ConstPointer b) {
        int m = std::strcmp(a->module.c_str(), b->module.c_str());
        return m != 0 ? m < 0 : std::strcmp(a->name.c_str(), b->name.c_str()) < 0;
    };
    std::sort(todoEnums.begin(), todoEnums.end(), byName);
    std::sort(todoBuffers.begin(), todoBuffers.end(), byName);
    std::sort(todoStructs.begin(), todoStructs.end(), byName);
    for (auto t : todoEnums) registerEnumLifecycle(t);
    for (auto t : todoBuffers) registerBufferLifecycle(t);
    for (auto t : todoStructs) {
        CTORDTOR_LOG("registerAllLifecycle struct: " << t->traceName());
        registerStructLifecycle(t, /*synthesizeCtors=*/true);
    }
}

CallableInfo* CallableRegistry::findConstructor(TypeInfo::ConstPointer structType,
                                                 const TypeInfo::Signature& extraArgTypes) const {
    return findConstructor(structType, extraArgTypes, /*exactOnly=*/false);
}

CallableInfo* CallableRegistry::findConvertingConstructor(TypeInfo::ConstPointer type,
                                                          TypeInfo::ConstPointer initType) const {
    if (!type || !initType) return nullptr;
    // Up to CONST only, never `unwrap()`: that strips `T&&` too, and a `move(y)` initializer
    // would then skip the move constructor for a copy -- a leak, and a double free.
    if (TypeRegistry::withoutConst(initType) == TypeRegistry::withoutConst(type)) return nullptr;
    return findConstructor(type, {initType});
}

CallableInfo* CallableRegistry::findConstructor(TypeInfo::ConstPointer structType,
                                                 const TypeInfo::Signature& extraArgTypes,
                                                 bool exactOnly) const {
    // Constructor form: `function T(args…) -> T`. The callable is the
    // overload of baseName(T) whose
    //   - signature[0] == T  (return type is exactly the constructed type;
    //     this filters out generic templates whose return is `T<$0>` for
    //     specializations that haven't been instantiated for our T, and
    //     same-named non-ctor functions that happen to take the same args
    //     but return something else)
    //   - signature[1..] matches extraArgTypes (the user args)
    //   - module matches structType->module (qualified-lookup convention)
    //
    // Iterate manually so a non-matching candidate doesn't stop the search
    // (findExactMatch returns the first sig-match and would short-circuit).
    //
    // A `const T` is built by T's constructor, whose return type is the unwrapped
    // T -- so the match below never succeeds on a const target. Unwrapped HERE rather
    // than by each caller: a caller that forgets would skip a conversion and borrow
    // a `char*` as a `const string`.
    if (structType) structType = structType->unwrap();
    ISymbol baseName = extractBaseTypeName(structType);
    int expectedArity = static_cast<int>(extraArgTypes.size());
    // t_void sentinel: a 1-element vector containing void means "no args"
    if (expectedArity == 1 && extraArgTypes[0] &&
        extraArgTypes[0]->name == sym::TYPE_VOID) {
        expectedArity = 0;
    }
    const auto& overloads = getOverloads(baseName);
    // An EXACT match beats one that only adds const, whatever the registration order: with
    // a type's `T(const T* src)` and its synthesized `T(T* src)`, a mutable source must get
    // the mutable one, not whichever was found first: the const one's element copies read
    // const.
    CallableInfo* addsConst = nullptr;
    // Why each of T's own constructors was passed over: a T() or T(x) the checker refuses
    // while a constructor of T exists reads as "no matching constructor" and nothing else.
    auto passedOver = [&](const CallableInfo* info, const char* why) {
        CTORDTOR_LOG("findConstructor " << structType->traceName() << "/" << expectedArity
                     << ": passed over " << info->mangledName.c_str() << " (" << why << ")");
    };
    for (CallableInfo* info : overloads) {
        if (info->signature.empty() || info->signature[0] != structType) {
            // The same NAME but another type object: a twin of T is the failure this shows.
            if (!info->signature.empty() && info->signature[0] && info->signature[0]->name == structType->name)
                passedOver(info, "returns a different type object of the same name");
            continue;
        }
        if (info->arity() != expectedArity) { passedOver(info, "arity"); continue; }
        bool argsMatch = true;
        bool exact = true;
        for (int i = 0; i < expectedArity; ++i) {
            const auto p = info->signature[i + 1];
            const auto a = extraArgTypes[i];
            if (p == a) continue;
            exact = false;
            // Adding const is as safe as an exact match, and a type-only test, so the
            // exactOnly probes may take it too (`string(const char*)` must stay the
            // converting constructor of a `char*`).
            if (a && a->addsOnlyPointeeConst(p)) continue;
            // The same one level up: a by-value `const T` parameter takes a T (the same
            // bytes; the callee only may not write them).
            if (a && p && p->isConst() && p->base == a) continue;
            // And a by-value parameter takes a `const` argument whose copy may drop the const
            // (the checker's rule, copyMayDropConst): a scalar or a pointer (const is
            // shallow), or an aggregate with no copy constructor refusing a const source. A
            // const struct's field is one: without this `fabs(t.hi)` for a `const dd t` finds
            // no dd(double), and a `const string_view` no string(string_view) the checker
            // accepted.
            if (a && p && a->isConst() && a->base == p && types_.copyMayDropConst(p)) continue;
            // A buffer of `const T` takes a buffer of T: adding const to the elements, the
            // same bytes (`Array(const T<N> buf)` from a mutable `T<N>` literal).
            if (a && a->addsOnlyElementConst(p)) continue;
            argsMatch = false;
            break;
        }
        if (!argsMatch) { passedOver(info, "argument types"); continue; }
        if (!structType->module.empty() && info->module != structType->module) {
            passedOver(info, "module");
            continue;
        }
        if (exact) return info;
        if (!addsConst) addsConst = info;
    }
    if (addsConst) return addsConst;
    CTORDTOR_LOG("findConstructor " << structType->traceName() << "/" << expectedArity << ": no exact match among "
                 << overloads.size() << " overloads named '" << baseName.c_str() << "'");
    // EXACT arg match failed. For a NON-generic type, fall back to
    // conversion-aware scoring so a constructor call honours the same implicit
    // conversions a normal call does — notably a u8* arg binding a char* param
    // (u8* is the void*-equivalent; compatibility() costs it 3, not -1).
    // Generic specializations are intentionally left to the caller's
    // trySpecializeGeneric path, which already does compatibility-aware
    // resolution; only matching against already-registered overloads here.
    // Without this, e.g. `string(begin(bytes), n)` — (u8*, size_t) — could not
    // bind `string(char*, size_t)`.
    // A pointer's pointee as written (const kept): `const u8*` is still the untyped pointer.
    auto pointeeOf = [](TypeInfo::ConstPointer t) -> TypeInfo::ConstPointer {
        return t && t->isPointer() ? t->unwrap()->base : nullptr;
    };
    auto genericPtr = [&](TypeInfo::ConstPointer t) -> bool {
        TypeInfo::ConstPointer b = pointeeOf(t);
        return b && (b->unwrap()->name == sym::TYPE_U8 || b->unwrap()->name == sym::TYPE_VOID);
    };
    // The bridge may add pointee const, never drop it (a `const T*` into a `u8*` would let the
    // constructor write what the caller may only read).
    auto keepsConst = [&](TypeInfo::ConstPointer a, TypeInfo::ConstPointer p) -> bool {
        TypeInfo::ConstPointer ab = pointeeOf(a);
        TypeInfo::ConstPointer pb = pointeeOf(p);
        return !(ab && ab->isConst()) || (pb && pb->isConst());
    };
    // exactOnly : bridge check probes stop here. Only exact
    // matches count ; falling through to any conversion-aware fallback
    // would recurse back into this fallback and copy-ctor loops (T(T),
    // etc.) would blow the stack.
    if (exactOnly) return nullptr;

    bool isGeneric = !structType->genericTypeArgs.empty() || baseName != structType->name;
    if (!isGeneric) {
        CallableInfo* best = nullptr;
        int bestBridges = INT_MAX;
        for (CallableInfo* info : overloads) {
            if (info->signature.empty() || info->signature[0] != structType) continue;
            if (info->arity() != expectedArity) continue;
            if (!structType->module.empty() && info->module != structType->module) continue;
            int bridges = 0; bool ok = true;
            for (int i = 0; i < expectedArity; ++i) {
                auto a = extraArgTypes[i];
                auto p = info->signature[i + 1];
                if (a == p) continue;                                   // exact arg
                // Auto-deref: a T* arg binds a T value param. This is the one
                // narrow conversion a normal call already permits but exact-match
                // misses -- it bites a container-for loop binding (element*) fed
                // straight into a converting ctor, e.g. `for sv[] : x { string(x) }`.
                // A pure dereference: no converting-ctor recursion (unlike routing
                // through compatibility()), no numeric/coercion broadening (which
                // can mis-pick an enum-variant ctor). The exact loop above already
                // ran, so a real T*-param ctor wins over this.
                // Never into a `T&&`: a move takes `move()` or a temporary, and
                // `pointsTo` unwraps the `&&`, so a `const T*` copy source would match
                // the MOVE constructor and empty a const borrowed parameter's caller.
                if (a && p && a->isPointer() && !p->isRvalueRef() &&
                    (a->base == p || a->pointsTo(p))) {
                    ++bridges;
                    continue;
                }
                if (a && p && a->isPointer() && p->isPointer() &&
                    (genericPtr(a) || genericPtr(p)) && keepsConst(a, p)) { ++bridges; continue; }  // u8*/void* <-> T*
                // const-qualifier bridge: a `T*` arg binds a `const T*` param --
                // pointees identical modulo const. ADDING const only: a `const T*`
                // never binds a `T*` parameter, the copy constructor's source
                // included: a `T(T* src)` body is checked as free to
                // write through `src` and keep its pointers, so a const source copies
                // only through `T(const T* src)` (C++ refuses `T(T&)` a const source
                // the same way; TypeRegistry::copyMayDropConst). Pure type comparison --
                // no recursion, no coercion broadening.
                if (a && p && a->isPointer() && p->isPointer() &&
                    a->pointee() == p->pointee() &&
                    (!a->base->isConst() || p->base->isConst())) {
                    ++bridges;
                    continue;
                }
                // Integer-widening bridge: a narrower integer arg (incl. an
                // `int` literal) binds a wider integer param -- int -> size_t,
                // i32 -> i64, u8 -> u32, etc. This is the implicit widening a
                // normal call already permits (compatibility() costs it), but
                // exact-match and the pointer/ctor bridges above miss it, so
                // e.g. `string(ptr, 1)` -- (char*, int) -- could not bind
                // `string(char*, size_t)`. Same-family, non-narrowing only
                // (from->size <= to->size), and -- unlike routing through
                // compatibility() -- no recursion / ctor lookup, so it can't
                // over-broaden or loop.
                if (a && p && types_.isIntegral(a) && types_.isIntegral(p) &&
                    a->size <= p->size) { ++bridges; continue; }
                // Converting-constructor bridge : `a` reaches
                // `p` via a T(actual)-shape constructor on `p`. Uses
                // `TypeRegistry::compatibilityBase` for the recursion-
                // safe part, then attempts a direct `findConstructor(p,
                // {a})` for the ctor lift itself. Bounded recursion :
                // each bridge attempt operates on a strictly smaller
                // arg/param pair (the outer overload set was already
                // decided ; the inner findConstructor iterates a
                // different overload set on `p`'s base name). Cost 5,
                // matching `compatibility()`'s converting-ctor cost.
                //
                // Enables `ProfileZone("hello")` -- STRING_LITERAL char*
                // arg binds `string` param via string(char*) -- and every
                // `func("literal")` pattern where the callee wraps a
                // primitive in a struct with a converting ctor. (The
                // enum-variant mis-pick is a separate narrowing rule for
                // enum ctors, not this one.)
                // Guards :
                //   - `p` isn't pointer / rvalue-ref (converting ctors
                //     live on struct-shaped value types) -- also
                //     protects `findConstructor(T*, ...)` from being
                //     called with a pointer-typed receiver.
                //   - `a != structType` : reject a T -> U -> T roundtrip
                //     where the arg is already the outer target. That
                //     pattern is the user asking "make a T from
                //     another T" -- which should route through the
                //     explicit copy / move ctor path (`string(&s)` /
                //     `move(s)`), NOT via a random intermediate `U`.
                //     Without this : `string(s)` where s is `string`
                //     silently matches `string(string_view)` via the
                //     `string_view(string)` inner exact match --
                //     defeats overload resolution's error diagnostic.
                //     Two-hop conversions FROM a different arg type
                //     (`string_view -> string` via `string(string_view)`
                //     when the arg is already `string_view` -- no
                //     bridge needed at all, that's an exact match)
                //     stay unaffected.
                //   - Cost 5 matches `TypeRegistry::compatibility()`'s
                //     converting-ctor branch (type_registry.cpp).
                if (a && p && a != structType &&
                    !p->isPointer() && !p->isRvalueRef() &&
                    types_.hasConstructor(p) &&
                    findConstructor(p, {a}, /*exactOnly=*/true)) {
                    bridges += 5; continue;
                }
                ok = false; break;
            }
            if (ok && bridges > 0 && bridges < bestBridges) { bestBridges = bridges; best = info; }
        }
        if (best) return best;
    }
    return nullptr;
}

void CallableRegistry::initBuiltinOperators() {
    const auto& b = types_.builtins();

    // Helper: all signed integer types
    std::vector<TypeInfo::ConstPointer> signedInts = {
        b.t_i8, b.t_i16, b.t_i32, b.t_i64,
        b.t_char, b.t_short, b.t_int, b.t_long, b.t_longlong
    };

    // Helper: all unsigned integer types
    std::vector<TypeInfo::ConstPointer> unsignedInts = {
        b.t_u8, b.t_u16, b.t_u32, b.t_u64,
        b.t_uchar, b.t_ushort, b.t_uint, b.t_ulong, b.t_ulonglong,
        b.t_size_t
    };

    // Helper: all integer types
    std::vector<TypeInfo::ConstPointer> allInts;
    allInts.insert(allInts.end(), signedInts.begin(), signedInts.end());
    allInts.insert(allInts.end(), unsignedInts.begin(), unsignedInts.end());

    // Helper: all floating point types
    std::vector<TypeInfo::ConstPointer> floats = {
        b.t_f32, b.t_f64, b.t_float, b.t_double
    };

    // Helper: all numeric types (int + float)
    std::vector<TypeInfo::ConstPointer> allNums;
    allNums.insert(allNums.end(), allInts.begin(), allInts.end());
    allNums.insert(allNums.end(), floats.begin(), floats.end());

    // =========================================================================
    // Operators for all numeric types (integers + floats)
    // =========================================================================
    for (auto t : allNums) {
        // Binary arithmetic
        registerBuiltinOp(sym::OP_PLUS, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_MINUS, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_STAR, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_SLASH, Fixity::INFIX, {t, t, t});

        // Comparison
        registerBuiltinOp(sym::OP_EQ, Fixity::INFIX, {b.t_bool, t, t});
        registerBuiltinOp(sym::OP_NE, Fixity::INFIX, {b.t_bool, t, t});
        registerBuiltinOp(sym::OP_LT, Fixity::INFIX, {b.t_bool, t, t});
        registerBuiltinOp(sym::OP_LE, Fixity::INFIX, {b.t_bool, t, t});
        registerBuiltinOp(sym::OP_GT, Fixity::INFIX, {b.t_bool, t, t});
        registerBuiltinOp(sym::OP_GE, Fixity::INFIX, {b.t_bool, t, t});

        // Unary
        registerBuiltinOp(sym::OP_MINUS, Fixity::PREFIX, {t, t});
        // Note: unary + is a no-op, handled specially in type checker (returns operand type unchanged)

        // Assignment
        registerBuiltinOp(sym::OP_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_PLUS_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_MINUS_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_STAR_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_SLASH_ASSIGN, Fixity::INFIX, {t, t, t});
    }

    // =========================================================================
    // Operators for integer types only
    // =========================================================================
    for (auto t : allInts) {
        // Modulo
        registerBuiltinOp(sym::OP_PERCENT, Fixity::INFIX, {t, t, t});

        // Bitwise binary (shift amount is always int)
        registerBuiltinOp(sym::OP_LSHIFT, Fixity::INFIX, {t, t, b.t_int});
        registerBuiltinOp(sym::OP_RSHIFT, Fixity::INFIX, {t, t, b.t_int});
        registerBuiltinOp(sym::OP_AMPERSAND, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_PIPE, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_CARET, Fixity::INFIX, {t, t, t});

        // Bitwise unary
        registerBuiltinOp(sym::OP_TILDE, Fixity::PREFIX, {t, t});

        // Integer compound assignment
        registerBuiltinOp(sym::OP_PERCENT_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_AND_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_OR_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_XOR_ASSIGN, Fixity::INFIX, {t, t, t});
        registerBuiltinOp(sym::OP_LSHIFT_ASSIGN, Fixity::INFIX, {t, t, b.t_int});
        registerBuiltinOp(sym::OP_RSHIFT_ASSIGN, Fixity::INFIX, {t, t, b.t_int});

        // Increment/decrement
        registerBuiltinOp(sym::OP_PLUSPLUS, Fixity::PREFIX, {t, t});
        registerBuiltinOp(sym::OP_MINUSMINUS, Fixity::PREFIX, {t, t});
        registerBuiltinOp(sym::OP_PLUSPLUS, Fixity::POSTFIX, {t, t});
        registerBuiltinOp(sym::OP_MINUSMINUS, Fixity::POSTFIX, {t, t});
    }

    // =========================================================================
    // Bool operators
    // =========================================================================
    registerBuiltinOp(sym::OP_EQ, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_NE, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_LT, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_LE, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_GT, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_GE, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_ASSIGN, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_AND, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_OR, Fixity::INFIX, {b.t_bool, b.t_bool, b.t_bool});
    registerBuiltinOp(sym::OP_NOT, Fixity::PREFIX, {b.t_bool, b.t_bool});

    // Register operators for built-in pointer types (created before CallableRegistry).
    // Always eagerly: u8* is the void*-equivalent every T* converts to, so its operators
    // are candidates for pointer types that are not the lookup's argument types.
    ensureDerivedOps(b.t_byte_ptr);
}

void CallableRegistry::registerPointerOperators(TypeInfo::ConstPointer ptrType) {
    if (!ptrType || ptrType->kind != TypeInfo::Kind::POINTER) return;
    const size_t firstNew = allCallables_.size();

    const auto& b = types_.builtins();
    auto elemType = ptrType->base;

    // Owned by the pointer type's module (its base's): `Shape*` from two modules mangles
    // the same, and must not share one BUILTIN entry.
    auto op = [&](ISymbol lexeme, Fixity fixity, TypeInfo::Signature sig) {
        registerBuiltinOpIn(ptrType->module, lexeme, fixity, std::move(sig));
    };

    // Pointer arithmetic: +@ and -@. The offset is i64 (C's ptrdiff_t): integer widening is
    // size-only, so every integer type reaches it -- a narrow one extended by its own
    // signedness, a 64-bit unsigned one as the same bits, which is the same address mod
    // 2^64. A second, size_t overload would tie with this one for every int offset.
    op(sym::OP_PLUS_AT, Fixity::INFIX, {ptrType, ptrType, b.t_i64});
    op(sym::OP_MINUS_AT, Fixity::INFIX, {ptrType, ptrType, b.t_i64});

    // Pointer difference: ptr -@ ptr = an element count, i64 like the offset.
    op(sym::OP_MINUS_AT, Fixity::INFIX, {b.t_i64, ptrType, ptrType});

    // Pointer comparison
    op(sym::OP_EQ_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});
    op(sym::OP_NE_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});
    op(sym::OP_LT_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});
    op(sym::OP_LE_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});
    op(sym::OP_GT_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});
    op(sym::OP_GE_AT, Fixity::INFIX, {b.t_bool, ptrType, ptrType});

    // Pointer compound assignment
    op(sym::OP_PLUS_ASSIGN_AT, Fixity::INFIX, {ptrType, ptrType, b.t_i64});
    op(sym::OP_MINUS_ASSIGN_AT, Fixity::INFIX, {ptrType, ptrType, b.t_i64});

    // Pointer increment/decrement (prefix)
    op(sym::OP_PLUSPLUS_AT, Fixity::PREFIX, {ptrType, ptrType});
    op(sym::OP_MINUSMINUS_AT, Fixity::PREFIX, {ptrType, ptrType});

    // Pointer increment/decrement (postfix)
    op(sym::OP_AT_PLUSPLUS, Fixity::POSTFIX, {ptrType, ptrType});
    op(sym::OP_AT_MINUSMINUS, Fixity::POSTFIX, {ptrType, ptrType});

    // Pointer assignment (=@ assigns pointers without auto-deref)
    op(sym::OP_ASSIGN_AT, Fixity::INFIX, {ptrType, ptrType, ptrType});

    // Dereference: *ptr returns the element type
    op(sym::OP_STAR, Fixity::PREFIX, {elemType, ptrType});

    // Note: Address-of (&) is handled specially by the type checker since it
    // creates a new pointer type from any lvalue.

    recordDerivedOps(firstNew, ptrType, DerivedOpKind::POINTER_OP);
}

void CallableRegistry::derivedTypeRegistered(TypeInfo::ConstPointer type) {
    // c_callback is an ordinary FUNCTION, reached through lookups that do not carry argument
    // types (the callee-name check, overloaded-name arguments), so it cannot wait for one.
    registerFunctionPtrCallback(type);
    static const bool eager = kDerivedOpEager.asBool();
    if (eager) ensureDerivedOps(type);
}

void CallableRegistry::ensureDerivedOps(TypeInfo::ConstPointer type) {
    if (!type) return;
    type = type->unwrap();   // a top-level const names the same pointer type's operators
    if (type->kind != TypeInfo::Kind::POINTER && type->kind != TypeInfo::Kind::FUNCTION_PTR) return;
    if (!derivedOpsRegistered_.insert(type).second) return;
    if (type->kind == TypeInfo::Kind::POINTER) registerPointerOperators(type);
    else registerFunctionPtrEqualityOps(type);
}

void CallableRegistry::registerFunctionPtrEqualityOps(TypeInfo::ConstPointer fnPtrType) {
    if (!fnPtrType || fnPtrType->kind != TypeInfo::Kind::FUNCTION_PTR) return;
    const size_t firstNew = allCallables_.size();
    const auto& b = types_.builtins();
    // Only equality and inequality. No ordering (sorting function
    // pointers is meaningless), no arithmetic (you don't increment a
    // function pointer the way you do a buffer pointer).
    registerBuiltinOp(sym::OP_EQ_AT, Fixity::INFIX, {b.t_bool, fnPtrType, fnPtrType});
    registerBuiltinOp(sym::OP_NE_AT, Fixity::INFIX, {b.t_bool, fnPtrType, fnPtrType});
    recordDerivedOps(firstNew, fnPtrType, DerivedOpKind::FNPTR_OP);
}

void CallableRegistry::registerFunctionPtrCallback(TypeInfo::ConstPointer fnPtrType) {
    if (!fnPtrType || fnPtrType->kind != TypeInfo::Kind::FUNCTION_PTR) return;
    const auto& b = types_.builtins();
    // c_callback(f) -> u8* : the address a C API can call to reach `f`.
    // Registered per function_ptr type, here,
    // for the same reason ==@ is -- it takes THAT type, and the alternative is a
    // type-checker special case for a function that is otherwise ordinary.
    //
    // The reverse of the `F(addr)` cast, and deliberately not spelled as one:
    // address -> callable is cheap (a record), callable -> address is not (it
    // needs bytes that follow the C ABI), and spelling them the same way would
    // hide that.
    ISymbol ccName = ISYM("c_callback");
    TypeInfo::Signature ccSig{b.t_byte_ptr, fnPtrType};
    // BUILTIN: a function_ptr type's name is already module-qualified per field.
    ISymbol ccMangled = mangleName(ccName, ccSig);
    registerIntrinsicIn(sym::BUILTIN, ccName, ccMangled, std::move(ccSig), CallableInfo::ImplKind::NATIVE,
                        nullptr, reinterpret_cast<void*>(&phorm_c_callback));
}

void CallableRegistry::updateTypeTraits(const CallableInfo* info) {
    if (!info) return;

    // Every registered operator derives its type's traits, built-in or user-defined
    // alike: a plain enum's inline-lowered comparisons make it ORDERED and EQUATABLE
    // exactly as a struct's `operator <` / `operator ==` do. (The primitives' traits are
    // also asserted in TypeRegistry, so re-deriving them here changes nothing.)

    const auto& sig = info->signature;
    if (sig.size() < 2) return;

    auto returnType = sig[0];
    auto boolType = types_.builtins().t_bool;
    // A by-value parameter's own `const` is not part of the type the trait is about: `==` on
    // `const string` makes `string` equatable. Read exactly, `hash(const string)` would leave
    // `string` un-HASHABLE and `umap<string, V>` refuse its key.
    auto operand = [](TypeInfo::ConstPointer t) { return t ? t->unwrap() : nullptr; };

    // Check for operator < (ordering)
    // signature: [bool, T, T]
    if (info->isOperator() && info->name == sym::OP_LT && info->fixity == Fixity::INFIX) {
        if (returnType == boolType && sig.size() == 3 && sig[1] && sig[2] &&
            operand(sig[1]) == operand(sig[2])) {
            auto operandType = operand(sig[1]);
            // No kind gate, for the reason the == arm gives: a registered `operator <`
            // makes ANY type ordered.
            types_.addTypeFlags(operandType, types_.traitBit(ISYM("ORDERED")));
        }
    }

    // Check for operator == (equality)
    // signature: [bool, T, T] where T is a struct type
    if (info->isOperator() && info->name == sym::OP_EQ && info->fixity == Fixity::INFIX) {
        if (returnType == boolType && sig.size() == 3 && sig[1] && sig[2] &&
            operand(sig[1]) == operand(sig[2])) {
            auto operandType = operand(sig[1]);
            // No kind gate: a registered `operator ==` makes ANY type equatable.
            {
                types_.addTypeFlags(operandType, types_.traitBit(ISYM("EQUATABLE")));
                // If hash is also defined, mark as HASHABLE
                const auto& hashOverloads = getOverloads(sym::ID_HASH);
                for (auto* h : hashOverloads) {
                    // hash must return 8-byte integral and take single arg of this type
                    if (h->arity() == 1 && operand(h->signature[1]) == operandType &&
                        h->signature[0] && types_.isIntegral(h->signature[0]) && h->signature[0]->size == 8) {
                        types_.addTypeFlags(operandType, types_.traitBit(ISYM("HASHABLE")));
                        break;
                    }
                }
            }
        }
    }

    // Check for hash function
    // signature: [size_t (8-byte integral), T] where T is a struct type
    if (!info->isOperator() && info->name == sym::ID_HASH) {
        if (returnType && types_.isIntegral(returnType) && returnType->size == 8 &&
            sig.size() == 2 && sig[1]) {
            auto argType = operand(sig[1]);
            // No kind gate: HASHABLE means "a hash(T) exists", which is as true
            // of u64 as of a struct. Primitives reach here: hash() is an ordinary
            // function in the `hash` module.
            // If == is also defined, mark as HASHABLE
            if (types_.isEquatable(argType)) {
                types_.addTypeFlags(argType, types_.traitBit(ISYM("HASHABLE")));
            }
        }
    }

    // --- Iterator protocol: begin(Container) -> Iter ---
    if (!info->isOperator() && info->name == sym::ID_BEGIN && sig.size() == 2 && sig[1]) {
        checkIterableProtocol(containerReceiver(sig[1]), returnType);
    }

    // --- Iterator protocol: end(Container) -> Iter ---
    if (!info->isOperator() && info->name == sym::ID_END && sig.size() == 2 && sig[1]) {
        checkIterableProtocol(containerReceiver(sig[1]), returnType);
    }

    // --- Iterator protocol: advance(Iter*) -> void, operator !=(Iter, Iter) -> bool ---
    // Either can be the last of the protocol to register, so each rechecks the containers.
    if (!info->isOperator() && info->name == sym::ID_ADVANCE && sig.size() == 2 && sig[1]) {
        auto paramType = sig[1];
        if (paramType->isPointer() && paramType->base) {
            recheckContainersIteratingWith(paramType->base);
        }
    }
    if (info->isOperator() && info->name == sym::OP_NE && info->fixity == Fixity::INFIX &&
        sig.size() == 3 && sig[1]) {
        recheckContainersIteratingWith(iteratorParam(sig[1]));
    }

    // --- Key-value protocol: key(Iter) or value(Iter) ---
    if (!info->isOperator() && (info->name == sym::ID_KEY || info->name == sym::ID_VALUE) &&
        sig.size() == 2 && sig[1]) {
        checkKeyValueProtocol(iteratorParam(sig[1]));
    }

    // --- Elem protocol: elem(Iter) ---
    if (!info->isOperator() && info->name == sym::ID_ELEM && sig.size() == 2 && sig[1]) {
        checkElemProtocol(iteratorParam(sig[1]));
    }
}

TypeInfo::ConstPointer CallableRegistry::iteratorParam(TypeInfo::ConstPointer param) const {
    if (!param) return nullptr;
    if (param->isPointer() && param->base) return param->base->unwrap();
    return param->unwrap();
}

TypeInfo::ConstPointer CallableRegistry::containerReceiver(TypeInfo::ConstPointer param) const {
    if (param && param->isPointer() && param->base) return param->base;
    return param;
}

void CallableRegistry::recheckContainersIteratingWith(TypeInfo::ConstPointer iterType) {
    if (!iterType) return;
    for (auto* b : getOverloads(sym::ID_BEGIN)) {
        if (b->returnType() == iterType && b->arity() == 1 && b->signature[1]) {
            checkIterableProtocol(containerReceiver(b->signature[1]), iterType);
        }
    }
}

void CallableRegistry::checkIterableProtocol(
    TypeInfo::ConstPointer containerType, TypeInfo::ConstPointer iterType) {
    if (!containerType || !iterType) return;

    bool hasBegin = false, hasEnd = false;
    const auto& beginOverloads = getOverloads(sym::ID_BEGIN);
    for (auto* b : beginOverloads) {
        CALLABLES_LOG("  checkIterableProtocol: begin overload sig[1]='" << (b->signature.size() > 1 && b->signature[1] ? b->signature[1]->name.c_str() : "null")
                      << "' container='" << containerType->name.c_str() << "' match=" << (b->arity() == 1 && containerReceiver(b->signature[1]) == containerType && b->returnType() == iterType));
        if (b->arity() == 1 && containerReceiver(b->signature[1]) == containerType && b->returnType() == iterType) {
            hasBegin = true; break;
        }
    }
    for (auto* e : getOverloads(sym::ID_END)) {
        if (e->arity() == 1 && containerReceiver(e->signature[1]) == containerType && e->returnType() == iterType) {
            hasEnd = true; break;
        }
    }
    CALLABLES_LOG("  checkIterableProtocol: container='" << containerType->name.c_str()
                  << "' iter='" << iterType->name.c_str()
                  << "' hasBegin=" << hasBegin << " hasEnd=" << hasEnd
                  << " beginOverloads=" << beginOverloads.size());
    if (!hasBegin || !hasEnd) return;

    // For pointer iterators (e.g. Array<T> -> T*): advance and !=@ are built-in
    if (iterType->isPointer()) {
        // For type parameter pointers (e.g. $0*), !=@ will be available for any
        // concrete pointer type, so skip the check for generic templates.
        if (!iterType->base || iterType->base->kind != TypeInfo::Kind::TYPE_PARAM) {
            // Verify !=@ (pointer comparison) exists for this pointer type
            bool hasNeqAt = false;
            for (auto* op : getOverloads(sym::OP_NE_AT)) {
                if (op->arity() == 2 && op->signature[1] == iterType && op->signature[2] == iterType) {
                    hasNeqAt = true; break;
                }
            }
            if (!hasNeqAt) return;
        }

        CALLABLES_LOG("  -> ITERABLE set (pointer iter) on '" << containerType->name.c_str()
                      << "' flags_before=0x" << std::hex << containerType->flags << std::dec);
        types_.addTypeFlags(containerType, types_.traitBit(ISYM("ITERABLE")));
        containerType->iteratorType = iterType;
        types_.propagateTemplateIteratorTypeToSpecializations(containerType, iterType);
        CALLABLES_LOG("  -> flags_after=0x" << std::hex << containerType->flags << std::dec);
        return;
    }

    // For struct iterators: require advance(Iter*) and operator !=(Iter, Iter), the latter
    // by value or by pointer (omap's takes `const OMapIter*`: no copy of a large cursor).
    if (iterType->kind == TypeInfo::Kind::STRUCT) {
        auto iterPtrType = types_.registerPointer(iterType);
        bool hasAdvance = false;
        const auto& advOverloads = getOverloads(sym::ID_ADVANCE);
        CALLABLES_LOG("  checkIterableProtocol: struct iter='" << iterType->name.c_str()
                      << "' iterPtrType='" << iterPtrType->name.c_str()
                      << "' advanceOverloads=" << advOverloads.size());
        for (auto* a : advOverloads) {
            CALLABLES_LOG("    advance overload sig[1]='" << (a->signature.size() > 1 && a->signature[1] ? a->signature[1]->name.c_str() : "null")
                          << "' ptr=" << (const void*)a->signature[1] << " expected=" << (const void*)iterPtrType
                          << " match=" << (a->arity() == 1 && a->signature[1] == iterPtrType));
            if (a->arity() == 1 && a->signature[1] == iterPtrType) {
                hasAdvance = true; break;
            }
        }
        if (!hasAdvance) return;

        bool hasNeq = false;
        for (auto* op : getOverloads(sym::OP_NE)) {
            if (op->arity() == 2 && iteratorParam(op->signature[1]) == iterType &&
                iteratorParam(op->signature[2]) == iterType) {
                hasNeq = true; break;
            }
        }
        if (!hasNeq) return;

        CALLABLES_LOG("  -> ITERABLE set on '" << containerType->name.c_str() << "'");
        types_.addTypeFlags(containerType, types_.traitBit(ISYM("ITERABLE")));
        containerType->iteratorType = iterType;
        types_.propagateTemplateIteratorTypeToSpecializations(containerType, iterType);
        // The accessors may have registered first, when the container was not yet iterable.
        checkKeyValueProtocol(iterType);
        checkElemProtocol(iterType);
    }
}

bool CallableRegistry::hasIteratorAccessor(ISymbol name, TypeInfo::ConstPointer iterType) {
    for (auto* f : getOverloads(name)) {
        if (f->arity() == 1 && iteratorParam(f->signature[1]) == iterType) return true;
    }
    return false;
}

void CallableRegistry::flagContainersIteratingWith(TypeInfo::ConstPointer iterType,
                                                   const char* trait) {
    // Find the container type(s) whose iteratorType matches this iter
    // and set the trait on them
    for (auto& [name, infos] : byName_) {
        if (name != sym::ID_BEGIN) continue;
        for (auto* b : infos) {
            if (b->arity() == 1 && b->returnType() == iterType && b->signature[1]) {
                auto containerType = b->signature[1];
                if (types_.isIterable(containerType)) {
                    types_.addTypeFlags(containerType, types_.traitBit(ISymbol::intern(trait)));
                    CALLABLES_LOG("  -> " << trait << " set on '" << containerType->name.c_str() << "'");
                }
            }
        }
        break;
    }
}

void CallableRegistry::checkKeyValueProtocol(TypeInfo::ConstPointer iterType) {
    if (!iterType || iterType->kind != TypeInfo::Kind::STRUCT) return;

    // Check if key(Iter) and value(Iter) overloads exist for this iterator type
    if (!hasIteratorAccessor(sym::ID_KEY, iterType)) return;
    if (!hasIteratorAccessor(sym::ID_VALUE, iterType)) return;
    flagContainersIteratingWith(iterType, "KEY_VALUE");
}

void CallableRegistry::checkElemProtocol(TypeInfo::ConstPointer iterType) {
    if (!iterType || iterType->kind != TypeInfo::Kind::STRUCT) return;

    // Check if elem(Iter) overload exists for this iterator type
    if (!hasIteratorAccessor(sym::ID_ELEM, iterType)) return;
    flagContainersIteratingWith(iterType, "SET_LIKE");
}

// ============================================================================
// Intrinsic Registration Helpers
// ============================================================================

void CallableRegistry::registerBufferIntrinsics(TypeInfo::ConstPointer type, TypeInfo::ConstPointer elemType) {
    if (!type) return;

    const auto& b = types_.builtins();
    auto elemPtr = types_.registerPointer(elemType);

    auto reg = [&](ISymbol name, TypeInfo::Signature sig, IntrinsicHandler handler) -> CallableInfo* {
        ISymbol mangledName = mangleName(name, sig);
        return registerIntrinsicIn(type->module, name, mangledName, std::move(sig),
                                   CallableInfo::ImplKind::INTRINSIC, handler, nullptr);
    };

    // Buffer intrinsics — all lowered directly by IRGen (no interpreter handler
    // needed). Registration is required so overload resolution finds them.
    reg(ISYM("len"),      {b.t_size_t, type},            nullptr);
    reg(ISYM("empty"),    {b.t_bool, type},               nullptr);
    reg(ISYM("begin"),    {elemPtr, type},                 nullptr);
    reg(ISYM("end"),      {elemPtr, type},                 nullptr);
    reg(ISYM("back"),     {elemPtr, type},                 nullptr);
    reg(ISYM("find"),     {b.t_size_t, type, elemType},    nullptr);
    reg(ISYM("contains"), {b.t_bool, type, elemType},      nullptr);
}

void CallableRegistry::registerEnumIntrinsics(TypeInfo::ConstPointer enumType) {
    if (!enumType || !enumType->isEnum()) return;
    if (enumType->isUnion()) return;  // No intrinsics for unions (no tag)

    const auto& b = types_.builtins();

    // Register __enum_tag_check(EnumType, string) -> bool
    // This is lowered directly by IRGen's genEnumTagCheck, so handler is nullptr
    auto reg = [&](ISymbol name, TypeInfo::Signature sig) {
        ISymbol mangledName = mangleName(name, sig);
        registerIntrinsicIn(enumType->module, name, mangledName, std::move(sig),
                            CallableInfo::ImplKind::INTRINSIC, nullptr, nullptr);   // lowered by IRGen
    };

    reg(ISYM("__enum_tag_check"), {b.t_bool, enumType, b.t_char_ptr});

    // A PLAIN enum (no payload) compares by its tag, all six operators: its variants'
    // order is their declaration order, which already fixes the tag values, so ordering
    // exposes an order the enum has rather than inventing one. Registered like any
    // operator on a module's type -- in the enum's module, through the one finalize path,
    // so the enum is ORDERED and EQUATABLE because it HAS these operators -- and lowered
    // inline (IR_OP) as a compare of the tag. A payload enum has none: comparing one
    // needs a user-defined operator.
    if (!enumType->hasPayload()) {
        for (ISymbol op : {sym::OP_EQ, sym::OP_NE, sym::OP_LT, sym::OP_LE, sym::OP_GT, sym::OP_GE})
            registerBuiltinOpIn(enumType->module, op, Fixity::INFIX, {b.t_bool, enumType, enumType});
    }
}

CallableInfo* CallableRegistry::regStandaloneIntrinsic(ISymbol name, TypeInfo::Signature sig,
                                                       IntrinsicHandler handler) {
    ISymbol mangledName = mangleName(name, sig);
    return registerIntrinsicIn(sym::BUILTIN, name, mangledName, std::move(sig),
                               CallableInfo::ImplKind::INTRINSIC, handler, nullptr);
}

// The groups run in this order, which is the funcId order: funcIds are handed out as each
// intrinsic is finalized.
void CallableRegistry::registerStandaloneIntrinsics() {
    registerIoIntrinsics();
    registerMemoryIntrinsics();
    registerHostIntrinsics();
    registerCompilerIntrinsics();
    registerFileAndNetIntrinsics();
    registerRuntimeInternals();
    registerMacroIntrinsics();
}

void CallableRegistry::registerIoIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // I/O. They only READ the text, so they take `const char*`: a mutable `char*` still
    // binds (adding const is implicit), and a `const char*` -- `data()` of a const string --
    // binds directly instead of converting back into a `string`, which would make
    // `print(const string)` call itself.
    reg(ISYM("print"), {b.t_void, b.t_const_char_ptr}, &Interpreter::intrinsic_print);
    reg(ISYM("print"), {b.t_void, b.t_const_char_ptr, b.t_const_char_ptr}, &Interpreter::intrinsic_print);
    // eprint: same as print but writes to stderr instead of stdout.
    // Use this when stdout is reserved for a protocol stream (LSP
    // framing over stdio, etc.) and you still want diagnostic output.
    reg(ISYM("eprint"), {b.t_void, b.t_const_char_ptr}, &Interpreter::intrinsic_eprint);
    // panic: unrecoverable program error. Prints to stderr and raises; does not
    // return. An intrinsic rather than a module function because it is a
    // host-VM service like print -- and because the code most in need of it
    // (a broken invariant deep in a container or an atomic on a torn address)
    // must not have to add an import to say so.
    // NORETURN, and that is a load-bearing fact rather than a comment: `phorm_panic` ends in
    // `throw`, so control never reaches the instruction after this call. Marking it lets the
    // CFG drop the fall-through edge out of a guard-then-panic block, which is what stops such
    // a block inside a loop from clobbering memory for every OTHER iteration.
    if (auto* panicCi = reg(ISYM("panic"), {b.t_void, b.t_const_char_ptr},
                            &Interpreter::intrinsic_panic)) {
        panicCi->noReturn = true;
    }
    reg(ISYM("set_autoflush"), {b.t_void, b.t_bool}, &Interpreter::intrinsic_set_autoflush);

    // Runtime half of the `F(addr)` foreign-pointer cast. NATIVE rather than
    // INTRINSIC because it is a plain C function with no interpreter state to
    // consult, which also makes it directly callable from emitted code.
    // Reserved-name (`__`) because IRGen emits every call to it; user code
    // reaches it only by writing the cast.
    if (!builtins_.bind_foreign) {
        TypeInfo::Signature bindSig{b.t_i64, b.t_i64, b.t_byte_ptr};
        const ISymbol bindMangled = mangleName(ISYM("__bind_foreign"), bindSig);
        auto bindInfo = newCallableInfo(ISYM("__bind_foreign"), std::move(bindSig), sym::BUILTIN, bindMangled,
                                        CallableInfo::ImplKind::NATIVE);
        bindInfo->nativeFunc = reinterpret_cast<void*>(&phorm_bind_foreign_ptr);
        bindInfo->operatorFlag = false;
        builtins_.bind_foreign = finalizeCallable(std::move(bindInfo), false);
    }
}

void CallableRegistry::registerMemoryIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // User-facing memory intrinsics (callable from Phorm code)
    // A pointer the intrinsic only READS is `const u8*`, as C's own signatures have it,
    // so a `const T*` reaches it and nothing can write through it on the way.
    const auto cbp = b.t_const_byte_ptr;
    builtins_.mem_copy = reg(ISYM("memcpy"),  {b.t_void, b.t_byte_ptr, cbp, b.t_size_t}, &Interpreter::intrinsic_memcpy);
    builtins_.mem_set  = reg(ISYM("memset"),  {b.t_void, b.t_byte_ptr, b.t_int, b.t_size_t}, &Interpreter::intrinsic_memset);
    builtins_.mem_move = reg(ISYM("memmove"), {b.t_void, b.t_byte_ptr, cbp, b.t_size_t}, &Interpreter::intrinsic_memmove);
    // Never written in source: the pipeline (chargeRuntimeCopies) puts them in actor code in place of the three
    // above, so the choice to charge is the build's and plain code never looks for an actor.
    builtins_.mem_copy_charging = reg(ISYM("__memcpy_charging"),  {b.t_void, b.t_byte_ptr, cbp, b.t_size_t},
                                      &Interpreter::intrinsic_memcpy_charging);
    builtins_.mem_set_charging  = reg(ISYM("__memset_charging"),  {b.t_void, b.t_byte_ptr, b.t_int, b.t_size_t},
                                      &Interpreter::intrinsic_memset_charging);
    builtins_.mem_move_charging = reg(ISYM("__memmove_charging"), {b.t_void, b.t_byte_ptr, cbp, b.t_size_t},
                                      &Interpreter::intrinsic_memmove_charging);
    reg(ISYM("memcmp"),  {b.t_int, cbp, cbp, b.t_size_t}, &Interpreter::intrinsic_memcmp);

    // The bit reinterprets behind memory's bit_cast<T>(v): a float's bits as the
    // same-size integer and back. IRGen lowers each to one register move (MOVQ /
    // MOVD) the optimizer can fold and the vectorizer can widen; an #asm body is
    // opaque to both. Reserved names: bit_cast is the spelling user code writes.
    reg(ISYM("__f64_bits"), {b.t_u64, b.t_double}, &Interpreter::intrinsic_lowered_inline);
    reg(ISYM("__f64_from_bits"), {b.t_double, b.t_u64}, &Interpreter::intrinsic_lowered_inline);
    reg(ISYM("__f32_bits"), {b.t_u32, b.t_float}, &Interpreter::intrinsic_lowered_inline);
    reg(ISYM("__f32_from_bits"), {b.t_float, b.t_u32}, &Interpreter::intrinsic_lowered_inline);
    // A pointer's bits as an integer: bit_cast<u64>(p), the one way to an address (a numeric
    // cast of a pointer is refused). There is no reverse: an integer carries no provenance.
    reg(ISYM("__ptr_bits"), {b.t_u64, b.t_const_byte_ptr}, &Interpreter::intrinsic_lowered_inline);
    // The IEEE-exact math ops `math` wraps, in double and
    // float: IRGen lowers each to its one instruction (IRGen::genFpMathIntrinsic), so a
    // constant folds and a loop widens -- a CRT call does neither. Reserved names, as the
    // bit reinterprets' are: a single underscore is user space (ttf had its own `_floor`).
    for (TypeInfo::ConstPointer t : {b.t_double, b.t_float}) {
        for (const char* unary : {"__sqrt", "__floor", "__ceil", "__trunc", "__roundeven", "__fabs"})
            reg(ISymbol::intern(unary), {t, t}, &Interpreter::intrinsic_lowered_inline);
        reg(ISYM("__copysign"), {t, t, t}, &Interpreter::intrinsic_lowered_inline);
        reg(ISYM("__fma"), {t, t, t, t}, &Interpreter::intrinsic_lowered_inline);
    }
    builtins_.mem_heap_alloc = reg(ISYM("alloc"),   {b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_alloc);
    builtins_.mem_alloc = reg(ISYM("malloc"),  {b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_malloc);
    builtins_.mem_realloc = reg(ISYM("realloc"), {b.t_byte_ptr, b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_realloc);
    builtins_.mem_free  = reg(ISYM("free"),    {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_free);
    reg(ISYM("dump_allocs"), {b.t_void, b.t_void}, &Interpreter::intrinsic_dump_allocs);
    reg(ISYM("alloc_total_count"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_alloc_total_count);
    reg(ISYM("alloc_live_count"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_alloc_live_count);
    // Byte counterparts. A count cannot see over-allocation: an Array that
    // doubles makes ONE allocation per growth however much it over-asks for.
    reg(ISYM("alloc_live_bytes"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_alloc_live_bytes);
    reg(ISYM("alloc_total_bytes"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_alloc_total_bytes);
    reg(ISYM("alloc_peak_bytes"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_alloc_peak_bytes);
}

void CallableRegistry::registerHostIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // Timer intrinsics
    reg(ISYM("timer_start"), {b.t_u64, b.t_void}, &Interpreter::intrinsic_timer_start);
    reg(ISYM("timer_elapsed_us"), {b.t_f64, b.t_u64}, &Interpreter::intrinsic_timer_elapsed_us);
    reg(ISYM("timer_elapsed_ms"), {b.t_f64, b.t_u64}, &Interpreter::intrinsic_timer_elapsed_ms);
    reg(ISYM("timer_elapsed_s"), {b.t_f64, b.t_u64}, &Interpreter::intrinsic_timer_elapsed_s);
    reg(ISYM("sleep_ms"), {b.t_void, b.t_int}, &Interpreter::intrinsic_sleep_ms);
    // On an actor, parks it on a timer instead of blocking its worker (phorm_actor_sleep_ms).
    builtins_.actor_sleep = reg(ISYM("actor_sleep_ms"), {b.t_void, b.t_int}, &Interpreter::intrinsic_actor_sleep_ms);
    // Program args (os::args()).
    reg(ISYM("__argc"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_argc);
    reg(ISYM("__argv"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_argv);
    // What main returned, for an #on_exit hook (os::main_result()).
    reg(ISYM("__main_result"), {b.t_int, b.t_void}, &Interpreter::intrinsic_main_result);
    reg(ISYM("on_signal"), {b.t_void, b.t_int, b.t_byte_ptr}, &Interpreter::intrinsic_on_signal);
    // Per-actor scratch slot for the user-side profile module
    // (scripts/modules/profile.phorm). Underscored -- the profile module
    // wraps these with a typed Phorm API. See actor_runtime.h's
    // ActorState::profileProducer.
    reg(ISYM("_actor_profile_get"), {b.t_byte_ptr, b.t_void}, &Interpreter::intrinsic_actor_profile_get);
    reg(ISYM("_actor_profile_set"), {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_actor_profile_set);

    // File I/O intrinsics (primitive types only — the io module wraps with File/FileRW enums)
    // _file_open(const char* path, const char* mode) -> u8* (FILE* as opaque ptr, null on error)
    reg(ISYM("_file_open"), {b.t_byte_ptr, b.t_const_char_ptr, b.t_const_char_ptr}, &Interpreter::intrinsic_file_open);
    // _file_read(u8* fd, u8* buf, size_t size) -> int (bytes read, -errno on error)
    reg(ISYM("_file_read"), {b.t_int, b.t_byte_ptr, b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_file_read);
    // stdin_read(u8* buf, size_t size) -> int (bytes read, 0 on EOF, -errno on error)
    reg(ISYM("stdin_read"), {b.t_int, b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_stdin_read);
    // set_stdio_binary() -> void — switch process stdin/stdout to
    // binary mode on Windows (no-op on POSIX). Required before LSP-
    // style framed I/O over stdio; text-mode CRLF translation
    // corrupts `Content-Length: N\r\n\r\n<JSON-N-bytes>` payloads.
    reg(ISYM("set_stdio_binary"), {b.t_void, b.t_void}, &Interpreter::intrinsic_set_stdio_binary);
}

void CallableRegistry::registerCompilerIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // LSP / compiler-as-library intrinsics
    // compile_json(char* source, size_t len) -> char* (JSON blob, owned by thread-local)
    reg(ISYM("compile_json"), {b.t_char_ptr, b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_json);
    // resolve_module(const char* name) -> char* (source path, null if not found). The name is
    // only read, so a const string's data passes.
    reg(ISYM("resolve_module"), {b.t_char_ptr, b.t_const_char_ptr}, &Interpreter::intrinsic_resolve_module);

    // Binary compile + accessors. Underscore-prefixed because they're intended
    // to be called from a Phorm `compile(source)` wrapper that marshals them
    // into a single CompileResult struct.
    // _compile(const char* source, size_t len) -> size_t (AST blob size; 0 on failure)
    reg(ISYM("_compile"), {b.t_size_t, b.t_const_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile);
    // _compile_at(const char* source, size_t len, const char* path, size_t pathLen) -> size_t --
    // _compile of the file at `path`: its imports resolve as a run of that file resolves them.
    reg(ISYM("_compile_at"), {b.t_size_t, b.t_const_char_ptr, b.t_size_t, b.t_const_char_ptr, b.t_size_t},
        &Interpreter::intrinsic_compile_at);
    // _compile_with_lsp(char* source, size_t len, char* moduleName, size_t moduleNameLen)
    // -> size_t — same as _compile but additionally populates the
    // resolutions and UFCS sections of the blob so the LSP server can
    // answer hover / semantic-token / completion queries without re-
    // parsing or re-typechecking. `moduleName` (may be null/empty)
    // tells the parser the source IS that module, so its decls are
    // stamped with that module as their provenance (what cross-module
    // goto-def / hover match against).
    reg(ISYM("_compile_with_lsp"),
        {b.t_size_t, b.t_char_ptr, b.t_size_t, b.t_char_ptr, b.t_size_t},
        &Interpreter::intrinsic_compile_with_lsp);
    // _compile_ast_data() -> u8* (pointer into thread-local blob)
    reg(ISYM("_compile_ast_data"), {b.t_byte_ptr, b.t_void}, &Interpreter::intrinsic_compile_ast_data);
    // _compile_ast_size() -> size_t
    reg(ISYM("_compile_ast_size"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_ast_size);
    // _compile_diag_count() -> size_t
    reg(ISYM("_compile_diag_count"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_diag_count);
    reg(ISYM("_compile_diag_severity"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_diag_severity);
    reg(ISYM("_compile_diag_start_line"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_diag_start_line);
    reg(ISYM("_compile_diag_start_col"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_diag_start_col);
    reg(ISYM("_compile_diag_end_line"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_diag_end_line);
    reg(ISYM("_compile_diag_end_col"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_diag_end_col);
    reg(ISYM("_compile_diag_message"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_diag_message);
    // _compile_token_count() -> size_t
    reg(ISYM("_compile_token_count"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_token_count);
    reg(ISYM("_compile_token_kind"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_token_kind);
    reg(ISYM("_compile_token_start_line"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_token_start_line);
    reg(ISYM("_compile_token_start_col"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_token_start_col);
    reg(ISYM("_compile_token_end_line"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_token_end_line);
    reg(ISYM("_compile_token_end_col"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_compile_token_end_col);
    reg(ISYM("_compile_token_text"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_token_text);
    // The language's reserved words, contextual keywords and built-in type names, by index:
    // compiler.phorm's keywords() / contextual_keywords() / builtin_types(), so the library
    // keeps no copy of any of them.
    reg(ISYM("_compile_keyword_count"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_keyword_count);
    reg(ISYM("_compile_keyword"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_keyword);
    reg(ISYM("_compile_contextual_count"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_contextual_count);
    reg(ISYM("_compile_contextual"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_contextual);
    reg(ISYM("_compile_type_name_count"), {b.t_size_t, b.t_void}, &Interpreter::intrinsic_compile_type_name_count);
    reg(ISYM("_compile_type_name"), {b.t_char_ptr, b.t_size_t}, &Interpreter::intrinsic_compile_type_name);

    // `_compile_verify(src, len, phase)` -> char*: compile with PHORM_VERIFY
    // invariant checks and return the violation report ("VERIFY OK" if clean).
    // phase < 0 = production -O2 (IRGen at O2 + O2 pipeline); phase >= 0 runs
    // the pipeline up to that phase at the default IRGen level.
    reg(ISYM("_compile_verify"),   {b.t_char_ptr, b.t_char_ptr, b.t_size_t, b.t_int}, &Interpreter::intrinsic_compile_verify);
    // `_print_timings()` / `_reset_timings()` -> void: print / zero the
    // cumulative pipeline-timing breakdown (Runtime::timings). Wrapped by
    // compiler.phorm's print_timings()/reset_timings() to profile module
    // compilation.
    reg(ISYM("_print_timings"), {b.t_void, b.t_void}, &Interpreter::intrinsic_print_timings);
    reg(ISYM("_reset_timings"), {b.t_void, b.t_void}, &Interpreter::intrinsic_reset_timings);
    // `_compile_session_open()` -> u8* / `_compile_session_close(u8*)` -> void: hold the
    // module store open across compile() calls. Wrapped by compiler.phorm's CompileSession.
    reg(ISYM("_compile_session_open"), {b.t_byte_ptr, b.t_void}, &Interpreter::intrinsic_compile_session_open);
    reg(ISYM("_compile_session_close"), {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_compile_session_close);
}

void CallableRegistry::registerFileAndNetIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // _file_write(u8* fd, const u8* buf, size_t size) -> int (bytes written, -errno on error)
    reg(ISYM("_file_write"), {b.t_int, b.t_byte_ptr, b.t_const_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_file_write);
    // _file_close(u8* fd) -> void
    reg(ISYM("_file_close"), {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_file_close);
    // _file_exists(const char* path) -> bool
    reg(ISYM("_file_exists"), {b.t_bool, b.t_const_char_ptr}, &Interpreter::intrinsic_file_exists);
    // _file_size(u8* fd) -> int (size, -errno on error)
    reg(ISYM("_file_size"), {b.t_int, b.t_byte_ptr}, &Interpreter::intrinsic_file_size);
    // _file_errno() -> int (last C errno value)
    reg(ISYM("_file_errno"), {b.t_int, b.t_void}, &Interpreter::intrinsic_file_errno);

    // Network I/O intrinsics (primitive types only — the io module wraps with Socket/SocketRW enums)
    // _listen(char* address, int port) -> int (socket handle, -errno on error)
    reg(ISYM("_listen"), {b.t_int, b.t_char_ptr, b.t_int}, &Interpreter::intrinsic_listen);
    // _connect(char* host, int port) -> int (socket handle, -1 on error)
    builtins_.connect = reg(ISYM("_connect"), {b.t_int, b.t_char_ptr, b.t_int}, &Interpreter::intrinsic_connect);
    // _accept(int sock) -> int (socket handle, -1 on error)
    builtins_.accept = reg(ISYM("_accept"), {b.t_int, b.t_int}, &Interpreter::intrinsic_accept);
    // _io_read(int sock, u8* buf, size_t size) -> int (bytes read, -1 on error)
    builtins_.io_read = reg(ISYM("_io_read"), {b.t_int, b.t_int, b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_io_read);
    // _io_read_tmo(int sock, u8* buf, size_t size, int timeout_ms) -> int
    //   bytes read on success, -1 submit-error, -2 timeout, other negative = errno.
    builtins_.io_read_tmo = reg(ISYM("_io_read_tmo"),
        {b.t_int, b.t_int, b.t_byte_ptr, b.t_size_t, b.t_int},
        &Interpreter::intrinsic_io_read_tmo);
    // Caller-issued I/O parking. Generic by
    // design: the runtime never learns what the I/O is, so a library can park
    // on a directory watch, a pipe or a device with no runtime change.
    //   _io_park_prepare(i64 handle) -> u8*   token (null = failed)
    //   _io_park_wait(u8* token, int timeout_ms) -> int
    //       >=0 progress, -2 timed out, INT32_MIN not an actor (io's
    //       IO_PARK_NOT_AN_ACTOR), other negative -(OS error), -1 when none
    //   _io_park_release(u8* token) -> void
    //   _io_park_cancel(u8* token) -> int      1 = cancelled, 0 = nothing to cancel
    //
    // _io_park_cancel is the only one of the four a DIFFERENT actor calls: a
    // parked actor cannot poll a cancellation flag, so the only way to release
    // it before its deadline is to make the I/O itself complete.
    //
    // The token is a POINTER and not an integer because on Windows it IS one --
    // an OVERLAPPED the caller passes straight to a Win32 API. Handing it back
    // as an i64 would force an integer-to-pointer cast at the call site, which
    // the language forbids precisely because such an address has no provenance.
    // Linux has no OVERLAPPED and carries its fd in the same slot, opaque; the
    // module never dereferences it on either platform.
    builtins_.io_park_prepare = reg(ISYM("_io_park_prepare"),
        {b.t_byte_ptr, b.t_i64}, &Interpreter::intrinsic_io_park_prepare);
    builtins_.io_park_wait = reg(ISYM("_io_park_wait"),
        {b.t_int, b.t_byte_ptr, b.t_int}, &Interpreter::intrinsic_io_park_wait);
    builtins_.io_park_release = reg(ISYM("_io_park_release"),
        {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_io_park_release);
    builtins_.io_park_cancel = reg(ISYM("_io_park_cancel"),
        {b.t_int, b.t_byte_ptr}, &Interpreter::intrinsic_io_park_cancel);
    // _io_cancel_socket(int sock) -> int   1 = issued, 0 = nothing to cancel
    //   The socket counterpart, called by a DIFFERENT actor than the reader: io_read hands
    //   its caller no token, so this ends every I/O in flight on the socket instead.
    reg(ISYM("_io_cancel_socket"), {b.t_int, b.t_int}, &Interpreter::intrinsic_io_cancel_socket);
    // _actor_select_read(int sock, u8* buf, size_t size, int idle_ms) -> int
    //   Multiplex primitive -- wait on socket bytes / mailbox / idle timer.
    //     >  0  bytes read (Bytes variant)
    //     == 0  EOF
    //     == -1 mailbox message arrived (caller's next step is receive())
    //     == -2 idle timer fired
    //     <  -2 -errno
    builtins_.actor_select_read = reg(ISYM("_actor_select_read"),
        {b.t_int, b.t_int, b.t_byte_ptr, b.t_size_t, b.t_int},
        &Interpreter::intrinsic_actor_select_read);
    // _io_write(int sock, u8* buf, size_t size) -> int (bytes written, -1 on error)
    builtins_.io_write = reg(ISYM("_io_write"), {b.t_int, b.t_int, b.t_const_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_io_write);
    // _close_socket(int sock) -> void
    reg(ISYM("_close_socket"), {b.t_void, b.t_int}, &Interpreter::intrinsic_close_socket);
    // _shutdown_socket(int sock, int how) -> void  (0=recv, 1=send, 2=both)
    reg(ISYM("_shutdown_socket"), {b.t_void, b.t_int, b.t_int}, &Interpreter::intrinsic_shutdown_socket);

    // _setsockopt(int sock, int level, int optname, u8* optval, int optlen) -> int
    reg(ISYM("_setsockopt"), {b.t_int, b.t_int, b.t_int, b.t_int, b.t_byte_ptr, b.t_int}, &Interpreter::intrinsic_setsockopt);

    // Async Network I/O intrinsics (primitive types only)
    // _io_accept_async(int sock) -> bool (submission success)
    reg(ISYM("_io_accept_async"), {b.t_bool, b.t_int}, &Interpreter::intrinsic_io_accept_async);
    // _io_read_async(int sock, u8* buf, size_t size) -> bool
    reg(ISYM("_io_read_async"), {b.t_bool, b.t_int, b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_io_read_async);
    // _io_write_async(int sock, u8* buf, size_t size) -> bool
    reg(ISYM("_io_write_async"), {b.t_bool, b.t_int, b.t_const_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_io_write_async);
    // _io_poll_start(int timeout) -> size_t (count, stores results internally)
    reg(ISYM("_io_poll_start"), {b.t_size_t, b.t_int}, &Interpreter::intrinsic_io_poll_start);
    // _io_poll_tag(size_t i) -> u8 (tag of i-th completion)
    reg(ISYM("_io_poll_tag"), {b.t_u8, b.t_size_t}, &Interpreter::intrinsic_io_poll_tag);
    // _io_poll_socket(size_t i) -> int (socket payload)
    reg(ISYM("_io_poll_socket"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_io_poll_socket);
    // _io_poll_bytes(size_t i) -> int (bytesTransferred payload)
    reg(ISYM("_io_poll_bytes"), {b.t_int, b.t_size_t}, &Interpreter::intrinsic_io_poll_bytes);
    // _strerror(int errorCode) -> char* (translate C errno to message)
    reg(ISYM("_strerror"), {b.t_char_ptr, b.t_int}, &Interpreter::intrinsic_strerror);
    // _io_strerror(int errorCode) -> char* (translate platform socket error to message)
    reg(ISYM("_io_strerror"), {b.t_char_ptr, b.t_int}, &Interpreter::intrinsic_io_strerror);

    // hash() is NOT an intrinsic -- it lives in scripts/modules/hash.phorm: a module
    // function inlines to a bare `imul`, while an intrinsic is a real `call` through the
    // JIT dispatch table to run that one multiply (about 5x slower in a tight loop).
}

void CallableRegistry::registerRuntimeInternals() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // Internal intrinsics register exactly like the user-facing ones; the
    // returned CallableInfo* is stashed in the Builtins struct for direct access.
    auto& regInternal = reg;

    // (memcpy/memset are registered above via the user-facing reg path; both
    // user code and IRGen point at the same CallableInfo via builtins_.)

    // Internal error handlers
    builtins_.enum_wrong_variant = regInternal(ISYM("__enum_wrong_variant"), {b.t_void, b.t_int}, &Interpreter::intrinsic___enum_wrong_variant);

    // Internal closure/environment intrinsics (called by IRGen for closure creation)
    builtins_.env_alloc = regInternal(ISYM("__env_alloc"), {b.t_byte_ptr, b.t_size_t}, &Interpreter::intrinsic_env_alloc);
    regInternal(ISYM("__env_free"), {b.t_void, b.t_byte_ptr}, &Interpreter::intrinsic_env_free);
    // closure type is registered as "closure" with func_ptr and byte_ptr fields
    // __closure_create(func, env, env_size, env_drop_fn, env_copy_fn) -> closure
    // drop/copy fns are 0 for primitive-only envs, set for closures with
    // needsCleanup captures so phorm_destroy_closure / phorm_copy_closure
    // can deep-clone / destroy each owning env slot.
    builtins_.closure_create = regInternal(ISYM("__closure_create"),
        {b.t_byte_ptr, b.t_byte_ptr, b.t_byte_ptr, b.t_size_t, b.t_byte_ptr, b.t_byte_ptr},
        &Interpreter::intrinsic_closure_create);
    // __destroy_closure(slot_ptr) — generic closure destructor. Takes a
    // pointer to a slot holding a closure thin-pointer, runs the env's
    // drop fn (if any), and frees both the env buffer and the 24-byte
    // closure struct. Identical to the per-type destructors registered
    // alongside each closure type — they all forward to the same C
    // helper. This top-level entry exists so call sites that don't have
    // a specific closure type handy (e.g. demonitor() unwinding any
    // closure on a target's monitor list) can still drop the closure.
    builtins_.destroy_closure = regInternal(ISYM("__destroy_closure"),
        {b.t_void, b.t_byte_ptr},
        &Interpreter::intrinsic_destroy_closure);

    // Internal coroutine intrinsics (called by IRGen for coroutine operations)
    // __coro_create: func_ptr, env_ptr, env_drop_fn, interp -> coro_handle
    // env_drop_fn: funcId of the env's drop helper, 0 when it has no owning slot.
    // interp param: interpreter passes `this`, JIT passes null (selects JIT mode)
    builtins_.coro_create = regInternal(ISYM("__coro_create"), {b.t_i64, b.t_byte_ptr, b.t_byte_ptr, b.t_byte_ptr, b.t_byte_ptr}, &Interpreter::intrinsic_coro_create);
    // __coro_resume: (coro_handle, result_ptr, payload_offset, payload_size) -> void
    // Writes ExecutableResult<T> into caller-provided result slot
    builtins_.coro_resume = regInternal(ISYM("__coro_resume"), {b.t_void, b.t_i64, b.t_byte_ptr, b.t_i64, b.t_i64}, &Interpreter::intrinsic_coro_resume);
    // __coro_resume_marked: the same, then (suspend ids, frame base): a resume in an actor body with
    // its set-suspend bracket folded in (drop elaboration; phorm_coro_resume_marked).
    builtins_.coro_resume_marked =
        regInternal(ISYM("__coro_resume_marked"), {b.t_void, b.t_i64, b.t_byte_ptr, b.t_i64, b.t_i64, b.t_i64, b.t_byte_ptr},
                    &Interpreter::intrinsic_coro_resume_marked);
    // __coro_yield: value -> void (called from within coroutine)
    builtins_.coro_yield = regInternal(ISYM("__coro_yield"), {b.t_void, b.t_i64}, &Interpreter::intrinsic_coro_yield);
    // __coro_status: coro_handle -> int (ExecutableStatus enum value)
    builtins_.coro_status = regInternal(ISYM("__coro_status"), {b.t_int, b.t_i64}, &Interpreter::intrinsic_coro_status);
    // __coro_send: coro_handle, value, drop_fn, boxed -> void (send value to coroutine).
    // drop_fn / boxed tell the runtime how to drop a message nobody receives.
    builtins_.coro_send = regInternal(ISYM("__coro_send"), {b.t_void, b.t_i64, b.t_i64, b.t_byte_ptr, b.t_i64}, &Interpreter::intrinsic_coro_send);
    // __coro_recv: -> value (receive value in coroutine, called from within)
    builtins_.coro_recv = regInternal(ISYM("__coro_recv"), {b.t_i64, b.t_void}, &Interpreter::intrinsic_coro_recv);
    // __coro_set_suspend(i32 suspendId) -> void: drop-elab inserts a CALL to
    // this immediately before every CORO_YIELD in the body's IR. The runtime
    // reads CoroutineContext::currentSuspendId in phorm_coro_destroy to pick
    // the per-suspend live-slot set the body's frame destructor will clean.
    builtins_.coro_set_suspend = regInternal(ISYM("__coro_set_suspend"), {b.t_void, b.t_i32, b.t_byte_ptr}, &Interpreter::intrinsic_coro_set_suspend);
    // Internal actor intrinsics (called by IRGen for actor operations)
    // __actor_spawn: (func_ptr, interp, env, env_drop, stack_kb, name) -> actor_handle (int64)
    // env holds the arguments (null for none), env_drop its drop helper's funcId (0 for none);
    // the actor owns both. stack_kb of 0 means use the runtime default (PHORM_ACTOR_STACK_KB
    // or 16). name is the actor's source name, for the report of an abnormal death.
    builtins_.actor_spawn = regInternal(ISYM("__actor_spawn"), {b.t_i64, b.t_byte_ptr, b.t_byte_ptr, b.t_byte_ptr, b.t_i64, b.t_i64, b.t_char_ptr}, &Interpreter::intrinsic_actor_spawn);
    // __actor_send: actor_handle, message, its drop function, boxed -> void. The last two drop a
    // message nobody receives, as __coro_send's do (phorm_actor_send).
    builtins_.actor_send = regInternal(ISYM("__actor_send"), {b.t_void, b.t_i64, b.t_i64, b.t_byte_ptr, b.t_i64}, &Interpreter::intrinsic_actor_send);
    // __actor_receive() -> i64
    // Blocks until a message arrives and returns its word as sent: the value for
    // <= 8 bytes, the sender's heap cell for larger. IRGen takes ownership of it.
    builtins_.actor_receive = regInternal(ISYM("__actor_receive"), {b.t_i64, b.t_void}, &Interpreter::intrinsic_actor_receive);
    // __actor_receive_tmo(word_out, timeout_ms) -> bool
    // Writes the word to `*word_out` and returns true if a message landed within
    // timeout_ms, false on deadline expiry (in which case `*word_out` is left
    // untouched). See actor_runtime.cpp for the standard-poll timeout convention
    // (< 0 = block forever, 0 = poll once).
    builtins_.actor_receive_tmo = regInternal(ISYM("__actor_receive_tmo"), {b.t_bool, b.t_byte_ptr, b.t_i64}, &Interpreter::intrinsic_actor_receive_tmo);
    // __actor_self: -> actor_handle (get current actor's handle)
    builtins_.actor_self = regInternal(ISYM("__actor_self"), {b.t_i64, b.t_void}, &Interpreter::intrinsic_actor_self);
    // __actor_alive: actor_handle -> bool (check if actor is still running)
    builtins_.actor_alive = regInternal(ISYM("__actor_alive"), {b.t_bool, b.t_i64}, &Interpreter::intrinsic_actor_alive);
    // __actor_kill: actor_handle -> void (explicit termination — user-facing `kill(a)`)
    builtins_.actor_kill = regInternal(ISYM("__actor_kill"), {b.t_void, b.t_i64}, &Interpreter::intrinsic_actor_kill);
    // __actor_wait: actor_handle, timeout_ms -> bool (true=died, false=timeout)
    builtins_.actor_wait = regInternal(ISYM("__actor_wait"), {b.t_bool, b.t_i64, b.t_i64}, &Interpreter::intrinsic_actor_wait);
    // __actor_exit_reason: actor_handle -> ExitReason (u8 tag).
    // Lowered from per-actor `actor_exit_reason(actor<X>*)` registered
    // in registerActorIntrinsics. The runtime stamps ActorState's
    // exitReason at every death-causing path; this intrinsic copies
    // the u8 back into Phorm code. Returns Unknown (0) for live actors
    // and for dead actors that have already been erased from the
    // runtime's actor map (race window between Dead-status and
    // cleanup-erase).
    builtins_.actor_exit_reason = regInternal(ISYM("__actor_exit_reason"), {b.t_exit_reason, b.t_i64}, &Interpreter::intrinsic_actor_exit_reason);
    // __actor_preemption_count: actor_handle -> int. Returns -1 for a handle
    // the runtime no longer knows (same dead-actor race window as
    // __actor_exit_reason). `int` and not i64 because the native returns
    // `int`; the CALL carries that width so both engines canonicalize it.
    builtins_.actor_preemption_count = regInternal(ISYM("__actor_preemption_count"), {b.t_int, b.t_i64}, &Interpreter::intrinsic_actor_preemption_count);
    // __actor_monitor_install: target_handle, watcher_handle, thunk_fn_ptr, closure_value -> monitor_ref (i64).
    // Returns 0 if the target was already Dead at the time of the call (in which
    // case the runtime invoked the thunk synchronously) or on error. Otherwise
    // returns the freshly-allocated MonitorRef.
    builtins_.actor_monitor_install = regInternal(ISYM("__actor_monitor_install"), {b.t_i64, b.t_i64, b.t_i64, b.t_i64, b.t_i64}, &Interpreter::intrinsic_actor_monitor_install);
    // __actor_demonitor: target_handle, monitor_ref, closure_value_out_ptr -> bool.
    // Returns true if the entry was found and removed (in which case
    // *closure_value_out is the closureValue the install received, so the
    // caller's IRGen-emitted lowering can route to the right closure-destroy
    // thunk). Returns false if target dead/erased or ref unknown — in which
    // case *closure_value_out is left at 0.
    builtins_.actor_demonitor = regInternal(ISYM("__actor_demonitor"), {b.t_bool, b.t_i64, b.t_i64, b.t_byte_ptr}, &Interpreter::intrinsic_actor_demonitor);
    // __check_preempt: -> void (preemption check at loop headers in actors)
    // __check_preempt(i32 cost): `cost` is charged against the actor's
    // reduction budget.
    builtins_.check_preempt = regInternal(ISYM("__check_preempt"), {b.t_void, b.t_i32}, &Interpreter::intrinsic_check_preempt);
    // The PREEMPT_CHECK op's cold path: called by the emitter's
    // expansion only, through dispatch-table entries, never by the interpreter.
    // __preempt_slow(i64 suspendId, u8* frame): the check's folded set-suspend bracket.
    builtins_.preempt_slow = regInternal(ISYM("__preempt_slow"), {b.t_void, b.t_i64, b.t_byte_ptr}, &Interpreter::intrinsic_lowered_only);
    builtins_.preserve_thunk = regInternal(ISYM("__preserve_thunk"), {b.t_void, b.t_void}, &Interpreter::intrinsic_lowered_only);
    // The same thunk for an x86-64-v4 target: it saves the 32 zmm.
    builtins_.preserve_thunk_v4 = regInternal(ISYM("__preserve_thunk_v4"), {b.t_void, b.t_void}, &Interpreter::intrinsic_lowered_only);
    // __actor_set_suspend(i32 suspendId) -> void: drop-elab inserts a CALL to
    // this immediately before every actor suspend op (__actor_receive,
    // __actor_receive_tmo, __check_preempt). The death-cleanup path reads
    // ActorState::currentSuspendId to pick the per-suspend live-slot set
    // that the body's frame destructor will clean up.
    builtins_.actor_set_suspend = regInternal(ISYM("__actor_set_suspend"), {b.t_void, b.t_i32, b.t_byte_ptr}, &Interpreter::intrinsic_actor_set_suspend);

    // Thread primitives
    reg(ISYM("_thread_spawn"),    {b.t_i64, b.t_byte_ptr},               &Interpreter::intrinsic_thread_spawn);
    reg(ISYM("_thread_join"),     {b.t_void, b.t_i64},                   &Interpreter::intrinsic_thread_join);
    reg(ISYM("_thread_count"),    {b.t_i64, b.t_void},                   &Interpreter::intrinsic_thread_count);

    // No mutex, condvar or atomic intrinsics: `Mutex` / `CondVar` are the
    // `thread` module's value types over the platform primitive via FFI, and
    // `atomic<T>` is the `atomic` module's `#asm` -- the compiler supplies no
    // synchronisation primitive of its own.
}

void CallableRegistry::registerMacroIntrinsics() {
    const auto& b = types_.builtins();
    auto reg = [this](ISymbol n, TypeInfo::Signature s, IntrinsicHandler h) { return regStandaloneIntrinsic(n, std::move(s), h); };
    // Macro kernel -- comptime syntax-arena intrinsics. These are emitted by IRGen as
    // part of QUOTE_EXPR lowering, never written in user code (though the
    // `__` prefix is conventional rather than a hard restriction). All
    // five have honest fixed-arity signatures — `__syn_instantiate` uses
    // the same (size_t n, T* buf) pattern memcpy/memset use to pass
    // variable-length data without compiler knowledge of Array<T>. The
    // COMPTIME_ONLY trait on Syntax + the escape rule ensure these never
    // reach a runtime code path.
    auto t_syntax_ptr = types_.registerPointer(b.t_syntax);
    // i64, NOT int: the implementation is `int64_t phorm_syn_int_lit(int64_t v)`
    // and the intrinsic reads a full 64-bit GPR, while `t_i64` is a routed fill
    // type. Declared as 32-bit int, generating the fill at the declared type
    // would silently truncate a large i64 -- the same
    // declaration-vs-implementation mismatch as __syn_float_lit below.
    builtins_.syn_int_lit     = reg(ISYM("__syn_int_lit"),     {b.t_syntax, b.t_i64},      &Interpreter::intrinsic_syn_int_lit);
    builtins_.syn_str_lit     = reg(ISYM("__syn_str_lit"),     {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_syn_str_lit);
    // i64, NOT double: the implementation is `int64_t phorm_syn_float_lit(int64_t
    // rawBits)` and the comptime intrinsic reads its argument from a GPR
    // (interpreter_intrinsics.cpp). Declared as `double`, the value would land in an
    // XMM register that nothing reads. IRGen moves the bits across with MOVQ_RX, so
    // declaration and implementation agree.
    builtins_.syn_float_lit   = reg(ISYM("__syn_float_lit"),   {b.t_syntax, b.t_i64},      &Interpreter::intrinsic_syn_float_lit);
    builtins_.syn_bool_lit    = reg(ISYM("__syn_bool_lit"),    {b.t_syntax, b.t_bool},     &Interpreter::intrinsic_syn_bool_lit);
    builtins_.syn_instantiate = reg(ISYM("__syn_instantiate"),
                                    {b.t_syntax, b.t_i64, b.t_size_t, t_syntax_ptr},
                                    &Interpreter::intrinsic_syn_instantiate);
    // `$@xs` list payload: register a list of N existing Syntax handles
    // as a single arena entry. Returned handle, when filled at a SPLICE_LIST_EXPR
    // hole, expands inline into the parent's child sequence.
    builtins_.syn_list_lit    = reg(ISYM("__syn_list_lit"),
                                    {b.t_syntax, t_syntax_ptr, b.t_size_t},
                                    &Interpreter::intrinsic_syn_list_lit);
    // `#@xs` stmt-list mode: takes a char*[] (passed as char** ptr +
    // size_t n), lifts each element to a STRING_LITERAL Node, registers
    // them as a list payload. The SPLICE_LIST_EXPR's mode (ParseStmt)
    // tells the apply-time walker to parse_stmt each element.
    auto t_char_ptr_ptr = types().registerPointer(b.t_char_ptr);
    reg(ISYM("__syn_str_list_lit"),
        {b.t_syntax, t_char_ptr_ptr, b.t_size_t},
        &Interpreter::intrinsic_syn_str_list_lit);
    // Fresh-identifier minting and raw-text-to-syntax parsing. User-
    // facing names (gensym / parse_*) because handler authors call them
    // directly — they're not just compiler-emitted lowering helpers.
    reg(ISYM("gensym"),     {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_gensym);
    reg(ISYM("parse_expr"), {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_parse_expr);
    reg(ISYM("parse_stmt"), {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_parse_stmt);
    reg(ISYM("parse_type"), {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_parse_type);
    // Comptime diagnostic emit from inside a Syntax-returning handler.
    reg(ISYM("compile_error"), {b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_compile_error);
    // Decorator substrate. `__decoratee()` returns the Syntax
    // handle of the currently-decorated decl during a decorator's
    // comptime expansion (set by TypeChecker before evaluation).
    // Signature: `[returnType, void]` — no params; intrinsic reads a
    // thread-local. Underscored: it's substrate-internal — the parser
    // synthesizes the call, user handlers receive the Syntax through
    // their normal first-arg parameter.
    reg(ISYM("__decoratee"), {b.t_syntax, b.t_void}, &Interpreter::intrinsic_decoratee);
    // Type-aware macro substrate. `expected_type()` returns a Syntax
    // wrapping the type the surrounding context expects at the splice
    // site (assignment target, function parameter, struct field, etc.).
    // No wrapper — handlers consume it directly via the existing _type_*
    // reflection intrinsics. Returns null/-1 when called outside a
    // comptime macro context or when no expected type is available.
    reg(ISYM("expected_type"),     {b.t_syntax, b.t_void}, &Interpreter::intrinsic_expected_type);
    reg(ISYM("is_valid"),          {b.t_bool,   b.t_syntax}, &Interpreter::intrinsic_syntax_is_valid);
    // Type reflection. Each takes a Syntax (a TYPE_REF carrier)
    // and inspects the wrapped TypeInfo*. Underscore-prefixed: the
    // ergonomic Phorm-side wrappers (TypeKind enum, named accessors)
    // build on top.
    reg(ISYM("_type_kind"),        {b.t_int,    b.t_syntax}, &Interpreter::intrinsic_type_kind);
    reg(ISYM("_type_name"),        {b.t_char_ptr, b.t_syntax}, &Interpreter::intrinsic_type_name);
    reg(ISYM("_type_field_count"), {b.t_size_t, b.t_syntax}, &Interpreter::intrinsic_type_field_count);
    reg(ISYM("_type_field_name"),  {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_type_field_name);
    reg(ISYM("_type_field_type"),  {b.t_syntax, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_type_field_type);
    reg(ISYM("_type_has_trait"),   {b.t_bool, b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_type_has_trait);
    // The text-taking siblings of the module_has<Sig> folds -- the form a
    // GENERATOR can call, since it builds its signature as comptime text and a
    // fold needs a literal type argument.
    reg(ISYM("module_has_sig"),      {b.t_int, b.t_char_ptr, b.t_char_ptr},      &Interpreter::intrinsic_module_has_sig);
    reg(ISYM("module_has_sig_text"), {b.t_char_ptr, b.t_char_ptr, b.t_char_ptr}, &Interpreter::intrinsic_module_has_sig_text);
    // The same question for a type-valued declaration: which module does this
    // scoped alias's target come from? "" when absent, since not declaring one
    // is legal.
    reg(ISYM("module_alias_module"), {b.t_char_ptr, b.t_char_ptr, b.t_char_ptr}, &Interpreter::intrinsic_module_alias_module);
    // The directory `#module_dir` resolved a spec to, so a generator lists the
    // modules the directive imported rather than whatever the cwd holds.
    reg(ISYM("module_dir_path"),     {b.t_char_ptr, b.t_char_ptr},               &Interpreter::intrinsic_module_dir_path);

    // Decl-shape reflection. Each takes a Syntax wrapping
    // an un-type-checked AST decl (FUNCTION_DECL, STRUCT_DECL,
    // ENUM_DECL, VAR_DECL, FIELD_DECL) and reads AST-level facts.
    // Underscore-prefixed; richer Phorm-side wrappers can layer on top.
    reg(ISYM("_decl_kind"),               {b.t_int,      b.t_syntax}, &Interpreter::intrinsic_decl_kind);
    reg(ISYM("_decl_name"),               {b.t_char_ptr, b.t_syntax}, &Interpreter::intrinsic_decl_name);
    reg(ISYM("_decl_rename"),             {b.t_syntax,   b.t_syntax, b.t_char_ptr}, &Interpreter::intrinsic_decl_rename);
    reg(ISYM("_decl_param_count"),        {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_param_count);
    reg(ISYM("_decl_param_name"),         {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_param_name);
    reg(ISYM("_decl_param_type"),         {b.t_syntax,   b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_param_type);
    reg(ISYM("_decl_return_type"),        {b.t_syntax,   b.t_syntax}, &Interpreter::intrinsic_decl_return_type);
    reg(ISYM("_decl_body"),               {b.t_syntax,   b.t_syntax}, &Interpreter::intrinsic_decl_body);
    reg(ISYM("_decl_body_stmt_count"),    {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_body_stmt_count);
    reg(ISYM("_decl_body_stmt"),          {b.t_syntax,   b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_body_stmt);
    reg(ISYM("_decl_field_count"),        {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_field_count);
    reg(ISYM("_decl_field_name"),         {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_field_name);
    reg(ISYM("_decl_field_type"),         {b.t_syntax,   b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_field_type);
    reg(ISYM("_decl_variant_count"),      {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_variant_count);
    reg(ISYM("_decl_variant_name"),       {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_variant_name);
    reg(ISYM("_decl_variant_has_payload"),{b.t_bool,     b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_variant_has_payload);
    reg(ISYM("_decl_variant_payload_type"),{b.t_syntax,  b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_variant_payload_type);
    reg(ISYM("_decl_tag_type"),           {b.t_syntax,   b.t_syntax}, &Interpreter::intrinsic_decl_tag_type);
    reg(ISYM("_decl_type_param_count"),   {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_type_param_count);
    reg(ISYM("_decl_type_param_name"),    {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_type_param_name);
    reg(ISYM("_decl_value_param_count"),  {b.t_size_t,   b.t_syntax}, &Interpreter::intrinsic_decl_value_param_count);
    reg(ISYM("_decl_value_param_name"),   {b.t_char_ptr, b.t_syntax, b.t_size_t}, &Interpreter::intrinsic_decl_value_param_name);
}

CallableInfo* CallableRegistry::registerLateBoundNative(ISymbol name,
                                                        TypeInfo::Signature signature,
                                                        ISymbol module) {
    // Mangle before moving `signature` -- argument evaluation order is
    // unspecified, so mangling in the same call as the move reads a
    // moved-from vector on a right-to-left compiler (see registerFunction's
    // own call to mangleName).
    ISymbol mangledName = mangleName(name, signature);

    auto info = newCallableInfo(name, std::move(signature), module, mangledName, CallableInfo::ImplKind::NATIVE);
    info->nativeFunc = nullptr;   // bound later, by bindNative
    info->operatorFlag = false;
    // finalizeCallable assigns the funcId, which is the reservation this whole
    // mechanism turns on.
    return finalizeCallable(std::move(info), false);
}

bool CallableRegistry::bindNative(uint32_t funcId, void* addr) {
    if (quarantined_) {
        // The running program's slots are the image's now; a mid-run bind lands there.
        std::lock_guard<std::mutex> guard(bindSuccessor_->bindMutex);
        if (!bindSuccessor_->isNativeSite(funcId)) return false;
        bindSuccessor_->bindAddress(funcId, addr);
        return true;
    }
    CallableInfo* info = getByFuncId(funcId);
    if (!info) return false;
    if (info->kind != CallableInfo::ImplKind::NATIVE) return false;

    // Store 1: what the interpreter's NATIVE dispatch arm reads.
    info->nativeFunc = addr;
    // Store 2: what emitted code loads out of the dispatch table. Deliberately
    // NOT conditional on success -- a run with no live table (interpreter-only)
    // is a normal outcome, not a failure, and store 1 already covers it.
    //
    // A NULL address is a REAL case, not a caller error: wglGetProcAddress
    // returns null for an extension the driver does not have, and dlsym does
    // the same for a missing symbol. The slot must keep trapping in that case
    // rather than hold a null that emitted code would call. Store 1 stays null
    // too, which is what the interpreter's own null check keys on.
    phorm_bind_jit_dispatch_entry(
        funcId, addr ? addr : reinterpret_cast<void*>(&phorm_unbound_foreign_trap));
    return true;
}

// One binding SITE, N live addresses:
//
//     for (d : plugin_dirs) { w.draw = DrawFn(GetProcAddress(load(d), "draw")); }
//
// The site's reserved slot cannot serve them all -- every widget would end up
// with the last address bound, a silent wrong answer. So a second DISTINCT
// address through the same site mints a new funcId and grows the table.
//
// The first bind still lands in the reserved slot, so the common case -- a
// loader with one site per entry point -- allocates nothing and grows nothing.
//
// Binds are DEDUPED BY ADDRESS, which is what bounds the growth. Re-binding the
// same address (the same site executed twice, a plugin loaded twice) returns the
// funcId already minted for it, so a loop cannot mint slots without bound. The
// map is keyed by site as well as address because two sites may have different
// signatures for the same address, and they must keep separate slots -- the
// property "same-signature casts do not share a slot" already tests.
//
// Never throws: reached from emitted code, where a C++ throw would have to
// unwind through JIT frames.
uint32_t CallableRegistry::bindForeign(uint32_t siteFuncId, void* addr) {
    return foreignBind(quarantined_ ? *bindSuccessor_ : *this, siteFuncId, addr);
}

bool CallableRegistry::isNativeSite(uint32_t funcId) {
    CallableInfo* site = getByFuncId(funcId);
    return site && site->kind == CallableInfo::ImplKind::NATIVE;
}

void* CallableRegistry::boundAddress(uint32_t funcId) {
    CallableInfo* site = getByFuncId(funcId);
    return site ? site->nativeFunc : nullptr;
}

void CallableRegistry::bindAddress(uint32_t funcId, void* addr) {
    bindNative(funcId, addr);
}

uint32_t CallableRegistry::mintSlot(uint32_t siteFuncId, size_t ordinal) {
    CallableInfo* site = getByFuncId(siteFuncId);
    // Distinct name per mint. Sharing the site's name and signature would make
    // the mangled name collide with the site's in the registry's name map, and
    // these are genuinely separate bindings rather than overloads.
    std::string minted = "__foreign_" + std::to_string(siteFuncId) + "_" + std::to_string(ordinal);
    TypeInfo::Signature sig = site->signature;
    CallableInfo* info = registerLateBoundNative(ISymbol::intern(minted.c_str()),
                                                 std::move(sig), site->module);
    if (!info || info->funcId == UINT32_MAX) return UINT32_MAX;

    // Grow BEFORE the bind that follows: the bind is bounds-checked against the
    // published count, so an ungrown table would silently drop the store and
    // leave emitted code calling the trap.
    phorm_grow_jit_dispatch_table(numFuncIds());
    return info->funcId;
}

void CallableRegistry::registerBuiltinLifecycle(TypeInfo::ConstPointer type) {
    if (!type) return;
    const auto& b = types_.builtins();
    auto ptrType = types_.registerPointer(type);

    auto regNative = [&](ISymbol name, TypeInfo::Signature sig, void* nativeFn) -> CallableInfo* {
        ISymbol mangledName = mangleName(name, sig);
        return registerIntrinsicIn(type->module, name, mangledName, std::move(sig),
                                   CallableInfo::ImplKind::NATIVE, nullptr, nativeFn);
    };

    // Select native functions based on type kind
    void* dtorFn = nullptr;
    void* copyCtorFn = nullptr;

    switch (type->kind) {
        case TypeInfo::Kind::CLOSURE:
            dtorFn = (void*)&phorm_destroy_closure;
            copyCtorFn = (void*)&phorm_copy_closure;
            break;
        case TypeInfo::Kind::COROUTINE:
            dtorFn = (void*)&phorm_coro_destroy;
            break;
        // ACTOR deliberately omitted: actor<T>* (pointer / weak reference)
        // has no destructor. Actor lifetime is self-managed by the runtime;
        // the body runs to completion, then the worker reaps state. Users
        // call kill() explicitly to force termination before natural
        // completion. Matches Erlang PID / Akka ActorRef semantics.
        default:
            break;
    }

    // Destructor: name=`destructor`, sig=`[void, T*]`. Matches both the
    // user-form destructor convention and the C function signature
    // `void phorm_destroy_X(T* this)`.
    if (dtorFn) {
        auto* dtorCallable = regNative(sym::KW_DESTRUCTOR, {b.t_void, ptrType}, dtorFn);
        if (dtorCallable) {
            populateDtorCaches(type, dtorCallable);
        }
    }

    // Copy ctor: same convention as user-defined copy constructors —
    // `function T(T* src) -> T`, name = baseName(T), sig = [T, T*].
    // The C function returns the new T via the new-form ABI (≤8-byte:
    // RAX; >8-byte: hidden return pointer in RCX) so emitCtorToAddr's
    // existing dispatch works uniformly for built-in and user ctors.
    if (copyCtorFn) {
        ISymbol ctorName = extractBaseTypeName(type);
        TypeInfo::Signature copySig = {type, ptrType};
        auto* copyCallable = regNative(ctorName, copySig, copyCtorFn);
        if (copyCallable) {
            populateCtorCachesNewForm(type, copyCallable, copySig);
        }
    }
}

void CallableRegistry::registerCoroutineIntrinsics(TypeInfo::ConstPointer coroType,
                                                    TypeInfo::ConstPointer yieldType) {
    // User-facing coroutine intrinsics (IRGen lowers these to __coro_* calls)
    const auto& b = types_.builtins();

    // Register intrinsics with no interpreter handler (IRGen handles lowering)
    auto reg = [&](ISymbol name, TypeInfo::Signature sig) -> CallableInfo* {
        ISymbol mangledName = mangleName(name, sig);
        return registerIntrinsicIn(coroType->module, name, mangledName, std::move(sig),
                                   CallableInfo::ImplKind::INTRINSIC, nullptr, nullptr);   // IRGen lowers
    };

    // These all take `coroutine<T>*`, not `coroutine<T>`: the callee BORROWS the
    // handle, it does not take ownership of it. A by-value parameter would claim
    // otherwise and make every use of a coroutine look like a copy of a
    // non-copyable type. `coroutine<T>` remains the OWNING type (dropped at scope
    // exit, which is what frees the fiber stack via phorm_coro_destroy), so the
    // owner/borrow split lands where it belongs.
    //
    // Note this is deliberately NOT the shape actors use. `spawn` hands back
    // `actor<T>*` because an actor self-manages its lifetime and nothing owns it;
    // a coroutine is owned by the scope that created it, so its owning type must
    // stay a value type or the drop (and the stack) is lost.
    //
    // At call sites auto-& supplies the `&` for an lvalue argument.
    auto coroPtrType = types_.registerPointer(coroType);

    // resume(coro) -> ExecutableResult<T> - resume coroutine, returns tagged result
    auto resultType = types_.registerExecutableResult(yieldType);
    reg(ISYM("resume"), {resultType, coroPtrType});

    // status(coro) -> int - returns ExecutableStatus enum value
    reg(ISYM("status"), {b.t_int, coroPtrType});

    // dead(coro) -> bool - true if coroutine has completed
    reg(ISYM("dead"), {b.t_bool, coroPtrType});

    // suspended(coro) -> bool - true if coroutine is suspended (yielded)
    reg(ISYM("suspended"), {b.t_bool, coroPtrType});

    // running(coro) -> bool - true if coroutine is currently running
    reg(ISYM("running"), {b.t_bool, coroPtrType});

    // send(coro, value) -> void - send value to suspended coroutine.
    // The coroutine is borrowed; an owning VALUE is moved (movesOwningArgs: the
    // checker's one consume rule, as for a coroutine function's arguments).
    // Use message type from coroutine (requires 'receives' clause)
    auto messageType = coroType->messageType();
    if (messageType) {
        reg(ISYM("send"), {b.t_void, coroPtrType, messageType})->movesOwningArgs = true;
    }

    registerBuiltinLifecycle(coroType);
}

void CallableRegistry::registerActorIntrinsics(TypeInfo::ConstPointer actorType,
                                                TypeInfo::ConstPointer messageType) {
    // User-facing actor intrinsics. All take actor<X>* (the canonical handle
    // form — bare actor<X> never surfaces in user code). IRGen recognises
    // these by name + actor-pointer first arg and lowers to the underlying
    // __actor_* builtins. Idempotent: re-registration of the same mangled
    // name is a no-op.
    const auto& b = types_.builtins();
    auto actorPtrType = types_.registerPointer(actorType);

    auto reg = [&](ISymbol name, TypeInfo::Signature sig) -> CallableInfo* {
        // `receive` is the only per-actor intrinsic that's parameterised
        // by M alone — it has no `actor<X>*` param to disambiguate it
        // (unlike send/kill/alive/etc.). Without help, two actors with
        // different `receives M_i` mangle their 0-arg receive identically
        // to `receive@void` and the second is dup-skipped. Treat it as a
        // generic specialisation on M and mangle through the typeArgs
        // overload: `receive$M_i@void` for the 0-arg form,
        // `receive$M_i@M_i*@i64` for the timed form. Two actors that share
        // the same `receives M` produce the same mangle and correctly
        // dedup to the same overload — they really *are* the same
        // function, semantically.
        const bool isReceive = (name == ISYM("receive"));
        ISymbol mangledName = isReceive ? mangleName(name, {messageType}, sig) : mangleName(name, sig);
        // Owned by the type whose name makes the mangle distinct: `receive` is spelled by
        // its message type, everything else by the actor.
        ISymbol owner = isReceive ? messageType->module : actorType->module;
        CALLABLES_LOG("registerActorIntrinsic: name='" << name.c_str()
            << "' mangled='" << mangledName.c_str() << "' owner='" << owner.c_str()
            << "' actorType='" << (actorType ? actorType->name.c_str() : "null")
            << "' messageType='" << (messageType ? messageType->name.c_str() : "null")
            << "' messageTypePtr=" << (const void*)messageType
            << (get(mangledName, owner) ? " [dup-skipped]" : " [registered]"));
        return registerIntrinsicIn(owner, name, mangledName, std::move(sig),
                                   CallableInfo::ImplKind::INTRINSIC, nullptr, nullptr);   // lowered to __actor_*
    };

    // send(actor<X>*, M) — only when the actor declared `receives M`. Lowered
    // by IRGen to __actor_send. Auto-deref / auto-ref bridges actor<X>** and
    // bare actor<X> at the call site via standard overload resolution. An owning
    // message is moved (movesOwningArgs: the checker's one consume rule).
    if (messageType) {
        reg(ISYM("send"), {b.t_void, actorPtrType, messageType})->movesOwningArgs = true;
    }
    // alive(actor<X>*) -> bool
    reg(ISYM("alive"), {b.t_bool, actorPtrType});
    // kill(actor<X>*) -> void
    reg(ISYM("kill"), {b.t_void, actorPtrType});
    // wait_for_actor(actor<X>*, int timeout_ms) -> bool
    reg(ISYM("wait_for_actor"), {b.t_bool, actorPtrType, b.t_i64});
    // actor_exit_reason(actor<X>*) -> ExitReason — surfaces the runtime-
    // stamped death reason. Useful right after wait_for_actor returns
    // true to distinguish a clean Normal return from Killed / Exception
    // / StackOverflow.
    reg(ISYM("actor_exit_reason"), {b.t_exit_reason, actorPtrType});
    // actor_preemption_count(actor<X>*) -> int — how many budgets this actor
    // spent (the scheduler switches it out at one only if another actor is
    // runnable). -1 if the runtime no longer knows the handle.
    // Makes reduction accounting observable so a test can assert preemption
    // actually happens.
    reg(ISYM("actor_preemption_count"), {b.t_int, actorPtrType});
    // receive()                    -> M     (block until message; value-return)
    // receive(M* out, int timeout) -> bool  (true=got msg, false=timeout)
    //
    // IRGen lowers both to the runtime primitives, which hand back the message
    // word; the untimed form's result is an owned temporary, exactly like a
    // coroutine recv(), and the timed form moves the message into `*out` only
    // when one arrived.
    //
    // The two overloads are distinguished by arity (0 vs 2 args), so
    // standard overload resolution picks the right one. Multi-actor
    // case where two actors share `receives M`: the inner `reg` lambda
    // de-duplicates by mangled name.
    //
    // Multi-actor case where two actors have *different* M (e.g. one
    // `receives int`, one `receives string`): both get their own
    // `receive() -> M_i` overloads. The typechecker disambiguates by
    // matching the candidate's return type against the enclosing
    // actor's `currentMessageType` (see type_checker.cpp).
    if (messageType) {
        auto messagePtrType = types_.registerPointer(messageType);
        // sig = [returnType, params...]; zero-param functions use the
        // void sentinel so signature length disambiguates them from
        // unary functions of the same name.
        reg(ISYM("receive"), {messageType, b.t_void});
        reg(ISYM("receive"), {b.t_bool, messagePtrType, b.t_i64});

        // monitor(actor<T>*, closure(i64 ref, ExitReason, char*, size_t) -> void) -> i64
        // demonitor(actor<T>*, i64 ref) -> bool
        //
        // The closure returns void — its body is responsible for
        // routing the death notification (typically via `send` to a
        // captured watcher handle). This decouples monitor() from the
        // watcher's `receives` type entirely (the registration only
        // depends on the target's actor type T) and lets a single
        // monitor closure send anywhere, do logging, conditionally
        // suppress, fan out to multiple recipients, etc. The trade-off
        // vs returning M directly is one captured `me = self()` line
        // at the call site.
        //
        // The exit message crosses as `char*` + `size_t`, NOT as a Phorm
        // `string`. A string-typed parameter would make the compiler know what a
        // string is and put the whole registration behind `if (b.t_string)`, so
        // in a program that does not import the string module `monitor()` would
        // not exist, with no diagnostic. Primitives depend on nothing, so these
        // register unconditionally. Phorm code wraps the bytes as it wishes
        // (`string(msg, len)` when it wants a string).
        (void)messagePtrType;
        TypeInfo::Signature closureSig = {
            b.t_void, b.t_i64, b.t_exit_reason, b.t_char_ptr, b.t_size_t};
        auto monitorClosureType =
            types_.registerClosure(closureSig, sym::BUILTIN);
        // The closure is moved into the monitor entry (IRGen's emitMonitorInstall takes it
        // over, as send() takes its message): movesOwningArgs, the checker's one consume rule.
        reg(ISYM("monitor"),   {b.t_i64,  actorPtrType, monitorClosureType})->movesOwningArgs = true;
        reg(ISYM("demonitor"), {b.t_bool, actorPtrType, b.t_i64});

        // monitor_by_id(i64 target_handle, closure(...) -> void) -> i64
        //
        // Untyped sibling of monitor(): takes the raw runtime actor
        // handle as i64 instead of a typed `actor<T>*`. Same
        // semantics otherwise -- on target death the closure runs
        // with (monitor_ref, ExitReason, exit_msg, exit_msg_len).
        // Intended for generic library code
        // (`scripts/modules/profile.phorm`'s `_producer()` is the
        // motivating case) that needs to install a death watcher from a
        // context that doesn't statically know the target's actor type --
        // typically `monitor_by_id(__actor_self(), closure { ... })` to
        // self-monitor for cleanup.
        //
        // Registered inside the per-actor loop; a single registration is
        // enough -- the mangled-name dedup in `reg` collapses repeat
        // invocations across actor types.
        reg(ISYM("monitor_by_id"), {b.t_i64, b.t_i64, monitorClosureType})->movesOwningArgs = true;
    }
}

// =============================================================================
// Extern function support - library loading and FFI
// =============================================================================

void* CallableRegistry::loadLibrary(const Strng& path) {
    auto it = libraryCache_.find(path);
    if (it != libraryCache_.end()) {
        return it->second;
    }

    // A failure is cached too: every extern of a `#from` block asks for its library, and a
    // missing one is reported once, not once per symbol.
    void* handle = phorm_load_native_library(path.c_str());
    libraryCache_[path] = handle;
    return handle;
}

void* CallableRegistry::getSymbol(void* handle, const char* name) {
    return phorm_native_library_symbol(handle, name);
}

// A module that wraps a native library ships it beside itself (phosphor's audio.phorm and
// phorm_audio.dll in one scripts/modules directory). The OS search never looks there -- it
// tries the exe's directory, the system directories, the current directory and PATH -- so a
// bare `#from "phorm_audio.dll"` failed to load unless that directory was put on PATH.
// The module's own directory comes first; a name not found there takes the OS search as before.
// EVERY registering module is tried, not only the first: the first to register an extern need
// not be the one whose `#from` declared it.
Strng CallableRegistry::externLibraryPath(const ExternFuncInfo& info) {
    const std::filesystem::path lib(info.libraryPath.c_str());
    if (lib.empty() || lib.is_absolute()) return info.libraryPath;
    for (ISymbol m : info.declaredIn) {
        if (m.empty() || m == sym::NO_MODULE) continue;
        std::filesystem::path home = ModuleLoader::findSource(m, {});
        if (home.empty()) home = ModuleLoader::findModule(m, {});
        if (home.empty()) continue;
        // Absolute, so the loader takes it as a path: a relative one is undefined for
        // LOAD_WITH_ALTERED_SEARCH_PATH, and a module path entry may be relative.
        std::error_code ec;
        const std::filesystem::path beside = std::filesystem::absolute(home.parent_path() / lib, ec);
        if (!ec && std::filesystem::is_regular_file(beside, ec)) return Strng(beside.string().c_str());
    }
    return info.libraryPath;
}

bool CallableRegistry::resolveExtern(ExternFuncInfo* info) {
    requireNotQuarantined("CallableRegistry::resolveExtern");
    if (!info) return false;
    if (info->funcPtr) return true;  // Already resolved

    const Strng libPath = externLibraryPath(*info);
    static const bool ffiDebug = kFfiDebug.asBool();
    if (ffiDebug) {
        std::string from;
        for (ISymbol m : info->declaredIn) from += std::string(" ") + m.c_str();
        std::fprintf(stderr, "[FFI] %s: library '%s' -> '%s' (registered by:%s)\n",
                     info->name.c_str(), info->libraryPath.c_str(), libPath.c_str(), from.c_str());
    }
    void* libHandle = loadLibrary(libPath);
    if (!libHandle) {
        return false;
    }

    // Use symbolName for DLL lookup (the actual symbol in the library)
    info->funcPtr = getSymbol(libHandle, info->symbolName.c_str());
    return info->funcPtr != nullptr;
}

