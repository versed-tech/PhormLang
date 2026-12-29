// Registry hooks (`#on_register`): when they run, and running one (registry_hooks.h).
#include <transphorm/registry_hooks.h>

#include <platphorm/flat_map.h>

#include <transphorm/ast.h>
#include <transphorm/callable_registry.h>
#include <transphorm/compile_context.h>
#include <transphorm/comptime_arena.h>
#include <transphorm/interpreter.h>   // complete for irgen.h's RunBlockResult
#include <transphorm/irgen.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/symbols.h>
#include <transphorm/type_checker.h>
#include <transphorm/type_registry.h>

#include <algorithm>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

thread_local const std::vector<TypeInfo::ConstPointer>* g_onRegisterTypes = nullptr;

// The types a handler is running for, handed back when it is done: one may ask about a trait
// that runs another.
class OnRegisterTypes {
public:
    explicit OnRegisterTypes(const std::vector<TypeInfo::ConstPointer>& types)
        : outer_(std::exchange(g_onRegisterTypes, &types)) {}
    ~OnRegisterTypes() { g_onRegisterTypes = outer_; }
    OnRegisterTypes(const OnRegisterTypes&) = delete;
    OnRegisterTypes& operator=(const OnRegisterTypes&) = delete;
private:
    const std::vector<TypeInfo::ConstPointer>* outer_;
};

// ---------------------------------------------------------------------------
// The registry's side: which hooks there are, and which have run over what
// ---------------------------------------------------------------------------

void CallableRegistry::registerHook(RegistryHook hook) {
    if (hook.ownUnit) ownHooksReady_ = false;
    placeDirective(registryHooks_, std::move(hook));
}

// Not a template over every type, which is about none in particular: its specializations are
// registered in turn.
static bool matchHook(const RegistryHook& hook, const CallableInfo& callable,
                      std::vector<TypeInfo::ConstPointer>& types) {
    return matchSignaturePattern(hook.pattern, callable, types) &&
        std::none_of(types.begin(), types.end(), [](TypeInfo::ConstPointer t) { return t->isTypeParam(); });
}

// All of them, whatever type was asked about: a batch costs an evaluator, a handler's run little.
void CallableRegistry::runOutstandingHooks() {
    std::vector<HookRun> runs;
    std::vector<TypeInfo::ConstPointer> bound;
    for (const auto& hook : registryHooks_) {
        if (hook->ownUnit && !ownHooksReady_) continue;
        const std::vector<CallableInfo*>& overloads = getOverloads(hook->pattern.name);
        for (; hook->scanned < overloads.size(); ++hook->scanned) {
            const CallableInfo* ci = overloads[hook->scanned];
            if (matchHook(*hook, *ci, bound)) runs.push_back({hook.get(), ci, bound});
        }
    }
    if (runs.empty()) return;
    if (!hookRunner_) throw std::logic_error("CallableRegistry: #on_register hooks with no Runtime to run them");
    hookRunner_(runs);
}

void CallableRegistry::runHooksForUnit(ISymbol unit) {
    std::vector<TypeInfo::ConstPointer> bound;
    for (const auto& hook : registryHooks_) {
        const std::vector<CallableInfo*>& overloads = getOverloads(hook->pattern.name);
        for (size_t i = hook->scanned; i < overloads.size(); ++i)
            if (overloads[i]->module == unit && matchHook(*hook, *overloads[i], bound))
                return runOutstandingHooks();
    }
}

bool CallableRegistry::typeHasTrait(TypeInfo::ConstPointer type, ISymbol trait, const VisibleSet& from) {
    const uint64_t bit = types_.traitBit(trait);
    if (bit == 0)
        throw std::runtime_error(std::string("Unknown trait name '") + trait.c_str() +
                                 "': no #trait here or in an imported module declares it");
    // A const type answers as the type it wraps: a bit of its own says only which `begin` this
    // registry has met.
    if ((type->flags | type->unwrap()->flags) & bit) return true;
    if (bit & types_.builtinTraitMask()) return false;

    ensureDerivedOps(type->unwrap());
    // No hook can give it, so none has to run. The answer is not kept on the type: code that sees
    // other functions gets another.
    if (types_.isTraitDerived(bit)) return meetsTraitRequirements(type->unwrap(), trait, from);
    runOutstandingHooks();
    if ((type->flags | type->unwrap()->flags) & bit) return true;
    // Whether or not one matched: this file's functions are not all registered yet either.
    if (!ownHooksReady_ && traitsGivenHere_.contains(trait))
        throw std::runtime_error(std::string("hasTrait: '") + trait.c_str() + "' of '" + type->name.c_str() +
                                 "' is given by this file's own #on_register, which cannot run while the "
                                 "file is still being read; ask inside a function, or move the "
                                 "#on_register to a module and import it");
    return false;
}

// ---------------------------------------------------------------------------
// The checker's side: the handlers of the file being compiled, and running one
// ---------------------------------------------------------------------------

static const Node* declarationOf(const Node* statement) {
    if (statement && statement->kind == NodeKind::EXPORT_DECL) return statement->exportDecl.declaration.get();
    return statement;
}

// The handlers this file declares, with every function and global of the file they reach,
// checked now rather than in their turn: the first trait asked for (a queued constructor's
// `#assert(hasTrait<K>(...))`) comes before the walk over the statements.
void TypeChecker::checkOwnHookHandlers(Program& program) {
    std::vector<ISymbol> wanted;
    for (const auto& hook : callables.registryHooks())
        if (hook->ownUnit) wanted.push_back(hook->handlerName);
    if (wanted.empty()) { ownHookCode_ = std::make_unique<Program>(); return; }

    std::unordered_multimap<ISymbol, size_t> byName;
    for (size_t i = 0; i < program.statements.size(); ++i) {
        const Node* decl = declarationOf(program.statements[i].get());
        if (!decl) continue;
        if (decl->kind == NodeKind::FUNCTION_DECL) byName.emplace(decl->functionDecl->name, i);
        else if (decl->kind == NodeKind::GLOBAL_VAR_DECL) byName.emplace(decl->globalVarDecl.name, i);
    }

    const std::function<void(const Node&)> collect = [&](const Node& n) {
        if (n.kind == NodeKind::IDENTIFIER) wanted.push_back(n.identifier.name);
        n.forEachStoredCallable([&](const CallableInfo* ci) {
            if (ci->module == unitModule_) wanted.push_back(ci->name);
        });
        // A local of one of this file's structs is destroyed by a call no node shows.
        if (n.kind == NodeKind::VAR_DECL && n.varDecl.typeInfo && n.varDecl.typeInfo->unwrap()->isStruct() &&
            n.varDecl.typeInfo->unwrap()->module == unitModule_)
            wanted.push_back(sym::KW_DESTRUCTOR);
        n.forEachChild(collect);
    };

    std::set<size_t> reached;
    const bool deferring = std::exchange(deferInlineFacts_, true);
    while (!wanted.empty()) {
        const ISymbol name = wanted.back();
        wanted.pop_back();
        const auto [from, to] = byName.equal_range(name);
        for (auto it = from; it != to; ++it) {
            if (!reached.insert(it->second).second) continue;
            Node& statement = *program.statements[it->second];
            const Node* decl = declarationOf(&statement);
            // A template is checked per specialization; only what it names is needed here.
            const bool isTemplate = decl->kind == NodeKind::FUNCTION_DECL &&
                (!decl->functionDecl->typeParams.empty() || !decl->functionDecl->valueParams.empty());
            if (!isTemplate) {
                checkStmt(statement);
                checkedSplices_.insert(&statement);
            }
            collect(statement);
        }
    }
    deferInlineFacts_ = deferring;
    callables.setOwnHooksReady();
    if (diag.hasErrors()) return;   // what they hold may not be lowered

    auto code = std::make_unique<Program>();
    for (size_t i : reached) code->statements.push_back(program.statements[i]->clone());
    ownHookCode_ = std::move(code);
}

// Runs each handler in an evaluator of its own, this checker made for it: a trait is asked while
// a file is read, inside another handler, and after an unrelated error, when the unit's own
// evaluator cannot be used.
void TypeChecker::runRegistryHandlers(const std::vector<HookRun>& runs, const Program* ownCode) {
    Program prefix;
    if (ownCode)
        for (const auto& statement : ownCode->statements) prefix.statements.push_back(statement->clone());
    // The queue is the unit's: what it holds is built where the unit's code can use it.
    startComptimeContext(prefix, false);
    if (!comptimeIR_) throw std::logic_error("#on_register: no compile-time evaluator");

    FlatMap<const RegistryHook*, Function*> compiled;
    for (const HookRun& run : runs) {
        const SourceLocation site =
            run.registered->declAst ? run.registered->declAst->getLocation() : SourceLocation();
        ComptimeEvalScope scope(syntaxArena_, ctx, diag, nullptr, site, nullptr);
        const OnRegisterTypes bound(run.types);
        if (const auto done = compiled.find(run.hook); done != compiled.end()) {
            comptimeGen_->rerunEvaluation(done->second);
            continue;
        }
        CallableInfo* handler = nullptr;
        for (CallableInfo* ci : callables.getOverloads(run.hook->handlerName))
            if (ci->module == run.hook->sourceModule) handler = ci;
        if (!handler)
            throw std::logic_error(std::string("#on_register: no handler '") + run.hook->handlerName.c_str() +
                                   "' in module '" + run.hook->sourceModule.c_str() + "'");
        auto call = Node::makeCall(Node::makeIdentifier(run.hook->handlerName), {});
        call->call.callee->identifier.inferredType = types.registerFunctionPointer(handler->signature);
        call->call.resolvedCallable = ownedCallable(handler);
        setInferredType(*call, handler->returnType());
        comptimeGen_->evaluateSyntaxSource(*call, *comptimeIR_, diag);
        compiled.emplace(run.hook, comptimeGen_->lastEvaluation());
    }
    finalizeComptimeEvals();
}

void Runtime::runRegistryHooks(const std::vector<HookRun>& runs) {
    const bool anyOwn = std::any_of(runs.begin(), runs.end(), [](const HookRun& run) { return run.hook->ownUnit; });
    const Program* ownCode = activeChecker_ ? activeChecker_->ownHookCode() : nullptr;
    if (anyOwn && !ownCode) return;   // the file's own handlers hold an error, already reported
    TypeChecker evaluator(*this, ctx, diag);
    if (activeChecker_) evaluator.setModuleName(activeChecker_->unitModule());
    evaluator.runRegistryHandlers(runs, anyOwn ? ownCode : nullptr);
    hookRanModules_.insert(evaluator.comptimeRanModules().begin(), evaluator.comptimeRanModules().end());
}
