// ============================================================================
// IRGen - GPR-First IR Generator Implementation
// ============================================================================

#include <platphorm/comptime_debug.h>    // COMPTIME_LOG (freeze/thaw tracing)
#include <platphorm/flat_map.h>
#include <platphorm/phorm_trace.h>          // getCurrentThreadId (per-thread trace line prefix)
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_freeze_begin/end (comptime materialization)
#include <platphorm/symbol_resolve.h>

#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>
#include <transphorm/compile_trace.h>        // compileTrace: the lifecycle consume's trace line
#include <transphorm/comptime_arena.h>   // g_comptimeSyntaxArena
#include <transphorm/diagnostic.h>           // DiagnosticEngine (comptime diagnostics)
#include <transphorm/environment_builder.h>
#include <transphorm/execution_context.h>
#include <transphorm/interpreter.h>
#include <transphorm/ir_core.h>              // actorChargingOn
#include <transphorm/irgen.h>
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>
#include <transphorm/opt_level.h>            // OptLevel: the build level comptime pipelines at
#include <transphorm/phorm_flags.h>          // kActorCalleeChecks
#include <transphorm/phorm_runtime.h>        // optLevelToConfig
#include <transphorm/purity_analysis.h>      // inferComponentPurity: a published body's facts
#include <transphorm/registry_debug.h>
#include <transphorm/Strng.h>
#include <transphorm/type_registry.h>

#include <transphorm/cfg/drop_callees.h>   // forEachDropImpliedCallee
#include <transphorm/cfg/pipeline.h>
//#include "cfg/transforms/reg_alloc.h"
#include <transphorm/macro_debug.h>

#include <stdexcept>
#include <exception>   // std::uncaught_exceptions
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>   // synthesizeStructCopyCtor's message


// ============================================================================
// irgen_runtime.cpp -- actor codegen + comptime evaluation + image materialization
// ============================================================================


// ============================================================================
// Actor Code Generation
// ============================================================================

void IRGen::genActorFunctionDecl(const Node& decl) {
    assert(decl.kind == NodeKind::ACTOR_FUNCTION_DECL);
    GenNodeFrame frame(this, decl);   // the opener of the body's outermost scope

    const auto& ad = decl.actorFunctionDecl;

    // Actor functions return void
    TypeInfo::ConstPointer returnType = types_.builtins().t_void;

    // Create function with actor name
    auto func = std::make_unique<Function>(ad.name, returnType);
    func->kind = FunctionKind::Actor;  // For preemption + crash recovery

    // The body takes one parameter, its environment, and binds the declared parameters from
    // it, as a coroutine function's body does: the runtime calls it with the env alone, so no
    // platform convention ever classifies an actor's parameters (genSpawnExpr builds the env
    // over the same layout). The env owns them; the body borrows.
    func->params.push_back({ISYM("__env"), types_.builtins().t_byte_ptr});
    beginEnvBody(func.get(), paramEnvLayout(ad.paramNames, ad.type), nullptr);   // runs once
    // Its own size starts the inliner's growth tally (beginEnvBody reset it to "no size", which
    // the limit reads as "no limit").
    startSuspendableGrowthTally(ad.name, ad.selfCost);

    // Actors return void -- never NRVO-eligible
    nrvoEligible_ = false;
    nrvoVarName_ = ISymbol();

    // Attribute helpers synthesized inside this actor body -- closures, lambdas, coroutines,
    // monitor thunks -- to THIS module, exactly as genFunction does for an ordinary function.
    // Otherwise anything synthesized inside an actor inherits whatever currentFnModule_ holds
    // from the previously generated function (or nothing at all): a monitor closure in a module
    // actor ends up attributed to NO module, and the JIT fails with "lower_func_id_imm32 :
    // target '<actor>_closure_L.._C..' not in dispatch table" (actor_monitor_xmod_selftest).
    //
    // `moduleName_` and not a parameter: an actor is DECLARED in the module being compiled, so
    // unlike a generic it is never specialized in a consumer, and the body itself is finalized
    // under moduleName_ a few lines below.
    currentFnModule_ = moduleName_;

    // The address-taken variables, the parameters among them homed at entry.
    if (ad.body) prescanBody(*ad.body, ad.paramNames);

    // Generate actor body
    if (ad.body) {
        genBlock(*ad.body);
    }

    // Actors implicitly return void at the end; the policy emits the
    // explicit SCOPE_END drop-elab anchor before the frame exit.
    ensureFunctionEpilogue(EpiloguePolicy::ActorScopeEnd);

    popScope();
    // The callable carries the DECLARED parameters (what a spawn site checks and packs, and what
    // the module exports), not the body's one env parameter.
    bindFunctionCallable(func.get(),
                         TypeInfo::Signature(ad.type->fields.types.begin(), ad.type->fields.types.end()),
                         moduleName_);
    finalizeFunction(std::move(func), moduleName_);
    clearCurrentFunc(__func__);
    currentBlock_ = nullptr;
}

void IRGen::emitMoveValue(VReg destAddr, VReg srcAddr, TypeInfo::ConstPointer type) {
    // The author's explicit transfer when the type has a move ctor (new-form
    // `function T(T&& src) -> T`: destAddr is the hidden return pointer).
    if (types_.hasMoveConstructor(type) && type->moveCtor) {
        emitCtorToAddr(destAddr, type->moveCtor, {srcAddr},
                       {types_.registerRvalueRef(type)}, type);
        return;
    }
    // Otherwise an implicit move: memcpy, and an owning source is zeroed so the drop
    // that still reaches it frees nothing, as is one that may not be there twice
    // (movesByCopy). Sound for a type with a copy ctor (its
    // author accepts bit-copies) and for one with no destructor; a destructor-only
    // type never gets here (the checker's consumeArgument rejects it).
    emitMemcpy(destAddr, srcAddr, type->size);
    if (!types_.movesByCopy(type)) emitInlineZero(srcAddr, type->size);
}

VReg IRGen::genSpawnExpr(const Node& expr) {
    const auto& spawn = expr.spawnExpr;

    // Get the actor function by name
    assert(spawn.actorExpr->kind == NodeKind::IDENTIFIER);
    ISymbol actorName = spawn.actorExpr->identifier.name;

    // Actor function's signature type — set by type checker on the actor identifier.
    // fields.types[0] = return type (void), fields.types[i+1] = param types.
    auto actorFuncType = spawn.actorExpr->identifier.inferredType;

    // The actor body's function, in the module that declares the actor (the checker
    // stamps it on the identifier); registered now if its body is generated later.
    TypeInfo::Signature actorSig(actorFuncType->fields.types.begin(), actorFuncType->fields.types.end());
    types_.closeNullarySignature(actorSig);
    const CallableInfo* actorFn =
        callableForFunction(actorName, std::move(actorSig), spawn.actorExpr->identifier.module);
    VReg funcPtrReg = allocGprWord();
    emit(Instr::func_addr(actorFn, funcPtrReg));

    // The arguments travel in an environment the actor owns, over the layout its body binds
    // (paramEnvLayout: by type alone, so the placeholder names here do not matter), as a
    // coroutine function's do; the runtime calls the body with the env alone.
    // Evaluated left to right into the words
    // emitEnvAllocStore takes. An owning argument is MOVED in: genConsumedArgumentAddress
    // retires every caller-side owner of it (a named local's slot, a temporary's owned slot
    // and its tracked register), and the checker (consumeArgument) marks a named one moved.
    // A non-owning one is its bytes, copied, so nothing the actor holds points into the
    // spawner's frame (the actor runs later, on another thread). The env's drop helper runs
    // the owning slots' destructors at the actor's death, however it dies.
    const size_t argCount = spawn.args.size();
    const EnvironmentLayout envLayout =
        paramEnvLayout(std::vector<ISymbol>(argCount), actorFuncType);
    std::vector<VReg> valueRegs;
    for (size_t i = 0; i < argCount; ++i) {
        const Node& arg = *spawn.args[i];
        TypeInfo::ConstPointer paramType = envLayout.types[i];
        if (envLayout.destructors[i]) {
            valueRegs.push_back(genConsumedArgumentAddress(arg, paramType));
        } else if (!paramType->isAddressCarried()) {
            // A register-carried value travels as its bits in a GPR word (envValueWord).
            VReg v = genExpr(arg, nullptr, NO_REG);
            if (types_.isFloatingPoint(paramType)) {
                VReg bits = allocGprFor(paramType);
                emit(Instr::movq_rx(bits, v));
                freeXmm(v);
                v = bits;
            }
            valueRegs.push_back(v);
        } else if (paramType->size <= 8) {
            // A small buffer travels as its BYTES (its value is its address).
            VReg addr = genArgumentAddress(arg, paramType);
            VReg bytes = allocGprFor(paramType);
            emitLoad(bytes, addr, 0, static_cast<uint8_t>(paramType->size), false);
            freeGpr(addr);
            valueRegs.push_back(bytes);
        } else {
            // Over 8 bytes: the address emitEnvAllocStore copies from.
            valueRegs.push_back(genArgumentAddress(arg, paramType));
        }
    }
    VReg envReg = emitEnvAllocStore(envLayout, valueRegs);
    const CallableInfo* envDropFn = nullptr;
    if (envLayout.hasOwningCaptures()) {
        envDropFn = genEnvDropFn(literalFunctionName("spawn", expr, spawnCounter_), envLayout);
    }
    VReg envDropReg = emitHelperAddr(envDropFn);

    // interp pointer = 0 (JIT mode marker; interpreter intrinsic will pass `this`)
    VReg interpReg = allocGprWord();
    emit(Instr::mov_ri(interpReg, 0));

    // stackKB — per-spawn fiber stack size from `spawn<N>(...)`. 0 means
    // the runtime falls back to ACTOR_STACK_SIZE (default 16 KB or whatever
    // PHORM_ACTOR_STACK_KB sets at process start).
    VReg stackKBReg = allocGprFor(types_.builtins().t_i64);
    emit(Instr::mov_ri(stackKBReg, static_cast<int64_t>(spawn.stackSizeKB)));

    // Record this site's budget for the stack analysis while the constant is
    // still attributable to it. Post-regalloc the MOV_RI above is a physical
    // register the allocator has reused, so the value cannot be traced back to
    // this spawn then. MINIMUM across sites: spawn<8> elsewhere still binds. Keyed by the
    // actor's one function name (qualifiedCallName), which the analysis reads: the bare name
    // missed every actor declared in a module, and the analysis reported the default 16 KB.
    if (ir_) {
        const ISymbol key = qualifiedCallName(actorFn);
        auto it = ir_->actorSpawnStackKB.find(key);
        if (it == ir_->actorSpawnStackKB.end() || spawn.stackSizeKB < it->second)
            ir_->actorSpawnStackKB[key] = spawn.stackSizeKB;
    }

    // The actor's name, for the runtime's report when it dies abnormally.
    VReg nameReg = genStringLiteral(actorName);

    // __actor_spawn(funcPtr, interp, env, envDrop, stackKB, name) -> int64
    auto& b = types_.builtins();
    std::vector<VReg> callArgRegs = {funcPtrReg, interpReg, envReg, envDropReg, stackKBReg, nameReg};
    std::vector<TypeInfo::ConstPointer> callArgTypes = {b.t_byte_ptr, b.t_byte_ptr, b.t_byte_ptr, b.t_i64, b.t_i64, b.t_char_ptr};

    VReg resultReg = allocGprWord();   // actor<T> handle (declared int64)
    emit(Instr::call(callables_.builtins().actor_spawn, callArgRegs, std::move(callArgTypes), resultReg, false, currentScopeId(), nullptr));
    // Override callReturnType to the spawn expression's actual actor<T>
    // type (type checker set this on the SPAWN_EXPR node). The callable's
    // intrinsic signature declares int64 so ABI lowering stays correct,
    // but drop elaboration needs the real actor<T> type so it can track
    // this CALL as an owning allocation and emit a DROP at scope exit.
    // Without this, an actor<T> local parked on receive() with its handle
    // out of scope would never be killed — waitForCompletion hangs.
    if (expr.spawnExpr.inferredType) {
        currentBlock_->instructions.back().callReturnType =
            expr.spawnExpr.inferredType;
    }

    // Free registers
    freeGpr(funcPtrReg);
    freeGpr(interpReg);
    freeGpr(envReg);
    freeGpr(envDropReg);
    freeGpr(stackKBReg);
    freeGpr(nameReg);

    return resultReg;
}

VReg IRGen::genSelfExpr(const Node& /*expr*/) {
    // self() -> __actor_self()
    VReg resultReg = allocGprWord();   // actor handle
    std::vector<VReg> argRegs = {};
    std::vector<TypeInfo::ConstPointer> argTypes = {};
    emit(Instr::call(callables_.builtins().actor_self, argRegs, std::move(argTypes), resultReg, false, 0, nullptr));
    return resultReg;
}

// The reduction charge for one loop-head crossing. Flat; the [actors][preemption]
// tests' counts (5 / 250 / 30) follow from it. It is passed as an argument so a
// per-loop body cost would change only what IRGen computes, not the runtime.
static constexpr int64_t kFlatReductionCost = 100;

void IRGen::emitPreemptionCheck() {
    // The global-init function and the freeze/thaw pair run once at startup or
    // under the COMPTIME interpreter, never inside an actor, so a check there
    // buys nothing -- and the `#run` capture path (genRunExpr ->
    // emitCapturedValue) is not a context where allocating a fresh scratch
    // register is valid.
    const bool isStartupFunc = ir_ && (currentFunc_ == ir_->initFunction ||
                                       currentFunc_ == ir_->thawFunction ||
                                       currentFunc_ == ir_->finiFunction);
    // Actor bodies ONLY. Loops in functions an actor merely CALLS are handled by
    // Ssa::ReductionCost, which inserts a check once actor-reachability is known
    // -- IRGen is per-function and runs before any call graph exists, so it
    // cannot make that decision here. Emitting everywhere and stripping later
    // would leave a test harness that drives the pipeline directly (and never
    // strips) seeing a MOV_RI + CALL in every loop.
    (void)isStartupFunc;
    if (currentFunc_ && currentFunc_->isActor() && actorChargingOn()) {
        // Materialize the cost into a register argument rather than stashing it
        // on the CALL. That matters for the module cache: `callArgs` and a
        // MOV_RI's `imm` are both serialized by ir_serialization.cpp, so the
        // charge round-trips through a .pmod like any ordinary instruction. A
        // value hidden in a non-serialized CALL field would degrade to 0 for
        // every imported module while script-compiled actors kept working.
        VReg costReg = allocGprFor(types_.builtins().t_i32);
        emit(Instr::mov_ri(costReg, kFlatReductionCost));
        std::vector<VReg> argRegs = {costReg};
        std::vector<TypeInfo::ConstPointer> argTypes = {types_.builtins().t_i32};
        emit(Instr::call(callables_.builtins().check_preempt, argRegs, std::move(argTypes), NO_REG, false, 0, nullptr));
        freeGpr(costReg);
    }
}

// ============================================================================
// Compile-Time Evaluation (#run / #assert)
// ============================================================================

void IRGen::pipelineAllFunctions(IR& target, int optLevel, const FlatSet<Function*>* roots) {
    PROFILE("pipelineAllFunctions");
    auto config = optLevelToConfig(static_cast<OptLevel>(optLevel));
    config.rodata = &target.rodata;
    config.context = &target.ctx;

    // The allocator is a build-wide choice, not per-pipeline-call: mixing SSA
    // and legacy within one build is incoherent. Key the choice on the BUILD
    // level (optLevel_, set from the module/run level) rather than this
    // `optLevel` arg, so it stays uniform even if a caller ever passes a
    // different one: an O1+ build uses SSA everywhere incl. comptime; only an
    // O0 build with PHORM_SSA_REGALLOC=0 uses legacy.
    // Same guard as the main pipeline, from the one shared helper. Legacy is
    // an -O0-only fast path.
    config.useSsaRegalloc = ssaRegallocAtOptLevel(optLevel_);

    // Central hook: build any pending lifecycle bodies (struct glue and ctors,
    // enum __dtor_/__copy_/__move_) into this IR before pipelining. Every comptime evaluation
    // (#run, module/global initializers, #inline operators, macros, ...) routes
    // its throwaway IR through here before handing it to the interpreter, so the
    // synthesized bodies must be present + pipelined or those calls fail to link.
    // Newly-registered enums (e.g. generic specializations minted between comptime
    // evals) are picked up by the next pipelineAllFunctions on the same ir_. The
    // main runtime IR also gets these via runPipeline.
    //
    // Skip on a comptime evalGen whose base IR already holds the lifecycle (module-
    // compile path): synthesizing here would build a duplicate into the throwaway
    // that overwrites the base's linked body and then gets nulled by the dangling
    // cleanup. The evalIR links to the base's body via callable->function instead.
    // With a cross-target base IR, the pending queue belongs to the
    // target. The host evaluator needs only the closure below. Draining
    // unrelated types here can require target-only constructors to run
    // on the host during an otherwise independent macro expansion.
    const bool drainLifecycle = !baseHasLifecycle_ && !comptimeBaseIR_;
    if (kLifecycleDebug)
        fprintf(stderr, "[LIFECYCLE] pipelineAllFunctions: baseHasLifecycle=%d pending=%d -> %s\n",
                (int)baseHasLifecycle_, (int)callables_.hasPendingLifecycle(),
                drainLifecycle ? "run synthesizeLifecycle" : "SKIP synthesizeLifecycle");
    if (drainLifecycle) { PROFILE("pipelineAll::synthesizeLifecycle"); synthesizeLifecycle(target); }
    // Include implicit drops and buffer glue, even when the evaluator
    // does not own the pending queue.
    { PROFILE("pipelineAll::lifecycleClosure");
      buildLifecycleClosure(target, LifecycleHome::Anywhere); }

    // The CALL/FUNC_ADDR closure for comptime evals: materialize the imports
    // the throwaway eval IR references (sigil/macro handlers, #run, destructor validation)
    // before may-suspend/drop-elab. Guarded to the IR this IRGen owns; no-op unless kLazyIr.
    // This closure is ALSO the sole linker of a program's imported bodies (there is no eager
    // whole-module import), so without it a runtime CALL to an imported fn (e.g.
    // string@char*) hits "function body not linked".
    // Running here (before the per-function pipeline loop below) means the pulled bodies get pipelined.
    if (ir_ == &target) materializeReachableImports();

    // Inter-procedural may-suspend analysis runs before any per-function
    // pass so drop-elab can detect indirect suspend points through
    // net module wrappers (net.io_read -> _io_read, etc.).
    { PROFILE("pipelineAll::computeMaySuspend");
      computeMaySuspendAttributes(target, callables_); }

    // Pipeline initFunction if needed
    if (target.initFunction && !target.initFunction->isPipelined()) {
        PROFILE("pipelineAll::initFunction");
        auto cfg = CFG::build(*target.initFunction);
        if (cfg) {
            runPipeline(callables_, *cfg, config);
        }
        target.initFunction->markPipelined();
    }

    // Pipeline all unpipelined functions. Indexed iteration so any
    // sibling functions a pass synthesizes mid-loop (e.g. drop-elab
    // generating __frame_dtor_<body> after collecting suspend liveness)
    // are picked up in the same pass without invalidating iterators
    // when target.functions reallocates.
    // Per-function pipeline body (indexed loop below so a pass synthesizing siblings mid-loop is picked
    // up). The comptime-demand probe records whether each locally-pipelined fn had published bytes to
    // consume (0 in practice -- the comptime's own specs; see the own-spec-pipeline report line). Not
    // fanned onto the WS pool: the comptime pipeline is a serial stream of size-1 batches (one fn per
    // graft), so there is nothing to parallelize.
    // A cross-module spec builds as a keyed job that publishes it (ModuleLoader::buildInSpecJob):
    // a consumer arriving mid-build waits for this build instead of making its own.
    // ONLY WHAT THE EVALUATION REACHES, given `roots`. Pipelining the whole IR made a module-level
    // #assert pipeline every function of its module defined above it, serially, inside the front
    // end every importer waits for: json's two asserts call a quote scan and `stringify`, and
    // pipelined 39 and then 142 functions, 0.9 s of json's front end, on the path of every module
    // importing it. What they do not reach is left to the module's backend, which pipelines it in
    // parallel. `deferred`: unpipelined at entry and not a root. What pipelining creates (lifecycle
    // glue, frame destructors, materialized imports) is not in it and is pipelined as before.
    FlatSet<const Function*> deferred;
    FlatSet<const Function*> atEntry;
    if (roots) {
        for (const auto& f : target.functions) {
            if (!f) continue;
            atEntry.insert(f.get());
            if (!f->isPipelined() && !roots->count(f.get())) deferred.insert(f.get());
        }
    }
    // A deferred function that something needed turns out to reach -- a callee, a function whose
    // address is taken, a destructor drop elaboration implies -- is needed after all: out of
    // `deferred`, so the next sweep pipelines it. Walked from the roots and from what this call
    // created. True if it took any out.
    auto undeferReached = [&] {
        if (deferred.empty()) return false;
        std::vector<Function*> work;
        FlatSet<const Function*> seen;
        for (Function* r : *roots)
            if (seen.insert(r).second) work.push_back(r);
        for (const auto& f : target.functions)
            if (f && !atEntry.count(f.get()) && seen.insert(f.get()).second) work.push_back(f.get());
        bool any = false;
        auto visit = [&](Function* c) {
            if (!c || !seen.insert(c).second) return;
            if (deferred.erase(c)) any = true;
            work.push_back(c);
        };
        while (!work.empty()) {
            Function* f = work.back();
            work.pop_back();
            for (Function* c : directCallees(*f)) visit(c);
            for (Function* c : dropImpliedCallees(*f, types_)) visit(c);
            // A function's address is a call to come (demandCompileRunCallees' rule): a lambda's
            // or closure's body, a comparator handed to a sort, is reached only through one.
            for (const auto& blk : f->blocks)
                if (blk)
                    for (const auto& in : blk->instructions)
                        if (in.op == OpRegistry::FUNC_ADDR && in.callTarget) visit(linkedFunction(in.callTarget));
        }
        return any;
    };
    undeferReached();

    FlatSet<const Function*> publishedInJob;
    auto pipelineFn = [&](Function* func) {
        if (!func || func->isPipelined() || deferred.count(func)) return;
        if (compile_timing::inComptimeDemand() && !func->module.empty()) {
            const SpecEntry* e = ModuleLoader::specGetForWait(func->module, func->mangledName());
            compile_timing::recordComptimePipelinedFn(e && e->pipelined.load(std::memory_order_acquire));
        }
        auto build = [&] {
            auto cfg = CFG::build(*func);
            if (cfg) runPipeline(callables_, *cfg, config);
            func->markPipelined();
            inferComponentPurity({func});   // published with its final body's facts
        };
        if (!publishesBuilt(func)) {   // the sandbox's own unit: built for the eval, never published
            build();
            return;
        }
        if (ModuleLoader::buildInSpecJob(moduleName_, target, func, SpecSite::Comptime, build)) publishedInJob.insert(func);
    };
    // Repeated while a sweep's pipelined bodies reach a deferred function (undeferReached); once
    // without `roots`, where nothing is deferred.
    do {
    {
        PROFILE("pipelineAll::unpipelinedSet");
        std::vector<Function*> set;
        for (const auto& f : target.functions)
            if (f && !f->isPipelined() && !deferred.count(f.get())) set.push_back(f.get());
        traceFrontEndBuild(specSiteName(SpecSite::Comptime), target, set);
    }
    { PROFILE("pipelineAll::perFuncLoop1");
    for (size_t i = 0; i < target.functions.size(); ++i) pipelineFn(target.functions[i].get());
    }

    // The DROP-destructor closure for comptime evals: after drop-elab, to pull destructor bodies
    // that drop-elab newly referenced (same reason as the CALL closure above).
    if (ir_ == &target) materializeReachableImports();

    // After every body has been pipelined, drop-elab has populated
    // Function::suspendPoints on each coroutine / actor body. Synthesize
    // a __frame_dtor_<bodyName> sibling per body, then run a second
    // pipeline pass to lower the new functions.
    { PROFILE("pipelineAll::synthFrameDtors");
      synthesizeFrameDestructors(target);
      synthesizeTlsInitializers(target);
      synthesizeTlsDestructor(target); }
    { PROFILE("pipelineAll::perFuncLoop2");
    for (size_t i = 0; i < target.functions.size(); ++i) {
        Function* func = target.functions[i].get();
        if (!func || func->isPipelined() || deferred.count(func)) continue;
        auto cfg = CFG::build(*func);
        if (cfg) {
            runPipeline(callables_, *cfg, config);
        }
        target.functions[i]->markPipelined();
    }
    }
    } while (undeferReached());

    // Canonical spec-store publish -- the SAME process the flood BE job runs
    // (parallel_compiler.cpp), applied at this ad-hoc/comptime build site. A
    // cross-module specialization (e.g. reserve@Array<char>, homed in `array`)
    // instantiated + built here -- inside a #run comptime wrapper, a global/init
    // eval, or the top-level program -- must publish its FunctionPayload to its
    // template module's specBytes, or a later consumer that serves a body calling
    // it finds nothing (the owner store never built it) and cannot link. Publishing
    // is keyed by (templateModule, mangled) and idempotent (publishing CAS), so it
    // composes with the flood: whichever builder finishes first fills the entry.
    // Published with the facts of their final bodies, as the backend publishes a component.
    //
    // Over the WHOLE IR every time, on a persistent comptime IR too (one wrapper more per macro
    // expansion or backtick literal). It is not the batch's to do alone: an earlier function's
    // facts change as the IR grows (a callee's body arrives later). Tried 2026-11-15 with a
    // cross-check against this pass, which 54 self-test runs tripped: `fmt_min.__phorm_init`
    // gained alwaysTerminates later, an earlier `__run_5` LOST it (the batch would have kept
    // the stale, stronger fact), and `gl_kit.has_handler` read NEITHER inferred alone and PURE
    // with the rest. What keeps it cheap is that the inference reads each pipelined body once
    // (Function::puritySummary), so this call solves the graph over kept summaries.
    {
        PROFILE("pipelineAll::tailPurity");
        // Not the deferred: unpipelined, they are the backend's to infer and publish, with the
        // bodies it builds.
        std::vector<Function*> all;
        for (const auto& fn : target.functions)
            if (!deferred.count(fn.get())) all.push_back(fn.get());
        inferComponentPurity(all);
    }
    { PROFILE("pipelineAll::tailPublish");
    for (const auto& fn : target.functions)
        if (fn && !deferred.count(fn.get()) && !publishedInJob.count(fn.get()) && publishesBuilt(fn.get()))
            ModuleLoader::maybePublishSpec(moduleName_, target, fn.get(), SpecSite::Comptime);
    }
}

void IRGen::synthesizeFrameDestructors(IR& target) {
    // Snapshot count up-front; the helper appends to target.functions.
    // We only want to consider the ORIGINAL bodies, not any frame dtor
    // we synthesized in this same call (those have empty suspendPoints
    // anyway, so re-checking them is just wasted work).
    size_t initialCount = target.functions.size();
    for (size_t i = 0; i < initialCount; ++i) {
        Function* body = target.functions[i].get();
        if (!body || body->suspendPoints.empty()) continue;
        // A body served with its suspend points (module_writer's trailer) is given its destructor
        // here as one built here is -- unless the destructor is linked already (served too).
        // actor-reach-debug: each suspendable body's destructor decision, served bodies included,
        // which is what tells whether a module's output carries a body's destructor.
        const Function* linkedDtor = frameDtorOf(*body, callables_);
        actorChargeTrace("[FRAME-DTOR] %s fn=%s@%p module=%s points=%zu pipelined=%d imported=%d",
                         linkedDtor ? "linked-already" : "synthesized", body->name.c_str(), (void*)body,
                         moduleName_.empty() ? "-" : moduleName_.c_str(), body->suspendPoints.size(),
                         (int)body->isPipelined(), (int)body->imported);
        if (linkedDtor) continue;
        synthesizeFrameDestructor(*body, target);
    }
}

// `__tls_dtor` -- this module's per-thread teardown, run on the thread itself
// at thread exit.
//
//   __tls_dtor(byte* segPtr) -> void
//
// `segPtr` is this MODULE's slice of the per-thread block, i.e.
// block + tlsBase[module], so every offset inside is the same module-local
// number the IR already carries. The caller does the base arithmetic, exactly
// as the GLOBAL_ADDR resolver does for the globals buffer -- a module's own
// code never learns where its segment landed.
//
// Slots are destroyed in REVERSE declaration order, matching every other RAII
// teardown in the language.
//
// This is a synthesized PHORM function, not a C++ walk over a table, because
// TLS destructors ARE Phorm code and need a live
// execution context to run on. Being an ordinary Function also means DROP
// lowering, the JIT, and the interpreter all handle it with no special cases,
// and `emitFieldOp(DESTROY)` brings struct recursion, enum tag dispatch and
// buffer iteration along for free.
// `__tls_init_<name>` -- one per lazily-constructed threadlocal.
//
//   __tls_init_<name>(byte* slot) -> void
//
// Runs that variable's initializer INTO `slot`, which is the caller's already
// resolved per-thread address. Body mirrors generateInitFunction's per-global
// emission exactly -- converting-constructor path, or evaluate-and-store plus
// a field copy when the type needs construction -- with the one difference
// that the destination is a parameter instead of a GLOBAL_ADDR, because for a
// threadlocal there is no single address to bake.
//
// A separate function per variable, rather than one per module, because the
// guard is per VARIABLE: first touch of `a` must not construct `b`.
void IRGen::synthesizeTlsInitializers(IR& target) {
    std::vector<size_t> lazy;
    for (size_t i = 0; i < target.tlsGlobals.variables.size(); ++i) {
        const auto& gv = target.tlsGlobals.variables[i];
        if (!gv.module.empty() || !gv.initNode) continue;
        lazy.push_back(i);
    }
    if (lazy.empty()) return;

    auto& b = types_.builtins();
    TypeInfo::ConstPointer voidType = b.t_void;
    TypeInfo::ConstPointer bytePtrType = b.t_byte_ptr;

    // Seed the globals map from the IR. This pass can run on a FRESH IRGen --
    // the parallel backend constructs one purely to synthesize bodies -- whose
    // globals_ is empty, so an initializer mentioning any global would fail to
    // resolve. generateInitFunction restores the map for the same reason before
    // it emits global initializers.
    for (const auto& gv : target.globals.variables) {
        GlobalInfo info;
        info.offset = static_cast<int32_t>(gv.offset);
        info.type = gv.type;
        info.isConst = gv.isConst;
        declareGlobal(gv.name, gv.module, info);
    }
    for (const auto& gv : target.tlsGlobals.variables) {
        GlobalInfo info;
        info.offset = static_cast<int32_t>(gv.offset);
        info.type = gv.type;
        info.isThreadlocal = true;
        info.tlsGuardOffset = gv.tlsGuardOffset;
        declareGlobal(gv.name, gv.module, info);
    }

    for (size_t idx : lazy) {
        // Re-read through the vector each iteration: genExpr below can append
        // globals (float/double constants) and reallocate it.
        TypeInfo::ConstPointer type = target.tlsGlobals.variables[idx].type;
        ISymbol varName = target.tlsGlobals.variables[idx].name;
        const Node* initNode = target.tlsGlobals.variables[idx].initNode.get();
        if (!type || !initNode) continue;

        auto savedCtx = saveContext();

        ISymbol nameSym = ISymbol::intern(std::string("__tls_init_") + varName.c_str());
        auto func = std::make_unique<Function>(nameSym, voidType);
        func->params.push_back({ISYM("slot"), bytePtrType});

        IR* savedIr = beginSynthesizedFunction(func.get(), target);

        VReg slotReg = allocGprWord();   // the slot's ADDRESS, not a typed value
        func->paramVirtRegs = {slotReg};

        auto initType = getExprType(*initNode);
        CallableInfo* convertCtor = callables_.findConvertingConstructor(type, initType);

        if (convertCtor) {
            emitInlineZero(slotReg, type->size);
            TypeInfo::ConstPointer argType = nullptr;
            bool fromData = false;
            VReg initReg = genConvertSource(*initNode, initType, convertCtor, &argType, &fromData);
            emitCtorToAddr(slotReg, convertCtor, {initReg}, {argType}, type);
            freeGpr(initReg);
        } else {
            VReg result = genExpr(*initNode, type, NO_REG);
            emitStoreToGlobal(slotReg, result, type);
            freeGpr(result);
            // Same rule as a global's runtime init: an expression that does
            // not already own its storage leaves borrowed references behind,
            // so deep-copy the fields.
            if (types_.needsConstruction(type) && !isOwnedExpression(initNode->kind))
                emitFieldCopy(slotReg, slotReg, 0, type);
        }

        genFrameExit(NO_REG, false);
        finalizeFunction(std::move(func), moduleName_);
        endSynthesizedFunction(savedIr, std::move(savedCtx));
    }
}

void IRGen::synthesizeTlsDestructor(IR& target) {
    // Built once: a module builds it before publishing its interface (publishExportedLifecycle),
    // and the backend tail asks again.
    if (target.tlsDtorFunction) return;
    // Own threadlocals only; a dep's segment is torn down by the dep's own
    // __tls_dtor, so destroying it here would be a double free.
    std::vector<const GlobalVariable*> slots;
    for (const auto& gv : target.tlsGlobals.variables) {
        if (!gv.module.empty()) continue;
        if (!gv.type || !types_.needsCleanup(gv.type)) continue;
        slots.push_back(&gv);
    }
    if (slots.empty()) return;   // nothing to tear down -- emit no function

    auto savedCtx = saveContext();

    auto& b = types_.builtins();
    TypeInfo::ConstPointer voidType = b.t_void;
    TypeInfo::ConstPointer bytePtrType = b.t_byte_ptr;

    ISymbol nameSym = ISymbol::intern("__tls_dtor");
    auto func = std::make_unique<Function>(nameSym, voidType);
    func->params.push_back({ISYM("segPtr"), bytePtrType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg segReg = allocGprWord();   // segment base ADDRESS
    func->paramVirtRegs = {segReg};

    for (size_t i = slots.size(); i-- > 0; ) {
        emitFieldOp(segReg, static_cast<int32_t>(slots[i]->offset),
                    slots[i]->type, FieldOp::DESTROY);
    }

    genFrameExit(NO_REG, false);
    target.tlsDtorFunction = func.get();
    finalizeFunction(std::move(func), moduleName_);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

void IRGen::synthesizeFrameDestructor(Function& body, IR& target) {
    // Save IRGen context (we're between function bodies).
    auto savedCtx = saveContext();

    auto& b = types_.builtins();
    TypeInfo::ConstPointer voidType = b.t_void;
    TypeInfo::ConstPointer i32Type = types_.get(ISYM("i32"), sym::BUILTIN);
    TypeInfo::ConstPointer bytePtrType = b.t_byte_ptr;

    // __frame_dtor_<bodyName>(i32 suspendId, byte* framePtr) -> void
    ISymbol nameSym = frameDtorMangledName(body);

    auto func = std::make_unique<Function>(nameSym, voidType);
    func->kind = FunctionKind::FrameDtor;
    func->params.push_back({ISYM("suspendId"), i32Type});
    func->params.push_back({ISYM("framePtr"), bytePtrType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg suspendIdReg = allocGprFor(i32Type);
    VReg framePtrReg  = allocGprFor(bytePtrType);
    func->paramVirtRegs = {suspendIdReg, framePtrReg};

    // Exit block — single epilogue + RET, jumped to from every case.
    BasicBlock* exitPtr = createBlock(ISYM("exit"));

    // Per-suspend-point linear dispatch:
    //   for each pt in body.suspendPoints {
    //       if (suspendId == pt.suspendId) {
    //           destroy each live slot;
    //           jmp exit;
    //       }
    //   }
    //   jmp exit;        // fallthrough — no match (suspendId == -1 or
    //                    //                       unknown ID)
    //
    // A binary search would be faster for many points but suspends per
    // body are typically <10 — linear is simpler and the cleanup path
    // is rare anyway (only fires on destroy-while-suspended).
    for (const auto& pt : body.suspendPoints) {
        BasicBlock* casePtr = createBlock(
            ISymbol::intern("case_" + std::to_string(pt.suspendId)));
        BasicBlock* nextPtr = createBlock(
            ISymbol::intern("after_" + std::to_string(pt.suspendId)));

        emit(Instr::cmp_ri(suspendIdReg, pt.suspendId));
        emit(Instr::je(casePtr));
        emit(Instr::jmp(nextPtr));
        addSuccessor(currentBlock_, casePtr);
        addSuccessor(currentBlock_, nextPtr);

        // Case body: destroy each live slot via emitFieldOp (handles
        // struct field recursion, enum tag dispatch, buffer iteration,
        // and leaf destructor calls uniformly).
        setCurrentBlock(casePtr);
        for (const auto& slot : pt.liveSlots) {
            emitFieldOp(framePtrReg, slot.stackOffset, slot.type,
                        FieldOp::DESTROY);
        }
        emit(Instr::jmp(exitPtr));
        addSuccessor(currentBlock_, exitPtr);

        setCurrentBlock(nextPtr);
    }

    // Fallthrough after the last check — no suspend ID matched.
    emit(Instr::jmp(exitPtr));
    addSuccessor(currentBlock_, exitPtr);

    // Epilogue + RET.
    setCurrentBlock(exitPtr);
    genFrameExit(NO_REG, false);

    // finalizeFunction registers the callable, assigns funcId, and
    // pushes the function into ir_->functions (== target.functions
    // because beginSynthesizedFunction pointed ir_ at target).
    finalizeFunction(std::move(func), body.module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

IR* IRGen::beginModuleIR() {
    // Pre-create the module IR before typecheck so it can serve as the comptime
    // base AND receive enum lifecycle bodies during typecheck. generate() reuses
    // heldIR_ instead of allocating its own, then std::moves it out.
    heldIR_ = std::make_unique<IR>(ctx_);
    ir_ = heldIR_.get();
    return ir_;
}

// Enum-lifecycle synthesis is traced via the registry Flag kLifecycleDebug
// (PHORM_LIFECYCLE_DEBUG=1 / --flag lifecycle-debug). It pairs with the [CALLABLES]
// registration trace to catch the registered-but-never-synthesized case (a null
// callable->function that makes an enum drop a silent no-op / leak).

void IRGen::synthesizePendingLifecycle() {
    // Drain any enums registered since the last call into the pre-created module IR
    // AND pipeline them, so the comptime interpreter can execute them and they land
    // in the .pmod at the module's opt level (runPipeline later skips them as already
    // pipelined). pipelineAllFunctions' first step is synthesizeLifecycle, so a
    // single call both builds and pipelines the new dtor/copy bodies. Guard on
    // pending being non-empty so this is a no-op (not a full pipelineAllFunctions
    // pass over the base IR) on the many evals that register no new enum.
    bool has = callables_.hasPendingLifecycle();
    if (kLifecycleDebug)
        fprintf(stderr, "[LIFECYCLE] synthesizePendingLifecycle: ir_=%p pending=%d\n",
                (void*)ir_, (int)has);
    if (ir_ && has) pipelineAllFunctions(*ir_, optLevel_, nullptr);
}

// A PMOD MUST NOT SHIP A CALLER WHOSE CALLEE IS RESIDENT NOWHERE. This enforces that for the one
// callee class where it can happen: a SYNTHESIZED lifecycle member (deep copy ctor, move ctor,
// managed-field dtor glue).
//
// Those members are registered when something first NEEDS one, and built when something QUEUES the
// type for the synthesizeLifecycle drain. Those are two separate events, and the demand can arrive
// without the queueing: `Array@Array<DfaState>*` is a cross-module specialization whose body copies
// its elements, so building it registers `regex_native.DfaState@DfaState*` to give that CALL a
// target. The module adopts the specialization it asked for, so its pmod carries the CALLER.
// Nothing ever queues DfaState, because nothing in regex_native's own source copies a DfaState --
// and registerAllLifecycle, which would have queued it, runs at IRGen::generate's START, where
// needsCleanup(DfaState) is still false (its `int[]` field's destructor is not registered yet).
// So the callee has a CallableInfo and no body in any IR, and every consumer of that pmod dies with
//   CALL: no callTarget for 'regex_native.DfaState@DfaState*'
//
// So: walk the CALLs of the IR that is about to be serialized and requeue the type of every
// synthesized lifecycle callee whose body is not in THIS IR. The following synthesizeLifecycle
// drain then builds it here, where it will actually be written. Two properties make that safe:
// the walk only reaches members this IR genuinely calls, and `synthesized` bodies are a pure
// function of the type layout, so building one is always correct (never true of hand-written code).
//
// The gap is common and silent; it becomes a crash only when the missing callee is EXECUTED from
// an imported body, which additionally needs the type to be copied nowhere in its own module and
// reached only through an imported container -- so the consumer's own on-demand glue path never
// fires, that path matching `__dtor_`/`__copy_` names while a struct ctor carries the regular
// `T@T*`.
//
// Diagnosing a recurrence: PHORM_LIFECYCLE_DEBUG prints a line per requeue, and a PHORM_PMOD_DEBUG
// "writeIR: pmod=X ir=<p> N functions (filtered from M)" tells you which IR actually became the
// pmod. Note PHORM_FORCE_RECOMPILE=1 MASKS this whole class, because then the process that needs
// the body is the one that built it.
//
// A BUFFER's glue is the second class, and the one that makes this a closure rather than a repair:
// its bodies are never queued at registration (registerBufferLifecycle), so this is where every
// buffer glue a module or program calls or drops gets built. A glue body can call another (a
// buffer of buffers), and a DROP becomes its destructor's CALL only mid-pipeline, after this has
// run -- so the walk reads the destructors drop elaboration will call (forEachDropImpliedCallee,
// the edges the flood orders by) and repeats until a walk finds nothing missing.
void IRGen::buildLifecycleClosure(IR& target, LifecycleHome home) {
    FlatSet<const TypeInfo*> built;
    for (;;) {
        std::vector<TypeInfo::ConstPointer> fresh;
        for (TypeInfo::ConstPointer t : missingLifecycleTypes(target, home)) {
            // A type queued once and still missing a body means the drain cannot build that
            // member; going round again would never end.
            if (!built.insert(t).second)
                throw std::runtime_error(std::string("buildLifecycleClosure: '") + t->traceName()
                    + "' still lacks a lifecycle body its callers need after the drain built it");
            fresh.push_back(t);
        }
        if (fresh.empty()) return;
        if (home != LifecycleHome::Anywhere) {
            callables_.requeuePendingLifecycle(fresh);
            synthesizeLifecycle(target);
        } else {
            // Only the types found: a comptime eval IR over a base IR must not drain the queue,
            // which is the base's (setBaseHasLifecycle).
            Function* savedFunc = currentFunc_;
            for (TypeInfo::ConstPointer t : fresh) synthesizeTypeLifecycle(t, target);
            currentFunc_ = savedFunc;
        }
    }
}

std::vector<TypeInfo::ConstPointer> IRGen::missingLifecycleTypes(IR& target, LifecycleHome home) {
    // ci -> owning type, for the four synthesized members and a buffer's glue. Built once; a type
    // carries at most one of each, so the map is small and unambiguous. A member exported by its
    // home is in the home's pmod, never this one's.
    FlatMap<const CallableInfo*, TypeInfo::ConstPointer> memberOf;
    types_.forEachType([&](ISymbol, ISymbol, TypeInfo::ConstPointer t) {
        if (!t) return;
        const bool bufferGlue = t->kind == TypeInfo::Kind::BUFFER;
        // Glue no queue builds for the final program: an enum's members, and a struct's
        // destructor when it is `__dtor_` glue rather than the user's own destructor.
        auto programGlue = [&](const CallableInfo* ci) {
            if (home != LifecycleHome::Program) return false;
            if (t->kind == TypeInfo::Kind::ENUM) return true;
            return t->kind == TypeInfo::Kind::STRUCT && ci == t->destructor_ && ci != t->userDestructor_;
        };
        for (const CallableInfo* ci : {t->destructor_, t->copyCtor, t->moveCtor, t->defaultCtor})
            if (ci && (ci->synthesized || bufferGlue || programGlue(ci)) && !ci->homeExport
                && ci->kind == CallableInfo::ImplKind::FUNCTION)
                memberOf.emplace(ci, t);
    });
    std::vector<TypeInfo::ConstPointer> missing;
    if (memberOf.empty()) return missing;

    FlatSet<const TypeInfo*> seen;
    auto check = [&](const CallableInfo* callee) {
        auto it = memberOf.find(callee);
        if (it == memberOf.end()) return;
        const CallableInfo* ci = it->first;
        const bool hadForeignBody = linkedFunction(ci) != nullptr;
        if (home == LifecycleHome::Anywhere) {
            if (hadForeignBody) return;
        } else {
            // The test IS the invariant: is this callee's body in the IR we are about to
            // serialize? The usual hit has `function == nullptr` (registered, never built
            // anywhere), the case described above. A non-null `function` means the body sits in
            // an IR this one will not write -- a discarded specialization scratch or a comptime
            // evalIR, all of which share this Runtime's one registry -- and then the pointer has
            // to be cleared or the drain's own `function == nullptr` guard skips the type. Both
            // states get the same repair, and the log distinguishes them.
            if (target.getFunctionById(ci->funcId)) return;
            const_cast<CallableInfo*>(ci)->function = nullptr;
        }
        if (seen.insert(it->second).second) missing.push_back(it->second);
        if (kLifecycleDebug)
            fprintf(stderr, "[LIFECYCLE]   missing body for '%s' (type '%s') -- not in"
                            " IR=%p (%s), requeued\n",
                    ci->mangledName.c_str(), it->second->name.c_str(), (void*)&target,
                    hadForeignBody ? "pointer into another IR" : "no body anywhere");
    };
    // Indexed, because the drain this feeds appends to target.functions; the walk itself only
    // reads, so a snapshot of the current size is the right bound.
    const size_t nFns = target.functions.size();
    std::vector<const CallableInfo*> callees;
    for (size_t i = 0; i < nFns; ++i) {
        const Function* fn = target.functions[i].get();
        if (!fn) continue;
        // An eval's pipelined functions had what they call when they were pipelined; a persistent
        // comptime IR would otherwise be walked whole on every eval.
        if (home == LifecycleHome::Anywhere && fn->isPipelined()) continue;
        for (const auto& block : fn->blocks) {
            if (!block) continue;
            for (const auto& instr : block->instructions) {
                // callTargetOf (inside namedCallees), not instr.callTarget: a body adopted from
                // the spec store or a pmod carries only the callee NAME, and those are precisely
                // the bodies whose callees can be missing. Reading callTarget alone would make
                // this pass silent.
                callees.clear();
                namedCallees(*fn, instr, callables_, callees);
                for (const CallableInfo* callee : callees) check(callee);
            }
        }
        forEachDropImpliedCallee(*fn, types_, check);
    }
    return missing;
}

void IRGen::synthesizeLifecycle(IR& target) {
    CTRACE("synthesizeLifecycle");
    // Drain the types CallableRegistry queued forward-declared lifecycle members
    // for (registerEnumLifecycle, registerStructLifecycle, synthesizeDefaultCtor).
    // Build their bodies now that we have the IR module. New enums specialized after this point re-populate the list and are
    // picked up by the next runPipeline call.
    //
    // synthesizeEnum{Destructor,CopyCtor} force currentFunc_ = nullptr at the end
    // (fine when called between functions from runPipeline). But this also runs
    // mid-function from evaluateRunBlock (genRunExpr -> #run), so preserve the
    // caller's currentFunc_ across the synthesis or the caller crashes on the next
    // allocStack (currentFunc_->stackSize).
    Function* savedFunc = currentFunc_;
    // Drain in a loop until the queue is empty. Synthesizing a body can itself finalize
    // a new specialization — e.g. synthesizeEnumCopyCtor's emitEnumVariantCopy deep-
    // copies a payload, instantiating a type whose finalize hook pushes back onto
    // pendingLifecycle_ AFTER a one-shot snapshot was taken. A single pass would leave
    // that late entry un-synthesized. Building everything reachable in THIS pass keeps
    // the queue empty at the compile boundary.
    while (callables_.hasPendingLifecycle()) {
        auto pending = callables_.takePendingLifecycle();
        if (kLifecycleDebug)
            fprintf(stderr, "[LIFECYCLE] synthesizeLifecycle: draining %zu pending type(s) into IR=%p (%s)\n",
                    pending.size(), (void*)&target, role_);
        for (auto t : pending) {
            if (kLifecycleDebug) fprintf(stderr, "[LIFECYCLE]   builds %s\n", t->traceName().c_str());
            synthesizeTypeLifecycle(t, target);
        }
    }
    currentFunc_ = savedFunc;
}

// The queue holds every type registerAllLifecycle swept -- every needsCleanup type the registry
// has -- and a warm compile's registry holds what the module images it loaded brought in. Drained
// into a final program, it would build glue nothing in the program calls, for types a cold
// compile's registry gets from those modules' own compiles, whose IRs take the glue -- so a warm
// program would carry functions a cold one never has (program_determinism_selftest). A program is
// complete with the members it calls or drops, which buildLifecycleClosure builds, so the final
// program empties the queue instead.
void IRGen::discardPendingLifecycle() {
    while (callables_.hasPendingLifecycle()) {
        std::vector<TypeInfo::ConstPointer> dropped = callables_.takePendingLifecycle();
        if (kLifecycleDebug)
            fprintf(stderr, "[LIFECYCLE] discardPendingLifecycle: %zu queued type(s) left to the closure\n",
                    dropped.size());
    }
}

bool IRGen::consumeBuiltLifecycle(const CallableInfo* ci, IR& target) {
    // The specialization store publishes native codegen IR. Build the
    // target's lifecycle functions with the same ABI as their callers.
    if (!nativeCallAbi_) return false;
    const FunctionPayload* payload = awaitSpecPayload(ci->mangledName, ci->module);
    if (!payload) return false;
    IR* savedIr = ir_;
    ir_ = &target;
    const bool ok = consumeFunctionPayload(ci->mangledName, *payload);
    ir_ = savedIr;
    if (!ok || needsBody(ci))
        throw std::runtime_error(std::string("consumeBuiltLifecycle: '") + ci->mangledName.c_str() + "' (home '" +
                                 ci->module.c_str() + "') is filled in the store and did not consume");
    compileTrace("[t%lu] [spec] lifecycle consumed '%s' home='%s' consumer='%s'", getCurrentThreadId(),
                 ci->mangledName.c_str(), ci->module.c_str(), moduleName_.c_str());
    return true;
}

void IRGen::synthesizeTypeLifecycle(TypeInfo::ConstPointer t, IR& target) {
    // A type can appear in the pending set more than once -- pushed for its dtor
    // at the per-finalize hook, then again for the members it still lacked. Guard
    // every body on `function == nullptr` (a freshly registered callable, not yet
    // built) so each is synthesized exactly once.
    //
    // `function == nullptr` asks whether the body was built ANYWHERE, not whether it is in
    // `target`. One Runtime's registry serves several of its IRs -- the module's
    // persistent IR, its comptime evalIRs, its specialization-build scratches -- so a body
    // built into one that is later discarded still reads as "already built". Deliberately
    // NOT widened to a per-IR test here: this drain also runs ON those scratch IRs, and a
    // per-IR test then makes each of them rebuild bodies the module IR already owns, which
    // is the "SECOND, differently-optimized body that wins at serialization" hazard the
    // Dedup note below describes. The per-IR question is asked once, at the one place that knows its IR is the one
    // being serialized -- see buildLifecycleClosure.
    //
    // Dedup: a prior pass (genSpecializations) may have already emitted this glue
    // body into `target` WITHOUT linking it back to the CI -- e.g. under deferGlueBuild_
    // the lifecycle CI is registered after the spec is built, so finalizeFunction never
    // attached the body to it. Re-synthesizing then produces a SECOND, differently-
    // optimized body (inline decisions differ by build phase) that wins at serialization.
    // Link the existing body instead of rebuilding. Resolve by the CI's UNIQUE
    // funcId, NOT its mangled name: name-based lookup collapses cross-module
    // homonyms -- `re`/`regex_native` both synthesize `__dtor_Re`, so
    // getFunction(name) would bind THIS ci to the OTHER module's body (calling
    // re's `_pcre2_code_free` on a native Re -> crash). funcId is unambiguous;
    // on a miss we build THIS type's glue fresh (correct body), never adopt a homonym.
    //
    // Shared by the struct, enum and buffer arms: calling a synthesizer directly
    // is safe only while a type can be queued exactly once.
    // A body another build has made is consumed, not built again here (consumeBuiltLifecycle).
    auto linkOrBuild = [&](const CallableInfo* ci, void (IRGen::*build)(TypeInfo::ConstPointer, IR&)) {
        Function* existing = target.getFunctionById(ci->funcId);
        if (existing) const_cast<CallableInfo*>(ci)->function = existing;
        else if (!consumeBuiltLifecycle(ci, target)) (this->*build)(t, target);
    };
    // A synthesized ctor this module still has to build. One exported by its home is
    // built there (or on a body miss, by materializeImportedFunction), never into
    // `target`: it would land in this module's pmod beside the home's copy.
    auto ownUnbuilt = [](const CallableInfo* ci) {
        return ci && ci->synthesized && !ci->homeExport && needsBody(ci);
    };
    if (t->kind == TypeInfo::Kind::STRUCT) {
        // Dtor: build only a real __dtor_ glue (destructor_ set and NOT the
        // user-dtor alias); an aliased destructor_ points at the user's own body
        // and must not be rebuilt.
        if (t->destructor_ && t->destructor_ != t->userDestructor_
            && needsBody(t->destructor_)) {
            if (kLifecycleDebug)
                fprintf(stderr, "[LIFECYCLE]   build __dtor_%s (struct glue)\n", t->name.c_str());
            linkOrBuild(t->destructor_, lifecycleBuilderOf(t, t->destructor_));
        }
        // The synthesized copy, move and default ctors, identified by the `synthesized`
        // flag, NOT a name: each carries the regular type name, so it is
        // indistinguishable from a hand-written one at every call site. The default
        // ctor is queued on demand by synthesizeDefaultCtor rather than by the
        // lifecycle sweep, so it also reaches structs that need no cleanup at all.
        for (const CallableInfo* ci : {t->copyCtor, t->moveCtor, t->defaultCtor}) {
            if (!ownUnbuilt(ci)) continue;
            if (kLifecycleDebug)
                fprintf(stderr, "[LIFECYCLE]   build %s (synthesized)\n", ci->mangledName.c_str());
            linkOrBuild(ci, lifecycleBuilderOf(t, ci));
        }
    } else {
        // ENUM and BUFFER: the two kinds whose members are mangled glue rather
        // than regular-named ctors. Their guard is `function == nullptr` alone
        // -- glue is compiler-built by definition, so there is no
        // hand-written-vs-synthesized question to ask, which is what the
        // struct arms use `synthesized` for.
        //
        // ROUTED THROUGH linkOrBuild like every struct arm: registerGlueLifecycle
        // re-queues a type that is back for a member it lacked, so an unguarded
        // call here would build a second, differently-optimized body for one
        // already in `target`.
        const bool isBuf = t->isBuffer();
        auto buildIfMissing = [&](const CallableInfo* ci, const char* what) {
            if (!needsBody(ci)) return;
            if (kLifecycleDebug)
                fprintf(stderr, "[LIFECYCLE]   build %s_%s (%s glue)\n",
                        what, t->name.c_str(), isBuf ? "buffer" : "enum");
            linkOrBuild(ci, lifecycleBuilderOf(t, ci));
        };
        buildIfMissing(t->destructor_, "__dtor");
        buildIfMissing(t->copyCtor, "__copy");
        // One byte-steal body for all three kinds; see
        // synthesizeAggregateMoveCtor.
        buildIfMissing(t->moveCtor, "__move");
    }
}

// The synthesized lifecycle members this module EXPORTS -- the default, copy and move ctors and
// glue destructor of its exported structs and enums -- built now, before the backend's flood, so
// the flood pipelines them like every other function (callees first, with the backend's facts),
// and the scheduler runs their jobs to completion before the interface is published. A
// dependent's front end starts only after that, so it always finds them in the spec store. Built
// later, in the backend tail, whether a dependent consumed one (and then serialized the
// specializations its body calls) or left the call unlinked would depend on which finished
// first, and a pmod's contents would vary between cold compiles. Pipelined here by a loop of
// their own, they were a different body from the backend's (spec-diverge-debug: 56 of the gate
// program's entries).
std::vector<Function*> IRGen::synthesizeExportedLifecycle(IR& moduleIR,
                                                          const std::vector<TypeInfo::ConstPointer>& exportedTypes) {
    // generate() has already handed the IR to its owner and nulled ir_ (as for
    // lazyImportFinalProgram): point this IRGen at the module's IR for the duration.
    IR* savedIr = ir_;
    ir_ = &moduleIR;
    const size_t first = moduleIR.functions.size();
    Function* savedFunc = currentFunc_;
    for (TypeInfo::ConstPointer t : exportedTypes) {
        if (t && (t->kind == TypeInfo::Kind::STRUCT || t->kind == TypeInfo::Kind::ENUM))
            synthesizeTypeLifecycle(t, moduleIR);
    }
    // The threadlocals' teardown, whose name the interface publish records (IR::tlsDtorFunction)
    // so an importer can serve it; built before the requeue below, which builds what it calls.
    synthesizeTlsDestructor(moduleIR);
    // And every synthesized member the module's own bodies call, private types' included: a
    // dependent may run one of those bodies at compile time as soon as it is published, which
    // is before the backend tail would build them (the pmod's repair, applied at publish).
    synthesizeLifecycle(moduleIR);
    // A non-native consumer skips the backend tail. Include implicit
    // struct and enum drops even when no pending queue entry remains.
    buildLifecycleClosure(moduleIR, nativeCallAbi_ ? LifecycleHome::InTarget : LifecycleHome::Program);
    currentFunc_ = savedFunc;
    ir_ = savedIr;
    std::vector<Function*> members;
    for (size_t i = first; i < moduleIR.functions.size(); ++i)
        if (moduleIR.functions[i] && !moduleIR.functions[i]->isPipelined()) members.push_back(moduleIR.functions[i].get());
    return members;
}

void IRGen::synthesizeEnumDestructor(TypeInfo::ConstPointer enumType, IR& target) {
    // Save IRGen context (we're between function bodies), mirroring
    // synthesizeFrameDestructor.
    auto savedCtx = saveContext();

    auto& b = types_.builtins();
    TypeInfo::ConstPointer voidType = b.t_void;
    auto ptrType = types_.registerPointer(enumType);

    // Name MUST match registerEnumLifecycle (uniform `__dtor_` prefix, shared with
    // struct dtors) so finalizeFunction attaches the body to the pre-registered
    // (destructor_) callable instead of making a new one.
    std::string fullName = "__dtor_" + std::string(enumType->name.c_str());
    ISymbol nameSym = ISymbol::intern(fullName);

    auto func = std::make_unique<Function>(nameSym, voidType);
    func->params.push_back({ISYM("this_"), ptrType});   // ~Enum(Enum* this)

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg thisReg = allocGprFor(ptrType);
    func->paramVirtRegs = {thisReg};

    // Open-code the tag-dispatched variant teardown ONCE here,
    // instead of at every drop site. Payloads recurse via emitFieldOp into
    // structs/arrays (their own destructors), never back into this enum.
    emitEnumVariantDestroy(thisReg, 0, enumType);

    // Epilogue + RET.
    genFrameExit(NO_REG, false);

    // Attaches the body to the forward-declared callable (function==nullptr) and
    // pushes into target.functions.
    finalizeFunction(std::move(func), enumType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// Synthesize __dtor_<Struct> : the Rust-style "drop glue" for a needsCleanup
// struct. Runs the user destructor first (asymmetric RAII, while the fields are
// still live), then drops each managed field LIFO. Every teardown site calls this
// via a single CALL to structType->destructor_ ; the per-field cleanup is emitted
// ONCE here instead of being re-derived at each drop site.
void IRGen::synthesizeStructDestructor(TypeInfo::ConstPointer structType, IR& target) {
    CTORDTOR_LOG("synthesizeStructDestructor " << structType->traceName() << " in unit '"
                 << moduleName_.c_str() << "'");
    auto savedCtx = saveContext();

    auto& b = types_.builtins();
    TypeInfo::ConstPointer voidType = b.t_void;
    auto ptrType = types_.registerPointer(structType);

    // Name MUST match registerStructLifecycle so finalizeFunction attaches the body
    // to the pre-registered (destructor_) glue callable instead of making a new one.
    std::string fullName = "__dtor_" + std::string(structType->name.c_str());
    ISymbol nameSym = ISymbol::intern(fullName);

    auto func = std::make_unique<Function>(nameSym, voidType);
    func->params.push_back({ISYM("this_"), ptrType});   // __dtor_S(S* this)

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg thisReg = allocGprFor(ptrType);
    func->paramVirtRegs = {thisReg};

    // Step 1: user destructor first (if any), while the fields are still live.
    if (structType->userDestructor_) {
        std::vector<VReg> args = {thisReg};
        std::vector<TypeInfo::ConstPointer> argTypes = {ptrType};
        emitVoidCall(structType->userDestructor_, args, std::move(argTypes),
                     currentScopeId());
    }

    // Step 2: drop managed fields LIFO — each dispatches to its own destructor_
    // (its glue) ; buffers unroll their elements.
    const auto& fields = structType->fields;
    for (size_t i = fields.size(); i > 0; --i) {
        emitGlueFieldDrop(thisReg, static_cast<int32_t>(fields.offsets[i - 1]),
                          fields.types[i - 1]);
    }

    genFrameExit(NO_REG, false);

    finalizeFunction(std::move(func), structType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// Emit the teardown of one managed field/element inside a glue destructor, mirroring
// drop_elaboration's leaf DROP: buffers unroll (LIFO) ; unions are owned by their
// container's own destructor (skipped) ; everything else emits a single leaf DROP
// that handle_drop dispatches to type->destructor_ (or the native handle dtor). The
// rd convention matches expandDrop: inline composites pass the field ADDRESS, handle
// types pass the loaded VALUE.
void IRGen::emitGlueFieldDrop(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type) {
    if (!type) return;
    if (type->isBuffer()) {
        if (!type->base || !types_.needsCleanup(type->base)) return;
        size_t elemSize = type->base->size;
        size_t count = type->elementCount();
        for (size_t i = count; i > 0; --i) {
            emitGlueFieldDrop(baseReg, offset + static_cast<int32_t>((i - 1) * elemSize),
                              type->base);
        }
        return;
    }
    if (type->isUnion()) return;              // the container's own dtor owns this
    if (!types_.needsCleanup(type)) return;

    if (types_.isHandle(type)) {
        // Handle types store an int64 value inline ; DROP wants the VALUE
        // (handle_drop passes &value to the native dtor).
        VReg valReg = allocGprWord();   // the handle's inline int64 value
        emitLoad(valReg, baseReg, offset, 8, false);
        emit(Instr::drop(valReg, type, 0));
        freeGpr(valReg);
    } else {
        // Inline composite (struct / enum / container) : DROP wants the field ADDRESS.
        VReg addrReg = emitAddrAt(baseReg, offset);
        emit(Instr::drop(addrReg, type, 0));
        freeGpr(addrReg);
    }
}

// Shared tail for the value-returning lifecycle synthesizers (enum
// copy, struct copy, struct move). The sret-vs-value split mirrors
// emitMaterializeFromImage's size<=8 tail: a large type fills through
// the hidden return pointer (cc_lowering accounts for
// hiddenRetPtrVReg) and returns the dest pointer in RAX; a small type
// builds in a stack temp and returns its bytes by value. The load
// width is the type's exact size.
void IRGen::emitSretOrValueReturn(TypeInfo::ConstPointer type,
                                  const std::function<void(VReg dest)>& emitBody) {
    if (currentFunc_->aggRetSlotVReg != NO_REG) {
        // SysV aggregate of 9..16 bytes: build into the function's own return
        // slot and let genFrameExit move it into the return register PAIR.
        //
        // Without this branch the `else` below would run, and its
        // `emitLoad(resultVal, dest, 0, type->size, ...)` would load SIXTEEN
        // bytes into one GPR -- silently, producing a garbage half. Synthesized
        // glue (copy ctor, move ctor, enum copy) all returns through here, so
        // every `string` copy would be corrupt.
        VReg dest = currentFunc_->aggRetSlotVReg;
        emitBody(dest);
        genFrameExit(dest, false);
    } else if (currentFunc_->hiddenRetPtrVReg != NO_REG) {
        VReg dest = currentFunc_->hiddenRetPtrVReg;
        emitBody(dest);
        genFrameExit(dest, false);                         // sret return: dest ptr in RAX
    } else {
        VReg dest = allocStackSlot(static_cast<int32_t>(type->size),
                                   static_cast<int32_t>(type->alignment));
        emitBody(dest);
        VReg resultVal = allocGprFor(type);
        emitLoad(resultVal, dest, 0, static_cast<uint8_t>(type->size), false);
        genFrameExit(resultVal, false);
    }
}

void IRGen::synthesizeEnumCopyCtor(TypeInfo::ConstPointer enumType, IR& target) {
    // Symmetric with synthesizeEnumDestructor, but a value-returning ctor
    // (T __copy_<name>(T* src)) rather than a void dtor.
    auto savedCtx = saveContext();

    auto ptrType = types_.registerPointer(enumType);

    // Name MUST match registerEnumLifecycle (uniform `__copy_` prefix, shared with
    // struct copy ctors) so finalizeFunction attaches the body to the pre-registered
    // (copyCtor) callable.
    std::string fullName = "__copy_" + std::string(enumType->name.c_str());
    ISymbol nameSym = ISymbol::intern(fullName);

    auto func = std::make_unique<Function>(nameSym, enumType);   // returns Enum by value
    func->params.push_back({ISYM("src"), ptrType});

    // Entry + prologue + hidden return pointer. needsCleanup enums are always > 8
    // bytes (tag + a cleanup payload, which is itself >= 8, rounds above 8), so
    // the sret path is taken: the dest address arrives as the hidden first arg,
    // and src follows in the 2nd (cc_lowering accounts for hiddenRetPtrVReg).
    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg srcReg = allocGprFor(ptrType);
    func->paramVirtRegs = {srcReg};

    // Large enum (> 8 bytes, the common needsCleanup case): sret.
    // Small enum (<= 8 bytes) — e.g. `Outcome : u8 { fail(int),
    // success(Resource) }`, a u8 tag plus a small payload with a user
    // destructor — returns by VALUE in RAX.
    emitSretOrValueReturn(enumType, [&](VReg dest) {
        emitInlineCopy(dest, srcReg, enumType);            // shallow copy: tag + POD payload bytes
        emitEnumVariantCopy(dest, srcReg, 0, enumType);    // deep-copy the active cleanup variant
    });

    finalizeFunction(std::move(func), enumType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// Synthesize __copy_<Struct> : the struct COPY glue, symmetric with the __dtor_ glue
// and the enum __copy_. Deep-copies a needsCleanup, memberwise-copyable struct
// ONCE — bytewise memcpy of the whole struct, then emitFieldCopy to deep-copy the
// managed sub-fields via their own copy ctors (Array / string / nested copyable
// structs). Every copy/assign site then emits a single CALL instead of open-coding the
// field copies, AND the copy/assign machinery (emitSaveOldValue, gated on type->copyCtor)
// has a real copy ctor to drive the old-value save + drop. registerStructLifecycle only
// synthesizes this for structs that isMemberwiseCopyable, so emitFieldCopy never reaches a
// non-copyable field here.
void IRGen::synthesizeStructCopyCtor(TypeInfo::ConstPointer structType, IR& target) {
    auto savedCtx = saveContext();

    // The source its signature declares, `const T*` (registerStructLifecycle). An image records
    // a body by its parameters, and an importer names the function from them: a body taking a
    // mutable `T*` read back as a hand-written `T(T* src)`, C++'s `T(T&)`, and every warm
    // importer then refused to copy a const T (a charging version of the body, which a module
    // with actors carries, is enough).
    const CallableInfo* copyCtor = structType->copyCtor;
    if (!copyCtor || copyCtor->signature.size() != 2)
        throw std::logic_error(std::string("synthesizeStructCopyCtor: ") + structType->name.c_str()
                               + " has no one-parameter copy constructor to build");
    auto ptrType = copyCtor->signature[1];

    // Use the copy ctor's MANGLED name (e.g. `Route@Route*`), not the base type name
    // (`Route`). finalizeFunction links a Function to its CallableInfo by fn->name, and
    // module (de)serialization round-trips functions by fn->name too -- a base name is
    // ambiguous across the type's overloads and never survives into the pmod, so an
    // importing program that copies a module struct hits "function body not linked".
    // The mangled name matches hand-written ctors and the __-named lifecycle members,
    // which serialize + relink across modules correctly.
    ISymbol nameSym = copyCtor->mangledName;

    auto func = std::make_unique<Function>(nameSym, structType);   // returns Struct by value
    func->params.push_back({ISYM("src"), ptrType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg srcReg = allocGprFor(ptrType);
    func->paramVirtRegs = {srcReg};

    // Bulk-copy every byte (emitInlineCopy unrolls a small struct to a couple
    // of movs, or memcpys a large one -- no unconditional memcpy CALL), then
    // deep-copy each managed FIELD via its own copy ctor. NOT emitFieldCopy(
    // dest, src, 0, structType): structType now carries a copyCtor (this very
    // function), so that would CALL __copy_<name> on itself -> infinite
    // recursion. Iterating the fields drops one
    // level, so a struct field invokes ITS __copy_ and Array/string fields
    // invoke their own copy ctors. POD fields are already done by the bulk copy.
    auto copyAllFields = [&](VReg dest) {
        emitInlineCopy(dest, srcReg, structType);
        for (size_t fi = 0; fi < structType->fields.size(); ++fi) {
            auto* ft = structType->fields.types[fi];
            if (ft && types_.needsCleanup(ft))
                emitFieldCopy(dest, srcReg,
                              static_cast<int32_t>(structType->fields.offsets[fi]), ft);
        }
    };

    emitSretOrValueReturn(structType, copyAllFields);

    finalizeFunction(std::move(func), structType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// Build the body of the synthesized move ctor `function T(T&& src) -> T` that
// registerStructLifecycle registered as a normal, findConstructor-visible ctor (so
// it is indistinguishable from a hand-written one). The body is a BYTE-STEAL: hand
// every byte -- and thus every pointer -- over to the result, then zero the source so
// its destructor no-ops. For a trivially-relocatable type (all of Phorm's: containers
// hold heap pointers; `string` recomputes its SSO address rather than storing it) this
// IS the move -- steal the storage, invalidate the source -- exactly what Array/string
// hand-write. No per-field ctor calls: reconstructing fields would defeat the O(1)
// point of a move and, for a field like Array, needlessly re-invoke its own move ctor.
// BUFFER teardown glue __dtor_<name>(T<N>* this) -> void: destroy each element
// through its own destructor_. The element type, never the buffer type -- the
// buffer now carries this very glue, so handing emitFieldOp the buffer would emit
// a call to the function being built.
void IRGen::synthesizeBufferDestructor(TypeInfo::ConstPointer bufType, IR& target) {
    auto savedCtx = saveContext();

    auto* elemType = bufType->unwrap()->base;
    auto ptrType = types_.registerPointer(bufType);
    // Name MUST match registerGlueLifecycle so finalizeFunction attaches this body
    // to the pre-registered destructor_ callable instead of minting a second one.
    ISymbol nameSym = ISymbol::intern("__dtor_" + std::string(bufType->name.c_str()));

    auto func = std::make_unique<Function>(nameSym, types_.builtins().t_void);
    func->params.push_back({ISYM("this_"), ptrType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg thisReg = allocGprFor(ptrType);
    func->paramVirtRegs = {thisReg};

    emitBufferElementWalk(thisReg, NO_REG, 0, bufType,
                          [&](VReg b, VReg, int32_t off) {
                              emitGlueFieldDrop(b, off, elemType);
                          });

    genFrameExit(NO_REG, false);

    finalizeFunction(std::move(func), bufType->module);
    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// BUFFER copy glue __copy_<name>(T<N>* src) -> T<N>: bulk-copy every byte, then
// deep-copy each element through its own copy ctor -- the same two steps as the
// struct copy ctor, over elements instead of fields.
void IRGen::synthesizeBufferCopyCtor(TypeInfo::ConstPointer bufType, IR& target) {
    auto savedCtx = saveContext();

    auto* elemType = bufType->unwrap()->base;
    auto ptrType = types_.registerPointer(bufType);
    ISymbol nameSym = ISymbol::intern("__copy_" + std::string(bufType->name.c_str()));

    auto func = std::make_unique<Function>(nameSym, bufType);   // returns T<N> by value
    func->params.push_back({ISYM("src"), ptrType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg srcReg = allocGprFor(ptrType);
    func->paramVirtRegs = {srcReg};

    auto copyAllElements = [&](VReg dest) {
        emitInlineCopy(dest, srcReg, bufType);
        emitBufferElementWalk(dest, srcReg, 0, bufType,
                              [&](VReg d, VReg s, int32_t off) {
                                  if (types_.needsCleanup(elemType))
                                      emitFieldCopy(d, s, off, elemType);
                              });
    };
    emitSretOrValueReturn(bufType, copyAllElements);

    finalizeFunction(std::move(func), bufType->module);
    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// The move ctor for ANY aggregate kind -- struct, enum or buffer. A move is a byte-steal
// over the whole aggregate, so the body reads nothing but the type's SIZE; one body for
// all three keeps three copies of a memcpy-and-zero from drifting.
void IRGen::synthesizeAggregateMoveCtor(TypeInfo::ConstPointer structType, IR& target) {
    auto savedCtx = saveContext();

    auto rvRefType = types_.registerRvalueRef(structType);   // T&&

    // Use the move ctor's MANGLED name (e.g. `M@M&&`), not the base type name. As with
    // the copy ctor, finalizeFunction links + module (de)serialization round-trips a
    // Function by fn->name; a base name is ambiguous across overloads and never lands in
    // the pmod, so a cross-module move of the struct would hit "function body not linked".
    ISymbol nameSym = structType->moveCtor->mangledName;

    auto func = std::make_unique<Function>(nameSym, structType);   // returns T by value
    func->params.push_back({ISYM("src"), rvRefType});

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    VReg srcReg = allocGprFor(rvRefType);
    func->paramVirtRegs = {srcReg};

    // Byte-steal: memcpy the whole struct into the result (handing over every
    // pointer), then zero the source so its destructor no-ops. One memcpy + one
    // memset for the entire aggregate, nested or not -- no recursion, no per-field
    // calls. This is the whole move.
    auto emitMoveBody = [&](VReg destReg) {
        emitMemcpy(destReg, srcReg, structType->size);
        emitInlineZero(srcReg, structType->size);
    };

    emitSretOrValueReturn(structType, emitMoveBody);

    finalizeFunction(std::move(func), structType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

// Build the body of the synthesized default ctor `function T() -> T` that
// synthesizeDefaultCtor registered as a normal, findConstructor-visible ctor (so
// it is indistinguishable from a hand-written one). The body is the zero value:
// one inline zero of the whole aggregate, which is byte-for-byte what a bare
// `T x;` declaration already lowers to. No per-field ctor calls -- nothing
// implicit ever calls a constructor in this language, and the zero-safe
// destructor contract guarantees the result is a valid, droppable T.
void IRGen::synthesizeStructDefaultCtor(TypeInfo::ConstPointer structType, IR& target) {
    auto savedCtx = saveContext();

    // The MANGLED name (e.g. `Point@void`), not the base type name: as with the
    // copy and move ctors, a Function round-trips through modules by fn->name,
    // and a base name is ambiguous across overloads.
    ISymbol nameSym = structType->defaultCtor->mangledName;

    auto func = std::make_unique<Function>(nameSym, structType);   // returns T by value

    IR* savedIr = beginSynthesizedFunction(func.get(), target);

    auto emitDefaultBody = [&](VReg destReg) {
        emitInlineZero(destReg, structType->size);
    };

    emitSretOrValueReturn(structType, emitDefaultBody);

    finalizeFunction(std::move(func), structType->module);

    endSynthesizedFunction(savedIr, std::move(savedCtx));
}

IRGen::RunBlockResult::~RunBlockResult() {
    // Mechanical enforcement of the single-fire invariant this destructor
    // relies on. Today it holds implicitly — the user-declared destructor
    // suppresses the move ctor and the unique_ptr<Interpreter> member deletes
    // the copy ctor, so a named return (`RunBlockResult r; return r;`) is
    // already ill-formed and only a prvalue return (guaranteed copy elision, no
    // twin) compiles. This static_assert turns that implicit guarantee into a
    // compile-time one: if a future refactor (e.g. interp -> raw Interpreter*)
    // re-enables copy/move, the type would gain a moved-from twin that
    // double-fires runFini — this fails the build instead. (A literal `=delete`
    // of the ctors would break the aggregate init at the return site; the
    // assert enforces the same property without that cost. It lives here, in a
    // member, because RunBlockResult is a private nested type.)
    static_assert(!std::is_copy_constructible_v<RunBlockResult>
                  && !std::is_move_constructible_v<RunBlockResult>,
                  "RunBlockResult must stay non-copyable and non-movable so its "
                  "destructor's runFini() fires for exactly one owner");

    // Tear down the prefix globals the comptime child interpreter constructed
    // in runInit (see the header note). Safe to call standalone — runFini
    // builds its own context/return-points and no-ops when there is no
    // finiFunction. runFini is idempotent, so a second call (e.g. via run())
    // is a no-op even if the lifetime invariant were ever violated.
    // runFini executes interpreted Phorm destructors, which can throw (a runtime
    // error, an unlinked callable, etc.). This destructor is implicitly noexcept,
    // so a thrown exception escaping here calls std::terminate. Catch and report
    // instead of taking the whole compiler down.
    // A NULL interp here is NORMAL on the genRunExpr paths: they release the
    // child early via releaseComptimeChild (which runs fini itself), so this
    // destructor legitimately has nothing left to do. It is only the callers
    // that DISCARD the result outright that reach the runFini below. Do not
    // read "interp=0" as the teardown being skipped.
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] ~RunBlockResult: PRE runFini interp=%p\n", (void*)interp.get());
    try {
        if (interp) interp->runFini();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "comptime teardown error: %s\n", e.what());
    }
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] ~RunBlockResult: POST runFini\n");
}

// Out-of-line so the unique_ptr<Interpreter> comptimeInterp_ member is destroyed
// where Interpreter is complete (interpreter.h is not included in irgen.h).
IRGen::~IRGen() = default;

// Teardown for the persistent comptime interpreter: run its
// runFini (destroys the prefix globals its one-time runInit constructed) and free
// it, BEFORE the comptime IR it points into is freed. No-op when no persistent
// interpreter was ever built (no graft, or a non-persistent gen).
ScopedMaterializeHook::ScopedMaterializeHook(IRGen* gen)
    : saved(std::move(g_materializeImportedFn)) {
    g_materializeImportedFn = [gen](CallableInfo* ci) {
        return gen->materializeImportedFunction(ci);
    };
}

ScopedMaterializeHook::~ScopedMaterializeHook() {
    g_materializeImportedFn = std::move(saved);
}

void IRGen::finalizeComptimeInterp() {
    if (kLazyIrDebug)
        fprintf(stderr, "[lazy-ir] finalizeComptimeInterp: comptimeInterp_=%p\n", (void*)comptimeInterp_.get());
    if (!comptimeInterp_) return;
    // NO MATERIALIZE HOOK HERE, AND THAT IS DELIBERATE.
    //
    // A `DROP: destructor function not linked` from this teardown suggests this site is
    // missing the hook its two siblings install: runFini runs destructors, destructors are
    // comptime execution, and the hook is thread_local and out of scope by the time
    // TypeChecker::finalizeComptimeEvals reaches here.
    //
    // Installing it here CRASHES (an access violation in cloneAndLinkImportedFunction,
    // reached handle_drop -> materializeImportedFunction -> materializeFromSpecEntry,
    // `globals_selftest`): teardown is too late to clone a body into comptimeIR_, which
    // finalizeComptimeEvals is about to free. So the absence is load-bearing.
    //
    // The fix belongs at the OTHER end, as for a callee materializing on demand mid-run
    // (materialize the reachable closure BEFORE the interpreter runs): ensure a comptime
    // global's destructor is linked while the hook and comptimeIR_ are both still valid.
    try {
        comptimeInterp_->runFini();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "comptime teardown error: %s\n", e.what());
    }
    comptimeInterp_.reset();
    comptimeImage_.reset();
}

IRGen::RunBlockResult IRGen::evaluateRunBlock(const Node& body, TypeInfo::ConstPointer returnType) {
    // Comptime accounting: attribute this #run's wall time (any exit path) to the
    // active front-end job's comptime subset -- a labelled subset of its typecheck/
    // irgen phase, reported "of which comptime", not added to the phase sum.
    using ComptClock = std::chrono::steady_clock;
    auto comptimeStart = ComptClock::now();
    // A comptime demand is now on the stack: the shared serve path (materializeFromSpecEntry)
    // attributes its backend-drive/consume time to the comptime serve buckets
    // while this is set. Save/restore so nested comptime keeps it set through the inner call.
    bool prevComptimeDemand = compile_timing::inComptimeDemand();
    compile_timing::setComptimeDemand(true);
    struct ComptimeReporter {
        ComptClock::time_point start;
        bool prevDemand;
        ~ComptimeReporter() {
            compile_timing::setComptimeDemand(prevDemand);
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    ComptClock::now() - start).count();
            compile_timing::addComptimeNs(static_cast<uint64_t>(ns));
        }
    } comptimeReporter{comptimeStart, prevComptimeDemand};

    // Per-phase probe (kGraftTimings, always-on cheap clock reads). See
    // compile_timing::g_runBlockPhases; evaluateSyntaxOperand snapshots the delta.
    uint64_t _tp = compile_timing::now_ns();

    // Save current IRGen context (we're in the middle of generating a function)
    auto ctx = saveContext();

    // Determine if this is a "simple" type (fits in RAX/XMM0) or complex
    auto& b = types_.builtins();
    bool isSimple = types_.isIntegral(returnType) || types_.isFloatingPoint(returnType)
                 || returnType == b.t_bool || returnType == b.t_char
                 || returnType == b.t_void
                 // Macro kernel: Syntax is an 8-byte opaque handle. ABI-wise
                 // it's identical to any integral — fits in RAX, no
                 // destructor work to do (comptime-only, dies with arena).
                 // Listing explicitly because Syntax doesn't carry the
                 // INTEGRAL trait (it isn't arithmetically integer-like).
                 || returnType == b.t_syntax;
    // For complex types, add a global to hold the result
    size_t resultOffset = 0;
    if (!isSimple) {
        GlobalVariable resultGv;
        resultGv.name = ISymbol::intern(
            ("__run_result_" + std::to_string(runBlockCounter_)).c_str());
        resultGv.type = returnType;
        resultGv.size = returnType->size;
        resultGv.isConst = false;
        resultOffset = ir_->globals.addVariable(std::move(resultGv));
    }

    Function* wrapper = buildRunWrapper(body, returnType, isSimple, resultOffset);
    lastRunWrapper_ = wrapper;
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.wrapperNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::Wrapper, _d); }
    _tp = compile_timing::now_ns();

    // Restore context (back to the calling function)
    restoreContext(std::move(ctx));

    Function* freezeWrapper = nullptr;
    Function* freezeDropWrapper = nullptr;   // destroys v post-freeze
    size_t    freezeResultOffset = 0;   // unused
    buildFreezeWrappers(returnType, isSimple, resultOffset, freezeWrapper, freezeDropWrapper);
    const FlatSet<Function*> reached = demandCompileRunCallees(wrapper, freezeWrapper, freezeDropWrapper);

    // Pipeline all unpipelined functions (the wrapper + any callees lazily brought in by the BFS above)
    // at the compilation's opt level (optLevel_, the build level). A MODULE
    // spec dragged in by this comptime (e.g. len@Array<u8> via __phorm_init) is the SAME body the module
    // backend serializes into its pmod; pipelining it at a different level here marks it pipelined=true and
    // the backend skips it, shipping a body whose frame mode (frameless bit) disagrees with the rest of the
    // -O2 module -- a timing-dependent divergence. Using the build level makes the comptime-driven and
    // backend-driven pipelines identical. (Special-casing -O0 for comptime would be a false economy: a
    // small body is cheap either way, and a large one runs FASTER on the interpreter when optimized.)
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.demandNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::Demand, _d); }
    _tp = compile_timing::now_ns();
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: PRE-pipeline fns=%zu\n", ir_->functions.size());
    { PROFILE("evaluateRunBlock::pipeline");
      pipelineAllFunctions(*ir_, optLevel_, &reached); }
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.pipelineNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::Pipeline, _d); }
    _tp = compile_timing::now_ns();
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: POST-pipeline fns=%zu\n", ir_->functions.size());
    if (kMacroDebug) {
        MACRO_LOG("evalIR POST-pipeline ir=%p fns=%zu", (void*)ir_, ir_->functions.size());
        for (const auto& f : ir_->functions)
            if (f) MACRO_LOG("  evalfn=%p name='%s' stackSize=%lld blocks=%zu", (void*)f.get(),
                             f->name.c_str(), (long long)f->stackSize, f->blocks.size());
    }

    // The compile-time `#run` wrapper lives in a throwaway IR that gets
    // discarded once evaluateRunBlock returns the captured value, so
    // it never reaches the final-IR dump. Surface it under the same
    // DUMP_IR gate as the rest of the pipeline — the wrapper is real
    // executable IR (containing std calls, drop sequences, etc.)
    // and is essential when debugging compile-time evaluation issues.
    if (g_dump_ir) dumpRunWrapperIr(wrapper);

    // Create interpreter and execute the wrapper.
    PROFILE("evaluateRunBlock::interpRun");

    // The wrapper executes imported functions at compile time (RAII destructor
    // validation, sigil/macro handlers via evaluateSyntaxSource, #run). Module compiles
    // skip the eager imported-IR load, so a comptime CALL/DROP of an unlinked imported
    // function must materialize on demand. generate()'s MaterializeGuard is out of scope
    // here (the sigil path runs from type-check, not generate), so install a hook for
    // this interpreter run that clones the missing body into ir_ (this run block's IR).
    ScopedMaterializeHook _matGuard{this};

    if (kLazyIrDebug) {
        fprintf(stderr, "[lazy-ir] evalRunBlock: PRE-interpRun fns=%zu — dumping (crash pinpoints dangling):\n", ir_->functions.size());
        for (size_t fi = 0; fi < ir_->functions.size(); ++fi) {
            auto* f = ir_->functions[fi].get();
            fprintf(stderr, "[lazy-ir]   evalfn[%zu]=%p blocks=%zu name='%s'\n",
                    fi, (void*)f, f ? f->blocks.size() : 0, f ? f->name.c_str() : "(null)");
            fflush(stderr);
        }
    }
    // Under lazy import, materialize the reachable imported-function closure NOW --
    // BEFORE the interpreter builds its return points. A callee (e.g. a string ctor and
    // its reserve/_grow callees) otherwise materializes on-demand mid-run, AFTER
    // buildReturnPoints stamped return points; its internal CALLs then carry a null
    // returnPoint, corrupting the comptime execution so the #run value is built with null
    // owned fields. The freeze then faithfully captures those nulls (0 relocs) and thaw
    // fixes up nothing -> wrong frozen data. Materializing up front makes every callee
    // present when buildReturnPoints runs. Gated on the kLazyIr flag (NOT lazyImportActive_)
    // because a global #run is evaluated inside a fresh IRGen — like generateInitFunction /
    // generateThawFunction — that never had lazyImportActive_ set; the flag is the reliable
    // signal. Idempotent no-op when imports are already linked (eager).
    static const bool lazyIr = kLazyIr.asBool();
    if (lazyIr) materializeReachableImports();
    // The comptime sandbox records each body as it pulls it in (materializeImportedFunction): its
    // evals share one closure, which a walk per graft would read again every time.
    if (!comptimeEval_) recordComptimeRan(wrapper);

    // On the persistent comptime-graft gen, reuse ONE Interpreter
    // across the module's grafts -- construct + runInit ONCE (then record the global
    // slots holding rodata pointers), and per later graft only resyncRodata (copy the
    // new rodata tail, re-bake any pointer whose buffer moved). Otherwise (per-call
    // #run / non-persistent) build a fresh interpreter. `interp` is a raw
    // view; `ownedInterp` owns it only on the per-call path (the persistent one lives
    // in comptimeInterp_ and is torn down by finalizeComptimeInterp).
    Interpreter* interp;
    std::unique_ptr<ProgramImage> ownedImage;   // before ownedInterp: it outlives the interpreter
    std::unique_ptr<Interpreter> ownedInterp;
    bool firstPersistent = false;
    if (usePersistentComptimeInterp_) {
        if (!comptimeInterp_) {
            comptimeImage_ = std::make_unique<ProgramImage>();
            comptimeInterp_ = std::make_unique<Interpreter>(*ir_, *comptimeImage_);
            firstPersistent = true;
        }
        interp = comptimeInterp_.get();
    } else {
        ownedImage = std::make_unique<ProgramImage>();
        ownedInterp = std::make_unique<Interpreter>(*ir_, *ownedImage);
        interp = ownedInterp.get();
    }
    if (kLazyIrDebug)
        fprintf(stderr, "[lazy-ir] evalRunBlock: persistent=%d firstPersistent=%d interp=%p owned=%p mod='%s'\n",
                (int)usePersistentComptimeInterp_, (int)firstPersistent, (void*)interp,
                (void*)ownedInterp.get(), moduleName_.empty() ? "(none)" : moduleName_.c_str());
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.interpCtorNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::InterpCtor, _d); }
    _tp = compile_timing::now_ns();
    // Order matters: runInit FIRST, then buildReturnPoints(mainCtx_).
    //
    // runInit builds its own ExecutionContext (initCtx) and calls
    // buildReturnPoints(initCtx) internally, which stamps every CALL's
    // `instr.returnPoint` with addresses into initCtx's returnPoints
    // vector. When runInit returns, initCtx is destroyed and that vector
    // is freed. If we'd stamped mainCtx_'s addresses BEFORE runInit, those
    // would be overwritten and lost; if we never re-stamped after, the
    // wrapper's CALLs would push freed pointers onto the stack and the
    // inner RET would dereference garbage (heap-use-after-free, ASan
    // catches it). Re-stamping mainCtx_ after runInit gives the wrapper a
    // valid return-point set rooted in mainCtx_ (which lives as long as
    // the Interpreter does). Mirrors `Interpreter::run`'s ordering.
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: interp->runInit()...\n");
    // A #run that THROWS still owns what runInit constructs: the per-call interpreter would die
    // in the unwind with those globals live (a refused #run would leak an imported module's
    // string global), since only a returned RunBlockResult runs its fini. Tear them down on
    // the way out; the error being raised stays the one reported.
    struct FiniOnThrow {
        Interpreter* interp;
        ~FiniOnThrow() {
            if (!interp || std::uncaught_exceptions() == 0) return;
            try { interp->runFini(); }
            catch (const std::exception& e) { std::fprintf(stderr, "comptime teardown error: %s\n", e.what()); }
        }
    } finiOnThrow{ownedInterp.get()};
    if (!usePersistentComptimeInterp_ || firstPersistent) {
        interp->runInit();
        if (firstPersistent) interp->collectRodataRelocSlots();  // record baked rodata ptrs once
    } else {
        interp->resyncRodata();   // rodata grew since the last graft; copy tail + re-bake moved ptrs
        interp->resyncGlobals();  // ...and so can the global block (float macro args land there)
    }
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.runInitNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::RunInit, _d); }
    _tp = compile_timing::now_ns();
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: buildReturnPoints...\n");
    interp->buildReturnPoints(interp->getMainContext());
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.buildRpNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::BuildRp, _d); }
    // The imports' #run-frozen globals (a table module's const tables) are thawed by their
    // __phorm_thaw, which run() calls and runInit does not; without it this #run reads them
    // as zero -- an empty table.
    // Once per interpreter, with its init.
    if (!usePersistentComptimeInterp_ || firstPersistent) interp->runDepThaws();
    if (!comptimePrefixInits_.empty()) {
        for (Function* init : comptimePrefixInits_) interp->callFunctionSync(init, {});
        comptimePrefixInits_.clear();
        interp->collectRodataRelocSlots();   // the added globals can hold rodata pointers too
    }
    _tp = compile_timing::now_ns();
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: callFunctionSync...\n");
    MACRO_LOG("evalRunBlock PRE-call: g_arena=%p size=%zu interp=%p ir=%p mod='%s'",
              (void*)g_comptimeSyntaxArena,
              g_comptimeSyntaxArena ? g_comptimeSyntaxArena->size() : 0,
              (void*)interp, (void*)ir_, moduleName_.empty() ? "?" : moduleName_.c_str());
    int64_t raxValue = interp->callFunctionSync(wrapper, {});
    MACRO_LOG("evalRunBlock POST-call: g_arena=%p size=%zu rax=%lld",
              (void*)g_comptimeSyntaxArena,
              g_comptimeSyntaxArena ? g_comptimeSyntaxArena->size() : 0, (long long)raxValue);
    { uint64_t _d = compile_timing::now_ns() - _tp; compile_timing::g_runBlockPhases.callNs += _d;
      compile_timing::addComptimePhaseNs(compile_timing::RbPhase::Call, _d); }
    _tp = compile_timing::now_ns();
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] evalRunBlock: POST-interpRun rax=%lld\n", (long long)raxValue);

    RunFreezeCapture fc;
    if (freezeWrapper)
        fc = captureFrozenRunValue(interp, returnType, resultOffset, freezeWrapper, freezeDropWrapper);

    // NOTE: no dangling-Function cleanup here. The returned RunBlockResult's destructor
    // runs interp->runFini() (the eval's teardown destructors) AFTER this function returns,
    // and that teardown still needs its destructor bodies linked. Nulling ci->function now
    // (before runFini) leaves runFini with unlinked destructors and no materialize hook in
    // scope -> "destructor function not linked". The eval-owning caller (evaluateSyntaxOperand)
    // performs the dangling cleanup after evaluateSyntaxSource returns, i.e. after teardown.

    // Prvalue aggregate init (guaranteed copy elision): RunBlockResult has
    // a user-declared destructor, which suppresses the implicit move ctor,
    // so a named local + `return local;` would need the (deleted, due to
    // unique_ptr) copy ctor. Returning the prvalue directly needs neither.
    // On the persistent path `ownedInterp` is null -> RunBlockResult owns no interpreter
    // and its dtor's runFini is skipped (the persistent comptimeInterp_ is torn down once
    // by finalizeComptimeInterp). On the per-call path it owns the fresh interpreter.
    return RunBlockResult{std::move(ownedImage), std::move(ownedInterp), resultOffset, raxValue,
                          freezeResultOffset, fc.ran,
                          fc.imaged, fc.imageOff, fc.rootOff, std::move(fc.relocs)};
}

// The `__run_N` wrapper around the #run body. A complex result is stored to the run-result
// global (genReturn's redirect) and the wrapper returns void.
Function* IRGen::buildRunWrapper(const Node& body, TypeInfo::ConstPointer returnType, bool isSimple,
                                 size_t resultOffset) {
    auto& b = types_.builtins();
    // Create wrapper function
    ISymbol name = ISymbol::intern(("__run_" + std::to_string(runBlockCounter_++)).c_str());
    // Complex types use void wrapper (result stored to global via redirect)
    auto wrapperRetType = isSimple ? returnType : b.t_void;
    auto func = std::make_unique<Function>(name, wrapperRetType);
    func->comptimeWrapper = true;

    // THE CANONICAL RESET, not a copy of it: a hand-written list drifts from
    // `resetFunctionState`, and per-function state inherited from the enclosing
    // function is a vreg the wrapper never defined -- the ambient destination was
    // one: a `#run` initialising a GLOBAL runs inside `__phorm_init`, and the
    // wrapper passed the global's address to a call as the hidden return pointer.
    //
    // `saveContext` (the caller's) has already moved the enclosing function's state out,
    // and hands back everything this clears -- including the two inline counters.
    beginFunctionBody(func.get());

    // For complex types, set the genReturn redirect
    int32_t savedRunResultGlobalOffset = runResultGlobalOffset_;
    TypeInfo::ConstPointer savedRunResultType = runResultType_;
    if (!isSimple) {
        runResultGlobalOffset_ = static_cast<int32_t>(resultOffset);
        runResultType_ = returnType;
    }

    // Pre-scan for by-ref vars in body
    scanForByRefVars(body);

    // Generate the body block (contains return statements)
    pushScope();
    genBlock(body);

    // Ensure void return if no explicit return
    if (!currentBlock_->instructions.empty()) {
        auto& last = currentBlock_->instructions.back();
        if (last.op != Op::X86_RET && last.op != OpRegistry::RETURN) {
            if (wrapperRetType == b.t_void) {
                genFrameExit(NO_REG, false);
            }
        }
    } else {
        if (wrapperRetType == b.t_void) {
            genFrameExit(NO_REG, false);
        }
    }

    popScope();

    // Reset the redirect
    runResultGlobalOffset_ = savedRunResultGlobalOffset;
    runResultType_ = savedRunResultType;

    return finalizeFunction(std::move(func), moduleName_);
}

// ---- Comptime value materialization: freeze wrapper ----
// A synthetic `void __freeze_N(T* dst)` that
// copy-constructs the run-result global (v) into `dst`. The caller
// (captureFrozenRunValue) allocates `dst` from the freeze arena via phorm_alloc while
// the redirect is active and passes it as param 0, so the copy ctor's
// ROOT *and* everything it transitively allocates land in one arena —
// every interior pointer is then an arena→arena typed store (class-1
// reloc by provenance). Runs on the SAME interpreter that holds v.
// Built here so it rides the existing pipeline + demand-compile +
// interp setup.
//
// Freeze applies to any complex value that owns/needs construction.
// Eligibility is exactly "not a simple scalar AND
// needs construction or cleanup": that includes string / Array /
// user structs *and* enums-with-owned-payload (same
// materialization problem — an enum carrying a heap string is no
// different from a struct field), and excludes primitives, bare
// `char*` (no ctor/dtor) and POD structs (no owned heap / interior
// pointers — they keep the legacy small-reg / plain-bytes fast
// path == tryStaticInit-equivalent; freezing them would only add a
// pointless startup deep-copy).
void IRGen::buildFreezeWrappers(TypeInfo::ConstPointer returnType, bool isSimple, size_t resultOffset,
                                Function*& freezeWrapper, Function*& freezeDropWrapper) {
    const bool freezeEligible = !isSimple
        && (types_.needsConstruction(returnType) || types_.needsCleanup(returnType));
    if (!freezeEligible) return;
    auto& b = types_.builtins();
    auto fctx = saveContext();

    ISymbol fname = ISymbol::intern(
        ("__freeze_" + std::to_string(runBlockCounter_)).c_str());
    auto ffunc = std::make_unique<Function>(fname, b.t_void);
    ffunc->comptimeWrapper = true;
    // The canonical reset, for the reason the wrapper above uses it. Reached on
    // the freezeEligible path, exactly the needs-cleanup types an inherited
    // destination vreg corrupts.
    beginFunctionBody(ffunc.get());

    // Capture param 0 (the arena root `dst`, passed via
    // callFunctionSync → PARAM_REG[0]) into a stable VReg before
    // emitCtorToAddr's CALL clobbers the param register.
    VReg dstReg = allocGprWord();   // arena root address
    emit(Instr::mov_rr(dstReg, physGpr(x64::PARAM_REG[0])));
    // src = &__run_result_N (the live value v in child global memory)
    VReg srcReg = allocGprWord();   // global address
    emit(Instr::global_addr(srcReg, static_cast<int32_t>(resultOffset), globalOwner(ISymbol())));  // #run result: own
    if (returnType->copyCtor) {
        // User copy ctor does the whole deep copy into dst.
        auto* ptrType = types_.registerPointer(returnType);
        emitCtorToAddr(dstReg, returnType->copyCtor, {srcReg}, {ptrType}, returnType);
    } else {
        // No user copy ctor: full field-wise deep copy from v into
        // the arena root, every leaf an individual typed store (NO
        // bulk memcpy from v — that is invisible to the provenance
        // barrier). emitFieldCopy recurses structs/buffers/enums to
        // leaves; the freeze-mode flag makes its POD-leaf case emit
        // a per-field store (pointer leaf → 8-byte MOV the barrier
        // classifies; other leaf → byte copy). src = &v (real
        // source), not in-place.
        emitFieldCopyFreezeMode_ = true;
        emitFieldCopy(dstReg, srcReg, 0, returnType);
        emitFieldCopyFreezeMode_ = false;
    }
    freeGpr(srcReg);
    freeGpr(dstReg);

    genFrameExit(NO_REG, false);   // void

    freezeWrapper = finalizeFunction(std::move(ffunc), moduleName_);
    restoreContext(std::move(fctx));

    // Synthesize __freeze_drop_N(T* p) -- DROPs *p.
    // The #run body produced `v` on the real heap in the child
    // interpreter; once its frozen image is captured, the parent
    // materialises an INDEPENDENT copy (thaw / emitMaterializeFromImage),
    // so v is now garbage and must be destroyed or it leaks (freeze
    // does not adopt v's heap). It can't
    // be dropped inside __freeze_N (phorm_free is a no-op while the
    // arena is active) — it is invoked AFTER phorm_freeze_end (real
    // free). DROP-elaboration expands this to the user dtor and/or
    // recursive field destructors, so it is correct for any T.
    auto dctx = saveContext();
    ISymbol dname = ISymbol::intern(
        ("__freeze_drop_" + std::to_string(runBlockCounter_)).c_str());
    auto dfunc = std::make_unique<Function>(dname, b.t_void);
    dfunc->comptimeWrapper = true;
    // The canonical reset again (`xmmVirtuals_` and `blockNrvoDest_` included).
    beginFunctionBody(dfunc.get());
    VReg pReg = allocGprWord();
    emit(Instr::mov_rr(pReg, physGpr(x64::PARAM_REG[0])));   // p = &v
    // Full teardown of *p. A bare DROP op is NOT enough here: the
    // runtime OpRegistry::DROP handler only calls type->destructor_ and
    // assumes DropElaboration already expanded the "recurse
    // managed fields" part — but DropElaboration only expands
    // drops it recognizes (tracked scope allocs / __phorm_fini),
    // not a manual DROP in a synthetic function. So for a type
    // with no user dtor (e.g. uset/umap — cleanup is purely the
    // field-recursive teardown of its Array<…> field) the bare
    // DROP would no-op and leak. emitFieldDestructors performs
    // the same "user dtor, else recurse managed fields"
    // expansion at IRGen time — it is exactly what
    // emitDestroySavedValue uses to destroy an arbitrary owned
    // value at an address before a copy ctor overwrites it.
    if (types_.isHandle(returnType)) {
        VReg hv = allocGprWord();   // the handle's inline int64 value
        emit(Instr::mov_rm(hv, pReg, 0));
        emit(Instr::drop(hv, returnType, 0));
        freeGpr(hv);
    } else {
        emitFieldDestructors(pReg, 0, returnType);
    }
    freeGpr(pReg);
    genFrameExit(NO_REG, false);
    freezeDropWrapper = finalizeFunction(std::move(dfunc), moduleName_);
    restoreContext(std::move(dctx));
}

Function* IRGen::demandBody(const CallableInfo* info) {
    if (info->kind != CallableInfo::ImplKind::FUNCTION) return nullptr;
    if (Function* linked = linkedFunction(info)) return linked;
    // If it is a pending specialization another module already published,
    // consume those bytes (or helpUntil / build-on-miss) via the single serve path so
    // we don't synthesize a build-order-divergent second copy. Otherwise genFunction
    // its own AST (an ordinary non-generic callee has no spec-store entry: servePendingSpec
    // is a fast false and we fall through).
    if (servePendingSpec(info->mangledName, info->module)) return linkedFunction(info);
    // Need an AST to genFunction it -- or, for one of this compile's coroutines, its declaration.
    if (info->declAst) {
        genFunction(*info->declAst, info->module);
    } else if (auto coro = coroutineDecls_.find(info); coro != coroutineDecls_.end() && info->module == moduleName_) {
        genOwnCoroutineDecl(*coro->second);
    }
    return linkedFunction(info);
}

// Records in comptimeRanModules each other module whose code `root` can run, or whose global it
// can read: the stored result follows those bodies and initializers. Called once every body
// `root` reaches is linked.
void IRGen::recordComptimeRan(Function* root) {
    std::vector<Function*> worklist = {root};
    FlatSet<Function*> seen = {root};
    auto reach = [&](Function* f) {
        if (f && seen.insert(f).second) worklist.push_back(f);
    };
    auto note = [&](ISymbol module) {
        return !module.empty() && module != moduleName_ && ir_->comptimeRanModules.insert(module).second;
    };
    auto call = [&](const CallableInfo* ci) {
        if (!ci || ci->kind != CallableInfo::ImplKind::FUNCTION) return;
        note(ci->module);
        reach(linkedFunction(ci));
    };
    while (!worklist.empty()) {
        Function* fn = worklist.back();
        worklist.pop_back();
        for (const auto& blk : fn->blocks) {
            if (!blk) continue;
            for (const Instruction& in : blk->instructions) {
                if (in.callTarget) call(in.callTarget);
                if (in.op == OpRegistry::DROP) {
                    TypeInfo::ConstPointer t = types_.canonical(in.callReturnType);
                    if (t) call(t->unwrap()->destructor_);
                }
                const OpndGlobal* g = std::get_if<OpndGlobal>(&in.operand);
                if (!g || !note(g->module)) continue;
                for (Function* init : ir_->depInitFunctions) {
                    auto home = ir_->depHookModule.find(init);
                    if (home != ir_->depHookModule.end() && home->second == g->module) reach(init);
                }
            }
        }
    }
}

// Compile what the wrappers (and the init / fini functions the interpreter also runs) reach
// but has no body yet: a BFS over their CALLs, function addresses and DROPs, serving a pending
// generic specialization as it is reached. Only what is reached: during a module's check the
// module's own globals are not laid out yet, so a pending body the run never calls, built here,
// fails on the first module const it reads.
FlatSet<Function*> IRGen::demandCompileRunCallees(Function* wrapper, Function* freezeWrapper,
                                                             Function* freezeDropWrapper) {
    BodyNeededNow needNow(*this);   // the wrapper executes now: its closure needs bodies
    // Demand-compile any ordinary user-defined function the wrapper
    // (or its transitive callees) calls but that hasn't been Pass-3'd
    // yet. The wrapper executes RIGHT NOW; if it CALLs a callable
    // whose `function` is still null, the interpreter throws
    // "function body not linked." This is the same shape as the
    // pending-specs loop above, but for non-generic functions —
    // typical trigger is a #literal-synthesized #run that calls the
    // sigil handler before the script's Pass 3 has reached it.
    //
    // We BFS: a freshly-compiled callee may itself reveal more
    // unlinked CALLs (e.g., handler → escape_cstr → other std
    // functions). Stop when a sweep finds nothing new.
    // An imported module's globals that its __phorm_init builds (a `const char*` into rodata,
    // a `string`, any constructed value) hold their values only once that init has run, and
    // runInit below runs the inits this IR has been served. generate() serves them for a final
    // program only, so a #run in a MODULE compile would read every such dep global as zero or null
    // (a `const char*` crashes the compiler in strlen). Serve them here for the comptime interpreter:
    // idempotent per module (depInitModules), and the served bodies stay `imported`, so the
    // module's pmod never carries them.
    serveDepInitFunctions();
    auto ctx2 = saveContext();
    std::vector<Function*> worklist = { wrapper };
    FlatSet<Function*> seen = { wrapper };
    if (freezeWrapper) { worklist.push_back(freezeWrapper); seen.insert(freezeWrapper); }
    if (freezeDropWrapper) { worklist.push_back(freezeDropWrapper); seen.insert(freezeDropWrapper); }
    // interp->runInit() executes __phorm_init, whose global-initializer
    // CALLs are NOT reachable from the wrapper — e.g. a global
    // `GBoxG2<int> g = GBoxG2(5);` whose ctor specialization GBoxG2@int is a
    // script function still awaiting Pass 3. Pass 2 already emitted the CALL
    // into __phorm_init (generateInitFunction runs before Pass 3), so runInit
    // would throw "function body not linked" for it. Seed the BFS with the
    // init function so its callees are demand-compiled alongside the wrapper's.
    if (ir_->initFunction && seen.insert(ir_->initFunction).second) {
        worklist.push_back(ir_->initFunction);
    }
    for (Function* init : comptimePrefixInits_)
        if (seen.insert(init).second) worklist.push_back(init);
    // And __phorm_fini, which the interpreter's runFini executes the same way: its DROPs
    // of the prefix globals call their destructors. A script global with a user destructor
    // would otherwise reach teardown with its destructor never compiled here.
    if (ir_->finiFunction && seen.insert(ir_->finiFunction).second) {
        worklist.push_back(ir_->finiFunction);
    }
    auto demand = [&](const CallableInfo* info) {
        // Already linked or built now: descend, its body may hold unlinked callees.
        if (Function* linked = demandBody(info); linked && seen.insert(linked).second)
            worklist.push_back(linked);
    };
    // The unit's function-pointer globals, by offset, and the function each starts out holding
    // (stampFunctionPointerGlobals): reading one is a call to come, as a function's address is.
    FlatMap<size_t, const CallableInfo*> pointerGlobals;
    for (const GlobalVariable& gv : ir_->globals.variables)
        if (!gv.externInitName.empty() && gv.type && types_.isCallable(gv.type))
            if (const CallableInfo* target = callables_.resolveCallName(gv.externInitName))
                pointerGlobals.emplace(gv.offset, target);
    while (!worklist.empty()) {
        Function* fn = worklist.back();
        worklist.pop_back();
        for (auto& blk : fn->blocks) {
            for (const auto& instr : blk->instructions) {
                const OpndGlobal* global = std::get_if<OpndGlobal>(&instr.operand);
                if (global && (global->module.empty() || global->module == moduleName_ ||
                               global->module == comptimeUnit_)) {
                    auto held = pointerGlobals.find(static_cast<size_t>(global->offset));
                    if (held != pointerGlobals.end()) demand(held->second);
                }
                if ((instr.op == OpRegistry::CALL || instr.op == OpRegistry::FUNC_ADDR) && instr.callTarget) {
                    // A function's address is a call to come: `apply(f, x)` reaches f through it.
                    demand(instr.callTarget);
                } else if (instr.op == OpRegistry::DROP) {
                    // Not yet a CALL (expandDropsToCalls runs in the pipeline below): the
                    // destructor it will call, found the way that expansion finds it.
                    TypeInfo::ConstPointer t = types_.canonical(instr.callReturnType);
                    if (t && t->isConst() && t->base) t = t->base;
                    if (t && t->destructor_) demand(t->destructor_);
                }
            }
        }
    }
    restoreContext(std::move(ctx2));
    return seen;
}

void IRGen::dumpRunWrapperIr(const Function* wrapper) {
    std::fprintf(stderr, "\n=== Throwaway #run wrapper IR ===\n");
    std::fprintf(stderr, "Function: %s (stackSize=%zu)\n", wrapper->name.c_str(), static_cast<size_t>(wrapper->stackSize));
    for (const auto& block : wrapper->blocks) {
        std::fprintf(stderr, "  %s:\n", block->label.c_str());
        for (size_t i = 0; i < block->instructions.size(); ++i) {
            std::fprintf(stderr, "    [%zu] %s\n", i, renderInstr(block->instructions[i]).c_str());
        }
    }
    std::fflush(stderr);
}

// The bounded freeze run: the value the #run left in its result global, copied into the
// freeze arena, serialized to an image in rodata with its relocation table; then the
// value itself destroyed. Throws on a value that cannot cross to runtime.
IRGen::RunFreezeCapture IRGen::captureFrozenRunValue(Interpreter* interp, TypeInfo::ConstPointer returnType,
                                                     size_t resultOffset, Function* freezeWrapper,
                                                     Function* freezeDropWrapper) {
    RunFreezeCapture fc;
    // v is orphaned once its image is captured -- and equally when the freeze REFUSES it,
    // since the throw leaves nothing else to run its destructor: destroy it with freeze
    // inactive (real phorm_free), or it leaks.
    // resultOffset is own-0-based (module-local); the result lives at
    // ownGlobalBase + resultOffset in the unified buffer (dep blocks precede the own block).
    auto dropResult = [&]() {
        if (!freezeDropWrapper) return;
        void* vaddr = const_cast<char*>(
            interp->getGlobalMemory().data()) + interp->ownGlobalBase() + resultOffset;
        const int64_t _preDrop = kLazyIrDebug ? phorm_live_alloc_count() : 0;
        interp->callFunctionSync(freezeDropWrapper,
                                 { reinterpret_cast<int64_t>(vaddr) });
        if (kLazyIrDebug)
            fprintf(stderr, "[lazy-ir] freeze drop %s: live %lld -> %lld (vaddr=%p)\n",
                    returnType->name.c_str(), (long long)_preDrop,
                    (long long)phorm_live_alloc_count(), vaddr);
    };
    // Type-driven freeze rejection. Before running any capture, refuse a value
    // whose owned graph holds a code-bearing handle (closure / function_ptr /
    // coroutine / generator / actor). Such a handle's identity is process-local (an
    // interpreter funcId, a capture env, a fiber) and cannot be reconstructed at
    // program startup; under the interpreter the code reference is a small funcId
    // integer, so the runtime pointer barrier (phorm_freeze_error) never sees it —
    // this structural type check is the reliable gate. Clean compile error, never a
    // silent miscompile or a startup bad-free.
    if (auto handle = types_.findNonFreezableHandle(returnType)) {
        std::string msg = "IRGen: #run: comptime value of type '";
        msg += returnType->name.c_str();
        msg += "' holds a non-owned code handle '";
        msg += handle->name.c_str();
        msg += "' (closure/function_ptr/coroutine/generator/actor) — not freezable "
               "across the comptime->runtime boundary";
        dropResult();
        throw std::runtime_error(msg);
    }
    // Bounded value-capture run. Redirect the allocation family into
    // the freeze arena, allocate the copy-ctor ROOT from that arena
    // (so root + every transitive allocation share one arena and all
    // interior pointers are arena→arena typed stores = class-1
    // relocs), run the copy ctor via the synthetic wrapper on the
    // SAME interpreter that holds v, then close the arena. The
    // provenance barrier records the reloc list during the run.
    phorm_freeze_begin();
    // Tell the barrier the parent rodata range so a stored pointer
    // into a string literal etc. is classified class-2, not
    // mistaken for a borrowed pointer.
    const auto& ro = interp->getRodataMemory();
    phorm_freeze_set_rodata(ro.data(), ro.size());
    void* root = phorm_alloc(returnType->size);   // redirected → arena
    const int64_t _preFreeze = kLazyIrDebug ? phorm_live_alloc_count() : 0;
    interp->callFunctionSync(freezeWrapper,
                             { reinterpret_cast<int64_t>(root) });
    if (kLazyIrDebug)
        fprintf(stderr, "[lazy-ir] freeze copy %s: live %lld -> %lld\n",
                returnType->name.c_str(), (long long)_preFreeze,
                (long long)phorm_live_alloc_count());
    // A non-owned/borrowed/code pointer in the frozen value is
    // not RAII-sound and cannot cross the comptime→runtime boundary
    // — reject cleanly (a compile error, never a silent miscompile
    // or crash). Query while the arena is still alive; the message
    // string outlives phorm_freeze_end.
    const char* ferr = phorm_freeze_error();
    std::string freezeErr = ferr ? ferr : "";
    if (freezeErr.empty()) {
        // Serialize the captured graph into one linear image
        // + a resolved relocation table (class-1 image-internal,
        // class-2 parent-rodata).
        phorm_freeze_finalize();
        // Copy the image into parent rodata and carry the
        // (rodata-relative) reloc table out so the global-init path
        // can register a FreezeThaw. Must read before
        // phorm_freeze_end frees the arena.
        size_t isz = phorm_freeze_image_size();
        if (isz > 0) {
            fc.imageOff = ir_->rodata.getDataOffset(
                reinterpret_cast<const char*>(phorm_freeze_image_data()), isz);
            fc.rootOff  = phorm_freeze_root_offset();
            size_t rn = phorm_freeze_reloc_table_count();
            fc.relocs.reserve(rn);
            for (size_t i = 0; i < rn; ++i) {
                size_t so = 0, to = 0;
                int kind = phorm_freeze_reloc_entry(i, &so, &to);
                if (kind > 0) fc.relocs.push_back({kind, so, to});
            }
            fc.imaged = true;
            COMPTIME_LOG("evalRunBlock: freeze image isz=%zu fImageOff=%zu "
                         "fRootOff=%zu nrelocs=%zu\n",
                         isz, fc.imageOff, fc.rootOff, rn);
        }
    }
    phorm_freeze_end();
    if (!freezeErr.empty()) {
        dropResult();
        throw std::runtime_error("IRGen: #run: " + freezeErr);
    }
    // v's frozen image is captured; the parent materialises an INDEPENDENT copy -- local
    // via emitMaterializeFromImage, or a global via __phorm_thaw.
    if (fc.imaged) dropResult();
    fc.ran = true;
    return fc;
}


// Macro kernel: comptime-eval a Syntax-typed expression and read out the
// resulting arena handle: wrap in `{ return src; }`, run evaluateRunBlock with
// t_syntax (which is in the isSimple set — fits in RAX), read raxValue.
// The caller (TypeChecker::evaluateSyntaxOperand) sets
// g_comptimeSyntaxArena so the __syn_*_lit / __syn_instantiate intrinsics
// invoked during evaluation can register / look up Syntax nodes.
std::optional<int64_t> IRGen::evaluateSyntaxSource(Node& sourceExpr,
                                                    IR& ir,
                                                    DiagnosticEngine& diag) {
    ir_ = &ir;
    auto& b = types_.builtins();

    // Validate source type: dispatch per NodeKind onto the right inferredType field; the union doesn't expose
    // a uniform accessor so we case on kind.
    TypeInfo::ConstPointer srcType = nullptr;
    switch (sourceExpr.kind) {
    case NodeKind::CALL:        srcType = sourceExpr.call.inferredType; break;
    case NodeKind::IDENTIFIER:  srcType = sourceExpr.identifier.inferredType; break;
    case NodeKind::QUOTE_EXPR:  srcType = sourceExpr.quoteExpr.inferredType; break;
    default:                    srcType = nullptr; break;
    }
    if (srcType != b.t_syntax) {
        diag.error(Strng("#graft: comptime-eval source must produce 'Syntax' (got ")
                       + (srcType ? srcType->name.c_str() : "<unresolved>") + ")",
                   sourceExpr.getLocation(), "");
        ir_ = nullptr;
        return std::nullopt;
    }

    // Wrap in `{ return source; }`.
    auto retNode = Node::makeReturnStmt(sourceExpr.clone());
    retNode->setLocation(sourceExpr.line, sourceExpr.column,
                         sourceExpr.endLine, sourceExpr.endColumn);
    retNode->sourceId = sourceExpr.sourceId;
    auto block = Node::makeBlock({});
    block->block.statements.push_back(std::move(retNode));
    block->setLocation(sourceExpr.line, sourceExpr.column,
                       sourceExpr.endLine, sourceExpr.endColumn);
    block->sourceId = sourceExpr.sourceId;

    auto result = evaluateRunBlock(*block, b.t_syntax);
    int64_t handle = result.raxValue;
    ir_ = nullptr;

    MACRO_LOG("EVAL-RESULT rax=%lld ir=%p mod='%s'",
              (long long)handle, (void*)&ir, moduleName_.empty() ? "?" : moduleName_.c_str());

    return handle;
}

void IRGen::rerunEvaluation(Function* evaluation) {
    if (!comptimeInterp_ || !evaluation)
        throw std::logic_error("IRGen::rerunEvaluation: nothing has been evaluated here");
    comptimeInterp_->callFunctionSync(evaluation, {});
}

// Destroy a comptime child interpreter, running its __phorm_fini FIRST.
//
// genRunExpr releases the child early, before emitting, so the child's
// globalMemory is not held across the emit. A bare `interp.reset()` does that
// but destroys the unique_ptr, so ~RunBlockResult -- whose job is the runFini
// that reclaims the prefix globals runInit constructed -- then finds a null
// pointer and skips it. reset frees "globalMemory (the pointer storage), not the
// heap the pointer references", and that heap is exactly what fini reclaims, so
// an early release without it leaks every heap-owning global its module init
// constructed, once per value-returning #run block.
//
// Safe against the parent's ownership of the result: __phorm_fini covers the
// PREFIX globals only -- the `#run` result slot __run_result_N is created after
// that fini is generated, so it is never dropped here, which is what lets the
// third site hand the child's heap block to the parent.
//
// Not noexcept-critical like ~RunBlockResult, but it runs interpreted Phorm
// destructors that can throw, and a teardown failure must not abort an
// otherwise-good compile -- so report and carry on, as the destructor does.
static void releaseComptimeChild(std::unique_ptr<Interpreter>& interp) {
    if (!interp) return;
    // The invariant this helper holds, reported directly: an
    // early release that runs fini. A leak of comptime-constructed globals
    // means this line did not appear for the #run that constructed them.
    if (kLazyIrDebug)
        fprintf(stderr, "[lazy-ir] releaseComptimeChild: runFini + destroy interp=%p\n", (void*)interp.get());
    try {
        interp->runFini();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "comptime teardown error: %s\n", e.what());
    }
    interp.reset();
}

std::optional<std::vector<uint8_t>> IRGen::plainRunBytes(const Node& expr) {
    const TypeInfo::ConstPointer type = expr.runExpr.inferredType;
    if (!types_.isPlainData(type)) return std::nullopt;
    const auto& b = types_.builtins();
    // A scalar comes back in RAX or XMM0 (scalarValue), anything else in the child's memory.
    const bool scalar = types_.isNumeric(type) || type == b.t_bool || type == b.t_char;
    const CallableRegistry::RunBlockCacheKey key{expr.sourceId, expr.line, expr.column};
    auto& cache = callables_.runBlockCache();
    auto it = cache.find(key);
    if (it == cache.end()) {
        RunBlockResult r = evaluateRunBlock(*expr.runExpr.body, type);   // its destructor tears the child down
        // The interpreter that ran it: the per-call child, or on a comptime graft's gen the
        // persistent one, which the result does not own (r.interp is null there).
        Interpreter* ran = r.interp ? r.interp.get() : comptimeInterp_.get();
        if (!ran) throw std::logic_error("plainRunBytes: a #run evaluated with no interpreter");
        CallableRegistry::RunBlockCacheEntry entry;
        if (scalar) {
            entry.scalarValue = types_.isFloatingPoint(type) ? ran->getXmm0Bits() : r.raxValue;
        } else {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(ran->getGlobalMemory().data()) +
                               ran->ownGlobalBase() + r.resultOffset;
            entry.bytes.assign(p, p + type->size);
        }
        it = cache.emplace(key, std::move(entry)).first;
    }
    std::vector<uint8_t> bytes(type->size);
    if (scalar) std::memcpy(bytes.data(), &it->second.scalarValue, type->size);
    else bytes = it->second.bytes;
    return bytes;
}

VReg IRGen::genRunExpr(const Node& expr, int32_t& owned) {
    owned = INT32_MIN;
    auto returnType = expr.runExpr.inferredType;
    // Plain data is its bytes: a scalar becomes an immediate, anything else a captured
    // value with no pointer to chase.
    if (auto bytes = plainRunBytes(expr)) {
        if (types_.isNumeric(returnType) || returnType == types_.builtins().t_bool ||
            returnType == types_.builtins().t_char) {
            int64_t raw = 0;
            std::memcpy(&raw, bytes->data(), returnType->size);
            return emitScalarConst(returnType, raw);
        }
        return emitCapturedValue(returnType, bytes->data());
    }

    // Cache lookup. See runBlockCache() in callable_registry.h for the
    // motivation: the throwaway IRGen built during typecheck-time #graft
    // evaluation and the post-typecheck parent IRGen each genRunExpr the
    // same source-level RUN_EXPR (each sees its own clone, which is why
    // we key on location rather than &expr). Reusing the captured value
    // means only the first evaluation allocates backing heap; every IR's
    // rodata then points at that same allocation, and the parent's
    // __phorm_fini owns the single free at runtime exit.
    CallableRegistry::RunBlockCacheKey cacheKey{expr.sourceId, expr.line, expr.column};
    auto& cache = callables_.runBlockCache();
    auto cit = cache.find(cacheKey);
    if (cit != cache.end()) {
        const auto& entry = cit->second;
        // Composite. Freeze path: re-materialise from the same rodata
        // image (relocs already applied at startup via the freezeImages
        // entry registered on the first occurrence). Legacy path: feed
        // the cached bytes through emitCapturedValue.
        if (entry.imaged) {
            if (freezeGlobalInitCtx_) {
                // Global-init context: a cached freeze image must NOT be materialized at the
                // init site. The image is un-relocated until __phorm_thaw runs (AFTER
                // __phorm_init), so a copy-ctor here follows a stale offset pointer -> garbage
                // size -> "phorm_alloc absurd size". Mirror the cache-MISS freeze-global path:
                // (re)register the FreezeImage in THIS gen (deduped by imageOff) so __phorm_thaw
                // relocates it, then set pendingFreeze_ so generateInitFunction registers a
                // FreezeThaw and SKIPS the store. Without this the cache-hit path (a second gen
                // evaluating the same global #run) crashes on heap-backed frozen globals.
                bool known = false;
                for (const auto& fi : ir_->freezeImages)
                    if (fi.imageRodataOff == entry.imageOff) { known = true; break; }
                if (!known) {
                    IR::FreezeImage fi;
                    fi.imageRodataOff = entry.imageOff;
                    for (const auto& r : entry.imageRelocs)
                        fi.relocs.push_back(r);
                    ir_->freezeImages.push_back(std::move(fi));
                }
                pendingFreeze_ = PendingFreeze{ entry.imageOff, entry.imageRootOff, returnType, {} };
                VReg dummy = allocGprWord();   // placeholder; the value is the frozen image
                emit(Instr::mov_ri(dummy, 0));
                return dummy;
            }
            return emitMaterializeFromImage(entry.imageOff, entry.imageRootOff,
                                            returnType, owned);
        }
        return emitCapturedValue(returnType, entry.bytes.data());
    }

    auto [childImage, interp, resultOffset, raxValue, freezeResultOffset, freezeRan,
          fImaged, fImageOff, fRootOff, fRelocs] =
        evaluateRunBlock(*expr.runExpr.body, returnType);
    (void)childImage;   // owned here so it outlives `interp`, whose data segments it holds
    (void)freezeResultOffset; (void)freezeRan; (void)raxValue;   // a scalar is plainRunBytes's
    // If the freeze image was emitted to rodata, stash it for
    // generateInitFunction to register a FreezeThaw for the target
    // global (and skip the legacy init store). Non-global callers leave
    // it unconsumed and keep the legacy emitCapturedValue VReg below.
    pendingFreeze_.reset();
    if (fImaged) {
        pendingFreeze_ = PendingFreeze{ fImageOff, fRootOff, returnType, fRelocs };
        // Single registration point for the deduped reloc-apply set:
        // every distinct frozen image gets its relocs
        // applied once at startup by __phorm_thaw — required for BOTH
        // globals and locals (a local copy-constructs from the relocated
        // image at its #run site). Dedup by imageOff (cached #run reuse
        // → same offset). generateInitFunction adds only the
        // copy-into-global FreezeThaw; relocs live here.
        bool known = false;
        for (const auto& fi : ir_->freezeImages)
            if (fi.imageRodataOff == fImageOff) { known = true; break; }
        COMPTIME_LOG("genRunExpr: register freezeImage off=%zu known=%d "
                     "(total images now=%zu)\n",
                     fImageOff, known ? 1 : 0,
                     ir_->freezeImages.size() + (known ? 0u : 1u));
        if (!known) {
            IR::FreezeImage fi;
            fi.imageRodataOff = fImageOff;
            for (const auto& r : fRelocs)
                fi.relocs.push_back(r);
            ir_->freezeImages.push_back(std::move(fi));
        }
    }

    // Complex type path.
    if (fImaged) {
        // Cache the image so a cached hit re-materialises from it; the child
        // interpreter is no longer needed once the value is an image.
        CallableRegistry::RunBlockCacheEntry entry;
        entry.imaged = true;
        entry.imageOff = fImageOff;
        entry.imageRootOff = fRootOff;
        for (const auto& r : fRelocs)
            entry.imageRelocs.push_back(r);
        cache.emplace(cacheKey, std::move(entry));
        releaseComptimeChild(interp);
        if (freezeGlobalInitCtx_) {
            // A global: __phorm_thaw fills the global from the
            // independent relocated image (generateInitFunction sees
            // pendingFreeze_, registers a FreezeThaw and SKIPS the
            // store). Return a cheap dummy -- no legacy emitCapturedValue
            // (which would alias v's heap and confuse the v-drop). v is
            // independent of the thawed value -> dropped by
            // evaluateRunBlock.
            VReg dummy = allocGprWord();   // placeholder; the value is the frozen image
            emit(Instr::mov_ri(dummy, 0));
            return dummy;
        }
        // Local / expression use (the production freeze path): the image
        // is in ir_->rodata and registered in ir_->freezeImages (relocs
        // applied once at startup by __phorm_thaw). Materialise at the
        // use site by copy-constructing from the relocated image root.
        return emitMaterializeFromImage(fImageOff, fRootOff, returnType, owned);
    }

    // Legacy path: non-frozen complex (bare char*, POD struct, simple /
    // POD-payload enum, buffer). Read from child interpreter memory and
    // reconstruct via emitCapturedValue. The interpreter must stay alive
    // during this call (pointers are live).
    // resultOffset is own-0-based; the result lives at ownGlobalBase+resultOffset.
    const size_t _ownBaseR = interp->ownGlobalBase();
    const void* resultPtr = interp->getGlobalMemory().data() + _ownBaseR + resultOffset;

    // Cache the captured bytes BEFORE emitCapturedValue copies them into
    // rodata, so subsequent IRGen passes reuse the same heap pointers.
    CallableRegistry::RunBlockCacheEntry entry;
    entry.bytes.assign(static_cast<const uint8_t*>(resultPtr),
                        static_cast<const uint8_t*>(resultPtr) + returnType->size);
    cache.emplace(cacheKey, std::move(entry));

    VReg result = emitCapturedValue(returnType, resultPtr);

    // Child interpreter can be destroyed now. The captured value in
    // parent rodata holds the child's heap pointers directly — parent
    // assumes ownership because RUN_EXPR is an isOwnedExpression, so the
    // var-decl's copy constructor is bypassed and the parent's scope-exit
    // DROP frees the child's heap block. Child tear-down (interp.reset)
    // only frees globalMemory (the pointer storage), not the heap the
    // pointer references, so no double-free. The prefix globals' OWN heap does
    // need reclaiming, which is what releaseComptimeChild's runFini does; it
    // never touches __run_result_N, so the block handed to the parent survives.
    releaseComptimeChild(interp);

    return result;
}

// ============================================================================
// emitMaterializeFromImage — copy-construct a frozen #run value at its use
// site from the relocated rodata image root
// ============================================================================
// The image was appended to ir_->rodata at freeze time and its relocs are
// applied ONCE at startup by __phorm_thaw (via ir_->freezeImages, registered
// by genRunExpr). Here we just deep-copy from the (already-relocated) image
// root into a fresh owned slot — the same copy machinery __phorm_thaw uses
// for globals, just with dest = a stack slot and timing = this #run site.
// Return convention mirrors emitCapturedValue exactly so callers (genVarDecl
// etc.) are unaffected: size<=8 → value in a GPR; size>8 → stack-slot addr.
VReg IRGen::emitMaterializeFromImage(size_t imageOff, size_t rootOff,
                                     TypeInfo::ConstPointer type, int32_t& owned) {
    COMPTIME_LOG("emitMaterializeFromImage: type=%s size=%zu imageOff=%zu "
                 "rootOff=%zu src=rodata+%zu copyCtor=%d\n",
                 type->name.c_str(), type->size, imageOff, rootOff,
                 imageOff + rootOff, type->copyCtor ? 1 : 0);
    // allocOwnedSlot, NOT allocStackSlot, and the difference is a leak.
    //
    // The source here is a frozen image in RODATA -- static, correctly never
    // freed. But materializing it copy-constructs a FRESH HEAP buffer into this
    // slot, and that buffer needs an owner. allocStackSlot allocates raw space:
    // no STACK_ALLOC marker, so drop elaboration never tracks the slot, and no
    // owned slot to report, so the consumer has nothing to consume.
    //
    // genVarDecl shallow-moves an owned rvalue into the variable and then emits
    // CONSUME_SLOT for the value's owned slot to stop the SOURCE being dropped too.
    // Reporting the slot (`owned`) covers both halves: the slot is tracked (so an
    // unconsumed materialize drops at scope exit) and the consumer consumes THIS
    // slot, so `string s = #run { ... };` does not retain its buffer forever.
    const int32_t destOff = allocOwnedSlot(type);
    owned = ownedSlotOf(destOff, type);
    VReg destReg = allocGprWord();
    emitFrameAddr(destReg, destOff);
    VReg srcReg = allocGprWord();   // rodata address
    emit(Instr::rodata_addr(srcReg, static_cast<int32_t>(imageOff + rootOff)));
    if (type->copyCtor) {
        auto* ptrType = types_.registerPointer(type);
        emitCtorToAddr(destReg, type->copyCtor, {srcReg}, {ptrType}, type);
    } else {
        // No user copy ctor: full field-wise deep copy from the
        // relocated image root into the owned slot — the SAME proven
        // path the freeze wrapper / __phorm_thaw use. The freeze-mode
        // per-leaf store is a correct plain clone here; the provenance
        // barrier is inactive (phorm_freeze_active()==false) so the
        // stores are no-ops to it.
        emitFieldCopyFreezeMode_ = true;
        emitFieldCopy(destReg, srcReg, 0, type);
        emitFieldCopyFreezeMode_ = false;
    }
    freeGpr(srcReg);
    // A register-carried value is its bytes: load them. An address-carried one -- a
    // buffer of any size -- IS the slot's address. Loading a <= 8-byte buffer's
    // contents here would hand its consumer bytes to use as an address: an int[]<1>
    // result's Array pointer, read through as the buffer (a crash for a local, a
    // double-free for a global).
    if (!type->isAddressCarried()) {
        VReg resultReg = allocGprFor(type);
        emitLoad(resultReg, destReg, 0, static_cast<uint8_t>(type->size), false);
        return resultReg;
    }
    return destReg;
}

// ============================================================================
// emitCapturedValue — Read value from interpreter memory and emit IR to reconstruct
// ============================================================================
// Walks the type tree recursively. The interpreter must remain alive during this
// call since we dereference pointers from its heap (same address space).

VReg IRGen::emitCapturedValue(TypeInfo::ConstPointer type, const void* valuePtr) {
    auto& b = types_.builtins();

    // The value's bytes as one immediate (a register-sized value with no heap).
    auto immediate = [&]() {
        int64_t value = 0;
        std::memcpy(&value, valuePtr, type->size);
        VReg reg = allocGprFor(type);
        emit(Instr::mov_ri(reg, value));
        return reg;
    };
    // A fresh stack slot holding the snapshot's bytes, bulk-copied from rodata.
    auto copyFromRodata = [&]() {
        VReg destReg = allocStackSlot(static_cast<int32_t>(type->size),
                                      static_cast<int32_t>(type->alignment));
        size_t rodataOff = ir_->rodata.getDataOffset(
            reinterpret_cast<const char*>(valuePtr), type->size);
        VReg srcReg = allocGprWord();   // rodata address
        emit(Instr::rodata_addr(srcReg, static_cast<int32_t>(rodataOff)));
        emitMemcpy(destReg, srcReg, type->size);
        freeGpr(srcReg);
        return destReg;
    };
    // Re-materialize the sub-value at `offset` and deep-copy it over the bulk
    // copy: the snapshot holds child-interpreter heap pointers there.
    auto rebuildAt = [&](VReg destReg, TypeInfo::ConstPointer subType, size_t offset) {
        VReg subVal = emitCapturedValue(subType, reinterpret_cast<const char*>(valuePtr) + offset);
        VReg subAddrReg = allocGprWord();   // frame address of the sub-value
        emit(Instr::lea_r(subAddrReg, destReg, static_cast<int32_t>(offset)));
        emitStoreDeepCopyValue(subAddrReg, subVal, subType);
        freeGpr(subAddrReg);
    };
    // A value that is not address-carried comes back in a register.
    auto inRegister = [&](VReg destReg) {
        if (type->isAddressCarried()) return destReg;
        VReg resultReg = allocGprFor(type);
        emitLoad(resultReg, destReg, 0, static_cast<uint8_t>(type->size), false);
        return resultReg;
    };

    // --- char* (pointer to null-terminated string in child rodata) ---
    if (type == b.t_char_ptr) {
        const char* childStr = *reinterpret_cast<const char* const*>(valuePtr);
        if (childStr) {
            size_t rodataOff = ir_->rodata.getStringOffset(childStr, strlen(childStr));
            VReg reg = allocGprFor(type);   // char*
            emit(Instr::rodata_addr(reg, static_cast<int32_t>(rodataOff)));
            return reg;
        }
        VReg reg = allocGprFor(type);   // char*, null
        emit(Instr::mov_ri(reg, 0));
        return reg;
    }

    // --- Struct ---
    if (type->isStruct()) {
        CALLABLES_LOG("emitCapturedValue: struct '" << type->name.c_str() << "' size=" << type->size
            << " needsCleanup=" << types_.needsCleanup(type)
            << " needsConstruction=" << types_.needsConstruction(type)
            << " copyCtor=" << (type->copyCtor ? type->copyCtor->mangledName.c_str() : "null")
            << " defaultCtor=" << (type->defaultCtor ? type->defaultCtor->mangledName.c_str() : "null"));
        if (!type->isAddressCarried() && !types_.needsCleanup(type)) {
            // Small POD struct: return value packed in register
            CALLABLES_LOG("  -> small POD path (value in register)");
            return immediate();
        }

        VReg destReg = copyFromRodata();

        // Recursively reconstruct fields that need construction.
        // Do NOT call the type's own constructor here: the rodata snapshot
        // contains child-interpreter heap pointers that must be individually
        // re-materialized via emitCapturedValue, not bulk-copied by a ctor.
        if (types_.needsConstruction(type)) {
            CALLABLES_LOG("  -> field reconstruction for " << type->fields.types.size() << " fields");
            for (size_t i = 0; i < type->fields.types.size(); ++i) {
                auto fieldType = type->fields.types[i];
                CALLABLES_LOG("    field[" << i << "] '" << type->fields.names[i].c_str()
                    << "' type='" << fieldType->name.c_str()
                    << "' needsConstruction=" << types_.needsConstruction(fieldType));
                if (types_.needsConstruction(fieldType))
                    rebuildAt(destReg, fieldType, type->fields.offsets[i]);
            }
        }
        return inRegister(destReg);
    }

    // --- Enum ---
    if (type->isEnum()) {
        // Simple enum (no payload, fits in register): return value directly
        if (!type->hasPayload() && !type->isAddressCarried()) return immediate();

        VReg destReg = copyFromRodata();   // tag + primitive payload

        // Reconstruct complex payload if needed
        if (types_.needsCleanup(type) && type->tagBytes() > 0) {
            int64_t tag = 0;
            std::memcpy(&tag, valuePtr, type->tagBytes());

            if (tag >= 0 && static_cast<size_t>(tag) < type->fields.types.size()) {
                auto payloadType = type->fields.types[tag];
                if (TypeInfo::isRealPayload(payloadType) && types_.needsCleanup(payloadType))
                    rebuildAt(destReg, payloadType, type->payloadOffset());
            }
        }
        return inRegister(destReg);
    }

    // --- Buffer ---
    if (type->isBuffer()) {
        VReg destReg = copyFromRodata();
        auto elemType = type->base;   // buffer T<N> -> element T

        // Reconstruct complex elements in place
        if (elemType && types_.needsCleanup(elemType)) {
            const size_t numElems = type->elementCount();
            for (size_t i = 0; i < numElems; ++i)
                rebuildAt(destReg, elemType, i * elemType->size);
        }

        return destReg;
    }

    // --- Primitive fallback (small value types <= 8 bytes) ---
    if (!type->isAddressCarried() && !types_.needsCleanup(type)) return immediate();

    throw std::runtime_error("IRGen: #run unsupported return type: " +
                             std::string(type->name.c_str()));
}
