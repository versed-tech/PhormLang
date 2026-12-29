// ============================================================================
// IRGen - GPR-First IR Generator Implementation
// ============================================================================

#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_freeze_begin/end (comptime materialization)
#include <platphorm/symbol_resolve.h>

#include <transphorm/actor_charging.h>
#include <transphorm/callable_registry.h>
#include <transphorm/environment_builder.h>
#include <transphorm/execution_context.h>
#include <transphorm/interpreter.h>
#include <transphorm/irgen.h>
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/registry_debug.h>
#include <transphorm/Strng.h>
#include <transphorm/type_registry.h>

#include <transphorm/cfg/pipeline.h>
//#include "cfg/transforms/reg_alloc.h"
#include <stdexcept>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>


// ============================================================================
// irgen_closures.cpp -- lambdas, closures, coroutine literals, yield
// ============================================================================

std::string IRGen::literalFunctionName(const char* kind, const Node& expr, int& counter) {
    if (!currentFunc_ || currentFunc_->name.empty()) {
        return "__" + std::string(kind) + "_" + std::to_string(counter++);
    }
    // A literal inside a charging version is the charging version of the plain encloser's
    // literal: its plain name, charging-named, so whatever reads a charging name (a charging
    // image's publisher, plainOfChargingName) reads it as one.
    const bool charging = isChargingName(currentFunc_->name);
    std::string enc = (charging ? plainOfChargingName(currentFunc_->name) : currentFunc_->name).c_str();
    for (char& c : enc) {
        bool ident = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
                     (c >= 'a' && c <= 'z') || c == '_';
        if (!ident) c = '_';
    }
    const std::string plain = enc + "_" + kind + "_L" + std::to_string(expr.line) + "_C" + std::to_string(expr.column);
    return charging ? chargingMangledName(ISymbol::intern(plain)).c_str() : plain;
}

// ============================================================================
// Lambda Expression
// ============================================================================

VReg IRGen::genLambda(const Node& expr) {
    assert(expr.kind == NodeKind::LAMBDA);
    const auto& lambda = expr.lambda;

    // 1. Generate a deterministic, collision-free name for the lambda body.
    // Derive it from the ENCLOSING function (its specialized mangled name
    // distinguishes e.g. sort@Array<int> from sort@Array<double> -- same
    // template line, different specialization) plus this lambda's source
    // position. No global counter, so the name is STABLE across IRGen
    // instances: a spec built by a comptime graft and consumed by the real
    // program agree on the name, and rebuilding the same spec is idempotent.
    // All non-identifier characters map to '_' so the name is a plain
    // identifier with no '@'/'$' mangling metacharacters.
    // The lambda inherits the enclosing function's MODULE (currentFnModule_),
    // not the IRGen's moduleName_ (empty in a consumer/comptime context):
    // under an empty module a use-site-synthesized comparator is left
    // unpublished and dangling when its owning specialization is consumed
    // from a spec built elsewhere.
    ISymbol ownerModule = currentFnModule_;
    std::string funcName = literalFunctionName("lambda", expr, lambdaCounter_);
    ISymbol funcNameSym = ISymbol::intern(funcName);

    // 2. Save current context
    auto savedContext = saveContext();

    // 3. Create new function for lambda body
    TypeInfo::ConstPointer returnType = lambda.type->fields.types[0];  // [0] is return type
    auto func = std::make_unique<Function>(funcNameSym, returnType);
    func->kind = FunctionKind::Lambda;

    // 4. Set up parameters (types are in lambda.type->fields.types[1..])
    for (size_t i = 0; i < lambda.names.size(); ++i) {
        auto paramType = lambda.type->fields.types[i + 1];
        func->params.push_back({lambda.names[i], paramType});
    }

    // 5. Initialize function context
    beginFunctionBody(func.get());
    pushScope();
    setupParams(func->params);
    prescanBody(*lambda.body, lambda.names);
    // Any lambda nested inside THIS lambda's body inherits this lambda's module
    // (which is the enclosing spec's module). saveContext above preserved the
    // outer value; restoreContext below puts it back.
    currentFnModule_ = ownerModule;

    // 6. Generate lambda body
    genBlock(*lambda.body);

    // Add implicit void return if function doesn't end with return
    // (genBlock doesn't add return for void functions automatically)
    ensureFunctionEpilogue(EpiloguePolicy::VoidIfNeededScoped);

    // 7. Add function to IR module (finalizeFunction registers callable + assigns funcId).
    // Attribute to the enclosing function's module (ownerModule), so a lambda
    // synthesized inside a module-owned generic specialization is published as a
    // serveable SpecEntry rather than left script-local and orphaned.
    Function* lambdaFn = finalizeFunction(std::move(func), ownerModule);

    // 8. Restore context
    restoreContext(std::move(savedContext));

    // 9. Emit FUNC_ADDR to get function pointer
    VReg resultReg = allocGprWord();    // FUNC_ADDR: code pointer
    emit(Instr::func_addr(lambdaFn->callable, resultReg));

    return resultReg;
}

// ============================================================================
// Closure Expression
// ============================================================================

// The value each captured variable contributes to a new environment, read in the
// ENCLOSING scope, for emitEnvAllocStore -- shared by closures and coroutine literals.
//
// Owning captures (layout.copyCtors[i] != null): the SOURCE ADDRESS, so
// emitEnvAllocStore can call the type's copy ctor with (dest=env+offset,
// src=&source_var) -- addressForRead, which copies a register-held source to a tmp slot
// so there is an address to hand to the copy ctor.
//
// Primitive captures: the value's bits in a word (a small buffer's bytes), or its
// address when over 8 bytes.
std::vector<VReg> IRGen::emitCaptureSources(const EnvironmentLayout& envLayout) {
    std::vector<VReg> capturedValueRegs;
    for (size_t i = 0; i < envLayout.size(); ++i) {
        ISymbol varName = envLayout.names[i];
        auto varLookup = lookupVarOrGlobal(varName);
        if (!varLookup.found()) {
            throw std::runtime_error("Captured variable not found: " + std::string(varName.c_str()));
        }
        TypeInfo::ConstPointer varType = envLayout.types[i];
        bool isOwning = envLayout.copyCtors[i] != nullptr;
        VReg valueReg;

        if (varLookup.global) {
            // TypeChecker::capturableBindings excludes globals: a body reaches a
            // global directly. A captured name resolving to one here means the
            // checker and IRGen disagree about what is in scope.
            throw std::runtime_error("Captured variable '" + std::string(varName.c_str()) +
                                     "' resolved to a global; globals are never captured");
        } else {
            const VarInfo& varInfo = *varLookup.local;
            if (isOwning) {
                // The SOURCE ADDRESS the copy ctor copies from: the storage's own, or a
                // temporary copy of a value held in a register.
                valueReg = addressForRead(varInfo);
            } else {
                valueReg = envValueWord(varInfo, varType);
            }
        }
        capturedValueRegs.push_back(valueReg);
    }
    return capturedValueRegs;
}

VReg IRGen::envValueWord(const VarInfo& info, TypeInfo::ConstPointer type) {
    if (!type->isAddressCarried()) {
        // A register-carried value travels as its bits in a GPR word.
        VReg v = readValue(info);
        if (!types_.isFloatingPoint(type)) return v;
        VReg bits = allocGprFor(type);
        emit(Instr::movq_rx(bits, v));
        return bits;
    }
    if (type->size <= 8) {
        // A small buffer travels as its BYTES (its value is its address), owning or not.
        VReg addr = readValue(info);
        VReg bytes = allocGprFor(type);
        emitLoad(bytes, addr, 0, static_cast<uint8_t>(type->size), false);
        freeGpr(addr);
        return bytes;
    }
    // Over 8 bytes: the address emitEnvAllocStore copies from.
    return readValue(info);
}

VReg IRGen::genClosure(const Node& expr) {
    assert(expr.kind == NodeKind::CLOSURE);
    const auto& closure = *expr.closure;

    // 1. Build environment layout from captured variables
    CaptureInfo captureInfo;
    captureInfo.names = closure.capturedNames;
    captureInfo.types = closure.capturedTypes;
    EnvironmentLayout envLayout = EnvironmentBuilder::build(captureInfo);

    // 2. Generate a deterministic, collision-free name for the closure body, and inherit the
    // ENCLOSING function's module, as genLambda above and for the reason its comment gives.
    //
    // Inside a module generic SPECIALIZED IN A CONSUMER, moduleName_ is empty, and a per-IRGen
    // counter would make the name depend on how many other closures that IRGen had emitted.
    // The specialization chain may be built in the COMPTIME IR (a backtick interpolation
    // anywhere in the program is a comptime #literal handler); when that IR is torn down every
    // ci built in it is unlinked, and each one carrying a module re-materializes on demand
    // from its SpecEntry. A closure with an EMPTY module and no SpecEntry has nothing to
    // re-materialize from, and its first indirect call dies with "CALL_INDIRECT: function
    // body not linked" (e.g. the comparator `priority_queue<int>()` builds in its ctor).
    ISymbol ownerModule = currentFnModule_;
    std::string funcName = literalFunctionName("closure", expr, closureCounter_);
    ISymbol funcNameSym = ISymbol::intern(funcName);

    // 3. Capture the current values of all captured variables BEFORE
    // switching context, while the enclosing scope's variables are visible.
    std::vector<VReg> capturedValueRegs = emitCaptureSources(envLayout);

    // 4. Save current context
    auto savedContext = saveContext();

    // 5. Create new function for closure body with __env as first parameter
    TypeInfo::ConstPointer returnType = closure.type->fields.types[0];  // [0] is return type
    auto func = std::make_unique<Function>(funcNameSym, returnType);
    func->kind = FunctionKind::Closure;

    // First parameter is the environment pointer
    func->params.push_back({ISYM("__env"), types_.builtins().t_byte_ptr});

    // Add actual closure parameters (types are in closure.type->fields.types[1..])
    for (size_t i = 0; i < closure.paramNames.size(); ++i) {
        auto paramType = closure.type->fields.types[i + 1];
        func->params.push_back({closure.paramNames[i], paramType});
    }

    // 6-7. Initialize function context, load captured variables from environment: a capture the
    // body writes keeps the write for the next call.
    beginEnvBody(func.get(), envLayout, closure.body.get());
    std::vector<ISymbol> bound = closure.paramNames;
    bound.insert(bound.end(), envLayout.names.begin(), envLayout.names.end());
    prescanBody(*closure.body, bound);

    // Any closure nested inside THIS closure's body inherits this closure's module (which is
    // the enclosing spec's module). saveContext above preserved the outer value; restoreContext
    // below puts it back.
    currentFnModule_ = ownerModule;

    // 8. Generate closure body
    genBlock(*closure.body);

    // Add implicit void return if function doesn't end with return
    ensureFunctionEpilogue(EpiloguePolicy::VoidIfNeededScoped);

    // 9. Add function to IR module. Attributed to the enclosing function's module
    // (ownerModule), so a closure synthesized inside a module-owned generic specialization is
    // published as a serveable SpecEntry rather than left script-local and orphaned.
    Function* closureFn = finalizeFunction(std::move(func), ownerModule);

    // 10. Restore context - now we're back in the enclosing scope
    restoreContext(std::move(savedContext));

    // 11. Generate per-literal env drop / copy helpers if this closure
    // has any owning captures. They get emitted as ordinary IR functions
    // finalized via finalizeFunction; __closure_create receives their
    // FUNC_ADDRs so phorm_destroy_closure / phorm_copy_closure can
    // dispatch through them. Null when all captures are primitive —
    // the runtime then falls back to flat free / memcpy.
    const CallableInfo* envDropFn = nullptr;
    const CallableInfo* envCopyFn = nullptr;
    if (envLayout.hasOwningCaptures()) {
        envDropFn = genEnvDropFn(funcName, envLayout);
        envCopyFn = genClosureEnvCopyFn(funcName, envLayout);
    }

    // 12. Allocate environment and store captured values (if any)
    int64_t envTotalSize = envLayout.empty() ? 0 : static_cast<int64_t>(envLayout.totalSize);
    VReg envPtrReg = emitEnvAllocStore(envLayout, capturedValueRegs);

    // 13. Get function address
    VReg funcPtrReg = allocGprWord();   // FUNC_ADDR: code pointer
    emit(Instr::func_addr(closureFn->callable, funcPtrReg));

    // 14. Resolve env drop / copy helper function addresses (null as 0)
    VReg envDropFnReg = emitHelperAddr(envDropFn);
    VReg envCopyFnReg = emitHelperAddr(envCopyFn);

    // 15. Create closure object via
    // __closure_create(func, env, env_size, env_drop_fn, env_copy_fn) -> closure
    VReg envSizeReg = allocGprWord();   // size_t argument to __closure_create
    emit(Instr::mov_ri(envSizeReg, envTotalSize));

    VReg closureReg = allocGprWord();   // closure handle (pointer-sized)
    std::vector<VReg> createArgs = {funcPtrReg, envPtrReg, envSizeReg, envDropFnReg, envCopyFnReg};
    std::vector<TypeInfo::ConstPointer> createArgTypes = {
        types_.builtins().t_byte_ptr,
        types_.builtins().t_byte_ptr,
        types_.builtins().t_size_t,
        types_.builtins().t_byte_ptr,
        types_.builtins().t_byte_ptr
    };
    emit(Instr::call(callables_.builtins().closure_create, createArgs, std::move(createArgTypes), closureReg, false, currentScopeId(), closure.type));
    // The closure is an owned value of its statement, as a call's result is: a binding or a
    // by-value parameter takes it, and otherwise it is dropped at the statement's end.
    // Tracked only as the creating call's allocation, it would live to the end of the
    // enclosing block (reference ch07: a temporary dies with its full statement).
    trackTemporaryIfUnowned(closureReg, closure.type);

    freeGpr(envSizeReg);
    freeGpr(envDropFnReg);
    freeGpr(envCopyFnReg);
    freeGpr(funcPtrReg);
    freeGpr(envPtrReg);

    return closureReg;
}

// ============================================================================
// Per-closure Env Drop / Copy Helper Generation
// ============================================================================
//
// For every closure literal with at least one owning (needsCleanup)
// capture, IRGen emits two small helper functions alongside the body:
//
//   void __closure_<N>_env_drop(byte* envPtr)
//       For each env slot with a non-null destructor, call
//       dtor(envPtr + offset). Primitive slots are skipped.
//
//   byte* __closure_<N>_env_copy(byte* srcEnv)
//       Allocate a new env via phorm_malloc(envSize), bulk-memcpy the
//       whole buffer (picks up every primitive slot cleanly and leaves
//       owning slots shallow-aliased), then for each owning slot call
//       copyCtor(newEnv + offset, srcEnv + offset). The copy ctor
//       reads *src and writes a freshly-allocated clone to *dest,
//       overwriting the shallow alias left by memcpy. Returns the
//       new env pointer.
//
// Both helpers are emitted as ordinary IR functions and resolved by
// FUNC_ADDR at closure-create time. Their addresses are stored in the
// closure struct so phorm_destroy_closure and phorm_copy_closure can
// dispatch through them without any per-closure type metadata in the
// runtime.
// ============================================================================

VReg IRGen::emitHelperAddr(const CallableInfo* helper) {
    VReg r = allocGprWord();        // helper FUNC_ADDR, or null
    if (!helper) emit(Instr::mov_ri(r, 0));
    else         emit(Instr::func_addr(helper, r));
    return r;
}

const CallableInfo* IRGen::genEnvDropFn(const std::string& baseName, const EnvironmentLayout& envLayout) {
    ISymbol funcSym = ISymbol::intern((baseName + "_env_drop").c_str());

    auto savedContext = saveContext();

    auto func = std::make_unique<Function>(funcSym, types_.builtins().t_void);
    func->params.push_back({ISYM("envPtr"), types_.builtins().t_byte_ptr});

    beginFunctionBody(func.get());
    pushScope();
    setupParams(func->params);

    VReg envReg = func->paramVirtRegs[0];

    // For each owning slot, call dtor(envPtr + offset). The destructor
    // signature is `void(T*)` — T being the slot type. We pass a LEA
    // of envPtr+offset as the T* argument.
    for (size_t i = 0; i < envLayout.size(); ++i) {
        const CallableInfo* dtor = envLayout.destructors[i];
        if (!dtor) continue;
        TypeInfo::ConstPointer slotType = envLayout.types[i];
        int32_t offset = static_cast<int32_t>(envLayout.offsets[i]);

        VReg slotAddr = emitAddrAt(envReg, offset);

        auto* ptrType = types_.registerPointer(slotType);
        std::vector<VReg> dtorArgs = {slotAddr};
        std::vector<TypeInfo::ConstPointer> dtorArgTypes = {ptrType};
        emitVoidCall(dtor, dtorArgs, std::move(dtorArgTypes), currentScopeId());
        freeGpr(slotAddr);
    }

    popScope();
    genFrameExit(NO_REG, false);

    // Same module attribution as the closure body this helper belongs to: genClosure calls
    // this AFTER restoreContext, so currentFnModule_ is the ENCLOSING function's module again,
    // which is exactly the owner the body was finalized under. moduleName_ would orphan the
    // drop helper of a capturing closure inside a module generic as it would the body -- and
    // __closure_create takes its FUNC_ADDR, so an unlinked helper is the same runtime failure.
    const CallableInfo* helper = finalizeFunction(std::move(func), currentFnModule_)->callable;
    restoreContext(std::move(savedContext));
    return helper;
}

const CallableInfo* IRGen::genMonitorThunkFn(TypeInfo::ConstPointer closureType,
                                  int callSiteLine, int callSiteColumn) {
    auto& b = types_.builtins();

    // closureType signature: [void, i64, ExitReason, char*, size_t]
    //   fields.types[0] = void (return)
    //   fields.types[1] = i64        (monitor ref)
    //   fields.types[2] = ExitReason
    //   fields.types[3] = char*      (exit message bytes)
    //   fields.types[4] = size_t     (exit message length)
    // The message is forwarded as POINTER + LENGTH and nothing more: the
    // compiler has no idea what a string is, so wrapping is the Phorm
    // code's business (`string(msg, len)` if it wants one). The closure
    // body is responsible for routing the death notification (typically
    // `send(captured_watcher, ...)`); the runtime just invokes it on
    // death and sends nothing itself.
    const auto& csig = closureType->fields.types;
    if (csig.size() != 5) return nullptr;

    auto* charPtrType    = b.t_char_ptr;
    auto* closurePtrType = types_.registerPointer(closureType);

    // Deterministic name + the ENCLOSING function's module, exactly as genClosure and
    // genCoroutineLiteral: otherwise a monitor() inside a module generic specialized in a
    // consumer is unlinked by the comptime-IR teardown with no SpecEntry to re-materialize
    // from. That failure is SILENT: the program exits 0 and prints "phorm monitor: no
    // dispatch entry for thunk (funcId=N) -- death notification not delivered", and a
    // supervisor never learns its worker died.
    //
    // The position comes from the CALL SITE rather than a per-IRGen counter because a
    // SpecEntry is keyed by NAME: a counter that depends on how many monitors this IRGen
    // already emitted would publish under one name and look up under another.
    std::string name;
    if (currentFunc_ && !currentFunc_->name.empty()) {
        std::string enc = currentFunc_->name.c_str();
        for (char& c : enc) {
            bool ident = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
                         (c >= 'a' && c <= 'z') || c == '_';
            if (!ident) c = '_';
        }
        name = enc + "_monitor_thunk_L" + std::to_string(callSiteLine) +
               "_C" + std::to_string(callSiteColumn);
    } else {
        name = "__monitor_thunk_L" + std::to_string(callSiteLine) +
               "_C" + std::to_string(callSiteColumn);
    }
    ISymbol funcSym = ISymbol::intern(name.c_str());

    auto savedContext = saveContext();

    auto func = std::make_unique<Function>(funcSym, b.t_void);
    func->params.push_back({ISYM("closureValue"), b.t_i64});
    func->params.push_back({ISYM("monitorRef"),   b.t_i64});
    func->params.push_back({ISYM("exitReason"),   b.t_i32});
    func->params.push_back({ISYM("exitMessageC"), charPtrType});  // char*
    func->params.push_back({ISYM("exitMessageLen"), b.t_size_t});
    func->params.push_back({ISYM("watcher"),      b.t_i64});

    beginFunctionBody(func.get());
    pushScope();
    setupParams(func->params);

    VReg closureValueReg = func->paramVirtRegs[0];
    VReg monitorRefReg   = func->paramVirtRegs[1];
    VReg exitReasonReg   = func->paramVirtRegs[2];
    VReg exitMessageCReg   = func->paramVirtRegs[3];
    VReg exitMessageLenReg = func->paramVirtRegs[4];
    // watcher param is passed for ABI compatibility with future Erlang-
    // style auto-route variants; the void-return design doesn't need it.
    VReg watcherReg      = func->paramVirtRegs[5];
    (void)watcherReg;

    // (1) Extract func_ptr / env_ptr from the closure handle.
    //     closureValue is the int64 thin pointer to the 24-byte heap
    //     struct {func_ptr, env_ptr, env_size, env_drop_fn, env_copy_fn}.
    VReg funcPtrReg = allocGprWord();   // func_ptr field of the closure struct
    emit(Instr::mov_rm(funcPtrReg, closureValueReg, 0));
    VReg envPtrReg = allocGprWord();    // env_ptr field
    emit(Instr::mov_rm(envPtrReg, closureValueReg, 8));

    // (2) Invoke the closure: func_ptr(env_ptr, ref, ExitReason, msg, len).
    //     Returns void — closure body does its own send/log/route.
    {
        std::vector<VReg> closureArgs = {
            envPtrReg, monitorRefReg, exitReasonReg, exitMessageCReg,
            exitMessageLenReg};
        std::vector<TypeInfo::ConstPointer> closureArgTypes = {
            b.t_byte_ptr, b.t_i64, b.t_exit_reason, charPtrType, b.t_size_t};
        emit(Instr::call_indirect(funcPtrReg, closureArgs,
                                  std::move(closureArgTypes),
                                  NO_REG, false, b.t_void));
    }
    freeGpr(funcPtrReg);
    freeGpr(envPtrReg);

    // (3) Drop the closure. The closure type's destructor takes a slot
    // pointer (T* into a slot holding the closure pointer) and runs
    // phorm_destroy_closure on the dereferenced value, which frees the
    // env via env_drop_fn (if any) and the closure struct itself.
    // Serve on demand: like every teardown site, a null cached destructor_ with the
    // HAS_DESTRUCTOR trait set (per-module compile) would silently skip the closure
    // teardown and leak its env. serveDestructor resolves + caches it (no-op when set).
    if (serveDestructor(closureType)) {
        VReg closureSlot = allocStackSlot(8, 8);
        emit(Instr::mov_mr(closureSlot, 0, closureValueReg));
        std::vector<VReg> dtorArgs = {closureSlot};
        std::vector<TypeInfo::ConstPointer> dtorArgTypes = {closurePtrType};
        emitVoidCall(closureType->destructor_, dtorArgs,
                     std::move(dtorArgTypes), 0);
        freeGpr(closureSlot);
    }

    popScope();
    genFrameExit(NO_REG, false);

    // Attribute to the enclosing function's module, not sym::BUILTIN. The thunk is
    // module-local synthesized code (like the closure env copy/drop helpers);
    // BUILTIN means "compiler/primitive-owned", so the module's published function
    // set would exclude it while the module's own code keeps the FUNC_ADDR to it,
    // and consumers' JIT compileAll would fail with
    // `lower_func_id_imm32 : target '__monitor_thunk_N' not in dispatch table`.
    //
    // currentFnModule_ rather than moduleName_: moduleName_ is EMPTY when the enclosing
    // generic is specialized in a CONSUMER, and currentFnModule_ equals moduleName_ during
    // a module's own compile.
    const CallableInfo* thunk = finalizeFunction(std::move(func), currentFnModule_)->callable;
    restoreContext(std::move(savedContext));
    return thunk;
}

const CallableInfo* IRGen::genClosureEnvCopyFn(const std::string& baseName,
                                               const EnvironmentLayout& envLayout) {
    ISymbol funcSym = ISymbol::intern((baseName + "_env_copy").c_str());
    int64_t envTotalSize = static_cast<int64_t>(envLayout.totalSize);

    auto savedContext = saveContext();

    auto func = std::make_unique<Function>(funcSym, types_.builtins().t_byte_ptr);
    func->params.push_back({ISYM("srcEnv"), types_.builtins().t_byte_ptr});

    beginFunctionBody(func.get());
    pushScope();
    setupParams(func->params);

    VReg srcEnvReg = func->paramVirtRegs[0];

    // newEnv = phorm_malloc(envTotalSize)
    VReg sizeReg = allocGprWord();      // size_t argument to phorm_malloc
    emit(Instr::mov_ri(sizeReg, envTotalSize));
    VReg newEnvReg = allocGprWord();    // heap pointer
    {
        std::vector<VReg> allocArgs = {sizeReg};
        std::vector<TypeInfo::ConstPointer> allocArgTypes = {types_.builtins().t_size_t};
        emit(Instr::call(callables_.builtins().env_alloc, allocArgs, std::move(allocArgTypes),
                         newEnvReg, false, currentScopeId(), nullptr));
    }
    freeGpr(sizeReg);

    // memcpy(newEnv, srcEnv, envTotalSize)
    emitMemcpy(newEnvReg, srcEnvReg, static_cast<size_t>(envTotalSize));

    // For each owning slot: copyCtor(newEnv + offset, srcEnv + offset).
    // After the memcpy above, the dest slot's bytes are a shallow copy
    // of the source — the copy ctor reads *src and allocates a fresh
    // clone it then stores at *dest, overwriting the alias.
    for (size_t i = 0; i < envLayout.size(); ++i) {
        const CallableInfo* copyCtor = envLayout.copyCtors[i];
        if (!copyCtor) continue;
        TypeInfo::ConstPointer slotType = envLayout.types[i];
        int32_t offset = static_cast<int32_t>(envLayout.offsets[i]);

        VReg destAddr = emitAddrAt(newEnvReg, offset);
        VReg srcAddr = emitAddrAt(srcEnvReg, offset);

        auto* ptrType = types_.registerPointer(slotType);
        emitCtorToAddr(destAddr, copyCtor, {srcAddr}, {ptrType}, slotType);
        freeGpr(srcAddr);
        freeGpr(destAddr);
    }

    // return newEnv — genFrameExit copies it to RAX and emits the
    // full epilogue (callee-saved pops are inserted by RegAlloc before
    // MOV RSP, RBP, so RBX/RSI are restored correctly).
    popScope();
    genFrameExit(newEnvReg, false);

    // Same module attribution as the drop helper above, and for the same reason.
    const CallableInfo* helper = finalizeFunction(std::move(func), currentFnModule_)->callable;
    restoreContext(std::move(savedContext));
    return helper;
}

// ============================================================================
// Coroutine Literal Expression
// ============================================================================

VReg IRGen::genCoroutineLiteral(const Node& expr) {
    assert(expr.kind == NodeKind::COROUTINE_LITERAL);
    const auto& coroLit = *expr.coroutineLiteral;

    // 1. Build environment layout from captured variables
    CaptureInfo captureInfo;
    captureInfo.names = coroLit.capturedNames;
    captureInfo.types = coroLit.capturedTypes;
    EnvironmentLayout envLayout = EnvironmentBuilder::build(captureInfo);

    // 2. Deterministic name + the ENCLOSING function's module, exactly as genLambda and
    // genClosure above: otherwise a coroutine built inside a module generic and specialized in
    // a consumer is unlinked by the comptime-IR teardown with no SpecEntry to re-materialize
    // from, and dies with "Cannot create coroutine with null function pointer".
    //
    // The name has to be deterministic for the module attribution to be worth anything: a
    // SpecEntry is keyed by NAME, so a counter that depends on how many coroutines this
    // particular IRGen already emitted would publish under one name and look up under another.
    ISymbol ownerModule = currentFnModule_;
    std::string funcName = literalFunctionName("coroutine", expr, coroutineCounter_);
    ISymbol funcNameSym = ISymbol::intern(funcName);

    // 3. Capture the current values of all captured variables BEFORE switching context,
    // through the ONE capture routine closures use.
    std::vector<VReg> capturedValueRegs = emitCaptureSources(envLayout);

    // 4. Save current context
    auto savedContext = saveContext();

    // 5. Create new function for coroutine body
    // Coroutine functions take __env as first parameter
    // Use coroutine type as returnType (for genYieldStmt to find yield type via yieldType())
    TypeInfo::ConstPointer returnType = coroLit.type ? coroLit.type : types_.builtins().t_void;
    auto func = std::make_unique<Function>(funcNameSym, returnType);
    // Coroutine literals capture via __env, so they're both Coroutine
    // AND Closure. Drop-elab uses the Coroutine flag to insert per-
    // STACK_ALLOC checkpoints + a pre-epilogue __coro_set_suspend(-1)
    // clear so phorm_coro_destroy can clean up locals on crash or
    // early destroy.
    func->kind = FunctionKind::Coroutine | FunctionKind::Closure;

    // First parameter is the environment pointer
    func->params.push_back({ISYM("__env"), types_.builtins().t_byte_ptr});

    // No other parameters: the parser refuses them on a literal (its inputs are captures).
    if (!coroLit.paramNames.empty()) {
        throw std::runtime_error("genCoroutineLiteral: a coroutine literal reached IRGen with parameters");
    }

    // 6-7. Initialize function context, load captured variables from environment (once, for the
    // coroutine's whole life: its copies persist without being bound to the env)
    beginEnvBody(func.get(), envLayout, nullptr);
    prescanBody(*coroLit.body, envLayout.names);

    // Anything nested inside THIS coroutine's body inherits its module (the enclosing spec's).
    // saveContext preserved the outer value; restoreContext below puts it back.
    currentFnModule_ = ownerModule;

    // 8. Generate coroutine body
    genBlock(*coroLit.body);

    // Add implicit return at end of coroutine (marks it as dead)
    ensureFunctionEpilogue(EpiloguePolicy::Suspendable);

    // 9. Add function to IR module, attributed to the enclosing function's module so a
    // coroutine synthesized inside a module-owned generic specialization is published as a
    // serveable SpecEntry rather than left script-local and orphaned.
    Function* bodyFn = finalizeFunction(std::move(func), ownerModule);

    // 10. Restore context
    restoreContext(std::move(savedContext));

    // 11. The env drop helper when a capture owns something: phorm_coro_destroy runs
    // it, as phorm_destroy_closure runs a closure's, so an owning capture is dropped
    // once rather than leaked by a raw free of the env.
    const CallableInfo* envDropFn =
        envLayout.hasOwningCaptures() ? genEnvDropFn(funcName, envLayout) : nullptr;

    // 12. Allocate environment and store captured values
    VReg envPtrReg = emitEnvAllocStore(envLayout, capturedValueRegs);

    // 13. Create the handle. The coroutine type rides as the call's
    // return-type override so drop elaboration tracks the literal's
    // handle.
    return emitCoroCreate(bodyFn->callable, envPtrReg, envDropFn, coroLit.type);
}

// ============================================================================
// Yield Statement (for coroutines)
// ============================================================================

void IRGen::genYieldStmt(const Node& stmt) {
    assert(stmt.kind == NodeKind::YIELD_STMT);

    // Generate the value to yield
    VReg valueReg;
    bool isFloatingPoint = false;
    if (stmt.yieldStmt.value) {
        // Pass the generator/coroutine yield type for implicit conversions (e.g., char* -> string)
        TypeInfo::ConstPointer expectedYieldType = nullptr;
        if (currentFunc_ && currentFunc_->returnType) {
            expectedYieldType = currentFunc_->returnType->yieldType();
        }
        TypeInfo::ConstPointer valueType = getExprType(*stmt.yieldStmt.value);
        isFloatingPoint = valueType && types_.isFloatingPoint(valueType);

        // YIELDING HANDS OWNERSHIP OUT, so a payload that owns heap has to be
        // moved out of its source here -- the same policy a spawn argument follows.
        //
        // Only the SMALL case is handled on this side. Over 8 bytes the yield
        // passes the ADDRESS of the source's storage, so phorm_coro_resume zeroes
        // it at the transfer, which is the only point that runs for a generator
        // resumed once and then dropped. At 8 bytes or less it passes the VALUE,
        // so the runtime has no address to zero and the source has to be released
        // before the suspend, or the caller's result and the coroutine's own local
        // both own it (a double free). A TEMPORARY is a source too: left owned by
        // the coroutine, it would be dropped at its scope end while the consumer
        // holds it.
        //
        // A BUFFER of <= 8 bytes goes as its BYTES too: phorm_coro_resume copies a
        // small payload out of the word itself, and a buffer's value is its address.
        // Sent as the address, a `u8<4>` payload would be four bytes of a pointer.
        // (The condition is the call path's small-buffer
        // return: contents in RAX.)
        if (valueType && types_.needsCleanup(valueType) && !valueType->returnByAddress()) {
            valueReg = takeOwnedWord(*stmt.yieldStmt.value, valueType);
        } else {
            valueReg = genExpr(*stmt.yieldStmt.value, expectedYieldType, NO_REG);
            if (valueType && valueType->isBuffer() && !valueType->returnByAddress()) {
                VReg bytes = allocGprWord();
                emitLoad(bytes, valueReg, 0, static_cast<uint8_t>(valueType->size), false);
                freeGpr(valueReg);
                valueReg = bytes;
            }
        }

        // For floating-point values, move bits from xmm to gpr for yield
        if (isFloatingPoint) {
            // movq_rx moves the full 64-bit bit pattern out of the XMM.
            VReg gprReg = allocGprWord();
            emit(Instr::movq_rx(gprReg, valueReg));
            freeXmm(valueReg);
            valueReg = gprReg;
        }
    } else {
        // Yield with no value - use 0
        valueReg = allocGprWord();      // yield with no value: the CORO_YIELD payload slot
        emit(Instr::mov_ri(valueReg, 0));
    }

    // Emit CORO_YIELD instruction
    emit(Instr::coro_yield(valueReg));

    freeGpr(valueReg);
}
