// ============================================================================
// IRGen - GPR-First IR Generator Implementation
// ============================================================================

#include <transphorm/irgen.h>

#include <inphorm/vreg_map.h>

#include <platphorm/comptime_debug.h>  // COMPTIME_LOG (freeze/thaw tracing)
#include <platphorm/flag_registry.h>   // Flag: inline-growth-suspendable
#include <platphorm/flat_map.h>
#include <platphorm/phorm_trace.h>          // getCurrentThreadId (per-thread trace line prefix)
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_freeze_begin/end (comptime materialization)
#include <platphorm/symbol_resolve.h>

#include <transphorm/actor_charging.h>  // chargingCallable (chargingSpecialization)
#include <transphorm/borrow_frame_audit.h>   // borrowFrameAuditEnabled: owned temporaries recorded
#include <transphorm/callable_registry.h>
#include <transphorm/compile_timing.h>  // per-function irgen timing
#include <transphorm/compile_trace.h>        // compileTrace: the spec-store serve's trace lines
#include <transphorm/const_fold.h>      // foldConstInt, foldConstFp, evalIntLiteral, evalFpLiteral
#include <transphorm/environment_builder.h>
#include <transphorm/execution_context.h>
#include <transphorm/field_tag.h>
#include <transphorm/inline_debug.h>         // INLINE_DEBUG_PRINT: drop-template decisions
#include <transphorm/interpreter.h>
#include <transphorm/ir_access.h>        // MemOperand -- a cloned body's segment offsets
#include <transphorm/ir_core.h>   // actorChargeTrace: where a charging version's body came from; actorChargingOn
#include <transphorm/line_align.h>
#include <transphorm/macro_debug.h>
#include <transphorm/mem_operand.h>      // memOperand / RegAddr: markInBuffer reads an access's address
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/module_reader.h>   // per-function serve: decode the live-serialized buffer
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kValidateDtors + IRGen flags
#include <transphorm/phorm_runtime.h>
#include <transphorm/purity_analysis.h>   // inferComponentPurity: a published body's facts
#include <transphorm/registry_debug.h>
#include <transphorm/Strng.h>
#include <transphorm/sysv_abi.h>   // SysV aggregate classification (no-op on Windows)
#include <transphorm/type_registry.h>
#include <transphorm/work_stealing_pool.h>   // helpUntil: wait for a producer to fill a SpecEntry mid-serve

#include <transphorm/cfg/drop_callees.h>   // dropImpliedCallees
#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/transforms/align_locals.h>   // kLineSlack
//#include "cfg/transforms/reg_alloc.h"
#include <stdexcept>
#include <string>
#include <optional>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <bit>
#include <functional>
#include <variant>
#include <unordered_set>
#include <mutex>
#include <vector>

// ============================================================================
// Constructor
// ============================================================================

IRGen::IRGen(Runtime* owner, CompileContext& ctx)
    : owner_(owner)
    , ctx_(ctx)
    , callables_(ctx.callables)
    , types_(ctx.types)
    , nativeAggregates_(!ctx.portableAggregates)
{
}

Runtime& IRGen::owner() const {
    if (!owner_)
        throw std::logic_error(std::string("IRGen: ") + role_ +
                               " has no owning Runtime, and so no backend to pipeline through");
    return *owner_;
}

// Records this compile's opt level for compile-time pipelining. Deliberately does
// NOT touch the global FlagRegistry: opt-aware codegen policy (omit-fp/tco) is
// sampled per-compile via snapshotCodegenFlags (optLevelToConfig -> PipelineConfig),
// so one IRGen's level can never flip another compile's policy.
//
// A process compiles at one level (type_checker runs comptime at the BUILD
// level). The per-compile sampling stays on OWNERSHIP grounds: the decision
// belongs to the work unit that made it.
void IRGen::setOptLevel(int level) {
    optLevel_ = level;
    MACRO_LOG("setOptLevel(%d) via IRGen (gen=%p)", level, (void*)this);
}

// ============================================================================
// __phorm_init Generation (static, no AST required)
// ============================================================================


void IRGen::generateInitFunction(IR& ir, CallableRegistry& callables,
    const GlobalsMap& existingGlobals, ISymbol moduleName, int optLevel, size_t firstVariable) {
    PMOD_LOG("generateInitFunction: " << ir.globals.variables.size()
             << " globals, existingGlobals has " << existingGlobals.size() << " names");
    if (kLazyIrDebug) {
        std::string dim; for (ISymbol m : ir.depInitModules) { dim += m.c_str(); dim += " "; }
        fprintf(stderr, "[initfn-enter] %zu globals, depInitModules=[%s]\n",
                ir.globals.variables.size(), dim.c_str());
    }
    // Check if any globals need runtime init
    bool needsInit = false;
    auto& types = callables.types();
    for (size_t i = firstVariable; i < ir.globals.variables.size(); ++i) {
        const auto& gv = ir.globals.variables[i];
        // Imported globals are initialized by their own module's compiled
        // __phorm_init (run via ir.depInitFunctions), NOT re-derived here from
        // their (foreign-typed) init AST. This init handles OWN globals only.
        // Dep detection: a module compile places its deps in [0,depGlobalsEnd);
        // the final program appends imported globals AFTER depGlobalsEnd, so it
        // relies on depInitModules (the modules whose init serveDep captured).
        if (!gv.module.empty() || ir.depInitModules.count(gv.module)) continue;   // own globals = empty module
        if (gv.initNode) {
            needsInit = true;
            break;
        }
    }
    if (!needsInit) return;

    // Create a temporary IRGen instance to use its emit/alloc infrastructure
    IRGen gen(nullptr, ir.ctx);   // builds the body only; the backend pipelines it
    gen.role_ = "the global initializer";
    // A compile-time prefix has no published module yet. Inlined calls
    // in its initializers must still recognize the prefix's own globals.
    gen.comptimeEval_ = comptimeEval_;
    gen.comptimeUnit_ = comptimeUnit_;
    gen.nativeCallAbi_ = nativeCallAbi_;
    // Target initializers need source bodies even when a graft has
    // already populated the native specialization store.
    gen.deferGlueBuild_ = !nativeCallAbi_;
    gen.ir_ = &ir;
    gen.writesConstGlobals_ = true;   // the const initializers' stores
    // Stamp this module's identity so the init's GLOBAL_ADDRs carry
    // globalModule = moduleName (own globals have an empty module field -> emitGlobalAddr falls to
    // moduleName_). A served dep-init then resolves its own globals against base[moduleName], not the
    // consumer's own block.
    gen.moduleName_ = moduleName;
    gen.setOptLevel(optLevel);
    // Inherit the caller's globals map so initNode expressions can resolve
    // module-qualified names (e.g., test_mod_a.A_NUM)
    gen.globals_ = existingGlobals;

    // Create __phorm_init function
    auto initFunc = std::make_unique<Function>(ISYM("__phorm_init"), gen.types_.builtins().t_void);
    gen.beginFunctionBody(initFunc.get());

    // A global initializer is an ordinary EXPRESSION, and an expression may
    // declare locals -- a block expression `{ int t = 5; t + 1 }`, or anything
    // expanding to one, such as the structs module's `.{ name: value }`. A
    // normal function body gets its scope from genBlock; nothing here does, so
    // without a scope declareVar has nowhere to write and Release writes through
    // an empty vector.
    //
    // A REAL scope, so a temporary an initializer creates is dropped here just
    // as it would be anywhere else. That is only correct because the
    // initializer's own value is built DIRECTLY in the global below (its
    // destination, genExprInto), leaving no temp holding ownership that has moved --
    // otherwise drop elaboration would free the global's buffer at scope exit
    // while the global still points at it.
    gen.pushScope();

    // Snapshot indices of globals needing runtime init BEFORE processing.
    // genExpr may add new globals, which triggers vector reallocation and
    // invalidates references.
    std::vector<size_t> initIndices;
    for (size_t i = firstVariable; i < ir.globals.variables.size(); i++) {
        const auto& gv = ir.globals.variables[i];
        if (kLazyIrDebug && gv.initNode)
            fprintf(stderr, "[initfn] gv='%s' module='%s' off=%zu inDepMods=%d skip=%d\n",
                    gv.name.c_str(), gv.module.empty() ? "(none)" : gv.module.c_str(),
                    (size_t)gv.offset, (int)ir.depInitModules.count(gv.module),
                    (int)(ir.depInitModules.count(gv.module) != 0));
        if (!gv.module.empty() || ir.depInitModules.count(gv.module)) continue;   // own globals = empty module
        if (gv.initNode) {
            initIndices.push_back(i);
        }
    }

    // Initialize each global that needs runtime init.
    // Copy fields before calling genExpr — it may add float/double constant
    // globals that trigger vector reallocation, invalidating references.
    for (size_t idx : initIndices) {
        const auto& gv = ir.globals.variables[idx];
        int32_t offset = static_cast<int32_t>(gv.offset);
        TypeInfo::ConstPointer type = gv.type;
        const Node* initNode = gv.initNode.get();
        bool hasInit = (initNode != nullptr);

        VReg globalAddr = gen.allocGprWord();
        gen.emit(Instr::global_addr(globalAddr, offset, gen.globalOwner(gv.module)));

        gen.pendingFreeze_.reset();   // stale guard

        if (hasInit) {
            // Check for converting constructor: init type differs from var type
            // (mirrors genVarDecl's converting constructor logic)
            auto initType = gen.getExprType(*initNode);
            CallableInfo* convertCtor = callables.findConvertingConstructor(type, initType);

            PMOD_LOG("  generateInitFunction: global[" << idx << "] name='"
                     << gv.name.c_str() << "' offset=" << offset
                     << " type='" << type->name.c_str()
                     << "' initNodeKind=" << static_cast<int>(initNode->kind)
                     << " initType='" << (initType ? initType->name.c_str() : "null")
                     << "' convertCtor=" << (convertCtor ? convertCtor->mangledName.c_str() : "null"));

            if (convertCtor) {
                // Converting constructor: zero-init, eval init as initType,
                // then call the new-form ctor with globalAddr as the
                // hidden return pointer.
                gen.emitInlineZero(globalAddr, type->size);
                TypeInfo::ConstPointer argType = nullptr;
                bool fromData = false;
                VReg initReg = gen.genConvertSource(*initNode, initType, convertCtor, &argType, &fromData);
                ir.globals.variables[idx].initFromData = fromData;
                gen.emitCtorToAddr(globalAddr, convertCtor, {initReg}, {argType}, type);
                gen.freeGpr(initReg);
            } else {
                // General case: evaluate expression and store. Mark the
                // global-init context so a frozen #run does NOT
                // materialise at the site (it is filled by __phorm_thaw
                // post-reloc; an __phorm_init-time materialise would copy
                // an un-relocated image and leak).
                gen.freezeGlobalInitCtx_ = true;
                // Build the value DIRECTLY in the global's storage, the same
                // NRVO convention a var-decl, a block-expr value and a return
                // already use (acquireValueSlot builds in its destination for
                // size > 8 and skips the STACK_ALLOC marker when it does).
                //
                // Computing the value into an owned TEMP and copying it to the
                // global would leave drop elaboration tracking a temp whose
                // ownership had silently moved -- a scope exit here would free
                // the global's buffer and __phorm_fini free it again. The
                // converting-ctor path above builds in place too (emitCtorToAddr),
                // which is what lets the initializer live in a real scope that
                // drops its own temporaries.
                const IRGen::Dest globalDest = type->returnByAddress() ? IRGen::Dest{globalAddr, type} : IRGen::noDest();
                const IRGen::Value initValue = gen.genValue(*initNode, type, NO_REG, globalDest);
                VReg result = initValue.reg;
                // A value that is NOT built in place -- a <= 8-byte owning buffer, whose
                // call or #run result is homed in an owned temp -- is MOVED into the
                // global by the store below, so that temp must stop owning it: the same
                // double free as above, one size class down (the scope exit would drop
                // the temp and __phorm_fini the global). CONSUME IMPLIES MOVE, as genVarDecl.
                const int32_t ownedTemp = initValue.slot;
                gen.freezeGlobalInitCtx_ = false;
                // genExpr returns the destination itself when it built there.
                const bool builtInPlace = (result == globalAddr);
                if (gen.pendingFreeze_) {
                    // This #run global took the freeze path.
                    // Register a FreezeThaw; __phorm_thaw fills the
                    // global at real-main entry from the relocated
                    // rodata image. Skip the legacy init store (its
                    // value is the discarded same-process-aliased
                    // emitCapturedValue) — the global stays
                    // zero-initialized until thaw.
                    // Relocs live in ir.freezeImages (registered by
                    // genRunExpr, deduped). This entry only requests the
                    // post-reloc copy-construct into the global.
                    auto& pf = *gen.pendingFreeze_;
                    IR::FreezeThaw ft;
                    ft.imageRodataOff  = pf.imageOff;
                    ft.rootOff         = pf.rootOff;
                    ft.targetGlobalOff = static_cast<size_t>(offset);
                    ft.type            = type;
                    ir.freezeThaws.push_back(std::move(ft));
                    gen.pendingFreeze_.reset();
                    gen.freeGpr(result);
                } else {
                    // Nothing to store when the value was constructed in the
                    // global already -- and `result` IS globalAddr there, so
                    // freeing it would release a register still in use below.
                    if (!builtInPlace) {
                        gen.emitStoreToGlobal(globalAddr, result, type);
                        gen.freeGpr(result);
                        if (ownedTemp != INT32_MIN) gen.emit(Instr::consume_slot(ownedTemp));

                        // Deep-copy fields after storing init value (copy ctors replace borrowed refs
                        // with independent copies). Skip for owned expressions (struct literals, calls)
                        // — they are already fully constructed by genStructLiteral / callee -- and
                        // for a value just moved out of an owned temp.
                        if (types.needsConstruction(type) && !isOwnedExpression(initNode->kind) &&
                            ownedTemp == INT32_MIN) {
                            gen.emitFieldCopy(globalAddr, globalAddr, 0, type);
                        }
                    }
                }
            }
        }
        // No-init globals: __phorm_init already zero-fills the static
        // segment, so there's nothing left to do. No implicit default
        // constructor invocation — the user opts in with an explicit
        // `T g = T(args);` if they want a constructor to run.
        gen.freeGpr(globalAddr);
    }

    // Close the initializer scope BEFORE the epilogue, so temporaries an
    // initializer created are dropped inside the function rather than leaking
    // past its return. The globals themselves are untouched by this: their
    // values were built in place, not in a scope-owned temp.
    gen.popScope();

    // Emit epilogue and return
    gen.genFrameExit(NO_REG, false);

    // Add to IR
    gen.finishFunctionBody(initFunc.get());
    // A global #run evaluates through this temporary generator, but
    // its constructor bodies must outlive it for target emission.
    if (!nativeCallAbi_) {
        gen.settleDeferredSpecs(ir);
        earlyBodies_.merge(gen.earlyBodies_);
    }
    ir.initFunction = initFunc.get();
    ir.functions.push_back(std::move(initFunc));
}

// ============================================================================
// __phorm_fini Generation — reverse-order teardown of needsCleanup globals
// ============================================================================

void IRGen::generateFiniFunction(IR& ir, CallableRegistry& callables, ISymbol moduleName) {
    auto& types = callables.types();

    // Collect indices of globals that need teardown. Skip constants and
    // types with no managed state. Order: by-index (forward); we drop in
    // reverse below so later-declared globals are torn down first.
    std::vector<size_t> finiIndices;
    for (size_t i = 0; i < ir.globals.variables.size(); ++i) {
        const auto& gv = ir.globals.variables[i];
        // Imported globals are torn down by their own module's compiled
        // __phorm_fini (run via ir.depFiniFunctions). Own globals only.
        if (!gv.module.empty() || ir.depInitModules.count(gv.module)) continue;   // own globals = empty module
        if (gv.type && types.needsCleanup(gv.type)) {
            finiIndices.push_back(i);
        }
    }
    if (finiIndices.empty()) return;

    IRGen gen(nullptr, ir.ctx);   // builds the body only; the backend pipelines it
    gen.role_ = "the global finalizer";
    gen.ir_ = &ir;
    gen.writesConstGlobals_ = true;   // the const globals' destructors
    gen.moduleName_ = moduleName;   // own-global GLOBAL_ADDRs carry this module's identity (see init)

    auto finiFunc = std::make_unique<Function>(ISYM("__phorm_fini"), gen.types_.builtins().t_void);
    gen.beginFunctionBody(finiFunc.get());

    // Reverse order so the last-constructed global is the first destroyed.
    for (auto it = finiIndices.rbegin(); it != finiIndices.rend(); ++it) {
        const auto& gv = ir.globals.variables[*it];
        TypeInfo::ConstPointer type = gv.type;
        int32_t offset = static_cast<int32_t>(gv.offset);

        VReg globalAddr = gen.allocGprWord();
        gen.emit(Instr::global_addr(globalAddr, offset, gen.globalOwner(gv.module)));

        if (types.isHandle(type)) {
            // A closure / coroutine / actor handle: DROP takes its VALUE, loaded from the global.
            gen.emitGlueFieldDrop(globalAddr, 0, type);
        } else if (types.hasDestructor(type)) {
            // User destructor handles all cleanup for this type.
            gen.emit(Instr::drop(globalAddr, type, 0));
        } else {
            // needsCleanup via managed fields — recurse into them.
            gen.emitFieldDestructors(globalAddr, 0, type);
        }

        gen.freeGpr(globalAddr);
    }

    gen.genFrameExit(NO_REG, false);

    gen.finishFunctionBody(finiFunc.get());
    ir.finiFunction = finiFunc.get();
    ir.functions.push_back(std::move(finiFunc));
}

// ============================================================================
// __phorm_entry / __phorm_exit Generation — user #on_entry / #on_exit hooks
// ============================================================================
//
// Kept apart from init/fini so the comptime sandbox (which runs __phorm_init to
// populate globals, but never these) can never fire a user hook. Each is a
// nullary void function that just calls the collected hooks: entry in declaration
// order, exit reversed (LIFO). The hook CALLs are forward references — the hook
// bodies are lowered in Pass 3 and linked by the normal call-resolution pass.
void IRGen::generateEntryExitFunctions(IR& ir, CallableRegistry& callables,
    ISymbol moduleName) {
    (void)callables;
    // Build one hook-dispatch function from a hook list, in the given iteration
    // order. Returns the raw Function* (also stored on `slot`), or leaves `slot`
    // null when the list is empty.
    auto build = [&](ISymbol name, const std::vector<const CallableInfo*>& hooks,
                     bool reverse, Function*& slot) {
        if (hooks.empty()) return;
        IRGen gen(nullptr, ir.ctx);   // builds the body only; the backend pipelines it
        gen.role_ = "an entry/exit hook dispatcher";
        gen.ir_ = &ir;
        gen.moduleName_ = moduleName;

        auto fn = std::make_unique<Function>(name, gen.types_.builtins().t_void);
        gen.beginFunctionBody(fn.get());
        if (reverse)
            for (auto it = hooks.rbegin(); it != hooks.rend(); ++it)
                gen.emitVoidCall(*it, {}, {}, 0);
        else
            for (const CallableInfo* h : hooks) gen.emitVoidCall(h, {}, {}, 0);
        gen.genFrameExit(NO_REG, false);

        gen.finishFunctionBody(fn.get());
        slot = fn.get();
        ir.functions.push_back(std::move(fn));
    };

    build(ISYM("__phorm_entry"), ir.onEntryHooks, /*reverse=*/false, ir.entryFunction);
    build(ISYM("__phorm_exit"),  ir.onExitHooks,  /*reverse=*/true,  ir.exitFunction);
}

// ============================================================================
// __phorm_thaw Generation -- comptime value materialization
// ============================================================================
//
// For each #run global that took the freeze path, the frozen value is
// a relocatable image already appended to ir.rodata. __phorm_thaw, run
// once at real-main entry (chained by the interpreter after runInit,
// structurally unreachable from the comptime child):
//   (1) applies the reloc table over the image — class-1 slots get the
//       runtime address of their image target; class-2 slots get the
//       runtime address of the parent-rodata literal. RODATA_ADDR(off)
//       resolves to the live (writable, in-interpreter) rodata address,
//       so this is the same rebase the compiler already does for every
//       rodata reference, just data-driven. Class-1 relocs are a TABLE of
//       image-relative (slot, target) u32 pairs walked by one loop: emitted
//       one-by-one they cost three instructions each, and a frozen value of
//       ~10k pointers (unicode_break_cases) makes a 29k-instruction thaw the
//       JIT compiles on every run (3 s). Image-relative offsets survive the
//       per-entry rodata relocation a served body gets, as the image's and
//       the table's own RODATA_ADDRs do. Class-2 targets lie in OTHER rodata
//       entries, each relocated separately, so they keep one RODATA_ADDR each.
//   (2) copy-constructs the now-consistent image root into the target
//       global — an ordinary owned heap value; the global's normal
//       DROP frees it once. The image is never DROP'd (it is rodata).
void IRGen::generateThawFunction(IR& ir, CallableRegistry& /*callables*/, ISymbol moduleName) {
    if (ir.freezeImages.empty()) return;

    IRGen gen(nullptr, ir.ctx);   // builds the body only; the backend pipelines it
    gen.role_ = "the #run thaw";
    gen.nativeCallAbi_ = nativeCallAbi_;
    gen.deferGlueBuild_ = !nativeCallAbi_;
    gen.ir_ = &ir;
    gen.writesConstGlobals_ = true;   // the #run globals' copies
    gen.moduleName_ = moduleName;   // own-global GLOBAL_ADDRs carry this module's identity (see init)

    auto thawFunc = std::make_unique<Function>(ISYM("__phorm_thaw"),
                                               gen.types_.builtins().t_void);
    gen.beginFunctionBody(thawFunc.get());

    // (1) Apply every distinct image's relocs exactly once. The image
    //     is shared program data; one reloc pass at startup serves all
    //     readers (globals here, locals at their #run site).
    COMPTIME_LOG("__phorm_thaw: %zu freezeImages, %zu freezeThaws\n",
                 ir.freezeImages.size(), ir.freezeThaws.size());
    for (const auto& fi : ir.freezeImages) {
        COMPTIME_LOG("  image off=%zu relocs=%zu\n",
                     fi.imageRodataOff, fi.relocs.size());
        std::vector<char> table;   // class-1: (slotOff, targetOff) u32 pairs, image-relative
        for (const auto& r : fi.relocs) {
            if (r.kind == 1) {
                if (r.slotOff > UINT32_MAX || r.targetOff > UINT32_MAX)
                    throw std::runtime_error("generateThawFunction: a frozen image over 4 GB");
                const uint32_t pair[2] = {static_cast<uint32_t>(r.slotOff),
                                          static_cast<uint32_t>(r.targetOff)};
                const char* bytes = reinterpret_cast<const char*>(pair);
                table.insert(table.end(), bytes, bytes + sizeof(pair));
                continue;
            }
            // class-2: the target is parent-rodata relative (offset 0 base).
            VReg slotReg = gen.allocGprWord();
            gen.emit(Instr::rodata_addr(
                slotReg, static_cast<int32_t>(fi.imageRodataOff + r.slotOff)));
            VReg tgtReg = gen.allocGprWord();
            gen.emit(Instr::rodata_addr(tgtReg, static_cast<int32_t>(r.targetOff)));
            COMPTIME_LOG("    reloc kind=%d slot@rodata+%zu <- rodata+%zu\n",
                         r.kind, fi.imageRodataOff + r.slotOff, r.targetOff);
            gen.emitStore(slotReg, 0, tgtReg, 8);
            gen.freeGpr(tgtReg);
            gen.freeGpr(slotReg);
        }
        if (table.empty()) continue;
        COMPTIME_LOG("    %zu class-1 relocs as a table\n", table.size() / 8);
        const size_t tableOff = ir.rodata.getDataOffset(table.data(), table.size());
        VReg base = gen.allocGprWord();
        gen.emit(Instr::rodata_addr(base, static_cast<int32_t>(fi.imageRodataOff)));
        VReg cur = gen.allocGprWord();
        gen.emit(Instr::rodata_addr(cur, static_cast<int32_t>(tableOff)));
        VReg end = gen.allocGprWord();
        gen.emit(Instr::lea_r(end, cur, static_cast<int32_t>(table.size())));

        auto* headerBlock = gen.createBlock(ISYM("thaw.header"));
        auto* bodyBlock   = gen.createBlock(ISYM("thaw.body"));
        auto* exitBlock   = gen.createBlock(ISYM("thaw.exit"));
        gen.emit(Instr::jmp(headerBlock));
        gen.addSuccessor(gen.currentBlock_, headerBlock);
        gen.setCurrentBlock(headerBlock);
        gen.emit(Instr::cmp_rr(cur, end));
        Instruction jae{Op::X86_JAE};              // cursors are addresses: UNSIGNED
        jae.setTargetBlock(exitBlock);
        gen.emit(jae);
        gen.addSuccessor(gen.currentBlock_, exitBlock);
        gen.emit(Instr::jmp(bodyBlock));
        gen.addSuccessor(gen.currentBlock_, bodyBlock);

        gen.setCurrentBlock(bodyBlock);
        VReg slot = gen.allocGprWord();
        gen.emitLoad(slot, cur, 0, 4, false);
        VReg tgt = gen.allocGprWord();
        gen.emitLoad(tgt, cur, 4, 4, false);
        gen.emit(Instr::add_rr(slot, slot, base));
        gen.emit(Instr::add_rr(tgt, tgt, base));
        gen.emitStore(slot, 0, tgt, 8);
        gen.freeGpr(tgt);
        gen.freeGpr(slot);
        gen.emit(Instr::add_ri(cur, cur, 8));
        gen.emit(Instr::jmp(headerBlock));
        gen.addSuccessor(gen.currentBlock_, headerBlock);

        gen.setCurrentBlock(exitBlock);
        gen.freeGpr(end);
        gen.freeGpr(cur);
        gen.freeGpr(base);
    }

    // (2) Copy-construct each frozen #run global's relocated image root
    //     into its global slot. (Local #run copy-constructs from the
    //     already-relocated image at its own site — see genRunExpr.)
    for (const auto& ft : ir.freezeThaws) {
        TypeInfo::ConstPointer type = ft.type;
        VReg dstReg = gen.allocGprWord();
        gen.emit(Instr::global_addr(dstReg, static_cast<int32_t>(ft.targetGlobalOff), gen.globalOwner(ISymbol())));
        VReg srcReg = gen.allocGprWord();
        gen.emit(Instr::rodata_addr(
            srcReg, static_cast<int32_t>(ft.imageRodataOff + ft.rootOff)));
        if (gen.serveCopyCtor(type)) {
            auto* ptrType = gen.types_.registerPointer(type);
            gen.emitCtorToAddr(dstReg, type->copyCtor, {srcReg}, {ptrType}, type);
        } else {
            // No user copy ctor: full field-wise deep copy from the
            // relocated image root into the owned global — the SAME
            // proven path the freeze wrapper uses (memcpy+emitFieldCopy
            // under-deep-copies nested no-ctor structs). The
            // freeze-mode flag's per-leaf store is also a correct plain
            // clone here; the provenance barrier is inactive at thaw
            // (phorm_freeze_active()==false) so the stores are no-ops to
            // it. src = relocated image root (not in-place, no memcpy).
            gen.emitFieldCopyFreezeMode_ = true;
            gen.emitFieldCopy(dstReg, srcReg, 0, type);
            gen.emitFieldCopyFreezeMode_ = false;
        }
        gen.freeGpr(srcReg);
        gen.freeGpr(dstReg);
    }

    gen.genFrameExit(NO_REG, false);

    gen.finishFunctionBody(thawFunc.get());
    if (!nativeCallAbi_) {
        gen.settleDeferredSpecs(ir);
        earlyBodies_.merge(gen.earlyBodies_);
    }
    ir.thawFunction = thawFunc.get();
    ir.functions.push_back(std::move(thawFunc));
}

// ============================================================================
// Module Import Helpers
// ============================================================================

void IRGen::importDepGlobals() {
    // Dep globals are NOT copied into ir_->globals. Each import is a 0-based
    // GlobalDataSegment on CompileContext (importedGlobals), copied in ONCE by appendDepGlobals. Here we
    // only DECLARE each dep global by (name, owning module) at its module-local (0-based) offset, so a
    // source-level reference to it emits the same portable disp a served body carries. base[dep] is NOT
    // snapshotted -- the resolver reads importBase (deps) / ownGlobalBase (self) directly at address time.
    {
        PMOD_LOG("importGlobals (module-local): " << ctx_.importedGlobals.size() << " imported blocks");
        for (const auto& [mod, seg] : ctx_.importedGlobals) {
            for (const auto& gv : seg.variables) {
                if (lookupGlobal(gv.name, gv.module)) continue;   // already declared (reused IR / repeat import)
                GlobalInfo info;
                info.offset = static_cast<int32_t>(gv.offset);   // module-local (0-based within the block)
                info.type = gv.type;
                info.isConst = gv.isConst;
                // An imported const reads as an immediate on the same terms as an own
                // one. Its segment is the exporting module's, read from its .pmod, and
                // no runtime initializer and no extern init means the bytes are the
                // value. Without it bitset's `contains`, inlined into a consumer, loads
                // BITSET_SHIFT and BITSET_MASK per probe and shifts through `cl`, where
                // the module's own copy has `shr 6` and `and 63`. needsRuntimeInit, not
                // `initNode`: an interface-only publish carries no init AST for an
                // internal global, only the layout's runtimeInit bit.
                static const bool foldImported = kFoldConstGlobalImport.asBool();
                if (foldImported)
                    setStaticConstValue(info, !gv.needsRuntimeInit() && gv.externInitName.empty(),
                                        gv.offset, seg.initialData);
                declareGlobal(gv.name, gv.module, info);   // sets info.module = gv.module (owning identity)
            }
        }
        // Imported threadlocals, same declaration by (name, module) but flagged
        // so every reference lowers to TLS_ADDR against tlsBase[mod].
        for (const auto& [mod, seg] : ctx_.importedTls) {
            for (const auto& gv : seg.variables) {
                if (lookupGlobal(gv.name, gv.module)) continue;
                GlobalInfo info;
                info.offset = static_cast<int32_t>(gv.offset);
                info.type = gv.type;
                info.isConst = false;
                info.isThreadlocal = true;
                declareGlobal(gv.name, gv.module, info);
            }
        }
    }

    // Globals come from the per-module imported segments above; functions + rodata come from the
    // store-native materialize path -- no whole-module merge.
    PMOD_LOG("importGlobals: globals via importedGlobals, functions + rodata via store materialize");
}

bool IRGen::ownsGlobalsOf(ISymbol mod) const {
    if (mod.empty() || mod == moduleName_ || mod == synthesisOwnModule_ ||
        mod == sym::NO_MODULE || mod == sym::BUILTIN)
        return true;   // the IR's own module: its globals are the own segment, never a dep block
    // The comptime sandbox's unit is the module mid-compile: its globals are the sandbox's own
    // (its prefix), and it has no published interface yet to read them from. An inline function
    // of it reached in a #run -- a pending spec served there inlining one -- would throw on it, and
    // so would a served body of the unit's own that names it (globalOwner).
    return comptimeEval_ && mod == comptimeUnit_;
}

void IRGen::importForeignGlobals(ISymbol mod) {
    if (ownsGlobalsOf(mod)) return;
    // Once per module and generator: a module with NO ordinary globals never gets an
    // importedGlobals entry (appendDepGlobals returns early), so testing that alone would
    // re-read its interface at every expansion.
    if (!inlineOwnerGlobalsChecked_.insert(mod).second) return;
    // A module this unit imports is in the shared context already; declaring it is this
    // generator's own business (seedForSynthesis / importDepGlobals). One it never imported is
    // fetched on demand, as a served body's globals are. appendDepGlobals throws on a module it
    // cannot read.
    if (!ctx_.importedGlobals.count(mod)) ModuleLoader::appendDepGlobals(mod, ctx_);
    importDepGlobals();   // idempotent: declares only what this generator lacks
}

void IRGen::declareOwnGlobals(const IR& ir) {
    for (const auto& gv : ir.globals.variables) {
        GlobalInfo info;
        info.offset = static_cast<int32_t>(gv.offset);
        info.type = gv.type;
        info.isConst = gv.isConst;
        declareGlobal(gv.name, gv.module, info);
    }
}

void IRGen::seedForSynthesis(IR& ir, ISymbol moduleName) {
    ir_ = &ir;
    // NOT moduleName_: that field is overloaded (float/double constants, comptime site ids, the
    // TLS-init lookup key), and this generator also synthesizes TLS initializers.
    synthesisOwnModule_ = moduleName;
    declareOwnGlobals(ir);
    importDepGlobals();
}

// Spec-store consume (content-addressed). Materialize `mangledName` from its canonical SpecEntry
// (homed in `templateModule`) if a producer has filled it: intern the carried rodata into the
// consumer's own rodata, resolve the global references against the consumer's already-imported
// globals, decode the body, and clone+link with the disps REMAPPED (no owner blob, no base). The
// deterministic, builder-independent serve every imported body goes through.
bool IRGen::materializeFromSpecEntry(ISymbol mangledName, ISymbol templateModule) {
    CTRACE_D("materializeFromSpecEntry", mangledName.c_str());
    if (const FunctionPayload* payload = awaitSpecPayload(mangledName, templateModule)) {
        // Canonical bytes present -> consume the finished, builder-independent payload. The ONE serve.
        uint64_t _t = compile_timing::now_ns();
        bool ok = consumeFunctionPayload(mangledName, *payload);
        compile_timing::addComptimeServeNs(compile_timing::ServeBucket::Consume,
                                           compile_timing::now_ns() - _t);
        if (actorChargeTraceOn()) {
            const SpecEntry* e = ModuleLoader::specGetForWait(templateModule, mangledName);
            const CallableInfo* ci = callables_.get(mangledName, templateModule);
            const Function* f = ci ? linkedFunction(ci) : nullptr;
            if (f && (isChargingName(mangledName) || preemptCheckCount(*f) > 0)) {
                const uint32_t unit = e ? e->builtByUnit.load(std::memory_order_acquire) : 0;
                actorChargeTrace("[ACTOR-SERVE] fn=%s@%p home=%s filledBy=%s consumer=%s in=%s bodyHash=%016llx %s",
                                 f->name.c_str(), (void*)f, templateModule.c_str(),
                                 unit ? ISymbol::fromIndex(unit).c_str() : "?",
                                 ir_ && !ir_->buildUnit.empty() ? ir_->buildUnit.c_str() : moduleName_.c_str(),
                                 currentFunc_ ? currentFunc_->name.c_str() : "<none>",
                                 (unsigned long long)staticBodyHash(*f), actorBodySummary(*f).c_str());
            }
        }
        return ok;
    }
    // ABSENT, or present-but-never-keyed: no producer job exists to steal. This module is (one of) the
    // builders -- build it from the type-checked pending AST (buildSpecLocally ensureSpecEntry-publishes,
    // so it becomes the keyed producer for later consumers). Returns false if there is no pending AST
    // (drop glue / a plain function served from its own module) -- the caller falls through.
    return buildSpecLocally(mangledName, templateModule);
}

// The spec store's entry for a module-qualified call name, as a diagnostic says it: absent, or
// filled / unfilled with its producer key, publishing claim and filler.
static std::string specEntryStateOf(ISymbol callName) {
    ISymbol module, mangled;
    if (!splitModuleQualified(callName, module, mangled)) return "a script function, no spec entry";
    const SpecEntry* e = ModuleLoader::specGetForWait(module, mangled);
    if (!e) return "no spec entry in '" + std::string(module.c_str()) + "'";
    const uint32_t by = e->builtBy.load(std::memory_order_acquire);
    return std::string("its spec entry in '") + module.c_str() + "' is " +
           (e->pipelined.load(std::memory_order_acquire) ? "filled" : "unfilled") +
           ", producer key " + std::to_string(e->producerKey.load(std::memory_order_acquire)) +
           ", publishing " + (e->publishing.load(std::memory_order_acquire) ? "claimed" : "unclaimed") +
           ", built by " + (by ? ISymbol::fromIndex(by).c_str() : "nobody");
}

bool IRGen::registerFromSpecEntry(ISymbol mangledName, ISymbol templateModule) {
    const FunctionPayload* payload = awaitSpecPayload(mangledName, templateModule);
    if (!payload) return false;
    ISymbol owner;
    std::unique_ptr<Function> fn;
    if (payload->image) fn = decodeImageFunction(*payload, owner);
    registerServedSignature(mangledName, *payload, fn, owner);
    return true;
}

CallableInfo* IRGen::resolveOrServe(ISymbol mangledName, ISymbol module) {
    if (CallableInfo* ci = callables_.get(mangledName, module)) return ci;
    // The signature alone, as a registered callee has it here: the body is served on its own demand.
    // Whether a callee is registered depends on how its module arrived (an image lists the
    // specializations it holds, an interface published by this process does not), so serving the
    // body here put more functions in a cold compile's module file than in a warm one's, and
    // skipped materializeImportedFunction's record of the modules whose code ran at compile time.
    if (!module.empty() && registerFromSpecEntry(mangledName, module))
        return callables_.get(mangledName, module);
    // A stub to `module`'s charging version in a body the program's link is linking: the demand for
    // its charging build, which runs now (once, at the link alone), and the version is served from it.
    if (owner_ && isChargingName(mangledName) && owner_->demandChargingAtLink(module) &&
        materializeFromSpecEntry(mangledName, module))
        return callables_.get(mangledName, module);
    // A stub to `module`'s charging version, which its charging build (run at this link) did not
    // make: the function is one that build does not charge, so the call is to it plain.
    if (owner_ && isChargingName(mangledName) && owner_->chargingBuildLacks(module, plainOfChargingName(mangledName))) {
        actorChargeTrace("[ACTOR-LINK] stub %s.%s resolves plain why=no-version-in-its-charging-build", module.c_str(),
                         mangledName.c_str());
        return resolveOrServe(plainOfChargingName(mangledName), module);
    }
    return nullptr;
}

CallableInfo* IRGen::resolveOrServeCallName(ISymbol name) {
    ISymbol module, mangled;
    if (!splitModuleQualified(name, module, mangled)) return callables_.get(name, sym::NO_MODULE);
    return resolveOrServe(mangled, module);
}

// The finished payload of the canonical SpecEntry (home, mangled), or nullptr when there is no entry or
// no producer is keyed to fill it. An UNFILLED keyed entry is driven to completion here rather than
// waited on. Shared by every consumer of the spec store, so there is one wait protocol.
const FunctionPayload* IRGen::awaitSpecPayload(ISymbol mangledName, ISymbol templateModule) {
    // The store contains native, pipelined bodies, including ones compiled
    // for host evaluation during a Wasm build. A target body must be lowered
    // from its typed declaration before native ABI and register assignment.
    // BodyNeededNow temporarily leaves this window for actual host work.
    if (!nativeCallAbi_ && deferGlueBuild_) return nullptr;
    ModuleLoader::specHoldServe(templateModule, mangledName, moduleName_);   // test hook; no-op unset
    const SpecEntry* e = ModuleLoader::specGetForWait(templateModule, mangledName);
    if (kLazyIrDebug)
        fprintf(stderr, "[fromspec] '%s' tmpl='%s' entry=%s key=%llu\n", mangledName.c_str(),
                templateModule.empty() ? "?" : templateModule.c_str(),
                !e ? "ABSENT" : (e->pipelined.load(std::memory_order_acquire) ? "PIPELINED" : "UNFILLED"),
                e ? (unsigned long long)e->producerKey.load(std::memory_order_acquire) : 0ull);
    // One line per request, naming the state it met and what came of it.
    auto serveTrace = [&](const char* outcome) {
        compileTrace("[t%lu] [spec] serve outcome=%s '%s' home='%s' consumer='%s' claimed=%d in='%s' defer=%d",
                     getCurrentThreadId(), outcome, mangledName.c_str(), templateModule.c_str(),
                     moduleName_.c_str(), e ? (int)e->publishing.load(std::memory_order_acquire) : 0,
                     currentFunc_ ? currentFunc_->name.c_str() : "<none>", (int)deferGlueBuild_);
    };
    if (!e) serveTrace("absent");
    if (e) {
        if (e->pipelined.load(std::memory_order_acquire)) {
            serveTrace("filled");
            ModuleLoader::noteSpecConsumed(e);   // spec probe
            return &e->payload;
        }
        // Not filled yet, but a producer flooded a keyed BE job for it (producerKey). Do NOT blind-wait
        // (helpUntil spins at N=1 / on a deferred producer whose job no idle worker owns). STEAL that exact
        // job -- run it here if unclaimed, else help until it completes -- so the single canonical build is
        // driven to completion and published, then consume its bytes. stealJobFor's target is always a DAG
        // dependency, so this is acyclic and deadlock-free.
        uint64_t key = e->producerKey.load(std::memory_order_acquire);
        if (key) {
            // Split by outcome: CLAIMED+RAN means THIS thread ran the target's backend pipeline (beRun);
            // WAITED means it ran OTHER pool work until the target finished elsewhere (help, not idle).
            uint64_t _t = compile_timing::now_ns();
            ModuleLoader::specNoteStealIntent(e);
            auto oc = WorkStealingPool::instance().stealJobFor(key);
            compile_timing::addComptimeServeNs(
                oc == WorkStealingPool::StealOutcome::ClaimedAndRan ? compile_timing::ServeBucket::BeRun
                                                                    : compile_timing::ServeBucket::Help,
                compile_timing::now_ns() - _t);
            const char* how = oc == WorkStealingPool::StealOutcome::ClaimedAndRan  ? "ran"
                            : oc == WorkStealingPool::StealOutcome::WaitedForOther ? "waited"
                                                                                   : "nojob";
            if (e->pipelined.load(std::memory_order_acquire)) {
                serveTrace(std::string("keyed-steal-").append(how).append("-filled").c_str());
                ModuleLoader::noteSpecConsumed(e);   // SPEC_PROBE
                return &e->payload;
            }
            // The body is published when its whole call-graph component has finished: drive the
            // component's other jobs too (their entries told a steal is coming, as this one's was),
            // then look again.
            std::vector<uint64_t> keys;
            std::vector<const SpecEntry*> members;
            {
                std::lock_guard<std::mutex> lock(e->componentMutex);
                keys = e->componentKeys;
                members = e->componentEntries;
            }
            if (keys.size() > 1) {
                for (const SpecEntry* m : members)
                    if (m != e) ModuleLoader::specNoteStealIntent(m);
                for (uint64_t k : keys)
                    if (k != key) WorkStealingPool::instance().stealJobFor(k);
                if (e->pipelined.load(std::memory_order_acquire)) {
                    serveTrace(std::string("keyed-steal-").append(how).append("-component-filled").c_str());
                    ModuleLoader::noteSpecConsumed(e);   // SPEC_PROBE
                    return &e->payload;
                }
            }
            // Driven, and still unfilled: the job ran but another path holds the fill, or no job exists.
            serveTrace(std::string("keyed-steal-").append(how).append("-unfilled").c_str());
            if (e->publishing.load(std::memory_order_acquire))
                ModuleLoader::specNoteMidFill(e, oc != WorkStealingPool::StealOutcome::Absent);
        } else {
            // Entry exists but carries no keyed producer (a never-keyed spec synthesized after its
            // owner's flood loop) -- the caller builds it locally as this module's contribution.
            serveTrace("unkeyed-unfilled");
            if (e->publishing.load(std::memory_order_acquire)) ModuleLoader::specNoteMidFill(e, false);
        }
    }
    return nullptr;
}

// With one compile thread this thread runs the tail itself; `module` never waits on its dependents,
// so the wait cannot cycle.
bool IRGen::helpUntilBackendTail(ISymbol module) {
    if (module.empty() || module == moduleName_ || ModuleLoader::backendTailDone(module)) return false;
    WorkStealingPool::instance().helpUntil([&] { return ModuleLoader::backendTailDone(module); });
    return true;
}

const Node* IRGen::pendingSpecAst(ISymbol mangledName, ISymbol module) {
    for (const auto& spec : callables_.getPendingSpecializations())
        if (spec.module == module && spec.ast && spec.ast->kind == NodeKind::FUNCTION_DECL
            && spec.ast->functionDecl->mangledName == mangledName && !spec.ast->functionDecl->isInline)
            return spec.ast.get();
    return nullptr;
}

bool IRGen::consumeKeyedElsewhere(IR& forIR, Function* local, ISymbol home) {
    ir_ = &forIR;
    CallableInfo* ci = local->callable;
    const ISymbol mangled = local->mangledName();
    const FunctionPayload* payload = awaitSpecPayload(mangled, home);
    if (!payload) return false;
    if (!consumeFunctionPayload(mangled, *payload))
        throw std::runtime_error(std::string("consumeKeyedElsewhere: '") + local->name.c_str() + "' (home '" +
                                 home.c_str() + "') is filled in the store and did not consume");
    Function* consumed = linkedFunction(ci);
    if (!consumed || consumed == local)
        throw std::runtime_error(std::string("consumeKeyedElsewhere: consuming '") + local->name.c_str() +
                                 "' left its callable on the local body");
    size_t slot = forIR.functions.size(), from = forIR.functions.size();
    for (size_t i = 0; i < forIR.functions.size(); ++i) {
        if (forIR.functions[i].get() == local) slot = i;
        if (forIR.functions[i].get() == consumed) from = i;
    }
    if (slot == forIR.functions.size() || from == forIR.functions.size())
        throw std::runtime_error(std::string("consumeKeyedElsewhere: '") + local->name.c_str() +
                                 "' or its consumed body is not in the IR");
    // The consumed body takes the local one's place; the local body goes.
    forIR.functions[slot] = std::move(forIR.functions[from]);
    forIR.functions.erase(forIR.functions.begin() + static_cast<std::ptrdiff_t>(from));
    compileTrace("[t%lu] [spec] consumed-at-flood '%s' home='%s' consumer='%s'", getCurrentThreadId(),
                 mangled.c_str(), home.c_str(), moduleName_.c_str());
    return true;
}

IRGen::BodyNeededNow::BodyNeededNow(IRGen& g) : gen(g), savedDefer(g.deferGlueBuild_) {
    gen.deferGlueBuild_ = false;
}

IRGen::BodyNeededNow::~BodyNeededNow() {
    gen.deferGlueBuild_ = savedDefer;
}

void IRGen::settleDeferredSpecs(IR& forIR) {
    PROFILE("IRGen::settleDeferredSpecs");
    ir_ = &forIR;
    // Still the no-execution window: a body generated here records the specializations it needs
    // (appended to deferredSpecs_, settled by this same loop) and queues its glue, as Pass 3 would.
    const bool savedDefer = deferGlueBuild_;
    deferGlueBuild_ = true;
    std::vector<const Function*> builtHere;
    for (size_t i = 0; i < deferredSpecs_.size(); ++i) {
        const auto [mangled, home] = deferredSpecs_[i];
        const Node* specAst = pendingSpecAst(mangled, home);
        if (!specAst)
            throw std::runtime_error(std::string("settleDeferredSpecs: '") + mangled.c_str() +
                                     "' was recorded with no pending declaration");
        const CallableInfo* ci = callables_.get(mangled, home);
        // Built since it was recorded: by a Pass 4 #run that needed it.
        if (!needsBody(ci)) continue;
        const char* outcome = "built-here";
        if (const FunctionPayload* payload = awaitSpecPayload(mangled, home)) {
            if (!consumeFunctionPayload(mangled, *payload) || needsBody(ci))
                throw std::runtime_error(std::string("settleDeferredSpecs: '") + mangled.c_str() + "' (home '" +
                                         home.c_str() + "') is filled in the store and did not consume");
            outcome = "consumed";
        } else {
            // Nobody has built it or claimed it: this compile does, in its flood.
            importForeignGlobals(home);
            auto savedCtx = saveContext();
            genFunction(*specAst, home);
            restoreContext(std::move(savedCtx));
            if (needsBody(ci))
                throw std::runtime_error(std::string("settleDeferredSpecs: generating '") + mangled.c_str() +
                                         "' linked no body");
            builtHere.push_back(linkedFunction(ci));
        }
        compileTrace("[t%lu] [spec] settle outcome=%s '%s' home='%s' consumer='%s'", getCurrentThreadId(),
                     outcome, mangled.c_str(), home.c_str(), moduleName_.c_str());
    }
    // A body built here is served to every other compile, so what it takes from a callee (the
    // registers a call destroys) must not depend on whether this compile's own code happens to call
    // that callee too. One this compile never instantiated is an import's, whose store entry is
    // filled. It is read for its facts only: a compile served the caller's body does not get it, and
    // the two must write the same module.
    for (const Function* fn : builtHere)
        for (const CallableInfo* ci : calledSpecsWithoutBody(*fn))
            if (needsBody(ci) && materializeFromSpecEntry(ci->mangledName, ci->module))
                if (Function* body = linkedFunction(ci)) body->readForFacts = true;
    deferredSpecs_.clear();
    deferredSpecCis_.clear();
    deferGlueBuild_ = savedDefer;
}

CallableInfo* IRGen::chargingVersion(IR& forIR, const CallableInfo* plain) {
    ir_ = &forIR;
    CallableInfo* ci = chargingCallable(callables_, plain);
    if (linkedFunction(ci)) {
        actorChargeTrace("[ACTOR-VERSION] %s: already linked here", qualifiedCallName(ci).c_str());
        return ci;
    }
    const ISymbol name = ci->mangledName;
    // A program takes one another compile built. A module generates it even then: generating it
    // makes its callees' charging versions here too, where a served body, finished, asks for none,
    // so the functions the module writes would depend on whether another compile had built it yet.
    // (A program drops what it does not reach.)
    if (moduleName_.empty() && plain->instantiation && materializeFromSpecEntry(name, plain->module) &&
        linkedFunction(ci)) {
        actorChargeTrace("[ACTOR-VERSION] %s: served from the spec store", qualifiedCallName(ci).c_str());
        return ci;
    }
    const Node* decl = chargingDeclaration(plain);
    // A served specialization this compile never instantiated -- a call in glue synthesized here
    // (another module's struct copied in actor code) -- has no pending AST: it is built again from
    // its template, the same declaration whichever compile asks.
    const bool rebuilt = !decl && rebuildsFromTemplate(plain);
    if (rebuilt) decl = owner_->specializationAstFor(callables_.get(plain->mangledName, plain->module));
    TypeInfo::ConstPointer lifecycleType = nullptr;
    const MemberBuilder synthesize = decl ? nullptr : synthesizedLifecycleBuilder(plain, lifecycleType);
    if (!decl && !synthesize)
        throw std::runtime_error(std::string("actor charging: actor code reaches '") +
                                 qualifiedCallName(plain).c_str() + "', and this compile no longer "
                                 "holds its declaration to build its charging version from");
    // The declaration itself, not a clone: what the checker attached to its nodes (a lambda's
    // captures) is keyed by them, and a clone loses it. A compiler-built lifecycle member has no
    // declaration: it is synthesized again from its type, under the charging name.
    auto savedCtx = saveContext();
    mangledNameOverride_ = name;
    if (decl && decl->kind == NodeKind::COROUTINE_FUNCTION_DECL) {
        if (plain->module != moduleName_)
            throw std::logic_error(std::string("actor charging: coroutine '") + qualifiedCallName(plain).c_str() +
                                   "' is generated again outside its module '" + moduleName_.c_str() + "'");
        genCoroutineFunctionDecl(*decl);
    } else if (decl) genFunction(*decl, plain->module);
    else (this->*synthesize)(lifecycleType, *ir_);
    synthesizeLifecycle(*ir_);
    restoreContext(std::move(savedCtx));
    Function* f = linkedFunction(ci);
    if (!f)
        throw std::runtime_error(std::string("actor charging: generating '") + qualifiedCallName(ci).c_str() +
                                 "' linked no body");
    actorChargeTrace("[ACTOR-VERSION] %s: generated here as %s@%p from %s", qualifiedCallName(ci).c_str(),
               f->name.c_str(), (void*)f,
               rebuilt ? "its template, specialized again" : plain->instantiation ? "its pending specialization AST" : "its declaration");
    f->set(Function::ActorFact::Reachable, true);
    return ci;
}

const Node* IRGen::chargingDeclaration(const CallableInfo* plain) {
    // A specialization's declaration is its pending type-substituted AST (declAst is not kept for one
    // this compile consumed); this compile's own function's is its declAst.
    const Node* decl = plain->declAst;
    if (plain->instantiation) decl = pendingSpecAst(plain->mangledName, plain->module);
    if (decl && decl->kind == NodeKind::FUNCTION_DECL) return decl;
    // A coroutine declaration this compile generated (genCoroutineFunctionDecl).
    auto it = coroutineDecls_.find(plain);
    return it != coroutineDecls_.end() ? it->second : nullptr;
}

bool IRGen::buildSpecLocally(ISymbol mangledName, ISymbol templateModule) {
    // Locate the already-type-checked pending specialization AST for this function. (No fresh typecheck:
    // the AST was type-checked when some module instantiated the type; it is queued for IRGen exactly
    // as genSpecializations consumes it.)
    const Node* specAst = pendingSpecAst(mangledName, templateModule);
    if (!specAst) return false;   // no pending AST -> glue / plain function, not our case
    // "Is there anything for me to build?" -- false when a body already exists,
    // AND false when the ci is not a FUNCTION at all. A GENERIC template's ci
    // carries `genericAst` in the same union arm, so reading it raw answers
    // "already built" for a template for the wrong reason, and asking
    // linkedFunction() instead says "no body -> build it", which would build
    // `Array@void` locally into the module and break its pmod.
    const CallableInfo* specCi = callables_.get(mangledName, templateModule);
    if (!needsBody(specCi)) return true;
    // Its body is being generated further up this stack (it needs itself): served, once.
    if (specsBuilding_.count(specCi)) return true;
    // `= delete`: it never gets a body (genFunction lowers nothing), so it is never served.
    if (specAst->functionDecl->deleted) return false;

    // In the no-execution window (deferGlueBuild_) the front end needs only the callable, which the
    // type checker registered and every Pass-3 CALL site links to; nothing runs a body before Pass 4.
    // So the body is not generated now: record it, and settleDeferredSpecs gives it one at the flood,
    // consuming the canonical body when another build has made it (or is making it) by then.
    // Generating it here made every module that met the spec before any build had filled it build a
    // copy of its own. Any in-generate() execution (Pass 4 #run, defer=false) that needs a
    // still-unbuilt body serves it on demand.
    if (deferGlueBuild_) {
        if (deferredSpecCis_.insert(specCi).second) deferredSpecs_.emplace_back(mangledName, templateModule);
        compileTrace("[t%lu] [spec] deferred '%s' home='%s' consumer='%s'", getCurrentThreadId(),
                     mangledName.c_str(), templateModule.c_str(), moduleName_.c_str());
        return true;
    }

    // genFunction the pending AST into ir_ (save/restore the mid-body-walk scratch state; its callees
    // materialize transitively on their own demand). Then pipeline + publish the new function(s).
    size_t nFnsBefore = ir_->functions.size();
    // The body is the template module's source, so it reads that module's globals: otherwise
    // `_grow_uninit` reading array's ARRAY_MIN_CAP, built in json's generator while json is still
    // being type checked, finds a generator with no global names at all.
    importForeignGlobals(templateModule);
    auto savedCtx = saveContext();
    if (kLazyIrDebug) fprintf(stderr, "[buildspec] >>> genFunction '%s' BEGIN\n", mangledName.c_str());
    struct Building {
        FlatSet<const CallableInfo*>& set;
        const CallableInfo* ci;
        ~Building() { set.erase(ci); }
    } building{specsBuilding_, specCi};
    specsBuilding_.insert(specCi);
    genFunction(*specAst, templateModule);
    if (kLazyIrDebug) fprintf(stderr, "[buildspec] <<< genFunction '%s' END\n", mangledName.c_str());

    synthesizeLifecycle(*ir_);   // in case genFunction newly needed a type's glue
    restoreContext(std::move(savedCtx));

    // Only the served spec body plus any callees it demand-materialised. Iterating from 0 would drag
    // the whole module backend inline per serve and, via drop-elab needing more dtors, re-trigger
    // serveDestructor in a re-entrant serve cascade.
    pipelineAndPublishFrom(nFnsBefore, SpecSite::OnDemandBuild);
    const bool served = specServed(callables_.get(mangledName, templateModule));
    if (kLazyIrDebug)
        fprintf(stderr, "[buildspec] '%s' -> %s\n", mangledName.c_str(),
                served ? "BUILT" : "STILL-NULL");
    return served;
}

// Route a pending specialization through the ONE canonical serve path before any site builds it
// directly (see irgen.h). Prevents the build-order-divergent double-build: whichever module first
// misses builds + ensureSpecEntry-publishes; every later module finds the entry and consumes/helpUntils
// identical bytes instead of re-synthesizing its own copy.
bool IRGen::servePendingSpec(ISymbol mangledName, ISymbol module) {
    if (mangledName.empty()) return false;
    // Same question as buildSpecLocally: nothing to serve when the body is
    // there, or when the ci is a template rather than a specialization.
    const CallableInfo* ci = callables_.get(mangledName, module);
    if (!needsBody(ci)) {
        compileTrace("[t%lu] [spec] pending '%s' home='%s' consumer='%s' skip=%s", getCurrentThreadId(),
                     mangledName.c_str(), module.c_str(), moduleName_.c_str(),
                     !ci ? "no-callable" : isLinked(ci) ? "has-body" : "not-a-spec");
        return true;
    }
    return materializeFromSpecEntry(mangledName, module);
}

// Register half: register a type's lifecycle CIs + forward-decl the
// __dtor_/__copy_ glue and QUEUE the type for synthesizeLifecycle. Resolves the funcIds a Pass-3
// CALL __dtor_T / copy-ctor site needs -- WITHOUT emitting or pipelining the body (deferrable).
// register{Struct,Enum}Lifecycle are CallableRegistry methods (they add CIs, not ir_->functions),
// so no fresh ir_ function appears here. Returns false for a non-STRUCT/ENUM/BUFFER type.
bool IRGen::registerTypeLifecycleCIs(TypeInfo::ConstPointer type) {
    if (!type) { if (kLazyIrDebug) fprintf(stderr, "[buildmiss] EARLY: type=NULL\n"); return false; }
    type = type->unwrap();
    const bool isEnum = (type->kind == TypeInfo::Kind::ENUM);
    const bool isBuf  = type->isBuffer();
    if (type->kind != TypeInfo::Kind::STRUCT && !isEnum && !isBuf) {
        if (kLazyIrDebug) fprintf(stderr, "[buildmiss] EARLY: type='%s' kind=%d not STRUCT/ENUM/BUFFER\n",
                                  type->name.c_str(), (int)type->kind);
        return false;
    }
    if (kLazyIrDebug)
        fprintf(stderr, "[buildmiss] register glue for type='%s' hasDtor=%d dtor_=%p\n",
                type->name.c_str(), (int)types_.hasDestructor(type), (const void*)type->destructor_);
    // Dispatch on kind: enums get the tag-dispatched variant teardown, structs the memberwise field
    // cleanup. Save/restore the mid-body-walk scratch state (currentFunc_) -- registration does not emit,
    // but keep the guard symmetric with the combined path (harmless no-op restore).
    auto savedCtx = saveContext();
    if (isEnum) {
        callables_.registerEnumLifecycle(type);
    } else if (isBuf) {
        // Registering a buffer's glue never queues its bodies (registerBufferLifecycle); a serve
        // is the demand that does.
        callables_.registerBufferLifecycle(type);
        callables_.requeuePendingLifecycle({type});
    } else {
        callables_.registerStructLifecycle(type, /*synthesizeCtors=*/true);
    }
    restoreContext(std::move(savedCtx));
    return true;
}

// Build half: emit + pipeline every glue body currently queued by registerTypeLifecycleCIs.
// synthesizeLifecycle drains the whole pending-lifecycle queue and emits the glue bodies mechanically
// (no template, no typecheck). Save/restore protects the outer genFunction's currentFunc_ (synth emits
// functions, moving currentFunc_).
void IRGen::buildTypeLifecycleBody() {
    size_t nFnsBefore = ir_->functions.size();
    auto savedCtx = saveContext();
    synthesizeLifecycle(*ir_);
    restoreContext(std::move(savedCtx));
    pipelineAndPublishFrom(nFnsBefore, SpecSite::LifecycleBody);
}

extern Flag kFrontendBuildDebug;   // phorm_flags.cpp; read only here (traceFrontEndBuild)

// The bodies this thread is in the middle of generating (genFunction), innermost last: a front-end
// build that pipelined one of them would rebuild its blocks under its generator.
thread_local std::vector<const Function*> t_genInProgress;

void IRGen::traceFrontEndBuild(const char* site, const IR& ir, const std::vector<Function*>& set) const {
    static const bool on = kFrontendBuildDebug.asBool();
    if (!on) return;
    FlatSet<const Function*> inSet(set.begin(), set.end());
    FlatSet<const Function*> inIr;
    for (const auto& f : ir.functions) inIr.insert(f.get());
    // The callee edges the backend orders by (assignCallSccIds).
    auto callees = [&](const Function& f) {
        std::vector<Function*> out = directCallees(f);
        for (Function* d : dropImpliedCallees(f, types_))
            if (std::find(out.begin(), out.end(), d) == out.end()) out.push_back(d);
        return out;
    };
    // Whether `c` reaches a member of the set: then it is in a call cycle with it, and the
    // backend would not pipeline it first either.
    auto reachesSet = [&](const Function* c) {
        std::vector<const Function*> work{c};
        FlatSet<const Function*> seen{c};
        while (!work.empty()) {
            const Function* f = work.back();
            work.pop_back();
            for (Function* n : callees(*f)) {
                if (inSet.count(n)) return true;
                if (seen.insert(n).second) work.push_back(n);
            }
        }
        return false;
    };
    size_t outside = 0;
    for (const Function* f : set) {
        if (!f) continue;
        for (const Function* c : callees(*f)) {
            if (inSet.count(c) || c->isPipelined()) continue;
            ++outside;
            const bool cycle = reachesSet(c);
            const bool job = WorkStealingPool::instance().findKeyedJob(c->jobKey.value) != nullptr;
            const bool inProgress = c == currentFunc_ ||
                std::find(t_genInProgress.begin(), t_genInProgress.end(), c) != t_genInProgress.end();
            size_t blocks = 0;
            for (const auto& b : c->blocks) blocks += b ? 1 : 0;
            std::fprintf(stderr, "[FE-BUILD] site=%s unit=%s fn=%s callee=%s inIr=%d inProgress=%d cycleWithSet=%d "
                         "keyedJob=%d blocks=%zu pipeliningThread=%lu\n", site,
                         ir.buildUnit.empty() ? "?" : ir.buildUnit.c_str(), f->name.c_str(), c->name.c_str(),
                         (int)inIr.count(c), (int)inProgress, (int)cycle, (int)job, blocks,
                         c->pipeliningThread.load(std::memory_order_acquire));
        }
    }
    std::fprintf(stderr, "[FE-BUILD] site=%s unit=%s set=%zu outsideUnpipelined=%zu\n", site,
                 ir.buildUnit.empty() ? "?" : ir.buildUnit.c_str(), set.size(), outside);
}

// A target module's #run can execute a body also needed by the
// instance (notably the copy constructor used by __phorm_thaw).
// Keep its original virtual registers even for on-demand compilation.
void IRGen::preserveEarlyBody(Function* f) {
    if (nativeCallAbi_ || earlyBodies_.count(f)) return;
    auto copy = f->clone();
    copy->callable = f->callable;
    copy->declaredName = f->declaredName;
    copy->funcId = f->funcId;
    earlyBodies_.emplace(f, std::move(copy));
}

std::vector<const CallableInfo*> IRGen::calledSpecsWithoutBody(const Function& fn) const {
    std::vector<const CallableInfo*> out;
    for (const auto& blk : fn.blocks) {
        if (!blk) continue;
        for (const auto& in : blk->instructions) {
            const CallableInfo* ci = in.callTarget();
            if ((in.op == OpRegistry::CALL || in.op == OpRegistry::TAIL_JMP) && ci &&
                ci->kind == CallableInfo::ImplKind::FUNCTION && ci->instantiation && needsBody(ci) &&
                !specsBuilding_.count(ci))
                out.push_back(ci);
        }
    }
    return out;
}

void IRGen::pipelineAndPublishFrom(size_t first, SpecSite site) {
    auto config = optLevelToConfig(static_cast<OptLevel>(optLevel_));
    config.useSsaRegalloc = ssaRegallocAtOptLevel(optLevel_);
    config.rodata = &ir_->rodata;
    config.context = &ir_->ctx;
    // ONLY the freshly-added range. Iterating from 0 would pipeline every pre-existing un-pipelined
    // function too -- and a serve runs re-entrantly from materializeReachableImports (a DROP's glue
    // served mid-scan), while that scan is iterating `main`'s blocks and `main` is still un-pipelined.
    // runPipeline rebuilds `main`'s block list -> the scan's block iterator dangles -> SIGSEGV.
    // Pre-existing functions are pipelined by the normal backend flow after the scan completes.
    // Indexed so a pass synthesising siblings mid-loop (drop-elab frame dtors) is picked up.
    if (kFrontendBuildDebug.asBool()) {
        std::vector<Function*> set;
        for (size_t i = first; i < ir_->functions.size(); ++i)
            if (ir_->functions[i] && !ir_->functions[i]->isPipelined()) set.push_back(ir_->functions[i].get());
        traceFrontEndBuild(specSiteName(site), *ir_, set);
    }
    // Callees before callers, as the flood orders a module's bodies: a body's facts are decided
    // from its callees' (finishSuspendFacts: a callee with no pipelined body here is not inert), so
    // in generation order -- the caller first, its callees materialized while it was generated --
    // `reserve<UMapBucket<string,string>>` was decided before `_grow` and published not inert,
    // where the flood's copy of the same body was inert: a module's pmod took one or the other by
    // which compile in the process had built it. In rounds, since a pass may append siblings
    // (drop-elab's frame destructors) that the next round picks up.
    std::vector<Function*> built;
    for (bool more = true; more;) {
        std::vector<Function*> batch;
        FlatSet<const Function*> pending;
        // The specializations the batch calls, given bodies first -- served, or built here -- so
        // that a body's facts are decided from its callees' rather than from their absence. Each
        // one built is generated after `first` and so joins this range; repeated until the range
        // has no call left to a specialization without a body. These bodies are built for every
        // program that links their caller anyway: built now, they are served to the rest.
        for (bool grew = true; grew;) {
            grew = false;
            const size_t end = ir_->functions.size();
            for (size_t i = first; i < end; ++i) {
                Function* fn = ir_->functions[i].get();
                if (!fn || fn->isPipelined()) continue;
                for (const CallableInfo* ci : calledSpecsWithoutBody(*fn))
                    if (needsBody(ci) && materializeFromSpecEntry(ci->mangledName, ci->module) && !needsBody(ci))
                        grew = true;   // progress only once it HAS a body: no loop on a serve that linked none
            }
        }
        for (size_t i = first; i < ir_->functions.size(); ++i) {
            Function* fn = ir_->functions[i].get();
            if (fn && !fn->isPipelined()) { batch.push_back(fn); pending.insert(fn); }
        }
        more = !batch.empty();
        std::vector<Function*> order;
        FlatSet<const Function*> seen;
        std::function<void(Function*)> visit = [&](Function* fn) {
            if (!seen.insert(fn).second) return;
            for (const auto& blk : fn->blocks) {
                if (!blk) continue;
                for (const auto& in : blk->instructions) {
                    if ((in.op != OpRegistry::CALL && in.op != OpRegistry::TAIL_JMP) || !in.callTarget()) continue;
                    Function* callee = linkedFunction(in.callTarget());
                    if (callee && pending.count(callee)) visit(callee);
                }
            }
            order.push_back(fn);
        };
        for (Function* fn : batch) visit(fn);
        for (Function* fn : order) {
            if (fn->isPipelined()) continue;
            if (!nativeCallAbi_ && fn->callable) preserveEarlyBody(fn);
            auto cfg = CFG::build(*fn);
            if (cfg) runPipeline(callables_, *cfg, config);
            fn->markPipelined();
            built.push_back(fn);
        }
    }
    // Published with the facts of their final bodies, as the backend publishes a component.
    inferComponentPurity(built);
    for (Function* fn : built)
        if (publishesBuilt(fn)) ModuleLoader::maybePublishSpec(moduleName_, *ir_, fn, site);
}

IRGen::MemberBuilder IRGen::synthesizedMemberBuilder(TypeInfo::ConstPointer t, const CallableInfo* ci) {
    if (!t || !ci) return nullptr;
    if (t->copyCtor == ci)    return &IRGen::synthesizeStructCopyCtor;
    if (t->moveCtor == ci)    return &IRGen::synthesizeAggregateMoveCtor;
    if (t->defaultCtor == ci) return &IRGen::synthesizeStructDefaultCtor;
    return nullptr;
}

IRGen::MemberBuilder IRGen::lifecycleBuilderOf(TypeInfo::ConstPointer t, const CallableInfo* ci) {
    if (!t || !ci) return nullptr;
    if (t->kind == TypeInfo::Kind::STRUCT) {
        if (t->destructor_ == ci) return ci != t->userDestructor_ ? &IRGen::synthesizeStructDestructor : nullptr;
        return ci->synthesized ? synthesizedMemberBuilder(t, ci) : nullptr;
    }
    if (t->kind != TypeInfo::Kind::ENUM && !t->isBuffer()) return nullptr;
    const bool isBuf = t->isBuffer();
    if (t->destructor_ == ci) return isBuf ? &IRGen::synthesizeBufferDestructor : &IRGen::synthesizeEnumDestructor;
    if (t->copyCtor == ci) return isBuf ? &IRGen::synthesizeBufferCopyCtor : &IRGen::synthesizeEnumCopyCtor;
    if (t->moveCtor == ci) return &IRGen::synthesizeAggregateMoveCtor;
    return nullptr;
}

IRGen::MemberBuilder IRGen::synthesizedLifecycleBuilder(const CallableInfo* plain, TypeInfo::ConstPointer& type) {
    type = nullptr;
    if (!plain || plain->signature.size() < 2) return nullptr;
    TypeInfo::ConstPointer param = plain->signature[1];
    for (TypeInfo::ConstPointer t : {plain->signature[0], param && param->isPointer() ? param->base : nullptr}) {
        t = TypeRegistry::withoutConst(t);
        if (MemberBuilder build = lifecycleBuilderOf(t, plain)) {
            type = t;
            return build;
        }
    }
    return nullptr;
}

bool IRGen::canBuildChargingVersion(const CallableInfo* plain) {
    TypeInfo::ConstPointer type = nullptr;
    return chargingDeclaration(plain) != nullptr || rebuildsFromTemplate(plain) ||
           synthesizedLifecycleBuilder(plain, type) != nullptr;
}

bool IRGen::rebuildsFromTemplate(const CallableInfo* plain) const {
    return plain->instantiation && owner_ != nullptr;
}

// Serve-site build-on-miss for a type's lifecycle glue (see header). The __dtor_/__copy_ glue is
// emitted mechanically from the type's field layout ("call the user dtor if any, then drop each
// managed field"), so where no producer published it (a home publishes the synthesized members of
// its exported types and those its own bodies call, publishExportedLifecycle) it is synthesized
// wherever it is first needed -- which can be a consumer that only cloned the body. Everything
// template-derived (the user's destructor<T>, the copy ctor, methods) IS type-checked + built +
// published by whatever module instantiates the type at ITS typecheck, and the consumer just
// deserializes those bytes -- so there is NO consumer-side typecheck and NO instantiation here, only
// the mechanical glue synthesis. Registers the type's lifecycle, synthesizes the glue into ir_,
// pipelines the new function(s), and publishes them. Returns true iff `type`'s destructor is now
// linked.
bool IRGen::buildTypeLifecycleLocally(TypeInfo::ConstPointer type, const char* why) {
    CTRACE_D("buildTypeLifecycleLocally", type ? type->name.c_str() : "?");
    compileTrace("[t%lu] [spec] lifecycle-build why=%s type='%s' module='%s' in='%s'", getCurrentThreadId(),
                 why, type ? type->traceName().c_str() : "?", moduleName_.c_str(),
                 currentFunc_ ? currentFunc_->name.c_str() : "<none>");
    // Register (resolve funcIds + queue) then build (emit + pipeline) back-to-back. The own-module path
    // splits these instead: register during Pass 3, defer the body build to a post-Pass-3 step fanned
    // onto the WS pool.
    if (!registerTypeLifecycleCIs(type)) return false;
    buildTypeLifecycleBody();

    const CallableInfo* d = type->unwrap()->destructor_;
    if (kLazyIrDebug)
        fprintf(stderr, "[buildmiss] glue for '%s' -> %s dtor_=%p fnsAfter=%zu\n",
                type->unwrap()->name.c_str(), isLinked(d) ? "BUILT" : "STILL-NULL",
                (const void*)d, ir_->functions.size());
    return isLinked(d);
}

ServedImage& IRGen::servedImage(const std::shared_ptr<const std::vector<uint8_t>>& image) {
    std::unique_ptr<ServedImage>& slot = ctx_.servedImages[image.get()];
    if (!slot) {
        auto si = std::make_unique<ServedImage>(ctx_);
        si->bytes = image;
        if (!si->reader.openView(image->data(), image->size()) || !si->reader.loadRodata(si->rodata))
            throw std::runtime_error(std::string("servedImage: cannot open a published image: ")
                + si->reader.getError());
        slot = std::move(si);
    }
    return *slot;
}

bool IRGen::consumeFunctionPayload(ISymbol mangledName, const FunctionPayload& e) {
    RodataRemap rodata;
    return consumePayloadFunction(mangledName, e, PayloadServe::Demand, rodata) != nullptr;
}

std::unique_ptr<Function> IRGen::decodeImageFunction(const FunctionPayload& e, ISymbol& owner) {
    ModuleReader& reader = servedImage(e.image).reader;
    std::unique_ptr<Function> fn = reader.loadIRFunction(e.imageFunction);
    if (!fn)
        throw std::runtime_error(std::string("decodeImageFunction: '") + e.imageFunction.c_str()
            + "' does not decode from its image: " + reader.getError());
    owner = reader.moduleName();
    return fn;
}

// A served function's entry, with the facts of its body, which is finished.
static void registerServedEntry(CallableRegistry& callables, const ModuleInterface::FunctionSig& sig, ISymbol owner) {
    if (CallableInfo* ci = registerImportedCallable(callables, sig, owner)) applyBackendFacts(*ci, sig.flags, sig.stack);
}

// A payload's interface lists exactly the one function (collectInternals over a one-function IR);
// an image's lists the whole module, so the image path registers the same one entry, built as
// collectInternals builds it.
void IRGen::registerServedSignature(ISymbol mangledName, const FunctionPayload& e,
                                    std::unique_ptr<Function>& fn, ISymbol& owner) {
    if (e.image) {
        // The flags are the image's own entry's: the decoded Function has no callable bound,
        // so flags read off it would be zero and wipe the facts its interface registered. A
        // function the image lists no entry for (its `__phorm_init`) has no facts recorded,
        // and none is the safe reading of that.
        ModuleReader& imageReader = servedImage(e.image).reader;
        const std::optional<uint16_t> flags = imageReader.functionFlagsOf(fn->mangledName());
        // So is the name, for the same reason. A function with no entry is known by its mangled
        // name alone, as `__phorm_init` is registered.
        const ISymbol name = imageReader.functionNameOf(fn->mangledName()).value_or(fn->mangledName());
        // A charging version actor code calls keeps no facts from its body (opaqueChargingCallee).
        if (!opaqueChargingCallee(callables_.get(fn->mangledName(), fn->module)))
            registerServedEntry(callables_,
                ModuleInterface::FunctionSig{name, fn->mangledName(),
                                             fn->returnType, fn->params, flags ? *flags : uint16_t(0),
                                             fn->module, imageReader.functionBorrowFactsOf(fn->mangledName()),
                                             imageReader.functionStackSummaryOf(fn->mangledName())},
                owner);
    } else {
        ModuleReader reader(ctx_);
        std::unique_ptr<ModuleInterface> iface;
        {
            static compile_timing::Probe probe("payload.consume(decode)");
            compile_timing::ProbeScope scope(probe);
            // openView (no copy): `e` outlives this local reader, which is used synchronously below and
            // yields a self-contained Function (loadIRFunction copies out of the bytes).
            // A FINISHED payload that does not decode is a bug at its writer or here, never "not
            // served": thrown with the decoder's reason, as decodeImageFunction does. A null
            // would surface only as "the serve did not link it", which names neither.
            auto undecodable = [&](const char* what) {
                return std::runtime_error(std::string("registerServedSignature: the payload for '") +
                                          mangledName.c_str() + "' " + what + ": " + reader.getError());
            };
            if (!reader.openView(e.body.data(), e.body.size())) throw undecodable("does not open");
            iface = reader.loadInterface();
            if (!iface) throw undecodable("has no readable interface");
            fn = reader.loadSoleIRFunction();
            if (!fn) throw undecodable("has no readable function");
        }
        owner = iface->name;
        for (const auto& ifunc : iface->internalFunctions) {
            // A charging version actor code calls keeps no facts from its body (opaqueChargingCallee).
            if (opaqueChargingCallee(callables_.get(ifunc.mangledName,
                                                    ifunc.sourceModule.empty() ? owner : ifunc.sourceModule)))
                continue;
            registerServedEntry(callables_, ifunc, owner);
        }
    }
    if (fn->mangledName() != mangledName)
        throw std::runtime_error(std::string("registerServedSignature: payload for '") + mangledName.c_str()
            + "' holds '" + fn->name.c_str() + "'");
}

Function* IRGen::consumePayloadFunction(ISymbol mangledName, const FunctionPayload& e,
                                        PayloadServe serve, RodataRemap& rodataRemap) {
    if (kMacroDebug) {
        uint64_t h = 1469598103934665603ULL;
        for (uint8_t byte : e.body) { h ^= byte; h *= 1099511628211ULL; }
        MACRO_LOG("consume-payload fn='%s' bodyBytes=%zu bodyHash=%016llx rodata=%zu globals=%zu",
                  mangledName.c_str(), e.body.size(), (unsigned long long)h, e.rodata.size(), e.globals.size());
    }
    // A function served from a fresh-loaded module's IMAGE is decoded first: a payload carries its
    // references, an image function's come from its decoded body.
    std::unique_ptr<Function> fn;
    ISymbol owner;
    FunctionPayload imageRefs;
    if (e.image) {
        fn = decodeImageFunction(e, owner);
        collectPayloadReferences(*fn, servedImage(e.image).rodata, {}, owner, imageRefs);
        // Keyed by the entry's home: the recorded module, or the owner for a lifecycle body.
        dumpServedFunction(fn->module.empty() ? owner : fn->module, fn->mangledName(), owner, "IMAGE",
                           imageRefs, *fn);
    }
    const FunctionPayload& refs = e.image ? imageRefs : e;

    // (A) Rodata: content-intern into THIS consumer's segment (getDataOffset dedups), owner-offset ->
    // consumer-offset. Deterministic: the consumer's single-threaded IRGen interns fixed content.
    // A ModuleLifecycle entry is appended privately, never interned: see PayloadServe.
    // In CONTENT order, not the owner's offsets: those are the owner's layout, which a payload
    // published mid-backend and the owner's written image do not share, so interning by them gave
    // a cold program (served payloads) and a warm one (served images) the same literals at
    // different offsets.
    std::vector<std::pair<uint32_t, const std::vector<char>*>> byContent;
    for (const auto& [ownerOff, content] : refs.rodata) byContent.push_back({ownerOff, &content});
    std::stable_sort(byContent.begin(), byContent.end(),
                     [](const auto& a, const auto& b) { return *a.second < *b.second; });
    for (const auto& [ownerOff, contentPtr] : byContent) {
        const std::vector<char>& content = *contentPtr;
        if (rodataRemap.count(ownerOff)) continue;   // this module's lifecycle bodies share one copy
        size_t consumerOff = serve == PayloadServe::Demand
            ? ir_->rodata.getDataOffset(content.data(), content.size())
            : ir_->rodata.addUnshared(content.data(), content.size());
        rodataRemap[ownerOff] = {static_cast<uint32_t>(consumerOff), static_cast<uint32_t>(content.size())};
    }

    // (B) Globals. A served body's GLOBAL_ADDR carries (globalModule, module-local
    // disp) and resolves via importBase[globalModule] -- portable, nothing to REMAP. globalRemap stays empty;
    // its non-null presence is just the signal cloneAndLink reads to know this is a spec-store serve and pass
    // GLOBAL_ADDRs through untouched. The one obligation is that every referenced module's 0-based block is
    // imported into THIS consumer (importBase set + bytes present): a served function can reach a module the
    // consumer never directly imported (a transitive owner), so import its block now. appendDepGlobals is a
    // whole-segment 0-based copy and idempotent (a repeat is a no-op).
    std::map<uint32_t, uint32_t> globalRemap;   // stays empty (portable disps); presence = "spec serve" flag
    for (const auto& [ownerOff, nm] : refs.globals) {
        (void)ownerOff;
        ISymbol gmod = nm.second;
        if (ownsGlobalsOf(gmod) || ctx_.importedGlobals.count(gmod)) continue;   // own ref / already imported
        if (kLazyIrDebug)
            fprintf(stderr, "[gserve] serve '%s' references '%s'@%s -> import block on demand\n",
                    mangledName.c_str(), nm.first.empty() ? "(dep)" : nm.first.c_str(), gmod.c_str());
        ModuleLoader::appendDepGlobals(gmod, ctx_);
        if (!ctx_.importedGlobals.count(gmod))
            throw std::runtime_error(std::string("consumeFunctionPayload: served '") + mangledName.c_str()
                + "' references module '" + gmod.c_str() + "' globals but its 0-based block is absent from the store");
    }

    // (C) Decode the body (a payload's) and register the served function's signature, so the body
    // links; its callees materialize on their own later demand.
    registerServedSignature(mangledName, e, fn, owner);
    // Printed after the decode, so the shared-type lines the decode logged come first.
    static const bool sharedTypeTrace = kSharedTypeTrace.asBool();
    if (sharedTypeTrace)
        std::fprintf(stderr, "[shared-type] ctx=%p consumer='%s' fn='%s' owner='%s' bytes=%zu\n",
                     (void*)&ctx_, moduleName_.c_str(), mangledName.c_str(), owner.c_str(),
                     e.image ? e.image->size() : e.body.size());

    // (D) Clone + link, disps remapped through the two content/name-resolved maps.
    ImportContext ctx;
    ctx.sourceModule = owner;
    ctx.rodataRemap = &rodataRemap;
    ctx.globalRemap = &globalRemap;

    Function* linked = cloneAndLinkImportedFunction(fn.get(), ctx);
    // Specializing a generic is NOT importing. `cloneAndLinkImportedFunction` blanket-stamps
    // `imported=true`, but a materialized generic SPECIALIZATION is the consumer's OWN local code
    // generation from an imported template -- the payload store is just a transport that saved a
    // rebuild (identical to buildSpecLocally, which produces a NON-imported body). It is homed at no
    // stable pmod (the template module's pmod holds only the generic template, never this
    // instantiation), so it must be serialized into THIS consumer's pmod like any own function --
    // otherwise only the race-winning builder serializes it and the pmod home floats.
    //
    // The discriminator is a fact of the BODY, never of who built the payload: which module wins a
    // build race is timing, so a builder-name test would make a consumer's pmod depend on it. The home's
    // pmod holds exactly its own source functions (Function::homeSource, stamped at IRGen and
    // round-tripped through the pmod, lambdas inside them included) and the synthesized members it
    // exports (homeExport). Everything else -- `sort@Array<string>`, its helpers, a comparator
    // lambda a comptime graft minted inside it, drop glue -- is serialized locally.
    // A module lifecycle body is its owner's own code: it stays `imported` (not a Demand serve).
    const CallableInfo* lc = linked ? linked->callable : nullptr;
    const bool ownersFunction = lc && lc->synthesized ? lc->homeExport : linked && linked->homeSource;
    if (linked && serve == PayloadServe::Demand && !ownersFunction)
        linked->imported = false;
    PMOD_LOG("C3 content-consume '" << mangledName.c_str() << "' owner='" << owner.c_str()
             << "' rodata=" << rodataRemap.size() << " globals=" << globalRemap.size()
             << " ownersFunction=" << ownersFunction);
    // Confirmation probe: after consuming a body, is each of its callees BODY-linked, or left
    // signature-only for a runtime hook that isn't there? A callee with callTarget->function==null here
    // is the deferral that fails at real-runtime (CALL-FAIL hook-set=0).
    if (kLazyIrDebug && linked) {
        for (const auto& b : linked->blocks) if (b) for (const auto& in : b->instructions) {
            if (!in.callTarget()) continue;
            fprintf(stderr, "[consume-callee] served '%s' -> CALL '%s' fn=%p %s\n",
                    mangledName.c_str(), in.callTarget()->mangledName.c_str(),
                    (const void*)linkedFunction(in.callTarget()),
                    isLinked(in.callTarget()) ? "LINKED" : "UNLINKED<<<");
        }
    }
    if (kPmodDebug && linked) {
        // Consume-time corruption probe: scan the just-linked body for obviously-garbage opcodes.
        // Garbage HERE => relocation/decode bug; clean here but faulting at exec => a later clobber.
        size_t total = 0;
        for (const auto& b : linked->blocks) total += b->instructions.size();
        const size_t bad = countUnknownOps(linked);
        PMOD_LOG("C3 consume-verify '" << mangledName.c_str() << "' instrs=" << total
                 << " GARBAGE_OPS=" << bad << (bad ? "  <<< CORRUPT AT CONSUME" : ""));
    }
    return linked;
}

// Whether `fn`, built here, is published to the spec store. Not the comptime sandbox's build of a
// function of its own unit (the module mid-compile): the sandbox lowers the unit's prefix before the
// unit's inline census, so a helper called once is still called there, where the unit's own backend --
// the function's home, which publishes it -- expands it and drops its body. Published, the sandbox's
// copy filled the entry first and the backend consumed it over its own: mma's env_art shipped
// cavern_look calling _arch, whose body was gone, and every warm load failed "CALL: no callTarget".
// The specializations the sandbox builds of OTHER modules' templates are what it publishes for.
bool IRGen::publishesBuilt(const Function* fn) const {
    if (!comptimeEval_ || !fn || !fn->callable) return true;
    const auto* ci = fn->callable;
    if (ci->module == comptimeUnit_) return false;
    // A foreign template instantiated on a prefix type can call that
    // type's unpublished members. A second evaluator of the same source
    // (Wasm target and host) must build these against its own prefix.
    for (const auto* arg : ci->specializationArgs)
        if (arg && arg->mentionsTypeFrom(comptimeUnit_)) return false;
    for (const auto* t : ci->signature)
        if (t && t->mentionsTypeFrom(comptimeUnit_)) return false;
    return true;
}

// The comptime sandbox's prefix function `ci` (comptimePrefixDecls_), lowered into its IR and
// pipelined at once: its reachable closure is taken after the run's pipeline step. Null when
// `ci` is no prefix function of the unit. Not published -- the sandbox is not its home.
Function* IRGen::buildComptimePrefixFunction(CallableInfo* ci) {
    auto it = comptimePrefixDecls_.find(ci);
    if (it == comptimePrefixDecls_.end()) return nullptr;
    auto saved = saveContext();
    if (kLazyIrDebug) fprintf(stderr, "[comptime-prefix] genFunction '%s' BEGIN\n", ci->mangledName.c_str());
    genFunction(*it->second, comptimeUnit_);
    synthesizeLifecycle(*ir_);   // in case the body needed a type's glue
    restoreContext(std::move(saved));
    pipelineAllFunctions(*ir_, optLevel_, nullptr);
    return linkedFunction(ci);
}

// On-demand materialization of a single imported function's body. Module compiles
// skip the eager import of dependency IR (importIR=false), so a comptime-executed
// DROP/CALL of an imported entity (e.g. destructor zero-safety validation dropping
// an imported-type field) can hit a CallableInfo whose funcId is registered from
// the interface but whose body was never cloned. materializeImportedFunction
// serves that function and links it. Safe mid-interpretation: Function
// objects live in heap unique_ptrs, stable across ir_->functions growth.
Function* IRGen::materializeImportedFunction(CallableInfo* ci) {
    // Only a FUNCTION missing its body has anything to materialize; anything
    // else already is what it is going to be. Callers guard with needsBody(),
    // and this repeats it so the contract holds even when one forgets, while
    // still handing back a body that is already there. (`ci->function` read raw
    // is the wrong union arm for an intrinsic, and non-null.)
    if (!needsBody(ci)) return linkedFunction(ci);
    ISymbol mod = ci->module;
    if (mod.empty()) return nullptr;
    if (comptimeEval_ && mod != comptimeUnit_) ir_->comptimeRanModules.insert(mod);
    BodyNeededNow needNow(*this);   // a materialization is for code about to run
    // A function of the comptime sandbox's own unit, reached from its prefix: built from its
    // declaration, never asked of the store, where the unit -- the module mid-compile -- may
    // not have published it yet.
    if (comptimeEval_ && mod == comptimeUnit_)
        if (Function* f = buildComptimePrefixFunction(ci)) return f;
    auto matLog = [&](const char* path) {
        if (kPmodDebug) {
            size_t g = countUnknownOps(linkedFunction(ci));
            PMOD_LOG("MATERIALIZE '" << ci->mangledName.c_str() << "' via " << path
                     << " owner='" << ci->module.c_str()
                     << "' reused=" << (ModuleLoader::storeFullyBuilt(ci->module) ? 1 : 0)
                     << " garbage=" << g << (g ? "  <<< CORRUPT" : ""));
        }
    };

    // Per-function: decode + clone just this function. Its CALLs to other module
    // functions land as unlinked CallableInfos that materialize transitively on their
    // own DROP/CALL miss. Once a module has been pulled wholesale (fallback), don't
    // re-enter (its functions are all present).
    // Canonical identity: a function -- plain or a cross-module specialization -- is
    // HOMED at ci->module (the template's source module for a spec), and the
    // module-keyed SpecEntry serve is the sole serve. An owner keyed on mangled name
    // alone would collapse homonyms across modules (both `re` and `regex_native`
    // export `Re` + `Re(Re*)`, mangling to the same `Re@Re*`) to the first-loaded
    // owner.
    ISymbol owner = mod;
    if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] materialize ci=%p reg=%p '%s' mod='%s' owner='%s' %s matIR=%p\n",
        (void*)ci, (void*)&callables_, ci->mangledName.c_str(), mod.c_str(), owner.c_str(), owner == mod ? "[map-miss]" : "[map-hit]", (void*)ir_);

    // Canonical spec store (content-addressed, deterministic): if a producer has published this
    // specialization's SpecEntry (homed in ci->module = its template module), consume the finished,
    // builder-independent bytes -- rodata interned, globals resolved, disps remapped. The UNIFIED serve
    // path: every function (plain or specialization) is published to the payload store keyed by its home
    // module, so this keyed lookup is the ONLY serve. (Ordering miss / drop glue fall through to
    // build-on-miss below.)
    if (materializeFromSpecEntry(ci->mangledName, ci->module) && linkedFunction(ci)) { matLog("SPEC"); return linkedFunction(ci); }
    // An ORDINARY function -- not a specialization -- is published only by its home's own backend,
    // whose per-function jobs create the store entry when they flood. A dependent's #run can ask
    // before that: the entry is then ABSENT, which until the tail has run means "not yet", not
    // "never". Read as "never", the CALL would go unlinked and the #run die with "function body
    // not linked", intermittently, by schedule.
    if (!ci->instantiation && helpUntilBackendTail(owner) &&
        materializeFromSpecEntry(ci->mangledName, ci->module) && linkedFunction(ci)) {
        matLog("SPEC-AFTER-TAIL");
        return linkedFunction(ci);
    }
    // A stub to another module's charging version, not served above: actor code reaches it
    // through a stub that only the program link resolves, where that module's charging build runs
    // on the stub's demand (Runtime::demandChargingAtLink, as resolveOrServe asks it).
    if (ci->chargingStub && owner_ && owner_->demandChargingAtLink(ci->module) &&
        materializeFromSpecEntry(ci->mangledName, ci->module) && linkedFunction(ci)) {
        matLog("SPEC-AFTER-CHARGING-DEMAND");
        return linkedFunction(ci);
    }
    if (ci->chargingStub)
        throw std::runtime_error(std::string("materializeImportedFunction: '") + qualifiedCallName(ci).c_str()
            + "' is another module's charging version, which actor code calls through a stub resolved "
              "where the program links; code run at compile time cannot reach it");

    // A synthesized member its home exports is published by the home BEFORE its interface
    // (Runtime::publishExportedLifecycle), so a consumer, which starts only after that, always
    // finds it above. Building one here for the home would let a consumer's pmod depend on
    // whether the home got there first.
    if (ci->synthesized && ci->homeExport)
        throw std::runtime_error(std::string("materializeImportedFunction: '") + ci->mangledName.c_str()
            + "' is a synthesized member exported by '" + ci->module.c_str()
            + "', but its home did not publish it before its interface");

    // Bodies are served from the canonical spec store ONLY (materializeFromSpecEntry above: every
    // published function, cross-module specialization or not). No silent fallback: a body the
    // store cannot serve is a real defect, surfaced AT the origin.
    {
        // Drop GLUE (__dtor_<T>/__copy_<T>) referenced by a served body's DROP call is a per-lowering
        // backend artifact no producer publishes -- build it mechanically from the concrete receiver
        // type the stub ci carries (signature[1] = T*), no name parsing, no typecheck. The generic
        // template-derived bodies never reach here (they are published + deserialized above).
        {
            const char* nm = ci->mangledName.c_str();
            bool isGlueName = nm && (strncmp(nm, "__dtor_", 7) == 0 || strncmp(nm, "__copy_", 7) == 0);
            // THE PREFIX TEST DELIBERATELY EXCLUDES A SYNTHESIZED STRUCT COPY/MOVE CTOR, which
            // carries the REGULAR type name with signature (T, T*) / (T, T&&). One its home
            // exports is built above, on the FN_SYNTHESIZED bit; any other miss for one is NOT
            // rebuilt here: it fails loudly with a null callTarget. Rebuilding one on a guess
            // would silently substitute a memberwise copy for user code that only the owner
            // module can supply. DO NOT widen this test by SHAPE (return type == pointee of the
            // single parameter):
            //
            // A MISS HERE MEANS THE PRODUCER'S PMOD IS INCOMPLETE, and that is a producer bug. A
            // synthesized lifecycle member is REGISTERED when something needs one and BUILT when
            // something QUEUES its type, and a cross-module specialization can need one (an
            // element copy ctor) that nothing in its module's own source queues.
            // IRGen::buildLifecycleClosure enforces the closure at the producer.
            //
            // Instrument the PRODUCER, not this gate (PHORM_PMOD_DEBUG=1 PHORM_LIFECYCLE_DEBUG=1,
            // comparing `registerFunction: ... mangled='T@T*'` against the final `writeIR`).
            // PHORM_FORCE_RECOMPILE=1 MASKS this whole class: producer and consumer become one
            // process, so the demand is served in-process.
            if (kLazyIrDebug)
                fprintf(stderr, "[gluemiss] ENTER ci='%s' mod='%s' isGlueName=%d sigSize=%zu sig1=%s\n",
                        nm ? nm : "?", ci->module.empty() ? "?" : ci->module.c_str(), (int)isGlueName,
                        ci->signature.size(),
                        (ci->signature.size() > 1 && ci->signature[1]) ? ci->signature[1]->name.c_str() : "NULL");
            if (isGlueName && ci->signature.size() > 1 && ci->signature[1]) {
                auto recv = ci->signature[1];
                TypeInfo::ConstPointer t = recv->isPointer() ? recv->base : recv;
                if (kLazyIrDebug)
                    fprintf(stderr, "[gluemiss] recv='%s' isPtr=%d -> t='%s' kind=%d\n",
                            recv->name.c_str(), (int)recv->isPointer(),
                            t ? t->name.c_str() : "NULL", t ? (int)t->unwrap()->kind : -1);
                bool built = buildTypeLifecycleLocally(t, "gluemiss");
                if (kLazyIrDebug) fprintf(stderr, "[gluemiss] buildTypeLifecycleLocally -> %d\n", (int)built);
                if (built) {
                    if (Function* body = linkedFunction(callables_.get(ci->mangledName, ci->module)))
                        ci->function = body;
                    if (linkedFunction(ci)) { matLog("GLUE-LOCAL"); return linkedFunction(ci); }
                }
            }
        }
        // Distinguish a real SERVE failure (the body is published to the spec store but the serve
        // above failed to link it -- a bug, throw AT the origin) from a LOCAL generic specialization
        // (the body exists in NO store because it has not been instantiated yet -- leave
        // ci->function null so the local instantiation path builds it). A silent null here is the
        // local-instantiation protocol.
        auto inStore = [&](ISymbol m) {
            // A PIPELINED (finished-bytes) SpecEntry homed at m is the "genuinely served" signal, read
            // from the store alone -- never another Runtime's IR. A pipelined entry means a producer
            // wrote a complete payload; if the keyed serve above still left ci->function null, that is
            // a real serve bug, not an un-instantiated local specialization (whose entry, if any, is
            // present-but-unfilled). Only `pipelined` -- never mere presence -- distinguishes the two.
            if (const SpecEntry* e = ModuleLoader::specGetForWait(m, ci->mangledName))
                if (e->pipelined.load(std::memory_order_acquire)) return true;
            return false;
        };
        bool inOwnerStore = inStore(owner);
        bool inSpecTmpl = (owner != ci->module) && inStore(ci->module);
        if (inOwnerStore || inSpecTmpl) {
            if (kLazyIrDebug) {
                CallableInfo* got = callables_.get(ci->mangledName, ci->module);
                fprintf(stderr, "[serve-fail] reg=%p ci=%p mangled='%s' mod='%s' get(mangled,mod)=%p (== caller ci? %d)\n",
                        (const void*)&callables_, (const void*)ci, ci->mangledName.c_str(), ci->module.c_str(), (const void*)got, (int)(got == ci));
                int n = 0;
                for (const auto& other : callables_.allCallables())
                    if (other && other->mangledName == ci->mangledName)
                        fprintf(stderr, "[serve-fail]   copy#%d ci=%p mod='%s' function=%p %s\n",
                                n++, (const void*)other.get(), other->module.empty() ? "(none)" : other->module.c_str(),
                                (const void*)linkedFunction(other.get()), other.get() == ci ? "<-- CALLER" : "");
            }
            throw std::runtime_error(std::string("materializeImportedFunction: '") + ci->mangledName.c_str()
                + "' (owner '" + owner.c_str() + "', module '" + mod.c_str()
                + "') has a finished spec-store payload but the serve did not link it"
                + " [inOwnerStore=" + (inOwnerStore ? "1" : "0")
                + " inSpecTmpl=" + (inSpecTmpl ? "1" : "0") + "]");
        }
        // Not in any store. For an ordinary function of ANOTHER module whose backend has run, that is
        // a publish that never happened, not a pending local instantiation: say so here rather than
        // as an unlinked CALL wherever it is first executed. Excluded: a synthesized member (its
        // miss already fails loudly at its CALL, as the glue block above records), and a type's
        // lifecycle glue -- a per-lowering artifact no producer publishes, built where it is used
        // (`__move_Array<int><1>`). Glue is recognised by what it IS, its receiver type's cached
        // destructor / copy / move member, not by its name.
        auto isLifecycleGlue = [&]() {
            if (ci->signature.size() < 2 || !ci->signature[1]) return false;
            TypeInfo::ConstPointer t = ci->signature[1];
            if ((t->isPointer() || t->isRvalueRef()) && t->base) t = t->base;
            t = t->unwrap();
            return t->destructor_ == ci || t->copyCtor == ci || t->moveCtor == ci;
        };
        if (!ci->instantiation && !ci->synthesized && owner != moduleName_ && !isLifecycleGlue())
            throw std::runtime_error(std::string("materializeImportedFunction: '") + ci->mangledName.c_str()
                + "' (module '" + mod.c_str() + "') is an ordinary function, but its module's backend "
                + "has run and published no body for it");
        // A local generic specialization: leave null for local instantiation.
        if (kLazyIrDebug) fprintf(stderr, "[lazy-ir]   local-specialization ci='%s' owner='%s' (leave null)\n",
            ci->mangledName.c_str(), owner.c_str());
        return linkedFunction(ci);  // null; local instantiation provides it
    }
}

// Central chokepoint for linking a compiled body to its CallableInfo. A dangling
// ci->function (pointer into a freed IR) is the entire bug family this indirection
// guards, so every link site routes through here — one place to assert/instrument
// the invariant if needed.
void IRGen::linkCiFunction(CallableInfo* ci, Function* fn) {
    // lazy-ir probe (PHORM_LAZY_IR_DEBUG): trace synthesized-body ci links (module init +
    // enum lifecycle) -- which IR they land in, and whether eval/shared.
    // A synthesized body is one no declaration produced (Function::declaredName).
    if (kLazyIrDebug && ci && fn && fn->declaredName.empty()) {
        bool inFns = false;
        if (ir_ && fn) for (auto& f : ir_->functions) if (f.get() == fn) { inFns = true; break; }
        fprintf(stderr, "[lazy-ir] LINK-SYN fn=%p ci='%s' ir_=%p cte=%d inFns=%d\n",
            (void*)fn, ci->mangledName.c_str(), (void*)ir_, (int)comptimeEval_, (int)inFns);
        fflush(stderr);
    }
    ci->function = fn;
    // The SYMMETRIC back-pointer: a materialized/cloned body must find its ci the same way a
    // script-compiled one does (JIT patching, module attribution, purity bits).
    if (fn) fn->bindCallable(ci);
}

void IRGen::lazyImportRoots(IR& forIR, const std::vector<const CallableInfo*>& roots) {
    ir_ = &forIR;
    for (const CallableInfo* ci : roots)
        if (needsBody(ci) && !ci->module.empty())
            materializeImportedFunction(const_cast<CallableInfo*>(ci));
    materializeReachableImports();
}

// Gives a CALL or TAIL_JMP the callable its name resolved to; with none, it keeps what it has.
static void bindCall(Instruction& call, CallableInfo* target) {
    if (target) call.setCallTarget(target);
    if (call.callTarget() && !call.callReturnType()) call.setCallReturnType(call.callTarget()->returnType());
}

// A call to a charging version that nothing has bound yet.
static bool isOpenChargingCall(const Instruction& in) {
    return (in.op == OpRegistry::CALL || in.op == OpRegistry::TAIL_JMP) && !in.callTarget() &&
           isChargingName(in.funcName());
}

void IRGen::materializeReachableImports() {
    PROFILE("IRGen::materializeReachableImports");
    if (kLazyIrDebug) {
        std::string names; int k = 0;
        for (auto& f : ir_->functions) if (f && k++ < 16) { names += f->name.c_str(); names += " "; }
        fprintf(stderr, "[lazy-ir] closure ENTER: %zu fns main=%p : %s\n",
                ir_->functions.size(), (void*)ir_->mainFunction, names.c_str());
    }
    auto tryMat = [this](const CallableInfo* ci) {
        // Imported (module set) + not yet cloned -> pull its body (+ transitively).
        if (needsBody(ci) && !ci->module.empty()) {
            // This sweep also visits lifecycle glue unrelated to the current
            // graft. It can lead to a helper later in our own source. That
            // declaration is not in the checked prefix yet, and the module
            // cannot have published it. Revisit it when the prefix extends.
            // Actual interpreter demands still go through the normal hook.
            if (comptimeEval_ && ci->module == comptimeUnit_ && !ci->instantiation &&
                !ci->synthesized && !comptimePrefixDecls_.count(ci))
                return;
            materializeImportedFunction(const_cast<CallableInfo*>(ci));
        }
    };

    // A DROP names only the OUTER type. Its glue dtor drops the managed
    // fields/elements/payloads, each via THEIR destructor -- but the glue for a
    // generic SPECIALIZATION (e.g. `__dtor_GBox<string>`) is script-synthesized
    // by a LATER synthesizeLifecycle drain, so it isn't in ir_->functions when
    // this closure scans function bodies. Its transitive CALL to an imported
    // field destructor (`destructor@string*`) is therefore invisible to the
    // per-instruction walk below, and global/local teardown of a
    // string-field-bearing generic struct would hit "DROP: destructor function
    // not linked". Walk the TYPE's managed sub-structure instead: for GBox<string>
    // we reach the `string` field and materialize destructor@string* directly.
    FlatSet<const TypeInfo*> dtorVisited;
    std::function<void(TypeInfo::ConstPointer)> matTypeDtors =
        [&](TypeInfo::ConstPointer type) {
            if (!type) return;
            type = type->unwrap();
            if (!dtorVisited.insert(type).second) return;   // cycle / already done
            // Serve the glue destructor on demand: a specialization can carry
            // HAS_DESTRUCTOR while its cached destructor_ pointer is still null under
            // the per-module compile. handle_drop (the interpreter's DROP executor)
            // silently skips a null-destructor_ DROP -> the drop never runs and the
            // value leaks. serveDestructor resolves + populates destructor_ (no-op when
            // the type genuinely has none), so the DROP has a live target at drop time.
            if (const CallableInfo* dtor = serveDestructor(type)) tryMat(dtor);
            // AND THE USER-WRITTEN DESTRUCTOR THAT GLUE CALLS, which is a second
            // function and is reachable from here by no amount of scanning.
            //
            // `serveDestructor` binds a type with BOTH managed fields and a
            // `destructor T { ... }` to its GLUE, because the glue is what runs
            // the fields; the glue's body then CALLs the user form. That call is
            // invisible to the body scan below for exactly the reason the field
            // destructors above were: under the deferred glue build the glue is
            // registered with no body yet, so there is nothing to walk. The TYPE
            // knows, though -- as it knows its fields -- so ask it.
            //
            // It bites on a generic SPECIALIZATION, where the user form is
            // `destructor@stable_array<T,N>*` homed at the template's module and
            // present in no registry until something serves it. The teardown of a
            // module-level global is where that surfaces, because by then the
            // on-demand hook is long gone: it lives for a compile, and
            // `__phorm_fini` runs at process exit.
            if (types_.hasDestructor(type) && !type->module.empty()) {
                ISymbol userDtor = CallableRegistry::mangleName(
                    sym::KW_DESTRUCTOR, callables_.destructorSignature(type));
                const CallableInfo* ud = callables_.get(userDtor, type->module);
                if (!ud || needsBody(ud)) {
                    if (materializeFromSpecEntry(userDtor, type->module))
                        ud = callables_.get(userDtor, type->module);
                }
                if (ud) tryMat(ud);
            }
            // Buffer / array own their element; a pointer field does NOT own its
            // pointee, so never descend through a pointer.
            if (type->base && !type->isPointer()) matTypeDtors(type->base);
            // Struct fields, enum variant payloads (both live in fields.types).
            for (auto ft : type->fields.types) matTypeDtors(ft);
        };

    // A function-pointer global initialized from a function roots it: nothing CALLs or
    // FUNC_ADDRs it, and a dep's global may name that module's private function.
    // Collected before serving: a serve can import another module's globals into the map read here.
    std::vector<std::pair<ISymbol, ISymbol>> fnPtrInits;   // (global, initializer)
    auto collectFnPtrInits = [&](const std::vector<GlobalVariable>& vars) {
        for (const auto& gv : vars)
            if (!gv.externInitName.empty()) fnPtrInits.push_back({gv.name, gv.externInitName});
    };
    collectFnPtrInits(ir_->globals.variables);
    // A static library's globals are its archive's block, their pointers stamped there.
    for (const auto& [mod, seg] : ctx_.importedGlobals)
        if (!ctx_.isStaticLibrary(mod)) collectFnPtrInits(seg.variables);
    for (const auto& [global, init] : fnPtrInits) {
        const CallableInfo* ci = resolveOrServeCallName(init);
        if (!ci)
            throw std::runtime_error(std::string("IRGen: function-pointer global '") + global.c_str()
                + "' is initialized from '" + init.c_str() + "', which names no callable");
        tryMat(ci);
    }

    // A static library's code calls functions it does not own, and
    // the image that links it defines them: they are roots whether or not the program reaches
    // them itself. In module-name order, so the image's function order is reproducible.
    std::vector<std::pair<std::string, const ModuleInterface*>> libraries;
    for (const auto& [mod, iface] : ctx_.importedInterfaces)
        if (iface && iface->staticLibrary) libraries.push_back({mod.c_str(), iface.get()});
    std::sort(libraries.begin(), libraries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [mod, iface] : libraries) {
        for (const std::string& name : iface->staticLibrary->required) {
            // A charging version the library's own actor code calls (a call left standing, as under
            // no-inline): its module's charging build is demanded at the link, which is not open yet,
            // and the version is rooted there (Runtime::linkActorChargingVersions).
            if (actorChargingOn() && isChargingName(ISymbol::intern(name))) continue;
            const CallableInfo* ci = resolveOrServeCallName(ISymbol::intern(name));
            if (!ci)
                throw std::runtime_error("IRGen: static library '" + mod + "' calls '" + name +
                                         "', which names no callable here");
            tryMat(ci);
        }
    }

    // Indexed loop: materializeImportedFunction / serveDestructor append newly
    // cloned+synthesized bodies to ir_->functions, so newly-materialized functions
    // get scanned in turn. Fixpoint when the index reaches the end. A raw Function*
    // stays valid across that growth (heap-stable unique_ptrs; only the pointer
    // array reallocates).
    //
    // Per function, SCAN then MATERIALIZE -- do NOT hold an `instr` reference across
    // tryMat/matTypeDtors. Those serve a destructor (serveDestructor ->
    // buildSpecLocally -> runPipeline), and the pipeline can REALLOCATE an
    // Instruction vector (lowerCallOverflowArgsSsa) -- including that of a function
    // currently being scanned (a synthesized struct dtor). Reading `instr` after
    // that is a heap-use-after-free (ASan). So collect this function's targets in a
    // read-only pass, drop the iterators, then materialize.
    for (size_t i = 0; i < ir_->functions.size(); ++i) {
        Function* fn = ir_->functions[i].get();
        if (!fn) continue;
        std::vector<const CallableInfo*> callTargets;
        std::vector<TypeInfo::ConstPointer> dropTypes;
        std::vector<Instruction*> openCalls;
        // A drop template's blocks are spliced in later, so what they call needs a body too.
        std::vector<BasicBlock*> scanBlocks;
        for (auto& block : fn->blocks) scanBlocks.push_back(block.get());
        for (auto& [dtor, tpl] : fn->dropTemplates)
            for (auto& block : tpl.blocks) scanBlocks.push_back(block.get());
        for (BasicBlock* block : scanBlocks) {
            if (!block) continue;
            for (auto& instr : block->instructions) {
                if (isOpenChargingCall(instr)) {
                    openCalls.push_back(&instr);
                } else if (namesCallable(instr) || instr.op == Op::ASM_BLOCK) {
                    namedCallees(*fn, instr, callables_, callTargets);
                } else if (instr.op == OpRegistry::DROP) {
                    // BOTH the type as the instruction names it AND the object
                    // this registry owns for it. Registries are per-Runtime, so
                    // those can be different objects with different
                    // `destructor_`s, and expandDropsToCalls calls the
                    // canonical one's -- give a body to only the other and the
                    // call is unlinked (intermittently, since which object the
                    // instruction carries varies with compile order).
                    //
                    // Both, not just the canonical one: serving a destructor
                    // nothing ends up calling costs a materialization, while
                    // missing the one that IS called is a hard failure (for
                    // every string DROP, if only one were chosen).
                    TypeInfo::ConstPointer type = instr.dropType();
                    dropTypes.push_back(type);
                    TypeInfo::ConstPointer canon = ir_->types.canonical(type);
                    if (canon && canon != type) dropTypes.push_back(canon);
                }
            }
        }
        // A charging stub cloned before the link window opened (a constant array's evaluation links
        // what the program reaches so far, an actor's code included) has no target yet: its module's
        // charging build is demanded only in the window, which this closure may be running in.
        // The stub's body arrived pipelined, so no pipeline run moves these instructions.
        for (Instruction* call : openCalls) {
            bindCall(*call, resolveOrServeCallName(call->funcName()));
            if (call->callTarget()) callTargets.push_back(call->callTarget());
        }
        // Safe to mutate now: no live `instr` reference into fn's blocks.
        // matTypeDtors serves the type's glue destructor on demand and recurses
        // into managed fields/elements (the GBox<string> case).
        for (const CallableInfo* ci : callTargets) tryMat(ci);
        for (TypeInfo::ConstPointer type : dropTypes) matTypeDtors(type);
        // Actor code's drops call the charging versions recorded for them, which no DROP's type names.
        for (const auto& [plain, version] : fn->dropCallees) tryMat(version);
    }
}

// Clone one imported module function into ir_: relocate GLOBAL/RODATA offsets,
// re-resolve CALL/TAIL_JMP/FUNC_ADDR targets, reconstruct callee-saved CSR from the
// prologue, append it, and link its CallableInfo. Called per served payload
// (consumePayloadFunction).
Function* IRGen::cloneAndLinkImportedFunction(const Function* func, const ImportContext& ctx) {
    if (!func) return nullptr;
    if (kLazyIrDebug) fprintf(stderr, "[clone] '%s' from module '%s' into ir_=%p reg=%p\n",
                              func->name.c_str(), ctx.sourceModule.c_str(), (void*)ir_, (void*)&callables_);
    ISymbol sourceModule = ctx.sourceModule;
    size_t rodataBase = ctx.rodataBase;

    {
        // The body's identity is its canonical name (qualifiedCallName). A bare one is a module
        // lifecycle body, which no callable names in its owner: it belongs to the source module.
        ISymbol funcModule = sourceModule, funcMangled = func->name;
        splitModuleQualified(func->name, funcModule, funcMangled);
        const ISymbol qualFuncName = func->name;

        // Clone the function — original stays pristine in module IR
        auto cloned = func->clone();
        cloned->imported = true;
        // RODATA_ADDR is rebased by rodataBase; GLOBAL_ADDR is module-local + portable (no rebase).
        PMOD_LOG("cloneAndLink '" << qualFuncName.c_str() << "' src='" << sourceModule.c_str()
                 << "' rodataBase=" << rodataBase);
        int _nGlobalReloc = 0, _nRodataReloc = 0, _nCallReloc = 0;
        // Pmod IR is uniformly post-pipeline at the file's opt level (encoded
        // in the .pmod filename prefix). The host's pipeline must skip these,
        // or it would re-emit the callee-saved prologue and corrupt the stack.
        cloned->markPipelined();

        // Frame-pointer-omission policy is PER-FUNCTION, baked into the pmod
        // and authoritative on load. The prologue / unwind shape is fixed at
        // build time — RBP model (push rbp ; mov rbp, rsp ; …) vs. frameless
        // (sub rsp, N ; … ; RBP a callee-save scratch) — and travels with the
        // function: `cloned->useRspAddressing` is read from the pmod
        // (module_reader) and registerJitFunc passes it straight to
        // registerJitFunctionUnwind, which emits the matching RUNTIME_FUNCTION /
        // UNWIND_INFO for THIS function regardless of the host's
        // PHORM_OMIT_FP. So a framed host can import a frameless function (and
        // vice versa) — each frame unwinds by its own baked shape, and a C++
        // throw walking a mixed JIT stack reads each frame's own metadata. So
        // no host-must-match check (force-rebuild on env change) is needed, and
        // one would block exactly this mixed-mode case.

        // Reconstruct frameBuilder.gprCsr / xmmCsr from the prologue IR.
        // These fields drive registerJitFunc's Windows x64 SEH unwind
        // metadata (UWOP_PUSH_NONVOL / UWOP_SAVE_XMM). They're populated
        // by SsaPipeline at pmod-build time but NOT serialized into the
        // pmod (the writer only stores the IR instructions). When the host
        // skips the pipeline for these imported functions, the fields stay
        // empty -- so JIT unwind says "0 saves" while the prologue
        // actually pushes RBX / R12 / etc. A throw walking up through such
        // a frame mis-counts RSP by N*8 bytes, reads garbage as the saved
        // RIP, and walks off into garbage.
        //
        // Reconstruction : scan the entry block's prologue. PUSH_R operands
        // (excluding RBP, which the unwinder handles separately in the
        // RBP model) feed gprCsr in push order. MOVSD_MR with
        // FLAG_PROLOGUE_SAVE feed xmmCsr as (reg, RBP-offset) pairs.
        cloned->frameBuilder.gprCsr.clear();
        cloned->frameBuilder.xmmCsr.clear();
        if (cloned->entryBlock) {
            for (auto& instr : cloned->entryBlock->instructions) {
                if (instr.op == Op::PUSH_R) {
                    if (instr.rs1 != physGpr(x64::RBP)
                        || cloned->useRspAddressing) {
                        cloned->frameBuilder.pushCsr(static_cast<int8_t>(hwIndex(instr.rs1)));
                    }
                } else if (instr.op == Op::MOVSD_MR
                           && instr.hasFlag(FLAG_PROLOGUE_SAVE)) {
                    cloned->frameBuilder.xmmCsr.emplace_back(
                        static_cast<int8_t>(hwIndex(instr.rs1)),
                        std::get<RegAddr>(memOperand(instr)).disp);
                } else if (instr.op == Op::SUB_RI
                           || instr.op == OpRegistry::ALLOC_LOCALS
                           || instr.op == OpRegistry::ENTER_FRAME) {
                    // Prologue saves end at frame allocation.
                    break;
                }
            }
        }

        // Patch instructions in the clone's basic blocks
        for (auto& block : cloned->blocks) {
            for (auto& instr : block->instructions) {
                // Spec-store (content-addressed) remap: exact owner-offset -> consumer-offset. Every
                // GLOBAL_ADDR/RODATA_ADDR disp is an entry/var START (validated at the producer), so
                // an exact lookup is correct and a miss is an invariant break, not a mid-entry read.
                if (ctx.globalRemap && instr.op == OpRegistry::GLOBAL_ADDR) {
                    // A GLOBAL_ADDR disp is MODULE-LOCAL and instr.globalModule
                    // is the owning identity -- both PORTABLE across consumers. Do NOT remap the disp: the
                    // consumer resolves base[globalModule]+disp against its own assembled buffer (where
                    // appendDepGlobals placed each imported module's full 0-based block). No lookup, no throw.
                    ++_nGlobalReloc;
                    continue;
                }
                if (ctx.rodataRemap && instr.op == OpRegistry::RODATA_ADDR) {
                    // The containing entry: the last one starting at or before the offset, if
                    // the offset is inside it (an entry's start, or a slot within it).
                    RodataAddr ra = std::get<RodataAddr>(memOperand(instr));
                    uint32_t d = static_cast<uint32_t>(ra.offset);
                    auto it = ctx.rodataRemap->upper_bound(d);
                    bool inside = it != ctx.rodataRemap->begin();
                    if (inside) {
                        --it;
                        uint32_t within = d - it->first;
                        inside = within == 0 || within < it->second.second;
                    }
                    if (!inside)
                        throw std::runtime_error(std::string("cloneAndLink: RODATA_ADDR offset ")
                            + std::to_string(ra.offset) + " unresolved in spec '"
                            + qualFuncName.c_str() + "'");
                    ra.offset = static_cast<int32_t>(it->second.first + (d - it->first));
                    setMemOperand(instr, ra);
                    ++_nRodataReloc;
                    continue;
                }
                // A GLOBAL_ADDR disp is MODULE-LOCAL and instr.globalModule is the owning identity,
                // both baked at emit and PORTABLE across consumers -- the resolver (lower_addr_sentinel)
                // adds the consumer's base[globalModule]. So there is NOTHING to relocate here: a
                // flattened dep-range rebase would misclassify an own global whose flattened disp lands
                // in a dep's range.
                if (instr.op == OpRegistry::GLOBAL_ADDR) {
                    ++_nGlobalReloc;
                }
                else if (instr.op == OpRegistry::RODATA_ADDR) {
                    RodataAddr ra = std::get<RodataAddr>(memOperand(instr));
                    ra.offset += static_cast<int32_t>(rodataBase);
                    setMemOperand(instr, ra);
                    ++_nRodataReloc;
                }
                // Patch CALL (and the TCO TAIL_JMP transfer, which carries the
                // same funcName/callTarget): resolve callTarget from qualified
                // funcName. TAIL_JMP can appear in a module's serialized IR when
                // the TCO lowering pass ran during that module's compile, so its
                // callTarget pointer must be re-resolved on import just like CALL.
                else if (instr.op == OpRegistry::CALL ||
                         instr.op == OpRegistry::TAIL_JMP) {
                    ++_nCallReloc;
                    // Re-resolve callTarget into THIS consumer's registry ALWAYS, not
                    // only when null. func->clone() copies the source instruction's
                    // callTarget verbatim: a body cloned from a LIVE owner Runtime
                    // (serveDepInitFunctions) therefore carries the owner registry's
                    // FOREIGN CallableInfo* (per-Runtime registries -> a distinct ci per
                    // module for string@char* etc.), while a deserialized body carries
                    // null. Both must bind to the consumer's ci, or a runtime CALL
                    // dispatches through a foreign ci whose function is null in this
                    // Runtime ("function body not linked"). Overwrite only on a
                    // successful resolve so a valid target is never dropped.
                    {
                        // A comptime that TOUCHES a dep's NON-exported internal (a
                        // cross-module specialization like _grow@Array<char>) reaches it here --
                        // interface-only consume never registered its CallableInfo -- so a miss is
                        // served per-function from the owner (registering the sig; its body is served
                        // on its own demand). Transitive: the served body's callees hit this same point.
                        // Decided on the re-resolve, NOT on a null callTarget: a body cloned from a LIVE
                        // store Runtime (serveDepInitFunctions) keeps a FOREIGN non-null ci, and one kept
                        // survives the reachability closure to run with foreign inner callTargets
                        // ("function body not linked").
                        bindCall(instr, resolveOrServeCallName(instr.funcName()));
                        // Unresolved and not a charging stub (materializeReachableImports binds
                        // that one, in the link window): nothing will ever bind this call, and
                        // the JIT's lowering would throw far from here with only its name
                        // (2026-12-14, a beast gate: `array.push<string_view>`'s call to
                        // `memory.store_at<string_view>`). Said here, with the entry's state.
                        if (!instr.callTarget() && !isChargingName(instr.funcName()))
                            throw std::runtime_error("cloneAndLink: '" + std::string(qualFuncName.c_str()) +
                                                     "' calls '" + instr.funcName().c_str() +
                                                     "', which resolves to nothing here (" +
                                                     specEntryStateOf(instr.funcName()) + ")");
                        if (!instr.callTarget()) {
                            PMOD_LOG("cloneAndLink '" << qualFuncName.c_str()
                                     << "': CALL '" << instr.funcName().c_str() << "' UNRESOLVED");
                            // A charging stub the link does not bind either fails at emit, with only
                            // its name. Whether its module's charging build ran is that module's
                            // [ACTOR-CHARGE] / [ACTOR-DEMAND] line.
                            ISymbol stubModule, stubMangled;
                            if (actorChargeTraceOn() && isChargingName(instr.funcName()) &&
                                splitModuleQualified(instr.funcName(), stubModule, stubMangled)) {
                                const ISymbol plain = plainOfChargingName(stubMangled);
                                const CallableInfo* plainCi = callables_.get(plain, stubModule);
                                actorChargeTrace("[ACTOR-LINK] stub %s UNRESOLVED in fn=%s: plain %s, "
                                                 "charging build of '%s' lacks it=%d",
                                                 instr.funcName().c_str(), qualFuncName.c_str(),
                                                 !plainCi ? "not registered"
                                                 : linkedFunction(plainCi) ? "registered and linked"
                                                                           : "registered, not linked",
                                                 stubModule.c_str(),
                                                 owner_ ? (int)owner_->chargingBuildLacks(stubModule, plain) : -1);
                            }
                        }
                    }
                }
                // Patch FUNC_ADDR references: serve the target, then bind it.
                else if (instr.op == OpRegistry::FUNC_ADDR) {
                    // A published function can take the ADDRESS of a helper the consumer never CALLs
                    // directly (`parallel`'s worker closure, a spec's comptime-built comparator lambda).
                    // If its body is absent from THIS ir_, the address resolves to no funcId, so serve it
                    // from where its canonical name says it lives -- never by a by-name scan, since a
                    // mangled name is not unique across modules (two can each mint `unbox@Box<int>`).
                    // Function carries no owning-IR back-pointer, so the ir_ scan detects "not present
                    // here"; it runs only for a target not linked under its home, so it is rare.
                    // Its OWN address is the body being linked here, never one to serve: served
                    // again, its clone would reach this same FUNC_ADDR and serve itself without end.
                    ISymbol serveModule, serveName;
                    if (instr.funcName() != qualFuncName &&
                        splitModuleQualified(instr.funcName(), serveModule, serveName)) {
                        CallableInfo* home = callables_.get(serveName, serveModule);
                        if (!linkedFunction(home)) {
                            bool inIr = false;
                            for (const auto& f : ir_->functions)
                                if (f && f->name == instr.funcName()) { inIr = true; break; }
                            if (!inIr)
                                materializeFromSpecEntry(serveName, serveModule);
                        }
                    }
                    // Bind into THIS registry: the clone copied the source's (possibly foreign)
                    // callTarget, which handle_func_addr and the JIT lowering read first.
                    instr.setCallTarget(callables_.resolveCallName(instr.funcName()));
                }
                // An #asm block's `CALL f` / `JMP f`: its inner `imm` is a dispatch id of the
                // registry the body came from. Resolve the callee by NAME, as the CALL arm does
                // (serving an internal it has not registered), and rebind the id to this one's.
                else if (instr.op == Op::ASM_BLOCK && instr.asmBlockPayloadIdx() >= 0 &&
                         static_cast<size_t>(instr.asmBlockPayloadIdx()) < cloned->asmBlockPayloads.size()) {
                    AsmBlockPayload& pl = cloned->asmBlockPayloads[instr.asmBlockPayloadIdx()];
                    for (const auto& [idx, name] : pl.callees) {
                        CallableInfo* resolved = resolveOrServeCallName(name);
                        if (!resolved || idx >= pl.instructions.size())
                            throw std::runtime_error(std::string("cloneAndLink '") + qualFuncName.c_str() +
                                "': #asm names '" + name.c_str() + "', which this program cannot resolve");
                        pl.instructions[idx].imm = static_cast<int64_t>(resolved->funcId);
                        ++_nCallReloc;
                    }
                }
            }
        }
        if (_nGlobalReloc || _nRodataReloc || _nCallReloc)
            PMOD_LOG("cloneAndLink '" << qualFuncName.c_str() << "' relocated: "
                     << _nGlobalReloc << " GLOBAL_ADDR, " << _nRodataReloc << " RODATA_ADDR, "
                     << _nCallReloc << " CALL/TAIL_JMP");

        // Add cloned function to main IR
        Function* rawPtr = cloned.get();
        if (kDropDebug) {
            fprintf(stderr, "  importModule addFunc[%zu]: '%s' funcId=%u func=%p\n",
                    ir_->functions.size(), rawPtr->name.c_str(), rawPtr->funcId, (void*)rawPtr);
        }
        ir_->functions.push_back(std::move(cloned));
        if (kLazyIrDebug) fprintf(stderr, "[lazy-ir] append fn=%p '%s' ir=%p n=%zu cte=%d\n",
            (void*)rawPtr, rawPtr->name.c_str(), (void*)ir_, ir_->functions.size(), (int)comptimeEval_);

        // Link to the CallableInfo its identity names, registering one when this consumer has
        // none (an internal function, or a lifecycle body).
        CallableInfo* info = callables_.get(funcMangled, funcModule);
        if (!info) {
            TypeInfo::Signature sig;
            sig.push_back(rawPtr->returnType);
            for (const auto& [pname, ptype] : rawPtr->params) sig.push_back(ptype);
            types_.closeNullarySignature(sig);
            info = callables_.registerMangledFunction(funcMangled, std::move(sig), funcModule);
        }
        linkCiFunction(info, rawPtr);
        rawPtr->funcId = info->funcId;
        rawPtr->module = funcModule;
        PMOD_LOG("  linked '" << rawPtr->name.c_str() << "'");

        return rawPtr;
    }
}

// Dep-global init (see ir_core.h depInitFunctions): clone each imported
// module's OWN __phorm_init/__phorm_thaw/__phorm_fini into this IR (rebased),
// in dependency order, so the interpreter runs them against the carried rodata
// instead of re-deriving imported globals from their foreign-typed init ASTs.
//
// The final-program link (materializeReachableImports) pulls only CALL-reachable
// functions, and a startup __phorm_init is reachable from nothing, so they are
// captured here. Idempotent: a module already in depInitModules is skipped.
void IRGen::serveDepInitFunctions() {
    // The imported modules whose __phorm_init must run come from
    // ctx_.importedGlobals (ir_->globals is own-only: it carries no dep globals to scan).
    // Order them leaves-first by importBase: addImportedGlobals assigns bases in appendDepGlobals/import
    // order, which the FE resolves leaves-first, so a dep's init runs before its dependents' inits.
    std::vector<std::pair<size_t, ISymbol>> byBase;
    for (const auto& [mod, seg] : ctx_.importedGlobals) {
        (void)seg;
        if (mod == moduleName_) continue;
        auto it = ctx_.importBase.find(mod);
        byBase.push_back({ it != ctx_.importBase.end() ? it->second : 0, mod });
    }
    std::sort(byBase.begin(), byBase.end());
    std::vector<ISymbol> order;
    order.reserve(byBase.size());
    for (auto& [base, mod] : byBase) { (void)base; order.push_back(mod); }

    // #on_entry / #on_exit hooks live independently of globals, so a hook-bearing
    // module with NO globals is absent from importedGlobals above and would be
    // skipped. Append every imported module (importedInterfaces caches the full
    // set) not already ordered, so its __phorm_entry / __phorm_exit are served
    // too. Global-bearing deps keep their leaves-first importBase order (they may
    // have inter-module global-init dependencies); the appended global-less tail
    // has no such constraint. Their init/fini/thaw are null and skipped below.
    //
    // ONLY for a real program/module compile -- never a comptime macro eval. A
    // throwaway comptime-eval IR (the `[`/backtick #literal handlers) is a sandbox
    // that never runs hooks, and its importedInterfaces reference modules whose
    // store IR is mid-build, so serving their lifecycle bodies can throw (the exception
    // escapes evaluateSyntaxOperand -> silent compile abort). The original
    // importedGlobals set is unaffected and still served for comptime globals.
    if (!comptimeEval_) {
        FlatSet<ISymbol> inOrder(order.begin(), order.end());
        for (const auto& [mod, iface] : ctx_.importedInterfaces) {
            (void)iface;
            if (mod == moduleName_ || inOrder.count(mod)) continue;
            order.push_back(mod);
        }
    }

    if (kLazyIrDebug) {
        std::string ord; for (ISymbol m : order) { ord += m.c_str(); ord += " "; }
        fprintf(stderr, "[servedep] module_='%s' order=[%s] (%zu imported blocks)\n",
                moduleName_.empty() ? "(none)" : moduleName_.c_str(), ord.c_str(),
                ctx_.importedGlobals.size());
    }
    for (ISymbol m : order) {
        if (ir_->depInitModules.count(m)) { if (kLazyIrDebug) fprintf(stderr, "[servedep] '%s' already captured\n", m.c_str()); continue; }
        // m's lifecycle names as recorded at its publish; the bodies come from the spec store.
        ModuleLoader::LifecycleNames life;
        if (!ModuleLoader::storeLifecycleNames(m, life))
            throw std::runtime_error(std::string("serveDepInitFunctions: imported module '") + m.c_str()
                + "' has not published, so its lifecycle bodies are unknown");
        // The `order` set now includes global-less modules (from importedInterfaces)
        // so hook-bearing ones get their __phorm_entry/__phorm_exit served. That
        // also sweeps in pure type/function modules with NO lifecycle at all. For
        // such an appended module, do NOT run the rodata splice / global remap
        // below: it is wasted AND perturbs the consumer's rodata layout that a
        // concurrently-built comptime Syntax handle depends on. Global-BEARING modules
        // (importedGlobals) keep their unconditional serve. Skip before any side effect.
        if (!ctx_.importedGlobals.count(m) && life.entry.empty() && life.exit.empty() &&
            life.tlsDtor.empty()) {
            ir_->depInitModules.insert(m);   // mark served so the second pass skips it
            continue;
        }
        if (kLazyIrDebug) {
            auto nm = [](ISymbol s) { return s.empty() ? "-" : s.c_str(); };
            fprintf(stderr, "[servedep] '%s' init=%s thaw=%s fini=%s entry=%s exit=%s tlsDtor=%s\n",
                    m.c_str(), nm(life.init), nm(life.thaw), nm(life.fini), nm(life.entry),
                    nm(life.exit), nm(life.tlsDtor));
        }

        // Serve each lifecycle body through the ONE relocation path (consumePayloadFunction), exactly as
        // any other live function is served: serialized from the owner, decoded against THIS consumer's
        // registry. A direct clone of the owner's Function would keep the OWNER registry's TypeInfo* in
        // every DROP and CALL (`callReturnType`, `callArgTypes`, a DROP's type id), so the program could
        // not outlive the store Runtimes it compiled against (`runFini` would read a destructor through
        // a freed owner type). The payload carries exactly the rodata the body references (a module
        // imported only for globals still gets its init's tables) and globals as portable refs.
        RodataRemap moduleRodata;   // shared by m's lifecycle bodies
        auto serveLifecycle = [&](ISymbol name) -> Function* {
            if (name.empty()) return nullptr;
            // Homed in m by its owner's publish (ModuleLoader::builtSpecHome / freshLoadedSpecHome).
            const FunctionPayload* payload = awaitSpecPayload(name, m);
            // A module compile's #run can come before m's backend tail, which synthesizes and
            // publishes some lifecycle bodies (__phorm_fini) after m's interface is out.
            if (!payload && helpUntilBackendTail(m)) payload = awaitSpecPayload(name, m);
            if (!payload)
                throw std::runtime_error(std::string("serveDepInitFunctions: module '") + m.c_str()
                    + "' has lifecycle body '" + name.c_str() + "' but no published spec-store payload");
            return consumePayloadFunction(name, *payload, PayloadServe::ModuleLifecycle, moduleRodata);
        };
        // A module with no runtime-init globals has no __phorm_init; nothing to do. Each served
        // hook records its module (IR::depHookModule).
        auto hook = [&](std::vector<Function*>& list, ISymbol name) {
            if (Function* c = serveLifecycle(name)) {
                list.push_back(c);
                ir_->depHookModule[c] = m;
            }
        };
        hook(ir_->depInitFunctions, life.init);
        hook(ir_->depThawFunctions, life.thaw);
        hook(ir_->depFiniFunctions, life.fini);
        // #on_entry / #on_exit hooks: chain each imported module's __phorm_entry /
        // __phorm_exit into the consumer's real-run path (leaves-first; exit reversed
        // at invocation). Served like init/fini.
        hook(ir_->depEntryFunctions, life.entry);
        hook(ir_->depExitFunctions, life.exit);
        // Its threadlocals' teardown: run by funcId at thread exit (tlsDestructors), never called,
        // so only this serve brings it -- and registers its callable -- into the program.
        hook(ir_->depTlsDtorFunctions, life.tlsDtor);
        // Mark m served so the second serveDepInitFunctions call (and any re-entry)
        // skips it -- the top-of-loop guard is depInitModules. Every served module is
        // marked: a hook-only (global-less) module would otherwise be re-served and
        // its hooks double-cloned -> double-fire.
        ir_->depInitModules.insert(m);
    }

    // The served init/thaw/fini bodies introduce their own transitive callees
    // (string ctors, reserve@Array<char>, on-demand specializations) that the
    // program's normal reachability closure never saw — nothing in the program
    // calls a startup __phorm_init. They're now in ir_->functions, so run the
    // closure to pull their callees; otherwise a runInit-time CALL hits an
    // unlinked body ("function body not linked"). materializeReachableImports
    // only pulls unlinked imported functions, so it's inert for already-linked
    // (eager) callees.
    if (!ir_->depInitFunctions.empty() || !ir_->depThawFunctions.empty() ||
        !ir_->depFiniFunctions.empty() ||
        !ir_->depEntryFunctions.empty() || !ir_->depExitFunctions.empty())
        materializeReachableImports();
}

// The called-once shrink expands a module-private callable at its one call site because its
// out-of-line body then goes away (gcc's -finline-functions-called-once). This removes that
// body, which would otherwise be compiled twice -- expanded, and again as its own backend job
// (regex._find_all absorbs seven of its strategies that way). Runs once the module's IR is
// complete, every body and every #run included, and keeps a body anything still names: an
// instruction in a body or a drop template, a drop template's destructor, a function-pointer
// global, an entry or exit hook, or a body this module does not compile here -- a template
// or an inline body, which an importer builds and in which it may still be a call.
void IRGen::dropCalledOnceBodies(const Program& program) {
    if (calledOnceExpanded_.empty()) return;
    FlatSet<const CallableInfo*> named;
    for (const auto& fn : ir_->functions) {
        if (!fn) continue;
        auto scan = [&](const std::vector<std::unique_ptr<BasicBlock>>& blocks) {
            std::vector<const CallableInfo*> callees;
            for (const auto& block : blocks)
                if (block)
                    for (const auto& instr : block->instructions) {
                        callees.clear();
                        namedCallees(*fn, instr, callables_, callees);
                        for (const CallableInfo* ci : callees) named.insert(ci);
                    }
        };
        scan(fn->blocks);
        for (const auto& [dtor, tpl] : fn->dropTemplates) {
            named.insert(dtor);
            scan(tpl.blocks);
        }
    }
    for (const GlobalVariable& gv : ir_->globals.variables)
        if (!gv.externInitName.empty()) named.insert(callables_.resolveCallName(gv.externInitName));
    for (const CallableInfo* ci : ir_->onEntryHooks) named.insert(ci);
    for (const CallableInfo* ci : ir_->onExitHooks) named.insert(ci);

    // A body compiled elsewhere has no IR here to scan, so its names are read from the AST.
    FlatSet<ISymbol> namedElsewhere;
    std::function<void(const Node&)> collect = [&](const Node& n) {
        if (n.kind == NodeKind::IDENTIFIER) namedElsewhere.insert(n.identifier.name);
        n.forEachStoredCallable([&](CallableInfo* c) { named.insert(c); });
        n.forEachChild(collect);
    };
    for (const auto& stmt : program.statements) {
        const Node* target = stmt.get();
        if (target->kind == NodeKind::EXPORT_DECL && target->exportDecl.declaration)
            target = target->exportDecl.declaration.get();
        if (target->kind != NodeKind::FUNCTION_DECL || !target->functionDecl->body) continue;
        const CallableInfo* ci = callables_.get(target->functionDecl->mangledName, moduleName_);
        const bool builtHere = linkedFunction(ci) != nullptr;
        const bool travels = ci && !ci->inlineBodyRemovable && (ci->isInline || ci->inlineHotOnly);
        if (!builtHere || travels) collect(*target->functionDecl->body);
    }

    FlatSet<const CallableInfo*> done;
    for (const CallableInfo* ci : calledOnceExpanded_) {
        if (!done.insert(ci).second) continue;
        Function* body = linkedFunction(ci);
        if (!body) continue;   // never built out of line
        auto it = std::find_if(ir_->functions.begin(), ir_->functions.end(),
                               [&](const std::unique_ptr<Function>& f) { return f.get() == body; });
        if (it == ir_->functions.end()) continue;   // built in another IR
        if (named.count(ci) || namedElsewhere.count(ci->name)) {
            INLINE_DEBUG_PRINT("[called-once] %s keeps its body: still named after its expansion\n",
                               ci->mangledName.c_str());
            continue;
        }
        INLINE_DEBUG_PRINT("[called-once] %s: out-of-line body dropped (%s, IR %p)\n", ci->mangledName.c_str(), role_,
                           static_cast<const void*>(ir_));
        ir_->functions.erase(it);
        const_cast<CallableInfo*>(ci)->function = nullptr;
        const_cast<CallableInfo*>(ci)->bodyDroppedCalledOnce = true;
    }
    calledOnceExpanded_.clear();
}

// ============================================================================
// Main Entry Point
// ============================================================================

void IRGen::genOwnGlobalVars(const Program& program) {
    PROFILE("IRGen::ownGlobals");
    for (const auto& stmt : program.statements) {
        if (stmt->kind == NodeKind::GLOBAL_VAR_DECL) {
            genGlobalVarDecl(*stmt);
        }
        else if (stmt->kind == NodeKind::EXPORT_DECL && stmt->exportDecl.declaration) {
            auto& inner = *stmt->exportDecl.declaration;
            if (inner.kind == NodeKind::GLOBAL_VAR_DECL) {
                genGlobalVarDecl(inner);
            }
        }
    }
}

void IRGen::indexComptimePrefixDecls(const Program& program) {
    for (const auto& stmt : program.statements) {
        const Node* d = stmt.get();
        if (d->kind == NodeKind::EXPORT_DECL && d->exportDecl.declaration) d = d->exportDecl.declaration.get();
        if (d->kind != NodeKind::FUNCTION_DECL || !d->functionDecl->typeParams.empty()) continue;
        if (const CallableInfo* ci = callables_.callableForDecl(*d, comptimeUnit_)) comptimePrefixDecls_[ci] = d;
    }
}

void IRGen::extendComptimePrefix(const Program& more, IR& ir) {
    ir_ = &ir;
    const size_t firstAdded = ir.globals.variables.size();
    genOwnGlobalVars(more);
    indexComptimePrefixDecls(more);

    // The sandbox's own __phorm_init has run, or will: the added globals get a second one.
    Function* const seededInit = ir.initFunction;
    ir.initFunction = nullptr;
    generateInitFunction(ir, callables_, globals_, moduleName_, optLevel_, firstAdded);
    if (ir.initFunction) comptimePrefixInits_.push_back(ir.initFunction);
    ir.initFunction = seededInit;

    // The teardown runs once, at the end: rebuilt over every global, in place of the one that
    // knew only the first.
    generateFiniFunction(ir, callables_, moduleName_);
    ir_ = nullptr;
}

void IRGen::collectEntryExitHooks(const Program& program) {
    for (const auto& stmt : program.statements) {
        const Node* target = stmt.get();
        if (target->kind == NodeKind::EXPORT_DECL && target->exportDecl.declaration)
            target = target->exportDecl.declaration.get();
        if (target->kind != NodeKind::FUNCTION_DECL) continue;
        const auto& fd = *target->functionDecl;
        if (!fd.onEntry && !fd.onExit) continue;
        // The comptime sandbox never runs hooks (its __phorm_entry is discarded),
        // and its throwaway IR carries a prefix of decls -- possibly an imported
        // module's -- under an empty moduleName_ that would not match the hook's
        // owning module. Skip collection there; only a real module/script compile
        // hosts the hooks.
        if (comptimeEval_) continue;
        // Resolve THIS module's OWN hook, module-qualified: moduleName_ is the module
        // being compiled (empty for a script, whose own functions are likewise keyed
        // under the empty module). This finds the module's own hook and never an
        // imported same-named one -- the disambiguation a module-A-imports-module-B
        // collision needs, which a visible-set lookup cannot do (it only reports the
        // ambiguity via its out-param, it can't pick ours).
        const CallableInfo* ci = callables_.get(fd.mangledName, moduleName_);
        if (!ci)
            throw std::runtime_error(std::string("IRGen: unresolved ")
                + (fd.onEntry ? "#on_entry" : "#on_exit") + " hook '"
                + fd.mangledName.c_str() + "' in module '"
                + (moduleName_.empty() ? "(script)" : moduleName_.c_str()) + "'");
        if (fd.onEntry) ir_->onEntryHooks.push_back(ci);
        else            ir_->onExitHooks.push_back(ci);
    }
}

// The name of the wrapper a suspendable declaration `name` of function type `type` is called by.
static ISymbol suspendableWrapperName(ISymbol name, TypeInfo::ConstPointer type) {
    const TypeInfo::Signature signature(type->fields.types.begin(), type->fields.types.end());
    return CallableRegistry::mangleName(name, signature);
}

bool IRGen::builtInThisIr(const CallableInfo* ci) {
    return linkedFunction(ci) && ir_->getFunctionById(ci->funcId) == linkedFunction(ci);
}

void IRGen::indexOwnCoroutineDecls(const Program& program) {
    for (const auto& stmt : program.statements) {
        const Node* target = stmt.get();
        if (target->kind == NodeKind::EXPORT_DECL && target->exportDecl.declaration)
            target = target->exportDecl.declaration.get();
        if (target->kind != NodeKind::COROUTINE_FUNCTION_DECL) continue;
        const auto& coro = *target->coroutineFunctionDecl;
        if (const CallableInfo* ci = callables_.get(suspendableWrapperName(coro.name, coro.type), moduleName_))
            coroutineDecls_[ci] = target;
    }
}

void IRGen::genOwnCoroutineDecl(const Node& decl) {
    // Already built into THIS IR by a #run's demand (as genProgramFunctions skips a function).
    const auto& coro = *decl.coroutineFunctionDecl;
    if (builtInThisIr(callables_.get(suspendableWrapperName(coro.name, coro.type), moduleName_))) return;
    homeSource_ = !moduleName_.empty();
    genCoroutineFunctionDecl(decl);
}

void IRGen::genProgramFunctions(const Program& program) {
    PROFILE("IRGen::genFunctionsPass");
    for (const auto& stmt : program.statements) {
        const Node* target = stmt.get();

        // Unwrap EXPORT_DECL to get inner declaration
        if (target->kind == NodeKind::EXPORT_DECL && target->exportDecl.declaration) {
            target = target->exportDecl.declaration.get();
        }

        if (target->kind == NodeKind::FUNCTION_DECL) {
            // Skip inline functions (expanded at call sites, not compiled standalone)
            if (target->functionDecl->isInline) continue;

            // Skip generic function templates (they produce no IR). A value-param-only
            // generic (`function<size_t N>`, empty typeParams) is equally a template --
            // its body references N, realised as an injected const only in each
            // specialization. Compiling the template directly would hit "Unknown
            // variable N" in IRGen.
            if (!target->functionDecl->typeParams.empty()
                || !target->functionDecl->valueParams.empty()) continue;

            // Skip template ctor/dtor for generic structs (specialized later
            // via pending specializations). Constructors recognized by shape
            // (`function T(args...) -> T` with TYPE_PARAM in T's fields);
            // destructors by name (KW_DESTRUCTOR).
            {
                const auto& paramTypes = target->functionDecl->type->fields.types;
                const TypeInfo* tmplStruct = nullptr;
                if (auto ctorStructType = CallableRegistry::classifyAsCtor(
                        target->functionDecl->name, paramTypes)) {
                    tmplStruct = ctorStructType->unwrap();
                } else if (target->functionDecl->name == sym::KW_DESTRUCTOR
                           && paramTypes.size() >= 2 && paramTypes[1]->isPointer() && paramTypes[1]->base) {
                    tmplStruct = paramTypes[1]->base->unwrap();
                }
                bool skip = false;
                if (tmplStruct) {
                    for (auto ft : tmplStruct->fields.types) {
                        if (ft && ft->containsTypeParam()) { skip = true; break; }
                    }
                }
                if (skip) continue;
            }

            // Already built into THIS IR on demand, by a #run that called it before Pass 3 got
            // here (evaluateRunBlock's demand BFS). A second genFunction appends a second body
            // under the same name and funcId, and the pmod then carries both in an arbitrary order.
            if (builtInThisIr(callables_.get(target->functionDecl->mangledName, moduleName_))) continue;

            uint64_t _tIr = kTimingsDetail ? compile_timing::now_ns() : 0;
            genFunction(*target, moduleName_);
            if (kTimingsDetail)
                compile_timing::recordIrgenFunc(moduleName_, target->functionDecl->name,
                                                compile_timing::now_ns() - _tIr);
        }
        else if (target->kind == NodeKind::COROUTINE_FUNCTION_DECL) {
            genOwnCoroutineDecl(*target);
        }
        else if (target->kind == NodeKind::ACTOR_FUNCTION_DECL) {
            homeSource_ = !moduleName_.empty();
            genActorFunctionDecl(*target);
        }
    }
}

void IRGen::genPendingSpecializations() {
    PMOD_LOG("Pass 3.5: compiling " << callables_.getPendingSpecializations().size() << " pending specializations");
    PROFILE("IRGen::genSpecializations");
    for (const auto& spec : callables_.getPendingSpecializations()) {
        if (spec.ast->kind == NodeKind::FUNCTION_DECL) {
            if (!spec.compiles()) {
                PMOD_LOG("  skipping inline specialization: " << spec.ast->functionDecl->name.c_str());
                continue;
            }
            // Single serve path: already-linked CI, or consume/helpUntil/build via the canonical spec
            // store, before falling back to a direct build. Prevents a build-order-divergent second copy.
            if (servePendingSpec(spec.ast->functionDecl->mangledName, spec.module)) continue;
            PMOD_LOG("  compiling specialization: " << spec.ast->functionDecl->name.c_str());
            uint64_t _tIr = kTimingsDetail ? compile_timing::now_ns() : 0;
            genFunction(*spec.ast, spec.module);
            if (kTimingsDetail)
                compile_timing::recordIrgenFunc(spec.module, spec.ast->functionDecl->name,
                                                compile_timing::now_ns() - _tIr);
        } else {
            PMOD_LOG("  skipping non-FUNCTION_DECL specialization kind=" << static_cast<int>(spec.ast->kind));
        }
    }
}

void IRGen::beginGenerate() {
    // Reuse the IR beginModuleIR() pre-created (comptime-base path), else allocate.
    if (!heldIR_) heldIR_ = std::make_unique<IR>(ctx_);
    ir_ = heldIR_.get();

    // Publish any globals already present on ir_->globals into the IRGen global map
    // so codegen resolves reads of them. For a fresh IR the segment is empty here
    // (there are no compiler-injected builtin globals); deps / own globals are laid
    // below. declareGlobal is idempotent, so a later re-declare is harmless.
    for (const auto& gv : ir_->globals.variables) {
        GlobalInfo info;
        info.offset = static_cast<int32_t>(gv.offset);
        info.type = gv.type;
        info.isConst = gv.isConst;
        declareGlobal(gv.name, gv.module, info);
    }

    // Forward-declare a destructor for every needsCleanup enum NOW, before any
    // function body is lowered -- so eager emitFieldOp / expandDrop enum drop
    // sites emit a single CALL __dtor_ instead of open-coding the per-variant
    // teardown. Types are fully settled at this point (typecheck done), which the
    // per-finalizeEnum hook can't guarantee for enums whose payload dtors register
    // late. Bodies are synthesized later in runPipeline (synthesizeLifecycle).
    // Skip on a comptime evalGen whose base IR already holds the lifecycle: the
    // evalIR links to the base's dtor/copy via callable->function, and synthesizing
    // a duplicate here would overwrite it and then get nulled by the dangling cleanup.
    if (!baseHasLifecycle_) {
        callables_.nameSpecializationDestructors();
        callables_.registerAllLifecycle();
        compileTrace("[t%lu] [spec] lifecycle-sweep module='%s' comptime=%d", getCurrentThreadId(),
                     moduleName_.c_str(), (int)comptimeEval_);
    }

    // Comptime-eval seed: the rodata/globals DATA segments are now owned by the
    // shared CompileContext and referenced by every IR (this eval IR and the base
    // IR reference the SAME ctx.rodata / ctx.globals), so there is nothing to copy
    // -- the reused std functions already find their data by the same offsets.
    // What remains per-IRGen is the name->offset lookup map (globals_): this fresh
    // IRGen starts empty, so seed it from the segment's already-laid-out variables
    // (== the base's) before the prefix's own globals append.
    if (comptimeBaseIR_) declareOwnGlobals(*ir_);
}

void IRGen::finishGenerate(const Program& program) {
    // Find main function
    ir_->mainFunction = ir_->getFunction(sym::ID_MAIN);
    // main(int argc, char** argv) -- the runtime passes argc/argv straight
    // through; no Array<string> synthesis.
    ir_->mainAcceptsArgs = (ir_->mainFunction && ir_->mainFunction->params.size() > 0);

    // Compile-time destructor zero-safety validation. For each type T
    // registered during classification (via populateDtorCaches), synthesize a `{ T _v; }` block. Bundle them
    // all into one comptime block fed to evaluateRunBlock. If any
    // destructor isn't zero-safe (deref of an un-null-checked field on
    // all-zero bytes), the comptime interpreter crashes -- and the most
    // recent `validating ~T...` line on stderr names the culprit.
    // OFF by default (PHORM_VALIDATE_DTORS to opt in). This is a developer/CI safety check,
    // not required for correct output. Its cost is almost entirely evaluateRunBlock SERIALLY
    // pre-pipelining the module's reachable IR to run the `{ T _v; }` probes (the probes
    // themselves are tiny) -- work the parallel backend flood does anyway: on a cold
    // `import std;` compile, 266 ms off vs 279 ms on, ~5% for a check the shipped output does
    // not need. Like every comptime `#run`, it runs HERE in the single-threaded front end,
    // before the module is published; running it after publish would race concurrent consumers
    // materializing the module. Opt in when writing a new destructor; CI can enable it
    // periodically.
    if (kValidateDtors) {
        PROFILE("IRGen::flushDtorValidation"); flushDtorValidation();
    }

    // After every body and every comptime evaluation: nothing can name a function after this.
    { PROFILE("IRGen::dropCalledOnceBodies");
      dropCalledOnceBodies(program); }

    // After Pass 3: now that every function body is codegen'd,
    // ir_->freezeImages holds every frozen #run image -- global (from
    // generateInitFunction) and local (from Pass 3 genFunction). Synthesize
    // __phorm_thaw here so locals' images get their relocs applied at startup
    // too. The caller's pipelineAllFunctions covers this newly-appended function.
    { PROFILE("IRGen::generateThawFunction");
      generateThawFunction(*ir_, callables_, moduleName_); }
}

std::unique_ptr<IR> IRGen::generate(const Program& program, bool isModuleCompilation) {
    PROFILE("IRGen::generate");
    beginGenerate();

    // Pass 1: Import dependency globals and functions first.
    // This ensures dependency globals are at the start of the segment [0, depEnd).
    // Module's own globals come after, giving a clean [deps | own] layout.
    //
    // importIR: only the final program eagerly links dependency function IR.
    // During module compilation the pmod filters imported functions out anyway
    // (module_writer's collectInternals), so the only consumer of dependency IR in
    // a module compile is destructor validation -- and that pulls exactly the
    // destructors it needs on its own: `flushDtorValidation` synthesizes
    // `{ T _v; }` per owned type, and RAII / drop-elaboration materialises T's
    // destructor closure through the normal var-decl path. Skipping the eager
    // import here avoids re-deserialising the whole dependency IR ~9x across the
    // module build. Lazy import is scoped to the final-program / -e path. Under kLazyIr, the
    // final program defers dependency IR and materializeReachableImports (after
    // function-gen) pulls only the reachable closure. Globals/offsets import either way.
    //
    { PROFILE("IRGen::importDepGlobals");
      importDepGlobals(); }

    // ir_->globals is this module's OWN 0-based segment -- no dep/own boundary
    // to record. Dep globals live in CompileContext::importedGlobals; the resolver reads importBase (deps)
    // and ownGlobalBase (self) at address time. No moduleOffsets / depGlobalsEnd snapshot.

    // Capture each imported module's own __phorm_init/thaw/fini so the
    // interpreter runs them (generateInitFunction then inits OWN globals only).
    // FINAL PROGRAM ONLY: a module compile serializes its OWN init into its pmod
    // for later use and must not clone its deps' inits (nor splice their rodata)
    // into itself — that corrupts the module's own rodata/spec serialization.
    if (!isModuleCompilation)
        serveDepInitFunctions();

    // Module compiles skip the eager import of
    // dependency function IR, so a comptime-executed DROP/CALL of an imported
    // entity pulls its body on-demand via this callback. Saved/restored so nested
    // compiles (a #run/macro that triggers another module build) unwind correctly.
    // Per-compile: a reused IRGen must not carry a stale "already pulled" set, or
    // it would skip re-import and leave ci->function dangling at a freed prior IR
    // (matters for the shared conphorm Runtime, which reuses callables across runs).
    materializedModules_.clear();
    ScopedMaterializeHook _materializeGuard{this};

    // Defer lifecycle-glue body build across the whole no-execution span -- Pass 1.5 (global
    // ctors) + Pass 2 (init/fini DROP glue for std globals, the dominant serial glue cost) +
    // Pass 3/3.5 (genFunction drop/copy sites). serveDestructor's build-on-miss then only
    // registers/queues the glue; the parallel backend tail builds it. Nothing EXECUTES glue
    // before Pass 4 (#run/#assert), where the on-demand gluemiss path serves any still-unbuilt
    // body -- so this whole span is safe to defer. Cleared just before Pass 4.
    deferGlueBuild_ = true;

    // Pass 1.5: Process module's own global variable declarations
    genOwnGlobalVars(program);

    // #on_entry / #on_exit collection (must precede Pass 2 -- generateInitFunction
    // needs the hook list, but function BODIES aren't lowered until Pass 3). We only
    // need each hook's CallableInfo (the CALL target); the body links post-hoc like
    // any forward-referenced call. Walk in declaration order so on_entry fires in
    // source order (on_exit is reversed at emit time).
    collectEntryExitHooks(program);
    indexOwnCoroutineDecls(program);

    // Pass 2: Generate __phorm_init if needed (for string globals, etc.)
    PMOD_LOG("Pass 2: before generateInitFunction: ir.globals.variables.size()="
             << ir_->globals.variables.size()
             << " ir.globals.totalSize=" << ir_->globals.totalSize
             << " ir.globals.initialData.size()=" << ir_->globals.initialData.size());
    { PROFILE("IRGen::generateInitFunction");
      generateInitFunction(*ir_, callables_, globals_, moduleName_, optLevel_, 0); }
    // __phorm_thaw is synthesized at END-of-pass (after Pass 3), NOT here: a LOCAL
    // #run registers its freezeImages entry during function codegen (Pass 3, below),
    // AFTER this point. Emitting thaw now would see only global images (registered by
    // generateInitFunction) and skip local ones -- leaving a local #run image's internal
    // pointers un-relocated (raw compile-time offsets), so its copy ctor reads an
    // offset-as-pointer -> garbage size -> "phorm_alloc absurd size". Runtime order is
    // unaffected: the interpreter calls program.thawFunction AFTER runInit by lookup, not
    // by emission order (interpreter.cpp:523).
    { PROFILE("IRGen::generateFiniFunction");
      generateFiniFunction(*ir_, callables_, moduleName_); }
    // __phorm_entry / __phorm_exit host the #on_entry / #on_exit hooks collected
    // above. Separate from init/fini so the comptime sandbox can't fire them.
    { PROFILE("IRGen::generateEntryExitFunctions");
      generateEntryExitFunctions(*ir_, callables_, moduleName_); }
    PMOD_LOG("Pass 2: after generateInitFunction: initFunction="
             << (ir_->initFunction ? ir_->initFunction->name.c_str() : "null")
             << " finiFunction=" << (ir_->finiFunction ? ir_->finiFunction->name.c_str() : "null")
             << " ir.globals.initialData.size()=" << ir_->globals.initialData.size());

    // Pass 3: Generate code for functions.
    //
    // In comptime-prefix-eval mode, skip user-script function bodies
    // entirely. The throwaway IR generated here is only used to run a
    // single `#literal` handler call (via `evaluateSyntaxSource`'s
    // `{ return sourceExpr; }` block), which never transitively reaches
    // functions from the prefix -- handlers live in imported modules whose
    // bodies are already compiled into `comptimeBaseIR_`. Compiling prefix
    // bodies here wastes time at best, and at worst tries to resolve forward
    // references to globals that come AFTER the current top-level index
    // (legal Phorm; pass 1 of the *outer* type-checker already registered
    // them, but this throwaway IRGen only sees the moved-out prefix): the
    // prefix-IRGen throws "IRGen: unresolved variable", the exception
    // propagates out of `evaluateSyntaxOperand` (no try-catch), the prefix
    // is never restored, and the outer IRGen never runs.
    if (comptimeEval_) {
        // The bodies are skipped, but a prefix global's initializer may call one: index the
        // prefix's plain functions for buildComptimePrefixFunction.
        indexComptimePrefixDecls(program);
        // comptimeEval skips Pass 3 (no function bodies -> no local #run), so its only
        // freezeImages are the global ones from generateInitFunction above; emit thaw here
        // before the early return so a global #run image in a throwaway eval IR is relocated.
        generateThawFunction(*ir_, callables_, moduleName_);
        ir_ = nullptr;
        return std::move(heldIR_);
    }
    genProgramFunctions(program);

    // Generate code for generic function specializations created by type checker
    genPendingSpecializations();

    // End of the no-execution window: Pass 4 runs #run/#assert, and a drop of a still-deferred
    // type must build its glue eagerly (via the on-demand gluemiss path), not queue-and-return.
    deferGlueBuild_ = false;

    // Pass 4: Process top-level comptime directives -- side-effect `#run`
    // blocks first, then #assert (compile-time assertions).
    { PROFILE("IRGen::topLevelRunBlocks");
      evaluateTopLevelRunBlocks(program); }

    // Wasm checks these in its host compilation of the same source.
    // Evaluating here would pipeline the target initializer and callees.
    if (nativeCallAbi_) evaluateAssertDirectives(program);

    finishGenerate(program);

    ir_ = nullptr;
    if (kLifecycleDebug)
        fprintf(stderr, "[LIFECYCLE] generate() returning MAIN IR=%p (functions=%zu)\n",
                (void*)heldIR_.get(), heldIR_ ? heldIR_->functions.size() : 0);
    return std::move(heldIR_);
}

// =========================================================================
// Compile-time destructor zero-safety validation.
//
// For each type T registered during classification (via
// populateDtorCaches), synthesize:
//
//     print("  [validate] ~T\n");
//     { T _v; }
//
// then bundle every entry into one block and feed it to evaluateRunBlock.
// The block runs in the compile-time interpreter — `{ T _v; }` zero-inits
// and scope-exit DROPs each slot, firing T's destructor on all-zero bytes.
// If any destructor isn't zero-safe, the compiler crashes mid-validation
// and the last `[validate] ~T` line names exactly the culprit.
//
// Since we're synthesizing the AST ourselves (no TypeChecker pass), we
// pre-stamp `resolvedCallable` and `inferredType` on the synthesized
// `print(...)` CALL so IRGen's call lowering finds what it expects.
// =========================================================================
void IRGen::flushDtorValidation() {
    if (!ir_) return;
    // Skip in a throwaway comptime prefix-eval. Resolving a `#literal` or `#graft`
    // (e.g. backtick interpolation, a #literal sigil) compiles
    // the program statements *before* the directive into a throwaway IR just to
    // run the handler. That partial compile must NOT run destructor validation:
    // the validation registry is shared and accumulating, so the prefix pass
    // would re-validate types the type checker already registered — crashing on
    // the directive-bearing statement's own (excluded, uncompiled) destructor,
    // and re-running every earlier destructor once per directive. The real
    // compile (which compiles every body) validates each destructor exactly
    // once; the prefix is always a subset of it, so nothing goes unvalidated.
    // (`#run` is unaffected — it lowers via genRunExpr inside the real generate,
    // not through this throwaway path.) See setComptimeEval.
    if (comptimeEval_) return;
    auto& reg = callables_.validationRegistry();
    if (reg.dtorTypes().empty()) return;

    auto& b = types_.builtins();

    // The per-type "[validate] ~T" print is only useful when the next
    // destructor probe crashes (so stderr names the culprit). On a
    // successful validation it's pure I/O noise — and Windows console
    // writes are ~50 µs each, so for the stdlib that's ~70 ms of console
    // traffic on every cold compile. Gate the prints behind an env var
    // so they fire only when someone is actively debugging a validation
    // failure. The destructor probe blocks (`{ T _v; }`) stay — they
    // are the actual zero-safety check.
    static const bool verbose = kDtorValidateVerbose.asBool();
    auto* printCallable = verbose
        ? callables_.findExactMatch(ISYM("print"), {b.t_const_char_ptr}, sym::BUILTIN)
        : nullptr;
    if (verbose && !printCallable) return;  // verbose requested, but no print

    NodeList statements;
    statements.reserve(reg.dtorTypes().size() * (verbose ? 2 : 1));

    for (auto type : reg.dtorTypes()) {
        if (!type || !type->destructor_) continue;
        // Skip types whose destructor lives in a different module — the
        // producing module already validated it during its own build, and
        // the destructor function body isn't linked into our IR.
        if (type->destructor_->module != moduleName_) continue;

        if (verbose) {
            std::string label = "  [validate] ~";
            label += type->name.c_str();
            label += "\n";
            auto lit = Node::makeStringLiteral(ISymbol::intern(label.c_str()));
            auto callee = Node::makeIdentifier(ISYM("print"));
            NodeList args;
            args.push_back(std::move(lit));
            auto printCall = Node::makeCall(std::move(callee), std::move(args));
            // Stamp the resolution that TypeChecker would normally fill in.
            printCall->call.resolvedCallable = printCallable;
            printCall->call.inferredType = b.t_void;
            statements.push_back(Node::makeExprStmt(std::move(printCall)));
        }

        // { T _v; } — pure zero-init followed by scope-exit DROP.
        NodeList innerStmts;
        innerStmts.push_back(Node::makeVarDecl(type, ISYM("_v"), false, nullptr));
        statements.push_back(Node::makeBlock(std::move(innerStmts)));
    }

    if (statements.empty()) return;

    auto block = Node::makeBlock(std::move(statements));
    { PROFILE("IRGen::dtorValidate::evaluateRunBlock");
      evaluateRunBlock(*block, b.t_void); }
    // Registry intentionally not cleared: module-compilation paths re-use
    // the CallableRegistry across compilations; the seen set already
    // dedups duplicates within a single build.
}

// ============================================================================
// Register Allocation
// ============================================================================

uint8_t IRGen::regWidthOfType(TypeInfo::ConstPointer type) {
    if (!type) return 8;                    // unknown: conservative
    const size_t sz = type->size;
    // A value carried by its address is held in a register as that address, whatever
    // the type's own size: a buffer under 8 bytes too. Its own size there (4 for a
    // u8<4>) would spill and reload 4 bytes of an 8-byte pointer. A register that
    // holds such a buffer's CONTENTS instead loses nothing at 8.
    if (sz == 0 || type->isAddressCarried()) return 8;   // held by address
    // Only a legal machine operand width can BE a natural width, because the
    // width is what the spill store and the reload get encoded at, and there is
    // no 3-, 5-, 6- or 7-byte MOV. Round UP to the next encodable width -- the
    // smallest register that still holds the whole value. This is LLVM's
    // answer too: a 3-byte value gets register class GR32, and its spill size
    // is that class's 4, not the type's 3.
    if (sz <= 1) return 1;
    if (sz <= 2) return 2;
    if (sz <= 4) return 4;
    return 8;
}

// Every register IRGen names is minted by the Function it is building (Function::mint), which
// records the register's type with it.
VReg IRGen::allocGprWidth(uint8_t width, bool isSigned) {
    // Pure virtual register model: always allocate virtual registers.
    // The register allocator (reg_alloc.h) maps these to physical registers.
    // At the full register width nothing sits above the value, so there is no
    // extension to reproduce and the sign bit is part of the value itself (mintGpr).
    return currentFunc_->mintGpr(width, isSigned);
}

VReg IRGen::allocGprFor(TypeInfo::ConstPointer type) {
    return allocGprWidth(regWidthOfType(type), isSignedType(type));
}

VReg IRGen::allocGprLike(VReg src) {
    const Function::VRegType t = currentFunc_->typeOf(src);
    if (!t.known) return allocGprWord();
    return allocGprWidth(t.bytes, t.isSigned);
}

VReg IRGen::allocGprWord() {
    return allocGprWidth(8, /*isSigned=*/false);
}

void IRGen::freeGpr(VReg /*reg*/) {
    // In pure virtual model, registers are not freed during codegen.
    // Liveness is determined by reg_alloc based on instruction order.
}

VReg IRGen::allocXmmFor(TypeInfo::ConstPointer type) {
    // An FP value is never sign-extended: float 4 / double 8 fill their own
    // width and the rest of the XMM is not part of the value.
    return currentFunc_->mint(RegCls::Vec, regWidthOfType(type), false);
}

// An XMM register holding `chunkBytes` raw bytes (an aggregate's eightbyte, a copy's vector
// scratch). Not a vector VALUE: Function::vectorBytes stays as it is.
VReg IRGen::allocXmmChunk(uint8_t chunkBytes) {
    return currentFunc_->mint(RegCls::Vec, chunkBytes, false);
}

void IRGen::freeXmm(VReg /*reg*/) {
    // In pure virtual model, registers are not freed during codegen.
    // Liveness is determined by reg_alloc based on instruction order.
}

VReg IRGen::ensureInGpr(VReg reg, TypeInfo::ConstPointer type) {
    // If not an XMM virtual, already in GPR
    if (!currentFunc_->isXmm(reg)) return reg;

    // XMM value — convert to GPR via CVTTSD2SI/CVTTSS2SI (truncate).
    // `type` is the FP SOURCE type, not the integer result's: the truncation
    // lands a full signed 64-bit integer, so this is a word, not a float-width.
    VReg rd = allocGprWord();
    if (type && isFloatType(type)) {
        emit(Instr::cvttss2si(rd, reg));
    } else {
        emit(Instr::cvttsd2si(rd, reg));
    }
    freeXmm(reg);
    return rd;
}

VReg IRGen::ensureInXmm(VReg reg, TypeInfo::ConstPointer currentType, TypeInfo::ConstPointer targetType) {
    bool targetIsFloat = targetType && isFloatType(targetType);
    bool targetIsDouble = targetType && isDoubleType(targetType);

    if (currentFunc_->isXmm(reg)) {
        // Already XMM — check if precision conversion needed
        // Unwrap pointer types from auto-deref (e.g., for-each val has type double* but value is double)
        auto effType = currentType;
        if (effType && effType->isPointer() && effType->base) effType = effType->base;
        bool currentIsFloat = effType && isFloatType(effType);
        bool currentIsDouble = effType && isDoubleType(effType);
        if (currentIsFloat && targetIsDouble) {
            VReg xd = allocXmmFor(targetType);
            emit(Instr::cvtss2sd(xd, reg));
            freeXmm(reg);
            return xd;
        }
        if (currentIsDouble && targetIsFloat) {
            VReg xd = allocXmmFor(targetType);
            emit(Instr::cvtsd2ss(xd, reg));
            freeXmm(reg);
            return xd;
        }
        return reg;  // Same precision or unknown — already in XMM, nothing to do
    }

    // Integer in GPR: converted as a cast converts it, at the source's own width and
    // signedness. A 64-bit CVT here would read a negative i32 arithmetic result, which sits
    // zero-extended in its register, as a large positive one (`30.0 * (b.m - a.m)`).
    TypeInfo::ConstPointer srcType = currentType ? currentType->readAs() : nullptr;
    if (!srcType || !types_.isIntegral(srcType)) {
        throw std::logic_error(std::string("ensureInXmm: a GPR value of type '")
                               + (currentType ? currentType->name.c_str() : "(none)")
                               + "' converted to floating point; only an integer is");
    }
    return genCastIntToFloat(reg, srcType, targetIsFloat ? types_.builtins().t_float
                                                         : types_.builtins().t_double);
}

// ============================================================================
// Symbol Table
// ============================================================================

void IRGen::pushScope() {
    scopes_.emplace_back();
    int64_t scopeId = nextScopeId_++;
    scopeIdStack_.push_back(scopeId);
    if (borrowFrameAuditEnabled() && !genNodes_.empty()) frameAudit_.openers[scopeId] = genNodes_.back();
    emit(Instr::scope_begin(scopeId));
    // Record the block the SCOPE_BEGIN landed in (now currentBlock_) as the
    // dominating anchor for this scope's owned-temp zero-inits.
    scopeBeginBlock_.push_back(currentBlock_);
}

void IRGen::popScope() {
    // Emit SCOPE_END before freeing registers. Skip emission if the
    // current block already ended with a terminator — in that case a
    // prior statement (e.g. `return`) already emitted its own
    // emitScopeExits(0), and appending another SCOPE_END here would
    // produce duplicate scope exits in an unreachable tail. Drop
    // elaboration processes every SCOPE_END it sees, so the duplicate
    // would drop the same allocation twice and turn benign loop-carried
    // variables into runtime double-frees.
    if (!scopeIdStack_.empty()) {
        bool terminated = currentBlock_ && !currentBlock_->instructions.empty() &&
                          (currentBlock_->instructions.back().isReturn() ||
                           currentBlock_->instructions.back().op == Op::X86_JMP ||
                           currentBlock_->instructions.back().op == Op::X86_RET);
        if (!terminated) {
            emit(Instr::scope_end(scopeIdStack_.back()));
        }
        scopeIdStack_.pop_back();
        if (!scopeBeginBlock_.empty()) scopeBeginBlock_.pop_back();
    }

    scopes_.pop_back();
}

void IRGen::emitScopeExits(size_t targetDepth) {
    // Emit SCOPE_END for all scopes above targetDepth (innermost first), including the
    // statement temporary scopes being left: one opened at depth d sits inside scope d-1 and
    // outside scope d, so it ends after scope d does. One AT targetDepth belongs to a statement
    // the jump stays inside.
    size_t t = stmtTempScopes_.size();
    for (size_t i = scopeIdStack_.size(); i > targetDepth; --i) {
        while (t > 0 && stmtTempScopes_[t - 1].depth >= i) emit(Instr::scope_end(stmtTempScopes_[--t].id));
        emit(Instr::scope_end(scopeIdStack_[i - 1]));
    }
}

// ============================================================================
// Context Save/Restore (for nested function generation)
// ============================================================================

void IRGen::evaluateTopLevelRunBlocks(const Program& program) {
    for (const auto& stmt : program.statements) {
        if (!stmt || stmt->kind != NodeKind::EXPR_STMT) continue;
        const Node* expr = stmt->exprStmt.expr.get();
        // Only the #run form. A top-level EXPR_STMT of any other shape is not
        // something the parser produces; leave it alone rather than throw, so a
        // graft that splices one keeps its current behaviour.
        if (!expr || expr->kind != NodeKind::RUN_EXPR) continue;

        // The value is discarded -- this is the statement form, so the block's
        // point is its compile-time side effects. evaluateRunBlock builds and
        // owns its own throwaway `__run_N` wrapper and save/restores our
        // context, so nothing dead is left behind in ir_->functions.
        (void)evaluateRunBlock(*expr->runExpr.body, expr->runExpr.inferredType);
    }
}

void IRGen::evaluateAssertDirectives(const Program& program) {
    PROFILE("IRGen::assertDirectives");
    for (const auto& stmt : program.statements) {
        if (!stmt || stmt->kind != NodeKind::ASSERT_DIRECTIVE) continue;
        const Node& cond = *stmt->assertDirective.condition;

        auto retNode = Node::makeReturnStmt(cond.clone());
        retNode->setLocation(cond.line, cond.column, cond.endLine, cond.endColumn);
        retNode->sourceId = cond.sourceId;
        auto block = Node::makeBlock({});
        block->block.statements.push_back(std::move(retNode));
        block->setLocation(cond.line, cond.column, cond.endLine, cond.endColumn);
        block->sourceId = cond.sourceId;

        if (evaluateRunBlock(*block, types_.builtins().t_bool).raxValue == 0) {
            ISymbol msg = stmt->assertDirective.message;
            std::string error = "#assert failed";
            if (!msg.empty()) {
                error += ": ";
                error += msg.c_str();
            }
            error += " (line " + std::to_string(stmt->line) + ")";
            throw std::runtime_error(error);
        }
    }
}

IRGen::IRGen2Context IRGen::saveContext() {
    IRGen2Context ctx;
    ctx.currentFunc = currentFunc_;
    ctx.runResultGlobalOffset = runResultGlobalOffset_;
    ctx.runResultType = runResultType_;
    ctx.currentBlock = currentBlock_;
    ctx.currentFnModule = currentFnModule_;
    ctx.homeSource = homeSource_;
    ctx.bufferElemBytes = std::move(bufferElemBytes_);
    bufferElemBytes_.clear();
    fieldAddrs_.clear();   // held for one statement: nothing to give back
    ctx.scopes = std::move(scopes_);
    ctx.nextScopeId = nextScopeId_;
    ctx.scopeIdStack = std::move(scopeIdStack_);
    ctx.scopeBeginBlock = std::move(scopeBeginBlock_);
    ctx.scopesWithOwnedSlots = std::move(scopesWithOwnedSlots_);
    ctx.scopesWithLocals = std::move(scopesWithLocals_);
    ctx.stmtTempScopes = std::move(stmtTempScopes_);
    stmtTempScopes_.clear();
    ctx.stackOffset = stackOffset_;
    ctx.stackInlineOffsets = std::move(stackInlineOffsets_);
    ctx.lineSlots = std::move(lineSlots_);
    ctx.maxOutgoingArgs = maxOutgoingArgs_;
    ctx.pendingTemporaries = std::move(pendingTemporaries_);
    ctx.loopStack = std::move(loopStack_);
    ctx.nrvoVarName = nrvoVarName_;
    ctx.nrvoEligible = nrvoEligible_;
    ctx.blockNrvoDest = blockNrvoDest_;
    ctx.nrvoReturnTemps = std::move(nrvoReturnTemps_);
    nrvoReturnTemps_.clear();
    ctx.nrvoReturnDepth = nrvoReturnDepth_;
    ctx.varsNeedingStack = std::move(varsNeedingStack_);
    ctx.inlineCounter = inlineCounter_;
    ctx.inlineCopies = std::move(inlineCopies_);
    ctx.inlineGrowthSelf = inlineGrowthSelf_;
    ctx.inlineGrowthSize = inlineGrowthSize_;
    ctx.inlineStack = std::move(inlineStack_);
    inlineStack_.clear();   // a moved-from vector is valid but unspecified: make it empty
    // Scope ids restart in the nested function (nextScopeId above), so its temporaries
    // and openers are its own.
    ctx.frameAudit = std::move(frameAudit_);
    frameAudit_ = {};
    return ctx;
}

void IRGen::restoreContext(IRGen2Context&& ctx) {
    currentFunc_ = ctx.currentFunc;
    runResultGlobalOffset_ = ctx.runResultGlobalOffset;
    runResultType_ = ctx.runResultType;
    currentBlock_ = ctx.currentBlock;
    currentFnModule_ = ctx.currentFnModule;
    homeSource_ = ctx.homeSource;
    bufferElemBytes_ = std::move(ctx.bufferElemBytes);
    fieldAddrs_.clear();
    scopes_ = std::move(ctx.scopes);
    nextScopeId_ = ctx.nextScopeId;
    scopeIdStack_ = std::move(ctx.scopeIdStack);
    scopeBeginBlock_ = std::move(ctx.scopeBeginBlock);
    scopesWithOwnedSlots_ = std::move(ctx.scopesWithOwnedSlots);
    scopesWithLocals_ = std::move(ctx.scopesWithLocals);
    stmtTempScopes_ = std::move(ctx.stmtTempScopes);
    stackOffset_ = ctx.stackOffset;
    stackInlineOffsets_ = std::move(ctx.stackInlineOffsets);
    lineSlots_ = std::move(ctx.lineSlots);
    maxOutgoingArgs_ = ctx.maxOutgoingArgs;
    pendingTemporaries_ = std::move(ctx.pendingTemporaries);
    loopStack_ = std::move(ctx.loopStack);
    nrvoVarName_ = ctx.nrvoVarName;
    nrvoEligible_ = ctx.nrvoEligible;
    blockNrvoDest_ = ctx.blockNrvoDest;
    nrvoReturnTemps_ = std::move(ctx.nrvoReturnTemps);
    nrvoReturnDepth_ = ctx.nrvoReturnDepth;
    varsNeedingStack_ = std::move(ctx.varsNeedingStack);
    inlineCounter_ = ctx.inlineCounter;
    inlineCopies_ = std::move(ctx.inlineCopies);
    inlineGrowthSelf_ = ctx.inlineGrowthSelf;
    inlineGrowthSize_ = ctx.inlineGrowthSize;
    inlineStack_ = std::move(ctx.inlineStack);
    frameAudit_ = std::move(ctx.frameAudit);
}

// ============================================================================
// Shared callable setup helpers
// ============================================================================

// Reset all function-level state. Called at the start of every function,
// lambda, closure, coroutine, and generator body generation.
void IRGen::resetFunctionState(Function* func) {
    currentFunc_ = func;
    // Only the #run wrapper may return into its result global. A
    // specialization built during the wrapper has its own return ABI.
    runResultGlobalOffset_ = -1;
    runResultType_ = nullptr;
    currentBlock_ = nullptr;
    gprInUse_.fill(false);
    xmmInUse_.fill(false);
    bufferElemBytes_.clear();   // keyed by vreg, and vregs restart in every function
    fieldAddrs_.clear();
    frameAudit_ = {};
    // Registers are numbered per Function from kFirstVirtualReg, by the Function's own mint;
    // a body is generated into a Function holding none yet.
    if (func && func->vregWatermark() != 0)
        throw std::logic_error("IRGen: a body generated into " + std::string(func->name.c_str())
                               + ", which already holds registers up to v"
                               + std::to_string(func->vregWatermark()));
    stackOffset_ = 0;
    stackInlineOffsets_.clear();
    lineSlots_.clear();
    nrvoReturnTemps_.clear();   // frame slots: this function's own
    nrvoReturnDepth_ = 0;
    maxOutgoingArgs_ = 0;
    scopes_.clear();
    nextScopeId_ = 0;
    // Per-function reset: inline.exit block labels are numbered from 0 within each
    // function, so a label is a pure function of THAT function's own lowering --
    // not a monotonic count across the whole compile, whose value drifts with the
    // parallel module-compile order. Block
    // labels are function-scoped (like nextScopeId_ above), so restarting per
    // function keeps them unique within the function while making them deterministic.
    inlineCounter_ = 0;
    // The recursive-inline SIZE meter is per-function for the same reason the
    // label counter above is: it budgets how much code lands in THIS function,
    // so carrying a count across functions would make one function's budget
    // depend on the compile order of the others -- and that order is parallel.
    inlineCopies_.clear();
    // The growth limit's tally is per function for the same reason. genFunction sets the
    // own size after this; a body with no CallableInfo (a lambda, a synthesized helper)
    // has none, and the limit does not apply to it.
    inlineGrowthSelf_ = -1;
    inlineGrowthSize_ = 0;
    scopeIdStack_.clear();
    scopeBeginBlock_.clear();
    // Keyed on nextScopeId_, reset just above, so it resets here too -- see the field.
    scopesWithOwnedSlots_.clear();
    scopesWithLocals_.clear();
    stmtTempScopes_.clear();
    pendingTemporaries_.clear();
    loopStack_.clear();
    varsNeedingStack_.clear();
    // A block NRVO destination is a VREG, and a vreg belongs to one function: one
    // inherited into a function generated mid-way through another would be a use of
    // a register the new function never defined.
    blockNrvoDest_ = noDest();
    gprInUse_[x64::RSP] = true;
    gprInUse_[x64::RBP] = true;
}

// Lifecycle-synthesizer bracket -- see the declaration comment. The
// caller has already done saveContext(); this swaps ir_ to the target
// module IR and begins the function body.
IR* IRGen::beginSynthesizedFunction(Function* func, IR& target) {
    // A compiler-built member's charging version is the same synthesis under its own name
    // (chargingVersion). Taken first, as genFunction takes it.
    if (!mangledNameOverride_.empty()) {
        func->name = mangledNameOverride_;
        mangledNameOverride_ = ISymbol();
    }
    IR* savedIr = ir_;
    ir_ = &target;
    homeSource_ = false;   // a function of a type, never a module's own source
    beginFunctionBody(func);
    return savedIr;
}

void IRGen::beginFunctionBody(Function* func) {
    resetFunctionState(func);
    initFunctionEntry(func);
}

void IRGen::endSynthesizedFunction(IR* savedIr, IRGen2Context&& savedCtx) {
    ir_ = savedIr;
    // restoreContext already put currentFunc_ back (irgen.cpp: `currentFunc_ =
    // ctx.currentFunc`), so do NOT null it afterwards. A null here is harmless
    // when synthesis runs between functions (it saves a null and restores a null)
    // but wrong whenever synthesis runs MID-function: the caller's next allocStack
    // (the `currentFunc_->stackSize` store, e.g. under genRunExpr ->
    // emitCapturedValue) faults with nothing in the stack naming the cause.
    restoreContext(std::move(savedCtx));
}

// Create entry block, emit frame enter, set up hidden return pointer if needed.
// After this, caller should pushScope() + setupParams().
void IRGen::initFunctionEntry(Function* func) {
    auto entryBlock = createBlock(ISYM("entry"));
    func->entryBlock = entryBlock;
    setCurrentBlock(entryBlock);

    genFrameEnter();

    if (nativeAggregates_ && sysv::returnsInRegisterPair(types_, func->returnType)) {
        // SysV, aggregate of 16 bytes or less: the caller passes NO hidden
        // pointer, because the value comes back in RAX:RDX / XMM0:XMM1.
        //
        // The function still gets a `hiddenRetPtrVReg` -- pointing at a LOCAL
        // slot it allocates itself rather than at the caller's memory. That is
        // deliberate: NRVO, the direct-construction paths and the
        // copy-to-return-slot in genReturn all address the return value
        // through this one register, and giving them a local to write into
        // keeps every one of them working unchanged. Only the boundary moves --
        // lowerReturn loads the slot into the return registers instead of the
        // caller having written the slot's address in.
        //
        // The cost is real and accepted: a return constructs into this local
        // rather than straight into the caller's storage, so NRVO stops eliding
        // the copy for these types. That is what every SysV
        // compiler does for a register-returned aggregate -- the value has to
        // pass through registers, so there is no caller storage to construct
        // into in the first place.
        // A PLAIN slot, deliberately not allocOwnedSlot.
        //
        // An owned slot emits a STACK_ALLOC, so drop elaboration destroys its
        // contents at scope exit -- which here is the value being RETURNED.
        // Ownership passes to the caller, exactly as when the caller supplies
        // this storage through a hidden pointer; the callee is only staging it.
        // Getting this wrong is silent rather than fatal: every `string` would
        // come back empty, its buffer freed on the way out, while integer
        // returns keep passing.
        int32_t retSlot = allocSlotFor(func->returnType);
        func->aggRetSlotVReg = allocGprWord();     // frame address of the slot
        emitFrameAddr(func->aggRetSlotVReg, retSlot);
    } else if (func->returnType && func->returnType->returnByAddress()) {
        func->hiddenRetPtrVReg = allocGprWord();   // sret destination address
    }
}

EnvironmentLayout IRGen::paramEnvLayout(const std::vector<ISymbol>& paramNames,
                                        TypeInfo::ConstPointer fnType) {
    CaptureInfo params;
    for (size_t i = 0; i < paramNames.size(); ++i) {
        params.names.push_back(paramNames[i]);
        params.types.push_back(fnType->fields.types[i + 1]);  // [0] is the return type
    }
    EnvironmentLayout layout = EnvironmentBuilder::build(params);
    // Arguments are MOVED in, never copied: the destructors stay (the env drop runs them).
    layout.copyCtors.assign(layout.size(), nullptr);
    return layout;
}

void IRGen::beginEnvBody(Function* func, const EnvironmentLayout& envLayout, const Node* writer) {
    beginFunctionBody(func);
    pushScope();
    setupParams(func->params);
    // The env register that setupParams allocated for param[0] (__env).
    emitEnvLoadVars(func->paramVirtRegs[0], envLayout, writer);
}

// Load captured variables from an environment buffer into local scope.
// Declares each variable: a load from its slot, or the slot's address.
void IRGen::emitEnvLoadVars(VReg envReg, const EnvironmentLayout& envLayout, const Node* writer) {
    for (size_t i = 0; i < envLayout.size(); ++i) {
        TypeInfo::ConstPointer varType = envLayout.types[i];
        int32_t offset = static_cast<int32_t>(envLayout.offsets[i]);
        // An address-carried variable IS its env slot: bind its ADDRESS, borrowed (the
        // env owns the copy and frees it). isAddressCarried, not `size > 8`: loaded as a
        // value, an 8-byte `u8<8>` would come back as its CONTENTS and indexing it would
        // read through 0x3938373635343332.
        if (varType->isAddressCarried()) {
            declareVar(envLayout.names[i],
                       VarInfo(Home::ofRegister(emitAddrAt(envReg, offset), varType, true),
                               Drop::Never, Own::Borrowed, varType));
            continue;
        }
        // An OWNING register-carried slot (an `int[]`: one pointer) is bound the way an
        // owning by-pointer parameter is: the register holds the slot's ADDRESS, borrowed.
        // The env stays the single owner, a use that would move out copies (as `return a`
        // of such a parameter does), and a mutation lands in the env. Loading the handle
        // into a register would make `return c` hand out the env's own buffer, and a
        // closure returning a captured int[] would double-free.
        // A plain capture a closure's body writes is bound the same way, to its slot: the
        // closure's copy is the env's, and a write a call makes is there at the next call.
        // One only read is loaded below, so its reads stay in a register.
        if (types_.needsCleanup(varType) || (writer && writer->writesParam(envLayout.names[i], false, types_))) {
            declareVar(envLayout.names[i],
                       VarInfo(Home::ofRegister(emitAddrAt(envReg, offset), varType, true),
                               Drop::Never, Own::Borrowed, varType));
            continue;
        }
        // A register-carried value with nothing to clean up is loaded from its slot at the
        // type's width, class and signedness, as any load of such a value is (a struct of
        // 3, 5, 6 or 7 bytes in chunks, zero-extended).
        VReg valueReg;
        if (types_.isFloatingPoint(varType)) {
            valueReg = emitScalarLoadTyped(varType, envReg, offset);
        } else {
            valueReg = allocGprFor(varType);
            emitLoad(valueReg, envReg, offset, static_cast<uint8_t>(varType->size),
                     types_.isSigned(varType));
        }

        // The body's own copy of a value with nothing to clean up.
        declareVar(envLayout.names[i],
                   VarInfo(Home::ofRegister(valueReg, varType, false), Drop::AtScopeEnd,
                           Own::Owned, varType));
    }
}

// Allocate an environment buffer and store captured values into it.
// Returns the env pointer register. If envLayout is empty, returns a null pointer reg.
VReg IRGen::emitEnvAllocStore(const EnvironmentLayout& envLayout,
                              const VRegArgs& valueRegs) {
    VReg envPtrReg;
    if (!envLayout.empty()) {
        int64_t envTotalSize = static_cast<int64_t>(envLayout.totalSize);

        VReg sizeReg = allocGprFor(types_.builtins().t_size_t);
        emit(Instr::mov_ri(sizeReg, envTotalSize));

        envPtrReg = allocGprWord();   // heap address of the env buffer
        VRegArgs allocArgs = {sizeReg};
        std::vector<TypeInfo::ConstPointer> allocArgTypes = {types_.builtins().t_size_t};
        emit(Instr::call(callables_.builtins().env_alloc, allocArgs, std::move(allocArgTypes),
                         envPtrReg, false, currentScopeId(), nullptr));
        freeGpr(sizeReg);

        for (size_t i = 0; i < envLayout.size(); ++i) {
            VReg valReg = valueRegs[i];
            int32_t offset = static_cast<int32_t>(envLayout.offsets[i]);
            TypeInfo::ConstPointer slotType = envLayout.types[i];
            int64_t varSize = static_cast<int64_t>(slotType->size);
            const CallableInfo* copyCtor = envLayout.copyCtors[i];

            if (copyCtor) {
                // Owning capture: call the type's copy ctor to deep-
                // clone the source into env[offset]. genClosure already
                // materialized a source address in valReg.
                VReg destAddr = emitAddrAt(envPtrReg, offset);
                auto* ptrType = types_.registerPointer(slotType);
                emitCtorToAddr(destAddr, copyCtor, {valReg}, {ptrType}, slotType);
                freeGpr(destAddr);
                freeGpr(valReg);
                continue;
            }
            if (envLayout.destructors[i]) {
                // Owning slot with no copy ctor in the LAYOUT: MOVED in (a coroutine
                // function's parameter; a capture never gets here, the checker rejects
                // a non-copyable capture). valReg is the source's address; the source
                // is left empty, so the env is its one owner.
                VReg destAddr = emitAddrAt(envPtrReg, offset);
                emitMoveValue(destAddr, valReg, slotType);
                freeGpr(destAddr);
                freeGpr(valReg);
                continue;
            }

            // Plain capture: its bytes into the slot. envValueWord hands over the bits of a
            // value of 8 bytes or fewer, and the address to copy from only above that.
            if (varSize > 8) {
                VReg destAddr = emitAddrAt(envPtrReg, offset);
                emitMemcpy(destAddr, valReg, static_cast<size_t>(varSize));
                freeGpr(destAddr);
            } else {
                emitStore(envPtrReg, offset, valReg, static_cast<uint8_t>(varSize));
            }
            freeGpr(valReg);
        }
    } else {
        envPtrReg = allocGprWord();   // null env pointer
        emit(Instr::mov_ri(envPtrReg, 0));
    }
    return envPtrReg;
}

IRGen::VarInfo* IRGen::lookupVar(ISymbol name) {
    PROFILE("IRGen::lookupVar");
    return lookupVarIn(name, visibleScopeCount_);
}

IRGen::VarInfo* IRGen::lookupVarIn(ISymbol name, size_t visibleCount) {
    // Search from innermost VISIBLE scope to outermost
    const size_t visible = std::min(visibleCount, scopes_.size());
    for (auto it = scopes_.rend() - static_cast<std::ptrdiff_t>(visible); it != scopes_.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) {
            if (kVarscopeDebug) {
                fprintf(stderr, "[VAR] lookup '%s' -> kind=%d reg=%d slot=%d type=%s\n",
                        name.c_str(), static_cast<int>(found->second.home.kind),
                        static_cast<int>(found->second.home.reg.num()), found->second.home.slot,
                        found->second.type ? found->second.type->name.c_str() : "null");
            }
            return &found->second;
        }
    }
    if (kVarscopeDebug) {
        fprintf(stderr, "[VAR] lookup '%s' -> NOT FOUND\n", name.c_str());
    }
    return nullptr;
}

void IRGen::declareVar(ISymbol name, VarInfo info) {
    // NOT an assert. This is compiled out in Release, where scopes_.back() on
    // an empty vector is undefined behaviour -- it crashes inside the map's
    // _Try_emplace with no diagnostic at all. A synthesized function that
    // generates user code without an open scope is a compiler bug, and it
    // should say so.
    if (scopes_.empty()) {
        throw std::runtime_error(
            std::string("IRGen: cannot declare local '") + name.c_str() +
            "' -- no scope is open. A synthesized function generated user code "
            "without calling pushScope() first.");
    }
    if (kVarscopeDebug) {
        fprintf(stderr, "[VAR] declare '%s' kind=%d reg=%d slot=%d type=%s\n",
                name.c_str(), static_cast<int>(info.home.kind), static_cast<int>(info.home.reg.num()),
                info.home.slot, info.type ? info.type->name.c_str() : "null");
    }
    scopes_.back().insert_or_assign(name, info);
    // The drop scope it lives in holds a variable now (condScopeOwnsAnything): a block
    // expression's names are its own, but its locals are the enclosing scope's.
    if (!scopeIdStack_.empty()) scopesWithLocals_.insert(scopeIdStack_.back());
}

VReg IRGen::readValue(const VarInfo& info) {
    switch (info.home.kind) {
    case HomeKind::RegValue:
        // In the pure virtual register model, minting never reuses a register,
        // so there's no need to mark this one as "in use"
        return info.home.reg;
    case HomeKind::RegAddress:
        // An address-carried value IS its address.
        if (info.type->isAddressCarried()) return info.home.reg;
        // A register-carried referent is loaded through the pointer.
        return emitScalarLoadTyped(info.type, info.home.reg, 0);
    case HomeKind::SlotAddress: {
        // The slot holds the address of the caller's variable: load the pointer,
        // then the value through it.
        VReg ptrReg = allocGprWord();
        emitLoad(ptrReg, physGpr(x64::RBP), info.home.slot, 8, false);
        if (info.type->isAddressCarried()) return ptrReg;
        if (types_.isFloatingPoint(info.type)) {
            VReg xd = allocXmmFor(info.type);
            if (isDoubleType(info.type)) {
                emit(Instr::movsd_rm(xd, ptrReg, 0));
            } else {
                emit(Instr::movss_rm(xd, ptrReg, 0));
            }
            freeGpr(ptrReg);
            return xd;
        }
        VReg rd = allocGprFor(info.type);
        uint8_t size = static_cast<uint8_t>(std::min(info.type->size, static_cast<size_t>(8)));
        emitLoad(rd, ptrReg, 0, size, types_.isSigned(info.type));
        freeGpr(ptrReg);
        return rd;
    }
    case HomeKind::SlotValue: {
        if (types_.isFloatingPoint(info.type)) {
            VReg xd = allocXmmFor(info.type);
            emitFrameLoadFp(xd, info.home.slot, isDoubleType(info.type));
            return xd;
        }
        VReg rd = allocGprFor(info.type);
        uint8_t size = static_cast<uint8_t>(std::min(info.type->size, static_cast<size_t>(8)));
        emitLoad(rd, physGpr(x64::RBP), info.home.slot, size, types_.isSigned(info.type));
        return rd;
    }
    case HomeKind::InlineBuffer: {
        // The storage is the value: its address, per ABI (pass by pointer).
        VReg rd = allocGprWord();
        emitFrameAddr(rd, info.home.slot);
        return rd;
    }
    case HomeKind::Global:
        // A load, an address-carried global's address, or a folded const's immediate.
        return emitLoadGlobal(info.home.global);
    }
    throw std::logic_error("IRGen::readValue: unhandled HomeKind");
}

void IRGen::writeValue(const VarInfo& info, VReg value) {
    const HomeKind kind = info.home.kind;
    if (kind == HomeKind::RegValue) {
        // The variable's own register, updated in place (readValue handed it out, as
        // for `++x`): already its value.
        if (value == info.home.reg) return;
        if (types_.isFloatingPoint(info.type)) {
            if (isDoubleType(info.type)) {
                emit(Instr::movsd_rr(info.home.reg, value));
            } else {
                emit(Instr::movss_rr(info.home.reg, value));
            }
            freeXmm(value);
        } else {
            emit(Instr::mov_rr(info.home.reg, value));
            freeGpr(value);
        }
        return;
    }
    switch (kind) {
    case HomeKind::RegAddress:
        // The register holds the ADDRESS of the variable's storage -- a
        // by-reference parameter, whose mutations reach the caller (reference
        // ch06, "Pass by Reference"), an NRVO alias, or a closure's env-loaded
        // variable (address-carried, not flagged a pointer parameter: the register
        // store would rebind it to the source's storage and leak the assigned
        // value) -- at ANY size, so the value goes THROUGH it. Bounding this by
        // `size > 8` would send an 8-byte owning parameter (`int[]`, `int[]<1>`) to
        // the register arm, which overwrites the address with the value: the
        // parameter then reads its handle as an address, and the caller never sees
        // the assignment.
        // The referent's type: a `T&&` stores T's width, not the reference's.
        storeThroughPtr(info.home.reg, value, info.type->unwrap());
        return;
    case HomeKind::SlotAddress: {
        // A slot holding the storage's ADDRESS (an inlined by-reference parameter
        // bound to a caller's stack-homed pointer): through it, never over it.
        VReg ptr = allocGprWord();
        emitStackVarDataAddr(ptr, info);
        storeThroughPtr(ptr, value, info.type->unwrap());
        freeGpr(ptr);
        return;
    }
    case HomeKind::SlotValue:
        if (types_.isFloatingPoint(info.type)) {
            emitFrameStoreFp(info.home.slot, value, isDoubleType(info.type));
            freeXmm(value);
        } else {
            // Never a `T&&`: a parameter holding one is a pointer param in a
            // register (the arm above), and no local is declared one.
            emitStore(physGpr(x64::RBP), info.home.slot, value, static_cast<uint8_t>(info.type->size));
            freeGpr(value);
        }
        return;
    case HomeKind::InlineBuffer: {
        // Address-carried (a buffer of any size, or over 8 bytes): `value` is the
        // source's address, memcpy into the slot.
        VReg destReg = allocGprWord();
        emitFrameAddr(destReg, info.home.slot);
        emitMemcpy(destReg, value, info.type->size);
        freeGpr(destReg);
        freeGpr(value);
        return;
    }
    case HomeKind::Global: {
        // A const global is refused by the assignment; nothing else writes one.
        VReg addr = emitGlobalAddr(*info.home.global);
        storeThroughPtr(addr, value, info.type);
        freeGpr(addr);
        return;
    }
    case HomeKind::RegValue:
        break;
    }
    throw std::logic_error("IRGen::writeValue: unhandled HomeKind");
}

int32_t IRGen::homeSlot(const VarInfo& info) const {
    const HomeKind kind = info.home.kind;
    return (kind == HomeKind::SlotValue || kind == HomeKind::InlineBuffer)
               ? info.home.slot : kNoStackSlot;
}

bool IRGen::ownsItsStorage(const VarInfo& info) const {
    return info.own == Own::Owned && info.drop == Drop::AtScopeEnd && !info.home.holdsAddress();
}

VReg IRGen::storageAddress(const VarInfo& info) {
    switch (info.home.kind) {
    case HomeKind::RegAddress:
        // A pointer parameter, or any address-carried value (which a register can
        // only ever hold by its address).
        return info.home.reg;
    case HomeKind::SlotAddress:
    case HomeKind::SlotValue:
    case HomeKind::InlineBuffer: {
        // The slot may hold the ADDRESS (a pointer parameter) rather than the value.
        VReg addr = allocGprWord();
        emitStackVarDataAddr(addr, info);
        return addr;
    }
    case HomeKind::Global:
        return emitGlobalAddr(*info.home.global);
    case HomeKind::RegValue:
        return NO_REG;
    }
    throw std::logic_error("IRGen::storageAddress: unhandled HomeKind");
}

VReg IRGen::addressForRead(const VarInfo& info) {
    VReg addr = storageAddress(info);
    if (addr != NO_REG) return addr;
    // A value in a register: read it through a temporary copy.
    const int32_t tempOffset = spillToSlot(info.home.reg, info.type, static_cast<int32_t>(info.type->alignment));
    VReg tmpAddr = allocGprWord();
    emitFrameAddr(tmpAddr, tempOffset);
    return tmpAddr;
}

VReg IRGen::addressOf(VarInfo& info) {
    const HomeKind kind = info.home.kind;
    // Pointer-param variable: register already holds address of data
    // (e.g., from hidden return pointer or large param pass).
    // Return directly — spilling would create double indirection.
    if (kind == HomeKind::RegAddress) return info.home.reg;
    if (kind == HomeKind::Global) return emitGlobalAddr(*info.home.global);
    // A BORROWED register value has no address of its own to give, and spilling it
    // would detach the borrow from its owner. Unreachable by construction (a copyable
    // owning local is slot-homed, an owning parameter is a pointer parameter, and a
    // non-copyable handle cannot be passed by value).
    if (kind == HomeKind::RegValue && info.drop == Drop::Never)
        throw std::logic_error(std::string("IRGen::addressOf: a borrowed binding of type '") +
                               info.type->name.c_str() + "' holds its value in a register");

    if (kind == HomeKind::RegValue) {
        // Variable is in a register - spill to stack to get address
        size_t varSize = info.type ? info.type->size : 8;
        size_t varAlign = info.type ? info.type->alignment : 8;
        int32_t spillOffset = 0;

        // Store register value to stack
        if (types_.isFloatingPoint(info.type)) {
            spillOffset = allocStack(static_cast<int32_t>(varSize), static_cast<int32_t>(varAlign));
            emitFrameStoreFp(spillOffset, info.home.reg, isDoubleType(info.type));
            freeXmm(info.home.reg);
        } else if (info.type) {
            spillOffset = spillToSlot(info.home.reg, info.type, static_cast<int32_t>(varAlign));
            freeGpr(info.home.reg);
        } else {
            spillOffset = allocStack(8, 8);
            emitStore(physGpr(x64::RBP), spillOffset, info.home.reg, 8);
            freeGpr(info.home.reg);
        }

        // The variable now lives in the slot: rebind THIS record (the binding's own).
        info.home = Home::ofSlot(spillOffset, info.type, /*holdsAddress=*/false);
    }

    // Variable is on stack - compute address
    VReg addrReg = allocGprWord();   // address
    emitStackVarDataAddr(addrReg, info);
    return addrReg;
}

void IRGen::homeAddressedParam(ISymbol name) {
    VarInfo* vi = lookupVar(name);
    if (!vi || vi->home.kind != HomeKind::RegValue || vi->drop == Drop::Never) return;
    freeGpr(addressOf(*vi));
}

// Every body's pre-pass, before its statements: the bindings whose address it takes
// (scanForByRefVars), and of those already bound (parameters, a closure's captures) the ones
// homed in registers moved to slots now, at entry. A register home is spilled to a slot only at
// the &-site, so a read on a path that bypasses the site reads the slot unwritten
// (`i64 n = v; if (n <= 0) poke(&n); *out = n;` in a closure read 0xCCCC...). Locals the scan
// found are slot-homed at their declarations.
void IRGen::prescanBody(const Node& body, const std::vector<ISymbol>& bound) {
    scanForByRefVars(body);
    for (ISymbol name : bound) {
        if (varsNeedingStack_.count(name)) homeAddressedParam(name);
    }
}

// ============================================================================
// Global Variables
// ============================================================================

IRGen::GlobalsMap::mapped_type* IRGen::lookupGlobal(ISymbol name) {
    auto it = globals_.find(name);
    if (it != globals_.end()) {
        return &it->second;
    }
    return nullptr;
}

IRGen::GlobalInfo* IRGen::lookupGlobal(ISymbol name, ISymbol module) {
    auto it = globals_.find(name);
    if (it == globals_.end()) return nullptr;
    auto inner = it->second.find(module);
    if (inner == it->second.end()) return nullptr;
    return &inner->second;
}

void IRGen::declareGlobal(ISymbol name, ISymbol module, GlobalInfo info) {
    info.module = module;   // owning identity, carried onto GLOBAL_ADDR
    // Stamped here rather than at each construction site so no caller can
    // forget it. A lazily-constructed threadlocal needs its own name to reach
    // `__tls_init_<name>`, and otherwise the map key is the only place it exists.
    info.name = name;
    globals_[name][module] = info;
}

IRGen::VarLookup IRGen::lookupVarOrGlobal(ISymbol name) {
    PROFILE("IRGen::lookupVarOrGlobal");
    VarLookup result;
    result.local = lookupVar(name);
    if (!result.local) {
        auto* candidates = lookupGlobal(name);
        if (candidates) {
            // THE MODULE BEING COMPILED WINS, and it is not a tie-break -- it is the only
            // reading of the source that can be right. A name written inside a module's own
            // body refers to what is visible THERE, and another module's global is not: a
            // non-exported global is private, so two modules each holding `_root` are two
            // variables, not an ambiguity.
            //
            // Resolving by the CONSUMER's import set instead, any two modules with a
            // same-named internal global would break every program importing both.
            //
            // Checked before the count, so the owning module's global is preferred even when it
            // is the ONLY candidate; falling through would change nothing in that case but
            // would leave the ordering dependent on how many others happened to exist.
            //
            // THE INLINE OWNER IS ASKED FIRST, and that is the case this exists for: inside an
            // expanded body the name was written in ANOTHER module, and `moduleName_` is the
            // consumer's. Outside one the field is unset and this reduces to "the module being
            // compiled wins", which is the same rule stated for the ordinary case -- a script
            // included: its globals are keyed by the empty module, and its own `INF` is not
            // ambiguous with an imported module's private one.
            //
            // THE COMPILE'S OWN GLOBALS ARE DECLARED UNOWNED (genGlobalVarDecl keys them by the
            // empty module), a module's as much as a script's, so outside an inline expansion
            // the empty key is the module being compiled too: without it a module importing
            // another whose private global shares a name found two candidates and failed.
            // A SPECIALIZATION'S BODY IS ITS TEMPLATE MODULE'S SOURCE as much as an inline's is
            // its owner's (bodyModule_), and resolves the same way.
            const ISymbol owner = inlineOwnerModule_ ? *inlineOwnerModule_
                                : !bodyModule_.empty() ? bodyModule_
                                                       : moduleName_;
            const bool foreignBody = !ownsGlobalsOf(owner);
            auto own = candidates->find(owner);
            if (own == candidates->end() && !foreignBody) own = candidates->find(ISymbol());
            if (own != candidates->end()) {
                bindGlobal(result, own->second);
                return result;
            }
            // IN A BODY ANOTHER MODULE WROTE, ITS IMPORTS COME BEFORE THE COMPILE'S OWN GLOBALS:
            // a program's `const i64 K` beside an import's `K` the body reads is no ambiguity.
            // The compile's own are candidates only where no import has the name (`@json`'s
            // generated key tables, read by the readers it generates beside them).
            // TypeChecker::bindingScope, which checked the body, chose the same way.
            std::vector<GlobalInfo*> seen;
            std::vector<GlobalInfo*> compiles;
            for (auto& [mod, info] : *candidates) {
                if (foreignBody && ownsGlobalsOf(mod)) compiles.push_back(&info);
                else seen.push_back(&info);
            }
            if (seen.empty()) seen = std::move(compiles);
            if (seen.size() == 1) {
                bindGlobal(result, *seen.front());
            } else if (seen.size() > 1) {
                std::string msg = "Ambiguous unqualified global '" + std::string(name.c_str()) + "', defined in modules: ";
                bool first = true;
                for (const GlobalInfo* info : seen) {
                    if (!first) msg += ", ";
                    first = false;
                    msg += info->module.empty() ? "(local)" : std::string(info->module.c_str());
                }
                throw std::runtime_error(msg);
            }
        }
    }
    return result;
}

// One message for the six sites that need it.
IRGen::VarLookup IRGen::requireVarOrGlobal(ISymbol name) {
    VarLookup lookup = lookupVarOrGlobal(name);
    if (!lookup.found()) {
        throw std::runtime_error(
            std::string("IRGen: unresolved variable '") + name.c_str() + "' in function '" +
            (currentFunc_ ? std::string(currentFunc_->name.c_str()) : std::string("<top-level>")) +
            "' -- not a local, parameter, capture, or global (inside a closure, a name colliding "
            "with a function may have been dropped from capture).");
    }
    return lookup;
}

IRGen::VarLookup IRGen::lookupVarOrGlobal(ISymbol name, ISymbol module) {
    VarLookup result;
    if (GlobalInfo* g = lookupGlobal(name, module)) bindGlobal(result, *g);
    return result;
}

void IRGen::bindGlobal(VarLookup& lookup, GlobalInfo& global) {
    lookup.global = &global;
    lookup.globalBinding.emplace(Home::ofGlobal(global), Drop::Never, Own::Borrowed, global.type);
}

// Call `__tls_init_<name>(slot)` for a lazily-constructed threadlocal.
// Resolved by (name, signature, module) out of the callable registry -- the
// synthesizer named it from the same three facts, so there is nothing to
// search for. A miss is a hard error rather than a silent skip: the guard has
// already been set by the caller, so skipping the call would mark the variable
// constructed while leaving it zero.
void IRGen::emitTlsInitCall(const GlobalInfo& gi, VReg slotAddr) {
    ISymbol fnName = ISymbol::intern(std::string("__tls_init_") + gi.name.c_str());
    TypeInfo::ConstPointer bytePtr = types_.builtins().t_byte_ptr;
    // get(rawName, moduleName_) -- the SAME key the layout-time registration
    // used and the same one finalizeFunction links the body under. Not
    // findExactMatch on a signature, and not globalOwner(gi.module): the
    // latter maps a script's empty module to the NO_MODULE sentinel, which is
    // a different key and would produce a second, bodyless callable.
    (void)bytePtr;
    CallableInfo* ci = callables_.get(fnName, moduleName_);
    if (!ci) {
        throw std::runtime_error(
            std::string("emitTlsInitCall: no '") + fnName.c_str()
            + "' for a threadlocal that was laid out with a guard slot -- the "
              "initializer synthesizer and the access site disagree about which "
              "variables are lazily constructed. referencing function='"
            + (currentFunc_ ? currentFunc_->name.c_str() : "<none>")
            + "' module='" + (moduleName_.empty() ? "(script)" : moduleName_.c_str())
            + "' owner='" + globalOwner(gi.module).c_str() + "'");
    }
    emitVoidCall(ci, {slotAddr}, {bytePtr}, currentScopeId());
}

VReg IRGen::emitGlobalAddr(const GlobalInfo& gi) {
    // `offset` is already MODULE-LOCAL -- own globals are laid out in this
    // module's own 0-based segment (importDepGlobals does not prepend deps into ir_->globals), and dep
    // globals are registered at their dep-local offsets. So emit the disp verbatim; there is NO boundary
    // to subtract. The resolver (lower_addr_sentinel) adds base[globalModule] -- the module's segment
    // base assigned at buffer assembly -- so a serialized body's disp is reorder-invariant.
    VReg addrReg = allocGprWord();
    if (gi.isThreadlocal && comptimeEval_) {
        // Reading a threadlocal from comptime code is a compile error, not a
        // value. Comptime has no runtime threads to have an instance ON, and a
        // comptime-mutated one could not carry to runtime anyway -- comptime
        // produces constants and code, not runtime state. (A threadlocal's own
        // INITIALIZER is still comptime-evaluated normally; what is rejected is
        // other comptime code READING the variable.)
        //
        // This guard does not fire for `#run { tl }`: that case fails the
        // compile earlier, because a threadlocal is not declared into the
        // comptime IRGen's global map at all (exit 1, no diagnostic). This makes
        // the rejection correct on purpose, not by accident of resolution order,
        // if a threadlocal ever becomes resolvable from comptime. Printed as well
        // as thrown so it cannot become another silent exit code.
        const std::string msg =
            "threadlocal global cannot be read at compile time: it names "
            "per-thread runtime state, and comptime has no threads to read it "
            "from. Use a plain global for a value comptime must see.";
        std::fprintf(stderr, "error: %s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
    if (gi.isThreadlocal) {
        // Identical module-local scheme against the per-thread block. Emitted
        // fresh at EVERY reference on purpose: TLS_ADDR is impure precisely so
        // no pass caches it across a call, because a fiber that yields can
        // resume on a different worker and the block address changes with it.
        emit(Instr::tls_addr(addrReg, gi.offset, globalOwner(gi.module)));

        // Lazily-constructed threadlocal: run its initializer on first touch
        // of THIS thread, C++11-style.
        //
        //     if (guard == 0) { guard = 1; __tls_init_<name>(slot); }
        //
        // The guard lives in the per-thread block beside the value, so it is
        // per variable AND per thread, and calloc already gives every thread
        // the "not yet constructed" state. Set BEFORE the call, so an
        // initializer that reaches its own variable recurses no further than
        // reading the partially-built value -- the same guarantee C++ gives,
        // and strictly better than a stack overflow.
        if (gi.tlsGuardOffset >= 0) {
            VReg guardAddr = allocGprWord();   // TLS block address
            emit(Instr::tls_addr(guardAddr, gi.tlsGuardOffset, globalOwner(gi.module)));
            // The guard is one byte, loaded zero-extended, so the register holds
            // a raw bit pattern with nothing above it to extend -- a word, not a
            // typed value (there is no Phorm type for a construction guard).
            VReg guardVal = allocGprWord();
            emitLoad(guardVal, guardAddr, 0, 1, /*isSigned=*/false);

            BasicBlock* initBlk = createBlock(ISYM("tlsinit"));
            BasicBlock* doneBlk = createBlock(ISYM("tlsinit.done"));
            emit(Instr::cmp_ri(guardVal, 0));
            emit(Instr::je(initBlk));
            emit(Instr::jmp(doneBlk));
            addSuccessor(currentBlock_, initBlk);
            addSuccessor(currentBlock_, doneBlk);
            freeGpr(guardVal);

            setCurrentBlock(initBlk);
            VReg one = allocGprWord();
            emit(Instr::mov_ri(one, 1));
            emitStore(guardAddr, 0, one, 1);
            freeGpr(one);
            emitTlsInitCall(gi, addrReg);
            emit(Instr::jmp(doneBlk));
            addSuccessor(currentBlock_, doneBlk);

            setCurrentBlock(doneBlk);
            freeGpr(guardAddr);
            // The address was materialized in the predecessor block; re-issue
            // it here so the value is defined on the path that skipped init
            // too, rather than relying on a cross-block register survival that
            // TLS_ADDR's impurity is specifically meant to deny.
            emit(Instr::tls_addr(addrReg, gi.offset, globalOwner(gi.module)));
        }
    } else {
        emit(Instr::global_addr(addrReg, gi.offset, globalOwner(gi.module)));
    }
    return addrReg;
}

ISymbol IRGen::globalOwner(ISymbol module) const {
    // A dep global keeps its dep qualifier; this module's OWN global (empty module) takes moduleName_; a
    // script's own global (empty moduleName_ too) takes the explicit sym::NO_MODULE sentinel.
    //
    // A comptime sandbox has no moduleName_ but knows its unit: a body it builds of the unit's own
    // (buildComptimePrefixFunction: a prefix function a global's initializer calls) names the unit,
    // because that body is published and a CONSUMER's comptime runs it again -- unnamed, it resolved
    // against the consumer's own block. In the sandbox itself the unit is not an import, so the
    // resolver still takes its own block. A script's sandbox has no unit: NO_MODULE as before.
    ISymbol own = moduleName_.empty() ? comptimeUnit_ : moduleName_;
    ISymbol owner = module.empty() ? own : module;
    return owner.empty() ? sym::NO_MODULE : owner;
}

VReg IRGen::emitLoadGlobal(const GlobalInfo* ginfo) {
    // A `const` whose value was statically materialized reads as an IMMEDIATE. Without
    // this, `const size_t VIEW_LEN = 4096` used as a loop bound costs an address
    // materialization plus a load at every reference, and -- worse than the two
    // instructions -- the trip count stops being a compile-time constant, so the
    // unroller keeps a remainder loop that 4096 % 4 == 0 makes dead. See GlobalInfo's
    // `hasConstValue`, which is set only when `tryStaticInit` succeeded.
    static const bool foldConstGlobals = kFoldConstGlobal.asBool();
    if (foldConstGlobals && ginfo->hasConstValue && !ginfo->isThreadlocal)
        return emitScalarConst(ginfo->type, ginfo->constValue);
    VReg addrReg = emitGlobalAddr(*ginfo);

    // An address-carried global (over 8 bytes, or a buffer of any size) is its address.
    if (ginfo->type->isAddressCarried()) {
        return addrReg;
    }

    // A const read here is of memory nothing in this function writes (readsUnwrittenConst):
    // a const whose initializer __phorm_init runs, read beside a loop's stores.
    static const bool constUnwritten = kConstGlobalsUnwritten.asBool();
    const bool unwritten = constUnwritten && readsUnwrittenConst(*ginfo);
    const size_t from = currentBlock_->instructions.size();

    // For floating-point types, load into XMM register
    if (types_.isFloatingPoint(ginfo->type)) {
        VReg xd = emitScalarLoadTyped(ginfo->type, addrReg, 0);
        freeGpr(addrReg);
        if (unwritten) markConstReads(from);
        return xd;
    }

    // For integer/pointer primitives, load into GPR. The load below is at the
    // type's width and extends per its signedness -- exactly the class.
    VReg rd = allocGprFor(ginfo->type);
    uint8_t size = static_cast<uint8_t>(std::min(ginfo->type->size, static_cast<size_t>(8)));
    emitLoad(rd, addrReg, 0, size, types_.isSigned(ginfo->type));
    freeGpr(addrReg);
    if (unwritten) markConstReads(from);
    return rd;
}

void IRGen::emitStore(VReg base, int32_t disp, VReg src, uint8_t size,
                      std::source_location loc) {
    // Emit sized store(s) from register to memory. Decomposes odd sizes
    // (3, 5, 6, 7) into multiple power-of-2 stores with SHR between them.
    //
    // The odd-size path SHRs the source to expose successive chunks, which
    // mutates the register. `src` may be a live value the caller reads again
    // later — most notably a small odd-sized struct *parameter* that is
    // re-spilled on every field access (genLValueAddr of a register-resident
    // param). Mutating it there would destroy the param after the first field
    // read, and reading a second field of a by-value struct (e.g. cfg.quote
    // after cfg.delimiter) would return garbage. Shift on a scratch copy so the
    // caller's `src` is never clobbered. Power-of-2 sizes need no shift and
    // store directly from `src`.
    bool needShift = (size != 1 && size != 2 && size != 4 && size != 8);
    VReg work = src;
    if (needShift) {
        // A full-register scratch: it is SHRed to expose successive chunks, so
        // every byte of it is live regardless of the value's own width.
        work = allocGprWord();
        emit(Instr::mov_rr(work, src));
    }
    int remain = size;
    int off = disp;
    while (remain > 0) {
        uint8_t chunk;
        if      (remain >= 8) chunk = 8;
        else if (remain >= 4) chunk = 4;
        else if (remain >= 2) chunk = 2;
        else                  chunk = 1;
        frameChunkStore(base, off, work, chunk, loc);
        remain -= chunk;
        off += chunk;
        // For odd sizes, shift down to expose the next chunk in work's
        // low bits before the subsequent narrower store.
        if (remain > 0 && chunk < 8) {
            emit(Instr::shr_ri(work, work, static_cast<uint8_t>(chunk * 8)));
        }
    }
    if (needShift) freeGpr(work);
}

VReg IRGen::emitScalarLoadTyped(TypeInfo::ConstPointer type, VReg base, int32_t disp) {
    if (types_.isFloatingPoint(type)) {
        VReg xd = allocXmmFor(type);
        // Structural, not pointer identity: `f64` is a distinct interned type
        // from `double`, so `== t_double` would pick MOVSS and load 4 of the 8
        // bytes.
        if (isDoubleType(type)) {
            emit(Instr::movsd_rm(xd, base, disp));
        } else {
            emit(Instr::movss_rm(xd, base, disp));
        }
        tagLastAccess(type);
        return xd;
    }
    VReg rd = allocGprWord();
    emitLoad(rd, base, disp, static_cast<uint8_t>(type->size), /*isSigned=*/false);
    tagLastAccess(type);
    return rd;
}

// The type-based alias class of every byte of a `t`: FP for a float/double, INT for a
// non-byte integer or a pointer, and a struct whose fields all share one class has
// that class (struct-path TBAA's reading of a one-field wrapper like Array<T>). 0 for
// anything else: a byte may view any object, an enum's payload changes type with its
// variant, and a struct mixing classes has no single one.
InstrFlagBits IRGen::tbaaClassOf(TypeInfo::ConstPointer t) {
    if (!t) return 0;
    if (t->isConst() && t->base) t = t->base;
    if (types_.isFloatingPoint(t)) return FLAG_TBAA_FP;
    if (t->isEnum()) return 0;
    if (t->isPointer() || (types_.isIntegral(t) && t->size > 1)) return FLAG_TBAA_INT;
    if (t->isStruct() && !t->fields.types.empty()) {
        const InstrFlagBits first = tbaaClassOf(t->fields.types[0]);
        if (!first) return 0;
        for (auto ft : t->fields.types)
            if (tbaaClassOf(ft) != first) return 0;
        return first;
    }
    return 0;
}

void IRGen::noteBufferElement(VReg addr, TypeInfo::ConstPointer container, size_t elemSize) {
    if (!container || !container->unwrap()->isBuffer() || elemSize == 0) return;
    bufferElemBytes_[addr] = static_cast<uint32_t>(elemSize);
}

// An access through a buffer element's address, wholly inside that element: FLAG_IN_BUFFER.
void IRGen::markInBuffer(Instruction& in) {
    if (bufferElemBytes_.empty() || !hasMemOperand(in.op)) return;
    const MemOperand m = memOperand(in);
    const RegAddr* r = std::get_if<RegAddr>(&m);
    if (!r || r->index != NO_REG) return;
    auto it = bufferElemBytes_.find(r->base);
    if (it == bufferElemBytes_.end()) return;
    if (r->disp >= 0 && static_cast<uint64_t>(r->disp) + in.operandBytes() <= it->second)
        in.setFlag(FLAG_IN_BUFFER);
}

// What is known of the place of the `object` at `base`; null when nothing is.
const IRGen::FieldAddr* IRGen::fieldAround(VReg base, const TypeInfo& object) const {
    const auto it = fieldAddrs_.find(base);
    return it != fieldAddrs_.end() && object.size <= it->second.bytes ? &it->second : nullptr;
}

// The tag of a field of the struct at `base`, below the fields that struct lies in itself. A base
// that is a pointer's value is NO_REG: what it points at is no part of the pointer's place.
uint32_t IRGen::fieldTagAt(VReg base, const TypeInfo& structType, size_t field) const {
    const FieldAddr* around = fieldAround(base, structType);
    if (around && around->arm) return around->tag;
    const char* module = structType.module.empty() ? "" : structType.module.c_str();
    return makeFieldTag(around ? around->tag : 0, module, structType.name.c_str(), field);
}

void IRGen::noteFieldAddr(VReg addr, VReg base, TypeInfo::ConstPointer structType, size_t field) {
    const TypeInfo* s = structType->unwrap();
    const uint32_t tag = fieldTagAt(base, *s, field);
    const FieldAddr* around = fieldAround(base, *s);
    const bool arm = around && around->arm;
    if (tag != 0 || arm) fieldAddrs_[addr] = {tag, static_cast<uint32_t>(s->fields.types[field]->size), arm};
}

// `addr`, an arm of the union at `base` (NO_REG for one behind a pointer).
void IRGen::noteUnionArm(VReg addr, VReg base, TypeInfo::ConstPointer unionType) {
    const TypeInfo* u = unionType->unwrap();
    const FieldAddr* around = fieldAround(base, *u);
    const uint32_t tag = around ? around->tag : 0;
    fieldAddrs_[addr] = {tag, static_cast<uint32_t>(u->size), true};
}

// `addr`, an element of the fixed buffer at `array`: in the field the buffer is in.
void IRGen::noteFieldElement(VReg addr, VReg array, TypeInfo::ConstPointer container, size_t elemSize) {
    if (!container || !container->unwrap()->isBuffer()) return;
    auto it = fieldAddrs_.find(array);
    if (it == fieldAddrs_.end()) return;
    const FieldAddr array_ = it->second;
    fieldAddrs_[addr] = {array_.tag, static_cast<uint32_t>(elemSize), array_.arm};
}

void IRGen::tagFieldAccess(Instruction& in) {
    if (!hasMemOperand(in.op)) return;
    const MemOperand m = memOperand(in);
    const RegAddr* r = std::get_if<RegAddr>(&m);
    if (!r || r->index != NO_REG) return;
    auto it = fieldAddrs_.find(r->base);
    if (it == fieldAddrs_.end()) return;
    if (r->disp >= 0 && static_cast<uint64_t>(r->disp) + in.operandBytes() <= it->second.bytes)
        in.setFieldTag(fieldTagOfWidth(it->second.tag, in.operandBytes()));
}

// The access just emitted reads the whole of a scalar field.
void IRGen::tagLastFieldAccess(VReg base, TypeInfo::ConstPointer structType, size_t field) {
    Instruction& in = currentBlock_->instructions.back();
    if (!isScalarAccessOp(in.op))
        throw std::logic_error("tagLastFieldAccess: not a scalar access: " + renderInstr(in));
    in.setFieldTag(fieldTagOfWidth(fieldTagAt(base, *structType->unwrap(), field), in.operandBytes()));
}

// Tags the access just emitted with `valueType`'s alias class (FLAG_TBAA_*). Opt-in:
// an untagged access aliases everything, so a value with no single class, or one
// moved in more than one access (an odd-sized struct), stays untagged.
void IRGen::tagLastAccess(TypeInfo::ConstPointer valueType) {
    const InstrFlagBits tag = tbaaClassOf(valueType);
    if (!tag) return;
    Instruction& in = currentBlock_->instructions.back();
    if (!isScalarAccessOp(in.op))
        throw std::logic_error(std::string("tagLastAccess: the last instruction is not a scalar "
                               "load or store: ") + opToString(in.op));
    if (in.operandBytes() != valueType->size) return;   // one chunk of a split access
    static const bool traceTbaa = kTraceTbaa.asBool();
    if (untypedAccessDepth_ > 0) {   // a store into an enum payload
        if (traceTbaa) std::fprintf(stderr, "[tbaa]   ^ untagged: enum payload\n");
        return;
    }
    in.setFlag(tag);
    if (traceTbaa)
        std::fprintf(stderr, "[tbaa]   ^ tagged %s (%s)\n",
                     tag == FLAG_TBAA_FP ? "fp" : "int", valueType->name.c_str());
}

void IRGen::emitLoad(VReg rd, VReg base, int32_t disp, uint8_t size, bool isSigned,
                     std::source_location loc) {
    // Emit sized load from memory to register. For power-of-2 sizes, emits a
    // single instruction. For odd sizes, loads multiple chunks and ORs them.
    //
    // A zero-size aggregate (empty struct) has no bytes to load, but emitLoad's
    // contract is that rd is DEFINED on return. Falling through to the default
    // case below emits nothing (the chunk loop's `remain > 0` guard is false at
    // size 0), leaving rd referencing an undefined SSA value -- passing an empty
    // struct by value (e.g. g_has_print(TEmpty{})) would materialize `mov arg, <undef>`,
    // which survives to codegen as an uncolored vreg -> gpr[] out-of-bounds read.
    // The value of an empty aggregate is vacuously zero.
    if (size == 0) {
        emit(Instr::mov_ri(rd, 0));
        return;
    }
    switch (size) {
        case 1:
        case 2:
        case 4:
        case 8:
            frameChunkLoad(rd, base, disp, size, isSigned, loc);
            return;
        default: {
            // Odd sizes (3, 5, 6, 7): only structs have these, never signed.
            if (isSigned) {
                throw std::runtime_error("IRGen::emitLoad: odd-sized signed loads not supported (size=" + std::to_string(size) + ")");
            }
            // Load largest aligned chunk first, then OR in remaining bytes.
            int remain = size;
            int off = disp;
            bool first = true;
            while (remain > 0) {
                int chunk;
                if (remain >= 4) chunk = 4;
                else if (remain >= 2) chunk = 2;
                else chunk = 1;

                if (first) {
                    frameChunkLoad(rd, base, off,
                                   static_cast<uint8_t>(chunk),
                                   /*isSigned=*/false, loc);
                    first = false;
                } else {
                    // SHLed up into the high bytes before the OR, so its live
                    // bits are above the chunk width: a full-register scratch.
                    VReg tmp = allocGprWord();
                    frameChunkLoad(tmp, base, off,
                                   static_cast<uint8_t>(chunk),
                                   /*isSigned=*/false, loc);
                    emit(Instr::shl_ri(tmp, tmp, static_cast<uint8_t>((off - disp) * 8)));
                    emit(Instr::or_rr(rd, rd, tmp));
                    freeGpr(tmp);
                }
                remain -= chunk;
                off += chunk;
            }
            return;
        }
    }
}

// ---- Frame-slot helpers (route every IRGen frame access through a
// symbolic FrameSlotId that FrameFinalize binds late to [RBP+-off] or,
// under frame-pointer omission, [RSP+off]) ----

FrameSlotId IRGen::localFrameSlot(int32_t off) {
    // Locals live at negative RBP-relative offsets. Encode the magnitude
    // as the Local slot index; FrameFinalize reconstructs [RBP - mag]
    // (default) or the RSP-relative position (frameless).
    const int32_t mag = -off;  // off <= 0 -> mag >= 0
    return makeFrameSlot(FrameSlotKind::Local, static_cast<uint32_t>(mag));
}

FrameSlotId IRGen::frameSlotFor(int32_t off, std::source_location loc) {
    // Single selector for a fixed RBP-relative frame access. Negative-disp
    // is an IRGen local -> Local slot. Positive-disp is a caller-provided
    // stack region: the overflow stack-param area (>= STACK_PARAM_BASE)
    // -> StackParam slot (FrameFinalize re-applies the +8K Phase-4 shift),
    // or the [RBP+16..40] register-param home -> ParamHome slot. Both
    // positive cases are rare (closure-capture of a stack/home param), and
    // notePositiveFrameOffset can log the site.
    if (off <= 0) return localFrameSlot(off);
    notePositiveFrameOffset(off, loc);
    if (off >= x64::STACK_PARAM_BASE) {
        const int32_t rel = off - x64::STACK_PARAM_BASE;
        // canonical overflow-arg offset is STACK_PARAM_BASE + 8*ordinal
        return makeFrameSlot(FrameSlotKind::StackParam,
                             static_cast<uint32_t>(rel / 8));
    }
    // [RBP+16..40] register-param home region: index = (off - 16)/8.
    return makeFrameSlot(FrameSlotKind::ParamHome,
                         static_cast<uint32_t>((off - 16) / 8));
}

void IRGen::notePositiveFrameOffset(int32_t off, std::source_location loc) {
    // Validation trace: a positive-disp RBP access (a stack-param / homespace
    // slot) flowed through frameSlotFor and was routed to a StackParam /
    // ParamHome slot. These are rare (closure-capture of a stack/home param);
    // log the originating IRGen site so the classification can be checked.
    // Dedup by site to avoid per-emission spam. Gated behind
    // PHORM_FRAMESLOT_VERIFY so normal compiles stay quiet.
    static const bool trace = kFrameslotVerify.asBool();
    if (!trace) return;
    static thread_local std::unordered_set<std::string> seen;   // per-thread: concurrent front-ends
    std::string key = std::string(loc.file_name()) + ":" + std::to_string(loc.line());
    if (seen.insert(key).second) {
        fprintf(stderr, "[FRAMESLOT-POS] %s off=%d\n", key.c_str(), off);
    }
}

void IRGen::frameChunkStore(VReg base, int32_t off, VReg src, uint8_t chunk,
                            std::source_location loc) {
    if (base == physGpr(x64::RBP)) {
emit(Instr::mov_mr_slot(frameSlotFor(off, loc), src, chunk));
        return;
    }
    emit(Instr::mov_mr(base, off, src, chunk));
}

void IRGen::frameChunkLoad(VReg rd, VReg base, int32_t off, uint8_t chunk,
                           bool isSigned, std::source_location loc) {
    if (base == physGpr(x64::RBP)) {
emit(Instr::load_rm_slot(rd, frameSlotFor(off, loc), chunk, isSigned));
        return;
    }
    emit(Instr::load_rm(rd, base, off, chunk, isSigned));
}

// Address-of-frame-slot: replaces `emit(Instr::lea_r(rd, x64::RBP, off))`.
void IRGen::emitFrameAddr(VReg rd, int32_t off, std::source_location loc) {
    emit(Instr::lea_r_slot(rd, frameSlotFor(off, loc)));
}

// Address of a stack-homed variable's DATA. The whole content is the
// `isPointerParam` case: that flag means the HOME HOLDS THE ADDRESS, so the data's
// address must be LOADED out of the slot. Taking the slot's address instead yields
// one indirection too many -- a T** where the consumer reads a T*.
//
// Shared so every caller (genLValueAddr, the enum member-access path) handles the
// pointer case. A container for-each loop variable is precisely a stack-homed
// pointer -- the desugar binds the cursor as `T*` and a loop-carried one lives in a
// slot -- so a bare `emitFrameAddr` makes `k.tag` inside an inlined callee read
// byte 0 OF THE CURSOR, and an enum with an OWNING payload passed by value reports
// the wrong variant, silently (a POD payload, an indexed copy and `.tag` read
// directly on the loop variable are all unaffected).
void IRGen::emitStackVarDataAddr(VReg rd, const VarInfo& info) {
    if (info.home.kind == HomeKind::SlotAddress) {
        // `x64::RBP` here is the frame-slot SENTINEL, not a hardcoded base:
        // frameChunkLoad turns a RBP base into load_rm_slot(frameSlotFor(off)),
        // so this is correct framed and frameless alike.
        emitLoad(rd, physGpr(x64::RBP), info.home.slot, 8, /*isSigned=*/false);
    } else if (info.home.kind == HomeKind::SlotValue ||
               info.home.kind == HomeKind::InlineBuffer) {
        emitFrameAddr(rd, info.home.slot);
    } else {
        throw std::logic_error("IRGen::emitStackVarDataAddr: the binding has no frame slot");
    }
}

// Float frame load/store: replaces the direct movsd/movss(... RBP ...) sites.
void IRGen::emitFrameLoadFp(VReg xd, int32_t off, bool isDouble,
                            std::source_location loc) {
    FrameSlotId s = frameSlotFor(off, loc);
    emit(isDouble ? Instr::movsd_rm_slot(xd, s) : Instr::movss_rm_slot(xd, s));
}

void IRGen::emitFrameStoreFp(int32_t off, VReg xs, bool isDouble,
                             std::source_location loc) {
    FrameSlotId s = frameSlotFor(off, loc);
    emit(isDouble ? Instr::movsd_mr_slot(s, xs) : Instr::movss_mr_slot(s, xs));
}

// Load an enum payload into a register of the right CLASS for its type.
//
// The class is the whole point. A float payload in a GPR is not a slow float, it
// is the wrong VALUE: every later use of that variable reinterprets the bit
// pattern as an integer and converts it, so `Length::Em(0.5f)` would come back as
// 1056964608.0 -- which is 0x3F000000, the bits of 0.5f, read as an int and
// converted to float. Shared between the member-access path and the switch-case
// binding path because it is one rule.
bool IRGen::enumPayloadIsAddress(TypeInfo::ConstPointer payloadType) {
    return payloadType->isAddressCarried();
}

void IRGen::emitVariantTagCheck(VReg enumAddr, TypeInfo::ConstPointer enumType, size_t tagSize,
                                int expectedTag) {
    VReg actualTagReg = allocGprFor(enumType->tagType());
    emitLoad(actualTagReg, enumAddr, 0, static_cast<uint8_t>(tagSize), false);
    // At the tag's width, as `x.tag == V` compares: the same condition as a source-level
    // test of this tag, so a guard under one is a branch a dominating guard decided.
    Instruction cmp = Instr::cmp_ri(actualTagReg, static_cast<int64_t>(expectedTag));
    cmp.size = static_cast<uint8_t>(tagSize);
    emit(cmp);
    freeGpr(actualTagReg);

    BasicBlock* errorBlock = createBlock(ISYM("enum_error"));
    BasicBlock* continueBlock = createBlock(ISYM("enum_ok"));
    BasicBlock* prevBlock = currentBlock_;
    emit(Instr::jne(errorBlock));
    emit(Instr::jmp(continueBlock));
    addSuccessor(prevBlock, errorBlock);
    addSuccessor(prevBlock, continueBlock);

    // Error block: call __enum_wrong_variant
    setCurrentBlock(errorBlock);
    VRegArgs noArgs;
    std::vector<TypeInfo::ConstPointer> noArgTypes;
    emit(Instr::call(callables_.builtins().enum_wrong_variant, noArgs, std::move(noArgTypes), NO_REG, false, 0, nullptr));
    emit(Instr::jmp(continueBlock));  // Unreachable, but needed for CFG
    addSuccessor(errorBlock, continueBlock);

    setCurrentBlock(continueBlock);
}

VReg IRGen::emitEnumPayloadLoad(VReg enumAddr, size_t payloadOffset,
                                TypeInfo::ConstPointer payloadType) {
    size_t payloadSize = payloadType->size;

    if (types_.isFloatingPoint(payloadType)) {
        return emitScalarLoadTyped(payloadType, enumAddr,
                                   static_cast<int32_t>(payloadOffset));
    }

    // A buffer or an oversized payload yields its ADDRESS: there is no register
    // that could hold it, and every caller wants to address it anyway.
    if (enumPayloadIsAddress(payloadType)) {
        VReg reg = allocGprWord();
        emit(Instr::lea_r(reg, enumAddr, static_cast<int32_t>(payloadOffset)));
        return reg;
    }

    VReg reg = allocGprFor(payloadType);
    emitLoad(reg, enumAddr, static_cast<int32_t>(payloadOffset),
             static_cast<uint8_t>(payloadSize), types_.isSigned(payloadType));
    return reg;
}

// Copy `bytes` between two addresses, TIER-SELECTED. This is what every caller in
// the tree means by "memcpy these bytes", so it consults the classifier instead of
// emitting a call outright: every by-value parameter materialisation, return-slot
// write, global init, field/payload store, closure-env clone and rodata load comes
// through here. The window the ladder inlines is 9..256 bytes (classifyCopyTier
// inlines up to `inline-copy-vec128-max`); only above that is a call the right
// answer, and even then not here: a larger copy is a MEM_COPY too, the memcpy CALL
// made after the optimizations (largeCopiesToCalls), so until then nothing reads
// the copy as a call taking its slots' addresses.
//
// `span<T>` is the smallest and hottest instance: 16 bytes (one pointer, one
// length), passed BY VALUE to its `operator []`, so an unconditional call would
// cost a memcpy CALL per element of a span walk (9.84 ns/element against
// `array`'s 0.46, whose 8-byte `Array<T>` lands in a register).
//
// With the tier choice behind the name every caller already uses, no caller can
// bypass it, and exactly one place decides.
void IRGen::emitMemcpy(VReg destReg, VReg srcReg, size_t bytes) {
    emitInlineCopyBytes(destReg, srcReg, bytes);
}

VReg IRGen::emitPrivateCopy(VReg srcAddr, TypeInfo::ConstPointer type) {
    int32_t copyOffset = allocSlotFor(type);
    VReg destAddr = allocGprWord();
    emitFrameAddr(destAddr, copyOffset);
    emitMemcpy(destAddr, srcAddr, type->size);
    freeGpr(srcAddr);
    return destAddr;
}

void IRGen::emitInlineCopy(VReg destReg, VReg srcReg, TypeInfo::ConstPointer type) {
    if (!type) return;
    emitInlineCopyBytes(destReg, srcReg, type->size);
}

// The byte-count form. Split out from emitInlineCopy so a source-level
// `memcpy(dst, src, N)` with a compile-time N can reach the same tiers -- it has
// a size but no TypeInfo to hand over. See genCall's memcpy/memset fold.
void IRGen::emitInlineCopyBytes(VReg destReg, VReg srcReg, size_t bytes) {
    // A small aggregate value-copy. Emitted as MEM_COPY (a runtime op) rather
    // than unrolled MOV_MR stores so it stays freeze-transparent: MEM_COPY's
    // interp handler reports a byte-COPY to the #run freeze provenance barrier
    // (phorm_freeze_note_copy -> propagate provenance, classify nothing), while
    // the JIT lowering (lower_mem_copy) expands it to load/store pairs. Unrolled
    // MOV_MR stores would instead route to noteStore, which classifies each raw
    // 8-byte value as a pointer and misreads a union's inline chars / stale
    // slack as a bad pointer, rejecting the capture. Because the op is
    // freeze-safe for ALL types, there is no pointer/holdsPointer gate here.
    // classifyCopyTier picks the tier by size. The INLINE tiers (Scalar / Vec128
    // / opt-in Ymm / opt-in Rep) lower to MEM_COPY, whose scratch register in rd
    // must match the tier (GPR for Scalar, XMM/YMM for the vector tiers, none for
    // Rep). The default LARGE path is the Memcpy tier, which emits a memcpy call,
    // a leaf that owns the register file and beats any inline expansion that would
    // have to save/restore its scratch regs per copy. It is still a MEM_COPY here,
    // with no scratch, and becomes the call only after the optimizations
    // (largeCopiesToCalls): as a call, its operands' addresses would read as
    // escaped and hide the buffers it copies from every alias proof.
    if (bytes == 0) return;
    CopyTier tier = classifyCopyTier(bytes);
    bool isXmm = false;
    const uint8_t scratchBytes = tier == CopyTier::Memcpy ? 0 : copyTierScratchBytes(tier, isXmm);
    VReg tmp = NO_REG;
    if (scratchBytes != 0) tmp = isXmm ? allocXmmChunk(scratchBytes) : allocGprWord();
    // The vector tiers' scratch is XMM-class, and the register says so: every
    // `!isRdFP()` gate downstream (peephole's producer-copy coalescing, its dead-MOV
    // deadness scan, GPR liveness) reads its file, not a GPR redefinition.
    emit(Instr::mem_copy(tmp, destReg, srcReg, bytes));
    if (tmp != NO_REG) {
        if (isXmm) freeXmm(tmp); else freeGpr(tmp);
    }
}

void IRGen::discardEmptyScope(BasicBlock* beginBlock, size_t beginIdx) {
    if (!scopeIdStack_.empty()) scopeIdStack_.pop_back();
    if (!scopeBeginBlock_.empty()) scopeBeginBlock_.pop_back();
    if (!scopes_.empty()) scopes_.pop_back();
    if (beginBlock && beginIdx < beginBlock->instructions.size() &&
        beginBlock->instructions[beginIdx].op == OpRegistry::SCOPE_BEGIN) {
        beginBlock->instructions.erase(beginBlock->instructions.begin() +
                                       static_cast<long>(beginIdx));
    }
}

int32_t IRGen::identifierFrameSlot(const Node* n) {
    if (!n || n->kind != NodeKind::IDENTIFIER) return kNoStackSlot;
    VarInfo* vi = lookupVar(n->identifier.name);
    return vi ? homeSlot(*vi) : kNoStackSlot;
}

void IRGen::emitInlineZero(VReg destReg, size_t bytes) {
    // The memset analog of emitInlineCopy, tier for tier. classifyZeroTier picks
    // the tier by size. The INLINE tiers (Scalar / Vec128 / opt-in Ymm) lower to
    // MEM_ZERO, whose scratch register in rd must match the tier (GPR for Scalar,
    // XMM/YMM for the vector tiers). The default LARGE path is the Memzero tier
    // -- a plain memset(dst,0,n) CALL, a leaf that owns the register file and
    // beats a long inline store chain that would save/restore its scratch. It is
    // a MEM_ZERO here, with no scratch, and becomes the call only after the
    // optimizations (largeCopiesToCalls), as the large MEM_COPY does: as a call,
    // the local's address would read as escaped, and no alias proof could see
    // the object it zeroes (a 5 KB result a call returns into, the call slot).
    // Storing zero is freeze-safe (a null store, never a bad pointer), so --
    // unlike copies -- there is no pointer-classification hazard; MEM_ZERO exists
    // to (a) get an allocator-colored vector scratch and (b) share the copy
    // tiers' single-source-of-truth sizing (classifyZeroTier). Zero-specialized:
    // the scratch is zeroed with a dependency-breaking xor/vpxor idiom, never a
    // fill-byte broadcast.
    if (bytes == 0) return;
    bool isXmm = false;
    const uint8_t scratchBytes = zeroTierScratchBytes(classifyZeroTier(bytes), isXmm);
    VReg tmp = NO_REG;
    if (scratchBytes != 0) tmp = isXmm ? allocXmmChunk(scratchBytes) : allocGprWord();
    emit(Instr::mem_zero(tmp, destReg, bytes));
    if (tmp != NO_REG) {
        if (isXmm) freeXmm(tmp); else freeGpr(tmp);
    }
}

// =========================================================================
// Call a new-form constructor `function T(args…) -> T`, placing the
// constructed value at `destAddr`.
//
// For large T (size > 8): uses the hidden-return-pointer ABI — destAddr is
// passed as the synthetic args[0] (mirrors prepareCallResult for normal
// large-struct-returning calls).
//
// For small T (size ≤ 8): the value comes back in RAX (or XMM0 for
// floating-point); store it to *destAddr.
//
// `userArgs` / `userArgTypes` are the constructor's user-visible arguments
// (whatever appears after the `T(...)` in source). Caller is responsible
// for freeing the user-arg registers; this helper does not free them.
// =========================================================================
void IRGen::emitCtorToAddr(VReg destAddr, const CallableInfo* ctor,
                            VRegArgs userArgs,
                            std::vector<TypeInfo::ConstPointer> userArgTypes,
                            TypeInfo::ConstPointer type) {
    // Routed through emitCallReturning, which owns the whole convention.
    //
    // The destination is handed to emitCallReturning as its Dest, which is
    // exactly what prepareCallResult builds in for a caller-supplied slot -- so the
    // hidden-pointer prepend, the register-pair stores and the plain-scalar
    // case are all decided in ONE place rather than re-spelled here.
    // Address-carried, not `size > 8`: a buffer of <= 8 bytes also lands in the
    // destination (finishCall stores it there), and storing the call's result as a
    // value would put the ADDRESS of a temp into the destination instead.
    const bool resultIsAddress = type->isAddressCarried();
    // 8 bytes or less: the value came back in a register, so store it.
    auto storeResult = [&](VReg result, bool resultIsFP) {
        if (resultIsFP) {
            // A Vector2-shaped aggregate is not here: finishCall moves it into a GPR.
            if (isDoubleType(type))
                emit(Instr::movsd_mr(destAddr, 0, result));
            else
                emit(Instr::movss_mr(destAddr, 0, result));
            freeXmm(result);
        } else {
            emitStore(destAddr, 0, result, static_cast<uint8_t>(type->size));
            freeGpr(result);
        }
    };

    // A constructor is an ordinary function returning its type, so it takes the same
    // inline decision as any other call. genCall's `Type(args)` branch already asks; this
    // helper serves every declaration-initialized, converting, copy and move construction,
    // so it asks too, or `string a = "short"` is never priced even under inline-lifecycle.
    // An argument that points AT its parameter's type was matched through auto-deref
    // (`string s = pp` with `pp` a `char**`, a for-each cursor): pass what it points to, or
    // the ctor reads the pointer's own bytes as the value. Loaded from a COPY, because the
    // caller frees its own registers; the loaded ones are freed here after the call.
    std::vector<std::pair<VReg, bool>> loadedArgs;   // (reg, isXmm)
    for (size_t i = 0; i < userArgs.size(); ++i) {
        const TypeInfo::ConstPointer param =
            i + 1 < ctor->signature.size() ? ctor->signature[i + 1] : nullptr;
        const TypeInfo::ConstPointer argT = userArgTypes[i];
        if (!param || !argT || argT == param || !argT->isPointer() || !argT->pointsTo(param)) continue;
        VReg copy = allocGprWord();
        emit(Instr::mov_rr(copy, userArgs[i]));
        int32_t derefOwned = INT32_MIN;   // a load through a pointer: owns nothing
        userArgs[i] = applyAutoDeref(copy, argT, param, NO_REG, derefOwned);
        userArgTypes[i] = param;
        loadedArgs.push_back({userArgs[i], types_.isFloatingPoint(param)});
    }
    auto freeLoadedArgs = [&]() {
        for (const auto& [reg, isXmm] : loadedArgs) {
            if (isXmm) freeXmm(reg); else freeGpr(reg);
        }
    };

    // Registers: their origin is unknown here.
    if (canExpandInline(ctor, InlineSiteArgs::unknown(userArgs.size()))) {
        // Bind as the CALL would have passed: a passByPointer parameter is a cleanup
        // object the caller still owns (or a large POD it copied), so the body reads
        // through it and does not drop it (genParamArgument's contract).
        std::vector<InlineRegArg> regArgs;
        for (size_t i = 0; i < userArgs.size(); ++i) {
            const TypeInfo::ConstPointer paramType =
                i + 1 < ctor->signature.size() ? ctor->signature[i + 1] : userArgTypes[i];
            regArgs.push_back({userArgs[i], userArgTypes[i],
                               paramType && types_.passByPointer(paramType), false});
        }
        // An address-carried result is built at destAddr: the body NRVO-writes there.
        const Dest ctorDest = resultIsAddress ? Dest{destAddr, type} : noDest();
        int32_t owned = INT32_MIN;
        const VReg result = genInlineExpansionRegs(ctor, regArgs, ctorDest, owned);
        if (!resultIsAddress && result != NO_REG)
            storeResult(result, types_.isFloatingPoint(type));   // beginInlineExpansion's rule
        // A <= 8-byte cleanup result comes back through the inline return slot, the
        // expansion's owned slot. Its bytes now live at destAddr, so that slot is consumed here.
        if (owned != INT32_MIN) emit(Instr::consume_slot(owned));
        freeLoadedArgs();
        return;
    }

    bool resultIsFP = false;
    int32_t owned = INT32_MIN;   // a register result here: the call returns it in RAX
    VReg result = emitCallReturning(ctor, userArgs, userArgTypes, type,
                                    currentScopeId(), resultIsFP,
                                    resultIsAddress ? Dest{destAddr, type} : noDest(), owned);
    freeLoadedArgs();

    // A >8-byte result was written straight into destAddr (hidden pointer or
    // register-pair stores); nothing left to do.
    if (resultIsAddress) return;
    // destAddr owns the bytes from here, so the result is no statement temporary.
    consumeTemporary(result);
    storeResult(result, resultIsFP);
}

// =========================================================================
// Unified recursive field visitor for transfer/destroy operations.
//
// There is no CONSTRUCT op: under the zero-init-everywhere model,
// bare `T x;` declarations never invoke field constructors — they're
// pure memset. Constructor invocation only happens via explicit
// `T x = T(args);` (which routes through the normal call path, not via
// field recursion).
// =========================================================================
void IRGen::emitFieldOp(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type, FieldOp op) {
    CTRACE_D("emitFieldOp", type ? type->name.c_str() : "?");
    // TRANSFER and DESTROY: recurse into composite types first.
    // For DESTROY: if the type has a destructor, skip field recursion — the destructor
    // is a COMPLETE teardown. HAS_DESTRUCTOR covers synthesized glue destructors
    // (registerStructLifecycle sets it), so a struct with only a glue — no user dtor —
    // takes this path too. Only recurse into fields for types WITHOUT a destructor, to
    // reach nested managed sub-objects (e.g. a buffer of managed elements).
    if (op == FieldOp::DESTROY && types_.hasDestructor(type)) {
        // Fall through to post-order destructor call below
    } else if (type->kind == TypeInfo::Kind::STRUCT) {
        const auto& fields = type->fields;
        for (size_t i = 0; i < fields.names.size(); ++i) {
            emitFieldOp(baseReg, offset + static_cast<int32_t>(fields.offsets[i]), fields.types[i], op);
        }
    } else if (type->isBuffer()) {
        auto* elemType = type->base;
        // SKIP THE WALK when the element owns nothing. Both ops exist only for
        // OWNED state -- DESTROY tears it down, TRANSFER moves responsibility for
        // it -- so a POD element emits nothing per iteration, and above
        // kBufferUnrollMax that leaves a counted loop with an EMPTY BODY.
        //
        // E.g. an OMapIter's `stack<N>` / `indices<N>` are buffers of a pointer
        // and a size_t, so DROPPING one would walk both to do nothing, and the
        // `end(m)` temporary in `while (itr != end(m))` is constructed and dropped
        // inside the loop CONDITION, so those loops would run per WALK STEP.
        // loop_deletion cannot rescue them: they step a pointer CURSOR against a
        // pointer bound, which its counted-IV recognition does not accept.
        if (types_.needsCleanup(elemType)) {
            emitBufferElementWalk(baseReg, NO_REG, offset, type,
                                  [&](VReg b, VReg, int32_t off) {
                                      emitFieldOp(b, off, elemType, op);
                                  });
        }
    } else if (type->kind == TypeInfo::Kind::ENUM && type->hasPayload()
               && !type->isUnion() && op == FieldOp::DESTROY) {
        // No user/synthesized destructor on this enum (hasDestructor short-
        // circuits at the top of this function), so open-code the tag-dispatched
        // variant teardown. needsCleanup enums normally have a synthesized
        // __dtor_ registered at finalizeEnum, so at real drop sites this is
        // only a fallback ; the primary caller is synthesizeEnumDestructor,
        // which invokes the helper directly to build that dtor's one-level body.
        emitEnumVariantDestroy(baseReg, offset, type);
    }

    // Post-order: transfer (memset) or destroy (call dtor)
    if (types_.hasDestructor(type)) {
        if (op == FieldOp::TRANSFER) {
            VReg addrReg = emitAddrAt(baseReg, offset);
            emitInlineZero(addrReg, type->size);
            freeGpr(addrReg);
        } else if (op == FieldOp::DESTROY) {
            // hasDestructor(type) is true here but destructor_ may be a null cached
            // pointer under the per-module compile (trait inherited from the template
            // before the dtor was served into this Runtime). Serve it on demand rather
            // than silently skipping the drop, which would leak the value.
            auto* dtorInfo = serveDestructor(type);
            if (!dtorInfo) return;
            if (kDropDebug) {
                fprintf(stderr, "emitFieldOp DESTROY: type='%s' dtor='%s' dtor_module='%s' dtor_funcId=%u dtor=%p\n",
                        type->name.c_str(), dtorInfo->mangledName.c_str(),
                        dtorInfo->module.empty() ? "(none)" : dtorInfo->module.c_str(),
                        dtorInfo->funcId, (const void*)dtorInfo);
            }
            auto ptrType = types_.registerPointer(type);
            VReg addrReg = emitAddrAt(baseReg, offset);
            VRegArgs args = {addrReg};
            std::vector<TypeInfo::ConstPointer> argTypes = {ptrType};
            VReg dummyResult = allocGprWord();   // a destructor returns nothing
            emit(Instr::call(dtorInfo, args, std::move(argTypes), dummyResult, false, currentScopeId(), nullptr));
            freeGpr(dummyResult);
            freeGpr(addrReg);
        }
    }
}

// =========================================================================
// Open-code an enum's tag-dispatched per-variant payload teardown.
// Extracted from emitFieldOp so synthesizeEnumDestructor can reuse it to build
// the one-level body of __dtor_<name> (each cleanup variant's payload
// recurses via emitFieldOp into structs/arrays, never back into this enum).
// baseReg+offset addresses the enum ; the tag is at offset, the payload at
// offset + payloadOffset(). CONSTRUCT/TRANSFER don't come here -- default ctor
// and memset handle those in emitFieldOp's post-order section.
// =========================================================================
void IRGen::emitEnumVariantDestroy(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type) {
    emitEnumTagDispatch(
        baseReg, offset, type, "destroy",
        [&](TypeInfo::ConstPointer pt) { return types_.needsCleanup(pt); },
        [&](TypeInfo::ConstPointer pt, int32_t payloadOff) {
            emitFieldOp(baseReg, payloadOff, pt, FieldOp::DESTROY);
        });
}

void IRGen::emitEnumTagDispatch(VReg tagBase, int32_t offset, TypeInfo::ConstPointer type,
                                const char* label,
                                const std::function<bool(TypeInfo::ConstPointer)>& wanted,
                                const std::function<void(TypeInfo::ConstPointer, int32_t)>& perVariant) {
    struct Variant { size_t tag; TypeInfo::ConstPointer payloadType; };
    std::vector<Variant> variants;
    for (size_t v = 0; v < type->fields.types.size(); ++v) {
        auto* pt = type->fields.types[v];
        if (TypeInfo::isRealPayload(pt) && wanted(pt)) variants.push_back({v, pt});
    }
    if (variants.empty()) return;

    const std::string prefix(label);
    size_t tagSize = type->tagType() ? type->tagBytes() : 1;
    VReg tagReg = allocGprFor(type->tagType());
    emitLoad(tagReg, tagBase, offset, static_cast<uint8_t>(tagSize), false);
    int32_t payloadOff = offset + static_cast<int32_t>(type->payloadOffset());
    auto* mergeBlock = createBlock(ISymbol::intern(prefix + ".merge"));

    for (auto& vc : variants) {
        auto* varBlock = createBlock(ISymbol::intern(prefix + ".var"));
        emit(Instr::cmp_ri(tagReg, static_cast<int64_t>(vc.tag)));
        emit(Instr::je(varBlock));
        addSuccessor(currentBlock_, varBlock);

        auto* continueBlock = createBlock(ISymbol::intern(prefix + ".next"));
        emit(Instr::jmp(continueBlock));
        addSuccessor(currentBlock_, continueBlock);

        setCurrentBlock(varBlock);
        perVariant(vc.payloadType, payloadOff);
        emit(Instr::jmp(mergeBlock));
        addSuccessor(currentBlock_, mergeBlock);

        setCurrentBlock(continueBlock);
    }
    emit(Instr::jmp(mergeBlock));
    addSuccessor(currentBlock_, mergeBlock);
    freeGpr(tagReg);
    setCurrentBlock(mergeBlock);
}

// =========================================================================
// Open-code an enum's tag-dispatched per-variant deep copy of cleanup-needing
// payloads (the caller has already bulk-copied tag + POD bytes). Extracted from
// emitFieldCopy so synthesizeEnumCopyCtor can reuse it to build __copy_
// <name>'s body -- symmetric with emitEnumVariantDestroy. destReg/srcReg are
// base addresses ; offset addresses the enum within them.
// =========================================================================
void IRGen::emitEnumVariantCopy(VReg destReg, VReg srcReg, int32_t offset, TypeInfo::ConstPointer type) {
    // Filter on needs-DEEP-COPY, not needsCleanup: a move-only-destructible
    // payload (destructor, no copy ctor) passes needsCleanup but emitFieldCopy
    // produces no work for it (shallow memcpy already done), leaving an empty
    // branch that folds to a degenerate `je merge ; jmp merge`. (The symmetric
    // DESTROY filter at emitEnumVariantDestroy correctly stays on needsCleanup.)
    emitEnumTagDispatch(
        srcReg, offset, type, "copy",
        [&](TypeInfo::ConstPointer pt) { return types_.needsDeepCopy(pt); },
        [&](TypeInfo::ConstPointer pt, int32_t payloadOff) {
            emitFieldCopy(destReg, srcReg, payloadOff, pt);
        });
}

// Serve-on-demand resolver for a type's COPY CTOR (see irgen.h). The sibling of
// serveDestructor below, and the same shape: reconstruct the canonical mangled
// name via the shared helper, resolve/materialize into this Runtime, cache in
// copyCtor. Every site that reads copyCtor to pick a lowering goes through it, so
// they cannot disagree.
const CallableInfo* IRGen::serveCopyCtor(TypeInfo::ConstPointer type) {
    if (!type) return nullptr;
    // CONST IS NOT PART OF A TYPE'S LIFECYCLE, so resolve on the unwrapped type -- which is
    // also the only type a copy ctor is ever registered for (`Array<T>`, never
    // `const Array<T>`).
    //
    // `const Array<T>` is a DISTINCT interned TypeInfo carrying its own flags and lifecycle
    // pointers, so its `copyCtor` reads null while `needsCleanup` -- which unwraps -- reports
    // that it owns. That predicate-unwraps / accessor-does-not pairing would make
    // `const Array<T> ca = a;` ALIAS instead of copy: two owners of one heap block, and the
    // second destructor to run frees it again.
    type = type->unwrap();
    CTRACE_D("serveCopyCtor", type->name.c_str());
    // Re-resolve when the cache is NULL *or* a non-null orphan (its ->function is null -- a stale
    // ci carried across the per-Runtime wall, the same hazard serveDestructor handles). A borrowed
    // orphan silently falls through to a shallow memberwise recurse that aliases the owned buffer /
    // mis-frees SSO inline bytes -> "phorm_free ... never allocated".
    // linkedFunction() rather than ->function: a copy ctor is always a Phorm
    // FUNCTION, so reading the union arm without checking `kind` could only ever
    // accept something that is not one.
    if (!linkedFunction(type->copyCtor) && types_.hasCopyConstructor(type)) {
        if (auto* ci = serveCtorFormOrGlue(type, copyCtorForms(type), "__copy_"))
            type->cacheLifecycle(TypeInfo::LifecycleSlot::CopyCtor, ci);   // rebind only to a LINKED ci
    }
    return type->copyCtor;
}

std::vector<ISymbol> IRGen::copyCtorForms(TypeInfo::ConstPointer type) {
    const ISymbol base = CallableRegistry::extractBaseTypeName(type);
    return {
        CallableRegistry::mangleName(base, {type, types_.registerPointer(types_.registerConst(type))}),
        CallableRegistry::mangleName(base, {type, types_.registerPointer(type)}),
    };
}

// Resolve a lifecycle member to a callable with a LINKED BODY in this registry,
// trying both spellings a member can have: the REGULAR CTOR FORM a struct uses
// (`T@T*` / `T@T&&`, indistinguishable from a hand-written one) and the mangled
// `__copy_` / `__move_` GLUE an enum or a buffer uses, neither of which has a
// constructor form you could write. Reconstructing only the ctor form would leave a
// glue-bearing type whose cached pointer is null unresolvable.
//
// Shared by serveCopyCtor and serveMoveCtor. serveDestructor deliberately does NOT use it: it
// accepts a NATIVE callable (a handle type's dtor legitimately has no Phorm body)
// and binds the first ci it finds even unlinked, both documented at that call.
const CallableInfo* IRGen::serveCtorFormOrGlue(TypeInfo::ConstPointer type,
                                               const std::vector<ISymbol>& ctorForms,
                                               const char* gluePrefix) {
    std::vector<ISymbol> candidates = ctorForms;
    candidates.push_back(ISymbol::intern(std::string(gluePrefix) + std::string(type->name.c_str())));
    for (ISymbol cand : candidates) {
        auto* ci = callables_.get(cand, type->module);
        if (linkedFunction(ci)) return ci;
        if (materializeFromSpecEntry(cand, type->module)) {
            ci = callables_.get(cand, type->module);
            // A specialization the no-execution window recorded is served: it gets its body at
            // the flood (settleDeferredSpecs), and a call site needs only the callable. So is
            // one whose body is being built further up this stack (specsBuilding_).
            if (linkedFunction(ci) || (ci && (deferredSpecCis_.count(ci) || specsBuilding_.count(ci)))) return ci;
        }
        // A dependency can own the only specialization of a nested field's
        // constructor. Import just its signature for the Wasm call site.
        // The target linker takes the body from the dependency's own IR.
        if (!nativeCallAbi_ && deferGlueBuild_ && !ci && !type->module.empty()) {
            BodyNeededNow host(*this);
            if (registerFromSpecEntry(cand, type->module)) {
                if (auto* imported = callables_.get(cand, type->module)) return imported;
            }
        }
    }
    return nullptr;
}

// Serve-on-demand resolver for a type's MOVE CTOR (see irgen.h). Byte-for-byte
// the sibling of serveCopyCtor above; only the mangled signature differs, T&&
// against T*. Without it `move()` of a module type silently becomes a shallow
// copy on a from-source build.
const CallableInfo* IRGen::serveMoveCtor(TypeInfo::ConstPointer type) {
    if (!type) return nullptr;
    CTRACE_D("serveMoveCtor", type->name.c_str());
    if (!linkedFunction(type->moveCtor) && types_.hasMoveConstructor(type)) {
        auto* rvRefTy = types_.registerRvalueRef(type);
        if (auto* ci = serveCtorFormOrGlue(
                type,
                {CallableRegistry::mangleName(
                    CallableRegistry::extractBaseTypeName(type), {type, rvRefTy})},
                "__move_"))
            type->cacheLifecycle(TypeInfo::LifecycleSlot::MoveCtor, ci);   // rebind only to a LINKED ci
    }
    return type->moveCtor;
}

// Serve-on-demand resolver for a type's complete-teardown glue (see irgen.h).
// Mirrors serveCopyCtor above: reconstruct the canonical mangled name via the
// shared helper, resolve/materialize into this Runtime, cache in destructor_.
// Glue (__dtor_<T>) takes priority over the user-form dtor because the glue is
// the complete teardown (user dtor first, then managed-field drops); the
// user-form is the fallback for types whose destructor_ aliases userDestructor_.
const CallableInfo* IRGen::serveDestructor(TypeInfo::ConstPointer type) {
    CTRACE_D("serveDestructor", type ? type->name.c_str() : "?");
    // A cached destructor_ whose ->function is null can be a stale/orphan ci carried across the
    // per-Runtime wall: an imported type's cache may hold the OWNER registry's ci (not this
    // consumer's canonical one), whose ->function never links here -- so handle_drop would dispatch
    // through a dead ci ("destructor function not linked"). Re-resolve the SAME mangled name to this
    // registry's canonical (linked) ci and rebind the cache. Only the ci IDENTITY changes; the
    // destructor CHOICE (which mangled name) is preserved. No-op when the cache is already linked.
    // isLinked, NOT linkedFunction: a handle type's destructor is legitimately
    // NATIVE (ImplKind::NATIVE, "handle type destructors") and has to count as
    // served; rejecting it would unserve every handle destructor.
    if (type->destructor_ && !isLinked(type->destructor_)) {
        ISymbol m = type->destructor_->mangledName, mod = type->destructor_->module;
        auto* canon = callables_.get(m, mod);
        if (!isLinked(canon) && materializeFromSpecEntry(m, mod))
            canon = callables_.get(m, mod);
        // A specialization the no-execution window recorded counts as served (settleDeferredSpecs).
        if (isLinked(canon) || (canon && deferredSpecCis_.count(canon)))
            type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, canon);
    }
    if (type->destructor_ || !types_.hasDestructor(type)) return type->destructor_;
    const ISymbol candidates[2] = {
        ISymbol::intern("__dtor_" + std::string(type->name.c_str())),               // managed-field glue
        CallableRegistry::mangleName(sym::KW_DESTRUCTOR, callables_.destructorSignature(type)),  // user-form / native
    };
    for (ISymbol mangled : candidates) {
        auto* ci = callables_.get(mangled, type->module);
        if (!isLinked(ci) && materializeFromSpecEntry(mangled, type->module))
            ci = callables_.get(mangled, type->module);
        if (ci) { type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, ci); break; }
    }
    // Build-on-miss: no producer published this type's teardown (its __dtor_ glue is a per-lowering
    // backend artifact). Synthesize it mechanically from the type layout -- we hold the concrete type,
    // so no name parsing, no typecheck.
    if (!isLinked(type->destructor_)) {
        if (deferGlueBuild_) {
            // Pass-3 window: register the glue CIs (resolve the funcId the
            // CALL __dtor_T site needs) and QUEUE the type -- but DON'T emit + pipeline the body here.
            // The parallel backend tail drains pendingLifecycle_ + pipelines it on the pool; any
            // in-generate() drop of this type serves the body on demand via the gluemiss path. Bind
            // destructor_ to the freshly-forward-declared (still body-null) glue CI so drop-elaboration
            // and the CALL site have their target.
            if (registerTypeLifecycleCIs(type))
                type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, callables_.get(candidates[0], type->module));
        } else if (buildTypeLifecycleLocally(type, "dtor")) {
            type->cacheLifecycle(TypeInfo::LifecycleSlot::Destructor, callables_.get(candidates[0], type->module));
        }
    }
    return type->destructor_;
}

// =========================================================================
// Recursive copy: caller already did memcpy, now deep-copy fields that need it.
// A type with a copy ctor gets a call to it; any other recurses into its fields,
// buffer elements or enum variants.
// =========================================================================
void IRGen::emitFieldCopy(VReg destReg, VReg srcReg, int32_t offset, TypeInfo::ConstPointer type) {
    CTRACE_D("emitFieldCopy", type ? type->name.c_str() : "?");
    // Interface-consume: a copy ctor is a regular function, owned by whichever module
    // instantiated this specialization, and its body is served on demand. Under the
    // per-module compile a specialization inherits HAS_COPY_CTOR from its template
    // (propagateTemplateFlagsToSpecializations) before that copy ctor has been served
    // into this Runtime, so the pointer is still null while the trait is set. Resolve /
    // serve it now -- else we fall through to a shallow memberwise (pointer) recurse that
    // aliases the owned heap buffer and double-frees.
    // Re-resolve when the cache is NULL *or* a non-null orphan (its ->function is null -- a stale ci
    // carried across the per-Runtime wall, same hazard serveDestructor handles). A borrowed orphan
    // here silently falls through to a shallow memberwise recurse that aliases the owned buffer /
    // mis-frees SSO inline bytes -> "phorm_free ... never allocated".
    serveCopyCtor(type);
    // If type itself has a copy constructor, call it directly — it handles everything
    // Generated struct copies bulk-copy pointer fields, hiding their targets
    // from the freeze barrier. Walk those fields here even at the image root.
    const bool captureFields = emitFieldCopyFreezeMode_ && type->kind == TypeInfo::Kind::STRUCT &&
                               type->copyCtor && type->copyCtor->synthesized;
    if (type->copyCtor && !captureFields) {
        CALLABLES_LOG("emitFieldCopy: calling copyCtor '" << type->copyCtor->mangledName.c_str() << "' on type '" << type->name.c_str() << "' at offset " << offset);
        auto* ptrType = types_.registerPointer(type);
        VReg destAddr = emitAddrAt(destReg, offset);
        VReg srcAddr = emitAddrAt(srcReg, offset);
        emitCtorToAddr(destAddr, type->copyCtor, {srcAddr}, {ptrType}, type);
        freeGpr(srcAddr);
        freeGpr(destAddr);
        return;
    }

    // TIMING PROBE: this type NEEDS a copy ctor but type->copyCtor is null here,
    // so we fall through to a shallow field-wise copy instead of the real deep copy -- the exact
    // "copy ctor not available in time -> fallback" case. Log it (esp. for string).
    if (kLazyIrDebug && types_.hasCopyConstructor(type))
        fprintf(stderr, "[copyfallback] type='%s' HAS copy ctor but copyCtor=NULL -> shallow field copy (freezeMode=%d)\n",
                type->name.c_str(), (int)emitFieldCopyFreezeMode_);

    // No copy ctor on this type — recurse into composite sub-types
    if (type->kind == TypeInfo::Kind::STRUCT) {
        const auto& fields = type->fields;
        for (size_t i = 0; i < fields.names.size(); ++i) {
            emitFieldCopy(destReg, srcReg,
                          offset + static_cast<int32_t>(fields.offsets[i]), fields.types[i]);
        }
    } else if (type->isBuffer()) {
        auto* elemType = type->base;
        // SKIP THE WALK ENTIRELY when the element has nothing to deep-copy. The
        // caller has already bulk-memcpy'd these bytes; this recursion exists only
        // to replace OWNED state with an independent copy. For a POD element it
        // emits nothing per iteration, and above kBufferUnrollMax that leaves a
        // counted loop with an EMPTY BODY -- real iterations doing nothing.
        //
        // E.g. an OMapIter carries `stack<N>` and `indices<N>`, buffers of a
        // pointer and a size_t, so copying one would emit two empty cursor loops. In
        // `while (itr != end(m))` that construction sits in the loop CONDITION, so
        // they would run per WALK STEP. loop_deletion does not rescue it -- these step a
        // pointer CURSOR against a pointer bound, not a recognized counted IV.
        //
        // The two predicates rather than a copy of emitFieldCopy's own switch:
        // needsCleanup is false exactly when there is no owned state to duplicate,
        // and hasCopyConstructor catches a type whose ctor must still run even
        // though it owns nothing. Either one true and the walk happens, so this can
        // only drop work that provably emits none.
        //
        // EXCEPT IN FREEZE MODE, where there is no preceding memcpy: every leaf is stored
        // here or not at all. Skipping there would leave a buffer field of plain elements
        // unwritten -- a `#run` struct with a `P<1>` field (P has a ctor, no dtor) would
        // read the stack's fill bytes for it. The walk's leaf arm stores a pointer element
        // individually, which is what the freeze barrier needs.
        if (emitFieldCopyFreezeMode_ || types_.needsCleanup(elemType) ||
            types_.hasCopyConstructor(elemType)) {
            emitBufferElementWalk(destReg, srcReg, offset, type,
                                  [&](VReg d, VReg s, int32_t off) {
                                      emitFieldCopy(d, s, off, elemType);
                                  });
        }
    } else if (type->kind == TypeInfo::Kind::ENUM && type->hasPayload() && !type->isUnion()) {
        // Freeze-mode (no caller memcpy): base-copy the whole enum
        // (tag + payload bytes) so the discriminant and POD-payload
        // variants are materialised. The conditional per-variant
        // deep-copy below then overwrites cleanup-needing payloads with
        // owned copies via typed stores (provenance-correct during
        // capture; a correct clone at thaw). Without this the tag is
        // uninitialised → "attempted to access payload of wrong
        // variant". Non-freeze callers already memcpy'd the bytes.
        if (emitFieldCopyFreezeMode_) {
            VReg d = emitAddrAt(destReg, offset);
            VReg s = emitAddrAt(srcReg, offset);
            emitMemcpy(d, s, type->size);
            freeGpr(s);
            freeGpr(d);
        }
        // Per-variant deep copy of cleanup-needing payloads. Shared with
        // synthesizeEnumCopyCtor (which builds __copy_<name>'s body).
        emitEnumVariantCopy(destReg, srcReg, offset, type);
    }
    // POD leaf types.
    //
    // Normal callers: a preceding bulk memcpy already copied these
    // bytes — nothing to do here.
    //
    // Freeze wrapper (no-user-copy-ctor struct): there is NO trustworthy
    // bulk memcpy (a memcpy from the non-arena source v is invisible to
    // the provenance barrier). Copy the leaf here via an individual
    // store so the barrier observes pointer leaves:
    //   - pointer leaf  → an 8-byte GPR store (MOV_MR sz==8) the barrier
    //                      classifies (arena→class-1, rodata→class-2,
    //                      borrowed/code→class-3 reject).
    //   - any other leaf → a per-field byte copy (data; the barrier
    //                      treats a non-arena→arena bulk copy as
    //                      verbatim — correct, and a float/large-int is
    //                      never misread as a pointer this way).
    else if (emitFieldCopyFreezeMode_) {
        if (type->isPointer()) {
            VReg tmp = allocGprWord();   // a whole pointer, moved verbatim
            emitLoad(tmp, srcReg, offset, 8, /*isSigned=*/false);
            emitStore(destReg, offset, tmp, 8);
            freeGpr(tmp);
        } else {
            VReg d = emitAddrAt(destReg, offset);
            VReg s = emitAddrAt(srcReg, offset);
            emitMemcpy(d, s, type->size);
            freeGpr(s);
            freeGpr(d);
        }
    }
}

int32_t IRGen::emitSaveOldValue(VReg addrReg, TypeInfo::ConstPointer type) {
    // Only types that own resources AND get rewritten in-place by a copy
    // ctor need a save-old. POD types and types without a copy ctor either
    // have nothing to destroy or are handled by destructive-move paths
    // elsewhere (which destroy the dest first, not after).
    if (!type || !types_.needsCleanup(type) || !serveCopyCtor(type)) {
        return INT32_MIN;
    }
    return emitMoveAside(addrReg, type);
}

int32_t IRGen::emitMoveAside(VReg addrReg, TypeInfo::ConstPointer type) {
    int32_t oldSlot = allocSlotFor(type);
    // WIDTH-TEST: both arms copy `size` bytes from the address; this picks the copy.
    if (type->size > 8) {
        VReg oldSlotAddr = allocGprWord();
        emitFrameAddr(oldSlotAddr, oldSlot);
        emitMemcpy(oldSlotAddr, addrReg, type->size);
        freeGpr(oldSlotAddr);
    } else {
        VReg tmp = allocGprFor(type);
        emitLoad(tmp, addrReg, 0, static_cast<uint8_t>(type->size), false);
        emitStore(physGpr(x64::RBP), oldSlot, tmp, static_cast<uint8_t>(type->size));
        freeGpr(tmp);
    }
    return oldSlot;
}

VReg IRGen::fieldOfRegisterValue(VReg value, size_t fieldOffset, TypeInfo::ConstPointer fieldType) {
    const size_t size = fieldType->size;
    // The field's bytes brought down to bit 0, on a copy: `value` is read again.
    VReg bits = value;
    if (fieldOffset != 0) {
        bits = allocGprWord();
        emit(Instr::mov_rr(bits, value));
        emit(Instr::shr_ri(bits, bits, static_cast<uint8_t>(fieldOffset * 8)));
    }
    VReg result;
    if (types_.isFloatingPoint(fieldType)) {
        result = allocXmmFor(fieldType);
        emit(isDoubleType(fieldType) ? Instr::movq_xr(result, bits) : Instr::movd_xr(result, bits));
    } else if (size == 8) {
        result = allocGprFor(fieldType);
        emit(Instr::mov_rr(result, bits));
    } else if (size == 1 || size == 2 || size == 4) {
        result = allocGprFor(fieldType);
        Instruction ext;
        ext.op = Op::MOVX_RR;
        ext.rd = result;
        ext.rs1 = bits;
        ext.size = static_cast<uint8_t>(size);
        if (types_.isSigned(fieldType)) ext.setFlag(FLAG_SIGNED);
        emit(ext);
    } else {
        // 3, 5, 6 or 7 bytes, a nested struct: the bytes above it shifted out, as a load of
        // one zero-extends.
        const uint8_t above = static_cast<uint8_t>(64 - 8 * size);
        result = allocGprFor(fieldType);
        emit(Instr::mov_rr(result, bits));
        emit(Instr::shl_ri(result, result, above));
        emit(Instr::shr_ri(result, result, above));
    }
    if (bits != value) freeGpr(bits);
    return result;
}

void IRGen::emitDestroySavedValue(int32_t oldSlot, TypeInfo::ConstPointer type) {
    CTRACE_D("emitDestroySavedValue", type ? type->name.c_str() : "?");
    if (oldSlot == INT32_MIN || !type) return;
    if (types_.isHandle(type)) {
        // Handle types (closure/coroutine/actor/generator) — DROP takes the
        // value in a register, not a pointer.
        VReg dropReg = allocGprWord();   // the handle's inline int64 value
        emitLoad(dropReg, physGpr(x64::RBP), oldSlot, 8, false);
        emit(Instr::drop(dropReg, type, 0));
        freeGpr(dropReg);
    } else {
        VReg oldAddr = allocGprWord();
        emitFrameAddr(oldAddr, oldSlot);
        emitFieldDestructors(oldAddr, 0, type);
        freeGpr(oldAddr);
    }
}

// See the declaration.
VReg IRGen::addressOfValue(VReg vr, TypeInfo::ConstPointer type) {
    // Address-carried types (a buffer at any size) are already an address;
    // small-buffer call results arrive as addresses too.
    if (!type || type->isAddressCarried()) return vr;
    const int32_t tmpOffset = spillToSlot(vr, type, 8);
    freeGpr(vr);
    VReg addr = allocGprWord();
    emitFrameAddr(addr, tmpOffset);
    return addr;
}

int32_t IRGen::spillToSlot(VReg vr, TypeInfo::ConstPointer type, int32_t align) {
    const int32_t size = static_cast<int32_t>(type->size);
    const int32_t offset = allocStack(size, align);
    emitSlotLayoutMarker(offset, type);
    emitStore(physGpr(x64::RBP), offset, vr, static_cast<uint8_t>(std::min(size, 8)));
    return offset;
}

bool IRGen::emitCopyConstruct(VReg addrReg, VReg valueReg, TypeInfo::ConstPointer type) {
    if (!type) return false;

    auto ensureSrcAddr = [&](VReg vr) -> VReg {
        return addressOfValue(vr, type);
    };

    // BUILD-ON-MISS, as serveDestructor does, correct HERE because the inline
    // fallback below does not accept a needsCleanup type: this function must
    // resolve a copy for every such type or fail, so "nothing registered yet" has
    // to be actionable rather than a silent handover.
    //
    // It covers a case distinct from a trait that crossed without its body: a
    // specialization minted AFTER registerAllLifecycle's one-shot sweep has no
    // members registered AT ALL -- e.g. `UMapBucket<string,size_t>`, minted when
    // instantiating `Array@Array<UMapBucket<string,size_t>>*`'s copy ctor, long
    // after the sweep walked the type table.
    //
    // Through the CANONICAL registration path, not a bespoke synthesizer: it fills
    // in dtor, copy and move together, for whichever kind the type is. In the
    // Pass-3 window registration alone is right -- the CALL site needs its target
    // resolved and the parallel backend tail drains the queued bodies.
    // The RESOLVED callable, not a re-read of `type->copyCtor`: serveCopyCtor resolves and
    // caches on the UNWRAPPED type, so for a `const T` the wrapper's own field stays null and
    // re-reading it here would pass a null target to emitCtorToAddr.
    const CallableInfo* copyCi = serveCopyCtor(type);
    if (!copyCi && types_.needsCleanup(type)) {
        if (deferGlueBuild_) registerTypeLifecycleCIs(type);
        else                 buildTypeLifecycleLocally(type, "copy");
        copyCi = serveCopyCtor(type);
    }
    if (copyCi) {
        // Lifecycle is the unwrapped type's, so both the pointer type and the emit type are
        // unwrapped too; a `const T*` parameter takes the same address.
        auto* lifecycleTy = type->unwrap();
        CALLABLES_LOG("emitCopyConstruct: calling copyCtor '" << copyCi->mangledName.c_str() << "' on type '" << lifecycleTy->name.c_str() << "' (size=" << lifecycleTy->size << ")");
        VReg srcAddr = ensureSrcAddr(valueReg);
        // copyCtor fully initializes dest (starts with memcpy from src).
        // No memset — would break self-assignment where dest == src.
        auto* ptrType = types_.registerPointer(lifecycleTy);
        emitCtorToAddr(addrReg, copyCi, {srcAddr}, {ptrType}, lifecycleTy);
        freeGpr(srcAddr);
        return true;
    }

    // No user copy constructor. The caller falls back to memcpy +
    // emitFieldCopy (structural deep copy) for implicitly-copyable types.
    //
    // Backstop: if we got here for a type that the type checker should
    // have rejected (a resource-owning type without a copy ctor — see
    // isCopyable in type_registry.h), produce an internal compiler
    // error. The type checker is the load-bearing gate; this is a
    // diagnostic-of-last-resort in case a copy site slips past it.
    if (!types_.isCopyable(type)) {
        std::string tn(type->name.c_str());
        throw std::runtime_error(
            "ICE: emitCopyConstruct reached for non-implicitly-copyable type '"
            + tn + "' (has destructor but no copy constructor). The type "
                   "checker should have caught this before IR generation. "
                   "Define `function " + tn + "(" + tn + "* src) -> " + tn
            + "` or use `move(...)` at the copy site.");
    }
    // THE INLINE FALLBACK IS FOR TYPES THAT NEED NO CLEANUP, and nothing else.
    //
    // Returning false sends the caller to memcpy + emitFieldCopy. For a POD-ish type
    // that IS the whole copy and is correct. For a needsCleanup type it is a SECOND,
    // inline implementation of what the copy ctor does out-of-line -- and its silence
    // hides an unresolved lifecycle member: most sites would land here and copy
    // CORRECTLY, leaving the one arm with no fallback as the only, intermittent,
    // symptom.
    //
    // Every aggregate kind carries glue, so a needsCleanup type arriving here has
    // an UNRESOLVED member rather than a missing one. Fail loudly and say what the
    // registry actually holds: a lowering that is correct only by which arm it lands
    // in is the defect, not the safety net.
    if (types_.needsCleanup(type))
        throw std::runtime_error(describeUnservedCopyCtor(type, "emitCopyConstruct"));
    return false;
}

// The shared diagnostic for a needsCleanup type whose copy ctor did not resolve --
// used by BOTH sites that give up on one (emitCopyConstruct's guard above and
// storeToLValue's destructor-bearing arm). One function because they ask the
// identical question, and because the answer needs every predicate: knowing WHICH
// one disagreed is the difference between one reproduction being enough and needing
// fifty more.
std::string IRGen::describeUnservedCopyCtor(TypeInfo::ConstPointer type, const char* where) {
    auto* ut = type->unwrap();
    std::string why = std::string(where) + ": '" + type->name.c_str() +
        "' (module " + type->module.c_str() + ", size " + std::to_string(type->size) +
        ", kind " + std::to_string(static_cast<int>(ut->kind)) +
        ") needs cleanup but no copy constructor resolved, in " +
        (currentFunc_ ? currentFunc_->name.c_str() : "(no function)") +
        ". hasCopyCtor=" + (types_.hasCopyConstructor(type) ? "1" : "0") +
        " memberwiseCopyable=" + (types_.isMemberwiseCopyable(type) ? "1" : "0") +
        " userDtor=" + (ut->userDestructor_ ? "1" : "0") +
        " copyCtorPtr=" + (type->copyCtor ? "set" : "null") +
        " specialization=" + (ut->genericTypeArgs.empty() ? "0" : "1") + " fields:";
    for (size_t fi = 0; fi < ut->fields.types.size(); ++fi) {
        auto ft = ut->fields.types[fi];
        if (!ft) continue;
        why += std::string(" ") + ft->name.c_str() +
               "(copyable=" + (types_.isCopyable(ft) ? "1" : "0") +
               ",hasCopyCtor=" + (types_.hasCopyConstructor(ft) ? "1" : "0") + ")";
    }
    // Every spelling a member can have, and what this registry holds under each: no ci
    // at all (nothing was ever registered here) is a different bug from an unlinked ci
    // (a declaration whose body no producer served).
    std::vector<ISymbol> candidates = copyCtorForms(type->unwrap());
    candidates.push_back(ISymbol::intern("__copy_" + std::string(type->name.c_str())));
    for (ISymbol cand : candidates) {
        auto* ci = callables_.get(cand, type->module);
        why += std::string(" serve('") + cand.c_str() + "')=";
        if (!ci)                     why += "NO-ci";
        else if (linkedFunction(ci)) why += "LINKED";
        else                         why += std::string("unlinked,needsBody=") +
                                            (needsBody(ci) ? "1" : "0");
    }
    return why;
}

void IRGen::emitFieldTransfers(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type) {
    emitFieldOp(baseReg, offset, type, FieldOp::TRANSFER);
}

void IRGen::emitFieldDestructors(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type) {
    emitFieldOp(baseReg, offset, type, FieldOp::DESTROY);
}

void IRGen::emitStoreDeepCopyValue(VReg destAddrReg, VReg valueReg, TypeInfo::ConstPointer type) {
    // By carriage, as emitCapturedValue produces the value: an address for anything
    // address-carried -- a buffer of any size included -- and the value itself
    // otherwise. A <= 8-byte buffer on the store arm would write its address.
    if (type->isInlineComposite() && type->isAddressCarried()) {
        // Large inline composite (struct/enum/buffer) — valueReg is a stack address
        emitInlineCopy(destAddrReg, valueReg, type);
        if (types_.needsCleanup(type)) {
            emitInlineZero(valueReg, type->size);
        }
    } else {
        // Small value in a register — store directly
        emitStore(destAddrReg, 0, valueReg, static_cast<uint8_t>(type->size));
    }
}

void IRGen::copyValueIntoSlot(VReg destAddr, VReg srcReg, TypeInfo::ConstPointer type) {
    // A user copy constructor fully initializes the destination (it starts with
    // a memcpy from the source, then fixes up managed fields).
    if (emitCopyConstruct(destAddr, srcReg, type)) {
        return;
    }
    // No user copy ctor: structural deep copy. `srcReg` holds the value for a
    // register-carried type, or the source address for an address-carried one.
    if (!type->isAddressCarried()) {
        emitStore(destAddr, 0, srcReg, static_cast<uint8_t>(type->size));
        if (types_.needsConstruction(type)) {
            // emitFieldCopy needs the source as an address — spill the value.
            const int32_t tmpOff = spillToSlot(srcReg, type, 8);
            VReg srcAddr = allocGprWord();
            emitFrameAddr(srcAddr, tmpOff);
            emitFieldCopy(destAddr, srcAddr, 0, type);
            freeGpr(srcAddr);
        }
    } else {
        emitInlineCopy(destAddr, srcReg, type);
        if (types_.needsConstruction(type)) {
            emitFieldCopy(destAddr, srcReg, 0, type);
        }
    }
}

void IRGen::assignCopyCtorValue(VReg addrReg, VReg valueReg, TypeInfo::ConstPointer type,
                                bool rhsMayAlias) {
    // Overwrite the value at addrReg with valueReg, for a needsCleanup type that
    // HAS a copy constructor. Shared by every assignable lvalue (element, field,
    // deref).
    //
    // Fast path (RHS cannot alias -- a fresh owned rvalue: `x = T(...)`, a call
    // result): save the old value, copy-construct the new one over it in place,
    // destroy the saved old. One copy.
    //
    // Aliasing path (any lvalue RHS that might BE the destination -- the
    // self-assignment `x = x`): the in-place copy is a use-after-free (the copy
    // ctor reads the very bytes it overwrites; the generated copy glue is not
    // self-assignment-safe). Clone the RHS into an INDEPENDENT temp FIRST (reads
    // valueReg while intact), keep the SAME save-old/destroy-saved handling for
    // the old value (destroys a COPY, so a fresh/uninitialized target is safe),
    // then move the clone in.
    if (rhsMayAlias) {
        VReg clone = emitCloneValue(valueReg, type);   // value / address, by carriage
        int32_t oldSlot = emitSaveOldValue(addrReg, type);
        if (!type->isAddressCarried()) {
            emitStore(addrReg, 0, clone, static_cast<uint8_t>(type->size));
            freeGpr(clone);
        } else {
            emitMemcpy(addrReg, clone, type->size);
            emitInlineZero(clone, type->size);         // managed fields moved into dest
            freeGpr(clone);
        }
        emitDestroySavedValue(oldSlot, type);
        return;
    }
    int32_t oldSlot = emitSaveOldValue(addrReg, type);
    emitCopyConstruct(addrReg, valueReg, type);
    emitDestroySavedValue(oldSlot, type);
}

VReg IRGen::emitCloneValue(VReg srcReg, TypeInfo::ConstPointer type) {
    // Pure POD small type — srcReg holds the value directly, no clone needed.
    // Types with only a move ctor (no copy ctor) also land here for enum
    // payloads; genEnumVariant handles those via move-in-place so we only
    // see them here as a fallthrough and accept the shallow-copy behavior.
    // Register-carried, not merely <= 8 bytes: a small buffer arrives (and must
    // leave) as an address, like addressOfValue treats it.
    const bool isSmall = !type->isAddressCarried();
    if (isSmall && !serveCopyCtor(type) && !types_.needsCleanup(type)) {
        return srcReg;
    }

    // Otherwise we produce an independent copy on the stack.
    //
    //  - srcReg must be an *address* to the source value. For small types
    //    it holds the value itself, so spill to a temp slot first.
    //  - destSlot is the freshly-allocated stack slot we'll return
    //    (as an address for large types, as a loaded value for small ones).
    //
    // With srcReg now an address, the copy-ctor vs no-copy-ctor branches:
    //    copyCtor              : call it, it handles everything including memcpy
    //    otherwise             : memcpy bytes, then recursive emitFieldCopy
    //          (deep-copies managed sub-fields via their own copy ctors). The
    //          default ctor must NOT run here: for a type like
    //          `struct H { string s; } constructor(H* h){ h.s = ""; }`, the
    //          ctor would clobber the just-field-copied string back to "".
    // This mirrors emitCopyConstruct's logic exactly (genVarDecl's copy-init
    // path goes through that).
    VReg destAddr = allocStackSlot(static_cast<int32_t>(type->size),
                                    static_cast<int32_t>(type->alignment));
    emitCloneInto(destAddr, srcReg, type);

    if (isSmall) {
        // Callers of emitCloneValue expect the value in a register when the
        // type is register-carried (mirror of what they passed in).
        VReg result = allocGprFor(type);
        emitLoad(result, destAddr, 0, static_cast<uint8_t>(type->size), false);
        freeGpr(destAddr);
        return result;
    }
    return destAddr;
}

void IRGen::emitCloneInto(VReg destAddr, VReg srcReg, TypeInfo::ConstPointer type) {
    // An independent copy of the value srcReg carries (the value for a register-carried
    // type, else its address), built at destAddr, whose bytes need not be initialized.
    // Building where the copy will live, rather than in a temporary copied there after,
    // also spares the reload of the copy's own stores: 16-byte loads of a value its copy
    // constructor has just written in narrower stores cannot be forwarded, and stall.
    srcReg = addressOfValue(srcReg, type);   // now an ADDRESS, not the value

    if (serveCopyCtor(type)) {
        // Zero the fresh slot before invoking the copy ctor. User-defined
        // ctors commonly write fields via assignment (`dst.f = expr;`), which
        // the compiler lowers to "destroy old + copy new" — that destroy
        // would dereference whatever poison was on the stack if we didn't
        // zero first. Same convention genVarDecl uses for declared locals.
        emitInlineZero(destAddr, type->size);
        auto* ptrType = types_.registerPointer(type);
        emitCtorToAddr(destAddr, type->copyCtor, {srcReg}, {ptrType}, type);
    } else {
        // Structural deep copy: bytewise memcpy, then recursive field copy
        // for any managed sub-fields (Array, string, nested copyable structs).
        // No default-ctor "finalizer": that would be a wrong-by-construction
        // workaround for missing copy ctors. The type checker is responsible
        // for rejecting non-copyable types at the copy site; see
        // isCopyable in type_registry.h.
        if (!types_.isCopyable(type)) {
            std::string tn(type->name.c_str());
            throw std::runtime_error(
                "ICE: emitCloneValue reached for non-implicitly-copyable type '"
                + tn + "' (has destructor but no copy constructor). The type "
                       "checker should have caught this. Define `function "
                + tn + "(" + tn + "* src) -> " + tn
                + "` or use `move(...)` at the copy site.");
        }
        emitInlineCopy(destAddr, srcReg, type);
        emitFieldCopy(destAddr, srcReg, 0, type);
    }
    freeGpr(srcReg);
}

// Helper: evaluate a primitive literal node to its int64_t bit representation
// Negate a raw literal value returned by evalPrimitiveLiteral for use in a
// static-init memcpy. For integers, a normal two's-complement negation is
// what we want. For floats/doubles, evalPrimitiveLiteral returns the bit
// pattern in an int64_t container, and int-negating those bits is a
// GARBAGE non-transformation of the underlying FP value -- we have to flip
// just the sign bit instead. Without it `const float A = -0.279208571;` at
// module scope would produce -15.0653: the int-negation twiddles the
// mantissa+exponent bits.
int64_t IRGen::negatePrimitiveLiteralValue(const Node& operandLit, int64_t value) {
    if (operandLit.kind != NodeKind::LITERAL) {
        throw std::runtime_error(
            "IRGen::negatePrimitiveLiteralValue : operand is not a LITERAL "
            "node (got NodeKind=" + std::to_string(static_cast<int>(operandLit.kind))
            + "); caller must only invoke on the literal side of a UNARY minus.");
    }
    TypeInfo::ConstPointer litType = operandLit.literal.type;
    if (litType && types_.isFloatingPoint(litType)) {
        if (litType->size == sizeof(float)) {
            uint32_t bits = static_cast<uint32_t>(value & 0xFFFFFFFFu);
            bits ^= 0x80000000u;   // flip float sign bit
            return static_cast<int64_t>(static_cast<uint32_t>(bits));
        }
        uint64_t bits = static_cast<uint64_t>(value);
        bits ^= 0x8000000000000000ull;  // flip double sign bit
        return static_cast<int64_t>(bits);
    }
    return -value;
}

int64_t IRGen::evalPrimitiveLiteral(const Node& node) {
    assert(node.kind == NodeKind::LITERAL);
    const auto& lit = node.literal;
    TypeInfo::ConstPointer litType = lit.type;

    if (litType == types_.builtins().t_bool || types_.isIntegral(litType)) {
        return evalIntLiteral(node, types_);   // the one integer-literal parser
    } else if (types_.isFloatingPoint(litType)) {
        if (litType->size == sizeof(float)) {
            const float f = static_cast<float>(evalFpLiteral(node));   // exact: already rounded to float
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof(float));
            return bits;
        } else {
            const double d = evalFpLiteral(node);
            int64_t bits;
            std::memcpy(&bits, &d, sizeof(double));
            return bits;
        }
    }
    return 0;
}

// Helper: check if node is an integer literal that fits in 32-bit signed immediate
bool IRGen::tryGetImmediate(const Node& node, int64_t& outImm) {
    if (node.kind == NodeKind::LITERAL) {
        const auto& lit = node.literal;
        TypeInfo::ConstPointer litType = lit.type;

        // Only integer types (not float/double)
        if (!litType || !types_.isIntegral(litType)) return false;

        int64_t value = evalPrimitiveLiteral(node);
        // Check if it fits in 32-bit signed range (x86 immediate constraint)
        if (value < INT32_MIN || value > INT32_MAX) return false;
        outImm = value;
        return true;
    }
    // Fall through to the more general compile-time fold so that
    // wrappers like `u64(0)` (CAST_EXPR over a LITERAL) or `-1`
    // (UNARY over a LITERAL) are still recognised as immediates.
    // Without this `if ((x & 1) == u64(0))` materialises 0 in a
    // register and emits `cmp reg, reg` instead of `cmp_ri reg, 0`,
    // which the existing CMP_RI -> TEST_RR peephole would then
    // collapse to `test reg, reg`.
    int64_t folded = 0;
    if (!tryFoldConstantInt(&node, &folded)) return false;
    if (folded < INT32_MIN || folded > INT32_MAX) return false;
    outImm = folded;
    return true;
}

// Try to statically initialize a global variable (value baked into initialData).
// Returns true if fully handled statically (no runtime init needed).
// Constant-fold a pure compile-time integer expression. Returns true
// and writes the folded value to *out if the expression is foldable
// (literal, cast-of-foldable, unary-of-foldable, binary-of-foldables);
// false otherwise. Lets `tryStaticInit` handle expressions like
// `size_t(0) - size_t(1)` so consts derived from compile-time math
// bake into initialData and are visible to compile-time evaluation
// without depending on __phorm_init having run.
bool IRGen::tryFoldConstantInt(const Node* expr, int64_t* out) {
    if (!expr) return false;
    // The shared folder (const_fold.h), with this unit's one leaf: a reference to a
    // `const` integral global folds to its value, so const-int globals work as switch
    // case labels (`case ODBC_SQL_INT:`), array sizes, and anywhere a compile-time
    // integer is required.
    //
    // And a compile-time intrinsic call folds to its value. Without it `memcpy(d, s,
    // sizeof<T>())` -- the spelling every relocating container uses -- would never meet
    // the constant-size memcpy/memset fold and stay a call through the dispatch table
    // (umap's insert pays four to twelve of them for two ints).
    auto v = foldConstInt(*expr, types_, [this](const Node& n) -> ConstLeaf {
        if (n.kind == NodeKind::IDENTIFIER) return {true, foldConstGlobalInt(n)};
        if (n.kind != NodeKind::CALL) return {false, std::nullopt};
        std::optional<ComptimeValue> cv = evalComptimeIntrinsic(n);
        if (!cv) return {false, std::nullopt};
        if (cv->isStr) return {true, std::nullopt};
        return {true, cv->i};
    });
    if (!v) return false;
    *out = *v;
    return true;
}

std::optional<ComptimeValue> IRGen::evalComptimeIntrinsic(const Node& call) {
    if (call.kind != NodeKind::CALL || !call.call.callee ||
        call.call.callee->kind != NodeKind::IDENTIFIER) return std::nullopt;
    const auto* comptime = callables_.comptimeIntrinsicFor(call);
    if (!comptime) return std::nullopt;
    return comptime->eval(call.call.callee->identifier.explicitTypeArgs, call.call.args, call.askedFrom());
}

const IRGen::GlobalInfo* IRGen::globalBoundBy(const Node& id) {
    if (id.kind != NodeKind::IDENTIFIER) return nullptr;
    auto lookup = id.moduleQualifier.empty() ? lookupVarOrGlobal(id.identifier.name)
                                             : lookupVarOrGlobal(id.identifier.name, id.moduleQualifier);
    return lookup.local ? nullptr : lookup.global;
}

const GlobalVariable* IRGen::unitGlobalBoundBy(const Node& id) {
    const GlobalInfo* g = globalBoundBy(id);
    if (!g || !(g->module.empty() || g->module == moduleName_)) return nullptr;
    const GlobalVariable* gv = ir_->globals.find(id.identifier.name);
    return gv && gv->offset == static_cast<size_t>(g->offset) ? gv : nullptr;
}

// Fold a `const` integral global reference to its compile-time value.
std::optional<int64_t> IRGen::foldConstGlobalInt(const Node& id) {
    const GlobalVariable* gv = unitGlobalBoundBy(id);
    if (!gv) {
        // Another module's: named here, or by a body of that module expanded inline here.
        const GlobalInfo* g = globalBoundBy(id);
        if (g && g->hasConstValue && types_.isIntegral(g->type)) return g->constValue;
    }
    if (!gv || !gv->isConst || !gv->type || !types_.isIntegral(gv->type))
        return std::nullopt;
    if (gv->initNode) {
        // Runtime-init const: fold its initializer expression directly.
        int64_t v = 0;
        if (tryFoldConstantInt(gv->initNode.get(), &v)) return v;
        return std::nullopt;
    }
    // Statically initialized (initNode == null per GlobalVariable): the value
    // is baked into initialData at gv->offset. Read gv->size bytes and sign/
    // zero-extend by the type's signedness -- ODBC-style codes include
    // negatives (e.g. SQL_LONGVARCHAR == -1).
    // WIDTH-TEST: the bytes must fit the int64 they are read into.
    if (gv->size == 0 || gv->size > 8 ||
        gv->offset + gv->size > ir_->globals.initialData.size())
        return std::nullopt;
    int64_t v = 0;
    std::memcpy(&v, ir_->globals.initialData.data() + gv->offset, gv->size);
    if (gv->size < 8) {
        int shift = (8 - static_cast<int>(gv->size)) * 8;
        v <<= shift;
        if (types_.isSigned(gv->type)) v >>= shift;                       // sign-extend
        else v = static_cast<int64_t>(static_cast<uint64_t>(v) >> shift);  // zero-extend
    }
    return v;
}

std::optional<double> IRGen::tryFoldConstantFp(const Node& expr) {
    return foldConstFp(expr, types_, [this](const Node& n) -> ConstFpLeaf {
        if (n.kind == NodeKind::IDENTIFIER) return {true, foldConstGlobalFp(n)};
        return {false, std::nullopt};
    });
}

std::optional<double> IRGen::foldConstGlobalFp(const Node& id) {
    const GlobalVariable* gv = unitGlobalBoundBy(id);
    if (!gv) {
        // Another module's, as in foldConstGlobalInt; constValue holds the bits at the type's width.
        const GlobalInfo* g = globalBoundBy(id);
        if (!g || !g->hasConstValue || !types_.isFloatingPoint(g->type)) return std::nullopt;
        if (g->type->size == 4) return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(g->constValue)));
        return std::bit_cast<double>(g->constValue);
    }
    if (!gv->isConst || !gv->type || !types_.isFloatingPoint(gv->type)) return std::nullopt;
    if (gv->initNode) return tryFoldConstantFp(*gv->initNode);
    if ((gv->size != 4 && gv->size != 8) || gv->offset + gv->size > ir_->globals.initialData.size()) return std::nullopt;
    if (gv->size == 4) {
        float f = 0.0f;
        std::memcpy(&f, ir_->globals.initialData.data() + gv->offset, 4);
        return static_cast<double>(f);
    }
    double d = 0.0;
    std::memcpy(&d, ir_->globals.initialData.data() + gv->offset, 8);
    return d;
}

bool IRGen::tryStaticInit(const Node* init, TypeInfo::ConstPointer type, size_t globalOffset) {
    if (!init) return false;

    // A `#run` of plain data: its value computed now, its bytes the global's. Frozen and thawed
    // at startup instead, a `const double` from `#run` would be no constant -- it would neither
    // fold nor let a loop reading it vectorize.
    if (init->kind == NodeKind::RUN_EXPR && init->runExpr.inferredType &&
        init->runExpr.inferredType->unwrap() == type->unwrap()) {
        auto bytes = plainRunBytes(*init);
        if (!bytes) return false;
        std::memcpy(ir_->globals.initialData.data() + globalOffset, bytes->data(), bytes->size());
        // The persistent comptime interpreter copied this slot, zeroed, before its #run ran
        // there: a later #run reading the global would see the zeros.
        if (comptimeInterp_) comptimeInterp_->syncOwnGlobal(globalOffset, bytes->data(), bytes->size());
        return true;
    }

    // Primitive literal: int g = 42;
    if (init->kind == NodeKind::LITERAL && types_.isNumeric(type)) {
        int64_t value = evalPrimitiveLiteral(*init);
        std::memcpy(ir_->globals.initialData.data() + globalOffset, &value, type->size);
        return true;
    }

    // Boolean literal: bool g = true;
    if (init->kind == NodeKind::LITERAL && type == types_.builtins().t_bool) {
        int64_t value = evalPrimitiveLiteral(*init);
        std::memcpy(ir_->globals.initialData.data() + globalOffset, &value, type->size);
        return true;
    }

    // Negated literal: int g = -100; float f = -0.5; double d = -1e-9;
    if (init->kind == NodeKind::UNARY &&
        init->unary.lexeme == sym::OP_MINUS &&
        init->unary.operand &&
        init->unary.operand->kind == NodeKind::LITERAL) {
        int64_t raw = evalPrimitiveLiteral(*init->unary.operand);
        int64_t value = negatePrimitiveLiteralValue(*init->unary.operand, raw);
        std::memcpy(ir_->globals.initialData.data() + globalOffset, &value, type->size);
        return true;
    }

    // Cast of literal: const u16 x = u16(0x8000);
    if (init->kind == NodeKind::CAST_EXPR &&
        init->castExpr.operand &&
        init->castExpr.operand->kind == NodeKind::LITERAL) {
        int64_t value = evalPrimitiveLiteral(*init->castExpr.operand);
        if (type->size < 8) {
            uint64_t mask = (1ULL << (type->size * 8)) - 1;
            value = static_cast<int64_t>(static_cast<uint64_t>(value) & mask);
        }
        std::memcpy(ir_->globals.initialData.data() + globalOffset, &value, type->size);
        return true;
    }

    // Constant-foldable integer expression: const size_t NPOS =
    // size_t(0) - size_t(1);  const int K = 1 << 20;  etc. Fold at
    // compile time and bake the value into initialData so the const
    // is correct everywhere — including compile-time evaluation —
    // without depending on __phorm_init having run. (Mirrors the
    // C++ constexpr / Zig comptime contract for derived consts.)
    if (types_.isIntegral(type)) {
        int64_t folded = 0;
        if (tryFoldConstantInt(init, &folded)) {
            if (type->size < 8) {
                uint64_t mask = (type->size == 8)
                    ? ~0ull
                    : ((1ULL << (type->size * 8)) - 1);
                folded = static_cast<int64_t>(static_cast<uint64_t>(folded) & mask);
            }
            std::memcpy(ir_->globals.initialData.data() + globalOffset,
                        &folded, type->size);
            return true;
        }
    }

    // Constant-foldable floating expression: const double INF = 1.0 / 0.0; const float H =
    // 1.0f / 3.0f. Computed now as the program would, so the const is an immediate where it is
    // read (setStaticConstValue) rather than a load of what __phorm_init wrote: a vector loop
    // reading INF in a select's arm would decline the conditional load.
    static const bool fpInit = kStaticInitFp.asBool();
    if (fpInit && types_.isFloatingPoint(type) && (type->size == 4 || type->size == 8)) {
        if (auto v = tryFoldConstantFp(*init)) {
            if (type->size == 4) {
                const float f = static_cast<float>(*v);
                std::memcpy(ir_->globals.initialData.data() + globalOffset, &f, 4);
            } else {
                std::memcpy(ir_->globals.initialData.data() + globalOffset, &*v, 8);
            }
            return true;
        }
    }

    // Enum variant with no payload: const OS PLATFORM = OS::Windows;
    if (init->kind == NodeKind::ENUM_VARIANT_EXPR && type->isEnum()) {
        const auto& ev = init->enumVariantExpr;
        int tag = type->getVariantTag(ev.variantName);
        if (tag >= 0 && !type->hasPayload()) {
            // Simple tag-only enum — store tag value directly
            int64_t tagValue = tag;
            std::memcpy(ir_->globals.initialData.data() + globalOffset, &tagValue, type->tagBytes());
            return true;
        }
    }

    // String literal for char* variable: char* p = "hello";
    // The rodata address is a runtime value, but we can store it as a fixup.
    // Actually, rodata addresses are resolved at init time by the interpreter,
    // so char* globals with string literal init need runtime init too.
    // However, we CAN handle this if we note that RODATA_ADDR is a pseudo-static value.
    // For simplicity, let genExpr handle it at runtime.

    // Buffer literal with all-primitive elements: int<3> b = [1, 2, 3];
    // Only handles numeric/bool element types — pointer buffers (char*<N>) with
    // string literal elements need runtime RODATA_ADDR instructions.
    if (type->isBuffer() && init->kind == NodeKind::BUFFER_LITERAL) {
        auto* elemType = type->base;
        // Pointer element types (char*<N> etc.) require runtime rodata address resolution
        if (elemType->isPointer()) return false;
        size_t elemSize = elemType->size;
        const auto& elements = init->bufferLiteral.elements;
        size_t bufferCount = type->elementCount();

        // A literal's bytes are its own type's, so in a floating buffer that must be the element's.
        auto requireElementType = [&](const Node& lit) {
            if (!types_.isFloatingPoint(elemType)) return;
            if (lit.literal.type && types_.isFloatingPoint(lit.literal.type) && lit.literal.type->size == elemSize) return;
            throw std::runtime_error("global buffer of '" + std::string(elemType->name.c_str()) + "': the literal '" +
                                     lit.literal.value.c_str() + "' at line " + std::to_string(lit.line) + ":" +
                                     std::to_string(lit.column) + " was not given the element type");
        };

        bool allStatic = true;
        for (size_t i = 0; i < elements.size() && i < bufferCount; ++i) {
            const Node& elem = *elements[i];
            if (elem.kind == NodeKind::LITERAL) {
                requireElementType(elem);
                int64_t value = evalPrimitiveLiteral(elem);
                std::memcpy(ir_->globals.initialData.data() + globalOffset + i * elemSize,
                           &value, elemSize);
            } else if (elem.kind == NodeKind::UNARY &&
                       elem.unary.lexeme == sym::OP_MINUS &&
                       elem.unary.operand &&
                       elem.unary.operand->kind == NodeKind::LITERAL) {
                requireElementType(*elem.unary.operand);
                int64_t raw = evalPrimitiveLiteral(*elem.unary.operand);
                int64_t value = negatePrimitiveLiteralValue(*elem.unary.operand, raw);
                std::memcpy(ir_->globals.initialData.data() + globalOffset + i * elemSize,
                           &value, elemSize);
            } else if (types_.isIntegral(elemType)) {
                // ANY compile-time integer, as the SCALAR path above accepts. A sized-int
                // table is written `[u8(0x01), ...]`, and `u8(0x01)` is a CAST_EXPR, not a
                // LITERAL -- without this such a table fails `allStatic`, falls back to an
                // initNode, and gets its value from __phorm_init at RUNTIME.
                //
                // THAT IS INVISIBLE AT RUNTIME AND WRONG AT COMPILE TIME. A comptime
                // consumer never runs __phorm_init, so an imported table would read as
                // ZERO there, while every runtime dump of it looks correct.
                //
                // Folding here rather than widening the kind list: `tryFoldConstantInt`
                // takes literals, casts and derived expressions together, so a table of
                // `1 << 3` bakes for the same reason `u8(1)` does.
                int64_t folded = 0;
                if (!tryFoldConstantInt(&elem, &folded)) { allStatic = false; break; }
                if (elemSize < 8) {
                    uint64_t mask = (1ULL << (elemSize * 8)) - 1;
                    folded = static_cast<int64_t>(static_cast<uint64_t>(folded) & mask);
                }
                std::memcpy(ir_->globals.initialData.data() + globalOffset + i * elemSize,
                           &folded, elemSize);
            } else {
                allStatic = false;
                break;
            }
        }
        return allStatic;
    }

    return false;
}

// Store a value (in srcReg) to a global address (in globalAddr).
// Mirrors the store logic in genVarDecl for local variables.
void IRGen::emitStoreToGlobal(VReg globalAddr, VReg srcReg, TypeInfo::ConstPointer type) {
    if (isFloatType(type)) {
        emit(Instr::movss_mr(globalAddr, 0, srcReg));
    } else if (isDoubleType(type)) {
        emit(Instr::movsd_mr(globalAddr, 0, srcReg));
    } else if (type->isBuffer()) {
        // Buffers: srcReg is always a pointer to stack data, regardless of size
        emitMemcpy(globalAddr, srcReg, type->size);
    } else if (!type->isAddressCarried()) {
        // Primitives, pointers, small structs/enums
        emitStore(globalAddr, 0, srcReg, static_cast<uint8_t>(type->size));
    } else {
        // Large value types (structs, strings, enums >8 bytes) — srcReg is a pointer
        emitMemcpy(globalAddr, srcReg, type->size);
    }
}

void IRGen::genGlobalVarDecl(const Node& decl) {
    assert(decl.kind == NodeKind::GLOBAL_VAR_DECL);
    const auto& gvd = decl.globalVarDecl;

    TypeInfo::ConstPointer type = gvd.typeInfo;
    ISymbol name = gvd.name;
    bool isConst = gvd.isConst;

    // Determine storage size
    size_t storageSize = type->size;

    // A threadlocal is laid out in this module's TLS segment instead of its
    // globals segment. Same 0-based, module-local scheme -- the per-thread
    // block is the concatenation of module TLS segments, and tlsBase[mod] does
    // for it what importBase[mod] does for globals. There is no static-init or
    // __phorm_init path to mirror here: an initializer runs lazily, per thread,
    // through `__tls_init_<name>` (below).
    if (gvd.isThreadlocal) {
        size_t tlsOffset;
        size_t found = SIZE_MAX;
        for (size_t i = 0; i < ir_->tlsGlobals.variables.size(); ++i)
            if (ir_->tlsGlobals.variables[i].name == name
                && ir_->tlsGlobals.variables[i].module.empty()) { found = i; break; }
        if (found != SIZE_MAX) {
            tlsOffset = ir_->tlsGlobals.variables[found].offset;
        } else {
            GlobalVariable gv;
            gv.name = name;
            gv.type = type;
            gv.size = storageSize;
            gv.isConst = false;
            gv.isThreadlocal = true;
            if (gvd.init) gv.initNode = gvd.init->clone();
            tlsOffset = ir_->tlsGlobals.addVariable(std::move(gv));

            // A lazily-constructed threadlocal needs a PER-THREAD guard, so
            // the guard lives in the block beside the value rather than in the
            // shared data segment. Allocated as an ordinary u8 slot in the same
            // segment so it inherits the block's layout, base resolution and
            // per-thread zeroing for free -- zero means "not yet constructed",
            // which calloc already provides on every thread.
            if (gvd.init) {
                // Register `__tls_init_<name>` NOW, at layout time, even though
                // its body is synthesized much later (after every body is
                // generated, so the initializer can call anything). A reference
                // site emits a call to it, and reference sites are generated
                // BEFORE that synthesis -- so registering late would make
                // resolution depend on which compile phases happened to have run
                // first. This is ordinary forward-reference handling: register
                // the callable here, link the body when it exists.
                // Registered under moduleName_ -- the SAME module symbol the
                // synthesizer later passes to finalizeFunction, which links a
                // body to an existing (name, module) callable. Registering
                // under a different symbol (globalOwner's NO_MODULE sentinel
                // vs an empty moduleName_) would produce two callables: the call
                // site would bind the bodyless one and fail at link time.
                ISymbol initName =
                    ISymbol::intern(std::string("__tls_init_") + name.c_str());
                // registerMangledFunction with the RAW name, which is exactly
                // what finalizeFunction does when it later finds no existing
                // callable -- so the body links to THIS entry instead of
                // creating a second one keyed differently.
                if (!callables_.get(initName, moduleName_)) {
                    TypeInfo::Signature sig;
                    sig.push_back(types_.builtins().t_void);
                    sig.push_back(types_.builtins().t_byte_ptr);
                    callables_.registerMangledFunction(initName, std::move(sig),
                                                       moduleName_);
                }

                size_t varIdx = ir_->tlsGlobals.variables.size() - 1;
                GlobalVariable guard;
                guard.name = ISymbol::intern(std::string("__tlsguard_") + name.c_str());
                guard.type = types_.get(ISYM("u8"), sym::BUILTIN);
                guard.size = 1;
                guard.isConst = false;
                guard.isThreadlocal = true;
                size_t guardOff = ir_->tlsGlobals.addVariable(std::move(guard));
                ir_->tlsGlobals.variables[varIdx].tlsGuardOffset =
                    static_cast<int32_t>(guardOff);
            }
        }
        GlobalInfo info;
        info.offset = static_cast<int32_t>(tlsOffset);
        info.type = type;
        info.isConst = false;
        info.isThreadlocal = true;
        for (const auto& gv : ir_->tlsGlobals.variables)
            if (gv.name == name && gv.module.empty()) {
                info.tlsGuardOffset = gv.tlsGuardOffset;
                break;
            }
        declareGlobal(name, ISymbol(), info);
        return;
    }

    // Idempotent placement on the shared segment: comptime eval and the main compile share ctx.globals
    // and BOTH process this GLOBAL_VAR_DECL, so a naive addVariable appends a duplicate own global -- the
    // bodies then bake GLOBAL_ADDR disps against one copy, and a clean (single-copy) owner/spec has no
    // global at that offset. Reuse an existing same-name own slot; the
    // init still runs below on that slot.
    size_t offset;
    size_t varIdx;
    {
        size_t found = SIZE_MAX;
        for (size_t i = 0; i < ir_->globals.variables.size(); ++i)
            if (ir_->globals.variables[i].name == name && ir_->globals.variables[i].module.empty()) {
                found = i; break;
            }
        if (found != SIZE_MAX) {
            offset = ir_->globals.variables[found].offset;
            varIdx = found;
        } else {
            GlobalVariable gv;
            gv.name = name;
            gv.type = type;
            gv.size = storageSize;
            gv.isConst = isConst;
            offset = ir_->globals.addVariable(std::move(gv));   // zero-filled
            varIdx = ir_->globals.variables.size() - 1;
        }
    }
    // Try static initialization first (on the resolved slot -- new OR reused; idempotent on a reused one)
    bool isStatic = false;
    if (gvd.init) {
        isStatic = tryStaticInit(gvd.init.get(), type, offset);

        if (!isStatic) {
            // Only a function declaration supplies a static dispatch slot.
            // A callable variable needs a runtime read and, for closures,
            // an independent copy of its environment.
            if (gvd.init->kind == NodeKind::IDENTIFIER && types_.isCallable(type) &&
                gvd.init->identifier.resolvedFunction) {
                const CallableInfo* target = gvd.init->identifier.resolvedFunction;
                ir_->globals.variables[varIdx].externInitName = qualifiedCallName(target);
                isStatic = true;  // Handled by interpreter's extern resolution
            } else {
                // Clone the AST for runtime init in __phorm_init
                ir_->globals.variables[varIdx].initNode = gvd.init->clone();
            }
        }
    }
    // No-init globals: the static segment is zero-filled at program start —
    // bare `T g;` requires no runtime init under the zero-init-everywhere
    // model. No implicit default constructor; the user opts in via
    // `T g = T(args);` when they want a constructor to run.

    // Track in IRGen's global map
    GlobalInfo info;
    info.offset = static_cast<int32_t>(offset);
    info.type = type;
    info.isConst = isConst;
    // Carry the VALUE when it is a const the static initializer already wrote into the
    // segment, so `emitLoadGlobal` can hand back an immediate instead of an address plus
    // a load. Conditions, each load-bearing:
    //   isConst     -- a mutable global's data is a starting value, not its value.
    //   isStatic    -- `tryStaticInit` SUCCEEDED, so `initialData` holds the bytes. A
    //                  const with a runtime `initNode` has zeros here and folding it
    //                  would bake 0; that is the whole reason this is not keyed on
    //                  `isConst` alone.
    //   integral, size 1..8, not a pointer -- the immediate path is `mov_ri` on a GPR;
    //                  or a float / double, materialized as an FP literal is.
    //   in-range offset -- a partial segment would otherwise read past the buffer.
    setStaticConstValue(info, isStatic, offset, ir_->globals.initialData);
    declareGlobal(name, ISymbol(), info);  // local global — empty module
}

void IRGen::setStaticConstValue(GlobalInfo& info, bool isStatic, size_t offset,
                                const std::vector<char>& data) const {
    const TypeInfo::ConstPointer type = info.type;
    if (info.isConst && isStatic && type && offset + type->size <= data.size()) info.staticData = &data;
    // WIDTH-TEST: an integral constant's bytes must fit the int64 it becomes; a float or a
    // double is its bits, which emitLoadGlobal materializes as an FP literal's are.
    const bool fp = type && types_.isFloatingPoint(type) && (type->size == 4 || type->size == 8);
    if (!(info.isConst && isStatic && type && !type->isPointer() && (types_.isIntegral(type) || fp) &&
          type->size >= 1 && type->size <= 8 && offset + type->size <= data.size()))
        return;
    uint64_t raw = 0;
    std::memcpy(&raw, data.data() + offset, type->size);
    if (fp) {
        info.constValue = static_cast<int64_t>(raw);
        info.hasConstValue = true;
        return;
    }
    // Re-establish the declared width the same way a load of it would: the value is
    // about to stand in for `emitLoad(..., size, isSigned)`, so it has to agree with
    // what that would have produced.
    info.constValue = narrowToWidth(static_cast<int64_t>(raw),
                                    static_cast<uint8_t>(type->size),
                                    types_.isSigned(type));
    info.hasConstValue = true;
}

// ============================================================================
// Stack Layout
// ============================================================================

int32_t IRGen::allocStack(int32_t size, int32_t align) {
    // A null currentFunc_ here is a broken invariant, not user input: some
    // synthesis path nulled it mid-function and did not restore it, so the
    // caller allocates a frame slot with no frame to charge it to. Unchecked, it
    // faults on the `currentFunc_->stackSize` store below -- an access violation
    // deep in IRGen with nothing naming the culprit. See synthesizeLifecycle's
    // savedFunc dance for the shape of the guard a caller is supposed to have.
    if (!currentFunc_)
        throw std::runtime_error(
            "IRGen::allocStack: currentFunc_ is null (size=" + std::to_string(size) +
            ", align=" + std::to_string(align) + "), last cleared by " +
            currentFuncNulledBy_ + ". A synthesis path nulled currentFunc_ "
            "mid-function without restoring it -- see synthesizeLifecycle's "
            "savedFunc.");
    // Stack grows downward (negative offsets from FP)
    stackOffset_ -= size;
    // Align DOWN to boundary (for negative offsets, use bitwise AND for power-of-2 alignment)
    // C++ division rounds toward zero, but we need to round toward negative infinity
    stackOffset_ = stackOffset_ & ~(align - 1);
    currentFunc_->stackSize = std::max(currentFunc_->stackSize, static_cast<size_t>(-stackOffset_));
    return stackOffset_;
}

int32_t IRGen::allocSlotFor(TypeInfo::ConstPointer type) {
    return allocSlotAligned(type, static_cast<int32_t>(type->alignment));
}

int32_t IRGen::allocSlotAligned(TypeInfo::ConstPointer type, int32_t align) {
    const int32_t size = static_cast<int32_t>(type->size);
    if (!startsOnCacheLine(type)) return allocStack(size, align);
    const int32_t slot = allocStack(size, static_cast<int32_t>(kCacheLineBytes));
    allocStack(kLineSlack, 8);
    lineSlots_.insert(slot);
    return slot;
}

// alignLocals moves every local it finds recorded with such a type, so a slot recorded without
// the spare bytes would be moved onto its neighbour.
void IRGen::requireLineSlot(int32_t slot, TypeInfo::ConstPointer type) const {
    if (startsOnCacheLine(type) && !lineSlots_.count(slot))
        throw std::logic_error("IRGen: the slot at " + std::to_string(slot) + " of type '" + type->name.c_str() +
                               "' was not allocated by allocSlotFor");
}

VReg IRGen::allocStackSlot(int32_t size, int32_t align) {
    // Allocate stack space and return a register holding the address
    int32_t offset = allocStack(size, align);
    VReg addrReg = allocGprWord();
    emitFrameAddr(addrReg, offset);
    return addrReg;
}

// AN INITIALIZER WHOSE TYPE IS A POINTER TO THE VARIABLE'S TYPE IS AUTO-DEREFERENCED, so the value
// is BORROWED from the pointee and must be copied, whatever the expression's shape: a call
// returning `T*`, a `T*` variable, a field holding one. Recognising only the call would let
// `V out = p;` with `p` a `V*` take a bitwise copy that shares the pointee's buffers, and both
// would be freed.
bool IRGen::initIsBorrowOfType(const Node& init, TypeInfo::ConstPointer type) {
    TypeInfo::ConstPointer initType = getExprType(init);
    if (initType && initType->isPointer() && initType->base == type) return true;
    if (init.kind != NodeKind::CALL) return false;
    const CallableInfo* callable = init.call.resolvedCallable;
    if (!callable || callable->signature.empty()) return false;
    TypeInfo::ConstPointer retType = callable->signature[0];
    return retType && retType->isPointer() && retType->base == type;
}

IRGen::Home IRGen::aliasNrvoOrAllocStack(ISymbol name, TypeInfo::ConstPointer type) {
    // Two flavours of "alias to a caller-provided destination":
    //   1. Function-wide NRVO (scanForNRVO marked this name as the
    //      single-returned local; alias to hiddenRetPtrVReg).
    //   2. Block-expression NRVO (genBlockExpr set this name as the
    //      trailing identifier and blockNrvoDest_ to the block's
    //      destination; alias to it).
    // Both require a by-memory result (small types travel by value through GPRs and
    // have no caller-allocated slot to point at).
    // The function's NRVO local is declared by the function's own body, never by an inlined
    // one: the match is BY NAME, so otherwise png_encode's `out` would claim the inlined
    // _zlib_stream's `string out`, building it straight into png_encode's return slot over its own.
    bool isFuncNrvoVar = inlineStack_.empty() && nrvoEligible_ && name == nrvoVarName_ &&
                         type->returnByAddress();
    if (isFuncNrvoVar) {
        traceDestSlot(name.c_str(), "aliases (function NRVO, the return slot)", returnSlotPtr());
        return Home::ofRegister(returnSlotPtr(), type, true);
    }
    // 3. INLINE NRVO. An inlined callee's single-returned local, aliased to the
    //    slot the expansion will hand back. Without it the local gets its own
    //    stack slot and the inlined `return it` memcpy's the WHOLE aggregate into
    //    the return slot -- `end(omap)` returning a 328-byte POD iterator would pay
    //    that on every expansion. `scanForNRVO` cannot cover this: it runs once per real function, and
    //    an inlined body is never one.
    //
    //    NO `needsCleanup` REQUIREMENT, deliberately, unlike flavour 1. That gate
    //    is about ownership transfer, and this elision is about a copy nobody can
    //    observe: the destination is the slot the expansion returns, so writing the
    //    local there directly is what flavour 1 does for a real call's hidden
    //    return pointer. The cleanup-free aggregates, `OMapIter` among them, are
    //    exactly the cases that would pay.
    //    Every address-carried result has that slot (beginInlineExpansion), a
    //    <= 8-byte buffer included, so the alias follows carriage too.
    if (!inlineStack_.empty() && type->isAddressCarried()) {
        const InlineContext& ictx = inlineStack_.back();
        if (ictx.nrvoVarName.index() && name == ictx.nrvoVarName &&
            ictx.resultReg != NO_REG && !ictx.isXmmResult) {
            return Home::ofRegister(ictx.resultReg, type, true);
        }
    }
    bool isBlockNrvoVar = !blockNrvoName_.empty() && name == blockNrvoName_
                          && blockNrvoDest_.addr != NO_REG && type->returnByAddress();
    if (isBlockNrvoVar) {
        // The home is the block's destination; the declaration's init is then built in it
        // (homeDestForInit hands the home on as its destination).
        traceDestSlot(name.c_str(), "aliases (block-expression NRVO)", blockNrvoDest_.addr);
        return Home::ofRegister(blockNrvoDest_.addr, type, true);
    }
    const int32_t slot = allocSlotFor(type);
    // THE one place a var-decl's own slot is claimed, so the layout marker belongs
    // here rather than in each per-type branch of genVarDecl: this covers structs,
    // enums and any future kind in a single call. NRVO needs no separate check --
    // that path returns `true` above, having aliased the CALLER's slot, whose layout
    // is not this frame's to describe. Buffers claim theirs here too, and a buffer is
    // the indexable object: without the marker an `a[i]` into a local buffer has no
    // extent and cannot be separated from anything.
    emitSlotLayoutMarker(slot, type);
    return Home::ofSlot(slot, type, false);
}

VReg IRGen::slotAddrReg(const Home& home) {
    // Every NRVO flavour holds the destination address in a register.
    if (home.inRegister()) return home.reg;
    VReg r = allocGprWord();
    emitFrameAddr(r, home.slot);
    return r;
}

// The slot at `offset` holds an owned temporary of `type`: its STACK_ALLOC goes in
// tempScopeId(), which then has an owned slot (so a statement scope is kept), and under
// PHORM_VERIFY the expression making it is recorded for the borrow frame audit.
int64_t IRGen::markOwnedTemp(int32_t offset, TypeInfo::ConstPointer type) {
    const int64_t scopeId = tempScopeId();
    requireLineSlot(offset, type);
    emit(Instr::stack_alloc(offset, scopeId, type));
    scopesWithOwnedSlots_.insert(scopeId);
    // Recorded even with no expression (null maker, not compared): a caller that knows the
    // maker better sets it on this record (scopeTemporaries).
    if (borrowFrameAuditEnabled()) frameAudit_.temps.push_back({innermostGenExpr(), scopeId});
    return scopeId;
}

int32_t IRGen::allocOwnedSlot(TypeInfo::ConstPointer type) {
    // Allocate stack space for a typed value. If the type needs cleanup,
    // emit a STACK_ALLOC marker so drop elaboration will destroy the slot's
    // contents at scope exit; a producer reports the slot as its value's owner
    // (ownedSlotOf) so the consumer can emit a CONSUME_SLOT when it takes ownership
    // (e.g. genVarDecl binding the value to a variable). Centralised so
    // individual emit sites don't have to remember the marker invariant.
    int32_t offset = allocSlotFor(type);
    if (types_.needsCleanup(type)) {
        // THE SLOT IS TAGGED WITH tempScopeId(): the enclosing statement's
        // temporary scope when made directly at statement level, else the
        // innermost scope, which is only the right owner while "end of scope"
        // still means "end of the full expression". Phorm's rule is the latter
        // (reference ch07, Temporary Lifetime), and a leak or late destruction
        // here is a place the two come apart. The statement scope closes one such
        // case; two others are closed elsewhere:
        //
        //  - A temp inside a TERNARY arm or a short-circuit RHS: its defBlock
        //    does not dominate the scope's SCOPE_END, so drop elaboration would
        //    refuse the drop. regionExitsForDeadSlot (drop_elaboration) finds
        //    where the arm's region really ends and drops at every exit of it (a
        //    repeat drop is a null-drop, which Phorm's RAII contract requires).
        //  - A temp in a LOOP CONDITION or ADVANCE: the defBlock DOES dominate
        //    the scope end, so exactly one drop is placed while the condition
        //    rebuilds the slot every iteration. Not expressible as a region-exit
        //    question, because the region's exit IS the scope end, so IRGen
        //    handles it: emitScopedCond / the advance scope in emitLoop give the
        //    condition a scope of its own.
        //
        // scripts/selftests/drop_temps_selftest.phorm balances live allocations
        // across all fifteen shapes, and is the file to extend before touching
        // any of this.
        //
        // What does NOT fix the ternary case: hoisting THIS marker to the scope
        // anchor (the CONSUME_SLOT recording an ownership transfer stays at the
        // original site, no longer dominates the drop, and the value
        // double-frees); relaxing drop elaboration's dominance check for
        // zero-inited slots (the zero-init is not reliably in place on the paths
        // that check rejects); a scope per ternary branch (it re-parents every
        // allocation made inside the branch, including values that outlive it --
        // a condition's scope is different, since nothing a condition makes
        // outlives it); synthesising a merge destination in genIfExpr (wrong
        // values).
        const int64_t scopeId = markOwnedTemp(offset, type);
        // Zero-init the slot so drop elaboration's DROP is a safe null-drop on
        // any control-flow path that reaches it before the slot is populated
        // -- e.g. an inline body that #returns early (the `!` operator's error
        // branch) before storing its result. This is the universal-init
        // contract every managed local already follows; a compiler-owned temp
        // must honor it too, or the JIT drops garbage managed pointers (the
        // interpreter's zeroed stack merely hides it). Cheap: the subsequent
        // store overwrites the zeros.
        //
        // The zero-init must DOMINATE every SCOPE_END where the drop fires. Drop
        // elaboration is lexical, not path-sensitive: once a STACK_ALLOC appears
        // in a scope, the slot is dropped at ALL of that scope's SCOPE_ENDs.
        // When the slot is constructed in a sub-block that does NOT dominate the
        // scope's exits (the RHS of a short-circuit ||/&&, a ternary operand),
        // emitting the zero-init at the construction site leaves the slot as
        // 0xCC poison on the short-circuit path, and the unconditional
        // scope-exit DROP then frees a garbage pointer. Anchor the zero-init in
        // the scope's begin-block instead -- it dominates every SCOPE_END of the
        // scope and re-executes each loop activation. Do this even when the
        // begin-block IS the current block: a short-circuit ||/&& in an `if`/
        // `while` CONDITION is lowered in branch context, emitting each operand's
        // intra-block `jne`/`je` short-circuit into the SAME block, so a later
        // operand's temp is constructed after an intra-block branch. Left at its
        // construction site the zero-init would sit after that branch and not
        // dominate the branch target. Placing it right after SCOPE_BEGIN precedes
        // every construction and every branch, so it also cannot clobber a
        // trailing branch's flags.
        BasicBlock* anchor = tempScopeAnchor();
        size_t sbIdx = 0;
        bool hoist = false;
        if (anchor) {
            for (size_t k = 0; k < anchor->instructions.size(); ++k) {
                const auto& in = anchor->instructions[k];
                if (in.op == OpRegistry::SCOPE_BEGIN && in.imm == scopeId) {
                    sbIdx = k;
                    hoist = true;
                    break;
                }
            }
        }
        if (kVarscopeDebug) {
            // Where the zero-init went and why: a slot zeroed in its construction block, not at
            // its scope's begin, is a slot whose drop at that scope's end is refused when the
            // block does not dominate it (a ternary arm, a short-circuit operand).
            std::string ids;
            if (anchor)
                for (const auto& in : anchor->instructions)
                    if (in.op == OpRegistry::SCOPE_BEGIN) ids += " " + std::to_string(in.imm);
            fprintf(stderr, "[VAR] owned temp [rbp%+d] %s: scope %lld, %s (anchor %s, its SCOPE_BEGINs:%s; current %s)\n",
                    offset, type->name.c_str(), static_cast<long long>(scopeId),
                    hoist ? "zeroed at the scope's begin" : "zeroed where it is made",
                    anchor ? anchor->label.c_str() : "none", ids.empty() ? " none" : ids.c_str(),
                    currentBlock_ ? currentBlock_->label.c_str() : "none");
        }
        BasicBlock* savedBlock = currentBlock_;
        BasicBlock* dest = hoist ? anchor : currentBlock_;
        size_t before = dest->instructions.size();
        currentBlock_ = dest;
        VReg slotAddr = allocGprWord();
        emitFrameAddr(slotAddr, offset);
        emitInlineZero(slotAddr, type->size);
        freeGpr(slotAddr);
        currentBlock_ = savedBlock;
        if (hoist) {
            // Move the just-appended marker + zero-init range to right after
            // SCOPE_BEGIN.
            auto& ins = anchor->instructions;
            std::rotate(ins.begin() + sbIdx + 1, ins.begin() + before, ins.end());
        }
    }
    emitSlotLayoutMarker(offset, type);
    return offset;
}

int32_t IRGen::ownedSlotOf(int32_t slot, TypeInfo::ConstPointer type) const {
    return types_.needsCleanup(type) ? slot : INT32_MIN;
}

// See the declaration. ONE predicate and ONE rationale for every site that claims a
// composite local slot -- there are five, and a hand-repeated `size > 8 &&
// !needsCleanup` at each would drift.
void IRGen::emitSlotLayoutMarker(int32_t stackOffset, TypeInfo::ConstPointer type) {
    // SELF-FILTERING so callers need no condition of their own: a cleanup type
    // already got a real marker from the caller, and re-emitting would double-track
    // it in drop elaboration.
    // Anything carried by its address has a layout worth describing -- a buffer of any
    // size included, since it is indexed like any buffer. A register-carried value of an
    // ODD size (3, 5, 6 or 7 bytes) has one too: emitStore writes it to its slot in
    // pieces, each chunk at its own byte address, and slot ids ARE byte addresses, so
    // without a marker nothing says the chunks are one object. Its address escaping to a
    // call then escaped the first chunk alone, and DSE deleted the last chunk's store as
    // unread (a 5-bool struct returned in RAX lost its fifth field under the JIT at -O2).
    // Any other register-carried value is one store wide and not an indexed object.
    if (!type) return;
    const bool piecewise = type->size > 0 && type->size < 8 && (type->size & (type->size - 1)) != 0;
    if (!type->isAddressCarried() && !piecewise) return;
    if (types_.needsCleanup(type)) return;         // the owning path already marked it

    // A LAYOUT MARKER FOR A SLOT DROP ELABORATION DOES NOT OWN. `STACK_ALLOC` is a
    // SKIP pseudo-op -- `stackAllocDesc()` is `makeSkipDesc(..., side=true, ...)`
    // with `handle_skip` -- so it emits no machine code and costs nothing at
    // runtime, while `side=true` keeps DCE from removing it before the SSA pipeline
    // reads it.
    //
    // WHY EMIT ONE AT ALL: its `(offset, type)` pair is the ONLY record of a stack
    // object's layout anywhere in the IR. `Local` slot ids are byte ADDRESSES rather
    // than object numbers, so without a marker nothing says where one object ends
    // and the next begins -- and alias analysis needs exactly that to bound an
    // INDEXED access (`MemoryLocation::maxSize`, gcc's `ao_ref::max_size`) and so
    // separate `it.stack[d]` from a fixed field of the same object.
    //
    // Drop elaboration IGNORES these: it filters STACK_ALLOC at INGESTION on the
    // same `needsCleanup` predicate used above, so they are not tracked, not added
    // to `structMarkerOffsets_`, and get no suspend checkpoint. Deliberately no
    // zero-init and no `scopesWithOwnedSlots_` bookkeeping either -- there is
    // nothing here to reclaim.
    requireLineSlot(stackOffset, type);
    emit(Instr::stack_alloc(stackOffset, currentScopeId(), type));
}

void IRGen::traceDestSlot(const char* who, const char* what, VReg dest) {
    static const bool trace = kTraceDestSlot.asBool();
    if (!trace) return;
    const Node* at = innermostGenExpr();
    std::fprintf(stderr, "[dest-slot] %s line %d: %s %s r%u\n",
                 currentFunc_ ? currentFunc_->name.c_str() : "<none>", at ? at->line : 0, who, what,
                 dest.num());
}

void IRGen::checkDestType(const Dest& dest, TypeInfo::ConstPointer type, const char* who) {
    if (dest.addr == NO_REG || !dest.type || !type) return;
    if (dest.type->unwrap() == type->unwrap()) return;
    throw std::logic_error(std::string("IRGen: ") + who + " would build a '" + type->name.c_str() +
                           "' in a destination given for a '" + dest.type->name.c_str() + "' in " +
                           (currentFunc_ ? currentFunc_->name.c_str() : "<none>"));
}

VReg IRGen::acquireValueSlot(TypeInfo::ConstPointer type, const Dest& dest, bool& builtInCallerDest,
                             int32_t& slotOffset) {
    // Build directly into the caller's destination when one was handed over and
    // the value is returned by address. Mirrors prepareCallResult for a regular
    // CALL and the direct-return path in genEnumVariant.
    if (dest.addr != NO_REG && type->returnByAddress()) {
        checkDestType(dest, type, "a literal or constructor");
        builtInCallerDest = true;
        slotOffset = INT32_MIN;
        traceDestSlot("acquireValueSlot", "builds in", dest.addr);
        return dest.addr;   // the caller owns / drop-tracks the slot
    }
    // Otherwise a fresh owned temp. allocOwnedSlot emits the STACK_ALLOC marker
    // (+ dominating zero-init) for needsCleanup types so drop-elab reclaims it.
    builtInCallerDest = false;
    slotOffset = allocOwnedSlot(type);
    VReg reg = allocGprWord();
    emitFrameAddr(reg, slotOffset);
    return reg;
}

VReg IRGen::emitOwnedSourceSlot(const Node& source, TypeInfo::ConstPointer sourceType) {
    // Evaluate the owned-temp source into a register/address, then move its
    // value into a loop-owned slot that drop elaboration destroys once at
    // scope exit. Returns the slot's address (LEA) for begin/end to borrow.
    // If evaluating the source materialised its own owned slot (e.g. a nested
    // struct literal), its Value says so: its value moves into our slot, so it must
    // be CONSUME_SLOT'd afterwards to avoid a double drop.
    const Value source_ = genValue(source, sourceType, NO_REG, noDest());
    VReg val = source_.reg;
    consumeTemporary(val);
    int32_t srcOwnedSlot = source_.slot;

    // Our slot is owned by drop elaboration (it drops at scope exit), NOT by an enclosing
    // binding: nothing reports it as a value's owner, so nobody CONSUME_SLOTs it.
    int32_t slot = allocOwnedSlot(sourceType);

    // `val` is the source's value in genExpr's form: its ADDRESS when address-carried,
    // an owning 8-byte buffer (`int[]<1>`) included -- storing that as the value would leave
    // the slot holding a stack address, which the loop's drop would then free.
    // Never a `T&&`: the checker refuses one as a for-each source (not iterable).
    if (sourceType->isRvalueRef())
        throw std::logic_error("emitOwnedSourceSlot: a T&& loop source reached IRGen");
    const bool valIsAddress = sourceType->isAddressCarried();
    if (!valIsAddress) {
        emitStore(physGpr(x64::RBP), slot, val, static_cast<uint8_t>(sourceType->size));
        freeGpr(val);
    } else {
        VReg destAddr = allocGprWord();
        emitFrameAddr(destAddr, slot);
        emitMemcpy(destAddr, val, sourceType->size);
        freeGpr(destAddr);
        freeGpr(val);
    }
    if (srcOwnedSlot != INT32_MIN) {
        emit(Instr::consume_slot(srcOwnedSlot));
    }

    VReg addr = allocGprWord();
    emitFrameAddr(addr, slot);
    return addr;
}

// ============================================================================
// Temporary Tracking
// ============================================================================

void IRGen::trackTemporary(VReg reg, TypeInfo::ConstPointer type) {
    // Track any statement-level temporary whose type needs cleanup — either
    // a user-defined destructor OR any droppable field/payload reached via
    // field recursion (enums with string payloads, structs with umap
    // fields, etc.). dropTemporaries() handles both cases below.
    if (reg != NO_REG && type && types_.needsCleanup(type)) {
        const Node* maker = borrowFrameAuditEnabled() ? innermostGenExpr() : nullptr;
        static const bool dumpAudit = kDumpBorrowFacts.asBool();
        if (dumpAudit && borrowFrameAuditEnabled() && !maker) {
            // A temporary made with no expression on genNodes_: a generation path that does
            // not go through genExpr, which the borrow frame audit cannot attribute.
            std::string chain;
            for (const Node* n : genNodes_) chain += std::string(" ") + nodeKindName(n->kind);
            std::fprintf(stderr, "[borrow-audit] pending %s with no expression in '%s', generating:%s\n",
                         type->name.c_str(), currentFunc_ ? currentFunc_->name.c_str() : "?", chain.c_str());
        }
        pendingTemporaries_.push_back({reg, type, maker});
    }
}

// The expression that made pending temporary `reg`, or null (not pending, or not audited).
const Node* IRGen::pendingMakerOf(VReg reg) const {
    for (const PendingTemporary& t : pendingTemporaries_)
        if (t.reg == reg) return t.maker;
    return nullptr;
}

// A pending temporary was just moved into an owned slot (its record the one past `recordsBefore`):
// the slot's maker is the expression that made the value, not whatever is being generated now.
void IRGen::rehomedTemporary(size_t recordsBefore, const Node* maker) {
    if (!borrowFrameAuditEnabled()) return;
    if (frameAudit_.temps.size() != recordsBefore + 1)
        throw std::logic_error("borrow frame audit: a re-homed temporary's owned slot was not recorded");
    frameAudit_.temps.back().first = maker;
}

const Node* IRGen::innermostGenExpr() const {
    for (auto it = genNodes_.rbegin(); it != genNodes_.rend(); ++it)
        if ((*it)->kind < NodeKind::EXPR_STMT) return *it;   // past the statements
    return nullptr;
}

// Track a statement temporary ONLY when nothing else already owns it.
//
// An ADDRESS-CARRIED value (larger than 8 bytes, or a buffer of any size) lives in
// a stack slot that `allocOwnedSlot` marked with STACK_ALLOC, and drop elaboration
// destroys that slot at scope exit. Tracking it here as well means
// `dropTemporaries()` destroys it at statement end TOO -- two destructors over the
// same bytes, and the second frees an already-freed pointer. A `size <= 8` test
// would track an 8-byte buffer's slot ADDRESS as if it were the value.
//
// One function so the call-result site and the ternary's merge site cannot
// disagree: `c ? f(...) : g(...)` with a >8-byte owned result would otherwise
// double-free as soon as drop elaboration emits the slot's DROP.
void IRGen::trackTemporaryIfUnowned(VReg reg, TypeInfo::ConstPointer type) {
    if (type && !type->isAddressCarried()) trackTemporary(reg, type);
}

void IRGen::consumeTemporary(VReg reg) {
    // Remove from pending temporaries (ownership transferred to variable)
    auto it = std::remove_if(pendingTemporaries_.begin(), pendingTemporaries_.end(),
        [reg](const PendingTemporary& t) { return t.reg == reg; });
    pendingTemporaries_.erase(it, pendingTemporaries_.end());
}

bool IRGen::isPendingTemporary(VReg reg) const {
    for (const PendingTemporary& t : pendingTemporaries_) {
        if (t.reg == reg) return true;
    }
    return false;
}

bool IRGen::takeTemporary(VReg reg) {
    size_t before = pendingTemporaries_.size();
    consumeTemporary(reg);
    return pendingTemporaries_.size() != before;
}

bool IRGen::takeOwnership(const Value& v) {
    const bool temp = takeTemporary(v.reg);
    return temp || v.held == Held::Slot;
}

bool IRGen::producedOwned(const Node& expr, const Value& v) {
    if (isOwnedExpression(expr.kind)) return true;
    if (expr.kind == NodeKind::IF_EXPR || expr.kind == NodeKind::BLOCK_EXPR) return takeOwnership(v);
    return false;
}

void IRGen::dropTemporaries(size_t fromIndex, const Node& frame) {
    emitTemporaryDrops(fromIndex, &frame);
    if (fromIndex < pendingTemporaries_.size()) pendingTemporaries_.resize(fromIndex);
}

void IRGen::emitTemporaryDrops(size_t fromIndex, const Node* frame) {
    // Emit cleanup for pending temporaries that were NOT consumed by an
    // enclosing variable binding or argument transfer.
    //
    // `fromIndex` is a WATERMARK: only temporaries created after it are this
    // statement's to destroy. It exists because statements NEST inside
    // expressions -- a backtick interpolation expands to a block expression, so
    // its inner statements each reach genStmt and each end here, while an
    // argument of the ENCLOSING call may already be pending and still unused.
    //
    // Without the watermark that inner statement would destroy the outer
    // expression's temporary: in `show(mk(), `title`)`, where mk() returns an
    // array of structs holding arrays, the interpolation's first inner statement
    // would drop the handle stored for the call, and the call would read freed
    // memory -- silently wrong data (the nested arrays read as empty) rather than
    // a crash.
    if (fromIndex > pendingTemporaries_.size()) fromIndex = pendingTemporaries_.size();
    // Newest first: temporaries are destroyed in reverse order of construction, as in C++
    // and as drop elaboration's LIFO destroys the slot-held ones.
    for (size_t i = pendingTemporaries_.size(); i-- > fromIndex; ) {
        const auto& temp = pendingTemporaries_[i];
        VReg dropReg = temp.reg;
        if (temp.maker && frame && borrowFrameAuditEnabled()) frameAudit_.dropped.push_back({temp.maker, frame});

        // Register-carried: temp.reg holds the VALUE. Spill to a stack slot
        // and operate on the slot's address.
        // Address-carried (> 8 bytes, or any buffer): temp.reg already holds
        // the ADDRESS of the value (a stack slot or hidden-return pointer).
        // A handle (closure, coroutine, actor) is dropped by its VALUE: the DROP's own
        // expansion spills it and passes that slot (drop_elaboration's DROP ABI), so a
        // second spill here would hand the destructor the address of an address.
        if (!temp.type->isAddressCarried() && !types_.isHandle(temp.type)) {
            VReg tmpSlot = allocStackSlot(static_cast<int32_t>(temp.type->size),
                                          static_cast<int32_t>(temp.type->alignment));
            // The value's own width: an 8-byte store into a smaller slot overwrites its
            // neighbour (a 4-byte struct's spill reached the next temporary's tag byte).
            emitStore(tmpSlot, 0, temp.reg, static_cast<uint8_t>(temp.type->size));
            dropReg = tmpSlot;
        }

        if (types_.hasDestructor(temp.type)) {
            // Explicit user destructor — single DROP dispatches to it.
            emit(Instr::drop(dropReg, temp.type, 0));
        } else {
            // No user destructor but needsCleanup is true via a field or
            // payload that has its own cleanup. Recurse so the element
            // drops reach every managed sub-field.
            emitFieldDestructors(dropReg, 0, temp.type);
        }
    }
}

// Hands a statement's pending temporaries to the enclosing scope instead of dropping them
// (a VAR_DECL with extendTemporaries). Each moves into an owned slot of that scope, which
// drop elaboration destroys at every exit of it -- a `return` or `break` out of the loop
// included, which a drop deferred to the end of the enclosing statement would miss.
void IRGen::scopeTemporaries(size_t fromIndex) {
    if (fromIndex > pendingTemporaries_.size()) fromIndex = pendingTemporaries_.size();
    // The slots are the scope's: nothing reports them as a value's owner.
    for (size_t i = fromIndex; i < pendingTemporaries_.size(); ++i) {
        const auto& temp = pendingTemporaries_[i];
        if (temp.type->isAddressCarried())   // only trackTemporaryIfUnowned adds, and it refuses these
            throw std::logic_error("scopeTemporaries: an address-carried temporary was pending");
        const size_t audited = frameAudit_.temps.size();
        const int32_t slot = allocOwnedSlot(temp.type);
        rehomedTemporary(audited, temp.maker);
        emitStore(physGpr(x64::RBP), slot, temp.reg, static_cast<uint8_t>(temp.type->size));
    }
    pendingTemporaries_.resize(fromIndex);
}

// ============================================================================
// Pre-pass Analysis: Variables Requiring Stack Allocation
// ============================================================================

// Driver: walk the AST iteratively. This scan is a pure collector into
// `varsNeedingStack_`, so visit ORDER carries no meaning and an explicit stack
// is a faithful replacement for the recursion, which at one call per AST level
// and 80 bytes a level would overflow the 1 MB stack at ~13,000 levels.
void IRGen::scanForByRefVars(const Node& node) {
    std::vector<const Node*> work;
    work.push_back(&node);
    while (!work.empty()) {
        const Node* n = work.back();
        work.pop_back();
        if (n) scanForByRefVarsNode(*n, work);
    }
}

void IRGen::scanForByRefVarsNode(const Node& node, std::vector<const Node*>& work) {
    // Scan one AST node for variables that will have their address taken.
    // This includes variables passed by-reference to functions (hasDestructor types).
    // Such variables must be allocated on stack at declaration time.

    // Children are QUEUED, not visited. This lambda deliberately shadows the
    // member `scanForByRefVars`, so every descent site in the switch below
    // enqueues instead of recursing; a single site that recursed would silently
    // restore the unbounded recursion this split exists to remove. Anything added
    // to the switch later inherits the same behaviour for free.
    auto scanForByRefVars = [&work](const Node& child) { work.push_back(&child); };

    switch (node.kind) {
        case NodeKind::CALL: {
            const auto& call = node.call;

            // Look up the function to get parameter types
            // Skip extern functions (they use C calling convention, not by-reference)
            if (call.resolvedCallable && call.resolvedCallable->kind != CallableInfo::ImplKind::EXTERN) {
                const auto& paramTypes = call.resolvedCallable->signature;

                // signature = [returnType, ...userArgs] — user args at sig[1..].
                for (size_t i = 0; i < call.args.size() && i + 1 < paramTypes.size(); ++i) {
                    const auto& arg = call.args[i];
                    TypeInfo::ConstPointer paramType = paramTypes[i + 1];

                    // If parameter is by-reference (needsCleanup) and argument is identifier
                    if (paramType && types_.needsCleanup(paramType) && arg->kind == NodeKind::IDENTIFIER) {
                        varsNeedingStack_.insert(arg->identifier.name);
                    }
                }
            }

            // Also scan the callee expression and all arguments
            if (call.callee) {
                scanForByRefVars(*call.callee);
            }
            for (const auto& arg : call.args) {
                scanForByRefVars(*arg);
            }
            break;
        }

        // Recursively scan all child nodes for other node types
        case NodeKind::BLOCK:
            for (const auto& stmt : node.block.statements) {
                scanForByRefVars(*stmt);
            }
            break;

        case NodeKind::VAR_DECL:
            if (node.varDecl.init) {
                scanForByRefVars(*node.varDecl.init);
            }
            break;

        case NodeKind::IF_STMT:
            scanForByRefVars(*node.ifStmt.condition);
            scanForByRefVars(*node.ifStmt.thenBranch);
            if (node.ifStmt.elseBranch) {
                scanForByRefVars(*node.ifStmt.elseBranch);
            }
            break;

        case NodeKind::WHILE_STMT:
            scanForByRefVars(*node.whileStmt.condition);
            scanForByRefVars(*node.whileStmt.body);
            break;

        case NodeKind::DO_STMT:
            scanForByRefVars(*node.doStmt.body);
            scanForByRefVars(*node.doStmt.condition);
            break;

        case NodeKind::FOR_STMT:
            if (node.forStmt.init) scanForByRefVars(*node.forStmt.init);
            if (node.forStmt.condition) scanForByRefVars(*node.forStmt.condition);
            if (node.forStmt.increment) scanForByRefVars(*node.forStmt.increment);
            scanForByRefVars(*node.forStmt.body);
            break;

        case NodeKind::RANGE_FOR_STMT:
            scanForByRefVars(*node.rangeForStmt.start);
            scanForByRefVars(*node.rangeForStmt.end);
            scanForByRefVars(*node.rangeForStmt.body);
            break;

        case NodeKind::FOREACH_STMT:
            scanForByRefVars(*node.forEachStmt->source);
            scanForByRefVars(*node.forEachStmt->body);
            break;

        case NodeKind::SWITCH_STMT:
            scanForByRefVars(*node.switchStmt.expr);
            for (const auto& caseClause : node.switchStmt.cases) {
                for (const auto& val : caseClause.values) {
                    scanForByRefVars(*val);
                }
                for (const auto& stmt : caseClause.body) {
                    scanForByRefVars(*stmt);
                }
            }
            break;

        case NodeKind::RETURN_STMT:
            if (node.returnStmt.value) {
                scanForByRefVars(*node.returnStmt.value);
            }
            break;

        case NodeKind::EXPR_STMT:
            scanForByRefVars(*node.exprStmt.expr);
            break;

        case NodeKind::BINARY:
            scanForByRefVars(*node.binary.left);
            scanForByRefVars(*node.binary.right);
            break;

        case NodeKind::UNARY:
            // An explicit address-of a local (`&x`) forces x to be stack-
            // resident from its DEFINITION, exactly like a by-reference CALL
            // arg (above). Without registering it here, IRGen only spills x to
            // its slot at the &-site and then reads x from the slot on later
            // code — including control-flow paths that bypass the &-site, which
            // then read an UNINITIALISED slot (the SSA frame-slot verifier flags
            // `[RBP-N] read while uninitialised`; observable as a -O0 framed-mode
            // miscompile). Only a bare local identifier needs this — `&a.field`
            // / `&arr[i]` operands are not IDENTIFIERs and are homed elsewhere.
            if (node.unary.lexeme == sym::OP_AMPERSAND && node.unary.operand &&
                node.unary.operand->kind == NodeKind::IDENTIFIER) {
                varsNeedingStack_.insert(node.unary.operand->identifier.name);
            }
            scanForByRefVars(*node.unary.operand);
            break;

        case NodeKind::INDEX:
            scanForByRefVars(*node.index.array);
            for (const auto& idx : node.index.indices)
                scanForByRefVars(*idx);
            break;

        case NodeKind::MEMBER_ACCESS:
            scanForByRefVars(*node.memberAccess.object);
            break;

        case NodeKind::ASM_BLOCK:
            // Constraint operands are ordinary expressions, and `in(rcx, &c)`
            // takes an address exactly like any other `&c` does. Without this
            // the UNARY case above never sees it, `c` stays register-homed, and
            // IRGen spills it to its slot AT THE &-SITE -- so an `#asm` inside a
            // loop re-stores the variable's stale entry value on every
            // iteration, silently discarding whatever the asm accumulated
            // through the pointer. The asm body's own operands need no scan:
            // they name machine registers, not Phorm variables.
            for (const auto& c : node.asmBlock->constraints) {
                if (c.valueExpr) scanForByRefVars(*c.valueExpr);
            }
            break;

        case NodeKind::IF_EXPR:
            scanForByRefVars(*node.ifExpr.condition);
            scanForByRefVars(*node.ifExpr.thenBranch);
            scanForByRefVars(*node.ifExpr.elseBranch);
            break;

        case NodeKind::BUFFER_LITERAL:
            for (const auto& elem : node.bufferLiteral.elements) {
                scanForByRefVars(*elem);
            }
            break;

        case NodeKind::STRUCT_LITERAL:
            for (const auto& field : node.structLiteral.fieldValues) {
                scanForByRefVars(*field);
            }
            break;

        // A BLOCK EXPRESSION RUNS IN THIS SCOPE, unlike the three below it, so a
        // variable whose address is taken inside one is this function's variable and
        // this scan's business. It is reached far more often than its name suggests:
        // a backtick interpolation is a `#literal` handler that expands to exactly
        // this, so `\`{f(&x)}\`` -- or `\`{f(x)}\`` with a `T*` parameter, which
        // auto-ref makes the same thing -- lands here.
        //
        // Missing it means the address is taken of a variable this pass never marked
        // as needing a stack slot, so it stays in a register and `genLValueAddr`
        // spills and RE-HOMES it mid-body. For a container-for's element variable,
        // that variable IS the loop cursor: the advance would write the new home while
        // the condition keeps comparing the old register, and the loop would run
        // forever. The shape to distrust is any node that holds statements.
        case NodeKind::BLOCK_EXPR:
            for (const auto& stmt : node.blockExpr.statements) {
                scanForByRefVars(*stmt);
            }
            break;

        case NodeKind::GRAFT_DIRECTIVE:
            // The spliced AST is this scope's too, and by the time IRGen runs the
            // type checker has resolved it. Nothing to walk before that.
            if (node.graftDirective.resolvedExpr) {
                scanForByRefVars(*node.graftDirective.resolvedExpr);
            }
            break;

        // --- everything else, enumerated, with no silent default ---------------------
        //
        // A `default: break;` would let a whole node kind go unwalked without anyone
        // noticing, as BLOCK_EXPR above would be: an address taken inside one would be
        // invisible to this pass.
        //
        // The three groups below are the only three answers, and a new NodeKind has to
        // pick one -- the throwing default makes that a build-time-visible failure at
        // the first program that uses it, instead of a silent miscompile somewhere far
        // away.
        //
        // WHICH WAY TO GUESS, if a future kind is unclear: DESCEND. A false positive
        // here costs one variable an unnecessary stack slot; a false negative is the
        // miscompile above. The conservative arm is the descending one.

        // 1. Children that are ordinary expressions or statements IN THIS SCOPE.
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            scanForByRefVars(*node.incDec.operand);
            break;

        case NodeKind::ENUM_VARIANT_EXPR:
            if (node.enumVariantExpr.payload) scanForByRefVars(*node.enumVariantExpr.payload);
            break;

        case NodeKind::CAST_EXPR:
            scanForByRefVars(*node.castExpr.operand);
            break;

        case NodeKind::WITH_STMT:
            scanForByRefVars(*node.withStmt.object);
            scanForByRefVars(*node.withStmt.body);
            break;

        case NodeKind::YIELD_STMT:
            if (node.yieldStmt.value) scanForByRefVars(*node.yieldStmt.value);
            break;

        case NodeKind::SPAWN_EXPR:
            scanForByRefVars(*node.spawnExpr.actorExpr);
            for (const auto& arg : node.spawnExpr.args) {
                scanForByRefVars(*arg);
            }
            break;

        case NodeKind::MOVE_EXPR:
            scanForByRefVars(*node.moveExpr.value);
            break;

        case NodeKind::ASSERT_DIRECTIVE:
            scanForByRefVars(*node.assertDirective.condition);
            break;

        // `#return` reuses ReturnStmtData, so it carries its value in `returnStmt`.
        case NodeKind::CALLER_RETURN_STMT:
            if (node.returnStmt.value) scanForByRefVars(*node.returnStmt.value);
            break;

        case NodeKind::COMPTIME_IF:
            scanForByRefVars(*node.comptimeIf.condition);
            if (node.comptimeIf.thenBranch) scanForByRefVars(*node.comptimeIf.thenBranch);
            if (node.comptimeIf.elseBranch) scanForByRefVars(*node.comptimeIf.elseBranch);
            break;

        // The decorated declaration brings its own scope and is skipped by its own
        // case below; the decorator expression is evaluated here.
        case NodeKind::DECORATOR_DECL:
            scanForByRefVars(*node.decoratorDecl.decoratorExpr);
            scanForByRefVars(*node.decoratorDecl.decoratedDecl);
            break;

        // 2. Its own scope, so its variables are not ours. Descending would mark
        //    unrelated names and is wrong for the same reason a lambda's are not ours.
        case NodeKind::LAMBDA:
        case NodeKind::CLOSURE:
        case NodeKind::COROUTINE_LITERAL:
        case NodeKind::FUNCTION_DECL:
        case NodeKind::COROUTINE_FUNCTION_DECL:
        case NodeKind::ACTOR_FUNCTION_DECL:
        case NodeKind::EXTERN_DECL:
        case NodeKind::ENUM_DECL:
        case NodeKind::STRUCT_DECL:
        case NodeKind::EXPORT_DECL:
        case NodeKind::IMPORT_DECL:
        case NodeKind::TYPESUFFIX_DECL:
        // A global's initialiser runs in the synthesized init, not in this frame.
        case NodeKind::GLOBAL_VAR_DECL:
        // Comptime: the body runs in the interpreter at compile time, and a quote is a
        // TEMPLATE that is never executed where it is written.
        case NodeKind::RUN_EXPR:
        case NodeKind::QUOTE_EXPR:
        case NodeKind::COMPTIME_SWITCH:
            break;

        // 3. Genuine leaves: nothing inside them can take an address.
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::NULL_LITERAL:
        case NodeKind::IDENTIFIER:
        case NodeKind::SELF_EXPR:
        case NodeKind::BREAK_STMT:
        case NodeKind::CONTINUE_STMT:
        case NodeKind::FALLTHROUGH_STMT:
        case NodeKind::TYPE_REF:
        case NodeKind::TYPE_APPLY:
        case NodeKind::FIELD_DECL:
        // Only legal inside a `quote`, which is skipped above.
        case NodeKind::SPLICE_EXPR:
        case NodeKind::SPLICE_LIST_EXPR:
            break;

        default:
            throw std::runtime_error(
                "IRGen: scanForByRefVarsNode has no case for NodeKind " +
                std::to_string(static_cast<int>(node.kind)) +
                " -- classify it as descend / own-scope / leaf. When unsure, DESCEND: "
                "a needless stack slot costs nothing, a missed one miscompiles.");
    }
}

// ============================================================================
// Pre-pass Analysis: NRVO (Named Return Value Optimization)
// ============================================================================

void IRGen::collectReturnStmts(const Node& node, std::vector<const Node*>& returns) {
    switch (node.kind) {
        case NodeKind::RETURN_STMT:
            returns.push_back(&node);
            break;

        case NodeKind::BLOCK:
            for (const auto& stmt : node.block.statements)
                collectReturnStmts(*stmt, returns);
            break;

        case NodeKind::IF_STMT:
            collectReturnStmts(*node.ifStmt.thenBranch, returns);
            if (node.ifStmt.elseBranch)
                collectReturnStmts(*node.ifStmt.elseBranch, returns);
            break;

        case NodeKind::WHILE_STMT:
            collectReturnStmts(*node.whileStmt.body, returns);
            break;

        case NodeKind::DO_STMT:
            collectReturnStmts(*node.doStmt.body, returns);
            break;

        case NodeKind::FOR_STMT:
            collectReturnStmts(*node.forStmt.body, returns);
            break;

        case NodeKind::RANGE_FOR_STMT:
            collectReturnStmts(*node.rangeForStmt.body, returns);
            break;

        case NodeKind::FOREACH_STMT:
            collectReturnStmts(*node.forEachStmt->body, returns);
            break;

        case NodeKind::SWITCH_STMT:
            for (const auto& caseClause : node.switchStmt.cases)
                for (const auto& stmt : caseClause.body)
                    collectReturnStmts(*stmt, returns);
            break;

        case NodeKind::LAMBDA:
        case NodeKind::CLOSURE:
        case NodeKind::COROUTINE_LITERAL:
            break;  // Don't descend into nested function bodies

        default:
            break;
    }
}

size_t IRGen::countLocalDeclarations(const Node& node, ISymbol name) {
    if (node.kind == NodeKind::LAMBDA || node.kind == NodeKind::CLOSURE || node.kind == NodeKind::COROUTINE_LITERAL) return 0;
    size_t n = node.kind == NodeKind::VAR_DECL && node.varDecl.name == name ? 1 : 0;
    node.forEachChild([&](const Node& c) { n += countLocalDeclarations(c, name); });
    return n;
}

bool IRGen::declaredInLoopBody(const Node& node, ISymbol name, bool inLoop) {
    if (node.kind == NodeKind::LAMBDA || node.kind == NodeKind::CLOSURE || node.kind == NodeKind::COROUTINE_LITERAL) return false;
    if (inLoop && node.kind == NodeKind::VAR_DECL && node.varDecl.name == name) return true;
    const Node* body = node.loopBody();
    bool found = false;
    node.forEachChild([&](const Node& c) { found = found || declaredInLoopBody(c, name, inLoop || &c == body); });
    return found;
}

// THE local every `return` in `body` hands back, or an empty symbol when there
// isn't one. That is the whole NRVO question apart from the types: if every return
// names the same local, and it is neither a parameter (caller-owned) nor a global
// (outlives the call), then allocating it AT the destination makes every `return`
// a no-op.
//
// Shared because an INLINED body needs the same answer and cannot get it from
// `scanForNRVO`, which writes function-wide member state and consults
// `currentFunc_`. A second copy of this walk would be free to disagree about which
// shapes qualify, and the two callers would then elide different copies.
ISymbol IRGen::singleReturnedLocal(const Node& body, const std::vector<ISymbol>& paramNames,
                                   TypeInfo::ConstPointer returnType) {
    std::vector<const Node*> returns;
    collectReturnStmts(body, returns);
    if (returns.empty()) return ISymbol();

    ISymbol candidate;
    for (const auto* ret : returns) {
        if (!ret->returnStmt.value) return ISymbol();   // void return in a non-void fn
        if (ret->returnStmt.value->kind != NodeKind::IDENTIFIER) return ISymbol();
        ISymbol name = ret->returnStmt.value->identifier.name;
        // `return sv;` of a string_view from a function returning string builds the string
        // from it: homed in the return slot, the view was returned as the string's bytes.
        TypeInfo::ConstPointer localType = ret->returnStmt.value->identifier.inferredType;
        if (!localType || !returnType ||
            TypeRegistry::withoutConst(localType) != TypeRegistry::withoutConst(returnType))
            return ISymbol();
        if (!candidate.index()) {
            candidate = name;
        } else if (candidate != name) {
            return ISymbol();                            // different locals returned
        }
    }

    // Parameters are caller-owned, not locals to place.
    for (const auto& pname : paramNames) {
        if (pname == candidate) return ISymbol();
    }
    // Globals persist beyond the call and cannot be re-homed.
    if (lookupVarOrGlobal(candidate).isGlobal()) return ISymbol();
    // The candidate is a NAME, and aliasNrvoOrAllocStack homes every declaration of that name
    // at the destination: a loop's `string j` declared before the returned `string j` was built
    // there on each iteration and never dropped. The name says which local is returned only when
    // exactly one is declared.
    if (countLocalDeclarations(body, candidate) != 1) return ISymbol();
    // Declared in a loop's body, it is built at the destination on every iteration, over the last
    // one's value, which nothing drops: `while (true) { T t = f(); if (ok(t)) { return t; } }`
    // leaked every `t` but the one returned.
    if (declaredInLoopBody(body, candidate, false)) return ISymbol();

    return candidate;
}

void IRGen::scanForNRVO(const Node& body, const std::vector<ISymbol>& paramNames) {
    nrvoVarName_ = ISymbol();
    nrvoEligible_ = false;

    if (!currentFunc_ || returnSlotPtr() == NO_REG) return;
    if (!currentFunc_->returnType) return;

    // NO `needsCleanup` REQUIREMENT. Such a gate would exclude every CLEANUP-FREE
    // aggregate (`begin@omap` / `begin@oset` returning 328-byte iterators, and
    // 16-byte ones such as `string_view`, `span<T>`, `Duration`), each copying its
    // entire return value out of a local for no reason a caller can observe.
    //
    // A `needsCleanup` gate is about OWNERSHIP TRANSFER -- a cleanup type's local
    // must not be dropped once the caller owns the bytes -- but NRVO itself is copy
    // ELISION, and the ownership half is answered separately and on its own terms by
    // the field-transfer and deep-copy logic in genReturn and genVarDecl, which test
    // `needsCleanup` where they need it.
    //
    // No size test is needed either: reaching here means the return travels through
    // a caller-allocated slot, because `returnSlotPtr()` is set only for a return
    // larger than 8 bytes.
    // A cleanup-free aggregate qualifies only ABOVE 16 BYTES. Both halves of that
    // bound are deliberate, and the upper one has a known latent defect behind it.
    //
    // WHY IT STOPS AT 16 -- the SysV half, which IS understood: a cleanup-free
    // aggregate of 9..16 bytes returns in RAX:RDX, and `initFunctionEntry` gives
    // such a function a `hiddenRetPtrVReg` pointing at a LOCAL slot instead of
    // caller storage. Its comment states the consequence: "there is no caller
    // storage to construct into in the first place." NRVO cannot apply to that
    // convention (a `needsCleanup` gate would exclude it only by accident, since
    // `returnsInRegisterPair` excludes cleanup types). (No separate
    // `returnsInRegisterPair` test here: that predicate is exactly cleanup-free
    // 9..16, so this size bound subsumes it -- and it is hard-false under _WIN32.)
    //
    // WHY IT STOPS AT 16 ON WINDOWS -- NOT understood, and left deliberately
    // unexposed. Windows has no register-pair return (`returnsInRegisters` is
    // hard-false under _WIN32; every aggregate over 8 bytes takes a hidden pointer),
    // so NRVO ought to be valid for 9..16 here -- and measurably is not:
    // `syntax_selftest` fails in every config with it enabled, reporting a JSON
    // parse error whose POSITION MOVES between runs, i.e. stale memory rather than a
    // logic fault, and minimal repros do not reproduce it. Treat it as a latent
    // defect that enabling it would EXPOSE, not introduce.
    //
    // A buffer qualifies like any aggregate: genVarDecl homes a buffer local through
    // aliasNrvoOrAllocStack, so naming it here puts it AT the hidden return slot. The
    // name is only safe because of that -- if the buffer branch claimed a slot of its
    // own, a buffer named here would skip its return copy and the caller would read a
    // slot nobody wrote.
    ISymbol candidate = singleReturnedLocal(body, paramNames, currentFunc_->returnType);
    if (!candidate.index()) return;

    nrvoVarName_ = candidate;
    nrvoEligible_ = true;
}

// ============================================================================
// Function Code Generation
// ============================================================================

void IRGen::genFunction(const Node& decl, ISymbol module) {
    PROFILE("IRGen::genFunction");
    assert(decl.kind == NodeKind::FUNCTION_DECL);
    GenNodeFrame frame(this, decl);   // the opener of the body's outermost scope
    struct BodyModule {
        ISymbol& slot;
        ISymbol saved;
        ~BodyModule() { slot = saved; }
    } bodyModule{bodyModule_, bodyModule_};
    bodyModule_ = module;
    // frontend-build-debug: the body this thread is generating, until genFunction returns.
    struct InProgress {
        bool pushed = false;
        ~InProgress() { if (pushed) t_genInProgress.pop_back(); }
    } inProgress;

    const auto& fd = *decl.functionDecl;
    CTRACE_D("genFunction", fd.mangledName.c_str());
    // A charging version is generated from the same declaration under its own name
    // (chargingVersion). Taken first, so no early return leaves it for another function.
    const ISymbol overrideName = mangledNameOverride_;
    mangledNameOverride_ = ISymbol();
    assert(types_.isCallable(fd.type));

    // `= delete`: no body to lower. Emitting nothing (rather than falling through
    // the `if (fd.body)` guards below) matters -- those would produce a valid,
    // callable function with an empty body, so a call that slipped past the type
    // checker would silently return garbage instead of failing to link.
    if (fd.deleted) return;

    // Extract return type from function type (fields.types[0])
    TypeInfo::ConstPointer returnType = fd.type->fields.types[0];

    ISymbol funcName = overrideName.empty() ? fd.mangledName : overrideName;

    // Create function
    auto func = std::make_unique<Function>(funcName, returnType);
    func->declaredName = fd.name;
    t_genInProgress.push_back(func.get());
    inProgress.pushed = true;

    // Setup parameters (param names + types from function type)
    for (size_t i = 0; i < fd.paramNames.size(); ++i) {
        TypeInfo::ConstPointer paramType = fd.type->fields.types[i + 1];
        func->params.emplace_back(fd.paramNames[i], paramType);
    }

    {
        PROFILE("IRGen::genFunction:setup");
        beginFunctionBody(func.get());
        pushScope();
        setupParams(func->params);
    }
    // Attribute helpers synthesized inside this body (a lambda's default
    // comparator, etc.) to THIS function's module, not the IRGen's moduleName_
    // (empty in a consumer/comptime context). See currentFnModule_ (irgen.h).
    currentFnModule_ = module;
    // This module's own declaration, which its Pass 3 builds (a #run may build it first): not a
    // specialization, not a synthesized member, not an `#inline` function's on-demand body. The
    // inline test is Pass 3's own skip, the DECLARATION's flag: an AUTO-inlined function
    // (ci->isInline) still gets a body in its pmod.
    {
        const CallableInfo* ci = callables_.get(funcName, module);
        homeSource_ = !moduleName_.empty() && module == moduleName_ && ci && !ci->instantiation
                      && !ci->synthesized && !fd.isInline;
        const CallableInfo* own = callables_.callableForDecl(decl, module);
        inlineGrowthSelf_ = own ? own->selfCost : -1;
        inlineGrowthSize_ = std::max(inlineGrowthSelf_, 0);
        INLINE_DEBUG_PRINT("[growth] fn=%s own size %d (%s, IR %p)\n", funcName.c_str(), inlineGrowthSelf_, role_,
                           static_cast<const void*>(ir_));
    }

    // Pre-pass: the address-taken variables (prescanBody), and NRVO's.
    if (fd.body) {
        {
            PROFILE("IRGen::genFunction:scanByRef");
            prescanBody(*fd.body, fd.paramNames);
        }
        {
            PROFILE("IRGen::genFunction:scanNRVO");
            scanForNRVO(*fd.body, fd.paramNames);
        }
        if (nrvoEligible_) {
            currentFunc_->hasNRVO = true;
        }
    }

    // Generate function body
    if (fd.body) {
        PROFILE("IRGen::genFunction:body");
        const CallableInfo* outerSelf = selfCallable_;
        const std::vector<ISymbol>* outerParams = selfParams_;
        selfCallable_ = callables_.callableForDecl(decl, module);
        selfParams_ = &fd.paramNames;
        genBlock(*fd.body);
        selfCallable_ = outerSelf;
        selfParams_ = outerParams;
    }

    // Ensure function ends with return (for void functions)
    ensureFunctionEpilogue(EpiloguePolicy::VoidIfNeeded);

    popScope();

    genDropTemplates();

    Function* rawPtr;
    {
        PROFILE("IRGen::genFunction:finalize");
        rawPtr = finalizeFunction(std::move(func), module);
    }

    // Link function to CallableInfo for direct lookup at runtime.
    // Use module-qualified lookup to handle multi-module generics correctly.
    if (CallableInfo* info = callables_.get(funcName, module)) {
        if (needsBody(info)) {
            linkCiFunction(info, rawPtr);
            rawPtr->funcId = info->funcId;
            rawPtr->module = info->module;
            PMOD_LOG("  genFunction linked '" << funcName.c_str()
                     << "' module='" << (info->module.empty() ? "(none)" : info->module.c_str()) << "'"
                     << (rawPtr->imported ? " (imported)" : ""));
        } else {
            // Callable already linked to a different Function (from module import).
            rawPtr->funcId = info->funcId;
            rawPtr->module = info->module;
            PMOD_LOG("  genFunction: already linked for '" << funcName.c_str() << "'");
        }
    } else {
        PMOD_LOG("  genFunction: callable NOT FOUND for '" << funcName.c_str() << "'");
    }

    clearCurrentFunc(__func__);
    currentBlock_ = nullptr;
}

void IRGen::genDropTemplates() {
    static const bool inlineDrops = kInlineDrops.asBool();
    if (!inlineDrops || !currentFunc_) return;

    // The destructors this function's drops will call: drop elaboration drops the STACK_ALLOC'd
    // slots, IRGen emits the rest as DROPs. Resolved as expandDropsToCalls resolves them.
    std::vector<const CallableInfo*> dtors;
    for (auto& b : currentFunc_->blocks) {
        for (const Instruction& in : b->instructions) {
            TypeInfo::ConstPointer t = nullptr;
            if (in.op == OpRegistry::STACK_ALLOC && !in.callArgTypes().empty()) t = in.callArgTypes()[0];
            else if (in.op == OpRegistry::DROP) t = in.dropType();
            if (!t) continue;
            t = types_.canonical(t);
            if (t && t->isConst() && t->base) t = t->base;
            if (!t || !types_.hasDestructor(t)) continue;
            const CallableInfo* d = serveDestructor(t);
            if (d && std::find(dtors.begin(), dtors.end(), d) == dtors.end()) dtors.push_back(d);
        }
    }

    for (const CallableInfo* dtor : dtors) {
        INLINE_DEBUG_PRINT("[drop-template] in=%s candidate dtor=%s isInline=%d hotOnly=%d declAst=%d\n",
                           currentFunc_->name.c_str(), dtor->mangledName.c_str(),
                           dtor->isInline ? 1 : 0, dtor->inlineHotOnly ? 1 : 0, dtor->declAst ? 1 : 0);
        // Priced as at a loop site; whether it also expands outside loops is the same price at
        // depth 0, and the splice applies it per DROP.
        if (dtor->signature.size() < 2 || !canExpandInlineAtDepth(dtor, InlineSiteArgs::unknown(1), 1)) continue;
        const bool loopOnly = !canExpandInlineAtDepth(dtor, InlineSiteArgs::unknown(1), 0);

        BasicBlock* savedBlock = currentBlock_;
        const size_t firstBlock = currentFunc_->blocks.size();
        setCurrentBlock(createBlock(ISYM("drop.tpl")));
        const VReg thisReg = allocGprWord();
        // The receiver register holds the T* VALUE, not the address of a variable holding it
        // (borrowedAddr would make every `this.` load through it once more).
        int32_t voidOwned = INT32_MIN;   // a destructor returns nothing
        genInlineExpansionRegs(dtor, {InlineRegArg{thisReg, dtor->signature[1], false, false}}, noDest(),
                               voidOwned);

        Function::DropTemplate tpl;
        tpl.thisReg = thisReg;
        tpl.loopOnly = loopOnly;
        tpl.tail = currentBlock_;
        for (size_t i = firstBlock; i < currentFunc_->blocks.size(); ++i)
            tpl.blocks.push_back(std::move(currentFunc_->blocks[i]));
        currentFunc_->blocks.resize(firstBlock);
        setCurrentBlock(savedBlock);

        // Drop elaboration has run by the time this is spliced, so its markers mean nothing
        // there -- and a STACK_ALLOC would be a local nothing drops. Every register the body
        // reads must be its own or the receiver, since the splice renames all of them.
        const char* decline = nullptr;
        VRegSet defined{thisReg};
        for (auto& b : tpl.blocks) {
            b->predecessors.clear();
            b->successors.clear();
            auto& ins = b->instructions;
            ins.erase(std::remove_if(ins.begin(), ins.end(), [](const Instruction& i) {
                return i.op == OpRegistry::SCOPE_BEGIN || i.op == OpRegistry::SCOPE_END ||
                       i.op == OpRegistry::CONSUME_SLOT;
            }), ins.end());
            for (const Instruction& i : ins) {
                if (i.op == OpRegistry::STACK_ALLOC) decline = "a local that needs cleanup";
                const VReg d = InstrAccess::getDef(i);
                if (x64::isVirtualReg(d)) defined.insert(d);
            }
        }
        FlatSet<const BasicBlock*> own;
        for (auto& b : tpl.blocks) own.insert(b.get());
        std::string escape;
        for (auto& b : tpl.blocks) {
            VRegList us;
            for (const Instruction& i : b->instructions) {
                us.clear();
                InstrAccess::getUses(i, us);
                for (VReg u : us)
                    if (x64::isVirtualReg(u) && !defined.count(u)) decline = "a register defined outside it";
                bool escapes = i.targetBlock() && !own.count(i.targetBlock());
                for (const auto& sc : i.switchCases()) escapes = escapes || !own.count(sc.target);
                if (escapes) {
                    decline = "a jump out of it";
                    escape = renderInstr(i) + " in " + b->label.c_str();
                }
            }
        }
        if (!escape.empty())
            INLINE_DEBUG_PRINT("[drop-template] in=%s escaping jump: %s\n",
                               currentFunc_->name.c_str(), escape.c_str());
        INLINE_DEBUG_PRINT("[drop-template] in=%s dtor=%s blocks=%zu -> %s%s\n",
                           currentFunc_->name.c_str(), dtor->mangledName.c_str(), tpl.blocks.size(),
                           decline ? "call: " : "TEMPLATE", decline ? decline : "");
        if (!decline) currentFunc_->dropTemplates[dtor] = std::move(tpl);
    }
}

// ONE element walk for every buffer lifecycle site: the two inline arms in
// emitFieldOp / emitFieldCopy and the two glue bodies synthesizeBuffer* build, so
// the unroll policy is stated once.
//
// UNROLLED up to kBufferUnrollMax elements, a COUNTED LOOP above that. Unconditional
// unrolling would make a copy of a buffer of 64 managed elements emit 64 element
// sequences at every site and its drop another 64.
//
// `perElement(destBase, srcBase, offset)` receives whatever bases it was given: in
// the unrolled form they are the originals with a constant element offset, in the
// looped form they are advancing cursors with offset 0. srcBase is NO_REG for a
// one-sided walk (a teardown), and the callback must then not read it.
void IRGen::emitBufferElementWalk(
        VReg destBase, VReg srcBase, int32_t offset, TypeInfo::ConstPointer bufType,
        const std::function<void(VReg, VReg, int32_t)>& perElement) {
    auto* elemType = bufType->unwrap()->base;
    if (!elemType) return;
    const size_t elemSize = elemType->size;
    const size_t count = bufType->elementCount();
    if (count == 0 || elemSize == 0) return;

    if (count <= kBufferUnrollMax) {
        for (size_t i = 0; i < count; ++i)
            perElement(destBase, srcBase,
                       offset + static_cast<int32_t>(i * elemSize));
        return;
    }

    // Counted loop over element CURSORS rather than an index, so the element body
    // needs no scaling: one add per cursor per iteration, and the callback is
    // emitted once instead of `count` times.
    const bool twoSided = (srcBase != NO_REG);
    VReg destCur = emitAddrAt(destBase, offset);
    VReg srcCur  = twoSided ? emitAddrAt(srcBase, offset) : NO_REG;
    VReg endCur  = emitAddrAt(destBase, offset + static_cast<int32_t>(count * elemSize));

    auto* headerBlock = createBlock(ISYM("bufwalk.header"));
    auto* bodyBlock   = createBlock(ISYM("bufwalk.body"));
    auto* exitBlock   = createBlock(ISYM("bufwalk.exit"));

    emit(Instr::jmp(headerBlock));
    addSuccessor(currentBlock_, headerBlock);
    setCurrentBlock(headerBlock);

    emit(Instr::cmp_rr(destCur, endCur));
    Instruction jae{Op::X86_JAE};              // cursors are addresses: UNSIGNED
    jae.setTargetBlock(exitBlock);
    emit(jae);
    addSuccessor(currentBlock_, exitBlock);
    emit(Instr::jmp(bodyBlock));
    addSuccessor(currentBlock_, bodyBlock);

    setCurrentBlock(bodyBlock);
    perElement(destCur, srcCur, 0);
    emit(Instr::add_ri(destCur, destCur, static_cast<int64_t>(elemSize)));
    if (twoSided)
        emit(Instr::add_ri(srcCur, srcCur, static_cast<int64_t>(elemSize)));
    emit(Instr::jmp(headerBlock));
    addSuccessor(currentBlock_, headerBlock);

    setCurrentBlock(exitBlock);
    freeGpr(destCur);
    if (twoSided) freeGpr(srcCur);
    freeGpr(endCur);
}

VReg IRGen::emitAddrAt(VReg base, int32_t offset) {
    VReg addrReg = allocGprWord();
    if (offset != 0) {
        emit(Instr::lea_r(addrReg, base, offset));
    } else {
        emit(Instr::mov_rr(addrReg, base));
    }
    return addrReg;
}

void IRGen::emitVoidCall(const CallableInfo* callable, VRegArgs args,
                         std::vector<TypeInfo::ConstPointer> argTypes,
                         int64_t scopeId) {
    VReg dummy = allocGprWord();   // the result is discarded
    emit(Instr::call(callable, std::move(args), std::move(argTypes), dummy, false, scopeId, nullptr));
    freeGpr(dummy);
}

// Implicit function epilogue -- see the EpiloguePolicy declaration for
// the four shapes. No-op when the current block already ends in the
// policy's terminator set.
void IRGen::ensureFunctionEpilogue(EpiloguePolicy policy) {
    if (!currentBlock_) return;

    if (!currentBlock_->instructions.empty()) {
        const auto& last = currentBlock_->instructions.back();
        bool terminated;
        switch (policy) {
            case EpiloguePolicy::VoidIfNeeded:
            case EpiloguePolicy::ActorScopeEnd:
                terminated = (last.op == Op::X86_RET || last.op == OpRegistry::RETURN);
                break;
            case EpiloguePolicy::VoidIfNeededScoped:
                terminated = last.isReturn();
                break;
            case EpiloguePolicy::Suspendable:
                terminated = last.isReturn() || last.op == OpRegistry::CORO_YIELD;
                break;
            default:
                throw std::runtime_error(
                    "ensureFunctionEpilogue: unexpected EpiloguePolicy "
                    + std::to_string(static_cast<int>(policy)));
        }
        if (terminated) return;
    }

    switch (policy) {
        case EpiloguePolicy::VoidIfNeeded:
            if (currentFunc_->returnType == types_.builtins().t_void) {
                genFrameExit(NO_REG, false);
            }
            break;
        case EpiloguePolicy::VoidIfNeededScoped:
            if (currentFunc_->returnType == types_.builtins().t_void) {
                popScope();
                genFrameExit(NO_REG, false);
            }
            break;
        case EpiloguePolicy::Suspendable:
            popScope();
            genFrameExit(NO_REG, false);
            break;
        case EpiloguePolicy::ActorScopeEnd:
            // Explicit SCOPE_END BEFORE genFrameExit so drop-elab sees
            // the terminator for owned params (registered as
            // allocations in the body scope) and inserts their DROPs
            // before the function epilogue. The caller's popScope()
            // skips its own SCOPE_END because the block is X86_RET-
            // terminated; this one is what drop-elab listens for.
            if (!scopeIdStack_.empty()) {
                emit(Instr::scope_end(scopeIdStack_.back()));
            }
            genFrameExit(NO_REG, false);
            break;
        default:
            throw std::runtime_error(
                "ensureFunctionEpilogue: unexpected EpiloguePolicy "
                + std::to_string(static_cast<int>(policy)));
    }
}

// FUNC_ADDR + __coro_create -- see the declaration comment.
VReg IRGen::emitCoroCreate(const CallableInfo* body, VReg envPtrReg, const CallableInfo* envDropFn,
                           TypeInfo::ConstPointer handleType) {
    VReg funcPtrReg = allocGprWord();   // code pointer
    emit(Instr::func_addr(body, funcPtrReg));
    VReg envDropReg = emitHelperAddr(envDropFn);

    // interp=null signals JIT mode to the runtime
    VReg interpReg = allocGprWord();
    emit(Instr::mov_ri(interpReg, 0));
    VReg handleReg = allocGprWord();   // coroutine handle
    VRegArgs createArgs = {funcPtrReg, envPtrReg, envDropReg, interpReg};
    std::vector<TypeInfo::ConstPointer> createArgTypes = {
        types_.builtins().t_byte_ptr,
        types_.builtins().t_byte_ptr,
        types_.builtins().t_byte_ptr,
        types_.builtins().t_byte_ptr
    };
    emit(Instr::call(callables_.builtins().coro_create, createArgs, std::move(createArgTypes),
                     handleReg, false, currentScopeId(), handleType));

    freeGpr(funcPtrReg);
    freeGpr(envPtrReg);
    freeGpr(envDropReg);
    freeGpr(interpReg);
    return handleReg;
}

// Shared body/wrapper generation for coroutine and generator function
// declarations. Both compile to two parts: a body function containing
// the yield logic (env-passed params, loaded via emitEnvLoadVars — the
// same helper the closure path uses) and a wrapper function that packs
// the call arguments into an env buffer (emitEnvAllocStore) and
// returns the created handle. The two decl kinds differ only in
// FunctionKind, body-name prefix, and the AST node they unpack — those
// stay in the thin per-kind wrappers.
static Flag kInlineGrowthSuspendable{"inline-growth-suspendable", FlagTier::Internal, CacheImpact::ModuleOutput, true,
    "bound inlining into an actor or coroutine body by the large-function growth limit, as into a function; 0 = unbounded"};

void IRGen::startSuspendableGrowthTally(ISymbol name, int selfCost) {
    static const bool on = kInlineGrowthSuspendable.asBool();
    inlineGrowthSelf_ = on ? selfCost : -1;
    inlineGrowthSize_ = std::max(inlineGrowthSelf_, 0);
    INLINE_DEBUG_PRINT("[growth] fn=%s own size %d (actor or coroutine, IR %p)\n", name.c_str(), inlineGrowthSelf_,
                       static_cast<const void*>(ir_));
}

const CallableInfo* IRGen::genSuspendableFunctionDecl(ISymbol name, TypeInfo::ConstPointer type,
                                                      const std::vector<ISymbol>& paramNames,
                                                      const Node& body, FunctionKind bodyKind,
                                                      const char* bodyPrefix, int selfCost) {
    // A charging version (chargingVersion): taken first, as genFunction takes it.
    const ISymbol overrideName = mangledNameOverride_;
    mangledNameOverride_ = ISymbol();
    // Environment layout for the parameters, from the builder closures use. The env
    // OWNS each owning parameter for the coroutine's whole life (it can die before its
    // body ever runs): the call MOVES the argument in, so the layout keeps the
    // destructors (the env drop runs them) and drops the copy ctors (nothing is
    // copied). The body only borrows from it (emitEnvLoadVars).
    const EnvironmentLayout layout = paramEnvLayout(paramNames, type);

    // ========================================================================
    // Part 1: Generate the body function (contains the yield logic)
    // ========================================================================

    std::string bodyFuncNameStr = std::string(bodyPrefix) + name.c_str() + "_body";
    if (!overrideName.empty()) bodyFuncNameStr = chargingMangledName(ISymbol::intern(bodyFuncNameStr)).c_str();
    ISymbol bodyFuncName = ISymbol::intern(bodyFuncNameStr);

    auto savedContext = saveContext();

    // Suspendable return type (coroutine<T> / generator<T>) drives the
    // yield-type lookup.
    auto bodyFunc = std::make_unique<Function>(bodyFuncName, type->fields.types[0]);
    bodyFunc->kind = bodyKind;

    // Body function takes __env as first parameter (environment pointer)
    bodyFunc->params.push_back({ISYM("__env"), types_.builtins().t_byte_ptr});

    beginFunctionBody(bodyFunc.get());
    startSuspendableGrowthTally(name, selfCost);
    pushScope();
    setupParams(bodyFunc->params);

    // Load the declared parameters out of the environment — same
    // sequence the closure body path emits.
    VReg envReg = bodyFunc->paramVirtRegs[0];
    emitEnvLoadVars(envReg, layout, nullptr);   // a coroutine's body: bound once for its life

    genBlock(body);

    // Implicit return at end marks the coroutine/generator as dead.
    ensureFunctionEpilogue(EpiloguePolicy::Suspendable);

    const CallableInfo* bodyFn = finalizeFunction(std::move(bodyFunc), moduleName_)->callable;
    restoreContext(std::move(savedContext));

    // The env's drop helper, when a parameter owns something (the same generator
    // closures and coroutine literals use).
    const CallableInfo* envDropFn =
        layout.hasOwningCaptures() ? genEnvDropFn(bodyFuncNameStr, layout) : nullptr;

    // ========================================================================
    // Part 2: Generate the wrapper function (what users call)
    // ========================================================================

    TypeInfo::ConstPointer returnType = type->fields.types[0];

    ISymbol wrapperFuncName = overrideName.empty() ? suspendableWrapperName(name, type) : overrideName;

    auto wrapperFunc = std::make_unique<Function>(wrapperFuncName, returnType);
    for (size_t i = 0; i < paramNames.size(); ++i) {
        wrapperFunc->params.push_back({paramNames[i], type->fields.types[i + 1]});
    }

    beginFunctionBody(wrapperFunc.get());
    pushScope();
    setupParams(wrapperFunc->params);

    // Materialize each param's value into a GPR (XMM params transfer
    // their raw bits) for emitEnvAllocStore's store -- the
    // same value-then-store shape the closure creation path uses.
    VRegArgs valueRegs;
    for (size_t i = 0; i < paramNames.size(); ++i) {
        TypeInfo::ConstPointer paramType = type->fields.types[i + 1];
        auto paramLookup = lookupVarOrGlobal(paramNames[i]);
        if (!paramLookup.found()) {
            throw std::runtime_error(
                std::string("genSuspendableFunctionDecl: parameter not found: ")
                + paramNames[i].c_str());
        }
        const VarInfo* paramInfo = paramLookup.local;
        if (layout.destructors[i]) {
            // An owning parameter is MOVED into its env slot (emitEnvAllocStore): hand
            // over the POINTER to the caller's storage (passByPointer), which the move
            // reads and empties.
            if (paramInfo->home.kind != HomeKind::RegAddress) {
                throw std::runtime_error(
                    std::string("genSuspendableFunctionDecl: owning parameter '") +
                    paramNames[i].c_str() + "' of " + name.c_str() +
                    " did not arrive by pointer");
            }
            VReg valueReg = allocGprWord();
            emit(Instr::copy(valueReg, paramInfo->home.reg));
            valueRegs.push_back(valueReg);
        } else {
            // The same word a closure captures (a small buffer's BYTES, not its address).
            valueRegs.push_back(envValueWord(*paramInfo, paramType));
        }
    }
    VReg envPtrReg = emitEnvAllocStore(layout, valueRegs);

    // Create the handle, with the env's drop helper when a parameter owns something:
    // phorm_coro_destroy runs it at every death (never resumed, suspended, finished).
    // No return-type override: the wrapper's own return type drives drop elaboration
    // for the caller.
    VReg handleReg = emitCoroCreate(bodyFn, envPtrReg, envDropFn, nullptr);

    // Return the handle
    emit(Instr::copy(physGpr(x64::RAX), handleReg));
    freeGpr(handleReg);
    popScope();
    genFrameExit(NO_REG, false);

    // finalizeFunction links the wrapper to its callable in this module.
    const CallableInfo* wrapper = finalizeFunction(std::move(wrapperFunc), moduleName_)->callable;

    clearCurrentFunc(__func__);
    currentBlock_ = nullptr;
    return wrapper;
}

void IRGen::genCoroutineFunctionDecl(const Node& decl) {
    assert(decl.kind == NodeKind::COROUTINE_FUNCTION_DECL);
    GenNodeFrame frame(this, decl);   // the opener of the body's outermost scope
    const auto& coro = *decl.coroutineFunctionDecl;
    // Coroutine FUNCTION decl (vs literal) — body still captures via
    // __env for any closed-over state, so flag it Coroutine | Closure.
    const bool chargingVersion = !mangledNameOverride_.empty();
    const CallableInfo* wrapper = genSuspendableFunctionDecl(coro.name, coro.type, coro.paramNames, *coro.body,
                                                             FunctionKind::Coroutine | FunctionKind::Closure,
                                                             "__coro_", coro.selfCost);
    if (!chargingVersion) coroutineDecls_[wrapper] = &decl;
}

// A SysV aggregate parameter is REWRITTEN into its one or two eightbytes as
// ordinary scalar parameters, mirroring what splitAggregateArgs does to the
// arguments at every call site. cc_lowering then classifies and copies them
// with its existing scalar machinery -- it needs no aggregate knowledge on
// the parameter side at all, and introduces no register-level structure of
// its own (which it cannot do safely, running after SSA).
//
// The body still wants a POINTER, which is Phorm's representation for
// anything over 8 bytes. So the prologue stores the two scalars into a home
// slot and binds the variable to that home's address. Every instruction
// involved is ordinary IR over vregs IRGen allocated, so the allocator sees
// nothing unusual.
struct AggParamHome {
    ISymbol name{};
    TypeInfo::ConstPointer type{};
    int32_t offset = 0;
    VReg parts[2] = {};
    bool partIsSse[2] = {};
    int count = 0;
};
// Vector2-shaped params: (name, type, arriving XMM vreg).
struct XmmWholeParam { ISymbol name{}; TypeInfo::ConstPointer type{}; VReg xmm = NO_REG; };
// MEMORY-class params: (name, type, vreg holding the INCOMING address).
struct MemParamHome { ISymbol name{}; TypeInfo::ConstPointer type{}; VReg incoming = NO_REG; };

// What setupParams' phases accumulate across the parameter list.
struct ParamSetupState {
    std::vector<AggParamHome> aggHomes{};
    std::vector<XmmWholeParam> xmmWholeValueParams{};
    std::vector<MemParamHome> memParamHomes{};
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> abiParams{};
    std::vector<VReg> abiVRegs{};
};

// Phase of setupParams: a parameter that arrives split, in an XMM register, or on the
// stack by value. Returns true when the parameter is fully handled here.
bool IRGen::setupParamAbiSplit(ISymbol name, TypeInfo::ConstPointer type,
                               const x64::AbiArgPlacement& loc, ParamSetupState& st) {
    // Vector2-shaped: arrives in an XMM register, but the body wants the
    // raw 8 bytes as a value in a GPR (Phorm's form for a <=8-byte
    // aggregate). One ABI parameter, one bitcast -- the mirror of what the
    // call site does.
    if (sysv::inXmmAsWholeValue(types_, type)) {
        const VReg x = allocXmmChunk(8);   // raw 8 bytes, no float type behind them
        st.abiParams.push_back({name, types_.builtins().t_double});
        st.abiVRegs.push_back(x);
        st.xmmWholeValueParams.push_back({name, type, x});
        return true;
    }

    // SysV MEMORY class, or a register-pair aggregate whose registers ran out:
    // the object arrives BY VALUE on the caller's stack. One ABI parameter
    // carrying its ADDRESS -- cc_lowering LEAs the incoming slot into this
    // vreg -- and the variable is bound after the loop to a copy in a home of
    // our own.
    if (loc.stackSlots > 0) {
        const VReg vIn = allocGprWord();   // address of the incoming slot
        st.abiParams.push_back({name, type});
        st.abiVRegs.push_back(vIn);
        st.memParamHomes.push_back({name, type, vIn});
        // The object is the callee's own copy (setupParamHomes), so the analyses may treat
        // it as a frame object; one with something to drop is left out, because its
        // destructor reads it through this address only after the SSA pipeline.
        if (!types_.needsCleanup(type))
            currentFunc_->stackAggParams.push_back(
                {vIn, currentFunc_->frameBuilder.stackParamSlot(loc.stackOrd)});
        return true;
    }

    // SysV aggregate: becomes N scalar ABI parameters; the variable itself
    // is bound after the loop, once its home has been filled.
    if (sysv::argInRegisterPair(types_, type)) {
        const sysv::Aggregate a = sysv::classify(types_, type);
        AggParamHome h;
        h.name = name;
        h.type = type;
        h.count = a.count;
        // Rounded to whole eightbytes so a trailing partial one is stored
        // whole into padding rather than over its neighbour.
        const int32_t sz = static_cast<int32_t>((type->size + 7u) & ~size_t(7));
        h.offset = allocStack(sz, static_cast<int32_t>(type->alignment));
        for (int e = 0; e < a.count; ++e) {
            const bool isSse = a.eightbyte[e] == sysv::Cls::SSE;
            h.partIsSse[e] = isSse;
            // An ABI eightbyte is 8 raw bytes in either class, never a
            // typed Phorm value -- the type is reassembled from the parts.
            h.parts[e] = isSse ? allocXmmChunk(8) : allocGprWord();
            st.abiParams.push_back({name, isSse ? types_.builtins().t_double
                                                : types_.builtins().t_i64});
            st.abiVRegs.push_back(h.parts[e]);
        }
        st.aggHomes.push_back(h);
        return true;
    }

    return false;
}

// Phase of setupParams: an ordinary register-passed (or by-pointer) parameter.
void IRGen::setupParamValue(ISymbol name, TypeInfo::ConstPointer type, ParamSetupState& st) {
    // Check if this param is passed by reference (types needing cleanup or rvalue ref)
    bool isByRef = type && (types_.needsCleanup(type) || type->isRvalueRef());
    VReg paramReg = NO_REG;
    bool byPointer = false;

    if (type && types_.isFloatingPoint(type)) {
        // Both register-passed and stack-passed FP params get a
        // virtual XMM. cc_lowering inserts COPY (register-passed)
        // or a slot-form MOVSS/MOVSD (stack-passed); FrameFinalize
        // resolves the slot to the concrete `[RBP+disp]` once the
        // prologue's callee-save count is known: IRGen emits no direct
        // positive-disp RBP loads for params. Pressure from high-arity
        // functions is handled by the allocator, which may spill the
        // param vreg.
        paramReg = allocXmmFor(type);
        st.abiParams.push_back({name, type});
        st.abiVRegs.push_back(paramReg);
    } else {
        // Both register-passed and stack-passed GPR params get a
        // virtual GPR. cc_lowering inserts COPY (register-passed)
        // or a slot-form MOV (stack-passed); FrameFinalize resolves
        // the slot to the concrete `[RBP+disp]` once the prologue
        // size is known: IRGen emits no direct positive-disp RBP
        // loads for params. Pressure from high-arity functions is
        // handled by the allocator, which may spill the param vreg;
        // cc_lowering then emits a direct store from the incoming
        // reg/stack-slot into the spill slot.
        // A by-pointer param's register holds an ADDRESS, so it is a word
        // whatever the pointee's size is; a by-value param's register holds
        // the value and takes the type's class. The test is the same one
        // that sets isPointerParam below, hoisted so the vreg is minted
        // with the right class in the first place.
        byPointer = types_.passByPointer(type);
        paramReg = byPointer ? allocGprWord() : allocGprFor(type);
        // No per-index paramVirtRegs write: the ABI collection below assigns
        // the whole vector from abiVRegs once every param is classified.
        st.abiParams.push_back({name, type});
        st.abiVRegs.push_back(paramReg);
        // Large types (>8 bytes) are passed by pointer per Windows x64 ABI.
        // hasDestructor types are also passed by pointer (caller passes address).
        // Rvalue ref (T&&) is also passed by pointer (address of source data).
        // Buffers (T<N>) are array-like: the caller materialises them in
        // memory and passes the address (see genBufferLiteral + the buffer
        // case in the identifier reader), so they are pass-by-pointer
        // regardless of size. Without the isBuffer() arm a small buffer
        // (e.g. int<2>, 8 bytes) would be misclassified as a by-value
        // register param, and genLValueAddr would spill the address-holding
        // register as if it were the buffer's data -- feeding the pointer
        // value into buf[0] (garbage). Mirrors the `size > 8 || isBuffer()`
        // rule on the caller/reader side.
    }
    // Borrowed means callee doesn't own -- T&& is NOT borrowed (callee owns)
    const Drop drop = (isByRef && !(type && type->isRvalueRef())) ? Drop::Never
                                                                  : Drop::AtScopeEnd;

    // OWNING A PARAMETER MEANS DROPPING IT, and this is where the register is
    // known for certain. A T&& parameter is callee-owned (the caller emitted
    // MOVE_OWNERSHIP and gave up its own drop), so without an entry here the
    // bytes are never freed by anyone: measured as one leaked string per call
    // for a callee that did not move out of its parameter.
    //
    // An ACTOR's needsCleanup parameter is not here: spawn's heap cell owns it and
    // the runtime drops it at the actor's death, however the actor dies (the body
    // binds it borrowed, as a coroutine binds its env).
    //
    // The DROPPED TYPE for a T&& is the BASE: the parameter holds the address of
    // a T, and it is a T that has a destructor.
    if (currentFunc_ && type) {
        const bool ownedRvalueRef = type->isRvalueRef();
        if (ownedRvalueRef) {
            auto dropType = type->base ? type->base : type;
            // A MOVE CONSTRUCTOR IS EXEMPT: emptying its source is the ctor's own
            // contract. Dropping it there can only ever be a null-drop -- but a
            // null-drop is still an executed DROP, and `Move IR - moved array has
            // fewer DROPs than copied` asserts that a move elides cleanup rather
            // than performing a no-op version of it. Array's move ctor empties its
            // source by pointer surgery (`src.ptr =@ null`), which drop
            // elaboration cannot see as a consume, so without this the drop would
            // be added and the count would match the copy path.
            //
            // A move ctor is recognized as the registry recognizes a constructor:
            // named after its type AND returning it. The shape alone (T&& in, T
            // out) also matches an ordinary function such as `f(int[]&& a) ->
            // int[] { return a; }`, whose argument would then never be dropped.
            const bool isMoveCtorOfDropType =
                ownedRvalueRef && currentFunc_->returnType == dropType &&
                currentFunc_->declaredName ==
                    CallableRegistry::extractBaseTypeName(dropType);
            if (!isMoveCtorOfDropType && types_.needsCleanup(dropType) &&
                paramReg != NO_REG) {
                currentFunc_->ownedParams.push_back({paramReg, dropType});
            }
        }
    }

    // A borrowed parameter is the caller's object; every other one (a value, a pointer's
    // own value, a `T&&` the caller gave up) is the callee's.
    declareVar(name, VarInfo(Home::ofRegister(paramReg, type, byPointer), drop,
                             drop == Drop::Never ? Own::Borrowed : Own::Owned, type));
}

// Phase of setupParams: bind the MEMORY-class, Vector2-shaped and split-aggregate
// parameters, after the ABI list is published.
void IRGen::setupParamHomes(ParamSetupState& st) {
    // MEMORY-class parameter: the variable IS the caller's copy in its argument
    // area, which the ABI gives the callee to read and write. It is stable for
    // the whole call (the caller is suspended, and a tail call never passes
    // arguments on the stack), and no pointer into a by-value parameter may
    // outlive the call (the checker refuses returning one), so a second copy
    // into our own frame would buy nothing.
    for (const MemParamHome& h : st.memParamHomes) {
        declareVar(h.name, VarInfo(Home::ofRegister(h.incoming, h.type, true),
                                   Drop::AtScopeEnd, Own::Owned, h.type));
    }

    // Vector2-shaped: bitcast the arriving XMM back to a GPR value.
    for (const XmmWholeParam& p : st.xmmWholeValueParams) {
        // MOVQ moves all 64 bits out of the XMM, so the destination is a raw
        // bit pattern crossing from an XMM -- allocGprWord's stated case, not
        // the aggregate's own (possibly narrower) class.
        VReg reg = allocGprWord();
        emit(Instr::movq_rx(reg, p.xmm));
        currentFunc_->xmmWholeParamValues.push_back(reg);
        declareVar(p.name, VarInfo(Home::ofRegister(reg, p.type, false), Drop::AtScopeEnd,
                                   Own::Owned, p.type));
    }

    // Reassemble each aggregate parameter into its home and bind the variable
    // to the home's address. Emitted after the whole list is fixed, so the
    // address-defining LEAs cannot land on a register another parameter's
    // arrival copy still needs -- cc_lowering's copies all precede the body.
    for (const AggParamHome& h : st.aggHomes) {
        VReg addr = allocGprWord();
        emitFrameAddr(addr, h.offset);
        for (int e = 0; e < h.count; ++e) {
            if (h.partIsSse[e]) {
                emit(Instr::movsd_mr(addr, static_cast<int32_t>(e * 8), h.parts[e]));
            } else {
                emitStore(addr, static_cast<int32_t>(e * 8), h.parts[e], /*size=*/8);
            }
        }
        // The body reads it as a pointer, Phorm's representation for anything
        // over 8 bytes.
        declareVar(h.name, VarInfo(Home::ofRegister(addr, h.type, true), Drop::AtScopeEnd,
                                   Own::Owned, h.type));
    }
}

void IRGen::setupParams(const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params) {
    // Pure virtual register model:
    // - Allocate virtual registers for parameters and store in paramVirtRegs
    // - CC Lowering reads paramVirtRegs and inserts COPY from physical regs
    // - RegAlloc handles the physical-to-virtual mapping and spills as needed
    //
    // Pass-by-reference for hasDestructor types:
    // - Types with hasDestructor (arrays, maps, strings, structs with ref fields)
    //   are passed by reference (caller passes address of their variable)
    // - The register holds the address, and access auto-dereferences
    // - These parameters are "borrowed" from the caller, not owned

    // Initialize paramVirtRegs for CC Lowering to use
    currentFunc_->paramVirtRegs.resize(params.size(), NO_REG);

    ParamSetupState st;
    st.abiParams.reserve(params.size() + 2);
    st.abiVRegs.reserve(params.size() + 2);

    // Where each parameter arrives, classified as the UNSPLIT list the way every caller
    // classifies its arguments (sysv::classifyArgList): a register-pair aggregate is split only
    // if it got its registers, and otherwise arrives by value on the stack like a MEMORY-class
    // one. A hidden return pointer, set up by initFunctionEntry, takes the first one.
    if (params.size() > 64)
        throw std::runtime_error("IRGen::setupParams: >64 parameters unsupported");
    std::vector<TypeInfo::ConstPointer> paramTypes;
    paramTypes.reserve(params.size());
    for (const auto& p : params) paramTypes.push_back(p.second);
    x64::AbiArgClass paramCls[64];
    x64::AbiArgPlacement paramLoc[64];
    sysv::classifyArgList(types_, paramTypes.data(), paramTypes.size(), nullptr,
                          /*hasSret=*/currentFunc_->hiddenRetPtrVReg != NO_REG, paramCls, paramLoc);

    for (size_t i = 0; i < params.size(); ++i) {
        const auto& [name, type] = params[i];

        if (nativeAggregates_ && setupParamAbiSplit(name, type, paramLoc[i], st)) continue;

        setupParamValue(name, type, st);
    }

    // Publish the ABI-visible list SEPARATELY. cc_lowering classifies from it,
    // and it matches element for element what splitAggregateArgs produces at a
    // call site -- so the two sides agree by construction rather than by two
    // aggregate rules kept in step by hand.
    //
    // `params` itself is left alone: it is the LANGUAGE view, and the front
    // end, name lookup and arity all read it. Overwriting it with the split
    // form would break type checking outright.
    currentFunc_->paramVirtRegs = st.abiVRegs;
    if (!st.aggHomes.empty() || !st.xmmWholeValueParams.empty() || !st.memParamHomes.empty()) {
        currentFunc_->abiParams = st.abiParams;
        currentFunc_->abiParamVRegs = st.abiVRegs;
    }

    setupParamHomes(st);
}
