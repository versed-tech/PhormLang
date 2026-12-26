#include <transphorm/interpreter.h>

#include <platphorm/image_run.h>  // phorm_stop_runtimes, runShutdownStep (teardown)
#include <platphorm/jit_debug.h>
#include <platphorm/race_perturb.h>  // stampIfStale cross-thread detector (perturb builds)
#include <platphorm/runtime_helpers.h> // phorm_set_fatal_shutdown_hook (panic path)
#include <platphorm/tls_runtime.h>  // phorm_tls_init_process / _set_block_size

#include <inphorm/vreg.h>  // hwIndex (the trace's written register)
#include <inphorm/x64_regs.h>  // isPhysicalXmm / isPhysicalReg (the trace's written register)

#include <transphorm/crash_diagnostics.h>  // crash_diag::install / InterpCtxScope
#include <transphorm/execution_context.h>  // VectorReg (the trace's written register)
#include <transphorm/execution_stats.h>
#include <transphorm/interpreter_runtime.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/irgen.h>  // for g_dump_trace
#include <transphorm/ISymbol.h>  // moduleQualifierDot (ensureProgramBody CALL re-resolve)
#include <transphorm/jit_compiler.h>
#include <transphorm/macro_debug.h>  // MACRO_LOG (buildReturnPoints stamp trace)
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/op_registry.h>   // renderInstr — canonical instruction renderer
#include <transphorm/phorm_flags.h>  // kLazyIrDebug (lazy-ir dangling probe)
#include <transphorm/phorm_runtime.h>  // RODUMP probe: built-in dumpIR
#include <transphorm/program_image.h>   // initialGlobalBlock
#include <transphorm/type_registry.h>

#include <unordered_set>  // buildReturnPoints: dedup Function* across program + registry
#include <unordered_map>  // rp-race detector: Function* -> last stamping thread
#include <mutex>          // rp-race detector map guard
#include <thread>         // rp-race detector: this_thread::get_id

// Platform-specific includes for high-resolution timer
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#else
#include <time.h>
#endif

// Thread-local interpreter pointer for runtime operator dispatch
thread_local Interpreter* g_currentInterpreter = nullptr;

Interpreter* getCurrentInterpreter() {
    return g_currentInterpreter;
}

// What `FatalShutdown`'s destructor does, reachable from platphorm without it having to
// know what an Interpreter is. Registered around the JIT `main` call and run by
// `phorm_panic` when the throw it would otherwise raise could reach no handler.
//
// The same teardown as the guard (stopAfterPanic), which is once-only, so whichever of the
// two reaches it first does it.
static void interpFatalShutdownHook() {
    if (g_currentInterpreter) {
        g_currentInterpreter->stopAfterPanic();
        return;
    }
    phorm_stop_runtimes(/*fatal=*/true, kPhormFatalMainResult, [] {});
}

// See the declaration.
ParamSlot classifyParamSlot(
        const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params,
        size_t i, const TypeRegistry& types) {
    constexpr size_t kMaxParams = 64;   // abiClassifyArgs' own cap
    // Classify through index `i` even when it is PAST params.size(): callers
    // iterate over the ARGUMENT count, which exceeds the declared parameter
    // count for synthesized and comptime calls, and an argument with no declared
    // parameter is still placed by the ABI. Those are treated as integer;
    // returning "not in a register" for them would put comptime's arguments on
    // the stack, where the callee never looks.
    const size_t n = (i + 1 > params.size() ? i + 1 : params.size()) < kMaxParams
                   ? (i + 1 > params.size() ? i + 1 : params.size())
                   : kMaxParams;
    bool isFP[kMaxParams] = {};
    for (size_t k = 0; k < n; ++k) {
        isFP[k] = k < params.size() && params[k].second != nullptr &&
                  types.isFloatingPoint(params[k].second);
    }
    x64::AbiArgPlacement placed[kMaxParams] = {};
    x64::abiClassifyArgs(isFP, n, /*hasSret=*/false, placed);

    ParamSlot s;
    if (i >= n) return s;   // only reachable past the 64-arg cap
    s.isFp       = placed[i].isFP;
    s.inRegister = (placed[i].reg >= 0);
    s.stackIndex = placed[i].stackOrd;
    // regIndex is a SLOT index into the trampoline's register spill, which is
    // laid out as NUM_PARAM_REGS integer slots followed by NUM_XMM_PARAM_REGS FP
    // slots -- not a physreg. Map the classifier's physreg back to its slot.
    if (s.inRegister) {
        const int8_t* bank = s.isFp ? x64::XMM_PARAM_REG : x64::PARAM_REG;
        const size_t  lim  = s.isFp ? x64::NUM_XMM_PARAM_REGS : x64::NUM_PARAM_REGS;
        for (size_t k = 0; k < lim; ++k) {
            if (bank[k] == placed[i].reg) { s.regIndex = k; break; }
        }
    }
    return s;
}

// ============================================================================
// Type-aware numeric operations
// ============================================================================

Interpreter::Interpreter(IR& prog, ProgramImage& image)
    : program(prog)
    , image_(&image)
    , globalMemory(image.data.globals)
    , globalBaseAddress(image.data.globalsBase)
    , ownGlobalBase_(image.data.ownGlobalsBase)
    , rodataMemory(image.data.rodata)
    , rodataBaseAddress(image.data.rodataBase)
    , rodataPtrRelocs_(image.data.rodataPtrRelocs)
{
    jitCompiler_.setImage(&image);
    // Every interpreter can call native code -- an extern, an intrinsic, a JIT-compiled
    // function -- and a call with an FP argument or return goes through the marshal stub,
    // so the stub exists before anything runs. A #run's interpreter never reaches the
    // program-run setup, and without this its first such call jumps to address 0.
    if (!jitCompiler_.init())
        throw std::runtime_error("Interpreter: could not emit the interp->native marshal stub");
    // Register runtime callbacks so coroutine/actor runtimes can call back
    // into the interpreter without depending on interpreter headers.
    static RuntimeCallbacks callbacks = createInterpreterCallbacks();
    setRuntimeCallbacks(&callbacks);

    // Register the crash/hang diagnostics (interp-state dumper into the SEH
    // handler; arms the watchdog if PHORM_WATCHDOG_MS is set). Idempotent, so
    // any Runtime construction installs it process-wide -- CLI and test harness
    // alike, not conphorm-only.
    crash_diag::install();

    // Allocate and initialize read-only data segment (.rodata)
    if (!program.rodata.data.empty()) {
        rodataMemory = program.rodata.data;  // Copy rodata bytes
        rodataBaseAddress = reinterpret_cast<int64_t>(rodataMemory.data());
    }

    // Under PHORM_DUMP_IR, dump this interpreter's full program — rodata
    // strings, globals with their initial bytes, and every function's IR.
    // evaluateRunBlock only surfaces the throwaway #run wrapper; this fills the
    // gap for comptime programs (materialized dep functions, run-block callees),
    // which are otherwise invisible.
    if (g_dump_ir) {
        const auto& rd = program.rodata.data;
        std::fprintf(stderr, "\n[COMPTIME-IR] === rodata (%zu bytes) ===\n", rd.size());
        size_t i = 0;
        while (i < rd.size()) {
            if (rd[i] >= 32 && rd[i] < 127) {
                size_t j = i;
                while (j < rd.size() && rd[j] >= 32 && rd[j] < 127) ++j;
                if (j - i >= 2)
                    std::fprintf(stderr, "  [%4zu] '%.*s'\n", i, (int)(j - i),
                                 (const char*)rd.data() + i);
                i = j;
            } else ++i;
        }
        std::fprintf(stderr, "[COMPTIME-IR] === globals (total=%zu, initData=%zu, %zu vars) ===\n",
                     program.globals.totalSize, program.globals.initialData.size(),
                     program.globals.variables.size());
        const auto& gd = program.globals.initialData;
        for (const auto& gv : program.globals.variables) {
            std::fprintf(stderr, "  off=%zu size=%zu name='%s' type='%s' bytes='",
                         (size_t)gv.offset, (size_t)gv.size, gv.name.c_str(),
                         gv.type ? gv.type->name.c_str() : "?");
            for (size_t k = 0; k < gv.size && gv.offset + k < gd.size(); ++k) {
                unsigned char c = gd[gv.offset + k];
                std::fprintf(stderr, "%c", (c >= 32 && c < 127) ? (char)c : '.');
            }
            std::fprintf(stderr, "'\n");
        }
        std::fflush(stderr);
        std::fflush(stdout);
        dumpIR(program);   // built-in full-IR dump (all materialized fns)
        std::fflush(stdout);
    }

    // Allocate and initialize global memory segment (.data/.bss)
    // The runtime buffer is [ imported dep blocks at their base | this program's
    // OWN 0-based block at ownGlobalBase ]. Imported blocks are the per-module 0-based segments the store
    // copied in (CompileContext::importedGlobals, at CompileContext::importBase); own globals follow at
    // importedTotalSize. A GLOBAL_ADDR resolves globalBase + (importBase[gmod] for a dep, else
    // ownGlobalBase) + module-local disp.
    const CompileContext& gctx = program.ctx;

    // The per-thread TLS block is the exact analogue of the globals buffer
    // above -- [ imported dep TLS segments at tlsBase | own segment at
    // importedTlsTotalSize ] -- but it is allocated PER THREAD by the runtime
    // rather than once here, so all this stage does is publish the size and
    // make sure the main thread has a block. A program with no threadlocals
    // publishes 0 and allocates nothing. Do NOT defer this to the first
    // TLS_ADDR: a thread must hold a valid block from the moment it starts
    // running Phorm, not from its first threadlocal touch.
    if (kLazyIrDebug)
        fprintf(stderr, "[tlsarm] own=%zu importedTotal=%zu importedSegs=%zu -> block=%zu\n",
                gctx.tlsGlobals.totalSize, gctx.importedTlsTotalSize,
                gctx.importedTls.size(), gctx.tlsTotalSize());
    if (size_t tlsSize = gctx.tlsTotalSize()) {
        phorm_tls_init_process(tlsSize);
        phorm_tls_set_block_size(tlsSize);
    }

    const size_t depSize = gctx.importedTotalSize;   // = own block base
    const size_t ownSize = program.globals.totalSize;
    size_t totalGlobalSize = depSize + ownSize;
    ownGlobalBase_ = depSize;   // own block sits after all imported blocks; resolver adds this for own refs
    if (totalGlobalSize > 0) {
        globalMemory = initialGlobalBlock(program);   // dep blocks at their bases, then the own block
        globalBaseAddress = reinterpret_cast<int64_t>(globalMemory.data());

        // WHAT IS ACTUALLY AT EACH IMPORTED BASE, after the copies above. The segment
        // handoff logs bytes COPIED INTO THE SEGMENT ([gdep]); this logs bytes PRESENT IN
        // THIS INTERPRETER, which is a different claim and the one a reader of a
        // wrong-value-at-comptime bug needs. Separates "never copied here" from "copied
        // and read from the wrong address".
        if (kLazyIrDebug) {
            for (const auto& [mod, seg] : gctx.importedGlobals) {
                auto bit = gctx.importBase.find(mod);
                if (bit == gctx.importBase.end()) continue;
                const size_t base = bit->second;
                // NON-ZERO COUNTS, not the first few bytes: a segment's first variable may
                // legitimately be zero, so a head dump cannot tell "not copied" from
                // "copied, and starts with zeros". These two counts can.
                size_t nzSeg = 0;
                for (char c : seg.initialData) if (c != 0) ++nzSeg;
                size_t nzMem = 0;
                for (size_t k = 0; k < seg.totalSize && base + k < totalGlobalSize; ++k)
                    if (globalMemory[base + k] != 0) ++nzMem;
                fprintf(stderr, "[gmem] '%s' base=%zu size=%zu segInitial=%zu nzSeg=%zu nzMem=%zu%s\n",
                        mod.c_str(), base, seg.totalSize, seg.initialData.size(), nzSeg, nzMem,
                        nzSeg != nzMem ? "   <== MISMATCH: segment data did not reach global memory" : "");
            }
        }

        PMOD_LOG("Interpreter::ctor: totalGlobalSize=" << totalGlobalSize
                 << " initialDataSize=" << program.globals.initialData.size()
                 << " variables=" << program.globals.variables.size()
                 << " initFunction=" << (program.initFunction ? "yes" : "null"));

        // Function-pointer globals hold funcIds of THIS program's registry.
        stampFunctionPointersFrom(0);
    }
}

void Interpreter::stampFunctionPointersFrom(size_t from) {
    stampFunctionPointerGlobals(program, globalMemory, from, [&](const CallableInfo& target) {
        if (target.kind != CallableInfo::ImplKind::EXTERN) return;
        auto* externInfo = program.callables.getExternFunc(target.name);
        if (externInfo && !externInfo->funcPtr) program.callables.resolveExtern(externInfo);
    });
}

Interpreter::~Interpreter() {
    // Clear thread-local pointer to prevent dangling access during destruction
    if (g_currentInterpreter == this) {
        g_currentInterpreter = nullptr;
    }

    // Clear jitCode pointers on the callables: the code lives in this run's image, which may
    // die with this Interpreter while the registry lives on, so any jitCode into it would dangle.
    for (auto& func : program.functions) {
        func->nativeCode = nullptr;
        if (func->callable) {
            func->callable->jitCode = nullptr;
        }
    }
}

void Interpreter::collectRodataRelocSlots() {
    // Record every global slot that currently holds a rodata
    // pointer, so resyncRodata() can re-bake it if the rodata buffer relocates. Run
    // ONCE, right after runInit (pointers are baked, rodata is at its initial size).
    // A flat 8-byte-aligned scan of globalMemory: any word whose value falls inside
    // the rodata range IS a baked rodata pointer -- a statically-initialised global's
    // value is a compile-time constant and can only equal a runtime rodata heap
    // address by being one (function_ptr globals hold small funcIds; ints/size_t hold
    // literals). This subsumes buffers (char*<N>) and struct char* fields for free.
    rodataPtrRelocs_.clear();
    if (rodataMemory.empty() || globalMemory.size() < 8) return;
    const int64_t base = rodataBaseAddress;
    const int64_t end  = base + static_cast<int64_t>(rodataMemory.size());
    const size_t n = globalMemory.size();
    for (size_t off = 0; off + 8 <= n; off += 8) {
        int64_t v;
        std::memcpy(&v, globalMemory.data() + off, sizeof(int64_t));
        if (v >= base && v < end)
            rodataPtrRelocs_.push_back({off, static_cast<size_t>(v - base)});
    }
}

void Interpreter::resyncRodata() {
    // The program's rodata grew (a later graft added literals);
    // copy the new tail into this interpreter's rodata buffer. If the buffer
    // relocated, update the base and re-bake every recorded global rodata pointer to
    // newBase + rodataOffset so nothing dangles. The recorded slot OFFSETS stay
    // valid across a globalMemory resize (resyncGlobals), so that may run either
    // side of this.
    const auto& src = program.rodata.data;
    if (src.size() <= rodataMemory.size()) return;   // no growth
    rodataMemory.insert(rodataMemory.end(),
                        src.begin() + static_cast<std::ptrdiff_t>(rodataMemory.size()),
                        src.end());
    const int64_t newBase = reinterpret_cast<int64_t>(rodataMemory.data());
    if (newBase == rodataBaseAddress) return;        // grew in place; no re-bake needed
    rodataBaseAddress = newBase;
    for (const auto& r : rodataPtrRelocs_) {
        const int64_t nv = newBase + static_cast<int64_t>(r.rodataOffset);
        std::memcpy(globalMemory.data() + r.slotOffset, &nv, sizeof(int64_t));
    }
}

void Interpreter::resyncGlobals() {
    // Counterpart to resyncRodata for the .data/.bss segment. A later graft can
    // add a global -- e.g. a comptime macro with a 32-bit float parameter: a float
    // argument cannot be materialised as an immediate (a double can: `mov r64,
    // bits` + `movq`) so it is emitted as a global loaded with LEA + MOVSS. Without
    // this, the second and later such grafts index one slot past a buffer sized
    // before that global existed.
    const size_t depSize = program.ctx.importedTotalSize;
    const size_t want    = depSize + program.globals.totalSize;
    const size_t have    = globalMemory.size();
    if (want <= have) return;                     // no growth

    // Copy initial data for the NEW tail only. Re-copying the whole own block
    // would clobber whatever earlier grafts already wrote into it.
    const size_t oldOwn = have > depSize ? have - depSize : 0;
    globalMemory.resize(want, 0);                 // zero-init, like .bss
    const auto& init = program.globals.initialData;
    const size_t initEnd = std::min(init.size(), program.globals.totalSize);
    if (initEnd > oldOwn) {
        std::memcpy(globalMemory.data() + depSize + oldOwn,
                    init.data() + oldOwn, initEnd - oldOwn);
    }
    stampFunctionPointersFrom(have);
    // The resize may have moved the buffer; GLOBAL_ADDR resolves against this.
    globalBaseAddress = reinterpret_cast<int64_t>(globalMemory.data());
}

void Interpreter::syncOwnGlobal(size_t offset, const uint8_t* data, size_t n) {
    const size_t at = ownGlobalBase_ + offset;
    if (at + n > globalMemory.size()) return;   // not copied yet: resyncGlobals' growth will carry it
    std::memcpy(globalMemory.data() + at, data, n);
}

Function* Interpreter::ensureProgramBody(Function* func,
                                         [[maybe_unused]] ExecutionContext& ctx) {
    if (!func) return nullptr;

    // Ensure a body's CALL returnPoints exist before it is dispatched. Every
    // path that returns a body from here leaves it built, so a body already in
    // program.functions but never stamped is made ready instead of dispatched
    // with a null RP.
    auto stampIfStale = [&](Function* f) -> Function* {
        // Built => valid for ANY context, for the Function's whole life. There is
        // no per-context variant to go stale, so this is the only gate.
        if (!f || f->returnPointsBuilt) return f;

#ifdef PHORM_RACE_PERTURB
        // STANDING DETECTOR for the shared-IR return-point race, a recurring class
        // here. Stamping `in.returnPoint` (on the SHARED Instruction) to point into
        // the DISPATCHING context's own deque lets one thread's in-flight CALL
        // resume through a pointer owned by a context it does not control,
        // dangling once that context dies: an intermittent AV in doReturn.
        //
        // Points are program-lifetime and `returnPointsBuilt` short-circuits
        // above, so reaching here on two threads at once means only that both
        // found the body unbuilt -- which buildFunctionReturnPoints serializes.
        // A NON-ZERO count is therefore not a bug by itself; a count that grows
        // without bound, or any return to per-context stamping, is.
        {
            static std::mutex rpOwnerMu;
            static std::unordered_map<Function*, std::thread::id> rpOwner;
            static std::atomic<uint64_t> crossThreadStamps{0};
            const std::thread::id me = std::this_thread::get_id();
            std::lock_guard<std::mutex> guard(rpOwnerMu);
            auto it = rpOwner.find(f);
            const bool crossThread = (it != rpOwner.end() && it->second != me);
            if (crossThread) {
                const uint64_t n = ++crossThreadStamps;
                std::fprintf(stderr,
                    "[rp-race] cross-thread build of an unbuilt body #%llu fn='%s'\n",
                    static_cast<unsigned long long>(n), f->name.c_str());
            }
            rpOwner[f] = me;
            // Yield ONLY at the hazardous window -- a body another thread stamped.
            // Yielding on every stamp instead makes the perturb build unusably slow
            // (this runs per dispatch, and 200us each turns a 0.5s test into
            // minutes), which is not "widening a window", it is hiding it.
            if (crossThread) { racePerturbYield(); }
        }
#endif
        // PROGRAM-LIFETIME, not per-context. A ReturnPoint allocated from `ctx`
        // and stamped into the SHARED instruction is only safe while a body
        // belongs to exactly one context. `spawn_thread` breaks that:
        // executeFunction gives every spawned thread a fresh context with a fresh
        // rpGen, so each thread would re-stamp the same instructions to point into
        // its own deque, and the loser's in-flight CALL would resume through a
        // pointer that died with the winner's context.
        //
        // ReturnPoint is pure static IR metadata (func, block, resume index,
        // static cleanup), so one set is correct for every context; building it
        // on the Function makes the pointer outlive any of them.
        buildFunctionReturnPoints(*f);
        return f;
    };

    for (auto& f : program.functions) {
        if (f.get() == func) return stampIfStale(func);
    }
    // Prefer an already-adopted body of the same shape (name + instruction
    // count). Do NOT match on name alone — buildTypeLifecycleLocally may have
    // left an incomplete same-named glue in program.functions (fewer instrs).
    auto instrCount = [](const Function* f) {
        size_t n = 0;
        for (const auto& b : f->blocks)
            if (b) n += b->instructions.size();
        return n;
    };
    const size_t wantN = instrCount(func);
    for (auto& f : program.functions) {
        if (f && f->name == func->name && f->module == func->module &&
            instrCount(f.get()) == wantN)
            return stampIfStale(f.get());
    }

    auto cloned = func->clone();
    // Re-resolve CALL targets into THIS program's registry (clone copies foreign
    // callTarget pointers verbatim, the same hazard as serveDepInitFunctions).
    for (auto& block : cloned->blocks) {
        if (!block) continue;
        for (auto& instr : block->instructions) {
            // FUNC_ADDR joins CALL/TAIL_JMP here rather than resolving its name
            // at EXECUTION time: the value never changes, and the resolution
            // has its home right here.
            const bool isCall = (instr.op == OpRegistry::CALL ||
                                 instr.op == OpRegistry::TAIL_JMP);
            const bool isFuncAddr = (instr.op == OpRegistry::FUNC_ADDR);
            if (!isCall && !isFuncAddr) continue;
            if (isCall) instr.returnPoint = nullptr;
            if (CallableInfo* resolved = program.callables.resolveCallName(instr.funcName)) {
                instr.callTarget = resolved;
                // Only a call has a return type to recover; FUNC_ADDR wants the
                // callable purely for its funcId.
                if (isCall && !instr.callReturnType)
                    instr.callReturnType = resolved->returnType();
            }
        }
    }

    Function* out = cloned.get();
    program.functions.push_back(std::move(cloned));

    // Build the adopted clone's return points PROGRAM-LIFETIME, on the Function
    // itself. Do not rebuild the whole program -- other Functions' returnPoint
    // pointers must stay stable for the rest of this run.
    //
    // Allocating from `ctx` would tie the clone's points to the adopting
    // context, and a body adopted on one thread and later dispatched on another
    // would carry pointers into a context that can die first. Points on the
    // Function outlive every context, so `returnPointsBuilt` alone gates
    // it from here and no rpGen stamp is needed.
    buildFunctionReturnPoints(*out);
    if (kLazyIrDebug)
        fprintf(stderr, "[lazy-ir] adopt-dtor '%s' foreign=%p -> inProg=%p\n",
                out->name.c_str(), (void*)func, (void*)out);
    return out;
}

Function* Interpreter::adoptForDispatch(CallableInfo* ci, ExecutionContext& ctx) {
    if (!ci) return nullptr;
    Function* f = linkedFunction(ci);
    // Fast path (O(1)): no body, or already built. A built body carries
    // program-lifetime return points, valid in any context, so it is safe to
    // dispatch directly. This is the common case: ordinary local calls never
    // touch ensureProgramBody.
    if (!f || f->returnPointsBuilt) return f;
    // Miss: the body is FOREIGN to this program, or simply not built yet.
    // ensureProgramBody clones-if-foreign into program.functions + builds.
    // Do NOT cache the adopted body back onto ci->function: the ci is per-Runtime
    // and outlives a throwaway comptime-eval program, so caching a per-eval body
    // there would dangle (the exact hazard buildReturnPoints' foreign-skip guard
    // avoids -> "destructor not linked" / UAF). Foreign dispatches are rare
    // (comptime imports); the hot local path above stays O(1) regardless.
    return ensureProgramBody(f, ctx);
}

int64_t Interpreter::callFunctionOnContext(ExecutionContext& ctx, Function* func, std::vector<int64_t> args) {
    if (!func || !func->entryBlock) {
        throw std::runtime_error("callFunctionOnContext: invalid function");
    }

    // Captured BEFORE the zero-init below, and restored to exactly this value
    // on the way out: a ctx that arrived with RSP == 0 leaves with RSP == 0.
    // The restore also releases the outgoing-argument area reserved further
    // down (callFunctionRegisterArgs restores only to its own entry RSP,
    // which is already past that reservation).
    int64_t savedRSP = ctx.cpu.gpr[x64::RSP];

    // Initialize RSP if not already set. Must happen BEFORE the outgoing area
    // is reserved and the overflow arguments are written through it.
    if (savedRSP == 0) {
        ctx.cpu.gpr[x64::RSP] = ctx.callStack.initialRSP();
    }

    // Do NOT rebuild returnPoints here. Instruction::returnPoint is a
    // shared field populated once at buildReturnPoints(mainCtx_) time;
    // workers and nested synthetic calls must reuse the main context's
    // stable pointers. Rebuilding on a per-thread ctx would point
    // instr.returnPoint into that ctx's vector, and when the ctx is
    // destroyed (worker exits) the pointers become dangling — ASan
    // catches this as a heap-use-after-free in the next RET on main.

    // Lay out the arguments exactly as a real caller does, THEN push the
    // synthetic return address. The order is load-bearing: the callee reads
    // overflow arg i (i >= NUM_PARAM_REGS) at
    // [caller_rsp + SHADOW_SPACE + (i - NUM_PARAM_REGS) * 8], and "caller_rsp"
    // means the value BEFORE the call pushed its return address.
    //
    // Every argument is placed, FP ones included: the JIT compiles nearly
    // everything, so the trampoline path this backs is rarely reached, but a C
    // callback entering here has an arbitrary signature as the normal case.
    const size_t numArgs = args.size();
    const size_t numOverflow =
        (numArgs > x64::NUM_PARAM_REGS) ? numArgs - x64::NUM_PARAM_REGS : 0;

    // Outgoing-argument area: shadow space (Win64) plus one slot per overflow
    // arg, rounded so RSP stays 16-aligned. Reserved even with no overflow,
    // because a callee may legitimately spill its register params into the
    // shadow space its caller is required to provide.
    int64_t outgoingArea =
        static_cast<int64_t>(x64::SHADOW_SPACE_SIZE + numOverflow * 8);
    if (outgoingArea > 0) {
        outgoingArea = (outgoingArea + 15) & ~static_cast<int64_t>(15);
        ctx.cpu.gpr[x64::RSP] -= outgoingArea;
    }
    // Place each argument where the ABI says the callee will look for it: its
    // integer or FP param register, or the overflow slot it spilled to.
    for (size_t i = 0; i < numArgs; ++i) {
        const ParamSlot s = classifyParamSlot(func->params, i, program.types);
        if (!s.inRegister) {
            int64_t slot = ctx.cpu.gpr[x64::RSP].val
                         + static_cast<int64_t>(x64::SHADOW_SPACE_SIZE + s.stackIndex * 8);
            *reinterpret_cast<int64_t*>(slot) = args[i];
        } else if (s.isFp) {
            ctx.cpu.vec[x64::XMM_PARAM_REG[s.regIndex]].i64[0] = args[i];
        } else {
            ctx.cpu.gpr[x64::PARAM_REG[s.regIndex]] = args[i];
        }
    }

    int64_t result = callFunctionRegisterArgs(ctx, func);

    // Release the outgoing-argument area along with everything else this
    // synthetic call touched.
    ctx.cpu.gpr[x64::RSP] = savedRSP;
    return result;
}

// Run `func` to completion on `ctx` with the CPU registers EXACTLY as the
// caller left them: no argument marshalling, no outgoing-argument area. This
// is the raw-machine-call shape, and it has two callers that reach it from
// opposite directions -- callFunctionOnContext, which marshals a `vector` of
// arguments into their ABI homes and then delegates here, and the `#asm` block
// walk's `CALL name`, where the block placed the arguments in registers itself
// and there is nothing to marshal.
//
// It is also the ONLY shape an asm-block call can take. The block walk is a
// C++ loop inside executeInstr, so a call that transferred control the way
// OpRegistry::CALL does -- set ctx.currentFunction/pc and let the callee's RET
// resume from a pushed ReturnPoint -- would have no return point inside that
// loop to come back to. Running the callee to completion right here is what a
// real `call` looks like from the block's point of view, and it leaves the
// callee's register effects on the shared CPUState exactly as hardware would.
// How many nested runs (this function's loop) are executing on this thread. Such a loop cannot run
// a CALL again, so a coroutine resumed inside one may not give up the actor (interpCoroResume).
static thread_local int t_plainNestedRuns = 0;

bool interpInPlainNestedRun() { return t_plainNestedRuns > 0; }

int64_t Interpreter::callFunctionRegisterArgs(ExecutionContext& ctx, Function* func) {
    if (!func || !func->entryBlock) {
        throw std::runtime_error("callFunctionRegisterArgs: invalid function");
    }
    struct NestedRun {
        NestedRun() { ++t_plainNestedRuns; }
        ~NestedRun() { --t_plainNestedRuns; }
    } nestedRun;
    if (ctx.cpu.gpr[x64::RSP] == 0) {
        throw std::runtime_error(
            "callFunctionRegisterArgs: RSP is 0 -- the context has no stack, so "
            "the synthetic return point would be pushed through a null pointer");
    }

    // Save current execution state
    BasicBlock* savedPc = ctx.pc;
    size_t savedInstrIndex = ctx.instrIndex;
    Function* savedCurrentFunction = ctx.currentFunction;
    int64_t savedRSP = ctx.cpu.gpr[x64::RSP];
    int64_t savedRBP = ctx.cpu.gpr[x64::RBP];
    // The call chain back to its depth on ANY exit: a throw out of the callee leaves the
    // calls it was inside on the chain, and this context runs on (mainCtx_ is reused).
    struct ChainDepth {
        ExecutionContext& c;
        size_t depth;
        ~ChainDepth() { c.callChain.resize(depth); }
    } chainDepth{ctx, ctx.callChain.size()};
    // X86_RET's sentinel-rp branch writes ctx.returnValue = RAX on the
    // synthetic call's final return. If this ctx is mainCtx_ and main
    // has already finished (e.g., JIT path set mainCtx_.returnValue to
    // main's real result), a subsequent callFunctionSync (argv dtor,
    // fini, etc.) would stomp that result with the synthetic call's
    // RAX, so a program that returned 42 would exit with garbage.
    // Restore on exit; the caller gets the synthetic return from
    // ctx.cpu.gpr[RAX] via `result` below.
    int64_t savedReturnValue = ctx.returnValue;

    // Push sentinel return point (nullptr signals synthetic call)
    ctx.cpu.gpr[x64::RSP] -= 8;
    *reinterpret_cast<ReturnPoint**>(ctx.cpu.gpr[x64::RSP].val) = nullptr;

    // Jump to callee
    ctx.currentFunction = func;
    ctx.pc = func->entryBlock;
    ctx.instrIndex = 0;

    // Execute until we return from the synthetic call
    // X86_RET sets pc = nullptr when returnBlock is nullptr
    while (ctx.pc) {
        if (ctx.instrIndex >= ctx.pc->instructions.size()) {
            break;
        }

        Instruction& i = ctx.pc->instructions[ctx.instrIndex++];
        if (g_dump_trace) {
            std::cout << "  [sync:" << ctx.currentFunction->name.c_str() << "] "
                      << renderInstr(i) << '\n' << std::flush;
        }
        executeInstr(ctx, i);
    }

    // HOST boundary, for the same reason as the four call-completion boundaries
    // in interpreter_execution.cpp: the callee does not widen its own narrow
    // return, and this `result` is handed to C++ as a full int64. Taking the
    // width from the CALLEE'S declared return type rather than a CALL stamp,
    // because a synthetic call has no CALL instruction to read.
    //
    // Not theoretical for a sub-32-bit return: 8- and 16-bit x86 writes PRESERVE
    // the upper bits (only 32-bit writes zero them), so a `bool` produced by
    // `setcc al` reaches here with whatever the callee left above bit 7.
    int64_t result = ctx.cpu.gpr[x64::RAX];
    if (func->returnType && program.types.isIntegral(func->returnType) &&
        func->returnType->size > 0 && func->returnType->size < 8) {
        GPReg canon = ctx.cpu.gpr[x64::RAX];
        canonicalizeNarrowWidth(canon,
                                static_cast<uint8_t>(func->returnType->size),
                                program.types.isSigned(func->returnType));
        result = canon.val;
    }

    // Restore state
    ctx.pc = savedPc;
    ctx.instrIndex = savedInstrIndex;
    ctx.currentFunction = savedCurrentFunction;
    ctx.cpu.gpr[x64::RSP] = savedRSP;
    ctx.cpu.gpr[x64::RBP] = savedRBP;
    ctx.returnValue = savedReturnValue;

    return result;
}

int64_t Interpreter::callFunctionSync(Function* func, std::vector<int64_t> args) {
    return callFunctionOnContext(mainCtx_, func, std::move(args));
}

int64_t Interpreter::callFunctionSync(ISymbol funcName, std::vector<int64_t> args) {
    Function* func = program.getFunction(funcName);
    if (!func) {
        throw std::runtime_error(std::string("callFunctionSync: function not found: ") + funcName.c_str());
    }
    return callFunctionSync(func, std::move(args));
}

bool Interpreter::runLifecycleNative(Function* fn) {
    if (fn && fn->nativeCode) {
        reinterpret_cast<void (*)()>(fn->nativeCode)();
        return true;
    }
    if (fn && fn->irReleased)
        throw std::runtime_error(std::string("lifecycle body '") + fn->name.c_str()
            + "' had its IR released but has no native code to run");
    return false;
}

void Interpreter::captureImageEntries() {
    ImageEntries& e = image_->entries;
    auto native = [](Function* fn) -> void* {
        if (!fn->nativeCode)
            throw std::runtime_error(std::string("captureImageEntries: '") + fn->name.c_str()
                + "' has no native code");
        return fn->nativeCode;
    };
    auto natives = [&](std::vector<void*>& out, const std::vector<Function*>& fns) {
        for (Function* fn : fns) out.push_back(native(fn));
    };
    const ImageEntryFunctions f = imageEntryFunctions(program);
    if (!f.main) throw std::runtime_error("captureImageEntries: no main function");
    e.main = native(f.main);
    e.mainAcceptsArgs = f.mainAcceptsArgs;
    natives(e.init, f.init);
    natives(e.thaw, f.thaw);
    natives(e.entry, f.entry);
    natives(e.exit, f.exit);
    natives(e.fini, f.fini);
    e.tlsBlockSize = program.ctx.tlsTotalSize();
    if (e.tlsBlockSize)
        for (const TlsDestructor& d : tlsDestructors(program)) e.tlsDtors.push_back({d.funcId, d.base});

    // The foreign-bind slots, so a bind made after this reads the image, not the registry.
    ImageCallableSlots& slots = image_->callableSlots;
    const uint32_t n = program.callables.numFuncIds();
    slots.nativeSite.assign(n, 0);
    slots.bound.assign(n, nullptr);
    for (uint32_t id = 0; id < n; ++id) {
        if (!program.callables.isNativeSite(id)) continue;
        slots.nativeSite[id] = 1;
        slots.bound[id] = program.callables.boundAddress(id);
    }
    {
        std::lock_guard<std::mutex> lk(program.callables.bindMutex);
        slots.binds = program.callables.binds;
    }
    e.complete = true;
}

size_t Interpreter::releaseNativeCompiledBodies(size_t* kept) {
    // ALL OR NOTHING. A body that stays interpreted can reach any other function
    // through paths that step IR directly (a DROP's destructor call, an interpreted
    // CALL), so one function without native code means none can be released.
    *kept = 0;
    for (auto& fn : program.functions)
        if (fn && !fn->irReleased && !fn->nativeCode) ++*kept;
    if (*kept > 0) return 0;
    captureImageEntries();
    size_t released = 0;
    for (auto& fn : program.functions) {
        if (!fn || fn->irReleased) continue;
        fn->releaseBody();
        ++released;
    }
    return released;
}

void Interpreter::runInit() {
    // Set thread-local interpreter pointer for runtime operator dispatch
    g_currentInterpreter = this;

    // Run one __phorm_init-shaped function to completion in its own context.
    auto runInitFn = [this](Function* fn) {
        if (runLifecycleNative(fn)) return;
        if (!fn || !fn->entryBlock) return;
        ExecutionContext initCtx;
        initCtx.currentFunction = fn;
        initCtx.pc = fn->entryBlock;
        initCtx.instrIndex = 0;

        // Build return points for init context
        buildReturnPoints(initCtx);

        // Initialize RSP to top of stack
        initCtx.initializeStack();

        // Push sentinel return point (nullptr signals top-level return)
        initCtx.cpu.gpr[x64::RSP] -= 8;
        *reinterpret_cast<ReturnPoint**>(initCtx.cpu.gpr[x64::RSP].val) = nullptr;

        crash_diag::InterpCtxScope _initCtxScope(&initCtx);
        while (initCtx.pc) {
            if (initCtx.instrIndex >= initCtx.pc->instructions.size()) {
                break;
            }
            Instruction& i = initCtx.pc->instructions[initCtx.instrIndex++];
            if (g_dump_trace) {
                std::cout << "  [init] " << renderInstr(i) << '\n' << std::flush;
            }
            executeInstr(initCtx, i);
        }
    };

    // Run each imported module's OWN compiled __phorm_init (dep order,
    // leaves-first) before the program's own init. Each module inits only its
    // own globals (offset >= depGlobalsEnd), so every global is initialized
    // exactly once — no re-derivation of imported globals from foreign-typed
    // ASTs. Empty under legacy (dep globals init via the program-wide init).
    for (Function* dep : program.depInitFunctions) {
        runInitFn(dep);
    }
    runInitFn(program.initFunction);
}

// Native when the JIT compiled it (its IR may be released), else interpreted. Called
// with the resolved Function*, NOT by name: `__phorm_thaw` is synthesized per-module,
// so a bare-name lookup returns the first module's thaw (wrong).
void Interpreter::runStartupBody(Function* fn) {
    if (runLifecycleNative(fn)) return;
    if (fn && fn->entryBlock) callFunctionSync(fn, {});
}

void Interpreter::runDepThaws() {
    for (Function* dep : program.depThawFunctions) runStartupBody(dep);
}

// `#on_exit` hooks + global teardown. Shared by the normal return path and the
// FATAL path (a panic or any other exception escaping main).
//
// Run only after main RETURNED, a panic would throw straight past it: `#on_exit`
// would never fire and globals never destruct. That is invisible for memory (the process is dying and
// the OS reclaims it) but not for state that OUTLIVES the process: a terminal
// left in raw mode, a lock file, a spawned child. `#on_exit` is Phorm's atexit,
// and an atexit that silently does not run on the failure path is worse than
// none, because that is exactly when you registered it.
//
// `fatal` changes what is safe to do, not whether to do it:
//   * Each hook and the fini run in their OWN try/catch. A destructor that
//     itself throws must not replace the original panic -- the first error is
//     the one worth reporting, and C++ refuses to run atexit on terminate for
//     precisely this "unknown state" reason. We accept the risk deliberately,
//     but bounded per-callee.
//   * The actors and threads are stopped first (phorm_stop_runtimes), which
//     also decides where the hooks run: after them on the normal path, so the
//     hooks see the program quiet; between the actors and the threads on the
//     fatal one, so a hook can ask its module's own threads to stop (webserver's
//     request_shutdown) while the bounded wait can still see them finish. If any
//     is still running after the wait, keptMemory_ is set and the fini skipped --
//     a straggler can still read the globals it would destroy, so running it is a
//     use-after-free. The hooks run either way: globals
//     are alive, and they are where external state (a terminal mode, a lock
//     file) is put back.
void Interpreter::finishRun(bool fatal, int mainResult) {
    keptMemory_ = phorm_stop_runtimes(fatal, mainResult, [this, fatal] { runExitHooks(fatal); }) > 0;
    if (keptMemory_) return;
    runShutdownStep(fatal, "[fini] global teardown", [this] { runFini(); });
}

void Interpreter::stopAfterPanic() {
    if (panicStopped_) return;
    panicStopped_ = true;
    finishRun(/*fatal=*/true, kPhormFatalMainResult);
}

void Interpreter::runExitHooks(bool fatal) {
    if (exitHooksRan_) return;
    exitHooksRan_ = true;
    auto runHook = [this, fatal](Function* fn) {
        if (!fn || (!fn->entryBlock && !fn->irReleased)) return;
        runShutdownStep(fatal, "[on_exit] hook", [this, fn] {
            if (!runLifecycleNative(fn)) callFunctionSync(fn, {});
        });
    };
    // Program's own __phorm_exit first, then each imported module's in
    // REVERSE dep order (mirror of the entry order).
    runHook(program.exitFunction);
    for (auto it = program.depExitFunctions.rbegin(); it != program.depExitFunctions.rend(); ++it) {
        runHook(*it);
    }
}

void Interpreter::runFini() {
    if (finiRan_) return;   // idempotent: __phorm_fini's DROPs must not double-fire
    finiRan_ = true;

    g_currentInterpreter = this;

    auto runFiniFn = [this](Function* fn) {
        if (runLifecycleNative(fn)) return;
        if (!fn || !fn->entryBlock) return;
        ExecutionContext finiCtx;
        finiCtx.currentFunction = fn;
        finiCtx.pc = fn->entryBlock;
        finiCtx.instrIndex = 0;

        buildReturnPoints(finiCtx);
        finiCtx.initializeStack();

        finiCtx.cpu.gpr[x64::RSP] -= 8;
        *reinterpret_cast<ReturnPoint**>(finiCtx.cpu.gpr[x64::RSP].val) = nullptr;

        crash_diag::InterpCtxScope _finiCtxScope(&finiCtx);
        while (finiCtx.pc) {
            if (finiCtx.instrIndex >= finiCtx.pc->instructions.size()) break;
            Instruction& i = finiCtx.pc->instructions[finiCtx.instrIndex++];
            executeInstr(finiCtx, i);
        }
    };

    // WHAT IS ABOUT TO BE DROPPED, AND CAN IT BE. Checked BEFORE anything runs, because by
    // the time a DROP throws "destructor function not linked" the useful context is the
    // throw's own arguments and nothing else -- you cannot ask afterwards which other
    // destructors were fine, which is the comparison that localises it.
    //
    // SILENT ON A HEALTHY RUN, so this is always on rather than behind a flag: the bug it
    // watches for (an intermittent unlinked `destructor@Array<Retained>*` at comptime
    // teardown) does not reproduce on demand, and a flag nobody had set would catch none
    // of its occurrences. The cost is one walk of the fini bodies' instructions, once per
    // program teardown.
    auto probeFiniDrops = [](Function* fn) {
        if (!fn) return;
        for (const auto& blockPtr : fn->blocks) {
            if (!blockPtr) continue;
            for (const auto& in : blockPtr->instructions) {
                // A drop is a CALL of its destructor by now (expandDropsToCalls).
                if (in.op != OpRegistry::CALL || !in.hasFlag(FLAG_DROP_CALL)) continue;
                const CallableInfo* dtor = in.callTarget;
                if (!dtor || !needsBody(dtor)) continue;
                std::fprintf(stderr,
                    "[fini-probe] '%s' will call destructor '%s', which is UNLINKED: "
                    "mangled='%s' module='%s' kind=%s hook=%s\n",
                    fn->name.c_str(), dtor->name.c_str(), dtor->mangledName.c_str(),
                    dtor->module.empty() ? "(none)" : dtor->module.c_str(),
                    implKindName(dtor->kind),
                    g_materializeImportedFn ? "installed" : "ABSENT");
            }
        }
    };
    probeFiniDrops(program.finiFunction);
    for (auto* depFini : program.depFiniFunctions) probeFiniDrops(depFini);

    // Teardown is LIFO w.r.t. init: the program's OWN globals first, then each
    // imported module's __phorm_fini in REVERSE dep order (root-to-leaves).
    // Empty depFiniFunctions under legacy (program-wide fini drops everything).
    runFiniFn(program.finiFunction);
    for (auto it = program.depFiniFunctions.rbegin(); it != program.depFiniFunctions.rend(); ++it)
        runFiniFn(*it);
}

// Compute a body's CALL return points ONCE into program-lifetime Function::returnPoints and
// stamp each CALL's instr.returnPoint into it. ReturnPoint is pure static IR metadata (func,
// block, resume index, static stackCleanup), so this is valid for the Function's whole lifetime
// and read-only across every ExecutionContext, so the interpreter never mutates shared IR.
// Called single-threaded at function finalization (pipelineOneFunction) before the body is
// published/served, so no concurrent consumer ever observes a mid-stamp write. Idempotent.
void buildFunctionReturnPoints(Function& func) {
    if (func.returnPointsBuilt.load(std::memory_order_acquire)) return;

    // Serialized because this is not only called single-threaded at
    // finalization: the dispatch path builds a body's points on first use, and
    // `spawn_thread` means two threads can reach the same unbuilt body at once.
    // Without the lock they would both push_back into the same deque and both
    // stamp the same instructions. One global mutex is enough -- this runs once
    // per Function for the life of the process, never on a hot path.
    static std::mutex buildMu;
    std::lock_guard<std::mutex> guard(buildMu);
    if (func.returnPointsBuilt.load(std::memory_order_relaxed)) return;   // won the race elsewhere

    for (auto& blockPtr : func.blocks) {
        if (!blockPtr) continue;
        BasicBlock* block = blockPtr.get();
        for (size_t i = 0; i < block->instructions.size(); ++i) {
            Instruction& instr = block->instructions[i];
            if (instr.op != OpRegistry::CALL && instr.op != OpRegistry::CALL_INDIRECT) continue;
            int32_t cleanup = instr.hasFlag(FLAG_CALL_MANAGES_SHADOW)
                ? static_cast<int32_t>(x64::SHADOW_SPACE_SIZE + instr.overflowBytes()) : 0;
            func.returnPoints.push_back(ReturnPoint{&func, block, i + 1, cleanup});
            instr.returnPoint = &func.returnPoints.back();   // deque back-ref is stable across later push_backs
        }
    }
    // RELEASE: publishes every returnPoint store above to any thread that later
    // reads the flag with acquire and then follows instr.returnPoint.
    func.returnPointsBuilt.store(true, std::memory_order_release);
}

void Interpreter::buildReturnPoints(ExecutionContext& ctx) {
    // `instr.returnPoint` is a raw pointer cached ON the Instruction, pointing
    // into the owning Function's own `returnPoints`. Every dispatchable body is
    // materialized/cloned into program.functions, so those are the ones to build.
    // A ci->function OUTSIDE program.functions points at a transient body (a
    // synthesized lifecycle glue in a store/eval IR) that may already be freed;
    // iterating its blocks is a use-after-free.
    //
    // Points rooted in `ctx` would survive a destroyed interpreter but not a
    // context dying under another thread's in-flight CALL. Points on the
    // Function outlive both.
    std::vector<Function*> fns;
    for (auto& func : program.functions) if (func) fns.push_back(func.get());

    // First pass: count CALL/CALL_INDIRECT instructions.
    size_t count = 0;
    for (auto* func : fns) {
        if (kLazyIrDebug) {
            fprintf(stderr, "[lazy-ir] brp-scan func=%p name='%s' nblocks=%zu\n",
                (void*)func, func->name.c_str(), func->blocks.size());
            size_t bi = 0;
            for (auto& bp : func->blocks) {
                if (!bp) { fprintf(stderr, "[lazy-ir]   blk[%zu]=NULL\n", bi++); continue; }
                fprintf(stderr, "[lazy-ir]   blk[%zu]=%p instrs.size=%zu cap=%zu\n",
                        bi++, (void*)bp.get(), bp->instructions.size(), bp->instructions.capacity());
            }
            fflush(stderr);
        }
        for (auto& blockPtr : func->blocks) {
            if (!blockPtr) continue;
            for (auto& instr : blockPtr->instructions) {
                if (isCallOp(instr.op))
                    ++count;
            }
        }
    }
    // returnPoints is a std::deque (stable element addresses across growth,
    // so ensureProgramBody can add more mid-run) -- no reserve needed. `count`
    // stays a cheap sanity/telemetry value.
    (void)count;

    // Second pass: allocate return points and store pointers into instructions.
    // stackCleanup is computed here (from static instruction flags) rather
    // than on every CALL dispatch — post-init the ReturnPoint is immutable,
    // so multiple threads dispatching the same CALL can read it without
    // racing on a shared write.
    for (auto* func : fns) {
        // Program-lifetime bodies already have their returnPoints stamped once (single-threaded,
        // at finalization); re-stamping them into this ctx would (a) be redundant and (b) WRITE
        // shared IR that concurrent consumers may be cloning.
        if (func->returnPointsBuilt) continue;
        // NOT A BODY THAT IS STILL RAW IR. No interpreter runs one, and its points would name
        // blocks its pipelining rebuilds -- and once built they are never rebuilt (the check
        // above). A module-level #assert pipelines only what it reaches, so the persistent
        // comptime interpreter's IR holds raw bodies the backend pipelines later; stamped raw,
        // every call they made returned into the old layout (json's second #assert looped on
        // stringify's first call; comptime_selftest's eq_i read 13 for its literal 42). Stamped
        // here once pipelined, by whichever evaluation or run comes next.
        if (!func->isPipelined() && !func->imported) continue;
        // Build PROGRAM-LIFETIME, on the Function: points on the Function are
        // valid for every context, whereas points allocated from `ctx` and stamped
        // into shared IR would be outlived by the body.
        const size_t before = func->returnPoints.size();
        buildFunctionReturnPoints(*func);
        const size_t stamped = func->returnPoints.size() - before;
        if (kMacroDebug && stamped) {
            // Body+frame hash over STATIC fields so the same function built two different
            // ways (served bytes vs buildSpecLocally) is caught.
            const uint64_t bh = staticBodyHash(*func);
            MACRO_LOG("BRP-stamp func=%p name='%s' ctx=%p calls=%zu stackSize=%lld bodyHash=%016llx",
                      (void*)func, func->name.c_str(), (void*)&ctx, stamped,
                      (long long)func->stackSize, (unsigned long long)bh);
        }
    }
}

int Interpreter::jitBuildTrampolineTable() {
    jitCompiler_.setInterpreter(this);
    return jitCompiler_.buildTrampolineTable(program);
}

JitCompiler::CompileStats Interpreter::jitCompileAll(bool trace) {
    jitCompiler_.setInterpreter(this);
    jitCompiler_.setTrace(trace);
    JitCompiler::CompileStats stats = jitCompiler_.compileAll(program);
    if (stats.compiled > 0) {
        JIT_DEBUG_PRINT("JIT compilation complete: %d function(s)\n", stats.compiled);
    }
    return stats;
}

void Interpreter::run(bool printInstructions) {
    // Every entry point native: the image runs itself, and the IR is released by now.
    if (imageComplete()) {
        mainCtx_.returnValue = runProgramImage(*image_, programArgs_);
        return;
    }

    if (!program.mainFunction) {
        throw std::runtime_error("No main function found");
    }

    // A released body runs natively (the JIT fast path below reads callable->jitCode).
    if (!program.mainFunction->entryBlock && !program.mainFunction->irReleased) {
        throw std::runtime_error("Main function has no entry block");
    }

    // Publish mainCtx_ as this thread's interpreter context for crash/hang
    // diagnostics. runInit/runFini nest their own scopes (init/fini ctx).
    crash_diag::InterpCtxScope _mainCtxScope(&mainCtx_);

    // This program's threadlocal teardown -- each module's `__tls_dtor` against ITS slice of
    // the block, dependencies first -- replacing whatever an earlier program in this process
    // registered. Here, at the real run, not when an interpreter is built: a compile-time
    // interpreter never runs, and one built while a program runs (the compiler used as a
    // library) must not replace the running program's.
    phorm_tls_clear_dtors();
    if (program.ctx.tlsTotalSize())
        for (const TlsDestructor& d : tlsDestructors(program))
            phorm_tls_register_dtor(d.funcId, d.base);

    runInit();

    // Build return point table for all CALL instructions
    buildReturnPoints(mainCtx_);

    // Initialize RSP to top of call stack buffer (grows downward)
    mainCtx_.initializeStack();

    // Push sentinel return point (nullptr signals top-level return)
    mainCtx_.cpu.gpr[x64::RSP] -= 8;
    *reinterpret_cast<ReturnPoint**>(mainCtx_.cpu.gpr[x64::RSP].val) = nullptr;

    // Comptime value materialization: thaw freeze-path #run
    // globals exactly once, here at real-main entry — after runInit,
    // before argv/main. The comptime child never calls run(), so it never
    // thaws the PROGRAM's own frozen globals (no runtime flag needed); it
    // thaws its imports' with runDepThaws, as here.
    // Each imported module's own compiled __phorm_thaw runs (dep order)
    // before the program's own, mirroring depInitFunctions. Empty under legacy.
    runDepThaws();
    runStartupBody(program.thawFunction);

    // #on_entry hooks: each imported module's __phorm_entry (dep order, leaves-
    // first) then the program's own, AFTER globals are initialized + thawed and
    // BEFORE main. Real-run only: the comptime child calls runInit() directly and
    // never run(), so a hook is structurally unable to fire at comptime (same
    // guarantee as __phorm_thaw above). Resolved Function* directly, not by name.
    for (Function* dep : program.depEntryFunctions) runStartupBody(dep);
    runStartupBody(program.entryFunction);

    // main(int argc, char** argv): pass the C argc/argv primitives straight
    // through. No Array<string> synthesis, no teardown.
    // argvVec backs `argv` and must outlive the call to main, so it lives at
    // run() scope (used by both the interpreter loop and the JIT fast-path).
    int64_t mainArgc = 0;
    int64_t mainArgv = 0;
    std::vector<const char*> argvVec;
    if (program.mainAcceptsArgs) {
        argvVec.reserve(programArgs_.size());
        for (const auto& s : programArgs_) argvVec.push_back(s.c_str());
        mainArgc = static_cast<int64_t>(argvVec.size());
        mainArgv = reinterpret_cast<int64_t>(argvVec.data());
        mainCtx_.cpu.gpr[x64::PARAM_REG[0]] = mainArgc;   // argc -> RCX
        mainCtx_.cpu.gpr[x64::PARAM_REG[1]] = mainArgv;   // argv -> RDX
    }

    PROFILE_ENTER(program.mainFunction->name);

    // Try JIT fast-path: call main's native code directly (avoids interpreter
    // loop overhead and ensures returned pointers to callee stack frames remain
    // valid between native instructions).
    void* mainJit = nullptr;
    if (!printInstructions && program.mainFunction->callable) {
        mainJit = program.mainFunction->callable->jitCode;
    }

    // THE GUARD BELOW ONLY FIRES IF THE EXCEPTION UNWINDS TO IT, and one thrown from
    // JIT-compiled code does not: JIT frames carry no EH `.pdata`, so the dispatcher
    // cannot walk out of one, and under the JIT `#on_exit` and `runFini` would be
    // silently skipped. Registering the same sequence with
    // `phorm_panic` gets it run at the throw site, where no dispatch is needed.
    // Both are idempotent (`exitHooksRan_` / `finiRan_`), so whichever runs second
    // does nothing.
    phorm_set_fatal_shutdown_hook(&interpFatalShutdownHook);

    // Anything escaping main -- `panic`, a runtime invariant, an enum-variant
    // fault -- still has to run the exit hooks. Without this the whole shutdown
    // tail below is skipped, and a panicking program can leave a terminal in raw
    // mode. Rethrow afterwards: this changes what runs on the way out, NOT
    // whether the caller sees the error.
    struct FatalShutdown {
        Interpreter* self;
        bool armed = true;
        ~FatalShutdown() {
            if (!armed) return;                 // normal path disarms it
            self->stopAfterPanic();
        }
    } fatalShutdown{this};

    if (mainJit) {
        // (mainArgc, mainArgv) are (0, 0) when main takes no args — a no-arg
        // main simply ignores RCX/RDX, so the 2-arg cast is safe either way.
        auto fn = reinterpret_cast<int64_t(*)(int64_t, int64_t)>(mainJit);

        // HOST-BOUNDARY canonicalization. Native code returns `int` in EAX and the
        // x86-64 ABI promises nothing about the upper half, but this reads RAX as
        // an int64 -- so a negative main() arrives as 0x00000000ffffffff unless it
        // is sign-extended HERE.
        //
        // This is a FOURTH call-completion boundary, beside callJitCode, the
        // INTRINSIC arm and the actor I/O intercept. Doing it at the boundary is
        // the same lazy design the CALLER side uses, and it is what lets the
        // callee skip a widen before every `ret`.
        // main is spec-guaranteed to return `int`, so no type lookup is needed.
        mainCtx_.returnValue = static_cast<int64_t>(
            static_cast<int32_t>(fn(mainArgc, mainArgv)));
    } else {
        mainCtx_.currentFunction = program.mainFunction;
        mainCtx_.pc = program.mainFunction->entryBlock;
        mainCtx_.instrIndex = 0;

        // CallStack is preallocated with a fixed 1MB buffer - no reserve needed

        while (mainCtx_.pc) {
            if (mainCtx_.instrIndex >= mainCtx_.pc->instructions.size()) {
                // Fall off end of block
                break;
            }

            Instruction& i = mainCtx_.pc->instructions[mainCtx_.instrIndex++];
            try {
                if (printInstructions) {
                    std::cout << "  " << renderInstr(i) << std::flush;
                }
                executeInstr(mainCtx_, i);
                // Show flags after comparison and conditional jump instructions
                if (printInstructions) {
                    if (i.op == Op::CMP_RR || i.op == Op::CMP_RI ||
                        i.op == Op::TEST_RR || i.op == Op::TEST_RI ||
                        i.op == Op::SETLE_R || i.op == Op::SETL_R ||
                        i.op == Op::SETG_R || i.op == Op::SETGE_R ||
                        i.op == Op::SETE_R || i.op == Op::SETNE_R) {
                        std::cout << "  [ZF=" << mainCtx_.cpu.flags.ZF
                                  << " SF=" << mainCtx_.cpu.flags.SF
                                  << " OF=" << mainCtx_.cpu.flags.OF << "]" << std::flush;
                    }
                    if (i.op == Op::X86_JE || i.op == Op::X86_JNE ||
                        i.op == Op::X86_JL || i.op == Op::X86_JLE ||
                        i.op == Op::X86_JG || i.op == Op::X86_JGE) {
                        std::cout << "  [ZF=" << mainCtx_.cpu.flags.ZF << " -> "
                                  << (mainCtx_.pc ? mainCtx_.pc->label.c_str() : "null") << "]" << std::flush;
                    }
                    // The value written: an xmm's low 128 bits as four floats and two doubles, a
                    // GPR in hex (a stale lane shows here, as a copy's did once).
                    if (x64::isPhysicalXmm(i.rd)) {
                        const VectorReg& v = mainCtx_.cpu.vec[hwIndex(i.rd)];
                        std::cout << "  {f " << v.f[0] << " " << v.f[1] << " " << v.f[2] << " " << v.f[3] << " | d "
                                  << v.d[0] << " " << v.d[1] << "}";
                    } else if (x64::isPhysicalReg(i.rd)) {
                        std::cout << "  {0x" << std::hex << mainCtx_.cpu.gpr[hwIndex(i.rd)] << std::dec << "}";
                    }
                    std::cout << '\n' << std::flush;
                }

                // RETURN sets pc=nullptr when exiting, otherwise it returns to caller
                // Loop will exit when pc becomes null
            }
            catch (std::exception& e) {
                std::cout << "Exception executing instruction " << (mainCtx_.instrIndex - 1)
                          << " in " << (mainCtx_.currentFunction ? mainCtx_.currentFunction->name.c_str() : "<null>")
                          << ": " << e.what() << '\n' << std::flush;
                g_currentInterpreter = nullptr;  // Clear before re-throwing
                throw;  // Re-throw so caller can handle it (e.g., tests can catch it)
            }
        }
    }

    // main's argv is plain C primitives (argc/char**): nothing to tear down.

    // Main returned normally: take the fatal path back off and shut down in the
    // full order, actors included.
    fatalShutdown.armed = false;

    // After main returns: wait for all spawned actors to complete, then the threads
    // spawn_thread created that the program never joined (after the actors, because
    // an actor can spawn one), then the #on_exit hooks (atexit-style: user exit logic
    // sees globals still alive), then __phorm_fini destroys needsCleanup globals in
    // reverse declaration order -- all after the actors and threads, so nothing is
    // still reading a global.
    finishRun(/*fatal=*/false, static_cast<int>(mainCtx_.returnValue));

    // Clear thread-local interpreter pointer
    g_currentInterpreter = nullptr;
}

//==============================================================================
// Control Flow Helpers
//==============================================================================

// Note: Frame management is handled by RSP/RBP directly.
// - CALL pushes return info onto stack
// - Function prologue (PUSH RBP; MOV RBP, RSP; SUB RSP, N) sets up frame
// - Function epilogue (MOV RSP, RBP; POP RBP) tears down frame
// - RET pops return info from stack

void Interpreter::enterFunction(ExecutionContext& ctx, Function* func) {
    ctx.currentFunction = func;
    ctx.pc = func->entryBlock;
    ctx.instrIndex = 0;
}

void Interpreter::jumpToBlock(ExecutionContext& ctx, BasicBlock* target) {
    ctx.pc = target;
    ctx.instrIndex = 0;
}

//==============================================================================
// Memory Management
//==============================================================================
