#pragma once

// ============================================================================
// IRGen - Register-Based IR Generator
// ============================================================================
//
// Lowers AST to a register-based IR with x86-64 style opcodes. All values
// start in virtual registers; only escaped values spill to stack. The CFG
// pipeline (escape analysis, drop elaboration, calling convention lowering,
// register allocation) runs over the emitted IR before interpretation or JIT.
//
// Design:
// - rd/rs1/rs2 encoding with virtual register allocation
// - Type-aware instruction selection at emit time (e.g. MOVSS/MOVSD for floats)
// - Auto-dereference resolved at compile time (emits MOV_RM)
// - SSA-like within basic blocks, phi-free across blocks
//
// Uses the shared BasicBlock/Function/IR structures from ir_core.h.

#include <inphorm/vreg_map.h>

#include <platphorm/flat_map.h>

#include <transphorm/ast.h>
#include <transphorm/borrow_frame_audit.h>   // BorrowFrameAudit (held by value)
#include <transphorm/callable_registry.h>
#include <transphorm/execution_context.h>
#include <transphorm/ir_core.h>
#include <transphorm/ISymbol.h>
#include <transphorm/node_list.h>

#include <map>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include <array>
#include <cstdlib>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>

// Forward declarations
class CallableRegistry;
class DiagnosticEngine;   // diagnostic.h -- by reference
class Interpreter;
struct ProgramImage;
struct ConstRowBuilder;    // const_row_builder.h
struct EnvironmentLayout;
enum class SpecSite;   // module_loader.h

// ============================================================================
// Debug Configuration (Environment Variables)
// ============================================================================
//
// DUMP_IR=1       - Enable IR dumping
// DUMP_TRACE=1    - Enable execution tracing
// CFG_DEBUG=1     - Enable verbose CFG pipeline output (handled in cfg_debug.h)

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4996)  // getenv is safe for our use
#endif

// Set from kDumpIr / kDumpTrace in main() right after FlagRegistry::init() --
// a flag can't be read at static-init time (the registry isn't initialized yet).
// PHORM_DUMP_IR / PHORM_DUMP_TRACE (--flag dump-ir / dump-trace).
inline bool g_dump_ir = false;
inline bool g_dump_trace = false;

inline bool g_norun = false;

// `--expand-macros` flag. When set, the runtime parses + type-
// checks (which expands decorators and quote/splice templates), dumps
// the post-expansion program AST to stdout, and exits without IR
// generation or execution. Lets handler authors see exactly what
// their macro produced — analogous to `cargo expand` (Rust) or
// `macroexpand-1` (Lisp).
inline bool g_expand_macros = false;

#ifdef _MSC_VER
#pragma warning(pop)
#endif

// ============================================================================
// IRGen
// ============================================================================

struct ModuleInterface;   // module_reader.h (only used by-pointer in ImportContext)
struct AsmPendingOutStore;   // irgen_stmts.cpp: an `#asm` out() written through memory
struct ParamSetupState;   // irgen.cpp: setupParams' accumulated state
namespace x64 { struct AbiArgPlacement; }   // inphorm/abi_arg.h -- by reference
struct IfExprRun;   // irgen_exprs.cpp: the state genIfExpr's phases share
struct Runtime;     // phorm_runtime.h: the compile that owns this generator (owner())

class IRGen {
public:
    // Takes the shared CompileContext (registries + segments) -- the context is owned by the
    // caller (Runtime / test), referenced here -- and the Runtime whose compile this generator
    // works for: what it pipelines goes through that Runtime's backend. Null only for a generator
    // that never pipelines (the init / fini / thaw / entry-exit builders).
    IRGen(Runtime* owner, CompileContext& ctx);
    // The owning Runtime; throws for a generator made without one.
    Runtime& owner() const;

    // Run the demand-driven import closure on this IRGen's final-program IR.
    // Runtime::runPipeline owns the program IR's pipeline (IRGen is otherwise done by
    // then), so it drives the closure here — at two points: before may-suspend analysis
    // (CALL/FUNC_ADDR closure, so may-suspend sees imported callees) and after
    // drop-elaboration (DROP-destructor closure). No-op unless this is the final program
    // under kLazyIr (lazyImportActive_). ir() lets the Runtime confirm it owns this IR.
    // generate() nulls ir_ after moving the IR out to the caller, so re-point it at the
    // program IR (the same heap object) before running the closure on it.
    void lazyImportFinalProgram(IR& forIR) {
        ir_ = &forIR;
        // The caller (Runtime::beginModuleBackend) is the sole gate: it invokes this only for the final
        // program IR, where it is the sole linker of the program's imported bodies (there is no eager
        // whole-module import). Newly-materialized functions are appended to forIR before the
        // per-function flood, so they get pipelined.
        materializeReachableImports();
    }
    // The same closure from extra roots: imported callables with no body that no CALL or
    // FUNC_ADDR names -- the charging versions actor code reaches only through a function
    // pointer.
    void lazyImportRoots(IR& forIR, const std::vector<const CallableInfo*>& roots);
    // The charging version of `plain`, generated in this compile: a specialization actor
    // code reaches whose body this compile was served already pipelined, or this compile's
    // own function that both actor and other code call. A program takes a
    // specialization's from the spec store when another compile built it; otherwise it is
    // generated here from `plain`'s declaration under the charging name, actor-reachable and NOT
    // pipelined, so this compile's pipeline charges it. Throws when the declaration is gone.
    // Generates into `forIR`, as lazyImportRoots does: generate() has let go of the IR by now.
    CallableInfo* chargingVersion(IR& forIR, const CallableInfo* plain);
    // Build once: give each specialization the front end recorded (deferredSpecs_) its body --
    // consumed when another build has filled its entry, or keyed it (its job stolen or awaited, as
    // any serve does: awaitSpecPayload); else generated here, for this compile's flood to build.
    // A body generated here records its own callees, settled in the same pass. Run before the
    // backend's facts, so they see the final bodies.
    void settleDeferredSpecs(IR& forIR);
    // Build once, at the flood: `local` (in `forIR`, un-pipelined) is the body of a specialization
    // whose entry, homed at `home`, another build keyed first. Its body is consumed (filled, or the
    // keyed job stolen or awaited) and put in `local`'s slot of forIR.functions, so the function
    // order is the one a local build would have given; `local` is destroyed. False when the store
    // has no body after all (the winner's job is not registered yet): `local` is built here. Run
    // before this module's jobs exist, since it changes forIR.functions.
    bool consumeKeyedElsewhere(IR& forIR, Function* local, ISymbol home);
    // The declaration chargingVersion generates `plain`'s charging version from: a specialization's
    // pending type-substituted AST, this compile's own function's declAst. Null when there is none
    // (a closure's body, whose declaration is a lambda's).
    const Node* chargingDeclaration(const CallableInfo* plain);
    // Whether chargingVersion can build `plain`'s charging version here: from its declaration, a
    // served specialization from its template (rebuildsFromTemplate), or, for a compiler-built
    // lifecycle member (synthesizedLifecycleBuilder), by synthesizing it again under the charging name.
    bool canBuildChargingVersion(const CallableInfo* plain);
    // A specialization this compile holds no pending AST for is specialized again from its template
    // (Runtime::specializationAstFor), so it always has a charging version, never one body charged in place.
    bool rebuildsFromTemplate(const CallableInfo* plain) const;

    // Set module name (for module compilation: cross-module specializations marked imported)
    void setModuleName(ISymbol name) { moduleName_ = name; }
    // A non-native consumer takes one register per Phorm argument and
    // uses caller storage for large results (TypeRegistry::aggregatesByAddress,
    // which its front end sets). Preserve target bodies too.
    void keepPhormCallShape() { nativeCallAbi_ = false; }
    // A #run in this unit may have needed the same body on the host.
    Function* earlyBody(Function* fn) const {
        auto it = earlyBodies_.find(fn);
        return it == earlyBodies_.end() ? fn : it->second.get();
    }
    ISymbol moduleName() const { return moduleName_; }

    // Set optimization level used for compile-time pipelining (#run/#assert).
    // Stored as int to mirror module_format.h's getModuleFilename signature
    // (avoids pulling phorm_runtime.h into headers that don't need it).
    // Out-of-line: primes FlagRegistry::setOptLevel for global consumers. The
    // per-compile codegen policy (omit-fp/tco) is NOT held on IRGen -- prologue
    // emission is frame-mode-agnostic (always framed); the sole frame-mode
    // decision is autoSelectFrameless off PipelineConfig, sampled in
    // optLevelToConfig via snapshotCodegenFlags.
    void setOptLevel(int level);

    // Comptime-eval seed: a comptime #graft/#literal handler reuses
    // functions already linked into the compile's base IR (via callables), but
    // they reference rodata/globals by offset into the IR they were built in.
    // Seeding this generation's data segments from that base IR (a copy -- RAII
    // frees with the produced IR) lets the reused functions find their data.
    // Null seeds nothing -- the prefix's own imports populate the segments.
    void setComptimeBaseIR(const IR* base) { comptimeBaseIR_ = base; }

    // Mark this IRGen as a throwaway comptime prefix-eval: the partial
    // compile that `evaluateSyntaxOperand` runs to execute a `#literal`
    // sigil handler or a `#graft` operand. Such a pass must not run
    // compile-time destructor validation (flushDtorValidation) — the real
    // compile validates every destructor exactly once; the prefix is a
    // subset.
    void setComptimeEval(bool v) { comptimeEval_ = v; }
    void setComptimeUnit(ISymbol unit) { comptimeUnit_ = unit; }

    // Mark this IRGen as the persistent comptime-graft gen so
    // evaluateRunBlock reuses ONE Interpreter across the module's grafts (runInit
    // once; resyncRodata per graft) instead of constructing a fresh one each time.
    void setUsePersistentComptimeInterp(bool v) { usePersistentComptimeInterp_ = v; }
    // Run the persistent comptime interpreter's teardown (runFini) and free it, BEFORE
    // its IR is freed. Called from TypeChecker::finalizeComptimeEvals. No-op otherwise.
    void finalizeComptimeInterp();
    // Out-of-line: the unique_ptr<Interpreter> member needs Interpreter complete,
    // which is only visible in irgen.cpp (interpreter.h is not included here).
    ~IRGen();

    // Set on a comptime evalGen when the comptime base IR was pre-loaded with every
    // needsCleanup enum's synthesized lifecycle (module-compile path — the typechecker
    // drives synthesizePendingLifecycle before each eval). The evalGen then skips
    // registerAllLifecycle so it does NOT synthesize a duplicate dtor/copy into its
    // throwaway IR (which would overwrite + then, via the dangling-Function cleanup,
    // null the base's linked body). Left false when there is no lifecycle gen, where
    // the evalGen still synthesizes its own.
    void setBaseHasLifecycle(bool v) { baseHasLifecycle_ = v; }

    // Add `more`, the unit's next top-level statements, to the comptime sandbox `ir` that
    // generate() seeded: their globals laid out behind the ones it has, and initialized before
    // the next evaluation runs. What earlier evaluations left in its globals stays.
    void extendComptimePrefix(const Program& more, IR& ir);
    // Index `program`'s plain functions in comptimePrefixDecls_.
    void indexComptimePrefixDecls(const Program& program);

    // Main entry point.
    // isModuleCompilation: when true, don't collect init vars from imported modules
    // (the .pmod should only contain the module's own globals).
    std::unique_ptr<IR> generate(const Program& program, bool isModuleCompilation);

    // generate() phases: IR setup + lifecycle sweep, Pass 1.5 own globals, #on_entry/#on_exit
    // hook collection, Pass 3 function bodies, Pass 3.5 pending generic specializations,
    // and the post-comptime tail (main lookup, dtor validation, thaw).
    void beginGenerate();
    void finishGenerate(const Program& program);
    void genOwnGlobalVars(const Program& program);
    void collectEntryExitHooks(const Program& program);
    // This compile's own coroutine declarations into coroutineDecls_ before any is generated, so a
    // #run's demand BFS can build one that __phorm_init calls (a global a coroutine call initializes).
    void indexOwnCoroutineDecls(const Program& program);
    // Pass 3's generation of an own coroutine declaration, which a #run's demand may do first.
    void genOwnCoroutineDecl(const Node& decl);
    // `ci`'s body was built into THIS IR (by Pass 3, or first by a #run's demand).
    bool builtInThisIr(const CallableInfo* ci);
    void genProgramFunctions(const Program& program);
    void genPendingSpecializations();

    // Pre-create the module IR up front (before typecheck) so a caller can use it
    // as the comptime base and synthesize enum lifecycle bodies into it while
    // typecheck runs. generate() then reuses this same IR (it does NOT allocate a
    // fresh one) and moves it out. Returns the owned IR (non-owning pointer) so the
    // caller can setComptimeBaseIR(it). See compileToModule.
    IR* beginModuleIR();

    // Drain pendingLifecycle_ into the pre-created module IR (see beginModuleIR).
    // Called by the typechecker before each comptime eval so every enum finalized so
    // far has its synthesized dtor/copy resident + linked in the persistent base IR;
    // throwaway comptime evalIRs then link to it via callable->function instead of
    // synthesizing their own (which the dangling-Function cleanup would null). No-op
    // if no module IR was pre-created.
    void synthesizePendingLifecycle();

    // Macro kernel — comptime-eval a Syntax-typed expression and return
    // the resulting arena handle (or nullopt on error / diagnostic).
    // Wraps the source in `{ return src; }`, runs evaluateRunBlock with
    // t_syntax as the return type, and reads raxValue (Syntax is a simple
    // 8-byte handle — fits in RAX, see evaluateRunBlock's isSimple gate).
    // The caller must have set g_comptimeSyntaxArena beforehand so the
    // __syn_* intrinsics invoked during evaluation can register / look up
    // arena entries.
    std::optional<int64_t> evaluateSyntaxSource(Node& sourceExpr,
                                                IR& ir,
                                                DiagnosticEngine& diag);
    // The compiled code of the last evaluation, and running it again on the persistent
    // interpreter: for one whose effect depends on state outside the code.
    Function* lastEvaluation() const { return lastRunWrapper_; }
    void rerunEvaluation(Function* evaluation);

    // Global variable lookup entry (public for module_loader to build maps)
    struct GlobalInfo {
        int32_t offset = 0;             // Offset in global data segment
        TypeInfo::ConstPointer type = nullptr;
        bool isConst = false;
        // Lives in the per-thread TLS block at `offset` within its module's
        // TLS segment, not in the globals buffer. Decides GLOBAL_ADDR vs
        // TLS_ADDR at every reference site.
        bool isThreadlocal = false;
        // Module-local offset of this threadlocal's per-thread guard byte, or
        // -1 if it needs no lazy construction. Non-negative means every
        // reference must run the guarded-init sequence before using the
        // address.
        int32_t tlsGuardOffset = -1;
        // A `const` whose initializer was STATICALLY materialized into the owning
        // segment's `initialData`, so the value is known while generating code and a read
        // can be an immediate instead of an address-plus-load: a `const size_t N = 4096`
        // loop bound compares against `$4096`, as clang folds `constexpr`, which also gives
        // the unroller the divisibility fact it needs to drop a provably-dead remainder loop.
        //
        // `hasConstValue` is the ONLY safe signal, and `isConst` ALONE IS NOT: a const with
        // a runtime initializer keeps an `initNode` that `__phorm_init` runs, and the
        // segment holds ZEROS while this code is generated -- folding that would bake 0
        // into every read. `tryStaticInit` succeeding is what separates the two.
        bool hasConstValue = false;
        int64_t constValue = 0;
        // The same fact for a const of ANY type: the segment whose bytes at `offset` are its
        // final value, so an element read at a constant index is an immediate too (a coefficient
        // table). Null unless tryStaticInit succeeded.
        const std::vector<char>* staticData = nullptr;
        ISymbol name;   // stamped by declareGlobal; names __tls_init_<name>
        ISymbol module;                 // Owning module:
                                        // the module qualifier for a module global, empty for a
                                        // script-local global. Carried onto GLOBAL_ADDR.globalModule.
    };

    // Map of maps: name → (module → GlobalInfo).
    // Local globals use empty ISymbol as the module key.
    // Module globals are keyed by their module qualifier.
    using GlobalsMap = FlatMap<ISymbol, FlatMap<ISymbol, GlobalInfo>>;

    // Generate __phorm_init function from GlobalVariable metadata alone (no AST).
    // existingGlobals provides the caller's global name→offset map so that
    // initNode expressions can reference module-qualified globals.
    // moduleName: the module being compiled -- stamped as the temp IRGen's moduleName_ so the init's
    // GLOBAL_ADDRs carry this module's identity. Empty for a script/program.
    // Without it the served dep-init would resolve its own globals against the CONSUMER's own block base.
    // optLevel: the build level, for the temp IRGen. An initializer's #run pipelines everything it
    // reaches, so a temp left at the default -O0 would build the whole call graph at -O0 inside an
    // -O2 build.
    // firstVariable: the first of ir.globals.variables it initializes, 0 for all of them
    // (extendComptimePrefix initializes only what it added).
    void generateInitFunction(IR& ir, CallableRegistry& callables,
        const GlobalsMap& existingGlobals, ISymbol moduleName, int optLevel, size_t firstVariable);

    // Generate __phorm_fini function: drops needsCleanup globals in reverse
    // declaration order. Symmetric to generateInitFunction; called from the
    // same sites so every IR with managed globals gets a matching teardown.
    static void generateFiniFunction(IR& ir, CallableRegistry& callables, ISymbol moduleName);

    // Generate __phorm_entry / __phorm_exit: nullary void functions that call each
    // #on_entry / #on_exit hook (from ir.onEntryHooks / ir.onExitHooks) in order.
    // DISTINCT from init/fini so the comptime sandbox (which runs __phorm_init but
    // never these) can never fire a user hook. entry preserves declaration order;
    // exit is reversed (LIFO). No-op when the hook list is empty.
    static void generateEntryExitFunctions(IR& ir, CallableRegistry& callables, ISymbol moduleName);

    // Generate __phorm_thaw: for each ir.freezeThaws entry, apply
    // the reloc table over the rodata image once (class-1 += image
    // base, class-2 += rodata base), then copy-construct the relocated
    // image root into the target global. Called right after
    // generateInitFunction; chained by the interpreter into the
    // real-main path (after runInit), structurally unreachable from the
    // comptime child. No-op when ir.freezeThaws is empty.
    void generateThawFunction(IR& ir, CallableRegistry& callables, ISymbol moduleName);

    // Synthesize __frame_dtor_<bodyName> for every coroutine / actor
    // body that had drop-elaboration record one or more suspend points.
    // The generated function takes (i32 suspendId, byte* framePtr) and
    // dispatches on suspendId, calling each per-suspend live slot's
    // destructor against framePtr+offset. Runtime invokes it from the
    // destroy / kill paths so a coroutine or actor that
    // never resumes still tears down its body locals. Appends the new
    // functions to `target.functions`; the caller pipelines them.
    void synthesizeFrameDestructors(IR& target);
    // `__tls_dtor(byte* segPtr)` -- this module's per-thread teardown, run on
    // the thread itself at thread exit. `segPtr` is the module's slice of the
    // per-thread block, so the body uses module-local offsets unchanged.
    // Emitted only when a threadlocal in this module needs cleanup.
    void synthesizeTlsDestructor(IR& target);
    // `__tls_init_<name>(byte* slot)` -- one per lazily-constructed
    // threadlocal, running that variable's initializer into an already
    // resolved per-thread address. Per variable, not per module: the guard is
    // per variable, so touching `a` must not construct `b`.
    void synthesizeTlsInitializers(IR& target);

    // Build a single __frame_dtor_<bodyName> from the body's collected
    // suspend points and append it to `target.functions`. Caller must
    // be in a state where currentFunc_ is null (between functions) — the
    // helper saves and restores IRGen scratch state around the build.
    void synthesizeFrameDestructor(Function& body, IR& target);

    // Build the bodies of the synthesized lifecycle members CallableRegistry
    // forward-declared for every type in pendingLifecycle_ (drains it): a struct's
    // __dtor_ glue and synthesized ctors, an enum's __dtor_<name>(Enum*),
    // __copy_<name>(Enum*)->Enum and __move_ glue. The enum dtor and copy do the
    // tag-dispatched per-variant teardown / deep-copy ONCE ; drop and copy sites
    // then emit a single CALL. Appends to target.functions ; caller pipelines them.
    void synthesizeLifecycle(IR& target);
    // Empty that queue without building it: the final program builds only the glue it reaches,
    // through buildLifecycleClosure (reasoning at the definition).
    void discardPendingLifecycle();
    // Make a FRESH helper IRGen able to generate bodies for `ir` the way the generator that
    // built `ir` could: the IR, its module identity, and every global name -- own and imported
    // -- declared. Synthesized lifecycle glue can expand inline bodies that read module
    // globals (string's copy constructor reads STRING_IS_SSO), and with an empty name table
    // every one of them is "unresolved".
    void seedForSynthesis(IR& ir, ISymbol moduleName);
    // One type's arm of that drain: build whichever of its synthesized members have no body yet.
    void synthesizeTypeLifecycle(TypeInfo::ConstPointer t, IR& target);
    // Build the synthesized lifecycle members of the module's exported types and those its own
    // bodies call, un-pipelined: the backend's flood pipelines them, and their jobs finish before
    // the interface is published (reasoning at the definition). Returns the functions it added.
    std::vector<Function*> synthesizeExportedLifecycle(IR& moduleIR,
                                                       const std::vector<TypeInfo::ConstPointer>& exportedTypes);
    // Where a lifecycle member's body has to be for `target` to be complete: in `target` itself
    // (an IR about to become a pmod or a program), or anywhere in this registry (a comptime eval
    // IR, which runs its base IR's bodies). Program is InTarget for the final program, which
    // builds no queued glue (discardPendingLifecycle), so the closure covers every glue member
    // too -- a struct's `__dtor_` glue, an enum's or a buffer's -- not only the synthesized ctors.
    enum class LifecycleHome { InTarget, Program, Anywhere };
    // Build the body of every synthesized lifecycle member `target` CALLs, or will call from a
    // DROP, that is not where `home` says it must be -- and of the members those bodies call, to
    // a fixpoint. Run on an IR after its last synthesis and before its pipeline, or a pmod ships
    // a caller whose callee is resident nowhere. Full narrative at the definition.
    void buildLifecycleClosure(IR& target, LifecycleHome home);
    // A compiler-built lifecycle member and the type it belongs to.
    struct LifecycleMember {
        TypeInfo::ConstPointer type;
        const CallableInfo* callable;
        using Vector = std::vector<LifecycleMember>;
    };
    // One walk of that closure: the members `target` needs and lacks. Under InTarget a member
    // whose body sits in another IR is unlinked, so the closure rebuilds it here.
    LifecycleMember::Vector missingLifecycleMembers(IR& target, LifecycleHome home);
    // `member`'s body, which `target` does not have linked: the one already in `target`, or the
    // one another build published, or a new one.
    void linkOrBuildLifecycle(const LifecycleMember& member, IR& target);
    void synthesizeEnumDestructor(TypeInfo::ConstPointer enumType, IR& target);
    void synthesizeEnumCopyCtor(TypeInfo::ConstPointer enumType, IR& target);
    // Struct "drop glue" __dtor_<name>: user dtor first, then leaf-DROP each managed
    // field LIFO. emitGlueFieldDrop emits one field's teardown (mirrors expandDrop's
    // leaf DROP: buffers unroll, unions skip, else a single DROP -> destructor_).
    void synthesizeStructDestructor(TypeInfo::ConstPointer structType, IR& target);
    void emitGlueFieldDrop(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type);
    // Struct COPY glue __copy_<name>(T* src) -> T: bytewise memcpy then emitFieldCopy
    // deep-copies managed fields. Registered by registerStructLifecycle only for
    // memberwise-copyable needsCleanup structs; symmetric with the enum __copy_.
    void synthesizeStructCopyCtor(TypeInfo::ConstPointer structType, IR& target);
    // MOVE glue for any aggregate kind -- struct, enum or buffer: a byte-steal of the
    // whole aggregate (bulk copy, then zero the source so its teardown no-ops). Reads
    // nothing but the type's size, which is why one function serves all three.
    void synthesizeAggregateMoveCtor(TypeInfo::ConstPointer structType, IR& target);
    // BUFFER glue, the two members that are not a byte-steal. Both delegate their
    // element walk to emitBufferElementWalk (which owns the unroll-vs-loop policy)
    // and pass the ELEMENT type, one level down -- passing the buffer type would
    // re-enter the very glue being built, the same self-recursion the struct copy
    // ctor's comment records.
    void synthesizeBufferDestructor(TypeInfo::ConstPointer bufType, IR& target);
    void synthesizeBufferCopyCtor(TypeInfo::ConstPointer bufType, IR& target);
    // Zero-arg ctor `function T() -> T` for a struct that declares none. The body
    // returns all-zero bytes, which is exactly what `T x;` already means; it
    // exists so that value is reachable in EXPRESSION position too.
    void synthesizeStructDefaultCtor(TypeInfo::ConstPointer structType, IR& target);

    Runtime* owner_;              // the compile this generator works for (owner()); null: never pipelines
    CompileContext& ctx_;         // the shared compilation context (registries + segments); owns nothing
    CallableRegistry& callables_; // = ctx_.callables
    TypeRegistry& types_;         // = ctx_.types
    ISymbol moduleName_;  // Module being compiled (empty for scripts)
    // Building a lifecycle body that writes const globals: __phorm_init (their initializers),
    // __phorm_thaw (#run copies), __phorm_fini (their destructors). No load in one is marked
    // FLAG_READS_CONST -- an inlined reader of a const sits right after the store that wrote it.
    bool writesConstGlobals_ = false;
    // The module that OWNS the inline body currently being expanded, empty when not inside
    // one. Read ONLY by unqualified global resolution: a body written in another module names
    // that module's globals, and its private ones are not visible to the consumer at all.
    // Deliberately not `moduleName_`, which is overloaded (constant naming, comptime site ids,
    // TLS-init keying). Empty outside an expansion; inside one the callee's module, which is the
    // empty symbol for the compile's own function (so an optional: its body inlined into another
    // module's expansion resolves as the compile's, not as the module around it).
    std::optional<ISymbol> inlineOwnerModule_;
    // The module that wrote the body genFunction is generating (a specialization's is its
    // template's), until it returns; empty outside one. Read only by unqualified global
    // resolution, after inlineOwnerModule_, for the same reason.
    ISymbol bodyModule_;
    int optLevel_ = 0;    // OptLevel for compile-time pipelining (#run/#assert)
    const IR* comptimeBaseIR_ = nullptr;  // see setComptimeBaseIR
    bool nativeCallAbi_ = true;
    std::map<Function*, std::unique_ptr<Function>> earlyBodies_;
    void preserveEarlyBody(Function* f);
    bool comptimeEval_ = false;           // throwaway prefix-eval; see setComptimeEval
    // The comptime sandbox's unit (setComptimeUnit) and its prefix's plain function declarations,
    // by callable (indexed in generate). The sandbox skips the prefix's bodies, but a prefix
    // global's initializer can call one -- `dd[] T = series();` -- and its __phorm_init runs
    // before any eval: buildComptimePrefixFunction builds such a body on demand. Asking the
    // store instead would race the unit's own backend, still to come or mid-flight.
    ISymbol comptimeUnit_;
    FlatMap<const CallableInfo*, const Node*> comptimePrefixDecls_;
    // Whether `fn`, built by this IRGen, goes to the spec store: not when this is the comptime sandbox
    // and `fn` is its unit's own (see the definition).
    bool publishesBuilt(const Function* fn) const;
    bool baseHasLifecycle_ = false;       // base IR already holds enum lifecycle; see setBaseHasLifecycle
    // True only across the Pass-3 codegen window (genFunctionsPass +
    // genSpecializations), where no code EXECUTES yet. serveDestructor's build-on-miss then
    // registers-only (queues the type in pendingLifecycle_) instead of the eager serial
    // synthesizeLifecycle+pipeline -- the parallel backend tail (synthesizeBackendTail ->
    // synthesizeLifecycle) drains + pipelines the queue on the pool. In-generate() comptime
    // execution (Pass 4 #run/#assert) that drops a still-unbuilt type serves the body on demand
    // via g_materializeImportedFn -> the gluemiss path (materializeImportedFunction), which does
    // the full buildTypeLifecycleLocally synchronously -- so no phase barrier is needed.
    bool deferGlueBuild_ = false;
    // The specializations the no-execution window needed, as (mangled name, home module): only
    // their callables, which the type checker registered and every call site there links to. No
    // body is generated then: whether another build already made it is known only at the flood
    // (settleDeferredSpecs). deferredSpecCis_ answers "recorded" for a serve that wants a body.
    std::vector<std::pair<ISymbol, ISymbol>> deferredSpecs_;
    FlatSet<const CallableInfo*> deferredSpecCis_;
    // The specializations whose bodies buildSpecLocally is generating, further up this stack. A
    // body that needs itself (Array<T>'s copy constructor for a T holding an Array<T>, whose
    // element copy copies that field) asks for it again mid-build; it is served as the callable
    // the outer build is giving a body, not built a second time (two bodies of one function).
    FlatSet<const CallableInfo*> specsBuilding_;
    // Held by a request whose code is about to EXECUTE (a #run's or an initializer's callee
    // closure, the interpreter's materialize hook): it needs bodies now, so the no-execution
    // window's deferral is off until it ends, even mid-window.
    struct BodyNeededNow {
        IRGen& gen;
        bool savedDefer;
        explicit BodyNeededNow(IRGen& g);
        ~BodyNeededNow();
    };

    // Persistent comptime interpreter (set only on the
    // comptime-graft gen; reused across the module's grafts). See
    // setUsePersistentComptimeInterp / finalizeComptimeInterp. Its image is declared first, so
    // it outlives the interpreter that fills it.
    std::unique_ptr<ProgramImage> comptimeImage_;
    std::unique_ptr<Interpreter> comptimeInterp_;
    Function* lastRunWrapper_ = nullptr;   // evaluateRunBlock's last, owned by the IR it ran in
    bool usePersistentComptimeInterp_ = false;
    // The initializers extendComptimePrefix built, which the next evaluation runs first.
    std::vector<Function*> comptimePrefixInits_;

    // Current compilation state
    IR* ir_ = nullptr;
    // Owns the module IR when beginModuleIR() pre-created it (before typecheck);
    // generate() reuses it and std::moves it out. Null on the normal path where
    // generate() allocates its own IR locally.
    std::unique_ptr<IR> heldIR_;
    Function* currentFunc_ = nullptr;
    // Diagnostic only: which site last set currentFunc_ to null. A null
    // currentFunc_ surfaces far from its cause (a throw in allocStack),
    // and the four sites that null it are indistinguishable at
    // that point. Costs one pointer store on paths that already end a function.
    const char* currentFuncNulledBy_ = "(never)";
    void clearCurrentFunc(const char* who) {
        currentFunc_ = nullptr;
        currentFuncNulledBy_ = who;
    }
    BasicBlock* currentBlock_ = nullptr;
    // The module the function currently being lowered is attributed to (the
    // `module` arg of genFunction). Synthesized helpers created mid-body -- a
    // lambda's default comparator etc. -- inherit THIS, not the IRGen's
    // moduleName_ (empty in a consumer/comptime context). Without it, a lambda
    // synthesized while building an imported generic specialization gets an
    // empty module, so it is never published as a serveable SpecEntry and
    // dangles when the specialization is consumed from a spec built elsewhere
    // (e.g. a backtick-macro comptime graft). Saved/restored across nested
    // lambda bodies via IRGen2Context.
    ISymbol currentFnModule_;

    // What finalizeFunction stamps as Function::homeSource: set per declaration by genFunction
    // (and Pass 3 for coroutine/actor decls), inherited by the lambdas and coroutines nested in
    // it, false for synthesized bodies. Saved/restored with currentFnModule_.
    bool homeSource_ = false;

    // =========================================================================
    // Register Allocation State
    // =========================================================================

    // GPR allocation - virtual registers start at NUM_GPRS (16) to avoid
    // collision with physical register numbers (0-15).
    // CC Lowering introduces physical register references via COPY.
    // RegAlloc maps virtual registers to physical (0-15) or spill slots.
    std::array<bool, x64::NUM_GPRS> gprInUse_ = {};  // Track special regs (RSP, RBP)

    // XMM allocation for floats/doubles. A register's NATURAL CLASS (file, width,
    // signedness) is recorded by the Function's mint, at creation, because it is not
    // recoverable later: a MOV_RR's `size` is the width of the copy (the whole register)
    // and a PHI carries none.
    std::array<bool, x64::NUM_XMM_REGS> xmmInUse_ = {};

    // The single vreg-minting point; allocGprFor / allocGprWord funnel here.
    // Call it directly ONLY where the width is a first-class fact with no Phorm
    // type behind it -- an `#asm` constraint naming a physical register by its
    // mnemonic ("eax" -> 4). Everywhere else, a type is in scope: use allocGprFor.
    VReg allocGprWidth(uint8_t width, bool isSigned);

    // Byte width a value of `type` occupies in a register, clamped to 1..8.
    // Anything larger than a register (a struct passed by pointer) is 8: what
    // occupies the register is the pointer.
    static uint8_t regWidthOfType(TypeInfo::ConstPointer type);

    // Allocate a GPR to hold a value OF A PHORM TYPE. The natural width comes
    // from the type, so it cannot be got wrong independently of it.
    //
    // Deliberately takes a type rather than a byte count. A number can be typed
    // without thought -- `allocGpr(8)` looks considered and says nothing -- and
    // unexamined 8s give 32-bit values 8-byte spill slots. A type cannot be faked: either one is in scope or the
    // site wants allocGprWord() below and should say so. Same reasoning as
    // LLVM's createVirtualRegister(RegisterClass), which also takes a semantic
    // descriptor rather than a size.
    VReg allocGprFor(TypeInfo::ConstPointer type);

    // Allocate a GPR that stands for the SAME value as `src` -- a rename, a
    // move, a scratch mirror. Carries `src`'s class across rather than guessing
    // one, the way an LLVM vreg rename keeps the register class. If `src` has
    // no recorded class the result gets the conservative word.
    VReg allocGprLike(VReg src);

    // Allocate a GPR holding a full machine WORD that is not a Phorm value: a
    // frame address, a code pointer, a runtime handle, a size_t argument, or a
    // raw bit pattern crossing to/from an XMM. Always 8, and the name is the
    // documentation -- these are the sites where 8 is the answer rather than
    // the default. At 8 there is nothing above to extend, so no sign question.
    VReg allocGprWord();

    void freeGpr(VReg reg);

    // Allocate an XMM register for a value of `type` (float 4 / double 8).
    VReg allocXmmFor(TypeInfo::ConstPointer type);

    // Allocate an XMM/YMM holding a raw BYTE CHUNK rather than a Phorm value:
    // the scratch a MEM_COPY / MEM_ZERO moves 16 or 32 bytes through. There is
    // no type behind it and the whole register is live, so the chunk size IS
    // the class width. The XMM counterpart of allocGprWord().
    VReg allocXmmChunk(uint8_t chunkBytes);
    void freeXmm(VReg reg);

    // Ensure value is in a GPR (load if necessary)
    VReg ensureInGpr(VReg reg, TypeInfo::ConstPointer type);

    // Ensure value is in an XMM register of the target FP type.
    // Handles: GPR int → XMM (cvtsi2sd/cvtsi2ss), float → double (cvtss2sd), double → float (cvtsd2ss)
    VReg ensureInXmm(VReg reg, TypeInfo::ConstPointer currentType, TypeInfo::ConstPointer targetType);

    // =========================================================================
    // Symbol Table
    // =========================================================================

    // "This variable has no stack home", as a value no frame offset can ever
    // take. Not -1, which IS a reachable offset: the frame grows downward from
    // 0, so the FIRST one-byte local lands at exactly -1 and would read back as
    // having no storage. This one is out of the frame's reach rather than
    // merely unlikely.
    static constexpr int32_t kNoStackSlot = INT32_MIN;

    // Where a binding's storage is, and what its register or slot holds. Read only by
    // the storage operations
    // (readValue, writeValue, addressOf, addressForRead, storageAddress, homeSlot).
    enum class HomeKind {
        RegValue,      // the register holds the value (an XMM for a floating-point type)
        SlotValue,     // the slot holds a register-carried value
        InlineBuffer,  // the slot IS the value: an address-carried value stored inline
        RegAddress,    // the register holds the value's ADDRESS
        SlotAddress,   // the slot holds the value's ADDRESS
        Global,        // a global (or threadlocal) variable's storage
    };

    // A binding's home: its kind and the register or frame slot it names. Built only by
    // the two factories, so a register kind never carries a slot or the reverse, and the
    // kind follows one rule: a register or slot holding an ADDRESS is an address home,
    // and a register holding an address-carried value can only hold its address.
    // (The register class is the type's: an XMM exactly for a floating-point type.)
    struct Home {
        HomeKind kind;
        VReg reg;                   // RegValue / RegAddress
        int32_t slot;               // SlotValue / InlineBuffer / SlotAddress
        const GlobalInfo* global;   // Global: its identity (module + offset, threadlocal)

        static Home ofRegister(VReg reg, TypeInfo::ConstPointer type, bool holdsAddress) {
            const bool address = holdsAddress || (type && type->isAddressCarried());
            return Home{address ? HomeKind::RegAddress : HomeKind::RegValue, reg, kNoStackSlot,
                        nullptr};
        }
        static Home ofSlot(int32_t slot, TypeInfo::ConstPointer type, bool holdsAddress) {
            const HomeKind kind = holdsAddress ? HomeKind::SlotAddress
                                  : (type && type->isAddressCarried()) ? HomeKind::InlineBuffer
                                                                       : HomeKind::SlotValue;
            return Home{kind, NO_REG, slot, nullptr};
        }
        static Home ofGlobal(const GlobalInfo& global) {
            return Home{HomeKind::Global, NO_REG, kNoStackSlot, &global};
        }
        bool inRegister() const {
            return kind == HomeKind::RegValue || kind == HomeKind::RegAddress;
        }
        bool holdsAddress() const {
            return kind == HomeKind::RegAddress || kind == HomeKind::SlotAddress;
        }
    };

    // Whether the binding drops its value at its scope's end. Whether it is held by
    // reference is the home kind.
    enum class Drop { AtScopeEnd, Never };

    // Who owns what the binding names, which decides whether a return may MOVE out of
    // it (returnMovesFrom, ownsItsStorage). Not derivable from the drop: a switch case's
    // payload binding is dropped at its scope's end, yet it is a copy of the SUBJECT's
    // payload bits, so treating it as owned would make `case ok(x): return x;` hand back
    // the caller's own buffer.
    enum class Own {
        Owned,      // the binding's own storage: a local, an owning parameter, a `T&&`
        Borrowed,   // storage someone else owns and goes on using: copy out of it
        Expiring,   // borrowed from a temporary that dies with its full expression:
                    // nothing reads it again but its drop, so a return may move out
    };

    // All three facts are constructor arguments with no default: a record that states
    // one and not the others (don't-drop without by-reference) does not compile.
    struct VarInfo {
        VarInfo(Home home, Drop drop, Own own, TypeInfo::ConstPointer type)
            : home(home), drop(drop), own(own), type(type) {}
        Home home;
        Drop drop;
        Own own;
        TypeInfo::ConstPointer type;
    };

    std::vector<FlatMap<ISymbol, VarInfo>> scopes_;
    // How many scopes, from the outermost, `lookupVar` may see. All of them except while an
    // inline expansion re-evaluates one of its ARGUMENTS (genInlineArgAsCaller): the callee's
    // scope is open then, and its parameters must not capture the caller's names.
    size_t visibleScopeCount_ = SIZE_MAX;

    // =========================================================================
    // Pre-pass Analysis: Variables Requiring Stack Allocation
    // =========================================================================
    // Before generating a function body, we scan the AST to identify variables
    // whose address will be taken (e.g., passed by-reference to functions).
    // These must be allocated on stack at declaration time to avoid issues
    // with conditional control flow (short-circuit, if/else, loops, etc.)
    // where the spill might not execute on all paths.

    FlatSet<ISymbol> varsNeedingStack_;
    void scanForByRefVars(const Node& node);  // Iterative AST scanner (worklist driver)
    void scanForByRefVarsNode(const Node& node, std::vector<const Node*>& work);

    // Loop-rotation pressure gate. Rotation adds a guard->exit edge, so each
    // loop-carried value (assigned in the body, declared in an enclosing scope)
    // needs a live-out exit-merge phi. Past a small count that defeats the
    // allocator's phi-alignment coalescing and spikes register pressure, so --
    // like LLVM -- rotation is gated off for high-live-out loops. collectLoopCarriedAssigns
    // tallies the distinct loop-carried assignment targets; shouldRotateLoop is
    // the per-loop decision (env-enabled AND under the pressure threshold, which a column
    // loop -- isColumnLoop, for a range-for's index -- is exempt from).
    void collectLoopCarriedAssigns(const Node& node, FlatSet<ISymbol>& out);
    bool shouldRotateLoop(const Node& body, bool columnLoop);
    bool isColumnLoop(const Node& body, ISymbol var);

    // NRVO analysis: identify if all return paths return the same local variable
    ISymbol nrvoVarName_;           // Name of the NRVO candidate (empty = no NRVO)
    // Where the return VALUE is built, for a function that returns one too
    // large to live in a single register: either the caller's hidden pointer or
    // the local slot a SysV register-returned aggregate uses. At most one is
    // ever set, and every site that builds, NRVO-aliases or copies into the
    // return value wants "whichever applies" rather than either by name.
    VReg returnSlotPtr() const {
        if (!currentFunc_) return NO_REG;
        return currentFunc_->aggRetSlotVReg != NO_REG ? currentFunc_->aggRetSlotVReg
                                                      : currentFunc_->hiddenRetPtrVReg;
    }

    bool nrvoEligible_ = false;     // True if NRVO analysis passed

    // A SysV register-returned aggregate call, set up by prepareCallResult and
    // completed by the stampCallReturnCanon immediately after the CALL is
    // emitted.
    //
    // The completion has to happen AFTER the call. Keeping the destination address
    // in the CALL's own callResult and storing through it afterwards would make an
    // address live ACROSS a call as an operand OF that call -- a shape the -O0 SSA
    // allocator mis-models, colouring it RAX (where the result lands) and turning
    // the store into `mov [rax], rax`. Materialising the address after the call
    // means the CALL defines nothing and the address is touched only by ordinary
    // MOV_MRs.
    struct PendingAggRet {
        VReg dest = NO_REG;              // where the caller wants the value
        int32_t slotOffset = 0;          // our own slot, when ownSlot
        bool ownSlot = false;            // false = caller supplied `dest`
        TypeInfo::ConstPointer type = nullptr;
        bool active = false;
    };
    PendingAggRet pendingAggRet_;

    // Block-expression NRVO: when a block expression `{ ... ; trailing }`
    // is evaluated with a caller-provided destination (its `dest`),
    // and the trailing expression is a bare identifier, the matching
    // var-decl inside the block can be aliased to the destination so the
    // block's value is built directly there. genBlockExpr sets this to the
    // trailing identifier's name around statement processing;
    // aliasNrvoOrAllocStack honours it the same way it honours the
    // function-wide nrvoVarName_.
    ISymbol blockNrvoName_;

    // Struct declarations whose zero fill is skipped: the statements right after each
    // assign every field before anything reads it (fieldwiseInitialized).
    FlatSet<const Node*> fieldwiseInitDecls_;

    // A DESTINATION: storage of `type` at `addr` a value
    // may be built in directly instead of in a temporary its consumer copies (a variable's
    // home, a return slot, a ternary's result), or none (addr NO_REG). It exists only as an
    // ARGUMENT: a node receives one only from the node whose value it is (genExprInto), passes
    // it on only to a child whose value is its own, and either returns `addr` itself -- built
    // there -- or does not touch it. Nothing is ambient, so a sub-expression that is not the
    // value (a field's base, a block's statement, an inline body) can never build there.
    struct Dest {
        VReg addr;
        TypeInfo::ConstPointer type;
    };
    static Dest noDest() { return Dest{NO_REG, nullptr}; }
    // The block destination blockNrvoName_'s declaration is aliased to, set by genBlockExpr
    // while that one declaration is generated.
    Dest blockNrvoDest_ = Dest{NO_REG, nullptr};
    // A producer about to build a value of `type` in `dest` checks it is storage for that type:
    // a value of one type built in a slot given for another overran it.
    void checkDestType(const Dest& dest, TypeInfo::ConstPointer type, const char* who);
    // AN OWNED-OR-NOT VALUE (explicit_destinations.md, invariant O): an expression's value and
    // who owns it, as its producer stated it. Consumers settle ownership from this alone
    // (moveInto, owned) instead of asking side channels each its own way.
    enum class Held : uint8_t {
        Borrow,   // names storage someone else owns: copy to keep it
        InDest,   // built in the destination it was given: nothing to do
        Temp,     // an owned register temporary, listed in pendingTemporaries_
        Slot,     // an owned STACK_ALLOC slot (`slot`): moving it out consumes the slot
    };
    struct Value {
        VReg reg;       // genExpr's form: the value, or its address when address-carried
        Held held;
        int32_t slot;   // Held::Slot only, else INT32_MIN
    };
    // genExprInto, and who owns what it produced: built in `dest`, an owned slot its producer
    // announced, a pending register temporary, or a borrow.
    Value genValue(const Node& expr, TypeInfo::ConstPointer expectedType, VReg convertAddr, const Dest& dest);
    // Whether `reg` is an owned register temporary of the statement (not consumed).
    bool isPendingTemporary(VReg reg) const;
    // Whether a node of `kind` may build its own value in a destination: the producers (calls,
    // operators that may resolve to calls, struct and enum literals) and the forwarders (a
    // ternary, a block, a graft). genExprInto gives any other kind none.
    static bool buildsInDestination(NodeKind kind);
    void traceDestSlot(const char* who, const char* what, VReg dest);   // one trace-dest-slot line
    void collectReturnStmts(const Node& node, std::vector<const Node*>& returns);
    // How many local declarations in `node` are named `name`, nested function bodies (lambdas,
    // closures, coroutines) left out.
    static size_t countLocalDeclarations(const Node& node, ISymbol name);
    // Whether a local named `name` is declared inside a loop's body in `node` (`inLoop`: `node` is
    // in one already), nested function bodies left out.
    static bool declaredInLoopBody(const Node& node, ISymbol name, bool inLoop);
    void scanForNRVO(const Node& body, const std::vector<ISymbol>& paramNames);
    // THE local every `return` in `body` names, or an empty symbol. Shared by
    // scanForNRVO (function-wide) and the inline expansion, which needs the same
    // answer and cannot use scanForNRVO's function-wide member state.
    // Not const: the global-exclusion test goes through lookupVarOrGlobal. A local of
    // another type than `returnType` is converted on its way out, so it is no candidate.
    ISymbol singleReturnedLocal(const Node& body, const std::vector<ISymbol>& paramNames,
                                TypeInfo::ConstPointer returnType);

    // =========================================================================
    // Global Variables
    // =========================================================================

    GlobalsMap globals_;

    // Returns the inner map (all candidates for a name) or nullptr if not found.
    // Callers apply disambiguation (single candidate = use it, multiple = error).
    GlobalsMap::mapped_type* lookupGlobal(ISymbol name);
    // Returns a specific module's GlobalInfo, or nullptr if not found.
    GlobalInfo* lookupGlobal(ISymbol name, ISymbol module);
    void declareGlobal(ISymbol name, ISymbol module, GlobalInfo info);
    void genGlobalVarDecl(const Node& decl);

    // Module import helpers
    void importDepGlobals();
    // A body written in ANOTHER module -- an expanded inline body (inlineOwnerModule_), or a
    // specialization built here from its template's source -- resolves names as that module, so
    // its globals, private ones included, must be declared in this generator. A unit normally
    // has them from its generate(); a compiler-synthesized body (a copy constructor's glue, a
    // specialization checked as its template's module) can need a module it never imported, and
    // a specialization built during the unit's TYPECHECK runs before generate() declared any.
    // Imports the block on demand, as a served body's globals are (consumeFunctionPayload).
    void importForeignGlobals(ISymbol mod);
    // Whether `mod`'s globals are this generator's OWN segment, never a dep block to import: its
    // module (or none), the module a synthesis builds for, a builtin, or a comptime sandbox's unit
    // (the module mid-compile, whose globals are the sandbox's prefix and which has no published
    // interface yet).
    bool ownsGlobalsOf(ISymbol mod) const;
    FlatSet<ISymbol> inlineOwnerGlobalsChecked_;
    // Declare `ir`'s OWN globals (its 0-based segment, already laid out) by name in this
    // generator. A fresh helper IRGen starts with an empty name table.
    void declareOwnGlobals(const IR& ir);
    // The module whose IR a helper generator writes (seedForSynthesis), read only to recognise
    // an inline owner whose globals are that IR's own segment. Empty in the main generator,
    // where moduleName_ answers the same question.
    ISymbol synthesisOwnModule_;
    // Which generator this is, for diagnostics: several are scratch generators built for one
    // synthesized function, with their own (possibly empty) global table.
    const char* role_ = "a module or program compile";
    // On-demand materialization of one imported function's body during comptime
    // execution -- see irgen.cpp.
    Function* materializeImportedFunction(CallableInfo* ci);
    Function* buildComptimePrefixFunction(CallableInfo* ci);
    // Final-program demand-driven import. Starting from the functions already in
    // ir_ (the program's own + init), materialize the transitive closure of imported
    // functions actually referenced (CALL/TAIL_JMP targets, FUNC_ADDR, DROP dtors),
    // instead of eagerly cloning every function of every imported module. Gated on
    // kLazyIr; when off, the eager import in importModuleGlobalsAndFunctions runs.
    void materializeReachableImports();
    bool lazyImportActive_ = false;  // kLazyIr && final program: run the closure in pipelineAllFunctions

    // Central choke point for linking a Function into a shared CallableInfo. EVERY site
    // that assigns ci->function routes through here: a dangling ci->function (pointing into
    // a freed IR) is the entire bug family this guards, so one place owns the invariant.
    void linkCiFunction(CallableInfo* ci, Function* fn);
    FlatSet<ISymbol> materializedModules_;  // modules pulled whole (fallback path)

    // Everything cloneAndLinkImportedFunction needs to clone one imported module
    // function that isn't captured by the function itself. Pointers are non-owning
    // and must outlive the call. Built per served payload by consumeFunctionPayload.
    struct ImportContext {
        ISymbol sourceModule;
        size_t rodataBase = 0;   // only the rodata splice base: globals are module-local + portable
                                 // (no globalsBase/depGlobalsEnd rebase).
        // Spec-store (content-addressed) path: when set, RODATA_ADDR / GLOBAL_ADDR disps are remapped
        // through these owner-offset -> consumer-offset maps (rodata interned, globals resolved into
        // the consumer's own segments) instead of the positional rodataBase/globalsBase rebase.
        // nullptr => legacy base rebase. rodataRemap is keyed by owner ENTRY START -> (consumer start,
        // entry size): a RODATA_ADDR disp may lie inside an entry (a thaw body's image slots), so it is
        // relocated by its offset within the containing entry.
        const std::map<uint32_t, std::pair<uint32_t, uint32_t>>* rodataRemap = nullptr;   // a RodataRemap
        const std::map<uint32_t, uint32_t>* globalRemap = nullptr;
    };
    // Clone one imported module function into ir_ (relocate globals/rodata, re-resolve
    // CALL/TAIL_JMP/FUNC_ADDR targets, reconstruct CSR from the prologue, append, link
    // its CallableInfo).
    Function* cloneAndLinkImportedFunction(const Function* func, const ImportContext& ctx);

    // Dep-global init: clone each imported module's own __phorm_init/thaw/fini
    // into this IR (rebased, dep order) so the interpreter runs them instead of
    // re-deriving imported globals from foreign-typed ASTs. See irgen.cpp.
    void serveDepInitFunctions();

    // Spec-store consume (content-addressed): materialize `mangledName` from its canonical SpecEntry
    // (homed in `templateModule` = the referencing CallableInfo's module) if a producer has filled it.
    // Interns the spec's carried rodata content into ir_->rodata, resolves its global references
    // against the consumer's already-imported globals, decodes the body, and clones+links with the
    // RODATA_ADDR/GLOBAL_ADDR disps remapped -- no owner rodata blob, no rodataBase/globalsBase.
    // Returns true iff served from the SpecEntry (caller then re-resolves the CallableInfo).
    bool materializeFromSpecEntry(ISymbol mangledName, ISymbol templateModule);
    // Register `mangledName`'s signature and facts from its SpecEntry, without its body. Returns true
    // iff an entry had them.
    bool registerFromSpecEntry(ISymbol mangledName, ISymbol templateModule);
    // The function an image payload names, decoded from that image; `owner` gets the image's module.
    std::unique_ptr<Function> decodeImageFunction(const struct FunctionPayload& e, ISymbol& owner);
    // Register the callable of the function `e` holds. An image's function is passed in decoded
    // (decodeImageFunction); any other payload's is decoded here into `fn`, its module into `owner`.
    void registerServedSignature(ISymbol mangledName, const struct FunctionPayload& e,
                                 std::unique_ptr<Function>& fn, ISymbol& owner);
    // The callable (mangledName, module) names; when this registry has none yet (an owner-private
    // function reached through an import), its signature is registered from its owner's spec store,
    // and its body is left to the demand that needs it. Null if neither.
    CallableInfo* resolveOrServe(ISymbol mangledName, ISymbol module);
    // The same for a canonical name (qualifiedCallName).
    CallableInfo* resolveOrServeCallName(ISymbol name);
    // The finished payload of SpecEntry (templateModule, mangledName), driving its keyed producer if the
    // entry is unfilled; nullptr when there is no entry or no producer. The one spec-store wait protocol.
    const struct FunctionPayload* awaitSpecPayload(ISymbol mangledName, ISymbol templateModule);
    // Help the pool until `module`'s backend tail has run, when it has not: after that, everything
    // the module publishes is in the spec store. True when it waited (so a lookup is worth repeating).
    // Never for the module being compiled -- its own tail runs after this front end.
    bool helpUntilBackendTail(ISymbol module);
    // Single serve path for a PENDING specialization: already-linked CI, else consume/helpUntil/build
    // via the canonical spec store (materializeFromSpecEntry). Returns true when served -- the caller
    // must NOT then genFunction its own copy. Every pending-spec builder routes through here so exactly
    // one build wins and all consumers deserialize identical bytes.
    bool servePendingSpec(ISymbol mangledName, ISymbol module);

    // Serve-site build-on-miss, template-spec case. On an
    // ordering miss -- a consumer references a cross-module specialization before any producer has
    // flooded/published its SpecEntry -- the specialization's AST is ALREADY type-checked and sitting
    // in the registry as a pending specialization (queued when some module instantiated the type at ITS
    // typecheck). So the consumer just genFunctions that already-annotated AST into its own ir_ -- NO
    // re-typecheck, no instantiation bridge -- then pipelines + publishes it. Returns true iff
    // `mangledName` now has a body (false if no pending AST exists, e.g. it is drop glue -> see below).
    bool buildSpecLocally(ISymbol mangledName, ISymbol templateModule);

    // The type-checked pending AST of the specialization (mangledName, module); null when none is
    // queued here. Both halves name it: two modules may each have a template of the same name and
    // parameters, and their instances then share a mangled name.
    const Node* pendingSpecAst(ISymbol mangledName, ISymbol module);
    // The name the next genFunction gives its function in place of the declaration's own: a
    // charging version generated from it (chargingVersion). Consumed by that genFunction.
    ISymbol mangledNameOverride_;
    // This compile's coroutine declarations, by wrapper callable (its own indexed before Pass 2,
    // indexOwnCoroutineDecls; the rest as generated): what a charging version is generated again
    // from (chargingDeclaration), and what a #run's demand builds one from. Not
    // CallableInfo::declAst, which its readers take as a FUNCTION_DECL.
    FlatMap<const CallableInfo*, const Node*> coroutineDecls_;

    // Serve-site build-on-miss, GLUE case. The __dtor_<T>/__copy_<T> drop glue is the one cross-module
    // artifact with no pending AST and no producer -- it is a drop-elaboration (backend) product emitted
    // mechanically from the type layout, so under lazy IRGen it is synthesized wherever the body is first
    // lowered, which can be a consumer that only cloned the body. Registers `type`'s lifecycle, synthesizes
    // the glue into ir_ (no typecheck), pipelines + publishes it. Returns true iff `type`'s dtor is linked.
    // `why` names the caller in the compile trace: "gluemiss", "dtor" or "copy".
    bool buildTypeLifecycleLocally(TypeInfo::ConstPointer type, const char* why);
    // Build once, for a lifecycle member `ci` the drain is about to synthesize into `target`: when
    // another build has filled its spec-store entry, or keyed it (its job stolen or awaited, as any
    // serve does: awaitSpecPayload), consume that body into `target` instead. False when nobody
    // has: the caller builds it.
    bool consumeBuiltLifecycle(const CallableInfo* ci, IR& target);

    // Split of buildTypeLifecycleLocally: the register half is eager/cheap and resolves the glue
    // funcIds a Pass-3 CALL __dtor_/copy-ctor site needs; the build half emits + pipelines the
    // queued glue bodies and is the deferrable (pool-fanned) work.
    // registerTypeLifecycleCIs: guards + register the type's lifecycle CIs (forward-decl glue + QUEUE for
    // synth). No body emission. Returns false for a non-STRUCT/ENUM type.
    bool registerTypeLifecycleCIs(TypeInfo::ConstPointer type);
    // buildTypeLifecycleBody: synthesizeLifecycle (drain the queue -> emit glue bodies mechanically) then
    // CFG::build + runPipeline + maybePublishSpec each freshly-added function. Drains ALL queued glue.
    void buildTypeLifecycleBody();

    // The body builder for `ci` as a synthesized member of struct `t`: its copy, move or default
    // ctor; nullptr when `ci` fills none of those slots. The one slot -> synthesizer mapping.
    using MemberBuilder = void (IRGen::*)(TypeInfo::ConstPointer, IR&);
    static MemberBuilder synthesizedMemberBuilder(TypeInfo::ConstPointer t, const CallableInfo* ci);
    // The synthesizer of `ci` as a compiler-built lifecycle member of `t`: a struct's glue
    // destructor (not the user-destructor alias) or synthesized copy / move / default ctor, an
    // enum's or buffer's glue destructor, copy or move. nullptr when `ci` is none of those.
    static MemberBuilder lifecycleBuilderOf(TypeInfo::ConstPointer t, const CallableInfo* ci);
    // lifecycleBuilderOf for `plain` alone, the type found from its signature (a destructor
    // takes `T*`, a ctor returns `T`) and returned in `type`; nullptr when `plain` is no
    // compiler-built lifecycle member. The test of one, whichever compile built its body.
    static MemberBuilder synthesizedLifecycleBuilder(const CallableInfo* plain, TypeInfo::ConstPointer& type);

    // Pipeline every un-pipelined function in ir_ from index `first` on, and publish each to the spec
    // store: the tail of every serve-site build. Only the freshly-added range -- see buildTypeLifecycleBody.
    void pipelineAndPublishFrom(size_t first, SpecSite site);
    // The specializations `fn` calls that have no body in this compile and are not being built
    // further up this stack. One called twice is listed twice.
    std::vector<const CallableInfo*> calledSpecsWithoutBody(const Function& fn) const;
    // frontend-build-debug: a front-end build of `set` (at `site`) is about to pipeline. Prints each
    // unpipelined callee outside the set and outside the set's call cycles -- the backend pipelines
    // those first -- and whether a keyed backend job exists for it (to steal) or none does.
    void traceFrontEndBuild(const char* site, const IR& ir, const std::vector<Function*>& set) const;

    // Shared consumer of a content-addressed function payload (a filled SpecEntry: body + rodata content
    // + (name, module) global refs) -- used by the spec-store serve (materializeFromSpecEntry) and the
    // module lifecycle serve (serveDepInitFunctions). Content-interns the rodata,
    // name-resolves the globals against the consumer's imported globals, decodes the body, registers its
    // internal signatures, and clones+links with the RODATA_ADDR/GLOBAL_ADDR disps remapped. This is the
    // ONE relocation path.
    bool consumeFunctionPayload(ISymbol mangledName, const struct FunctionPayload& e);
    // What a payload serve is for; decides the link name and where its rodata goes.
    //   Demand           a caller holds the ci for `mangledName`: link under exactly that name, and
    //                    content-intern the rodata (read-only, shareable).
    //   ModuleLifecycle  an imported module's __phorm_init/thaw/fini/entry/exit: keep the owner's
    //                    module qualification (every module names these alike), and give the module
    //                    ONE private copy of each entry, shared by its lifecycle bodies -- thaw
    //                    patches its frozen image in place, so it must not alias interned content.
    enum class PayloadServe { Demand, ModuleLifecycle };
    // Owner rodata entry start -> (consumer start, entry size).
    using RodataRemap = std::map<uint32_t, std::pair<uint32_t, uint32_t>>;
    // The core of consumeFunctionPayload, returning the linked Function. `rodata` is filled with
    // each carried entry not already in it, and read for the body's relocation.
    Function* consumePayloadFunction(ISymbol mangledName, const struct FunctionPayload& e,
                                     PayloadServe serve, RodataRemap& rodata);
    // This context's reader for a fresh-loaded module's image, opened on first use.
    struct ServedImage& servedImage(const std::shared_ptr<const std::vector<uint8_t>>& image);

    // Serve-on-demand resolver for a type's COMPLETE-teardown glue (destructor_).
    // Under the per-module compile a specialization inherits HAS_DESTRUCTOR from its
    // template before its destructor has been served into this Runtime, so the cached
    // destructor_ pointer is null while the trait is set. Every teardown site (emitFieldOp
    // DESTROY, etc.) that reads destructor_ raw would then silently emit no drop and leak.
    // Resolve + materialize it now, mirroring the copy-ctor serve in emitFieldCopy. Tries
    // the managed-field glue (__dtor_<T>) first, then the user-form / native dtor
    // (mangleName(KW_DESTRUCTOR, [void, T*])). Returns type->destructor_ (still null iff the
    // type genuinely has no destructor). Callers must gate on hasDestructor(type) first.
    const CallableInfo* serveDestructor(TypeInfo::ConstPointer type);

    // What must happen to the destination's EXISTING value before it is
    // overwritten. The four assignment paths in storeToLValue genuinely differ
    // here, and the difference is a requirement rather than drift, which is why
    // it is a parameter instead of being unified away.
    enum class OldValuePolicy {
        // The destination may hold nothing at all -- `*ptr = v` is also how a
        // freshly allocated slot gets its first value (push), so destroying
        // what is there would destroy uninitialized bytes.
        None,
        // Save the old bytes, overwrite, then destruct the SAVED copy. The
        // order is the point: the RHS may alias the destination (`arr[i] =
        // arr[i]`), and destroying first would then read from what was just
        // destroyed.
        SaveAndDestroy,
        // Destruct the destination in place, then overwrite.
        DestroyInPlace,
    };

    // The tail shared by every assignment path: float, buffer, small store,
    // large memcpy, plus the managed-field copy and the old-value disposal.
    // One copy for every path: a buffer's valueReg is an address at every size,
    // and a path missing the BUFFER test would store a small buffer's source
    // ADDRESS as if it were the value.
    // Does an assignment to this type go through its copy constructor?
    //
    // Two conditions that are always asked together, in all four of
    // storeToLValue's chains: the type OWNS resources (so the old value has to
    // be disposed of rather than overwritten) and it HAS a copy ctor to do the
    // deep copy with. A member rather than a free function only because it needs
    // types_ and serveCopyCtor; the null check on `type` still folds in.
    //
    // serveCopyCtor, never the raw copyCtor pointer -- see its declaration for
    // why the cached pointer is null exactly when it matters.
    bool assignsViaCopyCtor(TypeInfo::ConstPointer type);

    // PHORM_STORE_DEBUG: report which chain and arm a store took.
    void traceStoreArm(const char* chain, const char* arm,
                       TypeInfo::ConstPointer type);

    // Turn a register that holds a small VALUE into an ADDRESS, by spilling it
    // to a stack slot and returning that slot's address. A value of more than
    // eight bytes is already carried by address and comes back unchanged.
    //
    // Constructors take `T*`, so every path that wants to call one on a
    // register-held value needs this first.
    //
    // Uses `size <= 8`, NOT !isAddressCarried(): a BUFFER of eight bytes or
    // fewer is carried by address, so spilling it here would store the address
    // and hand back an address-of-address -- whether one ever reaches these
    // callers is unverified.
    VReg addressOfValue(VReg vr, TypeInfo::ConstPointer type);

    // A register value of `type` stored to a fresh frame slot (aligned to `align`), the slot's
    // layout marked first (emitSlotLayoutMarker): an odd-size value (3, 5, 6, 7 bytes) is stored
    // in chunks at their own byte addresses, and without the marker the slot's address escaping
    // escaped the first chunk alone, so DSE deleted the last one's store. The slot's offset; vr
    // is not freed. Every spill of a register value to a slot of its own goes through here.
    int32_t spillToSlot(VReg vr, TypeInfo::ConstPointer type, int32_t align);

    // The field of type `fieldType` at byte `fieldOffset` of a register-carried struct whose
    // bytes are `value`'s low ones, read with no slot: shifted down and taken at the field's
    // width (an integer by its signedness, a float or double moved to an XMM, a nested
    // struct zero-extended). `value` is neither changed nor freed. Not for an
    // address-carried field, which has no value to return.
    VReg fieldOfRegisterValue(VReg value, size_t fieldOffset, TypeInfo::ConstPointer fieldType);

    // The arms every assignment path tries BEFORE the plain store: move an owned
    // temp, the copy ctor, a copy/default constructor, then the two
    // destructor-bearing shapes. Returns true when one of them handled the
    // store; false means fall through to emitStoreValueToAddr.
    //
    // One function for every assignment path. `*ptr = v` differs in exactly ONE
    // thing: it does not DROP the old handle value, because its destination may
    // be uninitialized -- `*ptr = v` is also how a freshly pushed slot receives
    // its first value. That is the distinction the tail already carries, so it
    // is the same parameter: OldValuePolicy::None means "there is nothing there yet".
    bool emitStoreValueHead(VReg addrReg, VReg valueReg,
                            TypeInfo::ConstPointer type, bool rhsMayAlias,
                            OldValuePolicy policy, const char* chain);

    // valueReg holds the value's ADDRESS exactly when the type is address-carried
    // (TypeInfo::isAddressCarried), derived here: every store path, the operator[]
    // read and store included, asks isAddressCarried() and so hands over the same
    // representation, a buffer of eight bytes or fewer included.
    //
    // pendingSlot is storeToLValue's own: a shallow transfer aliases the RHS
    // temp's bytes into the destination, so the temp's slot must be consumed or
    // drop elaboration drops it twice. Passed by reference because consuming it
    // is a one-shot the caller must see.
    void emitStoreValueToAddr(VReg addrReg, VReg valueReg,
                              TypeInfo::ConstPointer type, size_t typeSize,
                              OldValuePolicy policy, int32_t& pendingSlot);

    // The copy-ctor half of serveDestructor, and the same hazard: under the
    // per-module compile a type carries HAS_COPY_CTOR while its cached copyCtor
    // pointer is still null (or is an orphan whose ->function is null) because
    // the ci has not been served into THIS Runtime yet.
    //
    // Every site that reads copyCtor raw to DECIDE a lowering must go through
    // this, or the decisions disagree with each other: an `arr[i] = T(...)` that
    // reads a null copyCtor skips the copy-ctor path and falls into an arm that
    // loads eight bytes and DROPs them as if they were a handle. The .pmod load
    // path populates the pointer and the from-source path does not, so such a
    // fault shows only on a run that compiles the module from source.
    //
    // Returns type->copyCtor, still null iff the type genuinely has none.
    const CallableInfo* serveCopyCtor(TypeInfo::ConstPointer type);

    // The MOVE-ctor third of the same family, with the same hazard: a type
    // carries HAS_MOVE_CTOR while its cached moveCtor pointer is still null
    // because the ci has not been served into THIS Runtime. `move(x)` would then
    // find no move ctor, could not empty the source, and degrade to a shallow
    // byte copy -- both owners' destructors then free one buffer. As above, only
    // a run that compiles the module from source shows it.
    //
    // Returns type->moveCtor, still null iff the type genuinely has none.
    const CallableInfo* serveMoveCtor(TypeInfo::ConstPointer type);
    // Why a needsCleanup type's copy ctor did not resolve: every predicate, both
    // spellings the member can have, and what the registry holds under each. Shared
    // by the two sites that refuse to guess a copy (emitCopyConstruct's
    // needs-no-cleanup guard, storeToLValue's destructor-bearing arm) so their
    // messages cannot drift apart.
    std::string describeUnservedCopyCtor(TypeInfo::ConstPointer type, const char* where);
    // The shared resolve behind those two: try the regular ctor forms a struct's
    // member has, then the `__copy_`/`__move_` glue an enum's or a buffer's has, and
    // return the first with a LINKED body. See the definition for why
    // serveDestructor deliberately keeps its own.
    const CallableInfo* serveCtorFormOrGlue(TypeInfo::ConstPointer type,
                                            const std::vector<ISymbol>& ctorForms,
                                            const char* gluePrefix);
    // The ctor forms a copy constructor of `type` can have: `T@const T*` and `T@T*`.
    std::vector<ISymbol> copyCtorForms(TypeInfo::ConstPointer type);

    bool tryStaticInit(const Node* init, TypeInfo::ConstPointer type, size_t globalOffset);
    // Constant-fold a pure compile-time integer expr (literals, casts,
    // unary/binary on foldables). Writes the value to *out, returns
    // true iff foldable. Used by tryStaticInit to bake derived consts
    // (e.g. `size_t(0) - size_t(1)`) into initialData.
    bool tryFoldConstantInt(const Node* expr, int64_t* out);
    // The value of a compile-time intrinsic call (sizeof<T>, a trait query, ...), or nullopt
    // when `call` is not one. The one evaluation site: code generation emits it as an
    // immediate or a rodata string, and the integer folder takes it as a leaf.
    std::optional<ComptimeValue> evalComptimeIntrinsic(const Node& call);
    // Fold a reference to a `const` integral global to its compile-time
    // value (folds a runtime-init const's initializer, else reads the
    // statically-baked value from initialData, sign/zero-extended by the
    // type). Another module's is the value its segment holds (GlobalInfo::constValue).
    // nullopt unless the identifier `id` reads a compile-time-known const int global.
    std::optional<int64_t> foldConstGlobalInt(const Node& id);
    // The same for a `const` float or double global (its value as a double), and the
    // floating-point fold of an expression with such globals as its leaves (foldConstFp).
    std::optional<double> foldConstGlobalFp(const Node& id);
    // The global an identifier reads, resolved as genIdentifier resolves it: null when a
    // local binds the name first (a parameter, a capture, a specialization's injected value
    // parameter) or it names no global.
    const GlobalInfo* globalBoundBy(const Node& id);
    // The same global as this unit's own GlobalVariable (the record the folds read), or
    // null when it is another module's or none. A fold that looked the bare name up among
    // the unit's globals folded a generic's value parameter `N` to a script's `const N`
    // (findings_queue 2026-11-03).
    const GlobalVariable* unitGlobalBoundBy(const Node& id);
    std::optional<double> tryFoldConstantFp(const Node& expr);
    void emitStoreToGlobal(VReg globalAddr, VReg srcReg, TypeInfo::ConstPointer type);
    int64_t evalPrimitiveLiteral(const Node& node);  // Evaluate LITERAL to int64_t bits
    // Negate the raw value returned by evalPrimitiveLiteral, respecting the
    // operand's type : two's-complement for ints, sign-bit flip for floats
    // (float/double values arrive as their bit pattern in an int64_t, so
    // int-negating them corrupts mantissa+exponent).
    int64_t negatePrimitiveLiteralValue(const Node& operandLit, int64_t value);
    bool tryGetImmediate(const Node& node, int64_t& outImm);  // Check if node is 32-bit immediate
    // Recognize rotate idiom `(x << n) | (x >> (W - n))` (and ROR symmetric)
    // and emit ROL_RI / ROR_RI directly. Returns true and sets outReg on match.
    bool tryEmitRotate(const Node& expr, TypeInfo::ConstPointer resultType, VReg& outReg);

    // =========================================================================
    // Unified Variable Lookup (locals + globals)
    // =========================================================================

    struct VarLookup {
        VarInfo* local = nullptr;      // Non-null if found in local scope
        GlobalInfo* global = nullptr;  // Non-null if found in global scope
        // A global's binding (Home::ofGlobal, never dropped), so the storage
        // operations take a local and a global alike through binding().
        std::optional<VarInfo> globalBinding;
        bool found() const { return local || global; }
        bool isGlobal() const { return global != nullptr; }
        TypeInfo::ConstPointer type() const {
            return local ? local->type : (global ? global->type : nullptr);
        }
        // The binding the storage operations take: the local's OWN record (addressOf
        // rebinds it when it spills), or the global's.
        VarInfo& binding() {
            if (local) return *local;
            if (globalBinding) return *globalBinding;
            throw std::logic_error("VarLookup::binding: the name resolved to nothing");
        }
    };

    // Unqualified: checks locals first, then global candidates (with disambiguation)
    VarLookup lookupVarOrGlobal(ISymbol name);
    // Qualified: checks locals first (shouldn't match), then specific module global
    VarLookup lookupVarOrGlobal(ISymbol name, ISymbol module);
    // The unqualified lookup for a name that MUST resolve (an lvalue, an increment's operand):
    // found, or the "unresolved variable" error naming the function.
    VarLookup requireVarOrGlobal(ISymbol name);
    // Record a found global in `lookup`, with its binding for the storage operations.
    void bindGlobal(VarLookup& lookup, GlobalInfo& global);

    // Emit GLOBAL_ADDR instruction, returns register holding the address
    // Takes the whole GlobalInfo rather than (offset, module) so a caller
    // CANNOT forget that a threadlocal must lower to TLS_ADDR instead of
    // GLOBAL_ADDR. Every reference site already has the GlobalInfo in hand, so
    // there is no cost to routing the decision through one place.
    VReg emitGlobalAddr(const GlobalInfo& gi);
    // Emit the call to `__tls_init_<name>(slot)` for a lazily-constructed
    // threadlocal, from inside emitGlobalAddr's guard branch.
    void emitTlsInitCall(const GlobalInfo& gi, VReg slotAddr);

    // The owning-module identity to stamp on a GLOBAL_ADDR. A dep global keeps
    // its dep qualifier; this module's OWN global (empty `module`) takes moduleName_; a script's own global
    // (empty moduleName_ too) takes the explicit sym::NO_MODULE sentinel -- never a raw-empty ISymbol, so
    // the verifier can distinguish "no-module owner" from "owner forgotten". Definition in irgen.cpp.
    ISymbol globalOwner(ISymbol module) const;

    // Load a global variable value into a register (handles size)
    VReg emitLoadGlobal(const GlobalInfo* ginfo);
    // Stamp `info.hasConstValue` / `constValue` when `info` is a const integral or FP scalar
    // whose bytes at `offset` in `data` are its final value (`isStatic`: no runtime
    // initializer). The ONE rule for own globals and imported ones alike.
    void setStaticConstValue(GlobalInfo& info, bool isStatic, size_t offset,
                             const std::vector<char>& data) const;


    // Emit a memcpy(dest, src, size) call. Does NOT free destReg or srcReg.
    // The default source_location captures the IRGen call site so the
    // frame-slot probe can report which sites pass a positive (stack-param)
    // RBP offset.
    void emitStore(VReg base, int32_t disp, VReg src, uint8_t size,
                   std::source_location loc = std::source_location::current());
    void emitLoad(VReg rd, VReg base, int32_t disp, uint8_t size, bool isSigned,
                  std::source_location loc = std::source_location::current());
    // Load a <=8-byte scalar of `type` from [base+disp] into a FRESH register of
    // the right CLASS: XMM for a floating-point type, GPR otherwise.
    //
    // The class is what matters. Post-RA, GPR and XMM share the vreg index
    // space, so a value loaded into a GPR and then described to the consumer as
    // XMM is read from a different register entirely -- with no diagnostic (a
    // `double` loaded with emitLoad and then marked isXmm reads as 0).
    VReg emitScalarLoadTyped(TypeInfo::ConstPointer type, VReg base, int32_t disp);
    void tagLastAccess(TypeInfo::ConstPointer valueType);
    InstrFlagBits tbaaClassOf(TypeInfo::ConstPointer t);
    // The address of an element of a fixed buffer `T<N>`, `elemSize` bytes from it: an access
    // inside that element is marked FLAG_IN_BUFFER (markInBuffer, from emit). Only a
    // buffer: a `T*` or `Array<T>` index may reach any byte, a buffer's may not (reference
    // ch03, "Index range").
    void noteBufferElement(VReg addr, TypeInfo::ConstPointer container, size_t elemSize);
    void markInBuffer(Instruction& in);
    VRegMap<uint32_t> bufferElemBytes_;   // buffer element address -> its size
    // The struct field an address points into, and how many bytes of it lie from there on. An
    // access within them takes the field's tag (Instruction::fieldTag, from emit); an element
    // of an array field keeps the field. Held for one statement and until the register is
    // written again: a pointer variable may take over the register and move on.
    // Inside a union's arm (`arm`) the tag stays the one of the union itself, 0 for none: the arms
    // share their bytes, so a field of one may meet any field of another.
    struct FieldAddr { uint32_t tag; uint32_t bytes; bool arm; };
    VRegMap<FieldAddr> fieldAddrs_;
    const FieldAddr* fieldAround(VReg base, const TypeInfo& object) const;
    uint32_t fieldTagAt(VReg base, const TypeInfo& structType, size_t field) const;
    void noteFieldAddr(VReg addr, VReg base, TypeInfo::ConstPointer structType, size_t field);
    void noteUnionArm(VReg addr, VReg base, TypeInfo::ConstPointer unionType);
    void noteFieldElement(VReg addr, VReg array, TypeInfo::ConstPointer container, size_t elemSize);
    void tagFieldAccess(Instruction& in);
    void tagLastFieldAccess(VReg base, TypeInfo::ConstPointer structType, size_t field);
    static bool isScalarAccessOp(Op op);
    // The statements and expressions being generated, innermost last: kept for `trace-tbaa`
    // (where an access came from) and the borrow frame audit (which node made a temporary,
    // which opened its scope). Empty otherwise.
    std::vector<const Node*> genNodes_;
    bool trackGenNodes() const;
    struct GenNodeFrame {   // pushes a node onto genNodes_ for its lifetime, when tracked
        IRGen* gen;
        GenNodeFrame(IRGen* g, const Node& n) : gen(g->trackGenNodes() ? g : nullptr) {
            if (gen) gen->genNodes_.push_back(&n);
        }
        ~GenNodeFrame() { if (gen) gen->genNodes_.pop_back(); }
        GenNodeFrame(const GenNodeFrame&) = delete;
        GenNodeFrame& operator=(const GenNodeFrame&) = delete;
    };
    BorrowFrameAudit frameAudit_;   // PHORM_VERIFY: this function's owned temporaries
    bool lvalueIsInEnumPayload(const Node& lv);
    int untypedAccessDepth_ = 0;   // > 0: emitting a store into an enum payload, left untagged
    // Copy `bytes` between two addresses, tier-selected via classifyCopyTier -- the
    // entry point every "copy these bytes" caller wants; see its definition for why
    // the tiering lives behind this name.
    void emitMemcpy(VReg destReg, VReg srcReg, size_t bytes);
    // A private copy of the `type` value at `srcAddr` in a fresh frame slot; frees
    // `srcAddr` and returns the copy's address.
    VReg emitPrivateCopy(VReg srcAddr, TypeInfo::ConstPointer type);
    // Load an enum's payload into a register of the RIGHT CLASS for its type, and
    // return that register. Large or buffer payloads yield their ADDRESS instead,
    // which is what every caller wants for an aggregate.
    //
    // Shared because the register-class decision is one rule: a float payload
    // belongs in an XMM, and a GPR would hand every later use of `case L::Em(f)`
    // an integer register holding the float's BIT PATTERN (`0.5f` reading back
    // as 1056964608.0).
    VReg emitEnumPayloadLoad(VReg enumAddr, size_t payloadOffset,
                             TypeInfo::ConstPointer payloadType);
    // The runtime check before a payload read: the `tagSize`-byte tag of the enum at
    // `enumAddr` is compared with `expectedTag`, a mismatch calling __enum_wrong_variant.
    // Leaves currentBlock_ at the continue block.
    void emitVariantTagCheck(VReg enumAddr, TypeInfo::ConstPointer enumType, size_t tagSize,
                             int expectedTag);
    // Does the loader above hand back an ADDRESS rather than a value? A caller
    // recording `isPointerParam` has to agree with it: this asks
    // `isBuffer() || size > 8`, and testing only the size would record a small
    // buffer payload as a value while the register holds its address.
    static bool enumPayloadIsAddress(TypeInfo::ConstPointer payloadType);
    // Compiler-synthesized aggregate (struct/enum/buffer) value copy. Unrolls
    // to chunked load/store pairs for small aggregates (<= 64 bytes) so a hot
    // small-struct copy is a couple of movs instead of a `call memcpy`; falls
    // back to emitMemcpy above that. dest/src must not overlap (always true for
    // a value copy into a fresh slot). Distinct from emitMemcpy, which stays
    // the `memcpy()` intrinsic lowering (a real call) and is NOT rerouted here.
    void emitInlineCopy(VReg destReg, VReg srcReg, TypeInfo::ConstPointer type);
    void emitInlineCopyBytes(VReg destReg, VReg srcReg, size_t bytes);


    // One line per inline parameter binding, for every path. `path` names which
    // one bound it ("alias", "global", "eval"), so a single grep sees them all
    // and a parameter bound by an untraced path cannot read as one never bound.
    void traceInlineParamBinding(const char* path, const FunctionDeclData& fd,
                                 size_t paramIndex,
                                 TypeInfo::ConstPointer paramType,
                                 const VarInfo& vi,
                                 TypeInfo::ConstPointer argType,
                                 bool borrowedLValue) const;

    // ---- Frame-slot helpers ----
    // Encode a (negative) RBP-relative local offset as a Local frame slot.
    // FrameFinalize resolves it to [RBP-mag] (default) or RSP-relative
    // (frameless). Precondition: off <= 0 (positive offsets are
    // stack-params and belong to a StackParam slot).
    static FrameSlotId localFrameSlot(int32_t off);
    // Select the frame slot for a fixed RBP-relative offset: negative ->
    // Local, positive -> StackParam (>= STACK_PARAM_BASE) or ParamHome.
    FrameSlotId frameSlotFor(int32_t off, std::source_location loc);
    // Emit one sized chunk store/load to [base+off]; when base==RBP routes
    // through the frame slot selector. Used internally by emitStore/emitLoad.
    void frameChunkStore(VReg base, int32_t off, VReg src, uint8_t chunk,
                         std::source_location loc);
    void frameChunkLoad(VReg rd, VReg base, int32_t off, uint8_t chunk,
                        bool isSigned, std::source_location loc);
    // Frame-slot accessors for the call sites, in place of direct
    // Instr::lea_r/movsd/movss (... x64::RBP ...) emissions.
    void emitFrameAddr(VReg rd, int32_t off,
                       std::source_location loc = std::source_location::current());
    // Address of a STACK-HOMED variable's DATA. `isPointerParam` means the slot
    // holds the address rather than the data, so it must be LOADED; otherwise the
    // data's address IS the slot's. One function so no caller omits the pointer
    // case.
    void emitStackVarDataAddr(VReg rd, const VarInfo& info);
    void emitFrameLoadFp(VReg xd, int32_t off, bool isDouble,
                         std::source_location loc = std::source_location::current());
    void emitFrameStoreFp(int32_t off, VReg xs, bool isDouble,
                          std::source_location loc = std::source_location::current());
    void notePositiveFrameOffset(int32_t off, std::source_location loc);

    // Fast zero-fill: the memset analog of emitInlineCopy. Inline sized stores
    // of a zeroed GPR for small/medium regions (no call), memset for large (a
    // scratch-less MEM_ZERO until largeCopiesToCalls).
    void emitInlineZero(VReg destReg, size_t bytes);
    // The frame slot an IDENTIFIER names, or kNoStackSlot when the expression is
    // not a local with storage of its own.
    //
    // Every OWNERSHIP TRANSFER needs this same question answered. A transfer has
    // to operate on the source's ACTUAL storage so that zeroing it is visible to
    // the source's own scope-exit DROP -- otherwise that DROP sees a pointer the
    // destination now owns too and frees it twice. Both transfer sites (a spawn
    // argument, a coroutine yield) resolve the source the same way, so they ask
    // through one predicate rather than each carrying its own copy.
    int32_t identifierFrameSlot(const Node* n);
    // Scope ids that actually acquired an owned slot. A loop condition gets a
    // scope speculatively -- whether it builds an owning temporary is not known
    // until it has been generated -- and one that acquired nothing is discarded
    // rather than left in place: a SCOPE_BEGIN in the loop HEADER stops LICM
    // finding a preheader to hoist a loop-invariant load into.
    // Scope ids whose scope owns a slot that needs cleanup. Keyed on `nextScopeId_`,
    // which RESTARTS AT 0 in every function, so this set has to be reset and
    // saved/restored in exactly the same places that counter is -- otherwise scope 3 of
    // one function answers for scope 3 of the next. The reader is the while-condition
    // scope discard in irgen_stmts.cpp: a stale "owns something" there keeps a
    // SCOPE_END between the header's jcc and its jmp, loop rotation then declines the
    // header as `hdr-not-jcc`, and an unrelated function silently loses a rotation
    // because THIS one inlined a call. Same hazard the per-function reset of
    // `inlineCounter_` / `inlineCopies_` exists for.
    FlatSet<int64_t> scopesWithOwnedSlots_;
    // The scopes a local was declared in (declareVar), keyed and reset like the set above.
    FlatSet<int64_t> scopesWithLocals_;
    // Undo a scope that owns nothing: pop its bookkeeping and erase the
    // SCOPE_BEGIN at `beginIdx` in `beginBlock`. Only valid for a scope that
    // declared no variables, which a condition scope never does.
    void discardEmptyScope(BasicBlock* beginBlock, size_t beginIdx);

    // Call a new-form constructor `function T(args…) -> T`, placing the
    // result at destAddr. Handles both large (hidden-return-pointer ABI:
    // destAddr passed as args[0]) and small (return in register, stored
    // through destAddr) types. Caller owns userArgs — this helper does
    // NOT free them, only destAddr stays untouched.
    void emitCtorToAddr(VReg destAddr, const CallableInfo* ctor,
                         VRegArgs userArgs,
                         std::vector<TypeInfo::ConstPointer> userArgTypes,
                         TypeInfo::ConstPointer type);

    // MOVE the value at srcAddr into destAddr, leaving the source empty: the transfer
    // policy for every place a value moves into storage an executable owns (a spawn
    // cell, a coroutine function's env slot). Move ctor if the type has one, else
    // memcpy and, for an owning type, zero the source. Neither address is freed.
    void emitMoveValue(VReg destAddr, VReg srcAddr, TypeInfo::ConstPointer type);

    // Field operation types for the unified visitor.
    enum class FieldOp { TRANSFER, DESTROY };

    // Unified recursive field visitor: traverses struct fields, buffer elements, and enum
    // payloads, applying the specified operation at leaf types.
    //   CONSTRUCT: call registered constructor (pre-order, short-circuits recursion)
    //   TRANSFER:  memset to zero after ownership transfer (post-order)
    //   DESTROY:   call registered destructor (post-order)
    // baseReg is the address of the object; does NOT free baseReg.
    void emitFieldOp(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type, FieldOp op);

    // Open-code an enum's tag-dispatched per-variant payload teardown : load the
    // tag, and for each cleanup-needing variant CMP/JE into a block that
    // emitFieldOp(DESTROY)s that variant's payload. Used by emitFieldOp's no-
    // destructor fallback AND by synthesizeEnumDestructor to build the one-level
    // body of __dtor_<name> (payloads recurse to structs, never back to the
    // enum). baseReg+offset addresses the enum.
    void emitEnumVariantDestroy(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type);

    // Symmetric with emitEnumVariantDestroy: open-code an enum's tag-dispatched
    // per-variant deep copy. Used by emitFieldCopy's enum branch AND by
    // synthesizeEnumCopyCtor to build __copy_<name>'s body.
    void emitEnumVariantCopy(VReg destReg, VReg srcReg, int32_t offset, TypeInfo::ConstPointer type);

    // The dispatch both of the above open-code: load the tag at `tagBase +
    // offset`, and for each variant whose payload `wanted` accepts, CMP/JE into
    // a block running `perVariant(payloadType, payloadOffset)`; every other tag
    // falls through to the merge. `label` names the blocks (`<label>.var`).
    void emitEnumTagDispatch(VReg tagBase, int32_t offset, TypeInfo::ConstPointer type,
                             const char* label,
                             const std::function<bool(TypeInfo::ConstPointer)>& wanted,
                             const std::function<void(TypeInfo::ConstPointer, int32_t)>& perVariant);

    // Convenience wrappers around emitFieldOp.
    void emitFieldTransfers(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type);
    void emitFieldDestructors(VReg baseReg, int32_t offset, TypeInfo::ConstPointer type);

    // Recursive copy: memcpy already done by caller, then recurse into fields/elements
    // that have copy constructors.
    // destReg/srcReg are base addresses; offset is added to both.
    void emitFieldCopy(VReg destReg, VReg srcReg, int32_t offset, TypeInfo::ConstPointer type);

    // Save the current value at *addrReg into a fresh stack slot so its
    // owned resources can be destroyed AFTER an in-place overwrite (memcpy
    // or copy-ctor). Returns the stack offset of the saved slot, or
    // INT32_MIN if no save is needed (type doesn't need cleanup or has no
    // copy ctor — which means no in-place overwrite by copy-ctor occurs).
    int32_t emitSaveOldValue(VReg addrReg, TypeInfo::ConstPointer type);
    // The value at `addrReg` moved bitwise into a fresh frame slot, returned for
    // emitDestroySavedValue: whatever the type, a move needs no copy constructor.
    int32_t emitMoveAside(VReg addrReg, TypeInfo::ConstPointer type);

    // Companion to emitSaveOldValue: destroy the resources owned by the
    // saved copy. No-op if oldSlot == INT32_MIN.
    void emitDestroySavedValue(int32_t oldSlot, TypeInfo::ConstPointer type);

    // Emit copy/default constructor call to deep-copy a value into a destination address.
    // Handles small types (<=8 bytes, valueReg is a value) and large types (valueReg is
    // a src address). Frees valueReg but NOT addrReg. Returns true if handled.
    bool emitCopyConstruct(VReg addrReg, VReg valueReg, TypeInfo::ConstPointer type);

    // Resolves a coroutine / generator argument to (handle value, executable type).
    //
    // The argument arrives in one of two shapes and the intrinsic lowerings have to
    // accept both. `resume(c)` where `c` is a `coroutine<T>` lvalue reaches
    // genIntrinsic BEFORE the auto-& marshalling loop runs, so genExpr yields the
    // handle and getExprType yields the coroutine type. But `c` may instead already
    // BE a `coroutine<T>*` (a borrow parameter, the idiomatic spelling since the
    // intrinsics take pointers), in which case genExpr yields the address
    // and getExprType yields a pointer whose yieldType() is null.
    //
    // Dereferences in the second case so every lowering sees the handle and the
    // underlying executable type regardless of how it was passed. Returns a null
    // executable type when the argument is neither shape; each caller reports its
    // own diagnostic.
    std::pair<VReg, TypeInfo::ConstPointer> resolveExecutableHandle(const Node& arg);

    // Deep-copy a value of `type` from `srcReg` (a value for size <= 8, a source
    // address for size > 8) into the FRESH/zeroed slot at `destAddr`: use the
    // user copy constructor if present, else a structural deep copy (memcpy /
    // emitInlineCopy of the bytes, plus recursive emitFieldCopy for managed
    // fields). This is the copy-with-fallback that emitStoreGlobal and the
    // ternary borrow-branch materializer both need; keeping it in one place
    // stops a caller from silently ignoring emitCopyConstruct's "no user copy
    // ctor" false return. Frees NOTHING --
    // the caller owns destAddr and srcReg. NOTE: for OVERWRITE semantics (an
    // existing value in the slot) the caller must save+destroy the old value
    // around this; this helper assumes the destination holds no live value.
    void copyValueIntoSlot(VReg destAddr, VReg srcReg, TypeInfo::ConstPointer type);

    // Overwrite the value at addrReg with valueReg for a needsCleanup type that
    // has a copy constructor (element / field / deref assignment). In-place
    // save-old/copy/destroy fast path when the RHS cannot alias the destination;
    // clone-first (self-assignment-safe) when it can (rhsMayAlias). The single
    // home for this shared assignment shape.
    void assignCopyCtorValue(VReg addrReg, VReg valueReg, TypeInfo::ConstPointer type,
                             bool rhsMayAlias);

    // Store a deep-copy value into a destination address. Handles reference/string/value types.
    void emitStoreDeepCopyValue(VReg destAddrReg, VReg valueReg, TypeInfo::ConstPointer type);

    // Clone a value with destructor semantics. A register-carried value with no copy
    // constructor and no cleanup is returned as it is; anything else is copied into a stack
    // slot by its copy constructor (or a memcpy and a copy of each field). Frees srcReg and
    // returns the cloned reg.
    VReg emitCloneValue(VReg srcReg, TypeInfo::ConstPointer type);
    void emitCloneInto(VReg destAddr, VReg srcReg, TypeInfo::ConstPointer type);

    // Scope ID tracking for DE
    int64_t nextScopeId_ = 0;
    std::vector<int64_t> scopeIdStack_;  // Stack of active scope IDs
    // Parallel to scopeIdStack_: the block each active scope's SCOPE_BEGIN was
    // emitted into. That block dominates every SCOPE_END of the scope (and, for
    // a loop body, re-executes each activation), so it is the correct anchor for
    // an owned temp's zero-init when the temp is constructed in a sub-block that
    // does NOT dominate the scope's exits (short-circuit ||/&& RHS, ternary
    // operands). See allocOwnedSlot.
    std::vector<BasicBlock*> scopeBeginBlock_;

    void pushScope();
    void popScope();
    void emitScopeExits(size_t targetDepth);  // Emit SCOPE_END for scopes above targetDepth
    int64_t currentScopeId() const { return scopeIdStack_.empty() ? -1 : scopeIdStack_.back(); }
    // A full statement's TEMPORARY scope: a temporary dies at the end of its full statement
    // (clang: ExprWithCleanups + RunCleanupsScope; gcc: CLEANUP_POINT_EXPR). Not on
    // `scopeIdStack_`, because only temporaries belong to it -- a declared variable's home stays
    // in the enclosing scope, as clang's EmitAutoVarAlloca sits outside the initializer's
    // cleanups. `depth` is scopeIdStack_.size() at the statement's start.
    struct StmtTempScope { int64_t id; size_t depth; BasicBlock* anchor; };
    std::vector<StmtTempScope> stmtTempScopes_;
    // The scope an owned temporary belongs to, and the block anchoring its zero-init: the
    // statement's when the temporary is made directly at statement level, else the innermost
    // scope (a loop condition, an inline body or a block expression opened one since).
    bool inStatementTempScope() const {
        return !stmtTempScopes_.empty() && stmtTempScopes_.back().depth == scopeIdStack_.size();
    }
    int64_t tempScopeId() const {
        return inStatementTempScope() ? stmtTempScopes_.back().id : currentScopeId();
    }
    BasicBlock* tempScopeAnchor() const {
        if (inStatementTempScope()) return stmtTempScopes_.back().anchor;
        return scopeBeginBlock_.empty() ? nullptr : scopeBeginBlock_.back();
    }
    VarInfo* lookupVar(ISymbol name);
    // `name` among the innermost-first scopes below `visible` (scopes_[visible - 1] down to 0).
    VarInfo* lookupVarIn(ISymbol name, size_t visible);
    void declareVar(ISymbol name, VarInfo info);
    // A parameter `name` whose address the body takes (scanForByRefVars) gets its slot NOW, at
    // the body's entry, and every use reads it from there. Left to addressOf it is spilled at
    // the first `&` met in program order and rebound for good, so a use generated before that
    // -- an earlier arm of an `if`, an earlier statement of a loop -- reads the register, stale
    // once a write through the address lands. A borrowed binding has no address of its own.
    void homeAddressedParam(ISymbol name);
    void prescanBody(const Node& body, const std::vector<ISymbol>& bound);
    // A variable's VALUE in genExpr's form, whatever its home: the value itself when
    // register-carried, its address when address-carried. One of the three operations
    // that own every access to a binding's storage.
    VReg readValue(const VarInfo& info);
    // The address of a variable's storage. A value held in a register is spilled to a
    // fresh slot and THIS record rebound to it, so later reads and writes see the slot:
    // pass the binding's own record (lookupVar), never a copy.
    VReg addressOf(VarInfo& info);
    // An address to READ the variable through: its storage's address when it has one,
    // else a temporary copy of the value held in a register. The record is never
    // rebound (the fourth operation, for field and tag reads).
    VReg addressForRead(const VarInfo& info);
    // The address of the variable's storage when it HAS one (a slot, or a pointer
    // parameter's referent), else NO_REG; never creates one. addressForRead's first
    // half, and what an assignment destroys the old value through.
    VReg storageAddress(const VarInfo& info);
    // The frame slot holding the variable's VALUE, else kNoStackSlot. A pointer
    // parameter's slot holds the value's address, not the value.
    int32_t homeSlot(const VarInfo& info) const;
    // Whether the binding owns what it holds: neither a borrow (dropped by its owner)
    // nor a reference to storage elsewhere (a pointer parameter).
    bool ownsItsStorage(const VarInfo& info) const;
    // Store `value` (in readValue's form) as the variable's new value, and free it.
    // Only the store: dropping the old value is the assignment's business.
    void writeValue(const VarInfo& info, VReg value);

    // =========================================================================
    // Stack Layout
    // =========================================================================

    int32_t stackOffset_ = 0;  // Current stack offset (grows negative)
    FlatSet<int32_t> stackInlineOffsets_;  // Track STACK_INLINE for TCO
    size_t maxOutgoingArgs_ = 0;  // Max overflow args needed by any CALL in function

    // Allocate stack space (returns offset from FP)
    int32_t allocStack(int32_t size, int32_t align);
    // A slot for a value of `type`. One that wants a cache line (startsOnCacheLine) gets an offset
    // that is a multiple of 64 and spare bytes below it, for alignLocals to move it onto one.
    int32_t allocSlotFor(TypeInfo::ConstPointer type);
    // The same, `align` in place of the type's own alignment for one that wants no line.
    int32_t allocSlotAligned(TypeInfo::ConstPointer type, int32_t align);
    void requireLineSlot(int32_t slot, TypeInfo::ConstPointer type) const;
    FlatSet<int32_t> lineSlots_;   // the slots allocSlotFor gave spare bytes
    // Allocate stack space and return register holding address (common pattern)
    VReg allocStackSlot(int32_t size, int32_t align);

    // Allocate a stack slot for a typed value AND, when the type needs
    // cleanup, emit a STACK_ALLOC marker so drop elaboration will destroy
    // it at scope exit. Use this for every slot that owns a needsCleanup
    // temp (constructor results, converted temps, enum variant payloads,
    // inline-expansion return slots, …) so we don't forget the marker at
    // individual emit sites. Returns the negative FP-relative offset.
    int32_t allocOwnedSlot(TypeInfo::ConstPointer type);
    // What a producer reports as its value's owned slot for a slot allocOwnedSlot made: the
    // slot when it is drop-tracked (a cleanup type), else INT32_MIN (nothing to consume).
    int32_t ownedSlotOf(int32_t slot, TypeInfo::ConstPointer type) const;
    int64_t markOwnedTemp(int32_t offset, TypeInfo::ConstPointer type);   // its STACK_ALLOC; the scope

    // Emit a LAYOUT-ONLY `STACK_ALLOC` for a composite local slot: the `(offset,
    // type)` pair is the only description of a stack object's interior anywhere in
    // the IR, and alias analysis needs it to bound an indexed access. Call it at
    // EVERY site that claims a local slot, unconditionally -- it self-filters on
    // size and on `needsCleanup` (a cleanup type already carries a real, owned
    // marker), so no caller repeats the predicate. See the definition for why a
    // marker here cannot affect drop elaboration.
    void emitSlotLayoutMarker(int32_t stackOffset, TypeInfo::ConstPointer type);

    // Acquire the address register to build a whole value of `type` into, for a
    // value-PRODUCING expression (constructor call, struct literal, enum variant
    // payload). Honors a caller-provided destination (`dest`) for
    // size > 8 -- the by-address convention a var-decl NRVO / block-expr value /
    // return NRVO uses -- building DIRECTLY there and consuming the slot, exactly
    // like prepareCallResult does for a regular CALL. Sets `builtInCallerDest`:
    // when true the slot is the caller's (skip the throwaway allocOwnedSlot and its
    // drop-tracking); when false a fresh
    // owned temp was allocated and `slotOffset` holds its FP-relative offset
    // (INT32_MIN in the caller-dest case). Keeping this in ONE place is what
    // stops a producer from silently ignoring the destination and building into a
    // throwaway temp.
    VReg acquireValueSlot(TypeInfo::ConstPointer type, const Dest& dest, bool& builtInCallerDest,
                          int32_t& slotOffset);

    // Materialise an owned-temporary source expression (e.g. `for
    // makeArray(): v`) into a loop-owned, STACK_ALLOC-tracked slot and return
    // its address in a fresh register (LEA). Drop elaboration then destroys
    // the slot once at scope exit. Mirrors genVarDecl's owned-move path —
    // routing such a temp through genArgumentAddress instead leaves its value
    // in a borrow slot that DE never drops, leaking the container.
    VReg emitOwnedSourceSlot(const Node& source, TypeInfo::ConstPointer sourceType);
    // A container for-each's source operand, in the loop scope the caller has pushed: an
    // address for a type that needs cleanup (an owned temporary materialised into a
    // loop-owned slot, an lvalue borrowed), else the value. `trimBorrowTemps` drops the
    // pending temporaries a borrowed source produced, so the body does not drain them on
    // top of drop elaboration's scope-exit drop.
    VReg genForSource(const Node& source, TypeInfo::ConstPointer sourceType,
                      bool trimBorrowTemps);
    // `endReg` = `baseReg` + `totalSize`: a fixed-size buffer's past-the-end pointer.
    void emitBufferEnd(VReg endReg, VReg baseReg, size_t totalSize);

    // The home of a var-decl's aggregate: either an alias of a caller-provided
    // destination (NRVO -- the var is constructed directly in the caller's slot, no
    // copy at return time), which is a RegAddress home, or fresh stack storage, a slot
    // home. `home.inRegister()` IS "the NRVO alias took effect": the caller then MUST
    // NOT free the register or emit a STACK_ALLOC marker.
    // Shared by genVarDecl's struct, buffer and enum branches.
    Home aliasNrvoOrAllocStack(ISymbol name, TypeInfo::ConstPointer type);

    // Does this initializer hand back a BORROW of `type` rather than a fresh
    // value? True for a call returning `T*` when the variable is a `T` --
    // umap/omap `get` return `&bucket.value`, a pointer INTO the container.
    //
    // Such an init must be DEEP-COPIED. Auto-deref makes it look like an
    // ordinary value init, but the container still owns that memory, so a
    // shallow copy leaves the variable and the container both owning it and
    // both freeing it. The call is also an isOwnedExpression, and its static
    // type is a POINTER (which never needsCleanup), so every other test for
    // "should I copy this?" answers no -- which is why this needs its own.
    bool initIsBorrowOfType(const Node& init, TypeInfo::ConstPointer type);

    // Address-register helper that pairs with aliasNrvoOrAllocStack. NRVO:
    // returns the aliased destination register directly (caller MUST NOT free).
    // Non-NRVO: allocates a fresh GPR via LEA of the slot (caller frees).
    VReg slotAddrReg(const Home& home);

    // =========================================================================
    // Temporary Tracking
    // =========================================================================
    // Temporaries are intermediate values from expressions that need cleanup
    // at statement end (e.g., array returned from function, then indexed).
    // Variables are tracked separately in scopes_ and handled by DE.

    struct PendingTemporary {
        VReg reg;
        TypeInfo::ConstPointer type;
        const Node* maker;   // the expression that made it; kept for the borrow frame audit only
    };
    std::vector<PendingTemporary> pendingTemporaries_;

    // Track a register as holding a temporary that needs cleanup
    void trackTemporary(VReg reg, TypeInfo::ConstPointer type);
    // Track only when nothing else owns the value: a >8-byte temp is already
    // owned by its STACK_ALLOC slot, and tracking it here too destroys it twice.
    void trackTemporaryIfUnowned(VReg reg, TypeInfo::ConstPointer type);

    // Remove a register from temporary tracking (ownership transferred to variable)
    void consumeTemporary(VReg reg);
    // consumeTemporary, answering whether `reg` WAS a pending temporary: an owned value no
    // binding had claimed yet, which the caller now takes.
    bool takeTemporary(VReg reg);
    // Takes the owned value `v` is, whichever way its producer reported it: a pending temporary
    // (an out-of-line call's register-carried result: trackTemporary, now consumed) or an owned
    // slot (an inline expansion's return). True when `v` is owned; the slot, when there is one, is
    // still the taker's to consume or move from. The one question a consumer of a fresh value
    // asks: one asking a protocol alone read the other's values as borrows (a ternary cloned an
    // inline arm).
    bool takeOwnership(const Value& v);
    // Whether `expr`'s value `v` is an owned rvalue its consumer may move from: by its kind when
    // the kind says (a call, a literal, a `#run`), else, for a ternary or a block whose ownership
    // depends on its arms, as the Value says (takeOwnership). The kind stays asked because some
    // producers own a value with neither a slot nor a pending temporary (a `#run`'s captured
    // bytes); explicit_destinations.md. A literal's field and a variant's payload ask this.
    bool producedOwned(const Node& expr, const Value& v);

    // Emit DROP for all pending temporaries (called at statement end)
    // Destroy pending temporaries created at or after `fromIndex`. The index is
    // a watermark taken when the statement began: statements NEST inside
    // expressions (a backtick interpolation is a block expression), so an inner
    // statement must not destroy an enclosing expression's live temporaries.
    // `frame`: the statement whose end (or return) destroys them, for the borrow frame audit.
    void dropTemporaries(size_t fromIndex, const Node& frame);
    // The DROPs alone, the temporaries kept pending: a condition emits them on two paths.
    void emitTemporaryDrops(size_t fromIndex, const Node* frame);
    void scopeTemporaries(size_t fromIndex);   // moves them into the enclosing scope's slots
    const Node* innermostGenExpr() const;   // the expression being generated (genNodes_), or null
    const Node* pendingMakerOf(VReg reg) const;
    void rehomedTemporary(size_t recordsBefore, const Node* maker);

    // =========================================================================
    // Loop Context (for break/continue)
    // =========================================================================

    struct LoopContext {
        BasicBlock* breakTarget = nullptr;     // Jump target for 'break'
        BasicBlock* continueTarget = nullptr;  // Jump target for 'continue'
        size_t scopeDepth = 0;                 // Scope depth at loop entry (for break/continue)
        // A loop's CONDITION or INCREMENT clause rather than its body: per-iteration
        // for hotness, but NOT a break/continue target. `currentLoop()` skips these,
        // so break/continue keep resolving to the innermost real loop, while
        // everything asking "does this run per iteration"
        // (canExpandInline) counts them.
        //
        // Marking the entry rather than adding a parallel depth counter is
        // deliberate: `loopStack_` is already saved, restored and cleared in three
        // separate places, and a second field would have to be kept in step at all
        // three.
        //
        // A statement that always leaves its loop is the other entry that is no target: it
        // carries the depth it leaves to (`depth`), which its code runs at.
        bool notATarget = false;
        ISymbol name;   // the loop's `name:` label (empty for none): `break name;` targets it
        size_t depth = 0;   // how many loops the code under this entry runs in
    };
    std::vector<LoopContext> loopStack_;
    // How many loops the code being generated runs in: what the inliner prices a site by.
    size_t loopDepth() const;
    // The assignment an expression statement is made of, whose value nothing reads
    // (genAssignmentOp makes no value for it).
    const Node* assignValueUnused_ = nullptr;

    void pushLoop(BasicBlock* breakTarget, BasicBlock* continueTarget, size_t scopeDepth, ISymbol name);
    void popLoop();
    void pushPerIterationClause();
    void popPerIterationClause();
    // For a statement that always leaves its loop, opens the entry its code runs under and
    // answers true: the caller closes it with popNonTarget once the statement is generated.
    bool pushIfLeavesLoop(const Node& stmt);
    void popNonTarget(const char* what);
    LoopContext* currentLoop();
    // The loop a `break` / `continue` leaves: the innermost, or with a label the one named so.
    LoopContext* targetLoop(ISymbol label);

    // =========================================================================
    // Context Save/Restore (for nested function generation: lambdas, closures)
    // =========================================================================

    struct InlineContext;   // defined with the inline-expansion state below

    struct IRGen2Context {
        Function* currentFunc;
        int32_t runResultGlobalOffset;
        TypeInfo::ConstPointer runResultType;
        BasicBlock* currentBlock;
        ISymbol currentFnModule;
        bool homeSource;
        VRegMap<uint32_t> bufferElemBytes;
        std::vector<FlatMap<ISymbol, VarInfo>> scopes;
        int64_t nextScopeId;
        std::vector<int64_t> scopeIdStack;
        std::vector<BasicBlock*> scopeBeginBlock;
        FlatSet<int64_t> scopesWithOwnedSlots;
        FlatSet<int64_t> scopesWithLocals;
        std::vector<StmtTempScope> stmtTempScopes;
        int32_t stackOffset;
        FlatSet<int32_t> stackInlineOffsets;
        FlatSet<int32_t> lineSlots;
        size_t maxOutgoingArgs;
        std::vector<PendingTemporary> pendingTemporaries;
        std::vector<LoopContext> loopStack;
        ISymbol nrvoVarName;
        bool nrvoEligible;
        Dest blockNrvoDest;
        FlatMap<const TypeInfo*, std::vector<int32_t>> nrvoReturnTemps;   // frame slots
        size_t nrvoReturnDepth;
        // The address-taken set is per-FUNCTION state, seeded by
        // scanForByRefVars over that function's body, and resetFunctionState()
        // clears it. Generating a closure / coroutine / lambda body happens
        // MID-WAY through the enclosing function, so without saving it here the
        // nested body's scan overwrites the enclosing function's set and every
        // later `&x` in the enclosing body silently loses its stack home.
        FlatSet<ISymbol> varsNeedingStack;
        // Per-function for the reasons resetFunctionState() spells out (a label
        // and an inline budget must not depend on the compile order of other
        // functions), which means resetFunctionState CLEARS them -- so a body
        // generated mid-way through an enclosing function has to hand them back,
        // exactly as varsNeedingStack above does. Without this, synthesizing a
        // `#run` wrapper part-way through `__phorm_init` would restart the
        // enclosing function's inline.exit numbering and emit a duplicate label.
        int inlineCounter;
        FlatMap<const CallableInfo*, int> inlineCopies;
        int inlineGrowthSelf;
        int inlineGrowthSize;
        // The enclosing function's open inline expansions. A body generated mid-way
        // through one (a copy ctor specialized on demand inside an inlined `push`) must
        // start with none: left in place, the nested function's own `return` statements
        // would be lowered as returns from the ENCLOSING expansion, writing its result
        // register and jumping to its exit.
        std::vector<InlineContext> inlineStack;
        BorrowFrameAudit frameAudit;
    };

    IRGen2Context saveContext();
    void restoreContext(IRGen2Context&& ctx);

    // Shared callable setup helpers
    void resetFunctionState(Function* func);
    void initFunctionEntry(Function* func);
    // Start generating `func`: the full resetFunctionState, then the entry
    // block, prologue and return-pointer setup. Every function body starts here.
    void beginFunctionBody(Function* func);
    // Lifecycle-synthesizer bracket: point ir_ at `target` and run
    // beginFunctionBody for `func`, so no synthesizer open-codes a partial
    // reset that skips the GPR/XMM fills, scope stacks, or varsNeedingStack_.
    // Returns the previous ir_; the caller restores via
    // endSynthesizedFunction after finalizeFunction.
    IR* beginSynthesizedFunction(Function* func, IR& target);
    void endSynthesizedFunction(IR* savedIr, IRGen2Context&& savedCtx);
    // Value-returning synthesizer tail: sret (>8B -- fill through the
    // hidden return pointer, return it in RAX) vs by-value (<=8B --
    // fill a stack temp, load its bytes into the return register).
    // Only the fill differs between the lifecycle copy/move ctors.
    void emitSretOrValueReturn(TypeInfo::ConstPointer type,
                               const std::function<void(VReg dest)>& emitBody);
    // Shared `while (elem !=@ end) { body; advance }` CFG for the two
    // pointer-foreach forms (buffer foreach + container pointer-
    // iterator foreach). Callers set up elemReg/endReg and declare the loop
    // variables (the index, if any, via declareLoopIndex; `indexName` is empty
    // when there is none); this emits the loop including shouldRotateLoop
    // branching, preemption check, and pushLoop/popLoop. Leaves currentBlock_
    // at the loop's end block.
    void emitPointerForeachLoop(VReg elemReg, VReg endReg, ISymbol indexName,
                                size_t elemSize, const Node& body, ISymbol loopName);
    // The variables of a pointer for-each: the element, bound to the cursor `elemReg`
    // (its own pointer value; the elements are the source's), and the `, i` counter if
    // any. Returns the counter's name, empty when there is none.
    ISymbol declarePointerForeachVars(const ForEachStmtData& forEach, VReg elemReg,
                                      TypeInfo::ConstPointer elemPtrType);
    // A for-each's `, i` counter: a size_t local set to 0 ONCE, before the loop,
    // homed like any local (a slot when the body takes its address). Incremented
    // through the storage operations, so the increment reaches whichever home it has.
    void declareLoopIndex(ISymbol name);
    void emitLoopIndexIncrement(ISymbol name);
    // Shared CFG skeleton for the four condition loops: while / C-style for /
    // range-for / do-while. Each caller sets up its own loop variables + scope
    // and supplies the parts that differ as callbacks; emitLoop lays down the
    // block structure -- shouldRotateLoop branching, the preheader/LICM edge,
    // the header preemption check, and pushLoop/popLoop -- and leaves
    // currentBlock_ at the loop's exit. Structural rotation lives here (the
    // CFG-side rotation is placement-only).
    struct LoopEmitPlan {
        const char* labelPrefix = nullptr;   // "while" / "for" / "rangefor" / "do"
        ISymbol loopName;                    // the source `name:` label, for `break name;`
        const Node* body = nullptr;
        // The source condition, which opens the per-iteration condition scope (the borrow
        // frame audit names the scope by it). Null for a synthesized one (range-for).
        const Node* condition = nullptr;
        bool rotate = false;         // shouldRotateLoop(*body)
        bool bodyFirst = false;      // do-while: body runs once before the bottom test
        bool dedicatedExit = false;  // while: append <prefix>.after in the rotated path (LoopSimplify)
        // Exit test: emit the compare + Jcc that jumps to `exit` when the loop is
        // DONE. Null = no exit test (an infinite loop, e.g. for(;;)).
        std::function<void(BasicBlock* exit)> emitExitTest;
        // Continue test: the inverse -- compare + Jcc that jumps to `body` when
        // the loop CONTINUES. Drives the rotated latch and the do-while bottom
        // test. Null = unconditional back-edge (infinite loop).
        std::function<void(BasicBlock* body)> emitContinueTest;
        // Increment. Null = no advance block (while / do-while), so `continue`
        // targets the cond/latch directly. A non-null callback that emits
        // nothing still creates the (empty) advance block -- matches for(;;).
        std::function<void()> emitAdvance;
    };
    void emitLoop(const LoopEmitPlan& plan);
    // A condition's own scope (a loop's, an if's), opened by `condition` for the borrow frame
    // audit (null for a synthesized one).
    int64_t openCondScope(const Node* condition);
    // A condition is a full expression with two exits: `test` emits it,
    // jumping to the block it is handed on one outcome and falling through on the other, and
    // what it leaves pending -- and, given one, the owned slots of `condScope` -- is dropped
    // once on each exit: before the fall-through goes on, and in a pad block on the way to
    // `jumpTo`. With nothing to drop the jump goes to `jumpTo` directly and the pad is
    // removed. Records the jump edge itself. Answers whether `condScope` owned anything (its
    // SCOPE_ENDs are then emitted; the caller leaves it without another).
    bool emitConditionExits(const std::function<void(BasicBlock*)>& test, BasicBlock* jumpTo,
                            const Node* condition, int64_t condScope);
    // Every branch to `from` (in `searchFrom` and the blocks created from index `firstNew`)
    // goes to `to` instead, and the empty `from` is removed from the function.
    void retargetEmptyBlock(BasicBlock* from, BasicBlock* to, BasicBlock* searchFrom, size_t firstNew);
    void popScopeWithoutEnd();   // leave a scope whose SCOPE_ENDs are already emitted
    bool condScopeOwnsAnything(int64_t id) const;
    // Implicit function-epilogue policies. Four real shapes -- the
    // terminator set AND the scope choreography both differ per site,
    // so this is an enum, not a bool (and not three: genFunction exits
    // WITHOUT popping its scope -- its returns route scope exits
    // through genReturn -- while lambdas/closures pop-then-exit;
    // folding them would move SCOPE_END emission).
    enum class EpiloguePolicy {
        VoidIfNeeded,        // genFunction: void + unterminated (X86_RET/RETURN) -> frame exit; caller pops after
        VoidIfNeededScoped,  // lambda/closure: void + unterminated (X86_RET) -> pop body scope, frame exit
        Suspendable,         // coro/gen bodies: CORO_YIELD terminates; unterminated -> pop + frame exit (marks dead)
        ActorScopeEnd,       // actors: unterminated -> explicit SCOPE_END (drop-elab anchor) + frame exit; caller pops after
    };
    void ensureFunctionEpilogue(EpiloguePolicy policy);
    // FUNC_ADDR + __coro_create(func, env, envDrop, interp=null) -> handle reg.
    // envDropFn is the env's drop helper (genEnvDropFn), null when it has no
    // owning slot. interp=null signals JIT mode to the runtime. handleType (nullable)
    // is passed through as the call's return-type override so drop
    // elaboration tracks handle-typed creates (the coroutine literal
    // needs it; the decl wrappers pass nullptr).
    VReg emitCoroCreate(const CallableInfo* body, VReg envPtrReg, const CallableInfo* envDropFn,
                        TypeInfo::ConstPointer handleType);
    // Materialize `base + offset` into a fresh GPR: LEA for a non-zero
    // offset, plain MOV for zero. Caller frees the returned reg.
    VReg emitAddrAt(VReg base, int32_t offset);

    // How many buffer elements a lifecycle walk UNROLLS before switching to a
    // counted loop. Four keeps the small fixed buffers that dominate real code
    // (a 2- or 3-element scratch) branch-free, and stops a large one from
    // emitting its element sequence N times at every site.
    static constexpr size_t kBufferUnrollMax = 4;

    // The single element walk behind every buffer lifecycle site: the inline arms
    // in emitFieldOp / emitFieldCopy and the two synthesizeBuffer* glue bodies.
    // Owns the unroll-vs-loop policy so those four cannot disagree about it. Pass
    // NO_REG for srcBase on a one-sided walk (a teardown). See the definition.
    void emitBufferElementWalk(VReg destBase, VReg srcBase, int32_t offset,
                               TypeInfo::ConstPointer bufType,
                               const std::function<void(VReg, VReg, int32_t)>& perElement);
    // CALL a void-returning callable: the IR CALL wants an rd, so mint
    // a dummy result reg and free it immediately.
    void emitVoidCall(const CallableInfo* callable, VRegArgs args,
                      std::vector<TypeInfo::ConstPointer> argTypes,
                      int64_t scopeId);
    // Bind each env slot's variable. `writer`: a CLOSURE's body, which runs once per call: a plain
    // capture it writes (Node::writesParam) is bound to its slot, so the write persists to the
    // next call. Null where the env is bound once for the body's whole life (a coroutine, an
    // actor), whose own copy already persists.
    void emitEnvLoadVars(VReg envReg, const EnvironmentLayout& envLayout, const Node* writer);
    // Open the body of a function whose param 0 is its environment (`__env`): the
    // function context, its scope and parameters, then the captures loaded from the env
    // (`writer` as emitEnvLoadVars).
    void beginEnvBody(Function* func, const EnvironmentLayout& envLayout, const Node* writer);
    // The environment a coroutine function's or an actor's arguments travel in: one slot per
    // parameter of fnType, in order, laid out by type alone (so a spawn site, which has no
    // parameter names, builds the layout its body binds; pass placeholder names there).
    // Arguments are moved in, so the layout has no copy ctors.
    EnvironmentLayout paramEnvLayout(const std::vector<ISymbol>& paramNames,
                                     TypeInfo::ConstPointer fnType);
    VReg emitEnvAllocStore(const EnvironmentLayout& envLayout,
                           const VRegArgs& valueRegs);

    // Lambda counter for unique names
    int lambdaCounter_ = 0;

    // Closure counter for unique names
    int closureCounter_ = 0;
    int monitorThunkCounter_ = 0;
    int spawnCounter_ = 0;   // a spawn's env drop helper outside any function (literalFunctionName)

    // Compile-time evaluation (#run / #assert)
    int runBlockCounter_ = 0;
    // Set only while building the comptime freeze wrapper for a struct
    // with no user copy ctor. Makes emitFieldCopy copy POD leaf fields
    // via individual typed stores (so the provenance barrier observes
    // pointer leaves) instead of relying on a bulk memcpy from the
    // non-arena source v. No effect on normal (non-freeze) callers.
    bool emitFieldCopyFreezeMode_ = false;
    // Set by genRunExpr when a #run took the freeze path and its
    // image was appended to rodata; consumed by generateInitFunction to
    // register a FreezeThaw for the target global and skip the legacy
    // init store. Cleared per-global before genExpr.
    struct PendingFreeze {
        size_t imageOff, rootOff;
        const TypeInfo* type;
        std::vector<FreezeReloc> relocs;
    };
    std::optional<PendingFreeze> pendingFreeze_;
    // Set by generateInitFunction around genExpr of a global initializer.
    // In this context a frozen #run must NOT
    // materialise at the site: the global is filled by __phorm_thaw
    // (post-reloc, real-main entry) — materialising in __phorm_init
    // would copy from an un-relocated image AND leak (generateInitFunction
    // discards the result). genRunExpr returns a cheap dummy instead.
    bool freezeGlobalInitCtx_ = false;
    int32_t runResultGlobalOffset_ = -1;   // >= 0: genReturn stores to global instead of RAX

    TypeInfo::ConstPointer runResultType_ = nullptr;
    VReg genRunExpr(const Node& expr, int32_t& owned);
    // A `#run` of plain data (TypeRegistry::isPlainData): its value's bytes, evaluated once per
    // source site through the run cache. Empty for any other type, which genRunExpr freezes
    // or captures with its pointers.
    std::optional<std::vector<uint8_t>> plainRunBytes(const Node& expr);
    struct RunBlockResult {
        // The per-call child's image travels with it, declared first so it outlives `interp`:
        // the interpreter's data segments live in it. Null on the persistent path, like interp.
        std::unique_ptr<ProgramImage> image;
        std::unique_ptr<Interpreter> interp;
        size_t resultOffset;
        int64_t raxValue;
        // Comptime value materialization: when the freeze path
        // ran, the copy-ctor-frozen image of the result lives at
        // globalMemory + freezeResultOffset and freezeRan == true.
        // 0 / false when the legacy emitCapturedValue path is used.
        size_t freezeResultOffset = 0;
        bool   freezeRan = false;
        // The finalized image (already appended to ir_->rodata)
        // + its resolved reloc table, carried out so the global-init
        // path can register a FreezeThaw for __phorm_thaw.
        bool   freezeImaged = false;
        size_t freezeImageOff = 0;   // image base in rodata
        size_t freezeRootOff  = 0;   // value root within the image
        std::vector<FreezeReloc> freezeRelocs;
        // The comptime child interpreter ran `runInit`, which CONSTRUCTS the
        // prefix globals (any `export`/global decls preceding the #run/#graft
        // site that need construction — e.g. an `Array<int>` or a `umap`). Its
        // globalMemory is freed when `interp` is destroyed below, but the
        // phorm_alloc'd heap those constructors allocated is process-global and
        // would otherwise leak. Run `runFini` here -- after the caller has extracted the
        // result (this runs at end-of-scope, post-extraction) and just before
        // the interpreter dies. `__phorm_fini` covers exactly the prefix
        // globals (needsCleanup-gated, so e.g. a `umap` whose `Array` field
        // owns heap is reclaimed via field-recursive cleanup); the `#run`
        // result slot `__run_result_N` is added AFTER the prefix's fini was
        // generated, so it is never touched here (no double-free with the
        // freeze drop path). Out-of-line in irgen.cpp where Interpreter is
        // complete.
        ~RunBlockResult();
    };
    RunBlockResult evaluateRunBlock(const Node& body, TypeInfo::ConstPointer returnType);
    // evaluateRunBlock's phases: the `__run_N` wrapper, the freeze / freeze-drop wrappers
    // for a value that owns heap, compiling what they reach, and the bounded freeze run.
    Function* buildRunWrapper(const Node& body, TypeInfo::ConstPointer returnType, bool isSimple,
                              size_t resultOffset);
    void buildFreezeWrappers(TypeInfo::ConstPointer returnType, bool isSimple, size_t resultOffset,
                             Function*& freezeWrapper, Function*& freezeDropWrapper);
    // Returns what the evaluation reaches: the wrappers, the init / fini functions and their closure.
    FlatSet<Function*> demandCompileRunCallees(Function* wrapper, Function* freezeWrapper,
                                                          Function* freezeDropWrapper);
    // `info`'s body for a compile-time run: linked already, served from the spec store, or
    // generated from its declaration. Null when none of these has it (an import, which
    // materializeImportedFunction serves; not a function).
    Function* demandBody(const CallableInfo* info);
    void recordComptimeRan(Function* root);
    void dumpRunWrapperIr(const Function* wrapper);
    struct RunFreezeCapture {
        bool ran = false;
        bool imaged = false;
        size_t imageOff = 0;
        size_t rootOff = 0;
        std::vector<FreezeReloc> relocs;
    };
    RunFreezeCapture captureFrozenRunValue(Interpreter* interp, TypeInfo::ConstPointer returnType,
                                           size_t resultOffset, Function* freezeWrapper,
                                           Function* freezeDropWrapper);

    // Pass 4 companion: evaluate the side-effect-only top-level `#run { ... };`
    // form. The parser emits it as an EXPR_STMT wrapping a RUN_EXPR straight
    // into program.statements and the type checker checks it -- but the
    // top-level IRGen passes only look for GLOBAL_VAR_DECL / FUNCTION_DECL /
    // specializations / ASSERT_DIRECTIVE, so without this the statement would
    // be parsed, checked, then silently dropped.
    // Runs alongside #assert, i.e. after Pass 3 generates function bodies, so
    // the block can call anything declared in the file.
    void evaluateTopLevelRunBlocks(const Program& program);

    // Evaluate every top-level `#assert` as `#run { return <cond>; }`, so it
    // runs through the one comptime executor (import closure, return points,
    // fini) instead of a private interpreter setup. Same two callers.
    void evaluateAssertDirectives(const Program& program);

    // Compile-time destructor zero-safety validation. At the end
    // of generate(), iterate ValidationRegistry's queue, synthesize one
    // `{ {T1 _v;} {T2 _v;} … }` block, and evaluate it via the comptime
    // interpreter. If any destructor isn't zero-safe, the compile crashes.
    void flushDtorValidation();
    VReg emitCapturedValue(TypeInfo::ConstPointer type, const void* valuePtr);
    // Materialise a frozen #run value at its use site
    // (locals / cached hits) by copy-constructing from the relocated
    // rodata image root — the unified design (same machinery as
    // __phorm_thaw, dest = a fresh stack slot, timing = the #run site;
    // the image's relocs were applied once at startup by __phorm_thaw
    // via ir_->freezeImages). Mirrors emitCapturedValue's return
    // convention: size<=8 → value in a GPR; size>8 → stack-slot addr.
    VReg emitMaterializeFromImage(size_t imageOff, size_t rootOff,
                                  TypeInfo::ConstPointer type, int32_t& owned);
    // Pipeline every function in `target` that hasn't been pipelined yet,
    // at the given optimization level. Used by #run / #assert blocks during
    // module compilation, and (via Runtime::runPipeline) for the script's
    // own functions before execution. With `roots`, only what they reach, through calls, function
    // addresses and drops (each pipelined body's, to a fixed point), plus what pipelining
    // creates: a module-level #assert evaluates a few functions, and the rest of the module
    // belongs to its backend, which pipelines it in parallel and off the front end's path.
    void pipelineAllFunctions(IR& target, int optLevel, const FlatSet<Function*>* roots);

    // Coroutine counter for unique names
    int coroutineCounter_ = 0;

    // =========================================================================
    // Expression Code Generation
    // =========================================================================

    // Returns register holding result (GPR for int/ptr, XMM for float/double)
    // expectedType enables auto-dereference when pointer type doesn't match
    VReg genExpr(const Node& expr, TypeInfo::ConstPointer expectedType,
                 VReg destAddr);

    // genExpr with a destination: storage of `dest.type` the value may be built in (a
    // variable's home, a return slot, a ternary's result), handed to the node only when its kind
    // may build there (buildsInDestination). Built there, the result IS dest.addr; otherwise the
    // value is elsewhere and the caller copies or moves it in. `convertAddr` is genExpr's
    // destAddr, the storage a converting constructor builds in.
    VReg genExprInto(const Node& expr, TypeInfo::ConstPointer expectedType, VReg convertAddr,
                     const Dest& dest);
    // Generate without auto-dereference (for pointer operators); no destination.
    VReg genExprRaw(const Node& expr);
    // genExprRaw's dispatch on the node kind.
    VReg genExprKind(const Node& expr, const Dest& dest, int32_t& owned);

    // genExprRaw's larger cases.
    // Lift fill `fi` of a QUOTE_EXPR into a Syntax handle.
    VReg genQuoteFillLift(const Node& expr, size_t fi);
    // QUOTE_EXPR: macro template instantiation.
    VReg genQuoteExpr(const Node& expr);
    // BLOCK_EXPR: all statements, then the trailing expression's value.
    VReg genBlockExpr(const Node& expr, const Dest& dest, int32_t& owned);
    // INDEX in read context: loads through operator[]'s T* result.
    VReg genIndexRead(const Node& expr, int32_t& owned);
    // ENUM_VARIANT_EXPR: a payload-less variant as its tag type is the tag value.
    VReg genEnumVariantExpr(const Node& expr, const Dest& dest, int32_t& owned);
    // MOVE_EXPR: move(var), transferring ownership.
    VReg genMoveExpr(const Node& expr, int32_t& owned);
    // The value of the place `source`, moved to a temporary and the place left empty: a type with
    // nothing to clean up whose copy is forbidden. As a value, and as the temporary's address.
    VReg genMovePlain(const Node& source);
    VReg genMovePlainAddr(const Node& source);

    // Specific expression handlers
    VReg genLiteral(const Node& expr, TypeInfo::ConstPointer expectedType);
    // An FP constant of `type` from its bit pattern (evalPrimitiveLiteral's form).
    VReg emitFpConstBits(TypeInfo::ConstPointer type, int64_t bits);
    // A scalar constant of `type` (a number, bool or char) from the bytes of its value, low
    // `type->size` of `raw`: an FP literal's materialization, or an immediate at the type's
    // width and signedness.
    VReg emitScalarConst(TypeInfo::ConstPointer type, int64_t raw);
    VReg emitFpConst(TypeInfo::ConstPointer type, double value);
    bool foldFpLiteral(const Node& e, double& out);
    // The float bits a float may be compared with in place of double literal `e`, the answer the
    // same: widening a float is exact and keeps the order, NaN included, so `f < 1.5` need not
    // widen f.
    bool floatCompareLiteral(const Node& e, ISymbol op, bool literalLeft, int64_t& bits);
    VReg genStringLiteral(ISymbol value);
    // Construct destType from srcReg via converting constructor.
    // If destAddr == NO_REG, allocates a stack temp. Otherwise constructs in-place.
    VReg emitConvertingConstruct(CallableInfo* ctor,
                                 TypeInfo::ConstPointer destType,
                                 TypeInfo::ConstPointer srcType,
                                 VReg srcReg,
                                 VReg destAddr, int32_t& owned);
    VReg genIdentifier(const Node& expr);
    // `F(addr)` -- reserve this site's dispatch slot and emit the runtime bind.
    VReg genForeignPtrBind(const TypeInfo& fnPtrType, VReg addrReg);
    // Distinguishes one cast site from the next, so two casts to the same
    // signature get two slots rather than sharing (and clobbering) one.
    uint32_t foreignBindSites_ = 0;
    // Which shape a BINARY node lowers as. ONE source of truth: genBinaryNode
    // dispatches on it, and genBinary's chain driver uses it to decide whether a
    // node may consume a precomputed left operand. Duplicating these conditions
    // in the driver would silently double-emit a left operand the moment the two
    // copies drifted.
    enum class BinaryPath { PointerOp, LogicalAnd, LogicalOr, UserOp, Assignment, Plain };
    BinaryPath classifyBinary(const Node& expr) const;

    // genBinary is the DRIVER: a left-deep chain (a+b+c+...) is reduced
    // iteratively so it costs one frame instead of one per term. Recursing
    // genBinary -> genExprRaw -> genExpr -> genBinary costs ~1,728 bytes per term,
    // overflowing the stack at ~600 terms of ordinary source.
    //
    // Sound because `genExpr(node, expected)` is
    // `applyAutoDeref(genExprRaw(node), actual, expected, dest)`: the expected
    // type is applied AFTER the operand is generated, never during. So the
    // driver generates the child's RAW value once and each parent applies its
    // own auto-deref -- exactly what recursion would.
    VReg genBinary(const Node& expr, const Dest& dest, int32_t& owned);
    VReg genBinaryNode(const Node& expr, VReg preLhs, bool hasPreLhs);
    // The left operand for one of genBinaryNode's four operand sites: either
    // generated normally, or the driver's precomputed raw register put through
    // this site's own expected type.
    VReg lhsFromPre(const Node& expr, TypeInfo::ConstPointer expected,
                    VReg preLhs, bool hasPreLhs);
    VReg genUserDefinedBinaryOp(const Node& expr, const Dest& dest, int32_t& owned);
    VReg genAssignmentOp(const Node& expr);
    // genAssignmentOp phases; the bool ones return true when they emitted the whole assignment.
    bool genAssignAutoDeref(const Node& expr, bool isBuiltinCompound);
    bool genAssignConvertingCtor(const Node& expr, TypeInfo::ConstPointer targetType);
    bool assignRhsIsOwned(const Node& n);
    // Emit `lhs <op>= rhs` scalar arithmetic (int or float), returning the
    // result vreg and freeing the lhs/rhs inputs. Shared by the generic
    // compound-assign store path and the auto-deref-pointer compound path.
    VReg emitBuiltinCompoundArith(VReg lhs, VReg rhs, ISymbol lexeme,
                                  TypeInfo::ConstPointer targetType,
                                  const Node& rhsNode);
    // Counterpart of emitBuiltinCompoundArith for the pointer compound ops
    // (`+=@`/`-=@`): element-scaled add/sub of the pointer.
    VReg emitPointerCompoundArith(VReg lhs, VReg rhs, ISymbol lexeme,
                                  TypeInfo::ConstPointer targetType,
                                  TypeInfo::ConstPointer rhsType);
    // Emit `rd = ptr (+/-) offset * elemSize` — the scaled pointer add/sub
    // shared by genPointerOp (`+@`/`-@`) and the compound pointer path
    // (`+=@`/`-=@`). Does not free ptr/offset; the caller owns them.
    void emitScaledPointerArith(VReg rd, VReg ptr, VReg offset,
                                TypeInfo::ConstPointer offsetType,
                                size_t elemSize, bool isAdd);
    // Emit an FP comparison of lhs and rhs (`lexeme` one of < <= > >= == !=) and return
    // the Jcc taken exactly when it holds, IEEE semantics (see the definition).
    Op emitFpCompare(VReg lhs, VReg rhs, bool isDouble, ISymbol lexeme);
    VReg genFloatOp(const Node& expr, VReg lhs, VReg rhs,
                    TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType,
                    TypeInfo::ConstPointer resultType);
    VReg genIntegerOp(const Node& expr, VReg lhs, VReg rhs,
                      TypeInfo::ConstPointer cmpType, TypeInfo::ConstPointer resultType);
    // The type an integer comparison of `lhsType` and `rhsType` compares at (see the definition).
    TypeInfo::ConstPointer intCompareType(TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType);
    // The same, against the constant `imm` (see the definition).
    TypeInfo::ConstPointer intCompareTypeImm(TypeInfo::ConstPointer lhsType, TypeInfo::ConstPointer rhsType,
                                             int64_t imm);
    // `v`, an integer operand of type `from` (or a pointer to one), valid at the width of
    // `cmpType`: widened by its own signedness when narrower. Frees `v` when it widens.
    VReg widenToCompare(VReg v, TypeInfo::ConstPointer from, TypeInfo::ConstPointer cmpType);
    VReg prepareCallResult(TypeInfo::ConstPointer returnType,
                           VRegArgs& args,
                           std::vector<TypeInfo::ConstPointer>& argTypes,
                           bool& resultIsFP, const Dest& dest, int32_t& owned);
    VReg genUnary(const Node& expr, const Dest& dest, int32_t& owned);
    VReg genCall(const Node& expr, const Dest& dest, int32_t& owned);
    // genCall's lowerings. A tryGen* returns whether it claimed the call, with the
    // result in `out` (NO_REG for a void lowering).
    VReg genConstructorCall(const Node& expr, const Dest& dest, int32_t& owned);
    VReg genZeroValue(TypeInfo::ConstPointer type);
    bool tryGenIdentifierCall(const Node& expr, VReg& out, const Dest& dest, int32_t& owned);
    VReg genActorSend(const Node& expr);
    bool tryGenConstMemOp(const Node& expr);
    bool tryGenActorReceive(const Node& expr, VReg& out, int32_t& owned);
    VReg genIndexOperatorCall(const Node& expr, const Dest& dest, int32_t& owned);
    // The callee's signature, unwrapped and checked against the argument count.
    const std::vector<TypeInfo::ConstPointer>& validateCallSignature(
        const Node& expr, TypeInfo::ConstPointer& calleeType);
    void genCalleePointers(const Node& expr, bool isDirectCall, bool isClosureCall,
                           VReg& funcPtrReg, VReg& envPtrReg);
    void genCallArguments(const Node& expr, const std::vector<TypeInfo::ConstPointer>& signature,
                          VRegArgs& argRegs, std::vector<TypeInfo::ConstPointer>& argTypes);
    // A function literal's synthesized name: `<enclosing fn>_<kind>_L<line>_C<col>`, the
    // enclosing name reduced to identifier characters -- deterministic, so a spec built in one
    // IRGen and consumed in another agree on it. With no enclosing function (a global
    // initializer) it is `__<kind>_<n>` from `counter`, and stays script-local.
    std::string literalFunctionName(const char* kind, const Node& expr, int& counter);
    TypeInfo::ConstPointer foreachCursorType(TypeInfo::ConstPointer elemType, bool isConst);
    VReg emitFpArith(Op op, bool isDouble, VReg xd, VReg lhs, VReg rhs, VReg xs1, VReg xs2);
    VReg genBufferLiteral(const Node& expr, int32_t& owned);
    // The source a converting constructor `ctor` is called on, `init` as `initType`. A buffer
    // literal of number constants bound to a read-only buffer parameter (`const T<N>`: its
    // elements const) is its rodata address, as a string literal is a `char*` into rodata: the
    // callee cannot write it, so no stack temporary and no store per element. Anything else is
    // the constructor's argument, as a call passes it (genParamArgument). `*argType` is the
    // type the result has: the parameter's, or `initType` for the rodata form.
    // A literal of constant rows (constRowsImage) is data the same way. `*fromData` says which.
    // --flag trace-convert-source prints each verdict and what refused the data.
    VReg genConvertSource(const Node& init, TypeInfo::ConstPointer initType, const CallableInfo* ctor,
                          TypeInfo::ConstPointer* argType, bool* fromData);
    // A buffer literal whose elements are plain-data structs, each a call on constants of a
    // constructor or any function returning the struct (`[Rect(1, 2), Rect(3, 4)]`), as the
    // bytes of its T<N>. Each such function, `ctor` below, is compiled once and run at compile
    // time per row, so the rows themselves are never code: a table's compile time is its parse
    // and check, not a function as long as the table. Only one that can do nothing but fill its
    // result (whyNotConfined), so running it now or at startup cannot be told apart. When
    // false, `*why` names what refused it.
    bool constRowsImage(const Node& literal, std::vector<char>* image, std::string* why);
    // One value of a row at `out`, `type->size` bytes: a constant scalar or enum tag, or a
    // call on such values.
    bool constRowValue(const Node& value, TypeInfo::ConstPointer type, uint8_t* out, std::string* why);
    bool constRowScalar(const Node& value, TypeInfo::ConstPointer type, uint8_t* out);
    // `ctor` compiled for constRowValue, once per constructor (IR::constRowBuilders).
    ConstRowBuilder& constRowBuilder(CallableInfo* ctor, TypeInfo::ConstPointer type);
    // `x += 1.0` (or `-=`) in place, at `type`'s width (float or double): the step a float
    // ++/-- takes, prefix or suffix.
    void emitFpStepOne(VReg x, TypeInfo::ConstPointer type, bool increment);
    // A BUFFER_LITERAL's elements stored into the buffer of type `bufType` at `bufAddrReg`: an
    // owned temporary moved in and its slot consumed, a borrowed element of a cleanup type deep-
    // copied. The one element store for a literal temp and a declaration's initializer alike.
    void storeBufferLiteralElements(const Node& literal, TypeInfo::ConstPointer bufType,
                                    VReg bufAddrReg);
    VReg genIndex(const Node& expr, int32_t& owned);
    // `c[k]` of a const global buffer with static data and a constant k: the element as an
    // immediate (GlobalInfo::staticData). NO_REG when it is not that.
    VReg foldConstBufferRead(const Node& expr);
    // The const global buffer `array` names when its bytes are fixed at compile time
    // (GlobalInfo::staticData: a literal or a `#run` of plain data, not __phorm_init), so
    // nothing writes them; else null.
    const GlobalInfo* compileTimeConstBufferOf(const Node& array);
    // Whether a load of `g` reads memory nothing in THIS function writes, its load marked
    // FLAG_READS_CONST: a const global (every pointer to its bytes is a pointer to const), not
    // threadlocal (its lazy first-use construction writes it anywhere), outside the lifecycle
    // bodies that do write one (writesConstGlobals_).
    bool readsUnwrittenConst(const GlobalInfo& g) const;
    // The const global buffer `array` names when readsUnwrittenConst holds for it; else null.
    const GlobalInfo* unwrittenConstBufferOf(const Node& array);
    // Marks FLAG_READS_CONST on every load the current block gained from index `from` on: the
    // loads of one read of an unwritten const (an odd-sized one is several).
    void markConstReads(size_t from);
    VReg genMember(const Node& expr);
    VReg genStructLiteral(const Node& expr, const Dest& dest, int32_t& owned);
    VReg genEnumVariant(const Node& expr, const Dest& dest, int32_t& owned);
    // genEnumVariant's stores: zero the unwritten bytes, write the tag, then the payload.
    void storeEnumTagAndPayload(const Node& expr, TypeInfo::ConstPointer enumType,
                                TypeInfo::ConstPointer payloadType, int tag, VReg enumAddrReg);
    // Evaluate the variant's payload expression and store it at payloadOffset in the enum slot.
    void storeEnumPayload(const Node& payload, TypeInfo::ConstPointer payloadType,
                          size_t payloadOffset, VReg enumAddrReg);
    // Move-construct the payload into the enum slot when it is a move; false when not.
    bool tryMoveConstructEnumPayload(const Node& payload, TypeInfo::ConstPointer payloadType,
                                     size_t payloadOffset, VReg enumAddrReg);
    VReg genEnumMemberAccess(const Node& expr, TypeInfo::ConstPointer enumType, bool isPointer);
    VReg genEnumTagCheck(const NodeList& args);  // __enum_tag_check
    VReg genIncDec(const Node& expr);         // ++i, --i, i++, i--
    VReg genCastExpr(const Node& expr);       // type(value) explicit cast
    VReg genCastFloatToInt(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType);   // genCastExpr: float -> int
    VReg genCastIntToFloat(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType);   // genCastExpr: int -> float
    VReg genCastFloatToFloat(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType); // genCastExpr: float <-> double
    VReg genCastIntToInt(VReg srcReg, TypeInfo::ConstPointer srcType, TypeInfo::ConstPointer targetType);     // genCastExpr: int widening/narrowing/reinterpret
    // A narrow integer extended to 64 bits by its own width and signedness, the one widening an
    // explicit conversion and an implicit one share.
    VReg widenFromSource(VReg srcReg, TypeInfo::ConstPointer srcType);
    VReg genIfExpr(const Node& expr, const Dest& dest, int32_t& owned);  // Handles IF_EXPR (desugared ternary)
    void ifExprSynthDestSlot(IfExprRun& run, const Node& expr);   // genIfExpr: make the by-pointer result slot when the caller gave none
    void ifExprSetupMerge(IfExprRun& run, const Node& expr);      // genIfExpr: result type/register and merge strategy
    void ifExprMergeScalarBranch(IfExprRun& run, const Value& branch); // genIfExpr: merge one branch into resultReg
    void ifExprMaterializeOwnedIntoDest(IfExprRun& run, const Value& branch);   // genIfExpr: move/copy one branch into the dest slot
    void ifExprGenBranch(IfExprRun& run, const Node& branch, BasicBlock* block, BasicBlock* endBlock);   // genIfExpr: one branch plus jump to end
    VReg ifExprFinish(IfExprRun& run, BasicBlock* endBlock);      // genIfExpr: continue at end, return the value
    VReg genShortCircuit(const Node& expr, bool isAnd);  // && / ||
    VReg genLambda(const Node& expr);      // Lambda expression
    VReg genClosure(const Node& expr);     // Closure with captures
    // The value (or source address) each captured variable contributes to a new env,
    // read in the enclosing scope; one entry per layout slot, for emitEnvAllocStore.
    VRegArgs emitCaptureSources(const EnvironmentLayout& envLayout);
    // The word a NON-owning variable of `type` contributes to an env slot: a
    // register-carried value's bits, a <= 8-byte buffer's bytes, or a larger value's
    // address. peer: emitEnvLoadVars.
    VReg envValueWord(const VarInfo& info, TypeInfo::ConstPointer type);

    // Generate an env drop function (closures and coroutines alike): takes envPtr,
    // calls each slot's destructor in order. Returns its callable so callers can emit
    // a FUNC_ADDR to it. Driven directly off EnvironmentLayout::destructors.
    const CallableInfo* genEnvDropFn(const std::string& baseName, const EnvironmentLayout& envLayout);
    // A helper's FUNC_ADDR in a fresh register, or 0 for none: what closure and
    // coroutine creation hand the runtime for an env helper.
    VReg emitHelperAddr(const CallableInfo* helper);

    // Generate the per-closure env copy function: takes srcEnvPtr,
    // allocates a new env via phorm_malloc, bulk-memcpys the bytes
    // (picks up primitive slots cleanly), then overwrites each owning
    // slot with a fresh clone via its copyCtor. Returns the new env
    // pointer. Driven off EnvironmentLayout::copyCtors.
    const CallableInfo* genClosureEnvCopyFn(const std::string& baseName,
                                            const EnvironmentLayout& envLayout);

    // Synthesise a monitor thunk for a `monitor(target, closure)` call
    // site. The thunk is the bridge the runtime calls when the target
    // dies: it invokes the user's closure with
    // (ref, ExitReason, msg, msg_len) and then drops the closure. The
    // closure returns void and does its own send -- it is not a message
    // builder, so the thunk packs nothing and sends nothing. Returns the
    // thunk's callable so the caller can emit a FUNC_ADDR to it.
    // The closure's full type is taken from the resolved monitor()
    // callable's signature. The exit message crosses as a pointer and a
    // length: the compiler has no notion of a string, so wrapping is the
    // Phorm code's business.
    // The call SITE's source position, not a counter: the thunk's name has to be stable across
    // IRGen instances so its published SpecEntry and the later lookup agree.
    const CallableInfo* genMonitorThunkFn(TypeInfo::ConstPointer closureType,
                                          int callSiteLine, int callSiteColumn);
    VReg genCoroutineLiteral(const Node& expr);  // Coroutine literal
    void genYieldStmt(const Node& stmt);      // yield statement (for coroutines)
    void genAsmBlock(const Node& stmt);       // #asm directive
    // genAsmBlock's phases (irgen_stmts.cpp).
    FlatMap<uint32_t, int32_t> allocAsmLocals(const AsmBlockData& data);
    void lowerAsmConstraints(const AsmBlockData& data, AsmBlockPayload& payload,
                             std::vector<AsmPendingOutStore>& pendingOutIndexStores);
    void lowerAsmInstructions(const AsmBlockData& data,
                              const FlatMap<uint32_t, int32_t>& localOffsets,
                              int payloadIdx);
    void lowerAsmInstr(const AsmInstr& ai,
                       const FlatMap<uint32_t, int32_t>& localOffsets,
                       std::vector<ISymbol>& labelNames, AsmBlockPayload& dst);
    void emitAsmBlockMarshal(int payloadIdx,
                             const std::vector<AsmPendingOutStore>& pendingOutIndexStores);
    // A block of ONE pure register instruction emitted as that IR instruction, its pins
    // replaced by the values they marshal; false (nothing emitted) when it is not one.
    bool tryLiftSingleAsmInstruction(int payloadIdx,
                                     const std::vector<AsmPendingOutStore>& pendingOutIndexStores);

    // LValue handling for assignments
    void storeToLValue(const Node& lvalue, VReg valueReg, TypeInfo::ConstPointer type, bool valueConstructed, bool rhsMayAlias,
                       int32_t valueOwnedSlot);
    // Assign a value of a needsCleanup `type` to the named variable (local or global)
    // whose storage is at `destAddr`. Drops the old value in every case. A borrow is then
    // deep-copied straight into place and false is returned. Otherwise true: `valueReg`
    // is the OWNED value to move in (a clone for `x = x`, taken before the drop), which
    // the caller stores in its own form and whose pending owned slot it consumes.
    bool emitAssignOwning(VReg destAddr, VReg& valueReg, TypeInfo::ConstPointer type,
                          bool valueConstructed, bool rhsMayAlias);
    VReg genLValueAddr(const Node& lvalue);  // Returns register with memory address
    // Whether a member access's object designates storage genLValueAddr can address: a
    // variable, a deref, an index into storage, or a member reached through a pointer or
    // through storage. `f().inner` does not: its root is a fresh result.
    bool memberObjectNamesStorage(const Node& object);
    // The register a member access's object lives in when it is a struct VALUE that arrived
    // there: one of this function's own by-value parameters of 8 bytes or fewer, or a
    // by-value member of one, with that member's byte offset added to `offset`. NO_REG for
    // anything else, an inlined callee's parameter included (a copy SRA takes apart). Its
    // fields are read out of the register (fieldOfRegisterValue); naming it as storage
    // would spill it first.
    VReg registerValueRoot(const Node& object, size_t& offset);
    // Tell drop elaboration the value at `addr`, `source` (or what a `move()` of it names),
    // was moved into a receiver that owns it now, and return the register to pass on. A part
    // of a variable gets no mark: its owner still drops, and the receiver leaves it empty.
    VReg markMovedFrom(const Node& source, VReg addr);
    // Address of the OBJECT an lvalue denotes. For a `T&&` the value already IS the
    // referent's address; genLValueAddr would give the reference's own slot, and a
    // move would then empty the slot instead of the object.
    VReg genReferentAddr(const Node& lvalue);
    VReg genArgumentAddress(const Node& arg, TypeInfo::ConstPointer paramType);  // For by-ref args
    // genArgumentAddress, and the owned slot the address is of when it is a temporary's own (a
    // call result, a literal, a conversion) -- what a consumer that moves the argument out
    // consumes. INT32_MIN for an lvalue, a copy, or a slot the caller keeps.
    VReg genArgumentAddressOwned(const Node& arg, TypeInfo::ConstPointer paramType, int32_t& owned);
    // genArgumentAddress's default arm: a temporary argument (borrow, converting construction, or copy).
    VReg genTemporaryArgumentAddress(const Node& arg, TypeInfo::ConstPointer paramType, bool isBorrowed,
                                     int32_t& owned);
    // genTemporaryArgumentAddress's tail: evaluate the argument and home it in a temp or owned slot.
    VReg copyArgumentToTempSlot(const Node& arg, TypeInfo::ConstPointer paramType,
                                bool isBorrowed, bool argIsPointerToParam, int32_t& owned);
    // Auto-ref an argument whose parameter is `T*` while the argument is a `T`.
    // An lvalue hands over its own address; an RVALUE has none and is materialised
    // into a slot, which is what the ordinary call path already does through
    // genArgumentAddress. Shared by the out-of-line operator path and the inline
    // expansion's pre-evaluation, so neither reaches genLValueAddr directly and
    // rejects a temporary.
    VReg genAutoRefArgAddr(const Node& operand, TypeInfo::ConstPointer expected,
                           const CallableInfo* callee, size_t paramIndex);
    // THE one decision for how an argument becomes an out-of-line call's `paramType`:
    // by pointer (passByPointer -- a large POD is COPIED, a cleanup type borrowed), by
    // auto-ref, or by value. Every call-emitting path uses it: re-deriving it with
    // `needsCleanup` would pass a large POD's own storage, so the callee would write the
    // caller's.
    VReg genParamArgument(const Node& arg, TypeInfo::ConstPointer paramType,
                          const CallableInfo* callee, size_t paramIndex, bool isExternCall);

    // "Move" a size <= 8 needsCleanup value out of `arg` so the caller no
    // longer owns it. Materialises the source's address (so an identifier's
    // backing slot or an owned-temp's slot gets touched in place), loads the
    // value, then memsets the source to zero — any later drop-elab destructor
    // call on that slot sees null and no-ops. Returns the loaded VReg, ready
    // to hand to whatever takes ownership next (mailbox send, monitor entry,
    // etc.). For sizes > 8 use the heap-copy ownership transfer instead.
    //
    // Also emits CONSUME_SLOT for whichever of (identifier's bound slot,
    // owned-temp slot) applies, so drop-elab skips the cleanup at scope
    // exit (the memset is the belt; CONSUME_SLOT is the suspenders, because
    // drop-elab paths that track the alloc rather than the slot bytes still
    // need the explicit signal).
    VReg takeOwnershipSmallHandle(const Node& arg, TypeInfo::ConstPointer type);
    // `monitor` / `monitor_by_id` after the target: take the closure (`closureArg`) out of its
    // slot, resolve the watcher (__actor_self) and install `thunk` through
    // __actor_monitor_install. Returns the monitor ref; frees `handleReg`.
    VReg emitMonitorInstall(VReg handleReg, const Node& closureArg,
                            TypeInfo::ConstPointer closureType, const CallableInfo* thunk);

    // The move above for ANY owning value of <= 8 bytes, returning its BYTES: for a
    // handle that is its value; for an owning buffer (whose value is its address) it
    // is the elements, which is what a transfer through a word carries (a yield).
    VReg takeOwnedWord(const Node& arg, TypeInfo::ConstPointer type);

    // Move a value its receiver takes BY POINTER out of `arg` into a fresh heap cell and
    // return the cell's address, for a value that must outlive the sender's statement
    // (an actor mailbox, a coroutine's pending message, a spawn argument). An owning
    // source loses every caller-side owner (genConsumedArgumentAddress) and is moved by
    // emitMoveValue; a non-owning one is copied. The receiver owns the cell.
    VReg moveIntoHeapCell(const Node& arg, TypeInfo::ConstPointer type);
    // A message sent (to an actor or a coroutine) as the runtime carries it: its word, which the
    // receiver's takeReceivedWord takes back, and how the runtime drops it if nobody receives it.
    // Over 8 bytes it is moved into a heap cell (`boxed`); an owning value of 8 bytes or less
    // moves as its bytes; a buffer of 8 bytes or less travels as its bytes; a float as its bits.
    struct SentMessage {
        VReg word;
        VReg dropFn;    // the type's destructor, 0 when it needs no cleanup
        VReg boxed;     // 1 when `word` is a heap cell
    };
    SentMessage genSentMessage(const Node& arg, TypeInfo::ConstPointer type, const char* use);
    // The function the RUNTIME runs to drop a value of `type` it holds (a pending
    // coroutine message, an actor's argument cell): the type's destructor, or none
    // when the type needs no cleanup (null). `use` names the operation in the error.
    const CallableInfo* runtimeDropFn(TypeInfo::ConstPointer type, const char* use);
    // The address of an OWNING argument's storage with every caller-side owner retired
    // (a named local's slot, a temporary's owned slot and tracked register). Whoever
    // receives it MUST move the value out -- the caller drops nothing afterwards. Up to
    // 8 bytes the value is parked in a fresh untracked slot; over 8, the receiver moves
    // straight out of the caller's storage.
    VReg genConsumedArgumentAddress(const Node& arg, TypeInfo::ConstPointer type);
    // The receiving half: move the value out of heap cell `cell` into an owned slot
    // (`owned` reports it, as for a call's result), free the cell, and return the slot's
    // address.
    VReg takeHeapCell(VReg cell, TypeInfo::ConstPointer type, int32_t& owned);
    // Move the value out of heap cell `cell` into the memory at `dst` and free the cell.
    void emitEmptyHeapCellInto(VReg dst, VReg cell, TypeInfo::ConstPointer type);
    // Home an address-carried value that arrived as its BYTES in a register (a small
    // buffer returned in RAX, or received in a word) in an owned slot, and return the
    // slot's address.
    VReg homeBytesInOwnedSlot(VReg bytes, TypeInfo::ConstPointer type, int32_t& owned);
    // A received message word (coroutine recv, actor receive) as an OWNED result of
    // `type`, in the shape a call's result has: floating point moved to an XMM, a
    // small buffer homed from its bytes, a heap cell taken, a register owner tracked.
    VReg takeReceivedWord(VReg word, TypeInfo::ConstPointer type, int32_t& owned);
    // The timed actor receive's destination: move received word `word` into `*dst`,
    // which already holds a live value of `type` (dropped first).
    void storeReceivedWord(VReg dst, VReg word, TypeInfo::ConstPointer type);

    // Pointer operators (+@, -@, ==@, etc.) - no auto-deref
    VReg genPointerOp(const Node& expr);

    // =========================================================================
    // Statement Code Generation
    // =========================================================================

    void genStmt(const Node& stmt);
    // genStmt for `stmts[i]`, first noting a declaration fieldwiseInitialized finds.
    void genStmtInList(const NodeList& stmts, size_t i);
    bool fieldwiseInitialized(const NodeList& stmts, size_t i) const;
    void genBlock(const Node& block);
    void genVarDecl(const Node& decl);
    // genVarDecl's storage kinds (irgen_stmts.cpp): each places the variable, runs its
    // initializer or zero fill, and returns where it lives.
    Home genFloatVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type);
    Home genStructVarDecl(const Node& decl, TypeInfo::ConstPointer type);
    CallableInfo* structInitCtor(const VarDeclData& varDecl, TypeInfo::ConstPointer initType,
                                 TypeInfo::ConstPointer type);
    // `init` is a constructor call that builds `type` itself (`Foo f = Foo(a)`), not one whose
    // value a converting constructor then takes (`Tag t = string("x")` builds a string).
    bool constructsType(const Node& init, TypeInfo::ConstPointer type) const;
    void genStructCtorInit(const VarDeclData& varDecl, const Home& home, CallableInfo* convertCtor,
                           TypeInfo::ConstPointer initType, TypeInfo::ConstPointer type);
    // A call whose result is `type` itself, returned through the hidden pointer, so the
    // callee can build it in a caller-chosen slot (the struct and enum local paths).
    bool callReturnsTypeByAddress(const Node& init, TypeInfo::ConstPointer type);
    // A local's home as its initializer's destination. `ownedDestSlot`: the address register
    // the caller frees if the initializer did not build there.
    void homeDestForInit(const VarDeclData& varDecl, const Home& home, Dest& dest, VReg& ownedDestSlot);
    void genStructValueInit(const VarDeclData& varDecl, const Home& home,
                            TypeInfo::ConstPointer initType, TypeInfo::ConstPointer type);
    Home genBufferVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type);
    Home genEnumVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type);
    Home genScalarVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type);
    // An initializer's owned slot (its Value's), settled: consumed when its bytes MOVED into
    // their new home, so drop elaboration does not drop them twice, and left to its own drop
    // when they were copied.
    void settleOwnedSlot(int32_t slot, bool moved);
    void genIf(const Node& stmt);
    void genWhile(const Node& stmt);
    void genFor(const Node& stmt);
    void genCStyleFor(const Node& stmt);
    void genRangeFor(const Node& stmt);
    void genBufferForEach(const Node& stmt);
    void genCoroutineForEach(const Node& stmt);
    void genContainerFor(const Node& stmt);
    // genContainerFor's two iteration kinds.
    void genPointerIteratorFor(const ForEachStmtData& forEach, TypeInfo::ConstPointer sourceType,
                               TypeInfo::ConstPointer iterType);
    void genStructIteratorFor(const ForEachStmtData& forEach, TypeInfo::ConstPointer sourceType,
                              TypeInfo::ConstPointer iterType);
    void genDoWhile(const Node& stmt);
    void genSwitchStmt(const Node& stmt);
    void genReturn(const Node& stmt);
    // genReturn's phases, in the order it runs them.
    // A return inside an inline expansion: leaves the expansion, not the caller.
    void genInlineReturn(const Node& stmt);
    // A returned value into the result register / slot of the expansion inlineStack_[ctxIndex],
    // which then owns it: an inline `return` (the innermost expansion) and a `#return` whose
    // caller is itself inlined (the one outside the #inline op's).
    void genInlineReturnValue(const ReturnStmtData& retStmt, size_t ctxIndex);
    // Whether the NRVO local `name` of the code a `#return` leaves is declared, in scope, and
    // homed at `slot` (the slot that `#return` writes), seen from that code's scopes
    // (`scopeCount`, the #inline body's caller's): a `#return` comes from an #inline body, so
    // the NRVO analysis (singleReturnedLocal) never saw it, and its value would overwrite the
    // local undropped.
    bool liveNrvoLocalAt(ISymbol name, VReg slot, size_t scopeCount);
    // A `#return`'s value built in a temporary, then moved into `slot`, the live NRVO local of
    // type `type` there destroyed in between (the value may read it). One temporary of a type
    // per nesting of such builds in the function, so many `#return`s share it.
    void genOverNrvoLocal(const ReturnStmtData& retStmt, VReg slot, TypeInfo::ConstPointer type);
    FlatMap<const TypeInfo*, std::vector<int32_t>> nrvoReturnTemps_;   // per function
    size_t nrvoReturnDepth_ = 0;
    // The size <= 8 value case of genInlineReturnValue: register copy plus ownership transfer.
    void genInlineReturnSmall(const ReturnStmtData& retStmt, size_t ctxIndex,
                              TypeInfo::ConstPointer retType, VReg valueReg, int32_t valueOwned);
    // A return inside a #run body: stores the result to the run-result global.
    void genRunResultReturn(const Node& stmt);
    // Evaluates the return expression (direct-to-return-slot when safe); a NO_REG Value if none.
    Value genReturnValue(const ReturnStmtData& retStmt, bool& isXmm);
    // The real function's return slot when a returned value may be built straight into it (the
    // slot given to it as its destination), else NO_REG: the rule genReturnValue and
    // genCallerReturn (`#return`) share.
    VReg directReturnDest();
    // Moves the value to the hidden return slot / RAX, drops temporaries, exits scopes and the frame.
    void genReturnEpilogue(const Node& stmt, const Value& value, bool isXmm);
    // A >8-byte return value at `src` goes to `dst`, which becomes its own owner: its bytes
    // copied (or, where a move constructor takes it, built by that from `src`). A BORROWED
    // source (a global, a borrowed param, a field returnMovesFrom refuses, an element, `*p`,
    // a pointer read through: returnsThroughPointer) is deep-copied and left alone; anything
    // else is MOVED (source fields zeroed, its slot consumed; a field zeroed whole). Shared
    // by `return` inline and out of line, and `#return`. `srcOwned` is the returned value's
    // owned slot (its Value's), consumed when the value is moved.
    void transferReturnValue(const Node* value, VReg dst, VReg src,
                             TypeInfo::ConstPointer retType, int32_t srcOwned);
    // The home slot of `value` when it names a local that owns its storage -- the slot a
    // return that MOVES the local out consumes, so its scope-exit drop (and a user
    // destructor) does not run on the moved-from bytes -- else kNoStackSlot.
    int32_t ownedHomeSlot(const Node& value);
    // Whether a return of `value` (a variable or a field of one) may MOVE out of the storage
    // it names instead of copying it: the variable is Own::Owned or Own::Expiring, not const,
    // not a global; no field on the way is reached through a pointer; and no enclosing type
    // has a user destructor to see the emptied field.
    bool returnMovesFrom(const Node& value);
    // Whether `value` is a pointer the return auto-dereferences into the non-pointer
    // `retType` (`return p;` of a `T*`, `return get(m, k);`): the value is the pointee, which
    // the body does not own, so it is copied whatever the pointer expression's shape.
    bool returnsThroughPointer(const Node& value, TypeInfo::ConstPointer retType);
    // A deep copy of a register-carried value through its type's copy constructor; the
    // register now holding the copy (`valueReg` unchanged for a type with none).
    VReg cloneRegisterValue(VReg valueReg, TypeInfo::ConstPointer type);
    // `dst` holds a bitwise copy of the value at `src`: make it a MOVE. Through the type's
    // move constructor when it has one (rebuilt into `dst` from `src`, which it empties),
    // else by zeroing `src`, so its own drop is a null-drop.
    void emitMoveOutOf(VReg dst, VReg src, TypeInfo::ConstPointer type);
    // A register-carried value about to be returned, read from the storage at `srcAddr`:
    // MOVE it out (emitMoveOutOf, through a frame slot for the move constructor's
    // destination); the register now holding it.
    VReg moveRegisterValueOutOf(VReg valueReg, VReg srcAddr, TypeInfo::ConstPointer type);
    void genExprStmt(const Node& stmt);

    // Conditional branch optimization: emit CMP + Jcc directly for simple comparisons
    // instead of materializing bool with SETcc then testing with CMP_RI + JE.
    // genCondBranch jumps to `target` when the condition is FALSE (branchWhenTrue false: the
    // classic if/loop-exit shape) or TRUE (the rotated-loop back-edge), and falls
    // through otherwise. The primitive fast path, tryGenPrimitiveCondBranch, selects the
    // matching Jcc sense.
    void genCondBranch(const Node& cond, BasicBlock* target, bool branchWhenTrue);
    bool tryGenPrimitiveCondBranch(const Node& cond, BasicBlock* target,
                                   bool branchWhenTrue);
    // Branch-context short-circuit lowering for && / || / ! : recursively
    // decomposes into direct Jccs and short-circuit join blocks, so an
    // `if (a && b)` doesn't materialize a boolean phi-of-constants that
    // gets immediately tested.
    bool tryGenLogicalCondBranch(const Node& cond, BasicBlock* target,
                                 bool branchWhenTrue);
    void genPrimitiveCondBranch(const Node& cond, TypeInfo::ConstPointer lhsType,
                                 ISymbol lexeme, BasicBlock* target,
                                 bool branchWhenTrue);

    // =========================================================================
    // Inline Expansion (#inline functions/operators)
    // =========================================================================

    struct InlineContext {
        VReg resultReg;                  // Where to store return value (NO_REG for void)
        BasicBlock* exitBlock;           // Jump target for return statements
        bool isXmmResult;                // Result in XMM register
        // For recursion detection. The CALLABLE, not its mangled name: a
        // mangled name is not unique across modules, because it is built from
        // the function name and its parameters' UNQUALIFIED type names. Two
        // modules that each define a `State` and export a same-named one-liner
        // over it -- `stack.set_axis(State*, u8)` and `pstack.set_axis(State*,
        // u8)` -- mangle identically, so comparing names would report a forward
        // to the other module's function as infinite recursion. A CallableInfo
        // is one per function, so pointer identity is exactly the question.
        const CallableInfo* callable;
        size_t scopeDepth;               // scopeIdStack_.size() at entry (for partial scope exit)
        size_t callerScopeCount = 0;     // scopes_.size() at entry: below it, the caller's scopes
        size_t callerLoopDepth = 0;      // loopDepth() at entry: where the body's `return` lands
        TypeInfo::ConstPointer callerReturnType;  // For #return_type resolution
        TypeInfo::ConstPointer returnType;        // Inline function's own return type
        int32_t inlineReturnSlot = INT32_MIN;     // FP-relative offset of the return slot
                                                  // when allocated via allocOwnedSlot
                                                  // (for caller CONSUME_SLOT)
        bool inlineReturnSlotPopulated = false;   // True once a genReturn stored the
                                                  // inline return value into the slot.
                                                  // If still false at inline exit, the
                                                  // slot was allocated but no return
                                                  // path populated it — emit
                                                  // CONSUME_SLOT to clear the orphan
                                                  // STACK_ALLOC marker so drop-elab
                                                  // doesn't run the destructor on
                                                  // uninitialized stack bytes.
        // The callee's single-returned local, when it has one -- the inline half of
        // NRVO. `aliasNrvoOrAllocStack` homes that local AT `resultReg` so the
        // inlined `return` copies nothing. Empty when the body returns an
        // expression, different locals, a parameter or a global.
        ISymbol nrvoVarName;
        // The enclosing block expression's NRVO name, cleared for the body and restored at
        // the pop: NRVO names are matched BY NAME, and the inlined body's locals are not
        // the block's however they are spelled.
        ISymbol savedBlockNrvoName;
        // The caller's argument nodes, by the callee's parameter names (null for an expansion
        // given evaluated arguments only): what a parameter stands for at a site inside the body.
        const std::vector<ISymbol>* paramNames = nullptr;
        const std::vector<const Node*>* argNodes = nullptr;
    };
    std::vector<InlineContext> inlineStack_;
    int inlineCounter_ = 0;
    // Copies of each self-recursive callable emitted into the function being
    // generated. This is the SIZE meter, and it counts COPIES rather than stack
    // depth: a two-self-call body emits two copies per level
    // and the count runs away on its own, which is exactly the discrimination a
    // depth constant cannot make. Cleared per top-level function.
    FlatMap<const CallableInfo*, int> inlineCopies_;
    // gcc's caller_growth_limits for the function being generated: its own size before any
    // expansion (CallableInfo::selfCost, -1 for a body with none, which the limit then cannot
    // apply to) and its size so far, every expansion into it -- nested ones included -- added.
    int inlineGrowthSelf_ = -1;
    int inlineGrowthSize_ = 0;
    // Callables expanded on the called-once shrink (inlineExpansionShrinks) in this module.
    // The shrink is priced on their out-of-line body going away; dropCalledOnceBodies makes
    // that true once the module's IR is complete.
    std::vector<const CallableInfo*> calledOnceExpanded_;
    void dropCalledOnceBodies(const Program& program);
    // Would expanding `callable` here take the function past gcc's large-function growth
    // limit? `why` names the numbers when it would. An expansion no bigger than the call it
    // replaces (`callsiteCost`, the price's unit) never would.
    bool inlineGrowthExceeded(const CallableInfo* callable, int callsiteCost, size_t loopDepth,
                              std::string& why) const;
    // An actor's or coroutine's body starts its growth tally from its own size (the
    // declaration's, set by the checker), as genFunction's does.
    void startSuspendableGrowthTally(ISymbol name, int selfCost);

    // One inline-expansion argument, resolved to how the callee param binds:
    // an alias of a caller variable/global (no copy) or a pre-evaluated value
    // register. Built from arg Nodes (genInlineExpansion) or from already-
    // materialized registers (genInlineExpansionRegs); consumed by genInlineBody.
    struct InlinePreEvalArg {
        enum Kind { ALIAS_VAR, ALIAS_GLOBAL, EVALUATED };
        Kind kind = EVALUATED;
        std::optional<VarInfo> varInfo;  // For ALIAS_VAR
        GlobalInfo* globalInfo = nullptr; // For ALIAS_GLOBAL
        VReg reg = NO_REG;               // For EVALUATED
        bool borrowedLValue = false;     // EVALUATED reg holds a borrowed lvalue ADDRESS
        bool expiring = false;           // ... of a TEMPORARY (Own::Expiring)
    };

    // A pre-materialized argument for reg-based inline expansion: a value
    // already in a VReg plus whether that reg is a borrowed address (by-ptr
    // param). Used by emitCallOrInline for compiler-synthesized call sites
    // (container-for begin/end/neq/accessors) that hold VRegs, not arg Nodes.
    struct InlineRegArg {
        VReg reg;
        TypeInfo::ConstPointer type;
        bool borrowedAddr;
        bool addrOfLocal;   // the reg holds a LOCAL's address: SRA can take it apart once inline
    };

    VReg genInlineExpansion(const CallableInfo* callable,
                            const std::vector<const Node*>& argNodes, const Dest& dest, int32_t& owned);
    // Reg-arg inline expansion: bind callee params to already-materialized
    // registers (via EVALUATED preEvalArgs) and expand the body — the same
    // ownership/drop machinery as the Node-arg path, just a different arg source.
    VReg genInlineExpansionRegs(const CallableInfo* callable,
                                const std::vector<InlineRegArg>& regArgs, const Dest& dest, int32_t& owned);
    // Emit a call that respects inlining: if the callable is inlinable, expand
    // it inline (reg args); otherwise emit a plain CALL. structRetSlot is the
    // hidden-return-pointer VReg for size>8 struct returns (NO_REG for scalar).
    // The single chokepoint for compiler-synthesized calls to inlinable callees.
    VReg emitCallOrInline(const CallableInfo* callable,
                          const std::vector<InlineRegArg>& srcArgs,
                          VReg dstReg, VReg structRetSlot,
                          bool resultIsFP, int64_t scopeId);
    // Emit a struct-iterator accessor call (key/value/elem) over the iterator
    // at iterOffset, inlining when inlinable. Allocates the result reg (or a
    // hidden-return slot for size>8 returns) mirroring prepareCallResult, and
    // returns the result reg (an address for size>8 returns). Used by the
    // container-for struct-iteration branch.
    VReg emitIterAccessor(const CallableInfo* accessor, int32_t iterOffset,
                          TypeInfo::ConstPointer iterType,
                          TypeInfo::ConstPointer retType);
    // Shared inline-expansion prologue (recursion guard, clear caller's pending
    // owned slot, allocate result reg/slot) and body-gen (context, param bind,
    // body, exit). Split at the arg-source boundary so Node-arg and reg-arg
    // entries share identical result/ownership/drop handling.
    void beginInlineExpansion(const CallableInfo* callable, const Dest& dest, VReg& resultReg,
                              bool& isXmmResult, int32_t& inlineReturnSlot);

    // How many expansions of `callable` are already open on the inline stack --
    // i.e. the current self-recursion depth.
    int inlineDepthOf(const CallableInfo* callable) const;

    // THE one place that decides whether a call site expands inline. Every
    // decision site consults this rather than testing `isInline && declAst`
    // itself, so the recursion budget cannot be enforced at four sites and
    // missed at the fifth.
    //
    // Returning false at the budget boundary is not an error: it is how the
    // residual call gcc keeps gets emitted. An EXPLICIT `#inline` is different
    // -- a directive asking for something impossible stays a hard error, thrown
    // in beginInlineExpansion.
    // What a site's arguments are, for its price. addrOfLocal[i]: argument i is a local's address
    // (see argIsAddrOfLocal), which the price credits as gcc's SRA candidate. constant[i]: it is
    // a compile-time constant there (siteArgConstant), the fast-path limit's second hint
    // (InlineCostUnits::outsideLoopSmallGrowthLimit). A site that holds only registers knows
    // neither: `unknown`.
    struct InlineSiteArgs {
        std::vector<bool> addrOfLocal;
        std::vector<bool> constant;
        static InlineSiteArgs unknown(size_t n);
        bool anyConstant() const;
    };
    bool canExpandInline(const CallableInfo* callable, const InlineSiteArgs& site) const;
    // The same decision for a site at `loopDepth`, which need not be where IRGen is now: a drop
    // template is priced for the loop sites its DROPs will have.
    bool canExpandInlineAtDepth(const CallableInfo* callable, const InlineSiteArgs& site,
                                size_t loopDepth) const;
    bool canExpandInlineImpl(const CallableInfo* callable, const InlineSiteArgs& site,
                             size_t loopDepth) const;
    // Whether the function being generated matches `--flag inline-trace-fn`: its inline
    // decisions then print their reasons as PHORM_INLINE_DEBUG would, for it alone.
    bool inlineTracedHere() const;
    // The self-call in `return expr` that tail recursion elimination will turn into a loop,
    // which self-inlining therefore leaves as a call; nullptr when there is none to leave.
    const Node* treTailSelfCall(const Node& expr) const;
    // Set while genReturn generates the function's own return value.
    const Node* treTailSelfCall_ = nullptr;
    // The function genFunction is generating a body for, and its parameter names.
    const CallableInfo* selfCallable_ = nullptr;
    const std::vector<ISymbol>* selfParams_ = nullptr;
    // Is `arg`, bound to a parameter of `paramType`, the address of a local of the function
    // being generated: `&x`, an auto-ref'd `x`, or a by-address aggregate `x`?
    bool argIsAddrOfLocal(const Node& arg, TypeInfo::ConstPointer paramType) const;
    InlineSiteArgs siteArgsOf(const CallableInfo* callable, const std::vector<const Node*>& args);
    // Expanding this callable deletes its out-of-line body (the called-once shrink).
    bool inlineExpansionShrinks(const CallableInfo* callable) const;
    // The callable whose body holds the call being decided (the innermost expansion, else the
    // function being generated): the called-once shrink asks whether that body is expanded elsewhere.
    const CallableInfo* enclosingBodyCallable() const;
    // An argument that is a compile-time constant at its site, through enclosing expansions'
    // parameters (the `[site-const]` trace).
    bool siteArgConstant(const Node& arg, size_t level);
    void countDuplicatedCallSites(const Node& node);

    // Bisection state for `inline-hot-max` (see the flag). Keyed on the CALLER so the
    // count is deterministic under parallel compile: IRGen walks one function's callsites
    // in order, while the order functions are compiled in is not fixed. Mutable because
    // canExpandInline is a predicate.
    mutable const void* hotExpandFn_ = nullptr;
    mutable int hotExpandCount_ = 0;

    VReg genInlineBody(const CallableInfo* callable,
                       std::vector<InlinePreEvalArg>& preEvalArgs,
                       const std::vector<const Node*>* argNodes,
                       VReg resultReg, bool isXmmResult, int32_t inlineReturnSlot, int32_t& owned);
    // Generate an inline expansion's aliased ARGUMENT (an identifier) as the CALLER sees it:
    // only the caller's `callerScopeCount` scopes visible and its module restored. The
    // parameter-binding loop runs inside the callee's scope after earlier parameters are
    // declared, so resolving the argument there would let `operator + (string a, string b)`
    // bind its `b` to its own `a` when the caller's variable was also named `a`. `asAddress`
    // selects genLValueAddr over genExpr.
    VReg genInlineArgAsCaller(const Node& arg, size_t callerScopeCount, std::optional<ISymbol> callerModule,
                              bool asAddress);
    // genInlineBody's phases. A site is one parameter being bound: its declaration, index
    // and type, and the caller context its aliased argument resolves in.
    struct InlineParamSite;
    VReg inlineArgAsCaller(const InlineParamSite& site, bool asAddress);
    void bindInlineAliasVar(const InlineParamSite& site, const InlinePreEvalArg& pea);
    void bindInlineAliasByValue(const InlineParamSite& site, const VarInfo& callerVar);
    void isolateWrittenAliasParam(const InlineParamSite& site, VarInfo& vi);
    void bindInlineAliasGlobal(const InlineParamSite& site, const InlinePreEvalArg& pea);
    void bindInlineEvaluated(const InlineParamSite& site, const InlinePreEvalArg& pea,
                             const FlatSet<ISymbol>& bodyByRef);
    // Close the body into its exit block, pop the inline context, settle the return slot.
    // Returns the inline result's owned slot when a return populated it, else INT32_MIN.
    int32_t endInlineBody(const CallableInfo* callable, BasicBlock* exitBlock, std::optional<ISymbol> callerModule);
    void genCallerReturn(const Node& stmt);  // #return — returns from the real caller
    // A buffer returned in a register (no sret slot) RETURNS ITS CONTENTS, like an 8-byte
    // struct, but genExpr hands back its ADDRESS -- a slot in the returning frame, dead
    // once it returns. Loads the contents for a buffer return type; any other type is
    // returned unchanged. finishCall re-homes the value in the caller.
    VReg loadReturnedBufferContents(VReg valueReg, TypeInfo::ConstPointer retType);
    // A value returned in a register leaves this function's scope, whose exit would
    // drop its source: hand ownership to the caller -- consume the local's or the owned
    // temp's slot, or deep-copy a borrowed / field source. Shared by `return` and
    // `#return`; returns the register now holding the value.
    VReg transferRegisterReturn(const Node& retExpr, VReg valueReg,
                                TypeInfo::ConstPointer retType, int32_t valueOwned);

    // =========================================================================
    // Function Code Generation
    // =========================================================================

    void genFunction(const Node& decl, ISymbol module);
    // inline-drops: expand each inline-eligible destructor this function's drops will call into
    // a detached Function::DropTemplate for expandDropsToCalls to splice.
    void genDropTemplates();
    void genCoroutineFunctionDecl(const Node& decl);
    // Shared body/wrapper generation for the two suspendable decl
    // kinds; the thin per-kind wrappers above unpack their AST node
    // and pass FunctionKind + body-name prefix ("__coro_" / "__gen_").
    // `selfCost`: the body's own size (the declaration's, set by the checker), the inliner's
    // growth limit's base; -1 = none. Returns the wrapper's callable. Under mangledNameOverride_
    // (a charging version) the wrapper takes that name and the body its charging name.
    const CallableInfo* genSuspendableFunctionDecl(ISymbol name, TypeInfo::ConstPointer type,
                                    const std::vector<ISymbol>& paramNames,
                                    const Node& body, FunctionKind bodyKind,
                                    const char* bodyPrefix, int selfCost);
    void genActorFunctionDecl(const Node& decl);
    void setupParams(const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& params);
    bool setupParamAbiSplit(ISymbol name, TypeInfo::ConstPointer type,
                            const x64::AbiArgPlacement& loc, ParamSetupState& st);   // split / XMM / stack-by-value param; true = handled
    void setupParamValue(ISymbol name, TypeInfo::ConstPointer type, ParamSetupState& st);   // ordinary param
    void setupParamHomes(ParamSetupState& st);   // bind the MEMORY / Vector2 / aggregate homes

    // Frame prologue/epilogue generation
    // Emits the x86-64 standard prologue: PUSH RBP, MOV RBP RSP, SUB RSP stackSize
    void genFrameEnter();
    // Emits the x86-64 standard epilogue + return: MOV RSP RBP, POP RBP, RETURN
    void genFrameExit(VReg retValue, bool isXmm);
    // Patches ALLOC_LOCALS in entry block with the final stack size
    void patchAllocLocals(Function* func);
    // Ends a body: its outgoing-args count, its vregs' XMM set and natural classes (facts the
    // instruction stream does not record), and its stack size. Every body IRGen builds.
    void finishFunctionBody(Function* func);
    // Finalizes function: finishFunctionBody, then adds it to the IR and links its callable
    // Returns raw pointer for CallableInfo linking
    Function* finalizeFunction(std::unique_ptr<Function> func, ISymbol module);
    // The callable a function named `name` in `module` has: the registered one, or one
    // registered now with `sig` (finalizeFunction links its body to it later).
    CallableInfo* callableForFunction(ISymbol name, TypeInfo::Signature sig, ISymbol module);
    // Binds `func` to its callable (callableForFunction with `sig`, [return, params...]) and
    // links its body to it. finalizeFunction does it from the body's own parameters for a
    // function nothing bound first; an actor binds first, to its DECLARED signature, since its
    // body takes only its environment.
    void bindFunctionCallable(Function* func, TypeInfo::Signature sig, ISymbol module);
    // Throws if a block reachable from entry has no successor and does not leave the
    // function (return, tail jump, or a call that cannot return): execution would run
    // off the end of it into whatever code follows.
    void checkNoFallOffEnd(const Function& func);

    // Actor expression handlers
    VReg genSpawnExpr(const Node& expr);
    VReg genSelfExpr(const Node& expr);

    // Preemption check for actor loops
    void emitPreemptionCheck();

    // =========================================================================
    // Type-Specific Instruction Selection
    // =========================================================================

    // Select arithmetic op based on type
    Op selectArithOp(ISymbol lexeme, TypeInfo::ConstPointer type);
    // Float/double counterpart of selectArithOp for the arithmetic ops
    // (+ - * /). Shared by genFloatOp and the compound-assign float path.
    Op selectFloatArithOp(ISymbol lexeme, bool isDouble);
    // Map a compound-assign lexeme (`+=`, `*=`, ...) to its base binary
    // operator (`+`, `*`, ...) so the compound path can reuse selectArithOp /
    // selectFloatArithOp instead of duplicating the opcode tables.
    ISymbol baseArithLexeme(ISymbol compoundLexeme);
    // Obtain the T* pointer value that an auto-deref lvalue holds (a
    // container-for element binding, or any pointer-typed lvalue used at its
    // pointee type). Shared by the plain- and compound-assign auto-deref paths.
    VReg emitAutoDerefTargetPtr(const Node& lvalue);
    // Load *ptr for a scalar pointee (XMM for float/double, GPR otherwise). Store
    // value->*ptr for any pointee, by carriage (an address-carried value's bytes are
    // copied). storeThroughPtr frees `value`.
    VReg loadThroughPtr(VReg ptrReg, TypeInfo::ConstPointer valueType);
    void storeThroughPtr(VReg ptrReg, VReg value, TypeInfo::ConstPointer valueType);

    // Tag an arithmetic / bitwise / shift instruction with the operand's
    // truncation width so the back ends can trim the result to that width
    // (zero-extend for unsigned, sign-extend for signed). For 8-byte (or
    // larger / unknown) types this is a no-op — the slot already holds
    // the value at full width. Used by genBinary, genCompoundAssign,
    // genUnary, etc. — anywhere we emit an op whose result's high bits
    // must not leak through to a subsequent op.
    void applySizedTrunc(Instruction& instr, TypeInfo::ConstPointer type);

    // Type classification helpers
    bool isSignedType(TypeInfo::ConstPointer type);
    bool isUnsignedType(TypeInfo::ConstPointer type);
    bool isFloatType(TypeInfo::ConstPointer type);
    bool isDoubleType(TypeInfo::ConstPointer type);
    bool isIntegerType(TypeInfo::ConstPointer type);
    bool isPointerType(TypeInfo::ConstPointer type);

    // =========================================================================
    // Intrinsic Code Generation
    // =========================================================================

    VReg genIntrinsic(const CallableInfo* resolved, const NodeList& args);
    // genIntrinsic's families. A tryGen* returns whether it lowered the call, with the
    // result in `out` (NO_REG for a void intrinsic).
    using IntrinsicArgs = NodeList;
    VReg genBitCast(const Node& expr);
    bool tryGenBufferIntrinsic(ISymbol name, const IntrinsicArgs& args, VReg& out);
    VReg genBufferFind(const IntrinsicArgs& args, TypeInfo::ConstPointer bufType, bool isFind);
    bool tryGenCoroutineIntrinsic(ISymbol name, const IntrinsicArgs& args, VReg& out);
    VReg genCoroResume(const IntrinsicArgs& args);
    VReg genCoroSend(const IntrinsicArgs& args);
    VReg genCoroHandleArg(const Node& argNode);
    VReg emitCoroStatusCall(const Node& argNode);
    bool tryGenActorIntrinsic(const CallableInfo* resolved, ISymbol name,
                              const IntrinsicArgs& args, VReg& out);
    VReg genActorHandleArg(const Node& argNode);
    // The actor queries: args[0] is the actor handle, the rest are i64s, all passed as
    // i64 to `target`. Returns the i64 result, or NO_REG when `hasResult` is false.
    VReg emitActorHandleCall(const CallableInfo* target, const IntrinsicArgs& args, bool hasResult);
    VReg genActorDemonitor(const IntrinsicArgs& args);
    // The IEEE-exact math intrinsics behind `math` (__sqrt, __fma, __floor, __ceil, __trunc,
    // __roundeven, __fabs, __copysign): one instruction each, or NO_REG for another name.
    VReg genFpMathIntrinsic(ISymbol name, TypeInfo::ConstPointer type,
                            const NodeList& args);
    VReg genRecvIntrinsic(TypeInfo::ConstPointer actualReturnType, int32_t& owned);

    // =========================================================================
    // Instruction Emission
    // =========================================================================

    void emit(Instruction instr);

    // Emit sign/zero extension after CALL for sub-64-bit integer return types.
    // Signed 32-bit: MOVSXD_RR. Unsigned 8/16/32-bit: MOVZX_RR_B/W/D.
    void emitCallReturnExtension(VReg rd, TypeInfo::ConstPointer returnType);

    // The VALUE form of that canonicalization: widen into a FRESH vreg and return
    // it, leaving the source narrow. Used for array indices (under kIdxWidenValue)
    // and implicit widening coercions; see the definition for why widening a
    // variable in place is a hazard.
    VReg emitWidenedValue(VReg src, TypeInfo::ConstPointer type);

    // Widen a SIGNED narrow value about to scale into a 64-bit address (an array
    // index, a `+@` offset); returns the register holding the widened value.
    VReg widenSignedIndex(VReg indexReg, TypeInfo::ConstPointer indexType);
    // A built-in index's value, ready to scale into an address: a pointer index is read
    // as its pointee (auto-deref), then a signed narrow value is widened.
    VReg genIndexValue(const Node& index);

    // `arrayReg + indexReg * elemSize`, the address of an element; consumes
    // both registers.
    VReg emitElementAddress(VReg arrayReg, VReg indexReg, size_t elemSize);

    // Width rule for the canonicalization above (1/2/4 bytes -> 64).
    bool narrowCanonSize(TypeInfo::ConstPointer type, uint8_t& outSize);
    // Stamp the just-emitted CALL with its narrow-int return canonicalization
    // (size + FLAG_SIGNED) for the interpreter to apply at the C++/JIT boundary.
    // `aggRet` completes a SysV register-aggregate call: the CALL defines
    // nothing, and the value is moved out of RAX:RDX / XMM0:XMM1 into the
    // destination AFTER it.
    //
    // Passed in rather than re-derived from `returnType`, and captured by the
    // caller IMMEDIATELY after prepareCallResult, because argument setup
    // between the two can itself call prepareCallResult -- nested state read
    // later would complete the wrong CALL.
    void stampCallReturnCanon(TypeInfo::ConstPointer returnType, PendingAggRet aggRet);

    // The calling convention for one call, decided once and carried between
    // the two phases below.
    struct CallConv {
        VReg result = NO_REG;      // what the caller uses; ADDRESS when >8 bytes
        bool resultIsFP = false;   // result rides in an XMM
        PendingAggRet aggRet;      // completion for a register-returned aggregate
        // A buffer of <= 8 bytes comes back BY VALUE in RAX; this is where finishCall
        // stores it -- the caller's destination (beginCall's `dest`) when it
        // gave one, else NO_REG and finishCall makes an owned slot.
        VReg smallBufferDest = NO_REG;
        // The owned slot the result lives in (a hidden-return temp, a register-pair temp, a small
        // buffer's home), INT32_MIN when it is the caller's destination or a register.
        int32_t owned = INT32_MIN;
    };

    // Phase 1: decide the convention and shape the arguments.
    //
    // Chooses hidden-pointer / register-pair / XMM-bitcast / plain-scalar,
    // PREPENDS a hidden return pointer when that is the form, and splits every
    // aggregate argument. Call this, then emit the CALL however this site needs
    // to, then call finishCall.
    //
    // Two phases rather than one function because three sites cannot use a
    // fused one: the closure path inserts the environment pointer BETWEEN the
    // split and the call, emitCallOrInline chooses between inlining and calling,
    // and the array-intrinsic path builds its own result.
    CallConv beginCall(const CallableInfo* callee,
                       VRegArgs& args,
                       std::vector<TypeInfo::ConstPointer>& argTypes,
                       TypeInfo::ConstPointer returnType, const Dest& dest);

    // Phase 2: complete the call. Emit IMMEDIATELY after the CALL instruction --
    // it moves a register-returned aggregate out of RAX:RDX / XMM0:XMM1 before
    // anything else can touch them, and stamps the narrow-int return width.
    // Returns the value the caller uses: `conv.result`, except for a buffer of
    // <= 8 bytes, which comes back BY VALUE in RAX and is spilled here into an owned
    // slot -- the caller gets that slot's ADDRESS, since a buffer is address-carried --
    // and for a SysV aggregate returned whole in XMM0, which is moved into a GPR (the
    // form Phorm holds it in) and `conv.resultIsFP` cleared to say so. Read
    // `conv.resultIsFP` for the returned value only after this call.
    VReg finishCall(CallConv& conv, TypeInfo::ConstPointer returnType);

    // Both phases plus the CALL, for the sites that need nothing in between.
    // THE call-emission chokepoint.
    //
    // Owns the whole calling convention in one place: aggregate arguments are
    // split, the return convention is chosen (hidden pointer / register pair /
    // register-file bitcast / plain scalar), the CALL is emitted, and a
    // register-returned aggregate is moved into place afterwards. Returns the
    // result vreg -- an ADDRESS for anything over 8 bytes, a value otherwise --
    // and reports `resultIsFP` for callers that need it.
    //
    // One place, because a convention spread over several sites is one a new
    // site can silently not implement -- e.g. a constructor call that does not
    // split its arguments hands `string(some_view)` a pointer where it reads two
    // eightbytes.
    VReg emitCallReturning(const CallableInfo* callee,
                           VRegArgs& args,
                           std::vector<TypeInfo::ConstPointer>& argTypes,
                           TypeInfo::ConstPointer returnType,
                           int64_t scopeId,
                           bool& resultIsFP, const Dest& dest, int32_t& owned);

    // One eightbyte of the `type` object at `base`, in a fresh vreg of its class. Only the bytes the
    // object has are read: 8 at the end of a 12-byte struct read past it, and missed store forwarding
    // from the 4-byte store that wrote its last field.
    VReg loadEightbyte(TypeInfo::ConstPointer type, VReg base, int32_t offset, bool isSse);

    // Replace each SysV register-passed aggregate argument with its one or two
    // EIGHTBYTES, loaded into fresh vregs and retyped as scalars.
    //
    // Done here rather than in cc_lowering because cc_lowering runs after the
    // SSA passes: a virtual register created there is not part of the SSA form
    // the allocator built its interference graph from, so it interferes with
    // nothing and gets a register that is still live (the staged eightbyte and
    // the base pointer both in RAX: `mov rax,[rax+0]` destroys the address
    // before `mov rcx,[rax+8]` can use it). IRGen's vregs go through
    // the whole pipeline like any other.
    //
    // Splitting into scalars also means cc_lowering needs NO aggregate
    // knowledge at a call site: two i64/double arguments classify into exactly
    // the registers the callee's own aggregate classification expects.
    // `callee` gates it: only a Phorm FUNCTION (whose prologue reassembles the
    // eightbytes) or a real EXTERN C function (which follows SysV natively)
    // reads registers. An INTRINSIC or NATIVE handler is C++ code that pulls
    // arguments straight out of the interpreter's register file expecting
    // Phorm's own by-pointer convention, so splitting would hand it an
    // eightbyte where it wants an address.
    void splitAggregateArgs(const CallableInfo* callee,
                            VRegArgs& args,
                            std::vector<TypeInfo::ConstPointer>& argTypes);

    // Copy each SysV MEMORY-class argument (an aggregate over 16 bytes) into
    // the outgoing argument area, where the callee reads it by value.
    //
    // Here rather than in cc_lowering for the same reason as the split above,
    // sharpened: the copy is a MEM_COPY, whose load-to-store scratch is a
    // VIRTUAL register in `rd` by deliberate design (see memCopyDesc), and
    // cc_lowering runs after the allocator built its interference graph.
    //
    // `args[i]` keeps holding the pointer afterwards so positions still line up
    // with `argTypes`; cc_lowering classifies that position MEMORY and skips
    // storing the pointer over the bytes written here. The two sides agree
    // because both build their descriptors with sysv::fillArgClass -- IRGen
    // writes at the ordinal cc_lowering skips, so they must not drift.
    void stageMemoryArgs(const CallableInfo* callee,
                         const VRegArgs& args,
                         const std::vector<TypeInfo::ConstPointer>& argTypes);

    // Move a SysV register-returned aggregate out of RAX:RDX / XMM0:XMM1 into
    // `dest`. Emit IMMEDIATELY after the CALL, before anything can touch those
    // registers.
    //
    // Staged through virtual registers rather than stored straight from the
    // return registers: `dest` is a vreg, and if the allocator gave it RAX the
    // direct store becomes `mov [rax], rax` over the value just returned.
    // Shared by the two sites that emit such a call -- the ordinary call path
    // and emitCallOrInline's constructor path.
    void emitAggregateReturnStores(VReg dest, TypeInfo::ConstPointer type);

    // The two halves of the above, for the caller that must put something
    // BETWEEN them (materialising its own slot's address after the call).
    // Split rather than duplicated, so both paths share one store loop.
    int emitAggregateReturnCopyOut(TypeInfo::ConstPointer type, VReg* staged);
    void emitAggregateReturnStoreTo(VReg dest, TypeInfo::ConstPointer type,
                                    const VReg* staged);

    // Read and clear the pending aggregate-return setup. Call it directly after
    // prepareCallResult and hold the result until the CALL is stamped.
    PendingAggRet takeAggRetPending() {
        PendingAggRet v = pendingAggRet_;
        pendingAggRet_ = PendingAggRet{};
        return v;
    }

    // Block management
    BasicBlock* createBlock(ISymbol label);
    void setCurrentBlock(BasicBlock* block);
    void addSuccessor(BasicBlock* from, BasicBlock* to);

    // =========================================================================
    // Auto-Dereference Support
    // =========================================================================

    // Apply auto-deref if srcType is pointer and expectedType matches base
    // Returns new register with dereferenced value, or same register if no deref needed
    // `owned` is the source's owned slot coming in, and the value's going out: a conversion's
    // temporary replaces it (the source stays its scope's to drop).
    VReg applyAutoDeref(VReg srcReg, TypeInfo::ConstPointer srcType,
                           TypeInfo::ConstPointer expectedType,
                           VReg destAddr, int32_t& owned);

    // Get inferred type from expression (uses TypeChecker's annotations)
    TypeInfo::ConstPointer getExprType(const Node& expr);
};

// Install `gen`'s materializer as the thread-local lazy-IR hook for a scope, restoring
// whatever was installed before on the way out.
//
// WHO NEEDS THIS: anything that RUNS comptime IR. Under lazy import a module compile does
// not eagerly load imported bodies, so a CALL or DROP reaching an unmaterialized one has
// to pull it at the reference -- and that is what the hook does. With no hook installed
// there is nothing to pull with, and the reference throws "function not linked".
//
// One type for every such site: `generate()`, `evaluateRunBlock`, and
// `finalizeComptimeInterp` -- which runs the comptime interpreter's FINI, dropping its
// globals, and so runs destructors like any other comptime execution. The hook
// is thread_local and RAII-restored, so a nested install (a #run that triggers another
// module build) unwinds to the outer one correctly.
struct ScopedMaterializeHook {
    std::function<Function*(CallableInfo*)> saved;
    explicit ScopedMaterializeHook(IRGen* gen);
    ~ScopedMaterializeHook();
};
