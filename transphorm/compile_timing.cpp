#include <transphorm/compile_timing.h>

#include <transphorm/phorm_flags.h>   // kCallTrace / kCallTraceUs (call-trace gating)

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace compile_timing {

bool g_enabled = false;
void setEnabled(bool on) { g_enabled = on; }

thread_local JobRecord* g_activeFe = nullptr;

uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

// Per-thread index, assigned from an atomic counter on first use. The main thread
// records first (index 0). Bounded by the pool's thread count; stable across a run.
uint16_t threadIndex() {
    static std::atomic<uint16_t> next{0};
    static thread_local uint16_t idx = next.fetch_add(1, std::memory_order_relaxed);
    return idx;
}

const char* jobKindName(JobKind k) {
    switch (k) {
        case JobKind::Main:      return "Main";
        case JobKind::FrontEnd:  return "FrontEnd";
        case JobKind::Backend:   return "Backend";
        case JobKind::Emit:      return "Emit";
        case JobKind::Serialize: return "Serialize";
        case JobKind::Execute:   return "Execute";
        case JobKind::Jit:       return "Jit";
        case JobKind::Import:    return "Import";
        case JobKind::Schedule:  return "Schedule";
        case JobKind::Load:      return "Load";
        case JobKind::Other:     return "Other";
    }
    throw std::runtime_error("compile_timing::jobKindName: unexpected JobKind");
}

// Per-thread record buffer, heap-owned and registered in a process-global list so
// it survives the recording thread's exit (a worker may die before report time).
// The thread holds a shared_ptr to keep its buffer alive; the registry holds the
// other reference. collectAndReset walks the registry.
namespace {
struct ThreadBuf {
    std::vector<JobRecord> recs;
};
std::mutex g_regMu;
std::vector<std::shared_ptr<ThreadBuf>> g_registry;

ThreadBuf& localBuf() {
    static thread_local std::shared_ptr<ThreadBuf> buf = [] {
        auto b = std::make_shared<ThreadBuf>();
        std::lock_guard<std::mutex> lk(g_regMu);
        g_registry.push_back(b);
        return b;
    }();
    return *buf;
}

// Thread-local job stack for SELF-time accounting. A nested job (help/steal/#run)
// pauses the parent frame; the parent's exclusiveNs excludes the child. childInclNs
// tracks nested-job inclusive wall so PhaseScopes can subtract it.
struct Frame {
    JobRecord* rec;
    uint64_t resumeNs;      // when this frame last became top-of-stack
    uint64_t exclusiveNs;   // accumulated self time (paused while a child runs)
    uint64_t childInclNs;   // sum of child-job inclusive wall while this frame was active
};
thread_local std::vector<Frame> g_stack;
}  // namespace

JobScope::JobScope(JobKind kind, ISymbol module, ISymbol funcName, uint32_t funcId) {
    active_ = g_enabled;
    if (!active_) return;
    uint64_t now = now_ns();
    if (!g_stack.empty()) {                       // pause the parent frame
        Frame& p = g_stack.back();
        p.exclusiveNs += now - p.resumeNs;
    }
    rec_.threadIdx = threadIndex();
    rec_.kind = kind;
    rec_.module = module;
    rec_.funcName = funcName;
    rec_.funcId = funcId;
    rec_.startNs = now;
    g_stack.push_back(Frame{&rec_, now, 0, 0});
    // Front-end / Main jobs own the phase sub-fields; publish so PhaseScopes
    // underneath attribute to this record (prevFe_ restore honours nesting).
    if (kind == JobKind::FrontEnd || kind == JobKind::Main) {
        prevFe_ = g_activeFe;
        g_activeFe = &rec_;
    }
}

JobScope::~JobScope() {
    if (!active_) return;
    uint64_t now = now_ns();
    Frame self = g_stack.back();                  // copy before pop
    self.exclusiveNs += now - self.resumeNs;
    rec_.exclusiveNs = self.exclusiveNs;
    rec_.endNs = now;
    uint64_t incl = now - rec_.startNs;
    g_stack.pop_back();
    if (!g_stack.empty()) {                        // resume parent, credit child wall
        Frame& p = g_stack.back();
        p.resumeNs = now;
        p.childInclNs += incl;
    }
    if (rec_.kind == JobKind::FrontEnd || rec_.kind == JobKind::Main)
        g_activeFe = prevFe_;
    localBuf().recs.push_back(std::move(rec_));
}

// Moved, not copied: on a large function this holds one entry per CFG pass and the
// caller has no further use for it.
void JobScope::setPassNs(std::map<std::string, uint64_t> passNs) {
    if (!active_) return;
    rec_.passNs = std::move(passNs);
}

void JobScope::setFunctionSize(uint32_t entryInstrs, uint32_t entryBlocks,
                               uint32_t exitInstrs, uint32_t exitBlocks) {
    if (!active_) return;
    rec_.entryInstrs = entryInstrs;
    rec_.entryBlocks = entryBlocks;
    rec_.exitInstrs = exitInstrs;
    rec_.exitBlocks = exitBlocks;
}

PhaseScope::PhaseScope(Phase p) : phase_(p) {
    active_ = g_enabled && !g_stack.empty() && g_activeFe != nullptr;
    if (active_) {
        start_ = now_ns();
        childAtStart_ = g_stack.back().childInclNs;
    }
}

PhaseScope::~PhaseScope() {
    if (!active_) return;
    JobRecord* r = g_activeFe;
    if (r == nullptr || g_stack.empty()) return;   // FE record already closed (defensive)
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    uint64_t self = incl > childDelta ? incl - childDelta : 0;   // subtract nested-job wall
    switch (phase_) {
        case Phase::Parse:     r->parseNs     += self; break;
        case Phase::TypeCheck: r->typeCheckNs += self; break;
        case Phase::IRGen:     r->irGenNs     += self; break;
    }
}

// Main-orchestration sub-step totals (name -> self-ns). Global + guarded; the Main
// job is single-threaded so contention is nil, but keep the mutex for uniformity.
static std::mutex g_orchMu;
static std::map<std::string, uint64_t> g_orchTotals;

OrchScope::OrchScope(const char* name) : name_(name) {
    active_ = g_enabled && !g_stack.empty();
    if (active_) { start_ = now_ns(); childAtStart_ = g_stack.back().childInclNs; }
}
OrchScope::~OrchScope() {
    if (!active_ || g_stack.empty()) return;
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    uint64_t self = incl > childDelta ? incl - childDelta : 0;   // subtract nested-job wall
    std::lock_guard<std::mutex> lk(g_orchMu);
    g_orchTotals[name_] += self;
}
std::map<std::string, uint64_t> collectOrchTotals() {
    std::lock_guard<std::mutex> lk(g_orchMu);
    std::map<std::string, uint64_t> out;
    out.swap(g_orchTotals);
    return out;
}

// Idle-spin accumulator (helpUntil no-work path). Atomic -- workers can helpUntil too.
static std::atomic<uint64_t> g_idleSpinNs{0};
void addIdleSpinNs(uint64_t ns) {
    if (g_enabled) g_idleSpinNs.fetch_add(ns, std::memory_order_relaxed);
}
uint64_t collectIdleSpinNs() { return g_idleSpinNs.exchange(0, std::memory_order_relaxed); }

void addComptimeNs(uint64_t ns) {
    if (!g_enabled) return;
    if (JobRecord* r = g_activeFe) r->comptimeNs += ns;
}

// --- Comptime (evaluateRunBlock) phase aggregate ---------------------------------------------
static std::atomic<uint64_t> g_rbWrapper{0}, g_rbDemand{0}, g_rbPipeline{0}, g_rbInterpCtor{0},
                             g_rbRunInit{0}, g_rbBuildRp{0}, g_rbCall{0},
                             g_rbBeRun{0}, g_rbHelp{0}, g_rbConsume{0};

void addComptimePhaseNs(RbPhase p, uint64_t ns) {
    if (!g_enabled) return;
    switch (p) {
        case RbPhase::Wrapper:    g_rbWrapper.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::Demand:     g_rbDemand.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::Pipeline:   g_rbPipeline.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::InterpCtor: g_rbInterpCtor.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::RunInit:    g_rbRunInit.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::BuildRp:    g_rbBuildRp.fetch_add(ns, std::memory_order_relaxed); break;
        case RbPhase::Call:       g_rbCall.fetch_add(ns, std::memory_order_relaxed); break;
    }
}

RunBlockAgg collectRunBlockAgg() {
    RunBlockAgg a;
    a.wrapperNs   = g_rbWrapper.exchange(0, std::memory_order_relaxed);
    a.demandNs    = g_rbDemand.exchange(0, std::memory_order_relaxed);
    a.pipelineNs  = g_rbPipeline.exchange(0, std::memory_order_relaxed);
    a.interpCtorNs= g_rbInterpCtor.exchange(0, std::memory_order_relaxed);
    a.runInitNs   = g_rbRunInit.exchange(0, std::memory_order_relaxed);
    a.buildRpNs   = g_rbBuildRp.exchange(0, std::memory_order_relaxed);
    a.callNs      = g_rbCall.exchange(0, std::memory_order_relaxed);
    a.beRunNs     = g_rbBeRun.exchange(0, std::memory_order_relaxed);
    a.helpNs      = g_rbHelp.exchange(0, std::memory_order_relaxed);
    a.consumeNs   = g_rbConsume.exchange(0, std::memory_order_relaxed);
    return a;
}

// --- Typecheck sub-phase aggregate + outermost-wins scope ------------------------------------
// Atomic -- typecheck runs concurrently on FE workers. g_tcDepth (thread_local) makes only the
// OUTERMOST TcScope on a thread active, so each ns is attributed once (see the header note).
static std::atomic<uint64_t> g_tcRegister{0}, g_tcExpansion{0}, g_tcCtorDtor{0}, g_tcBody{0},
    g_tcBorrow{0}, g_tcBorrowCheck{0};
static thread_local int g_tcDepth = 0;

void addTcPhaseNs(TcPhase p, uint64_t ns) {
    if (!g_enabled) return;
    switch (p) {
        case TcPhase::Register:  g_tcRegister.fetch_add(ns, std::memory_order_relaxed);  break;
        case TcPhase::Expansion: g_tcExpansion.fetch_add(ns, std::memory_order_relaxed); break;
        case TcPhase::CtorDtor:  g_tcCtorDtor.fetch_add(ns, std::memory_order_relaxed);  break;
        case TcPhase::Body:      g_tcBody.fetch_add(ns, std::memory_order_relaxed);      break;
        case TcPhase::Borrow:    g_tcBorrow.fetch_add(ns, std::memory_order_relaxed);    break;
        case TcPhase::BorrowCheck: g_tcBorrowCheck.fetch_add(ns, std::memory_order_relaxed); break;
    }
}
TcAgg collectTcAgg() {
    TcAgg a;
    a.registerNs  = g_tcRegister.exchange(0, std::memory_order_relaxed);
    a.expansionNs = g_tcExpansion.exchange(0, std::memory_order_relaxed);
    a.ctorDtorNs  = g_tcCtorDtor.exchange(0, std::memory_order_relaxed);
    a.bodyNs      = g_tcBody.exchange(0, std::memory_order_relaxed);
    a.borrowNs    = g_tcBorrow.exchange(0, std::memory_order_relaxed);
    a.borrowCheckNs = g_tcBorrowCheck.exchange(0, std::memory_order_relaxed);
    return a;
}
TcScope::TcScope(TcPhase p) : phase_(p) {
    active_ = g_enabled && !g_stack.empty() && g_tcDepth == 0;   // outermost only
    if (active_) { ++g_tcDepth; start_ = now_ns(); childAtStart_ = g_stack.back().childInclNs; }
}
TcScope::~TcScope() {
    if (!active_) return;
    --g_tcDepth;
    if (g_stack.empty()) return;                                 // job frame already closed (defensive)
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    addTcPhaseNs(phase_, incl > childDelta ? incl - childDelta : 0);   // subtract nested-job wall
}

// --- Parser sub-breakdown (decl-kind, outermost-wins) ----------------------------------------
static std::atomic<uint64_t> g_parseFunc{0}, g_parseGlobal{0}, g_parseImport{0}, g_parseStmt{0},
                             g_parsePreamble{0}, g_parseDirective{0};
static thread_local int g_parseDepth = 0;

void addParsePhaseNs(ParsePhase p, uint64_t ns) {
    if (!g_enabled) return;
    switch (p) {
        case ParsePhase::Func:      g_parseFunc.fetch_add(ns, std::memory_order_relaxed);      break;
        case ParsePhase::Global:    g_parseGlobal.fetch_add(ns, std::memory_order_relaxed);    break;
        case ParsePhase::Import:    g_parseImport.fetch_add(ns, std::memory_order_relaxed);    break;
        case ParsePhase::Stmt:      g_parseStmt.fetch_add(ns, std::memory_order_relaxed);      break;
        case ParsePhase::Preamble:  g_parsePreamble.fetch_add(ns, std::memory_order_relaxed);  break;
        case ParsePhase::Directive: g_parseDirective.fetch_add(ns, std::memory_order_relaxed); break;
    }
}
ParseAgg collectParseAgg() {
    ParseAgg a;
    a.funcNs      = g_parseFunc.exchange(0, std::memory_order_relaxed);
    a.globalNs    = g_parseGlobal.exchange(0, std::memory_order_relaxed);
    a.importNs    = g_parseImport.exchange(0, std::memory_order_relaxed);
    a.stmtNs      = g_parseStmt.exchange(0, std::memory_order_relaxed);
    a.preambleNs  = g_parsePreamble.exchange(0, std::memory_order_relaxed);
    a.directiveNs = g_parseDirective.exchange(0, std::memory_order_relaxed);
    return a;
}
ParseScope::ParseScope(ParsePhase p) : phase_(p) {
    active_ = g_enabled && !g_stack.empty() && g_parseDepth == 0;   // outermost only
    if (active_) { ++g_parseDepth; start_ = now_ns(); childAtStart_ = g_stack.back().childInclNs; }
}
ParseScope::~ParseScope() {
    if (!active_) return;
    --g_parseDepth;
    if (g_stack.empty()) return;                                   // job frame already closed (defensive)
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    addParsePhaseNs(phase_, incl > childDelta ? incl - childDelta : 0);   // subtract nested-job wall
}

// --- Body sub-breakdown (call resolution, outermost-wins with own depth) ---------------------
static std::atomic<uint64_t> g_bodyOverload{0}, g_bodyInlineDecide{0}, g_bodySelfCost{0};
static thread_local int g_bodyDepth = 0;
void addBodyPhaseNs(BodyPhase p, uint64_t ns) {
    if (!g_enabled) return;
    switch (p) {
        case BodyPhase::Overload:     g_bodyOverload.fetch_add(ns, std::memory_order_relaxed); break;
        case BodyPhase::InlineDecide: g_bodyInlineDecide.fetch_add(ns, std::memory_order_relaxed); break;
        case BodyPhase::SelfCost:     g_bodySelfCost.fetch_add(ns, std::memory_order_relaxed); break;
        default: throw std::logic_error("addBodyPhaseNs: unknown BodyPhase");
    }
}
BodyAgg collectBodyAgg() {
    BodyAgg a;
    a.overloadNs = g_bodyOverload.exchange(0, std::memory_order_relaxed);
    a.inlineDecideNs = g_bodyInlineDecide.exchange(0, std::memory_order_relaxed);
    a.selfCostNs = g_bodySelfCost.exchange(0, std::memory_order_relaxed);
    return a;
}
static std::atomic<uint64_t> g_cntCheckExpr{0}, g_cntCheckStmt{0}, g_cntLookup{0};
static std::atomic<uint64_t> g_cntInlineWalk{0}, g_cntInlineInPlace{0}, g_cntInlineStmt{0};
static std::atomic<uint64_t> g_cntInlineStmtInPlace{0}, g_cntInlineStmtDry{0};
static std::atomic<uint64_t>& bodyCounterSlot(BodyCounter c) {
    switch (c) {
        case BodyCounter::CheckExpr:     return g_cntCheckExpr;
        case BodyCounter::CheckStmt:     return g_cntCheckStmt;
        case BodyCounter::Lookup:        return g_cntLookup;
        case BodyCounter::InlineWalk:    return g_cntInlineWalk;
        case BodyCounter::InlineInPlace: return g_cntInlineInPlace;
        case BodyCounter::InlineStmt:    return g_cntInlineStmt;
        case BodyCounter::InlineStmtInPlace: return g_cntInlineStmtInPlace;
        case BodyCounter::InlineStmtDry:     return g_cntInlineStmtDry;
    }
    throw std::logic_error("bodyCounterSlot: a BodyCounter with no slot");
}
void bumpBodyCounter(BodyCounter c) {
    if (!g_enabled) return;
    bodyCounterSlot(c).fetch_add(1, std::memory_order_relaxed);
}
void bumpBodyCounterBy(BodyCounter c, uint64_t n) {
    if (!g_enabled || n == 0) return;
    bodyCounterSlot(c).fetch_add(n, std::memory_order_relaxed);
}
BodyCounts collectBodyCounts() {
    auto take = [](BodyCounter c) { return bodyCounterSlot(c).exchange(0, std::memory_order_relaxed); };
    BodyCounts c;
    c.checkExpr     = take(BodyCounter::CheckExpr);
    c.checkStmt     = take(BodyCounter::CheckStmt);
    c.lookup        = take(BodyCounter::Lookup);
    c.inlineWalk    = take(BodyCounter::InlineWalk);
    c.inlineInPlace = take(BodyCounter::InlineInPlace);
    c.inlineStmt    = take(BodyCounter::InlineStmt);
    c.inlineStmtInPlace = take(BodyCounter::InlineStmtInPlace);
    c.inlineStmtDry     = take(BodyCounter::InlineStmtDry);
    return c;
}
BodyScope::BodyScope(BodyPhase p) : phase_(p) {
    active_ = g_enabled && !g_stack.empty() && g_bodyDepth == 0;   // outermost only
    if (active_) { ++g_bodyDepth; start_ = now_ns(); childAtStart_ = g_stack.back().childInclNs; }
}
BodyScope::~BodyScope() {
    if (!active_) return;
    --g_bodyDepth;
    if (g_stack.empty()) return;
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    const uint64_t self = incl > childDelta ? incl - childDelta : 0;
    addBodyPhaseNs(phase_, self);
    if (phase_ == BodyPhase::InlineDecide && g_activeFe != nullptr) g_activeFe->inlineDecideNs += self;
}

// --- registerDeclarations sub-breakdown (leaf, no outermost-wins) ----------------------------
static std::atomic<uint64_t> g_regMangle{0}, g_regInsert{0}, g_regCtorDtor{0},
                             g_regSigBuild{0}, g_regNonFunc{0}, g_regStructCheck{0}, g_regImport{0},
                             g_impConsume{0}, g_impRegister{0}, g_impGlobalInit{0};
void addRegPhaseNs(RegPhase p, uint64_t ns) {
    if (!g_enabled) return;
    switch (p) {
        case RegPhase::Mangle:        g_regMangle.fetch_add(ns, std::memory_order_relaxed);      break;
        case RegPhase::Insert:        g_regInsert.fetch_add(ns, std::memory_order_relaxed);      break;
        case RegPhase::CtorDtor:      g_regCtorDtor.fetch_add(ns, std::memory_order_relaxed);    break;
        case RegPhase::SigBuild:      g_regSigBuild.fetch_add(ns, std::memory_order_relaxed);    break;
        case RegPhase::NonFunc:       g_regNonFunc.fetch_add(ns, std::memory_order_relaxed);     break;
        case RegPhase::StructCheck:   g_regStructCheck.fetch_add(ns, std::memory_order_relaxed); break;
        case RegPhase::Import:        g_regImport.fetch_add(ns, std::memory_order_relaxed);      break;
        case RegPhase::ImpConsume:    g_impConsume.fetch_add(ns, std::memory_order_relaxed);     break;
        case RegPhase::ImpRegister:   g_impRegister.fetch_add(ns, std::memory_order_relaxed);    break;
        case RegPhase::ImpGlobalInit: g_impGlobalInit.fetch_add(ns, std::memory_order_relaxed);  break;
    }
}
RegAgg collectRegAgg() {
    RegAgg a;
    a.mangleNs         = g_regMangle.exchange(0, std::memory_order_relaxed);
    a.insertNs         = g_regInsert.exchange(0, std::memory_order_relaxed);
    a.ctorDtorNs       = g_regCtorDtor.exchange(0, std::memory_order_relaxed);
    a.sigBuildNs       = g_regSigBuild.exchange(0, std::memory_order_relaxed);
    a.nonFuncNs        = g_regNonFunc.exchange(0, std::memory_order_relaxed);
    a.structCheckNs    = g_regStructCheck.exchange(0, std::memory_order_relaxed);
    a.importNs         = g_regImport.exchange(0, std::memory_order_relaxed);
    a.impConsumeNs     = g_impConsume.exchange(0, std::memory_order_relaxed);
    a.impRegisterNs    = g_impRegister.exchange(0, std::memory_order_relaxed);
    a.impGlobalInitNs  = g_impGlobalInit.exchange(0, std::memory_order_relaxed);
    return a;
}
RegScope::RegScope(RegPhase p) : phase_(p) {
    active_ = g_enabled && !g_stack.empty();
    if (active_) { start_ = now_ns(); childAtStart_ = g_stack.back().childInclNs; }
}
RegScope::~RegScope() {
    if (!active_ || g_stack.empty()) return;
    uint64_t now = now_ns();
    uint64_t childDelta = g_stack.back().childInclNs - childAtStart_;
    uint64_t incl = now - start_;
    addRegPhaseNs(phase_, incl > childDelta ? incl - childDelta : 0);
}

thread_local bool g_inComptimeDemand = false;
void setComptimeDemand(bool on) { g_inComptimeDemand = on; }
bool inComptimeDemand() { return g_inComptimeDemand; }
void addComptimeServeNs(ServeBucket b, uint64_t ns) {
    if (!g_enabled || !g_inComptimeDemand) return;
    switch (b) {
        case ServeBucket::BeRun:   g_rbBeRun.fetch_add(ns, std::memory_order_relaxed); break;
        case ServeBucket::Help:    g_rbHelp.fetch_add(ns, std::memory_order_relaxed); break;
        case ServeBucket::Consume: g_rbConsume.fetch_add(ns, std::memory_order_relaxed); break;
    }
}

static std::atomic<uint64_t> g_pipeConsumable{0}, g_pipeUnique{0};
void recordComptimePipelinedFn(bool consumable) {
    if (!g_enabled) return;
    (consumable ? g_pipeConsumable : g_pipeUnique).fetch_add(1, std::memory_order_relaxed);
}
ComptimePipeCounts collectComptimePipeCounts() {
    return { g_pipeConsumable.exchange(0, std::memory_order_relaxed),
             g_pipeUnique.exchange(0, std::memory_order_relaxed) };
}

static std::atomic<uint64_t> g_serTail{0}, g_serWrite{0};
void addSerializeSplit(uint64_t backendTailNs, uint64_t writeNs) {
    if (!g_enabled) return;
    g_serTail.fetch_add(backendTailNs, std::memory_order_relaxed);
    g_serWrite.fetch_add(writeNs, std::memory_order_relaxed);
}
SerializeSplit collectSerializeSplit() {
    return { g_serTail.exchange(0, std::memory_order_relaxed),
             g_serWrite.exchange(0, std::memory_order_relaxed) };
}

static std::atomic<uint64_t> g_loadPhase[static_cast<size_t>(LoadPhase::Count)];
static std::atomic<uint64_t> g_loadAllocs[static_cast<size_t>(LoadPhase::Count)];
static std::atomic<uint64_t> g_loadFrees[static_cast<size_t>(LoadPhase::Count)];
static std::atomic<uint64_t> g_loadHeapCycles[static_cast<size_t>(LoadPhase::Count)];
static std::atomic<uint64_t> g_loadAllocBytes[static_cast<size_t>(LoadPhase::Count)];

#ifdef PHORM_HEAP_STATS
// Plain counters: each thread writes only its own. Fed by the executable's replacement
// operator new/delete (phorm/main.cpp), the same one `--flag alloc-sites` rides on.
static thread_local HeapCounters t_heap = {0, 0, 0, 0};
HeapCounters threadHeapCounters() { return t_heap; }
void restoreThreadHeapCounters(const HeapCounters& c) { t_heap = c; }
bool heapStatsOn() { return g_enabled; }
void noteHeapOp(bool isAlloc, uint64_t cycles, uint64_t bytes) {
    if (isAlloc) { t_heap.allocs += 1; t_heap.allocBytes += bytes; } else { t_heap.frees += 1; }
    t_heap.cycles += cycles;
}
#else
HeapCounters threadHeapCounters() { return {0, 0, 0, 0}; }
#endif
HeapCounters heapDelta(const HeapCounters& from, const HeapCounters& to) {
    return {to.allocs - from.allocs, to.frees - from.frees, to.cycles - from.cycles,
            to.allocBytes - from.allocBytes};
}
const char* loadPhaseName(LoadPhase p) {
    switch (p) {
        case LoadPhase::Open:             return "open(read pmod)";
        case LoadPhase::Ir:               return "irIndex";
        case LoadPhase::SpecClaim:        return "specClaim";
        case LoadPhase::SpecPublish:      return "specPublish";
        case LoadPhase::PublishInterface: return "publishInterface";
        case LoadPhase::Count:            break;
    }
    throw std::logic_error("loadPhaseName: not a load phase");
}
void addLoadPhase(LoadPhase p, uint64_t ns, const HeapCounters& heapDelta) {
    if (!g_enabled) return;
    size_t i = static_cast<size_t>(p);
    g_loadPhase[i].fetch_add(ns, std::memory_order_relaxed);
    g_loadAllocs[i].fetch_add(heapDelta.allocs, std::memory_order_relaxed);
    g_loadFrees[i].fetch_add(heapDelta.frees, std::memory_order_relaxed);
    g_loadHeapCycles[i].fetch_add(heapDelta.cycles, std::memory_order_relaxed);
    g_loadAllocBytes[i].fetch_add(heapDelta.allocBytes, std::memory_order_relaxed);
}
LoadSplit collectLoadSplit() {
    LoadSplit s{};
    for (size_t i = 0; i < static_cast<size_t>(LoadPhase::Count); ++i) {
        s.ns[i] = g_loadPhase[i].exchange(0, std::memory_order_relaxed);
        s.allocs[i] = g_loadAllocs[i].exchange(0, std::memory_order_relaxed);
        s.frees[i] = g_loadFrees[i].exchange(0, std::memory_order_relaxed);
        s.heapCycles[i] = g_loadHeapCycles[i].exchange(0, std::memory_order_relaxed);
        s.allocBytes[i] = g_loadAllocBytes[i].exchange(0, std::memory_order_relaxed);
    }
    return s;
}

static thread_local bool t_inFreshLoad = false;
FreshLoadScope::FreshLoadScope() : prev(t_inFreshLoad) { t_inFreshLoad = true; }
FreshLoadScope::~FreshLoadScope() { t_inFreshLoad = prev; }
LoadCtx currentLoadCtx() { return t_inFreshLoad ? LoadCtx::InLoad : LoadCtx::Elsewhere; }

const char* importPhaseName(ImportPhase p) {
    switch (p) {
        case ImportPhase::Fetch:         return "fetch(copy bytes)";
        case ImportPhase::Decode:        return "decode(interface)";
        case ImportPhase::RegisterTypes: return "registerTypes";
        case ImportPhase::RegisterFns:   return "registerFns";
        case ImportPhase::GlobalsFetch:  return "globalsFetch(copy)";
        case ImportPhase::GlobalsDecode: return "globalsDecode";
        case ImportPhase::Count:         break;
    }
    throw std::logic_error("importPhaseName: not an import phase");
}

// Plain atomics per (context, phase, field); summed across threads.
static std::atomic<uint64_t> g_import[static_cast<size_t>(LoadCtx::Count)]
                                     [static_cast<size_t>(ImportPhase::Count)][6];
void addImportPhase(ImportPhase p, uint64_t ns, const HeapCounters& heapDelta, uint64_t bytes) {
    if (!g_enabled) return;
    auto& c = g_import[static_cast<size_t>(currentLoadCtx())][static_cast<size_t>(p)];
    c[0].fetch_add(ns, std::memory_order_relaxed);
    c[1].fetch_add(1, std::memory_order_relaxed);
    c[2].fetch_add(bytes, std::memory_order_relaxed);
    c[3].fetch_add(heapDelta.allocs, std::memory_order_relaxed);
    c[4].fetch_add(heapDelta.allocBytes, std::memory_order_relaxed);
    c[5].fetch_add(heapDelta.cycles, std::memory_order_relaxed);
}
ImportSplit collectImportSplit() {
    ImportSplit s{};
    for (size_t x = 0; x < static_cast<size_t>(LoadCtx::Count); ++x)
        for (size_t p = 0; p < static_cast<size_t>(ImportPhase::Count); ++p) {
            auto& c = g_import[x][p];
            s.cell[x][p] = {c[0].exchange(0, std::memory_order_relaxed),
                            c[1].exchange(0, std::memory_order_relaxed),
                            c[2].exchange(0, std::memory_order_relaxed),
                            c[3].exchange(0, std::memory_order_relaxed),
                            c[4].exchange(0, std::memory_order_relaxed),
                            c[5].exchange(0, std::memory_order_relaxed)};
        }
    return s;
}

ImportPhaseTimer::ImportPhaseTimer(ImportPhase p)
    : phase(p), start(g_enabled ? now_ns() : 0), heapStart(threadHeapCounters()) {}
ImportPhaseTimer::~ImportPhaseTimer() {
    if (!g_enabled) return;
    addImportPhase(phase, now_ns() - start, heapDelta(heapStart, threadHeapCounters()), bytes);
}

void TimedMutex::lock() {
    if (!g_enabled) { m.lock(); return; }
    uint64_t t0 = now_ns();
    m.lock();
    uint64_t t1 = now_ns();
    size_t x = static_cast<size_t>(currentLoadCtx());
    acquisitions[x].fetch_add(1, std::memory_order_relaxed);
    waitNs[x].fetch_add(t1 - t0, std::memory_order_relaxed);
    holdStart = t1;
}
void TimedMutex::unlock() {
    if (g_enabled && holdStart) {
        size_t x = static_cast<size_t>(currentLoadCtx());
        holdNs[x].fetch_add(now_ns() - holdStart, std::memory_order_relaxed);
        holdStart = 0;
    }
    m.unlock();
}
bool TimedMutex::try_lock() {
    if (!m.try_lock()) return false;
    if (g_enabled) {
        size_t x = static_cast<size_t>(currentLoadCtx());
        acquisitions[x].fetch_add(1, std::memory_order_relaxed);
        holdStart = now_ns();
    }
    return true;
}
LockStats collectLockStats(TimedMutex& mu) {
    LockStats s{};
    for (size_t x = 0; x < static_cast<size_t>(LoadCtx::Count); ++x) {
        s.acquisitions[x] = mu.acquisitions[x].exchange(0, std::memory_order_relaxed);
        s.waitNs[x] = mu.waitNs[x].exchange(0, std::memory_order_relaxed);
        s.holdNs[x] = mu.holdNs[x].exchange(0, std::memory_order_relaxed);
    }
    return s;
}

static std::mutex g_probeMu;
static std::vector<Probe*> g_probes;
Probe::Probe(const char* probeName) : name(probeName) {
    std::lock_guard<std::mutex> lk(g_probeMu);
    g_probes.push_back(this);
}
ProbeScope::ProbeScope(Probe& p)
    : probe(p), start(g_enabled ? now_ns() : 0), heapStart(threadHeapCounters()) {}
ProbeScope::~ProbeScope() {
    if (!g_enabled) return;
    size_t x = static_cast<size_t>(currentLoadCtx());
    HeapCounters d = heapDelta(heapStart, threadHeapCounters());
    probe.calls[x].fetch_add(1, std::memory_order_relaxed);
    probe.ns[x].fetch_add(now_ns() - start, std::memory_order_relaxed);
    probe.allocs[x].fetch_add(d.allocs, std::memory_order_relaxed);
    probe.allocBytes[x].fetch_add(d.allocBytes, std::memory_order_relaxed);
}
std::vector<ProbeRow> collectProbes() {
    std::lock_guard<std::mutex> lk(g_probeMu);
    std::vector<ProbeRow> out;
    for (Probe* p : g_probes) {
        ProbeRow r{};
        r.name = p->name;
        for (size_t x = 0; x < static_cast<size_t>(LoadCtx::Count); ++x) {
            r.calls[x] = p->calls[x].exchange(0, std::memory_order_relaxed);
            r.ns[x] = p->ns[x].exchange(0, std::memory_order_relaxed);
            r.allocs[x] = p->allocs[x].exchange(0, std::memory_order_relaxed);
            r.allocBytes[x] = p->allocBytes[x].exchange(0, std::memory_order_relaxed);
        }
        out.push_back(r);
    }
    return out;
}

std::vector<JobRecord> collectAndReset() {
    std::vector<JobRecord> all;
    std::lock_guard<std::mutex> lk(g_regMu);
    for (auto& b : g_registry) {
        all.insert(all.end(), b->recs.begin(), b->recs.end());
        b->recs.clear();
    }
    return all;
}

// Backend per-pass totals (CFG_PASS_TIME breakdown), aggregated across every Backend
// job. Global + guarded; folded from each job's local cfg_pass_timer map.
static std::mutex g_passMu;
static std::map<std::string, uint64_t> g_passTotals;

void addPassTotals(const std::map<std::string, uint64_t>& perPassNs) {
    if (!g_enabled) return;
    std::lock_guard<std::mutex> lk(g_passMu);
    for (const auto& kv : perPassNs) g_passTotals[kv.first] += kv.second;
}

std::map<std::string, uint64_t> collectPassTotals() {
    std::lock_guard<std::mutex> lk(g_passMu);
    std::map<std::string, uint64_t> out;
    out.swap(g_passTotals);
    return out;
}

// Per-graft records (measurement probe). Global + guarded; grafts are infrequent
// (hundreds per compile), so a single mutex on append is fine. Cleared by reset().
static std::mutex g_graftMu;
static std::vector<GraftRecord> g_grafts;

void recordGraft(const GraftRecord& r) {
    std::lock_guard<std::mutex> lk(g_graftMu);
    g_grafts.push_back(r);
}

std::vector<GraftRecord> collectGrafts() {
    std::lock_guard<std::mutex> lk(g_graftMu);
    return g_grafts;
}

thread_local RunBlockPhases g_runBlockPhases;

// Duration-gated call tracer (PHORM_CALL_TRACE / PHORM_CALL_TRACE_US). Flags are read once
// (lazily, after FlagRegistry::init) -- a CTScope only ever runs during a compile, well past init.
static thread_local int g_ctDepth = 0;
static bool ctEnabled() {
    static const bool on = kCallTrace.asBool();
    return on;
}
static uint64_t ctThresholdNs() {
    static const uint64_t ns = (uint64_t)kCallTraceUs.asInt() * 1000ull;
    return ns;
}

CTScope::CTScope(const char* name, const char* detail)
    : name_(name), detail_(detail), t0_(ctEnabled() ? now_ns() : 0), d_(g_ctDepth) {
    if (ctEnabled()) ++g_ctDepth;
}
CTScope::~CTScope() {
    if (!ctEnabled()) return;
    --g_ctDepth;
    uint64_t dt = now_ns() - t0_;
    if (dt < ctThresholdNs()) return;
    std::fprintf(stderr, "[ct]%*s%s%s%s  %.2f ms\n", d_ * 2 + 1, " ",
                 name_, detail_ ? " " : "", detail_ ? detail_ : "", dt / 1e6);
}

// Per-function IRGen timing (parallel-irgen feasibility probe). Global + guarded.
static std::mutex g_irgenMu;
static std::vector<IrgenFuncRec> g_irgenFuncs;

void recordIrgenFunc(ISymbol module, ISymbol funcName, uint64_t ns) {
    std::lock_guard<std::mutex> lk(g_irgenMu);
    g_irgenFuncs.push_back({module, funcName, ns});
}

std::vector<IrgenFuncRec> collectIrgenFuncs() {
    std::lock_guard<std::mutex> lk(g_irgenMu);
    return g_irgenFuncs;
}

void reset() {
    // Only the OUTERMOST compile resets. A nested compile (comptime #run re-entering
    // run()) has an active frame on this thread -- resetting then would wipe the
    // in-flight outer records. At a true top-level entry no other thread is compiling
    // yet, so clearing the global registry is safe.
    if (!g_stack.empty()) return;
    { std::lock_guard<std::mutex> lk(g_regMu); for (auto& b : g_registry) b->recs.clear(); }
    { std::lock_guard<std::mutex> lk(g_passMu); g_passTotals.clear(); }
    { std::lock_guard<std::mutex> lk(g_orchMu); g_orchTotals.clear(); }
    g_idleSpinNs.store(0, std::memory_order_relaxed);
    g_tcRegister.store(0, std::memory_order_relaxed);
    g_tcExpansion.store(0, std::memory_order_relaxed);
    g_tcCtorDtor.store(0, std::memory_order_relaxed);
    g_tcBody.store(0, std::memory_order_relaxed);
    g_regMangle.store(0, std::memory_order_relaxed);
    g_regInsert.store(0, std::memory_order_relaxed);
    g_regCtorDtor.store(0, std::memory_order_relaxed);
    g_regSigBuild.store(0, std::memory_order_relaxed);
    g_regNonFunc.store(0, std::memory_order_relaxed);
    g_regStructCheck.store(0, std::memory_order_relaxed);
    g_regImport.store(0, std::memory_order_relaxed);
    g_impConsume.store(0, std::memory_order_relaxed);
    g_impRegister.store(0, std::memory_order_relaxed);
    g_impGlobalInit.store(0, std::memory_order_relaxed);
    { std::lock_guard<std::mutex> lk(g_graftMu); g_grafts.clear(); }
    { std::lock_guard<std::mutex> lk(g_irgenMu); g_irgenFuncs.clear(); }
}

}  // namespace compile_timing
