#pragma once

// ============================================================================
// Analysis Framework for IRGen CFG
// ============================================================================
//
// Simplified analysis framework for the register-based IR pipeline.
// Analyses compute information; transforms modify the CFG.

#include <platphorm/flat_map.h>

#include <transphorm/bump_arena.h>

#include <transphorm/cfg/analysis_id.h>       // AnalysisId + AnalysisIdOf<T> map
#include <transphorm/cfg/analysis_registry.h>  // AnalysisDesc + analysisDesc(AnalysisId) (data-keyed compute)
#include <transphorm/cfg/change_kind.h>        // ChangeKind::Cfg / Instrs / Values / All (leaf header)

#include <memory>
#include <vector>
#include <unordered_map>
#include <any>
#include <cstdint>
#include <type_traits>
#include <typeindex>
#include <typeinfo>

// Forward declarations
class TypeRegistry;
class CallableRegistry;
struct CFG;   // cfg/cfg.h -- every analysis takes it by reference

// Selective-invalidation change categories live in change_kind.h (included above,
// a leaf header so the pass registry can share the definition): ChangeKind::Cfg
// (blocks/edges), Instrs (instructions added/removed/moved), Values (operand
// values), All. A cached analysis is dropped by invalidate(mask) iff its
// `affectedBy` intersects `mask`.

// An analysis opts into selective invalidation by declaring
// `static constexpr uint32_t kAffectedBy = ChangeKind::...;`. Un-annotated
// analyses default to All — conservatively dropped by every invalidation, so
// adding the trait is purely an optimization and can never make one stale.
template <typename T, typename = void>
struct AnalysisAffectedBy { static constexpr uint32_t value = ChangeKind::All; };
template <typename T>
struct AnalysisAffectedBy<T, std::void_t<decltype(T::kAffectedBy)>> {
    static constexpr uint32_t value = T::kAffectedBy;
};


// Forward declaration
class AnalysisManager;

// ============================================================================
// Analysis Base Classes
// ============================================================================

// Base class for all CFG analyses
class AnalysisBase {
public:
    virtual ~AnalysisBase() = default;

    // Human-readable name for debugging
    virtual const char* name() const = 0;

    // Run the analysis on the CFG
    virtual void run(CFG& cfg, AnalysisManager& am) = 0;
};

// Typed analysis that produces a specific result type
template<typename ResultT>
class Analysis : public AnalysisBase {
public:
    using ResultType = ResultT;

    // Run and return result
    virtual ResultT runAnalysis(CFG& cfg, AnalysisManager& am) = 0;

    // AnalysisBase implementation
    void run(CFG& cfg, AnalysisManager& am) override {
        runAnalysis(cfg, am);
    }
};

// Specialization for void (analysis stores results in CFG/CFGBlock)
template<>
class Analysis<void> : public AnalysisBase {
public:
    using ResultType = void;
};

// ============================================================================
// Transform Base Class
// ============================================================================

// Base class for CFG transformations (modify the CFG/IR)
class TransformBase {
public:
    virtual ~TransformBase() = default;

    virtual const char* name() const = 0;

    // Run the transform, returns true if CFG was modified
    virtual bool run(CFG& cfg, AnalysisManager& am) = 0;

    // Which analysis caches this transform invalidates when it reports
    // `modified`. Default = All (conservative). A transform that only
    // rewrites instructions/operands within existing blocks (no block or edge
    // change) overrides to ChangeKind::Instrs, so dominance / loops /
    // reachability / RegionMap survive its edits ; runTransform honors this.
    virtual uint32_t changeKind() const { return ChangeKind::All; }

    // Derived classes should define:
    // static std::vector<DependencyRunner> dependencies();
};

// ============================================================================
// Analysis Manager
// ============================================================================

// Manages analysis execution, caching, and dependencies
class AnalysisManager {
public:
    explicit AnalysisManager(CallableRegistry& callables);

    // Per-function scratch arena. The AnalysisManager is constructed fresh by
    // runPipeline for each function and destroyed when that function's pipeline
    // ends, so this arena has exactly per-function lifetime -- it outlives every
    // analysis/transform/query built during the function and frees in bulk at
    // function end. Regalloc scratch that must survive its builder (e.g. an
    // InterferenceQuery's per-vreg def-site table, which answers queries long
    // after build() returns and is move-assigned into the caller) backs its
    // storage here via BumpAlloc: pointers into this arena stay valid across the
    // query's move because they reference the stable AnalysisManager, not a
    // member of the moved object. Gate-independent (unlike the regional liveness
    // arena, which only exists under PHORM_REGIONAL_ALLOC).
    BumpArena& scratch() { return scratch_; }

    // TypeRegistry access for transforms that need type information
    TypeRegistry& getTypeRegistry() const { return types_; }

    // CallableRegistry access for transforms that need function info
    CallableRegistry& getCallableRegistry() const { return callables_; }

    // Run an analysis and get its result. The typed front door over the
    // data-keyed cache: routes through ensureCached, which computes the analysis
    // via its AnalysisId descriptor (analysis_registry.cpp) -- the same table a
    // non-template ensure(AnalysisId) drives. AnalysisIdOf<T> is undefined for an
    // unregistered analysis, so this is a compile error, never a mis-key.
    template<typename AnalysisT>
    typename AnalysisT::ResultType getResult(CFG& cfg) {
        std::any& cached = ensureCached(AnalysisIdOf<AnalysisT>::value, cfg);
        if constexpr (std::is_void_v<typename AnalysisT::ResultType>) {
            (void)cached;
            return;
        } else {
            return std::any_cast<typename AnalysisT::ResultType>(cached);
        }
    }

    // Data-keyed ensure: compute + cache the analysis if absent, no result handed
    // back (so no dangling reference into the cache). The pass driver's
    // field-backed re-warm and any AnalysisId-driven consumer use this.
    void ensure(AnalysisId id, CFG& cfg) { ensureCached(id, cfg); }

    // Run a transform. A transform is made fresh here and sees only the function, so one that
    // changed nothing has nothing to do until something else changes the IR: the call is then
    // skipped, whichever slot of the pipeline asks. Under PHORM_VERIFY it runs all the same,
    // and must change nothing.
    template<typename TransformT>
    bool runTransform(CFG& cfg) {
        const bool settled = isSettled(typeid(TransformT));
        if (settled && !verifiesSettled()) return false;
        // Run dependencies first
        for (auto depFactory : TransformT::dependencies()) {
            depFactory(*this, cfg);
        }

        TransformT transform;
        bool modified = transform.run(cfg, *this);
        if (modified) {
            if (settled) throwUnsettled(transform.name(), cfg);
            invalidate(transform.changeKind());
        } else {
            settledAt_[typeid(TransformT)] = irVersion_;
        }
        return modified;
    }

    // runTransform's skip for work that is no TransformT: one rule of a pass, or a pass with
    // arguments. `step` names it by its address, so every call passes the same pointer. `body`
    // says whether it changed anything, and whoever runs a step that did must invalidate.
    template<typename Body>
    bool runStep(const char* step, CFG& cfg, Body&& body) {
        const bool settled = isSettled(step);
        if (settled && !verifiesSettled()) return false;
        const bool modified = body();
        if (!modified) stepSettledAt_[step] = irVersion_;
        else if (settled) throwUnsettled(step, cfg);
        return modified;
    }

    // Invalidate cached results affected by the given change categories. A
    // cached analysis is dropped iff its affectedBy mask intersects `changed`.
    void invalidate(uint32_t changed) { invalidateKeeping(changed, nullptr); }

    // invalidate(changed), except that AnalysisT's cached result is kept: the caller
    // has already updated it in place for this change (LICM's MemorySSA, through
    // MemorySSAResult::applyHoist).
    template<typename AnalysisT>
    void invalidateExcept(uint32_t changed) {
        const AnalysisId keep = AnalysisIdOf<AnalysisT>::value;
        invalidateKeeping(changed, &keep);
    }

private:
    // Drop every cached result `changed` affects, except `keep`'s. Defined in analysis.cpp.
    void invalidateKeeping(uint32_t changed, const AnalysisId* keep);

    // Whether `transform`, or the step, last ran on the IR as it is now, and changed nothing.
    bool isSettled(const std::type_info& transform) const;
    bool isSettled(const char* step) const;
    static bool verifiesSettled();
    [[noreturn]] static void throwUnsettled(const char* transform, const CFG& cfg);

public:
    // Invalidate all cached results (full clear). Call sites that haven't been
    // refined to a specific ChangeKind use this and stay conservatively correct.
    void invalidate();

    // Invalidate a specific analysis
    template<typename AnalysisT>
    void invalidate() {
        ++irVersion_;
        cache_.erase(AnalysisIdOf<AnalysisT>::value);
    }

    // Check if an analysis result is cached
    template<typename AnalysisT>
    bool isCached() const {
        return cache_.find(AnalysisIdOf<AnalysisT>::value) != cache_.end();
    }

private:
    struct CacheEntry {
        std::any result;
        uint32_t affectedBy = ChangeKind::All;
    };

    // Compute + cache `id` if absent; return a reference to its cached result.
    // The reference is valid only until the next cache mutation -- getResult
    // copies out immediately, ensure() discards it. The descriptor's `compute`
    // runs the analysis's declared dependencies first (which recurse back through
    // this same path), so the whole analysis DAG is driven data-keyed.
    std::any& ensureCached(AnalysisId id, CFG& cfg);

    std::unordered_map<AnalysisId, CacheEntry> cache_;
    // Counts invalidations. Whoever edits the IR invalidates, so an unmoved count is unchanged IR.
    uint64_t irVersion_ = 0;
    // Per transform, the version it last ran on and left alone.
    std::unordered_map<std::type_index, uint64_t> settledAt_;
    FlatMap<const char*, uint64_t> stepSettledAt_;   // the same for runStep's
    CallableRegistry& callables_;
    TypeRegistry& types_;
    // Per-function regalloc scratch. Right-sized initial slab (16 KB, not
    // BumpArena's 64 KB default): this arena is constructed + destroyed once per
    // function, so a 64 KB first-alloc slab is a 64 KB malloc/free per function
    // x per thread, the same per-call arena churn Regional::Propagate's and
    // DeriveUniverses' arenas avoid. IFG's def-site lists (the sole consumer)
    // fit 16 KB for the vast majority of functions; a rare larger one grows
    // another slab (correct, slightly slower).
    // Kept a PER-AM MEMBER (not thread-local-reused) on purpose: the member owns
    // its arena, so it stays correct if analyses within a function are ever
    // parallelized -- a thread-local shared arena would be a landmine there.
    // Measured: IFG::queryBuild serial->parallel-8 inflation 2.93x -> 1.23x.
    BumpArena scratch_{16u * 1024u};
};

// ============================================================================
// Dependency Declaration Helper
// ============================================================================

// Helper type for declaring dependencies. A plain function pointer: every dependency is a
// captureless lambda (CFG2_ANALYSIS_DEP), and a std::function copied out of the braced
// list trips gcc 16's -O3 -Wmaybe-uninitialized inside its clone manager.
using DependencyRunner = void (*)(AnalysisManager&, CFG&);

// Macro to declare dependencies in an analysis class
#define CFG2_ANALYSIS_DEP(AnalysisType) \
    [](AnalysisManager& am, CFG& cfg) { am.getResult<AnalysisType>(cfg); }

