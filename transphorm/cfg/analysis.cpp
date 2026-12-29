#include <transphorm/cfg/analysis.h>

#include <transphorm/callable_registry.h>
#include <transphorm/cfg_pass_timer.h>   // currentScope ([INVAL] attribution)
#include <transphorm/ir_core.h>          // Function
#include <transphorm/phorm_flags.h>      // kLivenessTrace, kVerify

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/pass_outcome.h>   // AnalysisOutcomeScope

#include <any>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

AnalysisManager::AnalysisManager(CallableRegistry& callables)
    : callables_(callables), types_(callables.types()) {}

std::any& AnalysisManager::ensureCached(AnalysisId id, CFG& cfg) {
    auto it = cache_.find(id);
    if (it != cache_.end()) return it->second.result;
    AnalysisOutcomeScope outcome;
    const AnalysisDesc& d = analysisDesc(id);
    std::any r = d.compute(cfg, *this);   // deps then the analysis; may insert into cache_
    CacheEntry& entry = cache_[id];        // insert AFTER compute, so the ref is stable
    entry.result = std::move(r);
    entry.affectedBy = d.affectedBy;
    return entry.result;
}

bool AnalysisManager::isSettled(const std::type_info& transform) const {
    auto it = settledAt_.find(transform);
    return it != settledAt_.end() && it->second == irVersion_;
}

bool AnalysisManager::isSettled(const char* step) const {
    auto it = stepSettledAt_.find(step);
    return it != stepSettledAt_.end() && it->second == irVersion_;
}

bool AnalysisManager::verifiesSettled() {
    static const bool verify = kVerify.asBool();
    return verify;
}

void AnalysisManager::throwUnsettled(const char* transform, const CFG& cfg) {
    throw std::logic_error(std::string("AnalysisManager: ") + transform + " changed " + cfg.function->name.c_str() +
                           " after leaving the same IR alone: an edit in between did not invalidate, or it "
                           "reads something besides the function");
}

void AnalysisManager::invalidate() {
    ++irVersion_;
    cache_.clear();
}

void AnalysisManager::invalidateKeeping(uint32_t changed, const AnalysisId* keep) {
    ++irVersion_;
    // Attribute each liveness-affecting invalidation to the CFG pass that
    // triggered it (currentScope), so a redundant liveness rebuild can be
    // traced to the over-broad invalidate() site. The flag is read ONCE into
    // a function-local static -- every runTransform + manual invalidate routes
    // here, so per-call asBool() (singleton check + variant ops) would tax
    // production; a cached bool leaves just one predicted-not-taken branch.
    static const bool livenessTrace = kLivenessTrace.asBool();
    if (livenessTrace && (changed & (ChangeKind::Cfg | ChangeKind::Instrs))) {
        fprintf(stderr, "[INVAL] mask=%u scope=%s\n",
                changed, cfg_pass_timer::currentScope());
    }
    if (changed == ChangeKind::All && !keep) { cache_.clear(); return; }
    for (auto it = cache_.begin(); it != cache_.end(); ) {
        if ((it->second.affectedBy & changed) && !(keep && it->first == *keep))
            it = cache_.erase(it);
        else ++it;
    }
}
