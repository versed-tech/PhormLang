#include <transphorm/cfg/analysis.h>

#include <transphorm/callable_registry.h>
#include <transphorm/cfg_pass_timer.h>   // currentScope ([INVAL] attribution)
#include <transphorm/phorm_flags.h>      // kLivenessTrace

#include <cstdio>

AnalysisManager::AnalysisManager(CallableRegistry& callables)
    : callables_(callables), types_(callables.types()) {}

void AnalysisManager::invalidateKeeping(uint32_t changed, const AnalysisId* keep) {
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
