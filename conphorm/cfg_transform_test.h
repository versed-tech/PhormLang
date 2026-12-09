#pragma once

// The shape most CFG-transform tests share: a program's main, built into a CFG, with one
// transform run over it.

#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>

// `source`'s main CFG on `rt` (REQUIREd to build) after transform `T`; `changed` says whether
// `T` reported modifying it.
template <typename T>
std::unique_ptr<CFG> mainCfgAfter(Runtime& rt, const char* source, bool& changed) {
    auto cfg = buildCFGForMain(rt, source);
    REQUIRE(cfg);
    AnalysisManager am(rt.callables);
    changed = am.runTransform<T>(*cfg);
    return cfg;
}

// The same, when the test does not ask whether anything changed.
template <typename T>
std::unique_ptr<CFG> mainCfgAfter(Runtime& rt, const char* source) {
    bool changed = false;
    return mainCfgAfter<T>(rt, source, changed);
}
