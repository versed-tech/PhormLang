#include <transphorm/cfg/pass_outcome.h>

#include <transphorm/basic_block.h>
#include <transphorm/cfg_pass_timer.h>   // now_ns
#include <transphorm/ir_core.h>          // Function
#include <transphorm/ir_instruction.h>   // Instruction, operandDigest
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/cfg.h>

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

Flag kPassOutcomes{"pass-outcomes", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
                   "with compile-timings and timings-detail: per SSA pass, the runs and time that changed nothing"};
Flag kPassOutcomesCheck{"pass-outcomes-check", FlagTier::Debug, CacheImpact::RuntimeOnly, false,
                        "with pass-outcomes: digest the IR around each pass and count the wrong changed / unchanged answers"};
Flag kPassOutcomesFn{"pass-outcomes-fn", FlagTier::Debug, CacheImpact::RuntimeOnly, "",
                     "print each SSA pass run on a function whose name contains this: its own time, the analyses it built, and whether it changed anything"};

struct PassOutcome {
    uint64_t runs = 0;
    uint64_t unchangedRuns = 0;
    uint64_t unchangedOwnNs = 0;
    uint64_t unchangedAnalysisNs = 0;
    uint64_t unchangedLoopFreeNs = 0;   // of unchangedOwnNs: functions without a loop
    uint64_t unchangedRepeatNs = 0;     // of unchangedOwnNs: the IR this pass last left unchanged
    uint64_t changedOwnNs = 0;
    uint64_t changedAnalysisNs = 0;
    uint64_t saidChangedWasSame = 0;
    uint64_t saidSameWasChanged = 0;
};

static std::mutex g_outcomeMu;
static std::map<std::string, PassOutcome> g_outcomes;

static thread_local PassOutcomeScope* t_runningPass = nullptr;
static thread_local bool t_inAnalysis = false;
// Per pass, the digest of the IR it last left unchanged (pass-outcomes-check). Never cleared
// between functions: a digest covers block addresses, so another function's does not match.
// Built on first use, not at namespace scope: MSVC's map allocates when it is constructed, and
// every thread constructs those as it starts (ModuleLoader::loadedModules has the reason).
static std::map<std::string, uint64_t>& leftUnchanged() {
    thread_local std::map<std::string, uint64_t> digests;
    return digests;
}

// Every field a pass can change: the blocks in order, their edges in order (phi inputs are
// positional), and each instruction. Addresses stand for blocks and names, which is exact
// within one pass run.
static uint64_t digestOf(const CFG& cfg) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ULL; h ^= h >> 32; };
    auto mixReg = [&mix](VReg r) { mix(std::hash<VReg>{}(r)); mix(static_cast<uint64_t>(r.cls)); };
    auto mixPtr = [&mix](const void* p) { mix(reinterpret_cast<uintptr_t>(p)); };
    mix(static_cast<uint64_t>(cfg.function->stackSize));
    for (const auto& block : cfg.function->blocks) {
        if (!block) continue;
        mixPtr(block.get());
        for (const BasicBlock* s : block->successors) mixPtr(s);
        mix(block->successors.size());
        for (const BasicBlock* p : block->predecessors) mixPtr(p);
        mix(block->predecessors.size());
        for (const Instruction& in : block->instructions) {
            mix(static_cast<uint64_t>(in.op));
            for (VReg r : {in.rd, in.rs1, in.rs2, in.rs3, in.mask, in.callResult(), in.retValue()}) mixReg(r);
            mix(in.flags);
            mix(in.size);
            mix(static_cast<uint64_t>(in.evexBits));
            mix(static_cast<uint64_t>(in.imm));
            mix(static_cast<uint64_t>(in.xmmArgMask));
            mix(operandDigest(in.operand()));
            mix(static_cast<uint64_t>(in.asmBlockPayloadIdx()));
            mixPtr(in.targetBlock());
            mix(in.funcName().index());
            for (VReg r : in.callArgs) mixReg(r);
            mix(in.callArgs.size());
            for (const SwitchCaseEntry& c : in.switchCases()) {
                mix(static_cast<uint64_t>(c.caseValue));
                mixPtr(c.target);
            }
            mix(in.numStackArgs());
            mix(in.fieldTag());
        }
        mix(block->instructions.size());
    }
    return h;
}

static bool outcomesOn() {
    static const bool on = kPassOutcomes.asBool();
    return on;
}

static bool outcomesChecked() {
    static const bool on = kPassOutcomesCheck.asBool();
    return on;
}

static bool runsPrintedFor(const CFG& cfg) {
    static const std::string name = kPassOutcomesFn.asStr();
    return !name.empty() && std::string(cfg.function->name.c_str()).find(name) != std::string::npos;
}

PassOutcomeScope::PassOutcomeScope(const CFG& cfg_, const char* pass_)
    : cfg(cfg_), pass(pass_), printed(runsPrintedFor(cfg_)), active(printed || outcomesOn()) {
    if (!active) return;
    outer = t_runningPass;
    t_runningPass = this;
    enteredNs = cfg_pass_timer::now_ns();
    if (outcomesChecked()) digestBefore = digestOf(cfg);
    startNs = cfg_pass_timer::now_ns();
}

void PassOutcomeScope::finish(bool modified) {
    if (!active) return;
    const uint64_t ownNs = cfg_pass_timer::now_ns() - startNs - analysisNs - nestedNs;
    if (printed)
        std::fprintf(stderr, "[pass-run] %s own_us=%.1f analyses_us=%.1f nested_us=%.1f changed=%d\n", pass,
                     ownNs / 1e3, analysisNs / 1e3, nestedNs / 1e3, modified ? 1 : 0);
    const bool wrong = outcomesChecked() && (digestOf(cfg) != digestBefore) != modified;
    std::lock_guard<std::mutex> lk(g_outcomeMu);
    PassOutcome& o = g_outcomes[pass];
    ++o.runs;
    if (modified) {
        o.changedOwnNs += ownNs;
        o.changedAnalysisNs += analysisNs;
        if (wrong) ++o.saidChangedWasSame;
    } else {
        ++o.unchangedRuns;
        o.unchangedOwnNs += ownNs;
        o.unchangedAnalysisNs += analysisNs;
        if (cfg.loops.empty()) o.unchangedLoopFreeNs += ownNs;
        if (outcomesChecked()) {
            uint64_t& last = leftUnchanged()[pass];
            if (last == digestBefore) o.unchangedRepeatNs += ownNs;
            last = digestBefore;
        }
        if (wrong) ++o.saidSameWasChanged;
    }
}

PassOutcomeScope::~PassOutcomeScope() {
    if (!active) return;
    t_runningPass = outer;
    if (outer) outer->nestedNs += cfg_pass_timer::now_ns() - enteredNs;
}

AnalysisOutcomeScope::AnalysisOutcomeScope() : charged(t_inAnalysis ? nullptr : t_runningPass) {
    if (!charged) return;
    t_inAnalysis = true;
    startNs = cfg_pass_timer::now_ns();
}

AnalysisOutcomeScope::~AnalysisOutcomeScope() {
    if (!charged) return;
    charged->analysisNs += cfg_pass_timer::now_ns() - startNs;
    t_inAnalysis = false;
}

void printPassOutcomes() {
    std::lock_guard<std::mutex> lk(g_outcomeMu);
    if (g_outcomes.empty()) return;
    std::vector<std::pair<std::string, PassOutcome>> rows(g_outcomes.begin(), g_outcomes.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        return a.second.unchangedOwnNs > b.second.unchangedOwnNs;
    });
    PassOutcome total;
    for (const auto& [name, o] : rows) {
        total.runs += o.runs;
        total.unchangedRuns += o.unchangedRuns;
        total.unchangedOwnNs += o.unchangedOwnNs;
        total.unchangedAnalysisNs += o.unchangedAnalysisNs;
        total.unchangedLoopFreeNs += o.unchangedLoopFreeNs;
        total.unchangedRepeatNs += o.unchangedRepeatNs;
        total.changedOwnNs += o.changedOwnNs;
        total.changedAnalysisNs += o.changedAnalysisNs;
        total.saidChangedWasSame += o.saidChangedWasSame;
        total.saidSameWasChanged += o.saidSameWasChanged;
    }
    rows.insert(rows.begin(), {"(all SSA passes)", total});
    auto ms = [](uint64_t ns) { return static_cast<double>(ns) / 1e6; };
    fprintf(stderr, "  --- SSA pass outcomes, whole compile (own = without the cached analyses it built) ---\n");
    fprintf(stderr, "    %-28s %8s %10s %12s %12s %12s %12s %12s", "pass", "runs", "unchanged",
            "unch own ms", "no-loop ms", "unch anl ms", "chg own ms", "chg anl ms");
    if (outcomesChecked()) fprintf(stderr, " %10s %10s %10s", "repeat ms", "false chg", "missed chg");
    fprintf(stderr, "\n");
    for (const auto& [name, o] : rows) {
        fprintf(stderr, "    %-28s %8llu %10llu %12.1f %12.1f %12.1f %12.1f %12.1f", name.c_str(),
                (unsigned long long)o.runs, (unsigned long long)o.unchangedRuns,
                ms(o.unchangedOwnNs), ms(o.unchangedLoopFreeNs), ms(o.unchangedAnalysisNs), ms(o.changedOwnNs), ms(o.changedAnalysisNs));
        if (outcomesChecked())
            fprintf(stderr, " %10.1f %10llu %10llu", ms(o.unchangedRepeatNs), (unsigned long long)o.saidChangedWasSame,
                    (unsigned long long)o.saidSameWasChanged);
        fprintf(stderr, "\n");
    }
    g_outcomes.clear();
}
