#include <transphorm/cfg/cfg_debug.h>

#include <inphorm/ir_ops.h>               // opToString

#include <platphorm/flag_registry.h>     // isExactlyListed

#include <transphorm/ir_core.h>          // Function: dumpRawIrIfNamed's name filter
#include <transphorm/ir_instruction.h>   // Instruction: callArgsText's arguments; operandText
#include <transphorm/op_registry.h>      // OpRegistry::PHI
#include <transphorm/phorm_flags.h>   // kCfgDebug, kCfgDebugFn, kCapAudit

#include <transphorm/cfg/cfg.h>          // CFGBlock: callArgsText's predecessors; blockId

#include <cstdio>
#include <cstring>   // strstr (the cfg-debug-fn substring)
#include <string>

extern Flag kCfgDebugFnExact, kCfgDebugTag;

static const std::string& fnSubstringFilter() {
    static const std::string s = kCfgDebugFn.asStr();
    return s;
}

static const std::string& fnExactFilter() {
    static const std::string s = kCfgDebugFnExact.asStr();
    return s;
}

// Whether a function filter is set: cfg-debug-fn's substring or cfg-debug-fn-exact's names.
bool cfgDebugFnFiltered() {
    static const bool filtered = !fnSubstringFilter().empty() || !fnExactFilter().empty();
    return filtered;
}

// A function either filter selects (both set: either one). Only meaningful when filtered.
static bool fnSelected(const char* name) {
    if (!name) return false;
    if (!fnSubstringFilter().empty() && std::strstr(name, fnSubstringFilter().c_str()) != nullptr) return true;
    return !fnExactFilter().empty() && isExactlyListed(fnExactFilter(), name);
}

// The current function's selection is thread-local so parallel workers each track their own
// lowering target, and decided once at the function's entry rather than at every print:
// cfgDebugActive() is the gate consulted by every CFG debug print.
static thread_local bool g_cfgDebugFnSelected = false;

void setCfgDebugFn(const char* name) {
    g_cfgDebugFnSelected = fnSelected(name);
}

bool cfgDebugActive() {
    if (!kCfgDebug) return false;
    return !cfgDebugFnFiltered() || g_cfgDebugFnSelected;
}

bool cfgDebugTagActive(const char* tag) {
    if (!cfgDebugActive()) return false;
    static const std::string tags = kCfgDebugTag.asStr();
    return tags.empty() || isExactlyListed(tags, tag);
}

// Takes the name explicitly (the caller has cfg.function->name) rather than the
// thread-local selection, which is only set when kCfgDebug is on.
bool cfgDebugFnMatches(const char* fnName) {
    return !cfgDebugFnFiltered() || fnSelected(fnName);
}

void cfgReportCapExhausted(const char* pass, const char* fnName, int used, int cap) {
    static const bool on = kCapAudit.asBool();
    if (!on) return;
    fprintf(stderr, "[CAP] %s %s exhausted %d/%d rounds\n",
            pass, fnName ? fnName : "?", used, cap);
}

void cfgReportFixpoint(const char* pass, const char* fnName,
                       int sweeps, long long meetSteps, size_t blocks) {
    static const bool on = kCapAudit.asBool();
    if (!on) return;
    fprintf(stderr, "[FIX] %s %s blocks=%zu sweeps=%d meetSteps=%lld\n",
            pass, fnName ? fnName : "?", blocks, sweeps, meetSteps);
}

std::string callArgsText(const Instruction& in, const CFGBlock& blk) {
    std::string out;
    if (in.callArgs.empty()) return out;
    out += "  args=[";
    for (size_t a = 0; a < in.callArgs.size(); ++a) {
        if (a) out += ",";
        out += in.callArgs[a] == NO_REG ? std::string("no_reg")
                                        : "v" + std::to_string(static_cast<int>(in.callArgs[a].num()));
    }
    out += "]";
    if (in.op == OpRegistry::PHI) {
        out += " preds=[";
        for (size_t p = 0; p < blk.predecessors.size(); ++p) {
            if (p) out += ",";
            out += "b" + std::to_string(blk.predecessors[p]->id);
        }
        out += "]";
    }
    return out;
}

void dumpRawIrIfNamed(const CFG& cfg, const char* tag, const std::string& fnFilter) {
    if (fnFilter.empty() || !cfg.function) return;
    if (std::string(cfg.function->name.c_str()).find(fnFilter) == std::string::npos) return;
    fprintf(stderr, "[%s] === %s ===\n", tag, cfg.function->name.c_str());
    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        fprintf(stderr, "[%s] %s:\n", tag, blockId(blk.get()).c_str());
        size_t i = 0;
        for (const auto& in : blk->irBlock->instructions) {
            // PHI/CALL inputs live in callArgs, not rs1/rs2.
            fprintf(stderr, "[%s]   [%zu] %s rd=%d rs1=%d rs2=%d imm=%lld %s%s\n", tag, i++,
                    opToString(in.op), (int)in.rd.num(), (int)in.rs1.num(), (int)in.rs2.num(),
                    (long long)in.imm, operandText(in).c_str(), callArgsText(in, *blk).c_str());
        }
    }
}
