#include <transphorm/comptime_defines.h>

#include <platphorm/cpu_features.h>     // the extras' names (X86_HAS_<EXT>)
#include <platphorm/flag_registry.h>    // FlagRegistry::rawDefines

#include <transphorm/module_format.h>    // BuiltinTypeId (TYPE_BOOL / TYPE_INT / TYPE_F32 / ...)
#include <transphorm/target_isa.h>       // targetIsa: the target's defines

#include <cctype>
#include <cstdlib>
#include <string>

// Integer literal: optional sign, then decimal digits OR `0x` + hex digits.
static bool defLooksInt(const std::string& v) {
    if (v.empty()) return false;
    size_t i = 0;
    if (v[i] == '+' || v[i] == '-') ++i;
    if (i + 1 < v.size() && v[i] == '0' && (v[i + 1] == 'x' || v[i + 1] == 'X')) {
        i += 2;
        if (i >= v.size()) return false;
        for (; i < v.size(); ++i)
            if (!std::isxdigit(static_cast<unsigned char>(v[i]))) return false;
        return true;
    }
    if (i >= v.size()) return false;
    for (; i < v.size(); ++i)
        if (!std::isdigit(static_cast<unsigned char>(v[i]))) return false;
    return true;
}

// Float literal: numeric with a '.', an exponent, or a trailing 'f'/'F'.
static bool defLooksFloat(const std::string& v) {
    bool hasDigit = false, hasDot = false, hasExp = false;
    size_t i = 0;
    if (i < v.size() && (v[i] == '+' || v[i] == '-')) ++i;
    for (; i < v.size(); ++i) {
        char c = v[i];
        if (std::isdigit(static_cast<unsigned char>(c))) hasDigit = true;
        else if (c == '.') { if (hasDot || hasExp) return false; hasDot = true; }
        else if (c == 'e' || c == 'E') {
            if (hasExp || !hasDigit) return false;
            hasExp = true;
            if (i + 1 < v.size() && (v[i + 1] == '+' || v[i + 1] == '-')) ++i;
        }
        else if ((c == 'f' || c == 'F') && i == v.size() - 1) { /* trailing float suffix */ }
        else return false;
    }
    return hasDigit && (hasDot || hasExp || v.back() == 'f' || v.back() == 'F');
}

static ComptimeDefine parseDefineValue(const std::string& val, bool hasValue) {
    ComptimeDefine d;
    if (!hasValue) { d.hasValue = false; return d; }
    d.hasValue = true;
    if (val == "true")  { d.typeId = TYPE_BOOL; d.b = true;  return d; }
    if (val == "false") { d.typeId = TYPE_BOOL; d.b = false; return d; }
    if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {   // "text"
        d.typeId = TYPE_CHARPTR; d.s = val.substr(1, val.size() - 2); return d;
    }
    if (defLooksInt(val)) {
        d.typeId = TYPE_INT; d.i = std::strtoll(val.c_str(), nullptr, 0); return d;
    }
    if (defLooksFloat(val)) {
        d.typeId = (val.back() == 'f' || val.back() == 'F') ? TYPE_F32 : TYPE_F64;
        d.d = std::strtod(val.c_str(), nullptr);   // strtod ignores a trailing 'f'
        return d;
    }
    d.typeId = TYPE_CHARPTR; d.s = val;             // bare unquoted token
    return d;
}

ComptimeDefineRegistry& ComptimeDefineRegistry::instance() {
    static ComptimeDefineRegistry reg = [] {
        ComptimeDefineRegistry r;
        r.rebuildFromFlags();
        return r;
    }();
    return reg;
}

void ComptimeDefineRegistry::defineOne(const std::string& spec) {
    if (spec.empty()) return;
    size_t eq = spec.find('=');                     // NAME or NAME=value (first '=')
    std::string name = (eq == std::string::npos) ? spec : spec.substr(0, eq);
    bool hasVal = (eq != std::string::npos);
    std::string val = hasVal ? spec.substr(eq + 1) : std::string();
    defines_[name] = parseDefineValue(val, hasVal);  // last wins per name
}

// Host-injected platform define -- the standard compiler-provided target marker
// (like C's _WIN32, Rust's cfg(windows), Nim's defined(windows)). Modules gate
// with `#if (PLATFORM == "Windows")`; a cross-compile / CI overrides it with
// `--define=PLATFORM=Linux` or a config-file line (both replay AFTER this, so
// last-wins per name gives them precedence).
static const char* hostPlatformSpec() {
#if defined(_WIN32)
    return "PLATFORM=Windows";
#elif defined(__APPLE__)
    return "PLATFORM=MacOS";
#else
    return "PLATFORM=Linux";
#endif
}

void ComptimeDefineRegistry::defineTarget() {
    const TargetIsa& t = targetIsa();
    defineOne("X86_LEVEL=" + std::to_string(t.level));
    defineOne("VECTOR_WIDTH=" + std::to_string(t.vectorBits));
    for (int i = 0; i < kCpuFeatureCount; ++i) {
        const CpuFeature f = static_cast<CpuFeature>(i);
        if (cpuFeatureLevel(f) == 0 && ((t.extras >> i) & 1u))
            defineOne(std::string("X86_HAS_") + cpuFeatureName(f) + "=1");
    }
}

void ComptimeDefineRegistry::rebuildFromFlags() {
    defines_.clear();
    defineOne(hostPlatformSpec());                     // host default (overridable)
    defineTarget();                                    // the target's (overridable)
    for (const auto& spec : FlagRegistry::instance().rawDefines())
        defineOne(spec);                               // config < CLI, last wins
}

bool ComptimeDefineRegistry::contains(const std::string& name) const {
    return defines_.find(name) != defines_.end();
}

const ComptimeDefine* ComptimeDefineRegistry::get(const std::string& name) const {
    auto it = defines_.find(name);
    return it == defines_.end() ? nullptr : &it->second;
}

bool ComptimeDefineRegistry::resolveCondValue(const std::string& name, int64_t& out) const {
    auto it = defines_.find(name);
    if (it == defines_.end()) return false;
    const ComptimeDefine& d = it->second;
    if (!d.hasValue)                                out = 1;                 // presence -> true
    else if (d.typeId == TYPE_BOOL)                 out = d.b ? 1 : 0;
    else if (d.typeId == TYPE_INT)                  out = d.i;
    else if (d.typeId == TYPE_F32 || d.typeId == TYPE_F64) out = (d.d != 0.0) ? 1 : 0;
    else                                            out = 1;                 // char*/other -> truthy
    return true;
}
