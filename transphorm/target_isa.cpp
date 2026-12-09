#include <transphorm/target_isa.h>

#include <platphorm/cpu_features.h>
#include <platphorm/flag_registry.h>
#include <platphorm/stack_danger.h>   // phormRaiseStackDangerLevel

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

extern Flag kIsa;           // phorm_flags.cpp: isa=v3|v4|auto
extern Flag kVectorWidth;   // phorm_flags.cpp: vector-width=256|512|auto

// `vector-width=auto` at v4, by core. First matching row wins; no row: 256.
struct VectorWidthRow {
    const char* vendor;
    uint32_t    family;
    uint32_t    modelLo;
    uint32_t    modelHi;
    int         bits;
    const char* source;
};

constexpr VectorWidthRow kVectorWidthTable[] = {
    {"AuthenticAMD", 0x1A, 0x40, 0x4F, 512,
     "Zen 5 desktop (Granite Ridge, beast's 9950X): a full 512-bit datapath; measured on beast in P3"},
    {"AuthenticAMD", 0x1A, 0x00, 0xFF, 256,
     "Zen 5 mobile and others: a 256-bit datapath on the mobile parts"},
    {"AuthenticAMD", 0x19, 0x00, 0xFF, 256,
     "Zen 4: gcc x86-tune.def avx512_split_regs (512-bit ops issue as two 256-bit halves)"},
    {"GenuineIntel", 0x06, 0x00, 0xFF, 256,
     "Intel AVX-512 cores: gcc x86-tune.def avx256_optimal, clang X86.td TuningPrefer256Bit"},
};

int autoVectorBits(const CpuInfo& cpu) {
    for (const VectorWidthRow& row : kVectorWidthTable)
        if (cpu.vendor == row.vendor && cpu.family == row.family && cpu.model >= row.modelLo &&
            cpu.model <= row.modelHi)
            return row.bits;
    return 256;
}

TargetIsa resolveTargetIsa(const std::string& isa, const std::string& vectorWidth, const CpuInfo& host) {
    TargetIsa t;
    if (isa == "auto")      t.level = host.level >= 4 ? 4 : 3;   // the host's best level (D3, P4c)
    else if (isa == "v3")   t.level = 3;
    else if (isa == "v4")   t.level = 4;
    else throw std::runtime_error("isa=" + isa + ": the levels are v3, v4 and auto");
    if (vectorWidth == "auto")     t.vectorBits = t.level >= 4 ? autoVectorBits(host) : 256;
    else if (vectorWidth == "256") t.vectorBits = 256;
    else if (vectorWidth == "512") t.vectorBits = 512;
    else throw std::runtime_error("vector-width=" + vectorWidth + ": the widths are 256, 512 and auto");
    if (t.vectorBits == 512 && t.level < 4)
        throw std::runtime_error("vector-width=512 needs isa=v4 (v3 has no 512-bit vectors)");
    // The extras key the pmod name and the defines, so a forced v4 and a detected one with
    // the same extras build the same thing (D4). A host without v4 has none to give.
    if (t.level >= 4 && host.level >= 4) t.extras = host.extras;
    return t;
}

const TargetIsa& targetIsa() {
    static const TargetIsa resolved = [] {
        const TargetIsa t = resolveTargetIsa(kIsa.asStr(), kVectorWidth.asStr(), hostCpu());
        const char* why = "the target ISA is resolved once per process";
        kIsa.freeze(why);
        kVectorWidth.freeze(why);
        phormRaiseStackDangerLevel(t.level);   // the margin the target's preserving thunk needs
        return t;
    }();
    return resolved;
}

std::string targetIsaNameComponent(const TargetIsa& isa) {
    if (isa.level == 3 && isa.vectorBits == 256 && isa.extras == 0) return "";
    char buf[48];
    std::snprintf(buf, sizeof(buf), "v%dw%de%llx.", isa.level, isa.vectorBits,
                  static_cast<unsigned long long>(isa.extras));
    return buf;
}

