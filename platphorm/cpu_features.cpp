#include <platphorm/cpu_features.h>

#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(_MSC_VER)
#include <intrin.h>      // __cpuidex, _xgetbv
#else
#include <cpuid.h>       // __get_cpuid_max, __cpuid_count
#endif

// Which CpuidWords field a feature's bits are in.
enum class CpuidWord : uint8_t { L1Ecx, L1Edx, L7Ebx, L7Ecx, L71Eax, E1Ecx, E1Edx, Xcr0 };

struct CpuFeatureRow {
    CpuFeature  feature;
    const char* name;
    CpuidWord   word;
    uint64_t    mask;    // every bit set in the word means present
    int         level;   // 1..4, or 0 for an extra
    int         extraFrom = 0;   // an extra's lowest level (cpuExtrasAtLevel); 0 for a level's own
};

// The psABI's lists (x86-64 psABI 1.0, section 3.1.1) and the extras, with the
// bits from the Intel SDM vol. 2A's CPUID table and the AMD APM vol. 3 (CPUID Fn8000_0001).
// The OS-state rows read XCR0: bits 1 and 2 (SSE and YMM state) for v3, 5..7 (opmask,
// ZMM_Hi256, Hi16_ZMM) for v4.
constexpr CpuFeatureRow kCpuFeatureTable[] = {
    {CpuFeature::Cmov,            "CMOV",            CpuidWord::L1Edx, 1ull << 15, 1},
    {CpuFeature::Cx8,             "CX8",             CpuidWord::L1Edx, 1ull << 8,  1},
    {CpuFeature::Fpu,             "FPU",             CpuidWord::L1Edx, 1ull << 0,  1},
    {CpuFeature::Fxsr,            "FXSR",            CpuidWord::L1Edx, 1ull << 24, 1},
    {CpuFeature::Mmx,             "MMX",             CpuidWord::L1Edx, 1ull << 23, 1},
    {CpuFeature::Sse,             "SSE",             CpuidWord::L1Edx, 1ull << 25, 1},
    {CpuFeature::Sse2,            "SSE2",            CpuidWord::L1Edx, 1ull << 26, 1},
    {CpuFeature::Syscall,         "SYSCALL",         CpuidWord::E1Edx, 1ull << 11, 1},
    {CpuFeature::Cx16,            "CX16",            CpuidWord::L1Ecx, 1ull << 13, 2},
    {CpuFeature::LahfSahf,        "LAHF_SAHF",       CpuidWord::E1Ecx, 1ull << 0,  2},
    {CpuFeature::Popcnt,          "POPCNT",          CpuidWord::L1Ecx, 1ull << 23, 2},
    {CpuFeature::Sse3,            "SSE3",            CpuidWord::L1Ecx, 1ull << 0,  2},
    {CpuFeature::Sse41,           "SSE4_1",          CpuidWord::L1Ecx, 1ull << 19, 2},
    {CpuFeature::Sse42,           "SSE4_2",          CpuidWord::L1Ecx, 1ull << 20, 2},
    {CpuFeature::Ssse3,           "SSSE3",           CpuidWord::L1Ecx, 1ull << 9,  2},
    {CpuFeature::Avx,             "AVX",             CpuidWord::L1Ecx, 1ull << 28, 3},
    {CpuFeature::Avx2,            "AVX2",            CpuidWord::L7Ebx, 1ull << 5,  3},
    {CpuFeature::Bmi1,            "BMI1",            CpuidWord::L7Ebx, 1ull << 3,  3},
    {CpuFeature::Bmi2,            "BMI2",            CpuidWord::L7Ebx, 1ull << 8,  3},
    {CpuFeature::F16c,            "F16C",            CpuidWord::L1Ecx, 1ull << 29, 3},
    {CpuFeature::Fma,             "FMA",             CpuidWord::L1Ecx, 1ull << 12, 3},
    {CpuFeature::Lzcnt,           "LZCNT",           CpuidWord::E1Ecx, 1ull << 5,  3},
    {CpuFeature::Movbe,           "MOVBE",           CpuidWord::L1Ecx, 1ull << 22, 3},
    {CpuFeature::Osxsave,         "OSXSAVE",         CpuidWord::L1Ecx, 1ull << 27, 3},
    {CpuFeature::OsYmmState,      "OS_YMM_STATE",    CpuidWord::Xcr0,  0x6,        3},
    {CpuFeature::Avx512f,         "AVX512F",         CpuidWord::L7Ebx, 1ull << 16, 4},
    {CpuFeature::Avx512bw,        "AVX512BW",        CpuidWord::L7Ebx, 1ull << 30, 4},
    {CpuFeature::Avx512cd,        "AVX512CD",        CpuidWord::L7Ebx, 1ull << 28, 4},
    {CpuFeature::Avx512dq,        "AVX512DQ",        CpuidWord::L7Ebx, 1ull << 17, 4},
    {CpuFeature::Avx512vl,        "AVX512VL",        CpuidWord::L7Ebx, 1ull << 31, 4},
    {CpuFeature::OsZmmState,      "OS_ZMM_STATE",    CpuidWord::Xcr0,  0xE0,       4},
    {CpuFeature::Avx512vbmi,      "AVX512VBMI",      CpuidWord::L7Ecx, 1ull << 1,  0, 4},
    {CpuFeature::Avx512vbmi2,     "AVX512VBMI2",     CpuidWord::L7Ecx, 1ull << 6,  0, 4},
    {CpuFeature::Avx512vnni,      "AVX512VNNI",      CpuidWord::L7Ecx, 1ull << 11, 0, 4},
    {CpuFeature::Avx512bitalg,    "AVX512BITALG",    CpuidWord::L7Ecx, 1ull << 12, 0, 4},
    {CpuFeature::Avx512vpopcntdq, "AVX512VPOPCNTDQ", CpuidWord::L7Ecx, 1ull << 14, 0, 4},
    {CpuFeature::Avx512ifma,      "AVX512IFMA",      CpuidWord::L7Ebx, 1ull << 21, 0, 4},
    {CpuFeature::AvxVnni,         "AVXVNNI",         CpuidWord::L71Eax, 1ull << 4, 0, 3},
};
static_assert(sizeof(kCpuFeatureTable) / sizeof(kCpuFeatureTable[0]) == kCpuFeatureCount,
              "one kCpuFeatureTable row per CpuFeature");

constexpr bool cpuFeatureTableInOrder() {
    for (int i = 0; i < kCpuFeatureCount; ++i)
        if (static_cast<int>(kCpuFeatureTable[i].feature) != i) return false;
    return true;
}
static_assert(cpuFeatureTableInOrder(), "kCpuFeatureTable rows are in CpuFeature order");

const CpuFeatureRow& cpuFeatureRow(CpuFeature f) {
    const int i = static_cast<int>(f);
    if (i < 0 || i >= kCpuFeatureCount)
        throw std::logic_error("cpuFeatureRow: CpuFeature " + std::to_string(i) + " out of range");
    return kCpuFeatureTable[i];
}

const char* cpuFeatureName(CpuFeature f) { return cpuFeatureRow(f).name; }
int cpuFeatureLevel(CpuFeature f) { return cpuFeatureRow(f).level; }

uint64_t cpuExtrasAtLevel(int level) {
    uint64_t bits = 0;
    for (const CpuFeatureRow& row : kCpuFeatureTable)
        if (row.level == 0 && row.extraFrom <= level) bits |= 1ull << static_cast<int>(row.feature);
    return bits;
}

uint64_t cpuidWordValue(const CpuidWords& w, CpuidWord word) {
    switch (word) {
    case CpuidWord::L1Ecx: return w.l1Ecx;
    case CpuidWord::L1Edx: return w.l1Edx;
    case CpuidWord::L7Ebx: return w.l7Ebx;
    case CpuidWord::L7Ecx: return w.l7Ecx;
    case CpuidWord::L71Eax: return w.l71Eax;
    case CpuidWord::E1Ecx: return w.e1Ecx;
    case CpuidWord::E1Edx: return w.e1Edx;
    case CpuidWord::Xcr0:  return w.xcr0;
    default: throw std::logic_error("cpuidWordValue: unhandled CpuidWord");
    }
}

void cpuidQuery(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(r[i]);
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
#endif
}

uint64_t xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    // Inline asm rather than _xgetbv, which would need the unit built with -mxsave.
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
}

CpuidWords readCpuid() {
    CpuidWords w;
    uint32_t r[4];
    cpuidQuery(0, 0, r);
    w.maxLeaf = r[0];
    w.vendor[0] = r[1];
    w.vendor[1] = r[3];
    w.vendor[2] = r[2];
    if (w.maxLeaf >= 1) {
        cpuidQuery(1, 0, r);
        w.l1Eax = r[0];
        w.l1Ecx = r[2];
        w.l1Edx = r[3];
    }
    if (w.maxLeaf >= 7) {
        cpuidQuery(7, 0, r);
        w.l7Ebx = r[1];
        w.l7Ecx = r[2];
        w.l7Edx = r[3];
        if (r[0] >= 1) {                       // leaf 7's EAX is its highest subleaf
            cpuidQuery(7, 1, r);
            w.l71Eax = r[0];
        }
    }
    cpuidQuery(0x80000000u, 0, r);
    w.maxExtLeaf = r[0];
    if (w.maxExtLeaf >= 0x80000001u) {
        cpuidQuery(0x80000001u, 0, r);
        w.e1Ecx = r[2];
        w.e1Edx = r[3];
    }
    // XGETBV is an invalid opcode unless the OS has set CR4.OSXSAVE.
    if (w.l1Ecx & (1u << 27)) w.xcr0 = xgetbv0();
    return w;
}

CpuInfo decodeCpu(const CpuidWords& w) {
    CpuInfo c;
    c.vendor.assign(reinterpret_cast<const char*>(w.vendor), sizeof(w.vendor));
    const uint32_t baseFamily = (w.l1Eax >> 8) & 0xF;
    const uint32_t baseModel  = (w.l1Eax >> 4) & 0xF;
    c.stepping = w.l1Eax & 0xF;
    c.family = baseFamily == 0xF ? baseFamily + ((w.l1Eax >> 20) & 0xFF) : baseFamily;
    c.model  = (baseFamily == 0x6 || baseFamily == 0xF) ? baseModel | (((w.l1Eax >> 16) & 0xF) << 4)
                                                        : baseModel;
    c.xcr0 = w.xcr0;
    for (const CpuFeatureRow& row : kCpuFeatureTable)
        if ((cpuidWordValue(w, row.word) & row.mask) == row.mask)
            c.present |= 1ull << static_cast<int>(row.feature);
    for (int lvl = 1; lvl <= kMaxX86Level && cpuMissingForLevel(c, lvl).empty(); ++lvl) c.level = lvl;
    c.extras = c.present & cpuExtrasAtLevel(c.level);
    return c;
}

const CpuInfo& hostCpu() {
    static const CpuInfo host = decodeCpu(readCpuid());
    return host;
}

std::string cpuMissingForLevel(const CpuInfo& cpu, int level) {
    if (level < 1 || level > kMaxX86Level)
        throw std::logic_error("cpuMissingForLevel: no x86-64 level " + std::to_string(level));
    std::string missing;
    for (const CpuFeatureRow& row : kCpuFeatureTable) {
        if (row.level == 0 || row.level > level || cpu.has(row.feature)) continue;
        if (!missing.empty()) missing += ' ';
        missing += row.name;
    }
    return missing;
}

std::string cpuExtrasNames(uint64_t extras) {
    std::string names;
    for (const CpuFeatureRow& row : kCpuFeatureTable) {
        if (row.level != 0 || !((extras >> static_cast<int>(row.feature)) & 1u)) continue;
        if (!names.empty()) names += ' ';
        names += row.name;
    }
    return names.empty() ? "none" : names;
}

std::string describeCpu(const CpuInfo& cpu) {
    char line[160];
    std::string out;
    std::snprintf(line, sizeof(line), "cpu: %s family 0x%X model 0x%X stepping %u\n", cpu.vendor.c_str(),
                  cpu.family, cpu.model, cpu.stepping);
    out += line;
    std::snprintf(line, sizeof(line), "x86-64 level: v%d\n", cpu.level);
    out += line;
    for (int lvl = 1; lvl <= kMaxX86Level; ++lvl) {
        const std::string missing = cpuMissingForLevel(cpu, lvl);
        out += "v" + std::to_string(lvl) + ": " + (missing.empty() ? "yes" : "no, missing " + missing) + "\n";
    }
    out += "extras: " + cpuExtrasNames(cpu.extras) + "\n";
    std::snprintf(line, sizeof(line), "xcr0: 0x%llX\n", static_cast<unsigned long long>(cpu.xcr0));
    out += line;
    return out;
}
