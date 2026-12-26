#pragma once

// ============================================================================
// platphorm/cpu_features.h -- what this x86-64 CPU and its OS support
// ============================================================================
//
// The levels are the x86-64 psABI's (v1..v4), each a
// fixed feature list read whole: AVX2 alone does not imply FMA or BMI. The extensions
// in no level (AVX-VNNI, the later AVX-512 ones) are EXTRAS, read one by one. A level counts only when the OS
// also saves its register state (XCR0), read with XGETBV(0) after OSXSAVE is
// checked; XGETBV(1) is never used (it faults before Skylake).
//
// Reading the CPU (readCpuid) is apart from deciding what it means (decodeCpu), so a
// test can decode any CPU from its CPUID words.

#include <cstdint>
#include <string>

// The CPUID / XGETBV words detection reads; zero where the CPU has no such leaf.
struct CpuidWords {
    uint32_t maxLeaf    = 0;      // leaf 0 EAX
    uint32_t maxExtLeaf = 0;      // leaf 0x80000000 EAX
    uint32_t vendor[3]  = {};     // leaf 0 EBX, EDX, ECX: "GenuineIntel", "AuthenticAMD"
    uint32_t l1Eax      = 0;      // leaf 1: family / model / stepping
    uint32_t l1Ecx      = 0;
    uint32_t l1Edx      = 0;
    uint32_t l7Ebx      = 0;      // leaf 7 subleaf 0
    uint32_t l7Ecx      = 0;
    uint32_t l7Edx      = 0;
    uint32_t l71Eax     = 0;      // leaf 7 subleaf 1
    uint32_t e1Ecx      = 0;      // leaf 0x80000001
    uint32_t e1Edx      = 0;
    uint64_t xcr0       = 0;      // XGETBV(0); 0 when OSXSAVE is clear
};

// Every feature detection names: the four levels' lists and the extras. The table in
// cpu_features.cpp gives each its word, bits and level, in this order.
enum class CpuFeature : uint8_t {
    // v1, the x86-64 baseline
    Cmov, Cx8, Fpu, Fxsr, Mmx, Sse, Sse2, Syscall,
    // v2
    Cx16, LahfSahf, Popcnt, Sse3, Sse41, Sse42, Ssse3,
    // v3
    Avx, Avx2, Bmi1, Bmi2, F16c, Fma, Lzcnt, Movbe, Osxsave, OsYmmState,
    // v4
    Avx512f, Avx512bw, Avx512cd, Avx512dq, Avx512vl, OsZmmState,
    // extras: extensions in no level, each read on its own
    Avx512vbmi, Avx512vbmi2, Avx512vnni, Avx512bitalg, Avx512vpopcntdq, Avx512ifma,
    AvxVnni,    // VPDPBUSD in VEX: Alder Lake and later, Zen 5 and later
    Count
};
constexpr int kCpuFeatureCount = static_cast<int>(CpuFeature::Count);
static_assert(kCpuFeatureCount <= 64, "CpuInfo::present is one bit per feature");

// The highest psABI level this compiler knows.
constexpr int kMaxX86Level = 4;

// What a CPU supports, decoded.
struct CpuInfo {
    std::string vendor;          // the 12-character vendor string
    uint32_t    family   = 0;    // with the extended family folded in
    uint32_t    model    = 0;    // with the extended model folded in
    uint32_t    stepping = 0;
    uint64_t    present  = 0;    // bit f: CpuFeature f is present (an OS-state row: the OS saves it)
    int         level    = 0;    // the highest psABI level whose whole list is present, 0..4
    uint64_t    extras   = 0;    // the extras present that `level` allows, as `present` bits
    uint64_t    xcr0     = 0;

    bool has(CpuFeature f) const { return (present >> static_cast<int>(f)) & 1u; }
};

// The feature's name as the defines and messages spell it ("AVX2", "AVX512VBMI").
const char* cpuFeatureName(CpuFeature f);
// The level whose list holds `f` (1..4), or 0 for an extra.
int cpuFeatureLevel(CpuFeature f);
// The extras code for level `level` may use, as CpuInfo::present bits: each is encoded in the
// registers and prefixes of some level (the AVX-512 ones of v4, AVX-VNNI of v3).
uint64_t cpuExtrasAtLevel(int level);
// The names of a set of extras (CpuInfo::present bits), space-separated; "none" for an empty one.
std::string cpuExtrasNames(uint64_t extras);

// This CPU's words. The one function that executes CPUID / XGETBV.
CpuidWords readCpuid();
// What the words mean.
CpuInfo decodeCpu(const CpuidWords& w);
// This host's CpuInfo, read once.
const CpuInfo& hostCpu();

// The features of level `level` (1..4) that `cpu` lacks, space-separated; empty when it
// has the level.
std::string cpuMissingForLevel(const CpuInfo& cpu, int level);
// A listing of everything decoded, one fact a line (`--flag dump-cpu=1`).
std::string describeCpu(const CpuInfo& cpu);
