// CPU feature detection (platphorm/cpu_features.h): the decoding of CPUID / XGETBV words
// into an x86-64 level and the AVX-512 extras, over CPUs built from their words (conphorm
// tools' cpuTest*), and the host's own answer.

#include <platphorm/cpu_features.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>   // cpuTestV3Words / cpuTestV4Words / cpuTestBit / cpuTestLeaf1Eax

#include <cstdint>
#include <string>

TEST_CASE("CPU features: a Zen 5 desktop decodes to v4 with its extras", "[cpu_features]") {
    // Family 0x1A = base 0xF + extended 0xB; model 0x44 (Granite Ridge).
    CpuidWords w = cpuTestV4Words("AuthenticAMD", cpuTestLeaf1Eax(0xB, 0x4, 0xF, 0x4, 0));
    w.l7Ebx |= cpuTestBit(21);                                            // IFMA
    // VBMI, VBMI2, VNNI, BITALG, VPOPCNTDQ
    w.l7Ecx |= cpuTestBit(1) | cpuTestBit(6) | cpuTestBit(11) | cpuTestBit(12) | cpuTestBit(14);
    const CpuInfo c = decodeCpu(w);
    CHECK(c.vendor == "AuthenticAMD");
    CHECK(c.family == 0x1A);
    CHECK(c.model == 0x44);
    CHECK(c.level == 4);
    CHECK(cpuMissingForLevel(c, 4).empty());
    for (CpuFeature f : {CpuFeature::Avx512vbmi, CpuFeature::Avx512vbmi2, CpuFeature::Avx512vnni,
                         CpuFeature::Avx512bitalg, CpuFeature::Avx512vpopcntdq, CpuFeature::Avx512ifma})
        CHECK(((c.extras >> static_cast<int>(f)) & 1u) == 1u);
}

TEST_CASE("CPU features: an Alder Lake decodes to v3 with no extras", "[cpu_features]") {
    // Family 6, model 0x9A = extended 0x9, base 0xA.
    const CpuInfo c = decodeCpu(cpuTestV3Words("GenuineIntel", cpuTestLeaf1Eax(0, 0x9, 0x6, 0xA, 3)));
    CHECK(c.vendor == "GenuineIntel");
    CHECK(c.family == 6);
    CHECK(c.model == 0x9A);
    CHECK(c.stepping == 3);
    CHECK(c.level == 3);
    CHECK(cpuMissingForLevel(c, 4) == "AVX512F AVX512BW AVX512CD AVX512DQ AVX512VL OS_ZMM_STATE");
    CHECK(c.extras == 0);
}

TEST_CASE("CPU features: AVX-VNNI is an extra from v3, the AVX-512 ones from v4", "[cpu_features]") {
    const uint64_t avxVnni = 1ull << static_cast<int>(CpuFeature::AvxVnni);
    const uint64_t avx512Vnni = 1ull << static_cast<int>(CpuFeature::Avx512vnni);
    CpuidWords w = cpuTestV3Words("GenuineIntel", cpuTestLeaf1Eax(0, 0x9, 0x6, 0xA, 3));
    w.l71Eax |= cpuTestBit(4);
    w.l7Ecx |= cpuTestBit(11);                           // AVX512_VNNI, without AVX-512
    CHECK(decodeCpu(w).extras == avxVnni);
    w.xcr0 = 0x3;                                        // the OS saves no YMM state: below v3
    CHECK(decodeCpu(w).extras == 0);
    CHECK((cpuExtrasAtLevel(3) & (avxVnni | avx512Vnni)) == avxVnni);
    CHECK((cpuExtrasAtLevel(4) & (avxVnni | avx512Vnni)) == (avxVnni | avx512Vnni));
    CHECK(cpuExtrasAtLevel(2) == 0);
}

TEST_CASE("CPU features: a level counts only when the OS saves its registers", "[cpu_features]") {
    const uint32_t eax = cpuTestLeaf1Eax(0, 0x9, 0x6, 0xA, 3);
    SECTION("AVX present, the OS saving no YMM state") {
        CpuidWords w = cpuTestV3Words("GenuineIntel", eax);
        w.xcr0 = 0x3;
        const CpuInfo c = decodeCpu(w);
        CHECK(c.level == 2);
        CHECK(cpuMissingForLevel(c, 3) == "OS_YMM_STATE");
    }
    SECTION("OSXSAVE clear: XGETBV is not executed, XCR0 reads 0") {
        CpuidWords w = cpuTestV3Words("GenuineIntel", eax);
        w.l1Ecx &= ~cpuTestBit(27);
        w.xcr0 = 0;
        const CpuInfo c = decodeCpu(w);
        CHECK(c.level == 2);
        CHECK(cpuMissingForLevel(c, 3) == "OSXSAVE OS_YMM_STATE");
    }
    SECTION("AVX-512 present, the OS saving no ZMM state") {
        CpuidWords w = cpuTestV4Words("GenuineIntel", eax);
        w.l7Ecx |= cpuTestBit(1);                        // VBMI
        w.xcr0 = 0x7;
        const CpuInfo c = decodeCpu(w);
        CHECK(c.level == 3);
        CHECK(cpuMissingForLevel(c, 4) == "OS_ZMM_STATE");
        CHECK(c.extras == 0);                            // an extra counts only at v4
    }
}

TEST_CASE("CPU features: AVX2 alone is not v3", "[cpu_features]") {
    CpuidWords w = cpuTestV3Words("GenuineIntel", cpuTestLeaf1Eax(0, 0x9, 0x6, 0xA, 3));
    w.l1Ecx &= ~cpuTestBit(12);                          // FMA
    w.l7Ebx &= ~cpuTestBit(8);                           // BMI2
    const CpuInfo c = decodeCpu(w);
    CHECK(c.has(CpuFeature::Avx2));
    CHECK(c.level == 2);
    CHECK(cpuMissingForLevel(c, 3) == "BMI2 FMA");
}

TEST_CASE("CPU features: the table's names and levels", "[cpu_features]") {
    for (int i = 0; i < kCpuFeatureCount; ++i) {
        const CpuFeature f = static_cast<CpuFeature>(i);
        const int lvl = cpuFeatureLevel(f);
        CHECK(lvl >= 0);
        CHECK(lvl <= kMaxX86Level);
        for (int j = i + 1; j < kCpuFeatureCount; ++j)
            CHECK(std::string(cpuFeatureName(f)) != cpuFeatureName(static_cast<CpuFeature>(j)));
    }
    const CpuInfo none = decodeCpu(CpuidWords{});
    CHECK(none.level == 0);
    CHECK_THROWS(cpuMissingForLevel(none, 0));
    CHECK_THROWS(cpuMissingForLevel(none, kMaxX86Level + 1));
}

TEST_CASE("CPU features: the host is at least v3", "[cpu_features]") {
    // The JIT's code assumes AVX2, FMA and BMI on every machine it runs on.
    const CpuInfo& host = hostCpu();
    INFO(describeCpu(host));
    CHECK(host.level >= 3);
    CHECK(decodeCpu(readCpuid()).present == host.present);
}
