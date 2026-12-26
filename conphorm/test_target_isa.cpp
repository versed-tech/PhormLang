// The target ISA (transphorm/target_isa.h): `isa` / `vector-width` resolved against a host,
// the width table, the refusals, and the freeze that makes the process's value final.

#include <platphorm/cpu_features.h>
#include <platphorm/flag_registry.h>   // FlagOverride: refused once the target is resolved

#include <transphorm/build_settings.h>     // the target's overrides and what a module records
#include <transphorm/comptime_defines.h>   // the target's defines
#include <transphorm/phorm_runtime.h>      // Runtime: a program reading them
#include <transphorm/target_isa.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>   // cpuTestV3Words / cpuTestV4Words / cpuTestBit / cpuTestLeaf1Eax, RestoreDefinesOnExit

#include <stdexcept>
#include <string>
#include <vector>

// Alder Lake (family 6, model 0x9A): v3.
CpuInfo targetIsaTestV3Host() {
    return decodeCpu(cpuTestV3Words("GenuineIntel", cpuTestLeaf1Eax(0, 0x9, 0x6, 0xA, 3)));
}

// A Zen 5 desktop (family 0x1A, model 0x44) with VBMI: v4.
CpuInfo targetIsaTestZen5Host() {
    CpuidWords w = cpuTestV4Words("AuthenticAMD", cpuTestLeaf1Eax(0xB, 0x4, 0xF, 0x4, 0));
    w.l7Ecx |= cpuTestBit(1);
    return decodeCpu(w);
}

TEST_CASE("Target ISA: auto is the host's best level, at its core's width", "[target_isa]") {
    SECTION("a v3 host: v3 at 256 bits") {
        const TargetIsa t = resolveTargetIsa("auto", "auto", targetIsaTestV3Host());
        CHECK(t.level == 3);
        CHECK(t.vectorBits == 256);
        CHECK(t.extras == 0);
    }
    SECTION("a Zen 5 desktop: v4 at 512 bits with its extras, as v4 forced") {
        const CpuInfo host = targetIsaTestZen5Host();
        const TargetIsa t = resolveTargetIsa("auto", "auto", host);
        CHECK(t.level == 4);
        CHECK(t.vectorBits == 512);
        CHECK(t.extras == host.extras);
        CHECK(buildSettingsText(t, {}) == buildSettingsText(resolveTargetIsa("v4", "auto", host), {}));
    }
}

TEST_CASE("Target ISA: v4 forced", "[target_isa]") {
    SECTION("on a v4 host: the width by core, the host's extras") {
        const CpuInfo host = targetIsaTestZen5Host();
        const TargetIsa t = resolveTargetIsa("v4", "auto", host);
        CHECK(t.level == 4);
        CHECK(t.vectorBits == 512);
        CHECK(t.extras == host.extras);
        CHECK(t.extras != 0);
        CHECK(resolveTargetIsa("v4", "256", host).vectorBits == 256);
    }
    SECTION("above a v3 host: resolved as asked, no extras") {
        const TargetIsa t = resolveTargetIsa("v4", "auto", targetIsaTestV3Host());
        CHECK(t.level == 4);
        CHECK(t.vectorBits == 256);        // the Intel row
        CHECK(t.extras == 0);
    }
}

TEST_CASE("Target ISA: a target keeps the host's extras its level allows", "[target_isa]") {
    const uint64_t avxVnni = 1ull << static_cast<int>(CpuFeature::AvxVnni);
    CpuidWords w = cpuTestV4Words("AuthenticAMD", cpuTestLeaf1Eax(0xB, 0x4, 0xF, 0x4, 0));
    w.l7Ecx |= cpuTestBit(11);                           // AVX512_VNNI
    w.l71Eax |= cpuTestBit(4);                           // AVX-VNNI
    const CpuInfo host = decodeCpu(w);
    CHECK(resolveTargetIsa("v4", "auto", host).extras == host.extras);
    CHECK(resolveTargetIsa("v3", "auto", host).extras == avxVnni);
}

TEST_CASE("Target ISA: the auto width by core", "[target_isa]") {
    CHECK(autoVectorBits(targetIsaTestZen5Host()) == 512);
    CHECK(autoVectorBits(targetIsaTestV3Host()) == 256);
    // Zen 5 mobile (Strix Point, model 0x24) and Zen 4 (family 0x19) split or narrow 512.
    CHECK(autoVectorBits(decodeCpu(cpuTestV4Words("AuthenticAMD", cpuTestLeaf1Eax(0xB, 0x2, 0xF, 0x4, 0)))) == 256);
    CHECK(autoVectorBits(decodeCpu(cpuTestV4Words("AuthenticAMD", cpuTestLeaf1Eax(0xA, 0x6, 0xF, 0x1, 0)))) == 256);
}

TEST_CASE("Target ISA: values neither flag accepts", "[target_isa]") {
    const CpuInfo host = targetIsaTestZen5Host();
    CHECK_THROWS_AS(resolveTargetIsa("v5", "auto", host), std::runtime_error);
    CHECK_THROWS_AS(resolveTargetIsa("v4", "1024", host), std::runtime_error);
    CHECK_THROWS_AS(resolveTargetIsa("v3", "512", host), std::runtime_error);
    CHECK_THROWS_AS(resolveTargetIsa("auto", "512", targetIsaTestV3Host()), std::runtime_error);
}

// What the flags resolve to against `host`, less what that host builds for by default.
std::vector<std::string> targetIsaTestOverrides(const char* isa, const char* width, const CpuInfo& host) {
    return targetOverrides(resolveTargetIsa(isa, width, host), resolveTargetIsa("auto", "auto", host));
}

TEST_CASE("Target ISA: only a target that is not the machine's default is an override", "[target_isa]") {
    using List = std::vector<std::string>;
    const CpuInfo v3 = targetIsaTestV3Host(), zen5 = targetIsaTestZen5Host();
    CHECK(targetIsaTestOverrides("auto", "auto", v3).empty());
    CHECK(targetIsaTestOverrides("v3", "256", v3).empty());
    CHECK(targetIsaTestOverrides("auto", "auto", zen5).empty());
    CHECK(targetIsaTestOverrides("v4", "512", zen5).empty());
    CHECK(targetIsaTestOverrides("v4", "auto", v3) == List{"isa=v4"});
    CHECK(targetIsaTestOverrides("auto", "256", zen5) == List{"vector-width=256"});
    CHECK(targetIsaTestOverrides("v3", "auto", zen5) == List{"isa=v3", "vector-width=256"});
    // The registry's list leaves these flags to the name's opt prefix and to targetOverrides.
    for (const char* name : {"opt-level", "isa", "vector-width"})
        CHECK(keyedOutsideOverrides(*FlagRegistry::instance().find(name)));
    CHECK_FALSE(keyedOutsideOverrides(*FlagRegistry::instance().find("omit-fp")));
}

TEST_CASE("Target ISA: the settings a module records", "[target_isa]") {
    const TargetIsa z = resolveTargetIsa("auto", "auto", targetIsaTestZen5Host());
    const std::string plain = buildSettingsText(z, {});
    CHECK(plain == "target isa=v4\ntarget vector-width=512\ntarget extras=AVX512VBMI\n");
    CHECK(buildSettingsSummary(plain) == "v4 512 AVX512VBMI");
    const std::string with = buildSettingsText(z, {"omit-fp=0", "define X=1"});
    CHECK(buildSettingsSummary(with) == "v4 512 AVX512VBMI; omit-fp=0, define X=1");
    CHECK(buildSettingsHash(with) != buildSettingsHash(plain));
    // No override, no fingerprint in the name.
    CHECK(moduleOverridesFingerprint({}) == 0);
    CHECK(moduleOverridesFingerprint({"omit-fp=0"}) != 0);
    CHECK(moduleOverridesFingerprint({"omit-fp=0"}) != moduleOverridesFingerprint({"omit-fp=1"}));
}

TEST_CASE("Target ISA: the target's comptime defines", "[target_isa][defines]") {
    const TargetIsa& t = targetIsa();
    const ComptimeDefineRegistry& D = ComptimeDefineRegistry::instance();
    REQUIRE(D.get("X86_LEVEL"));
    CHECK(D.get("X86_LEVEL")->i == t.level);
    REQUIRE(D.get("VECTOR_WIDTH"));
    CHECK(D.get("VECTOR_WIDTH")->i == t.vectorBits);
    CHECK(D.contains("X86_HAS_AVX512VBMI") == (((t.extras >> static_cast<int>(CpuFeature::Avx512vbmi)) & 1u) != 0));

    Runtime rt;
    auto result = rt.run(R"(
function main() -> int {
#if (X86_LEVEL == 4 && VECTOR_WIDTH >= 256)
    return 4;
#else
#if (X86_LEVEL == 3 && VECTOR_WIDTH == 256)
    return 3;
#else
    return 0;
#endif
#endif
}
)", g_testOptLevel);
    REQUIRE(result.has_value());
    CHECK(*result == t.level);
}

TEST_CASE("Target ISA: a --define overrides a target define", "[target_isa][defines]") {
    RestoreDefinesOnExit restore;
    FlagRegistry::instance().clearRawDefines();
    FlagRegistry::instance().applyOne("define", "X86_LEVEL=4");
    FlagRegistry::instance().applyOne("define", "X86_HAS_AVX512VBMI");
    ComptimeDefineRegistry::instance().rebuildFromFlags();
    CHECK(ComptimeDefineRegistry::instance().get("X86_LEVEL")->i == 4);
    CHECK(ComptimeDefineRegistry::instance().contains("X86_HAS_AVX512VBMI"));
}

TEST_CASE("Target ISA: resolved once per process, the flags then frozen", "[target_isa]") {
    // conphorm's main resolved it, as phorm's does.
    targetIsa();
    CHECK_THROWS_AS(FlagOverride("isa", "v4"), std::runtime_error);
    CHECK_THROWS_AS(FlagOverride("vector-width", "512"), std::runtime_error);
}
