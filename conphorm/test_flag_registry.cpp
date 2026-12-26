// Unit tests for the flag registry (inphorm/flag_registry.{h,cpp}).
// The flags below are file-scope statics that self-register into the process
// singleton at static-init -- they exist only in the conphorm binary, not in the
// compiler. FlagRegistry::init() (conphorm's main) has already run by test time,
// so the throw-before-init guard is satisfied.

#include <platphorm/flag_registry.h>

#include <transphorm/comptime_defines.h>
#include <transphorm/module_format.h>    // BuiltinTypeId (TYPE_BOOL / TYPE_INT / TYPE_CHARPTR / ...)

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>   // RestoreDefinesOnExit

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Portable environment set/unset: an empty value removes the variable (matching
// the MSVC `_putenv_s(name, "")` removal semantics the tests rely on).
static void setTestEnv(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (value && value[0] != '\0') { setenv(name, value, 1); }
    else                          { unsetenv(name); }
#endif
}

static Flag tfBool{"selftest-bool", FlagTier::Debug,    CacheImpact::RuntimeOnly,  false, "selftest bool"};
static Flag tfInt {"selftest-int",  FlagTier::Debug,    CacheImpact::RuntimeOnly,  7,     "selftest int"};
static Flag tfStr {"selftest-str",  FlagTier::Debug,    CacheImpact::RuntimeOnly,  "hi",  "selftest string"};
static Flag tfMod {"selftest-mod",  FlagTier::Internal, CacheImpact::ModuleOutput, false, "selftest codegen flag"};
static Flag tfForce{"selftest-force", FlagTier::Internal, CacheImpact::ForcesRecompile, false, "selftest recompile-forcing flag"};

TEST_CASE("flags: variant types + typed reads", "[flags]") {
    REQUIRE(tfBool.isBool());
    REQUIRE_FALSE(tfInt.isBool());
    REQUIRE(tfBool.asBool() == false);
    REQUIRE(static_cast<bool>(tfBool) == false);   // explicit operator bool
    REQUIRE(tfInt.asInt() == 7);
    REQUIRE(tfStr.asStr() == "hi");
}

TEST_CASE("flags: setFromString bool rule", "[flags]") {
    tfBool.setFromString("1");     REQUIRE(tfBool.asBool());
    tfBool.setFromString("0");     REQUIRE_FALSE(tfBool.asBool());
    tfBool.setFromString("false"); REQUIRE_FALSE(tfBool.asBool());
    tfBool.setFromString("off");   REQUIRE_FALSE(tfBool.asBool());
    tfBool.setFromString("no");    REQUIRE_FALSE(tfBool.asBool());
    tfBool.setFromString("");      REQUIRE(tfBool.asBool());   // present-but-empty -> true
    tfBool.setFromString("yes");   REQUIRE(tfBool.asBool());
    tfBool.resetToDefault();       REQUIRE_FALSE(tfBool.asBool());
}

TEST_CASE("flags: tag mismatch throws", "[flags]") {
    REQUIRE_THROWS_AS(tfBool.asInt(), std::runtime_error);
    REQUIRE_THROWS_AS(tfInt.asStr(),  std::runtime_error);
    REQUIRE_THROWS_AS(tfStr.asBool(), std::runtime_error);
}

TEST_CASE("flags: applySpec (aggregate parse)", "[flags]") {
    FlagRegistry::instance().applySpec("selftest-int=42,selftest-str=world,selftest-bool");
    REQUIRE(tfInt.asInt() == 42);
    REQUIRE(tfStr.asStr() == "world");
    REQUIRE(tfBool.asBool());
    // value with an '=' inside survives (split on first '=' only)
    FlagRegistry::instance().applySpec("selftest-str=a=b");
    REQUIRE(tfStr.asStr() == "a=b");
    tfInt.resetToDefault(); tfStr.resetToDefault(); tfBool.resetToDefault();
}

TEST_CASE("flags: env name derivation", "[flags]") {
    REQUIRE(flagEnvName("skip-cse") == "PHORM_SKIP_CSE");
    REQUIRE(tfBool.envName() == "PHORM_SELFTEST_BOOL");
}

TEST_CASE("flags: reload from env", "[flags]") {
    setTestEnv("PHORM_SELFTEST_INT", "99");
    tfInt.reload();
    REQUIRE(tfInt.asInt() == 99);
    setTestEnv("PHORM_SELFTEST_INT", "");   // remove -> reload resets to default
    tfInt.reload();
    REQUIRE(tfInt.asInt() == 7);
}

// A flags file in this PROCESS's scratch directory.
//
// NOT `getenv("TEMP")` plus a fixed leaf. That path is shared by every process on the
// machine, and `std::ofstream f(path)` TRUNCATES on open -- so a second conphorm
// sitting in the window between another's truncate and its write reads an EMPTY file,
// applies no flags, and sees the flag's default instead -- with the gate's
// configurations run concurrently, legs fail here with `7 == 42`, 7 being tfInt's
// default. testTempDir() is per-process, so the leaf name can stay fixed and readable.
static std::string tmpFlagsPath() {
    return (testTempDir() / "phorm_flagcfg_test.flags").string();
}

TEST_CASE("flags: config file expands into the registry", "[flags]") {
    std::string path = tmpFlagsPath();
    {
        std::ofstream f(path);
        f << "# a comment line\n"
             "\n"                          // blank
             "  selftest-int=42\n"         // leading whitespace tolerated
             "selftest-str=world\n"
             "--selftest-bool\n";          // leading '--' tolerated; bool presence
    }
    FlagRegistry::instance().applyConfigFile(path);
    REQUIRE(tfInt.asInt() == 42);
    REQUIRE(tfStr.asStr() == "world");
    REQUIRE(tfBool.asBool());
    tfInt.resetToDefault(); tfStr.resetToDefault(); tfBool.resetToDefault();
    std::remove(path.c_str());
}

TEST_CASE("flags: missing config file throws", "[flags]") {
    REQUIRE_THROWS_AS(
        FlagRegistry::instance().applyConfigFile("no_such_phorm_config_xyz.flags"),
        std::runtime_error);
}

TEST_CASE("flags: direct per-flag CLI tokens", "[flags]") {
    auto& R = FlagRegistry::instance();
    bool consumed = true;

    // --NAME=value (int, inline) -> no next-token consumed
    REQUIRE(R.applyDirectFlag("--selftest-int=55", nullptr, consumed));
    REQUIRE(tfInt.asInt() == 55);
    REQUIRE_FALSE(consumed);

    // --NAME value (non-bool) -> consumes the following token
    REQUIRE(R.applyDirectFlag("--selftest-int", "63", consumed));
    REQUIRE(tfInt.asInt() == 63);
    REQUIRE(consumed);

    // --NAME (bool) -> presence-true, does NOT consume the next token
    tfBool.resetToDefault();
    REQUIRE(R.applyDirectFlag("--selftest-bool", "ignored", consumed));
    REQUIRE(tfBool.asBool());
    REQUIRE_FALSE(consumed);

    // --NAME=0 (bool, explicit)
    REQUIRE(R.applyDirectFlag("--selftest-bool=0", nullptr, consumed));
    REQUIRE_FALSE(tfBool.asBool());

    // unknown flag -> not applied; caller passes it through
    REQUIRE_FALSE(R.applyDirectFlag("--not-a-real-flag", nullptr, consumed));

    tfInt.resetToDefault(); tfStr.resetToDefault(); tfBool.resetToDefault();
}

TEST_CASE("defines: literal type inference -> BuiltinTypeId", "[flags][defines]") {
    RestoreDefinesOnExit _restoreDefines;
    auto& D = ComptimeDefineRegistry::instance();
    D.clear();

    D.defineOne("windows");            // presence-only
    D.defineOne("version=11");         // int
    D.defineOne("magic=0xDEAD");       // hex int
    D.defineOne("ratio=3.14");         // double
    D.defineOne("scale=2.5f");         // float
    D.defineOne("debug=true");         // bool
    D.defineOne("flavor=\"win\"");     // char* (quoted)
    D.defineOne("brand=bare");         // char* (bare token)

    REQUIRE(D.size() == 8);
    REQUIRE(D.contains("windows"));
    REQUIRE_FALSE(D.get("windows")->hasValue);            // presence carries no value
    REQUIRE(D.get("version")->hasValue);
    REQUIRE(D.get("version")->typeId == TYPE_INT);
    REQUIRE(D.get("version")->i == 11);
    REQUIRE(D.get("magic")->i == 0xDEAD);
    REQUIRE(D.get("ratio")->typeId == TYPE_F64);
    REQUIRE(D.get("ratio")->d == Approx(3.14));
    REQUIRE(D.get("scale")->typeId == TYPE_F32);
    REQUIRE(D.get("scale")->d == Approx(2.5));
    REQUIRE(D.get("debug")->typeId == TYPE_BOOL);
    REQUIRE(D.get("debug")->b == true);
    REQUIRE(D.get("flavor")->typeId == TYPE_CHARPTR);     // first-class char* id
    REQUIRE(D.get("flavor")->s == "win");
    REQUIRE(D.get("brand")->typeId == TYPE_CHARPTR);
    REQUIRE(D.get("brand")->s == "bare");

    // last wins per name
    D.defineOne("version=22");
    REQUIRE(D.get("version")->i == 22);
    REQUIRE(D.size() == 8);   // override, not a new entry

    REQUIRE(D.get("no-such-define") == nullptr);
    REQUIRE_FALSE(D.contains("no-such-define"));

    D.clear();
}

TEST_CASE("defines: --define routes through FlagRegistry -> rebuildFromFlags", "[flags][defines]") {
    RestoreDefinesOnExit _restoreDefines;
    auto& R = FlagRegistry::instance();
    auto& D = ComptimeDefineRegistry::instance();
    R.clearRawDefines();
    D.clear();
    bool consumed = false;

    // Every delivery form funnels a raw spec into FlagRegistry::rawDefines():
    R.applyOne("define", "feature=true");                    // --flag / config line
    REQUIRE(R.applyDirectFlag("--define=version=11", nullptr, consumed));  // --define= inline
    REQUIRE_FALSE(consumed);
    REQUIRE(R.applyDirectFlag("--define", "linux", consumed));             // --define NAME (space)
    REQUIRE(consumed);
    R.applySpec("define=a=1,define=b");                       // --flags aggregate

    REQUIRE(R.rawDefines().size() == 5);

    // Nothing is typed until the transphorm registry rebuilds from the raw specs.
    D.rebuildFromFlags();
    REQUIRE(D.get("feature")->typeId == TYPE_BOOL);
    REQUIRE(D.get("feature")->b == true);
    REQUIRE(D.get("version")->i == 11);
    REQUIRE_FALSE(D.get("linux")->hasValue);                 // presence
    REQUIRE(D.get("a")->i == 1);
    REQUIRE_FALSE(D.get("b")->hasValue);

    R.clearRawDefines();
    D.clear();
}

TEST_CASE("defines: host platform bootstrap + override", "[flags][defines]") {
    auto& R = FlagRegistry::instance();
    auto& D = ComptimeDefineRegistry::instance();
    R.clearRawDefines();

    // Host default: PLATFORM is injected (like C _WIN32 / Rust cfg(windows)).
    D.rebuildFromFlags();
    REQUIRE(D.contains("PLATFORM"));
    REQUIRE(D.get("PLATFORM")->typeId == TYPE_CHARPTR);
    const std::string& host = D.get("PLATFORM")->s;
    REQUIRE((host == "Windows" || host == "Linux" || host == "MacOS"));

    // A --define / config entry overrides the host default (replays after it).
    R.applyOne("define", "PLATFORM=Linux");
    D.rebuildFromFlags();
    REQUIRE(D.get("PLATFORM")->s == "Linux");

    R.clearRawDefines();
    D.rebuildFromFlags();   // back to the host default
}

TEST_CASE("flags: the overrides that key the module cache", "[flags]") {
    auto& R = FlagRegistry::instance();
    tfMod.resetToDefault();
    // The baseline may hold entries if the ambient env overrides a REAL ModuleOutput
    // flag (e.g. the gate's framed-O2 config sets PHORM_OMIT_FP=0). So assert the
    // RELATIVE change from overriding selftest-mod, not an empty list.
    const std::vector<std::string> base = R.moduleOutputOverrides();
    // NB: intentionally NOT asserting !anyForcesRecompile() here -- a gate config
    // may ambiently set a ForcesRecompile flag (e.g. the [verify] config's
    // PHORM_VERIFY=1). Those are never listed anyway; only overridden
    // ModuleOutput flags are, which is exactly what this test exercises.
    tfMod.setFromString("1");
    const std::vector<std::string> with = R.moduleOutputOverrides();
    REQUIRE(with.size() == base.size() + 1);
    REQUIRE(std::count(with.begin(), with.end(), "selftest-mod=true") == 1);
    tfMod.resetToDefault();
    REQUIRE(R.moduleOutputOverrides() == base);    // reset -> back to ambient baseline
}

// A config file pins `no-inline=0`, the default: that builds what the unset flag builds, so
// it must share the plain pmods rather than key a variant of its own.
TEST_CASE("flags: a module-output flag set to its default keys no pmod variant", "[flags]") {
    auto& R = FlagRegistry::instance();
    tfMod.resetToDefault();
    const std::vector<std::string> base = R.moduleOutputOverrides();
    tfMod.setFromString("0");                    // PHORM_SELFTEST_MOD=0: set, to the default
    REQUIRE(tfMod.isOverridden());
    REQUIRE(R.moduleOutputOverrides() == base);
    tfMod.setFromString("1");
    REQUIRE(R.moduleOutputOverrides() != base);
    tfMod.resetToDefault();
}

TEST_CASE("flags: an opt-aware flag keys a pmod variant whenever it is set", "[flags]") {
    auto& R = FlagRegistry::instance();
    Flag* omitFp = R.find("omit-fp");
    REQUIRE(omitFp != nullptr);
    // The framed gate config sets omit-fp itself, and then its baseline is already keyed.
    if (omitFp->isOverridden()) {
        WARN("omit-fp is set ambiently; the unset baseline cannot be observed");
        return;
    }
    const std::vector<std::string> base = R.moduleOutputOverrides();
    const FlagOverride off("omit-fp", "0");      // the -O0 default, and still not the unset build's
    REQUIRE(R.moduleOutputOverrides() != base);
}

TEST_CASE("flags: a recompile-forcing flag set to its default forces nothing", "[flags]") {
    auto& R = FlagRegistry::instance();
    tfForce.resetToDefault();
    // A gate config may set a REAL ForcesRecompile flag (PHORM_VERIFY=1), which makes
    // the answer true whatever this flag does; the question is then unobservable here.
    if (R.anyForcesRecompile()) {
        WARN("an ambient ForcesRecompile flag is set; the default-value case cannot be observed");
        return;
    }
    tfForce.setFromString("0");                  // PHORM_..._FORCE=0: set, but OFF
    REQUIRE(tfForce.isOverridden());
    REQUIRE_FALSE(R.anyForcesRecompile());
    tfForce.setFromString("1");
    REQUIRE(R.anyForcesRecompile());
    tfForce.resetToDefault();
    REQUIRE_FALSE(R.anyForcesRecompile());
}
