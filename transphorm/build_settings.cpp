#include <transphorm/build_settings.h>

#include <platphorm/cpu_features.h>    // hostCpu, cpuExtrasNames
#include <platphorm/flag_registry.h>   // moduleOutputOverrides
#include <platphorm/fnv1a.h>

#include <transphorm/module_format.h>   // SECTION_BUILD_SETTINGS
#include <transphorm/module_reader.h>   // readSection
#include <transphorm/target_isa.h>

#include <algorithm>
#include <sstream>
#include <stdexcept>

static const char kTargetPrefix[] = "target ";
static const char kOverridePrefix[] = "override ";

static std::string isaSetting(const TargetIsa& t) { return "isa=v" + std::to_string(t.level); }
static std::string widthSetting(const TargetIsa& t) { return "vector-width=" + std::to_string(t.vectorBits); }

std::vector<std::string> targetOverrides(const TargetIsa& target, const TargetIsa& hostDefault) {
    // The extras follow the level, so they are never an override of their own.
    std::vector<std::string> overrides;
    if (target.level != hostDefault.level) overrides.push_back(isaSetting(target));
    if (target.vectorBits != hostDefault.vectorBits) overrides.push_back(widthSetting(target));
    return overrides;
}

std::vector<std::string> moduleOverrides() {
    static const std::vector<std::string> ofTarget =
        targetOverrides(targetIsa(), resolveTargetIsa("auto", "auto", hostCpu()));
    std::vector<std::string> overrides = ofTarget;
    for (std::string& o : FlagRegistry::instance().moduleOutputOverrides()) overrides.push_back(std::move(o));
    return overrides;
}

uint32_t moduleOverridesFingerprint(const std::vector<std::string>& overrides) {
    if (overrides.empty()) return 0;
    std::string all;
    for (const std::string& o : overrides) all += o + "\n";
    const uint32_t fp = static_cast<uint32_t>(fnv1a64(all.data(), all.size()));
    return fp ? fp : 1;
}

std::string buildSettingsText(const TargetIsa& target, const std::vector<std::string>& overrides) {
    std::string text;
    for (const std::string& s : {isaSetting(target), widthSetting(target), "extras=" + cpuExtrasNames(target.extras)})
        text += kTargetPrefix + s + "\n";
    for (const std::string& o : overrides) text += kOverridePrefix + o + "\n";
    return text;
}

std::string currentBuildSettings() { return buildSettingsText(targetIsa(), moduleOverrides()); }

uint64_t buildSettingsHash(const std::string& text) { return fnv1a64(text.data(), text.size()); }

std::string buildSettingsSummary(const std::string& text) {
    std::string target, overrides;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind(kTargetPrefix, 0) == 0) {
            if (!target.empty()) target += ' ';
            target += line.substr(line.find('=') + 1);
        } else if (line.rfind(kOverridePrefix, 0) == 0) {
            overrides += (overrides.empty() ? "" : ", ") + line.substr(sizeof(kOverridePrefix) - 1);
        } else {
            // A setting's own value held a newline: the rest of the entry before it.
            (overrides.empty() ? target : overrides) += ' ' + line;
        }
    }
    return overrides.empty() ? target : target + "; " + overrides;
}

std::string listBuildSettings(const std::filesystem::path& path) {
    std::vector<std::filesystem::path> pmods;
    if (std::filesystem::is_directory(path)) {
        for (const auto& entry : std::filesystem::directory_iterator(path))
            if (entry.path().extension() == ".pmod") pmods.push_back(entry.path());
        std::sort(pmods.begin(), pmods.end());
    } else if (std::filesystem::exists(path)) {
        pmods.push_back(path);
    }
    if (pmods.empty()) throw std::runtime_error("no compiled modules at " + path.string());
    std::string out;
    for (const std::filesystem::path& pmod : pmods) {
        std::vector<uint8_t> bytes;
        const bool recorded = ModuleReader::readSection(pmod, SECTION_BUILD_SETTINGS, bytes);
        out += pmod.filename().string() + "\t" +
               (recorded ? buildSettingsSummary(std::string(bytes.begin(), bytes.end()))
                         : std::string("(no settings recorded: another compiler version's)")) + "\n";
    }
    return out;
}
