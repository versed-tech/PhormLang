#pragma once

// ============================================================================
// transphorm/build_settings.h -- the settings a module is compiled under
// ============================================================================
//
// One list says how this run compiles a module: the resolved target, then every override that
// changes the code (moduleOutputOverrides). It is used three ways:
//   - the pmod's NAME carries a fingerprint of the overrides, and nothing when there are none:
//     a module compiled the way this machine compiles by default has a plain name, whatever the
//     machine (moduleOverridesFingerprint);
//   - the whole list is written in the pmod, readable (SECTION_BUILD_SETTINGS), and printed by
//     `--flag list-pmods=PATH`;
//   - its 64-bit hash is in the pmod's header, and a pmod whose hash is not this run's is
//     recompiled: another machine's default target, or two override sets whose 32-bit name
//     fingerprints are equal.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct TargetIsa;

// The part of `target` that is not `hostDefault`, what `isa=auto` and `vector-width=auto` give on
// this machine: "isa=v3", "vector-width=256". Empty where the two agree, however the flags spell it.
std::vector<std::string> targetOverrides(const TargetIsa& target, const TargetIsa& hostDefault);

// This run's overrides: its targetOverrides, then FlagRegistry::moduleOutputOverrides.
std::vector<std::string> moduleOverrides();

// 32 bits over `overrides`, for the pmod's name; 0 only for an empty list.
uint32_t moduleOverridesFingerprint(const std::vector<std::string>& overrides);

// The settings as the pmod stores them, one line each: "target isa=v3", "target vector-width=256",
// "target extras=AVXVNNI", then "override NAME=value" per override.
std::string buildSettingsText(const TargetIsa& target, const std::vector<std::string>& overrides);

// This run's buildSettingsText.
std::string currentBuildSettings();

// The hash of a buildSettingsText that PmodHeader::settingsHash holds.
uint64_t buildSettingsHash(const std::string& text);

// A buildSettingsText on one line, for a listing or a message: "v3 256 AVXVNNI; omit-fp=false".
std::string buildSettingsSummary(const std::string& text);

// `--flag list-pmods=PATH`: a line per pmod, `<file><TAB><buildSettingsSummary>`, for the pmod at
// `path` or every pmod in that folder, sorted by name. Throws when there is none to list.
std::string listBuildSettings(const std::filesystem::path& path);
