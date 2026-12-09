#pragma once

#include <filesystem>

// The running executable's own path (phorm.exe, conphorm.exe, ...), or an empty path when the
// OS will not say. Module search, the compiler hash and the AOT link line all locate files
// relative to it.
std::filesystem::path executablePath();
