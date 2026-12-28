#pragma once

#include <transphorm/opt_level.h>

#include <filesystem>

bool compileWasmFile(const std::filesystem::path& source, const std::filesystem::path& output,
                     OptLevel level);
