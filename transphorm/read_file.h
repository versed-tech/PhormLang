#pragma once

#include <filesystem>
#include <string>

// The whole of `path` into `out`, in one read. `textMode` opens it as a text file (on Windows
// "\r\n" reads as "\n"), the bytes a source is hashed and compiled from; otherwise the bytes as
// they are. False, with `out` empty, when the file cannot be opened or read.
bool readWholeFile(const std::filesystem::path& path, bool textMode, std::string& out);
