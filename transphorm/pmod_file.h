#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

// A pmod on disk, read and published so that neither blocks the other across processes: a
// publish replaces an image by renaming a new one over it while other compilers may be reading
// the old one. Both halves are needed on Windows, whose classic rename-over refuses a target any
// handle has open ("Access is denied"): readers open with FILE_SHARE_DELETE (std::ifstream does
// not), and the publish renames with POSIX semantics, which replaces a file still open. A reader
// keeps reading the image it opened, as POSIX gives every open file.

// A pmod opened for reading. Every reader of a pmod on disk goes through this.
struct PmodReadFile {
    explicit PmodReadFile(const std::filesystem::path& path);
    ~PmodReadFile();
    PmodReadFile(const PmodReadFile&) = delete;
    PmodReadFile& operator=(const PmodReadFile&) = delete;

    bool ok() const;
    // The file's size in bytes, or -1 when it cannot be had.
    int64_t size() const;
    // `len` bytes at `off` into `dst`. False on a short read.
    bool read(uint64_t off, void* dst, size_t len) const;

#ifdef _WIN32
    void* handle_;   // HANDLE; INVALID_HANDLE_VALUE when not open
#else
    int fd_;         // -1 when not open
#endif
};

// Rename `from` (a complete temp) over `to`, atomically, whether or not `to` is open for reading
// elsewhere. False with `error` set (the system's message) when the rename was refused.
bool publishPmodFile(const std::filesystem::path& from, const std::filesystem::path& to,
                     std::string& error);
