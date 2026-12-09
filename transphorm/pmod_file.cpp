#include <transphorm/pmod_file.h>

#include <system_error>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstring>
#include <vector>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _WIN32

// FILE_SHARE_DELETE: without it a publish's POSIX rename over this file is refused as well.
PmodReadFile::PmodReadFile(const std::filesystem::path& path) {
    handle_ = CreateFileW(path.wstring().c_str(), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}

PmodReadFile::~PmodReadFile() {
    if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
}

bool PmodReadFile::ok() const { return handle_ != INVALID_HANDLE_VALUE; }

int64_t PmodReadFile::size() const {
    LARGE_INTEGER sz;
    if (!ok() || !GetFileSizeEx(handle_, &sz)) return -1;
    return sz.QuadPart;
}

bool PmodReadFile::read(uint64_t off, void* dst, size_t len) const {
    if (!ok()) return false;
    char* out = static_cast<char*>(dst);
    while (len > 0) {
        // ReadFile takes a DWORD count and an OVERLAPPED offset: positioned, no shared cursor.
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFu);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        const DWORD chunk = len > 0x40000000u ? 0x40000000u : static_cast<DWORD>(len);
        DWORD got = 0;
        if (!ReadFile(handle_, out, chunk, &got, &ov) || got == 0) return false;
        out += got;
        off += got;
        len -= got;
    }
    return true;
}

// MoveFileExW (std::filesystem::rename) refuses to replace a file any handle has open, delete
// sharing or not. A POSIX rename (FileRenameInfoEx, Windows 10 1607+) replaces it: the old
// image lives on for the handles that have it, unnamed.
bool publishPmodFile(const std::filesystem::path& from, const std::filesystem::path& to,
                     std::string& error) {
    HANDLE h = CreateFileW(from.wstring().c_str(), DELETE | SYNCHRONIZE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        error = std::system_category().message(static_cast<int>(GetLastError()));
        return false;
    }
    const std::wstring target = std::filesystem::absolute(to).wstring();
    const size_t nameBytes = target.size() * sizeof(wchar_t);
    std::vector<uint8_t> buf(sizeof(FILE_RENAME_INFO) + nameBytes);
    auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.data());
    info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
    info->RootDirectory = nullptr;
    info->FileNameLength = static_cast<DWORD>(nameBytes);
    std::memcpy(info->FileName, target.data(), nameBytes);
    const BOOL ok = SetFileInformationByHandle(h, FileRenameInfoEx, info, static_cast<DWORD>(buf.size()));
    const DWORD err = ok ? 0 : GetLastError();
    CloseHandle(h);
    if (!ok) error = std::system_category().message(static_cast<int>(err));
    return ok != 0;
}

#else

PmodReadFile::PmodReadFile(const std::filesystem::path& path) {
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

PmodReadFile::~PmodReadFile() {
    if (fd_ >= 0) close(fd_);
}

bool PmodReadFile::ok() const { return fd_ >= 0; }

int64_t PmodReadFile::size() const {
    struct stat st;
    if (!ok() || fstat(fd_, &st) != 0) return -1;
    return static_cast<int64_t>(st.st_size);
}

bool PmodReadFile::read(uint64_t off, void* dst, size_t len) const {
    if (!ok()) return false;
    char* out = static_cast<char*>(dst);
    while (len > 0) {
        const ssize_t got = pread(fd_, out, len, static_cast<off_t>(off));
        if (got <= 0) return false;
        out += got;
        off += static_cast<uint64_t>(got);
        len -= static_cast<size_t>(got);
    }
    return true;
}

// rename(2) replaces the target atomically and an open file keeps its inode.
bool publishPmodFile(const std::filesystem::path& from, const std::filesystem::path& to,
                     std::string& error) {
    if (std::rename(from.c_str(), to.c_str()) == 0) return true;
    error = std::system_category().message(errno);
    return false;
}

#endif
