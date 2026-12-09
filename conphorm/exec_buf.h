#pragma once

// A test's copy of encoded bytes in executable memory, freed on scope exit. For tests that
// build a stub with the encoder and call it (test_shuffle_variants, test_context_switch_blob).
// _aligned_malloc + VirtualProtect rather than VirtualAlloc, so ASan tracks the pages.

#include <conphorm/catch.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

struct ExecBuf {
    void* mem = nullptr;
    size_t size = 0;
    size_t alloc = 0;
    explicit ExecBuf(const std::vector<uint8_t>& bytes) : size(bytes.size()) {
        const size_t pageSize = 4096;
        alloc = (size + pageSize - 1) & ~(pageSize - 1);
#ifdef _WIN32
        mem = _aligned_malloc(alloc, pageSize);
        REQUIRE(mem != nullptr);
        std::memcpy(mem, bytes.data(), size);
        DWORD oldProtect;
        REQUIRE(VirtualProtect(mem, alloc, PAGE_EXECUTE_READWRITE, &oldProtect));
        FlushInstructionCache(GetCurrentProcess(), mem, size);
#else
        mem = mmap(nullptr, alloc, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(mem != MAP_FAILED);
        std::memcpy(mem, bytes.data(), size);
        REQUIRE(mprotect(mem, alloc, PROT_READ | PROT_EXEC) == 0);
#endif
    }
    ~ExecBuf() {
#ifdef _WIN32
        if (mem) {
            DWORD oldProtect;
            VirtualProtect(mem, alloc, PAGE_READWRITE, &oldProtect);
            _aligned_free(mem);
        }
#else
        if (mem && mem != MAP_FAILED) munmap(mem, alloc);
#endif
    }
    ExecBuf(const ExecBuf&) = delete;
    ExecBuf& operator=(const ExecBuf&) = delete;
};
