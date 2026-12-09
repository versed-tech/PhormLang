// Default-off benchmark: buffered stdio (ofstream/ifstream) vs memory-mapped
// I/O (mmap / CreateFileMapping) for pmod-sized files.
//
// Motivation: evaluate whether memory-mapping the pmod serialize/deserialize
// path is worth a cross-platform mmap surface. The conclusion is baked into
// the numbers this prints:
//
//   - WRITE: mmap ~= buffered. The write cost is per-file open/create/close
//     overhead, NOT bandwidth, so mmap's zero-copy buys nothing and its extra
//     ftruncate/map/unmap syscalls cost a little. (The real serialize cost is
//     buildImage -- CPU assembling the section byte images -- which no I/O
//     method touches.)
//
//   - READ cold / first-touch: buffered read can be pathologically slow on
//     Windows because the first read of a freshly-written file triggers a
//     Defender real-time scan; mmap faults pages in lazily and sidesteps it.
//     This is the naive-benchmark trap -- it makes mmap look enormously faster.
//
//   - READ warm / page-cached: both fast. This is what the REAL compile hits,
//     because the cold write primes the OS page cache. The real pmod disk read
//     measures ~1ms total (PHORM_PROFILE_COMPILER pmodCacheFetch); the
//     deserialize cost is dominated by the CPU parse (loadAST/loadTypes ~19ms),
//     which mmap cannot accelerate.
//
// Net: mmap is not a productive lever for pmod I/O. This benchmark exists so
// that claim stays checkable on any machine.
//
// Run:  conphorm.exe "[.benchmark][pmod-io]"

#include <conphorm/catch.hpp>
// BEFORE the <windows.h> block below, not after: tools.h reaches winsock2.h, and
// windows.h drags in the older winsock.h, so the reverse order redeclares every
// socket type (error C1003, >100 errors).
#include <conphorm/tools.h>   // testTempDir (per-process fixture root)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// Representative std-module pmod size spread (bytes): small leaf modules up to
// the large aggregated ones (string/array/datetime near ~257KB).
const std::vector<size_t> kPmodSizes = {
    18 * 1024,  22 * 1024,  31 * 1024,  40 * 1024,  52 * 1024,  64 * 1024,
    71 * 1024,  88 * 1024,  96 * 1024,  110 * 1024, 128 * 1024, 140 * 1024,
    160 * 1024, 180 * 1024, 200 * 1024, 220 * 1024, 240 * 1024, 257 * 1024,
    48 * 1024,  36 * 1024,  27 * 1024,  15 * 1024,  62 * 1024,  78 * 1024,
};

std::string pathFor(const fs::path& dir, int i) {
    return (dir / ("pmod_io_bench_" + std::to_string(i) + ".bin")).string();
}

//------------------------------------------------------------------ buffered
void writeBuffered(const std::string& p, const std::vector<uint8_t>& buf) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)buf.size());
}
uint8_t readBuffered(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> b((size_t)sz);
    f.read(reinterpret_cast<char*>(b.data()), sz);
    uint8_t x = 0;
    for (uint8_t c : b) x ^= c;   // touch every byte -- fair vs the full mmap read
    return x;
}

//------------------------------------------------------------------ mmap
void writeMapped(const std::string& p, const std::vector<uint8_t>& buf) {
#ifdef _WIN32
    HANDLE h = CreateFileA(p.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                           CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)buf.size();
    SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
    SetEndOfFile(h);
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    void* v = MapViewOfFile(m, FILE_MAP_WRITE, 0, 0, buf.size());
    std::memcpy(v, buf.data(), buf.size());
    UnmapViewOfFile(v);
    CloseHandle(m);
    CloseHandle(h);
#else
    int fd = open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    if (ftruncate(fd, (off_t)buf.size()) == 0) {
        void* v = mmap(nullptr, buf.size(), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (v != MAP_FAILED) {
            std::memcpy(v, buf.data(), buf.size());
            munmap(v, buf.size());
        }
    }
    close(fd);
#endif
}
uint8_t readMapped(const std::string& p) {
    uint8_t x = 0;
#ifdef _WIN32
    HANDLE h = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    LARGE_INTEGER sz;
    GetFileSizeEx(h, &sz);
    const uint8_t* v = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    for (LONGLONG j = 0; j < sz.QuadPart; j++) x ^= v[j];   // fault in every page
    UnmapViewOfFile((void*)v);
    CloseHandle(m);
    CloseHandle(h);
#else
    int fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) == 0) {
        const uint8_t* v = (const uint8_t*)mmap(nullptr, (size_t)st.st_size, PROT_READ,
                                                MAP_PRIVATE, fd, 0);
        if (v != MAP_FAILED) {
            for (off_t j = 0; j < st.st_size; j++) x ^= v[j];
            munmap((void*)v, (size_t)st.st_size);
        }
    }
    close(fd);
#endif
    return x;
}

} // namespace

TEST_CASE("pmod I/O: buffered vs memory-mapped", "[.benchmark][pmod-io]") {
    const int N = (int)kPmodSizes.size();
    fs::path dir = testTempDir();
    size_t total = 0;
    for (size_t s : kPmodSizes) total += s;

    std::cout << "\n=== pmod I/O: buffered (stdio) vs memory-mapped ===\n";
    std::cout << "Workload: " << N << " files, " << (total / 1024)
              << " KB total (representative std-module pmod spread)\n";
    std::cout << "Dir: " << dir.string() << "\n\n";

    // Deterministic content per file.
    std::vector<std::vector<uint8_t>> bufs(N);
    for (int i = 0; i < N; i++) {
        bufs[i].resize(kPmodSizes[i]);
        for (size_t j = 0; j < bufs[i].size(); j++)
            bufs[i][j] = (uint8_t)(j * 131 + i * 7 + 3);
    }

    constexpr int REPS = 9;
    std::vector<double> wBuf, wMap, rBufWarm, rMapWarm;
    double rBufCold = 0, rMapCold = 0;   // rep-0 first-touch reads (truly fresh)
    volatile uint8_t sink = 0;

    for (int r = 0; r < REPS; r++) {
        // WRITE buffered.
        auto t0 = clk::now();
        for (int i = 0; i < N; i++) writeBuffered(pathFor(dir, i), bufs[i]);
        wBuf.push_back(ms(t0, clk::now()));

        // READ buffered: first pass = cold (may hit AV scan on Windows).
        t0 = clk::now();
        for (int i = 0; i < N; i++) sink ^= readBuffered(pathFor(dir, i));
        double coldB = ms(t0, clk::now());
        // READ buffered again = warm (page cache).
        t0 = clk::now();
        for (int i = 0; i < N; i++) sink ^= readBuffered(pathFor(dir, i));
        rBufWarm.push_back(ms(t0, clk::now()));

        // WRITE mapped (overwrites -> fresh files again).
        t0 = clk::now();
        for (int i = 0; i < N; i++) writeMapped(pathFor(dir, i), bufs[i]);
        wMap.push_back(ms(t0, clk::now()));

        // READ mapped: cold then warm.
        t0 = clk::now();
        for (int i = 0; i < N; i++) sink ^= readMapped(pathFor(dir, i));
        double coldM = ms(t0, clk::now());
        t0 = clk::now();
        for (int i = 0; i < N; i++) sink ^= readMapped(pathFor(dir, i));
        rMapWarm.push_back(ms(t0, clk::now()));

        if (r == 0) { rBufCold = coldB; rMapCold = coldM; }
    }

    auto ratio = [](double a, double b) { return b > 0 ? a / b : 0.0; };

    std::cout << "WRITE (full " << N << "-file pass, median of " << REPS << "):\n";
    std::cout << "  buffered (ofstream)   : " << med(wBuf) << " ms\n";
    std::cout << "  mmap                  : " << med(wMap) << " ms  ("
              << ratio(med(wMap), med(wBuf)) << "x vs buffered)\n\n";

    std::cout << "READ warm / page-cached (full pass, median):\n";
    std::cout << "  buffered (ifstream)   : " << med(rBufWarm) << " ms\n";
    std::cout << "  mmap                  : " << med(rMapWarm) << " ms  ("
              << ratio(med(rMapWarm), med(rBufWarm)) << "x vs buffered)\n\n";

    std::cout << "READ cold / first-touch (rep 0 only, fresh files -- noisy, AV-sensitive):\n";
    std::cout << "  buffered (ifstream)   : " << rBufCold << " ms\n";
    std::cout << "  mmap                  : " << rMapCold << " ms\n\n";

    std::cout << "Note: the real compile hits the WARM path (the cold write primes the OS\n";
    std::cout << "page cache). Real pmod disk read ~1ms; deserialize is dominated by the CPU\n";
    std::cout << "parse (loadAST/loadTypes), which mmap cannot accelerate. mmap is not a\n";
    std::cout << "productive lever for pmod I/O.\n";

    for (int i = 0; i < N; i++) {
        std::error_code ec;
        fs::remove(pathFor(dir, i), ec);
    }
    (void)sink;
    REQUIRE(med(wBuf) > 0.0);
}
