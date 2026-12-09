// phorm_trace.cpp — implementation of shared per-thread file tracing.
// See phorm_trace.h for the interface contract.
#include <platphorm/phorm_trace.h>

#include <platphorm/runtime_flags.h>   // kTraceDir

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

unsigned long getCurrentThreadId() {
#ifdef _WIN32
    return (unsigned long)::GetCurrentThreadId();
#else
    return (unsigned long)pthread_self();
#endif
}

unsigned long getCurrentProcessId() {
#ifdef _WIN32
    return (unsigned long)::GetCurrentProcessId();
#else
    return (unsigned long)getpid();
#endif
}

#if PHORM_TRACE_COMPILED

uint64_t traceTimestamp() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return __rdtsc();
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_ia32_rdtsc();
#else
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now)
               .count();
#endif
}

namespace {

// Resolve output directory: PHORM_TRACE_DIR, else ./trace if it exists,
// else CWD (empty prefix).
const char* resolveTraceDir() {
    static const std::string dir = kTraceDir.asStr();
    if (!dir.empty()) return dir.c_str();
#ifdef _WIN32
    DWORD attr = GetFileAttributesA("trace");
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY))
        return "trace";
#else
    struct stat st{};
    if (::stat("trace", &st) == 0 && S_ISDIR(st.st_mode)) return "trace";
#endif
    return "";
}

// Thread-local wrapper: holds the per-thread FILE* handles and closes
// them when the owning thread exits. This bounds the number of live
// trace files to the number of live threads — without this wrapper the
// FILE* pointers would accumulate until process exit and exhaust the
// Windows CRT's ~512-FILE* table on any thread-heavy workload.
struct TlTraceFiles {
    std::vector<std::pair<const TraceCategory*, FILE*>> files;
    ~TlTraceFiles() {
        for (auto& [cat, f] : files) {
            if (f) {
                std::fflush(f);
                std::fclose(f);
            }
        }
    }
};

thread_local TlTraceFiles s_tlFiles;

}  // namespace

void flushAllTraceFiles() {
    // Each thread owns its own files; flushing them across threads without
    // coordination isn't safe. Flush only the calling thread's files — the
    // common use case (atexit / SEH from the main thread) catches the main
    // thread's pending trace; worker threads' files flush on their own
    // thread-exit destructor.
    for (auto& [cat, f] : s_tlFiles.files) {
        if (f) std::fflush(f);
    }
}

TraceCategory::TraceCategory(Flag& flag, const char* filePrefix, bool flushEachWrite)
    : flag_(flag), filePrefix_(filePrefix), flushEachWrite_(flushEachWrite) {}

bool TraceCategory::enabled() const {
    if (state_ >= 0) return state_ != 0;   // forced via setEnabled, or already resolved
    // A flag can't be read before FlagRegistry::init(). Some unwind/registration
    // code queries a category at static-init; treat as off then (the flag is still
    // at its default) WITHOUT memoizing, so it resolves properly once init() runs.
    if (!FlagRegistry::instance().initialized()) return false;
    state_ = flag_.asBool() ? 1 : 0;
    return state_ != 0;
}

// Each TraceCategory gets its own FILE* per thread. The thread-local
// TlTraceFiles vector's destructor closes them on thread exit. Append
// mode so that Windows TID reuse (a later thread inheriting an earlier
// TID) appends to the predecessor's file rather than truncating.
static std::string threadTracePath(const char* filePrefix) {
    const char* dir = resolveTraceDir();
    char path[512];
#ifdef _WIN32
    unsigned long pid = getCurrentProcessId();
    unsigned long tid = getCurrentThreadId();
    if (*dir)
        std::snprintf(path, sizeof(path), "%s\\%s.%lu.%lu.log", dir,
                      filePrefix, pid, tid);
    else
        std::snprintf(path, sizeof(path), "%s.%lu.%lu.log", filePrefix, pid,
                      tid);
#else
    unsigned long tid = getCurrentThreadId();
    if (*dir)
        std::snprintf(path, sizeof(path), "%s/%s.%lu.log", dir, filePrefix,
                      tid);
    else
        std::snprintf(path, sizeof(path), "%s.%lu.log", filePrefix, tid);
#endif
    return path;
}

static FILE* openFileForThisThread(const char* envVar, const char* filePrefix) {
    const std::string path = threadTracePath(filePrefix);
    FILE* f = std::fopen(path.c_str(), "a");
    if (!f) {
        std::fprintf(stderr,
                     "[phorm_trace] fopen(%s, \"a\") failed (category=%s)\n",
                     path.c_str(), envVar);
    }
    return f;
}

std::string TraceCategory::threadFilePath() const {
    return threadTracePath(filePrefix_);
}

void TraceCategory::write(const char* fmt, va_list args) {
    if (!enabled()) return;

    // Cache the per-category FILE* in the thread-local TlTraceFiles
    // vector, keyed by category instance. Tiny linear scan — typically
    // one or two categories per thread. TlTraceFiles's destructor closes
    // every file when the thread exits, bounding live FILE* count to the
    // live-thread count (avoids the Windows CRT ~512-FILE* table limit).
    FILE* f = nullptr;
    for (auto& [cat, file] : s_tlFiles.files) {
        if (cat == this) { f = file; break; }
    }
    if (!f) {
        f = openFileForThisThread(flag_.envName().c_str(), filePrefix_);
        s_tlFiles.files.push_back({this, f});
    }
    if (!f) return;

    std::fprintf(f, "@%llu ", (unsigned long long)traceTimestamp());
    std::vfprintf(f, fmt, args);
    std::fputc('\n', f);
    // Crash-durable categories (flushEachWrite_) fflush every event so a __fastfail -- which bypasses
    // the thread-exit/atexit flush -- still leaves the last events on disk. Off by default: see the
    // note below on why per-event fflush is otherwise avoided.
    if (flushEachWrite_) std::fflush(f);
    // (fflush deferred until thread exit / atexit / explicit
    // flushAllTraceFiles — per-line flush was costly and not required for
    // crash-tolerant capture since TlTraceFiles's destructor fflushes.
    // Deliberate: per-event fflush adds ~50-200us that masks the very
    // concurrency races this trace exists to hunt. Callers that need
    // durability across a hang call flushAllTraceFiles() explicitly —
    // e.g. the spawn-arg test's watchdog before _Exit.)
}

void TraceCategory::writef(const char* fmt, ...) {
    if (!enabled()) return;
    va_list args;
    va_start(args, fmt);
    write(fmt, args);
    va_end(args);
}

#endif  // PHORM_TRACE_COMPILED
