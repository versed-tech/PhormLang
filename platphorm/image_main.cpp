// The C entry point of an AOT executable: the runtime's process
// setup, then the program through phorm_run_image. The program's object defines
// phorm_image_entries.
//
// This member defines `main` and its process setup and nothing else, so a host with its own main
// (phorm.exe, conphorm) never pulls it out of platphorm.lib, and neither does a shared library:
// what it references (the signal disposition, the fiber fault handler) belongs to the process an
// executable owns and a library is a guest in.

#include <platphorm/fiber_seh.h>         // fiber_seh::installCrashReporter
#include <platphorm/flag_registry.h>
#include <platphorm/image_run.h>
#include <platphorm/runtime_helpers.h>   // phorm_heap_init, phorm_set_program_args
#include <platphorm/signal_runtime.h>

#include <cstdio>
#include <exception>

extern "C" const PhormImageEntries phorm_image_entries;

namespace {

// The process setup an AOT executable needs before its program runs, which the compiler's
// own main does for a JIT run: the flag registry from the environment (the command line is
// the program's), knowing `entries`' compiler flag names, the program's arguments for
// os::args, the signal disposition, the Phorm heap's allocator, and the crash reporter.
void processInit(const PhormImageEntries& entries, int argc, char** argv) {
    FlagRegistry::instance().setForeignFlagNames(entries.flagNameHashes,
                                                 static_cast<size_t>(entries.flagNameHashCount));
    FlagRegistry::instance().initFromEnvironment();
    phorm_set_program_args(argc, argv);
    phorm_signal_process_init();
    phorm_heap_init();
    // The crash reporter: a hardware fault (or, on POSIX, a fatal signal or an uncaught C++
    // exception) prints a [CRASH] report. Its fiber half -- a fault on an actor or coroutine fiber
    // ends that actor / coroutine, not the process -- installs with the first fiber stack
    // (allocateJitStack), so an image that makes none links no fiber runtime.
    fiber_seh::installCrashReporter();
}

}  // namespace

int main(int argc, char** argv) {
    // Catching here is what unwinds main's frames, so an exception escaping the program still
    // runs its fatal shutdown (exit hooks and fini) before the process reports it.
    try {
        processInit(phorm_image_entries, argc, argv);
        return phorm_exit_status(static_cast<int>(phorm_run_image(phorm_image_entries, argc, argv)));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return phorm_exit_status(1);
    }
}
