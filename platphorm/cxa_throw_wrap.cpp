// An AOT image's hook into every C++ throw (Linux).
//
// The image links libstdc++ statically, so the C++ runtime's own __cxa_throw is in the link and a
// second definition would collide; the interposition the compiler's executables use
// (jit_host/cxa_throw_interpose.cpp) needs a shared libstdc++ to chain to. The image's link line
// asks the linker to --wrap=__cxa_throw instead: every reference, libstdc++'s own included,
// becomes this function, and __real___cxa_throw is the runtime's. Nothing references this
// symbol in a link without --wrap, so the archive member stays out of one.
//
// The fiber frame cleanup (fiber_seh::cleanupFiberFrameBeforeThrow) is reached through the step
// the fault handler registers when installed, not named here: every image throws somewhere, and
// naming it would link the actor and coroutine runtimes into one that never runs a fiber.

#include <platphorm/image_run.h>   // phorm_run_throw_cleanup

#if !defined(_WIN32) && defined(__linux__)
#include <typeinfo>

extern "C" [[noreturn]] void __real___cxa_throw(void* thrownException, std::type_info* tinfo,
                                                void (*dest)(void*));

extern "C" [[noreturn]] void __wrap___cxa_throw(void* thrownException, std::type_info* tinfo,
                                                void (*dest)(void*)) {
    phorm_run_throw_cleanup();
    __real___cxa_throw(thrownException, tinfo, dest);
}
#endif
