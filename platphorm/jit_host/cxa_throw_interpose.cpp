// The compiler's executables' hook into every C++ throw (Linux): phorm and conphorm link a shared
// libstdc++, so defining __cxa_throw in the executable interposes it, and dlsym(RTLD_NEXT) finds
// the runtime's to chain to.
//
// Deliberately NOT in libplatphorm.a (CMake compiles this file into those executables only): an
// AOT image wraps __cxa_throw instead (cxa_throw_wrap.cpp), and its __real___cxa_throw would
// resolve to this definition if the archive offered one, ahead of libstdc++'s.

#include <platphorm/fiber_seh.h>

#if !defined(_WIN32) && defined(__linux__)
#include <cstdlib>
#include <dlfcn.h>
#include <typeinfo>

#ifdef PHORM_STATIC_LIBSTDCXX
// A static libstdc++ (CMake's PHORM_STATIC_LIBSTDCXX) puts the runtime's __cxa_throw in this link,
// so the link asks for --wrap=__cxa_throw instead: every reference, libstdc++'s own included, comes
// here, and __real___cxa_throw is the runtime's.
extern "C" [[noreturn]] void __real___cxa_throw(void* thrownException, std::type_info* tinfo,
                                                void (*dest)(void*));
extern "C" [[noreturn]] void __wrap___cxa_throw(void* thrownException, std::type_info* tinfo,
                                                void (*dest)(void*)) {
    fiber_seh::cleanupFiberFrameBeforeThrow();
    __real___cxa_throw(thrownException, tinfo, dest);
}
#else
extern "C" void __cxa_throw(void* thrownException, std::type_info* tinfo, void (*dest)(void*)) {
    using ThrowFn = void (*)(void*, std::type_info*, void (*)(void*));
    static ThrowFn realThrow = reinterpret_cast<ThrowFn>(dlsym(RTLD_NEXT, "__cxa_throw"));

    fiber_seh::cleanupFiberFrameBeforeThrow();

    // No C++ runtime to chain to means every throw in the process would be
    // silently swallowed; die loudly instead of returning from a noreturn.
    if (!realThrow) std::abort();
    realThrow(thrownException, tinfo, dest);
    std::abort();  // __cxa_throw never returns
}
#endif
#endif
