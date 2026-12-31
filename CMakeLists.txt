# =============================================================================
# PhormLang -- the gcc / clang build (CMake): Linux, and Windows through MinGW.
#
# The Visual Studio solution (PhormLang.sln, MSBuild) builds Windows with MSVC;
# this CMake build is the Linux path and the MinGW one (gcc or clang, the WinLibs
# toolchain), and coexists with it (MSBuild ignores this file, CMake ignores the
# .sln). It builds the same libraries and the phorm / conphorm executables.
#     cmake -S . -B build/mingw-gcc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
#
# When the SOURCE is on a
# WSL DrvFs mount (/mnt/c/...), put the BUILD dir on the native Linux FS -- both
# so mold can link (its fchmod fails on DrvFs) and because native-FS I/O is far
# faster than the Windows mount:
#     cmake -S /mnt/c/dev/PhormLang -B ~/phorm-build -DCMAKE_BUILD_TYPE=RelWithDebInfo
#     cmake --build ~/phorm-build -j
# A native (non-/mnt) checkout can build into ./build/linux directly.
# =============================================================================
cmake_minimum_required(VERSION 3.20)
project(PhormLang CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Fast iterative rebuilds (optional -- the build works without either):
#   ccache caches object files, so an unchanged TU recompiles near-instantly.
#   mold links the large `-rdynamic` phorm/conphorm binaries much faster than
#   GNU ld (the dominant cost of a one-TU edit is the relink).
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  message(STATUS "ccache enabled: ${CCACHE_PROGRAM}")
endif()
# mold cannot finalize its output on a WSL DrvFs mount (`/mnt/...`): it fchmod()s
# the output file and DrvFs (without the `metadata` mount option) returns
# EPERM -> "mold: fatal: fchmod failed: Operation not permitted". So only enable
# mold when the BUILD directory is on a native Linux filesystem. To get mold's
# fast link, configure the build under a native path (e.g. ~/phorm-build) rather
# than under /mnt/c. ccache above is unaffected (its cache lives on the native FS).
find_program(MOLD_PROGRAM mold)
if(MOLD_PROGRAM AND NOT CMAKE_BINARY_DIR MATCHES "^/mnt/")
  add_link_options(-fuse-ld=mold)
  message(STATUS "mold linker enabled: ${MOLD_PROGRAM}")
elseif(MOLD_PROGRAM)
  message(STATUS "mold found but build dir is on a DrvFs mount (${CMAKE_BINARY_DIR}); "
                 "its fchmod fails there -- using the default linker. Build under a "
                 "native FS to enable mold.")
endif()

# Every repository include is rooted (<transphorm/ir_core.h>), so the root is
# the only search directory: an include not spelled from the root fails to build.
include_directories(${CMAKE_SOURCE_DIR})

# The SIMD kernels use SSSE3/SSE4/AVX2 intrinsics directly (MSVC enables these
# unconditionally; clang/gcc gate them behind -m flags). x86-64 only for now.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  # -mcx16: enable CMPXCHG16B so the lock-free 16-byte std::atomic<TaggedPtr>
  # (JitStackPool, context_switch.cpp) inlines instead of locking. libatomic
  # (-latomic, linked on platphorm) still backs any 128-bit op not inlined.
  add_compile_options(-mssse3 -msse4.1 -mavx -mavx2 -mcx16)
  # Warnings are errors on the Linux build: the tree is -Wall -Wextra clean and
  # must stay that way (the Windows/MSBuild build has its own warning config).
  add_compile_options(-Wall -Wextra -Werror)
endif()
# C++14's sized operator delete (bump_arena.cpp frees its slabs with it): on by default in gcc
# and MSVC, and in clang for Linux but not for MinGW, where libstdc++ then hides the declaration.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-fsized-deallocation)
endif()

# Windows (MinGW). The Windows SDK targets the newest Windows unless told otherwise, and the
# runtime uses what Windows 10 1607 added (GetCurrentThreadStackLimits, FileRenameInfoEx);
# MinGW's headers default to an older one and hide those, so the target is stated. NOMINMAX for
# every file, as Directory.Build.props sets it for MSVC: libstdc++ on MinGW defines it too, and
# a file's own `#define NOMINMAX` then redefined it.
if(WIN32)
  add_compile_definitions(NOMINMAX _WIN32_WINNT=0x0A00 NTDDI_VERSION=0x0A000002)
  # Cached modules sit beside their sources, where the MSVC build keeps its own: a prefix per
  # compiler keeps each build's pmods apart (module_format.h), as Release+ASan's "releaseasan."
  # does, rather than each build recompiling over the other's.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_definitions(PHORM_MODULE_PREFIX="mingw-gcc.")
  else()
    add_compile_definitions(PHORM_MODULE_PREFIX="mingw-clang.")
  endif()
  # gcc and clang both ignore MSVC's `#pragma comment(lib, ...)` here, with a warning; the
  # libraries those lines name are linked below instead.
  add_compile_options(-Wno-unknown-pragmas)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # gcc cannot align the Win64 stack past 16 bytes (GCC bug 54412) yet emits aligned 32-byte
    # moves (vmovdqa ymm) for stack data under -mavx: they fault (initOpRegistry, the first
    # thing a Runtime runs). The assembler option made for it encodes every aligned vector move
    # as the unaligned form, which costs the same on an aligned address. clang realigns the
    # stack itself.
    add_compile_options(-Wa,-muse-unaligned-vector-move)
  endif()
endif()

# Link-time optimization, the counterpart to the MSBuild Release+Opt config and what a release
# ships (about 10% off the backend's compile time on std+ast, measured on beast 2026-12-08). OFF
# by default: every link then redoes code generation for the whole program. In a build tree of
# its own, like PHORM_ASAN. Its static libraries hold LTO bytecode, which only this compiler can
# link: an AOT image links a plain build's instead (the flag aot-lib-dir), as a release ships
# them, like MSVC's /GL ones.
option(PHORM_LTO "Link-time optimization" OFF)
if(PHORM_LTO)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-flto=auto)
    add_link_options(-flto=auto)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-flto)
    add_link_options(-flto)
  else()
    message(FATAL_ERROR "PHORM_LTO needs gcc or clang")
  endif()
  # The archiver must index the LTO symbols too: gcc-ar / llvm-ar, which CMake found for the
  # compiler.
  set(CMAKE_AR "${CMAKE_CXX_COMPILER_AR}")
  set(CMAKE_RANLIB "${CMAKE_CXX_COMPILER_RANLIB}")
  message(STATUS "Link-time optimization ENABLED")
endif()

# AddressSanitizer, the Linux counterpart to the MSBuild Release+ASan config.
# OFF by default: an ASan build is a DIFFERENT binary and must not share a build
# tree with the ordinary one, so it gets its own -B dir.
#
# -fno-omit-frame-pointer so ASan reports have usable stacks; without it the
# frameless -O2 codegen this project deliberately emits leaves the reports
# nearly unreadable, which defeats the point of running it.
#
# Note the runtime already adapts on its own: PHORM_ASAN_BUILD is detected from
# the compiler (clang answers __has_feature, NOT __SANITIZE_ADDRESS__), which
# switches fiber stacks to tracked heap allocations and keeps the Phorm heap on
# malloc rather than PhormAllocator -- without which ASan would be watching an
# allocator built to be invisible to it.
option(PHORM_ASAN "Build with AddressSanitizer" OFF)
if(PHORM_ASAN)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "PHORM_ASAN needs clang or gcc")
  endif()
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
  # gcc's -Wmaybe-uninitialized is unreliable under a sanitizer (its manual says not to combine
  # the two with -Werror): gcc 16 reports libstdc++'s own <regex>. Still an error in every
  # other build, and still printed in this one.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    add_compile_options(-Wno-error=maybe-uninitialized)
  endif()
  message(STATUS "AddressSanitizer ENABLED")
endif()

# GLOB with CONFIGURE_DEPENDS so newly-added .cpp are picked up on rebuild --
# convenient while the port is actively growing. Revisit (explicit lists) once
# the source set stabilises, or if a platform-specific file needs excluding.
file(GLOB INPHORM_SRC   CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/inphorm/*.cpp)
file(GLOB PLATPHORM_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/platphorm/*.cpp)
# transphorm spans the compiler-lib top level plus the CFG subtree (cfg/,
# cfg/analyses/, cfg/transforms/). Every .cpp here is in the MSBuild build --
# the one orphan (operator_registry.cpp, dead pre-CallableRegistry) was deleted.
file(GLOB TRANSPHORM_SRC CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/transphorm/*.cpp
     ${CMAKE_SOURCE_DIR}/transphorm/cfg/*.cpp
     ${CMAKE_SOURCE_DIR}/transphorm/cfg/analyses/*.cpp
     ${CMAKE_SOURCE_DIR}/transphorm/cfg/transforms/*.cpp)

# --- inphorm : self-emit x86-64 byte encoder (no transphorm dep) -------------
add_library(inphorm STATIC ${INPHORM_SRC})

# --- cophorm + prephorm : the generator of inphorm/enc_table.gen.cpp ----------
# As on Windows (cophorm.vcxproj, prephorm.vcxproj): cophorm is the encoder's table-free half,
# prephorm learns each row's encoding by assembling probes with FASM and writes the table and
# the encoder-matrix goldens. FASM is libfasm.so here, FASMX64.DLL there: not in the
# repository, so it is deps/libfasm.so or the FASM_SO environment variable at configure time.
# Without it the committed table is used and nothing below runs.
set(COPHORM_SRC instr_table ir_ops encode_row encode_primitives mem_access mach_buffer
    operand_constraints instr_format vreg phys_reg_set color_set)
list(TRANSFORM COPHORM_SRC PREPEND ${CMAKE_SOURCE_DIR}/inphorm/)
list(TRANSFORM COPHORM_SRC APPEND .cpp)
set(PHORM_FASM_SO "" CACHE FILEPATH "libfasm.so for prephorm (default: deps/libfasm.so, else $FASM_SO)")
if(NOT PHORM_FASM_SO)
  if(EXISTS ${CMAKE_SOURCE_DIR}/deps/libfasm.so)
    set(PHORM_FASM_SO ${CMAKE_SOURCE_DIR}/deps/libfasm.so CACHE FILEPATH "" FORCE)
  elseif(DEFINED ENV{FASM_SO} AND EXISTS "$ENV{FASM_SO}")
    set(PHORM_FASM_SO "$ENV{FASM_SO}" CACHE FILEPATH "" FORCE)
  endif()
endif()
if(PHORM_FASM_SO AND NOT WIN32)
  add_library(cophorm STATIC ${COPHORM_SRC})
  file(GLOB PREPHORM_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/prephorm/*.cpp)
  add_executable(prephorm ${PREPHORM_SRC})
  target_link_libraries(prephorm PRIVATE cophorm ${CMAKE_DL_LIBS})
  # libfasm.so beside prephorm, found through the $ORIGIN runpath (dlopen searches the
  # caller's DT_RUNPATH), as FASMX64.DLL is found beside prephorm.exe.
  set_target_properties(prephorm PROPERTIES BUILD_RPATH "$ORIGIN")
  add_custom_command(TARGET prephorm POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PHORM_FASM_SO} $<TARGET_FILE_DIR:prephorm>/libfasm.so)
  # The regeneration, when the table, its shapes or the generator changed (the MSBuild target's
  # Inputs). prephorm rewrites both files on every run and exits 0 (unchanged) or 3 (changed),
  # both success. The stamp, not the tracked files, is the OUTPUT: a custom command's outputs
  # and byproducts are deleted by `make clean`. inphorm depends on the target, so the fresh
  # table compiles in the same build.
  set(ENC_TABLE_INPUTS
      ${CMAKE_SOURCE_DIR}/inphorm/instr_table.cpp ${CMAKE_SOURCE_DIR}/inphorm/instr_table.h
      ${CMAKE_SOURCE_DIR}/inphorm/ir_ops.h ${CMAKE_SOURCE_DIR}/inphorm/enc_table.h ${PREPHORM_SRC})
  file(GLOB PREPHORM_HDR CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/prephorm/*.h)
  list(APPEND ENC_TABLE_INPUTS ${PREPHORM_HDR})
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/enc_table.stamp
    COMMAND sh -c "\"$0\" --write --out \"$1\" --write-matrix-goldens \"$2\"; rc=$?; [ $rc -eq 0 ] || [ $rc -eq 3 ]"
            $<TARGET_FILE:prephorm> ${CMAKE_SOURCE_DIR}/inphorm/enc_table.gen.cpp
            ${CMAKE_SOURCE_DIR}/inphorm/encoder_matrix.goldens
    COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_BINARY_DIR}/enc_table.stamp
    DEPENDS prephorm ${ENC_TABLE_INPUTS}
    COMMENT "prephorm : regenerating enc_table.gen.cpp (table or generator changed)"
    VERBATIM)
  add_custom_target(regen_enc_table DEPENDS ${CMAKE_BINARY_DIR}/enc_table.stamp)
  add_dependencies(inphorm regen_enc_table)
  message(STATUS "prephorm: regenerating the encoder table with ${PHORM_FASM_SO}")
else()
  message(STATUS "prephorm: no libfasm.so (deps/ or FASM_SO): the committed enc_table.gen.cpp is used")
endif()

# --- platphorm : runtime layer (actor scheduler, fibers, context switch, I/O).
#     Does NOT link the encoder: the context-switch stub's bytes are frozen and
#     committed (context_switch_blob.gen.cpp), so nothing here emits at runtime.
#     The one remaining inphorm include (jit_unwind.cpp -> x64_regs.h) is
#     header-only and comes off the include path above.
add_library(platphorm STATIC ${PLATPHORM_SRC})
# The allocation tracker is COMPILE-TIME opt-in: without PHORM_TRACK_ALLOCS the
# tracker, its `track-allocs` flag and every ledger query are compiled out, and
# alloc_live_count() answers 0 forever. The Windows build has always set this on
# this same project (platphorm.vcxproj, Release + Release+ASan); CMake did not,
# so on Linux the whole leak/double-free ledger was inert.
#
# That is worse than a missing feature: `leak_selftest` and the [memleak] cases
# assert that nothing leaked, and an inert ledger reports nothing leaked, so they
# PASSED VACUOUSLY on Linux. small_array and stable_array are the only tests that
# noticed, because they assert a spill DID allocate -- a check that fails closed
# rather than open, which is why they were the ones that caught it.
target_compile_definitions(platphorm PRIVATE PHORM_TRACK_ALLOCS PHORM_ALLOC_TRACKER_SPLIT)
# A section per function and per object, so an AOT image's link (--gc-sections, aot_image.cpp)
# keeps only what it reaches of each runtime member it pulls in: the ELF counterpart of the MSVC
# build's /Gy + /OPT:REF (aot_runtime_slicing.md). An archive member is otherwise linked whole.
target_compile_options(platphorm PRIVATE -ffunction-sections -fdata-sections)
# TLS descriptors for the runtime's thread-locals (g_currentActorState, g_currentCoro, the
# worker's t_* state, read on every message). -fPIC makes each access a __tls_get_addr call that
# the executable's link relaxes to a %fs load, but the code around it still saves the caller-saved
# registers that call would clobber. A descriptor call preserves them all, relaxes the same way,
# and stays correct in a shared library (where initial-exec would not: the block is ~64 KB).
if(NOT WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(platphorm PRIVATE -mtls-dialect=gnu2)
endif()
# -pthread rather than whatever library check passes first: clang linking MinGW statically
# links winpthreads only when asked this way.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(platphorm PUBLIC Threads::Threads)
# libatomic backs the 128-bit atomics (16-byte std::atomic<TaggedPtr>) that the
# lock-free JitStackPool uses; PUBLIC so every consumer/executable inherits it.
target_link_libraries(platphorm PUBLIC atomic)
# The Windows system libraries the runtime calls: Winsock (the IOCP backend) and psapi (module
# and memory queries). dbghelp (symbols in crash reports) is loaded when a symbol is wanted
# (platphorm/symbol_resolve.cpp). An AOT image links the same list (transphorm's definitions
# below).
set(PHORM_RUNTIME_WIN32_LIBS ws2_32 psapi)
if(WIN32)
  target_link_libraries(platphorm PUBLIC ${PHORM_RUNTIME_WIN32_LIBS})
endif()

# --- stubphorm : build-time generator for the frozen context-switch stub. Not
#     part of any build step -- the blob it writes is committed and the drift
#     test guards it -- but a Linux checkout needs it to regenerate:
#         ./stubphorm --write --out <src>/platphorm/context_switch_blob.gen.cpp
add_executable(stubphorm ${CMAKE_SOURCE_DIR}/stubphorm/main.cpp
                         ${CMAKE_SOURCE_DIR}/stubphorm/context_switch_emit.cpp)
target_link_libraries(stubphorm PRIVATE inphorm)

# --- objphorm : the object-file writer AOT emits through (no compiler dep) ----
file(GLOB OBJPHORM_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/objphorm/*.cpp)
add_library(objphorm STATIC ${OBJPHORM_SRC})

# --- transphorm : core compiler library (lexer/parser/typecheck/IRGen/CFG/
#     regalloc/interp/JIT driver). Depends on platphorm (jit_unwind, context
#     switch, actor runtime), inphorm (encoder + x64_regs) and objphorm (AOT).
add_library(transphorm STATIC ${TRANSPHORM_SRC})
target_link_libraries(transphorm PUBLIC platphorm inphorm objphorm)
# libdl backs the extern-FFI loader (dlopen/dlsym in callable_registry.cpp).
# ${CMAKE_DL_LIBS} is "dl" where a separate lib is needed, empty on glibc>=2.34.
target_link_libraries(transphorm PUBLIC ${CMAKE_DL_LIBS})
# Windows: the Restart Manager (which process holds a pmod open), the registry, and dbghelp
# (minidumps and a hung thread's stack, crash_diagnostics.cpp).
set(PHORM_COMPILER_WIN32_LIBS rstrtmgr advapi32 dbghelp)
if(WIN32)
  target_link_libraries(transphorm PUBLIC ${PHORM_COMPILER_WIN32_LIBS})
endif()
# MinGW: an AOT image is linked by the driver that built this compiler, whose toolchain the
# archives beside it belong to (with clang, its target and linker), and with the Windows libraries
# above, which an MSVC-built platphorm.lib names itself (`#pragma comment(lib)`) and a MinGW one
# cannot (aot_image.cpp, resolveLinker and linkMingwRuntime). Space-separated lists.
if(WIN32 AND NOT MSVC)
  set(aot_driver_args "")
  if(CMAKE_CXX_COMPILER_TARGET)
    list(APPEND aot_driver_args "--target=${CMAKE_CXX_COMPILER_TARGET}")
  endif()
  if(CMAKE_LINKER_TYPE STREQUAL "LLD")
    list(APPEND aot_driver_args "-fuse-ld=lld")
  endif()
  string(JOIN " " aot_driver_args ${aot_driver_args})
  string(JOIN " " aot_runtime_libs ${PHORM_RUNTIME_WIN32_LIBS})
  string(JOIN " " aot_compiler_libs ${PHORM_COMPILER_WIN32_LIBS})
  target_compile_definitions(transphorm PRIVATE
    PHORM_AOT_DRIVER="${CMAKE_CXX_COMPILER}"
    PHORM_AOT_DRIVER_ARGS="${aot_driver_args}"
    PHORM_AOT_RUNTIME_LIBS="${aot_runtime_libs}"
    PHORM_AOT_COMPILER_LIBS="${aot_compiler_libs}")
endif()

# An AOT image is a position-independent executable (aot_first_image.md, "PIE") and links
# these archives -- transphorm, inphorm and objphorm only when it calls the compiler -- so
# they are compiled position-independent, stated rather than left to the distro's default.
set_target_properties(platphorm transphorm inphorm objphorm
                      PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- phorm : the CLI executable (parse -> typecheck -> IRGen -> interpret/JIT).
# transphorm <-> platphorm are mutually circular (platphorm/runtime_helpers.cpp
# calls transphorm's formatSymbol; transphorm calls platphorm's jit_unwind /
# context_switch / actor_runtime). One link unit on Windows hides it; static-lib
# linking on Linux needs the three archives in a --start-group so members re-scan.
# platphorm/jit_host/ holds what only the compiler's own executables link -- its glob above
# does not reach the subdirectory, which is the point: an AOT image links libplatphorm.a and
# must not get these (jit_host/cxa_throw_interpose.cpp says why).
set(JIT_HOST_SRC ${CMAKE_SOURCE_DIR}/platphorm/jit_host/cxa_throw_interpose.cpp)

# A static libstdc++ for the compiler's executables, so no library another tool preloads can stand
# in for its out-of-line std:: code. Nsight Compute's libTreeLauncherTargetInjection.so carries its
# own libstdc++ and exports std::string's members but not operator new/delete: phorm's string
# calls bound to that copy, which handed slab memory from phorm's operator new to glibc's free
# ("free(): invalid size" at startup under ncu). The throw hook then wraps rather than interposes,
# as an AOT image's does (jit_host/cxa_throw_interpose.cpp).
#
# On Windows (MinGW) the whole toolchain runtime -- libstdc++, libgcc, winpthreads -- is linked
# statically, so the executables run on a Windows without the toolchain's DLLs, as the MSVC build
# links its runtime statically (Directory.Build.props).
option(PHORM_STATIC_LIBSTDCXX "Link phorm and conphorm with a static libstdc++ (Linux)" ON)
function(phorm_static_libstdcxx target)
  if(WIN32)
    target_link_options(${target} PRIVATE -static)
  elseif(PHORM_STATIC_LIBSTDCXX)
    target_link_options(${target} PRIVATE -static-libstdc++ -Wl,--wrap=__cxa_throw
                        -Wl,--exclude-libs,libstdc++.a)
    set_source_files_properties(${JIT_HOST_SRC} PROPERTIES COMPILE_DEFINITIONS PHORM_STATIC_LIBSTDCXX)
  endif()
endfunction()

# -rdynamic exports the dynamic symbol table so the POSIX crash handler's backtrace_symbols_fd()
# (fiber_seh.cpp) renders function names, not bare binary(+0xoffset). Diagnostic aid; negligible
# cost for a dev build. ELF only: a Windows crash report names functions through dbghelp.
function(phorm_export_symbols target)
  if(NOT WIN32)
    target_link_options(${target} PRIVATE -rdynamic)
  endif()
endfunction()

# Debug info goes in <exe>.debug beside the executable, as Windows keeps it in a PDB: the
# executable keeps its symbol table (crash backtraces still name functions) and a debuglink
# that gdb follows. Inside, it made the binary 129 MB, and getCompilerHash() reads the whole
# executable in every process -- ~470 ms per run against ~45 ms without it.
function(phorm_split_debug_info target)
  if(NOT CMAKE_OBJCOPY)
    message(FATAL_ERROR "phorm_split_debug_info: no objcopy found for this toolchain")
  endif()
  add_custom_command(TARGET ${target} POST_BUILD
    WORKING_DIRECTORY $<TARGET_FILE_DIR:${target}>
    COMMAND ${CMAKE_OBJCOPY} --only-keep-debug $<TARGET_FILE_NAME:${target}>
            $<TARGET_FILE_NAME:${target}>.debug
    COMMAND ${CMAKE_OBJCOPY} --strip-debug $<TARGET_FILE_NAME:${target}>
    COMMAND ${CMAKE_OBJCOPY} --add-gnu-debuglink=$<TARGET_FILE_NAME:${target}>.debug
            $<TARGET_FILE_NAME:${target}>
    VERBATIM)
endfunction()
add_executable(phorm phorm/main.cpp ${JIT_HOST_SRC})
# UTF-8 as the process's code page, as the MSVC projects embed it.
if(WIN32)
  enable_language(RC)
  target_sources(phorm PRIVATE phorm/utf8.rc)
endif()
target_link_libraries(phorm PRIVATE
    -Wl,--start-group transphorm platphorm inphorm -Wl,--end-group)
phorm_export_symbols(phorm)
phorm_static_libstdcxx(phorm)
phorm_split_debug_info(phorm)

# --- conphorm : the Catch2 test harness (the real Linux gate). Every test_*.cpp
#     plus tools.cpp, linked against the three compiler
#     archives. dispatch_asm.asm (MASM, Win64) is a Windows-only artifact: its
#     runAsmDispatch exists solely because MSVC lacks GCC's computed-goto, so
#     test_benchmarks.cpp guards it behind HAVE_ASM_DISPATCH (MSVC-only) and uses
#     runComputedGotoDispatch (labels-as-values) on clang/gcc. Nothing to port.
file(GLOB CONPHORM_SRC CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/conphorm/*.cpp)
# The context-switch stub's emitter is deliberately NOT in platphorm -- keeping
# it out is what leaves the runtime with no encoder reference -- so the drift
# test compiles it here rather than linking it.
add_executable(conphorm ${CONPHORM_SRC} ${JIT_HOST_SRC}
               ${CMAKE_SOURCE_DIR}/stubphorm/context_switch_emit.cpp)
# Disable Catch2's POSIX signal handling -- the Linux mirror of the vcxproj's
# CATCH_CONFIG_NO_WINDOWS_SEH. crash_diag + fiber_seh own the fatal signals: this
# lets fiber_seh's Mechanism-B handler recover actor/coro fiber HW faults
# (SIGFPE div-by-zero, guard-page overflow) into graceful actor exits instead of
# Catch2's per-test handler intercepting the signal and failing the test.
target_compile_definitions(conphorm PRIVATE CATCH_CONFIG_NO_POSIX_SIGNALS)
# And its Windows structured-exception handling, for the same reason (the vcxproj sets it too).
if(WIN32)
  target_compile_definitions(conphorm PRIVATE CATCH_CONFIG_NO_WINDOWS_SEH)
  target_sources(conphorm PRIVATE phorm/utf8.rc)
endif()
target_link_libraries(conphorm PRIVATE
    -Wl,--start-group transphorm platphorm inphorm -Wl,--end-group)
phorm_export_symbols(conphorm)
phorm_static_libstdcxx(conphorm)
phorm_split_debug_info(conphorm)
# conphorm keys its pmods by the phorm binary beside it (setCompilerHashExecutable in
# test_main.cpp), so building conphorm must build that phorm too.
add_dependencies(conphorm phorm)

# Windows: the vendored DLLs a module loads through `#from "lib"` (pcre2-8, sqlite3, zlib1, and
# raylib from its module's directory) sit beside the executables, as Directory.Build.targets
# stages them for the MSVC build. FASMX64.DLL is the encoder oracle's, which only prephorm (not
# built here) loads.
if(WIN32)
  file(GLOB VENDORED_DLLS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/deps/*.dll)
  list(FILTER VENDORED_DLLS EXCLUDE REGEX "/FASMX64\\.DLL$")
  list(APPEND VENDORED_DLLS ${CMAKE_SOURCE_DIR}/scripts/modules/raylib.dll)
  add_custom_target(stage_vendored_dlls ALL
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${VENDORED_DLLS} ${CMAKE_BINARY_DIR}
    VERBATIM)
  add_dependencies(phorm stage_vendored_dlls)
endif()
