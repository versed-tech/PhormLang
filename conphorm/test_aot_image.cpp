// End to end: a program built ahead of time (aot_image.h) runs as the JIT runs it.
//
// Each case compiles a program through Runtime with `aotOutput` set, links it with the host
// linker, runs the exe, and checks its exit code and stdout. They climb in order of what the
// image needs: calls into the runtime, then one imported module and
// its init hook, then `string` (rodata, and function-pointer globals whose externs bind at
// startup), then all of std with a module-level global that has a constructor, then a panic,
// which needs the image's unwind tables, then threadlocals across threads, then a global frozen
// from a compile-time #run, then foreign function pointers, then a program that calls the
// compiler. Two boundary checks close the file.
#include <platphorm/flag_registry.h>        // FlagOverride: a link map for the linkage manifest
#include <platphorm/image_run.h>           // PhormImageEntries
#include <platphorm/phorm_asan.h>          // PHORM_ASAN_BUILD
#include <platphorm/stack_danger.h>        // phormStackDangerBytes: an image's level sets it

#include <objphorm/object_file.h>

#include <transphorm/aot_image.h>
#include <transphorm/intrinsic_natives.h>
#include <transphorm/module_format.h>       // getModuleFilename
#include <transphorm/module_loader.h>
#include <transphorm/phorm_runtime.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <algorithm>
#include <cstdlib>    // _putenv_s / setenv
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>   // LoadLibraryW / GetProcAddress: the shared library's C caller
#else
#include <dlfcn.h>     // dlopen / dlsym: the shared library's C caller
#endif

namespace {

#ifdef _WIN32
constexpr const char* kExeSuffix = ".exe";
#else
constexpr const char* kExeSuffix = "";
#endif

// What print ends a line with: stdout is in text mode on Windows, as it is for a JIT run.
std::string lines(std::initializer_list<const char*> each) {
#ifdef _WIN32
    constexpr const char* kEol = "\r\n";
#else
    constexpr const char* kEol = "\n";
#endif
    std::string out;
    for (const char* line : each) out += std::string(line) + kEol;
    return out;
}

std::filesystem::path exePath(const char* name) {
    return testTempDir() / (std::string(name) + kExeSuffix);
}

void checkAotImageAs(const char* name, const char* source, int exitCode, const std::string& out,
                     AotSubsystem subsystem) {
    const std::filesystem::path exe = exePath(name);
    {
        Runtime rt;
        rt.aotOutput = exe;
        rt.aotSubsystem = subsystem;
        rt.run(Strng(source), g_testOptLevel);
    }
    std::string captured;
    const int rc = runProcess({exe.string()}, &captured, /*alsoStderr=*/false);
    INFO(name << ": stdout was [" << captured << "]");
    CHECK(rc == exitCode);
    CHECK(captured == out);
}

void checkAotImage(const char* name, const char* source, int exitCode, const std::string& out) {
    checkAotImageAs(name, source, exitCode, out, AotSubsystem::Console);
}

std::vector<uint8_t> fileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

#ifdef _WIN32
// A 16-bit field of a PE image's PE32+ optional header, `offset` bytes in: e_lfanew (at 0x3C)
// -> "PE\0\0", then the 20-byte COFF header, then the optional header.
uint16_t peOptionalHeaderU16(const std::vector<uint8_t>& image, size_t offset) {
    REQUIRE(image.size() > 0x200);
    uint32_t peAt = 0;
    std::memcpy(&peAt, &image[0x3C], 4);
    uint16_t value = 0;
    std::memcpy(&value, &image[peAt + 4 + 20 + offset], 2);
    return value;
}
constexpr size_t kPeSubsystem = 68;
constexpr size_t kPeDllCharacteristics = 70;
#endif

}  // namespace

TEST_CASE("AOT image: runtime calls and the heap", "[aot][exec]") {
    checkAotImage("aot_heap", R"PH(
        function main() -> int {
            u8* p = alloc(16);
            p[3] = 9;
            int r = p[3];
            free(p);
            return r;
        }
    )PH", 9, "");
}

TEST_CASE("AOT image: names that differ after a dot have an object each", "[aot][exec]") {
    checkAotImage("aot_dot.O0", "function main() -> int { return 3; }", 3, "");
    checkAotImage("aot_dot.O2", "function main() -> int { return 4; }", 4, "");
#ifdef _WIN32
    constexpr const char* kObjSuffix = ".obj";
#else
    constexpr const char* kObjSuffix = ".o";
#endif
    CHECK(std::filesystem::exists(testTempDir() / (std::string("aot_dot.O0") + kObjSuffix)));
    CHECK(std::filesystem::exists(testTempDir() / (std::string("aot_dot.O2") + kObjSuffix)));
}

TEST_CASE("AOT image: one imported module and its init hook", "[aot][exec]") {
    checkAotImage("aot_array", R"PH(
        import array;
        function main() -> int {
            int[] xs;
            for 1..6 : i { push(xs, int(i)); }
            int sum = 0;
            for xs : x { sum += x; }
            return sum;
        }
    )PH", 15, "");
}

TEST_CASE("AOT image: string, its rodata and its extern-bound function pointers",
          "[aot][exec]") {
    // strlen and strcmp are function-pointer globals bound to ucrtbase externs: their funcIds
    // are stamped into .data at compile time, their addresses resolved at startup.
    checkAotImage("aot_string", R"PH(
        import string;
        function main() -> int {
            string s = "hello";
            s += ", aot world";
            s += string(" (string)");
            if (strcmp("abc", "abd") >= 0) { return 1; }
            return int(len(s)) - int(strlen("ab"));
        }
    )PH", 23, "");
}

TEST_CASE("AOT image: std, print, and a global with a constructor", "[aot][exec]") {
    checkAotImage("aot_global", R"PH(
        import std;
        string g_greeting = "hello from a global";
        int g_count = 3;
        function main() -> int {
            for 0..g_count : i { print(g_greeting); }
            return g_count;
        }
    )PH", 3, lines({"hello from a global", "hello from a global", "hello from a global"}));
}
TEST_CASE("AOT image: a panic unwinds through Phorm frames", "[aot][exec]") {
    // The panic is a C++ exception thrown two Phorm frames below main; it reaches the image's
    // C main only through the image's unwind data (.pdata / .xdata, or the registered SysV
    // frames). Without it the process dies mid-unwind.
    checkAotImage("aot_panic", R"PH(
        import std;
        function inner(int n) -> int {
            if (n > 2) { panic(`n too large: {n}`); }
            return n;
        }
        function outer(int n) -> int { return inner(n) + 1; }
        function main() -> int {
            print("before");
            return outer(5);
        }
    )PH", 1, lines({"before"}));
}
TEST_CASE("AOT image: threadlocals are per thread", "[aot][exec]") {
    // The block pointer is read through the runtime's displacement variable (OpndTlsDisp),
    // since the TCB slot is reserved after the image was linked. Four workers each count in
    // their own instance; main's stays at its own value.
    checkAotImage("aot_tls", R"PH(
        import thread;
        import atomic;
        threadlocal int t_count;
        function main() -> int {
            atomic<i64> wrong;
            atomic<i64>* wrong_p = &wrong;
            t_count = 7;
            i64<4> handles;
            for 0..4 : w {
                closure() -> void worker = closure() -> void {
                    for 0..1000 : j { t_count = t_count + 1; }
                    if (t_count != 1000) { fetch_add(wrong_p, 1); }
                };
                Thread th = spawn_thread(worker);
                if (th.tag == Thread::ok) { handles[w] = th.ok; }
            }
            for 0..4 : w { join(handles[w]); }
            if (load(wrong_p) != 0) { return 1; }
            return t_count;
        }
    )PH", 7, "");
}
TEST_CASE("AOT image: a frozen #run global thaws in the image", "[aot][exec]") {
    // The string array is built at compile time and frozen into rodata with its internal
    // pointers as relocations; __phorm_thaw rewrites them in place at startup (so the image's
    // rodata block is writable) and copy-constructs the global from it.
    checkAotImage("aot_run", R"PH(
        import std;
        function make_names() -> string[] {
            string[] out;
            push(out, string("alpha, long enough to be on the heap"));
            push(out, string("beta"));
            push(out, string("gamma, also long enough for the heap"));
            return out;
        }
        string[] G_NAMES = #run { return make_names(); };
        function main() -> int {
            int total = 0;
            for G_NAMES : n { total += int(len(n)); }
            print(G_NAMES[2]);
            return total;
        }
    )PH", 76, lines({"gamma, also long enough for the heap"}));
}
TEST_CASE("AOT image: foreign function pointers both ways", "[aot][exec]") {
    // One F(addr) site bound to two DISTINCT addresses: the second mints a slot out of the
    // image's spares, and the first stays bound. Then c_callback hands qsort a Phorm comparator,
    // which the C library calls from its own frames.
    checkAotImage("aot_ffp", R"PH(
        #if (PLATFORM == "Windows")
        #from "kernel32" {
            extern function GetModuleHandleA(char* name) -> u8*;
            extern function GetProcAddress(u8* mod, char* name) -> u8*;
        }
        #from "ucrtbase" {
            extern function qsort(u8* base, size_t n, size_t width, u8* compare) -> void;
        }
        function crt_symbol(char* name) -> u8* {
            return GetProcAddress(GetModuleHandleA("ucrtbase.dll"), name);
        }
        #else
        #from "libc.so.6" {
            extern function dlsym(u8* handle, char* name) -> u8*;
            extern function qsort(u8* base, size_t n, size_t width, u8* compare) -> void;
        }
        // RTLD_DEFAULT: null.
        function crt_symbol(char* name) -> u8* { return dlsym(null, name); }
        #endif
        using PFN_STR = function_ptr(char*) -> i32;
        using PFN_CMP = function_ptr(u8*, u8*) -> i32;
        function crt_fn(char* name) -> PFN_STR { return PFN_STR(crt_symbol(name)); }
        function cmp_desc(u8* a, u8* b) -> i32 {
            i32* x = i32*(a);
            i32* y = i32*(b);
            if (*x < *y) { return 1; }
            if (*x > *y) { return -1; }
            return 0;
        }
        function main() -> int {
            PFN_STR length = crt_fn("strlen");
            PFN_STR number = crt_fn("atoi");
            if (length("hello") != 5) { return 1; }
            if (number("42") != 42) { return 2; }
            if (length("abc") != 3) { return 3; }
            i32<4> a;
            a[0] = 3; a[1] = 9; a[2] = 1; a[3] = 5;
            PFN_CMP desc = cmp_desc;
            qsort(&a[0], size_t(4), size_t(4), c_callback(desc));
            return int(a[0]) * 10 + int(a[3]);
        }
    )PH", 91, "");
}

TEST_CASE("AOT image: a program that calls the compiler links it", "[aot][exec]") {
    // `compile` reaches natives defined in transphorm, so this image's link adds the compiler's
    // libraries; one that does not call the compiler links the runtime alone.
    checkAotImage("aot_compiler", R"PH(
        import std;
        import compiler;
        function main() -> int {
            CompileResult bad = compile("function main() -> int { return undefined_name; }");
            CompileResult good = compile("function main() -> int { return 0; }");
            CompileResult host = compile("#if (PLATFORM == \"Wasm\")\nbroken\n#elseif (#defined(X86_LEVEL))\nfunction main() -> int { return 0; }\n#endif");
            print(`bad={len(bad.diagnostics) > 0} good={len(good.diagnostics)} host={len(host.diagnostics)}`);
            return 0;
        }
    )PH", 0, lines({"bad=true good=0 host=0"}));
}

TEST_CASE("AOT image: the loader can place it anywhere", "[aot][exec]") {
    // The image's code addresses its data RIP-relative (makeAddr), so it links
    // position-independent: a Linux image is ET_DYN (PIE), a Windows one has DYNAMIC_BASE, and
    // either is placed at a randomized address. It still has to RUN there -- the call through
    // the dispatch table, the global and the string all go through relocated addresses.
    checkAotImage("aot_pie", R"PH(
        import std;
        using PFN = function_ptr(int) -> int;
        int g_seen = 5;
        function twice(int x) -> int { return x * 2; }
        function main() -> int {
            PFN f = twice;
            print(`pie {f(g_seen)}`);
            return 0;
        }
    )PH", 0, lines({"pie 10"}));

    const std::vector<uint8_t> b = fileBytes(exePath("aot_pie"));
#ifdef _WIN32
    // IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE.
    CHECK((peOptionalHeaderU16(b, kPeDllCharacteristics) & 0x40) != 0);
    // An image is a console program unless asked otherwise: IMAGE_SUBSYSTEM_WINDOWS_CUI.
    CHECK(peOptionalHeaderU16(b, kPeSubsystem) == 3);
#else
    REQUIRE(b.size() > 0x200);
    uint16_t elfType = 0;
    std::memcpy(&elfType, &b[16], 2);
    CHECK(elfType == 3);   // ET_DYN: a position-independent executable
#endif
}

TEST_CASE("AOT image: a windowed executable", "[aot][exec]") {
    // `--subsystem windows`: on Windows the loader gives the process no console of its own. It is
    // still an ordinary program -- main's exit code is the process's, and stdio a parent hands it
    // (the pipes runProcess passes) still carries its output. Linux has no such field; the same
    // program links the same image.
    checkAotImageAs("aot_windowed", R"PH(
        import std;
        function main() -> int {
            print("no console needed");
            return 7;
        }
    )PH", 7, lines({"no console needed"}), AotSubsystem::Windows);
#ifdef _WIN32
    // IMAGE_SUBSYSTEM_WINDOWS_GUI.
    CHECK(peOptionalHeaderU16(fileBytes(exePath("aot_windowed")), kPeSubsystem) == 2);
#endif
}

#ifdef _WIN32
TEST_CASE("AOT image: a program's code page is UTF-8", "[aot][exec]") {
    // The manifest resource addUtf8Manifest puts in the object: the loader reads it, so argv and the
    // `...A` functions carry a Phorm string's bytes unchanged.
    const std::filesystem::path exe = exePath("aot_utf8");
    {
        Runtime rt;
        rt.aotOutput = exe;
        rt.run(Strng(R"PH(
            import string;
            #from "kernel32" { extern function GetACP() -> u32; }
            function main(int argc, char** argv) -> int {
                print(`{GetACP()} {argv[1]}`);
                return 0;
            }
        )PH"), g_testOptLevel);
    }
    const std::string text = "caf\xC3\xA9 \xD0\xBC\xD0\xB8\xD1\x80";
    std::string captured;
    const int rc = runProcess({exe.string(), text}, &captured, /*alsoStderr=*/false);
    CHECK(rc == 0);
    CHECK(captured == "65001 " + text + "\r\n");
}
#endif

TEST_CASE("AOT static library: a module archived on its own, linked into an image", "[aot][exec]") {
    // A static library, Windows half: the module's code comes from its archive --
    // its init runs on its own global block, an id it takes is the image's (`phorm_fid$`), its
    // extern goes through the image's table (`phorm_slot$`), and the image provides the std
    // functions it calls -- while the program passes its own function into the library.
    // Not the exe's name: on Linux the exe has no suffix, and would be this directory.
    const std::filesystem::path dir = testTempDir() / "aot_static_library_src";
    std::filesystem::create_directories(dir);
    const std::filesystem::path source = dir / "gatelib.phorm";
    const std::filesystem::path depSource = dir / "gatedep.phorm";
    auto writeDep = [&](const char* text) {
        std::ofstream out(depSource);
        out << text;
    };
    writeDep("export function gd_base() -> int { return 1; }\n");
#ifdef _WIN32
    const std::filesystem::path baseArchive = dir / "gatebase.lib";
#else
    const std::filesystem::path baseArchive = dir / "libgatebase.a";
#endif
    // A library gatelib is built on: its functions and its global reached from gatelib's archive.
    // With --preempt, as gatelib is: gatelib's charging versions call gatebase's, and a library
    // without them is refused (measured under no-inline, where gb_twice_plus stays a call).
    {
        std::ofstream out(dir / "gatebase.phorm");
        out << R"PH(
            export int g_base_calls = 0;
            export function gb_twice_plus(int x) -> int {
                g_base_calls += 1;
                return x * 2 + 1;
            }
        )PH";
    }
    AotLibraryManifest baseManifest;
    REQUIRE(compileModuleFile(dir / "gatebase.phorm",
                              dir / getModuleFilename("gatebase", static_cast<int>(g_testOptLevel)),
                              g_testOptLevel, baseArchive, true, &baseManifest));
    {
        std::ofstream out(source);
        out << R"PH(
            import std;
            import gatedep;
            import gatebase;
            #from #if (PLATFORM == "Windows") "ucrtbase" #else "libc.so.6" #endif {
                extern function abs(int x) -> int as _c_abs;
            }
            export using IntFn = function_ptr(int) -> int;
            string g_greeting = "hello from gatelib";
            export function gl_sum(int[] xs) -> int {
                int s = 0;
                for xs : x { s += x; }
                return s;
            }
            export function gl_apply(IntFn f, int x) -> int { return f(x); }
            function gl_twice(int x) -> int { return x * 2; }
            export function gl_twice_ptr() -> IntFn { return gl_twice; }
            export function gl_greet() -> string { return g_greeting; }
            export function gl_abs(int x) -> int { return _c_abs(x); }
            export function gl_base() -> int { return gd_base(); }
            IntFn g_doubler = gl_twice;
            export function gl_call_global(int x) -> int { return g_doubler(x); }
            threadlocal int t_count;
            export function gl_bump() -> int {
                t_count += 1;
                return t_count;
            }
            int g_actor_sum = 0;
            actor gl_accum() receives int {
                string tag = "acc";   // lives across the receives: the actor's frame owns it
                g_actor_sum += receive();
                g_actor_sum += receive() + int(len(tag)) - 3;
            }
            // Compile-time code: the handler, and the function it calls, keep their IR. Recursive,
            // so it is a call the handler makes rather than a body expanded into it.
            export function gl_answer_text(int n) -> char* {
                if (n <= 0) { return "40 + 2"; }
                return gl_answer_text(n - 1);
            }
            #literal gl {} lambda (char* body_c, char* suffix_c) -> Syntax {
                return parse_expr(gl_answer_text(3));
            }
            export function gl_layered(int x) -> int { return gb_twice_plus(x); }
            export function gl_base_calls() -> int { return g_base_calls; }
            export function gl_run_actor() -> int {
                actor<gl_accum>* a = spawn(gl_accum);
                send(a, 3);
                send(a, 4);
                while (alive(a)) { }
                return g_actor_sum;
            }
            export function gl_fact(int n) -> int {
                if (n <= 1) { return 1; }
                return n * gl_fact(n - 1);
            }
        )PH";
    }
#ifdef _WIN32
    const std::filesystem::path archive = dir / "gatelib.lib";
#else
    const std::filesystem::path archive = dir / "libgatelib.a";
#endif
    AotLibraryManifest manifest;
    // With its charging versions (--preempt), which this program -- no actor of its own reaches
    // the library -- never links: the second member must stay out of the link.
    REQUIRE(compileModuleFile(source, dir / getModuleFilename("gatelib", static_cast<int>(g_testOptLevel)),
                              g_testOptLevel, archive, true, &manifest));
    CHECK(std::filesystem::is_regular_file(archive));
    CHECK(manifest.hasCharging);
    CHECK(std::find(manifest.charging.versions.begin(), manifest.charging.versions.end(),
                    "gl_sum@Array<int>") != manifest.charging.versions.end());
    CHECK(std::find(manifest.ids.begin(), manifest.ids.end(), "gatelib.gl_twice@int") != manifest.ids.end());
    CHECK(!manifest.init.empty());
    CHECK(!manifest.required.empty());
    CHECK(!manifest.frames.empty());   // the actor's frame destructor, which the image registers
    // Source-free: its own functions are in the archive only.
    auto isOwned = [&](const char* name) {
        return std::find_if(manifest.owned.begin(), manifest.owned.end(),
                            [&](const auto& o) { return o.name == name; }) != manifest.owned.end();
    };
    CHECK(isOwned("gatelib.gl_sum@Array<int>"));
    // ...except what its #literal handler reaches, which a program's compile runs.
    CHECK(!isOwned("gatelib.gl_answer_text@int"));

    const char* program = R"PH(
        import std;
        import gatelib;
        function add_ten(int x) -> int { return x + 10; }
        function main() -> int {
            int[] xs = [1, 2, 3, 4];
            print(gl_greet());
            IntFn twice = gl_twice_ptr();
            int total = gl_sum(xs) + gl_apply(add_ten, 5) + gl_apply(twice, 7) + gl_abs(-6)
                      + gl_call_global(4) + gl_bump() + gl_bump() + gl_run_actor();
            total += gl_layered(5);
            total += gl_base_calls();
            total += gl{expanded at compile time};
            print(`total {total}`);
            return total;
        }
    )PH";
    const std::filesystem::path exe = exePath("aot_static_library");
    {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        rt.aotOutput = exe;
        rt.run(Strng(program), g_testOptLevel);
    }
    std::string captured;
    const int rc = runProcess({exe.string()}, &captured, /*alsoStderr=*/false);
    INFO("stdout was [" << captured << "]");
    // 10 + 15 + 14 + 6, + 8 (the function-pointer global), + 1 + 2 (the threadlocal), + 7 (the
    // actor), + 11 + 1 (through gatebase, the library gatelib is built on), + 42 (gatelib's
    // #literal handler, run while compiling the program)
    CHECK(rc == 117);
    CHECK(captured == lines({"hello from gatelib", "total 117"}));

    // The module's code is in the archive, so a run that is not an image is refused by name.
    {
        Runtime jit;
        jit.addModuleSearchPath(dir);
        CHECK_THROWS_WITH(jit.run(Strng(program), g_testOptLevel),
                          Catch::Matchers::Contains("is a static library"));
    }
    // Nor can the compile run its code: the pmod has no body for it. (A function small enough
    // to expand inline is expanded from its AST, which the pmod keeps, so the probe is one that
    // never is: a recursive one.)
    {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        rt.aotOutput = exePath("aot_static_library_comptime");
        CHECK_THROWS_WITH(rt.run(Strng(R"PH(
            import std;
            import gatelib;
            function main() -> int { int x = #run { return gl_fact(5); }; return x; }
        )PH"), g_testOptLevel), Catch::Matchers::Contains("cannot run at compile time"));
    }

    // The archive's code baked in what it was built against. A dependency whose source changed
    // but not its interface still lets the library's pmod load, and the image refuses the link
    // (a trailing comment: a body edit to a function this small changes the interface, which
    // carries its body for inlining, and so does any line moved above it, its positions with
    // it); a changed interface is refused at import. Neither may recompile the library from
    // source.
    auto buildImage = [&] {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        rt.aotOutput = exe;
        rt.run(Strng(program), g_testOptLevel);
    };
    writeDep("export function gd_base() -> int { return 1; }\n// edited\n");
    CHECK_THROWS_WITH(buildImage(),
                      Catch::Matchers::Contains("different version of module 'gatedep'"));
    writeDep("export function gd_base() -> int { return 1; }\n"
             "export function gd_more() -> int { return 3; }\n");
    CHECK_THROWS_WITH(buildImage(),
                      Catch::Matchers::Contains("static library whose pmod is out of date"));
}

TEST_CASE("AOT static library: an actor is preempted inside a library built with --preempt",
          "[aot][exec]") {
    // The library's code is compiled before any program's actors exist; with --preempt its archive holds charging versions as a second member, and
    // an image whose actors reach the library links them. Without --preempt that is refused.
    const std::filesystem::path dir = testTempDir() / "aot_preempt_library_src";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "pclib.phorm");
        out << R"PH(
            int pc_sink = 0;
            export #noinline function pc_spin(int n) -> int {
                for (int i = 0; i < n; ++i) { pc_sink += i & 7; }
                return pc_sink;
            }
        )PH";
    }
#ifdef _WIN32
    const std::filesystem::path archive = dir / "pclib.lib";
#else
    const std::filesystem::path archive = dir / "libpclib.a";
#endif
    const std::filesystem::path pmod = dir / getModuleFilename("pclib", static_cast<int>(g_testOptLevel));
    const std::string program = R"PH(
        import pclib;
        int result = 0;
        int preemptions = 0;
        actor probe() {
            result = pc_spin()PH" + std::to_string(20000 * budgetScale()) + R"PH();
            preemptions = actor_preemption_count(self());
        }
        function main() -> int {
            actor<probe>* a = spawn(probe);
            while (alive(a)) { }
            if (result != )PH" + std::to_string(70000LL * budgetScale()) + R"PH() { return 1; }   // the value, as a sentinel
            return preemptions >= 5 ? 42 : 2;
        }
    )PH";
    const std::filesystem::path exe = exePath("aot_preempt_library");
    auto buildImage = [&] {
        Runtime rt;
        rt.addModuleSearchPath(dir);
        rt.aotOutput = exe;
        rt.run(Strng(program.c_str()), g_testOptLevel);
    };

    AotLibraryManifest manifest;
    REQUIRE(compileModuleFile(dir / "pclib.phorm", pmod, g_testOptLevel, archive, true, &manifest));
    REQUIRE(manifest.hasCharging);
    buildImage();
    std::string captured;
    CHECK(runProcess({exe.string()}, &captured, /*alsoStderr=*/false) == 42);

    REQUIRE(compileModuleFile(dir / "pclib.phorm", pmod, g_testOptLevel, archive, false, &manifest));
    CHECK_FALSE(manifest.hasCharging);
    CHECK_THROWS_WITH(buildImage(), Catch::Matchers::Contains("built without its charging versions"));
}

namespace {

// Writes `source` as module `name` in `dir` and builds it into the platform's shared library
// there (`name`.dll, lib`name`.so), as `phorm --aot-shared` does: a program that only imports
// the module.
std::filesystem::path buildSharedLibrary(const std::filesystem::path& dir, const char* name,
                                         const char* source) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / (std::string(name) + ".phorm"));
        out << source;
    }
#ifdef _WIN32
    const std::filesystem::path library = dir / (std::string(name) + ".dll");
#else
    const std::filesystem::path library = dir / ("lib" + std::string(name) + ".so");
#endif
    Runtime rt;
    rt.addModuleSearchPath(dir);
    rt.aotOutput = library;
    rt.aotSharedModule = ISymbol::intern(name);
    rt.run(Strng((std::string("import ") + name + ";\n").c_str()), g_testOptLevel);
    return library;
}

// The C caller's view of a loaded shared library: LoadLibrary / dlopen.
struct LoadedLibrary {
#ifdef _WIN32
    HMODULE handle;
#else
    void* handle;
#endif

    explicit LoadedLibrary(const std::filesystem::path& path) {
#ifdef _WIN32
        handle = LoadLibraryW(path.wstring().c_str());
        if (!handle) WARN("LoadLibraryW: error " << GetLastError());
#else
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) WARN("dlopen: " << dlerror());
#endif
    }
    // The export `name`, which must exist.
    void* entry(const char* name) const {
#ifdef _WIN32
        void* p = reinterpret_cast<void*>(GetProcAddress(handle, name));
#else
        void* p = dlsym(handle, name);
#endif
        INFO("export " << name);
        REQUIRE(p != nullptr);
        return p;
    }
    // Unloads it. An ASan compiler links its ASan platphorm into the library, and an
    // ASan-compiled module must stay loaded: unloading one leaves the process's interceptors
    // (strtoll, memcpy, ...) pointing into it (Microsoft, "AddressSanitizer known issues":
    // partially sanitized executables). Measured: the next strtoll faulted inside the unloaded
    // cabi.dll.
    bool unload() const {
#ifdef __SANITIZE_ADDRESS__
        return true;
#elif defined(_WIN32)
        return FreeLibrary(handle) != 0;
#else
        return dlclose(handle) == 0;
#endif
    }
};

// The C side of cabi's structs.
struct CPair { int32_t a, b; };
struct CRgba { uint8_t r, g, b, a; };
struct CBox3 { double x, y, z; };

// The C side of cthunk's structs: the sizes Win64 C passes and returns by address, and the
// shapes SysV C passes by class -- an all-float struct in XMM registers, a pair of eightbytes
// in two registers of either kind.
struct CRgb { uint8_t r, g, b; };
struct CFive { uint8_t a, b, c, d, e; };
struct CSix { uint16_t a, b, c; };
struct CSeven { uint8_t a, b, c, d, e, f, g; };
static_assert(sizeof(CRgb) == 3 && sizeof(CFive) == 5 && sizeof(CSix) == 6 && sizeof(CSeven) == 7);
struct CV2 { float x, y; };
struct CV3 { float x, y, z; };
struct CD2 { double a, b; };
struct CMix { int64_t n; double d; };
struct CI2 { int64_t a, b; };

}  // namespace

// The cabi library: one export for each thing a C caller exercises (the tests below).
const char* const kCabiSource = R"PH(
        import std;

        export struct Pair { int a; int b; };
        export struct Rgba { u8 r; u8 g; u8 b; u8 a; };
        export struct Box3 { double x; double y; double z; };
        export enum Mode : u8 { Off, Slow, Fast, Turbo };

        // A payload-free enum crosses as its tag.
        export function mode_speed(Mode m) -> int {
            switch (m) {
                case Mode::Off:   { return 0; }
                case Mode::Slow:  { return 10; }
                case Mode::Fast:  { return 20; }
                case Mode::Turbo: { return 30; }
            }
        }
        export function mode_next(Mode m) -> Mode {
            switch (m) {
                case Mode::Off:   { return Mode::Slow; }
                case Mode::Slow:  { return Mode::Fast; }
                case Mode::Fast:  { return Mode::Turbo; }
                case Mode::Turbo: { return Mode::Off; }
            }
        }

        // A function_ptr crosses as a C function pointer, both ways.
        using IntFn = function_ptr(int) -> int;
        function triple(int x) -> int { return x * 3; }
        function negate(int x) -> int { return -x; }
        export function apply_twice(IntFn f, int x) -> int { return f(f(x)); }
        export function get_triple() -> IntFn { return triple; }
        // The function pointer after six integers: on the stack on both conventions.
        export function apply_late(int a, int b, int c, int d, int e, int f, IntFn g) -> int {
            return g(a + b + c + d + e + f);
        }
        // A function pointer returned from a call with a stack argument.
        export function pick_late(int a, int b, int c, int d, int e, int f, int which) -> IntFn {
            if (which == 3) { return triple; }
            return negate;
        }

        string g_name = "cabi";
        int g_calls = 0;
        threadlocal int t_calls;
        int g_actor_sum = 0;

        export function sum6(int a, i8 b, u16 c, int d, i8 e, int f) -> int {
            return a + b + c + d + e + f;
        }
        export function mix(int a, double b, int c, float d) -> double {
            return double(a) + b + double(c) + double(d);
        }
        export function flip(bool b) -> bool { return !b; }
        export function pair_swap(Pair p) -> Pair {
            Pair r;
            r.a = p.b;
            r.b = p.a;
            return r;
        }
        export function rgba_sum(Rgba c) -> int { return c.r + c.g + c.b + c.a; }
        export function box_len2(Box3 b) -> double { return b.x * b.x + b.y * b.y + b.z * b.z; }
        export function box_scale(Box3 b, double k) -> Box3 {
            Box3 r;
            r.x = b.x * k;
            r.y = b.y * k;
            r.z = b.z * k;
            return r;
        }
        export function name_len(char* s) -> int {
            string t = s;
            return int(len(t));
        }
        export function write_out(int* out, int v) -> void { out = v * 2; }
        export function greeting_len() -> int { return int(len(g_name)); }
        export function bump() -> int {
            g_calls += 1;
            t_calls += 1;
            return t_calls;
        }
        export function calls() -> int { return g_calls; }

        // A C thread's threadlocals are destroyed when the thread ends.
        int g_thread_exits = 0;
        struct Tracker { int n; };
        destructor Tracker { g_thread_exits += 1; }
        threadlocal Tracker t_tracker;
        export function touch_tracker() -> int {
            t_tracker.n += 1;
            return t_tracker.n;
        }
        export function thread_exits() -> int { return g_thread_exits; }

        actor accum() receives int {
            g_actor_sum += receive();
            g_actor_sum += receive();
        }
        export function run_actor() -> int {
            actor<accum>* a = spawn(accum);
            send(a, 3);
            send(a, 4);
            wait_for_actor(a, 5000);
            return g_actor_sum;
        }

        // A panic on an actor ends that actor, not the host.
        actor bomb() receives int {
            if (receive() > 0) { panic("the bomb actor panics"); }
        }
        export function bomb_actor() -> int {
            actor<bomb>* a = spawn(bomb);
            send(a, 1);
            if (!wait_for_actor(a, 5000)) { return -1; }
            return alive(a) ? 0 : 1;
        }

        // A loop on an actor charges its inline preemption check, whose slots a shared library
        // reaches through its own entry (they are its thread-locals). Preempted, and the value
        // right.
        int g_spin_sum = 0;
        int g_spin_pre = 0;
        actor spinner(int n) {
            int s = 0;
            for (int i = 0; i < n; ++i) { s += (i ^ (i >> 3)) & 7; }
            g_spin_sum = s;
            g_spin_pre = actor_preemption_count(self());
        }
        export function spin_actor() -> int {
            actor<spinner>* a = spawn(spinner, 2000000);
            if (!wait_for_actor(a, 30000)) { return -1; }
            return g_spin_pre > 0 ? g_spin_sum : -2;
        }
    )PH";

// What cabi's spin_actor computes.
int cabiSpinSum() {
    int sum = 0;
    for (int i = 0; i < 2000000; ++i) sum += (i ^ (i >> 3)) & 7;
    return sum;
}

TEST_CASE("AOT shared library: called from C, initialized on first call, shut down", "[aot][exec]") {
    // conphorm is the C caller. Each export is C-callable
    // as it stands -- narrow integers arriving with garbage above their width (on Win64 in
    // registers and on the stack), floats in their slots, structs by value in a register (4 and
    // 8 bytes) and at 24 bytes both ways (Win64 by address, SysV on the stack and through a
    // hidden pointer) -- and the library initializes itself on the first call (its global with
    // a constructor is built), gives a second thread its own threadlocals (on Linux through the
    // TLS descriptor), runs an actor, and shuts down so it can be unloaded.
    const std::filesystem::path path = buildSharedLibrary(testTempDir() / "aot_shared_src", "cabi", kCabiSource);
    const LoadedLibrary lib(path);
    REQUIRE(lib.handle != nullptr);
    auto entry = [&](const char* name) { return lib.entry(name); };
    // The values a C caller may leave above a narrow argument's width, in a register and (on
    // Win64, the fifth and sixth) in a stack slot: the callee must not read them.
    using Sum6Wide = int (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
    // The first call initializes the library.
    CHECK(reinterpret_cast<Sum6Wide>(entry("sum6"))(
              0xDEADBEEF00000064ull,     // int 100
              0xDEADBEEFCAFE12FDull,     // i8 -3
              0xDEADBEEFCAFEEA60ull,     // u16 60000
              0x12345678FFFFFFCEull,     // int -50
              0x123456789ABCDEFBull,     // i8 -5
              0xAAAAAAAA00000007ull)     // int 7
          == 60049);
    CHECK(reinterpret_cast<int (*)()>(entry("cabi_init"))() == 0);
    CHECK(reinterpret_cast<int (*)(int, int8_t, uint16_t, int, int8_t, int)>(entry("sum6"))(
              1, 2, 3, 4, 5, 6) == 21);
    CHECK(reinterpret_cast<double (*)(int, double, int, float)>(entry("mix"))(1, 2.5, 3, 0.5f) == 7.0);
    CHECK(reinterpret_cast<bool (*)(uint64_t)>(entry("flip"))(0xFFFFFFFFFFFFFF01ull) == false);
    CHECK(reinterpret_cast<bool (*)(uint64_t)>(entry("flip"))(0xFFFFFFFFFFFFFF00ull) == true);
    const CPair swapped = reinterpret_cast<CPair (*)(CPair)>(entry("pair_swap"))(CPair{1, 2});
    CHECK(swapped.a == 2);
    CHECK(swapped.b == 1);
    CHECK(reinterpret_cast<int (*)(CRgba)>(entry("rgba_sum"))(CRgba{10, 20, 30, 40}) == 100);
    CHECK(reinterpret_cast<int (*)(uint64_t)>(entry("rgba_sum"))(0xBADC0FFE04030201ull) == 10);
    CHECK(reinterpret_cast<double (*)(CBox3)>(entry("box_len2"))(CBox3{1, 2, 3}) == 14.0);
    const CBox3 scaled = reinterpret_cast<CBox3 (*)(CBox3, double)>(entry("box_scale"))(CBox3{1, 2, 3}, 2.0);
    CHECK(scaled.x == 2.0);
    CHECK(scaled.y == 4.0);
    CHECK(scaled.z == 6.0);
    // Function pointers, both ways: a C function into Phorm, a Phorm function out to C, and that
    // one back in again.
    using IntFn = int (*)(int);
    const IntFn add1 = +[](int x) { return x + 1; };
    auto applyTwice = reinterpret_cast<int (*)(IntFn, int)>(entry("apply_twice"));
    CHECK(applyTwice(add1, 5) == 7);
    const IntFn tripled = reinterpret_cast<IntFn (*)()>(entry("get_triple"))();
    REQUIRE(tripled != nullptr);
    CHECK(tripled(4) == 12);
    CHECK(applyTwice(tripled, 2) == 18);
    CHECK(reinterpret_cast<int (*)(int, int, int, int, int, int, IntFn)>(entry("apply_late"))(
              1, 2, 3, 4, 5, 6, add1) == 22);
    auto pickLate = reinterpret_cast<IntFn (*)(int, int, int, int, int, int, int)>(entry("pick_late"));
    const IntFn picked = pickLate(1, 2, 3, 4, 5, 6, 3);
    REQUIRE(picked != nullptr);
    CHECK(picked(5) == 15);
    CHECK(pickLate(1, 2, 3, 4, 5, 6, 0)(5) == -5);
    // An enum crosses as its u8 tag; garbage a C caller leaves above it must not reach the switch.
    CHECK(reinterpret_cast<int (*)(uint64_t)>(entry("mode_speed"))(0xFFFFFFFFFFFFFF02ull) == 20);
    CHECK(reinterpret_cast<int (*)(uint8_t)>(entry("mode_speed"))(3) == 30);
    CHECK(reinterpret_cast<uint8_t (*)(uint8_t)>(entry("mode_next"))(1) == 2);
    CHECK(reinterpret_cast<uint8_t (*)(uint8_t)>(entry("mode_next"))(3) == 0);
    CHECK(reinterpret_cast<int (*)(const char*)>(entry("name_len"))("hello") == 5);
    int out = 0;
    reinterpret_cast<void (*)(int*, int)>(entry("write_out"))(&out, 21);
    CHECK(out == 42);
    CHECK(reinterpret_cast<int (*)()>(entry("greeting_len"))() == 4);

    auto bump = reinterpret_cast<int (*)()>(entry("bump"));
    CHECK(bump() == 1);
    CHECK(bump() == 2);
    int otherThread = 0;
    std::thread([&] { otherThread = bump(); }).join();
    CHECK(otherThread == 1);   // a thread the runtime never saw has its own threadlocals
    CHECK(reinterpret_cast<int (*)()>(entry("calls"))() == 3);
    // A C thread's threadlocals are destroyed when it ends -- every slot of every thread that was given a block, touched or not, as for a
    // Phorm thread (threadlocal_selftest): the bump thread above, and this one.
    auto touch = reinterpret_cast<int (*)()>(entry("touch_tracker"));
    int touched = 0;
    std::thread([&] { touched = touch(); }).join();
    CHECK(touched == 1);
    CHECK(reinterpret_cast<int (*)()>(entry("thread_exits"))() == 2);

    CHECK(reinterpret_cast<int (*)()>(entry("run_actor"))() == 7);
    // The actor died of its panic; the library (and this process) carry on.
    CHECK(reinterpret_cast<int (*)()>(entry("bomb_actor"))() == 1);
    CHECK(reinterpret_cast<int (*)()>(entry("calls"))() == 3);
    CHECK(reinterpret_cast<int (*)()>(entry("spin_actor"))() == cabiSpinSum());

    reinterpret_cast<void (*)()>(entry("cabi_shutdown"))();
    CHECK(lib.unload());
}

#ifdef _WIN32
TEST_CASE("AOT shared library: a host whose first 64 TLS slots are taken", "[aot][exec]") {
    // A host that has loaded enough DLLs has no TlsAlloc slot below 64 left: Excel opening an
    // add-in from its command line handed out index 65. A slot past 63 lives behind the TEB's
    // expansion pointer, which a gs:[disp32] cannot reach, so the library keeps its per-thread
    // block and preemption slots as the DLL's own thread-locals and takes no TlsAlloc slot.
    // Built first: the build runs the compiler's runtime, in this process. Its own module name: the
    // shared library test's cabi is on this process's module path too, and one name is one module.
    const std::filesystem::path path = buildSharedLibrary(testTempDir() / "aot_shared_tls64", "cabi_tls64", kCabiSource);

    // Every slot below 64 the process has free, and the first one past it, given back however
    // the test ends: a later test with them still taken would fail for this one's reason.
    struct TakenSlots {
        std::vector<DWORD> indices;
        ~TakenSlots() { for (DWORD idx : indices) TlsFree(idx); }
    } taken;
    for (DWORD idx = TlsAlloc(); idx != TLS_OUT_OF_INDEXES; idx = TlsAlloc()) {
        taken.indices.push_back(idx);
        if (idx >= 64) break;
    }
    REQUIRE(!taken.indices.empty());
    REQUIRE(taken.indices.back() >= 64);

    const LoadedLibrary lib(path);
    REQUIRE(lib.handle != nullptr);
    auto entry = [&](const char* name) { return lib.entry(name); };
    CHECK(reinterpret_cast<int (*)()>(entry("cabi_tls64_init"))() == 0);
    auto bump = reinterpret_cast<int (*)()>(entry("bump"));
    CHECK(bump() == 1);
    CHECK(bump() == 2);
    int otherThread = 0;
    std::thread([&] { otherThread = bump(); }).join();
    CHECK(otherThread == 1);
    CHECK(reinterpret_cast<int (*)()>(entry("run_actor"))() == 7);
    CHECK(reinterpret_cast<int (*)()>(entry("spin_actor"))() == cabiSpinSum());
    reinterpret_cast<void (*)()>(entry("cabi_tls64_shutdown"))();
    CHECK(lib.unload());
}
#endif

TEST_CASE("AOT shared library: structs by value cross as C places them", "[aot][exec]") {
    // Win64 C passes and returns a struct of 3, 5, 6 or 7
    // bytes by address, Phorm in a register: those cross through a thunk. As parameters -- in a
    // register and on the stack, between floats -- and as results, whose hidden pointer moves
    // every argument a position along: `shifted` has a float moving from the stack to XMM3, a
    // struct pointer landing on the stack, and stack arguments moving between slots. Its first
    // call initializes the library, so the slow path reaches a thunk too.
    // SysV C places a struct by the class of each eightbyte -- an all-float one in XMM
    // registers, a pair of eightbytes in two registers, and the whole struct on the stack once
    // the registers it needs have run out (`exhausted`) -- which Phorm's own convention already
    // follows on SysV, so none of these needs a thunk there.
    const std::filesystem::path path = buildSharedLibrary(testTempDir() / "aot_shared_thunk", "cthunk", R"PH(
        import std;

        export struct Rgb { u8 r; u8 g; u8 b; };
        export struct Five { u8 a; u8 b; u8 c; u8 d; u8 e; };
        export struct Six { u16 a; u16 b; u16 c; };
        export struct Seven { u8 a; u8 b; u8 c; u8 d; u8 e; u8 f; u8 g; };
        export struct V2 { float x; float y; };
        export struct V3 { float x; float y; float z; };
        export struct D2 { double a; double b; };
        export struct Mix { i64 n; double d; };
        export struct I2 { i64 a; i64 b; };

        export function i2_swap(I2 p) -> I2 {
            I2 r;
            r.a = p.b;
            r.b = p.a;
            return r;
        }
        export function v2_add(V2 a, V2 b) -> V2 {
            V2 r;
            r.x = a.x + b.x;
            r.y = a.y + b.y;
            return r;
        }
        export function v3_dot(V3 a, V3 b) -> float { return a.x * b.x + a.y * b.y + a.z * b.z; }
        export function v3_scale(V3 a, float k) -> V3 {
            V3 r;
            r.x = a.x * k;
            r.y = a.y * k;
            r.z = a.z * k;
            return r;
        }
        export function d2_swap(D2 d) -> D2 {
            D2 r;
            r.a = d.b;
            r.b = d.a;
            return r;
        }
        export function mix_of(i64 n, double d) -> Mix {
            Mix m;
            m.n = n;
            m.d = d;
            return m;
        }
        export function exhausted(i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, Mix m, double x) -> double {
            return double(a + b + c + d + e + f + m.n) + m.d + x;
        }

        export function rgb_code(Rgb c) -> int {
            int r = c.r;
            int g = c.g;
            int b = c.b;
            return r * 65536 + g * 256 + b;
        }
        export function five_code(Five f) -> int {
            int code = f.a;
            code = code * 10 + f.b;
            code = code * 10 + f.c;
            code = code * 10 + f.d;
            return code * 10 + f.e;
        }
        export function six_code(Six s) -> int {
            int a = s.a;
            int b = s.b;
            int c = s.c;
            return a * 1000000 + b * 1000 + c;
        }
        export function seven_code(Seven s) -> int {
            int code = s.a;
            code = code * 10 + s.b;
            code = code * 10 + s.c;
            code = code * 10 + s.d;
            code = code * 10 + s.e;
            code = code * 10 + s.f;
            return code * 10 + s.g;
        }
        export function on_stack(int a, int b, int c, int d, Rgb e, Seven f) -> int {
            return a + b + c + d + rgb_code(e) + seven_code(f);
        }
        export function between(double x, Rgb c, float y) -> double {
            return x + double(rgb_code(c)) + double(y);
        }
        export function rgb_of(int code) -> Rgb {
            Rgb r;
            r.r = u8(code / 65536);
            r.g = u8(code / 256 % 256);
            r.b = u8(code % 256);
            return r;
        }
        export function six_of(int a, int b, int c) -> Six {
            Six s;
            s.a = u16(a);
            s.b = u16(b);
            s.c = u16(c);
            return s;
        }
        export function seven_rev(Seven s) -> Seven {
            Seven r;
            r.a = s.g;
            r.b = s.f;
            r.c = s.e;
            r.d = s.d;
            r.e = s.c;
            r.f = s.b;
            r.g = s.a;
            return r;
        }
        export function shifted(Rgb c, double x, int a, double y, int b, Rgb d, double z) -> Rgb {
            Rgb r;
            r.r = c.r + d.r;
            r.g = u8(x + y + z);
            r.b = u8(a + b);
            return r;
        }
    )PH");

    const LoadedLibrary lib(path);
    REQUIRE(lib.handle != nullptr);
    auto entry = [&](const char* name) { return lib.entry(name); };
    const CRgb sum =reinterpret_cast<CRgb (*)(CRgb, double, int, double, int, CRgb, double)>(
        entry("shifted"))(CRgb{1, 2, 3}, 1.5, 10, 2.5, 20, CRgb{4, 5, 6}, 3.0);
    CHECK(sum.r == 5);
    CHECK(sum.g == 7);
    CHECK(sum.b == 30);
    CHECK(reinterpret_cast<int (*)(CRgb)>(entry("rgb_code"))(CRgb{1, 2, 3}) == 0x010203);
    CHECK(reinterpret_cast<int (*)(CFive)>(entry("five_code"))(CFive{1, 2, 3, 4, 5}) == 12345);
    CHECK(reinterpret_cast<int (*)(CSix)>(entry("six_code"))(CSix{7, 65535, 9}) == 72535009);
    CHECK(reinterpret_cast<int (*)(CSeven)>(entry("seven_code"))(CSeven{1, 2, 3, 4, 5, 6, 7}) ==
          1234567);
    CHECK(reinterpret_cast<int (*)(int, int, int, int, CRgb, CSeven)>(entry("on_stack"))(
              1, 2, 3, 4, CRgb{0, 1, 0}, CSeven{7, 6, 5, 4, 3, 2, 1}) == 10 + 256 + 7654321);
    CHECK(reinterpret_cast<double (*)(double, CRgb, float)>(entry("between"))(0.5, CRgb{0, 0, 9}, 0.25f) ==
          9.75);
    const CRgb rgb = reinterpret_cast<CRgb (*)(int)>(entry("rgb_of"))(0x0A0B0C);
    CHECK(rgb.r == 10);
    CHECK(rgb.g == 11);
    CHECK(rgb.b == 12);
    const CSix six = reinterpret_cast<CSix (*)(int, int, int)>(entry("six_of"))(1, 60000, 3);
    CHECK(six.a == 1);
    CHECK(six.b == 60000);
    CHECK(six.c == 3);
    const CSeven rev = reinterpret_cast<CSeven (*)(CSeven)>(entry("seven_rev"))(CSeven{1, 2, 3, 4, 5, 6, 7});
    CHECK((rev.a == 7 && rev.b == 6 && rev.c == 5 && rev.d == 4 && rev.e == 3 && rev.f == 2 &&
           rev.g == 1));

    const CV2 v2 = reinterpret_cast<CV2 (*)(CV2, CV2)>(entry("v2_add"))(CV2{1.5f, 2.0f}, CV2{0.25f, 3.0f});
    CHECK(v2.x == 1.75f);
    CHECK(v2.y == 5.0f);
    CHECK(reinterpret_cast<float (*)(CV3, CV3)>(entry("v3_dot"))(CV3{1, 2, 3}, CV3{4, 5, 6}) == 32.0f);
    const CV3 v3 = reinterpret_cast<CV3 (*)(CV3, float)>(entry("v3_scale"))(CV3{1, 2, 3}, 0.5f);
    CHECK(v3.x == 0.5f);
    CHECK(v3.y == 1.0f);
    CHECK(v3.z == 1.5f);
    // A swap of a register pair: each return register takes the other argument register,
    // which a dead-copy pass that does not know `ret` reads XMM1 (or RDX) breaks.
    const CI2 i2 = reinterpret_cast<CI2 (*)(CI2)>(entry("i2_swap"))(CI2{-3, 40});
    CHECK(i2.a == 40);
    CHECK(i2.b == -3);
    const CD2 d2 = reinterpret_cast<CD2 (*)(CD2)>(entry("d2_swap"))(CD2{1.25, -2.5});
    CHECK(d2.a == -2.5);
    CHECK(d2.b == 1.25);
    const CMix mix = reinterpret_cast<CMix (*)(int64_t, double)>(entry("mix_of"))(-7, 0.125);
    CHECK(mix.n == -7);
    CHECK(mix.d == 0.125);
    CHECK(reinterpret_cast<double (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, CMix,
                                      double)>(entry("exhausted"))(1, 2, 3, 4, 5, 6, CMix{100, 0.5},
                                                                   0.25) == 121.75);

    reinterpret_cast<void (*)()>(entry("cthunk_shutdown"))();
    CHECK(lib.unload());
}

namespace {

// Compiles `cSource` as main.c in `dir` with the platform's C compiler -- warnings as errors, so
// the header must be warning-clean too -- links it against the shared library of `module` there,
// runs it, and returns its exit code. The C compiler's report is the failure's reason.
int buildAndRunC(const std::filesystem::path& dir, const char* module, const std::string& cSource) {
    {
        std::ofstream out(dir / "main.c");
        out << cSource;
    }
    std::string report;
#if PHORM_AOT_MSVC_TOOLCHAIN
    // cl.exe needs the developer environment, which a test process does not have.
    std::string install;
    const char* pf86 = std::getenv("ProgramFiles(x86)");
    REQUIRE(pf86 != nullptr);
    REQUIRE(runProcess({std::string(pf86) + "\\Microsoft Visual Studio\\Installer\\vswhere.exe", "-latest",
                        "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property", "installationPath"}, &install, false) == 0);
    while (!install.empty() && (install.back() == '\r' || install.back() == '\n')) install.pop_back();
    {
        std::ofstream bat(dir / "build.bat");
        bat << "@echo off\r\ncall \"" << install << "\\VC\\Auxiliary\\Build\\vcvars64.bat\" > nul\r\n"
            << "cd /d \"" << dir.string() << "\"\r\n"
            << "cl /nologo /W4 /WX /std:c11 main.c " << module << ".lib /Fe:main.exe\r\n";
    }
    const int built = runProcess({"cmd.exe", "/c", (dir / "build.bat").string()}, &report, true);
    INFO("cl: " << report);
    REQUIRE(built == 0);
    return runProcess({(dir / "main.exe").string()}, nullptr, false);
#else
    // The driver the image was linked with, compiling C (`-x c`: under MinGW that driver is the
    // C++ one that built the compiler). Under MinGW the library is linked by its DLL, found
    // beside main.exe when it runs, and the program's own runtime statically.
#ifdef _WIN32
    const std::string exe = (dir / "main.exe").string();
#else
    const std::string exe = (dir / "main").string();
#endif
    std::vector<std::string> cc = aotDriverCommand();
    cc.insert(cc.end(), {"-x", "c", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o", exe,
                         (dir / "main.c").string()});
#ifdef _WIN32
    // The import library by name (a -l search under -static looks for static archives only), not
    // as C, and the program's own runtime static.
    cc.insert(cc.end(), {"-x", "none", (dir / (std::string(module) + ".dll.a")).string(), "-static"});
#else
    cc.insert(cc.end(), {"-L" + dir.string(), std::string("-l") + module, "-Wl,-rpath," + dir.string()});
#ifdef PHORM_ASAN_BUILD
    // The library needs ASan's runtime, which must be loaded before it: the program links it.
    cc.push_back("-fsanitize=address");
#endif
#endif
    const int built = runProcess(cc, &report, true);
    INFO("cc: " << report);
    REQUIRE(built == 0);
    return runProcess({exe}, nullptr, false);
#endif
}

}  // namespace

namespace {

// The shared libraries `library` needs loaded beside it: its PE import table's DLLs on Windows,
// its ELF DT_NEEDED entries on Linux. Empty for a library that links nothing.
std::vector<std::string> librariesNeeded(const std::filesystem::path& library) {
    std::vector<std::string> needed;
#ifdef _WIN32
    std::ifstream in(library, std::ios::binary);
    const std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto u16 = [&](size_t at) { uint16_t v = 0; std::memcpy(&v, b.data() + at, 2); return v; };
    auto u32 = [&](size_t at) { uint32_t v = 0; std::memcpy(&v, b.data() + at, 4); return v; };
    REQUIRE(b.size() > 0x40);
    const size_t pe = u32(0x3C);
    const size_t optional = pe + 24;
    REQUIRE(u16(optional) == 0x20B);   // PE32+
    const uint32_t importRva = u32(optional + 112 + 8);
    if (importRva == 0) return needed;
    // An RVA to a file offset, through the section table.
    const size_t sections = optional + u16(pe + 20);
    auto offsetOf = [&](uint32_t rva) -> size_t {
        for (uint16_t s = 0; s < u16(pe + 6); ++s) {
            const size_t h = sections + 40 * s;
            const uint32_t va = u32(h + 12), size = u32(h + 16), raw = u32(h + 20);
            if (rva >= va && rva < va + size) return raw + (rva - va);
        }
        FAIL("an RVA in no section");
        return 0;
    };
    for (size_t d = offsetOf(importRva); u32(d + 12) != 0; d += 20)
        needed.push_back(reinterpret_cast<const char*>(b.data() + offsetOf(u32(d + 12))));
#else
    std::string out;
    REQUIRE(runProcess({"readelf", "-d", library.string()}, &out, false) == 0);
    size_t at = 0;
    while ((at = out.find("(NEEDED)", at)) != std::string::npos) {
        const size_t open = out.find('[', at), close = out.find(']', open);
        needed.push_back(out.substr(open + 1, close - open - 1));
        at = close;
    }
#endif
    return needed;
}

}  // namespace

TEST_CASE("AOT shared library: a module of its own code alone links no runtime", "[aot][exec]") {
    // A module whose code reaches only its own functions, rodata
    // and globals needs nothing of the runtime -- no guard, no init -- so its library links
    // neither platphorm nor, with nothing undefined, the C runtime: it needs no other library
    // at all (any runtime object would bring KERNEL32 / libc with it). It still runs: a call
    // between its own functions, a global, and (Win64) a struct thunk both ways.
    const std::filesystem::path path = buildSharedLibrary(testTempDir() / "aot_shared_tier0", "tier0", R"PH(
        export struct Rgb { u8 r; u8 g; u8 b; };

        int g_scale = 3;

        function scale(int x) -> int { return x * g_scale; }
        export function scaled_sum(int a, int b) -> int { return scale(a) + scale(b); }
        export function brighter(Rgb c, int by) -> Rgb {
            Rgb r;
            r.r = u8(int(c.r) + by);
            r.g = u8(int(c.g) + by);
            r.b = u8(int(c.b) + by);
            return r;
        }
    )PH");
    CHECK(librariesNeeded(path).empty());

    const LoadedLibrary lib(path);
    REQUIRE(lib.handle != nullptr);
    auto entry = [&](const char* name) { return lib.entry(name); };
    CHECK(reinterpret_cast<int (*)()>(entry("tier0_init"))() == 0);
    CHECK(reinterpret_cast<int (*)(int, int)>(entry("scaled_sum"))(2, 5) == 21);
    const CRgb lit = reinterpret_cast<CRgb (*)(CRgb, int)>(entry("brighter"))(CRgb{1, 2, 3}, 10);
    CHECK(lit.r == 11);
    CHECK(lit.g == 12);
    CHECK(lit.b == 13);
    reinterpret_cast<void (*)()>(entry("tier0_shutdown"))();
    CHECK(lib.unload());
}

namespace {

// The linker option that writes the link's map to `map`.
std::string mapOption(const std::filesystem::path& map) {
#if PHORM_AOT_MSVC_TOOLCHAIN
    return "/MAP:" + map.string();
#else
    return "-Wl,-Map=" + map.string();
#endif
}

// The runtime objects a link brought in, by stem (`allocator`, `actor_runtime`), from its map:
// `platphorm:<obj>.obj` in a link.exe map, `libplatphorm.a(<obj>.cpp.o)` in a GNU ld one. lld
// linking MinGW names a member by itself, `<obj>.cpp.obj:(<section>)`, and only the CMake-built
// archives' members are named that way (the C runtime's objects come with their paths).
std::set<std::string> runtimeObjectsLinked(const std::filesystem::path& map) {
    std::ifstream in(map);
    REQUIRE(in);
    std::set<std::string> objects;
    std::string line;
#if PHORM_AOT_MSVC_TOOLCHAIN
    const std::string marker = "platphorm:";
    const char end = ' ';
#else
    const std::string marker = "libplatphorm.a(";
    const char end = ')';
#endif
    while (std::getline(in, line)) {
        std::string object;
        if (const size_t at = line.find(marker); at != std::string::npos) {
            const size_t start = at + marker.size();
            object = line.substr(start, line.find_first_of(std::string(1, end) + "\r", start) - start);
        }
#if !PHORM_AOT_MSVC_TOOLCHAIN && defined(_WIN32)
        else if (const size_t at = line.find(".cpp.obj:("); at != std::string::npos) {
            const size_t start = line.find_last_of(" \t\\/", at) + 1;
            object = line.substr(start, at - start);
        }
#endif
        if (!object.empty()) objects.insert(object.substr(0, object.find('.')));
    }
    return objects;
}

}  // namespace

TEST_CASE("AOT shared library: the runtime each kind of module links", "[aot][exec]") {
    // The linkage manifest: what of the runtime a library links follows from
    // what its code uses, so a new hard reference from the runtime's core fails a named fixture
    // here instead of quietly growing every library. `mustNot` is what the fixture's code does
    // not reach and its link must not bring.
    struct Fixture {
        const char*              name;
        const char*              source;
        std::vector<std::string> must;
        std::vector<std::string> mustNot;
    };
    // What a library that uses neither actors, fibers, externs nor F(addr) sites must not link:
    // the scheduler and its I/O, the fiber and coroutine runtimes, the process's signal
    // disposition (an executable's), the foreign-pointer binder and the library loader -- and,
    // built without aot-track-allocs, the allocation tracker and the symbolization it reports with.
    const std::vector<std::string> noScheduler = {
        "actor_runtime", "context_switch", "coroutine_runtime", "fiber_seh", "signal_runtime",
        "foreign_bind", "native_library", "alloc_tracker", "symbol_resolve",
#ifdef _WIN32
        "io_backend_iocp",
#else
        "io_backend_epoll",
#endif
    };
    const Fixture fixtures[] = {
        {"lm_pure", R"PH(
            int g_base = 7;
            export function based(int x) -> int { return x + g_base; }
        )PH", {}, {}},
        {"lm_heap", R"PH(
            import memory;
            export function boxed(int x) -> int {
                int* p = int*(alloc(sizeof<int>()));
                p = x + 1;
                int r = p;
                free(p);
                return r;
            }
        )PH", {"allocator", "heap"}, noScheduler},
        {"lm_tls", R"PH(
            threadlocal int t_count;
            export function counted() -> int {
                t_count += 1;
                return t_count;
            }
        )PH", {"tls_runtime"}, noScheduler},
        {"lm_actor", R"PH(
            int g_sum = 0;
            actor adder() receives int { g_sum += receive(); }
            export function run_adder() -> int {
                actor<adder>* a = spawn(adder);
                send(a, 5);
                wait_for_actor(a, 5000);
                return g_sum;
            }
        )PH", {"actor_runtime"}, {"signal_runtime", "foreign_bind", "native_library", "alloc_tracker"}},
        // All of std imported, one string function used: the image holds only what the export
        // reaches, not the lifecycle code std's other types asked for (net's, fs's), which named
        // the I/O runtime and through it the scheduler. string binds C runtime externs, so the
        // library loader stays.
        {"lm_std", R"PH(
            import std;
            export function upper_len(char* s) -> int {
                string t = s;
                return int(len(to_upper(t)));
            }
        )PH", {"heap", "native_library"},
         {"actor_runtime", "context_switch", "coroutine_runtime", "fiber_seh", "signal_runtime",
          "foreign_bind", "alloc_tracker", "runtime_io",
#ifdef _WIN32
          "io_backend_iocp",
#else
          "io_backend_epoll",
#endif
         }},
    };
    for (const Fixture& f : fixtures) {
        INFO(f.name);
        const std::filesystem::path dir = testTempDir() / "aot_linkage" / f.name;
        std::filesystem::create_directories(dir);
        const std::filesystem::path map = dir / (std::string(f.name) + ".map");
        const FlagOverride mapped("linker-args", mapOption(map));
        const std::filesystem::path library = buildSharedLibrary(dir, f.name, f.source);
        const std::set<std::string> linked = runtimeObjectsLinked(map);
        const std::vector<std::string> needed = librariesNeeded(library);
        if (f.must.empty()) {
            // Nothing of the runtime: no platphorm object, and no library to load beside it.
            CHECK(linked.empty());
            CHECK(needed.empty());
        } else {
            CHECK_FALSE(needed.empty());
        }
        for (const std::string& object : f.must) {
            INFO("must link " << object);
            CHECK(linked.count(object) == 1);
        }
        for (const std::string& object : f.mustNot) {
            INFO("must not link " << object);
            CHECK(linked.count(object) == 0);
        }
    }
}

TEST_CASE("AOT image: the allocation tracker is linked only on request", "[aot][exec]") {
    // A shipped image allocates untracked and links
    // no tracker or symbolization; --flag aot-track-allocs=1 links it in, and then the image
    // catches what the compiler catches.
    const char* source = R"PH(
        import memory;
        function main() -> int {
            u8* p = alloc(16);
            free(p);
            free(p);
            return 0;
        }
    )PH";
    auto build = [&](const char* name, bool tracked) {
        const std::filesystem::path exe = exePath(name);
        const std::filesystem::path map = testTempDir() / (std::string(name) + ".map");
        const FlagOverride mapped("linker-args", mapOption(map));
        const FlagOverride tracking("aot-track-allocs", tracked ? "1" : "0");
        Runtime rt;
        rt.aotOutput = exe;
        rt.run(Strng(source), g_testOptLevel);
        return std::make_pair(exe, runtimeObjectsLinked(map));
    };

    // Untracked: the double free is not run, since without the tracker it is undefined.
    CHECK(build("aot_untracked", false).second.count("alloc_tracker") == 0);

    const auto [exe, linked] = build("aot_tracked", true);
    CHECK(linked.count("alloc_tracker") == 1);
    std::string captured;
    const int rc = runProcess({exe.string()}, &captured, /*alsoStderr=*/true);
    INFO("output was [" << captured << "]");
    CHECK(rc != 0);
    CHECK(captured.find("double-free") != std::string::npos);
}

// A tracked image names a bad free's call site by its Phorm function. An image has no JIT, and its
// functions' symbols are file-local (dladdr sees none), so the tracker reported the site as a
// bare address: uge's poker service on the droplet, `free from 0x10fd0e4`. The image now carries
// its functions' ranges and names (PhormImageEntries::functions), which the lookup searches.
TEST_CASE("AOT image: the allocation tracker names a bad free's Phorm function", "[aot][exec]") {
    const char* source = R"PH(
        import memory;
        #noinline function free_inside(u8* p) -> void { free(p +@ 8); }
        function main() -> int {
            u8* p = alloc(16);
            free_inside(p);
            return 0;
        }
    )PH";
    const std::filesystem::path exe = exePath("aot_tracked_site");
    const FlagOverride tracking("aot-track-allocs", "1");
    Runtime rt;
    rt.aotOutput = exe;
    rt.run(Strng(source), g_testOptLevel);
    std::string captured;
    const int rc = runProcess({exe.string()}, &captured, /*alsoStderr=*/true);
    INFO("output was [" << captured << "]");
    CHECK(rc != 0);
    CHECK(captured.find("was never allocated") != std::string::npos);
    CHECK(captured.find("free from free_inside") != std::string::npos);
    // And its callers: the site alone is often a destructor, which does not say who dropped it.
    CHECK(captured.find("<- main") != std::string::npos);
}

TEST_CASE("AOT image: an executable without fibers keeps its crash report and links no fiber runtime",
          "[aot][exec]") {
    // The crash reporter is installed at startup; the fiber half of the
    // fault handler only with the first fiber stack, so an executable that makes none links no
    // actor, coroutine or context-switch code -- and still reports a hardware fault.
    const std::filesystem::path exe = exePath("aot_crash");
    const std::filesystem::path map = testTempDir() / "aot_crash.map";
    {
        const FlagOverride mapped("linker-args", mapOption(map));
        Runtime rt;
        rt.aotOutput = exe;
        rt.run(Strng(R"PH(
            import memory;
            function main() -> int {
                int* p = int*(alloc(sizeof<int>()));
                free(p);
                int* none;   // zero-initialized: null
                none = 7;
                return 0;
            }
        )PH"), g_testOptLevel);
    }
    const std::set<std::string> linked = runtimeObjectsLinked(map);
    for (const char* object : {"actor_runtime", "coroutine_runtime", "context_switch", "fiber_seh"}) {
        INFO("must not link " << object);
        CHECK(linked.count(object) == 0);
    }
    CHECK(linked.count("crash_report") == 1);
#ifdef _WIN32
    // DbgHelp is loaded by the report, not by every start of the image.
    for (const std::string& library : librariesNeeded(exe)) {
        INFO("the image imports " << library);
        CHECK(_stricmp(library.c_str(), "dbghelp.dll") != 0);
    }
#endif
    std::string captured;
    const int rc = runProcess({exe.string()}, &captured, /*alsoStderr=*/true);
    INFO("output was [" << captured << "]");
    CHECK(rc != 0);
    CHECK(captured.find("[CRASH]") != std::string::npos);
#ifdef _WIN32
#ifdef PHORM_ASAN_BUILD
    // DbgHelp is ASan's there (symbol_resolve.cpp), so the report names a system frame by module.
    CHECK(captured.find("ntdll.dll+0x") != std::string::npos);
#else
    // A name only DbgHelp gives: the report found it.
    CHECK(captured.find("KiUserExceptionDispatcher+") != std::string::npos);
#endif
#endif
}

TEST_CASE("AOT shared library: its C header compiles, and a C program calls it", "[aot][exec]") {
    // The C header: `--aot-shared` writes chead.h beside the library. A C
    // program that includes it and links the library is built with the platform's C compiler and
    // run -- the header's layout checks (sizeof / offsetof against Phorm's) are compiled with it,
    // so a struct C lays out differently fails the build rather than a call.
    const std::filesystem::path dir = testTempDir() / "aot_shared_header";
    buildSharedLibrary(dir, "chead", R"PH(
        import std;

        export struct Vec2 { float x; float y; };
        export struct Rect { Vec2 min; Vec2 max; };
        export struct Grid { int<4> cells; u8 tag; };
        export enum Shape : u8 { Point, Circle, Square };
        export struct Item { Shape shape; double size; };
        using Scale = function_ptr(double) -> double;

        function twice(double x) -> double { return x * 2.0; }

        export function rect_area(Rect r) -> double {
            return double((r.max.x - r.min.x) * (r.max.y - r.min.y));
        }
        export function grid_sum(Grid* g) -> int {
            int s = g.tag;
            for 0..4 : i { s += g.cells[i]; }
            return s;
        }
        export function item_score(Item it, Scale f) -> double {
            int shape = 0;
            if (it.shape == Shape::Circle) { shape = 1; }
            if (it.shape == Shape::Square) { shape = 2; }
            return f(it.size) + double(shape);
        }
        export function shape_of(int n) -> Shape {
            if (n == 1) { return Shape::Circle; }
            if (n == 2) { return Shape::Square; }
            return Shape::Point;
        }
        export function name_len(char* s) -> int {
            string t = s;
            return int(len(t));
        }
        export function doubler() -> Scale { return twice; }
    )PH");
    REQUIRE(std::filesystem::is_regular_file(dir / "chead.h"));

    const int rc = buildAndRunC(dir, "chead", R"C(
        #include "chead.h"
        #include <string.h>

        static double triple(double x) { return x * 3.0; }

        int main(void) {
            Rect r = {{1.0f, 2.0f}, {4.0f, 6.0f}};
            if (rect_area(r) != 12.0) return 1;
            Grid g;
            memset(&g, 0, sizeof g);
            g.cells[0] = 1;
            g.cells[3] = 4;
            g.tag = 10;
            if (grid_sum(&g) != 15) return 2;
            Item it = {Shape_Circle, 2.0};
            if (item_score(it, triple) != 7.0) return 3;
            if (shape_of(2) != Shape_Square || shape_of(0) != Shape_Point) return 4;
            if (name_len("hello") != 5) return 5;
            double (*d)(double) = doubler();
            if (d == 0 || d(5.0) != 10.0) return 6;
            if (item_score(it, d) != 5.0) return 7;
            if (chead_init() != 0) return 8;
            chead_shutdown();
            return 0;
        }
    )C");
    CHECK(rc == 0);
}

TEST_CASE("AOT shared library: an export C cannot call is refused by name", "[aot]") {
    CHECK_THROWS_WITH(buildSharedLibrary(testTempDir() / "aot_shared_refused", "cbad", R"PH(
        import std;
        export function takes_string(string s) -> int { return 0; }
        export function over(int x) -> int { return x; }
        export function over(double x) -> int { return 0; }
        export function<T> ident(T x) -> T { return x; }
        export function cbad_init() -> int { return 0; }
        export function fine(int x) -> int { return x; }
    )PH"),
                      Catch::Matchers::Contains("'takes_string' takes") &&
                      Catch::Matchers::Contains("owns what it frees") &&
                      Catch::Matchers::Contains("'over' is overloaded") &&
                      Catch::Matchers::Contains("'ident' is generic") &&
                      Catch::Matchers::Contains("'cbad_init' is the name of the library's own"));
}

#ifdef _WIN32
// The Excel C API is Windows'.
TEST_CASE("Excel add-in: @xl_func refuses what Excel cannot call, by name", "[aot][diagnostic]") {
    // xlcall's decorator checks a worksheet function at compile time: each case is one
    // refusal, and its message names the function and what is wrong. xlcall is the Excel
    // add-in's and no part of the library: scripts/excel, beside scripts/modules.
    Runtime::ensureDefaultSearchPaths();
    std::filesystem::path excel;
    for (const std::filesystem::path& dir : ModuleLoader::searchPaths()) {
        const std::filesystem::path beside = dir / ".." / "excel";
        if (std::filesystem::exists(beside / "xlcall.phorm")) excel = beside.lexically_normal();
    }
    REQUIRE(!excel.empty());
    auto errorsOf = [&](const std::string& decl) {
        const size_t mark = ModuleLoader::searchPathMark();
        ModuleLoader::addSearchPath(excel);
        Runtime rt;
        std::string source = "import std;\nimport xlcall;\n" + decl +
                             "\nfunction main() -> int { return 0; }\n";
        rt.run(Strng(source.c_str()), g_testOptLevel);
        std::string all = allDiagnostics(rt);
        ModuleLoader::restoreSearchPaths(mark);
        return all;
    };
    auto has = diagnosticsHave;
    SECTION("a parameter type with no Excel form") {
        CHECK(has(errorsOf("@xl_func\nfunction f(char c) -> double { return 1.0; }"),
                  "@xl_func: 'f' takes char (parameter 'c'), which has no Excel form"));
    }
    SECTION("a result type with no Excel form") {
        CHECK(has(errorsOf("@xl_func\nfunction g(double x) -> char* { return \"a\"; }"),
                  "@xl_func: 'g' returns char*, which has no Excel form"));
    }
    SECTION("argument help that does not match the parameters") {
        CHECK(has(errorsOf("@xl_func(.{ args: [\"one\", \"two\"] })\nfunction h(double x) -> double { return x; }"),
                  "@xl_func: 'h' has 1 parameters but args describes 2"));
    }
    // Excel registers each text of a function (its help, an argument's description) up to 255
    // UTF-16 units; past that xlfRegister fails and the function is silently missing.
    SECTION("help Excel cannot register") {
        const std::string help(256, 'h');
        CHECK(has(errorsOf("@xl_func(.{ help: \"" + help + "\" })\nfunction m(double x) -> double { return x; }"),
                  "@xl_func: 'm' has help of 256 characters, and Excel registers at most 255"));
    }
    SECTION("an argument description Excel cannot register") {
        const std::string arg(300, 'a');
        CHECK(has(errorsOf("@xl_func(.{ args: [\"" + arg + "\"] })\nfunction p(double x) -> double { return x; }"),
                  "@xl_func: 'p' describes argument 1 in 300 characters, and Excel registers at most 255"));
    }
    SECTION("threadsafe and macro_type together") {
        CHECK(has(errorsOf("@xl_func(.{ threadsafe: true, macro_type: true })\nfunction k(double x) -> double { return x; }"),
                  "@xl_func: 'k' cannot be both threadsafe and macro_type"));
    }
    SECTION("an open handler that takes something") {
        CHECK(has(errorsOf("@xl_addin\nfunction on_open(int n) -> void { }"),
                  "@xl_addin: 'on_open' is the add-in's open handler, so it takes nothing and returns void"));
    }
    SECTION("a close handler that returns something") {
        CHECK(has(errorsOf("@xl_on_close\nfunction on_close() -> int { return 0; }"),
                  "@xl_on_close: 'on_close' is the add-in's close handler, so it takes nothing and returns void"));
    }
}
#endif

TEST_CASE("AOT image: a compiler flag in PHORM_FLAGS is the compiler's, a typo is reported",
          "[aot][exec]") {
    // An image links only the runtime's flags; the compiler's names reach it through its
    // entries table, so naming one (a developer's PHORM_FLAGS) is skipped silently while a
    // name nobody defines is still reported.
    checkAotImage("aot_flagnames", R"PH(
        function main() -> int { return 0; }
    )PH", 0, "");
#ifdef _WIN32
    _putenv_s("PHORM_FLAGS", "opt-level=2,no-such-flag-xyz");
#else
    setenv("PHORM_FLAGS", "opt-level=2,no-such-flag-xyz", 1);
#endif
    std::string out;
    const int rc = runProcess({exePath("aot_flagnames").string()}, &out, /*alsoStderr=*/true);
#ifdef _WIN32
    _putenv_s("PHORM_FLAGS", "");
#else
    unsetenv("PHORM_FLAGS");
#endif
    INFO("output was [" << out << "]");
    CHECK(rc == 0);
    CHECK(out.find("no-such-flag-xyz") != std::string::npos);
    CHECK(out.find("opt-level") == std::string::npos);

    // The same through a PHORM_CONFIG file, the image's other flag layer.
    const std::filesystem::path config = testTempDir() / "aot_flagnames.flags";
    {
        std::ofstream file(config);
        file << "# compiler flag, then a typo\nskip-cse\nno-such-config-flag-xyz=1\n";
    }
#ifdef _WIN32
    _putenv_s("PHORM_CONFIG", config.string().c_str());
#else
    setenv("PHORM_CONFIG", config.string().c_str(), 1);
#endif
    std::string configOut;
    const int configRc = runProcess({exePath("aot_flagnames").string()}, &configOut, /*alsoStderr=*/true);
#ifdef _WIN32
    _putenv_s("PHORM_CONFIG", "");
#else
    unsetenv("PHORM_CONFIG");
#endif
    INFO("with PHORM_CONFIG, output was [" << configOut << "]");
    CHECK(configRc == 0);
    CHECK(configOut.find("no-such-config-flag-xyz") != std::string::npos);
    CHECK(configOut.find("skip-cse") == std::string::npos);
}

// The boundary an image depends on: everything emitted code can reach at run time lives in the
// runtime (platphorm), and the compiler (transphorm) holds only what runs while compiling. These
// check it whole, rather than one native at a time as programs happen to reach them.
TEST_CASE("AOT boundary: every native registered by address has a link symbol", "[aot]") {
    // A native registered by its ADDRESS (a handle type's lifecycle, c_callback per function_ptr
    // type, __bind_foreign) is named in an image only through the natives table; one missing
    // from it is a call the image cannot make. Closures and function_ptr types register theirs.
    const std::filesystem::path exe = exePath("aot_boundary_registry");
    Runtime rt;
    rt.aotOutput = exe;
    rt.run(Strng(R"PH(
        using PFN = function_ptr(int) -> int;
        function twice(int x) -> int { return x * 2; }
        function main() -> int {
            int k = 3;
            closure() -> int c = closure() -> int { return k; };
            PFN f = twice;
            u8* cb = c_callback(f);
            if (cb ==@ null) { return 1; }
            return c() + f(1);
        }
    )PH"), g_testOptLevel);
    for (const auto& info : rt.callables.getIntrinsicDispatchInfo()) {
        if (!info.nativeFn) continue;
        INFO("native '" << info.mangledName.c_str() << "'");
        CHECK(findIntrinsicNativeByAddress(info.nativeFn) != nullptr);
    }
}

TEST_CASE("AOT boundary: every runtime native links against platphorm alone", "[aot]") {
    // One object referencing every native not marked as the compiler's, linked with the C
    // runtime and platphorm only: a native defined in transphorm is an unresolved symbol, and
    // the linker's report names all of them at once.
    ObjectFile obj;
    const size_t refs = obj.addSection(SectionKind::Data);
    for (const IntrinsicNative* n : allIntrinsicNatives()) {
        if (n->inCompiler) continue;
        std::vector<uint8_t>& bytes = obj.sectionBytes(refs);
        const uint32_t at = static_cast<uint32_t>(bytes.size());
        bytes.resize(bytes.size() + 8, 0);
        obj.addReloc(refs, at, obj.undefinedSymbol(n->symbol), RelocKind::Abs64);
    }
    // The runtime's C main names the entries table; this exe is linked, never run.
    const size_t rdata = obj.addSection(SectionKind::ReadOnlyData);
    obj.sectionBytes(rdata).assign(sizeof(PhormImageEntries), 0);
    obj.defineSymbol("phorm_image_entries", rdata, 0, true, false);
    obj.fileName = "aot_boundary.phorm";
    try {
        linkAotObject(obj, /*linksCompiler=*/false, {}, {}, exePath("aot_boundary_link"),
                      AotOutputKind::Executable, AotSubsystem::Console, AotRuntime::Full);
    } catch (const std::exception& e) {
        FAIL(e.what());
    }
}

TEST_CASE("AOT image: its recorded x86-64 level sets the fiber stacks' danger margin", "[aot]") {
    // An image's preserving thunk is its level's (the v4 one saves 32 zmm), so its start raises
    // the margin to that level's before any fiber stack exists. The process keeps the largest:
    // a v3 image after a v4 one leaves the v4 margin.
    PhormImageEntries e{};
    e.isaLevel = 9;
    CHECK_THROWS_WITH(phorm_image_start(e), Catch::Matchers::Contains("level 9"));
    e.isaLevel = 4;
    phorm_image_start(e);
    CHECK(phormStackDangerBytes() == 4096);
    e.isaLevel = 3;
    phorm_image_start(e);
    CHECK(phormStackDangerBytes() == 4096);
}
