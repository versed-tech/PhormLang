#include <platphorm/flag_registry.h>

#include <transphorm/comptime_defines.h>
#include <transphorm/module_format.h>
#include <transphorm/wasm.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

std::string readWasmTestFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

struct CodeShape {
    unsigned indirect = 0;
    unsigned loops = 0;
    unsigned branches = 0;
    unsigned copies = 0;
    unsigned fills = 0;
    unsigned dispatchLocals = 0;
};

// Read the instructions used by these fixtures. A raw search for an opcode
// would also match constants, branch indices and memory displacements.
CodeShape codeShape(const std::string& bytes) {
    size_t pos = 8;
    auto byte = [&]() { return static_cast<unsigned char>(bytes.at(pos++)); };
    auto leb = [&]() {
        size_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 7) {
            auto b = byte();
            value |= size_t(b & 127) << shift;
            if (!(b & 128)) return value;
        }
        throw std::runtime_error("invalid Wasm integer");
    };
    while (pos < bytes.size()) {
        auto section = byte();
        auto length = leb();
        if (length > bytes.size() - pos) throw std::runtime_error("short Wasm section");
        if (section != 10) { pos += length; continue; }
        const size_t limit = pos + length;
        CodeShape shape;
        for (size_t f = leb(); f; --f) {
            const size_t size = leb();
            if (pos > limit || size > limit - pos) throw std::runtime_error("short Wasm body");
            const size_t end = pos + size;
            for (size_t i = leb(); i; --i) {
                auto n = leb();
                auto type = byte();
                if (type == 0x7f) shape.dispatchLocals += unsigned(n);
                else if (type != 0x7e) throw std::runtime_error("unexpected Wasm local");
            }
            while (pos < end) {
                auto op = byte();
                if (op == 3) ++shape.loops;
                if (op == 13) ++shape.branches;
                if (op >= 2 && op <= 4) {
                    if (byte() != 0x40) throw std::runtime_error("unexpected block type");
                } else if (op == 0x11) {
                    ++shape.indirect;
                    leb();
                    if (leb() != 0) throw std::runtime_error("unexpected callback table");
                } else if (op == 12 || op == 13 || op == 16 || op == 32 || op == 33 ||
                           op == 65 || op == 66) {
                    leb();
                } else if (op >= 0x28 && op <= 0x3e) {
                    leb(); leb();
                } else if (op == 0xfc) {
                    auto sub = leb();
                    if (sub == 10) { ++shape.copies; leb(); }
                    else if (sub == 11) ++shape.fills;
                    else throw std::runtime_error("unexpected bulk operation");
                    leb();
                } else if (op != 0 && op != 11 && op != 15 && op != 26 && (op < 0x45 || op > 0xc1)) {
                    throw std::runtime_error("unknown Wasm opcode");
                }
            }
            if (pos != end) throw std::runtime_error("invalid Wasm instruction length");
        }
        if (pos != limit) throw std::runtime_error("invalid Wasm code length");
        return shape;
    }
    throw std::runtime_error("missing Wasm code section");
}

} // namespace

TEST_CASE("Wasm lowers dynamic byte operations to memory64 bulk instructions", "[wasm]") {
    const auto source = testTempDir() / "wbulk.phorm";
    const auto output = testTempDir() / "wbulk.wasm";
    std::ofstream(source) << R"(
        export function copyBytes(u8* dst, const u8* src, size_t n) -> void { memcpy(dst, src, n); }
        export function moveBytes(u8* dst, const u8* src, size_t n) -> void { memmove(dst, src, n); }
        export function fillBytes(u8* dst, int v, size_t n) -> void { memset(dst, v, n); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto shape = codeShape(readWasmTestFile(output));
    CHECK(shape.copies == 2);
    CHECK(shape.fills == 1);
}

TEST_CASE("Wasm resolves nested widget layout copies and imports WebGL", "[wasm][regression]") {
    // ui_core instantiates the copy constructor for Array<LaidLine>.
    // ui_gl needs its signature when lowering the enclosing map's copy.
    const auto output = testTempDir() / "webgl.wasm";
    REQUIRE(compileWasmFile(repoRoot() + "scripts/selftests/wasm/webgl.phorm", output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("webgl") != std::string::npos);
    CHECK(bytes.find("glCreateShader") != std::string::npos);
    CHECK(bytes.find("glDrawElementsInstanced") != std::string::npos);
    CHECK(bytes.find("canvasOpen") != std::string::npos);
    CHECK(bytes.find("wglGetProcAddress") == std::string::npos);
}

TEST_CASE("Wasm bit instructions can execute during host evaluation", "[wasm][comptime][regression]") {
    const auto source = testTempDir() / "whostbits.phorm";
    std::ofstream(source) << R"(
        import bits;
        #assert(clz(u64(1)) == 63 && ctz(u64(8)) == 3 && popcount(u64(5)) == 2, "bit counts");
        export function readbit() -> int { return 0; }
    )";
    REQUIRE(compileWasmFile(source, testTempDir() / "whostbits.wasm", g_testOptLevel));
}

TEST_CASE("Wasm run blocks pass complete views to imported host functions", "[wasm][comptime][regression]") {
    const auto dir = testTempDir();
    std::ofstream(dir / "wview.phorm") << R"(
        import string;
        export function checked(string_view v) -> string {
            if (len(v) != 11) { panic("wrong view length"); }
            if (v[0] != 'a' || v[10] != 'k') { panic("wrong view data"); }
            string s;
            s << v;
            return s;
        }
    )";
    const auto source = dir / "wview_user.phorm";
    std::ofstream(source) << R"(
        import string;
        import wview;
        function count(string_view v) -> int { return int(len(checked(v))); }
        const int n = #run { return count("abcdefghijk"); };
        export function answer() -> int { return n; }
    )";
    REQUIRE(compileWasmFile(source, dir / "wview_user.wasm", g_testOptLevel));
}

TEST_CASE("Wasm host evaluation passes structs of doubles by value", "[wasm][comptime][regression]") {
    const auto dir = testTempDir();
    // One struct of each shape SysV treats differently: a pair of SSE eightbytes, one alone,
    // one of each class, and one past sixteen bytes. #noinline keeps every call a call.
    std::ofstream(dir / "wpair.phorm") << R"(
        export struct Pair { double a; double b; }
        export struct Small { float x; float y; }
        export struct Mixed { double d; i64 n; }
        export struct Wide { double a; double b; double c; }
        export function Pair(double a, double b) -> Pair { Pair p; p.a = a; p.b = b; return p; }
        export #noinline function pair(Pair p) -> double { return p.a * 10.0 + p.b; }
        export #noinline function pairs(Pair p, double k, Pair q) -> double { return pair(p) + k * pair(q); }
        export #noinline function small(Small s) -> double { return s.x * 10.0 + s.y; }
        export #noinline function swapped(Small s) -> Small { Small r; r.x = s.y; r.y = s.x; return r; }
        export #noinline function mixed(Mixed m, int k) -> double { return m.d * 10.0 + m.n + k; }
        export #noinline function wide(Wide w, double k) -> double { return w.a * 100.0 + w.b * 10.0 + w.c + k; }
        export #noinline function doubled(Pair p) -> Pair { return Pair(p.a * 2.0, p.b * 2.0); }
    )";
    const auto source = dir / "wpair_user.phorm";
    std::ofstream(source) << R"(
        import wpair;
        function t_pair() -> double { return pair(Pair(1.0, 2.0)); }
        function t_pairs() -> double { return pairs(Pair(1.0, 2.0), 100.0, Pair(3.0, 4.0)); }
        function t_small() -> double { Small s; s.x = 1.0f; s.y = 2.0f; return small(swapped(s)); }
        function t_mixed() -> double { Mixed m; m.d = 1.0; m.n = 2; return mixed(m, 5); }
        function t_wide() -> double { Wide w; w.a = 1.0; w.b = 2.0; w.c = 3.0; return wide(w, 1000.0); }
        function t_doubled() -> double { return pair(doubled(Pair(1.0, 2.0))); }
        #assert(t_pair() == 12.0, "a pair");
        #assert(t_pairs() == 3412.0, "two pairs around a number");
        #assert(t_small() == 21.0, "two floats, passed and returned");
        #assert(t_mixed() == 17.0, "a double and an integer");
        #assert(t_wide() == 1123.0, "three doubles");
        #assert(t_doubled() == 24.0, "a pair returned");
        const double ran = #run { return t_pairs() + t_wide(); };
        export function answer() -> double { return ran; }
    )";
    REQUIRE(compileWasmFile(source, dir / "wpair.wasm", g_testOptLevel));
}

TEST_CASE("Inline calls in compile-time initializers retain local globals", "[wasm][comptime][regression]") {
    const auto source = testTempDir() / "winline_prefix.phorm";
    std::ofstream(source) << R"(
        import string;
        int offset = 7;
        #inline function bump(int x) -> int { return offset + x; }
        int value = bump(3);
        export function read_value() -> int {
            string msg = `total {value}`;
            return value + int(len(msg));
        }
    )";
    REQUIRE(compileWasmFile(source, testTempDir() / "winline_prefix.wasm", g_testOptLevel));
}

TEST_CASE("A foreign generic graft keeps the caller's global constructors", "[wasm][comptime][regression]") {
    const auto dir = testTempDir();
    std::ofstream(dir / "wformat.phorm") << R"(
        import string;
        export function<T> show(T x) -> string { return `value {x}`; }
    )";
    const auto source = dir / "wformat_user.phorm";
    std::ofstream(source) << R"(
        import array;
        import string;
        import wformat;
        struct Art { int[] n; };
        function Art(int[] n) -> Art { Art a; a.n = n; return a; }
        const Art[] sprites = [Art([1]), Art([2])];
        export function play() -> int { return int(len(show<int>(sprites[1].n[0]))); }
        function other(int i) -> string { return `other {i}`; }
    )";
    REQUIRE(compileWasmFile(source, dir / "wformat.wasm", g_testOptLevel));
}

TEST_CASE("Wasm host evaluation rebuilds arrays of prefix-owned elements", "[wasm][comptime][regression]") {
    const auto dir = testTempDir();
    std::ofstream(dir / "wprops.phorm") << R"(
        import string;
        import array;
        export struct Prop { string name; };
        export function Prop(char* name) -> Prop { Prop p; p.name = name; return p; }
        export struct Look { Prop[] props; };
        export function make_look() -> Look {
            Look l;
            l.props = [Prop("rock"), Prop("tree")];
            return l;
        }
        export const Look[] looks = [make_look(), make_look()];
        export function text(int i) -> string { return `name {i}`; }
    )";
    const auto source = dir / "wprops_user.phorm";
    std::ofstream(source) << R"(
        import wprops;
        import string;
        import array;
        const int n = #run { return int(len(looks)); };
        export function test() -> int { return n + int(len(looks[0].props[0].name)); }
    )";
    REQUIRE(compileWasmFile(source, dir / "wprops.wasm", g_testOptLevel));
}

TEST_CASE("A graft can precede the helper called by a destructor", "[wasm][comptime][regression]") {
    const auto dir = testTempDir();
    // Building map cleanup while evaluating the interpolation visits other
    // destructors too. The helper is declared after the checked prefix.
    std::ofstream(dir / "wgl_prefix.phorm") << R"(
        import string;
        import result;
        import umap;
        import array;
        string global;
        export struct Config { umap<string, int> counts; };
        Config cfg;
        export struct Win { string name; };
        destructor Win { this.shutdown(); }
        export function shutdown(Win* w) -> void { later(w); }
        export function acquire() -> Result<string, Win> {
            Win w;
            return Result<string, Win>::ok(w);
        }
        export function fmt(int x) -> string { return `{x}`; }
        function later(Win* w) -> void { w.name = ""; }
    )";
    const auto source = dir / "wgl_forward.phorm";
    std::ofstream(source) << R"(
        import wgl_prefix;
        export function paint() -> int { Win w; shutdown(&w); return 0; }
    )";
    REQUIRE(compileWasmFile(source, dir / "wgl_forward.wasm", g_testOptLevel));
}

TEST_CASE("Wasm reserves a host buffer limit only for reachable heap calls", "[wasm]") {
    const auto source = testTempDir() / "wheap.phorm";
    const auto output = testTempDir() / "wheap.wasm";
    std::ofstream(source) << "function unused() -> void { free(alloc(8)); }"
                             "export function kernel() -> int { return 2; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output).find("buffer_end") == std::string::npos);
    const auto fixture = repoRoot() + "scripts/selftests/wasm/heap.phorm";
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("buffer_end") != std::string::npos);
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
    std::ofstream(source) << "export function buffer_end(u8* p) -> void { free(p); }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("reserved export: buffer_end"));
}

TEST_CASE("Wasm discovers heap dependencies introduced only by drop elaboration", "[wasm]") {
    const auto source = testTempDir() / "wdrops.phorm";
    const auto output = testTempDir() / "wdrops.wasm";
    std::ofstream(source) << R"(
        struct Owner { u8* ptr; };
        destructor Owner { free(this.ptr); }
        export function example() -> int { Owner local; return 7; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output).find("buffer_end") != std::string::npos);
}

TEST_CASE("Wasm keeps array ownership internal to the module", "[wasm]") {
    const auto source = testTempDir() / "warrays.phorm";
    const auto output = testTempDir() / "warrays.wasm";
    const auto fixture = repoRoot() + "scripts/selftests/wasm/arrays.phorm";
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
    std::ofstream(source) << "import array; export function readFirst(int[] a) -> int { return a[0]; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported parameter type"));
    std::ofstream(source) << "import array; export function makeList() -> int[] { return [1,2]; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported return type"));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm separates host interpolation from target cleanup and dispatch", "[wasm]") {
    const auto source = testTempDir() / "wmacro.phorm";
    const auto output = testTempDir() / "wmacro.wasm";
    std::ofstream(source) << R"(
        import string;
        struct Tag {}
        #noinline function size(Tag tag, int i) -> int {
            string s = `value {i}`;
            return int(len(s));
        }
        export function measure(int i) -> int { Tag tag; return size(tag, i); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("value ") != std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm interpolation does not demand unrelated target destructors on the host", "[wasm]") {
    const auto source = testTempDir() / "wmanaged.phorm";
    const auto output = testTempDir() / "wmanaged.wasm";
    std::ofstream(source) << R"(
        import array;
        import string;
        function size(int i) -> int { string s = `value {i}`; return int(len(s)); }
        struct Managed { int[] items; int extra; }
        destructor Managed { }
        export function measure(int i) -> int {
            Managed m;
            m.items = [i];
            return size(i) + m.items[0];
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
}

TEST_CASE("Wasm checks assertions before emitting the module", "[wasm]") {
    const auto source = testTempDir() / "wassert.phorm";
    const auto output = testTempDir() / "wassert.wasm";
    std::ofstream(source) << "import string; #assert(len(string(\"abc\")) == 3, \"length\");\n"
                             "export function get() -> int { return 3; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    std::ofstream(source) << "#assert(false, \"rejected on host\");\n"
                             "export function get() -> int { return 4; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("rejected on host"));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm strings use portable dependencies and reject reachable native code", "[wasm]") {
    const auto source = testTempDir() / "wnative.phorm";
    const auto output = testTempDir() / "wnative.wasm";
    const auto fixture = repoRoot() + "scripts/selftests/wasm/strings.phorm";
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("libc.so") == std::string::npos);
    // mix64 has a portable Wasm body. Keep the native rejection test
    // independent of which standard library functions have been ported.
    std::ofstream(source) << R"(
        export function bad(u64 x) -> u64 {
            u64 result = 0;
            #asm out(rax, result), in(rax, x) { NOT rax; }
            return result;
        }
    )";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("cannot emit inline assembly"));
    std::ofstream(source) << R"(
        #from "libc.so.6" { extern function puts(const char* p) -> int; }
        export function bad(const char* p) -> int { return puts(p); }
    )";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("cannot call external function"));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm bit instructions require the reserved module and u64 signature", "[wasm]") {
    const auto source = testTempDir() / "wbits.phorm";
    const auto output = testTempDir() / "wbits.wasm";
    auto write = [&](const char* library, const char* symbol, const char* type) {
        std::ofstream(source) << "#from \"" << library << "\" { extern function " << symbol
            << "(" << type << " x) -> u64 as count_bits; }\n"
            << "export function test(" << type << " x) -> u64 { return count_bits(x); }";
    };
    write("wasm:bits", "i64_popcnt", "u64");
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("i64_popcnt") == std::string::npos);
    auto reject = [&](const char* library, const char* symbol, const char* type) {
        write(library, symbol, type);
        REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                            Catch::Matchers::Contains("cannot call external function"));
        CHECK(readWasmTestFile(output) == bytes);
    };
    reject("other", "i64_popcnt", "u64");
    reject("wasm:bits", "i64_popcnt", "i64");
    reject("wasm:bits", "unknown", "u64");
}

TEST_CASE("Wasm SIMD weighted sums require the reserved library and exact signature", "[wasm]") {
    auto source = testTempDir() / "wsimd.phorm";
    auto output = testTempDir() / "wsimd.wasm";
    auto write = [&](const char* library, const char* stride) {
        std::ofstream(source) << "#from \"" << library << R"(" {
            extern function f32x4_weighted_sum(float* d, const float* w, )" << stride << R"( sw,
                                               const float* r, i64 sr, i64 n) -> void;
        }
        export function test(float* d, const float* w, const float* r, i64 n) -> void {
            f32x4_weighted_sum(d, w, 1, r, 4, n);
        })";
    };
    write("wasm:simd128", "i64");
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("\xfd\xe6\x01\xfd\xe4\x01") != std::string::npos);
    write("other", "i64");
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("cannot call external function"));
    write("wasm:simd128", "int");
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("cannot call external function"));
}

TEST_CASE("Wasm three-float reductions use a bounded load and store", "[wasm]") {
    auto source = testTempDir() / "wsimd3.phorm";
    auto output = testTempDir() / "wsimd3.wasm";
    std::ofstream(source) << R"(
        #from "wasm:simd128" {
            extern function f32x3_weighted_sum(float* d, const float* w, i64 sw,
                                               const float* r, i64 sr, i64 n) -> void;
        }
        export function test(float* d, const float* w, const float* r, i64 n) -> void {
            f32x3_weighted_sum(d, w, 1, r, 3, n);
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find(std::string("\xfd\x5d\0\0\xfd\x56\0\x08\x02", 9)) != std::string::npos);
    CHECK(bytes.find(std::string("\xfd\x5a\0\x08\x02", 5)) != std::string::npos);
}

TEST_CASE("Wasm publishes the panic offset only for reachable intrinsic calls", "[wasm]") {
    const auto source = testTempDir() / "wpanic.phorm";
    const auto output = testTempDir() / "wpanic.wasm";
    std::ofstream(source) << R"(
        function unused() -> void { panic("unused"); }
        export function value() -> int { return 7; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output).find("panic_message") == std::string::npos);
    REQUIRE(compileWasmFile(repoRoot() + "scripts/selftests/wasm/checked.phorm", output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("panic_message") != std::string::npos);
    std::ofstream(source) << R"(export function panic_message() -> void { panic("bad"); })";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("reserved export: panic_message"));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm panic paths through recursive calls produce deterministic modules", "[wasm]") {
    const auto output = testTempDir() / "wunwind.wasm";
    const auto fixture = repoRoot() + "scripts/selftests/wasm/unwind.phorm";
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("panic_message") != std::string::npos);
    REQUIRE(compileWasmFile(fixture, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm folds literal indexing decisions but retains a dynamic choice", "[wasm]") {
    const auto source = testTempDir() / "wfold.phorm";
    const auto output = testTempDir() / "wfold.wasm";
    std::ofstream(source) << R"(
        export function index(int i, int j, int n, int direction) -> int {
            const int layout = 0;
            const bool rows = true;
            const int a = rows ? (layout == 0 ? i*n+j : j*n+i) : j;
            return direction == 0 ? a : i;
        }
    )";
    const FlagOverride propagate("wasm-const-prop", "1");
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto shape = codeShape(readWasmTestFile(output));
    CHECK(shape.branches == (g_testOptLevel == OptLevel::O2 ? 1u : 3u));
}

TEST_CASE("Wasm keeps a struct passed between inlined functions in registers", "[wasm]") {
    const auto source = testTempDir() / "wparts.phorm";
    const auto output = testTempDir() / "wparts.wasm";
    std::ofstream(source) << R"(
        struct Parts { double scale; double rest; i64 bits; };
        #inline function split(double x, i64 n) -> Parts { return Parts{x * x, x - x, n}; }
        #inline function join(Parts p) -> double { return p.scale + p.rest * double(p.bits); }
        #inline function whole(Parts p) -> double { return join(p); }
        export function through(double x, i64 n) -> double { return whole(split(x, n)); }
    )";
    const auto copies = [&] {
        REQUIRE(compileWasmFile(source, output, g_testOptLevel));
        return codeShape(readWasmTestFile(output)).copies;
    };
    if (g_testOptLevel != OptLevel::O2) {
        CHECK(copies() > 0);
        return;
    }
    CHECK(copies() == 0);
    const FlagOverride memory("wasm-promote-locals", "0");
    CHECK(copies() > 0);
}

TEST_CASE("Wasm nests a loop whose exits come before its last block", "[wasm][regression]") {
    // The quicksort's outer loop is left, and gone round again, from between its inner loops.
    const auto source = testTempDir() / "wsort.phorm";
    const auto output = testTempDir() / "wsort.wasm";
    std::ofstream(source) << R"(
        import algorithm;
        import span;
        export function order(int* data, size_t n) -> void {
            span<int> s = span<int>(data, n);
            sort(&s, lambda(const int a, const int b) -> bool { return a < b; });
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto shape = codeShape(readWasmTestFile(output));
    CHECK(shape.loops >= 5);
    CHECK(shape.dispatchLocals == 0);
}

TEST_CASE("Wasm bounds control nesting independently of block count", "[wasm]") {
    auto output = testTempDir() / "control.wasm";
    REQUIRE(compileWasmFile(repoRoot() + "scripts/selftests/wasm/control.phorm", output, g_testOptLevel));
    const auto structured = codeShape(readWasmTestFile(output));
    CHECK(structured.dispatchLocals == 0);
    CHECK(structured.loops == 2);
    CHECK(structured.branches >= 2);
    CHECK(structured.copies >= 1);

    auto source = testTempDir() / "wasmmany.phorm";
    auto compileMany = [&](int count) {
        std::ofstream out(source);
        out << "export function many(int n) -> int { int answer = 0;\n";
        for (int i = 0; i < count; ++i)
            out << "if (n == " << i << ") { answer += " << i + 1 << "; }\n";
        out << "return answer; }\n";
        out.close();
        REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    };
    // Over 512 basic blocks with a join each, one after another: few labels open at once.
    compileMany(600);
    const auto large = codeShape(readWasmTestFile(output));
    CHECK(large.dispatchLocals == 0);
    CHECK(large.loops == 0);
    CHECK(large.branches >= 600);

    // The joins inside each other.
    {
        std::ofstream out(source);
        out << "export function many(int n) -> int { int answer = 0;\n";
        for (int i = 0; i < 600; ++i) out << "if (n != " << i << ") {\n";
        for (int i = 0; i < 600; ++i) out << "answer = answer * 3 + " << i << "; }\n";
        out << "return answer; }\n";
    }
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto fallback = codeShape(readWasmTestFile(output));
    CHECK(fallback.dispatchLocals == 1);
    CHECK(fallback.loops == 1);
}

TEST_CASE("Wasm exports only the public kernel and emits deterministic memory64 code", "[wasm]") {
    auto source = testTempDir() / "wasmkernel.phorm";
    auto output = testTempDir() / "wasmkernel.wasm";
    std::ofstream(source) << R"(
        #noinline function adjust(int x, int scale) -> int {
            if (x < 0) { return 0; }
            return x * scale;
        }
        function unused(double x) -> double { return x; }
        export function sum(const int* data, int n, int scale) -> int {
            int total = 0;
            for (int i = 0; i < n; ++i) { total += adjust(data[i], scale); }
            return total;
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    auto bytes = readWasmTestFile(output);
    CHECK(bytes.substr(0, 8) == std::string("\0asm\1\0\0\0", 8));
    CHECK(bytes.find("\5\3\1\4\1") != std::string::npos);
    CHECK(bytes.find("sum") != std::string::npos);
    CHECK(bytes.find("adjust") == std::string::npos);
    CHECK(bytes.find("unused") == std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm retains address-only targets and emits typed indirect calls", "[wasm]") {
    const auto source = testTempDir() / "wdispatch.phorm";
    const auto output = testTempDir() / "wdispatch.wasm";
    std::ofstream(source) << R"(
        using Callback = function_ptr(int) -> int;
        function inc(int x) -> int { return x + 1; }
        function apply(Callback f, int x) -> int { return f(x); }
        export function invoke(int x) -> int { return apply(inc, x); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto first = readWasmTestFile(output);
    CHECK(codeShape(first).indirect == 1);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == first);
    std::ofstream(source) << "export function f(function_ptr(int) -> int cb) -> int { return cb(1); }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported parameter type"));
    CHECK(readWasmTestFile(output) == first);
}

TEST_CASE("Wasm reserves closure storage internally and rejects exported handles", "[wasm]") {
    const auto source = testTempDir() / "wclosure.phorm";
    const auto output = testTempDir() / "wclosure.wasm";
    std::ofstream(source) << R"(
        using Counter = closure(int) -> int;
        function make(int n) -> Counter {
            int total = n;
            return closure(int x) -> int { total += x; return total; };
        }
        export function run(int n) -> int {
            Counter a = make(n);
            Counter b = a;
            return b(3);
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto first = readWasmTestFile(output);
    CHECK(first.find("buffer_end") != std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == first);
    std::ofstream(source) << "export function f(int n) -> closure(int) -> int { "
                             "return closure(int x) -> int { return n + x; }; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported return type"));
    CHECK(readWasmTestFile(output) == first);
}

TEST_CASE("Wasm rejects unsupported signatures before touching output", "[wasm]") {
    auto source = testTempDir() / "wasmbad.phorm";
    auto output = testTempDir() / "wasmbad.wasm";
    std::ofstream(output) << "original";
    std::ofstream(source) << "export struct Word { int i; } export function word() -> Word { return Word{1}; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported return type"));
    std::ofstream(source) << "export function f(int* x) -> int* { return x; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported return type"));
    CHECK(readWasmTestFile(output) == "original");
    REQUIRE_THROWS(compileWasmFile(source, source, g_testOptLevel));
}

TEST_CASE("Wasm selects target imports before discovery and restores native defines", "[wasm]") {
    const auto dir = testTempDir() / "wasm_target";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wtarget.phorm";
    const auto output = dir / "wtarget.wasm";
    auto& defs = ComptimeDefineRegistry::instance();
    const auto platform = defs.get("PLATFORM")->s;
    const bool hadArch = defs.contains("ARCH");
    const bool hadX86 = defs.contains("X86_LEVEL");
    std::ofstream(source) << R"(
        #if (ARCH == "wasm64" && PLATFORM == "Wasm")
            import wportable;
        #else
            import wnativeonly;
        #endif
        export function getValue() -> int { return helper(); }
    )";
    const auto dep = dir / "wportable.phorm";
    std::ofstream(dep) << R"(
        #if (#defined(X86_LEVEL) || #defined(VECTOR_WIDTH) || #defined(X86_HAS_AVXVNNI))
            import wx86only;
        #endif
        export function helper() -> int { return 4; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(defs.get("PLATFORM")->s == platform);
    CHECK(defs.contains("ARCH") == hadArch);
    CHECK(defs.contains("X86_LEVEL") == hadX86);
    std::ofstream(dep) << "export function helper() -> int { return unknown_value; }";
    CHECK_FALSE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(defs.get("PLATFORM")->s == platform);
    CHECK(defs.contains("ARCH") == hadArch);
    CHECK(defs.contains("X86_LEVEL") == hadX86);
}

TEST_CASE("Wasm relocates reachable literals by source module and emits them once", "[wasm]") {
    const auto dir = testTempDir() / "wasm_literal";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wliteral.phorm";
    const auto output = dir / "wliteral.wasm";
    std::ofstream(dir / "wliteraldep.phorm") << R"(
        export #noinline function imported(int i) -> int {
            const char* s = "second-literal";
            return s[i];
        }
        export function unused(int i) -> int {
            const char* s = "unused-literal";
            return s[i];
        }
    )";
    std::ofstream(source) << R"(
        import wliteraldep;
        #noinline function pick(const char* s, int i) -> int { return s[i]; }
        export function first(int i) -> int { return pick("first-literal", i); }
        export function both(int i) -> int { return pick("first-literal", i) + imported(i); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    const auto first = bytes.find(std::string("first-literal\0", 14));
    REQUIRE(first != std::string::npos);
    CHECK(bytes.find("first-literal", first + 1) == std::string::npos);
    CHECK(bytes.find(std::string("second-literal\0", 15)) != std::string::npos);
    CHECK(bytes.find("unused-literal") == std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm global initial bytes are deterministic and unsupported initializers fail closed", "[wasm]") {
    const auto dir = testTempDir() / "wasm_globals";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wglobals.phorm";
    const auto output = dir / "wglobals.wasm";
    std::ofstream(source) << "int counter = 305419896; export function readCount() -> int { return counter; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("\x78\x56\x34\x12") != std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
    std::ofstream(source) << "#from \"libc.so.6\" { extern function abs(int x) -> int; }\n"
                            "#noinline function bad(int* p) -> int { return abs(*p); }\n"
                            "int base = 7; "
                            "int counter = bad(&base); export function readCount() -> int { return counter; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
        Catch::Matchers::Contains("wglobals.phorm:2:") &&
        Catch::Matchers::Contains("from initializer wglobals") &&
        Catch::Matchers::Contains("cannot call external function"));
    std::ofstream(source) << "threadlocal int counter; export function readCount() -> int { return counter; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("thread-local storage"));
    std::ofstream(source) << "int* ptr; export function value() -> int { return 0; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("without pointers"));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm imports only explicitly named host functions with fixed signatures", "[wasm]") {
    const auto source = testTempDir() / "whost.phorm";
    const auto output = testTempDir() / "whost.wasm";
    std::ofstream(source) << R"(
        #from "wasm:host/v1/sensors" {
            extern function reading(int i) -> double as sample;
            extern function not_requested() -> int;
        }
        export function read_one(int i) -> double { return sample(i); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("sensors") != std::string::npos);
    CHECK(bytes.find("reading") != std::string::npos);
    CHECK(bytes.find("not_requested") == std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
    auto reject = [&](const char* program, const char* why) {
        CAPTURE(why);
        std::ofstream(source) << program;
        REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                            Catch::Matchers::Contains(why));
        CHECK(readWasmTestFile(output) == bytes);
    };
    reject(R"(
        #from "wasm:host/v1/sensors" {
            extern function reading(int i) -> int as first;
            extern function reading(double i) -> int as second;
        }
        export function f(int i) -> int { return first(i) + second(double(i)); }
    )", "conflicting signatures");
    reject(R"(
        #from "wasm:host/v1/" { extern function reading() -> int; }
        export function f() -> int { return reading(); }
    )", "invalid module name");
    reject(R"(
        #from "wasm:host/v1/sensors" { extern function reading(int i, ...) -> int; }
        export function f() -> int { return reading(1); }
    )", "variadic");
    reject(R"(
        #from "wasm:host/v1/sensors" { extern function reading() -> int*; }
        export function f() -> int { return *reading(); }
    )", "unsupported result type");
    reject(R"(
        #from "wasm:host/v2/sensors" { extern function reading() -> int; }
        export function f() -> int { return reading(); }
    )", "cannot call external function");
}

TEST_CASE("Wasm reserves shutdown only for modules with finalizers", "[wasm]") {
    const auto source = testTempDir() / "wfinal.phorm";
    const auto output = testTempDir() / "wfinal.wasm";
    std::ofstream(source) << "export function phorm_shutdown() -> int { return 1; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto previous = readWasmTestFile(output);
    const std::string owned = "struct Watch { int id; }; destructor Watch { this.id = 0; } Watch item; ";
    std::ofstream(source) << owned << "export function phorm_shutdown() -> int { return 1; }";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("reserved export: phorm_shutdown"));
    CHECK(readWasmTestFile(output) == previous);
    std::ofstream(source) << owned << "export function read_id() -> int { return item.id; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("phorm_shutdown") != std::string::npos);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == bytes);
}

TEST_CASE("Wasm stack pages reserve space for large frames", "[wasm][regression]") {
    const auto source = testTempDir() / "wstacksize.phorm";
    const auto output = testTempDir() / "wstacksize.wasm";
    std::ofstream(source) << R"(
        export function read_slot(int i) -> int {
            int<18000> slots;
            slots[0] = 42;
            return slots[i];
        }
    )";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("frame exceeds Wasm stack"));
    const FlagOverride pages("wasm-stack-pages", "2");
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
}

TEST_CASE("Wasm retains cleanup of zero-initialized global buffers", "[wasm][regression]") {
    const auto source = testTempDir() / "wmesh.phorm";
    const auto output = testTempDir() / "wmesh.wasm";
    std::ofstream(source) << R"(
        #from "wasm:host/v1/display" { extern function release(int id) -> void; }
        struct Mesh { int id; };
        destructor Mesh { release(this.id); }
        Mesh<8> meshes;
        struct Partition { float<3> vertices; };
        Partition<4> shapes;
        bool<8> ready;
        export function bind_mesh(int id) -> void { meshes[7].id = id; ready[7] = true; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("phorm_shutdown") != std::string::npos);
    CHECK(bytes.find("release") != std::string::npos);
}

TEST_CASE("Wasm diagnoses an imported function along its public call path", "[wasm]") {
    const auto dir = testTempDir() / "wasm_diagnostic";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wentry.phorm";
    std::ofstream(dir / "whelper.phorm") <<
        "#from \"libc.so.6\" { extern function abs(int x) -> int; }\n"
        "#noinline function unsupported(int* p) -> int { return abs(*p); }\n"
        "export #noinline function middle(int* p) -> int { return unsupported(p); }\n";
    std::ofstream(source) <<
        "import whelper;\nexport function outer(int* p) -> int { return middle(p); }\n";
    REQUIRE_THROWS_WITH(compileWasmFile(source, dir / "wentry.wasm", g_testOptLevel),
        Catch::Matchers::Contains("whelper.phorm:2:") &&
        Catch::Matchers::Contains("cannot call external function") &&
        Catch::Matchers::Contains("from export wentry.outer") &&
        Catch::Matchers::Contains(" -> whelper.middle") &&
        Catch::Matchers::Contains(" -> whelper.unsupported"));
}

TEST_CASE("Wasm diagnostics identify dependencies reached only by lifecycle hooks", "[wasm]") {
    const auto source = testTempDir() / "whook.phorm";
    const auto output = testTempDir() / "whook.wasm";
    for (const auto* phase : {"entry", "exit"}) {
        std::ofstream(source) << "#from \"libc.so.6\" { extern function puts(const char* s) -> int; }\n"
                                "#on_" << phase << " function log_hook() -> void { puts(\"hello\"); }\n"
                                "export function value() -> int { return 1; }";
        REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                            Catch::Matchers::Contains("cannot call external function") &&
                            Catch::Matchers::Contains(std::string("from ") + phase + " hook whook"));
    }
}

TEST_CASE("Wasm publishes complete files without clobbering a temporary sibling", "[wasm]") {
    const auto dir = testTempDir() / "wasm_publish";
    std::filesystem::create_directories(dir);
    const auto source = dir / "publish.phorm";
    const auto output = dir / "publish.wasm";
    const auto sibling = dir / "publish.wasm.0.tmp";
    std::ofstream(source) << "export function value() -> int { return 42; }";
    std::ofstream(sibling) << "other writer";
    std::ofstream(output) << "previous";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(sibling) == "other writer");
    CHECK(readWasmTestFile(output).substr(0, 4) == std::string("\0asm", 4));
    const auto blocked = dir / "blocked.wasm";
    std::filesystem::create_directories(blocked);
    std::ofstream(blocked / "keep") << "untouched";
    REQUIRE_THROWS_WITH(compileWasmFile(source, blocked, g_testOptLevel),
                        Catch::Matchers::Contains("cannot publish"));
    CHECK(readWasmTestFile(blocked / "keep") == "untouched");
    CHECK_FALSE(std::filesystem::exists(dir / "blocked.wasm.0.tmp"));
}

TEST_CASE("Wasm resolves intrinsic FMA independently of adjacent source files", "[wasm]") {
    const auto dir = testTempDir() / "wasm_arithmetic";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wraw.phorm";
    const auto output = dir / "wraw.wasm";
    std::ofstream(dir / "wasm_fma.phorm") << "unrelated source";
    std::ofstream(source) << R"(
        export function raw(double a, double b, double c) -> double { return __fma(a, b, c); }
        export function raw32(float a, float b, float c) -> float { return __fma(a, b, c); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto original = readWasmTestFile(output);
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == original);
    std::ofstream(source) << "export function answer() -> int { return 42; }";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto small = readWasmTestFile(output);
    std::ofstream(source, std::ios::app) << R"(
        function unused(double a, double b, double c) -> double { return __fma(a, b, c); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(output) == small);
}

TEST_CASE("Wasm preserves scalar widths in exported signatures", "[wasm]") {
    auto source = testTempDir() / "wasmtypes.phorm";
    auto output = testTempDir() / "wasmtypes.wasm";
    std::ofstream(source) << R"(
        export function scale(double* data, int i, double factor) -> void {
            data[i] = data[i] * factor;
        }
        export function add(float x, float y) -> float { return x + y; }
        export function narrow(double x) -> float { return float(x); }
        export function widen(float x) -> double { return x; }
        export function root(double x) -> double { return __sqrt(x); }
        export function root32(float x) -> float { return __sqrt(x); }
        export function down(double x) -> double { return __floor(x); }
        export function even32(float x) -> float { return __roundeven(x); }
        export function trunc32f(float x) -> int { return int(x); }
        export function trunc32d(double x) -> int { return int(x); }
        export function trunc64f(float x) -> i64 { return i64(x); }
        export function trunc64d(double x) -> i64 { return i64(x); }
        export function diff(i64 x, i64 y) -> i64 { return x - y; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find(std::string("\x60\x03\x7e\x7f\x7c\x00", 6)) != std::string::npos);
    CHECK(bytes.find("\x60\x02\x7d\x7d\x01\x7d") != std::string::npos);
    CHECK(bytes.find("\x60\x01\x7c\x01\x7d") != std::string::npos);
    CHECK(bytes.find("\x60\x01\x7d\x01\x7c") != std::string::npos);
    CHECK(bytes.find("\x9f\xbd") != std::string::npos);
    CHECK(bytes.find("\x91\xbc") != std::string::npos);
    CHECK(bytes.find("\x9c\xbd") != std::string::npos);
    CHECK(bytes.find("\x90\xbc") != std::string::npos);
    // The guarded conversions use trunc_s in the true arm.
    CHECK(bytes.find("\xa8\x05") != std::string::npos);
    CHECK(bytes.find("\xaa\x05") != std::string::npos);
    CHECK(bytes.find("\xae\x05") != std::string::npos);
    CHECK(bytes.find("\xb0\x05") != std::string::npos);
    CHECK(bytes.find("\x60\x02\x7e\x7e\x01\x7e") != std::string::npos);
}

TEST_CASE("Wasm local struct storage leaves the public signature unchanged", "[wasm]") {
    auto source = testTempDir() / "wasmpair.phorm";
    auto output = testTempDir() / "wasmpair.wasm";
    std::ofstream(source) << R"(
        struct Pair { int x; int y; };
        #noinline function sum(const Pair* p) -> int { return p.x + p.y; }
        export function combine(int a, int b) -> int {
            Pair p = Pair{a, b};
            return sum(&p);
        }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    auto bytes = readWasmTestFile(output);
    CHECK(bytes.find("\x60\x02\x7f\x7f\x01\x7f") != std::string::npos);
    CHECK(bytes.find("\x60\x03\x7f\x7f\x7e\x01\x7f") != std::string::npos);
    CHECK(bytes.find("\5\3\1\4\2") != std::string::npos);
}

TEST_CASE("Wasm imports early bodies and specializes generics from source", "[wasm]") {
    const auto dir = testTempDir() / "wasm_source_graph";
    std::filesystem::create_directories(dir);
    const auto source = dir / "wtop.phorm";
    const auto dep = dir / "wbase.phorm";
    const auto output = dir / "wtop.wasm";
    const auto cache = dir / getModuleFilename("wbase", static_cast<int>(g_testOptLevel));
    std::ofstream(cache) << "native cache sentinel";
    std::ofstream(dep) << R"(
        export function<T> times(T a, T b) -> T { return a * b; }
        export function bump(int a) -> int { return a + 3; }
    )";
    std::ofstream(source) << R"(
        import wbase;
        export function invoke(int x) -> int { return times(bump(x), x); }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto first = readWasmTestFile(output);
    CHECK(first.find("invoke") != std::string::npos);
    CHECK(first.find("bump") == std::string::npos);
    CHECK(readWasmTestFile(cache) == "native cache sentinel");
    std::ofstream(dep) << R"(
        export function<T> times(T a, T b) -> T { return a * b; }
        export function bump(int a) -> int { return a + 4; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(first != readWasmTestFile(output));
    CHECK(readWasmTestFile(cache) == "native cache sentinel");
    REQUIRE_THROWS(compileWasmFile(source, dep, g_testOptLevel));
    REQUIRE_THROWS(compileWasmFile(source, cache, g_testOptLevel));
    const auto good = readWasmTestFile(output);
    std::ofstream(dep) << "export function broken() -> int { return unknown_value; }";
    CHECK_FALSE(compileWasmFile(source, output, g_testOptLevel));
    CHECK(readWasmTestFile(cache) == "native cache sentinel");
    CHECK(readWasmTestFile(output) == good);
}
