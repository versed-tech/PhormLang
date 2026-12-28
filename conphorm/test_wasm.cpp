#include <transphorm/wasm.h>
#include <transphorm/module_format.h>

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
    unsigned loops = 0;
    unsigned branches = 0;
    unsigned copies = 0;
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
                } else if (op == 12 || op == 13 || op == 16 || op == 32 || op == 33 ||
                           op == 65 || op == 66) {
                    leb();
                } else if (op >= 0x28 && op <= 0x3e) {
                    leb(); leb();
                } else if (op == 0xfc) {
                    auto sub = leb();
                    if (sub == 10) { ++shape.copies; leb(); }
                    else if (sub != 11) throw std::runtime_error("unexpected bulk operation");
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

TEST_CASE("Wasm lowers nested control directly and bounds large graphs", "[wasm]") {
    auto output = testTempDir() / "control.wasm";
    REQUIRE(compileWasmFile(repoRoot() + "scripts/selftests/wasm/control.phorm", output, g_testOptLevel));
    const auto structured = codeShape(readWasmTestFile(output));
    CHECK(structured.dispatchLocals == 0);
    CHECK(structured.loops == 2);
    CHECK(structured.branches >= 2);
    CHECK(structured.copies >= 1);

    auto source = testTempDir() / "wasmmany.phorm";
    std::ofstream out(source);
    out << "export function many(int n) -> int { int answer = 0;\n";
    for (int i = 0; i < 260; ++i)
        out << "if (n == " << i << ") { answer += " << i + 1 << "; }\n";
    out << "return answer; }\n";
    out.close();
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

TEST_CASE("Wasm rejects unsupported signatures before touching output", "[wasm]") {
    auto source = testTempDir() / "wasmbad.phorm";
    auto output = testTempDir() / "wasmbad.wasm";
    std::ofstream(source) << "export function f(int* x) -> int* { return x; }";
    std::ofstream(output) << "original";
    REQUIRE_THROWS_WITH(compileWasmFile(source, output, g_testOptLevel),
                        Catch::Matchers::Contains("unsupported return type"));
    CHECK(readWasmTestFile(output) == "original");
    REQUIRE_THROWS(compileWasmFile(source, source, g_testOptLevel));
}

TEST_CASE("Wasm preserves scalar widths in exported signatures", "[wasm]") {
    auto source = testTempDir() / "wasmtypes.phorm";
    auto output = testTempDir() / "wasmtypes.wasm";
    std::ofstream(source) << R"(
        export function scale(double* data, int i, double factor) -> void {
            data[i] = data[i] * factor;
        }
        export function add(float x, float y) -> float { return x + y; }
        export function diff(i64 x, i64 y) -> i64 { return x - y; }
    )";
    REQUIRE(compileWasmFile(source, output, g_testOptLevel));
    const auto bytes = readWasmTestFile(output);
    CHECK(bytes.find(std::string("\x60\x03\x7e\x7f\x7c\x00", 6)) != std::string::npos);
    CHECK(bytes.find("\x60\x02\x7d\x7d\x01\x7d") != std::string::npos);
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
