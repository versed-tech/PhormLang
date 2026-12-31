// ============================================================================
// Vector values in the allocator.
// ============================================================================
//
// These tests make a 16- or 32-byte value in a register without relying on
// what the vectorizer happens to emit: a Runtime::afterIrGen
// hook rewrites marker calls in `body` into vector loads and stores of a fresh
// vector vreg (VRegMinter::mintVector), and the program then runs through the
// real pipeline and whichever engine the suite selects. The k-th
// `vload_mark(p)` becomes `v_k = (V)MOVDQU [p]`, the k-th `vstore_mark(p)`
// becomes `(V)MOVDQU [p], v_k`; each marker's int result becomes 0.
//
// What lies between a load and its store decides what the allocator has to do
// with the value: survive a call (a 16-byte value in xmm6-15, or spilled; a
// 32-byte value is spilled around EVERY call, no register keeps its upper
// half), survive pressure that forces it into memory, survive a loop. `main`
// returns the number of wrong bytes, so 0 is the only pass -- and bytes past
// the stores are checked too, so a store of the wrong width also fails.

#include <transphorm/frame_slot.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/mem_operand.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/target_isa.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h>

#include <conphorm/catch.hpp>
#include <conphorm/listing_blocks.h>
#include <conphorm/tools.h>

#include <string>
#include <vector>

namespace {

bool startsWith(const char* s, const char* prefix) {
    return std::string(s).rfind(prefix, 0) == 0;
}

// Rewrite the markers in `body` (see the file comment). Returns how many
// vectors it made, so a test can check the hook actually fired.
size_t injectVectors(IR& ir, uint8_t width) {
    Function* fn = nullptr;
    for (auto& f : ir.functions)
        if (f && startsWith(f->name.c_str(), "body@")) fn = f.get();
    REQUIRE(fn);

    auto cfg = CFG::build(*fn);
    VRegMinter minter(*cfg);
    std::vector<VReg> vecs;
    size_t stores = 0;
    for (auto& blk : fn->blocks) {
        InstrVec out;
        for (const Instruction& in : blk->instructions) {
            const bool isLoad = in.op == OpRegistry::CALL && startsWith(in.funcName().c_str(), "vload_mark@");
            const bool isStore = in.op == OpRegistry::CALL && startsWith(in.funcName().c_str(), "vstore_mark@");
            const bool isVzu = in.op == OpRegistry::CALL && startsWith(in.funcName().c_str(), "vzu_mark@");
            if (isVzu) {   // a VZEROUPPER where the call was
                out.push_back(Instruction{Op::VZEROUPPER});
                if (in.callResult() != NO_REG) out.push_back(Instr::mov_ri(in.callResult(), 0));
                continue;
            }
            if (!isLoad && !isStore) { out.push_back(in); continue; }
            REQUIRE(in.callArgs.size() == 1);
            const VReg base = in.callArgs[0];
            if (isLoad) {
                const VReg v = minter.mintVector(width);
                vecs.push_back(v);
                Instruction ld{width == 32 ? Op::VMOVDQU_RM : Op::MOVDQU_RM};
                ld.rd = v;
                ld.size = width;
                setMemOperand(ld, RegAddr{base, NO_REG, 0, 0, 0});
                out.push_back(ld);
            } else {
                REQUIRE(stores < vecs.size());
                Instruction st{width == 32 ? Op::VMOVDQU_MR : Op::MOVDQU_MR};
                st.rs1 = vecs[stores++];
                st.size = width;
                setMemOperand(st, RegAddr{base, NO_REG, 0, 0, 0});
                out.push_back(st);
            }
            if (in.callResult() != NO_REG) out.push_back(Instr::mov_ri(in.callResult(), 0));
        }
        blk->instructions.swap(out);
    }
    REQUIRE(stores == vecs.size());
    return vecs.size();
}

// The program around `body`: fill src with a pattern, run body, count the bytes
// of dst that differ from what the stores should have written, plus any byte
// past them that is not still zero, plus 1000 if body's double is wrong.
std::string program(const std::string& bodySrc, size_t bytesStored, const char* expectR) {
    return std::string(R"(
        import std;
        #noinline function vload_mark(u8* p) -> int { return 0; }
        #noinline function vstore_mark(u8* p) -> int { return 0; }
        #noinline function vzu_mark() -> int { return 0; }
        #noinline function sink(double x) -> double { return x * 0.5; }
    )") + bodySrc + R"(
        function main() -> int {
            u8* src = alloc(1024);
            u8* dst = alloc(1024);
            for 0..1024 : i { src[i] = u8((i * 7 + 3) & 255); dst[i] = u8(0); }
            double r = body(src, dst);
            int bad = 0;
            for 0..)" + std::to_string(bytesStored) + R"( : i { if (dst[i] != src[i]) { bad += 1; } }
            for )" + std::to_string(bytesStored) + R"(..1024 : i { if (dst[i] != u8(0)) { bad += 1; } }
            free(src);
            free(dst);
            if (r != )" + expectR + R"() { bad += 1000; }
            return bad;
        }
    )";
}

int64_t runWithVectors(const std::string& src, uint8_t width, size_t expectVectors) {
    Runtime rt;
    size_t made = 0;
    rt.afterIrGen = [&](IR& ir) { made = injectVectors(ir, width); };
    auto r = rt.run(Strng(src.c_str(), src.size()), g_testOptLevel);
    for (const auto& d : rt.diag.all())
        if (d.severity == DiagnosticSeverity::ERROR) UNSCOPED_INFO(d.message.c_str());
    REQUIRE(made == expectVectors);
    REQUIRE(r.has_value());
    return *r;
}

// One vector live across a call, with `extra` doubles live across it too.
std::string acrossCallBody(int extra) {
    std::string s = "#noinline function body(u8* src, u8* dst) -> double {\n"
                    "    int a = vload_mark(src);\n";
    for (int k = 0; k < extra; ++k)
        s += "    double d" + std::to_string(k) + " = sink(" + std::to_string(k + 1) + ".0);\n";
    s += "    double r = sink(4.0);\n"
         "    int b = vstore_mark(dst);\n"
         "    double t = r;\n";
    for (int k = 0; k < extra; ++k) s += "    t = t + d" + std::to_string(k) + ";\n";
    s += "    if (a + b != 0) { t = t + 1.0; }\n"
         "    return t;\n}\n";
    return s;
}

// The double `acrossCallBody(extra)` returns: sink(4) = 2, plus sink(k) = k/2.
std::string acrossCallResult(int extra) {
    double t = 2.0;
    for (int k = 0; k < extra; ++k) t += (k + 1) * 0.5;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", t);
    return buf;
}

bool legacyAllocator() { return !testUsesSsaRegalloc(); }

}  // namespace

TEST_CASE("Vector values: a 16-byte value survives a call", "[vector][regalloc][exec]") {
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    REQUIRE(runWithVectors(program(acrossCallBody(0), 16, acrossCallResult(0).c_str()), 16, 1) == 0);
}

TEST_CASE("Vector values: a 32-byte value survives a call", "[vector][regalloc][exec]") {
    // No register keeps a ymm upper half across a call, so this one MUST be
    // spilled around it -- and the call is preceded by vzeroupper.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    REQUIRE(runWithVectors(program(acrossCallBody(0), 32, acrossCallResult(0).c_str()), 32, 1) == 0);
}

TEST_CASE("Vector values: a 32-byte value survives a VZEROUPPER", "[vector][regalloc][exec]") {
    // VZEROUPPER clobbers no register's low half but every upper half, so the
    // allocator must keep a 32-byte value crossing it in memory, as at a call
    // (InstrAccess::clobbersYmmUpperHalves). The loop vectorizer puts one after
    // each vector loop. Left in its register, dst's bytes 16..31 read back zero.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string body =
        "#noinline function body(u8* src, u8* dst) -> double {\n"
        "    int a = vload_mark(src);\n"
        "    int z = vzu_mark();\n"
        "    int b = vstore_mark(dst);\n"
        "    return double(a + b + z) + 2.0;\n}\n";
    REQUIRE(runWithVectors(program(body, 32, "2.0"), 32, 1) == 0);
}

TEST_CASE("Vector values: a 32-byte value is spilled around a call, under vzeroupper",
          "[vector][regalloc][jit]") {
    // The emitted code, not just the answer: the ymm value's upper half reaches
    // memory before the call (a 256-bit spill and reload around it, so four
    // vmovdqu with the load and store), and vzeroupper precedes the call.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = program(acrossCallBody(0), 32, acrossCallResult(0).c_str());
    Runtime rt;
    rt.codeDumpRequest.kind = "asm";
    rt.afterIrGen = [&](IR& ir) { injectVectors(ir, 32); };
    REQUIRE(rt.run(Strng(src.c_str(), src.size()), g_testOptLevel).has_value());
    const std::string body = functionAsm(rt.codeDump(), "body@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    CHECK(countOf(body, "vzeroupper") >= 1);
    CHECK(countOf(body, "vmovdqu") >= 4);
    CHECK(countOf(body, "ymm") >= 4);
}

// The listing tests below are written per target (runsAtLevel): each body takes the level, and
// countOpAt counts an operation in both spellings at v4 (vmovdqu64, vporq beside vmovdqu, vpor).
void constantRecomputedAfterCallAt(int level) {
    // The mask-build idiom hoists its '\n' broadcast above a loop that calls
    // `visit` on every window. No register keeps a ymm upper half across that
    // call, and a constant broadcast is cheaper to redo than to store and load,
    // so the spiller recomputes it: the function holds no 32-byte stack slot.
    // Spilled, regex's per-line anchor scan would pay it on every line.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import std;
        #noinline function visit(size_t m) -> size_t { return m & 1; }
        #noinline function scan(u8* p, size_t n) -> size_t {
            size_t total = 0;
            size_t i = 0;
            while (i + 32 <= n) {
                size_t mask = 0;
                for 0..32 : k { if (p[i + k] == u8(10)) { mask |= size_t(1) << k; } }
                total += mask + visit(mask);
                i += 32;
            }
            return total;
        }
        function main() -> int {
            u8* p = alloc(4096);
            size_t want = 0;
            for 0..4096 : j {
                p[j] = u8((j * 37 + 5) % 23 == 0 ? 10 : 65);
            }
            for 0..128 : w {
                size_t m = 0;
                for 0..32 : k { if (p[w * 32 + k] == u8(10)) { m |= size_t(1) << k; } }
                want += m + (m & 1);
            }
            size_t got = scan(p, 4096);
            free(p);
            return got == want ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    const std::string body = functionAsm(dump, "scan@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    if (g_testOptLevel == OptLevel::O2) CHECK(body.find("vpbroadcastb ymm") != std::string::npos);
    CHECK(countOpAt(level, body, "vmovdqu [rsp", "vmovdqu64 [rsp") == 0);   // no 32-byte spill
}

TEST_CASE("Vector values: a 32-byte constant is recomputed after a call, not spilled",
          "[vector][regalloc][jit]") {
    if (runsAtLevel(3)) constantRecomputedAfterCallAt(3);
}

TEST_CASE("Vector values: a 32-byte constant is recomputed after a call, not spilled (v4)",
          "[vector][regalloc][jit][evex]") {
    if (runsAtLevel(4)) constantRecomputedAfterCallAt(4);
}

void memchrWindowAt(int level) {
    // regex_native's memchr window, from a plain loop: the mask-build idiom's load
    // fuses into `vpcmpeqb ymm, ymm, [base + index]` (vec-load-fold); `p + base + i`
    // has three registers, so the address fold takes the shallow `[a + b]` and
    // HoistIndexAddend rebases the invariant half; and the latch's `i + 32` update
    // sinks with its copy below the `i + 64` test, so the back edge is the
    // conditional jump itself, not a copy and a `jmp`.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import std;
        #noinline function find_nl(u8* p, size_t base, size_t n) -> size_t {
            size_t i = 0;
            while (i + 32 <= n) {
                size_t mask = 0;
                for 0..32 : k { if (p[base + i + k] == u8(10)) { mask |= size_t(1) << k; } }
                if (mask != 0) { return i + ctz(u64(mask)); }
                i += 32;
            }
            while (i < n) {
                if (p[base + i] == u8(10)) { return i; }
                ++i;
            }
            return n;
        }
        function main() -> int {
            u8* p = alloc(4096);
            for 0..4096 : j { p[j] = u8(65); }
            int bad = 0;
            for 0..40 : t {
                size_t at = size_t(t * 97 + 3);
                p[at + 17] = u8(10);
                if (find_nl(p, 17, 4000) != at) { bad += 1; }
                p[at + 17] = u8(65);
            }
            if (find_nl(p, 17, 4000) != 4000) { bad += 100; }
            free(p);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom and the folds are -O2's
    const std::string body = functionAsm(dump, "find_nl@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    // A `vpcmpeqb ymm` line whose memory operand is `[reg + reg ...]`.
    bool fusedIndexed = false;
    for (size_t p = 0; p < body.size();) {
        const size_t e = body.find('\n', p);
        const std::string line = body.substr(p, e == std::string::npos ? std::string::npos : e - p);
        const size_t lb = line.find('[');
        if (line.find("vpcmpeqb ymm") != std::string::npos && lb != std::string::npos &&
            line.find(" + r", lb) != std::string::npos)
            fusedIndexed = true;
        if (e == std::string::npos) break;
        p = e + 1;
    }
    CHECK(fusedIndexed);
    CHECK(countOpAt(level, body, "vmovdqu ymm", "vmovdqu64 ymm") == 0);   // the load is fused
    CHECK(countOf(body, "jmp -> while.body") == 0);  // the latch branches back itself
}

TEST_CASE("Vector values: a memchr window is one load-fused compare off an indexed address",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) memchrWindowAt(3);
}

TEST_CASE("Vector values: a memchr window is one load-fused compare off an indexed address (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) memchrWindowAt(4);
}

TEST_CASE("Vector values: a vector survives a call with every callee-saved XMM taken",
          "[vector][regalloc][exec]") {
    // Twelve doubles live across the last call as well: more than xmm6-15 hold.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    for (uint8_t w : {uint8_t(16), uint8_t(32)}) {
        INFO("width " << int(w));
        REQUIRE(runWithVectors(program(acrossCallBody(12), w, acrossCallResult(12).c_str()), w, 1) == 0);
    }
}

TEST_CASE("Vector values: more live vectors than registers spill and reload",
          "[vector][regalloc][exec]") {
    // 18 vectors live at once, with no call anywhere: only the spiller can
    // place them, so this is the VecSpill area on its own.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    constexpr int kVectors = 18;
    for (uint8_t w : {uint8_t(16), uint8_t(32)}) {
        INFO("width " << int(w));
        std::string s = "#noinline function body(u8* src, u8* dst) -> double {\n    int n = 0;\n";
        for (int k = 0; k < kVectors; ++k)
            s += "    n += vload_mark(src +@ " + std::to_string(k * w) + ");\n";
        for (int k = 0; k < kVectors; ++k)
            s += "    n += vstore_mark(dst +@ " + std::to_string(k * w) + ");\n";
        s += "    return n == 0 ? 3.0 : 0.0;\n}\n";
        REQUIRE(runWithVectors(program(s, size_t(kVectors) * w, "3.0"), w, kVectors) == 0);
    }
}

TEST_CASE("Vector values: a vector survives a loop that calls", "[vector][regalloc][exec]") {
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    for (uint8_t w : {uint8_t(16), uint8_t(32)}) {
        INFO("width " << int(w));
        const std::string s =
            "#noinline function body(u8* src, u8* dst) -> double {\n"
            "    int a = vload_mark(src);\n"
            "    double acc = 0.0;\n"
            "    for 0..10 : i { acc = acc + sink(4.0); }\n"
            "    int b = vstore_mark(dst);\n"
            "    return acc + (a + b == 0 ? 0.0 : 1.0);\n}\n";
        REQUIRE(runWithVectors(program(s, w, "20.0"), w, 1) == 0);
    }
}

// The opening of a folded-scan main: a 4096-byte subject `s` with "ThE" planted at 40
// places, and the 3-byte needle "the".
static constexpr const char* kTheSubjectAndNeedle = R"(
        u8* s = alloc(4096);
        for 0..4096 : j { s[j] = u8(97 + (j * 7) % 13); }
        for 0..40 : t {
            size_t at = size_t(t * 97 + 5);
            s[at] = u8(84);  s[at + 1] = u8(104);  s[at + 2] = u8(69);   // "ThE"
        }
        u8* needle = alloc(3);
        needle[0] = u8(116); needle[1] = u8(104); needle[2] = u8(101);   // "the")";

void foldedScanBroadcastsAt(int level) {
    // regex's folded batch scan, one loop per mode: the mask helper takes the needle's
    // first and last bytes as `u8` parameters and compares `(b | 0x20) == first`. Three
    // things must hold:
    //   * the implicit `u8 -> int` widening at the compare must not redefine the inlined
    //     parameter (the caller's variable) in place, or SSA gives it a phi in the scan
    //     loop and the bytes stop being invariant (coerce-widen-value);
    //   * the mask idiom must accept the widened byte as fitting a byte;
    //   * the spiller must not drop the hoisted 32-byte broadcasts at the cold verify
    //     loop's header when XMM pressure is low, which would rebuild or reload them
    //     on every window (xmm-transit-by-xmm-pressure).
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import std;
        function mask_fold(u8* src, size_t cur, size_t m, u8 first, u8 lastb) -> size_t {
            size_t mask = 0;
            for 0..32 : k {
                u8 a = src[cur + k];
                u8 b = src[cur + k + m - 1];
                if ((a | 0x20) == first && (b | 0x20) == lastb) { mask |= size_t(1) << k; }
            }
            return mask;
        }
        #noinline function scan_fold(u8* src, size_t n, u8* needle, size_t m) -> size_t {
            size_t hits = 0;
            size_t cur = 0;
            u8 first = needle[0];
            u8 lastb = needle[m - 1];
            while (cur + 31 + m <= n) {
                size_t mask = mask_fold(src, cur, m, first, lastb);
                while (mask != 0) {
                    size_t cand = cur + ctz(u64(mask));
                    bool ok = true;
                    for 1..m - 1 : k { if ((src[cand + k] | 0x20) != needle[k]) { ok = false; } }
                    if (ok) { hits += 1; }
                    mask &= mask - 1;
                }
                cur += 32;
            }
            return hits;
        }
        function main() -> int {)" + std::string(kTheSubjectAndNeedle) + R"(
            // The scan's windows start at 0, 32, .. 4032 (the last with cur + 34 <=
            // 4096), so it covers candidate starts [0, 4064).
            size_t got = 0;
            for 0..4064 : p {
                if ((s[p] | 0x20) == 116 && (s[p + 1] | 0x20) == 104 && (s[p + 2] | 0x20) == 101) {
                    got += 1;
                }
            }
            size_t scanned = scan_fold(s, 4096, needle, 3);
            free(s);
            free(needle);
            return scanned == got ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "scan_fold@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    CHECK(countOpAt(level, body, "vpor ymm", "vporq ymm") >= 1);   // the folded mask became vector code
    CHECK(countOf(body, "vpbroadcastb ymm") <= 3);      // 0x20, first, last -- once each
    // Every broadcast ahead of the scan loop: an in-place widen would make the needle
    // bytes loop-carried and broadcast inside `while.body`.
    const size_t loopAt = body.find("while.body");
    REQUIRE(loopAt != std::string::npos);
    CHECK(body.find("vpbroadcastb", loopAt) == std::string::npos);
    CHECK(countOpAt(level, body, "vmovdqu [rsp", "vmovdqu64 [rsp") == 0);   // never spilled to the stack
}

TEST_CASE("Vector values: a folded scan keeps its u8-parameter broadcasts out of the loop",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) foldedScanBroadcastsAt(3);
}

TEST_CASE("Vector values: a folded scan keeps its u8-parameter broadcasts out of the loop (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) foldedScanBroadcastsAt(4);
}

// The mask build alone in its function, folded, against bytes the loop only sees widened to the
// compare's `int`: parameters, which have no def behind the widening, and bytes an OR made, where
// the widening is the proof and the OR behind it is none.
void foldedMaskOfParametersAt(int level) {
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #noinline function folded_mask(const u8* s, size_t at, size_t span, u8 first, u8 last) -> size_t {
            size_t mask = 0;
            for 0..32 : k {
                const u8 a = s[at + k];
                const u8 b = s[at + k + span - 1];
                if ((a | 0x20) == first && (b | 0x20) == last) { mask |= size_t(1) << k; }
            }
            return mask;
        }
        #noinline function folded_mask_of(const u8* s, size_t at, const u8* pair, bool folded) -> size_t {
            const u8 bit = folded ? 0x20 : 0;
            const u8 first = pair[0] | bit;
            const u8 last = pair[1] | bit;
            size_t mask = 0;
            for 0..32 : k {
                const u8 a = s[at + k];
                const u8 b = s[at + k + 3];
                if ((a | 0x20) == first && (b | 0x20) == last) { mask |= size_t(1) << k; }
            }
            return mask;
        }
        function main() -> int {
            const char* text = "one Fish two fisH and three FISH, then text enough for a window";
            const size_t want = 268443664;   // bits 4, 13 and 28
            if (folded_mask(u8*(text), 0, 4, 102, 104) != want) { return 1; }
            return folded_mask_of(u8*(text), 0, u8*("FH"), true) == want ? 0 : 2;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    for (const char* fn : {"folded_mask@", "folded_mask_of@"}) {
        const std::string body = functionAsm(dump, fn);
        REQUIRE(!body.empty());
        INFO(body);
        CHECK(countOpAt(level, body, "vpor ymm", "vporq ymm") >= 1);
        CHECK(countOf(body, "sete") == 0);   // no byte compared alone
    }
}

TEST_CASE("Vector values: a folded mask of u8 parameters is one window's compare",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) foldedMaskOfParametersAt(3);
}

TEST_CASE("Vector values: a folded mask of u8 parameters is one window's compare (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) foldedMaskOfParametersAt(4);
}

// regex.phorm's `_batch_region` and the helpers it inlines, as they are: one loop per mode
// (rare, folded, exact), each mask build a 32-byte window, the candidate walk a shared
// `batch_take`, the rare mode's verify a memcmp call. Copied rather than imported: the
// shape is the test, and importing `regex` would compile the whole module for it (17 s a leg in
// the gate). `main` scans folded for "the" and checks the hits against a byte loop.
static const std::string kBatchRegionKernel = R"(
    import std;
    const int BATCH_EXACT = 0;
    const int BATCH_FOLDED = 1;
    const int BATCH_RARE = 2;
    function batch_mask_first_last(u8* src, size_t cur, size_t m, u8 first, u8 lastb) -> size_t {
        size_t mask = 0;
        for 0..32 : k {
            u8 a = src[cur + k];
            u8 b = src[cur + k + m - 1];
            if (a == first && b == lastb) { mask |= size_t(1) << k; }
        }
        return mask;
    }
    function batch_mask_first_last_folded(u8* src, size_t cur, size_t m, u8 first, u8 lastb) -> size_t {
        size_t mask = 0;
        for 0..32 : k {
            u8 a = src[cur + k];
            u8 b = src[cur + k + m - 1];
            if ((a | 0x20) == first && (b | 0x20) == lastb) { mask |= size_t(1) << k; }
        }
        return mask;
    }
    function batch_mask_byte(u8* src, size_t at, u8 b) -> size_t {
        size_t mask = 0;
        for 0..32 : k {
            if (src[at + k] == b) { mask |= size_t(1) << k; }
        }
        return mask;
    }
    function batch_verify(u8* src, size_t cand, u8* needle, size_t m, int mode) -> bool {
        if (mode == BATCH_RARE) { return memcmp(src +@ cand, needle, m) == 0; }
        for 1..m - 1 : k {
            u8 b = src[cand + k];
            if (mode == BATCH_FOLDED) { b |= 0x20; }
            if (b != needle[k]) { return false; }
        }
        return true;
    }
    function batch_take(u8* src, size_t cur, size_t mask, u8* needle, size_t m, int mode,
                        u64* out_hits, size_t* count) -> size_t {
        while (mask != 0) {
            size_t cand = cur + ctz(u64(mask));
            if (batch_verify(src, cand, needle, m, mode)) {
                out_hits[*count] = u64(cand);
                *count += 1;
                return cand + m;
            }
            mask &= mask - 1;
        }
        return cur + 32;
    }
    #noinline function batch_region(u8* src, size_t simd_end, u8* needle, size_t m, size_t rare_off,
                                    int mode, size_t start, u64* out_hits, size_t cap,
                                    size_t* count) -> size_t {
        size_t cur = start;
        if (mode == BATCH_RARE) {
            u8 b = needle[rare_off];
            while (cur <= simd_end) {
                size_t mask = batch_mask_byte(src, cur + rare_off, b);
                if (mask == 0) { cur += 32; continue; }
                cur = batch_take(src, cur, mask, needle, m, BATCH_RARE, out_hits, count);
                if (*count >= cap) { return cur; }
            }
        } else if (mode == BATCH_FOLDED) {
            u8 first = needle[0];
            u8 lastb = needle[m - 1];
            while (cur <= simd_end) {
                size_t mask = batch_mask_first_last_folded(src, cur, m, first, lastb);
                if (mask == 0) { cur += 32; continue; }
                cur = batch_take(src, cur, mask, needle, m, BATCH_FOLDED, out_hits, count);
                if (*count >= cap) { return cur; }
            }
        } else {
            u8 first = needle[0];
            u8 lastb = needle[m - 1];
            while (cur <= simd_end) {
                size_t mask = batch_mask_first_last(src, cur, m, first, lastb);
                if (mask == 0) { cur += 32; continue; }
                cur = batch_take(src, cur, mask, needle, m, BATCH_EXACT, out_hits, count);
                if (*count >= cap) { return cur; }
            }
        }
        return cur;
    }
    function main() -> int {)" + std::string(kTheSubjectAndNeedle) + R"(
        size_t simd_end = 4096 - 32 - 3;
        size_t want = 0;
        size_t p = 0;
        while (p <= simd_end + 31) {
            if ((s[p] | 0x20) == 116 && (s[p + 1] | 0x20) == 104 && (s[p + 2] | 0x20) == 101) {
                want += 1;
                p += 3;
            } else {
                p += 1;
            }
        }
        u64* hits = alloc(8 * 64);
        size_t count = 0;
        batch_region(s, simd_end, needle, 3, 1, BATCH_FOLDED, 0, hits, 64, &count);
        free(s);
        free(needle);
        free(hits);
        return count == want ? 0 : 1;
    }
)";

// batch_region's listing, once the kernel has returned 0; the next assertion shows it.
static std::string batchRegionAsm() {
    const std::string body = functionAsm(asmOfZeroExit(kBatchRegionKernel), "batch_region@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    return body;
}

void batchScanBroadcastsAt(int level) {
    // The real shape the previous test stands in for: `_batch_region` (regex.phorm),
    // one loop per mode, its verify loop over the GPR budget. The spiller must not drop
    // the hoisted 32-byte broadcasts there (GPR pressure opening the drop for XMM values
    // too, at XMM pressure 0 of 16) and reload them from the stack on every window.
    // Fails with --flag xmm-transit-by-xmm-pressure=0 (5 reloads).
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = batchRegionAsm();
    CHECK(countOf(body, "vpcmpeqb ymm") >= 3);               // the three modes' masks
    // 32-byte reloads from the stack: the rare mode's one, around its verify's memcmp
    // call (no register keeps a ymm upper half across a call). The exact and folded
    // windows reload none.
    size_t ymmReloads = 0;
    for (size_t p = 0; p < body.size();) {
        const size_t e = body.find('\n', p);
        const std::string line = body.substr(p, e == std::string::npos ? std::string::npos : e - p);
        if (countOpAt(level, line, "vmovdqu ymm", "vmovdqu64 ymm") != 0 && line.find(", [rsp") != std::string::npos)
            ++ymmReloads;
        if (e == std::string::npos) break;
        p = e + 1;
    }
    CHECK(ymmReloads <= 1);
}

TEST_CASE("Vector values: regex's batch scan holds its broadcasts in registers",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) batchScanBroadcastsAt(3);
}

TEST_CASE("Vector values: regex's batch scan holds its broadcasts in registers (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) batchScanBroadcastsAt(4);
}

// A wide scan loop in an asm listing (wide_scan.h): the block whose movemask reads the
// root of a `vpor` tree -- eight windows' masks ORed into one test -- and its latch, the
// block after it. A window tested on its own (a strip's serial windows, the scalar loop
// that finds the exact hit) moves its mask out of a `vpand` or a `vpcmpeqb` instead. At v4 the
// root may be `vporq` (its sources in 16..31; the movemask's own source is below 16 either way).
struct WideLoop { std::string block, latch; };

// A scan's own blocks: a listing's without the loop vectorizer's (`vec.*`), which are the
// windows of the needle's comparison behind the scan.
std::vector<ListingBlock> scanBlocks(const std::string& body) {
    std::vector<ListingBlock> blocks = listingBlocks(body);
    std::erase_if(blocks, [](const ListingBlock& b) { return b.label.starts_with("vec."); });
    return blocks;
}

static std::vector<WideLoop> wideLoops(const std::string& body, int level) {
    const std::vector<ListingBlock> blocks = scanBlocks(body);
    std::vector<WideLoop> out;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const std::string& text = blocks[b].text;
        for (size_t at = text.find("vpmovmskb"); at != std::string::npos; at = text.find("vpmovmskb", at + 1)) {
            const size_t lineStart = text.rfind('\n', at);
            if (lineStart == std::string::npos || lineStart == 0) continue;
            const size_t prevStart = text.rfind('\n', lineStart - 1);
            const std::string prev = text.substr(prevStart == std::string::npos ? 0 : prevStart + 1,
                                                 lineStart - (prevStart == std::string::npos ? 0 : prevStart + 1));
            if (prev.find("  vpor ymm") != 0 && !(level >= 4 && prev.find("  vporq ymm") == 0)) continue;
            out.push_back({text, b + 1 < blocks.size() ? blocks[b + 1].text : std::string()});
        }
    }
    return out;
}

// What every wide loop must be: one test for its windows, nothing on the stack, and a
// latch that only steps and compares.
static void checkWideLoop(const WideLoop& w) {
    INFO("wide block:\n" << w.block << "latch:\n" << w.latch);
    CHECK(countOf(w.block, "vpmovmskb") == 1);
    CHECK(w.block.find("[rsp") == std::string::npos);
    CHECK(w.latch.find("[rsp") == std::string::npos);
    CHECK(w.latch.find("  mov ") == std::string::npos);
}

void batchScanWindowsAt(int level) {
    // The no-candidate path is the whole cost of a scan with few candidates (regex's
    // logs corpus has none for `the`). It must not reload an invariant from the stack on
    // every window: the latch's join must not take the verify path's drop while the hot
    // path still holds the value (join-init-usual), and the rare loop's latch merge must
    // not take the cold reload's register and rotate three registers through a fourth on
    // every window (copy-cost-color). With the scan split taking the step block (`cur +=
    // 32` on the `mask == 0` edge), each mode's window cycle is a wide scan: that loop is
    // the no-candidate path, eight windows to a test.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    if (g_testOptLevel != OptLevel::O2) return;
    const std::string body = batchRegionAsm();
    const std::vector<WideLoop> loops = wideLoops(body, level);
    CHECK(loops.size() == 3);   // rare, folded, exact
    size_t compares = 0;
    for (const WideLoop& w : loops) {
        checkWideLoop(w);
        compares += countOf(w.block, "vpcmpeqb ymm");
    }
    CHECK(compares == 8 + 16 + 16);   // rare: one per window; folded, exact: two
}

TEST_CASE("Vector values: regex's batch scan windows touch no stack and shuffle no registers",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) batchScanWindowsAt(3);
}

TEST_CASE("Vector values: regex's batch scan windows touch no stack and shuffle no registers (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) batchScanWindowsAt(4);
}

void memmemScanAt(int level) {
    // ScanLoopSplit + WideScan: a memmem window cycle runs
    // eight windows per iteration, their masks ORed into one test (a balanced tree of
    // seven `vpor`), every window's two compares off the broadcasts in registers; a hit
    // walks a bitmap of the windows with a candidate (tzcnt), not a compare chain on a
    // window index. The kernel is a plain-loop memmem (regex's own is #asm), kept here so
    // the shape stays pinned on compiled code.
    // Correctness across lengths, decoys and hits per window is wide_scan_selftest's.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import std;
        #noinline function memmem_scan(u8* src, size_t n, u8* needle, size_t m,
                                       u8* first_bcast, u8* last_bcast) -> size_t {
            if (m > n) { return n; }
            size_t last = n - m;
            u8 first = first_bcast[0];
            u8 lastb = last_bcast[0];
            size_t i = 0;
            while (i + 31 <= last) {
                size_t mask = 0;
                for 0..32 : k {
                    u8 a = src[i + k];
                    u8 b = src[i + k + m - 1];
                    if (a == first && b == lastb) { mask |= size_t(1) << k; }
                }
                while (mask != 0) {
                    size_t pos = i + ctz(u64(mask));
                    bool ok = true;
                    for 1..m - 1 : j { if (src[pos + j] != needle[j]) { ok = false; break; } }
                    if (ok) { return pos; }
                    mask &= mask - 1;
                }
                i += 32;
            }
            while (i <= last) {
                if (src[i] == first && src[i + m - 1] == lastb) {
                    bool ok = true;
                    for 1..m - 1 : j { if (src[i + j] != needle[j]) { ok = false; break; } }
                    if (ok) { return i; }
                }
                ++i;
            }
            return n;
        }
        function main() -> int {
            u8* src = alloc(4096);
            for 0..4096 : j { src[j] = u8(97 + (j & 3)); }
            u8* needle = alloc(4);
            needle[0] = u8(104); needle[1] = u8(116); needle[2] = u8(116); needle[3] = u8(112);
            src[1500] = u8(104); src[1503] = u8(112);         // a decoy: h..p
            for 0..4 : j { src[3001 + j] = needle[j]; }
            u8<32> fb;
            u8<32> lb;
            for 0..32 : k { fb[k] = needle[0]; lb[k] = needle[3]; }
            size_t at = memmem_scan(src, 4096, needle, 4, &fb[0], &lb[0]);
            free(needle);
            free(src);
            return at == 3001 ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the passes are -O2's
    const std::string body = functionAsm(dump, "memmem_scan@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    const std::vector<WideLoop> loops = wideLoops(body, level);
    REQUIRE(loops.size() == 1);
    checkWideLoop(loops[0]);
    CHECK(countOpAt(level, loops[0].block, "vpor ymm", "vporq ymm") == 7);   // one tree over eight windows
    CHECK(countOf(loops[0].block, "vpcmpeqb ymm") == 16);    // two compares per window
    CHECK(countOf(body, "wide.cand.walk") >= 1);              // the bitmap walk's header
    CHECK(countOf(body, "tzcnt") >= 2);                       // the walk's, and the window's
}

TEST_CASE("Vector values: a memmem scan tests eight windows with one branch",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) memmemScanAt(3);
}

TEST_CASE("Vector values: a memmem scan tests eight windows with one branch (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) memmemScanAt(4);
}

// The -O2 listing of a memmem scan whose last window moves back to end with the text, in place
// of a scalar tail: the latch only merges the stepped position with the set one. `eachStep` is
// code run with every step; empty below -O2, whose passes these are.
static std::string clampedScanAsm(const std::string& eachStep) {
    const std::string dump = asmOfZeroExit(R"(
        import std;
        #noinline function clamped_scan(const u8* src, size_t n, const u8* needle, size_t m) -> size_t {
            const size_t last = n - m;
            const size_t last_step = last - 31;
            const u8 first = needle[0];
            const u8 lastb = needle[m - 1];
            size_t turns = 0;
            size_t i = 0;
            while (true) {
                size_t mask = 0;
                for 0..32 : k {
                    const u8 a = src[i + k];   // both read whatever the first is: a window can be a vector
                    const u8 b = src[i + k + m - 1];
                    if (a == first && b == lastb) { mask |= size_t(1) << k; }
                }
                while (mask != 0) {
                    const size_t pos = i + ctz(mask);
                    bool ok = true;
                    for 1..m - 1 : j { if (src[pos + j] != needle[j]) { ok = false; break; } }
                    if (ok) { return pos; }
                    mask &= mask - 1;
                }
                i += 32; )" + eachStep + R"(
                if (i > last_step) {
                    if (i >= last_step + 32) { break; }
                    i = last_step;
                }
            }
            return turns > n ? 0 : n;
        }
        function main() -> int {
            u8[] text;
            resize(&text, 1000);
            for 0..1000 : j { text[j] = u8(97 + (j & 3)); }
            const u8[] needle = [104, 116, 116, 112];
            text[500] = 104;
            text[503] = 112;                                  // a decoy: h..p
            if (clamped_scan(&text[0], 1000, &needle[0], 4) != 1000) { return 1; }
            for 0..4 : j { text[996 + j] = needle[j]; }       // only the clamped window reaches it
            return clamped_scan(&text[0], 1000, &needle[0], 4) == 996 ? 0 : 2;
        }
    )");
    if (g_testOptLevel != OptLevel::O2) return {};
    const std::string body = functionAsm(dump, "clamped_scan@");
    REQUIRE(!body.empty());
    return body;
}

void clampedScanAt(int level) {
    // The set position goes around an outer loop (scan-clamp-outer), which leaves a scan that
    // only steps: eight windows an iteration, as memmemScanAt's.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string body = clampedScanAsm("");
    if (body.empty()) return;
    UNSCOPED_INFO(body);
    const std::vector<WideLoop> loops = wideLoops(body, level);
    REQUIRE(loops.size() == 1);
    checkWideLoop(loops[0]);
    CHECK(countOf(loops[0].block, "vpcmpeqb ymm") == 16);    // two compares per window
}

void rareHitScanAt(int level) {
    // The scan carries a count besides its position, so the split declines it. Its window still
    // finds nothing nearly every time, so a hit is the jump and a miss falls through
    // (scan-hit-rare); with --flag scan-hit-rare=0 the candidates' walk is laid out between the
    // test and the latch, and every miss jumps over it.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string body = clampedScanAsm("++turns;");
    if (body.empty()) return;
    UNSCOPED_INFO(body);
    size_t windows = 0;
    for (const ListingBlock& b : scanBlocks(body)) {
        const size_t at = b.text.find("vpmovmskb");
        if (at == std::string::npos) continue;
        ++windows;
        const std::string test = b.text.substr(at);
        INFO("the window's test (level " << level << "):\n" << test);
        CHECK(countOf(test, "  jne ") == 1);
        CHECK(countOf(test, "  je ") == 0);
        CHECK(countOf(test, "  jmp ") == 0);
    }
    CHECK(windows == 1);
}

TEST_CASE("Vector values: a scan whose last window is clamped tests eight windows with one branch",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) clampedScanAt(3);
}

TEST_CASE("Vector values: a scan whose last window is clamped tests eight windows with one branch (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) clampedScanAt(4);
}

TEST_CASE("Vector values: a scan the split declines falls through on a miss",
          "[vector][codegen][jit]") {
    if (runsAtLevel(3)) rareHitScanAt(3);
}

TEST_CASE("Vector values: a scan the split declines falls through on a miss (v4)",
          "[vector][codegen][jit][evex]") {
    if (runsAtLevel(4)) rareHitScanAt(4);
}

// The `main` the pair-scan tests share: 64 bytes of (j * 7) & 3, `subject(p, 5, f, l)` against
// `reference` (an expression in p, f and l) for every pair of bytes f, l in 0..4, and the
// subject finding something for (0, 0), so a scan that finds nothing cannot pass.
static std::string pairScanMain(const std::string& subject, const std::string& reference) {
    return "        function main() -> int {\n"
           "            u8* p = alloc(64);\n"
           "            for 0..64 : j { p[j] = u8((j * 7) & 3); }\n"
           "            int bad = 0;\n"
           "            for 0..4 : f {\n"
           "                for 0..4 : l {\n"
           "                    if (" + subject + "(p, 5, u8(f), u8(l)) != " + reference + ") { bad += 1; }\n"
           "                }\n"
           "            }\n"
           "            if (" + subject + "(p, 5, u8(0), u8(0)) == 0) { bad += 100; }\n"
           "            free(p);\n"
           "            return bad;\n"
           "        }\n";
}

TEST_CASE("Vector values: a mask of bytes' high bits is one compare against zero and a movemask",
          "[vector][codegen][jit]") {
    // `p[k] >= 0x80` (simd_scan's ascii_prefix: where the first non-ASCII byte is) and its
    // complement `p[k] < 0x80` test a byte's high bit, which a signed compare with zero reads
    // per lane (VPCMPGTB), so the mask-build idiom takes them as it takes an equality. The
    // reference's trip is a parameter, which the idiom (16 or 32 bytes) never takes.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #noinline function high(u8* p) -> size_t {
            size_t mask = 0;
            for 0..32 : k { if (p[k] >= 0x80) { mask |= size_t(1) << k; } }
            return mask;
        }
        #noinline function low(u8* p) -> size_t {
            size_t mask = 0;
            for 0..32 : k { if (p[k] < 0x80) { mask |= size_t(1) << k; } }
            return mask;
        }
        #noinline function ref(u8* p, size_t n, bool want_high) -> size_t {
            size_t mask = 0;
            for 0..n : k { if ((p[k] >= 0x80) == want_high) { mask |= size_t(1) << k; } }
            return mask;
        }
        function main() -> int {
            u8* p = alloc(32);
            int bad = 0;
            for 0..8 : seed {
                for 0..32 : j { p[j] = u8((j * 37 + seed * 101) & 255); }
                if (high(p) != ref(p, 32, true)) { bad += 1; }
                if (low(p) != ref(p, 32, false)) { bad += 1; }
            }
            for 0..32 : j { p[j] = 0x80; }
            if (high(p) != ref(p, 32, true) || low(p) != 0) { bad += 100; }   // every bit, and none
            free(p);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string highBody = functionAsm(dump, "high@");
    const std::string lowBody = functionAsm(dump, "low@");
    REQUIRE(!highBody.empty());
    REQUIRE(!lowBody.empty());
    UNSCOPED_INFO(highBody);
    UNSCOPED_INFO(lowBody);
    CHECK(countOf(highBody, "vpcmpgtb") == 1);
    CHECK(countOf(highBody, "vpmovmskb") == 1);
    CHECK(countOf(lowBody, "vpcmpgtb") == 1);
    CHECK(countOf(lowBody, "vpmovmskb") == 1);
}

TEST_CASE("Vector values: a mask of 64 bytes is one 64-byte compare a term, or two halves",
          "[vector][codegen][jit]") {
    // Where the target's vectors are 512 bits each term compares 64 bytes into a k mask, and the
    // masks' AND moves to the register whole; elsewhere the window is two halves of 32 bytes. The
    // loop testing eight windows at once (wide scan) ORs the halves of all of them as vectors, and
    // moves one mask.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #noinline function first_pair(const u8* p, size_t n, u8 a, u8 b) -> size_t {
            size_t i = 0;
            while (i + 66 <= n) {
                size_t mask = 0;
                for 0..64 : k {
                    const u8 x = p[i + k];
                    const u8 y = p[i + k + 2];
                    if (x == a && y == b) { mask |= size_t(1) << k; }
                }
                if (mask != 0) { return mask; }
                i += 64;
            }
            return 0;
        }
        function main() -> int {
            u8* p = alloc(202);
            for 0..202 : j { p[j] = 7; }
            const size_t none = first_pair(p, 202, 1, 2);
            p[130] = 1;
            p[132] = 2;
            p[191] = 1;
            p[193] = 2;
            const size_t both = first_pair(p, 202, 1, 2);
            free(p);
            return none == 0 && both == ((size_t(1) << 2) | (size_t(1) << 63)) ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "first_pair@");
    REQUIRE(!body.empty());
    INFO(body);
    const bool kMasks = targetIsa().vectorBits == 512;
    CHECK((countOf(body, "zmm") > 0) == kMasks);
    auto between = [&](const char* from, const char* to) {
        const size_t at = body.find(from), end = body.find(to, at);
        REQUIRE(at != std::string::npos);
        REQUIRE(end != std::string::npos);
        return body.substr(at, end - at);
    };
    const std::string plain = between("\nwhile.body.b", "\nif.end.b");
    CHECK(countOf(plain, "kmovq") == (kMasks ? 1 : 0));
    CHECK(countOf(plain, "vpmovmskb") == (kMasks ? 0 : 2));
    if (kMasks) return;   // k masks keep their own OR
    const std::string wide = between("\nwide.header.b", "\nwide.strip.end.b");
    CHECK(countOf(wide, "vpcmpeqb") == 32);
    CHECK(countOf(wide, "vpmovmskb") == 1);
}

TEST_CASE("Vector values: one loop builds several masks from shared loads, and a borrow takes no branch",
          "[vector][codegen][jit]") {
    // The newlines and the matches of a window, both masks from one loop: a byte both ask about is
    // loaded once, and the only branches left are the scan's own (its entry test and its latch).
    // The borrow's compares follow a loop whose guard (0 < 64) is constant; the block after it was
    // copied for the guard's never-taken edge, and the first compare then stayed a branch.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import bits;
        #noinline function lines(const u8* p, size_t n, u8 a, u8 b) -> size_t {
            size_t count = 0, open = 0, i = 0;
            while (i + 65 <= n) {
                size_t ends = 0, hits = 0;
                for 0..64 : k {
                    const u8 x = p[i + k], y = p[i + k + 1];
                    if (x == 10) { ends |= size_t(1) << k; }
                    if (x == a && y == b) { hits |= size_t(1) << k; }
                }
                const size_t less = ends - hits;
                count += popcount((less - open) & hits);
                open = (ends < hits ? 1 : 0) | (less < open ? 1 : 0);
                i += 64;
            }
            return count;
        }
        function main() -> int {
            u8* p = alloc(257);
            for 0..257 : k { p[k] = k % 100 == 99 ? 10 : k % 5 == 0 ? 1 : 2; }
            const size_t three = lines(p, 257, 1, 2), none = lines(p, 257, 2, 3);
            free(p);
            return three == 3 && none == 0 ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "lines@");
    REQUIRE(!body.empty());
    INFO(body);
    const bool kMasks = targetIsa().vectorBits == 512;
    CHECK(countOf(body, "  vmovdqu") == (kMasks ? 1 : 2));
    CHECK(countOf(body, "  vpcmp") == (kMasks ? 3 : 6));
    CHECK(countOf(body, "  kmovq") == (kMasks ? 2 : 0));
    CHECK(countOf(body, "  vpmovmskb") == (kMasks ? 0 : 4));
    CHECK(countOf(body, "  setb") == 2);
    CHECK(countOf(body, "  j") == 2);
}

TEST_CASE("Vector values: a mask loop entered straight from a rotated loop's guard is a vector mask",
          "[vector][codegen][jit]") {
    // The scan is the outer loop's condition, so its own loop is rotated and enters the mask loop
    // from a branch. Without a block between the two (ssa-loop-rotate-preheader) the mask was built
    // a byte at a time.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #inline function next_window(const u8* p, size_t* at, size_t last, u8 a, u8 b) -> size_t {
            size_t i = *at;
            while (i + 64 <= last) {
                size_t mask = 0;
                for 0..64 : k {
                    const u8 x = p[i + k], y = p[i + k + 1];
                    if (x == a && y == b) { mask |= size_t(1) << k; }
                }
                if (mask != 0) { *at = i; return mask; }
                i += 64;
            }
            *at = i;
            return 0;
        }
        #noinline function windows(const u8* p, size_t last, u8 a, u8 b) -> size_t {
            size_t count = 0, i = 0;
            while (next_window(p, &i, last, a, b) != 0) {
                const size_t stop = i + 128;
                do { count += p[i]; i += 64; } while (i < stop && i < last);
            }
            return count;
        }
        function main() -> int {
            u8* p = alloc(1025);
            for 0..1025 : k { p[k] = 7; }
            const size_t none = windows(p, 1024, 1, 2);
            p[300] = 1;
            p[301] = 2;
            p[1023] = 1;
            p[1024] = 2;
            const size_t two = windows(p, 1024, 1, 2);
            free(p);
            return none == 0 && two == 21 ? 0 : 1;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "windows@");
    REQUIRE(!body.empty());
    INFO(body);
    const bool kMasks = targetIsa().vectorBits == 512;
    CHECK(countOf(body, kMasks ? "  kmovq" : "  vpmovmskb") > 0);
}

TEST_CASE("Vector values: a mask of a byte looked up by its halves is two shuffles a vector",
          "[vector][codegen][jit]") {
    // `(low[x & 15] & high[x >> 4]) != 0`, a set of bytes as two 16-entry tables. The window's
    // start is clamped first, which makes the mask's zero a merge of two equal zeros: a select
    // between them would hide that the mask starts at 0.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #noinline function in_set(const u8* p, size_t at, size_t last, const u8* low, const u8* high) -> size_t {
            u8<16> lo = noinit, hi = noinit;
            for 0..16 : k { lo[k] = low[k]; hi[k] = high[k]; }
            size_t found = 0;
            while (true) {
                const size_t from = at < last ? at : last;
                size_t mask = 0;
                for 0..64 : k {
                    const u8 x = p[from + k];
                    if ((lo[x & 15] & hi[x >> 4]) != 0) { mask |= size_t(1) << k; }
                }
                found += mask;
                if (at >= last) { return found; }
                at += 64;
            }
        }
        function main() -> int {
            u8* p = alloc(256);
            u8<16> low, high;
            low['7' & 15] = 1;
            high['7' >> 4] = 1;
            low[0x9c & 15] = 2;
            high[0x9c >> 4] = 2;
            int bad = 0;
            for 0..256 : j { p[j] = u8(j); }
            // Bytes 0..63 hold '7' at 55, 128..191 hold 0x9c at 156.
            if (in_set(p, 0, 0, &low[0], &high[0]) != size_t(1) << 55) { bad |= 1; }
            if (in_set(p, 128, 128, &low[0], &high[0]) != size_t(1) << 28) { bad |= 2; }
            if (in_set(p, 64, 192, &low[0], &high[0]) != size_t(1) << 28) { bad |= 4; }
            free(p);
            return bad;
        }
    )";
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "in_set@");
    REQUIRE(!body.empty());
    INFO(body);
    const bool kMasks = targetIsa().vectorBits == 512;
    CHECK(countOf(body, "  vpshufb") == (kMasks ? 2 : 4));
    CHECK(countOf(body, "  vpmovmskb") == (kMasks ? 0 : 2));
}

TEST_CASE("Vector values: two mask loops back to back are both widened",
          "[vector][codegen][jit]") {
    // The second loop's constant entry guard (0 < 16) lets jump threading decide a path out of
    // the first: it used to copy the first loop's LATCH for that path, leaving it two back edges
    // ("no counted affine IV"), and to start the second mask from phi(0, 0) ("the mask does
    // not start at 0"). Both loops then stayed scalar. A latch copy is declined now, as LLVM's
    // jump threading declines one, and a phi of zeros is a zero start.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        #noinline function two(u8* p, size_t m, u8 f, u8 l) -> size_t {
            size_t acc = 0;
            size_t i = 0;
            while (i + 16 + m <= 64) {
                size_t starts = 0;
                for 0..16 : k { if (p[i + k] == f) { starts |= size_t(1) << k; } }
                size_t ends = 0;
                for 0..16 : k { if (p[i + k + m - 1] == l) { ends |= size_t(1) << k; } }
                acc += starts & ends;
                i += 16;
            }
            return acc;
        }
        #noinline function ref(u8* p, size_t m, u8 f, u8 l, size_t w) -> size_t {
            size_t acc = 0;
            size_t i = 0;
            while (i + 16 + m <= 64) {
                size_t mask = 0;
                for 0..w : k { if (p[i + k] == f && p[i + k + m - 1] == l) { mask |= size_t(1) << k; } }
                acc += mask;
                i += 16;
            }
            return acc;
        }
    )" + pairScanMain("two", "ref(p, 5, u8(f), u8(l), 16)");
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string body = functionAsm(dump, "two@");
    REQUIRE(!body.empty());
    UNSCOPED_INFO(body);
    CHECK(countOf(body, "vpmovmskb") == 2);
}

TEST_CASE("Vector values: a short-circuit load stays scalar, a load on every k is widened",
          "[vector][codegen][jit]") {
    // `a[k] == x && b[k] == y` reads b[k] only where a[k] matched; the vector form
    // would read all 32 bytes of b, and a byte the source never reads may be the
    // first one of an unmapped page. gcc's if-conversion makes a conditional load
    // unconditional only when the same reference is read unconditionally
    // (ifcvt_memrefs_wont_trap), so the idiom keeps that loop. Reading both bytes
    // first states that every k reads both, and that loop becomes the idiom.
    if (legacyAllocator()) { SUCCEED("vector values are the SSA allocator's (legacy refuses them)"); return; }
    const std::string src = R"(
        import std;
        #noinline function sc(u8* p, size_t m, u8 f, u8 l) -> size_t {
            size_t mask = 0;
            for 0..32 : k { if (p[k] == f && p[k + m - 1] == l) { mask |= size_t(1) << k; } }
            return mask;
        }
        #noinline function both(u8* p, size_t m, u8 f, u8 l) -> size_t {
            size_t mask = 0;
            for 0..32 : k {
                u8 a = p[k];
                u8 z = p[k + m - 1];
                if (a == f && z == l) { mask |= size_t(1) << k; }
            }
            return mask;
        }
    )" + pairScanMain("sc", "both(p, 5, u8(f), u8(l))");
    const std::string dump = asmOfZeroExit(src);
    if (g_testOptLevel != OptLevel::O2) return;   // the idiom is -O2's
    const std::string scBody = functionAsm(dump, "sc@");
    const std::string bothBody = functionAsm(dump, "both@");
    REQUIRE(!scBody.empty());
    REQUIRE(!bothBody.empty());
    UNSCOPED_INFO(scBody);
    UNSCOPED_INFO(bothBody);
    CHECK(countOf(scBody, "vpcmpeqb") == 0);
    CHECK(countOf(bothBody, "vpmovmskb") == 1);
}
