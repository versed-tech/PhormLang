// Scalar replacement of frame locals (Ssa::Sra).
//
// SRA decides every candidate partition against one MemorySSA and promotes the legal ones
// together, then SSA-renames all of them in one walk. Promoting one per round, with every
// analysis rebuilt after each, makes the pass promotions x function size (measured: 52.6 s
// of a 73.6 s compile of string_selftest's `main` under the inline flags).
//
// The shape below puts several partitions in one function, two of them defined only by
// their object's zero-initialisation -- so one MEM_ZERO gets a zero def inserted after it
// for each scalar it covers, at the same index -- and two stored on both arms of a branch,
// so the one rename has to fill a phi for each of them at the merge.

#include <inphorm/x64_regs.h>          // isVirtualReg

#include <transphorm/ir_core.h>        // IR, Function::typeOf
#include <transphorm/ir_operand_shape.h>
#include <transphorm/op_registry.h>    // renderInstr
#include <transphorm/phorm_runtime.h>

#include <transphorm/cfg/cfg.h>

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>

#include <memory>
#include <string>

static const char* kTwoPoints = R"(
    struct Pt { i64 x; i64 y; }
    function f(i64 a, i64 b, bool c) -> i64 {
        Pt p;
        Pt q;
        if (c) { p.x = a; q.y = b; } else { p.x = b; q.y = a; }
        return p.x * 1000 + p.y * 100 + q.x * 10 + q.y;
    }
    function main() -> int {
        if (f(7, 3, true) != 7003) { return 1; }
        if (f(7, 3, false) != 3007) { return 2; }
        if (f(-2, 9, true) != -1991) { return 3; }
        return 0;
    }
)";

// The claim is on the IR the batch hands on, checked by the verifier after every pass: all
// of a round's scalars are renamed in one walk, so a scalar the walk missed keeps one name
// for several defs, which the strict-SSA check reports at Ssa::Sra. The value is not the
// oracle here: later passes (store-to-load, DSE) would reach the same answer without SRA.
TEST_CASE("SRA: a round's promotions leave valid SSA", "[cfg][sra]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, kTwoPoints, "f");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

TEST_CASE("SRA Exec: promoted partitions keep their values", "[cfg][sra][exec]") {
    Runtime rt;
    auto result = rt.run(kTwoPoints, g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// The qword split follows a loaded value through register copies -- of VIRTUAL registers, which
// are SSA and cannot cycle. A 16-byte struct returned two ways leaves through RAX:RDX on SysV
// (`mov rax, v`), and RAX is no SSA value: its readers include the other arm's `mov v', rax` after
// a call, whose copies reach `mov rax, ...` again. Followed, that is a cycle the split's worklist
// grows without bound: a Linux program importing webserver runs out of memory at -O2 in
// webserver.get_param. Win64 returns the struct through a hidden pointer, so there it never has
// the shape; the Linux gate runs this test where it does.
TEST_CASE("SRA Exec: a struct returned in two registers does not loop the qword split", "[cfg][sra][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import string;
        #noinline function lookup(string_view key, string_view* out) -> bool {
            if (len(key) > 3) { *out = key; return true; }
            return false;
        }
        #noinline function get(string_view key) -> string_view {
            string_view v;
            if (lookup(key, &v)) { return v; }
            return string_view("");
        }
        function main() -> int {
            return len(get(string_view("abcd"))) == 4 && len(get(string_view("ab"))) == 0 ? 0 : 1;
        }
    )", OptLevel::O2);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// A split copy moves each partition at its own width. A qword move per partition is wrong for
// a dword partition: umap's insert copies a u32 key into a 4-byte local through memory, a
// split storing 8 bytes there makes _um_grow fault (the Unicode tables' check, a umap<u32,
// u32>). Every key read back.
TEST_CASE("SRA Exec: a dword partition's split copy moves 4 bytes", "[cfg][sra][exec]") {
    Runtime rt;
    auto result = rt.run(R"(
        import umap;
        function main() -> int {
            umap<u32, u32> m;
            for 0..5000 : i { set(m, u32(i * 7 + 1), u32(i)); }
            int bad = 0;
            for 0..5000 : i {
                if (!contains(m, u32(i * 7 + 1)) || *get(m, u32(i * 7 + 1)) != u32(i)) bad += 1;
            }
            return bad;
        }
    )", g_testOptLevel);
    REQUIRE(result.has_value());
    REQUIRE(result.value() == 0);
}

// An op fixes its operands' register file wherever its shape does: an integer move rewritten
// to an FP one is an FP move with nothing else to set. SRA's split copy rewrites a copied MOV_MR
// to MOVSS_MR, and a clobber verifier that missed it would see `movss [rsp + 880], xmm9` as a use
// of r9 (floating_point_selftest and structs_selftest under PHORM_VERIFY). An op that leaves the
// class to the instruction (COPY) reads its registers' file.
TEST_CASE("Instruction: an FP move's class comes from its op, not a flag", "[cfg][sra]") {
    Instruction st = Instr::mov_mr(physGpr(x64::RCX), 8, physVec(x64::XMM2));
    st.op = Op::MOVSS_MR;
    CHECK(st.isRsFP());
    CHECK_FALSE(st.isRdFP());   // rd is the base
    Instruction ld = Instr::mov_rm(physVec(x64::XMM2),physGpr(x64::RCX), 8);
    ld.op = Op::MOVSD_RM;
    CHECK(ld.isRdFP());
    CHECK_FALSE(ld.isRsFP());   // rs1 is the base
    CHECK_FALSE(Instr::copy(physGpr(x64::RAX), physGpr(x64::RCX)).isRdFP());
    CHECK(Instr::copy(physVec(x64::XMM0), physVec(x64::XMM1)).isRdFP());
}

// SRA's split copy of a struct of floats, under the verifier.
TEST_CASE("SRA: a split copy of FP parts verifies", "[cfg][sra]") {
    Runtime rt;
    auto cfg = buildCFGForFunction(rt, R"(
        import array;
        struct Vector2 { float x; float y; };
        struct Shape   { Vector2 pos; Vector2 vel; };
        operator + (Vector2 a, Vector2 b) -> Vector2 { return Vector2{a.x + b.x, a.y + b.y}; }
        #noinline function f() -> int {
            int r = 0;
            Vector2 op = Vector2{100.0f, 100.0f} + Vector2{3.0f, 2.0f};
            r += int(op.x + op.y);
            Shape[] shapes = [Shape{Vector2{100.0f, 100.0f}, Vector2{3.0f, 2.0f}}];
            for shapes: s { s.pos.x = s.pos.x + s.vel.x; s.pos.y = s.pos.y + s.vel.y; }
            r += int(shapes[0].pos.x + shapes[0].pos.y);
            return r;
        }
        function main() -> int { return f() - 410; }
    )", "f");
    REQUIRE(cfg);
    requirePipelineVerifies(rt, *cfg, OptLevel::O2);
}

// A global initializer's FP values are XMM-class, as any function's are. __phorm_init (and
// __phorm_fini, the entry / exit hooks, __phorm_thaw) are finished by hand and must get
// IRGen's XMM set too: colouring every FP value in the GPR walk is right only while nothing
// else in the function is XMM-class. SRA's split of `T`'s initializer mints XMM-class parts,
// the two walks would share no interference, and at -O2 `T[0]` (0.0) would read the sign mask
// built for `-A`. Structural at every level; the values at the levels that ran SRA.
TEST_CASE("IRGen: a global initializer's FP values are XMM-class", "[cfg][sra][exec]") {
    const char* src = R"(
        import memory;
        const double A = 1.0 / 0.0;
        const double B = A - A;
        const double<6> T = [0.0, -A, -0.0, B, 2.5, A];
        function main() -> int {
            int bad = 0;
            if (bit_cast<u64>(T[0]) != u64(0)) bad += 1;
            if (T[1] != -A) bad += 2;
            if (bit_cast<u64>(T[2]) != u64(0x8000000000000000)) bad += 4;
            if (T[3] == T[3]) bad += 8;
            if (T[4] != 2.5) bad += 16;
            if (T[5] != A) bad += 32;
            return bad;
        }
    )";
    {
        Runtime rt;
        auto r = rt.run(src, g_testOptLevel);
        REQUIRE(r.has_value());
        CHECK(*r == 0);
    }
    Runtime rt;
    IR* ir = generateTestIR(rt, src);
    REQUIRE(ir);
    REQUIRE(ir->initFunction);
    size_t fpDefs = 0;
    for (auto& b : ir->initFunction->blocks)
        for (const Instruction& in : b->instructions) {
            const opshape::Slot rd = opshape::operandShape(in.op).rd;
            if (!rd.isDef() || rd.cls != opshape::Cls::Xmm || !x64::isVirtualReg(in.rd)) continue;
            ++fpDefs;
            INFO(renderInstr(in));
            CHECK(ir->initFunction->typeOf(in.rd).xmm);
        }
    CHECK(fpDefs > 0);
}

// A local wider than 255 bytes promotes like a narrower one. With MemoryLocation's size a byte,
// a double<32> accumulator's 256-byte zeroing would become an imprecise location of size 0, SRA
// could not show it covered any lane ("a may-aliasing access"), and all 32 lanes would stay in
// memory: a scalar load, FMA and store per lane per iteration, where double<16> is four ymm
// accumulators. The listing must hold the sum in registers: no lane stored back in the loop.
TEST_CASE("SRA: a 256-byte accumulator buffer promotes", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA and SLP run at -O2
    const std::string src = laneDotSource("dot32", "double", 32, "", LaneExit::Tree) + R"(
        function main() -> int {
            double<100> x;
            double<100> y;
            for 0..100 : i {
                x[i] = double(i);
                y[i] = 2.0;
            }
            return dot32(100, &x[0], &y[0]) == 9900.0 ? 0 : 1;
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "dot32@");
    INFO(fn);
    REQUIRE(!fn.empty());
    // The 32 sums' vectors at the target width (eight ymm, four zmm), fused or not.
    const std::string vr = targetVecReg();
    CHECK(countOf(fn, ("vfmadd231pd " + vr).c_str()) + countOf(fn, ("vaddpd " + vr).c_str()) >=
          static_cast<size_t>(32 / targetLanes(8)));
    CHECK(countOf(fn, "movsd [") == 0);
}

// An inlined callee's by-value struct parameter is a MEM_COPY into a local the callee reads a
// field or two of. Splitting the copy only when at most 16 of its bytes are unnamed treats the
// rest as padding to move; but a destination whose every other access is an exact one has no
// reader for those bytes, so they are dead and the split moves the named fields alone.
// Otherwise a 40-byte operator read one field at a time keeps every copy, four 40-byte copies
// a call.
TEST_CASE("SRA: a by-value struct an inlined callee reads one field of leaves no copy", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA runs at -O2
    const std::string src = R"(
        struct Five { i64 a; i64 b; i64 c; i64 d; i64 e; }
        function second(const Five f, i64 i) -> i64 { return f.b + i; }
        function third(const Five f, i64 i) -> i64 { return f.c * i; }
        #noinline function walk(Five f, i64 n) -> i64 {
            i64 s = 0;
            for 0..n : i { s += second(f, i) + third(f, i); }
            return s;
        }
        // The copy into `on`'s parameter is read whole by the copy into `third`'s: the field
        // `third` reads is no access of `on`'s, and must still be carried.
        function on(const Five f, i64 i) -> i64 { return f.b + third(f, i); }
        #noinline function chain(Five f, i64 n) -> i64 {
            i64 s = 0;
            for 0..n : i { s += on(f, i); }
            return s;
        }
        function main() -> int {
            Five f;
            f.a = 1;
            f.b = 2;
            f.c = 3;
            f.d = 4;
            f.e = 5;
            // over i < 10: walk sums (2 + i) + 3 i, chain sums 2 + 3 i
            return int(walk(f, 10) - 200) + int(chain(f, 10) - 155);
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "walk@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "vmovdqu") == 0);
}

// A pointer selected among by-value parameters reaches those parameters, not the function's
// other locals. `m` is one of three parameters' addresses (robots' convexProjectOriginPlane
// picks the vertex nearest the origin this way); the inlined `dot(n, *m)` copies through it.
// pointerMayReachSlot answered yes for ANY pointer derived from a slot, so that one copy
// "may touch" every vec3 temporary, none partitioned, and the function kept them all in a
// 1.1 KB frame (501 instructions where 195 do; the step 12.1 us against 10.6).
TEST_CASE("SRA: a pointer selected among by-value parameters leaves the temporaries promoted", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA runs at -O2
    const std::string src = R"(
        struct V3 { double x; double y; double z; }
        function sub(const V3 a, const V3 b) -> V3 { V3 r; r.x = a.x - b.x; r.y = a.y - b.y; r.z = a.z - b.z; return r; }
        function cross(const V3 a, const V3 b) -> V3 {
            V3 r;
            r.x = a.y * b.z - a.z * b.y;
            r.y = a.z * b.x - a.x * b.z;
            r.z = a.x * b.y - a.y * b.x;
            return r;
        }
        function dot(const V3 a, const V3 b) -> double { return a.x * b.x + a.y * b.y + a.z * b.z; }
        #noinline function plane(V3* res, const V3 v1, const V3 v2, const V3 v3) -> i64 {
            const V3 d21 = sub(v2, v1);
            const V3 d32 = sub(v3, v2);
            const double a = dot(v1, v1);
            const double b = dot(v2, v2);
            const double c = dot(v3, v3);
            const V3* m = (a <= b && a <= c) ? &v1 : (b <= c ? &v2 : &v3);
            const V3 n = cross(d32, d21);
            const double nm = dot(n, *m);
            const double nn = dot(n, n);
            if (nn == 0.0) { return 1; }
            res.x = n.x * (nm / nn);
            res.y = n.y * (nm / nn);
            res.z = n.z * (nm / nn);
            return 0;
        }
        function mk(double x, double y, double z) -> V3 { V3 r; r.x = x; r.y = y; r.z = z; return r; }
        function main() -> int {
            V3 r;
            // n = cross((-4, 2, 1.5), (3, -1, -2.5)) = (-3.5, -5.5, -2); m = v3 (|v3|^2 = 13 is
            // the least), dot(n, m) = -20.5, dot(n, n) = 46.5
            if (plane(&r, mk(1.0, 2.0, 3.0), mk(4.0, 1.0, 0.5), mk(0.0, 3.0, 2.0)) != 0) { return 1; }
            const double k = -20.5 / 46.5;
            if (r.x != -3.5 * k || r.y != -5.5 * k || r.z != -2.0 * k) { return 2; }
            return 0;
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "plane@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "qword [") == 0);   // no temporary moved through memory a qword at a time
}

// A buffer whose address reaches a phi still promotes. Summed in order after the loop, the
// unrolled exit reads the 64 lanes through one address that two predecessors computed, `v149 =
// phi(lea [s], lea [s])`; counting the phi as "address used as a value" would escape the
// buffer and leave all 64 lanes in memory. Every input of that phi is the buffer's address, so an
// access through it is an access to the buffer.
TEST_CASE("SRA: a buffer whose address reaches a phi promotes", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA and SLP run at -O2
    const std::string src =
        laneDotSource("dot64f", "float", 64, "", LaneExit::InOrder) + laneDotMain("dot64f", "float");
    const std::string fn = functionAsm(asmOfZeroExit(src), "dot64f@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(vectorProductsIn(fn, "ps") >= static_cast<size_t>(64 / targetLanes(4)));
    CHECK(countOf(fn, "movss [") == 0);   // no lane stored back
}

// A pointer walking one local buffer stays inside that buffer, as an index into it does, so the
// other locals still promote. Its address is a phi of the buffer's own (`q = phi(lea [w], q +
// 48)`): known to be `w`, with no known offset and no index. Given no extent for want of an
// index, its stores "may alias" every other local, and the four sums of each block stayed in
// memory (robots' Cholesky solve kernel at n = 64: 756 ns against 366 with `w[j]`).
TEST_CASE("SRA: a pointer walking one buffer leaves the other locals promoted", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA runs at -O2
    const std::string src = R"(
        #noinline function walked(const double* a, double* x, i64 n) -> double {
            double<64> w = noinit;
            double* q = &w[0];
            for (i64 i = 0; i < n; i += 4) {
                q[0] = a[i] * 2.0;
                q[1] = a[i + 1] * 3.0;
                q =@ q +@ 2;
                double<4> s;
                for (i64 k = 0; k < i; k += 4) {
                    for 0..4 : c { s[c] += a[k + i64(c)] * x[k + i64(c)]; }
                }
                x[i] += (s[0] + s[2]) + (s[1] + s[3]);
            }
            double t = 0.0;
            for (i64 i = n - 4; i >= 0; i -= 4) {
                q =@ q -@ 2;
                t = t * 0.5 + q[0] + q[1] * x[i];
            }
            return t;
        }
        function main() -> int {
            double<16> a;
            double<16> x;
            for 0..16 : i { a[i] = double(i + 1); x[i] = 1.0; }
            // x[4] = 1 + 1 + 2 + 3 + 4 = 11; x[8] = 1 + 1 + 2 + 3 + 4 + 5 * 11 + 6 + 7 + 8 = 87;
            // x[12] = 87 + 9 * 87 + 10 + 11 + 12 = 903; then t over i = 12, 8, 4, 0
            const double t = walked(&a[0], &x[0], 16);
            if (x[4] != 11.0 || x[8] != 87.0 || x[12] != 903.0) { return 1; }
            const double t12 = 26.0 + 42.0 * 903.0;
            const double t8 = t12 * 0.5 + 18.0 + 30.0 * 87.0;
            const double t4 = t8 * 0.5 + 10.0 + 18.0 * 11.0;
            return t == t4 * 0.5 + 2.0 + 6.0 * 1.0 ? 0 : 2;
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "walked@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "movupd [") == 0);   // no sum stored back
}

// The one-block case of code written for blocks of R rows: each loop over the block runs once.
// The outer ones hold an inner loop or return early, so the unroller's innermost-first rounds
// never took them, and the arrays they index stayed in memory.
TEST_CASE("SRA: arrays indexed by a loop that runs once promote, whatever the loop holds", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA runs at -O2
    const std::string src = R"(
        #noinline function solveBlocks(const double* a, double* x, i64 n) -> bool {
            for (i64 b = 0; b < n; b += 1) {
                double<1> diag;
                double<1> sum;
                for 0..1 : r {
                    const double d = a[b + i64(r)];
                    if (d <= 0.0) { return false; }
                    diag[r] = 1.0 / d;
                    for (i64 k = 0; k < b; k += 1) { sum[r] += a[k] * x[k]; }
                }
                for 0..1 : r { x[b + i64(r)] = (x[b + i64(r)] - sum[r]) * diag[r]; }
            }
            return true;
        }
        function main() -> int {
            double<4> a;
            double<4> x;
            a[0] = 1.0; a[1] = 2.0; a[2] = 4.0; a[3] = 8.0;
            for 0..4 : i { x[i] = 8.0; }
            // 8; (8 - 8) / 2 = 0; (8 - 8) / 4 = 0; (8 - 8) / 8 = 0
            if (!solveBlocks(&a[0], &x[0], 4)) { return 1; }
            if (x[0] != 8.0 || x[1] != 0.0 || x[2] != 0.0 || x[3] != 0.0) { return 2; }
            a[2] = -1.0;
            x[0] = 3.0; x[1] = 7.0; x[2] = 5.0;
            // stops at the third block: 3, (7 - 3) / 2 = 2, 5 untouched
            if (solveBlocks(&a[0], &x[0], 4)) { return 3; }
            return x[0] == 3.0 && x[1] == 2.0 && x[2] == 5.0 ? 0 : 4;
        }
    )";
    const std::string fn = functionAsm(asmOfZeroExit(src), "solveBlocks@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(countOf(fn, "[rsp") == countOf(fn, "lea rbp, [rsp"));   // a framed build's own frame setup
    CHECK(countOf(fn, "[rbp") == 0);
}

// A buffer the loop vectorizer widened is written as whole vectors and read back one lane at a
// time by the in-order sum after the loop. 128 lanes are past the early full unroll, so the k
// loop reaches SRA as vector stores, not the scalars dot64f's does; an element load inside a
// vector partition then "may alias" it, and every lane stayed in memory: a vector load, FMA
// and store per vector per step, 2.4x dot64f's time at 512 bits. Promoted as LLVM's SROA does
// (vector promotion), the partition is one vector register and each lane read an extract.
// It needs the vector loop's constant trip (128 lanes, whole vectors) fully unrolled too: its
// end bound a constant, no masked tail and no entry check, or an indexed access remains.
TEST_CASE("SRA: a buffer written as vectors and read as lanes promotes", "[cfg][sra][exec]") {
    if (g_testOptLevel != OptLevel::O2) return;   // SRA and the loop vectorizer run at -O2
    const std::string src =
        laneDotSource("dot128f", "float", 128, "", LaneExit::InOrder) + laneDotMain("dot128f", "float");
    const std::string fn = functionAsm(asmOfZeroExit(src), "dot128f@");
    INFO(fn);
    REQUIRE(!fn.empty());
    CHECK(vectorProductsIn(fn, "ps") >= static_cast<size_t>(128 / targetLanes(4)));
    CHECK(countOf(fn, "movss [") == 0);    // no lane stored
    CHECK(countOf(fn, "vmovups [") == 0);  // no vector stored: the only stores were the buffer's
}
