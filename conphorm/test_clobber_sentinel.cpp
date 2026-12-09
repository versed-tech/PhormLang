// A function's published clobber mask, checked at run time: an encoder-built caller loads a
// distinct value into every caller-saved GPR and XMM register the mask leaves out (the argument
// registers hold the arguments), calls the function's native code, and stores the registers
// back. Each one must come back unchanged: callers keep live values there across the call
// (ipa-clobber). One function per way code the IR does not show can write a register: a large
// frame's stack probe, the emit-time lowering of MEM_COPY / MEM_ZERO (the inline VEX.128 tier:
// a larger aggregate is a memcpy / memset call) / MEM_FILL, an #asm block
// writing its in() register, a tail jump, a call (through the dispatch table under
// no-direct-call), whose callee's mask a caller's mask takes in place of the ABI's set, and an
// actor's preemption check taking its cold path.

#include <inphorm/encode_dispatch.h>
#include <inphorm/ir_ops.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <platphorm/jit_debug.h>                // jit_disabled
#include <platphorm/tls_runtime.h>              // the preemption budget slot

#include <transphorm/interpreter.h>
#include <transphorm/ir_core.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>             // kIpaClobber
#include <transphorm/phorm_runtime.h>
#include <transphorm/program_image.h>

#include <conphorm/catch.hpp>
#include <conphorm/clobber_mask_sources.h>
#include <conphorm/exec_buf.h>
#include <conphorm/tools.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

struct ClobberSentinelFrame {
    int64_t gprIn[16];
    int64_t gprOut[16];
    alignas(16) uint8_t xmmIn[16][16];
    alignas(16) uint8_t xmmOut[16][16];
    const void* fn;
};

// The caller, as a C function of one argument (ClobberSentinelFrame*): every caller-saved GPR
// and XMM register from `gprIn` / `xmmIn`, the call through R10 (in every mask: the dispatch
// scratch), then every one of them to `gprOut` / `xmmOut`.
std::vector<uint8_t> clobberSentinelCaller() {
    const VReg rbx = physGpr(x64::RBX);
    const VReg rsp = physGpr(x64::RSP);
    const VReg r10 = physGpr(x64::R10);
    const PhysRegSet gprs = x64::kCallerSavedRegs.onlyFile(RegCls::Gpr);
    const PhysRegSet xmms = x64::kCallerSavedRegs.onlyFile(RegCls::Vec);
    MachBuffer mb;
    emit_synth(Op::PUSH_R, rbx, NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::MOV_RR, rbx, physGpr(x64::PARAM_REG[0]), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::SUB_RI, rsp, NO_REG, NO_REG, 32, 0, 8, mb);   // the shadow space; aligned
    xmms.forEach([&](VReg x) {
        if (hwIndex(x) >= 16) return;
        emit_synth(Op::MOVDQU_RM, x, rbx, NO_REG, 0,
                   static_cast<int64_t>(offsetof(ClobberSentinelFrame, xmmIn) + 16 * hwIndex(x)), 16, mb);
    });
    gprs.forEach([&](VReg r) {
        emit_synth(Op::MOV_RM, r, rbx, NO_REG, 0,
                   static_cast<int64_t>(offsetof(ClobberSentinelFrame, gprIn) + 8 * hwIndex(r)), 8, mb);
    });
    emit_synth(Op::MOV_RM, r10, rbx, NO_REG, 0, offsetof(ClobberSentinelFrame, fn), 8, mb);
    emit_synth(Op::CALL_R, r10, NO_REG, NO_REG, 0, 0, 8, mb);
    gprs.forEach([&](VReg r) {
        emit_synth(Op::MOV_MR, rbx, r, NO_REG, 0,
                   static_cast<int64_t>(offsetof(ClobberSentinelFrame, gprOut) + 8 * hwIndex(r)), 8, mb);
    });
    xmms.forEach([&](VReg x) {
        if (hwIndex(x) >= 16) return;
        emit_synth(Op::MOVDQU_MR, rbx, x, NO_REG, 0,
                   static_cast<int64_t>(offsetof(ClobberSentinelFrame, xmmOut) + 16 * hwIndex(x)), 16, mb);
    });
    emit_synth(Op::ADD_RI, rsp, NO_REG, NO_REG, 32, 0, 8, mb);
    emit_synth(Op::POP_R, rbx, NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
    mb.finalize();
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}

bool clobberSentinelHasOp(const Function& fn, Op op) {
    for (const auto& blk : fn.blocks)
        for (const auto& in : blk->instructions)
            if (in.op == op) return true;
    return false;
}

// Calls `fn`'s native code with `arg` as its first int argument (the others are sentinels too)
// and every caller-saved register holding a sentinel, checks the result, and returns the
// registers outside `mask` that came back changed.
PhysRegSet clobberSentinelChanged(const Function& fn, const PhysRegSet& mask, int64_t arg,
                                  int64_t expected) {
    REQUIRE(fn.nativeCode != nullptr);
    ExecBuf caller(clobberSentinelCaller());
    ClobberSentinelFrame f{};
    for (int r = 0; r < 16; ++r) f.gprIn[r] = static_cast<int64_t>(0x5E5E000000000000ull) + 0x1111 * r;
    for (int x = 0; x < 16; ++x)
        for (int b = 0; b < 16; ++b) f.xmmIn[x][b] = static_cast<uint8_t>(0xA0 + x * 3 + b);
    f.gprIn[x64::PARAM_REG[0]] = arg;
    f.fn = fn.nativeCode;
    reinterpret_cast<void (*)(ClobberSentinelFrame*)>(caller.mem)(&f);
    CHECK(static_cast<int32_t>(f.gprOut[x64::RAX]) == expected);
    PhysRegSet changed;
    x64::kCallerSavedRegs.onlyFile(RegCls::Gpr).forEach([&](VReg r) {
        if (!mask.contains(r) && f.gprOut[hwIndex(r)] != f.gprIn[hwIndex(r)]) changed.add(r);
    });
    x64::kCallerSavedRegs.onlyFile(RegCls::Vec).forEach([&](VReg x) {
        if (hwIndex(x) < 16 && !mask.contains(x) &&
            std::memcmp(f.xmmOut[hwIndex(x)], f.xmmIn[hwIndex(x)], 16) != 0)
            changed.add(x);
    });
    return changed;
}

void requireClobberMaskHolds(const Function& fn, int64_t arg, int64_t expected) {
    INFO("function " << fn.name.c_str() << " mask gpr=0x" << std::hex
         << fn.clobberMask.fileMask(RegCls::Gpr) << " xmm=0x" << fn.clobberMask.fileMask(RegCls::Vec));
    REQUIRE(fn.clobberMaskComputed);
    const PhysRegSet changed = clobberSentinelChanged(fn, fn.clobberMask, arg, expected);
    INFO("changed outside the mask: gpr=0x" << std::hex << changed.fileMask(RegCls::Gpr)
         << " xmm=0x" << changed.fileMask(RegCls::Vec));
    CHECK(changed.empty());
}

TEST_CASE("Clobber masks hold at run time: what the emitter adds is counted",
          "[ipa-clobber][clobber-sentinel][exec]") {
    if (!kIpaClobber.asBool() || jit_disabled()) return;   // no masks / no native code
    Runtime rt;
    const std::string src = std::string(kClobberSrcLargeFrame) + kClobberSrcAsmIn + R"(
        struct SentinelBig { int<48> v; }
        #noinline function leaf(int a, int b) -> int { return a * b + 1; }
        #noinline function mid(int a) -> int { return leaf(a, a + 2) + 3; }
        #noinline function fwd(int a) -> int { return leaf(a, 5); }
        #noinline function copied(int n) -> int {
            SentinelBig a;
            a.v[3] = n;
            SentinelBig b = a;
            b.v[4] = n + 1;
            return b.v[3] + b.v[4] + a.v[5];
        }
        #noinline function filled(int n) -> int {
            u8<4096> buf;
            for 0..4096 : i { buf[i] = u8(7); }
            return int(buf[n]) + int(buf[4095]);
        }
        function main() -> int {
            return mid(4) + fwd(2) + big(1) + copied(2) + filled(3) + counted(5) > 0 ? 0 : 1;
        }
    )";
    IR* ir = generateTestIR(rt, src.c_str());
    runTestPipeline(rt, ir);
    const char* names[] = {"leaf", "mid", "fwd", "big", "copied", "filled", "counted"};
    for (const char* n : names) REQUIRE(findFunctionByName(ir, n));
    // Which forms this configuration produced, for the record: the lowered ops are tier-,
    // level- and flag-dependent, and a case whose form is absent still checks its mask.
    Function* fwd = findFunctionByName(ir, "fwd");
    Function* copied = findFunctionByName(ir, "copied");
    Function* filled = findFunctionByName(ir, "filled");
    INFO("fwd tail-jumps: " << clobberSentinelHasOp(*fwd, OpRegistry::TAIL_JMP)
         << ", copied has MEM_COPY: " << clobberSentinelHasOp(*copied, OpRegistry::MEM_COPY)
         << " MEM_ZERO: " << clobberSentinelHasOp(*copied, OpRegistry::MEM_ZERO)
         << ", filled has MEM_FILL: " << clobberSentinelHasOp(*filled, OpRegistry::MEM_FILL));

    ProgramImage image;
    Interpreter interp(*ir, image);
    interp.jitCompileAll(false);

    int64_t bigSum = 0;
    for (int i = 0; i < 8192; ++i) bigSum += static_cast<uint8_t>(i + 1);
    SECTION("leaf") { requireClobberMaskHolds(*findFunctionByName(ir, "leaf"), 0, 1); }   // 0 * b + 1
    SECTION("a call: the callee's mask") { requireClobberMaskHolds(*findFunctionByName(ir, "mid"), 4, 28); }
    SECTION("a tail call") { requireClobberMaskHolds(*fwd, 2, 11); }
    SECTION("a large frame's stack probe") {
        requireClobberMaskHolds(*findFunctionByName(ir, "big"), 1, bigSum);
    }
    SECTION("control: a mask missing the probe's R11 is caught") {
        // The miscompile that started this (dd's cbrt): the probe writes R11 behind the IR.
        const Function& big = *findFunctionByName(ir, "big");
        PhysRegSet narrowed = big.clobberMask;
        narrowed.remove(physGpr(x64::R11));
        CHECK(clobberSentinelChanged(big, narrowed, 1, bigSum).contains(physGpr(x64::R11)));
    }
    SECTION("MEM_COPY / MEM_ZERO") { requireClobberMaskHolds(*copied, 2, 5); }
    SECTION("MEM_FILL") { requireClobberMaskHolds(*filled, 3, 14); }
    SECTION("an #asm block writing its in() register") {
        requireClobberMaskHolds(*findFunctionByName(ir, "counted"), 5, 5);
    }
}

// A function only actor code calls is charged in place (shared with other code it gets a charging
// twin, `<fn>$actor`): its loops' preemption checks charge the worker's budget slot. When the
// budget is spent the check's cold block saves RAX, R10, R11 and
// RCX, calls the runtime through the register-preserving thunk and restores them: none of that is
// in the IR, and PREEMPT_CHECK declares no clobbers. On a thread running no actor the runtime
// only re-arms the budget, so a test thread drives the cold path by zeroing its own slot.
TEST_CASE("Clobber masks hold at run time: an actor's preemption check on its cold path",
          "[ipa-clobber][clobber-sentinel][exec][actors]") {
    if (!kIpaClobber.asBool() || jit_disabled()) return;   // no masks / no native code
    if (!kSsaRegalloc.asBool()) return;                   // charging twins are SSA-pipeline-only
    Runtime rt;
    IR* ir = generateTestIR(rt, R"(
        #noinline function sum_to(int n) -> int {
            int s = 0;
            for 0..n : i { s += i; }
            return s;
        }
        int g_r = 0;
        actor touch() receives int { int n = receive(); g_r = sum_to(n); }
        function main() -> int {
            actor<touch>* a = spawn(touch);
            send(a, 10);
            while (alive(a)) { }
            return g_r == 45 ? 0 : 1;
        }
    )");
    runTestPipeline(rt, ir);
    Function* charging = findFunctionByName(ir, "sum_to");
    REQUIRE(charging);
    REQUIRE(clobberSentinelHasOp(*charging, OpRegistry::PREEMPT_CHECK));   // not vacuous: it charges

    ProgramImage image;
    Interpreter interp(*ir, image);
    interp.jitCompileAll(false);

    phorm_preempt_slots_reserve();
    phorm_preempt_slot_write(PHORM_PREEMPT_BUDGET, 0);   // the first check takes the cold path
    requireClobberMaskHolds(*charging, 100, 4950);
    // The cold path ran: it re-armed the budget, which the checks alone only drive below zero.
    CHECK(phorm_preempt_slot_read(PHORM_PREEMPT_BUDGET) > 0);
}
