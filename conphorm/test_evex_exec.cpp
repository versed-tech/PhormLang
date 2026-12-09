// EVEX code executed: a stub built by the encoder's EVEX rows --
// zmm loads, a disp8*N memory operand, a broadcast, an FMA, a store, registers above 15 --
// run on the CPU and its result checked. It needs AVX-512: on a CPU without it the case
// passes with a warning; run it under Intel SDE to execute it there:
//   sde -spr -- conphorm.exe "[evex_exec]"
// (SDE's emulated CPU answers CPUID as AVX-512, so hostCpu() reads v4.)

#include <inphorm/encode_dispatch.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/x64_regs.h>

#include <platphorm/cpu_features.h>

#include <conphorm/catch.hpp>
#include <conphorm/exec_buf.h>

#include <cstdint>
#include <vector>

// `op` at `size` bytes with its operands, emitted through the whole dispatcher.
void evexExecEmit(MachBuffer& mb, Op op, uint8_t size, VReg rd, VReg rs1, VReg rs2, int32_t disp) {
    EncoderInstruction in;
    in.op = op;
    in.rd = rd;
    in.rs1 = rs1;
    in.rs2 = rs2;
    in.rs3 = NO_REG;
    in.size = size;
    in.disp = disp;
    REQUIRE(emit_instr(in, mb));
}

TEST_CASE("EVEX: an encoder-built zmm stub runs and computes", "[evex_exec][evex]") {
    if (hostCpu().level < 4) {
        WARN("this CPU has no AVX-512 (x86-64-v" << hostCpu().level
             << "): run `sde -spr -- conphorm.exe \"[evex_exec]\"` to execute the stub");
        return;
    }
    // void stub(const double* in, double* out): out[i] = in[i] + in[8 + i] + in[16]^2, i < 8.
    const VReg in = physGpr(x64::PARAM_REG[0]);
    const VReg out = physGpr(x64::PARAM_REG[1]);
    const VReg acc = physVec(17);
    const VReg c = physVec(30);
    MachBuffer mb;
    evexExecEmit(mb, Op::VMOVUPD_RM, 64, acc, in, NO_REG, 0);          // acc = in[0..7]
    evexExecEmit(mb, Op::VADDPD_RM_MEM, 64, acc, acc, in, 64);        // acc += in[8..15]: disp8 1
    evexExecEmit(mb, Op::VBROADCASTSD_RM, 64, c, in, NO_REG, 128);   // c = in[16] x 8: disp8 16
    evexExecEmit(mb, Op::VFMADD231PD_RR, 64, acc, c, c, 0);           // acc += c * c
    evexExecEmit(mb, Op::VMOVUPD_MR, 64, out, acc, NO_REG, 0);        // out[0..7] = acc
    evexExecEmit(mb, Op::VZEROUPPER, 0, NO_REG, NO_REG, NO_REG, 0);
    evexExecEmit(mb, Op::X86_RET, 8, NO_REG, NO_REG, NO_REG, 0);
    ExecBuf stub(std::vector<uint8_t>(mb.data(), mb.data() + mb.size()));

    double src[17];
    for (int i = 0; i < 8; ++i) {
        src[i] = i;
        src[8 + i] = 10.0 * i;
    }
    src[16] = 3.0;
    double dst[8] = {};
    reinterpret_cast<void (*)(const double*, double*)>(stub.mem)(src, dst);
    for (int i = 0; i < 8; ++i) {
        INFO("lane " << i);
        CHECK(dst[i] == 11.0 * i + 9.0);
    }
}
