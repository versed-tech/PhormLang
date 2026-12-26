// The interpreter's vector cases against the hardware: every op with an
// EVEX row whose destination is a vector register, and every op writing a mask register (a compare
// into k, the mask logic, KMOVQ), run once natively in an encoder-built stub and
// once through Interpreter::executeInstr, from the same registers and the same memory, at every
// width the encoder takes, with the low registers (VEX) and the high ones (EVEX). The destination's
// whole 64 bytes must agree, the zeroing above the width included, and an instruction the encoder
// refuses must be refused by the interpreter too. It needs AVX-512 (the stub moves whole zmms): on
// a CPU without it the case passes with a warning; run it under Intel SDE there:
//   sde -spr -- conphorm.exe "[vec_interp_native]"
// SDE 10.13.1 disagrees with real CPUs on one op: a VEX VPDPBUSD at 128 bits after a 512-bit load
// of its destination keeps bits 128..255 there. A Zen 5 running those bytes clears them, as the
// interpreter does, so under SDE its two forms (_RR and _RM_MEM) are reported and nothing is wrong.

#include <inphorm/enc_table.h>
#include <inphorm/encode_dispatch.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/ir_ops.h>
#include <inphorm/mach_buffer.h>
#include <inphorm/mem_access.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <platphorm/cpu_features.h>

#include <transphorm/execution_context.h>
#include <transphorm/interpreter.h>
#include <transphorm/ir_access.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/program_image.h>

#include <conphorm/catch.hpp>
#include <conphorm/exec_buf.h>
#include <conphorm/tools.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// The input block both runs read: the memory a memory operand points at (first, so the block's
// address is the base register's value), the four register slots' 64 bytes (rd, rs1, rs2, rs3),
// and two GPR values.
struct VecInterpNativeInput {
    alignas(64) uint8_t mem[128];
    uint8_t vec[4][64];
    int64_t gpr[2];
    uint64_t k[4];   // a mask slot's value, by slot (rd, rs1, rs2, rs3)
};

// Where each operand slot of the op lives, and what it is.
struct VecInterpNativeForm {
    opshape::OperandShape shape;
    MemBasePos basePos = MemBasePos::None;
};

// The op's operands as this test fills them, or false when the test cannot (a slot it has no
// source for: a VSIB index, a pool constant, an op whose destination is neither a vector register
// with an EVEX row nor a mask register).
bool vecInterpNativeForm(Op op, VecInterpNativeForm& f) {
    if (static_cast<size_t>(op) >= kEncTableSize) return false;
    const EncDesc& d = enc(op);
    if (d.kind == EncDesc::EncKind::NONE) return false;
    if (readsVectorPoolConst(op)) return false;
    const std::string name = opToString(op);
    if (name.size() > 3 && name.compare(name.size() - 3, 3, "_RC") == 0) return false;   // a pool constant
    f.shape = opshape::operandShape(op);
    if (!f.shape.rd.isDef()) return false;
    const opshape::Cls rd = opshape::fixedRdClass(op);
    if (!(rd == opshape::Cls::Xmm && d.evex_variants_per_cell != 0) && rd != opshape::Cls::Mask) return false;
    if (rd == opshape::Cls::Mask && memBasePos(op) == MemBasePos::Rs1) return false;   // KMOVQ's reload
    f.basePos = memBasePos(op);
    const opshape::Slot* index = f.basePos == MemBasePos::Rs2 ? &f.shape.rs3
                               : f.basePos == MemBasePos::None ? nullptr : &f.shape.rs2;
    if (index && index->present() && index->cls == opshape::Cls::Xmm) return false;   // VSIB
    for (const opshape::Slot* s : {&f.shape.rs1, &f.shape.rs2, &f.shape.rs3})
        if (s->present() && s->cls == opshape::Cls::Dynamic) return false;
    return true;
}

// The instruction for `op` at `size`, its vector slots numbered from `firstVec` (1 or 17), its
// GPR value slots RAX and R10, a memory base R11 and no index.
EncoderInstruction vecInterpNativeInstr(Op op, const VecInterpNativeForm& f, uint8_t size, int firstVec, int64_t imm) {
    EncoderInstruction in;
    in.op = op;
    in.size = size;
    in.imm = f.shape.imm ? imm : 0;
    in.disp = 0;
    // A mask destination is k1 (the write mask's register: the masked case never has one), a mask
    // source k2 / k3 / k4 by its slot.
    in.rd = f.shape.rd.cls == opshape::Cls::Mask ? physMask(1) : physVec(firstVec);
    const opshape::Slot* slots[3] = {&f.shape.rs1, &f.shape.rs2, &f.shape.rs3};
    VReg* regs[3] = {&in.rs1, &in.rs2, &in.rs3};
    const int gprs[2] = {x64::RAX, x64::R10};
    int nextGpr = 0;
    for (int k = 0; k < 3; ++k) {
        const opshape::Slot& s = *slots[k];
        *regs[k] = NO_REG;
        if (!s.present()) continue;
        if (s.role == opshape::Role::Present) { *regs[k] = in.rd; continue; }
        if (s.cls == opshape::Cls::Xmm) { *regs[k] = physVec(firstVec + 1 + k); continue; }
        if (s.cls == opshape::Cls::Mask) { *regs[k] = physMask(2 + k); continue; }
        *regs[k] = physGpr(gprs[nextGpr++ % 2]);
    }
    if (f.basePos != MemBasePos::None) {
        VReg* base  = f.basePos == MemBasePos::Rs1 ? &in.rs1 : f.basePos == MemBasePos::Rs2 ? &in.rs2 : &in.rd;
        VReg* index = f.basePos == MemBasePos::Rs2 ? &in.rs3 : &in.rs2;
        *base = physGpr(x64::R11);
        *index = NO_REG;
    }
    return in;
}

// The native run: load every register the instruction reads (and rd) from `input`, and k1 from
// `k1`, run it, store rd's 64 bytes to `out` (a mask's 8, the rest zero). False when the encoder
// refuses the instruction.
bool vecInterpNativeRun(const EncoderInstruction& in, const VecInterpNativeInput& input, uint64_t k1,
                        uint8_t out[64], std::string& refusal) {
    const VReg pin = physGpr(x64::PARAM_REG[0]);
    const VReg pout = physGpr(x64::PARAM_REG[1]);
    MachBuffer mb;
    auto emit = [&](Op op, uint8_t size, VReg rd, VReg rs1, int32_t disp, int64_t imm) {
        EncoderInstruction e;
        e.op = op;
        e.size = size;
        e.rd = rd;
        e.rs1 = rs1;
        e.disp = disp;
        e.imm = imm;
        REQUIRE(emit_instr(e, mb));
    };
    const VReg slots[4] = {in.rd, in.rs1, in.rs2, in.rs3};
    for (int k = 0; k < 4; ++k) {
        const VReg r = slots[k];
        if (r == NO_REG) continue;
        if (r.cls == RegCls::Vec)
            emit(Op::VMOVUPD_RM, 64, r, pin, static_cast<int32_t>(offsetof(VecInterpNativeInput, vec) + 64 * k), 0);
        if (r.cls == RegCls::Mask)
            emit(Op::KMOVQ_KM, 8, r, pin, static_cast<int32_t>(offsetof(VecInterpNativeInput, k) + 8 * k), 0);
    }
    emit(Op::MOV_RM, 8, physGpr(x64::RAX), pin, static_cast<int32_t>(offsetof(VecInterpNativeInput, gpr)), 0);
    emit(Op::MOV_RM, 8, physGpr(x64::R10), pin, static_cast<int32_t>(offsetof(VecInterpNativeInput, gpr) + 8), 0);
    emit(Op::MOV_RR, 8, physGpr(x64::R11), pin, 0, 0);   // the memory operand's base: input.mem
    if (in.mask != NO_REG) {   // the write mask, through r9 (no operand of the instruction)
        emit(Op::MOV_RI, 8, physGpr(x64::R9), NO_REG, 0, static_cast<int64_t>(k1));
        emit(Op::KMOVQ_KR, 8, in.mask, physGpr(x64::R9), 0, 0);
    }
    try {
        if (!emit_instr(in, mb)) {
            refusal = "no encoding";
            return false;
        }
    } catch (const std::exception& e) {
        refusal = e.what();
        return false;
    }
    if (in.rd.cls == RegCls::Mask) {
        // The mask's 64 bits, then zeros: the interpreter's out is the same.
        emit(Op::VXORPS_ZERO_RR, 16, physVec(0), physVec(0), 0, 0);
        EncoderInstruction zero;
        zero.op = Op::VMOVUPD_MR;
        zero.size = 64;
        zero.rd = pout;
        zero.rs1 = physVec(0);
        REQUIRE(emit_instr(zero, mb));
        emit(Op::KMOVQ_MK, 8, pout, in.rd, 0, 0);
    } else {
        EncoderInstruction store;
        store.op = Op::VMOVUPD_MR;
        store.size = 64;
        store.rd = pout;
        store.rs1 = in.rd;
        REQUIRE(emit_instr(store, mb));
    }
    emit(Op::VZEROUPPER, 0, NO_REG, NO_REG, 0, 0);
    emit(Op::X86_RET, 8, NO_REG, NO_REG, 0, 0);
    ExecBuf stub(std::vector<uint8_t>(mb.data(), mb.data() + mb.size()));
    reinterpret_cast<void (*)(const VecInterpNativeInput*, uint8_t*)>(stub.mem)(&input, out);
    return true;
}

// The interpreter's run of the same instruction from the same input; false when it throws.
bool vecInterpRun(Interpreter& interp, const EncoderInstruction& in, const VecInterpNativeInput& input,
                  uint64_t k1, uint8_t out[64], std::string& refusal) {
    ExecutionContext& ctx = interp.getMainContext();
    ctx.cpu.clear();
    ctx.cpu.k[1] = k1;
    const VReg slots[4] = {in.rd, in.rs1, in.rs2, in.rs3};
    for (int k = 0; k < 4; ++k) {
        if (slots[k] != NO_REG && slots[k].cls == RegCls::Vec)
            std::memcpy(&ctx.cpu.vec[hwIndex(slots[k])], input.vec[k], 64);
        if (slots[k] != NO_REG && slots[k].cls == RegCls::Mask) ctx.cpu.k[hwIndex(slots[k])] = input.k[k];
    }
    ctx.cpu.gpr[x64::RAX] = input.gpr[0];
    ctx.cpu.gpr[x64::R10] = input.gpr[1];
    ctx.cpu.gpr[x64::R11] = reinterpret_cast<int64_t>(input.mem);
    Instruction instr = fromEncoder(in);
    try {
        interp.executeInstr(ctx, instr);
    } catch (const std::exception& e) {
        refusal = e.what();
        return false;
    }
    if (in.rd.cls == RegCls::Mask) {
        std::memset(out, 0, 64);
        std::memcpy(out, &ctx.cpu.k[hwIndex(in.rd)], 8);
    } else {
        std::memcpy(out, &ctx.cpu.vec[hwIndex(in.rd)], 64);
    }
    return true;
}

std::string vecInterpNativeHex(const uint8_t* b) {
    std::string s;
    char buf[4];
    for (int i = 0; i < 64; ++i) {
        std::snprintf(buf, sizeof(buf), "%02x", b[i]);
        s += buf;
        if (i % 16 == 15 && i != 63) s += ' ';
    }
    return s;
}

// The comparison's input: floats in [-100, 100] in every 4-byte chunk, finite as floats and as
// doubles (a double's high half is such a float, whose exponent is never all ones), so no NaN
// payload decides a lane. Half of rs2's qwords repeat rs1's, so the equality compares see both
// answers.
VecInterpNativeInput vecInterpNativeInput() {
    std::mt19937 rng(20261203);
    std::uniform_real_distribution<float> val(-100.0f, 100.0f);
    VecInterpNativeInput input{};
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 16; ++i) {
            const float v = val(rng);
            std::memcpy(input.vec[k] + 4 * i, &v, 4);
        }
    for (int q = 0; q < 8; q += 2) std::memcpy(input.vec[2] + 8 * q, input.vec[1] + 8 * q, 8);
    for (int i = 0; i < 32; ++i) {
        const float v = val(rng);
        std::memcpy(input.mem + 4 * i, &v, 4);
    }
    input.gpr[0] = 1234567;
    input.gpr[1] = -77;
    input.k[0] = 0x1357'9BDF'2468'ACE0;
    input.k[1] = 0xF0F0'0000'B5D3'A1C7;
    input.k[2] = 0x0F0F'FFFF'33CC'5A3C;
    input.k[3] = 0x8000'0000'0000'005A;
    return input;
}

// The tally of one comparison run.
struct VecInterpNativeTally {
    size_t compared = 0, refusedBoth = 0;
    std::vector<std::string> problems;
};

// `in` run natively and by the interpreter from `input` (k1 = `k1`), the outcome added to `t`;
// `what` names it in a disagreement.
void vecInterpNativeCompare(Interpreter& interp, const EncoderInstruction& in, const VecInterpNativeInput& input,
                            uint64_t k1, const std::string& what, VecInterpNativeTally& t) {
    uint8_t hw[64] = {}, sw[64] = {};
    std::string hwWhy, swWhy;
    const bool ranHw = vecInterpNativeRun(in, input, k1, hw, hwWhy);
    const bool ranSw = vecInterpRun(interp, in, input, k1, sw, swWhy);
    if (!ranHw && !ranSw) { ++t.refusedBoth; return; }
    if (ranHw != ranSw) {
        t.problems.push_back(what + ": " + (ranHw ? "the interpreter refused it: " + swWhy
                                                  : "the encoder refused it (" + hwWhy + ") and the interpreter ran it"));
        return;
    }
    ++t.compared;
    if (std::memcmp(hw, sw, 64) != 0)
        t.problems.push_back(what + ":\n  hardware    " + vecInterpNativeHex(hw) + "\n  interpreter " +
                             vecInterpNativeHex(sw));
}

// The verdict on a tally: no disagreement, and at least `atLeast` instructions compared.
void vecInterpNativeVerdict(const VecInterpNativeTally& t, size_t atLeast) {
    INFO(t.compared << " instructions compared, " << t.refusedBoth << " refused by both");
    std::string report;
    for (size_t i = 0; i < t.problems.size() && i < 60; ++i) report += t.problems[i] + "\n";
    INFO(t.problems.size() << " disagreements:\n" << report);
    CHECK(t.problems.empty());
    CHECK(t.compared > atLeast);
}

// Whether this CPU runs AVX-512; a warning naming how to run the comparison where it does not.
bool vecInterpNativeHost() {
    if (hostCpu().level >= 4) return true;
    WARN("this CPU has no AVX-512 (x86-64-v" << hostCpu().level
         << "): run `sde -spr -- conphorm.exe \"[vec_interp_native]\"` to execute the comparison");
    return false;
}

// The IR an interpreter for the comparison runs over: an empty program's, its pipeline run.
IR* vecInterpNativeIR(Runtime& rt) {
    IR* ir = generateTestIR(rt, "function main() -> int { return 0; }");
    if (!ir) throw std::runtime_error("vec_interp_native: the empty program did not compile");
    rt.runPipeline(*ir, g_testOptLevel);
    return ir;
}

// Everything a comparison runs against: an interpreter and the input.
struct VecInterpNativeRig {
    Runtime rt;
    IR* ir;
    ProgramImage image;
    Interpreter interp;
    VecInterpNativeInput input;
    VecInterpNativeRig() : ir(vecInterpNativeIR(rt)), interp(*ir, image), input(vecInterpNativeInput()) {}
};

TEST_CASE("Interpreter vector ops agree with the hardware at every width", "[vec_interp_native][evex]") {
    if (!vecInterpNativeHost()) return;
    VecInterpNativeRig rig;
    Interpreter& interp = rig.interp;
    const VecInterpNativeInput& input = rig.input;

    const uint8_t sizes[] = {0, 2, 4, 8, 16, 32, 64};
    const int regSets[] = {1, 17};
    // A shuffle's patterns, and a compare's predicates: VPCMP's EQ LT LE FALSE NE NLT NLE (its
    // low three bits), VCMPP's among the 32.
    const int64_t imms[] = {0x1B, 0xC6, 0x05, 0x00, 0x01, 0x02, 0x04, 0x0E};
    VecInterpNativeTally t;
    for (size_t o = 0; o < static_cast<size_t>(Op::NUM_OPS); ++o) {
        const Op op = static_cast<Op>(o);
        VecInterpNativeForm f;
        if (!vecInterpNativeForm(op, f)) continue;
        for (uint8_t size : sizes)
            for (int firstVec : regSets)
                for (int64_t imm : imms) {
                    if (!f.shape.imm && imm != imms[0]) continue;
                    // A mask op with no size field (KMOVQ, the mask logic) is 8 always: its VEX.L is
                    // the op's own, never a vector width.
                    if (f.shape.rd.cls == opshape::Cls::Mask && !f.shape.size && size != 8) continue;
                    vecInterpNativeCompare(interp, vecInterpNativeInstr(op, f, size, firstVec, imm), input, 0,
                                           std::string(opToString(op)) + " size " + std::to_string(size) +
                                               " regs " + std::to_string(firstVec) + ".. imm " + std::to_string(imm),
                                           t);
                }
    }
    vecInterpNativeVerdict(t, 300);
}

// The same comparison under a write mask: every op maskLaneBytes names,
// at each vector width, low and high registers, zeroing and merging (a load only zeroing: the
// compiler builds no other), k1 a pattern of lanes on and off in each lane width's range.
TEST_CASE("Interpreter masked vector ops agree with the hardware", "[vec_interp_native][evex]") {
    if (!vecInterpNativeHost()) return;
    VecInterpNativeRig rig;
    Interpreter& interp = rig.interp;
    const VecInterpNativeInput& input = rig.input;

    const uint8_t sizes[] = {16, 32, 64};
    const int regSets[] = {1, 17};
    const uint64_t k1 = 0xB5D3;   // lanes 0 1 4 6 7 8 10 12 13 15
    VecInterpNativeTally t;
    for (size_t o = 0; o < static_cast<size_t>(Op::NUM_OPS); ++o) {
        const Op op = static_cast<Op>(o);
        VecInterpNativeForm f;
        if (maskLaneBytes(op) == 0 || !vecInterpNativeForm(op, f)) continue;
        for (uint8_t size : sizes)
            for (int firstVec : regSets)
                for (bool zeroing : {true, false}) {
                    if (isMemLoad(op) && !zeroing) continue;
                    EncoderInstruction in = vecInterpNativeInstr(op, f, size, firstVec, 0);
                    in.mask = physByNumber(kMaskBase + 1);
                    in.evexBits = zeroing ? kEvexZeroing : 0;
                    // Merging keeps rs1's lanes; the emitter ties rd to rs1 first (the hardware
                    // keeps rd's), so the encoded form has rd == rs1. An op that reads rd keeps
                    // its own (a 231 FMA's addend), and a select by the mask reads rs1 itself.
                    if (InstrAccess::isMergeMasked(fromEncoder(in)) && f.shape.rd.role == opshape::Role::Def &&
                        f.shape.rs1.cls == opshape::Cls::Xmm)
                        in.rs1 = in.rd;
                    vecInterpNativeCompare(interp, in, input, k1,
                                           std::string(opToString(op)) + " size " + std::to_string(size) +
                                               " regs " + std::to_string(firstVec) + ".. {k1}" +
                                               (zeroing ? "{z}" : ""),
                                           t);
                }
    }
    vecInterpNativeVerdict(t, 100);
}

// The EVEX gathers: each at every width, natively and in the
// interpreter, from a table in the input's memory, the indices in range of it (dword or qword
// offsets, VGATHERDPD's half the width), k1 a pattern of lanes on and off, rd preset: a lane the
// mask leaves keeps rd's. The destination's 64 bytes compared.
TEST_CASE("Interpreter EVEX gathers agree with the hardware", "[vec_interp_native][evex]") {
    if (!vecInterpNativeHost()) return;
    VecInterpNativeRig rig;
    Interpreter& interp = rig.interp;
    VecInterpNativeInput input = rig.input;
    VecInterpNativeTally t;
    struct G { Op op; uint8_t elem; bool qwordIndex; };
    const G gathers[] = {{Op::VGATHERDPS_K, 4, false}, {Op::VPGATHERDD_K, 4, false},
                         {Op::VGATHERDPD_K, 8, false}, {Op::VGATHERQPD_K, 8, true}};
    for (const G& g : gathers)
        for (uint8_t size : {uint8_t(16), uint8_t(32), uint8_t(64)})
            for (const uint64_t k1 : {uint64_t(0xFFFF), uint64_t(0xB5D3), uint64_t(0x0)}) {
                // Offsets into the 128-byte table, in elements (scale = the element), reversed and
                // repeating so a lane reads another lane's element.
                const int entries = 128 / g.elem;
                uint8_t idx[64] = {};
                for (int i = 0; i < 16; ++i) {
                    const int64_t e = (entries - 1 - 3 * i % entries + entries) % entries;
                    if (g.qwordIndex) { if (i < 8) std::memcpy(idx + 8 * i, &e, 8); }
                    else { const int32_t d = static_cast<int32_t>(e); std::memcpy(idx + 4 * i, &d, 4); }
                }
                std::memcpy(input.vec[3], idx, 64);   // rs3, the index
                EncoderInstruction in;
                in.op = g.op;
                in.size = size;
                in.rd = physVec(17);
                in.rs1 = NO_REG;
                in.rs2 = physGpr(x64::R11);
                in.rs3 = physVec(20);
                in.scale = g.elem;
                in.mask = physMask(1);
                // The native run's slots are by position: rd 0, rs3 3 -- the stub loads each from
                // input.vec[its slot]; the interpreter likewise.
                uint8_t hw[64] = {}, sw[64] = {};
                std::string hwWhy, swWhy;
                const bool ranHw = vecInterpNativeRun(in, input, k1, hw, hwWhy);
                const bool ranSw = vecInterpRun(interp, in, input, k1, sw, swWhy);
                const std::string what = std::string(opToString(g.op)) + " size " + std::to_string(size) +
                                         " k1 " + std::to_string(k1);
                if (ranHw != ranSw) {
                    t.problems.push_back(what + ": " + (ranHw ? "the interpreter refused it: " + swWhy
                                                              : "the encoder refused it: " + hwWhy));
                    continue;
                }
                if (!ranHw) { ++t.refusedBoth; continue; }
                ++t.compared;
                if (std::memcmp(hw, sw, 64) != 0)
                    t.problems.push_back(what + ":\n  hardware    " + vecInterpNativeHex(hw) + "\n  interpreter " +
                                         vecInterpNativeHex(sw));
            }
    vecInterpNativeVerdict(t, 30);
}

// KORTESTB / KORTESTW: ZF and CF of two masks' OR, natively (SETE / SETB of them) and in the
// interpreter, over pairs that make the OR none, some and all of the 8 or 16 lanes, the bits above
// them set or not.
TEST_CASE("Interpreter mask tests agree with the hardware", "[vec_interp_native][evex]") {
    if (!vecInterpNativeHost()) return;
    VecInterpNativeRig rig;
    Interpreter& interp = rig.interp;
    const uint64_t pairs[][2] = {{0, 0}, {0, 0xFF00}, {0x0F, 0xF0}, {0x0F, 0x30}, {0xFFFF, 0},
                                 {0x00FF, 0xFF00}, {0x8001, 0x7FFE}, {0xFFFF0000, 0}, {0x1, 0x10000}};
    VecInterpNativeTally t;
    for (const Op op : {Op::KORTESTB_KK, Op::KORTESTW_KK})
        for (const auto& pr : pairs) {
            const VReg pin = physGpr(x64::PARAM_REG[0]);
            const VReg pout = physGpr(x64::PARAM_REG[1]);
            MachBuffer mb;
            auto emit = [&](Op o, VReg rd, VReg rs1, int32_t disp) {
                EncoderInstruction e;
                e.op = o;
                e.size = 8;
                e.rd = rd;
                e.rs1 = rs1;
                e.disp = disp;
                REQUIRE(emit_instr(e, mb));
            };
            emit(Op::KMOVQ_KM, physMask(2), pin, 0);
            emit(Op::KMOVQ_KM, physMask(3), pin, 8);
            emit(op, physMask(2), physMask(3), 0);   // normalized: the pair in rd / rs1
            emit(Op::SETE_R, physGpr(x64::RAX), NO_REG, 0);
            emit(Op::SETB_R, physGpr(x64::R10), NO_REG, 0);
            emit(Op::MOV_MR, pout, physGpr(x64::RAX), 0);
            emit(Op::MOV_MR, pout, physGpr(x64::R10), 8);
            emit(Op::X86_RET, NO_REG, NO_REG, 0);
            ExecBuf stub(std::vector<uint8_t>(mb.data(), mb.data() + mb.size()));
            int64_t hw[2] = {};
            reinterpret_cast<void (*)(const uint64_t*, int64_t*)>(stub.mem)(pr, hw);

            ExecutionContext& ctx = interp.getMainContext();
            ctx.cpu.clear();
            ctx.cpu.k[2] = pr[0];
            ctx.cpu.k[3] = pr[1];
            Instruction in{op};
            in.rs1 = physMask(2);
            in.rs2 = physMask(3);
            interp.executeInstr(ctx, in);
            ++t.compared;
            if ((hw[0] & 0xFF) != (ctx.cpu.flags.ZF ? 1 : 0) || (hw[1] & 0xFF) != (ctx.cpu.flags.CF ? 1 : 0))
                t.problems.push_back(std::string(opToString(op)) + " " + std::to_string(pr[0]) + ", " +
                                     std::to_string(pr[1]) + ": hardware ZF " + std::to_string(hw[0] & 0xFF) +
                                     " CF " + std::to_string(hw[1] & 0xFF) + ", interpreter ZF " +
                                     std::to_string(ctx.cpu.flags.ZF) + " CF " + std::to_string(ctx.cpu.flags.CF));
        }
    vecInterpNativeVerdict(t, 17);
}
