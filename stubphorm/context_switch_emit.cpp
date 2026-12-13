#include <stubphorm/context_switch_emit.h>

// inphorm encoder : emit_synth / emit_rip_label (route through the
// dispatcher), EncoderInstruction, Op, VReg, and the header-only reg ids.
#include <inphorm/encode_dispatch.h>
#include <inphorm/encoder_instruction.h>
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>

#include <stdexcept>
#include <string>      // std::to_string: emitPreserveThunk's level diagnostic

void emitContextSwitchStub(StubAbi abi, MachBuffer& mb) {
    // Context switch stub: saves the ABI's CALLEE-SAVED registers, RSP, the
    // resume RIP, MXCSR and the x87 CW to the source context at [srcReg],
    // then restores them from the target context at [tgtReg]. The "switch RSP
    // first, push resume RIP, restore, ret" idiom completes the transition
    // without a register scratch slot : RET pops the pushed RIP off the
    // *target* stack and jumps to it.
    //
    // ---- Why the callee-saved set is all it needs ----------------------
    // Every way in is an ordinary call, after which the caller holds nothing
    // in a volatile register:
    //   - the C++ runtime calls phorm_context_switch as an extern "C"
    //     function;
    //   - compiled Phorm code never calls it directly: its yields, receives
    //     and I/O are calls (CORO_YIELD is a full caller-saved clobber);
    //   - a preemption reaches it from the middle of a loop only through the
    //     register-preserving thunk (emitPreserveThunk below), which has
    //     already put every volatile GPR and the whole vector file (ymm, or
    //     zmm and the masks at v4) on the actor's own stack, and restores
    //     them when the switch returns into it -- on whichever worker the
    //     actor resumes. (Saving the full XMM file here never protected such
    //     a loop anyway: it held the low 128 bits only.)
    // A fresh fiber's first entry (phorm_actor_entry, phorm_coro_entry) takes
    // no arguments, so no volatile register need be loaded for it. The
    // interpreter keeps its virtual registers in a SwitchContext by its own
    // copies (interpSaveContext / interpRestoreContext), never through here.
    // Measured on the HTTP server: saving all 16 GPRs and 16 XMMs was ~5% of
    // user cycles; the trim is docs/plans/actor_io_linux.md, fix J.
    //
    // ---- Cross-platform boundary ------------------------------------
    // The instruction bytes emitted here are pure x86-64 -- identical
    // across Windows, Linux, and macOS. The platform-specific bits are :
    //
    //   1. Entry-arg convention. This stub is called as
    //      phorm_context_switch(from, to), so the two context pointers
    //      arrive in the host ABI's first two integer params : RCX/RDX
    //      on Win64, RDI/RSI on Sys-V. Both are volatile on their ABI, so
    //      neither is restored.
    //
    //   2. Callee-save set. Win64: RBX/RBP/RDI/RSI/R12-R15 plus XMM6-15.
    //      Sys-V: RBX/RBP/R12-R15 only, no XMM. Both: RSP, MXCSR, x87 CW.
    //      The save area keeps SwitchContext's layout (unsaved slots unused).
    //
    //   3. Unwind metadata. None. The stub has no C++ frame, and a
    //      fiber fault is recovered by the VEH rewriting Rip
    //      (jit_unwind.cpp / fiber_seh.cpp), not by unwinding through
    //      the blob.
    //
    // The RIP-relative `lea` below is a displacement INSIDE the emitted
    // sequence, so the finalized bytes are position-independent as long as
    // they stay one contiguous run.
    const bool win64 = abi == StubAbi::Win64;
    const int srcReg = win64 ? x64::RCX : x64::RDI;
    const int tgtReg = win64 ? x64::RDX : x64::RSI;
    static const int kSysVSaved[] = {x64::RBX, x64::RBP, x64::R12, x64::R13, x64::R14, x64::R15};
    static const int kWin64Saved[] = {x64::RBX, x64::RBP, x64::RSI, x64::RDI,
                                      x64::R12, x64::R13, x64::R14, x64::R15};
    const int* saved = win64 ? kWin64Saved : kSysVSaved;
    const int savedCount = win64 ? 8 : 6;
    const int firstXmm = win64 ? 6 : 16;   // Win64's xmm6-15; none on Sys-V

    // Save-area layout per SwitchContext :
    //   gpr_offset[r]   = r * 8              ; 0..120
    //   rip_offset      = 128
    //   xmm_offset[x]   = 144 + x * 16       ; 144..384
    //   mxcsr_offset    = 400
    //   fpucw_offset    = 404

    LabelId resumeLbl = mb.label();

    auto save_gpr = [&](int reg) {
        emit_synth(Op::MOV_MR, physGpr(srcReg),
                   physGpr(reg), NO_REG, 0,
                   reg * 8, 8, mb);
    };
    auto restore_gpr = [&](int reg) {
        emit_synth(Op::MOV_RM, physGpr(reg),
                   physGpr(tgtReg), NO_REG, 0,
                   reg * 8, 8, mb);
    };
    auto save_xmm = [&](int xreg) {
        emit_synth(Op::MOVAPS_MR, physGpr(srcReg),
                   physVec(xreg), NO_REG, 0,
                   144 + xreg * 16, 8, mb);
    };
    auto restore_xmm = [&](int xreg) {
        emit_synth(Op::MOVAPS_RM, physVec(xreg),
                   physGpr(tgtReg), NO_REG, 0,
                   144 + xreg * 16, 8, mb);
    };

    // ---- Save the callee-saved GPRs and RSP to [srcReg + r*8] -------
    // (RAX, which the LEA below takes, is volatile: nothing to save first.)
    for (int i = 0; i < savedCount; ++i) save_gpr(saved[i]);
    save_gpr(x64::RSP);

    // ---- lea rax, [.resume]   (RIP-relative) ------------------------
    // The LEA_R row with a RIP operand ; MachBuffer patches its rel32 when
    // `.resume` binds below.
    EncoderInstruction leaResume{};
    leaResume.op          = Op::LEA_R;
    leaResume.rd          = physGpr(x64::RAX);
    leaResume.size        = 8;
    leaResume.ripRelative = true;
    if (!emit_rip_label(leaResume, resumeLbl, mb)) {
        throw std::runtime_error("emitContextSwitchStub: LEA_R has no encoding row");
    }

    // Save resume RIP : mov [srcReg + 128], rax
    emit_synth(Op::MOV_MR, physGpr(srcReg),
               physGpr(x64::RAX), NO_REG, 0,
               128, 8, mb);

    // ---- Save the callee-saved XMMs / MXCSR / x87 CW ----------------
    for (int x = firstXmm; x < 16; ++x) save_xmm(x);
    emit_synth(Op::STMXCSR_M, physGpr(srcReg),
               NO_REG, NO_REG, 0, 400, 8, mb);
    emit_synth(Op::FNSTCW_M, physGpr(srcReg),
               NO_REG, NO_REG, 0, 404, 8, mb);

    // ---- Stack switch + push resume RIP ----------------------------
    //   mov rsp, [tgtReg + 32]
    emit_synth(Op::MOV_RM, physGpr(x64::RSP),
               physGpr(tgtReg), NO_REG, 0, 32, 8, mb);
    //   push qword [tgtReg + 128]
    emit_synth(Op::PUSH_M, physGpr(tgtReg),
               NO_REG, NO_REG, 0, 128, 8, mb);

    // ---- Restore the callee-saved GPRs / XMMs / MXCSR / x87 CW -----
    // tgtReg, the base read through, is volatile on its ABI, so it is never
    // among them and needs no restore-last ordering.
    for (int i = 0; i < savedCount; ++i) {
        if (saved[i] == tgtReg) throw std::logic_error("emitContextSwitchStub: tgtReg is callee-saved");
        restore_gpr(saved[i]);
    }
    for (int x = firstXmm; x < 16; ++x) restore_xmm(x);
    emit_synth(Op::LDMXCSR_M, physGpr(tgtReg),
               NO_REG, NO_REG, 0, 400, 8, mb);
    emit_synth(Op::FLDCW_M, physGpr(tgtReg),
               NO_REG, NO_REG, 0, 404, 8, mb);

    // ret -- pops the resume RIP we pushed earlier
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);

    // .resume : ret
    mb.bind(resumeLbl);
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
}

void emitPreserveThunk(int argReg, int arg2Reg, int level, MachBuffer& mb) {
    const VReg rsp = physGpr(x64::RSP);
    const VReg rbp = physGpr(x64::RBP);
    const VReg rbx = physGpr(x64::RBX);
    // The volatile GPRs the caller does not save itself (it saves RAX, R10, R11 and the register
    // it calls through; RCX, saved here too, is the cold path's, which is harmless). RSI and RDI
    // are callee-saved on Win64 and need no save there; saving them on both ABIs keeps one
    // shape, and the eight bytes each cost nothing beside the vector file. RBX is the thunk's
    // own: it carries the upper-lane test across the call, which preserves it.
    const int saved[] = {x64::RBX, x64::RCX, x64::RDX, x64::RSI, x64::RDI, x64::R8, x64::R9};
    constexpr int kSaved = 7;
    // The vector file the level has: 16 ymm below v4, 32 zmm at v4.
    // Its save area sits above the 32 bytes of Win64 shadow space at the RSP aligned to a
    // register's width.
    if (level != 3 && level != 4) throw std::logic_error("emitPreserveThunk: level " + std::to_string(level));
    const int regs = level == 4 ? static_cast<int>(x64::NUM_VEC_REGS) : static_cast<int>(x64::NUM_XMM_REGS);
    const int width = level == 4 ? 64 : 32;
    constexpr int kShadow = 32;
    const int area = regs * width;
    // At v4 the opmasks too: k1..k7 are allocatable and all volatile, and a preemption check is
    // no clobber. Eight bytes each above the vector area, the block
    // rounded to a register's width so the RSP alignment holds.
    const int masks = level == 4 ? static_cast<int>(x64::kNumMaskColors) : 0;
    const int maskArea = masks == 0 ? 0 : ((masks * 8 + width - 1) / width) * width;

    //   push rbp ; mov rbp, rsp       -- RSP's alignment on entry is unknown (a frameless leaf)
    // (emit_synth takes PUSH_R's register in rd, as it does POP_R's.)
    emit_synth(Op::PUSH_R, rbp, NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::MOV_RR, rbp, rsp, NO_REG, 0, 0, 8, mb);
    for (int i = 0; i < kSaved; ++i) emit_synth(Op::PUSH_R, physGpr(saved[i]), NO_REG, NO_REG, 0, 0, 8, mb);
    //   and rsp, -width ; sub rsp, vector area + shadow
    emit_synth(Op::AND_RI, rsp, rsp, NO_REG, -width, 0, 8, mb);
    emit_synth(Op::SUB_RI, rsp, rsp, NO_REG, area + maskArea + kShadow, 0, 8, mb);
    for (int x = 0; x < regs; ++x)
        emit_synth(Op::VMOVDQU_MR, rsp, physVec(x), NO_REG, 0, kShadow + width * x, static_cast<uint8_t>(width), mb);
    //   kmovq [rsp + shadow + area + 8 * (k - 1)], k     for k1..k7 (KMOVQ_MK: base in rd)
    for (int k = 1; k <= masks; ++k)
        emit_synth(Op::KMOVQ_MK, rsp, physMask(k), NO_REG, 0, kShadow + area + 8 * (k - 1), 8, mb);
    // rbx = the OR of every saved upper part (bits 128 and up) of registers 0..15. Zero means a
    // vzeroupper after the restore loses nothing, and the thunk must issue it: a wide restore
    // leaves the upper state DIRTY even when it writes zeros, and from then on every legacy-SSE
    // instruction the caller runs (the JIT mixes `movsd` with VEX arithmetic) pays a merge on it
    // until something clears the state. Measured: an unsynchronized relaxation team's sweeps ran
    // ~10x slower after its first preemption. The test is on the data, not XINUSE (`xgetbv`
    // with ECX=1 faults before Skylake): all-zero uppers are exactly the condition. Registers
    // 16..31 are not tested: vzeroupper leaves them as they are.
    // (OR_RM is three-address: rd = rs1 | [rs2 + disp], the base in rs2.)
    emit_synth(Op::XOR_RR, rbx, rbx, NO_REG, 0, 0, 4, mb);
    for (int x = 0; x < static_cast<int>(x64::NUM_XMM_REGS); ++x)
        for (int q = 16; q < width; q += 8)
            emit_synth(Op::OR_RM, rbx, rbx, rsp, 0, kShadow + width * x + q, 8, mb);
    // The C runtime is SSE code: clear the upper halves (they are saved) so it pays no
    // AVX-to-SSE transition.
    emit_synth(Op::VZEROUPPER, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
    //   mov argReg, r10 ; mov arg2Reg, r11 ; call rax
    emit_synth(Op::MOV_RR, physGpr(argReg), physGpr(x64::R10), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::MOV_RR, physGpr(arg2Reg), physGpr(x64::R11), NO_REG, 0, 0, 8, mb);
    emit_synth(Op::CALL_R, physGpr(x64::RAX), NO_REG, NO_REG, 0, 0, 8, mb);
    for (int x = 0; x < regs; ++x)
        emit_synth(Op::VMOVDQU_RM, physVec(x), rsp, NO_REG, 0, kShadow + width * x, static_cast<uint8_t>(width), mb);
    for (int k = 1; k <= masks; ++k)
        emit_synth(Op::KMOVQ_KM, physMask(k), rsp, NO_REG, 0, kShadow + area + 8 * (k - 1), 8, mb);
    //   test rbx, rbx ; jnz .wide ; vzeroupper ; .wide:
    const LabelId wide = mb.label();
    emit_synth(Op::TEST_RR, rbx, rbx, NO_REG, 0, 0, 8, mb);
    if (!emit_jcc_label(Op::X86_JNE, wide, mb)) {
        throw std::runtime_error("emitPreserveThunk: X86_JNE has no encoding row");
    }
    emit_synth(Op::VZEROUPPER, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
    mb.bind(wide);
    //   lea rsp, [rbp - 8 * kSaved] ; pop the saved GPRs ; pop rbp ; ret
    emit_synth(Op::LEA_R, rsp, rbp, NO_REG, 0, -8 * kSaved, 8, mb);
    for (int i = kSaved; i-- > 0; ) emit_synth(Op::POP_R, physGpr(saved[i]), NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::POP_R, rbp, NO_REG, NO_REG, 0, 0, 8, mb);
    emit_synth(Op::X86_RET, NO_REG, NO_REG, NO_REG, 0, 0, 8, mb);
}

std::vector<uint8_t> preserveThunkBlob(StubAbi abi, int level) {
    MachBuffer mb;
    emitPreserveThunk(abi == StubAbi::Win64 ? x64::RCX : x64::RDI,
                      abi == StubAbi::Win64 ? x64::RDX : x64::RSI, level, mb);
    mb.finalize();
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}

std::vector<uint8_t> contextSwitchBlob(StubAbi abi) {
    MachBuffer mb;
    emitContextSwitchStub(abi, mb);
    mb.finalize();
    return std::vector<uint8_t>(mb.data(), mb.data() + mb.size());
}
