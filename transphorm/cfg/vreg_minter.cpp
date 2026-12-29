#include <transphorm/cfg/vreg_minter.h>

#include <inphorm/x64_regs.h>   // kFirstVirtualReg

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/verify.h>   // phorm_verify::enabled

#include <algorithm>
#include <stdexcept>
#include <string>


// One past every name `cfg`'s function holds: its per-name tables, and its instructions in
// EVERY block -- an unreachable one too, which computeMaxVReg skips (a name living only there
// could collide with a mint).
static uint32_t fullWatermark(const CFG& cfg) {
    uint32_t next = cfg.function->firstUnclaimedVReg();
    auto bump = [&next](VReg v) {
        if (v != NO_REG && v.num() + 1 > next) next = v.num() + 1;
    };
    for (const auto& b : cfg.blocks) {
        if (!b->irBlock) continue;
        for (const Instruction& in : b->irBlock->instructions) {
            bump(in.rd);
            bump(in.rs1);
            bump(in.rs2);
            bump(in.rs3);
            bump(in.mask);
            bump(in.callResult());
            bump(in.retValue());
            for (VReg a : in.callArgs) bump(a);
            VRegList uses;   // and every slot InstrAccess knows (an address's registers)
            InstrAccess::getAllUses(in, uses);
            for (VReg u : uses) bump(u);
            bump(InstrAccess::getDef(in));
        }
    }
    return next;
}

// The seed: the function's watermark, counted in full by the first minter over it and kept by
// every mint since -- a minter costs nothing to build, where a count per minter made one built
// per site, tree or loop a scan of the whole function each time.
VRegMinter::VRegMinter(CFG& cfg)
    : cfg_(cfg) {
    // A CFG with no Function has nowhere to record a class or a high-water mark,
    // so it cannot mint. Throwing beats handing back a vreg that silently carries
    // neither -- the whole point of this class is that a mint is complete.
    if (!cfg_.function)
        throw std::runtime_error("VRegMinter: CFG has no Function");
    Function& fn = *cfg_.function;
    if (!fn.vregWatermarkExact_ || phorm_verify::enabled()) {
        const uint32_t full = fullWatermark(cfg_);
        if (fn.vregWatermarkExact_ && static_cast<size_t>(full) > fn.frameMaxValueId_)
            throw std::logic_error("VRegMinter: " + std::string(fn.name.c_str()) + " holds v" +
                                   std::to_string(static_cast<int>(full) - 1) + ", above its watermark v" +
                                   std::to_string(fn.frameMaxValueId_) +
                                   ": a name was created without a VRegMinter");
        fn.raiseWatermark(static_cast<size_t>(full));
        fn.vregWatermarkExact_ = true;
    }
}

uint32_t VRegMinter::peek() const {
    return static_cast<uint32_t>(std::max<size_t>(cfg_.function->frameMaxValueId_, x64::kFirstVirtualReg));
}

// Function's mints publish the watermark (one past the id handed out) and record the
// register's type in the same step, so no table can already claim the number.
VReg VRegMinter::counted(VReg v) {
    ++minted_;
    return v;
}

VReg VRegMinter::mint(uint8_t bytes, bool isSigned) {
    return counted(cfg_.function->mintGpr(bytes, isSigned));
}

VReg VRegMinter::mintXmm(uint8_t bytes) {
    return counted(cfg_.function->mintXmm(bytes));
}

VReg VRegMinter::mintXmmChunk(uint8_t bytes) {
    return counted(cfg_.function->mint(RegCls::Vec, bytes, false));
}

VReg VRegMinter::mintVector(uint8_t bytes) {
    return counted(cfg_.function->mintVector(bytes));
}

VReg VRegMinter::mintMask() {
    return counted(cfg_.function->mintMask());
}

VReg VRegMinter::mintLike(VReg src) {
    return counted(cfg_.function->mintLike(src));
}

VReg VRegMinter::mintWidthOf(VReg src, RegCls cls) {
    return counted(cfg_.function->mintWidthOf(src, cls));
}
