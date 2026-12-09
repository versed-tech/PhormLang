#pragma once

// ============================================================================
// VRegMinter -- the ONE way a CFG pass obtains a fresh virtual register
// ============================================================================
//
// WHY THIS EXISTS. A register minted from a bad seed collides with a name already in
// use (once, when virtual and physical registers shared numbers, `frameMaxValueId + 1`
// with that field 0 came out as RSP: `mov rsp, 4096`). Minting only through this class
// makes these failure modes unrepresentable instead of commented:
//
//   1. A SEED BELOW A NAME IN USE. The seed is the Function's watermark: the first
//      minter over a function counts every name it holds once -- its per-name tables
//      (Function::firstUnclaimedVReg) and its instructions in EVERY block, unreachable
//      ones included -- and every mint after keeps the mark, since nothing but a mint
//      creates a name. A minter is then free to build per site, tree or loop. Under
//      PHORM_VERIFY each minter counts again and throws on a name above the mark.
//
//   2. FORGETTING TO PUBLISH the watermark. `vreg_audit` and `region_map` size their
//      universe from it, so a vreg minted above it falls outside the analysis. Every
//      mint publishes, and nothing ELSE can: the field is `private` on Function with
//      this class as its only `friend`, the one exemption from the no-access-control
//      house rule.
//
//   3. A REGISTER WITHOUT ITS TYPE. Each form below records the register's file, width
//      and signedness as it hands the register out (Function's mints), and returns the
//      register as recorded, so every operand built from it carries its type. There is
//      no untyped mint and no way to change a type afterwards: a value that changes file
//      gets a new register.
//
//   4. A STALE SEED reused after the IR was mutated. One minter belongs to one pass over
//      one CFG; it does not rescan, and it does not outlive the walk it was built for.
//
// THE FORMS ARE NOT A MENU: each is a different fact about the new register.
//
//   mint(bytes, isSigned)   a genuinely NEW GPR value whose width comes from the op
//                           being built
//   mintXmm(bytes)          a new scalar FP value: float 4 / double 8
//   mintXmmChunk(bytes)     an XMM register holding raw bytes (a copy's vector
//                           scratch), not a vector VALUE: vectorBytes unchanged
//   mintVector(bytes)       a new vector value, 16 or 32 bytes
//   mintLike(src)           a fresh NAME for src's value: file and width inherited
//   mintWidthOf(src, cls)   width from src, file `cls` (a phi isolation copy takes its
//                           file from the PHI RESULT but its width from the source)

#include <transphorm/ir_instruction.h>   // VReg

#include <cstddef>
#include <cstdint>

struct CFG;   // a struct, not a class -- must match cfg.h or MSVC warns C4099


class VRegMinter {
public:
    explicit VRegMinter(CFG& cfg);

    // A genuinely new GPR value; `bytes` is the width of the operation being built.
    VReg mint(uint8_t bytes, bool isSigned);

    // A new scalar FP value in the XMM file: 4 (float) or 8 (double) bytes.
    VReg mintXmm(uint8_t bytes);

    // An XMM register holding `bytes` raw bytes, not a vector value.
    VReg mintXmmChunk(uint8_t bytes);

    // A new vector value in the XMM file: 16 (xmm) or 32 (ymm) bytes.
    VReg mintVector(uint8_t bytes);

    // A new mask value (an AVX-512 opmask; Function::mintMask).
    VReg mintMask();

    // A fresh NAME for the same value as `src`: register file and width both inherited.
    VReg mintLike(VReg src);

    // Width from `src`, register file `cls`.
    VReg mintWidthOf(VReg src, RegCls cls);

    // The NUMBER of the next register this minter would hand out, for a pass that has to
    // reason about the boundary itself (pre-sizing a table). Not a register: not a way
    // to mint by hand.
    uint32_t peek() const;

    size_t minted() const { return minted_; }

private:
    // Counts a register one of the forms above minted.
    VReg counted(VReg v);

    CFG&   cfg_;
    size_t minted_ = 0;
};
