#include <transphorm/cfg/transforms/remat.h>

#include <inphorm/ir_ops.h>
#include <inphorm/mem_access.h>                  // isMemLoad (rematChainLoads)

#include <transphorm/ir_access.h>                // InstrAccess::isXmmVirtual, isGprVirtual
#include <transphorm/op_registry.h>

#include <transphorm/cfg/transforms/invariant_arg_slots.h>

#include <optional>


// A rematerialization ROOT: a def with NO live register/memory inputs, so
// re-emitting it anywhere reproduces the exact value. `MOV_RI` (integer / FP
// bit-pattern constant) plus the baked-absolute address materializations
// (`GLOBAL_ADDR`/`RODATA_ADDR` carry their offset in `disp`; `FUNC_ADDR` carries
// its target in `funcName`) — none read a register. A broadcast pool constant
// (VBROADCASTSD_RC / SS_RC, the bits in imm) is one too: one load, where a
// `mov ; vmovq ; vbroadcastsd` chain rematerializes as three; and a scalar pool
// constant (VMOVSD_RC / SS_RC), one load where `mov ; vmovq` is two.
static bool isRematRoot(Op op) {
    return op == Op::MOV_RI ||
           op == OpRegistry::GLOBAL_ADDR ||
           op == OpRegistry::RODATA_ADDR ||
           op == OpRegistry::FUNC_ADDR ||
           op == Op::VBROADCASTSD_RC || op == Op::VBROADCASTSS_RC ||
           op == Op::VMOVSD_RC || op == Op::VMOVSS_RC || op == Op::LEA_TABLE_RC;
}

// Instruction-level root test. An opcode root (above) OR a constant-address
// `LEA_R` — `lea rd,[rip+disp]` (no base, no index: rs1==rs2==NO_REG) bakes a
// fixed RIP-relative address with no register inputs, exactly like the *_ADDR
// roots (the post-lowering form of RODATA_ADDR/GLOBAL_ADDR, which is what
// survives to the spiller / post-lowering LICM). An indexed or based LEA is
// handled as a chain LINK below, not a root.
// The zero idiom before RegRewrite (fpZeroIdioms: rs1 unset) is a root too, as LLVM
// rematerializes V_SET0.
bool isRematRootInstr(const Instruction& d) {
    return isRematRoot(d.op) ||
           (d.op == Op::LEA_R && d.rs1 == NO_REG && d.rs2 == NO_REG) ||
           InstrAccess::isUnboundFpZero(d);
}

// A chain LINK forwards its single register input to its source: the copy
// family, and a based-but-not-indexed `LEA_R` (`lea rd,[base+disp]`, rs2==NO_REG)
// whose address is its base plus a constant — rematerializable iff the base is.
// An indexed LEA (rs2!=NO_REG) has a second input the walk doesn't follow, so it
// is conservatively NOT rematerializable.
// The GPR->xmm lifts and the register broadcasts are links too, so a broadcast
// CONSTANT (`mov_ri ; vmovd ; vpbroadcastb`, the mask-build idiom's '\n' or
// case-fold byte) recomputes after a call instead of taking a 32-byte spill and
// reload there, which a per-line scan otherwise pays on every line -- and
// hoistRematChains lifts the whole splat out of a loop: with VBROADCASTSS / SD and
// VPBROADCASTD left out, the `mov` and `vmovd` of an SLP tree's constant would go to
// the preheader and its `vbroadcastss` run every iteration.
static bool isRematChainLink(const Instruction& d) {
    if (InstrAccess::moveSource(d) != NO_REG) return true;
    if (d.rs1 == NO_REG || d.rs2 != NO_REG) return false;
    return d.op == Op::MOVQ_XR || d.op == Op::MOVD_RX || d.op == Op::LEA_R ||
           d.op == Op::MOVD_XR || d.op == Op::VMOVD_XR || d.op == Op::VMOVQ_XR ||
           d.op == Op::VPBROADCASTB_RR || d.op == Op::VPBROADCASTD_RR ||
           d.op == Op::VBROADCASTSS_RR || d.op == Op::VBROADCASTSD_RR;
}

DefLookup defLookupOf(const std::unordered_map<VReg, const Instruction*>& defOf) {
    return [&defOf](VReg v) -> const Instruction* {
        auto it = defOf.find(v);
        return it == defOf.end() ? nullptr : it->second;
    };
}

// A root for this caller: a constant one, or, given the fact, an invariant parameter load.
static bool isRematRootFor(const Instruction& d, const InvariantArgSlots* argSlots) {
    return isRematRootInstr(d) || (argSlots && isInvariantArgLoad(*argSlots, d));
}

bool isRematerializable(VReg v, const DefLookup& defOf, const InvariantArgSlots* argSlots, int depth) {
    if (depth > 8) return false;          // SSA ⇒ no cycle; bound anyway
    const Instruction* def = defOf(v);
    if (!def) return false;
    const Instruction& d = *def;
    // Opt-out: a def explicitly marked NO_HOIST cannot be lifted. Used by
    // reverseLoops to keep an inner reversed loop's per-outer-iter IV
    // reset from being hoisted to the outer preheader (where it would
    // only run once per outer-loop invocation -- see FLAG_NO_HOIST).
    if (d.hasFlag(FLAG_NO_HOIST)) return false;
    if (isRematRootFor(d, argSlots)) return true;  // constant / baked-address / invariant-load root
    if (isRematChainLink(d))
        return isRematerializable(d.rs1, defOf, argSlots, depth + 1);  // walk the chain
    return false;
}

bool rematChainLoads(const InstrVec& chain) {
    return !chain.empty() && isMemLoad(chain.front().op);
}

bool collectRematChain(VReg v, const DefLookup& defOf, const InvariantArgSlots* argSlots,
                       InstrVec& chainOut) {
    InstrVec rev;         // v-first; reversed at the end
    VReg cur = v;
    for (int depth = 0; depth <= 8; ++depth) {
        const Instruction* def = defOf(cur);
        if (!def) return false;
        const Instruction& d = *def;
        rev.push_back(d);
        if (isRematRootFor(d, argSlots)) {   // root reached (const / baked address / invariant load)
            chainOut.assign(rev.rbegin(), rev.rend());
            return true;
        }
        if (isRematChainLink(d)) {
            cur = d.rs1;
            continue;
        }
        return false;
    }
    return false;
}

// The vector file's cheap register-only ops: scalar add, subtract and multiply, a copy, a
// conversion from an integer or between widths, a move from a GPR. None writes EFLAGS.
static bool isVectorRematFromLiveOp(Op op) {
    switch (op) {
        case Op::ADDSD_RR: case Op::SUBSD_RR: case Op::MULSD_RR:
        case Op::ADDSS_RR: case Op::SUBSS_RR: case Op::MULSS_RR:
        case Op::VADDSD_RRR: case Op::VSUBSD_RRR: case Op::VMULSD_RRR:
        case Op::VADDSS_RRR: case Op::VSUBSS_RRR: case Op::VMULSS_RRR:
        case Op::CVTSI2SD_RR: case Op::CVTSI2SS_RR: case Op::VCVTSI2SD_RR: case Op::VCVTSI2SS_RR:
        case Op::CVTSI2SD_R32_RR: case Op::CVTSI2SS_R32_RR:
        case Op::VCVTSI2SD_R32_RR: case Op::VCVTSI2SS_R32_RR:
        case Op::CVTSS2SD_RR: case Op::CVTSD2SS_RR:
        case Op::MOVQ_XR: case Op::MOVD_XR: case Op::VMOVQ_XR:
        case Op::MOVAPD_RR: case Op::MOVAPS_RR: case Op::VMOVAPD_RR: case Op::MOVSD_RR:
        case Op::COPY:
            return true;
        default:
            return false;
    }
}

bool isRematFromLiveCandidate(const Instruction& d, const Function* fn) {
    if (d.hasFlag(FLAG_NO_HOIST)) return false;
    const VReg def = InstrAccess::getDef(d);
    VRegList uses;
    InstrAccess::getUses(d, uses);
    if (uses.empty() || uses.size() > 2) return false;
    // A vector value: its inputs in either file (a conversion reads a GPR).
    if (InstrAccess::isXmmVirtual(def, fn)) {
        if (!isVectorRematFromLiveOp(d.op)) return false;
        for (VReg u : uses)
            if (u == def || !(InstrAccess::isXmmVirtual(u, fn) || InstrAccess::isGprVirtual(u, fn))) return false;
        return true;
    }
    switch (d.op) {
        case Op::LEA_R:
        case Op::ADD_RI: case Op::SUB_RI: case Op::AND_RI: case Op::OR_RI: case Op::XOR_RI:
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI:
        case Op::ADD_RR: case Op::SUB_RR: case Op::AND_RR: case Op::OR_RR: case Op::XOR_RR:
        case Op::MOV_RR: case Op::COPY: case Op::MOVX_RR:
        case Op::INC_R: case Op::DEC_R: case Op::NEG_R: case Op::NOT_R:
            break;
        default:
            return false;   // memory, calls, division, flag readers, phis: GCC refuses them too
    }
    if (!InstrAccess::isGprVirtual(def, fn)) return false;
    for (VReg u : uses)
        if (u == def || !InstrAccess::isGprVirtual(u, fn)) return false;
    return true;
}

// One form: `def` recomputed into `v`, each input with its equivalent names.
static RematFromLive rematFromLiveOf(VReg v, const Instruction& def,
                                     const std::unordered_map<VReg, const Instruction*>& defOf,
                                     const Function* fn) {
    RematFromLive form;
    form.def = def;
    form.def.rd = v;
    InstrAccess::forEachUseSlot(form.def, [&](VReg x) {
        std::vector<VReg> chain{x};
        for (int guard = 0; guard < 16; ++guard) {
            auto d = defOf.find(chain.back());
            if (d == defOf.end()) break;
            const VReg src = InstrAccess::valueCopySource(*fn, *d->second);
            if (src == NO_REG) break;
            chain.push_back(src);
        }
        form.names.push_back(std::move(chain));
    });
    return form;
}

bool rematFromLiveForm(VReg v, const std::unordered_map<VReg, const Instruction*>& defOf,
                       const Function* fn, std::vector<RematFromLive>& out) {
    out.clear();
    if (!fn) return false;
    // v's def, then, while it is a value copy, the def of what it copies: each computes
    // v's value, and the nearest whose inputs are resident is the one bound.
    VReg cur = v;
    for (int guard = 0; guard < 16; ++guard) {
        auto it = defOf.find(cur);
        if (it == defOf.end()) break;
        const Instruction& def = *it->second;
        if (isRematFromLiveCandidate(def, fn)) out.push_back(rematFromLiveOf(v, def, defOf, fn));
        cur = InstrAccess::valueCopySource(*fn, def);
        if (cur == NO_REG) break;
    }
    return !out.empty();
}

bool rematAsFlagFreeLea(Instruction& r) {
    if (r.size != 4 && r.size != 8) return false;
    const std::optional<int32_t> disp = InstrAccess::leaDisplacement(r);
    if (!disp || r.rs1 == NO_REG) return false;
    const VReg base = r.rs1;
    r.op  = Op::LEA_R;
    r.imm = 0;
    setMemOperand(r, RegAddr{base, NO_REG, 1, *disp, 0});
    return true;
}

void emitRematCloneInto(
    const InstrVec& chain,
    VReg target,
    VRegMinter& minter,
    InstrVec& out,
    VRegToVReg* prov) {
    VRegToVReg remap;
    for (size_t k = 0; k < chain.size(); ++k) {
        const Instruction& orig = chain[k];
        Instruction c = orig;             // copies op, imm, etc.
        const bool isLast = (k + 1 == chain.size());
        // A fresh intermediate keeps its class -- BOTH halves: the GPR/XMM pool
        // and the natural width. The clone recomputes exactly orig.rd's value, so
        // a narrow value stays narrow across rematerialization. That IS `mintLike`,
        // which also seeds above the physreg boundary and publishes the high-water
        // mark (vreg_minter.h). The final def writes `target`, whose class the
        // caller already owns.
        const VReg nv = isLast ? target
                       : (orig.rd != NO_REG ? minter.mintLike(orig.rd)
                                            : minter.mint(orig.size, false));
        // Provenance: this clone recomputes orig's value -> same identity.
        if (prov && nv != NO_REG && orig.rd != NO_REG && nv != orig.rd)
            (*prov)[nv] = orig.rd;
        if (c.rs1 != NO_REG) {
            auto rit = remap.find(c.rs1);
            if (rit != remap.end()) c.rs1 = rit->second;  // intra-chain wiring
        }
        if (orig.rd != NO_REG) remap[orig.rd] = nv;
        c.rd = nv;
        out.push_back(c);
    }
}

