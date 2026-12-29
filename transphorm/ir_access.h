#pragma once

// ============================================================================
// IR Access Helpers — Shared def/use/side-effect classification
// ============================================================================
//
// Provides a uniform interface for extracting register defs, uses, and
// classifying instruction side effects. Used by Liveness, ReachingDefs,
// DCE, and other analyses/transforms.
//
// Reference: reg_alloc.h buildIntervals() for the canonical def/use patterns.

#include <inphorm/instr_table.h>   // opFacts: isRdUse / isNoDef inline
#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>      // x64::isVirtualReg -- traceSsaCopyOrigin's stop

#include <transphorm/frame_slot.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/ISymbol.h>
#include <transphorm/mem_operand.h>   // MemOperand + the address functions (addrStep below calls memOperand)
#include <transphorm/op_registry.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>   // slotIsFP: a MASK slot
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

struct AsmBlockPayload;   // ir_core.h
struct PhysRegSet;        // inphorm/phys_reg_set.h
struct CFGBlock;          // cfg/cfg.h -- AddrDef only points at one
struct TypeInfo;          // type_info.h -- stackAllocType returns a pointer to one

// The address an instruction names -- MemOperand, memOperand / setMemOperand and the
// overlap queries -- is mem_operand.h; where an op keeps its base and index registers,
// and whether it touches memory, is inphorm/mem_access.h.

// Is this operand slot FLOATING-POINT (does it name a register in the XMM file)?
// The operand-shape `Cls` is the AUTHORITY; the instruction-level isRsFP/isRdFP
// flags are too coarse for a mixed-file op. A folded SSE op
// (ADDSD_RM_MEM xmm,xmm,[Gpr+Gpr*s]) has an FP rd/rs1 but a GPR memory
// base(rs2)/index(rs3), so classing those off the blanket flag reads
// xmm[base]/xmm[index] and wrongly flags a valid GPR. The flag is consulted ONLY
// for Cls::Dynamic -- the copy/move ops that are GPR-or-XMM per instance.
//
// Load-bearing for any check that compares a register INDEX: post-RA the GPR and
// XMM files SHARE the vreg index space, so `getDef(in) == 4` is true for both
// `rsp` and `xmm4`, and a check that skips this asks its question of the wrong
// register file.
// A MASK slot is neither: a caller asking this of one has no answer, and throws.
inline bool slotIsFP(const opshape::Slot& sl, bool flagFallback) {
    switch (sl.cls) {
        case opshape::Cls::Xmm:     return true;
        case opshape::Cls::Gpr:     return false;
        case opshape::Cls::Dynamic: return flagFallback;
        case opshape::Cls::Mask:    break;
    }
    throw std::logic_error("slotIsFP: a MASK slot is neither the XMM nor the GPR file");
}

// slotIsFP's three-way form: the register file of operand `r` in slot `sl` (the vector file
// is RegCls::Vec). A Dynamic slot (a COPY) takes a physical mask register's file from its
// number, else `flagFallback` decides vector or GPR as slotIsFP does.
inline RegCls slotCls(const opshape::Slot& sl, VReg r, bool flagFallback) {
    switch (sl.cls) {
        case opshape::Cls::Xmm:     return RegCls::Vec;
        case opshape::Cls::Gpr:     return RegCls::Gpr;
        case opshape::Cls::Mask:    return RegCls::Mask;
        case opshape::Cls::Dynamic:
            if (x64::isPhysicalMask(r)) return RegCls::Mask;
            return flagFallback ? RegCls::Vec : RegCls::Gpr;
    }
    throw std::logic_error("slotCls: an operand class out of range");
}


// Per-operand register constraints are in `inphorm/operand_constraints.h`,
// which exposes `inphorm::OperandConstraints` and `inphorm::OperandConstraint`
// with class-aware bitmasks indexed by `x64::RegClass`.

struct InstrAccess {

    // =========================================================================
    // Def extraction
    // =========================================================================

    // Returns the register defined by this instruction, or NO_REG.
    // For memory stores (MOV_MR, MOVSD_MR, etc.) and DROP, rd is a USE not a DEF.
    // For CMP/TEST/conditional jumps/PUSH/SCOPE/DEBUG ops, there is no def.
    static VReg getDef(const Instruction& instr);

    // =========================================================================
    // Use extraction
    // =========================================================================

    // THE enumeration of an instruction's use slots: `f` gets each one by reference
    // (`InstrT` is Instruction to rewrite, const Instruction to read). getUses collects
    // through it and applyUseRenames rewrites through it, so the two cannot disagree on
    // what a use is. A slot whose operand-shape role is `Present` (the dep-break zero
    // idiom's source, `xorps xd,xd`) is encoded but carries no value: not a use.
    template <class InstrT, class F>
    static void forEachUseSlot(InstrT& instr, F&& f) {
        const uint32_t valueless = opshape::valuelessSources(instr.op);
        // For memory stores and DROP, rd is a USE.
        if (isRdUse(instr.op) && instr.rd != NO_REG) f(instr.rd);
        if (instr.rs1 != NO_REG && (valueless & opshape::kSlotRs1) == 0) f(instr.rs1);
        if (instr.rs2 != NO_REG && (valueless & opshape::kSlotRs2) == 0) f(instr.rs2);
        // rs3: the index reg of an indexed memory-source ALU op.
        if (instr.rs3 != NO_REG && (valueless & opshape::kSlotRs3) == 0) f(instr.rs3);
        // The AVX-512 write mask (a merge-masked op's pass-through is rs1, already above).
        if (instr.mask != NO_REG) f(instr.mask);
        // CALL arguments or PHI's per-predecessor inputs -- both uses.
        for (auto& arg : instr.callArgs)
            if (arg != NO_REG) f(arg);
        if (instr.op == OpRegistry::RETURN)
            if (auto* value = instr.retValueSlot(); value && *value != NO_REG) f(*value);
        // Post-3-address, an RMW op's first source is in rs1, so rd is purely a def --
        // the invariant strict-SSA construction and chordal coloring rely on.
    }

    // Appends all registers used by this instruction to `uses`.
    static void getUses(const Instruction& instr, VRegList& uses);

    // Renaming uses across a whole CFG is applyUseRenames, cfg/cfg_access.h.

    // =========================================================================
    // Copy-chain tracing
    // =========================================================================

    // If `instr` is a VALUE-TRANSPARENT register-to-register copy (MOV_RR /
    // COPY, one source), returns its source register; otherwise NO_REG. The atom
    // behind chasing a vreg back to its origin through marshalling / IV-step
    // copies.
    //
    // `rs2 == NO_REG` is part of the test, not a formality: several passes
    // REWRITE an instruction in place into a COPY, and one that left a stale
    // second source behind would make this follow a chain that does not exist.
    // No current producer does (CSE clears rs2 explicitly; ElimRedundantExt and
    // drop elaboration rewrite MOVX_RR / MOVE_OWNERSHIP, neither of which has an
    // rs2 slot), so this guard is cheap insurance held in ONE place rather than
    // re-derived by each caller.
    static VReg copySource(const Instruction& instr);

    // copySource when the source is a VIRTUAL register, else NO_REG: the step of a walk
    // to a value's origin. A machine register is no origin: it has many defs (every
    // call's rax, every #asm output), so two `mov v, rax` would reach one name for two values.
    static VReg virtualCopySource(const Instruction& instr);

    // The zero idiom as Instr::fp_zero builds it before regalloc, its input still unset: a pure
    // def of the constant 0 (a remat root, a known constant), not yet the `xorps rd, rd` it
    // becomes once RegRewrite binds its register.
    static bool isUnboundFpZero(const Instruction& instr);

    // copySource over EVERY value-transparent move (isRegToRegMove: the SSE and
    // AVX forms as well as COPY / MOV_RR). A value walk that crosses register
    // classes wants this one; copySource stays COPY / MOV_RR because callers index
    // GPR-only tables with its result, and post-RA an XMM index reads as physical.
    static VReg moveSource(const Instruction& instr);

    // The source of a move that is the SAME VALUE as its destination, pre-regalloc, or
    // NO_REG: a COPY, or a MOV_RR that is explicitly `size == 8` (0 means UNSET before
    // regalloc, not 64-bit), between vregs of the same VRegClass (a move can cross a
    // class change, and the narrower class is what makes a spill/reload truncate). A
    // COPY is refused only for a KNOWN class change; a MOV_RR needs both classes known.
    // Both ends virtual. copySource answers "which register did this come from"; this answers
    // "may a pass treat the two names as one value". Copy-prop and SSA CSE's copy
    // look-through share it -- each half is a miscompile when missing (copy_prop.cpp).
    static VReg valueCopySource(const Function& fn, const Instruction& instr);

    // Every virtual copy edge in a CFG is forEachVirtualCopy, cfg/cfg_access.h.

    // Index of a block's EARLIEST terminator (== ins.size() if it has none).
    //
    // The insertion point for anything that must run on EVERY out-edge. Not the
    // same as "before the trailing run of terminators": a block whose tail is
    // `Jcc target ; <other> ; jmp fallthrough` leaves control at the Jcc, so
    // anything placed after it runs on the fall-through edge alone. The two agree
    // whenever terminators really are contiguous at the end, which is why scans
    // written the other way survive until some pass inserts into the tail -- drop
    // elaboration does exactly that, deliberately, to target one edge.
    //
    // An open-coded run-scan places code on one edge only -- e.g. a connect RELOAD
    // that reaches only the loop-exit edge, or a SCEV latch increment that never
    // steps on the back edge. Use this rather than writing another.
    static size_t firstTerminatorPos(const std::vector<Instruction>& ins);

    // The TYPE a STACK_ALLOC marker describes, or nullptr when `in` is not one (or
    // carries no type). Paired with `in.disp`, the object's stack offset, this is the
    // ONLY description of a stack object's interior in the IR -- `Local` slot ids are
    // byte ADDRESSES, not object numbers, so nothing else says where one object ends
    // and the next begins.
    //
    // Shared because two passes ask it and a second copy is how they would drift:
    // drop elaboration reads it to decide which slots it owns, and LICM's store
    // promotion reads it to find the slots a destructor will later read. LICM has to
    // ask from the MARKER rather than from `Function::slotLayout`, because that map
    // is published BY drop elaboration and is still empty at the earlier LICM.
    static const TypeInfo* stackAllocType(const Instruction& in);

    // Publishing a function's slot layout from these markers is publishSlotLayout,
    // cfg/cfg_access.h.

    // The VALUE a vreg names: its ultimate copy origin, plus a signature of the
    // WIDENINGS crossed to reach it. Two vregs name the same value exactly when
    // BOTH fields match.
    //
    // The signature is what makes that sound across a widen, and the distinction
    // is not pedantic: `movx(x)` is NOT `x` (the representation changed), but
    // `movx.w4s(x)` IS `movx.w4s(x)` -- so two indices that are identical
    // extensions of one value do name one address, while a sign-extend and a
    // zero-extend of the same bytes stay two values.
    //
    // A bare `VReg` return cannot express that, which is why this type exists:
    // a consumer that needs the answer from a VReg-returning walk has to re-derive
    // the walk privately.
    struct ValueOrigin {
        VReg     origin = NO_REG;
        uint32_t extSig = 0;              // 0 == no widening crossed
        bool operator==(const ValueOrigin& o) const {
            return origin == o.origin && extSig == o.extSig;
        }
        bool operator!=(const ValueOrigin& o) const { return !(*this == o); }
        // Total order so this can key an ORDERED container. LoadCSE groups its
        // candidates in a `std::map`, and the iteration order of that map decides
        // which member is kept -- so the order has to be a function of the
        // program, not of allocation addresses or hash seeds.
        bool operator<(const ValueOrigin& o) const {
            if (origin != o.origin) return origin < o.origin;
            return extSig < o.extSig;
        }
    };

    // Fold one WIDENING into an extension signature. Order-sensitive, so a
    // different width, signedness or NESTING yields a different signature and
    // those stay distinct values.
    //
    // One definition on purpose: two spellings of this formula are two things
    // that can disagree about whether one address is one address, which is the
    // exact failure this whole family exists to prevent.
    static uint32_t extendSignature(uint32_t acc, const Instruction& instr);

    // The ONE origin walk. `throughWidens` decides whether a `MOVX_RR` is a LINK
    // (its width and signedness folded into `extSig`) or a STOP.
    //
    // `findDef(reg)` returns the `const Instruction*` defining `reg` in the
    // caller's chosen scope (a loop, a block, the whole function), or nullptr
    // when there is no single such def (a phi / param / entry value). The
    // def-lookup genuinely differs per caller so it stays a callback; the walk
    // lives here. Bounded against cycles.
    //
    // Prefer the two named wrappers below to passing the bool at a call site:
    // the choice is a question about what identity MEANS to the caller, not a
    // tuning knob, and the wrapper names say which question is being asked.
    //
    // A REDUNDANT widen does not count: an extension whose operand was already extended
    // the same way from no more bytes changes nothing -- sext32(sext32(x)) IS sext32(x).
    // Signing the chain as written would make those two spellings of one value two values,
    // so a store indexed `movsxd(movsxd i)` would not MustAlias its own load indexed
    // `movsxd i`. Opposite signedness is not redundant: zext32(sext32(x)) clears
    // the upper half that sext32 filled.
    template <class FindDef>
    static ValueOrigin traceOrigin(VReg v, FindDef&& findDef, bool throughWidens) {
        ValueOrigin r;
        const Instruction* widens[32];      // outermost first
        int nWidens = 0;
        for (int guard = 0; guard < 256 && v != NO_REG; ++guard) {
            const Instruction* def = findDef(v);
            if (!def) break;
            const VReg src = copySource(*def);
            if (src != NO_REG) { v = src; continue; }
            if (throughWidens && def->op == Op::MOVX_RR && def->rs1 != NO_REG) {
                if (nWidens == 32) break;   // pathological chain: stop at this value
                widens[nWidens++] = def;
                v = def->rs1;
                continue;
            }
            break;
        }
        // Inner to outer: keep a widen only if the one inside it does not already make it
        // an identity. Then sign the survivors outermost first, the order the chain reads.
        const Instruction* kept[32];
        int nKept = 0;
        for (int i = nWidens - 1; i >= 0; --i) {
            const Instruction* w = widens[i];
            if (nKept > 0) {
                const Instruction* inner = kept[nKept - 1];
                if (inner->hasFlag(FLAG_SIGNED) == w->hasFlag(FLAG_SIGNED) &&
                    inner->extendSourceBytes() <= w->extendSourceBytes())
                    continue;
            }
            kept[nKept++] = w;
        }
        for (int i = nKept - 1; i >= 0; --i) r.extSig = extendSignature(r.extSig, *kept[i]);
        r.origin = v;
        return r;
    }

    // COPIES ONLY: a widen STOPS the walk, so the result is the widened vreg
    // itself. This is the right question for "is this the same value, UNCHANGED"
    // -- TCO stack-arg detection, the loop unroller's affine-IV recognizer, the
    // regalloc marshal-COPY hint -- where a widened value is emphatically not
    // the value it came from and must compare unequal.
    template <class FindDef>
    static VReg traceCopyOrigin(VReg v, FindDef&& findDef) {
        return traceOrigin(v, findDef, /*throughWidens=*/false).origin;
    }

    // "IS THIS THE SAME VALUE": the origin through VALUE copies only (valueCopySource). It
    // stops before a PHYSICAL source -- a physreg has many defs (every #asm block's output
    // rdx, every call's rax), so two asm blocks' `mov v, rdx` would compare equal and a
    // branch on one be folded by the other -- and before a narrow or class-changing move: a
    // 32-bit `mov` zero-extends, so `mov32 v, x` is not x, and foldTrivialPhis would read
    // `phi(mov32 x, x)` as trivial. traceCopyOrigin walks any move, which is right for
    // asking "which register did this come from".
    template <class FindDef>
    static VReg traceSsaCopyOrigin(const Function& fn, VReg v, FindDef&& findDef) {
        return traceSsaOriginVia(v, findDef,
                                 [&](const Instruction& def) { return valueCopySource(fn, def); });
    }

    // The same walk for a SCALAR FP value, across every value-transparent move between XMM
    // values (MOVSD_RR / MOVAPD_RR / COPY ...): for a scalar the low lane IS the value, so an
    // arm's `movsd m', x` hands the phi x. valueCopySource stays COPY / MOV_RR because
    // copy-prop and CSE share it, and widening it miscompiles them.
    template <class FindDef>
    static VReg traceSsaFpOrigin(const Function& fn, VReg v, FindDef&& findDef) {
        return traceSsaOriginVia(v, findDef,
                                 [&](const Instruction& def) { return fpCopySource(fn, def); });
    }

    // traceSsaFpOrigin's one step: the XMM value `def` moves unchanged, or NO_REG. Named
    // so a walk with its own stopping rule (select_sink's single-use arm chain) takes the
    // same step rather than a copy of it.
    static VReg fpCopySource(const Function& fn, const Instruction& def) {
        const VReg src = moveSource(def);
        return (src != NO_REG && isXmmVirtual(src, &fn)) ? src : NO_REG;
    }

    // One def per name (SSA): follow `step` (the source a def copies, or NO_REG to stop).
    template <class FindDef, class Step>
    static VReg traceSsaOriginVia(VReg v, FindDef&& findDef, Step&& step) {
        for (int guard = 0; guard < 256 && v != NO_REG; ++guard) {
            const Instruction* def = findDef(v);
            if (!def) break;
            const VReg src = step(*def);
            if (src == NO_REG) break;
            v = src;
        }
        return v;
    }

    // "Is `v` just `target`, re-extended?" -- `v` reaches `target` through copies and
    // WIDENING extensions (MOVX_RR from 1..4 bytes) only. The copy rule is the caller's:
    // `valueCopiesOnly` crosses valueCopySource moves (the two names are one 64-bit value),
    // otherwise any moveSource move (fine for a caller that reads the result no wider than
    // the narrowest widen). `crossJoinPhis` also crosses a phi every input of which reaches
    // `target` this way -- an index used in one arm of a branch widens its variable in
    // that arm only, and the join merges two names of one number. Reports the narrowest
    // widen crossed (0: none) and its signedness, and whether the widens mixed signedness.
    // NOT traceValueOrigin, which hashes widths for EQUALITY and cannot yield a minimum.
    // Shared by foldTrivialPhis (a phi's self-carry) and NarrowIvRecurrence (`++i`'s operand).
    struct WidenChain {
        bool reaches = false;
        int narrowest = 0;
        bool isSigned = false;
        bool mixedSign = false;
    };
    template <class FindDef>
    static WidenChain traceWidenChain(const Function& fn, VReg v, VReg target, FindDef&& findDef,
                                      bool valueCopiesOnly, bool crossJoinPhis) {
        WidenChain wc;
        bool sawWiden = false;
        VReg onPath[16];
        int pathLen = 0;
        struct Walk {
            static bool reach(const Function& fn, VReg cur, VReg target, FindDef& findDef,
                              bool valueCopiesOnly, bool crossJoinPhis, int depth, WidenChain& wc,
                              bool& sawWiden, VReg* onPath, int& pathLen) {
                for (; depth < 16 && cur != NO_REG; ++depth) {
                    if (cur == target) return true;
                    const Instruction* d = findDef(cur);
                    if (!d) return false;
                    const VReg cs = valueCopiesOnly ? valueCopySource(fn, *d) : moveSource(*d);
                    if (cs != NO_REG) { cur = cs; continue; }
                    if (d->op == Op::MOVX_RR && d->rs1 != NO_REG && !d->isRdFP()) {
                        const int w = d->extendSourceBytes();
                        if (w < 1 || w > 4) return false;
                        const bool s = d->hasFlag(FLAG_SIGNED);
                        if (sawWiden && s != wc.isSigned) wc.mixedSign = true;
                        wc.isSigned = s;
                        wc.narrowest = sawWiden ? std::min(wc.narrowest, w) : w;
                        sawWiden = true;
                        cur = d->rs1;
                        continue;
                    }
                    if (crossJoinPhis && d->op == OpRegistry::PHI && !d->callArgs.empty()) {
                        for (int k = 0; k < pathLen; ++k) if (onPath[k] == cur) return false;
                        if (pathLen >= 16) return false;
                        onPath[pathLen++] = cur;
                        bool all = true;
                        for (VReg in : d->callArgs)
                            if (!reach(fn, in, target, findDef, valueCopiesOnly, crossJoinPhis,
                                       depth + 1, wc, sawWiden, onPath, pathLen)) {
                                all = false;
                                break;
                            }
                        --pathLen;
                        return all;
                    }
                    return false;
                }
                return false;
            }
        };
        wc.reaches = Walk::reach(fn, v, target, findDef, valueCopiesOnly, crossJoinPhis, 0, wc,
                                 sawWiden, onPath, pathLen);
        return wc;
    }

    // COPIES AND WIDENS: the right question for ADDRESS identity, where two
    // identical extensions of one value are one address. See ValueOrigin.
    template <class FindDef>
    static ValueOrigin traceValueOrigin(VReg v, FindDef&& findDef) {
        return traceOrigin(v, findDef, /*throughWidens=*/true);
    }

    // A whole memory address in ONE canonical spelling.
    //
    // `[base + index*scale + byteOffset]`, where a constant addend has been folded
    // OUT of the index and INTO byteOffset, multiplied by the scale, and a scaling
    // shift has been folded out of the index and into the scale. Two spellings of
    // one address therefore compare equal as a struct, with no ordering assumption
    // about which pass ran.
    //
    // The byte offset is what matters (the design is `LoopCarriedLoad`'s): a
    // constant offset can sit in EITHER half of an address -- in the index
    // (`[p + (iv-1)*4]`) or in the displacement (`[p + iv*4 - 4]`) -- and
    // foldAddressModes MOVES it from the first form to the second. Comparing the
    // halves separately sees one address as two. Normalizing to bytes makes the
    // spellings equal BY CONSTRUCTION, so nothing downstream depends on where in
    // the pipeline it runs -- unlike the widen walk in canonicalizeIndexScale,
    // which has to guarantee an ordering.
    struct AddrOrigin {
        ValueOrigin base;
        ValueOrigin index;                // index.origin == NO_REG when unindexed
        uint8_t     scale      = 0;
        int64_t     byteOffset = 0;
        uint8_t     size       = 0;
        // THE BASE OF A SLOT-FORM ADDRESS, which has no base REGISTER to trace. A
        // frame-slot access names its stack object with a packed FrameSlotId and
        // carries no `base` vreg at all, so without this every slot-form address in a
        // function shares one identity: `base` is NO_REG for all of them. -1 when the
        // address is register-based, which is what keeps the two families from ever
        // comparing equal to each other.
        int32_t     frameSlot  = -1;
        // The REGISTER the canonical address is relative to: `baseReg + index*scale +
        // byteOffset` is the address, where `base` is only its identity (traced further,
        // through widens). A pass REBUILDING an access from this struct needs it, since a
        // constant folded off the base now sits in byteOffset. Not part of the identity.
        VReg        baseReg    = NO_REG;
        // The displacement relative to baseReg: equal to byteOffset unless a slot LEA
        // was folded into frameSlot, whose within-slot offset is then in byteOffset but
        // already inside baseReg's value. Not part of the identity.
        int64_t     baseRegOffset = 0;
        bool operator==(const AddrOrigin& o) const {
            return base == o.base && index == o.index && scale == o.scale &&
                   byteOffset == o.byteOffset && size == o.size &&
                   frameSlot == o.frameSlot;
        }
        bool operator!=(const AddrOrigin& o) const { return !(*this == o); }
        // Total order, for the same reason ValueOrigin has one: LoadCSE groups in
        // a `std::map` and the iteration order decides which member survives, so
        // it must be a function of the program and not of hash seeds.
        bool operator<(const AddrOrigin& o) const {
            if (!(base  == o.base))  return base  < o.base;
            if (!(index == o.index)) return index < o.index;
            if (scale != o.scale)           return scale < o.scale;
            if (byteOffset != o.byteOffset) return byteOffset < o.byteOffset;
            if (size != o.size)             return size < o.size;
            return frameSlot < o.frameSlot;
        }
    };

    // ONE LINK OF AN ADDRESS'S DERIVATION. Every walk that asks which object an address
    // points into -- traceAddrOrigin (value identity), the MemoryLocation walk (alias),
    // MemorySSA's slot-escape derivation -- steps with this, so a pointer one of them
    // derives from a stack slot is one the others derive from it too. Walks that follow
    // different subsets of these instructions miscompile: if escape counts
    // `copy(lea buf) + k` as derived from `buf` but the location walk cannot place it,
    // alias() calls the unescaped slot and that pointer disjoint, and LICM keeps `buf`
    // in registers past a loop reading it.
    //
    // A definition as a walk sees it: the instruction and, for a walk that resolves
    // operands by reaching definitions, where it is.
    struct AddrDef {
        const Instruction* in = nullptr;
        const CFGBlock* blk = nullptr;
        size_t idx = 0;
    };
    struct AddrStep {
        enum class Kind : uint8_t {
            Stop,       // not an address derivation: the address is rooted here
            Through,    // the address is `next + offset`
            Slot,       // the address is a frame slot's, `offset` bytes into it
            Indexed,    // the address is `next + index*scale + offset`
        };
        Kind    kind   = Kind::Stop;
        VReg    next   = NO_REG;
        int64_t offset = 0;
        int32_t slot   = -1;
        VReg    index  = NO_REG;
        uint8_t scale  = 0;
    };

    // `lookup(v, user)` returns the one definition of `v` that reaches `user`, or an
    // empty AddrDef when there is none, several, or `v` arrives at the function. An SSA
    // walk ignores `user`; a reaching-definitions walk resolves at its position.
    //
    // Only a pointer-width result is a link: a 32-bit move or add truncates, so its
    // result is not the address it was computed from.
    template <class Lookup>
    static AddrStep addrStep(const AddrDef& d, Lookup&& lookup) {
        return addrStepAt(d, lookup, 0);
    }

    // addrStep at `depth` links into an ADD_RR operand probe. The probe recurses back
    // into this function, so the bound has to travel with it: restarted at each add, a
    // chain of adds whose definitions cycle (a loop-carried pointer bump) never ends.
    template <class Lookup>
    static AddrStep addrStepAt(const AddrDef& d, Lookup&& lookup, int depth) {
        AddrStep s;
        const Instruction& in = *d.in;
        if (in.op == Op::LEA_R) {
            const MemOperand a = memOperand(in);
            if (const SlotAddr* sa = std::get_if<SlotAddr>(&a)) {
                s.kind   = AddrStep::Kind::Slot;
                s.slot   = static_cast<int32_t>(sa->slot.raw);
                s.offset = sa->offset;
                return s;
            }
            const RegAddr& r = std::get<RegAddr>(a);
            if (r.base == NO_REG) return s;          // rip-relative / absolute
            s.next   = r.base;
            s.offset = r.disp;
            if (r.index == NO_REG) { s.kind = AddrStep::Kind::Through; return s; }
            s.kind  = AddrStep::Kind::Indexed;
            s.index = r.index;
            s.scale = r.scale ? static_cast<uint8_t>(r.scale) : 1;
            return s;
        }
        if (in.operandBytes() != 8 || in.isRdFP()) return s;
        if (const VReg src = copySource(in); src != NO_REG) {
            s.kind = AddrStep::Kind::Through;
            s.next = src;
            return s;
        }
        if ((in.op == Op::ADD_RI || in.op == Op::SUB_RI) && in.rs1 != NO_REG) {
            s.kind   = AddrStep::Kind::Through;
            s.next   = in.rs1;
            s.offset = in.op == Op::ADD_RI ? in.imm : -in.imm;
            return s;
        }
        if (in.op == Op::ADD_RR && in.rs1 != NO_REG && in.rs2 != NO_REG) {
            // WHICH OPERAND IS THE POINTER is not guessable, and guessing roots the
            // address at an index. The side whose derivation reaches an address
            // formation (an LEA) is the base; failing that, a shifted side is the index
            // of the other. Both or neither: no answer, so no link.
            const bool a1 = derivesFromLea(in.rs1, d, lookup, depth + 1);
            const bool a2 = derivesFromLea(in.rs2, d, lookup, depth + 1);
            VReg base = NO_REG;
            if (a1 != a2) {
                base = a1 ? in.rs1 : in.rs2;
            } else if (!a1) {
                const bool sh1 = isShiftedValue(in.rs1, d, lookup);
                const bool sh2 = isShiftedValue(in.rs2, d, lookup);
                if (sh1 != sh2) base = sh1 ? in.rs2 : in.rs1;
            }
            if (base == NO_REG) return s;
            s.kind  = AddrStep::Kind::Indexed;
            s.next  = base;
            s.index = base == in.rs1 ? in.rs2 : in.rs1;
            s.scale = 1;
            return s;
        }
        return s;
    }

    // Does `v`'s derivation reach an address formation (an LEA, slot or register)?
    template <class Lookup>
    static bool derivesFromLea(VReg v, const AddrDef& user, Lookup&& lookup, int depth) {
        if (v == NO_REG || depth > 8) return false;
        const AddrDef d = lookup(v, user);
        if (!d.in) return false;
        if (d.in->op == Op::LEA_R) return true;
        const AddrStep s = addrStepAt(d, lookup, depth);
        if (s.kind != AddrStep::Kind::Through && s.kind != AddrStep::Kind::Indexed) return false;
        return derivesFromLea(s.next, d, lookup, depth + 1);
    }

    // Is `v`, through pointer-width copies, a left shift -- the scaled index of an add?
    template <class Lookup>
    static bool isShiftedValue(VReg v, const AddrDef& user, Lookup&& lookup) {
        AddrDef at = user;
        for (int depth = 0; depth < 8 && v != NO_REG; ++depth) {
            const AddrDef d = lookup(v, at);
            if (!d.in) return false;
            if (d.in->op == Op::SHL_RI) return true;
            if (d.in->operandBytes() != 8) return false;
            v  = copySource(*d.in);
            at = d;
        }
        return false;
    }

    // Canonicalize the address operand of a memory instruction.
    //
    // Decoded through memOperand rather than hand-picked fields, because WHICH field
    // holds the base is op-determined (a store bases in rd, a read-modify-write
    // indexes in rs3).
    template <class FindDef>
    static AddrOrigin traceAddrOrigin(const Instruction& in, FindDef&& findDef) {
        AddrOrigin a;
        a.size       = in.size;
        // A SLOT-FORM ADDRESS IS (object, offset within it), and reading the slot as
        // a byte offset conflates every field of one stack object: the identity is
        // (frameSlot, offset), with no displacement at all. Otherwise preloads of
        // `[slot +0]`, `[slot +8]` and `[slot +336]` (an iterator's node, pos and
        // depth) key identically -- `base` is NO_REG for all of them and `disp` is the
        // same slot id -- and LoadCSE collapses them into one load.
        const MemOperand addr = memOperand(in);
        VReg b = NO_REG;
        VReg idx = NO_REG;
        if (const SlotAddr* s = std::get_if<SlotAddr>(&addr)) {
            a.frameSlot  = static_cast<int32_t>(s->slot.raw);
            a.byteOffset = s->offset;
        } else {
            const RegAddr& r = std::get<RegAddr>(addr);
            a.scale      = static_cast<uint8_t>(r.scale);
            a.byteOffset = r.disp;
            b   = r.base;
            idx = r.index;
        }
        return traceAddrOriginFrom(a, b, idx, findDef);
    }

    // The same origin for an address a register holds: a block op's (MEM_ZERO / MEM_FILL /
    // MEM_COPY), which names its memory by rs1 (and MEM_COPY's source by rs2), not by a memory
    // operand. `size` is 0: a block's extent does not fit the field, and its caller has it.
    template <class FindDef>
    static AddrOrigin traceRegAddrOrigin(VReg reg, FindDef&& findDef) {
        return traceAddrOriginFrom(AddrOrigin{}, reg, NO_REG, findDef);
    }

    // traceAddrOrigin's walk from the decoded operand: `a` holds the operand's own scale, offset
    // (and slot, for a slot-form operand), `b` and `idx` its base and index registers.
    template <class FindDef>
    static AddrOrigin traceAddrOriginFrom(AddrOrigin a, VReg b, VReg idx, FindDef&& findDef) {
        // The BASE through addrStep. A constant off it belongs in the byte offset (two
        // inlined `len`s each compute `p - 8`); a base that IS a stack object's address
        // names that object (two `lea v, [slot]` of one struct, left apart by CSE); a
        // computed `[p + (i << 2)]` is the indexed `[p + i*4]` (two loads of `a[mid]`
        // before FoldAddrModes). Only one index: a second one ends the walk.
        auto lookup = [&](VReg v, const AddrDef&) { return AddrDef{findDef(v)}; };
        int64_t slotFolded = 0;
        bool viaSlot = false;
        for (int depth = 0; depth < 8 && b != NO_REG; ++depth) {
            const Instruction* d = findDef(b);
            if (!d) break;
            const AddrStep st = addrStep(AddrDef{d}, lookup);
            if (st.kind == AddrStep::Kind::Slot) {
                a.frameSlot = st.slot;
                slotFolded  = st.offset;
                a.byteOffset += st.offset;
                viaSlot = true;
                break;
            }
            if (st.kind == AddrStep::Kind::Indexed) {
                if (idx != NO_REG) break;
                idx     = st.index;
                a.scale = st.scale;
            } else if (st.kind != AddrStep::Kind::Through) {
                break;
            }
            a.byteOffset += st.offset;
            b = st.next;
        }
        a.baseReg    = b;
        a.base       = viaSlot ? ValueOrigin{} : traceValueOrigin(b, findDef);

        // ONE loop for both folds, and the addend is scaled BY THE SCALE AS IT
        // STANDS when it is folded. That is what makes the two orders converge:
        //   `(i<<2) + 4` at scale 1 -> fold the add first (byteOffset += 4*1),
        //                              then the shift (scale 1 -> 4)
        //   `(i+1)<<2` at scale 1   -> fold the shift first (scale 1 -> 4),
        //                              then the add (byteOffset += 1*4)
        // Both land on `[base + i*4 + 4]`.
        for (int depth = 0; depth < 8 && idx != NO_REG; ++depth) {
            const Instruction* d = findDef(idx);
            if (!d) break;
            const VReg src = copySource(*d);
            if (src != NO_REG) { idx = src; continue; }
            // FULL-WIDTH ONLY, and a soundness guard rather than a tuning choice.
            // The SIB index is used at 64 bits, so a 32-bit `shl` TRUNCATES and a
            // 32-bit `add` WRAPS: `(i << 2)` or `(i + 1)` computed at 32 bits is
            // not the same value at 64. Folding either together would let two
            // DIFFERENT addresses compare equal, and callers use that answer to
            // authorize forwarding a store to a load -- a miscompile, not a missed
            // optimization.
            if (d->size != 8) break;
            const int64_t sc = a.scale ? a.scale : 1;
            if (d->op == Op::ADD_RI && d->rs1 != NO_REG) {
                a.byteOffset += d->imm * sc; idx = d->rs1; continue;
            }
            if (d->op == Op::SUB_RI && d->rs1 != NO_REG) {
                a.byteOffset -= d->imm * sc; idx = d->rs1; continue;
            }
            uint32_t mult = 0;
            if (d->op == Op::SHL_RI && d->imm >= 0 && d->imm <= 3)
                mult = 1u << static_cast<uint32_t>(d->imm);
            else if (d->op == Op::IMUL_RI &&
                     (d->imm == 1 || d->imm == 2 || d->imm == 4 || d->imm == 8))
                mult = static_cast<uint32_t>(d->imm);
            if (!mult || d->rs1 == NO_REG) break;
            const uint32_t combined = static_cast<uint32_t>(sc) * mult;
            if (combined != 1 && combined != 2 && combined != 4 && combined != 8) break;
            a.scale = static_cast<uint8_t>(combined);
            idx = d->rs1;
            continue;
        }
        // WIDENS LAST, for the reason the loop above stops at one: a constant or a
        // scale folded out from UNDER a crossed widen is not the same value
        // (`movx.w4s(i + 1)` is not `movx.w4s(i) + 1` when the 32-bit add wrapped).
        // Running this after means no fold can happen below a widen -- such an
        // index simply keeps the answer it had, the conservative direction.
        a.index = traceValueOrigin(idx, findDef);
        a.baseRegOffset = a.byteOffset - slotFolded;
        return a;
    }

    // CFG-edge enumeration for terminator instructions. Invokes `f(target)`
    // exactly once per successor block :
    //   - single-target jumps (JMP, fused Jcc) : the targetBlock
    //   - multi-target dispatch (SWITCH_BR) : the default (instr.targetBlock)
    //     plus every switchCases[k].target in source order
    //   - non-terminator instructions : no-op
    // Single chokepoint for any CFG pass that walks successors at the
    // instruction level rather than via block->successors.
    template <typename F>
    static void forEachSuccessor(const Instruction& instr, F&& f) {
        if (instr.op == OpRegistry::SWITCH_BR) {
            if (instr.targetBlock()) f(instr.targetBlock());
            for (const auto& c : instr.switchCases()) {
                if (c.target) f(c.target);
            }
            return;
        }
        if (isJumpOp(instr.op) && instr.targetBlock()) {
            f(instr.targetBlock());
        }
    }

    // Returns the XMM register defined by this instruction, or NO_REG.
    //
    // getDef()/getUses() are register-CLASS-agnostic: post-regalloc, GPR
    // (RAX..R15) and XMM (xmm0..15) share the physreg index space 0..15, and
    // FP memory ops mix an XMM value/dest operand with GPR address operands in
    // the same rs1/rs2/rs3 slots (e.g. `MOVSD_RM xmm, [gpr_base + gpr_idx*8]`).
    // A pass that reasons per-class (the XMM copy-propagation arm of the
    // peephole) therefore cannot use getDef() — it must know which operand is
    // the XMM one. This encodes that mapping. It is the authoritative XMM-def
    // classifier and mirrors reg_alloc.cpp::rewriteXmmBlock's per-op operand
    // handling; keep the two in sync. A CALL's def is its callResult, an XMM def
    // when the result is FP (getGprDef's other half); the legacy allocator, which
    // runs after CC lowering, takes the result from the COPY instead and skips it.
    static VReg getXmmDef(const Instruction& instr);
    // Whether this instruction does VECTOR work: it defines an XMM-file register at a vector
    // width (16, 32 or 64 bytes), not a scalar in the low lane, and is not a zeroing (asked
    // before register allocation: isUnboundFpZero). What makes a loop a vector
    // loop to the passes that treat those first.
    static bool definesVector(const Instruction& instr);

    // Returns the GPR register defined by this instruction, or NO_REG. The
    // mirror of getXmmDef, and the ONLY correct way to ask "does this define
    // GPR r" -- never `getDef(instr) == r` against a GPR.
    //
    // getDef is class-agnostic and a CALL's def is its callResult, whose rd is
    // NO_REG (so isRdFP() is false) even when the result is an XMM register.
    // Post-RegRewrite GPR and XMM share the index space 0..15, so a raw
    // `getDef(call fp_fn -> XMM6) == 6` compares equal to GPR 6 == RSI -- a
    // deadness scan then reads an FP call result as a GPR redefinition, or a
    // physical-liveness KILL set kills a live callee-saved register. The
    // interpreter guards the same aliasing at the CALL arm of op_registry.
    // Keep the rule here, in one place. A mask def (KMOVQ k, ...) is not one: getMaskDef.
    static VReg getGprDef(const Instruction& instr);
    // The mask register this instruction defines (an AVX-512 opmask),
    // or NO_REG: the third file's def classifier beside getGprDef / getXmmDef.
    static VReg getMaskDef(const Instruction& instr);

    // Appends the XMM-class register USES of this instruction to `uses` (the
    // companion to getXmmDef). Like getXmmDef, this exists because getUses()
    // is class-agnostic and FP memory ops carry GPR address regs in the same
    // rs1/rs2/rs3 slots as XMM value regs. Covers reg-reg moves (source),
    // SSE arith / compares (both source operands), SSE stores (the value
    // operand), and XMM->GPR / float-narrowing conversions. SSE loads have no
    // XMM use (their address regs are GPR; the XMM operand is the rd def).
    static void getXmmUses(const Instruction& instr, VRegList& uses);

    // Every register use of `instr`, BOTH classes, appended to `uses`. Exactly
    // `getUses` followed by `getXmmUses`. A caller that pairs the two itself is one edit away from pairing only one
    // of them, and that miss is SILENT: a GPR-only walk over FP code simply sees
    // an instruction with no operands rather than failing.
    static void getAllUses(const Instruction& instr, VRegList& uses);

    // After allocation: does `in` read or write GPR `r`, as an operand or as one of its
    // opcode's fixed registers (IDIV's RAX / RDX, a shift's RCX, a call's clobbers)? A use
    // of XMM<r> is not one (the classes share 0..15: `vucomisd xmm1, xmm0` does not read
    // RAX); a call's FP result in XMM<r> still answers yes, which errs toward "touched".
    // `scratch` is the caller's, reused across a scan. NOT covered: the registers a call
    // reads for its arguments and an ASM_BLOCK writes (asmWrittenRegs); a scan that can
    // meet either asks about them itself.
    static bool touchesGprReg(const Instruction& in, VReg r, VRegList& scratch);

    // The physical registers an ASM_BLOCK WRITES -- its out() outputs plus its clobber()
    // list, of every file. Empty for any non-ASM_BLOCK. These live in the host Function's
    // `asmBlockPayload`, NOT in the EncoderInstruction, so the table-driven
    // `inphorm::implicitDefs` and the single-vreg `getDef`/`getXmmDef` never surface them.
    // ANY pass that tracks per-physreg forward state -- peephole Pass 5 (upper-32-zero /
    // sign-canonical) and Pass 6 (copy-prop equivalence) -- MUST invalidate these registers
    // at an ASM_BLOCK, or it will carry a pre-asm reg fact across the block and misuse it on
    // the asm's output (dropping the marshal-out). One source of truth so no such pass can
    // miss the asm's defs.
    static PhysRegSet asmWrittenRegs(const Instruction& instr, const Function& fn);

    // EVERY physical register this ONE instruction writes, of every file: its `rd` /
    // XMM def when that lands on a physical register, the opcode table's implicit
    // defs, and an ASM_BLOCK's outputs+clobbers. The union of the four questions a
    // caller has to ask to know "is physreg P still the value I think it is after
    // this instruction".
    //
    // One function because asking three of the four is silently wrong and looks right.
    // Inferring availability from the absence of an in-loop VREG def instead is sound
    // for vregs and false for a physreg: a clone of `mov rcx, rax` could reach a
    // preheader ABOVE the ASM_BLOCK that writes RAX and read it undefined.
    //
    // NOT a substitute for `callClobbersGprReg`: a CALL's clobbers come from the
    // opcode table here, which is the conservative whole-caller-saved answer. A
    // caller wanting the per-callee truth still asks that.
    //
    // It includes the stack probe the JIT emits ahead of a large frame's prologue (below),
    // which is not in the IR: a clobber mask missing its registers let a caller keep a value
    // in R11 across a call to a function with a frame over a page (2026-12-08).
    static PhysRegSet writtenPhysRegs(const Instruction& instr, const Function& fn);

    // The JIT emits a stack probe ahead of a prologue's `sub rsp, N` whose N is over one page
    // (jit_emitter_self.cpp, emit_stack_probes): it touches each page of the frame in turn, as
    // Windows' guard page and Linux's stack-clash protection require. Whether `instr` gets one,
    // and the registers the probe writes.
    static constexpr int64_t kStackProbePage = 4096;
    static bool getsStackProbe(const Instruction& instr);
    static PhysRegSet stackProbeWrites();

    // The register a call or tail jump through the dispatch table loads its target into
    // (emit_lower_runtime_ops.cpp: lower_call_direct, lower_tail_jmp). Whether a call goes
    // through the table or direct is decided at emit time, after its caller was allocated,
    // so every clobber mask counts it (computeClobberMasks).
    static constexpr VReg kCallDispatchScratch = physGpr(x64::R10);

    // Does `in` REALLY clobber GPR physreg P? `inphorm::implicitOperands`
    // answers per OPCODE -- for a CALL that is the whole caller-saved set --
    // which is the conservative answer, not the true one. At -O2 under
    // `ipa-clobber` a direct CALL's callee carries a computed `clobberMask`,
    // and honouring it is what lets a value stay in a volatile register across
    // a call it provably survives (gcc gets the same from -fipa-ra).
    //
    // EVERY post-RA question of the shape "the call clobbers P, therefore ..."
    // must ask THIS rather than the opcode table. Answering "clobbered" for a
    // register the callee preserves costs a pointless save/restore pair;
    // answering "dead" for a live one deletes its producer.
    static bool callClobbersGprReg(const Instruction& in, VReg P);
    // ... and XMM physreg P: the callee's computed clobberMask under the same conditions,
    // else every XMM the ABI does not preserve. Both throw for a mask register.
    static bool callClobbersXmmReg(const Instruction& in, VReg P);
    // ... and mask physreg P: the callee's clobberMask under the same conditions, else every
    // one (k0..k7 are all caller-saved).
    static bool callClobbersMaskReg(const Instruction& in, VReg P);
    // Every register call `in` clobbers by the three questions above, across all files: what
    // its caller's allocation assumed the call destroys.
    static PhysRegSet callSiteClobbers(const Instruction& in);
    // writtenPhysRegs with a call's table clobbers (the ABI's worst case) replaced by its site
    // clobbers (narrower only for a CALL to a masked callee): what the instruction changes as
    // its function's allocation assumed. A function's
    // clobber mask is the union of these, so a call to a callee that preserves a register does
    // not take it from the caller's mask.
    static PhysRegSet siteWrittenPhysRegs(const Instruction& instr, const Function& fn);

    // The callee whose COMPUTED clobber set (Function::clobberMask) applies to a call
    // through `ct`, or null when only the ABI's conservative answer does: not a Phorm FUNCTION
    // (`function` is a union arm, see linkedFunction), or its mask not computed yet. Which ops
    // count as a call through `ct` is the caller's decision (CALL only, or a tail JMP too).
    // While a flooded function's pipeline runs on this thread, also null for a callee outside
    // its drive list (setMaskCallees).
    static const Function* clobberMaskCallee(const CallableInfo* ct);

    // The callees whose masks the pipeline running on this thread may consult, sorted; null
    // for no restriction. Returns the previous set, for the caller to restore. runPipeline
    // installs a flooded function's drive list, every member driven to completion first: any
    // OTHER callee's mask may or may not be published yet when it is read, which would make
    // the allocation depend on thread timing (a destructor call that a DROP becomes
    // mid-pipeline is in no flood-time list).
    static const std::vector<const Function*>* setMaskCallees(const std::vector<const Function*>* sorted);

    // Ground-truth "is this body post-regalloc?" check. Returns the first VIRTUAL register
    // (>= NUM_GPRS) defined or used anywhere in `fn`, or NO_REG if the whole body is physical.
    // A serialized / materialized / served function body MUST be post-regalloc; a surviving
    // virtual register means the per-function backend never ran on it (e.g. a serve-before-
    // pipeline race) and it will null-base-deref at run time -- the [BADADDR] class of crash,
    // far from the origin. This detects it AT the origin. `outInstr` receives the offending
    // instruction (nullptr if none) for a precise diagnostic. getDef/getUses are class-agnostic
    // (GPR + XMM share the 0..15 physreg space), so this covers both register classes.
    static VReg firstVirtualReg(const Function& fn, const Instruction*& outInstr);

    // =========================================================================
    // Side effect classification
    // =========================================================================

    // Returns true if the instruction has side effects (cannot be eliminated
    // even if its result is unused). An op that may FAULT (InstrDesc::may_trap)
    // counts: deleting a division by zero deletes the crash the program would
    // have had. Such an op stays pure for reuse and folding; LICM's speculative
    // tier (isSpeculativeHoistOp) already leaves it out.
    static bool hasSideEffects(Op op);

    // Returns true if the instruction is pure: no side effects AND no memory writes.
    // Stricter than !hasSideEffects() — excludes memory loads too.
    static bool isPure(Op op);

    // Does this instruction only build or tear down the function's OWN FRAME --
    // the prologue/epilogue set: ALLOC_LOCALS, STACK_ALLOC, PUSH_R / POP_R, the
    // RBP derivation, and the RSP adjust (framed or frameless)?
    //
    // Takes the whole Instruction rather than just the Op, because three of
    // these are frame management only by virtue of their DESTINATION REGISTER:
    // a SUB_RI on RSP is the frame, on anything else it is arithmetic.
    //
    // Worth naming because frame traffic is INVISIBLE OUTSIDE THE CALL. It
    // writes memory, and `hasSideEffects` correctly says so, but no caller can
    // observe any of it -- so a pass asking "does this function affect
    // anything a caller could see" must answer no, and without this every
    // non-leaf function trivially answers yes on its prologue alone.
    static bool isFrameManagement(const Instruction& in);

    // =========================================================================
    // Side effects -- call-site classification
    // =========================================================================

    // True iff this opcode emits a call into a function whose ABI clobbers
    // the full set of caller-saved registers — CALL / CALL_INDIRECT plus
    // DROP and CORO_YIELD (which lower to destructor / phorm_free /
    // phorm_coro_yield calls). Use this anywhere a pass needs "is there a
    // call between here and there" — e.g. deciding which vregs must land
    // in callee-saved registers. (`inphorm::implicitDefs(I, GPR)` also
    // flags shift/div ops, but those clobber a *specific* register, not
    // the whole caller-saved set, so they're not call sites for this
    // purpose.)
    static bool isFullClobberCall(Op op);

    // Does this op destroy every mask register (k0..k7, all caller-saved)? A full-clobber call,
    // and an #asm block: one cannot name a k register yet, and a
    // CALL inside it destroys them all, so every block is taken to.
    static bool clobbersMaskFile(Op op);

    // A merge-masked op: a k mask, not zeroing, and a register result,
    // so the lanes its mask skips keep rs1 -- lowered `mov rd, rs1 ; op{k} rd, ...`, an FMA in
    // its 231 form, rd never on another source. Not a store (rd its base: it writes only the
    // mask's lanes of memory); a masked load is zeroing, so not one either; nor a select by a k
    // register (VBLENDM*: rs1 is its own operand, every lane written).
    static bool isMergeMasked(const Instruction& instr);

    // Does this instruction destroy the UPPER halves of every ymm register? An ABI call
    // boundary (no register keeps a ymm upper half across one) or a VZEROUPPER, which
    // zeroes them while leaving every low 128 bits -- and so every scalar and 16-byte
    // value -- intact; so does a MEM_COPY or MEM_ZERO of a size its ymm tier lowers, which
    // ends in one, and an #asm block of `fn` holding one, whatever its pins name. A 32-byte
    // value live across one must be kept in memory.
    static bool clobbersYmmUpperHalves(const Function* fn, const Instruction& instr);

    // What an #asm block leaves of the ymm upper halves: its last instruction that writes
    // a register wider than an xmm dirties them, a VZEROUPPER after that cleans them.
    enum class UpperHalves : uint8_t { Untouched, Dirtied, Cleaned };
    static UpperHalves asmUpperHalves(const AsmBlockPayload& pl);

    // Do this instruction's implicit defs include every caller-saved vector register --
    // an ABI call's clobber set, which no vector value survives?
    static bool clobbersCallerSavedVectors(const Instruction& in);

    // =========================================================================
    // Utility
    // =========================================================================

    // Does this MOV_RR move a whole register width (`size` unset or 8)?
    //
    // THIS IS NOT A LICENCE TO SUBSTITUTE THE SOURCE FOR THE DESTINATION. It
    // answers a width question only, and it is the test peephole's POST-regalloc
    // physreg-equivalence passes want. A MOV_RR passing it is still NOT a pure
    // value copy the way `Op::COPY` is: copy propagation that accepts one
    // miscompiles at both `size == 0` and `size == 8`. `Op::COPY`
    // is the marker for a copy that may be propagated; MOV_RR is a sized move
    // and carries more than its value.
    //
    // The register-CLASS test is left to the caller: peephole's two uses require
    // physical registers. Only the op+width question is shared, so only that is
    // here.
    static bool isFullWidthMovRR(const Instruction& instr);

    // The displacement a `lea` would add for an add / sub of an immediate or an inc / dec
    // (`sub r, imm` is `+ -imm`), or nullopt for any other op or one that does not fit a
    // disp32 -- `sub r, -2^31` adds 2^31. The width question (lea has no 8- or 16-bit
    // destination) is the caller's.
    static std::optional<int32_t> leaDisplacement(const Instruction& instr);

    // `v` as an operation `size` bytes wide holds it: its low `size` bytes, sign-extended.
    // What an immediate folded at that width must be (a 4-byte `x + 0x80000002` is
    // `x - 2147483646`), before asking whether it fits one.
    static int64_t wrapToWidth(uint64_t v, uint8_t size);

    // The vreg watermark of a CFG (computeMaxVReg, firstFreshVReg) is cfg/cfg_access.h.

    // Is rd a USE rather than a DEF for this op?
    // Memory stores (MOV_MR family) use rd as the base address; DROP uses
    // rd as the value to drop. Public so SSA-construction primitives can
    // share the predicate instead of duplicating the case list — keep
    // this in sync with `getDef` and `getUses` in ir_access.cpp.
    static bool isRdUse(Op op) { return (opFacts(op) & kOpRdUse) != 0; }

    // Does this op define no register at all?
    static bool isNoDef(Op op) { return (opFacts(op) & kOpNoDef) != 0; }

    // A COMPARE: CMP/TEST in every operand form. It writes only the flags, even in
    // the memory forms that carry their base in rd -- which is why `isMemStore`
    // (base in rd) and `hasSideEffects` (flag writes count) both say otherwise.
    static bool isCompareOnly(Op op);

    // A FLOAT compare (UCOMISD / UCOMISS, legacy or VEX): flags only, from two registers.
    static bool isFpCompareOnly(Op op);

    // An integer SUM link: `+ imm` (ADD_RI), `+ reg` (ADD_RR), or `- imm` (SUB_RI, the
    // same link with its immediate negated). Reassociate rebuilds chains of these; the
    // unroller's cost model asks it of a recurrence, since a chain of them collapses
    // across unrolled copies.
    //
    // SUB_RI belongs here because a subtract otherwise TERMINATES the chain, and
    // `(x + c) - c` is then two instructions that compute x. That is not a contrived
    // shape: it is what an unrolled `dst[i] = dst[i-1] + src[i]` emits at every
    // element, building the address of `dst[i-1]` as `(i + k) - 1` while `i + k` is
    // already live. Folding it to `x` deletes the arithmetic AND makes the load and
    // the preceding store name the SAME index vreg, which is what lets a MustAlias
    // test see them as one location at all -- the prerequisite for store-to-load
    // forwarding.
    //
    // Sound because integer add/sub here is defined-wrap, so x - c == x + (-c) exactly.
    // The one immediate that cannot be negated is INT64_MIN; it is excluded. FP add is not
    // associative and is never a link.
    static bool isIntAddLink(const Instruction& in);

    // A repeat count an x86 SIB byte can carry directly. `x * 3` is NOT one of these even
    // though it is pow2-adjacent -- the scale field encodes only these four values.
    static bool isLeaScale(int64_t v);

    // The LEA form of the same sum: `rd = rs1 + rs2*scale + disp`. Reassociate EMITS this
    // form itself, so refusing to read it back leaves it unable to see its own output: each
    // fixpoint iteration would collapse one group into an LEA that the next stops at, and a
    // sum like `64*k + 2016` would come out as a chain of serially dependent LEAs instead of
    // one shift plus one add.
    //
    // Excluded shapes, and why none of them is chain arithmetic:
    //   - a FRAME_SLOT lea is the ADDRESS of a stack slot; memory_ssa and available_exprs
    //     key off that flag, so absorbing one destroys a marker rather than folding a sum;
    //   - a non-virtual rd is the frame/stack adjust (`lea rsp, [rbp - N]`);
    //   - no base is `[disp]`, a materialized constant, not a link;
    //   - a scale outside the SIB set could not be reproduced. UNSET (0) is not outside it:
    //     `sib_scale_bits` encodes anything but 2/4/8 as x1, so an unscaled `[b + x + d]`
    //     carries scale 0 and means x1.
    static bool isIntAddLeaLink(const Instruction& in);

    // ------------------------------------------------------------------
    // Register class
    // ------------------------------------------------------------------

    // Is `reg` a virtual whose values live in the XMM file? GPR and XMM
    // virtuals SHARE the vreg index space, so the class cannot be read off
    // the number -- it is a per-Function fact (Function::xmmVirtuals), and a
    // class-blind check silently confuses XMM-index-N with GPR-index-N.
    //
    // Null-safe: a null Function answers false.
    static bool isXmmVirtual(VReg reg, const Function* fn);

    // Whether `v`, an operand of `in`, is a vector virtual that must hold one of registers 0..15
    // because neither `in` nor the VEX twin YmmFinalize gives a legacy op has an EVEX form at its
    // width (inphorm::reachesHighVecRegs), or `v` is of unknown width. A scalar's copies, spills
    // and reloads reach 16..31 (an EVEX VMOVAPS, VMOVSD / VMOVSS), so a scalar is held only by
    // the ops it meets. The colourer forbids it 16..31 and the spiller budgets it 16 seats, from
    // this one answer. A fact on every target; only a v4 one has the registers.
    static bool vecOperandBelow16(const Instruction& in, VReg v, const Function& fn);
    // Every vector virtual `in` defines or reads (getXmmDef / getXmmUses, and a call's arguments
    // by their class, since its xmmArgMask is set only after allocation) that vecOperandBelow16 holds below 16,
    // appended to `out`. What both the colourer and the spiller walk.
    static void vecValuesBelow16(const Instruction& in, const Function& fn, VRegList& out);
    // Whether `in` encodes with the physical registers it names now, or (a legacy op) as the VEX
    // twin YmmFinalize gives it: a register 16..31 (or a 512-bit width, or a mask) needs an EVEX
    // form at its width. The colourer keeps such a
    // register out of an op without one (vecOperandBelow16); a pass renaming registers after
    // the colours are chosen asks this before it renames.
    static bool encodableWithItsRegisters(const Instruction& in);

    // The GPR-side companion: a virtual in the GPR file (not an XMM one, not a mask). Most
    // GPR-only passes want this rather than a bare isVirtualReg.
    static bool isGprVirtual(VReg reg, const Function* fn);
    // A virtual in the mask file (an AVX-512 opmask value).
    static bool isMaskVirtual(VReg reg, const Function* fn);

    // ------------------------------------------------------------------
    // Control flow
    // ------------------------------------------------------------------

    // (The op-level control-flow predicates themselves live in op_registry.h:
    // isJumpOp / isCondJumpOp / isBlockTerminator / endsBlockUnconditionally.)

    // Whether a block's last instruction is its only control-flow one is
    // endsWithSoleTerminator, cfg/cfg_access.h.

    // Part of a function's frame teardown: `add rsp, N` (frameless), `mov rsp, rbp`
    // (framed), or a callee-saved `pop`. What may sit between a tail call and its return,
    // and what a fall-off exit block holds besides control flow.
    static bool isEpilogueOp(const Instruction& in) {
        return (in.op == Op::ADD_RI && in.rd == physGpr(x64::RSP)) ||
               in.op == Op::POP_R ||
               (in.op == Op::MOV_RR && in.rd == physGpr(x64::RSP));
    }

    // ------------------------------------------------------------------
    // RFLAGS effects -- per-flag def / use masks (rflag:: bits in
    // inphorm/instr_table.h). THE single source of truth for flag
    // liveness ; passes MUST use these instead of re-enumerating Jcc /
    // arith op lists in a local switch, and instead of the InstrDesc
    // opcode_flag_* columns. They take the INSTRUCTION, not the opcode:
    // an ASM_BLOCK's effects are its payload's instructions', which the
    // opcode cannot know (asked of the opcode, a block whose BT sets the
    // flags reads as flag-transparent).
    // ------------------------------------------------------------------
    // Both masks of `in`. A straight-line asm block reads the flags an
    // inner instruction reads before one writes them and writes the union
    // of its instructions' writes ; one with a label or a jump inside reads
    // every flag (a write may be skipped).
    static void flagEffects(const Instruction& in, const Function& fn,
                            uint16_t& uses, uint16_t& defs);
    static uint16_t flagDefs(const Instruction& in, const Function& fn);
    static uint16_t flagUses(const Instruction& in, const Function& fn);
    // Clobbers any flag in `mask` (its prior value does not survive --
    // "undefined" per the ISA counts). e.g. an INC_R does not write
    // rflag::CF (inc preserves CF) but a SUB_RR does.
    static bool writesFlag(const Instruction& in, const Function& fn, uint16_t mask);
    // Consumes any flag in `mask` (the Jcc/SETcc/CMOVcc condition, ADC's
    // carry-in). An X86_JB reads rflag::CF ; an X86_JE does not (JE reads
    // only ZF).
    static bool readsFlag(const Instruction& in, const Function& fn, uint16_t mask);

    // EFLAGS dead after instruction `at` within the same block -- a flag
    // CLOBBERER comes before any flag READER. Block-end with no intervening
    // clobberer returns FALSE, conservatively: flags may be live across the
    // fall-through or the back-edge, and this scan cannot see there.
    //
    // Anything that replaces a flag-setting instruction with one that does not
    // set flags must ask this first. Rewriting `sub v, w, 1` to `mov v, w`
    // silently drops the flags a following Jcc was going to read -- a
    // miscompile that only appears when that branch is taken.
    static bool flagsDeadAfterInBlock(const InstrVec& ins, size_t at, const Function& fn);

    // What happens to the flags as of instruction `from`: some flag still pending
    // is READ first, every flag is OVERWRITTEN first, or the scan REACHES the end.
    enum class FlagFate { Read, Overwritten, ReachesEnd };
    static FlagFate flagFateFrom(const InstrVec& ins, size_t from, const Function& fn);

    // The same questions across a block's end, through its successors
    // (flagsDeadAfter, flagsReadAfter), are cfg/cfg_access.h.

    // Memory-base operand position and the base / index registers (memBasePos,
    // memBaseReg / memIndexReg and their setters) are inphorm/mem_access.h: the
    // encoder and the interpreter read the same mapping.

    // Does control pass to code this function does not see -- a call, a destructor
    // (DROP), a coroutine suspension (CORO_YIELD, after which the RESUMER runs), or an
    // actor's preemption check (PREEMPT_CHECK, which may run other actors)? Any of them
    // may read or write whatever memory that code can reach. All but PREEMPT_CHECK also
    // clobber the caller-saved registers; its expansion preserves every register, which
    // is its point -- the register clobbers are the descriptor's, never this predicate's.
    // The one predicate MemorySSA's clobbers, the post-coloring deadness scan and the
    // memory folds ask; a pass that spells its own list drops one of them.
    static bool entersOtherCode(Op op);

    // Does `use`, an instruction that reads `r`, read at most `w` bytes of it? A use as
    // a memory base or index reads all 64 bits, and a PHI states no width (it carries
    // the value on to uses this cannot see). The question every narrowing rewrite asks
    // of each use before it drops an extension.
    static bool readsAtMostBytes(const Instruction& use, VReg r, uint8_t w);

    // The address an instruction names, the overlap queries, writesMemory and the
    // aggregate-op predicates are mem_operand.h; whether an op reads or writes memory
    // (accessesMemory / isMemLoad / isMemStore) is inphorm/mem_access.h.

    // Is an `#asm` block PURE register arithmetic -- no pin-mode contract, no declared
    // memory range, every instruction pure and touching no memory? Then its only effect
    // is its outputs: const-prop may fold it and DCE may drop it once they are dead.
    // `why` receives the first reason it is not (for traces), else nullptr.
    static bool asmBlockIsPure(const AsmBlockPayload& pl, const char** why);

    // GPR ALU reg-reg ops that have an RM form, i.e. can read one source
    // straight from MEMORY (ADD_RM, CMP_RM, ...). CMP_RR / TEST_RR are included:
    // they are flag-only writers but fold identically.
    static bool isGprAluRegReg(Op op);
    // Of those, the ones that may fold EITHER source. SUB_RM is `rs1 - [mem]`,
    // so only its subtrahend folds; CMP_RR is deliberately excluded because a
    // swap flips SF/OF and would miscompile a downstream signed Jcc, while the
    // ZF-only reading is commutative.
    static bool isCommutativeGprAlu(Op op);
    // The reg-reg -> reg-mem opcode map for the family above. Returns `op`
    // unchanged when there is no RM form.
    static Op gprAluRegRegToRegMem(Op op);

    // SSE analogues of the three above. Same question, same answer shape, so
    // they live together: a pass asking "does this op read a source from
    // memory" should not have to know whether the value is integer or FP.
    static bool isSseAluRegReg(Op op);
    static bool isCommutativeSseAlu(Op op);
    // Precision of an SSE reg-reg ALU op: true = single (SS), false = double
    // (SD). Selects which MOVS[S|D] load / copy a fold may match.
    static bool isSseAluRegRegSingle(Op op);
    static Op sseAluRegRegToRegMem(Op op);
    // The inverse: an `*_RM_MEM` SSE ALU op's register form, or `op` unchanged.
    static Op sseAluRegMemToRegReg(Op op);
    // A scalar FP divide or square root, any form: the long unpipelined ops a branch
    // skips and a select runs every time (if-conversion keeps them behind their branch).
    static bool isScalarFpDivOrSqrt(Op op);

    // Can this USE of `v` become a memory operand instead of occupying a
    // register? True when the consumer has an RM form and `v` sits in a source
    // position that form reads from memory.
    //
    // This is the SPILL-COST question, and it is not frequency: a value whose
    // every use folds costs NOTHING extra in a stack slot, so it is the cheapest
    // possible victim. gcc acts on exactly this -- it parks a loop bound in
    // memory and reads it as `cmpl %r8d, 216(%rsp)`, spending no
    // instruction and freeing the register for an accumulator that would
    // otherwise cost a real load every iteration.
    static bool useCanBeMemoryOperand(const Instruction& instr, VReg v);
    // Integer GPR-destination loads ONLY : MOV_RM (plain) + MOVX_RM
    // (sign/zero extend). For reg-class / marshal-source sites that must
    // exclude the FP / packed loads isMemLoad also covers. (Kept a small
    // explicit set -- the two integer load ops -- rather than deriving a
    // dest-class bit the table doesn't carry ; still one place to update.)
    static bool isGprMemLoad(Op op);

    // ------------------------------------------------------------------
    // Frame-slot traffic (SPILL / RELOAD)
    // ------------------------------------------------------------------
    //
    // TWO QUESTIONS, deliberately separate, because conflating them is a bug:
    //
    //   slotStored   -- does this instruction WRITE a slot's contents? SPILL only.
    //   slotReferenced -- does it NAME a slot at all? SPILL or RELOAD.
    //
    // A RELOAD reads a slot and writes a register, so it references a slot without
    // storing to one. Any consumer asking "which slots are ever written" (dead-slot
    // elimination, store-promise checks) must use slotStored and would be WRONG to
    // include RELOAD; a consumer sizing the slot table or tracing slot traffic wants
    // slotReferenced. A slot-reaching transfer function that misses RELOAD makes a
    // loop-carried slot read as "conflicting" (a phi-input-unmaterialized false
    // positive).
    //
    // `slot` is the frame-slot index (the instruction's `disp`); `value` is the vreg
    // whose contents are written, and is only set for a store.
    static bool slotStored(const Instruction& in, int32_t& slot, VReg& value);
    static bool slotReferenced(const Instruction& in, int32_t& slot);

    // THE OPERAND PAYLOAD of an encoder instruction (op < NUM_OPS): the opcode and every
    // operand field the encoder reads EXCEPT the defined register `rd` -- rs1..rs3, flags,
    // size, imm, xmmArgMask and the stored operand. One definition of "the same operands"
    // for the consumers that compare or hash whole instructions (tail merge, the flag-reuse
    // peephole, value numbering), so none of them compares a subset (segOverride and
    // xmmArgMask are easy to miss).
    //
    // The opcode is part of it on purpose: one opcode is one instruction's worth of meaning
    // for the registers and `imm` as well as the operand. `rd` is not:
    // value numbering keys on everything BUT the def; a consumer comparing whole
    // instructions checks `rd` itself.
    //
    // An IR pseudo-op (op >= NUM_OPS) THROWS: its payload also lives in Instruction-only
    // fields (a callee, a module, call arguments) that this does not see. `payloadOf` also
    // throws for a jump, whose target is not in a Payload; the Instruction overload of
    // payloadEqual compares the target instead of `imm` for a jump.
    //
    // A Payload is a VALUE -- a key a pass can store while it edits the IR (value
    // numbering), with no allocation and no pointer back into the instructions.
    struct Payload {
        InstrCore    core;
        InstrOperand operand;
    };
    static Payload payloadOf(const Instruction& in);
    static bool    payloadEqual(const Payload& a, const Payload& b);
    static size_t  payloadHash(const Payload& p);
    static bool    payloadEqual(const Instruction& a, const Instruction& b);
    // The hash payloadEqual(Instruction) agrees with: a jump hashes its target, not `imm`.
    static size_t  payloadHash(const Instruction& in);

    // Static cost of one iteration of `L`, as a count of real (non-NOP)
    // instructions across the loop's blocks.
    //
    // ONE definition of "what a loop body costs", shared by the two consumers
    // that need it. `computeUnrollFactor` uses it as its body-size ceiling
    // (`kUnrollCostBudget`); the actor reduction charge uses it so a preemption
    // budget is spent in proportion to work done rather than at a flat rate
    // per loop-head crossing. A second private copy would drift, and then the
    // two passes would disagree about the same loop.
    //
    // Weight of a single instruction. One unit == roughly one simple
    // instruction's worth of work; the two exceptions are calibrated against
    // measured cases rather than derived, the same way the auto-inline `#asm`
    // charge (`ceil(n/4)`, type_checker.cpp) was picked.
    //
    // A plain instruction count is not good enough: a loop whose body is one
    // 256KB memcpy is ~11 instructions, and charging raw counts measured 8x
    // worse actor tail latency on it. That is BEAM's `term_to_binary`
    // starvation in miniature -- an unbounded-work primitive counted as one
    // unit -- and BEAM's answer is the same one taken here: charge such
    // primitives specially.
    // True for the preemption check itself. The accounting must not charge for
    // its own instrumentation: the check sits INSIDE every actor loop body, so
    // counting it would make every body "contain a call" and hit the floor
    // below, undoing the costing of bodies. This is a builtin the compiler
    // emits, not a user-visible callee, so recognising it by name is
    // unavoidable and is not a per-callee table.
    static bool isPreemptCheck(const Instruction& in);

    // A PREEMPT_CHECK's immediate: its cost in the low 32 bits, and in the high 32 the suspend
    // id its cold path records (plus one, so 0 means none). One
    // field because ENC_IMM round-trips exactly `imm` through a module.
    static int64_t packPreemptCheck(int32_t cost, int32_t suspendId) {
        return static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(suspendId + 1)) << 32) |
                                    static_cast<uint32_t>(cost));
    }
    static int32_t preemptCheckCost(const Instruction& in) {
        return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(in.imm)));
    }
    // -1 when the check has none: no owned local is alive across it.
    static int32_t preemptCheckSuspendId(const Instruction& in) {
        return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(in.imm) >> 32)) - 1;
    }

    // A suspend point's bookkeeping: drop elaboration's `__actor_set_suspend` /
    // `__coro_set_suspend` around a suspend op. Part of the check's own instrumentation as the
    // check is (the bracket an actor loop's check carries), so it is free and not opaque on the
    // same terms: counted as a call, it would put every actor loop with an owned local alive
    // across its check on the call-body floor, 100, whatever the loop did.
    static bool isSuspendBookkeeping(const Instruction& in);

    // A call into code the loop's cost cannot see -- any call but the preemption check.
    static bool isOpaqueCall(const Instruction& in) {
        return isCallOp(in.op) && !isPreemptCheck(in) && !isSuspendBookkeeping(in);
    }

    // `checkCost` is what one preemption check costs the caller's model. The
    // two consumers want different answers and must pass their own:
    //
    //   - the UNROLLER passes 0. Its budget is about code size; charging the
    //     check would change unroll decisions, and actor loops' throughput
    //     depends on their still unrolling.
    //   - the REDUCTION pass passes `kReductionCheckCost`. Its budget is about
    //     work, and the check is a real call into the runtime -- in a cheap
    //     loop it is most of the body's actual cost, so charging it 0 would
    //     make light quanta look long.
    //
    // Charging the check does NOT trip the call-body floor: `hasCall` below
    // excludes it explicitly. Cost and opacity are separate questions, and the
    // reason the check is not opaque (we know exactly what it does) is not a
    // reason for it to be free.
    static int instrCost(const Instruction& in, int checkCost) {
        if (in.op == OpRegistry::NOP) return 0;
        if (isPreemptCheck(in)) return checkCost;
        if (isSuspendBookkeeping(in)) return 0;
        if (in.op != OpRegistry::CALL) return 1;

        // A call is never as cheap as one instruction: argument setup, the
        // call/ret pair, and the callee's prologue and epilogue at minimum.
        //
        // No per-callee table. Naming specific functions (memcpy and friends)
        // would miss every FFI import, every module function, and every user
        // routine that does bulk work, while misfiring on anything that merely
        // shares a name. What the callee actually costs needs an
        // interprocedural summary.
        return kCallCost;
    }

    // One call's worth of overhead. Solving for equal cost-per-unit against
    // measured loops puts a trivial callee near 6; this is rounded up and
    // stays a floor rather than an estimate.
    static constexpr int kCallCost = 8;

    // The cost of a whole body or loop -- the call-body floor, blocksBodyCost,
    // loopBodyCost and the unroller's loopBodyCostFolded -- is cfg/cfg_access.h.
};

