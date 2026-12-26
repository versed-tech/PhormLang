#pragma once

// ============================================================================
// remat.h -- rematerialization helpers (constant recompute as a spill
// alternative). See LLVM's InlineSpiller
// (reMaterializeFor) + Briggs/Cooper/Torczon "Rematerialization" (PLDI'92).
// ============================================================================
//
// A value whose def is a constant-rooted chain — a `MOV_RI` (integer / FP
// bit pattern), optionally lifted into an XMM via `MOVQ_XR` / `MOVD_RX`, and
// passed through register copies (`COPY` / `MOV_RR` / `MOVSD_RR` /
// `MOVSS_RR`) — can be RECOMPUTED at any use instead of being spilled to a
// stack slot and reloaded. This is *trivial* rematerialization: the chain
// has no live register/memory inputs that could change, so re-emitting it
// anywhere reproduces the exact value (LLVM's
// isReallyTriviallyRematerializable; the safe subset Briggs tags as
// "never-killed" constants).
//
// BeladySpiller uses this so an evicted rematerializable value needs NO
// store and NO slot: at each use (and on each CFG edge the successor expects
// it resident) it RECOMPUTES the chain *into the value's own name* — exactly
// mirroring how a RELOAD reuses the name. That keeps the use/edge supply
// uniform (an edge must define the name the successor's phi/Wentry expects)
// and lets BeladyRename split the live range at each recompute just as it
// already does at each reload (it reconstructs strict SSA for any multi-def
// vreg).
//
// Belady's farthest-next-use eviction already selects exactly the values for
// which recompute beats keep-resident / store+reload (used far from their
// def), so "rematerialize every rematerializable eviction" is the right
// policy — a value used inside a hot loop has a *near* next-use and is never
// the eviction victim.
//
// ONE MEMORY ROOT: a load of bytes of a stack-passed aggregate parameter that nothing
// in the function writes (InvariantArgSlots, computed once before allocation). Its
// recompute is that load, a reload with no store and no slot. Only a caller that holds
// the fact passes it: the spiller and the victim picker. Everything else passes null
// and sees constant roots only -- fp_const_fold asks "is this a constant", and the
// loop hoists budget a recompute as free.

#include <transphorm/ir_access.h>                 // InstrAccess::forEachUseSlot (bindRematInputs)
#include <transphorm/ir_instruction.h>

#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/vreg_minter.h>

#include <functional>
#include <unordered_map>
#include <vector>

struct InvariantArgSlots;


// A vreg's single (pre-spill SSA) defining instruction, or nullptr: a map lookup for
// a caller holding one, an index lookup (MentionIndex) for one that does not.
using DefLookup = std::function<const Instruction*(VReg)>;

// True iff `v`'s def is a constant-rooted chain (see file header), or, with `argSlots`,
// one rooted at an invariant parameter load.
bool isRematerializable(VReg v, const DefLookup& defOf, const InvariantArgSlots* argSlots, int depth);

// True iff `d` is a chain's ROOT: it reads no register and no memory that can change (a
// constant, a pool constant, a fixed address, an unbound zero), so a copy of it with another
// destination, emitted anywhere, defines the same value.
bool isRematRootInstr(const Instruction& d);

// Collect v's rematerializable def-chain into `chainOut` in ROOT-FIRST order
// (the `MOV_RI` first, v's own def last). Returns false (chainOut untouched)
// if v is not rematerializable. Mirrors isRematerializable's op set exactly, `argSlots`
// included.
bool collectRematChain(VReg v, const DefLookup& defOf, const InvariantArgSlots* argSlots,
                       InstrVec& chainOut);

// Is `chain`'s root a memory load (an invariant parameter load)? Its recompute costs a
// load at every use, not the free constant a register-only root is.
bool rematChainLoads(const InstrVec& chain);

// A DefLookup over a vreg -> def map.
DefLookup defLookupOf(const std::unordered_map<VReg, const Instruction*>& defOf);

// GCC-style (lra-remat.cc) rematerialization FROM LIVE INPUTS: a value whose def is
// one cheap, memory-free, register-only op (`lea`, add/sub/and/or/xor/shift with an
// immediate or a register, a copy, an extension, inc/dec/neg/not; for a vector value a
// scalar add/sub/mul, a copy, or a conversion from a GPR or the other width) can be recomputed
// at a reload point INSTEAD of reloaded -- but only where every input is still
// resident there, so the recompute lengthens no live range ("We don't want to make
// live ranges longer", lra-remat.cc). That residency, and that EFLAGS are dead when
// the op writes them, are the caller's to check at the point; this answers only
// whether the def's SHAPE qualifies.
bool isRematFromLiveCandidate(const Instruction& def, const Function* fn);

// v's remat-from-live recompute, with each input's EQUIVALENT NAMES: the input itself,
// then what it copies through VALUE copies (InstrAccess::valueCopySource), nearest
// first. Any of them holds the same value, and which one is live at a given point
// varies -- `v37 = phi; mov v38, v37; mov v39, v38; add v40, v39, 1` keeps v38 across
// push's call while v39 and v37 die at their copies. LLVM coalesces those copies before
// allocation and never sees them; ours coalesce after the spiller.
// The same holds on v's own side: when v is a value copy, the def of what it copies
// computes v too, from inputs that may still be live where the copied name is not
// (`x138 = cvtsi2sd v128; movsd x139, x138` across a call: x138 dies at the copy, v128
// lives on). So v has a list of forms, its own def first, then each def its copies
// reach; each form writes v. False if none qualifies.
struct RematFromLive {
    Instruction def;                       // the def, writing v; operands bound per point
    std::vector<std::vector<VReg>> names;  // per use slot, forEachUseSlot order
};
bool rematFromLiveForm(VReg v, const std::unordered_map<VReg, const Instruction*>& defOf,
                       const Function* fn, std::vector<RematFromLive>& out);

// Rewrite an `add`/`sub` of an immediate, or `inc`/`dec`, into the `lea` that computes
// the same value WITHOUT writing EFLAGS, for a recompute placed where flags are live.
// 32/64-bit only (lea has no 8/16-bit destination; same rule as emit_prepare's
// normalize_add_sub_ri). True if rewritten.
bool rematAsFlagFreeLea(Instruction& r);

// The recompute with every input bound to its first name `usable` accepts, or false if
// some input has none.
template <class Usable>
bool bindRematInputs(const RematFromLive& r, Usable&& usable, Instruction& out) {
    out = r.def;
    size_t slot = 0;
    bool ok = true;
    InstrAccess::forEachUseSlot(out, [&](VReg& x) {
        const std::vector<VReg>& cands = r.names[slot++];
        VReg pick = NO_REG;
        for (VReg c : cands) if (usable(c)) { pick = c; break; }
        if (pick == NO_REG) ok = false; else x = pick;
    });
    return ok;
}

// The first of v's forms whose inputs all bind, nearest first; false if none does.
template <class Usable>
bool bindRematInputs(const std::vector<RematFromLive>& forms, Usable&& usable, Instruction& out) {
    for (const RematFromLive& r : forms)
        if (bindRematInputs(r, usable, out)) return true;
    return false;
}

// Emit a recompute of `chain` (root-first remat instrs) into `out` whose
// final def writes `target` (the rematerialized value's own name — so the
// surrounding IR's reads of `target` need no rewrite, and BeladyRename treats
// the recompute as one more def-site of `target`). Every NON-final chain def
// gets a fresh vreg (the constant's intermediate steps, e.g. the GPR feeding
// a MOVQ_XR), inheriting the WHOLE class of the original it clones -- XMM
// register-file membership and natural width -- from the caller's `minter`, which
// also publishes the high-water mark. Intra-chain rs1 references are rewired to
// the fresh producers. `target` keeps its existing classification (caller already
// owns it).
//
// The caller passes ITS OWN minter rather than having one built here, because a
// pass must use one minter for its whole run: a second one constructed mid-pass
// rescans the IR while already-minted names sit in pending vectors, and hands out
// colliding ids. See vreg_minter.h.
//
// `prov` (optional): for the reconstruction-equivalence verifier — record each
// emitted clone's fresh def → the ORIGINAL chain instruction's def it clones, so
// a rematerialized value resolves to the same identity as its original.
void emitRematCloneInto(
    const InstrVec& chain,
    VReg target,
    VRegMinter& minter,
    InstrVec& out,
    VRegToVReg* prov);

