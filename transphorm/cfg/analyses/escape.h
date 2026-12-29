#pragma once

// ============================================================================
// Escape Analysis for IRGen CFG (Virtual Register Model)
// ============================================================================
//
// This analysis determines which variables must be on the stack vs registers.
// Designed for IRGen's pure virtual register model.
//
// A variable must be on stack if:
// 1. Its address is taken (&x)
// 2. It's captured by a closure
// 3. It's stored to heap memory
//
// Note: Parameter tracking is simplified since IRGen uses virtual registers.
// CC Lowering handles the physical register mapping.

#include <inphorm/vreg_map.h>
#include <inphorm/vreg_table.h>

#include <platphorm/flat_map.h>

#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>



// Escape state for a variable
enum class EscapeState {
    NoEscape,       // Variable never escapes, can use register
    MayEscape,      // Variable may escape on some paths
    AddressTaken,   // Address taken (&x), needs memory location
    Escapes         // Definitely escapes current scope
};

// Per-variable escape information
struct VarEscapeInfo {
    VReg virtReg = NO_REG;          // Virtual register number
    EscapeState state = EscapeState::NoEscape;

    // Escape reasons
    bool addressTaken = false;
    bool storedToHeap = false;
    bool passedToCall = false;
    bool returnedFromFunction = false;
    bool capturedByClosure = false;

    explicit operator bool() const { return virtReg != NO_REG; }   // false: no def here (VRegTable)
};

// Result of escape analysis
struct EscapeInfo {
    VRegTable<VarEscapeInfo> varInfo;   // of the registers an instruction here defines

    // FRAME SLOTS WHOSE ADDRESS LEFT THE FUNCTION. The map above answers escape for
    // VALUES; this answers it for stack OBJECTS, which is a different question and
    // the one a pointer-vs-local alias proof needs: a slot whose address never
    // escaped cannot be reached by any dereference, because no pointer to it exists.
    // That is gcc's `ptr_deref_may_alias_decl_p` over a decl that is not
    // TREE_ADDRESSABLE.
    //
    // Published HERE rather than kept beside the walk that computes it, because
    // `alias()` receives an `EscapeInfo*` and nothing else -- so this is the only
    // place a proof can see it. MemorySSA fills it and both MemorySSA's clobber walk
    // and LICM's store promotion pass this same object (`mssa.escInfo`), so one
    // assignment reaches both.
    FlatSet<int32_t> escapedFrameSlots;

    // AN EMPTY `escapedFrameSlots` IS AMBIGUOUS: "nothing escaped" and "never
    // computed" are the same set, and reading the second as the first would prove
    // NoAlias against every slot of a function nobody walked. This flag is what
    // makes missing information say so.
    bool haveFrameSlotInfo = false;

    // Slots whose address left the function ONLY as a hidden return destination.
    // Deliberately NOT in `escapedFrameSlots`: the clobber walk wants the precise
    // fact that exactly ONE call writes such a slot, which is what lets a load be
    // hoisted past every OTHER call. Published here for the same reason as the set
    // above -- `alias()` receives an `EscapeInfo*` and nothing else.
    FlatSet<int32_t> sretOnlySlots;

    // Conservative when unknown, which is the only safe default here.
    bool frameSlotEscapes(int32_t slot) const {
        if (!haveFrameSlotInfo) return true;
        return escapedFrameSlots.count(slot) != 0;
    }

    // CAN A POINTER DEREFERENCE REACH THIS SLOT? NOT the same question as
    // `frameSlotEscapes`, and conflating the two is a miscompile: an sret-only slot is
    // kept OUT of `escapedFrameSlots` on the strength of "its address only ever goes to
    // one call, as the hidden return destination" -- but that call WRITES it through
    // exactly that pointer, so a pointer dereference CAN alias it.
    //
    // With only `frameSlotEscapes` consulted, the pointer-vs-local rule proves NoAlias
    // between an `oset` iterator slot and the write `begin()` performs through its
    // hidden return pointer; LICM's store promotion then preloads the slot BEFORE
    // `begin()` has initialised it, and the loop skips its first element
    // (`for_loops_selftest`'s oset cases cover it).
    //
    // The clobber walk must keep using `frameSlotEscapes` + `sretWriters`, which is
    // precise about WHICH call writes the slot. Only the may-a-pointer-name-it question
    // needs this wider answer.
    //
    // AND A POINTER DERIVED FROM A SLOT REACHES IT, escaped or not. "No pointer to an
    // unescaped slot exists" is gcc's address-taken rule, and a slot whose address is
    // taken and only used locally has such pointers: `copy(lea buf) + k` read in a loop
    // must not be proved disjoint from `buf`, or LICM keeps `buf` in registers past the
    // read. Whether the location walk resolved that pointer back to
    // its slot must not decide soundness, so the derivation's own answer is asked.
    // It reaches THAT slot, not every one: a vreg the derivation reaches from two slots
    // escapes both (SlotEscapeRun::track), so the escaped set already answers for them, and
    // a local whose address no derivation carries has no pointer to it. (Answering yes for
    // any derived pointer kept every vec3 temporary of convexProjectOriginPlane in memory:
    // its `vmin`, one of three by-value parameters' addresses, reached them all.)
    bool pointerMayReachSlot(int32_t slot, VReg ptrRoot) const {
        return pointerReachWhy(slot, ptrRoot) != nullptr;
    }
    // Why a pointer rooted at `ptrRoot` may reach `slot`, or null when it cannot.
    const char* pointerReachWhy(int32_t slot, VReg ptrRoot) const {
        if (!haveFrameSlotInfo) return "no frame-slot information";
        if (escapedFrameSlots.count(slot) != 0) return "the slot escapes";
        if (sretOnlySlots.count(slot) != 0) return "the slot is a call's sret destination";
        const auto it = slotDerivedAddrs.find(ptrRoot);
        if (it != slotDerivedAddrs.end() && it->second == slot) return "the pointer is derived from the slot";
        return nullptr;
    }
    // Every vreg the slot-escape derivation found holding an address derived from a
    // frame slot, and that slot (MemorySSA's `slotOfAddr`).
    VRegMap<int32_t> slotDerivedAddrs;

    // Query methods
    EscapeState getState(VReg virtReg) const {
        auto it = varInfo.find(virtReg);
        return it != varInfo.end() ? it->second.state : EscapeState::NoEscape;
    }

    bool escapes(VReg virtReg) const {
        auto state = getState(virtReg);
        return state == EscapeState::Escapes || state == EscapeState::MayEscape;
    }

    bool isAddressTaken(VReg virtReg) const {
        auto it = varInfo.find(virtReg);
        return it != varInfo.end() && it->second.addressTaken;
    }

    bool mustBeOnStack(VReg virtReg) const {
        auto it = varInfo.find(virtReg);
        if (it == varInfo.end()) return false;
        return it->second.addressTaken || it->second.capturedByClosure;
    }

    const VarEscapeInfo* getVarInfo(VReg virtReg) const {
        return varInfo.get(virtReg);
    }
};

// CFG-based Escape Analysis for virtual registers
class EscapeAnalysis : public Analysis<EscapeInfo> {
public:
    const char* name() const override { return "Escape"; }

    static std::vector<DependencyRunner> dependencies() {
        return { CFG2_ANALYSIS_DEP(ReachabilityAnalysis) };
    }

    EscapeInfo runAnalysis(CFG& cfg, AnalysisManager& am) override;

private:
    EscapeInfo info_;

    void collectRegisters(CFG& cfg);
    void analyzeBlock(CFGBlock* block);
    void analyzeInstruction(const Instruction& instr);
    // `virtReg`'s record when an instruction here defines it, else null.
    VarEscapeInfo* localRecord(VReg virtReg);
};

