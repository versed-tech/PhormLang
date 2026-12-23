#pragma once

// ============================================================================
// MemorySSA -- sparse SSA form over memory (LLVM MemorySSA / GCC vops)
// ============================================================================
//
// Builds a sparse SSA graph whose values are *memory states*, so a memory
// optimization can ask "what is the nearest clobber this load actually depends
// on?" in O(1) instead of re-scanning the loop body. Consumers (LICM, DSE,
// load-CSE) query the graph instead of hand-rolling alias walks.
//
// One MemoryAccess per memory-touching instruction:
//   - MemoryDef  -- a store or a CALL (clobbers the live memory state).
//   - MemoryUse  -- a load (reads the live memory state, clobbers nothing).
//   - MemoryPhi  -- a join of memory states, at the IDF of the MemoryDefs.
//   - LiveOnEntry -- the synthetic root: memory state on function entry.
//
// Each Use/Def carries a `definingAccess`: the nearest DOMINATING clobber it
// depends on. For a Use that is the nearest may-aliasing store/call (found by
// walking up the def chain past clobbers that `alias()` proves NoAlias). For a
// Def it is the previous clobber (so the chain is totally ordered per path).
//
// A SINGLE memory partition (every store/call clobbers the one live state);
// precision comes purely from the `alias()` skip-up at query time.

#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/memory_location.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>

#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>

enum class MemoryAccessKind { LiveOnEntry, Def, Use, Phi };

// The bytes of one stack object a location can touch, in the coordinate alias() compares
// them by; `known` false when it is no stack object or its extent is unbounded.
struct StackSpan {
    bool known = false;
    MemoryBaseClass base{};
    int64_t lo = 0, hi = 0;
};
StackSpan stackSpanOf(const MemoryLocation& L);

// The stack bytes a run of Defs writes, as at most kParts ranges that cover them, or
// `opaque`: a Def among them writes something else.
struct StackWrites {
    static constexpr int kParts = 3;
    StackSpan parts[kParts];
    int n = 0;
    bool opaque = false;
    void add(const StackSpan& s);
    void add(const StackWrites& o);
    // Every write of the run is NoAlias with `s` by alias()'s stack rules: another object, or
    // disjoint bytes of the same one.
    bool misses(const StackSpan& s) const;
};

// A node in the memory-SSA graph. Dense `id` for verifier/printing; `block` is
// always set; `instrIndex` is the defining/using instruction (-1 for Phi and
// LiveOnEntry). `loc` is the resolved touched location for Def(store)/Use; a
// Def from a CALL (or any clobber-all) has `loc.wildcard == true`.
struct MemoryAccess {
    MemoryAccessKind kind = MemoryAccessKind::LiveOnEntry;
    uint32_t id = 0;
    CFGBlock* block = nullptr;
    int instrIndex = -1;

    // Def/Use: the dominating clobber this access depends on (null only for
    // LiveOnEntry). Phi: null (operands carry the incoming states instead).
    MemoryAccess* definingAccess = nullptr;

    // Use/Def: the touched memory location (wildcard for a clobber-all CALL).
    MemoryLocation loc;

    // A MEM_COPY's Def only: the bytes it WRITES, its destination. Its `loc` stays
    // wildcard, because the copy also reads its source and one location cannot say both.
    // The clobber walk asks only what a Def writes, so it steps past a copy whose
    // destination provably misses the location queried.
    MemoryLocation writeLoc;
    bool hasWriteLoc = false;

    // Def only: a Def further up the chain, and what the Defs from this one down to it (not
    // included) write, so a walk for a stack read passes the whole run at once. The distances
    // are Myers' skew-binary ones ("An applicative random-access stack"): a walk of n Defs
    // that all miss takes O(log n) steps. A walk without it is linear per read, and a table
    // built on the stack is read back row by row past every later row's stores.
    MemoryAccess* skip = nullptr;
    uint32_t chainDepth = 0;
    StackWrites skipWrites;
    void linkDef(MemoryAccess* defining);

    // Phi only: one incoming access per predecessor, in `block->predecessors`
    // order (each entry is the reaching MemoryAccess on that edge).
    std::vector<MemoryAccess*> phiOperands;

    bool isClobber() const {
        return kind == MemoryAccessKind::Def ||
               kind == MemoryAccessKind::Phi ||
               kind == MemoryAccessKind::LiveOnEntry;
    }
};

// Is this access's instruction a CALL, or a DROP (a destructor call in everything
// but opcode)?
//
// THE ONLY WILDCARD DEFS THAT CAN BE EXCUSED, which is why the question is worth a
// name. Such a callee's reach is bounded by which addresses escaped to it, and
// `MemorySSAResult::callCanReach` answers that -- for a DROP too, because the escape
// scan records a DROP's address operand as an escape, so every slot its destructor
// can name is in the escaped set. Every OTHER wildcard producer -- MEM_COPY, an
// opaque ASM_BLOCK -- NAMES the memory it touches in the instruction itself, so no
// escape proof says anything about it and it must be treated as reaching everything.
//
// Shared because the question is asked from two directions, which a second copy
// would let disagree: the clobber walk asks it of a Def it is
// about to stop at, and DSE asks it of a wildcard Def it is about to let clear its
// tracked stores.
bool accessIsCall(const MemoryAccess* a);

// The built graph + queries. Owns every MemoryAccess.
struct MemorySSAResult {
    std::vector<std::unique_ptr<MemoryAccess>> accesses;   // owns all nodes
    MemoryAccess* liveOnEntry = nullptr;
    // (block id, instrIndex) -> the Def/Use for that instruction.
    std::unordered_map<uint64_t, MemoryAccess*> instrToAccess;
    // block id -> the MemoryPhi at that block's head, if any.
    std::unordered_map<size_t, MemoryAccess*> blockPhi;   // keyed by CFGBlock::id (size_t)
    // Escape info captured at construction, for clobberFor()'s alias proofs.
    EscapeInfo escInfo;

    // Frame slots whose ADDRESS got out of the function -- passed as a call
    // argument, stored to memory, or returned. Everything else is a stack object
    // no callee can name.
    //
    // Lives HERE rather than in a consumer because it is an alias fact, and both
    // halves it joins are already here: the slot identity a MemoryLocation
    // carries (root == NO_REG, frameSlot >= 0), and `escInfo`, which is keyed by
    // VREG. Every frame address is materialized by a slot-form lea whose
    // result IS an ordinary vreg, so this is only a re-keying of an answer the
    // escape analysis already holds -- but one that DSE, store-to-load, LoadCSE
    // and LICM would otherwise each redo, and drift on.
    std::unordered_set<int32_t> escapedFrameSlots;

    // Could a CALL read or write `L`?
    //
    // A call is modelled as a WILDCARD location, i.e. "all memory". That is
    // right for the heap and WRONG for a stack object whose address never left
    // the function -- the callee has no way to name it. This is the ModRef
    // refinement LLVM's alias analysis supplies before letting a call clobber an
    // alloca, and it is what lets a store to such a slot die when nothing reads
    // it again (peeled self-recursion leaves exactly that shape).
    //
    // Conservative everywhere it cannot prove otherwise: a non-frame location,
    // an unknown base, or an escaped slot all answer true.
    // `slotModRef` is the flag read, captured at construction so consumers do not
    // each read a Flag on a hot path. False means every call reaches everything.
    bool slotModRef = false;
    bool callCanReach(const MemoryLocation& L) const {
        if (L.readOnly) return false;                     // a const global: no callee writes it
        if (!slotModRef) return true;                     // refinement off
        if (L.frameSlot < 0) return true;                 // not a frame object
        if (isCalleeArgArea(L)) return true;              // the callee's own arguments
        if (escapedFrameSlots.count(L.frameSlot) != 0) return true;
        // An SRET-ONLY slot is reachable by the ONE call that writes it and by no
        // other. Without the caller-supplied access we cannot tell which call is
        // asking, so answer conservatively; the overload below is the precise one.
        return sretOnlySlots.count(L.frameSlot) != 0;
    }

    // The precise form: which call is asking. A slot whose address leaves the
    // function ONLY as a hidden return-value destination is written by exactly the
    // calls that received it and is invisible to every other call -- a compiler-
    // generated sret pointer is not a named parameter, so a callee cannot retain
    // it. Flow-insensitively the address IS "used as a value", which is why the
    // plain escape model marks such a slot escaped for the whole function and then
    // lets every later call clobber it: on `oset`'s walk, `begin()` and `end()`
    // return a 344-byte iterator through this pointer, so the loop's sentinel loads
    // would be unhoistable past `_os_advance_slow` even though that callee
    // receives only the OTHER iterator.
    bool callCanReach(const MemoryLocation& L, const MemoryAccess* callAcc) const {
        if (L.readOnly) return false;                     // a const global: no callee writes it
        if (!slotModRef) return true;
        if (L.frameSlot < 0) return true;
        if (isCalleeArgArea(L)) return true;
        if (escapedFrameSlots.count(L.frameSlot) != 0) return true;
        auto it = sretWriters.find(L.frameSlot);
        if (it == sretWriters.end()) return false;        // local, no sret writer
        if (!callAcc || !callAcc->block) return true;     // unknown asker -> conservative
        return it->second.count(key(callAcc->block, callAcc->instrIndex)) != 0;
    }

    // Slots whose only escaping use is as a hidden return destination, and for each,
    // the call instructions that receive it there.
    std::unordered_set<int32_t> sretOnlySlots;
    std::unordered_map<int32_t, std::unordered_set<uint64_t>> sretWriters;

    // The MemoryAccess for the instruction at (block, instrIndex), or null if
    // that instruction doesn't touch memory.
    MemoryAccess* accessFor(const CFGBlock* block, int instrIndex) const {
        auto it = instrToAccess.find(key(block, instrIndex));
        return it == instrToAccess.end() ? nullptr : it->second;
    }
    MemoryAccess* phiFor(const CFGBlock* block) const {
        auto it = blockPhi.find(block->id);
        return it == blockPhi.end() ? nullptr : it->second;
    }

    // The memory state an instruction placed at (block, instrIndex) would read: the
    // nearest access above it in the block -- a Def IS that state, a Use reads its
    // defining access -- else the block's memory phi, else null (the state flows in
    // unmerged; ask a predecessor). A load may move down to `instrIndex` exactly when
    // its own defining access equals this: gcc's "same vuse", LLVM's same chain.
    const MemoryAccess* stateBefore(const CFGBlock* block, int instrIndex) const {
        for (int k = instrIndex; k-- > 0;) {
            const MemoryAccess* a = accessFor(block, k);
            if (a) return a->kind == MemoryAccessKind::Use ? a->definingAccess : a;
        }
        return phiFor(block);
    }

    // The nearest clobber that ACTUALLY may-alias `use` -- the phi-aware upward
    // walk (LLVM MemorySSA's ClobberWalker): skip NoAlias Defs, and treat a
    // MemoryPhi as TRANSPARENT when all its non-back-edge operands resolve to
    // the same clobber (back-edge operands that cycle back to the phi are
    // assumed to add no new clobber -- the optimistic loop assumption). If the
    // operands disagree the phi itself is the clobber (the merge is where the
    // state becomes ambiguous). For a load: hoistable out of a loop iff this
    // dominates the preheader. Returns LiveOnEntry when nothing clobbers it.
    MemoryAccess* clobberFor(const MemoryAccess* use) const;

    // The defining access a Use at a point whose live memory state is `cur` gets:
    // walk up past Defs that alias() proves NoAlias. Phi / LiveOnEntry / a
    // clobber-all stop the walk. Shared by the builder and applyHoist, so a moved
    // Use is linked exactly as a rebuild would link it. `esc` is the escape view
    // the builder links with: the analysis result BEFORE the frame-slot sets are
    // published into `escInfo`.
    static MemoryAccess* refineUse(MemoryAccess* cur, const MemoryLocation& useLoc,
                                   const EscapeInfo* esc);

    // ONE LICM HOIST, applied to the graph instead of rebuilding it (LLVM's
    // MemorySSAUpdater::moveToPlace with BeforeTerminator). `inserted` lists the
    // instructions now at preheader[insertPos ..] in their FINAL order; every
    // position is in the PRE-edit numbering, so this runs after the IR edit and
    // never reads the IR. A moved original is erased from its block; a clone
    // (`isClone`) leaves its original in place.
    struct HoistEdit {
        struct Item {
            CFGBlock* block = nullptr;   // the original's block
            size_t    index = 0;         // and index
            bool      isClone = false;
            bool      operandsRenamed = false;   // its operands now name remat clones
        };
        CFGBlock* preheader = nullptr;
        size_t insertPos = 0;
        std::vector<Item> inserted;
    };
    // Applies `e` and returns true, or returns false having changed NOTHING when the
    // edit is one this cannot express -- a memory Def moved, a clone of a memory
    // access, or a moved access whose address operands were renamed (its location
    // would resolve differently) -- and the caller must invalidate instead.
    bool applyHoist(const HoistEdit& e);

    static uint64_t key(const CFGBlock* b, int idx) {
        return instrKey(b, static_cast<size_t>(idx));
    }
};

// The cached MemorySSA for in-place update. The result is built non-const and
// cached behind a const pointer; its ONLY writer is applyHoist, and a caller that
// updates it must then drop everything else the edit staled with
// AnalysisManager::invalidateExcept<MemorySSAAnalysis>.
MemorySSAResult& updatableMemorySSA(const std::shared_ptr<const MemorySSAResult>& cached);

// Throws std::logic_error naming the first difference when `updated` is not the
// graph a fresh build of `cfg` produces (accesses, links, locations, phis). Run
// after an applyHoist under `verify-licm-updates`.
void verifyMemorySSAAgainstRebuild(CFG& cfg, AnalysisManager& am, const MemorySSAResult& updated,
                                   const MemorySSAResult::HoistEdit& edit);

// RESOLVE AN ACCESS'S LOCATION *AND* ITS EXTENT, as one step. A location without an
// extent is one every consumer must then treat as able to touch any offset of its
// base, so the two belong together: `resolveAccessAddr` gives the address,
// `Function::slotLayout` bounds an INDEXED access to the sub-object it indexes
// (gcc's `ao_ref::max_size`; see `MemoryLocation::maxSize`).
//
// Use this rather than calling `resolveAccessAddr` directly. It is in the header
// because the callers are not confined to one file -- any pass that builds an access
// location needs the bound too, and a resolve-then-bound pair repeated per site is
// how one site ends up missing it.
// `byteCount` is the access WIDTH: `in.size` for an ordinary load/store, `in.imm`
// for an aggregate copy/fill whose width does not fit the opcode's size field.
MemoryLocation accessLoc(const Instruction& in, const CFGBlock* b,
                         size_t idx, const ReachingDefsResult& rd,
                         const Function* fn, int64_t byteCount);

// Same finalisation for the `#asm`-payload form, where the address is a bare base
// vreg and the width comes from the declared memory range.
MemoryLocation rangeLoc(VReg base, const CFGBlock* b, size_t idx,
                        const ReachingDefsResult& rd, int64_t byteCount,
                        const Function* fn);

// Cacheable analysis. Depends on Dominance (IDF + dom-walk), ReachingDefs (root
// resolution for `loc`) and Escape (the alias proofs).
class MemorySSAAnalysis : public Analysis<std::shared_ptr<const MemorySSAResult>> {
public:
    const char* name() const override { return "MemorySSA"; }
    static std::vector<DependencyRunner> dependencies();
    std::shared_ptr<const MemorySSAResult> runAnalysis(CFG& cfg, AnalysisManager& am) override;
};
