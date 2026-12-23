#include <transphorm/cfg/analyses/memory_location.h>

#include <transphorm/callable_registry.h>
#include <transphorm/cfg_pass_timer.h>
#include <transphorm/field_tag.h>
#include <transphorm/frame_slot.h>
#include <transphorm/ir_access.h>          // isMemLoad
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>    // FLAG_TBAA_* (accessClassOf)
#include <transphorm/ISymbol.h>
#include <transphorm/mem_operand.h>      // slotAddress (collectCleanupObjects)
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kAliasNoprove
#include <transphorm/type_registry.h>   // needsCleanup (collectCleanupObjects)

#include <transphorm/cfg/cfg_debug.h>          // CFG_DEBUG_PRINT -- the address walk's exits
#include <transphorm/cfg/verify.h>             // checkSameLocationClaim, defined below

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <unordered_map>
#include <variant>
#include <vector>

// A `Local` slot id is a BYTE ADDRESS, not an object number, and that is the one
// slot kind where the id cannot serve as a base identity.
//
// FrameFinalize resolves `Local` index N to `[RBP - N]` (frame_finalize.cpp, the
// FrameSlotKind::Local arm): IRGen mints the id from the MAGNITUDE of the offset it
// assigned, so two ids two apart name two adjacent bytes -- of the same object, as
// often as not. Every other kind is a real object number with a fixed stride
// (Spill and StackParam step by 8, OutgoingArg by 8) or addresses inside itself
// through `imm` (ParamHome), so for those the id IS an identity.
//
// Id-as-identity gives a wrong answer in the UNSAFE direction, because `alias()`
// only compares byte ranges once the bases match. A 3-byte struct at `[RBP-3]` is
// written as `slot(3)` for its first two bytes and `slot(1)` for its third -- both
// legal spellings -- and read back as `lea slot(3)` + `[base+2]`. Under
// id-as-identity those are three different objects, so the read does not count as
// a read and dead-store elimination deletes both writes.
//
// So two Local locations are COMPARED in one coordinate -- the RBP-relative byte,
// which is what the encoding actually means -- while the location keeps its raw id.
// Precision is not lost: two distinct locals still have disjoint byte ranges and
// still answer NoAlias. Only genuinely overlapping bytes alias.
//
// THE RAW ID HAS TO SURVIVE, and that is why this is a comparison rule rather than
// a normalization at construction. `MemorySSAResult::callCanReach` asks whether a
// slot's address escaped to a callee by looking the id up in `escapedFrameSlots`
// (memory_ssa.h), and that set is keyed by the raw id. Rewriting every local to one
// shared base would make every local miss that lookup, so each one would read as
// "no callee can name this", and DSE would delete stores to locals whose address
// had been handed to a call.
bool isLocalSlot(const MemoryLocation& L) {
    if (L.frameSlot < 0) return false;
    return isLocalFrameSlot(FrameSlotId{static_cast<uint32_t>(L.frameSlot)});
}

const TypeInfo* localObjectType(const MemoryLocation& L, const Function* fn) {
    if (!fn || !isLocalSlot(L)) return nullptr;
    // A Local slot id is `-offset` (see makeFrameSlot call sites): inverted, it is the key
    // drop elaboration published.
    const int32_t key = -static_cast<int32_t>(frameSlotIndex(FrameSlotId{static_cast<uint32_t>(L.frameSlot)}));
    const auto it = fn->slotLayout.find(key);
    return it == fn->slotLayout.end() ? nullptr : it->second;
}

bool isCalleeArgArea(const MemoryLocation& L) {
    if (L.frameSlot < 0) return false;
    const FrameSlotKind k = frameSlotKind(FrameSlotId{static_cast<uint32_t>(L.frameSlot)});
    return k == FrameSlotKind::OutgoingArg || k == FrameSlotKind::Shadow;
}

bool isExactLocalRange(const MemoryLocation& L) {
    return !L.wildcard && !L.imprecise && L.size != 0 && isLocalSlot(L);
}

// See the declaration in memory_location.h for the contract.
int64_t comparisonOffset(const MemoryLocation& L) {
    if (!isLocalSlot(L)) return L.offset;
    return L.offset + localFrameSlotByte(FrameSlotId{static_cast<uint32_t>(L.frameSlot)});
}

// See the declaration in memory_location.h for the contract.
const TypeInfo* ownedRegisterResultType(const Instruction& call, TypeRegistry& types) {
    if (call.callResult == NO_REG) return nullptr;
    TypeInfo::ConstPointer t = call.callReturnType;
    if (!t || !types.needsCleanup(t) || t->returnByAddress()) return nullptr;
    return t;
}

// See the declaration in memory_location.h for the contract.
const TypeInfo* droppedCallResultType(const Instruction& in, TypeRegistry& types) {
    return in.op == OpRegistry::CALL ? ownedRegisterResultType(in, types) : nullptr;
}

// See the declaration in memory_location.h for the contract.
std::vector<std::pair<int64_t, int64_t>> collectCleanupObjects(const CFG& cfg,
                                                               TypeRegistry& types) {
    std::vector<std::pair<int64_t, int64_t>> objects;
    // The owned call results, and every register a copy carries one into.
    std::unordered_map<VReg, TypeInfo::ConstPointer> owned;
    for (const auto& bptr : cfg.blocks) {
        if (!bptr->irBlock) continue;
        for (const Instruction& in : bptr->irBlock->instructions) {
            if (TypeInfo::ConstPointer t = InstrAccess::stackAllocType(in)) {
                if (!types.needsCleanup(t)) continue;
                const int64_t begin = in.markerSlotOffset();
                objects.emplace_back(begin, begin + static_cast<int64_t>(t->size));
            } else if (TypeInfo::ConstPointer r = droppedCallResultType(in, types)) {
                owned.emplace(in.callResult, r);
            }
        }
    }
    if (owned.empty()) return objects;
    for (bool grew = true; grew; ) {
        grew = false;
        for (const auto& bptr : cfg.blocks) {
            if (!bptr->irBlock) continue;
            for (const Instruction& in : bptr->irBlock->instructions) {
                if (in.op != Op::MOV_RR && in.op != Op::COPY) continue;
                auto it = owned.find(in.rs1);
                if (it != owned.end() && owned.emplace(in.rd, it->second).second) grew = true;
            }
        }
    }
    // The slots a store homes one in: where drop elaboration will destroy it.
    for (const auto& bptr : cfg.blocks) {
        if (!bptr->irBlock) continue;
        for (const Instruction& in : bptr->irBlock->instructions) {
            if (in.op != Op::MOV_MR) continue;
            auto it = owned.find(in.rs1);
            if (it == owned.end()) continue;
            const std::optional<SlotAddr> sa = slotAddress(in);
            if (!sa || !isLocalFrameSlot(sa->slot)) continue;
            const int64_t begin = localFrameSlotByte(sa->slot) + sa->offset;
            objects.emplace_back(begin, begin + static_cast<int64_t>(it->second->size));
        }
    }
    return objects;
}

bool insideCleanupObject(const MemoryLocation& L,
                         const std::vector<std::pair<int64_t, int64_t>>& objects) {
    if (!isLocalSlot(L)) return false;
    const int64_t at = comparisonOffset(L);
    for (const auto& [begin, end] : objects)
        if (at >= begin && at < end) return true;
    return false;
}

// See the declaration in memory_location.h for the contract.
MemoryBaseClass memoryBaseClass(const MemoryLocation& L) {
    if (L.frameSlot < 0) return {0, static_cast<int64_t>(L.root.num())};
    if (isLocalSlot(L)) return {1, 0};
    return {2, static_cast<int64_t>(L.frameSlot)};
}

MustAliasKey mustAliasKey(const MemoryLocation& L) {
    return {memoryBaseClass(L), comparisonOffset(L), L.size};
}

// Do these two name the same base? Two locals always do -- they share the frame,
// and the byte ranges above decide the rest.
bool sameMemoryBase(const MemoryLocation& a, const MemoryLocation& b) {
    return memoryBaseClass(a) == memoryBaseClass(b);
}

Flag kFieldAliasing{"field-aliasing", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                    "accesses of two different fields of one struct type never meet: an array field's index stays inside it; =0 lets any two of an object's fields meet"};

Flag kFieldAliasingNested{"field-aliasing-nested", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                          "field-aliasing looks at every struct an access lies in, not only the innermost: s.kin.M[i] and s.md[j] never meet"};

Flag kAliasDistinctGlobals{"alias-distinct-globals", FlagTier::Tuning, CacheImpact::ModuleOutput, true,
                           "two different global variables of one module never overlap; =0 decides as for any two pointers"};

std::string describeMemoryLocation(const MemoryLocation& L) {
    if (L.wildcard) return std::string("wildcard");
    char base[48];
    // A LOCAL prints in the coordinate it is compared in, not as a slot number:
    // its id is a byte magnitude, so `slot#536870916` and `slot#536870914` look
    // like two objects and are two bytes of one. `rbp-3` and `rbp-1` say that.
    if (isLocalSlot(L))
        std::snprintf(base, sizeof(base), "rbp%+lld",
                      (long long)localFrameSlotByte(
                          FrameSlotId{static_cast<uint32_t>(L.frameSlot)}));
    else if (L.frameSlot >= 0) std::snprintf(base, sizeof(base), "slot#%d", L.frameSlot);
    else                  std::snprintf(base, sizeof(base), "v%d", static_cast<int>(L.root.num()));
    char buf[192];
    const char* why = L.imprecise ? " IMPRECISE" : "";
    // The extension signature is printed only when non-zero, and it has to be
    // printed at all: two locations that differ ONLY by it look identical
    // otherwise, so a MayAlias decline would read as inexplicable.
    char ext[24];
    if (L.indexExtSig) std::snprintf(ext, sizeof(ext), "^x%u",
                                     static_cast<unsigned>(L.indexExtSig));
    else               ext[0] = '\0';
    if (L.index != NO_REG)
        std::snprintf(buf, sizeof(buf), "[%s + v%d%s*%u %+lld] sz=%u%s",
                      base, static_cast<int>(L.index.num()), ext,
                      static_cast<unsigned>(L.indexScale), (long long)L.offset,
                      static_cast<unsigned>(L.size), why);
    else
        std::snprintf(buf, sizeof(buf), "[%s %+lld] sz=%u%s",
                      base, (long long)L.offset,
                      static_cast<unsigned>(L.size), why);
    return std::string(buf);
}

bool aliasProveEnabled() {
    // Sound may-alias-with-proofs is the DEFAULT. Opt OUT with
    // PHORM_ALIAS_NOPROVE to A/B against the unsound
    // different-root => NoAlias heuristic. Bench (matmul/sha1/fib/strfind/...)
    // showed no regression vs the heuristic -- the structural proofs (distinct
    // allocation / escape / underlying-object) recover the load-hoists that
    // mattered, and the conservative default even relieves pressure in a couple.
    static const int v = kAliasNoprove ? 0 : 1;
    return v != 0;
}

// Is `d` a call to a FRESH allocator (alloc / malloc / __env_alloc)? Such a
// call returns memory distinct from everything that existed before it, so two
// different fresh-allocation call sites cannot alias. `realloc` is deliberately
// excluded -- it can return its own input pointer.
static bool isFreshAllocCall(const Instruction* d) {
    if (!d || d->op != OpRegistry::CALL || d->callTarget == nullptr)
        return false;
    static const ISymbol kAlloc    = ISYM("alloc");
    static const ISymbol kMalloc   = ISYM("malloc");
    static const ISymbol kEnvAlloc = ISYM("__env_alloc");
    const ISymbol n = d->callTarget->name;
    return n == kAlloc || n == kMalloc || n == kEnvAlloc;
}

// Distinct-allocation proof: two different fresh-allocation call SITES return
// non-aliasing memory (LLVM BasicAA's noalias-on-allocations).
static bool isDistinctAllocation(const MemoryLocation& a, const MemoryLocation& b) {
    return a.allocSite != kNoAllocSite && b.allocSite != kNoAllocSite &&
           a.allocSite != b.allocSite;
}

// Two different variables of one module's globals (LLVM's rule for identified objects): a
// GLOBAL_ADDR names a variable's start, and an access stays inside its variable, as it does
// inside a frame slot. Two owners' variables are left undecided.
static bool isDistinctGlobal(const MemoryLocation& a, const MemoryLocation& b) {
    static const bool on = kAliasDistinctGlobals.asBool();
    return on && a.globalStart >= 0 && b.globalStart >= 0 && a.globalModule == b.globalModule &&
           a.globalStart != b.globalStart;
}

// Escape proof: a fresh allocation whose address never escapes this function
// cannot be aliased by a DIFFERENT root -- nothing outside its defining code
// could have captured its address (so no independently-computed pointer can
// point into it). LLVM BasicAA's non-escaping-local rule.
static bool isNonEscapingLocal(const MemoryLocation& loc, const EscapeInfo* esc) {
    return esc != nullptr && loc.root != NO_REG &&
           loc.allocSite != kNoAllocSite && !esc->escapes(loc.root);
}

// Underlying-object proof (BasicAA loaded-pointer): did `x`'s root come from
// loading a pointer out of EXACTLY `y`'s accessed location? If so, a store
// through `x` reaches the pointee -- a distinct object from `y` (the field that
// holds the pointer). Tight (exact offset) form: sound unless a pointer field
// points to its own slot (degenerate -- the field is `T*`, its slot is `T**`).
//
// `y` must be no wider than that field. A wider access -- a struct copy or zero-fill
// starting at it -- also covers the bytes after the field, and the pointer may point
// into those: a list sentinel inside the very struct, an inline buffer beside its
// pointer.
static bool isLoadedFromExactly(const MemoryLocation& x, const MemoryLocation& y) {
    return x.loadedFromRoot != NO_REG && x.loadedFromRoot == y.root &&
           x.loadedFromOffset == y.offset &&
           !y.imprecise && y.size != 0 && y.size <= 8;   // 8: a pointer's width
}


// Try to fold `v` (walked backward through the SSA single-def chain) to a
// compile-time constant integer. Returns std::nullopt on any step we can't
// resolve : a path-merged (multi-def) use, a non-constant leaf (param /
// unknown op), or a chain deeper than the guard. Used by resolveAddrImpl
// below to prove that ONE operand of an ADD_RR is a constant offset -- the
// canonical shape IRGen leaves on every array access with a compile-time
// index (`arr[K]` -> MOV_RI K -> MOVX_RR -> SHL_RI (elemLog2) -> ADD_RR).
// Mirrors the shape amMatchIndex handles in the fold pass, but at ANALYSIS
// time so DSE / LoadCSE / MemorySSA all see the same folded location
// without depending on foldAddressModes having run first.
// A path-merged use has no answer -- the copies on those paths need not agree -- and
// an arriving value has no instruction to inspect.
InstrAccess::AddrDef reachingAddrDef(VReg v, const InstrAccess::AddrDef& user,
                                     const ReachingDefsResult& rd) {
    std::vector<const Definition*> defs = rd.getDefsReachingUse(user.blk, user.idx, v);
    if (defs.size() != 1 || defs[0]->isEntryDef()) return {};
    return {&defs[0]->block->irBlock->instructions[defs[0]->instrIndex],
            defs[0]->block, defs[0]->instrIndex};
}

static std::optional<int64_t> tryFoldToConst(
    VReg v, const CFGBlock* blk, size_t idx,
    const ReachingDefsResult& rd, int depth) {
    if (depth > 8 || v == NO_REG) return std::nullopt;
    std::vector<const Definition*> defs = rd.getDefsReachingUse(blk, idx, v);
    if (defs.size() != 1) return std::nullopt;
    // A value that ARRIVES at the function has no instruction to walk back
    // into: the "non-constant leaf (param / unknown op)" named above. It has a
    // synthetic entry definition, so the size check does not catch it; the leaf
    // is recognised here.
    if (defs[0]->isEntryDef()) return std::nullopt;
    const Instruction* d = &defs[0]->block->irBlock->instructions[defs[0]->instrIndex];
    const CFGBlock* db = defs[0]->block;
    size_t di = defs[0]->instrIndex;
    switch (d->op) {
        case Op::MOV_RI:
            return d->imm;
        case Op::MOV_RR:
        case Op::COPY:
            // Sign/zero-extension : the widened value equals the source
            // value bit-for-bit under signed representation (or under any
            // representation for a value already in range for the smaller
            // type), so folding a constant through MOVX_RR is exact. An
            // array index carries one of these between the constant-producing
            // MOV_RI and the SHL_RI/ADD_RR that consumes it.
        case Op::MOVX_RR:
            return tryFoldToConst(d->rs1, db, di, rd, depth + 1);
        case Op::SHL_RI: {
            auto sub = tryFoldToConst(d->rs1, db, di, rd, depth + 1);
            if (!sub || d->imm < 0 || d->imm > 63) return std::nullopt;
            return *sub << d->imm;
        }
        case Op::ADD_RI: {
            auto sub = tryFoldToConst(d->rs1, db, di, rd, depth + 1);
            if (!sub) return std::nullopt;
            return *sub + d->imm;
        }
        case Op::SUB_RI: {
            auto sub = tryFoldToConst(d->rs1, db, di, rd, depth + 1);
            if (!sub) return std::nullopt;
            return *sub - d->imm;
        }
        default:
            return std::nullopt;
    }
}

// The phis one address walk is resolving through (AddrWalkRun::stepPhi), shared by the
// walks of their inputs. `open` holds the phis whose inputs are being walked, outermost
// first: a walk arriving back at one is going round a loop. `visits` bounds the whole
// walk: phis merging phis (a chain of diamonds, each joining `p` and `p + 8`) walk every
// path, 2^depth of them, so past kMaxPhiVisits the phi is left a root.
struct AddrPhiWalk {
    static constexpr int kMaxPhiVisits = 64;
    std::vector<const Instruction*> open;
    int visits = 0;
};

MemoryLocation resolveAddrImpl(VReg base, int64_t startDisp,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd,
    int loadedFromDepth);

// The state of one backward address walk (resolveAddrImpl) and its phases.
struct AddrWalkRun {
    // How one step of the walk ended: keep walking, stop with `cur` as the root, or
    // stop at a path merge (the caller returns the vreg-rooted imprecise location).
    enum class Exit { Continue, Stop, PathMerged };

    const ReachingDefsResult& rd;
    AddrPhiWalk& phis;
    VReg cur = NO_REG;
    int64_t off = 0;
    const CFGBlock* blk = nullptr;
    size_t idx = 0;
    bool imprecise = false;
    int32_t frameSlot = -1;                            // set iff the walk ends at a slot-form LEA
    // A scaled index folded out of an ADD_RR on the way down (see the ADD_RR case).
    // Carried here rather than attached at the end because the walk may cross
    // several links after the index, and the OFFSET keeps accumulating past it.
    VReg    idxReg   = NO_REG;
    uint8_t idxScale = 0;
    uint32_t idxExtSig = 0;
    bool    multiIndex = false;                        // a second index was crossed
    const Instruction* rootDef = nullptr;              // def the trace stops at (provenance)
    const CFGBlock* rootBlk = nullptr;                 // program point of rootDef
    size_t rootIdx = 0;
    bool reachedOpenPhi = false;                       // stopped at one of `phis.open`

    Exit walk();
    Exit step();
    bool foldConstAddRR(const Instruction* d, const Definition* def);
    Exit stepPhi(const Definition* def, const Instruction* d);
    Exit stepAddrLink(const Definition* def, const Instruction* d);
    void recordLoadedFrom(MemoryLocation& loc, int loadedFromDepth) const;
    MemoryLocation finish(int loadedFromDepth) const;
};

// Steps until the walk stops, merges or runs out of guard (Continue: `cur` is still a
// register, unresolved).
AddrWalkRun::Exit AddrWalkRun::walk() {
    for (int guard = 0; guard < 64 && cur != NO_REG; ++guard) {
        const Exit e = step();
        if (e != Exit::Continue) return e;
    }
    return cur == NO_REG ? Exit::Stop : Exit::Continue;
}

AddrWalkRun::Exit AddrWalkRun::step() {
    std::vector<const Definition*> defs = rd.getDefsReachingUse(blk, idx, cur);
    // No reaching def, or a value that ARRIVES at the function (a parameter's
    // synthetic entry definition) -> this is the root: there is nothing further
    // back to trace.
    // WHY THE WALK STOPPED is traced. A location that fails to resolve to a frame
    // slot is indistinguishable, in every consumer, from one that genuinely
    // aliases: `alias()` proves NoAlias for two distinct slots, so a surviving
    // MayAlias between two stack objects is almost always a walk that ended early.
    if (defs.empty()) {
        CFG_DEBUG_PRINT("AddrWalk", "  stop at v%d (+%lld): no reaching def\n",
                        (int)cur.num(), (long long)off);
        return Exit::Stop;
    }
    if (defs.size() == 1 && defs[0]->isEntryDef()) {
        CFG_DEBUG_PRINT("AddrWalk", "  stop at v%d (+%lld): arrives at the function\n",
                        (int)cur.num(), (long long)off);
        return Exit::Stop;
    }
    // More than one def reaches this use -> a genuine path-merge; the value
    // (and thus the address) is path-dependent -> wildcard. Tracing one of
    // them would resolve its OPERAND at only that def's program point and
    // miss the other path's root -- an unsound under-approximation that could
    // hoist a load past a store it actually aliases. The common
    // recompute-before-each-use case (`lea rax,[rcx]` re-emitted per access)
    // is size==1 here: each recompute kills the prior, so exactly one reaches.
    if (defs.size() > 1) {
        CFG_DEBUG_PRINT("AddrWalk",
                        "  stop at v%d (+%lld): %zu reaching defs (path-merged)\n",
                        (int)cur.num(), (long long)off, defs.size());
        // STOP, BUT KEEP THE ROOT. The argument above is against CONTINUING the
        // walk -- resolving one def's operand would adopt a root that only one
        // path establishes. It is not an argument against `cur` itself: `[cur +
        // off]` describes "whatever cur holds at this use, plus off", and that
        // is true on EVERY path, however cur was defined. Discarding it for a
        // wildcard throws away the one fact the walk did establish.
        //
        // The non-address-def exit below stops exactly this way
        // (`rootDef = d; break;` -> a vreg-rooted location).
        //
        // `imprecise` does all the work a wildcard would do here, and it
        // is checked: `resolveAccessAddr` leaves `maxSize` 0 for an imprecise
        // location, so no range-overlap proof can run; the indexed MustAlias arm
        // needs `index != NO_REG`, which this never has; and the second MustAlias
        // arm is guarded by an explicit `a.imprecise || b.imprecise -> MayAlias`.
        // So the ONLY answers a wildcard would not give are the different-root
        // NoAlias proofs (distinct allocation, non-escaping local, loaded-pointer
        // provenance), each sound on its own terms. A wildcard Use refuses every
        // store promotion candidate in the loop, so a path-merged pointer read
        // (the oset walk's `node`/`pos`/`depth`) would keep all of them in memory.
        return Exit::PathMerged;
    }
    const Instruction* d = &defs[0]->block->irBlock->instructions[defs[0]->instrIndex];
    if (d->op == Op::MOVX_RR) {
        // Sign/zero-extension of an address term : the extended 64-bit
        // value IS what goes into the SIB / base slot. Trace through to
        // the pre-extended source. Every signed sub-int64 array
        // index carries one of these ; without this the base of any
        // constant-index array access looks like a fresh root.
        cur = d->rs1;
        blk = defs[0]->block; idx = defs[0]->instrIndex;
        return Exit::Continue;
    }
    if (d->op == Op::ADD_RR && foldConstAddRR(d, defs[0])) return Exit::Continue;
    if (d->op == OpRegistry::PHI) return stepPhi(defs[0], d);
    return stepAddrLink(defs[0], d);
}

// A PHI WHOSE EVERY INPUT IS AN ADDRESS INTO ONE FRAME SLOT is an address into that slot:
// whichever edge was taken, the value is one of them. Two predecessors that each compute
// `lea [s]` meet in one, and an access through it is an access to `s`. Stopped here, it is
// rooted at the phi's vreg: sound (SlotEscapeRun tracks the phi as derived from `s`, so
// alias() keeps it MayAlias with `s`), but SRA cannot place it in the slot.
//
// Each input is walked from the end of its predecessor. One that arrives back at a phi
// being resolved goes round a loop (`p = phi(lea [s], p + 8)`): optimistically that phi's
// slot, and if every input that leaves the web is the slot's address, every value the web
// takes is -- each link is an address derivation. The offset is kept only when every input
// gives the same one and no input crosses an index or a loop; otherwise the location is
// the slot, imprecise. Anything else -- an input that is not the slot's address, another
// slot, an unwalkable edge -- leaves the phi a root, as before.
AddrWalkRun::Exit AddrWalkRun::stepPhi(const Definition* def, const Instruction* d) {
    if (std::find(phis.open.begin(), phis.open.end(), d) != phis.open.end()) {
        reachedOpenPhi = true;
        rootDef = d;
        rootBlk = def->block; rootIdx = def->instrIndex;
        return Exit::Stop;
    }
    const CFGBlock* pb = def->block;
    if (d->callArgs.empty() || d->callArgs.size() != pb->predecessors.size() ||
        ++phis.visits > AddrPhiWalk::kMaxPhiVisits)
        return stepAddrLink(def, d);
    phis.open.push_back(d);
    int32_t slot = -1;
    int64_t offset = 0;
    bool exact = true;
    bool ok = true;
    for (size_t p = 0; p < d->callArgs.size() && ok; ++p) {
        const CFGBlock* pred = pb->predecessors[p];
        if (d->callArgs[p] == NO_REG || !pred->irBlock) { ok = false; break; }
        AddrWalkRun in{rd, phis, d->callArgs[p], 0, pred, pred->irBlock->instructions.size()};
        if (in.walk() != Exit::Stop) { ok = false; break; }
        if (in.reachedOpenPhi) {
            if (in.off != 0 || in.imprecise) exact = false;
            continue;
        }
        if (in.cur != NO_REG || in.frameSlot < 0 || (slot >= 0 && in.frameSlot != slot)) { ok = false; break; }
        if (in.imprecise || (slot >= 0 && in.off != offset)) exact = false;
        slot = in.frameSlot;
        offset = in.off;
    }
    phis.open.pop_back();
    if (!ok || slot < 0) {
        CFG_DEBUG_PRINT("AddrWalk", "  phi v%d: an input is not one slot's address\n", (int)cur.num());
        return stepAddrLink(def, d);
    }
    frameSlot = slot;
    if (exact) {
        off += offset;
    } else {
        // An index below the phi is not carried, and an index recorded above it no
        // longer identifies the element: the offset under it is not known.
        imprecise = true;
        idxReg = NO_REG; idxScale = 0; idxExtSig = 0;
        multiIndex = true;
    }
    rootDef = d;
    rootBlk = def->block; rootIdx = def->instrIndex;
    cur = NO_REG;
    return Exit::Stop;
}

// `arr[K]` (K compile-time constant) lowers to
//   base +  SHL_RI(MOVX_RR(MOV_RI K), log2(elemSize))
// -> ADD_RR(base, const_offset). If EITHER operand folds to a
// constant via the single-def chain walker above, add it to the
// cumulative disp and continue tracing the OTHER as the ongoing
// base pointer. If neither side is a constant, fall through :
// ADD_RR (with two dynamic operands) is a real address add, and
// rootDef=ADD_RR keeps the existing provenance path below.
// Returns true when an operand folded (the walk continues on the other one).
bool AddrWalkRun::foldConstAddRR(const Instruction* d, const Definition* def) {
    const CFGBlock* db = def->block;
    size_t di = def->instrIndex;
    if (auto rhs = tryFoldToConst(d->rs2, db, di, rd, 0)) {
        off += *rhs;
        cur = d->rs1;
        blk = db; idx = di;
        return true;
    }
    if (auto lhs = tryFoldToConst(d->rs1, db, di, rd, 0)) {
        off += *lhs;
        cur = d->rs2;
        blk = db; idx = di;
        return true;
    }
    return false;
}

AddrWalkRun::Exit AddrWalkRun::stepAddrLink(const Definition* def, const Instruction* d) {
    // Every other link -- a slot or register LEA, a copy, a constant offset, a
    // dynamic `base + index` -- is InstrAccess::addrStep's, the step MemorySSA's
    // slot-escape derivation takes too.
    const InstrAccess::AddrStep st = InstrAccess::addrStep(
            {d, def->block, def->instrIndex},
        [&](VReg v, const InstrAccess::AddrDef& user) { return reachingAddrDef(v, user, rd); });
    if (st.kind == InstrAccess::AddrStep::Kind::Slot) {
        // A SLOT-FORM lea ENDS the walk: the slot is an object identity, not a
        // distance, and there is no base register past it.
        frameSlot = st.slot;
        off += st.offset;
        rootDef = d;
        rootBlk = def->block; rootIdx = def->instrIndex;
        cur = NO_REG;
        return Exit::Stop;
    }
    if (st.kind == InstrAccess::AddrStep::Kind::Indexed) {
        // Continue on the BASE and record the index, so the location stays rooted
        // in the OBJECT: that is what lets `boundInObject` bound it and the
        // same-base range rule separate `it.indices[d]` from `it.node`. The offset
        // is unknown within the object, so `imprecise`.
        //
        // Only ONE index is modelled. A second one would need both carried, and one
        // recorded index with another silently dropped claims precision the
        // location does not have -- so a second drops the first, for good.
        imprecise = true;
        if (!multiIndex && idxReg == NO_REG) {
            idxReg   = st.index;
            idxScale = st.scale;
            // Canonicalized exactly as noteIndexedAccess does a SIB index, so two
            // copies or widens of one index compare equal.
            canonicalizeIndexScale(idxReg, idxScale, idxExtSig,
                                   def->block, def->instrIndex, rd);
        } else {
            idxReg = NO_REG; idxScale = 0; idxExtSig = 0;
            multiIndex = true;
        }
    }
    if (st.kind == InstrAccess::AddrStep::Kind::Through ||
        st.kind == InstrAccess::AddrStep::Kind::Indexed) {
        off += st.offset;
        cur = st.next;
        blk = def->block; idx = def->instrIndex;  // resolve the operand at the def's point
        return Exit::Continue;
    }
    // DO NOT FORWARD A CALL'S RESULT TO ITS HIDDEN RETURN ARGUMENT HERE. It looks
    // safe -- `call oset.begin@oset<int>` is the commonest place this walk gives
    // up, and recovering the slot would let `alias()`'s existing distinct-slot
    // rule fire -- and it is UNSOUND: DSE then drops a store the iterator needs,
    // and `run_oset_tu` faults inside JIT'd `_os_advance_slow` on a null deref.
    //
    // The premise is what fails: the rule needs the callee to return the hidden
    // pointer in RAX, which is an MSVC C++ convention and NOT Phorm's -- nothing
    // in CC lowering or the return path assigns it, so `callResult` holds whatever
    // RAX happened to be. IRGen yields `hiddenRetPtrReg` as the call expression's
    // value (irgen_exprs.cpp); only a `callResult` that is an explicit COPY of
    // `callArgs[0]` -- which this walk traverses -- names the same pointer.
    //
    // THE CATCH-ALL EXIT, and WHICH def it gave up on. This is where a location
    // silently loses its frame slot: the walk stops with `cur` as the root and
    // `frameSlot` still -1, and every consumer then sees a vreg-rooted access
    // that `alias()` cannot separate from a slot. Naming the instruction is the
    // difference between "unresolvable" and "one opcode short of resolvable".
    CFG_DEBUG_PRINT("AddrWalk", "  stop at v%d (+%lld): non-address def %s\n",
                    (int)cur.num(), (long long)off, renderInstr(*d).c_str());
    rootDef = d;                                   // non-address def -> root's def (provenance)
    rootBlk = def->block; rootIdx = def->instrIndex;
    return Exit::Stop;
}

MemoryLocation AddrWalkRun::finish(int loadedFromDepth) const {
    const uint64_t allocSite = (rootDef && rootBlk && isFreshAllocCall(rootDef))
                                   ? instrKey(rootBlk, rootIdx) : kNoAllocSite;
    MemoryLocation loc{cur, off, 0, imprecise, false, allocSite};
    loc.frameSlot = frameSlot;
    if (rootDef && rootDef->op == OpRegistry::GLOBAL_ADDR) {
        const GlobalAddr g = std::get<GlobalAddr>(memOperand(*rootDef));
        loc.globalModule = g.module;
        loc.globalStart = g.offset;
    }
    // The index the walk crossed, if exactly one. resolveAccessAddr drops it when the
    // instruction carries a SIB index of its own.
    if (idxReg != NO_REG) {
        loc.index       = idxReg;
        loc.indexScale  = idxScale;
        loc.indexExtSig = idxExtSig;
    }
    recordLoadedFrom(loc, loadedFromDepth);
    return loc;
}

void AddrWalkRun::recordLoadedFrom(MemoryLocation& loc, int loadedFromDepth) const {
    // Underlying-object provenance for the loaded-pointer NoAlias proof: record
    // WHERE the pointer underlying this address was loaded from. A store through
    // such a pointer reaches the pointee -- a distinct object from that source
    // field. Purely additive: root/offset/wildcard are NOT changed.
    if (loadedFromDepth > 0 && rootDef && rootBlk) {
        if (isMemLoad(rootDef->op)) {
            // The root IS a loaded pointer -> provenance is the load's source addr:
            // an unindexed register address. (A pointer loaded from a frame slot has
            // no vreg root to record; the provenance is a vreg.)
            const MemOperand srcAddr = memOperand(*rootDef);
            const RegAddr* srcReg = std::get_if<RegAddr>(&srcAddr);
            if (srcReg && srcReg->index == NO_REG) {
                MemoryLocation src = resolveAddrImpl(srcReg->base, srcReg->disp,
                                                     rootBlk, rootIdx, rd, loadedFromDepth - 1);
                if (!src.wildcard) {
                    loc.loadedFromRoot   = src.root;
                    loc.loadedFromOffset = src.offset;
                }
            }
        } else if (rootDef->op == Op::ADD_RR) {
            // Address add (base + index): inherit provenance from whichever
            // operand is itself a loaded pointer (the base; the other is the
            // index). `data[i]` lowers to ADD_RR(data, i*scale), and `data` was
            // loaded from the field we want to prove the store can't clobber.
            for (VReg opnd : { rootDef->rs1, rootDef->rs2 }) {
                if (opnd == NO_REG) continue;
                MemoryLocation src = resolveAddrImpl(opnd, 0, rootBlk, rootIdx, rd,
                                                     loadedFromDepth - 1);
                if (src.loadedFromRoot != NO_REG) {
                    loc.loadedFromRoot   = src.loadedFromRoot;
                    loc.loadedFromOffset = src.loadedFromOffset;
                    break;
                }
            }
        }
    }
}

MemoryLocation resolveAddrImpl(VReg base, int64_t startDisp,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd,
    int loadedFromDepth) {
    AddrPhiWalk phis;
    AddrWalkRun run{rd, phis, base, startDisp, useBlock, useIdx};
    if (run.walk() == AddrWalkRun::Exit::PathMerged) return {run.cur, run.off, 0, true, false};
    return run.finish(loadedFromDepth);
}

MemoryLocation resolveAddr(VReg base, int64_t startDisp,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd) {
    // Depth 2: one address-add (ADD_RR base+index) indirection above the load.
    return resolveAddrImpl(base, startDisp, useBlock, useIdx, rd, /*loadedFromDepth=*/2);
}

MemOperand accessOperand(const Instruction& in) {
    // An aggregate op has no memory operand of the table's shape: its destination is
    // the register in rs1 alone, with no displacement.
    if (isAggregateMemOp(in.op)) return RegAddr{in.rs1, NO_REG, 0, 0, 0};
    return memOperand(in);
}

// The value kind an access moves (MemoryLocation::accessClass): the SOURCE type IRGen
// tagged it with (FLAG_TBAA_*), never the opcode. The opcode says how the bytes move,
// not what they are -- the compiler copies doubles through GPRs and structs through
// XMM -- so only a site that knew the type may class it, and an untagged access is
// Unknown.
MemAccessClass accessClassOf(const Instruction& in) {
    if (in.hasFlag(FLAG_TBAA_INT)) return MemAccessClass::IntScalar;
    if (in.hasFlag(FLAG_TBAA_FP)) return MemAccessClass::FpScalar;
    return MemAccessClass::Unknown;
}

bool separatedByType(MemAccessClass a, MemAccessClass b) {
    static const bool strictAliasing = kStrictAliasing.asBool();
    return strictAliasing && a != MemAccessClass::Unknown && b != MemAccessClass::Unknown && a != b;
}

uint32_t fieldTagOf(const Instruction& in) {
    return fieldTagBytes(in.fieldTag) == in.operandBytes() ? in.fieldTag : 0;
}

bool separatedByField(uint32_t a, uint32_t b) {
    static const bool on = kFieldAliasing.asBool();
    static const bool nested = kFieldAliasingNested.asBool();
    return on && differentFieldsOfOneStruct(a, b, !nested);
}

bool readsConstMemory(const Instruction& in) {
    static const bool constUnwritten = kConstGlobalsUnwritten.asBool();
    return constUnwritten && in.hasFlag(FLAG_READS_CONST);
}

bool accessesSeparated(const Instruction& a, const Instruction& b) {
    // Exactly one: a store is never marked (alias() gives the reason).
    return readsConstMemory(a) != readsConstMemory(b) || separatedByType(accessClassOf(a), accessClassOf(b)) ||
           separatedByField(fieldTagOf(a), fieldTagOf(b));
}

MemoryLocation resolveAccessAddr(const Instruction& in,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd) {
    const MemOperand addr = accessOperand(in);
    // A masked store writes only the lanes its mask selects: a may-write of its range,
    // never a MustAlias overwrite, so it is never exact (gcc's IFN_MASK_STORE is the same
    // may-def to its DSE). An AVX-512 masked access (an op with a k mask), load or store, touches only its mask's lanes the same way: a load of it is no value
    // a store forwards or another load equals.
    const bool partial = isMaskedStore(in.op) || in.mask != NO_REG;
    // DIRECT slot form: there is no address to walk, and the slot is an object
    // identity, not a distance -- folding it into the offset is the very confusion
    // this function exists to prevent.
    if (const SlotAddr* s = std::get_if<SlotAddr>(&addr)) {
        MemoryLocation loc;
        loc.frameSlot = static_cast<int32_t>(s->slot.raw);
        loc.offset    = s->offset;
        loc.size      = in.size;
        // Direct slot form has no index, so the access is EXACT: gcc's
        // `size == max_size`, which is also what licenses a MustAlias answer.
        loc.imprecise = partial;
        if (!partial) loc.maxSize = in.size;
        loc.accessClass = accessClassOf(in);
        loc.readOnly = readsConstMemory(in);
        loc.fieldTag = fieldTagOf(in);
        return loc;
    }
    const RegAddr& r = std::get<RegAddr>(addr);
    MemoryLocation loc = resolveAddr(r.base, 0, useBlock, useIdx, rd);
    loc.offset += r.disp;
    loc.size    = in.size;
    // TWO INDEXES ARE NONE. An index the walk recorded below the base identifies the
    // address only when it is the only one; with the instruction's own SIB index on
    // top, two `[p + i*4]` accesses with different SIB indexes would compare as one
    // element. noteIndexedAccess will not record the SIB index either: `imprecise`
    // is already set.
    if (r.index != NO_REG && loc.index != NO_REG) {
        loc.index = NO_REG; loc.indexScale = 0; loc.indexExtSig = 0;
    }
    // EXACT unless the address walk left an index behind. An indexed access keeps
    // maxSize 0 (unconstrained, both directions) until something can bound the
    // sub-object it indexes; see the field's note. `imprecise` for any OTHER reason
    // (a merged address, an unknown op) is also unbounded -- the offset itself is
    // not trustworthy then, so a span measured from it would be meaningless.
    if (partial) loc.imprecise = true;
    if (!loc.imprecise && !loc.wildcard) loc.maxSize = in.size;
    loc.accessClass = accessClassOf(in);
    loc.readOnly = readsConstMemory(in);
    loc.inBuffer = in.hasFlag(FLAG_IN_BUFFER);
    loc.fieldTag = fieldTagOf(in);
    return loc;
}

// The SINGLE def reaching `v` at this use, or nullptr when there is not one.
//
// The SCOPE half of every origin walk in this file: exactly one reaching def? not
// an entry def? then which instruction? The walk itself lives in InstrAccess; what
// differs between its callers is only this lookup.
//
// Returning nullptr for a PATH-MERGED use is the load-bearing part: more than one
// reaching def means the copies on those paths need not agree, so the walk must
// stop and let the caller compare the vreg it already has.
static const Instruction* singleReachingDef(VReg v, const CFGBlock* useBlock,
                                            size_t useIdx,
                                            const ReachingDefsResult& rd) {
    return reachingAddrDef(v, {nullptr, useBlock, useIdx}, rd).in;
}

VReg canonicalizeThroughCopies(VReg v, const CFGBlock* useBlock, size_t useIdx,
                               const ReachingDefsResult& rd) {
    // COPIES ONLY. A widen is NOT value-transparent: it changes the
    // representation, so its result is not the same value as its source, and
    // treating it as one would equate a widened index with the narrow one it came
    // from. Crossing one soundly requires carrying its SIGNATURE, which a bare
    // VReg return has nowhere to put -- see canonicalizeIndexScale's final step.
    return InstrAccess::traceCopyOrigin(v, [&](VReg r) -> const Instruction* {
        return singleReachingDef(r, useBlock, useIdx, rd);
    });
}

// Fold a SCALING def out of the index and into the scale, so one address written
// two ways compares equal.
//
// `[base + i*4]` and `[base + off*1]` where `off = i << 2` are the SAME address,
// but they reach alias() as (index=i, scale=4) and (index=off, scale=1), and its
// MustAlias rule requires BOTH fields to match. Not a corner case: strength
// reduction turns an index into a byte offset for one access while another keeps
// the scaled form, and the two then fail to compare (prefix_sum's unrolled
// `dst[i] = dst[i-1] + src[i]` loses every store-to-load forward to it, turning a
// register-carried accumulator into a store->reload chain).
//
// Folds only to a legal SIB scale, so the canonical form is one an address could
// actually have been written in; loops so `(i<<1)<<1` lands where `i<<2` does.
static void foldScaleIntoIndex(VReg& index, uint8_t& scale, const CFGBlock* useBlock,
                               size_t useIdx, const ReachingDefsResult& rd) {
    for (int depth = 0; depth < 4 && index != NO_REG; ++depth) {
        const Instruction* dp = singleReachingDef(index, useBlock, useIdx, rd);
        if (!dp) return;
        const Instruction& d = *dp;
        // FULL-WIDTH ONLY, and this is a soundness guard, not a tuning choice.
        // The SIB index is used at 64 bits, so `[base + i*4]` scales the whole
        // 64-bit value. A 32-bit `shl` TRUNCATES: for an i whose top bits matter,
        // `(i << 2)` computed at 32 bits is not `i * 4` at 64, and folding them
        // together would let this claim MustAlias for two different addresses --
        // which forwards a store to a load that never read it. Anything not
        // provably 64-bit keeps its unfolded answer.
        if (d.size != 8) return;
        // The two spellings a scale arrives in: `idx << k` and `idx * 2^k`.
        uint32_t mult = 0;
        if (d.op == Op::SHL_RI && d.imm >= 0 && d.imm <= 3)
            mult = 1u << static_cast<uint32_t>(d.imm);
        else if (d.op == Op::IMUL_RI &&
                 (d.imm == 1 || d.imm == 2 || d.imm == 4 || d.imm == 8))
            mult = static_cast<uint32_t>(d.imm);
        if (!mult || d.rs1 == NO_REG) return;
        const uint32_t combined = static_cast<uint32_t>(scale ? scale : 1) * mult;
        if (combined != 1 && combined != 2 && combined != 4 && combined != 8) return;
        index = d.rs1;
        scale = static_cast<uint8_t>(combined);
    }
}

void canonicalizeIndexScale(VReg& index, uint8_t& scale, uint32_t& extSig,
                            const CFGBlock* useBlock, size_t useIdx,
                            const ReachingDefsResult& rd) {
    // Copies first, so the scaling def is reachable through them; copies again
    // after, because folding exposes a new index that may itself be a copy.
    index = canonicalizeThroughCopies(index, useBlock, useIdx, rd);
    foldScaleIntoIndex(index, scale, useBlock, useIdx, rd);
    index = canonicalizeThroughCopies(index, useBlock, useIdx, rd);
    // WIDENS LAST, and only now. Two separate widens of one narrow value are one
    // index -- histogram_u8 reaches the load through `movx v78, v77` and the store
    // through `movx v87, v86` with `v86 = mov v77` -- so stopping at the widen
    // would call those two addresses and refuse every proof that depends on them.
    // The signature keeps non-identical widens apart, so a movsx and a movzx of
    // the same bytes still compare unequal.
    //
    // It MUST run after the scale fold, not before or interleaved: `movx.w4s(i << 2)`
    // is not `i * 4` at 64 bits, since a 32-bit shift truncates. Folding a scale
    // out from under a crossed widen would hand MustAlias to two DIFFERENT
    // addresses, and MustAlias is what authorizes store-to-load forwarding. In
    // this order no fold can happen below a widen: such an index keeps its
    // unfolded answer, which is the conservative direction and costs only a missed
    // optimization.
    const InstrAccess::ValueOrigin vo =
        InstrAccess::traceValueOrigin(index, [&](VReg r) -> const Instruction* {
            return singleReachingDef(r, useBlock, useIdx, rd);
        });
    index  = vo.origin;
    extSig = vo.extSig;
}

bool rangesOverlap(int64_t o1, int64_t s1, int64_t o2, int64_t s2) {
    return bytesOverlap(o1, s1 ? s1 : 8, o2, s2 ? s2 : 8);
}

bool disjointByIndexIdentity(const MemoryLocation& a, const MemoryLocation& b) {
    if (a.wildcard || b.wildcard) return false;
    if (!sameMemoryBase(a, b)) return false;
    // Both must be INDEXED by the same value: `index != NO_REG` is recorded only
    // when the index is the sole source of imprecision (noteIndexedAccess), so a
    // location imprecise for any other reason never qualifies.
    if (a.index == NO_REG || a.index != b.index || a.indexScale != b.indexScale ||
        a.indexExtSig != b.indexExtSig)
        return false;
    if (a.size == 0 || b.size == 0) return false;
    return !rangesOverlap(comparisonOffset(a), a.size, comparisonOffset(b), b.size);
}

bool disjointWithinBase(const MemoryLocation& a, const MemoryLocation& b) {
    if (a.wildcard || b.wildcard) return false;
    if (!sameMemoryBase(a, b)) return false;
    int64_t aLo = 0, bLo = 0;
    uint32_t aN = 0, bN = 0;
    if (!boundedSpan(a, aLo, aN) || !boundedSpan(b, bLo, bN)) return false;
    return !rangesOverlap(aLo, aN, bLo, bN);
}

// See the declaration in memory_location.h for the contract.
bool boundedSpan(const MemoryLocation& L, int64_t& lo, uint32_t& n) {
    if (L.wildcard) return false;
    if (L.maxSize != 0) {
        lo = comparisonOffset(L);
        n = L.maxSize;
    } else {
        lo = comparisonOffset(L) - L.offset + L.spanStart;
        n = L.objectSize;
    }
    return n != 0;
}

bool exactOverlapWithin(const MemoryLocation& a, const MemoryLocation& b, int64_t& lo, int64_t& hi) {
    if (a.wildcard || b.wildcard || a.imprecise || b.imprecise) return false;
    if (a.size == 0 || b.size == 0 || !sameMemoryBase(a, b)) return false;
    const int64_t aOff = comparisonOffset(a);
    const int64_t bOff = comparisonOffset(b);
    lo = std::max(aOff, bOff) - aOff;
    hi = std::min(aOff + a.size, bOff + b.size) - aOff;
    if (lo >= hi) { lo = hi = 0; }
    return true;
}

AliasResult alias(const MemoryLocation& a, const MemoryLocation& b,
                  const EscapeInfo* esc) {
    if (a.wildcard || b.wildcard) return AliasResult::MayAlias;     // unknowable address
    // TYPE RULE (`strict-aliasing`): a scalar float/double is never read back as an
    // integer or pointer through memory, nor the reverse -- C's strict-aliasing rule over
    // the two classes IRGen tags (accessClassOf). It is what lets a double store into one
    // array leave another array's data POINTER loop-invariant (matmul over Array<double>:
    // gcc hoists that load by its type rule, and loses it under -fno-strict-aliasing).
    // Frame slots included: IRGen bump-allocates a local's slot and never shares it
    // (allocStack), and the only slot reuse, SlotColor's, is of spill slots, whose
    // SPILL/RELOAD carry no tag -- so a tagged slot holds one type for its whole life. An
    // escaped local is where this matters: matmul_arr inlined into its bench reads B's
    // data pointer out of a frame-resident struct, which no structural rule separates
    // from the element stores.
    if (separatedByType(a.accessClass, b.accessClass)) {
        CFG_DEBUG_PRINT("TBAA", "  separated by type: %s | %s\n",
                        describeMemoryLocation(a).c_str(), describeMemoryLocation(b).c_str());
        return AliasResult::NoAlias;
    }
    if (separatedByField(a.fieldTag, b.fieldTag)) {
        CFG_DEBUG_PRINT("TBAA", "  separated by field: %s | %s\n",
                        describeMemoryLocation(a).c_str(), describeMemoryLocation(b).c_str());
        return AliasResult::NoAlias;
    }
    // A load of a const global whose bytes are fixed at compile time: nothing writes them,
    // so no store meets it.
    // Exactly one side: a store is never marked, and two marked loads may well read the
    // same bytes, which load CSE must still see.
    if (a.readOnly != b.readOnly) return AliasResult::NoAlias;
    static const bool strictAliasing = kStrictAliasing.asBool();
    if (strictAliasing) {
        // One side typed, the other not: the rule could not decide, and an untagged
        // access is where a lost separation comes from.
        const bool aKnown = a.accessClass != MemAccessClass::Unknown;
        const bool bKnown = b.accessClass != MemAccessClass::Unknown;
        if (aKnown != bKnown)
            CFG_DEBUG_PRINT("TBAA", "  undecided, %s untagged: %s | %s\n", aKnown ? "second" : "first",
                            describeMemoryLocation(a).c_str(), describeMemoryLocation(b).c_str());
    }
    // BASE IDENTITY is (root, frameSlot), not root alone. A slot-form address
    // names a stack object outright and has NO vreg root, so comparing roots
    // would call two DIFFERENT slots the same base (both NO_REG) -- and since
    // the slot id does not fold into `offset`, their offsets can match too,
    // which would be a false MustAlias rather than merely a lost proof.
    const bool sameBase = sameMemoryBase(a, b);
    // The byte coordinate both sides are compared in. Identical to `offset` for
    // everything but a Local slot; see isLocalSlot for why that one differs.
    const int64_t aOff = comparisonOffset(a);
    const int64_t bOff = comparisonOffset(b);
    if (!sameBase) {
        // Two DISTINCT stack slots are distinct objects and cannot overlap, so
        // this needs no escape or allocation proof: it is true by construction
        // of the frame. The mixed case (a slot against a pointer-rooted access)
        // falls through to the ordinary different-root proofs below.
        if (a.frameSlot >= 0 && b.frameSlot >= 0) return AliasResult::NoAlias;
    }
    // SAME BASE, BOUNDED EXTENTS -> a pure range question. This is gcc's rule in
    // `decl_refs_may_alias_p`: "if both references are based on the same variable,
    // they cannot alias if the accesses do not overlap", tested as
    // `ranges_maybe_overlap_p (offset1, max_size1, offset2, max_size2)`. It is what
    // separates an INDEXED access from a fixed field of the same object once the
    // index's sub-object is bounded, and it runs BEFORE the imprecise-operand
    // bail-outs below because an imprecise-but-BOUNDED access is exactly the case
    // this answers -- `maxSize` already carries the imprecision as a span.
    //
    // Both sides must be bounded: `maxSize == 0` is unconstrained in both
    // directions, so no span can be compared against it.
    if (disjointWithinBase(a, b)) return AliasResult::NoAlias;
    if (!sameBase) {
        // Different roots. PHORM_ALIAS_NOPROVE opt-out: assume NoAlias -- UNSOUND
        // (two distinct pointers can alias the same object). Default (prove)
        // path: may-alias by default, proving NoAlias via, in order, distinct
        // allocation sites, the non-escaping-local rule, and the underlying-object
        // loaded-pointer rule.
        if (!aliasProveEnabled()) return AliasResult::NoAlias;
        if (isDistinctAllocation(a, b) || isDistinctGlobal(a, b)) return AliasResult::NoAlias;
        // A POINTER CANNOT REACH A SLOT WHOSE ADDRESS NEVER LEFT THE FUNCTION. This is
        // gcc's `ptr_deref_may_alias_decl_p`: a dereference may alias a decl only if
        // that decl is address-taken, because otherwise no pointer to it exists. The
        // mixed case -- one side a frame slot, the other rooted in a pointer vreg --
        // is the shape it answers: without it, `oset`'s hot iterator fields cannot be
        // promoted past the heap-node reads in the same loop.
        //
        // `frameSlotEscapes` is conservative when the walk did not run, so a caller
        // with no frame-slot information gets MayAlias.
        // EVERY PRECONDITION is traced SEPARATELY, because the rule failing to fire and
        // the rule firing and being overruled want opposite fixes, and a bare MayAlias
        // cannot tell them apart. Placed BEFORE the guard so a null `esc` or a flag that
        // reads false is visible too -- those are the two cases no trace inside the arm
        // could ever report.
        if (cfgDebugActive()) {
            const bool slotA = a.frameSlot >= 0 && b.frameSlot < 0 && b.root != NO_REG;
            const bool slotB = b.frameSlot >= 0 && a.frameSlot < 0 && a.root != NO_REG;
            // Why the pointer may reach the slot ("no": it cannot, and the rule proves NoAlias).
            const char* why = !esc || !(slotA || slotB) ? "-"
                            : slotA ? esc->pointerReachWhy(a.frameSlot, b.root)
                                    : esc->pointerReachWhy(b.frameSlot, a.root);
            const char* reach = why ? why : "no";
            CFG_DEBUG_PRINT("AliasPtrLocal",
                // SET SIZE identifies WHICH EscapeInfo this is. Several passes call
                // alias() and each supplies its own, so "the slot escapes" can mean
                // "in the instance MemorySSA published" or "in a bare EscapeAnalysis
                // result that never had the frame-slot walk run over it" -- and only
                // the first is a fact about the program.
                "%s vs %s: esc=%d flag=%d haveSlotInfo=%d nEsc=%d shapeA=%d shapeB=%d"
                " aSlot=%d bSlot=%d aRoot=%d bRoot=%d escA=%d escB=%d reach=%s\n",
                describeMemoryLocation(a).c_str(), describeMemoryLocation(b).c_str(),
                esc ? 1 : 0, kAliasPtrVsLocal.asBool() ? 1 : 0,
                esc ? (esc->haveFrameSlotInfo ? 1 : 0) : -1,
                esc ? (int)esc->escapedFrameSlots.size() : -1,
                slotA ? 1 : 0, slotB ? 1 : 0,
                a.frameSlot, b.frameSlot, (int)a.root.num(), (int)b.root.num(),
                (esc && a.frameSlot >= 0) ? (esc->frameSlotEscapes(a.frameSlot) ? 1 : 0) : -1,
                (esc && b.frameSlot >= 0) ? (esc->frameSlotEscapes(b.frameSlot) ? 1 : 0) : -1,
                reach);
        }
        // `pointerMayReachSlot`, NOT `frameSlotEscapes`: an sret-only slot is absent from
        // the escaped set yet IS written through the hidden return pointer, so it is
        // pointer-reachable. See the declaration for the miscompile this distinction
        // prevents (an `oset` loop skipping its first element).
        if (esc && kAliasPtrVsLocal.asBool()) {
            if (a.frameSlot >= 0 && b.frameSlot < 0 && b.root != NO_REG &&
                !esc->pointerMayReachSlot(a.frameSlot, b.root))
                return AliasResult::NoAlias;
            if (b.frameSlot >= 0 && a.frameSlot < 0 && a.root != NO_REG &&
                !esc->pointerMayReachSlot(b.frameSlot, a.root))
                return AliasResult::NoAlias;
        }
        if (isNonEscapingLocal(a, esc) || isNonEscapingLocal(b, esc))
            return AliasResult::NoAlias;
        if (isLoadedFromExactly(a, b) || isLoadedFromExactly(b, a))
            return AliasResult::NoAlias;
        return AliasResult::MayAlias;
    }
    // SAME ROOT, SAME INDEX VREG, same scale/offset/size -> the SAME address,
    // even though neither offset is a constant. `[p + i*4]` and `[p + i*4]` are
    // one location whatever `i` holds, and in strict SSA one vreg is one value,
    // so naming the same index register IS naming the same value. This is what
    // lets store-to-load forwarding fire on an indexed recurrence such as
    // `dst[i] = dst[i-1] + src[i]`, where EVERY access is indexed and the
    // blanket MayAlias below would make a MustAlias proof impossible.
    //
    // Restricted to accesses whose ONLY imprecision is the index (see
    // noteIndexedAccess in memory_ssa.cpp); anything imprecise for another
    // reason keeps `index == NO_REG` and falls through. Strengthening MayAlias
    // to MustAlias is safe for a consumer that tests `!= NoAlias`.
    // "SAME INDEX VREG" means same index VALUE: the extension signature is part of
    // that identity, because an index reached through a widen is only the same
    // index as one reached through the SAME widen. This is the MustAlias arm, so
    // getting it wrong forwards a store to a load that never read it.
    if (a.index != NO_REG && a.index == b.index &&
        a.indexScale == b.indexScale && a.indexExtSig == b.indexExtSig &&
        a.size != 0 && aOff == bOff && a.size == b.size)
        return AliasResult::MustAlias;
    // SAME ROOT, SAME INDEX VREG, same scale, DIFFERENT constant offsets whose
    // byte ranges do not overlap -> NoAlias, by exactly the argument that makes
    // the MustAlias case above sound. One vreg is one value in strict SSA, so
    // the index contributes the SAME amount to both addresses and the two differ
    // by `a.offset - b.offset` whatever it holds; `[p + i*4 + 0]` and
    // `[p + i*4 + 8]` are eight bytes apart for every i.
    //
    // Without this, an indexed access falls through to the blanket MayAlias below
    // and a clobber walk STOPS at the first store it cannot disprove -- which in
    // an unrolled body is a store to a neighbouring element, not the one holding
    // the value (sha1's W expansion would reload w[i] past the store to w[i+2]).
    //
    // Requires both sides to be indexed: `index != NO_REG` is recorded only when
    // the index is the ONLY source of imprecision (noteIndexedAccess), so a
    // location imprecise for some other reason never reaches here.
    if (disjointByIndexIdentity(a, b)) return AliasResult::NoAlias;
    // An imprecise (variable-index) access on EITHER side may touch any offset of
    // the shared root, so a constant access aliases an indexed one (the index
    // might land on it). Only when both offsets are exact do we range-test.
    if (a.imprecise || b.imprecise) return AliasResult::MayAlias;
    // Same root, both precise, identical byte range -> MustAlias: definitely the
    // SAME location. Load-CSE / DSE need this exact-same proof; LICM and
    // MemorySSA only test `!= NoAlias`, so MustAlias is inert for them. Require a known size (0 = unknown -> stay conservative).
    if (a.size != 0 && aOff == bOff && a.size == b.size)
        return AliasResult::MustAlias;
    return rangesOverlap(aOff, a.size, bOff, b.size)
               ? AliasResult::MayAlias
               : AliasResult::NoAlias;
}

// Declared in cfg/verify.h, which carries the full reasoning. Defined HERE because
// the model it cross-checks is the one directly above: putting the check beside
// `alias()` is what makes it obvious that a change to these rules changes what the
// check will accept.
void phorm_verify::checkSameLocationClaim(const char* stage, const CFG& cfg,
                                         const CFGBlock* aBlk, int aIdx,
                                         const CFGBlock* bBlk, int bIdx,
                                         const MemoryLocation& a,
                                         const MemoryLocation& b,
                                         const EscapeInfo* esc) {
    if (!phorm_verify::enabled()) return;
    CFG_PASS_TIME("Verify::SameLocationClaim");
    // ONLY NoAlias IS A CONTRADICTION. MayAlias means the semantic model could not
    // prove separation, which is entirely compatible with the caller having proved
    // identity syntactically -- reporting that would fire on most of the corpus and
    // the check would be worthless. NoAlias is a POSITIVE proof that the two cannot
    // overlap, so it and "these are one location" cannot both be true.
    if (alias(a, b, esc) != AliasResult::NoAlias) return;

    // Both instructions on the line. The locations say what the model believes and
    // the instructions say what the pass was looking at, and it is the pair that
    // identifies which of the two is wrong -- e.g. a slot-form access whose
    // rendering matches while its location does not.
    std::string detail = describeMemoryLocation(a) + " vs " + describeMemoryLocation(b)
                       + " proved NoAlias by the location model";
    auto renderAt = [](const CFGBlock* blk, int idx) -> std::string {
        if (!blk || !blk->irBlock) return "<no block>";
        if (idx < 0 || idx >= static_cast<int>(blk->irBlock->instructions.size()))
            return "<index out of range>";
        return renderInstr(blk->irBlock->instructions[idx]);
    };
    detail += " | a: " + renderAt(aBlk, aIdx);
    detail += " | b: " + renderAt(bBlk, bIdx);

    phorm_verify::record(stage,
                         cfg.function ? cfg.function->name.c_str() : "?",
                         blockId(aBlk) + "[" + std::to_string(aIdx) + "] vs "
                             + blockId(bBlk) + "[" + std::to_string(bIdx) + "]",
                         "false-same-location", detail);
}
