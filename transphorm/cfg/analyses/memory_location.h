#pragma once

// ============================================================================
// MemoryLocation + alias() — the shared memory-dependence primitives
// ============================================================================
//
// The unit a real alias analysis reasons over (LLVM MemorySSA/AA, GCC alias
// sets) instead of raw register identity, so every memory optimization (LICM,
// DSE, load-CSE, MemorySSA) shares one soundness-checked resolver and alias
// decision.

#include <transphorm/ir_access.h>      // MemOperand
#include <transphorm/ISymbol.h>

#include <transphorm/cfg/analyses/escape.h>
#include <transphorm/cfg/analyses/reaching_defs.h>
#include <transphorm/cfg/cfg.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

class TypeRegistry;   // collectCleanupObjects
struct TypeInfo;      // droppedCallResultType

// An instruction's position, (block id, index in the block), as one key. The
// identity MemorySSA and MemoryLocation use for an instruction: stable across
// the vector reallocations a raw pointer is not, and renumbered explicitly when
// code moves (MemorySSAResult::applyHoist).
inline uint64_t instrKey(const CFGBlock* b, size_t idx) {
    return (static_cast<uint64_t>(b->id) << 32) | static_cast<uint32_t>(idx);
}
inline constexpr uint64_t kNoAllocSite = ~uint64_t(0);

// (root base, cumulative constant offset, size, imprecise?, wildcard?).
// `imprecise` — the offset within `root` isn't a single known constant (a
// variable index contributed), so the access may touch ANY offset of `root`.
// `wildcard` — the address itself is unknowable (derived from a reg with
// conflicting in-loop defs), so it may touch ANY memory.
// The value kind of a memory access, for MemoryLocation::accessClass.
enum class MemAccessClass : uint8_t { Unknown, IntScalar, FpScalar };

struct MemoryLocation {
    VReg    root     = NO_REG;
    int64_t offset   = 0;
    // Bytes from `offset`. 32 bits, not 8: an aggregate fill or copy, or a declared
    // `#asm` range, is routinely over 255 bytes, and a byte-wide field would turn every
    // one of them into an imprecise location of size 0 -- so a double<32> accumulator's
    // zeroing could not be shown to cover its lanes, and none of them would promote.
    uint32_t size    = 0;
    bool    imprecise = false;
    bool    wildcard  = false;
    // When `root` is the result of a fresh allocation call (alloc / malloc /
    // __env_alloc), that call's position as an `instrKey`; else kNoAllocSite.
    // The alias proofs need only this: "fresh allocation" and "a different call
    // site". A POSITION rather than a `const Instruction*`, because
    // a pointer into a block's instruction vector dangles at the first insert or
    // erase, and MemorySSA keeps its locations across LICM's hoists -- the
    // updater renumbers this key with every other one.
    uint64_t allocSite = kNoAllocSite;
    // If `root` was produced by LOADING a pointer from memory (its def is a
    // non-indexed load), the location it was loaded FROM -- else (NO_REG, 0).
    // Underlying-object proof: a store through this pointer (the pointee) cannot
    // alias a load of that source location (the field holding the pointer).
    VReg    loadedFromRoot   = NO_REG;
    int64_t loadedFromOffset = 0;
    // THE MAXIMUM BYTE EXTENT THE ACCESS CAN TOUCH, measured from `offset` --
    // gcc's `ao_ref::max_size`. An EXACT access has `maxSize == size`. An INDEXED
    // access whose containing sub-object is known spans `[offset, offset + maxSize)`
    // however the index varies, which is what lets `alias()` separate `stack[d]`
    // from a fixed field of the same object -- the disambiguation `oset`'s walk
    // needs.
    //
    // 0 MEANS UNCONSTRAINED, AND UNCONSTRAINED MEANS BOTH DIRECTIONS. That is
    // LLVM's `BeforeOrAfterPointer`, not its `afterPointer`, and the distinction is
    // the whole soundness of the field: a variable index may be NEGATIVE, so an
    // unbounded access is not "at or above `offset`". Assuming upward-only would
    // disambiguate exactly the cases that matter, while being wrong.
    //
    // DELIBERATELY DECLARED AFTER `allocSite`: this struct is built by POSITIONAL
    // aggregate initialization (`{root, offset, size, imprecise, wildcard, allocSite}`),
    // so a field inserted before the end silently shifts every argument -- `size`
    // would take `imprecise`'s value and so on, miscompiling the analysis itself
    // with no diagnostic.
    uint32_t maxSize = 0;
    // INDEXED ACCESS, recorded only when the index is the ONLY source of
    // imprecision: `[root + index*indexScale + offset]`. `imprecise` stays true,
    // so every range test that ignores them stays conservative -- these two
    // fields only ever ADD precision, for a consumer that asks.
    //
    // Two indexed accesses with the same root, index VALUE (vreg + extension
    // signature), scale, offset and size are the SAME address. That holds because
    // this runs on strict SSA, where one vreg is one value; it would NOT hold on
    // post-RA IR, so a consumer outside the SSA pipeline must not use it.
    //
    // Left NO_REG when the address was imprecise for any OTHER reason, so
    // "indexed" is never confused with "offset unknowable".
    VReg    index      = NO_REG;
    uint8_t indexScale = 0;
    // Signature of the WIDENINGS the index was reached through (0 == none). Part
    // of the index's IDENTITY, not decoration: `movx(x)` is not `x`, so an index
    // resolved through a widen is the same index as another one only if it was
    // reached through the SAME widen. Carrying the signature is what lets the
    // walk cross a widen at all -- otherwise it must STOP there, and two
    // separate widens of one narrow value read as two addresses. Every
    // consumer comparing `index` must compare this too.
    uint32_t indexExtSig = 0;
    // FRAME SLOT identity, or -1. A stack local's address comes from a
    // slot-form `LEA_R` (an OpndSlot operand) whose base register is NO_REG,
    // because the concrete
    // `[rsp+k]` is not chosen until FrameFinalize. Traced to its NO_REG base,
    // such a lea yields a location with `root == NO_REG`, which every consumer
    // rejects as unusable -- so NO access to ANY stack array would be analyzable,
    // and store-to-load forwarding, load-CSE and dead-store elimination would be
    // silently inert on locals.
    //
    // For every slot kind BUT ONE a slot id is the most precise base there is: it
    // names one stack object outright, so two accesses agree on their base exactly
    // when their ids match, with no aliasing question to prove. `root` stays
    // NO_REG -- there is no vreg to name -- and this field carries the identity.
    //
    // THE EXCEPTION IS `Local`, whose index is a byte MAGNITUDE and not an object
    // number: FrameFinalize resolves it to `[RBP - index]`, so two ids two apart
    // are two adjacent bytes, frequently of the same object. `alias()` therefore
    // compares two Locals in the RBP-relative byte coordinate and lets the ranges
    // decide (isLocalSlot / comparisonOffset, memory_location.cpp). The id stored
    // here stays RAW, because MemorySSA's escape set is keyed by it.
    int32_t frameSlot = -1;
    // WHAT KIND OF VALUE the access reads or writes, for the `strict-aliasing`
    // rule: a scalar FP access and a scalar integer/pointer access never name the same
    // bytes. From the access's IRGen tag (FLAG_TBAA_*), never its opcode; Unknown for an
    // untagged access -- a struct copy, an enum payload, a byte, a spill, vector moves,
    // aggregate ops, calls -- which the rule never separates.
    // Declared LAST for the positional-initialization reason `maxSize` gives.
    MemAccessClass accessClass = MemAccessClass::Unknown;
    // A load of memory nothing writes (readsConstMemory): it aliases no store.
    bool readOnly = false;
    // THE BYTES OF ITS STACK OBJECT an access with no `maxSize` (indexed, or by a walking pointer) can touch:
    // `objectSize` bytes from `spanStart` bytes past its slot's start (where `offset` counts
    // from), under the in-bounds indexing gcc's `max_size` assumes. The whole object
    // (`spanStart` 0) separates the access from every other object; an access marked
    // `inBuffer` narrows it to the object's buffer fields it could lie in, which separates it
    // from the object's other fields too -- which field an index walks is not in the address,
    // so the span is every buffer the address's shape fits (reference ch03, "Index range"). `objectSize` 0 is unknown.
    // Declared LAST for the positional-initialization reason `maxSize` gives.
    uint32_t objectSize = 0;
    uint32_t spanStart = 0;
    // The access lies inside one element of a fixed buffer `T<N>` (FLAG_IN_BUFFER).
    bool inBuffer = false;
    // The struct field the access lies in (fieldTagOf), 0 unknown: two of one struct type's
    // different fields never meet, whichever objects they are of.
    uint32_t fieldTag = 0;
    // When `root` is a GLOBAL_ADDR: the module owning the variable and its start in that module's
    // block, which name the variable. `globalStart` -1 is any other root.
    ISymbol globalModule = ISymbol();
    int32_t globalStart = -1;
};

// Does this location name a definite base -- a vreg root or a frame slot?
// The two are alternatives, so a consumer asking for a definite base means this,
// not `root != NO_REG`.
inline bool hasKnownBase(const MemoryLocation& L) {
    return L.root != NO_REG || L.frameSlot >= 0;
}

// The BASE IDENTITY as one hashable value, for the passes that bucket or dedup
// locations by base. It must be (root, frameSlot) and never root alone: every
// frame-slot location has `root == NO_REG`, so a root-only key groups every
// stack object in the function together -- which merely widens a bucket in DSE
// but silently DEDUPS two distinct slots into one candidate in LICM.
inline uint64_t memoryBaseKey(const MemoryLocation& L) {
    return (static_cast<uint64_t>(L.root.num()) << 32) ^
            static_cast<uint64_t>(static_cast<uint32_t>(L.frameSlot));
}

// The base `alias()` compares two locations by: they have the same base exactly when
// their classes are equal. NOT `memoryBaseKey`, which keeps every Local its own key
// while `alias()` puts all Locals on one base (the frame) and lets byte ranges decide.
// A pass that groups accesses so that only same-base ones are range-tested must group
// by this, or two Locals naming the same bytes land in different groups.
struct MemoryBaseClass {
    uint8_t kind;   // 0 vreg root, 1 a Local (the frame), 2 any other frame slot
    int64_t id;     // the root, 0, or the slot id
    bool operator==(const MemoryBaseClass& o) const { return kind == o.kind && id == o.id; }
    bool operator<(const MemoryBaseClass& o) const {
        return kind != o.kind ? kind < o.kind : id < o.id;
    }
};
MemoryBaseClass memoryBaseClass(const MemoryLocation& L);

// The bytes a precise location names, in the terms `alias()` compares them by: its base
// class, its first byte in that base's coordinate (comparisonOffset) and its size. When
// `alias()` calls two precise locations MustAlias their keys are equal, so a pass looking for
// a MustAlias partner need search only the locations with an equal key. Not the converse:
// type-based aliasing still answers NoAlias for one range read as an int and as a double.
struct MustAliasKey {
    MemoryBaseClass base;
    int64_t offset;
    uint32_t size;
    bool operator==(const MustAliasKey& o) const {
        return base == o.base && offset == o.offset && size == o.size;
    }
    bool operator<(const MustAliasKey& o) const {
        if (!(base == o.base)) return base < o.base;
        return offset != o.offset ? offset < o.offset : size < o.size;
    }
};
MustAliasKey mustAliasKey(const MemoryLocation& L);

// Provably DISJOINT by index identity alone: same base, same index VREG, same
// scale, and constant byte ranges that do not overlap. Sound on strict SSA
// because one vreg is one value, so the index contributes an identical amount
// to both addresses and they differ by exactly the constant delta -- whatever
// the index holds. `[p + i*4 + 0]` and `[p + i*4 + 8]` are eight bytes apart
// for every i.
//
// Deliberately SYNTACTIC: it consults no escape info, no allocation provenance
// and no root-pointer reasoning, which is what makes it usable by a caller that
// does not trust the full alias() verdict. store_to_load's local re-scan is
// exactly that caller -- it re-verifies clobberFor's answer independently of
// alias()'s reasoning about roots.
bool disjointByIndexIdentity(const MemoryLocation& a, const MemoryLocation& b);

// The bytes an access can touch, in its base's comparison coordinate: `[lo, lo + n)` from
// its `maxSize`, else its object's span (`spanStart`, `objectSize`). False when neither
// bounds it (unconstrained in both directions).
bool boundedSpan(const MemoryLocation& L, int64_t& lo, uint32_t& n);

// Provably DISJOINT within ONE base: both extents bounded (`maxSize`, else the
// containing object's `objectSize`) and the spans do not overlap. As syntactic as the index test -- it claims nothing about
// roots or provenance, only that two accesses into one object touch different
// bytes -- so store_to_load's re-scan may trust it too. alias()'s same-base range
// clause is this function.
bool disjointWithinBase(const MemoryLocation& a, const MemoryLocation& b);

// Whether two locations name one base object (memoryBaseClass). A NoAlias alias() gives
// two locations of DIFFERENT bases is a fact about the objects and holds wherever the
// accesses run; one between two of the SAME base compares their offsets, which hold for
// one execution of each (`[p + i*4]` and `[p + i*4 + 4]` meet across a loop's iterations).
bool sameMemoryBase(const MemoryLocation& a, const MemoryLocation& b);

// For two EXACT accesses (neither imprecise nor wildcard) into one base: the bytes of `a`
// that `b` touches, as [lo, hi) from a's first byte (lo == hi when none). False when that
// cannot be told -- a different or unknown base, or a side whose offset is not a constant.
// What DSE needs to see several small stores together overwrite one wide store.
bool exactOverlapWithin(const MemoryLocation& a, const MemoryLocation& b, int64_t& lo, int64_t& hi);

// ONE rendering of a location, for every pass that traces an alias decision.
// It lives beside the struct because a trace that prints only some of the
// fields misleads exactly when the missing one is the answer: `root=%d off=%d`
// describes every stack local as `root=-1 off=0` and cannot tell two slots apart.
std::string describeMemoryLocation(const MemoryLocation& L);

// The offset a location COMPARES by: for a Local, the frame-slot id's byte magnitude
// folded into the offset, so the direct spelling `slot(m)+d` and the indirect one
// `lea slot(n)` + `[base+k]` land on the same number exactly when they name the same
// byte. For a Local that number is the rbp-relative byte address, which is the
// coordinate STACK_ALLOC markers record their stack offset in -- so this is also how
// a pass asks which stack OBJECT a location falls inside. Every other location
// compares by its own offset, unchanged.
//
// Exported rather than re-derived: LICM's store promotion needs the same number the
// alias code compares by, and two spellings of "which byte is this" is precisely the
// drift that makes an alias decline and a promotion decision disagree.
int64_t comparisonOffset(const MemoryLocation& L);

// Is this location a frame LOCAL (as opposed to a spill, a stack param, or a
// pointer-based access)? Exported for the same reason as `comparisonOffset`: a pass
// that asks "is this a stack object I can reason about by offset" must ask it with
// the same predicate the alias code uses, not a re-spelled frameSlotKind check.
bool isLocalSlot(const MemoryLocation& L);

// The type of the composite frame local whose slot is `L`'s (Function::slotLayout, published
// by drop elaboration from the STACK_ALLOC markers), or null: not a Local, or no composite
// local starts at that slot. `L.offset` counts from that object's start.
const TypeInfo* localObjectType(const MemoryLocation& L, const Function* fn);

// Is this location in the area a call's callee owns: the outgoing stack arguments (and
// Win64's shadow space)? The callee reads its stack arguments there and may write them,
// though no address of the area is ever passed to it, so every call reaches it.
bool isCalleeArgArea(const MemoryLocation& L);

// A precise, sized access to a frame local: known bytes [comparisonOffset, + size) of one
// local, which SRA and dead-store elimination can reason about by range.
bool isExactLocalRange(const MemoryLocation& L);

// STACK OBJECTS A DESTRUCTOR WILL LATER READ, as [begin, end) in `comparisonOffset`'s
// coordinate (the rbp-relative byte a STACK_ALLOC marker records).
//
// Before drop elaboration the destructor call that reads such an object DOES NOT EXIST
// IN THE IR YET, so no alias or escape question can see the read: the STACK_ALLOC
// markers of a type that `needsCleanup` are the only evidence. A pass that would turn a
// frame local into a register (LICM's slot promotion, SRA) must leave these in memory.
// Sinking a destructor-read field's only store out of a loop leaves the destructors
// reading 0xCC poison.
//
// The markers are not the only evidence: a CALL returning an owned value in a register
// (`droppedCallResultType`) is a temporary drop elaboration destroys THROUGH the slot a
// store homes it in, and it has no marker. Promoting such a slot in a loop moves the store
// out of it, and every iteration's destructor frees the PREVIOUS contents -- stack garbage
// on the first, so a bad free or an AV.
std::vector<std::pair<int64_t, int64_t>> collectCleanupObjects(const CFG& cfg,
                                                               TypeRegistry& types);

// The type of the owned value `in` produces that drop elaboration will destroy: a CALL
// whose result comes back in a register (not by address) with a type that
// `needsCleanup`. Null otherwise. The one statement of that rule -- drop elaboration's
// tracking and the cleanup inventory above both ask it.
const TypeInfo* droppedCallResultType(const Instruction& in, TypeRegistry& types);
// The type half of that rule, for a call of any form (`call` is a CALL or a CALL_INDIRECT):
// the owned type its result register carries, null when it returns none or by address. A
// pass turning an indirect call into a direct one asks it first, since only the direct
// form's result is tracked there.
const TypeInfo* ownedRegisterResultType(const Instruction& call, TypeRegistry& types);
// Does local `L` start inside one of `objects`? False for a non-local location.
bool insideCleanupObject(const MemoryLocation& L,
                         const std::vector<std::pair<int64_t, int64_t>>& objects);

enum class AliasResult { NoAlias, MayAlias, MustAlias };

// Soundness gate, DEFAULT ON: `alias()` treats two different roots as MAY-alias
// and proves NoAlias only via distinct allocation / escape / underlying-object.
// Opt OUT with PHORM_ALIAS_NOPROVE for the unsound "different root => NoAlias"
// heuristic.
bool aliasProveEnabled();

// Memory load / store classification lives on InstrAccess (ir_access.h) --
// isMemLoad / isMemStore, THE single table-derived source of
// truth.

// Trace `base` (used at program point (useBlock, useIdx)) + the access's own
// `startDisp` back through LEA / MOV_RR / COPY definitions, summing constant
// displacements, to the underlying root pointer. At each step the reaching def
// of the current reg AT that step's program point is consulted (function-wide,
// path-sensitive): a reg with no reaching def (param / entry) is itself the
// root; conflicting reaching defs that aren't identical recomputations make the
// address a wildcard; an indexed LEA (rs2 != NO_REG) contributes an unknown
// offset -> imprecise. `size` is left 0; the caller sets it from the access width.
MemoryLocation resolveAddr(VReg base, int64_t startDisp,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd);

// The address operand of an access -- memOperand, plus MEM_ZERO / MEM_COPY,
// whose destination is the bare register in rs1.
MemOperand accessOperand(const Instruction& in);

// The location ONE memory-access instruction touches -- a load, a store, a
// read-modify-write, or MEM_ZERO (its rs1 destination): resolveAddr, add `disp`,
// set `size`, with the base operand picked for the caller.
//
// It exists because a stack address has TWO spellings and they must produce the
// same location or nothing can match them up:
//   - INDIRECT: a slot-form `LEA_R` into a vreg, which the access then uses as
//     an ordinary base. resolveAddr's walk ends at the lea and records the slot.
//   - DIRECT: the access ITSELF is slot-form (an OpndSlot operand: the slot and
//     a within-slot byte offset, no base register). No walk runs at all, and the
//     slot must NOT be folded into the offset the way a real displacement is --
//     it is an object identity, not a distance.
// Reading the two shapes in two places lets one slot read as both `slot#N +0`
// and `[v-1 +N]`, which nothing then proves equal.
MemoryLocation resolveAccessAddr(const Instruction& in,
    const CFGBlock* useBlock, size_t useIdx, const ReachingDefsResult& rd);

// Follow `v` back through value-transparent register moves to the value it
// actually names, so two accesses that reach the SAME value by different copy
// paths compare equal. Returns `v` unchanged when the first step is not a copy.
//
// The index half of an address needs this for the same reason the base half
// already traces through defs: `[p + i*4]` and `[p + t*4]` where `t = i` are one
// location, but a literal vreg comparison calls them two. That is not a corner
// case -- a folded `(i+k)-1` leaves exactly such a copy behind, which makes a
// store to dst[i] and the very next load of dst[i] look unrelated.
VReg canonicalizeThroughCopies(VReg v, const CFGBlock* useBlock, size_t useIdx,
                               const ReachingDefsResult& rd);

// The single definition of `v` reaching `user`, with its position, or an empty
// AddrDef (none, path-merged, or arriving at the function): InstrAccess::addrStep's
// lookup for every walk over reaching definitions.
InstrAccess::AddrDef reachingAddrDef(VReg v, const InstrAccess::AddrDef& user,
                                     const ReachingDefsResult& rd);

// The (index, scale, extension-signature) triple in canonical form: copies traced
// through, a scaling def (`i << k` / `i * 2^k`) folded out of the index into the
// scale, and finally any WIDENINGS crossed and recorded in `extSig`.
//
// The first two are needed together, because the same address can differ in
// either: `[p + i*4]` against `[p + off*1]` with `off = i << 2` is ONE location
// that alias()'s MustAlias rule would otherwise reject on the scale alone. Use
// this, not a bare copy walk, when recording an indexed access.
//
// THE WIDEN WALK IS LAST, AND THAT ORDERING IS A SOUNDNESS REQUIREMENT, not a
// style choice. `movx.w4s(i << 2)` is NOT `i * 4` at 64 bits -- a 32-bit shift
// truncates -- so folding a scale out from UNDER a crossed widen would let two
// different addresses claim MustAlias, which forwards a store to a load that
// never read it. Running the widen walk after the scale fold means no fold ever
// happens below a widen: an index like `movx(i << 2)` simply keeps the answer it
// had, which is the conservative direction.
void canonicalizeIndexScale(VReg& index, uint8_t& scale, uint32_t& extSig,
                            const CFGBlock* useBlock, size_t useIdx,
                            const ReachingDefsResult& rd);

// Half-open byte-range overlap ([o, o+size); size 0 treated as 8).
// Sizes are int64_t: a narrower parameter truncates a wide extent (a 256-byte buffer
// field to 0), which this function then reads as its unknown-size default of 8 and
// reports a disjointness that is not there. A narrower parameter here is a
// miscompile, not a lost proof.
bool rangesOverlap(int64_t o1, int64_t s1, int64_t o2, int64_t s2);

// May-alias decision between two resolved locations:
//   - either wildcard                       -> MayAlias
//   - different root                        -> MayAlias unless proved NoAlias (distinct
//                                              allocation / escape / underlying object);
//                                              NoAlias under PHORM_ALIAS_NOPROVE
//   - same root + either imprecise          -> MayAlias
//   - same root + identical byte range      -> MustAlias (definitely same location)
//   - same root + overlapping (not identical)-> MayAlias
//   - same root + disjoint byte ranges      -> NoAlias
// `esc` (may be null) enables the escape proof under the prove-gate: a non-
// escaping local allocation cannot alias a different root that never captured it.
AliasResult alias(const MemoryLocation& a, const MemoryLocation& b,
                  const EscapeInfo* esc);

// The value kind IRGen tagged an access with (FLAG_TBAA_*); Unknown when untagged.
MemAccessClass accessClassOf(const Instruction& in);

// The strict-aliasing TYPE RULE alone: two accesses of known, different classes never
// touch the same bytes. False when `strict-aliasing` is off. alias() applies it; a
// client asking about two accesses without locations (the vectorizer's dependence
// pairs) asks it directly.
bool separatedByType(MemAccessClass a, MemAccessClass b);

// The struct field an access lies in (Instruction::fieldTag), 0 when unknown: untagged, or a
// width other than the tagged one, an access some pass combined out of several.
uint32_t fieldTagOf(const Instruction& in);

// The FIELD RULE alone: accesses of two different fields of one struct type never touch the
// same bytes, whichever objects of the type they are in, because an index outside a fixed
// buffer is undefined (reference ch03, "Index range"). Any struct type both accesses lie in
// decides, the innermost or one around it. Nothing is said of fields of two different types,
// which a union may lay over each other. False when `field-aliasing` is off.
bool separatedByField(uint32_t a, uint32_t b);

// A load IRGen marked as reading a const global whose bytes are fixed at compile time
// (FLAG_READS_CONST), which nothing writes. False when `const-globals-unwritten` is off.
bool readsConstMemory(const Instruction& in);

// Two accesses that never touch the same bytes by what they ARE, not where they point: of
// different type classes (separatedByType), in different fields of one struct type
// (separatedByField), or exactly one of them a load of memory nothing
// writes (the other then may be a store; two such loads may read the same bytes).
// The vectorizers' dependence pairs ask this; alias() applies the same rules.
bool accessesSeparated(const Instruction& a, const Instruction& b);
