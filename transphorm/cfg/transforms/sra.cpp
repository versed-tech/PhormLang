#include <transphorm/cfg/transforms/sra.h>

#include <inphorm/vreg_lists.h>
#include <inphorm/vreg_map.h>
#include <inphorm/x64_regs.h>   // isVirtualReg: the qword split follows SSA copies only

#include <platphorm/flag_registry.h>
#include <platphorm/flat_map.h>

#include <transphorm/cfg_pass_timer.h>   // CFG_PASS_TIME -- split Ssa::Sra into its phases
#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/mem_operand.h>    // memOperand, setMemOperand: a split copy's parts
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>

#include <transphorm/cfg/analyses/dominance.h>
#include <transphorm/cfg/analyses/memory_location.h>
#include <transphorm/cfg/analyses/memory_ssa.h>
#include <transphorm/cfg/analyses/reachability.h>
#include <transphorm/cfg/bitvector.h>                    // liveInOf's fixpoint, a bit a scalar
#include <transphorm/cfg/transforms/ssa_rename.h>
#include <transphorm/cfg/transforms/vec_build.h>         // emitExtractLane: a lane read's extract
#include <transphorm/cfg/verify.h>                       // phorm_verify: the access index's oracle
#include <transphorm/cfg/vreg_minter.h>                  // the one way to mint a fresh vreg

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

// kSraTrace is the phorm_flags.h Flag (PHORM_SRA_TRACE / --flag sra-trace). Every line names
// the function it is about: a decline or a round line that did not could only be read by
// position under the `==` header, and is lost to any filter by function, under the parallel
// compile's interleaving above all. One write a line, so threads do not split one.
thread_local const char* g_sraTraceFn = "";
void sraTracef(const char* fmt, ...) {
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[SRA] %s: %s", g_sraTraceFn, msg);
}
#define SRA_TRACE(...) \
    do { if (kSraTrace) sraTracef(__VA_ARGS__); } while (0)

std::vector<DependencyRunner> ScalarReplacement::dependencies() {
    return {
        CFG2_ANALYSIS_DEP(ReachabilityAnalysis),
        CFG2_ANALYSIS_DEP(DominanceAnalysis)
    };
}

enum class SraSiteKind { Load, Store, StoreImm, Zero };
// VF32 / VF64: a vector of float / double lanes, the partition's width (16, 32 or 64 bytes).
enum class SraCls { GPR, DBL, FLT, VF32, VF64 };

static bool isVectorCls(SraCls c) { return c == SraCls::VF32 || c == SraCls::VF64; }

struct SraSite {
    CFGBlock* block;
    int index;
    SraSiteKind kind;
    SraCls cls;   // the access's own class; a GPR one in an FP promotion moves bits (rewriteSraSites)
    // A load of one lane of a vector partition (LLVM SROA's vector promotion: an element access
    // of a slice used as a whole vector), its scalar extracted from the vector; -1 otherwise.
    int lane = -1;
};

// The exact-access family promoted: a qword or dword GPR load / store / store-immediate, a
// byte or word field through an EXTENDING load (MOVX_RM: movzx / movsx) and a store of its
// width, or a MOVSD / MOVSS load or store. A plain narrow `mov r8, [slot]` partially writes
// its register, so a copy of the stored register is not what it loads, and it stays excluded;
// an extending load is exactly an extension of the scalar's low bytes (rewriteSraSites).
static bool classifyExact(const Instruction& in, SraSiteKind& kind, SraCls& cls) {
    // A qword, or a dword (a u32 / i32 field: a 32-bit load zero-extends, as the copy of the
    // 4-byte scalar it becomes does).
    const uint8_t sz = in.operandBytes();
    const bool gpr = sz == 8 || sz == 4;
    const bool narrow = sz == 1 || sz == 2 || sz == 4;
    if (in.op == Op::MOV_RM && gpr)   { kind = SraSiteKind::Load;     cls = SraCls::GPR; return true; }
    if (in.op == Op::MOVX_RM && narrow) { kind = SraSiteKind::Load;   cls = SraCls::GPR; return true; }
    if (in.op == Op::MOV_MR && (gpr || narrow)) { kind = SraSiteKind::Store;    cls = SraCls::GPR; return true; }
    if (in.op == Op::MOV_MI && (gpr || narrow)) { kind = SraSiteKind::StoreImm; cls = SraCls::GPR; return true; }
    if (in.op == Op::MOVSD_RM)            { kind = SraSiteKind::Load;     cls = SraCls::DBL; return true; }
    if (in.op == Op::MOVSD_MR)            { kind = SraSiteKind::Store;    cls = SraCls::DBL; return true; }
    if (in.op == Op::MOVSS_RM)            { kind = SraSiteKind::Load;     cls = SraCls::FLT; return true; }
    if (in.op == Op::MOVSS_MR)            { kind = SraSiteKind::Store;    cls = SraCls::FLT; return true; }
    return false;
}

// A whole-vector load or store of float or double lanes, unmasked: a vector loop's access to
// a local buffer it sums into, which promotes as one vector register.
static bool classifyVector(const Instruction& in, SraSiteKind& kind, SraCls& cls) {
    const uint8_t sz = in.operandBytes();
    if (in.mask != NO_REG || (sz != 16 && sz != 32 && sz != 64)) return false;
    switch (in.op) {
        case Op::VMOVUPS_RM: kind = SraSiteKind::Load;  cls = SraCls::VF32; return true;
        case Op::VMOVUPS_MR: kind = SraSiteKind::Store; cls = SraCls::VF32; return true;
        case Op::VMOVUPD_RM: kind = SraSiteKind::Load;  cls = SraCls::VF64; return true;
        case Op::VMOVUPD_MR: kind = SraSiteKind::Store; cls = SraCls::VF64; return true;
        default: return false;
    }
}

// Whether `in`, an exact access of kind `k`, moves a whole `w`-byte value's bits: a plain load
// or store of exactly that width. A GPR access of a float or double scalar must be one: its bits
// cross the register files by movd / movq (rewriteSraSites); an extending load, a narrower
// access or a store of an immediate is no such move.
static bool sraAccessMovesBits(SraSiteKind k, const Instruction& in, uint32_t w) {
    return ((k == SraSiteKind::Load && in.op == Op::MOV_RM) || (k == SraSiteKind::Store && in.op == Op::MOV_MR)) &&
           in.operandBytes() == w;
}

// THE ONE RULE for the class of a `size`-byte partition accessed in two classes, asked by the
// candidate decision and by the copy split's partitions alike: the same class joins to itself;
// a GPR class whose accesses all move the bits (`aBits` / `bBits`, sraAccessMovesBits) joins a
// float or a double of that width to the FP class. A float and a double, a vector and a scalar,
// or a GPR access that is no plain move of the width do not join.
static bool joinSraCls(SraCls a, bool aBits, SraCls b, bool bBits, uint32_t size, SraCls& out) {
    if (a == b) { out = a; return true; }
    if (a != SraCls::GPR && b != SraCls::GPR) return false;
    const SraCls fp = a == SraCls::GPR ? b : a;
    const bool gprBits = a == SraCls::GPR ? aBits : bBits;
    if (fp != SraCls::DBL && fp != SraCls::FLT) return false;
    if (size != (fp == SraCls::FLT ? 4u : 8u) || !gprBits) return false;
    out = fp;
    return true;
}

static const char* clsName(SraCls c) {
    switch (c) {
        case SraCls::GPR: return "GPR";
        case SraCls::DBL: return "DBL";
        case SraCls::FLT: return "FLT";
        case SraCls::VF32: return "VF32";
        case SraCls::VF64: return "VF64";
    }
    throw std::runtime_error("SRA: unknown register class");
}

// A new register holding a part of class `c` and `size` bytes: a GPR value, a double / float
// in the XMM file, or a vector of them.
static VReg mintPart(VRegMinter& minter, SraCls c, size_t size) {
    switch (c) {
        case SraCls::GPR: return minter.mint(static_cast<uint8_t>(size), /*isSigned=*/false);
        case SraCls::DBL:
        case SraCls::FLT: return minter.mintXmm(static_cast<uint8_t>(size));
        case SraCls::VF32:
        case SraCls::VF64: return minter.mintVector(static_cast<uint8_t>(size));
    }
    throw std::runtime_error("SRA: unknown register class");
}

// Does the precise extent of `zero` (a MEM_ZERO's location) contain all of `p`? Both are
// locals, so they compare in comparisonOffset's rbp-relative byte coordinate.
static bool zeroCovers(const MemoryLocation& zero, const MemoryLocation& p) {
    if (zero.wildcard || zero.imprecise || zero.size == 0) return false;
    if (!isLocalSlot(zero) || !isLocalSlot(p)) return false;
    const int64_t z0 = comparisonOffset(zero), z1 = z0 + zero.size;
    const int64_t p0 = comparisonOffset(p),    p1 = p0 + p.size;
    return z0 <= p0 && p1 <= z1;
}

// Every load reads a value some def put there on EVERY path from entry: a forward
// must-analysis over the reachable blocks. A load that fails it reads an uninitialised
// local, and the pass declines rather than inventing the value (the interpreter's 0xCC
// poison contract must not change silently). LLVM's mem2reg and GCC's SRA have no such
// check -- such a load reads undef / the default definition -- so the decline is ours.
//
// ONE FIXPOINT FOR EVERY CANDIDATE, a bit per candidate per block, rather than one
// fixpoint over the whole CFG per candidate, which is candidates x blocks (3.0 s of a
// 3.4 s Ssa::Sra on string_selftest's `main` under the inline flags, 918 candidates).
// Returns, per candidate, its first load that can read it uninitialised, or nullptr.
static std::vector<const SraSite*> firstUndefinedLoads(
        CFG& cfg, const std::vector<const std::vector<SraSite>*>& sitesOf) {
    const size_t n = cfg.numBlocks();
    const size_t k = sitesOf.size();
    const size_t words = (k + 63) / 64;
    auto bit = [](const std::vector<uint64_t>& v, size_t i) { return (v[i / 64] >> (i % 64)) & 1u; };
    std::vector<std::vector<uint64_t>> hasDef(n, std::vector<uint64_t>(words, 0));
    for (size_t c = 0; c < k; ++c)
        for (const SraSite& s : *sitesOf[c])
            if (s.kind != SraSiteKind::Load) hasDef[s.block->id][c / 64] |= uint64_t{1} << (c % 64);
    // All-defined until a reachable predecessor says otherwise; nothing reaches entry.
    std::vector<std::vector<uint64_t>> in(n, std::vector<uint64_t>(words, ~uint64_t{0})), out = in;
    in[cfg.entry->id].assign(words, 0);
    std::vector<uint64_t> i(words);
    // REVERSE POSTORDER, so a forward must-analysis settles in about loop-depth + 2
    // sweeps. cfg.blocks order could need a sweep per block in the worst case, each
    // sweep blocks x candidates. The fixpoint reached is the same (greatest, from
    // all-defined, monotone), only the number of sweeps changes.
    const std::vector<CFGBlock*> order = cfg.reversePostOrder();
    bool changed = true;
    while (changed) {
        changed = false;
        for (CFGBlock* B : order) {
            if (!B->reachable) continue;
            i.assign(words, B == cfg.entry ? 0 : ~uint64_t{0});
            if (B != cfg.entry)
                for (CFGBlock* P : B->predecessors)
                    if (P->reachable)
                        for (size_t w = 0; w < words; ++w) i[w] &= out[P->id][w];
            bool diff = false;
            for (size_t w = 0; w < words; ++w) {
                const uint64_t o = hasDef[B->id][w] | i[w];
                if (i[w] != in[B->id][w] || o != out[B->id][w]) {
                    in[B->id][w] = i[w];
                    out[B->id][w] = o;
                    diff = true;
                }
            }
            changed = changed || diff;
        }
    }
    std::vector<const SraSite*> first(k, nullptr);
    FlatMap<const CFGBlock*, int> firstDef;   // block -> earliest def index
    for (size_t c = 0; c < k; ++c) {
        const std::vector<SraSite>& sites = *sitesOf[c];
        firstDef.clear();
        for (const SraSite& d : sites) {
            if (d.kind == SraSiteKind::Load) continue;
            auto [it, inserted] = firstDef.emplace(d.block, d.index);
            if (!inserted && d.index < it->second) it->second = d.index;
        }
        for (const SraSite& s : sites) {
            if (s.kind != SraSiteKind::Load) continue;
            auto d = firstDef.find(s.block);
            const bool defBefore = d != firstDef.end() && d->second < s.index;
            if (!defBefore && !bit(in[s.block->id], c)) { first[c] = &s; break; }
        }
        // The path that leaves it undefined: back from the load through a predecessor whose
        // exit lacks the def, to the entry (or a block already on the path, a loop).
        if (kSraTrace && first[c]) {
            std::string path = blockId(first[c]->block);
            FlatSet<const CFGBlock*> onPath{first[c]->block};
            for (const CFGBlock* B = first[c]->block; B != cfg.entry;) {
                const CFGBlock* next = nullptr;
                for (CFGBlock* P : B->predecessors)
                    if (P->reachable && !bit(out[P->id], c)) { next = P; break; }
                if (!next) break;
                path += " <- " + blockId(next);
                if (!onPath.insert(next).second) break;
                B = next;
            }
            SRA_TRACE("  undefined along %s\n", path.c_str());
        }
    }
    return first;
}

// Live-in blocks of each new scalar (pruned phi placement): a phi is placed only where
// its scalar is live on entry, so no phi merges a path along which it was never defined.
// One instruction scan for every scalar of the round, then ONE backward fixpoint over the
// blocks with a bit a scalar (it was a fixpoint per scalar: scalars x sweeps x blocks), its
// least fixed point the same answer; result[k][block id] answers for scalars[k].
static std::vector<std::vector<char>> liveInOf(CFG& cfg, const std::vector<VReg>& scalars) {
    const size_t n = cfg.numBlocks();
    const size_t k = scalars.size();
    VRegMap<size_t> slot;
    for (size_t i = 0; i < k; ++i) slot[scalars[i]] = i;
    std::vector<BitVector> ue(n, BitVector(k)), def(n, BitVector(k)), in(n, BitVector(k));
    VRegList uses;
    for (auto& bptr : cfg.blocks) {
        CFGBlock* B = bptr.get();
        if (!B->reachable || !B->irBlock) continue;
        for (const Instruction& ins : B->irBlock->instructions) {
            uses.clear();
            InstrAccess::getUses(ins, uses);
            for (VReg u : uses) {
                auto it = slot.find(u);
                if (it != slot.end() && !def[B->id].test(it->second)) ue[B->id].set(it->second);
            }
            auto d = slot.find(InstrAccess::getDef(ins));
            if (d != slot.end()) def[B->id].set(d->second);
        }
    }
    // in = ue | (out - def), out = the union of the reachable successors' in; swept in
    // post-order (CFG::backwardSweepOrder), the direction this backward problem converges in.
    BitVector out(k), next(k);
    const std::vector<CFGBlock*> order = cfg.backwardSweepOrder();
    for (bool changed = true; changed;) {
        changed = false;
        for (CFGBlock* B : order) {
            if (!B->reachable) continue;
            out.clearAll();
            for (CFGBlock* S : B->successors)
                if (S->reachable) out |= in[S->id];
            next = out;
            next -= def[B->id];
            next |= ue[B->id];
            if (next != in[B->id]) {
                in[B->id] = next;
                changed = true;
            }
        }
    }
    std::vector<std::vector<char>> liveIn(k, std::vector<char>(n, 0));
    for (size_t b = 0; b < n; ++b) in[b].forEachSetBit([&](size_t s) { liveIn[s][b] = 1; });
    return liveIn;
}

// Why the slot holding L can never be promoted, whatever its accesses, or null.
static const char* slotDecline(const CFG& cfg, const MemoryLocation& L, const MemorySSAResult& mssa,
                               const std::vector<std::pair<int64_t, int64_t>>& cleanup) {
    if (mssa.escapedFrameSlots.count(L.frameSlot)) return "the slot's address escapes";
    if (mssa.sretOnlySlots.count(L.frameSlot)) return "an sret destination (a call writes it)";
    // A SUSPEND-OBSERVED slot is read by `__frame_dtor_<body>`, which the RUNTIME calls with a
    // pointer to this frame when an actor or coroutine dies mid-suspend -- a reader no
    // instruction here shows. Measured: promoting `sends_twice`'s coroutine handle (Local#8)
    // left the frame destructor nothing to destroy, and the coroutine and its string leaked
    // (coro_send_owning_selftest). DSE pins these for the same reason (dead_store.cpp,
    // storesToSlotIn).
    if (cfg.function->suspendObservedSlots.count(static_cast<uint32_t>(L.frameSlot)))
        return "suspend-observed (the frame destructor reads it)";
    if (insideCleanupObject(L, cleanup)) return "inside a stack object a destructor will read";
    return nullptr;
}

// A MEM_COPY's two ends at its width: it writes `dst` and reads `src`. A wildcard in
// MemorySSA only because one MemoryAccess carries one location; resolved with its own resolver.
// A MEM_COPY_N's ends are imprecise on their roots: never a whole-range copy of a local.
struct CopyEnds {
    MemoryLocation dst, src;
    bool mayTouch(const MemoryLocation& L, const EscapeInfo& esc) const {
        return alias(dst, L, &esc) != AliasResult::NoAlias || alias(src, L, &esc) != AliasResult::NoAlias;
    }
};
static CopyEnds copyEnds(const MemoryAccess& a, const ReachingDefsResult& rd, const Function* fn) {
    const Instruction& in = a.block->irBlock->instructions[a.instrIndex];
    const int64_t extent = aggregateExtent(in);
    return {rangeLoc(in.rs1, a.block, a.instrIndex, rd, extent, fn),
            rangeLoc(in.rs2, a.block, a.instrIndex, rd, extent, fn)};
}

// Every MEM_COPY's two ends in one round, resolved once: the per-range scans (exactPartitions,
// decideSraCandidate) meet each copy for every range they ask about, and resolving its ends
// there (rangeLoc, through reaching defs) was ranges x copies resolutions. A round edits the IR
// only after its scans, so the ends stay what they were resolved as.
struct SraCopyEnds {
    FlatMap<const MemoryAccess*, CopyEnds> ends;
    SraCopyEnds(const std::vector<const MemoryAccess*>& accs, const ReachingDefsResult& rd, const Function* fn) {
        for (const MemoryAccess* a : accs)
            if (a->loc.wildcard && isAggregateCopy(a->block->irBlock->instructions[a->instrIndex].op))
                ends.emplace(a, copyEnds(*a, rd, fn));
    }
    const CopyEnds& of(const MemoryAccess* a) const { return ends.at(a); }
};

// Whether one end of the copy is exactly the local range R and the other lies apart from it.
bool wholeRangeCopy(const CopyEnds& e, const MemoryLocation& R, const EscapeInfo& esc) {
    const auto exactlyR = [&](const MemoryLocation& L) {
        return isExactLocalRange(L) && L.size == R.size && comparisonOffset(L) == comparisonOffset(R);
    };
    return (exactlyR(e.src) && alias(e.dst, R, &esc) == AliasResult::NoAlias) ||
           (exactlyR(e.dst) && alias(e.src, R, &esc) == AliasResult::NoAlias);
}

// Why R is no plain local range exactPartitions partitions (a wildcard, imprecise, sizeless,
// not a local, or one slotDecline declines), or null.
static const char* notPlainLocalRange(const CFG& cfg, const MemoryLocation& R, const MemorySSAResult& mssa,
                                      const std::vector<std::pair<int64_t, int64_t>>& cleanup) {
    return R.wildcard ? "a wildcard"
         : R.imprecise ? "imprecise"
         : R.size == 0 ? "of no size"
         : !isLocalSlot(R) ? "not a local slot"
         : slotDecline(cfg, R, mssa, cleanup);
}

// One exact partition of a local range: its byte offset from the range's start, its width
// and register class.
struct SraPart {
    int64_t off;
    uint32_t size;   // one register's access (classifyExact), so it mints as a vreg width
    SraCls cls;
    bool movesBits;  // a GPR part: every access is a plain move of its width (sraAccessMovesBits)
    bool operator==(const SraPart& o) const {
        return off == o.off && size == o.size && cls == o.cls && movesBits == o.movesBits;
    }
};

// "+0 DBL8, +8 GPR8 ...": the parts a split moves, for its trace line.
static std::string describeSraParts(const std::vector<SraPart>& parts) {
    std::string s;
    for (const SraPart& p : parts) {
        if (!s.empty()) s += ", ";
        s += "+" + std::to_string(p.off) + " " + clsName(p.cls) + std::to_string(p.size);
    }
    return s;
}

// `p` joined into `into`, a part at the same offset: one width, classes that join (joinSraCls).
static bool joinSraPart(SraPart& into, const SraPart& p) {
    if (into.size != p.size) return false;
    SraCls joined;
    if (!joinSraCls(into.cls, into.movesBits, p.cls, p.movesBits, p.size, joined)) return false;
    into.movesBits = into.movesBits && p.movesBits;
    into.cls = joined;
    return true;
}

// The exact partitions of the local range R, in offset order -- when every access but `except`
// that may touch R is an exact load or store lying inside it (one width per offset, its classes
// joining by joinSraCls, none overlapping another), a MEM_ZERO, or a call that cannot reach it
// -- else false.
// `gapped`: bytes of R no access names lie between or after them (a struct's padding: a bool
// field's seven), so the partitions cover R only with gaps. The slot-level declines of the
// candidate loop (escaped, sret, suspend-observed, a destructor's object) apply too: a range
// they decline is not split.
// `copiedOn`: an excused whole-range copy reads R, so R's bytes reach that copy's destination
// whether or not an access here names them.
static bool exactPartitions(const CFG& cfg, const MemoryLocation& R, const MemoryAccess* except,
                            const std::vector<const MemoryAccess*>& accs, const MemorySSAResult& mssa,
                            const SraCopyEnds& copies, const std::vector<std::pair<int64_t, int64_t>>& cleanup,
                            std::vector<SraPart>& parts, bool& gapped, bool& copiedOn) {
    copiedOn = false;
    if (const char* notPlain = notPlainLocalRange(cfg, R, mssa, cleanup)) {
        SRA_TRACE("  %s partitions: not a plain local range: %s\n", describeMemoryLocation(R).c_str(),
                  notPlain);
        return false;
    }
    const EscapeInfo& esc = mssa.escInfo;
    const int64_t r0 = comparisonOffset(R);
    std::map<int64_t, SraPart> byOff;
    auto refuse = [&](const MemoryAccess* a, const char* why) {
        SRA_TRACE("  %s partitions: %s, %s[%d]: %s\n", describeMemoryLocation(R).c_str(), why,
                  blockId(a->block).c_str(), a->instrIndex,
                  renderInstr(a->block->irBlock->instructions[a->instrIndex]).c_str());
        return false;
    };
    for (const MemoryAccess* a : accs) {
        if (a == except) continue;
        const Instruction& in = a->block->irBlock->instructions[a->instrIndex];
        if (a->loc.wildcard) {
            if (accessIsCall(a)) {
                if (mssa.callCanReach(R, a)) return refuse(a, "a call may reach it");
                continue;
            }
            if (isAggregateCopy(in.op)) {
                const CopyEnds& e = copies.of(a);
                if (!e.mayTouch(R, esc)) continue;
                // Another copy of all of R, its other end apart from R: it is split in R's
                // partitions too, so it fixes none of them. (Taken as a reason to wait, two
                // copies of one struct -- two inlined callees' by-value parameters -- each
                // waited for the other, and neither was ever split.)
                if (wholeRangeCopy(e, R, esc)) {
                    if (alias(e.src, R, &esc) != AliasResult::NoAlias) copiedOn = true;
                    continue;
                }
                // Which end, resolved to what: an end that failed to resolve to its object
                // (a selected address, a slot kind alias() cannot separate) reads as this.
                SRA_TRACE("  %s partitions: copy ends %s <- %s (dst %s, src %s)\n",
                          describeMemoryLocation(R).c_str(), describeMemoryLocation(e.dst).c_str(),
                          describeMemoryLocation(e.src).c_str(),
                          alias(e.dst, R, &esc) == AliasResult::NoAlias ? "apart" : "may touch",
                          alias(e.src, R, &esc) == AliasResult::NoAlias ? "apart" : "may touch");
            }
            // Another copy touching R: not this round.
            return refuse(a, "another copy or wildcard access touches it");
        }
        if (alias(a->loc, R, &esc) == AliasResult::NoAlias) continue;
        if (a->loc.imprecise || !isLocalSlot(a->loc)) return refuse(a, "an imprecise or non-local access");
        if (in.op == OpRegistry::MEM_ZERO) continue;   // SRA's own zeroCovers decides each partition
        SraSiteKind k;
        SraCls c;
        if (!classifyExact(in, k, c)) return refuse(a, "not an exact load or store");
        const int64_t off = comparisonOffset(a->loc) - r0;
        if (off < 0 || off + a->loc.size > static_cast<int64_t>(R.size)) return refuse(a, "an access past it");
        const SraPart part{off, a->loc.size, c, c != SraCls::GPR || sraAccessMovesBits(k, in, a->loc.size)};
        auto [it, fresh] = byOff.try_emplace(off, part);
        if (!fresh && !joinSraPart(it->second, part)) return refuse(a, "two shapes at one offset");
    }
    parts.clear();
    gapped = false;
    int64_t at = 0;
    for (const auto& [off, p] : byOff) {
        if (off < at) return false;   // an overlap
        if (off > at) gapped = true;
        parts.push_back(p);
        at = off + p.size;
    }
    if (at < static_cast<int64_t>(R.size)) gapped = true;
    return true;
}

// THE ACCESSES THAT MAY TOUCH A LOCAL RANGE, for the scans that ask it of every range
// (exactPartitions per copy end and qword load, decideSraCandidate per candidate): every
// wildcard, imprecise or non-local access, which may touch anything, and the precise local
// accesses whose bytes overlap the range -- in `accs` order, which the scans' site lists keep.
// A precise local access outside the range is one they skip as NoAlias. Scanning every access
// for every range was ranges x accesses: 180 ms of copy splitting and 77 of deciding in
// math.powf_rare at -O2, a quarter of std's cold compile (2026-11-08). Built once per round
// from that round's accesses; under PHORM_VERIFY each answer is checked against the full scan.
// Whether some call may reach R: callCanReach's answer, which reads the asking call only for a
// slot with an sret writer, so false here is every call's.
static bool anyCallMayReach(const MemorySSAResult& mssa, const MemoryLocation& R) {
    if (R.readOnly) return false;
    if (!mssa.slotModRef || R.frameSlot < 0) return true;
    return mssa.escapedFrameSlots.count(R.frameSlot) != 0 || mssa.sretWriters.count(R.frameSlot) != 0;
}

struct SraAccessIndex {
    const std::vector<const MemoryAccess*>& accs;
    const SraCopyEnds copies;                         // the round's copies' ends
    std::vector<size_t> unbounded;                    // positions in accs
    std::vector<size_t> calls;                        // positions in accs (anyCallMayReach)
    // A precise local access's bytes, or one end of a copy between two precise local ranges.
    struct LocalBytes {
        int64_t lo, hi;
        size_t pos;   // in accs
    };
    std::vector<LocalBytes> locals;   // by lo
    int64_t maxLocalSize = 0;

    SraAccessIndex(const std::vector<const MemoryAccess*>& all, const ReachingDefsResult& rd, const Function* fn)
        : accs(all), copies(all, rd, fn) {
        // A pointer-rooted precise access's alias() with a local range reads it only through
        // these fields (the type rule, read-only, distinct allocation sites, the pointer's
        // reach of the slot, loaded-pointer identity), so accesses equal in them answer alike,
        // and exactPartitions and decideSraCandidate refuse on any such answer that is not
        // NoAlias whichever access gave it: one stands for its key. Every one asked made a function's pointer accesses
        // x the ranges asked (12.1 million asked in open_with, 2026-11-19).
        using PtrKey = std::tuple<int64_t, int, bool, int64_t, int64_t, int64_t, uint32_t>;
        std::set<PtrKey> ptrSeen;
        auto addLocal = [&](const MemoryLocation& L, size_t i) {
            const int64_t lo = comparisonOffset(L);
            locals.push_back({lo, lo + static_cast<int64_t>(L.size), i});
            maxLocalSize = std::max<int64_t>(maxLocalSize, L.size);
        };
        for (size_t i = 0; i < accs.size(); ++i) {
            const MemoryLocation& L = accs[i]->loc;
            // A copy between two local ranges touches those bytes and no others: every range's
            // scan met every such copy, and a table built on the stack has one per row.
            const auto copy = copies.ends.find(accs[i]);
            if (copy != copies.ends.end() && isExactLocalRange(copy->second.dst) && isExactLocalRange(copy->second.src)) {
                addLocal(copy->second.dst, i);
                addLocal(copy->second.src, i);
                continue;
            }
            if (!isExactLocalRange(L)) {
                if (!L.wildcard && L.frameSlot < 0 && L.root != NO_REG &&
                    !ptrSeen.insert(PtrKey{static_cast<int64_t>(L.root.num()), static_cast<int>(L.accessClass), L.readOnly,
                                           static_cast<int64_t>(L.allocSite), static_cast<int64_t>(L.loadedFromRoot.num()),
                                           static_cast<int64_t>(L.loadedFromOffset), L.fieldTag}).second)
                    continue;
                CFG_PASS_COUNT(L.wildcard ? (accessIsCall(accs[i]) ? "Sra::Unbounded.Call(1ms=1)" : "Sra::Unbounded.Wildcard(1ms=1)")
                               : L.frameSlot >= 0 ? "Sra::Unbounded.SlotInexact(1ms=1)"
                               : L.root != NO_REG ? "Sra::Unbounded.Pointer(1ms=1)"
                                                  : "Sra::Unbounded.Other(1ms=1)", 1);
                (L.wildcard && accessIsCall(accs[i]) ? calls : unbounded).push_back(i);
                continue;
            }
            addLocal(L, i);
        }
        std::sort(locals.begin(), locals.end(), [](const LocalBytes& a, const LocalBytes& b) { return a.lo < b.lo; });
    }

    // The accesses that may touch R, the calls only where one may reach it (anyCallMayReach:
    // 9,276 of open_with's ~9,800 accesses asked every range were calls, none of which could).
    std::vector<const MemoryAccess*> touching(const MemoryLocation& R, const MemorySSAResult& mssa) const {
        if (!isExactLocalRange(R)) return accs;
        const int64_t r0 = comparisonOffset(R);
        const int64_t rEnd = r0 + static_cast<int64_t>(R.size);
        std::vector<size_t> at = unbounded;
        if (anyCallMayReach(mssa, R)) at.insert(at.end(), calls.begin(), calls.end());
        auto it = std::lower_bound(locals.begin(), locals.end(), r0 - maxLocalSize + 1,
                                   [](const LocalBytes& a, int64_t lo) { return a.lo < lo; });
        for (; it != locals.end() && it->lo < rEnd; ++it)
            if (it->hi > r0) at.push_back(it->pos);
        std::sort(at.begin(), at.end());
        at.erase(std::unique(at.begin(), at.end()), at.end());   // a copy whose two ends both meet R
        std::vector<const MemoryAccess*> out;
        out.reserve(at.size());
        for (size_t i : at) out.push_back(accs[i]);
        return out;
    }
};

// exactPartitions over the accesses that may touch R (SraAccessIndex); under PHORM_VERIFY the
// full scan must agree.
static bool exactPartitionsIndexed(const CFG& cfg, const MemoryLocation& R, const MemoryAccess* except,
                                   const SraAccessIndex& idx, const MemorySSAResult& mssa,
                                   const std::vector<std::pair<int64_t, int64_t>>& cleanup,
                                   std::vector<SraPart>& parts, bool& gapped, bool& copiedOn) {
    CFG_PASS_TIME("Sra::ExactPartitions");
    // A range exactPartitions declines before reading an access needs none gathered
    const std::vector<const MemoryAccess*> near =
        notPlainLocalRange(cfg, R, mssa, cleanup) ? std::vector<const MemoryAccess*>{} : idx.touching(R, mssa);
    CFG_PASS_COUNT("Sra::ExactPartitions(1ms=1)", 1);
    CFG_PASS_COUNT("Sra::ExactPartitionsAccesses(1ms=1)", near.size());
    CFG_PASS_COUNT("Sra::ExactPartitionsUnbounded(1ms=1)", idx.unbounded.size());
    const bool ok = exactPartitions(cfg, R, except, near, mssa, idx.copies, cleanup, parts, gapped, copiedOn);
    if (phorm_verify::enabled()) {
        std::vector<SraPart> fullParts;
        bool fullGapped = false;
        bool fullCopied = false;
        const bool fullOk = exactPartitions(cfg, R, except, idx.accs, mssa, idx.copies, cleanup, fullParts,
                                            fullGapped, fullCopied);
        if (fullOk != ok || (ok && (fullParts != parts || fullGapped != gapped || fullCopied != copiedOn)))
            throw std::logic_error("SRA: the access index changed exactPartitions' answer for " +
                                   describeMemoryLocation(R) + " in " + cfg.function->name.c_str());
    }
    return ok;
}

// A split's load of a byte or word part zero-extends (MOVX_RM): its temporary is only stored
// back at the part's width, so the extension changes nothing it moves, and it is an exact
// access the next round promotes -- a plain narrow `mov` writes part of its register, which
// is no copy of a scalar.
static void narrowLoadExtends(Instruction& ld) {
    if (ld.op == Op::MOV_RM && (ld.size == 1 || ld.size == 2)) ld.op = Op::MOVX_RM;
}

// Two ends' parts as one list in offset order: a part both name is one width with classes that
// join (joinSraPart: a double one end stores and the other loads as a qword moves as a double),
// and no two may overlap. Null, or why not.
static const char* mergeSraParts(const std::vector<SraPart>& a, const std::vector<SraPart>& b,
                                 std::vector<SraPart>& out) {
    std::map<int64_t, SraPart> byOff;
    for (const SraPart& p : a) byOff.emplace(p.off, p);
    for (const SraPart& p : b) {
        auto [it, fresh] = byOff.emplace(p.off, p);
        if (!fresh && !joinSraPart(it->second, p)) return "a part both ends name differs in width or class";
    }
    out.clear();
    int64_t at = 0;
    for (const auto& [off, p] : byOff) {
        if (off < at) return "the two ends' parts overlap";
        out.push_back(p);
        at = off + p.size;
    }
    return nullptr;
}

// The bytes of [0, size) no part covers, as GPR parts: at each, the widest of 8 / 4 / 2 / 1
// bytes its offset is a multiple of that stays inside the gap. `parts` stays in offset order.
static void fillSraGaps(std::vector<SraPart>& parts, uint32_t size) {
    std::vector<SraPart> out;
    int64_t at = 0;
    auto fill = [&](int64_t end) {
        while (at < end) {
            uint32_t w = 8;
            while (w > 1 && (at % w != 0 || at + w > end)) w /= 2;
            out.push_back(SraPart{at, w, SraCls::GPR, w >= 4});
            at += w;
        }
    };
    for (const SraPart& p : parts) {
        fill(p.off);
        out.push_back(p);
        at = p.off + p.size;
    }
    fill(static_cast<int64_t>(size));
    parts = std::move(out);
}

// COPY SPLITTING (LLVM's SROA splits a memcpy between allocas the same way): a MEM_COPY
// between two local ranges whose partitions are the same exact shape becomes a load and a
// store a partition, so the next round promotes both sides like any other. An inlined
// callee's by-value buffer parameter is such a copy, and left whole it would decline every
// partition of the caller's buffer ("a MEM_COPY that may touch it"). Where at least ONE side partitions, in the merged parts of the sides that do, the bytes
// neither names (padding; at most kSraGapBytes of them, padding-sized) moved by plain GPR
// moves so every byte is still copied: the partitioning side then promotes, and the other is
// plain memory accessed a part at a time. A buffer passed by value to a call that is NOT
// inlined is this copy with a destination that escapes to the call -- it does not partition,
// the source does, and requiring both would keep a `double<16>` of lane maxima in memory for its
// whole loop (16 scalar `vmaxsd` where the inlined shape is 4 `vmaxpd`). Neither side
// partitioning, the copy stays one op, not sixteen moves of memory nothing will promote.
// Returns how many copies were split.
constexpr uint32_t kSraGapBytes = 16;
static size_t splitLocalCopies(CFG& cfg, const SraAccessIndex& idx, const MemorySSAResult& mssa,
                               const std::vector<std::pair<int64_t, int64_t>>& cleanup, VRegMinter& minter) {
    struct Split { CFGBlock* block; int index; VReg dst, src; std::vector<SraPart> parts; };
    std::vector<Split> splits;
    for (const MemoryAccess* a : idx.accs) {
        if (!a->loc.wildcard) continue;
        const Instruction& in = a->block->irBlock->instructions[a->instrIndex];
        if (in.op != OpRegistry::MEM_COPY || in.imm <= 0) continue;
        const CopyEnds& ends = idx.copies.of(a);
        if (alias(ends.dst, ends.src, &mssa.escInfo) != AliasResult::NoAlias) {
            SRA_TRACE("no split %s <- %s: the ends may alias, %s[%d]: %s\n",
                      describeMemoryLocation(ends.dst).c_str(), describeMemoryLocation(ends.src).c_str(),
                      blockId(a->block).c_str(), a->instrIndex, renderInstr(in).c_str());
            continue;
        }
        std::vector<SraPart> dp, sp;
        bool dGap = false;
        bool sGap = false;
        bool dCopied = false;
        bool sCopied = false;
        const bool dstParts = exactPartitionsIndexed(cfg, ends.dst, a, idx, mssa, cleanup, dp, dGap, dCopied);
        const bool srcParts = exactPartitionsIndexed(cfg, ends.src, a, idx, mssa, cleanup, sp, sGap, sCopied);
        // The parts of both ends that partition, merged (an end reading only some of a struct's
        // fields partitions as fewer parts), and every byte neither names -- a struct's padding,
        // a field one end never touches -- moved by plain GPR moves, so the split copies every
        // byte the copy did: exact whatever later reads them. The next round those moves are
        // accesses like any other, and the range tiles.
        std::vector<SraPart> parts;
        const char* unmerged = !dstParts && !srcParts
                                   ? "neither end partitions into exact accesses"
                                   : mergeSraParts(dstParts ? dp : sp, srcParts ? sp : dp, parts);
        if (unmerged) {
            SRA_TRACE("no split %s <- %s: %s, %s[%d]: %s\n",
                      describeMemoryLocation(ends.dst).c_str(), describeMemoryLocation(ends.src).c_str(),
                      unmerged, blockId(a->block).c_str(), a->instrIndex, renderInstr(in).c_str());
            continue;
        }
        uint32_t namedBytes = 0;
        for (const SraPart& p : parts) namedBytes += p.size;
        const uint32_t unnamed = static_cast<uint32_t>(in.imm) - namedBytes;
        // A destination that partitions, with no copy carrying it on, has no access but exact
        // ones beside this copy, and none names the unnamed bytes: nothing reads them, so they
        // are not moved at all (LLVM's SROA rewrites a memcpy into the slices used). Otherwise
        // something may read them -- a copy of the whole destination, or an access unseen -- and
        // they are moved, padding-sized at most.
        const bool deadGaps = dstParts && !dCopied;
        if (!deadGaps && unnamed > kSraGapBytes) {
            SRA_TRACE("no split %s <- %s: %u of %lld bytes no access names, past padding, %s[%d]: %s\n",
                      describeMemoryLocation(ends.dst).c_str(), describeMemoryLocation(ends.src).c_str(), unnamed,
                      static_cast<long long>(in.imm), blockId(a->block).c_str(), a->instrIndex,
                      renderInstr(in).c_str());
            continue;
        }
        const size_t named = parts.size();
        if (!deadGaps) fillSraGaps(parts, static_cast<uint32_t>(in.imm));
        SRA_TRACE("split %s <- %s: %zu partition(s) [%s], %zu of them gap moves, %u unread byte(s) dropped (%s), %s[%d]: %s\n",
                  describeMemoryLocation(ends.dst).c_str(), describeMemoryLocation(ends.src).c_str(),
                  parts.size(), describeSraParts(parts).c_str(), parts.size() - named, deadGaps ? unnamed : 0u,
                  dstParts && srcParts ? "both ends" : srcParts ? "the source" : "the destination",
                  blockId(a->block).c_str(), a->instrIndex, renderInstr(in).c_str());
        splits.push_back({a->block, a->instrIndex, in.rs1, in.rs2, std::move(parts)});
    }
    // Highest index first per block, so every recorded index is still the one it names.
    std::sort(splits.begin(), splits.end(), [](const Split& x, const Split& y) {
        return x.block != y.block ? x.block->id < y.block->id : x.index > y.index;
    });
    for (const Split& s : splits) {
        InstrVec moves;
        for (const SraPart& p : s.parts) {
            const VReg t = mintPart(minter, p.cls, p.size);
            const int32_t d = static_cast<int32_t>(p.off);
            switch (p.cls) {
                case SraCls::GPR: {   // at the partition's width: a dword partition moves 4 bytes
                    Instruction ld = Instr::mov_rm(t, s.src, d);
                    Instruction st = Instr::mov_mr(s.dst, d, t);
                    ld.size = st.size = static_cast<uint8_t>(p.size);
                    narrowLoadExtends(ld);
                    moves.push_back(ld);
                    moves.push_back(st);
                    break;
                }
                case SraCls::DBL:
                    moves.push_back(Instr::movsd_rm(t, s.src, d));
                    moves.push_back(Instr::movsd_mr(s.dst, d, t));
                    break;
                case SraCls::FLT:
                    moves.push_back(Instr::movss_rm(t, s.src, d));
                    moves.push_back(Instr::movss_mr(s.dst, d, t));
                    break;
                case SraCls::VF32:
                case SraCls::VF64:   // exactPartitions takes scalar accesses only (classifyExact)
                    throw std::logic_error("SRA: a vector partition in a copy split");
            }
        }
        auto& list = s.block->irBlock->instructions;
        list.erase(list.begin() + s.index);
        list.insert(list.begin() + s.index, moves.begin(), moves.end());
    }
    return splits.size();
}

// `m` moved `off` bytes on: a register address's displacement, a slot's offset.
MemOperand offsetMemOperand(MemOperand m, int32_t off) {
    if (auto* r = std::get_if<RegAddr>(&m)) r->disp += off;
    else if (auto* s = std::get_if<SlotAddr>(&m)) s->offset += off;
    else throw std::logic_error("SRA: a local's access that is neither a register nor a slot address");
    return m;
}

// The register form of that copy: `mov v, qword [A] ; mov qword [B], v`, v read by nothing
// but qword stores of it to other locals -- an 8-byte struct's assignment the inliner moves whole,
// once per copy it makes (a by-value parameter's field reads each copy it). Where an end's other
// accesses tile it in narrower exact partitions (its fields, `float r; u32 zb`), the load becomes a
// load a partition and each store a store a partition, each where it was, so the locals promote.
// Left whole, the qword access overlapped the fields' and declined every partition of each.
static size_t splitQwordCopies(CFG& cfg, const SraAccessIndex& idx, const MemorySSAResult& mssa,
                               const std::vector<std::pair<int64_t, int64_t>>& cleanup, VRegMinter& minter) {
    const std::vector<const MemoryAccess*>& accs = idx.accs;
    // Each vreg's readers, one entry a use: a split value's readers may be in other blocks (the
    // load dominates them, SSA), and each is rewritten where it is.
    struct Site { CFGBlock* block; int index; };
    // Collected at the first load that could split; most functions have none.
    VRegLists<Site> readers;
    bool collected = false;
    auto collectReaders = [&] {
        if (collected) return;
        collected = true;
        VRegList us;
        for (auto& bp : cfg.blocks) {
            if (!bp->reachable || !bp->irBlock) continue;
            const auto& ins = bp->irBlock->instructions;
            for (int i = 0; i < static_cast<int>(ins.size()); ++i) {
                us.clear();
                if (ins[i].op == OpRegistry::PHI) us.assign(ins[i].callArgs.begin(), ins[i].callArgs.end());
                else InstrAccess::getUses(ins[i], us);
                for (VReg u : us)
                    if (u != NO_REG) readers.push(u, {bp.get(), i});
            }
        }
    };
    struct Split { CFGBlock* lb; int load; std::vector<Site> stores, copies; std::vector<SraPart> parts; };
    std::vector<Split> splits;
    for (const MemoryAccess* la : accs) {
        if (la->loc.wildcard || la->loc.imprecise || !isLocalSlot(la->loc) || la->loc.size != 8) continue;
        const Instruction& ld = la->block->irBlock->instructions[la->instrIndex];
        if (ld.op != Op::MOV_RM || ld.operandBytes() != 8) continue;
        auto why = [&](const char* reason) {
            SRA_TRACE("no qword split of %s, %s[%d]: %s\n", describeMemoryLocation(la->loc).c_str(),
                      blockId(la->block).c_str(), la->instrIndex, reason);
        };
        // Its readers: each a qword store of it, to another local, or a whole register copy of it
        // whose readers are in turn (the copies go: nothing reads the qword once it is split).
        // Only a copy into a VIRTUAL register is followed: those are SSA and cannot cycle. A copy
        // into a machine register is the value leaving by the calling convention (`mov rax, v`
        // returning it), a reader that is no store, and RAX is no SSA value -- its readers are every
        // `mov v', rax` in the function, whose copies can reach `mov rax, ...` again. Followed, a
        // 16-byte struct returned two ways on SysV is a cycle this worklist would grow without bound.
        // The partitions are the first end's that tiles in narrower exact partitions, and every
        // other end that tiles must tile the same; an end that does not keeps its qword accesses
        // beside the partition stores.
        collectReaders();
        std::vector<Site> rs, copies;
        std::vector<VReg> work{ld.rd};
        while (!work.empty()) {
            const VReg v = work.back();
            work.pop_back();
            for (const Site& s : readers.of(v)) {
                const Instruction& r = s.block->irBlock->instructions[static_cast<size_t>(s.index)];
                if ((r.op == Op::COPY || r.op == Op::MOV_RR) && r.rs1 == v && r.operandBytes() == 8 && !r.isRdFP() &&
                    !r.isRsFP() && x64::isVirtualReg(r.rd)) {
                    copies.push_back(s);
                    work.push_back(r.rd);
                } else {
                    rs.push_back(s);
                }
            }
        }
        if (rs.empty()) { why("its value has no reader"); continue; }
        std::vector<SraPart> parts;
        bool anyTiles = false;
        const char* bad = nullptr;
        auto tiles = [&](const MemoryAccess* a) {
            std::vector<SraPart> pp;
            bool gap = false;    // a qword's partitions cover it whole: its gaps are not this split's case
            bool copied = false; // tiling whole, it drops no byte, so a copy carrying an end on is no matter
            if (!exactPartitionsIndexed(cfg, a->loc, a, idx, mssa, cleanup, pp, gap, copied) || gap || pp.size() < 2)
                return;
            if (!anyTiles) parts = pp;
            else if (pp != parts) bad = "the ends tile differently";
            anyTiles = true;
        };
        tiles(la);
        for (const Site& s : rs) {
            const Instruction& st = s.block->irBlock->instructions[s.index];
            const bool ofValue = st.rs1 == ld.rd || std::any_of(copies.begin(), copies.end(), [&](const Site& c) {
                return st.rs1 == c.block->irBlock->instructions[static_cast<size_t>(c.index)].rd;
            });
            if (st.op != Op::MOV_MR || !ofValue || st.operandBytes() != 8) {
                SRA_TRACE("  reader %s[%d]: %s\n", blockId(s.block).c_str(), s.index, renderInstr(st).c_str());
                bad = "a reader is not a qword store of it";
                break;
            }
            const MemoryAccess* sa = mssa.accessFor(s.block, s.index);
            if (!sa || sa->loc.wildcard || sa->loc.imprecise || !isLocalSlot(sa->loc) || sa->loc.size != 8) {
                bad = "a store is not to a local's 8 bytes";
                break;
            }
            if (alias(sa->loc, la->loc, &mssa.escInfo) != AliasResult::NoAlias) { bad = "the ends may alias"; break; }
            tiles(sa);
            if (bad) break;
        }
        if (bad) { why(bad); continue; }
        if (!anyTiles) { why("no end tiles in narrower exact partitions"); continue; }
        SRA_TRACE("split qword copy of %s: %zu partition(s), %zu store(s), %zu register copies, %s[%d]\n",
                  describeMemoryLocation(la->loc).c_str(), parts.size(), rs.size(), copies.size(),
                  blockId(la->block).c_str(), la->instrIndex);
        splits.push_back({la->block, la->instrIndex, std::move(rs), std::move(copies), std::move(parts)});
    }
    // Every replacement, a load's or a store's, applied from the highest index down per block,
    // so each recorded index is still the one it names however two copies interleave.
    struct Edit { CFGBlock* block; int index; InstrVec with; };
    std::vector<Edit> edits;
    for (const Split& s : splits) {
        const Instruction ld = s.lb->irBlock->instructions[static_cast<size_t>(s.load)];
        InstrVec loads;
        std::vector<VReg> vals;
        for (const SraPart& p : s.parts) {
            const VReg t = mintPart(minter, p.cls, p.size);
            Instruction l = ld;
            l.rd = t;
            l.size = static_cast<uint8_t>(p.size);
            if (p.cls != SraCls::GPR) {
                l.op = p.cls == SraCls::DBL ? Op::MOVSD_RM : Op::MOVSS_RM;   // the op fixes the value's class
            } else {
                narrowLoadExtends(l);
            }
            setMemOperand(l, offsetMemOperand(memOperand(ld), static_cast<int32_t>(p.off)));
            loads.push_back(l);
            vals.push_back(t);
        }
        for (const Site& site : s.stores) {
            const Instruction st = site.block->irBlock->instructions[static_cast<size_t>(site.index)];
            InstrVec stores;
            for (size_t k = 0; k < s.parts.size(); ++k) {
                const SraPart& p = s.parts[k];
                Instruction w = st;
                w.rs1 = vals[k];
                w.size = static_cast<uint8_t>(p.size);
                if (p.cls != SraCls::GPR) w.op = p.cls == SraCls::DBL ? Op::MOVSD_MR : Op::MOVSS_MR;
                setMemOperand(w, offsetMemOperand(memOperand(st), static_cast<int32_t>(p.off)));
                stores.push_back(w);
            }
            edits.push_back({site.block, site.index, std::move(stores)});
        }
        for (const Site& site : s.copies) edits.push_back({site.block, site.index, {}});
        edits.push_back({s.lb, s.load, std::move(loads)});
    }
    std::sort(edits.begin(), edits.end(), [](const Edit& x, const Edit& y) {
        return x.block != y.block ? x.block->id < y.block->id : x.index > y.index;
    });
    for (const Edit& e : edits) {
        auto& list = e.block->irBlock->instructions;
        list.erase(list.begin() + e.index);
        list.insert(list.begin() + e.index, e.with.begin(), e.with.end());
    }
    return splits.size();
}

// A candidate that survived the decline checks and awaits the must-defined check.
struct SraPending {
    MemoryLocation P{};
    std::string name{};
    std::vector<SraSite> sites{};
    SraCls cls = SraCls::GPR;
    size_t loads = 0;
};

// A decided promotion: the sites to rewrite and the scalar that replaces the slot.
struct SraPromotion {
    std::string name{};
    std::vector<SraSite> sites{};
    SraCls cls = SraCls::GPR;
    size_t loads = 0;
    VReg s = NO_REG;
};

// A MEM_ZERO site of a promoted partition, whose scalar needs a zero def after it.
struct SraZeroDef {
    SraSite site{};
    VReg s = NO_REG;
    SraCls cls = SraCls::GPR;
};

// Instructions to insert at `pos` of `block` once every site is rewritten in place: a lane
// read's extract before it (order 0), a MEM_ZERO's defs after it (order 1). Applied from the
// highest position down per block, so each recorded position is still the one it names; at
// one position the zero defs go in last and so land first, ahead of a lane read they define.
struct SraInsert {
    CFGBlock* block;
    int pos;
    int order;
    InstrVec run;
};

// Every Def / Use memory access of the reachable blocks, in block then instruction order.
std::vector<const MemoryAccess*> collectSraAccesses(CFG& cfg, const MemorySSAResult& mssa) {
    std::vector<const MemoryAccess*> accs;
    for (auto& bptr : cfg.blocks) {
        CFGBlock* B = bptr.get();
        if (!B->reachable || !B->irBlock) continue;
        for (int i = 0; i < static_cast<int>(B->irBlock->instructions.size()); ++i) {
            const MemoryAccess* a = mssa.accessFor(B, i);
            if (a && (a->kind == MemoryAccessKind::Def || a->kind == MemoryAccessKind::Use))
                accs.push_back(a);
        }
    }
    return accs;
}

// Every undecided candidate: a precise exact or whole-vector access to a frame local, one per
// (byte, size) partition, in first-access order.
std::vector<MemoryLocation> collectSraCandidates(const std::vector<const MemoryAccess*>& accs,
                                                 const std::set<std::pair<int64_t, uint32_t>>& decided) {
    std::vector<MemoryLocation> cands;
    std::set<std::pair<int64_t, uint32_t>> seen;
    for (const MemoryAccess* a : accs) {
        const MemoryLocation& L = a->loc;
        if (!isExactLocalRange(L)) continue;
        SraSiteKind k;
        SraCls c;
        const Instruction& in = a->block->irBlock->instructions[a->instrIndex];
        if (!classifyExact(in, k, c) && !classifyVector(in, k, c)) continue;
        const std::pair<int64_t, uint32_t> key{comparisonOffset(L), L.size};
        if (decided.count(key) || !seen.insert(key).second) continue;
        cands.push_back(L);
    }
    return cands;
}

void traceSraRound(const std::vector<const MemoryAccess*>& accs, size_t numCands) {
    if (!kSraTrace) return;
    size_t wild = 0, slotted = 0, unslotted = 0;
    for (const MemoryAccess* a : accs) {
        if (a->loc.wildcard) ++wild;
        else if (a->loc.frameSlot >= 0) ++slotted;
        else ++unslotted;
    }
    SRA_TRACE("round: %zu candidate(s) against %zu access(es): %zu wildcard, %zu slotted, "
              "%zu unslotted\n", numCands, accs.size(), wild, slotted, unslotted);
    for (const MemoryAccess* a : accs)   // what no candidate can claim: its address names no slot
        if (!a->loc.wildcard && a->loc.frameSlot < 0 && a->block && a->block->irBlock && a->instrIndex >= 0)
            SRA_TRACE("  unslotted %s[%d]: %s\n", a->block->irBlock->label.c_str(), a->instrIndex,
                      renderInstr(a->block->irBlock->instructions[static_cast<size_t>(a->instrIndex)]).c_str());
}

// The lane of vector partition P that `in`, an exact float or double load at L, reads: an
// element wholly inside P on its element boundary. -1 when P is no vector's width or `in` is no
// such load (a lane store would be an insert, which is not taken).
static int vectorLaneOf(const MemoryLocation& P, const MemoryLocation& L, const Instruction& in) {
    if (P.size != 16 && P.size != 32 && P.size != 64) return -1;
    if (in.op != Op::MOVSS_RM && in.op != Op::MOVSD_RM) return -1;
    const int64_t e = in.op == Op::MOVSS_RM ? 4 : 8;
    if (!isExactLocalRange(L) || L.size != e) return -1;
    const int64_t off = comparisonOffset(L) - comparisonOffset(P);
    if (off < 0 || off + e > static_cast<int64_t>(P.size) || off % e != 0) return -1;
    return static_cast<int>(off / e);
}

// Decide one candidate against this round's MemorySSA: a survivor is appended to `pending`,
// a decline is traced and dropped.
void decideSraCandidate(CFG& cfg, const MemoryLocation& P, const std::vector<const MemoryAccess*>& accs,
                        const MemorySSAResult& mssa, const SraCopyEnds& copies,
                        const std::vector<std::pair<int64_t, int64_t>>& cleanup,
                        std::vector<SraPending>& pending) {
    CFG_PASS_TIME("Sra::Decide");
    const EscapeInfo& esc = mssa.escInfo;
    const std::string pName = describeMemoryLocation(P);

    if (const char* slotWhy = slotDecline(cfg, P, mssa, cleanup)) {
        SRA_TRACE("decline %s: %s\n", pName.c_str(), slotWhy);
        return;
    }

    // Every access in the function that may touch P must be an exact access to
    // exactly P, a MEM_ZERO covering it, or a call that cannot reach it.
    std::vector<SraSite> sites;
    SraCls cls = SraCls::GPR;
    bool clsSet = false;
    bool gprBits = true;   // every GPR site so far is a plain move of P's width (sraAccessMovesBits)
    const char* why = nullptr;
    const MemoryAccess* blocker = nullptr;
    for (const MemoryAccess* a : accs) {
        const Instruction& in = a->block->irBlock->instructions[a->instrIndex];
        if (a->loc.wildcard) {
            if (accessIsCall(a)) {
                if (mssa.callCanReach(P, a)) { why = "a call can reach it"; blocker = a; break; }
                continue;
            }
            // MEM_COPY is a wildcard only because one MemoryAccess node carries one
            // location and it has two (it writes rs1 and READS rs2). SRA needs no
            // node: resolve both operands at the copy's width with MemorySSA's own
            // resolver and excuse the copy when neither can touch P. v1 does not
            // split a copy that does -- that still declines.
            if (isAggregateCopy(in.op)) {
                if (!copies.of(a).mayTouch(P, esc)) continue;
                why = "a MEM_COPY that may touch it";
                blocker = a;
                break;
            }
            why = "an opaque #asm wildcard access in the function";
            blocker = a;
            break;
        }
        const AliasResult ar = alias(a->loc, P, &esc);
        if (ar == AliasResult::NoAlias) continue;
        if (in.op == OpRegistry::MEM_ZERO && zeroCovers(a->loc, P)) {
            sites.push_back({a->block, a->instrIndex, SraSiteKind::Zero, SraCls::GPR});
            continue;
        }
        if (ar == AliasResult::MayAlias) {
            if (const int lane = vectorLaneOf(P, a->loc, in); lane >= 0) {
                sites.push_back({a->block, a->instrIndex, SraSiteKind::Load,
                                 in.op == Op::MOVSD_RM ? SraCls::DBL : SraCls::FLT, lane});
                continue;
            }
            why = "a may-aliasing access";
            blocker = a;
            break;
        }
        SraSiteKind k;
        SraCls c;
        if (!classifyExact(in, k, c) && !classifyVector(in, k, c)) {
            why = "an unsupported exact access";
            blocker = a;
            break;
        }
        if (clsSet && c != cls && (isVectorCls(c) || isVectorCls(cls))) {
            why = "mixed vector / scalar accesses";
            blocker = a;
            break;
        }
        // GPR and FP accesses of one partition: the FP class, where every GPR access is a load
        // or a store of the FP value's full width -- the same bits, moved across the register
        // files (a copy split before the fields were named moves them as GPR gaps; a by-value
        // argument staged as qwords reads a double struct's fields so). A float and a double, a
        // store of an immediate or an extending load still decline (joinSraCls).
        const bool bits = c != SraCls::GPR || sraAccessMovesBits(k, in, P.size);
        if (clsSet && c != cls) {
            SraCls joined;
            if (!joinSraCls(cls, gprBits, c, bits, P.size, joined)) {
                why = "mixed GPR / FP accesses";
                blocker = a;
                break;
            }
            cls = joined;
        }
        if (!clsSet) cls = c;
        clsSet = true;
        gprBits = gprBits && bits;
        sites.push_back({a->block, a->instrIndex, k, c});
    }
    if (why) {
        SRA_TRACE("decline %s: %s -- %s at %s[%d]: %s\n", pName.c_str(), why,
                  describeMemoryLocation(blocker->loc).c_str(), blockId(blocker->block).c_str(),
                  blocker->instrIndex,
                  renderInstr(blocker->block->irBlock->instructions[blocker->instrIndex]).c_str());
        return;
    }
    // A lane read is a lane of the vector the partition becomes: its element type, the vector
    // known from a whole-vector access.
    for (const SraSite& s : sites) {
        if (s.lane < 0) continue;
        const SraCls vec = s.cls == SraCls::FLT ? SraCls::VF32 : SraCls::VF64;
        if (!clsSet || cls != vec) {
            SRA_TRACE("decline %s: a %s lane read at %s[%d] of a %s partition\n", pName.c_str(), clsName(s.cls),
                      blockId(s.block).c_str(), s.index, clsSet ? clsName(cls) : "scalar");
            return;
        }
    }
    size_t loads = 0;
    for (const SraSite& s : sites)
        if (s.kind == SraSiteKind::Load) ++loads;
    if (loads == 0) {
        SRA_TRACE("decline %s: never loaded (dead stores are DSE's)\n", pName.c_str());
        return;
    }
    pending.push_back({P, pName, std::move(sites), cls, loads});
}

// decideSraCandidate over the accesses that may touch P (SraAccessIndex); under PHORM_VERIFY
// the full scan must decide the same, with the same sites.
static void decideSraCandidateIndexed(CFG& cfg, const MemoryLocation& P, const SraAccessIndex& idx,
                                      const MemorySSAResult& mssa,
                                      const std::vector<std::pair<int64_t, int64_t>>& cleanup,
                                      std::vector<SraPending>& pending) {
    const size_t before = pending.size();
    decideSraCandidate(cfg, P, idx.touching(P, mssa), mssa, idx.copies, cleanup, pending);
    if (!phorm_verify::enabled()) return;
    std::vector<SraPending> full;
    decideSraCandidate(cfg, P, idx.accs, mssa, idx.copies, cleanup, full);
    auto sameSites = [](const std::vector<SraSite>& a, const std::vector<SraSite>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].block != b[i].block || a[i].index != b[i].index || a[i].kind != b[i].kind ||
                a[i].cls != b[i].cls || a[i].lane != b[i].lane) return false;
        return true;
    };
    const bool indexedTook = pending.size() != before;
    const bool same = indexedTook == !full.empty() &&
                      (!indexedTook || (sameSites(pending.back().sites, full.front().sites) &&
                                        pending.back().cls == full.front().cls &&
                                        pending.back().loads == full.front().loads));
    if (!same)
        throw std::logic_error("SRA: the access index changed the decision for " + describeMemoryLocation(P) +
                               " in " + cfg.function->name.c_str());
}

// The must-defined check for every surviving candidate at once (see
// firstUndefinedLoads); only then are the scalars minted.
std::vector<SraPromotion> promoteDefinedSra(CFG& cfg, std::vector<SraPending>& pending, VRegMinter& minter,
                                            std::set<std::pair<int64_t, uint32_t>>& decided) {
    std::vector<SraPromotion> promos;
    std::vector<const SraSite*> undefined;
    {
        CFG_PASS_TIME("Sra::Undef");
        std::vector<const std::vector<SraSite>*> sitesOf;
        for (const SraPending& p : pending) sitesOf.push_back(&p.sites);
        undefined = firstUndefinedLoads(cfg, sitesOf);
    }
    for (size_t c = 0; c < pending.size(); ++c) {
        SraPending& p = pending[c];
        if (const SraSite* u = undefined[c]) {
            SRA_TRACE("decline %s: the load at %s[%d] can read it uninitialised\n",
                      p.name.c_str(), blockId(u->block).c_str(), u->index);
            continue;
        }
        const VReg s = mintPart(minter, p.cls, p.P.size);
        SRA_TRACE("promote %s into v%d (%s): %zu site(s)\n", p.name.c_str(), static_cast<int>(s.num()),
                  clsName(p.cls), p.sites.size());
        promos.push_back({p.name, std::move(p.sites), p.cls, p.loads, s});
        decided.insert({comparisonOffset(p.P), p.P.size});
    }
    return promos;
}

// In-place replacements of every promoted site (no index shifts); the MEM_ZERO sites are
// returned for insertSraZeroDefs, and the extracts lane reads need ahead of them go into
// `inserts`.
std::vector<SraZeroDef> rewriteSraSites(const std::vector<SraPromotion>& promos, VRegMinter& minter,
                                        std::vector<SraInsert>& inserts) {
    std::vector<SraZeroDef> zeroDefs;
    for (const SraPromotion& pr : promos) {
        const bool isFP = pr.cls != SraCls::GPR;
        for (const SraSite& site : pr.sites) {
            Instruction& in = site.block->irBlock->instructions[site.index];
            SRA_TRACE("  rewrite %s[%d]: %s\n", blockId(site.block).c_str(), site.index,
                      renderInstr(in).c_str());
            // A lane read: the lane to the bottom of an XMM value, then the scalar move the
            // load becomes.
            if (site.lane >= 0) {
                const bool f64 = pr.cls == SraCls::VF64;
                InstrVec pre;
                const VReg low = emitExtractLane(pr.s, site.lane, f64, static_cast<uint8_t>(pr.s.bytes()), minter, pre);
                in = f64 ? Instr::movsd_rr(in.rd, low) : Instr::movss_rr(in.rd, low);
                if (!pre.empty()) inserts.push_back({site.block, site.index, 0, std::move(pre)});
                continue;
            }
            // A dword load zero-extends: its copy is `mov r32, r32` (MOVX_RR from 4), so bits a
            // store's register held above 31 do not reach the loaded value.
            const bool dword = !isFP && in.op == Op::MOV_RM && in.operandBytes() == 4;
            // An extending load of a byte / word / dword field: the same extension of the
            // scalar's low bytes, signed as the load was.
            const bool extending = !isFP && in.op == Op::MOVX_RM;
            // A GPR access of an FP scalar (sraSitesMoveBits): its bits, moved across. A dword's
            // movd zero-extends as the dword load did.
            if (isFP && site.cls == SraCls::GPR && site.kind != SraSiteKind::Zero) {
                const bool flt = pr.cls == SraCls::FLT;
                if (site.kind == SraSiteKind::Load) in = flt ? Instr::movd_rx(in.rd, pr.s) : Instr::movq_rx(in.rd, pr.s);
                else if (site.kind == SraSiteKind::Store) in = Instr::lift_xr(pr.s, in.rs1, flt ? 4 : 8);
                else throw std::logic_error("SRA: a GPR store of an immediate into an FP scalar");
                continue;
            }
            switch (site.kind) {
                case SraSiteKind::Load:
                    if (dword || extending) {
                        const VReg rd = in.rd;
                        const uint8_t width = in.operandBytes();
                        const bool sgn = extending && in.hasFlag(FLAG_SIGNED);
                        in = Instruction{Op::MOVX_RR};
                        in.rd = rd;
                        in.rs1 = pr.s;
                        in.size = width;
                        if (sgn) in.setFlag(FLAG_SIGNED);
                    } else {
                        in = Instr::copy(in.rd, pr.s);
                    }
                    break;
                case SraSiteKind::Store:    in = Instr::copy(pr.s, in.rs1); break;
                case SraSiteKind::StoreImm: in = Instr::mov_ri(pr.s, in.imm);     break;
                case SraSiteKind::Zero:     zeroDefs.push_back({site, pr.s, pr.cls}); break;
            }
        }
    }
    return zeroDefs;
}

// MEM_ZERO defs after their MEM_ZERO, with `inserts` (the lane reads' extracts), every run
// applied as SraInsert says.
void insertSraZeroDefs(std::vector<SraZeroDef>& zeroDefs, VRegMinter& minter, std::vector<SraInsert>& inserts) {
    std::sort(zeroDefs.begin(), zeroDefs.end(), [](const SraZeroDef& a, const SraZeroDef& b) {
        return a.site.block != b.site.block ? a.site.block->id < b.site.block->id
                                            : a.site.index > b.site.index;
    });
    // One MEM_ZERO's defs together (adjacent after the sort), inserted as one run after it.
    // A GPR scalar gets its own `mov s, 0`. The FP scalars of one class share ONE zero, as
    // IRGen spells an FP constant (emitFpConstBits: the bits in a GPR, moved across), each
    // a copy of it: nothing merges FP constants later (CSE skips the MOV_RI under them), and
    // sixteen separate zeros live into a loop's exit filled every XMM register. A vector is
    // its own zeroing idiom (VXORPS_ZERO_RR clears the whole register).
    for (size_t g = 0; g < zeroDefs.size(); ) {
        const SraSite at = zeroDefs[g].site;
        InstrVec run;
        VReg fpZero[2] = {NO_REG, NO_REG};   // DBL, FLT
        for (; g < zeroDefs.size() && zeroDefs[g].site.block == at.block &&
               zeroDefs[g].site.index == at.index; ++g) {
            const SraZeroDef& z = zeroDefs[g];
            if (z.cls == SraCls::GPR) {
                run.push_back(Instr::mov_ri(z.s, 0));
                continue;
            }
            if (isVectorCls(z.cls)) {   // a pure def of z.s (vxorps_zero would read it too)
                run.push_back(Instr::fp_zero(z.s, true));
                continue;
            }
            const bool flt = z.cls == SraCls::FLT;
            VReg& zero = fpZero[flt ? 1 : 0];
            if (zero == NO_REG) {
                const VReg bits = minter.mint(8, /*isSigned=*/false);
                zero = minter.mintXmm(flt ? 4 : 8);
                run.push_back(Instr::mov_ri(bits, 0));
                run.push_back(Instr::lift_xr(zero, bits, flt ? 4 : 8));
            }
            run.push_back(Instr::copy(z.s, zero));
        }
        inserts.push_back({at.block, at.index + 1, 1, std::move(run)});
    }
    std::sort(inserts.begin(), inserts.end(), [](const SraInsert& a, const SraInsert& b) {
        if (a.block != b.block) return a.block->id < b.block->id;
        return a.pos != b.pos ? a.pos > b.pos : a.order < b.order;
    });
    for (const SraInsert& s : inserts) {
        auto& list = s.block->irBlock->instructions;
        list.insert(list.begin() + s.pos, s.run.begin(), s.run.end());
    }
}

// SSA-reconstruct every new scalar in ONE rename: defs are its stores and zero
// defs; phis only where it is live on entry (the must-defined check above
// guarantees each such phi's incoming edges all carry a def).
void renameSraScalars(CFG& cfg, const std::vector<SraPromotion>& promos, VRegMinter& minter) {
    std::vector<VReg> scalars;
    uint32_t maxS = 0;
    for (const SraPromotion& pr : promos) { scalars.push_back(pr.s); maxS = std::max(maxS, pr.s.num()); }
    std::vector<BitVector> defBlocks(static_cast<size_t>(maxS) + 1);
    for (const SraPromotion& pr : promos) {
        defBlocks[pr.s.num()].resize(cfg.numBlocks());
        for (const SraSite& site : pr.sites)
            if (site.kind != SraSiteKind::Load) defBlocks[pr.s.num()].set(site.block->id);
    }
    const std::vector<std::vector<char>> liveIn = liveInOf(cfg, scalars);
    VRegMap<size_t> scalarIdx;
    for (size_t i = 0; i < scalars.size(); ++i) scalarIdx[scalars[i]] = i;
    auto shouldPlace = [&](VReg v, const CFGBlock* b) {
        auto it = scalarIdx.find(v);
        return it != scalarIdx.end() && liveIn[it->second][b->id] != 0;
    };
    PhiPlacement pp = placePhisAtIDF(cfg, defBlocks, shouldPlace);
    auto isParticipating = [&](VReg v) { return scalarIdx.count(v) != 0; };
    std::vector<ImplicitDefSeed> noImplicitDefs;
    auto onFreshName = [&](VReg orig, VReg fresh) {
        SRA_TRACE("  rename v%d -> v%d\n", static_cast<int>(orig.num()), static_cast<int>(fresh.num()));
    };
    renameDominatorTree(cfg, pp, minter, isParticipating, onFreshName, noImplicitDefs);
    for (const SraPromotion& pr : promos)
        SRA_TRACE("PROMOTED %s: %zu load(s)\n", pr.name.c_str(), pr.loads);
    SRA_TRACE("round: %zu promoted, %zu phi(s)\n", promos.size(), (size_t)pp.numPhisPlaced);
}

bool ScalarReplacement::run(CFG& cfg, AnalysisManager& am) {
    static const bool enabled = kSra.asBool();
    static const std::string only = kSraFn.asStr();
    if (!enabled || !cfg.function || !cfg.entry) return false;

    const char* fn = cfg.function->name.c_str();
    if (!only.empty() && std::string(fn).find(only) == std::string::npos) return false;
    g_sraTraceFn = fn;
    SRA_TRACE("== %s ==\n", fn);
    SRA_TRACE("phase: cleanup objects\n");
    std::optional<cfg_pass_timer::Scope> phase;
    phase.emplace("Sra::Cleanup");
    const auto cleanup = collectCleanupObjects(cfg, am.getTypeRegistry());
    phase.reset();
    VRegMinter minter(cfg);
    // Every (byte, size) partition promoted so far; a decline is retried until a round
    // promotes nothing (see the candidate loop). Locals share one base, so the
    // rbp-relative byte names it.
    std::set<std::pair<int64_t, uint32_t>> decided;
    bool changed = false;

    for (;;) {
        if (cfg_pass_timer::g_accum) (*cfg_pass_timer::g_accum)["Sra::Rounds(1ms=1)"] += 1000000;
        // Split timing (PHORM_COMPILE_TIMINGS): Sra::Analyses / Sra::Decide (of which
        // Sra::Undef) / Sra::Rewrite, so a slow Ssa::Sra row says which part grew.
        decltype(am.getResult<MemorySSAAnalysis>(cfg)) mssaPtr;
        decltype(am.getResult<ReachingDefsAnalysis>(cfg)) rdPtr;
        {
            CFG_PASS_TIME("Sra::Analyses");
            SRA_TRACE("phase: analyses\n");
            am.getResult<ReachabilityAnalysis>(cfg);
            am.getResult<DominanceAnalysis>(cfg);
            mssaPtr = am.getResult<MemorySSAAnalysis>(cfg);
            rdPtr = am.getResult<ReachingDefsAnalysis>(cfg);   // rangeLoc (MEM_COPY operands)
        }
        const MemorySSAResult& mssa = *mssaPtr;
        const ReachingDefsResult& rd = *rdPtr;

        SRA_TRACE("phase: accesses\n");
        phase.emplace("Sra::Accesses");
        const std::vector<const MemoryAccess*> accs = collectSraAccesses(cfg, mssa);
        SRA_TRACE("phase: %zu access(es); copy splits\n", accs.size());
        phase.emplace("Sra::Index");
        const SraAccessIndex idx(accs, rd, cfg.function);
        phase.emplace("Sra::Split");

        // A copy between two locals of one partition shape: split, then decide against the
        // rebuilt analyses, where its pieces are ordinary exact accesses.
        // Read live, so a test's FlagOverride reaches it (as slp-carried).
        // One splitter a round: each edits the instructions `accs` indexes.
        size_t splitN = 0;
        if (kSraSplitCopies.asBool()) {
            splitN = splitLocalCopies(cfg, idx, mssa, cleanup, minter);
            if (splitN == 0) splitN = splitQwordCopies(cfg, idx, mssa, cleanup, minter);
        }
        phase.reset();
        if (const size_t n = splitN) {
            if (cfg_pass_timer::g_accum) (*cfg_pass_timer::g_accum)["Sra::SplitRounds(1ms=1)"] += 1000000;
            SRA_TRACE("round: split %zu copy(ies)\n", n);
            changed = true;
            am.invalidate(ChangeKind::Instrs);
            continue;
        }

        // Every undecided candidate: a precise exact access to a frame local, one per
        // (byte, size) partition, in first-access order.
        //
        // ALL OF THEM ARE DECIDED AGAINST THIS ONE MemorySSA, and the promoted ones are
        // rewritten together, rather than one per round with every analysis rebuilt after
        // each, which is promotions x function size (586 promotions in string_selftest's
        // `main` under the inline flags: 52.6 s of a 73.6 s compile).
        //
        // A DECLINE IS FINAL ONLY IN A ROUND THAT PROMOTED NOTHING. Promoting a slot renames
        // the values loaded from it, so a pointer that came out of memory becomes a known
        // value and an access through it can resolve to a precise location -- a blocker
        // this round's MemorySSA still reports as may-aliasing can be gone next round, so a
        // declined candidate is retried in the next round, against the rebuilt analyses.
        phase.emplace("Sra::Candidates");
        const std::vector<MemoryLocation> cands = collectSraCandidates(accs, decided);
        phase.reset();
        if (cands.empty()) break;
        traceSraRound(accs, cands.size());

        std::vector<SraPending> pending;
        for (const MemoryLocation& P : cands) decideSraCandidateIndexed(cfg, P, idx, mssa, cleanup, pending);

        phase.emplace("Sra::Promote");
        const std::vector<SraPromotion> promos = promoteDefinedSra(cfg, pending, minter, decided);
        phase.reset();
        if (promos.empty()) break;   // nothing changed, so every decline above is final

        CFG_PASS_TIME("Sra::Rewrite");
        // Rewrite every promotion. In-place replacements first (no index shifts), then the
        // MEM_ZERO defs and the lane reads' extracts.
        std::vector<SraInsert> inserts;
        std::vector<SraZeroDef> zeroDefs = rewriteSraSites(promos, minter, inserts);
        insertSraZeroDefs(zeroDefs, minter, inserts);
        renameSraScalars(cfg, promos, minter);

        changed = true;
        am.invalidate(ChangeKind::Instrs);   // MemorySSA's (block, index) keys are stale
    }
    return changed;
}
