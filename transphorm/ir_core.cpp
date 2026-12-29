#include <transphorm/ir_core.h>

#include <inphorm/encode_dispatch.h>  // instr_emit_size for ASM_BLOCK summing
#include <inphorm/instr_table.h>       // kInstrTable / FasmKind : #asm jump detection
#include <inphorm/vreg.h>
#include <inphorm/x64_regs.h>          // x64::RBP / x64::RSP for #asm-local rebase

#include <platphorm/flag_registry.h>   // kActorReachDebugFn
#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>

#include <transphorm/actor_charging.h>   // isChargingName / chargingMangledName: the inert verdict's callees
#include <transphorm/ast.h>  // Full definition of Node for unique_ptr<Node> destructor
#include <transphorm/body_calls.h>
#include <transphorm/callable_registry.h>   // resolveCallName: namedCallees' #asm callees
#include <transphorm/compile_context.h>
#include <transphorm/compile_timing.h>               // Probe: per-block cost of Function::clone
#include <transphorm/const_row_builder.h>    // ConstRowBuilder: ~IR destroys them
#include <transphorm/global_at.h>
#include <transphorm/line_align.h>
#include <transphorm/module_reader.h>  // ModuleInterface full def: CompileContext's import-interface cache dtor
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>  // kLazyIrDebug (rodata-entry provenance trace)
#include <transphorm/type_registry.h>  // CallableRegistry::builtins() (enum-lifecycle synthesis below)

#include <transphorm/cfg/drop_callees.h>   // forEachDropImpliedCallee: the callees a body's drops reach

#include <string_view>
#include <atomic>
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>       // quoteBodiesMutex: releaseCompileOnlyState
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

bool Function::FrameLayoutBuilder::rbpIsGprCsr() const {
    for (int8_t r : gprCsr) if (r == x64::RBP) return true;
    return false;
}

IR::IR(CompileContext& c)
    : ctx(c), callables(c.callables), types(c.types), rodata(c.rodata), globals(c.globals),
      tlsGlobals(c.tlsGlobals) {}
IR::IR(IR&&) = default;
IR::~IR() = default;

static std::atomic<int64_t> g_liveFunctions{0};
LiveFunctionTally::LiveFunctionTally() { g_liveFunctions.fetch_add(1, std::memory_order_relaxed); }
LiveFunctionTally::LiveFunctionTally(const LiveFunctionTally&) { g_liveFunctions.fetch_add(1, std::memory_order_relaxed); }
LiveFunctionTally::~LiveFunctionTally() { g_liveFunctions.fetch_sub(1, std::memory_order_relaxed); }
int64_t LiveFunctionTally::live() { return g_liveFunctions.load(std::memory_order_relaxed); }

// Starts at 1: 0 is "no producer" to a SpecEntry's producerKey.
static std::atomic<uint64_t> g_nextFunctionJobKey{1};
FunctionJobKey::FunctionJobKey() : value(g_nextFunctionJobKey.fetch_add(1, std::memory_order_relaxed)) {}
FunctionJobKey::FunctionJobKey(const FunctionJobKey&)
    : value(g_nextFunctionJobKey.fetch_add(1, std::memory_order_relaxed)) {}

// Swap with an empty container: clear() keeps a vector's capacity, and the point
// is to give the memory back.
template <typename T>
static void freeContainer(T& c) {
    T empty;
    c.swap(empty);
}

// The index of `n`'s entry in a type table of `size` entries, or SIZE_MAX: a physical
// number, NO_REG, or one past the table.
static size_t typeIndex(size_t size, uint32_t n) {
    if (n < x64::kFirstVirtualReg || n == NO_REG.num()) return SIZE_MAX;
    const size_t i = n - x64::kFirstVirtualReg;
    return i < size ? i : SIZE_MAX;
}

static const VReg* findTypeEntry(const std::vector<VReg>& table, uint32_t n) {
    const size_t i = typeIndex(table.size(), n);
    return i == SIZE_MAX ? nullptr : &table[i];
}

VReg& Function::typeEntry(VReg v) {
    const size_t i = typeIndex(vregTypes_.size(), v.num());
    if (i == SIZE_MAX) {
        throw std::logic_error("Function::typeEntry: " + std::string(name.c_str()) + " has no v"
                               + std::to_string(static_cast<int>(v.num()))
                               + (x64::isPhysicalIndex(v) ? ": a physical register has no recorded type"
                                                          : ": no mint handed out that number"));
    }
    return vregTypes_[i];
}

void Function::raiseWatermark(size_t n) {
    if (n <= frameMaxValueId_) return;
    frameMaxValueId_ = n;
    const size_t base = x64::kFirstVirtualReg;
    for (size_t k = base + vregTypes_.size(); k < n; ++k)
        vregTypes_.push_back(VReg::virt(static_cast<uint32_t>(k), RegCls::Gpr, 0, false));
}

bool Function::isXmm(VReg v) const {
    const VReg* e = findTypeEntry(vregTypes_, v.num());
    return e && e->cls == RegCls::Vec;
}

bool Function::isMask(VReg v) const {
    const VReg* e = findTypeEntry(vregTypes_, v.num());
    return e && e->cls == RegCls::Mask;
}

Function::VRegType Function::typeOf(VReg v) const {
    VRegType t;
    const VReg* e = findTypeEntry(vregTypes_, v.num());
    if (!e) return t;
    t.xmm = e->cls == RegCls::Vec;
    t.cls = e->cls;
    if (e->widthLog != 0) {
        t.known = true;
        t.bytes = static_cast<uint8_t>(e->bytes());
        t.isSigned = e->isSigned != 0;
    }
    return t;
}

VReg Function::takeVReg() {
    const size_t n = std::max<size_t>(frameMaxValueId_, x64::kFirstVirtualReg);
    // ONE PAST the id handed out: the convention every reader of the watermark assumes.
    raiseWatermark(n + 1);
    return vregTypes_.back();
}

VReg Function::mint(RegCls cls, uint8_t bytes, bool isSigned) {
    if (cls == RegCls::Mask) holdsMasks = true;
    const VReg v = takeVReg();
    VReg& e = typeEntry(v);
    e = VReg::virt(v.num(), cls, bytes, isSigned);
    return e;
}

VReg Function::mintGpr(uint8_t bytes, bool isSigned) {
    // Only 1/2/4/8 are encodable, and at the full register width there is nothing above
    // the value to sign-extend: setVRegClass's normalization.
    const uint8_t w = (bytes == 0 || bytes > 8) ? uint8_t(8) : bytes;
    return mint(RegCls::Gpr, w, w < 8 && isSigned);
}

VReg Function::mintXmm(uint8_t bytes) {
    if (bytes != 4 && bytes != 8) {
        throw std::logic_error("Function::mintXmm: a scalar FP value is 4 or 8 bytes, not "
                               + std::to_string(bytes));
    }
    return mint(RegCls::Vec, bytes, false);
}

VReg Function::mintVector(uint8_t bytes) {
    if (!isVecWidth(bytes))
        throw std::runtime_error("Function::mintVector: " + std::string(name.c_str()) + " given "
                                 + std::to_string(bytes) + " bytes; a vector is 16, 32 or 64");
    if (bytes > vectorBytes) vectorBytes = bytes;
    return mint(RegCls::Vec, bytes, false);
}

VReg Function::mintMask() { return mint(RegCls::Mask, 8, false); }

bool Function::holdsWideVectors() const { return widerThanXmm(vectorBytes); }

VReg Function::mintLike(VReg orig) {
    // `orig`'s file when it has a recorded type (a physical register, or a name nothing
    // minted, has none: GPR); its width and signedness when known.
    const VReg* o = findTypeEntry(vregTypes_, orig.num());
    return mintWidthOf(orig, o ? o->cls : RegCls::Gpr);
}

VReg Function::mintWidthOf(VReg orig, RegCls cls) {
    const VReg* o = findTypeEntry(vregTypes_, orig.num());
    if (!o || o->widthLog == 0) return mint(cls, 0, false);
    return mint(cls, static_cast<uint8_t>(o->bytes()), o->isSigned != 0);
}

bool Function::isMinted(VRegId id) const {
    return findTypeEntry(vregTypes_, id.n) != nullptr;
}

VReg Function::vregOf(VRegId id) const {
    if (id.n == NO_REG.num()) return NO_REG;
    if (id.n < x64::kFirstVirtualReg) {
        throw std::logic_error("Function::vregOf: " + std::to_string(id.n)
                               + " is a physical register number; build it with physGpr / physVec");
    }
    const VReg* e = findTypeEntry(vregTypes_, id.n);
    if (!e) {
        throw std::logic_error("Function::vregOf: " + std::string(name.c_str()) + " has no v"
                               + std::to_string(id.n) + ": no mint handed out that number");
    }
    return *e;
}

VReg Function::regOf(VRegId id) const {
    return id.n < x64::kFirstVirtualReg ? physByNumber(id.n) : vregOf(id);
}

bool Function::has(ActorFact fact) const { return (actorFacts & static_cast<uint16_t>(fact)) != 0; }

void Function::set(ActorFact fact, bool on) {
    if (on) actorFacts |= static_cast<uint16_t>(fact);
    else actorFacts &= static_cast<uint16_t>(~static_cast<uint16_t>(fact));
}

bool Function::maySuspend() const { return has(ActorFact::MaySuspend); }
bool Function::maySuspendInActor() const { return has(ActorFact::MaySuspendInActor); }
bool Function::actorReachable() const { return has(ActorFact::Reachable); }
bool Function::isActorCode() const { return isActor() || actorReachable(); }
bool Function::onCallCycle() const { return has(ActorFact::OnCallCycle); }
bool Function::hasPipelinedSuspendFacts() const {
    return has(ActorFact::PipelinedHere) || has(ActorFact::Served);
}

BasicBlock* Function::entryOrFirst() const {
    return entryBlock ? entryBlock : blocks[0].get();
}

void Function::releaseBody() {
    entryBlock = nullptr;
    freeContainer(blocks);
    freeContainer(returnPoints);
    freeContainer(asmBlockPayloads);
    freeContainer(vregTypes_);
    freeContainer(spilledParamSlots);
    freeContainer(slotLayout);
    irReleased = true;
}

void rebaseAsmFrameLocal(EncoderInstruction& e, const Function& fn) {
    if (!e.hasFlag(FLAG_FRAME_SLOT)) return;
    if (fn.useRspAddressing) {
        VReg* baseField = nullptr;
        switch (desc(e.op).mem_base_pos) {
            case MemBasePos::Rs1: baseField = &e.rs1; break;
            case MemBasePos::Rd:  baseField = &e.rd;  break;
            case MemBasePos::Rs2: baseField = &e.rs2; break;
            case MemBasePos::None: break;
        }
        if (baseField && *baseField == physGpr(x64::RBP)) {
            *baseField = physGpr(x64::RSP);
            e.disp += static_cast<int32_t>(fn.stackSize);
        }
    }
    e.clearFlag(FLAG_FRAME_SLOT);
}

std::vector<uint8_t> asmLoopAlignBudgets(const Function& fn, const AsmBlockPayload& pl) {
    using FK = InstrDesc::FasmKind;
    // Label index space : max block-local index across ASM_LABEL_DEF defs and
    // jump-target imm values (they share one index space, per the emitter).
    size_t numLabels = 0;
    for (const auto& insn : pl.instructions) {
        const auto& row = kInstrTable[static_cast<size_t>(insn.op)];
        const bool isJump = (row.fasm_kind == FK::JCC_REL32 || row.fasm_kind == FK::JMP_REL32);
        if (insn.op == Op::ASM_LABEL_DEF || isJump) {
            size_t cand = static_cast<size_t>(insn.imm) + 1;
            if (cand > numLabels) numLabels = cand;
        }
    }
    std::vector<uint8_t> budgets(numLabels, 0);
    static const bool loopAlign = kLoopAlign.asBool();
    if (numLabels == 0 || !loopAlign) return budgets;
    // A block that states its own alignment (`ALIGN`) owns it: automatic padding
    // on top would add bytes the source never asked for, and a transcribed
    // listing would no longer reproduce its own layout.
    for (const auto& insn : pl.instructions)
        if (insn.op == Op::ASM_ALIGN) return budgets;

    // Payload position of each label's ASM_LABEL_DEF + a running byte offset
    // (resolved-slot instruction sizes, matching asmBlockEmitSize's sum so the
    // body measurement agrees with the emitted layout).
    std::vector<int> labelPos(numLabels, -1);
    std::vector<size_t> byteAt(pl.instructions.size() + 1, 0);
    for (size_t p = 0; p < pl.instructions.size(); ++p) {
        const auto& insn = pl.instructions[p];
        size_t sz = 0;
        if (insn.op == Op::ASM_LABEL_DEF) {
            labelPos[static_cast<size_t>(insn.imm)] = static_cast<int>(p);
        } else {
            EncoderInstruction resolved = insn;
            rebaseAsmFrameLocal(resolved, fn);
            sz = instr_emit_size(resolved);
        }
        byteAt[p + 1] = byteAt[p] + sz;
    }
    // A jump whose target label was DEFINED at an earlier payload position is a
    // back-edge -> its target is a loop head. Body bytes = [label def .. jump).
    // Size-gate (RyuJIT 96B) + adaptive budget mirror the CFG loop-align
    // schedule ; the widest back-edge (full loop body) picks the tightest budget.
    for (size_t p = 0; p < pl.instructions.size(); ++p) {
        const auto& insn = pl.instructions[p];
        const auto& row = kInstrTable[static_cast<size_t>(insn.op)];
        if (row.fasm_kind != FK::JCC_REL32 && row.fasm_kind != FK::JMP_REL32) continue;
        size_t t = static_cast<size_t>(insn.imm);
        if (t >= numLabels || labelPos[t] < 0 || labelPos[t] >= static_cast<int>(p)) continue;
        size_t body = byteAt[p] - byteAt[static_cast<size_t>(labelPos[t])];
        if (body > 96) continue;   // bigger loops don't gain from header alignment
        // 32B alignment needs up to 31 pad bytes to reach the next boundary from
        // an arbitrary mid-block offset. A sub-31 cap aligns a loop only when its
        // offset happens to be close to a boundary -- so a slightly larger HOT
        // loop can lose alignment to a smaller COLD neighbor purely by offset
        // luck. Gate on size (loops >96B don't gain), but
        // once we decide to align, allow the full 31 so the decision is honored.
        uint8_t budget = (body <= 64) ? 31 : 15;
        if (budgets[t] == 0 || budget < budgets[t]) budgets[t] = budget;
    }
    return budgets;
}

const AsmBlockPayload* Function::asmPayloadOf(const Instruction& instr) const {
    if (instr.op != Op::ASM_BLOCK || instr.asmBlockPayloadIdx() < 0 ||
        static_cast<size_t>(instr.asmBlockPayloadIdx()) >= asmBlockPayloads.size())
        return nullptr;
    return &asmBlockPayloads[instr.asmBlockPayloadIdx()];
}

PhysRegSet Function::asmPins() const {
    PhysRegSet pins;
    for (const AsmBlockPayload& pl : asmBlockPayloads) pins |= pl.pinned();
    return pins;
}

void namedCallees(const Function& fn, const Instruction& in, const CallableRegistry& callables,
                  std::vector<const CallableInfo*>& out) {
    if (namesCallable(in)) {
        if (const CallableInfo* ci = callTargetOf(in, callables)) out.push_back(ci);
        return;
    }
    if (in.op != Op::ASM_BLOCK || in.asmBlockPayloadIdx() < 0 ||
        static_cast<size_t>(in.asmBlockPayloadIdx()) >= fn.asmBlockPayloads.size())
        return;
    for (const auto& [idx, name] : fn.asmBlockPayloads[in.asmBlockPayloadIdx()].callees) {
        (void)idx;
        if (const CallableInfo* ci = callables.resolveCallName(name)) out.push_back(ci);
    }
}

size_t asmBlockEmitSize(const Function& fn, const Instruction& instr) {
    const AsmBlockPayload* pl = fn.asmPayloadOf(instr);
    if (!pl) return 0;
    size_t total = 0;
    for (const auto& inner : pl->instructions) {
        // `ALIGN n, budget` pads at most `budget` bytes: over-count it, for the
        // same reason as the loop-head pads below.
        if (inner.op == Op::ASM_ALIGN) {
            total += static_cast<size_t>(inner.disp);
            continue;
        }
        // Measure the RESOLVED slot form: a frameless function rebases a
        // `local` slot from [rbp+off] (disp8) to [rsp + stackSize + off]
        // (possibly disp32), which changes the byte length. Predicting on
        // the baked form would under-count and desync the emit-size two-pass.
        EncoderInstruction resolved = inner;
        rebaseAsmFrameLocal(resolved, fn);
        total += instr_emit_size(resolved);
    }
    // Loop-head alignment NOPs (asmLoopAlignBudgets) are inserted at emit time
    // before back-edge-target labels ; they aren't per-instruction. Add the
    // worst-case pad here so the prediction OVER-counts (mb.align pads at most
    // `budget` bytes) : an over-count keeps the outer jcc-shortener conservative
    // (predicted >= actual => a cross-ASM_BLOCK Jcc is never wrongly shortened to
    // an out-of-range rel8), whereas an under-count would risk a miscompile.
    for (uint8_t b : asmLoopAlignBudgets(fn, *pl)) total += b;
    return total;
}

size_t irEmitSize(const Function& fn, const Instruction& instr) {
    if (instr.op == Op::ASM_BLOCK) return asmBlockEmitSize(fn, instr);
    if (desc(instr.op).self_emit_kind == SelfEmitKind::SKIP) return 0;
    return instr_emit_size(toEncoder(instr));
}

// ============================================================================
// Function::clone
// ============================================================================

// See the declaration.
uint64_t staticBodyHash(const Function& fn) {
    uint64_t bh = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { bh ^= v; bh *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(fn.stackSize));
    for (const auto& bp : fn.blocks) if (bp) for (const auto& in : bp->instructions) {
        mix(static_cast<uint32_t>(in.op)); mix(in.rd.num()); mix(in.rs1.num()); mix(in.rs2.num());
        mix(static_cast<uint64_t>(in.imm)); mix(operandDigest(in.operand()));
    }
    return bh;
}

void Function::bindCallable(CallableInfo* ci) {
    callable = ci;
    name = qualifiedCallName(ci);
}

ISymbol Function::mangledName() const {
    if (callable) return callable->mangledName;
    // Unlinked (a body freshly decoded from a pmod): its canonical name, read back.
    return mangledOfCallName(name);
}

static constexpr std::string_view kFrameDtorPrefix = "__frame_dtor_";

ISymbol frameDtorMangledName(const Function& body) {
    return ISymbol::intern(std::string(kFrameDtorPrefix) + body.mangledName().c_str());
}

Function* frameDtorOf(const Function& body, const CallableRegistry& callables) {
    return linkedFunction(callables.get(frameDtorMangledName(body), body.module));
}

void canonicalizeRodata(IR& ir) {
    RodataSegment& ro = ir.rodata;
    for (const RodataEntry& e : ro.entries)
        if (e.offset + e.size > ro.data.size())
            throw std::logic_error("canonicalizeRodata: an entry runs past the segment's bytes");
    auto bytesOf = [&](const RodataEntry& e) { return std::string_view(ro.data.data() + e.offset, e.size); };
    std::vector<size_t> order(ro.entries.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const std::string_view x = bytesOf(ro.entries[a]), y = bytesOf(ro.entries[b]);
        if (x != y) return x < y;
        return !ro.entries[a].mutableBytes && ro.entries[b].mutableBytes;   // a patched copy is never merged
    });
    struct Move { size_t oldStart, size, newStart; };
    std::vector<Move> moves;
    std::vector<RodataEntry> entries;
    std::vector<char> data;
    size_t total = 0;
    const RodataEntry* prev = nullptr;
    size_t prevStart = 0;
    for (size_t i : order) {
        const RodataEntry& e = ro.entries[i];
        if (prev && !prev->mutableBytes && !e.mutableBytes && bytesOf(e) == bytesOf(*prev)) {
            moves.push_back({e.offset, e.size, prevStart});   // the same bytes: one copy
            continue;
        }
        const size_t align = std::min(e.size, static_cast<size_t>(8));   // as addBytes aligns
        if (align > 0) total = (total + align - 1) & ~(align - 1);
        if (data.size() < total + e.size) data.resize(total + e.size, 0);
        std::memcpy(data.data() + total, ro.data.data() + e.offset, e.size);
        RodataEntry ne;
        ne.name = ISymbol::intern(("ro_" + std::to_string(entries.size())).c_str());
        ne.offset = total;
        ne.size = e.size;
        ne.mutableBytes = e.mutableBytes;
        entries.push_back(ne);
        moves.push_back({e.offset, e.size, total});
        prev = &e;
        prevStart = total;
        total += e.size;
    }
    std::sort(moves.begin(), moves.end(), [](const Move& a, const Move& b) { return a.oldStart < b.oldStart; });
    // An offset inside an entry keeps its distance into the entry; one just past an entry's end
    // (a pointer to its end) belongs to that entry when no entry starts there.
    auto moved = [&](size_t off) -> size_t {
        auto it = std::upper_bound(moves.begin(), moves.end(), off,
                                   [](size_t o, const Move& m) { return o < m.oldStart; });
        if (it != moves.begin()) {
            const Move& m = *std::prev(it);
            if (off <= m.oldStart + m.size) return m.newStart + (off - m.oldStart);
        }
        throw std::logic_error("canonicalizeRodata: rodata offset " + std::to_string(off) +
                               " that no entry covers");
    };
    FlatSet<Function*> done;
    auto remap = [&](Function* f) {
        if (!f || !done.insert(f).second) return;
        for (auto& blk : f->blocks) {
            if (!blk) continue;
            for (Instruction& in : blk->instructions)
                if (OpndRodata* r = in.operandIf<OpndRodata>())
                    r->offset = static_cast<int32_t>(moved(static_cast<size_t>(r->offset)));
        }
    };
    for (auto& f : ir.functions) remap(f.get());
    for (auto* list : {&ir.depInitFunctions, &ir.depThawFunctions, &ir.depFiniFunctions,
                       &ir.depEntryFunctions, &ir.depExitFunctions})
        for (Function* f : *list) remap(f);
    for (auto& fi : ir.freezeImages) fi.imageRodataOff = moved(fi.imageRodataOff);
    for (auto& ft : ir.freezeThaws) ft.imageRodataOff = moved(ft.imageRodataOff);
    ro.entries = std::move(entries);
    ro.data = std::move(data);
    ro.totalSize = total;
}

Function* frameDtorBodyOf(const Function& dtor, const CallableRegistry& callables) {
    std::string_view mangled = dtor.mangledName().c_str();
    if (mangled.substr(0, kFrameDtorPrefix.size()) != kFrameDtorPrefix) return nullptr;
    mangled.remove_prefix(kFrameDtorPrefix.size());
    return linkedFunction(callables.get(ISymbol::intern(mangled), dtor.module));
}

std::unique_ptr<Function> Function::clone() const {
    auto f = std::make_unique<Function>(name, returnType);
    f->params = params;
    f->dropCallees = dropCallees;
    f->frameNumRegisters = frameNumRegisters;
    f->stackSize = stackSize;
    f->frameMaxValueId_ = frameMaxValueId_;   // private, but this IS Function
    f->outgoingArgsCount = outgoingArgsCount;
    f->useRspAddressing = useRspAddressing;
    f->clobberMask = clobberMask;
    f->clobberMaskComputed = clobberMaskComputed;
    f->spillSlotsSize = spillSlotsSize;
    f->realSpillBytes = realSpillBytes;
    f->paramVirtRegs = paramVirtRegs;
    f->ownedParams = ownedParams;
    f->vregTypes_ = vregTypes_;
    f->vectorBytes = vectorBytes;
    f->kind = kind;
    f->spawnStackKB = spawnStackKB;
    f->spawnedAtDefault = spawnedAtDefault;
    f->homeSource = homeSource;
    f->inlineVerdict = inlineVerdict;
    f->bodyOrigin = "clone";
    // The body's pipelined answer, not the marking (that is one compile's call graph). To whoever
    // holds the copy it is the builder's answer.
    if (hasPipelinedSuspendFacts()) {
        f->set(ActorFact::Served, true);
        f->set(ActorFact::PipelinedMaySuspend, has(ActorFact::PipelinedMaySuspend));
        f->set(ActorFact::PipelinedMaySuspendInActor, has(ActorFact::PipelinedMaySuspendInActor));
        f->set(ActorFact::InertForActors, has(ActorFact::InertForActors));
    }
    f->module = module;   // attributed module (e.g. a cross-module specialization's
                          // template module) -- the per-function serialize's INT_META
                          // sourceModule reads it.
    f->pipelined.store(isPipelined(), std::memory_order_release);
    f->hiddenRetPtrVReg = hiddenRetPtrVReg;
    // Inline-asm payloads. Without them an imported / cross-module #asm
    // function's ASM_BLOCK points at asmBlockPayloadIdx=0 into an EMPTY
    // payload vector, so the JIT emit and the interp both see zero inner
    // instructions and elide the block into a no-op.
    f->asmBlockPayloads = asmBlockPayloads;
    // A served body is a clone of the decoded one, and its frame destructor is synthesized from
    // these in the compile it is served to (IRGen::synthesizeFrameDestructors). A clone that is
    // pipelined again loses nothing: drop elaboration clears and recomputes them.
    f->suspendPoints = suspendPoints;

    // Clone blocks and build old→new pointer map. Pre-reserve so the
    // outer push_back loop doesn't geometrically realloc the blocks
    // vector and the blockMap doesn't rehash mid-loop. Each cloned block
    // also reserves its successors/predecessors (filled below) to skip
    // the small-vector growth churn that would otherwise fire as the
    // re-build walk pushes edges back in.
    FlatMap<const BasicBlock*, BasicBlock*> blockMap;
    blockMap.reserve(blocks.size());
    f->blocks.reserve(blocks.size());
    for (const auto& oldBlock : blocks) {
        // COPY-CONSTRUCT, then fix up the pointers. Every value member
        // (label, instructions, the loop-align marks, anything added later)
        // comes across automatically; only `successors`/`predecessors` need
        // thought, because they are raw BasicBlock* into the OLD graph and
        // must be remapped through blockMap below.
        //
        // This inverts the default deliberately. Hand-listing each field is
        // opt-in and silently drops whatever it forgets -- the BlockLayout
        // loop-align marks, say, which would make loop alignment inert for
        // every IMPORTED function, since the per-function serialize publishes
        // `func->clone()`. With the copy first, a new member cannot be forgotten.
        static compile_timing::Probe probeBlockCopy("clone.blockCopy(per block)");
        std::optional<compile_timing::ProbeScope> copyScope;
        copyScope.emplace(probeBlockCopy);
        auto newBlock = std::make_unique<BasicBlock>(*oldBlock);
        copyScope.reset();
        // The copy brought the OLD graph's edge pointers with it. Drop them:
        // the remap below rebuilds both vectors from scratch through blockMap
        // and APPENDS, so leaving the stale pointers in place would duplicate
        // every edge and leave half of them pointing into the source function.
        newBlock->successors.clear();
        newBlock->predecessors.clear();
        // instr.returnPoint is a raw pointer into the SOURCE Function::returnPoints (or a source
        // ctx). It is per-body runtime metadata, never valid to inherit: null it so the clone
        // recomputes its own (buildFunctionReturnPoints when pipelined, else per-ctx stamping).
        // The clone starts with empty returnPoints + returnPointsBuilt=false (fresh Function).
        for (auto& in : newBlock->instructions) in.setReturnPoint(nullptr);
        newBlock->successors.reserve(oldBlock->successors.size());
        newBlock->predecessors.reserve(oldBlock->predecessors.size());
        blockMap[oldBlock.get()] = newBlock.get();
        f->blocks.push_back(std::move(newBlock));
    }

    // Remap all block pointers. Newly-default-constructed BasicBlocks
    // already have empty successors/predecessors — the rebuild below
    // populates them from scratch, so we don't clear here. Use a single
    // find() per lookup rather than count()+[]: each instruction with a
    // targetBlock would otherwise do two hash probes.
    {
        auto it = blockMap.find(entryBlock);
        f->entryBlock = (it != blockMap.end()) ? it->second : nullptr;
    }
    for (auto& block : f->blocks) {
        for (auto& instr : block->instructions) {
            if (instr.targetBlock()) {
                auto it = blockMap.find(instr.targetBlock());
                if (it != blockMap.end()) instr.setTargetBlock(it->second);
            }
            // SWITCH_BR carries a side-table of case targets ; remap each.
            // (The field exists on every Instruction but is empty
            // for non-SWITCH_BR, so the loop body is a no-op there.)
            for (auto& c : instr.switchCases()) {
                if (!c.target) continue;
                auto it = blockMap.find(c.target);
                if (it != blockMap.end()) c.target = it->second;
            }
        }
    }
    rebuildBlockEdgesFromInstructions(*f);

    return f;
}

// Derive every block's successor/predecessor list purely from the instruction stream,
// discarding whatever order they were built in. The list must include the peephole-fused
// JCC variants (CMP_RI_J* / TEST_RR_J*) — otherwise an imported, peephole-optimized
// function loses its conditional-branch successors here, the JIT's reachability scan marks
// the JCC's target block dead, and FASM emits a dangling label reference
// (FASMERR_UNDEFINED_SYMBOL) so the function falls back to the interpreter.
// An unconditional jump / return ends the block — instructions after it are unreachable, so
// their jump targets are not real successors. (IRGen leaves a dead `X86_JMP -> if.end`
// after a continue/break's jump.)
//
// This is also the CANONICAL edge order, and both producers of a given specialization must
// use it. A spec that a module builds itself gets IRGen's edge-CREATION order, while one it
// consumes from the spec store arrives through Function::clone and gets this instruction
// order. The two hold the same edges in a different sequence, so the same specialization
// would serialize identical machine code but different succ/pred index lists depending on
// whether that module won or lost the race to build it -- a pmod byte divergence with no
// codegen difference behind it. Normalizing the locally-built copy
// through this same function makes the two byte-identical.
// Each block `block`'s instructions can transfer control to, in instruction order (a target
// may repeat).
template <typename Visit>
static void forEachInstrSuccessor(const BasicBlock& block, const Visit& visit) {
    for (const auto& instr : block.instructions) {
        if (instr.op == OpRegistry::SWITCH_BR) {
            // Multi-target dispatch : default + each case target.
            if (instr.targetBlock()) visit(instr.targetBlock());
            for (const auto& c : instr.switchCases())
                if (c.target) visit(c.target);
        } else if (isJumpOp(instr.op) && instr.targetBlock()) {
            visit(instr.targetBlock());
        }
        if (endsBlockUnconditionally(instr.op)) break;
    }
}

void rebuildBlockEdgesFromInstructions(Function& f) {
    for (auto& block : f.blocks) {
        block->successors.clear();
        block->predecessors.clear();
    }
    for (auto& block : f.blocks) {
        forEachInstrSuccessor(*block, [&](BasicBlock* target) {
            if (std::find(block->successors.begin(), block->successors.end(), target) == block->successors.end()) {
                block->successors.push_back(target);
                target->predecessors.push_back(block.get());
            }
        });
    }
}

// Whether control can loop in `f`: a cycle among the blocks reachable from its entry, found
// from the instructions' jump targets. Iterative DFS; an edge to a block still on the path
// closes a cycle.
bool hasReachableCycle(const Function& f) {
    if (f.blocks.empty()) return false;
    enum : char { kNew, kOnPath, kDone };
    FlatMap<const BasicBlock*, char> state;
    struct Frame {
        const BasicBlock* block;
        std::vector<const BasicBlock*> succ;
        size_t at;
    };
    std::vector<Frame> path;
    auto enter = [&](const BasicBlock* b) {
        state[b] = kOnPath;
        Frame fr{b, {}, 0};
        forEachInstrSuccessor(*b, [&](const BasicBlock* s) { fr.succ.push_back(s); });
        path.push_back(std::move(fr));
    };
    enter(f.blocks.front().get());
    while (!path.empty()) {
        Frame& fr = path.back();
        if (fr.at == fr.succ.size()) {
            state[fr.block] = kDone;
            path.pop_back();
            continue;
        }
        const BasicBlock* s = fr.succ[fr.at++];
        const char st = state.count(s) ? state[s] : char(kNew);
        if (st == kOnPath) return true;
        if (st == kNew) enter(s);
    }
    return false;
}

bool actorChargingOn() { return kActorModuleCharging.asBool(); }

bool backendFloodOrdered() { return kIpaClobber || actorChargingOn(); }

bool opaqueChargingCallee(const CallableInfo* ci) {
    return ci && ci->chargingStub;
}

bool callPlainFromActor(const CallableInfo* plain) {
    // The callable's fact, never its body: a compile holding only the callee's interface (a
    // charging build) must answer as one holding the body does.
    return plain && plain->inertForActors;
}

bool chargesLoopHeadsInPlace(const Function& f) {
    static const bool calleeChecks = kActorCalleeChecks.asBool();
    return calleeChecks && actorChargingOn() && !f.isActor() && f.actorReachable();
}

bool chargesEntryInPlace(const Function& f) {
    static const bool cycleChecks = kActorCycleChecks.asBool();
    return cycleChecks && actorChargingOn() && !f.isActor() && f.onCallCycle();
}

bool reductionCostWouldCharge(const Function& f) {
    return chargesEntryInPlace(f) || (chargesLoopHeadsInPlace(f) && hasReachableCycle(f));
}

static Flag kActorReachDebugFn{"actor-reach-debug-fn", FlagTier::Debug, CacheImpact::RuntimeOnly, "",
    "restrict actor-reach-debug to the lines containing one of this comma list of substrings (a function, a module's 'name')"};

bool actorChargeTraceOn() {
    static const bool on = kActorReachDebug.asBool();
    return on;
}

void actorChargeTrace(const char* fmt, ...) {
    if (!actorChargeTraceOn()) return;
    static const std::string only = kActorReachDebugFn.asStr();
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (!only.empty() && !containsAnyListed(only, buf)) return;
    std::fprintf(stderr, "%s\n", buf);   // one call per line: lines from several threads stay whole
    std::fflush(stderr);                 // in the stream as it happens: nothing lost if the process dies
}

// ============================================================================
// GlobalVariable
// ============================================================================

GlobalVariable::GlobalVariable()
    : type(nullptr), offset(0), size(0), isConst(false), isThreadlocal(false), runtimeInit(false) {}

GlobalVariable::~GlobalVariable() = default;

GlobalVariable::GlobalVariable(GlobalVariable&&) noexcept = default;

GlobalVariable& GlobalVariable::operator=(GlobalVariable&&) noexcept = default;

// ============================================================================
// RodataSegment
// ============================================================================

size_t RodataSegment::getStringOffset(const char* str, size_t len) {
    size_t storageLen = len + 1;  // Include null terminator

    // A module's private image may have identical bytes until its
    // initializer patches them. Only fixed entries can back a literal.
    for (const auto& e : entries) {
        if (!e.mutableBytes && e.size == storageLen && e.offset + storageLen <= data.size()) {
            if (std::memcmp(data.data() + e.offset, str, len) == 0 &&
                data[e.offset + len] == '\0') {
                return e.offset;
            }
        }
    }

    return addBytes(str, len, true);
}

size_t RodataSegment::getDataOffset(const char* bytes, size_t len) {
    // Check for existing identical content
    for (const auto& e : entries) {
        if (!e.mutableBytes && e.size == len && e.offset + len <= data.size()) {
            if (std::memcmp(data.data() + e.offset, bytes, len) == 0) {
                return e.offset;
            }
        }
    }

    return addBytes(bytes, len, false);
}

const RodataEntry* RodataSegment::entryContaining(uint32_t offset) const {
    for (const auto& e : entries) {
        uint32_t start = static_cast<uint32_t>(e.offset);
        if (offset == start || (offset > start && offset - start < e.size)) return &e;
    }
    return nullptr;
}

bool RodataSegment::constantCStrLen(uint32_t offset, size_t& len) const {
    const RodataEntry* e = entryContaining(offset);
    if (!e || e->mutableBytes) return false;
    const size_t end = e->offset + e->size;
    if (end > data.size()) return false;
    for (size_t i = offset; i < end; ++i) {
        if (data[i] == '\0') { len = i - offset; return true; }
    }
    return false;
}

RodataSegment RodataSegment::fromSerialized(std::vector<char> bytes,
                                            const std::vector<std::pair<uint32_t, uint32_t>>& entries) {
    RodataSegment seg;
    seg.entries.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        RodataEntry re;
        re.name = ISymbol::intern(("ro_" + std::to_string(i)).c_str());
        re.offset = entries[i].first;
        re.size = entries[i].second;
        seg.entries.push_back(re);
    }
    seg.data = std::move(bytes);
    seg.totalSize = seg.data.size();
    return seg;
}

size_t RodataSegment::addBytes(const char* bytes, size_t len, bool nullTerminate) {
    size_t storageLen = nullTerminate ? len + 1 : len;

    // Align to 8 bytes for efficient access
    size_t align = std::min(storageLen, static_cast<size_t>(8));
    if (align > 0) {
        totalSize = (totalSize + align - 1) & ~(align - 1);
    }

    RodataEntry entry;
    entry.name = ISymbol::intern(("ro_" + std::to_string(entries.size())).c_str());
    entry.offset = totalSize;
    entry.size = storageLen;

    // Ensure data vector is large enough
    if (data.size() < totalSize + storageLen) {
        data.resize(totalSize + storageLen, 0);
    }
    std::memcpy(data.data() + totalSize, bytes, len);
    if (nullTerminate) {
        data[totalSize + len] = '\0';
    }

    totalSize += storageLen;
    entries.push_back(std::move(entry));
    if (kLazyIrDebug)
        fprintf(stderr, "[rod] seg=%p getDataOffset -> entry off=%zu size=%zu (nentries=%zu dsize=%zu)\n",
                (void*)this, entries.back().offset, storageLen, entries.size(), data.size());
    return entries.back().offset;
}

// ============================================================================
// GlobalDataSegment
// ============================================================================

const GlobalVariable* GlobalDataSegment::find(ISymbol name) const {
    for (const auto& gv : variables) {
        if (gv.name == name) return &gv;
    }
    return nullptr;
}

const GlobalVariable* GlobalDataSegment::containing(size_t offset) const {
    for (const auto& gv : variables)
        if (offset >= gv.offset && offset - gv.offset < gv.size) return &gv;
    return nullptr;
}

const GlobalVariable* globalAt(const CompileContext& ctx, ISymbol module, int64_t offset) {
    if (offset < 0) return nullptr;
    auto it = ctx.importedGlobals.find(module);
    const GlobalDataSegment& seg = it != ctx.importedGlobals.end() ? it->second : ctx.globals;
    return seg.containing(static_cast<size_t>(offset));
}

// Constructed once per compilation (Runtime or test harness). The global segment starts empty:
// there are no compiler-injected builtin globals (PLATFORM is a comptime define, not a runtime
// global). The dep-import boundary `depGlobalsEnd` is 8-aligned at the sites that record it
// (IRGen::finalizeGlobals, ModuleLoader store reconstruction) so served-body GLOBAL_ADDR rebasing
// `disp - depGlobalsEnd + globalsBase` preserves every own-global's alignment.
CompileContext::CompileContext() : callables(types) {}
CompileContext::~CompileContext() = default;   // here: importedInterfaces's unique_ptr sees ModuleInterface

void CompileContext::releaseCompileOnlyState() {
    importedInterfaces.clear();
    servedImages.clear();
    {
        std::lock_guard<std::mutex> lk(quoteBodiesMutex);
        quoteBodies.clear();
    }
    callables.releaseCompileOnlyAsts();
    types.releaseGenericTemplateAsts();
}

const ModuleInterface* CompileContext::importedInterface(ISymbol qualifier) const {
    auto it = importedInterfaces.find(qualifier);
    return it != importedInterfaces.end() ? it->second.get() : nullptr;
}

bool CompileContext::isStaticLibrary(ISymbol module) const {
    const ModuleInterface* iface = importedInterface(module);
    return iface && iface->staticLibrary;
}

std::optional<CompileContext::NamedConstant> CompileContext::namedConstantIn(ISymbol module, ISymbol name) const {
    if (auto mit = namedConstants.find(module); mit != namedConstants.end())
        if (auto it = mit->second.find(name); it != mit->second.end()) return it->second;
    if (const ModuleInterface* iface = importedInterface(module))
        for (const auto& g : iface->globals)
            if (g.name == name && g.hasConstValue) return NamedConstant{g.constValue, g.type};
    return std::nullopt;
}

// What `in(module)` finds in the one visible module where it finds something; empty for none,
// or for several (`ambiguous` then names them).
template <typename In>
static auto oneVisibleDefiner(const VisibleSet& visible, std::vector<ISymbol>* ambiguous, In in)
        -> decltype(in(std::declval<ISymbol>())) {
    decltype(in(std::declval<ISymbol>())) found{};
    std::vector<ISymbol> definers;
    for (ISymbol m : visible.modules) {
        if (auto c = in(m)) {
            found = c;
            definers.push_back(m);
        }
    }
    if (definers.size() == 1) return found;
    if (ambiguous && definers.size() > 1) *ambiguous = std::move(definers);
    return {};
}

std::optional<CompileContext::NamedConstant> CompileContext::resolveNamedConstant(
        ISymbol name, const VisibleSet& visible, std::vector<ISymbol>* ambiguous) const {
    return oneVisibleDefiner(visible, ambiguous, [&](ISymbol m) { return namedConstantIn(m, name); });
}

TypeInfo::ConstPointer CompileContext::concreteBuffer(TypeInfo::ConstPointer type) {
    if (!type || !type->isBuffer() || TypeRegistry::isUnsizedBuffer(type)) return nullptr;
    return type->unwrap();
}

TypeInfo::ConstPointer CompileContext::namedBufferIn(ISymbol module, ISymbol name) const {
    if (auto mit = namedBuffers.find(module); mit != namedBuffers.end())
        if (auto it = mit->second.find(name); it != mit->second.end()) return it->second;
    if (const ModuleInterface* iface = importedInterface(module))
        for (const auto& g : iface->globals)
            if (g.name == name && g.isConst) return concreteBuffer(g.type);
    return nullptr;
}

TypeInfo::ConstPointer CompileContext::resolveNamedBuffer(
        ISymbol name, const VisibleSet& visible, std::vector<ISymbol>* ambiguous) const {
    return oneVisibleDefiner(visible, ambiguous, [&](ISymbol m) { return namedBufferIn(m, name); });
}

const ModuleInterface* CompileContext::storeImportedInterface(
        ISymbol qualifier, std::unique_ptr<ModuleInterface> iface) {
    auto& slot = importedInterfaces[qualifier];
    slot = std::move(iface);
    return slot.get();
}

void CompileContext::setCompileUnit(ISymbol unit, std::vector<ISymbol> directImports) {
    if (compileUnitSet && unit != compileUnit)
        throw std::logic_error(std::string("setCompileUnit: context already compiles '") +
                               compileUnit.c_str() + "', not '" + unit.c_str() + "'");
    compileUnit = unit;
    compileUnitImports = std::move(directImports);
    compileUnitSet = true;
    visibleModuleSets.erase(unit);
    visibleModuleSets.erase(sym::NO_MODULE);   // the import-less unit a preamble saw
}

const CompileContext::ModuleSet& CompileContext::visibleModules(ISymbol unit) {
    if (auto it = visibleModuleSets.find(unit); it != visibleModuleSets.end()) return it->second;
    // A module's direct imports: the compile unit's own import declarations, or what an
    // imported module recorded it was compiled against.
    auto directImportsOf = [&](ISymbol m) -> std::vector<ISymbol> {
        // Before setCompileUnit the unit is NO_MODULE with no imports: an import
        // preamble's `#if` (or a throwaway scan context) can name only builtins.
        if (m == compileUnit) return compileUnitSet ? compileUnitImports : std::vector<ISymbol>{};
        if (m == sym::BUILTIN) return {};
        const ModuleInterface* iface = importedInterface(m);
        if (!iface)
            throw std::logic_error(std::string("visibleModules: no imported interface for '") +
                                   m.c_str() + "', so what it can see is unknown");
        std::vector<ISymbol> out;
        out.reserve(iface->dependencies.size());
        for (const auto& d : iface->dependencies) out.push_back(d.name);
        return out;
    };
    ModuleSet visible{unit, {unit, sym::BUILTIN}, {}};
    std::vector<ISymbol> work = directImportsOf(unit);
    while (!work.empty()) {
        ISymbol m = work.back();
        work.pop_back();
        if (!visible.modules.insert(m).second) continue;
        for (ISymbol d : directImportsOf(m)) work.push_back(d);
    }
    return visibleModuleSets.emplace(unit, std::move(visible)).first->second;
}

void CompileContext::addImportedGlobals(ISymbol module, GlobalDataSegment seg) {
    // Place a dep's OWN 0-based block into this consumer's buffer layout.
    // Whole-segment copy -- the dep's offsets stay module-local (a served body's disp matches them); only
    // the BASE is a consumer decision. Idempotent: a repeat import (transitive re-encounter) is a no-op so
    // the block is stored ONCE. The base is on a cache line, so the segment's internal alignment (up
    // to a line: startsOnCacheLine) survives placement.
    //
    // THE TOTAL IS KEPT ALIGNED TOO, because it is not just a size: every reader takes it as the OWN
    // block's base (interpreter, JIT, TLS). Left at the raw end of the last segment, a dependency whose
    // globals end on an odd byte puts the program's own `i64` globals on an odd address, and the
    // interpreter's atomic emulation refuses `LOCK XADD` on them.
    if (importedGlobals.count(module)) return;
    size_t base = roundUpToLine(importedTotalSize);
    importBase[module] = base;
    importedTotalSize = roundUpToLine(base + seg.totalSize);
    importedGlobals.emplace(module, std::move(seg));
}

void CompileContext::addImportedTls(ISymbol module, GlobalDataSegment seg) {
    // Same placement rule as addImportedGlobals above, against the per-thread
    // block instead of the globals buffer: whole-segment copy so the dep's
    // offsets stay module-local, consumer picks only the BASE, idempotent by
    // module, 8-aligned so the segment's internal alignment survives.
    if (importedTls.count(module)) return;
    size_t base = (importedTlsTotalSize + 7) & ~size_t(7);
    tlsBase[module] = base;
    // Aligned for the same reason as the globals total above: it is the own TLS block's base.
    importedTlsTotalSize = (base + seg.totalSize + 7) & ~size_t(7);
    importedTls.emplace(module, std::move(seg));
}

size_t GlobalDataSegment::addVariable(GlobalVariable gv) {
    // Use the type's alignment if available, otherwise default to size capped at 8
    size_t align = (gv.type && gv.type->alignment > 0)
        ? gv.type->alignment
        : std::min(gv.size, static_cast<size_t>(8));
    if (startsOnCacheLine(gv.type)) align = kCacheLineBytes;
    if (align > 0) {
        totalSize = (totalSize + align - 1) & ~(align - 1);
    }
    gv.offset = totalSize;
    totalSize += gv.size;

    // Keep initialData in sync with totalSize (zero-filled)
    if (initialData.size() < totalSize) {
        initialData.resize(totalSize, 0);
    }
    variables.push_back(std::move(gv));
    return variables.back().offset;
}

// ============================================================================
// IR
// ============================================================================

Function* IR::getFunction(ISymbol name) {
    // Name lookup is unsound across modules: two modules that define a same-named
    // type synthesize byte-identical glue/method names (`__dtor_Re`, ...). Return
    // the UNIQUE match or THROW -- never silently pick the first, which binds one
    // module's symbol to another's body (a miscompile). Callers that can hit a
    // homonym must resolve by funcId (getFunctionById). Safe for globally-unique
    // names (main, entry). This is a loud tripwire, not a silent footgun.
    callables.requireNotQuarantined("IR::getFunction");
    Function* found = nullptr;
    for (auto& f : functions) {
        if (f->name == name) {
            if (found)
                throw std::runtime_error(
                    std::string("IR::getFunction: ambiguous name '") + name.c_str() +
                    "' matches multiple functions (cross-module homonym) -- resolve by funcId");
            found = f.get();
        }
    }
    return found;
}

Function* IR::getFunctionById(uint32_t funcId) {
    callables.requireNotQuarantined("IR::getFunctionById");
    if (funcId == UINT32_MAX) return nullptr;
    for (auto& f : functions) {
        if (f->funcId == funcId) return f.get();
    }
    return nullptr;
}

void IR::releaseBodiesReadForFacts() {
    const auto released = std::stable_partition(
        functions.begin(), functions.end(),
        [](const std::unique_ptr<Function>& f) { return !f || !f->readForFacts; });
    for (auto it = released; it != functions.end(); ++it) {
        if (linkedFunction((*it)->callable) == it->get()) (*it)->callable->function = nullptr;
        bodiesReadForFacts.push_back(std::move(*it));
    }
    functions.erase(released, functions.end());
}

void IR::stampSpawnStackBudgets() {
    for (auto& fn : functions) {
        if (!fn || !fn->isActor()) continue;
        auto it = actorSpawnStackKB.find(fn->name);
        if (it == actorSpawnStackKB.end()) continue;
        if (it->second <= 0) fn->spawnedAtDefault = true;
        else if (fn->spawnStackKB <= 0 || it->second < fn->spawnStackKB) fn->spawnStackKB = it->second;
    }
}

int IR::spawnStackKBOf(const Function* actor, int defaultKb) const {
    int kb = 0;
    auto take = [&](int k) { if (k > 0 && (kb == 0 || k < kb)) kb = k; };
    take(actor->spawnStackKB);
    if (actor->spawnedAtDefault) take(defaultKb);
    auto it = actorSpawnStackKB.find(actor->name);
    if (it != actorSpawnStackKB.end()) take(it->second > 0 ? it->second : defaultKb);
    return kb > 0 ? kb : defaultKb;
}

void IR::mergeFrom(IR&& other) {
    for (auto& func : other.functions) {
        // Skip a TRUE duplicate (same funcId) only -- NOT a cross-module homonym
        // (same name, DIFFERENT funcId, e.g. re/regex_native both `__dtor_Re`),
        // which must both survive so dispatch-by-funcId reaches the right body.
        // Deduping by name here would drop one module's body and (with the
        // fail-loud getFunction) throw. Fall back to name only for unassigned ids.
        bool dup = (func->funcId != UINT32_MAX) ? (getFunctionById(func->funcId) != nullptr)
                                                : (getFunction(func->name) != nullptr);
        if (!dup) {
            functions.push_back(std::move(func));
        }
    }
    // Merge global strings
    for (auto& [key, value] : other.globalStrings) {
        if (globalStrings.find(key) == globalStrings.end()) {
            globalStrings[key] = value;
        }
    }

    // Per-spawn actor stack budgets take the MINIMUM across modules, not
    // first-wins: a spawn site in either module is a contract the body has to
    // fit inside, so the tightest one governs.
    for (auto& [actor, kb] : other.actorSpawnStackKB) {
        auto it = actorSpawnStackKB.find(actor);
        if (it == actorSpawnStackKB.end() || kb < it->second)
            actorSpawnStackKB[actor] = kb;
    }
}

// ============================================================================
// computeMaySuspendAttributes
// ============================================================================

std::vector<const CallableInfo*> functionPointerGlobalTargets(const IR& ir, const CallableRegistry& callables) {
    std::vector<const CallableInfo*> out;
    auto takeGlobals = [&](const std::vector<GlobalVariable>& vars) {
        for (const GlobalVariable& gv : vars)
            if (!gv.externInitName.empty() && gv.type && ir.types.isCallable(gv.type))
                if (const CallableInfo* ci = callables.resolveCallName(gv.externInitName)) out.push_back(ci);
    };
    takeGlobals(ir.globals.variables);
    for (const auto& [mod, seg] : ir.ctx.importedGlobals) takeGlobals(seg.variables);
    return out;
}

std::vector<const CallableInfo*> addressTakenCallables(const IR& ir, const CallableRegistry& callables) {
    std::vector<const CallableInfo*> out;
    FlatSet<const CallableInfo*> seen;
    auto take = [&](const CallableInfo* ci) {
        if (ci && seen.insert(ci).second) out.push_back(ci);
    };
    for (const auto& f : ir.functions) {
        if (!f) continue;
        const std::shared_ptr<const BodyCalls> calls = bodyCalls(*f, callables);
        for (const CallableInfo* ci : calls->addressed) take(ci);
    }
    for (const CallableInfo* ci : functionPointerGlobalTargets(ir, callables)) take(ci);
    return out;
}

// Each callee `f` calls directly: a CALL's target, and the destructor each of its drops will call
// (forEachDropImpliedCallee, as expandDropsToCalls resolves it), since a DROP becomes a call only
// inside the pipeline, after reachability and may-suspend are asked.
static void forEachDirectCallee(const Function& f, TypeRegistry& types,
                                const std::function<void(const CallableInfo*, bool viaDrop)>& visit) {
    for (const auto& blk : f.blocks)
        for (const auto& instr : blk->instructions)
            if (instr.op == OpRegistry::CALL && instr.callTarget()) visit(instr.callTarget(), false);
    forEachDropImpliedCallee(f, types, [&](const CallableInfo* d) { visit(d, true); });
}

// The call graph computeMaySuspendAttributes' actor-reachability and call-cycle phases walk.
struct ActorCallGraph {
    std::vector<Function*> fns{};
    FlatMap<const Function*, size_t> indexOf{};
    // An indirect call reaches every address-taken function -- or, from actor code
    // (FLAG_ACTOR_DISPATCH), the charging version each one's id maps to when it has one.
    std::vector<size_t> addressTaken{};
    std::vector<size_t> actorDispatched{};
    std::vector<std::vector<size_t>> callees{};
    std::vector<std::vector<size_t>> dropped{};   // the destructors each function's drops call
    std::vector<uint8_t> callsIndirect{};         // BodyCalls::indirect
    bool cycleChecks = false;

    void build(IR& ir, CallableRegistry& callables);
    template <typename Visit>
    void forEachCallee(size_t i, const Visit& visit) const;
    void markActorReachable();
    void markCallCycles();
};

void ActorCallGraph::build(IR& ir, CallableRegistry& callables) {
    // ------------------------------------------------------------------
    // Actor reachability
    // ------------------------------------------------------------------
    // Same call graph, OPPOSITE direction: may-suspend flows callee ->
    // caller, this flows caller -> callee. A function transitively called
    // from an actor entry must charge reductions in its loops, or an actor
    // that moves work into a helper stops being preemptable entirely.
    //
    // Done here rather than in IRGen for the same reason may-suspend is:
    // IRGen is per-function and runs before the call graph exists, while
    // this runs once on the linked program IR (after lazyImportFinalProgram,
    // so imported module bodies are present) and before any per-function
    // pass consumes the result. It comes FIRST because may-suspend reads it:
    // the charges it decides are suspend points.
    //
    // The call graph: a direct CALL's linked callee and, with actor-cycle-checks, for a
    // CALL_INDIRECT every address-taken function -- a FUNC_ADDR target (a closure takes its
    // target's address that way) or a function-pointer global's initializer. Conservative: an
    // indirect call may reach any of them.
    static const bool cycleChecksFlag = kActorCycleChecks.asBool();
    cycleChecks = cycleChecksFlag;
    for (auto& f : ir.functions)
        if (f) {
            indexOf[f.get()] = fns.size();
            fns.push_back(f.get());
        }
    auto indexOfCallable = [&](const CallableInfo* ci) -> size_t {
        Function* t = ci ? linkedFunction(ci) : nullptr;
        auto it = t ? indexOf.find(t) : indexOf.end();
        return it == indexOf.end() ? SIZE_MAX : it->second;
    };
    for (const CallableInfo* ci : addressTakenCallables(ir, callables)) {
        const size_t plain = indexOfCallable(ci);
        if (plain == SIZE_MAX) continue;
        addressTaken.push_back(plain);
        const size_t charging = indexOfCallable(ci->actorCharging);
        actorDispatched.push_back(charging == SIZE_MAX ? plain : charging);
    }
    callees.assign(fns.size(), {});
    dropped.assign(fns.size(), {});
    callsIndirect.assign(fns.size(), 0);
    for (size_t i = 0; i < fns.size(); ++i) {
        const std::shared_ptr<const BodyCalls> calls = bodyCalls(*fns[i], callables);
        auto addTo = [&](std::vector<size_t>& edges, const CallableInfo* ci) {
            const size_t c = indexOfCallable(ci);
            if (c != SIZE_MAX) edges.push_back(c);
        };
        for (const CallableInfo* ci : calls->calls) addTo(callees[i], ci);
        forEachDropImpliedCallee(*fns[i], ir.types, [&](const CallableInfo* d) { addTo(dropped[i], d); });
        callsIndirect[i] = calls->indirect;
        // A coroutine created here runs its body on the creator's behalf: from actor code,
        // on the actor's worker, as actor code (preemptible, killable).
        for (const CallableInfo* ci : calls->addressed)
            if (const Function* body = linkedFunction(ci); body && body->isCoroutine()) addTo(callees[i], ci);
    }
}

template <typename Visit>
void ActorCallGraph::forEachCallee(size_t i, const Visit& visit) const {
    for (size_t c : callees[i]) visit(c, "call");
    for (size_t c : dropped[i]) visit(c, "drop");
    if (!cycleChecks) return;
    if (callsIndirect[i] & BodyCalls::kPlainDispatch)
        for (size_t c : addressTaken) visit(c, "indirect");
    if (callsIndirect[i] & BodyCalls::kActorDispatch)
        for (size_t c : actorDispatched) visit(c, "actor-dispatch");
}

void ActorCallGraph::markActorReachable() {
    // Seeded from the actors and from whatever arrives already reachable: a charging build's
    // clones (actor_charging.h) are actor code with no actor in their compile.
    std::vector<size_t> work;
    for (size_t i = 0; i < fns.size(); ++i)
        if (fns[i]->isActorCode()) {
            actorChargeTrace("[ACTOR-REACH] seed fn=%s@%p why=%s", fns[i]->name.c_str(), (void*)fns[i],
                       fns[i]->isActor() ? "actor" : "arrived-reachable");
            fns[i]->set(Function::ActorFact::Reachable, true);
            work.push_back(i);
        }
    while (!work.empty()) {
        const size_t i = work.back();
        work.pop_back();
        forEachCallee(i, [&](size_t c, const char* how) {
            if (fns[c]->actorReachable()) return;
            actorChargeTrace("[ACTOR-REACH] reach fn=%s@%p from=%s@%p via=%s", fns[c]->name.c_str(),
                       (void*)fns[c], fns[i]->name.c_str(), (void*)fns[i], how);
            fns[c]->set(Function::ActorFact::Reachable, true);
            work.push_back(c);
        });
    }
}

void ActorCallGraph::markCallCycles() {
    // A reachable function on a cycle of that graph -- recursion, direct or through a pointer --
    // can run unboundedly without a loop, so it charges at entry.
    // Tarjan's SCCs over the reachable functions, iterative: a deep call chain must not recurse.
    constexpr size_t kUnvisited = SIZE_MAX;
    std::vector<size_t> order(fns.size(), kUnvisited), low(fns.size(), 0);
    std::vector<char> onStack(fns.size(), 0);
    std::vector<size_t> sccStack;
    size_t nextOrder = 0;
    struct Frame {
        size_t v;
        std::vector<size_t> succ;
        size_t at;
    };
    std::vector<Frame> dfs;
    auto enter = [&](size_t v) {
        order[v] = low[v] = nextOrder++;
        sccStack.push_back(v);
        onStack[v] = 1;
        Frame fr{v, {}, 0};
        forEachCallee(v, [&](size_t c, const char*) { fr.succ.push_back(c); });
        dfs.push_back(std::move(fr));
    };
    for (size_t root = 0; root < fns.size(); ++root) {
        if (!fns[root]->actorReachable() || order[root] != kUnvisited) continue;
        enter(root);
        while (!dfs.empty()) {
            Frame& fr = dfs.back();
            if (fr.at < fr.succ.size()) {
                const size_t w = fr.succ[fr.at++];
                if (order[w] == kUnvisited) enter(w);
                else if (onStack[w]) low[fr.v] = (std::min)(low[fr.v], order[w]);
                continue;
            }
            const size_t v = fr.v;
            const bool selfEdge = std::find(fr.succ.begin(), fr.succ.end(), v) != fr.succ.end();
            dfs.pop_back();
            if (!dfs.empty()) low[dfs.back().v] = (std::min)(low[dfs.back().v], low[v]);
            if (low[v] != order[v]) continue;
            std::vector<size_t> scc;
            size_t w;
            do {
                w = sccStack.back();
                sccStack.pop_back();
                onStack[w] = 0;
                scc.push_back(w);
            } while (w != v);
            if (scc.size() > 1 || selfEdge)
                for (size_t s : scc) {
                    actorChargeTrace("[ACTOR-CYCLE] fn=%s@%p scc=%zu selfEdge=%d", fns[s]->name.c_str(),
                               (void*)fns[s], scc.size(), (int)selfEdge);
                    fns[s]->set(Function::ActorFact::OnCallCycle, true);
                }
        }
    }
}

BuiltinSuspend builtinSuspendKind(const CallableInfo* c, const CallableRegistry& callables) {
    if (!c) return BuiltinSuspend::None;
    const auto& b = callables.builtins();
    // Yielders that suspend regardless of caller context.
    if (c == b.actor_receive || c == b.actor_receive_tmo || c == b.check_preempt) return BuiltinSuspend::Always;
    // I/O intrinsics that suspend only when the actor runtime intercepts them -- i.e. when the
    // caller is (transitively) in an actor context.
    if (c == b.accept || c == b.connect || c == b.io_read || c == b.io_read_tmo || c == b.io_write)
        return BuiltinSuspend::InActorOnly;
    // The other parks an actor takes (on a plain thread they block it): a timer, another actor's
    // end, a readiness wait, a select.
    if (c == b.actor_sleep || c == b.actor_wait || c == b.io_park_wait || c == b.actor_select_read)
        return BuiltinSuspend::InActorOnly;
    // Resuming a coroutine runs its body, which in actor code can park or be preempted (its I/O is
    // intercepted, its loops charge): the actor switches out inside the resume.
    if (c == b.coro_resume || c == b.coro_resume_marked) return BuiltinSuspend::InActorOnly;
    return BuiltinSuspend::None;
}

const Function* coroutineBodyAddressed(const Instruction& instr) {
    if (instr.op != OpRegistry::FUNC_ADDR || !instr.callTarget()) return nullptr;
    const Function* f = linkedFunction(instr.callTarget());
    return f && f->isCoroutine() ? f : nullptr;
}

// The suspend points `f`'s own instructions hold, with no callee's answer: a yield, a preempt
// check (a CALL, or the PREEMPT_CHECK op it became under actor-inline-charge), a yielding builtin,
// or a static library's function, whose own compile's facts came with it (no body here).
static void directSuspendPoints(const Function& f, const CallableRegistry& callables, bool& may,
                                bool& inActor) {
    auto note = [&](bool always, const char* why, const char* what) {
        if ((always && may) || (!always && inActor)) return;
        actorChargeTrace("[ACTOR-SUSPEND] fn=%s@%p why=%s %s%s", f.name.c_str(), (void*)&f, why, what,
                         always ? "" : " (inActor only)");
        if (always) may = true;
        inActor = true;
    };
    for (const auto& blk : f.blocks) {
        if (!blk) continue;
        for (const auto& instr : blk->instructions) {
            if (instr.op == OpRegistry::CORO_YIELD) note(true, "coro-yield", "");
            else if (instr.op == OpRegistry::PREEMPT_CHECK) note(true, "preempt-check-op", "");
            if (instr.op != OpRegistry::CALL || !instr.callTarget()) continue;
            const char* name = instr.callTarget()->mangledName.c_str();
            switch (builtinSuspendKind(instr.callTarget(), callables)) {
            case BuiltinSuspend::Always:      note(true, "calls-yielder", name); break;
            case BuiltinSuspend::InActorOnly: note(false, "calls-actor-io", name); break;
            case BuiltinSuspend::None:        break;
            default: throw std::logic_error("directSuspendPoints: unhandled BuiltinSuspend");
            }
            if (instr.callTarget()->inStaticLibrary) {
                if (instr.callTarget()->libraryMaySuspend) note(true, "static-library", name);
                else if (instr.callTarget()->libraryMaySuspendInActor) note(false, "static-library", name);
            }
        }
    }
}

void markDirectSuspenders(IR& ir, CallableRegistry& callables) {
    auto& b = callables.builtins();

    // Initial pass -- direct callers of yielding builtins (and CORO_YIELD).
    for (auto& f : ir.functions) {
        if (!f) continue;
        // A pipelined body answers as its pipeline left it -- its builder's answer for a served
        // one -- never by reading it again here, where its callees' answers are this compile's.
        if (f->isPipelined()) {
            if (!f->hasPipelinedSuspendFacts())
                throw std::logic_error(std::string("computeMaySuspendAttributes: '") + f->name.c_str() +
                                       "' is pipelined and holds no pipelined suspend facts");
            f->set(Function::ActorFact::MaySuspend, f->has(Function::ActorFact::PipelinedMaySuspend));
            f->set(Function::ActorFact::MaySuspendInActor,
                   f->has(Function::ActorFact::PipelinedMaySuspendInActor));
            continue;
        }
        if (actorChargeTraceOn() && (f->actorReachable() || f->onCallCycle()))
            actorChargeTrace("[ACTOR-PREDICT] fn=%s@%p pipelined=%d imported=%d loopHeads=%d cycle=%d "
                       "entry=%d -> %s", f->name.c_str(), (void*)f.get(), (int)f->isPipelined(),
                       (int)f->imported, (int)chargesLoopHeadsInPlace(*f), (int)hasReachableCycle(*f),
                       (int)chargesEntryInPlace(*f),
                       !b.check_preempt                  ? "not-asked (no __check_preempt)"
                       : f->isPipelined()                ? "not-asked (pipelined: read its instructions)"
                       : reductionCostWouldCharge(*f)    ? "charge"
                                                         : "no-charge");
        // Ssa::ReductionCost (or, under the legacy allocator, drop elaboration) inserts a
        // __check_preempt into this body inside its own pipeline, after its callers' drop
        // elaboration has asked. It is a suspend point now. A body that arrived pipelined is not
        // pipelined again: its own instructions say whether it charges.
        if (b.check_preempt && reductionCostWouldCharge(*f)) {
            actorChargeTrace("[ACTOR-SUSPEND] fn=%s@%p why=predicted-charge", f->name.c_str(), (void*)f.get());
            f->set(Function::ActorFact::PredictedCharge, true);
            f->set(Function::ActorFact::MaySuspend, true);
            f->set(Function::ActorFact::MaySuspendInActor, true);
            continue;
        }
        bool may = f->maySuspend(), inActor = f->maySuspendInActor();
        directSuspendPoints(*f, callables, may, inActor);
        f->set(Function::ActorFact::MaySuspend, may);
        f->set(Function::ActorFact::MaySuspendInActor, inActor);
    }
}

void propagateMaySuspend(IR& ir) {
    // Fixed-point propagation. F inherits a callee's flag if it CALLs
    // a Phorm function with that flag set. Iterate until no changes.
    // The kind == FUNCTION guard is critical — CallableInfo's impl
    // pointer is a union, so reading `.function` on an EXTERN /
    // INTRINSIC / NATIVE / GENERIC callable returns whatever happens
    // to live in that union slot (the externFunc / intrinsicHandler /
    // etc.), which we'd then dereference as a Function* and crash.
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto& f : ir.functions) {
            // A pipelined body's answer is its pipeline's (markDirectSuspenders), not this compile's.
            if (!f || f->isPipelined()) continue;
            if (f->maySuspend() && f->maySuspendInActor()) continue;
            forEachDirectCallee(*f, ir.types, [&](const CallableInfo* ci, bool viaDrop) {
                if (f->maySuspend() && f->maySuspendInActor()) return;
                const char* how = viaDrop ? "dropped" : "callee";
                if (opaqueChargingCallee(ci)) {
                    actorChargeTrace("[ACTOR-SUSPEND] fn=%s@%p why=opaque-charging %s %s", f->name.c_str(),
                                     (void*)f.get(), how, ci->mangledName.c_str());
                    f->set(Function::ActorFact::MaySuspend, true);
                    f->set(Function::ActorFact::MaySuspendInActor, true);
                    changed = true;
                    return;
                }
                Function* callee = linkedFunction(ci);
                if (!callee) return;
                if (callee->maySuspend() && !f->maySuspend()) {
                    actorChargeTrace("[ACTOR-SUSPEND] fn=%s@%p why=%s %s@%p", f->name.c_str(), (void*)f.get(), how,
                                     callee->name.c_str(), (void*)callee);
                    f->set(Function::ActorFact::MaySuspend, true);
                    f->set(Function::ActorFact::MaySuspendInActor, true);
                    changed = true;
                } else if (callee->maySuspendInActor() && !f->maySuspendInActor()) {
                    actorChargeTrace("[ACTOR-SUSPEND] fn=%s@%p why=%s %s@%p (inActor only)", f->name.c_str(),
                                     (void*)f.get(), how, callee->name.c_str(), (void*)callee);
                    f->set(Function::ActorFact::MaySuspendInActor, true);
                    changed = true;
                }
            });
        }
    }
}

void dumpActorReach(IR& ir) {
    for (auto& f : ir.functions) {
        if (!f) continue;
        actorChargeTrace("[ACTOR-REACH] ir=%p fn=%s@%p isActor=%d facts=0x%03x pipelined=%d imported=%d",
                         (void*)&ir, f->name.c_str(), (void*)f.get(), (int)f->isActor(), (unsigned)f->actorFacts,
                         (int)f->isPipelined(), (int)f->imported);
    }
}

bool calleeMaySuspend(const Function& caller, const Function& callee, bool inActor) {
    const bool outsideCycle = std::find(caller.sccExternalCallees.begin(), caller.sccExternalCallees.end(),
                                        &callee) != caller.sccExternalCallees.end();
    if (outsideCycle && !callee.hasPipelinedSuspendFacts())
        throw std::logic_error(std::string("calleeMaySuspend: '") + caller.name.c_str() + "' asks about '" +
                               callee.name.c_str() + "', outside its call cycle, before that callee was "
                               "pipelined (the drive pipelines it first)");
    if (outsideCycle)
        return callee.has(inActor ? Function::ActorFact::PipelinedMaySuspendInActor
                                  : Function::ActorFact::PipelinedMaySuspend);
    return inActor ? callee.maySuspendInActor() : callee.maySuspend();
}

void finishSuspendFacts(Function& f, const CallableRegistry& callables) {
    bool may = false, inActor = false;
    directSuspendPoints(f, callables, may, inActor);
    for (const auto& blk : f.blocks) {
        if (!blk) continue;
        for (const auto& instr : blk->instructions) {
            if (may) break;
            if ((instr.op != OpRegistry::CALL && instr.op != OpRegistry::TAIL_JMP) || !instr.callTarget()) continue;
            if (opaqueChargingCallee(instr.callTarget())) { may = inActor = true; continue; }
            const Function* callee = linkedFunction(instr.callTarget());
            if (!callee || callee == &f) continue;
            if (calleeMaySuspend(f, *callee, false)) may = inActor = true;
            else if (calleeMaySuspend(f, *callee, true)) inActor = true;
        }
    }
    f.set(Function::ActorFact::PipelinedHere, true);
    f.set(Function::ActorFact::PipelinedMaySuspend, may);
    f.set(Function::ActorFact::PipelinedMaySuspendInActor, inActor);
    // Inert for actors: its charging version could hold nothing this body lacks. A callee outside
    // f's call cycle is pipelined before it (the ordered flood), so its own verdict is final; one
    // inside it makes f cyclic. A Phorm callee whose body is neither here nor in an
    // image this compile imports is unknown, so not inert.
    const bool cycle = hasReachableCycle(f);
    bool inert = !may && !inActor && !f.callSccCyclic && !cycle;
    const char* why = may || inActor ? "suspends" : f.callSccCyclic ? "call-cycle" : cycle ? "back-edge" : "";
    std::string whyCallee;
    for (const auto& blk : f.blocks) {
        if (!blk || !inert) continue;
        for (const auto& instr : blk->instructions) {
            if (instr.op == OpRegistry::CALL_INDIRECT) { inert = false; why = "indirect-call"; break; }
            // Its coroutine's body runs as its caller's code, and is reached by address, not by a
            // call the drive orders before f: never inert, so actor code calls the version whose
            // coroutine is the charging body.
            if (coroutineBodyAddressed(instr)) { inert = false; why = "creates-coroutine"; break; }
            if ((instr.op != OpRegistry::CALL && instr.op != OpRegistry::TAIL_JMP) || !instr.callTarget()) continue;
            if (instr.callTarget()->kind != CallableInfo::ImplKind::FUNCTION) continue;   // extern / intrinsic / native
            const CallableInfo* t = instr.callTarget();
            const Function* callee = linkedFunction(t);
            // A plain function a call was moved to from its inert charging version
            // (retargetInertChargingCalls) has that version's verdict: the version is the callee
            // the drive pipelined before f, so its verdict is final, where the plain body's -- if
            // there is one here at all (a charging build renames them away) -- is another job's,
            // set or not by thread timing. Otherwise the callee's own body decides, or for one with
            // no body here the image that holds it: a specialization's verdict must be the same
            // whichever module builds it, one that has the callee's body or one that has only an
            // import's. Never the callable's `inertForActors`: another job's pipeline sets that too.
            bool calleeInert = false;
            bool fromVersion = false;
            if (!isChargingName(t->mangledName)) {
                const CallableInfo* version = callables.get(chargingMangledName(t->mangledName), t->module);
                const Function* vb = version ? linkedFunction(version) : nullptr;
                fromVersion = vb && std::find(f.sccExternalCallees.begin(), f.sccExternalCallees.end(), vb) !=
                                        f.sccExternalCallees.end() &&
                              vb->has(Function::ActorFact::InertForActors);
                calleeInert = fromVersion;
            }
            if (!fromVersion)
                calleeInert = callee ? callee->has(Function::ActorFact::InertForActors) : t->inertInImage;
            if (callee == &f || !calleeInert) {
                inert = false;
                why = callee == &f ? "self-call" : !callee ? "callee-without-body" : "callee-not-inert";
                whyCallee = t->mangledName.c_str();
                break;
            }
        }
    }
    f.set(Function::ActorFact::InertForActors, inert);
    actorChargeTrace("[ACTOR-INERT] fn=%s@%p inert=%d why=%s %s blocks=%zu", f.name.c_str(), (void*)&f, (int)inert,
                     inert ? "-" : why, whyCallee.c_str(), f.blocks.size());
    // On the callable too, where a compile that has only the interface reads it
    // (FN_INERT_FOR_ACTORS), as purity is.
    if (f.callable) f.callable->inertForActors = inert;
    actorChargeTrace("[ACTOR-FINAL] fn=%s@%p may=%d inActor=%d marking=%d/%d cyclic=%d", f.name.c_str(), (void*)&f,
                     (int)may, (int)inActor, (int)f.maySuspend(), (int)f.maySuspendInActor(), (int)f.callSccCyclic);
    // A caller inside f's cycle read the marking, perhaps before this pipeline ran: where the body
    // suspends and the marking said not, that caller left the suspend point unguarded.
    static const bool verify = kVerify.asBool();
    if (verify && f.callSccCyclic && ((may && !f.maySuspend()) || (inActor && !f.maySuspendInActor())))
        throw std::runtime_error(std::string("finishSuspendFacts: '") + f.name.c_str() + "' may suspend as "
            "pipelined, and its marking, which a caller in its call cycle reads, said it does not");
}

void computeMaySuspendAttributes(IR& ir, CallableRegistry& callables) {
    actorChargeTrace("[ACTOR-FACTS] derive ir=%p fns=%zu", (void*)&ir, ir.functions.size());
    ActorCallGraph graph;
    {
        PROFILE("Actor::callGraph");
        graph.build(ir, callables);
    }
    {
        PROFILE("Actor::reachAndCycles");
        graph.markActorReachable();
        if (graph.cycleChecks) graph.markCallCycles();
    }
    {
        PROFILE("Actor::maySuspend");
        markDirectSuspenders(ir, callables);
        propagateMaySuspend(ir);
    }

    // No stripping here. IRGen emits checks in actor bodies ONLY, and
    // Ssa::ReductionCost INSERTS them into actor-reachable callees once this
    // marking is available.
    //
    // Emitting at every loop head and stripping here would be wrong: a test
    // harness that drives the pipeline directly (runPipeline / buildCFGForMain)
    // never reaches this pass, so it would analyse IR carrying instrumentation a
    // real compile removes. Inserting late touches nothing such a harness compiles.
    if (kActorReachDebug) dumpActorReach(ir);
}
