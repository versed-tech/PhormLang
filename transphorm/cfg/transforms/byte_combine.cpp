#include <transphorm/cfg/transforms/byte_combine.h>

#include <inphorm/vreg_map.h>

#include <transphorm/ir_access.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>      // OpRegistry::NOP, renderInstr
#include <transphorm/phorm_flags.h>      // kCombineBytePermutations, kMergeByteStores

#include <transphorm/cfg/analyses/memory_ssa.h> // MemorySSAAnalysis: which memory state each access reads
#include <transphorm/cfg/analysis.h>            // AnalysisManager
#include <transphorm/cfg/cfg_debug.h>           // CFG_DEBUG_PRINT
#include <transphorm/cfg/vreg_minter.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// Where one byte of a value comes from: known zero, not known, or byte `index` of the provider.
enum class SlotKind : uint8_t { Zero, Unknown, From };

struct ByteSlot {
    SlotKind kind = SlotKind::Zero;
    uint8_t index = 0;
    bool operator==(const ByteSlot&) const = default;
};

static ByteSlot fromByte(int k) { return ByteSlot{SlotKind::From, static_cast<uint8_t>(k)}; }
static constexpr ByteSlot kUnknownSlot{SlotKind::Unknown, 0};

// A value as eight byte slots (slot i is byte i of the register) over one provider: a register,
// or bytes at consecutive addresses off one base, all read in one memory state.
struct ByteProvenance {
    std::array<ByteSlot, 8> slots{};
    bool inMemory = false;
    VReg reg = NO_REG;                      // register provider
    InstrAccess::AddrOrigin base;           // memory: the lowest byte's canonical address
    int span = 0;                           // memory: bytes covered from `base`
    Instruction leafLoad;                   // memory: the lowest-addressed leaf load
    const MemoryAccess* state = nullptr;    // memory: the state every leaf load reads
    int leaves = 0;                         // loads and register leaves combined
};

static void zeroFrom(ByteProvenance& p, int width) {
    for (int i = width; i < 8; ++i) p.slots[i] = ByteSlot{};
}

static ByteProvenance registerIdentity(VReg r) {
    ByteProvenance p;
    for (int i = 0; i < 8; ++i) p.slots[i] = fromByte(i);
    p.reg = r;
    p.leaves = 1;
    return p;
}

// Two canonical addresses that differ at most in their byte offset.
static bool sameAddressBase(const InstrAccess::AddrOrigin& x, const InstrAccess::AddrOrigin& y) {
    return x.base == y.base && x.index == y.index && x.scale == y.scale && x.frameSlot == y.frameSlot;
}

// The walk's depth for a value of `bytes` bytes: room for every byte plus the conversions
// around them.
static int walkBudget(int bytes) { return 2 * bytes + 8; }

// A shift or rotate by a whole number of bytes within `width` bytes moves the slots.
static bool shiftSlots(ByteProvenance& p, Op op, int width, int64_t bits) {
    if (bits < 0 || bits >= 8 * width || bits % 8 != 0) return false;
    const int by = static_cast<int>(bits / 8);
    zeroFrom(p, width);
    const std::array<ByteSlot, 8> before = p.slots;
    const bool topSet = before[width - 1].kind != SlotKind::Zero;
    for (int i = 0; i < width; ++i) {
        switch (op) {
            case Op::SHL_RI: p.slots[i] = i >= by ? before[i - by] : ByteSlot{}; break;
            case Op::SHR_RI: p.slots[i] = i + by < width ? before[i + by] : ByteSlot{}; break;
            case Op::SAR_RI:
                p.slots[i] = i + by < width ? before[i + by] : topSet ? kUnknownSlot : ByteSlot{};
                break;
            case Op::ROL_RI: p.slots[i] = before[(i - by + width) % width]; break;
            case Op::ROR_RI: p.slots[i] = before[(i + by) % width]; break;
            default: throw std::logic_error("byte_combine shiftSlots: not a shift or rotate");
        }
    }
    return true;
}

// OR / XOR / ADD of two values over the same provider, slot by slot.
static bool combineSlots(Op op, ByteProvenance a, ByteProvenance b, ByteProvenance& out) {
    if (op != Op::OR_RR && op != Op::XOR_RR && op != Op::ADD_RR)
        throw std::logic_error("byte_combine combineSlots: not or / xor / add");
    if (a.inMemory != b.inMemory) return false;
    ByteProvenance r;
    if (!a.inMemory) {
        if (a.reg != b.reg) return false;
        r = a;
    } else {
        if (!sameAddressBase(a.base, b.base) || a.state != b.state) return false;
        ByteProvenance& low = a.base.byteOffset < b.base.byteOffset ? a : b;
        ByteProvenance& high = &low == &a ? b : a;
        const int64_t gap = high.base.byteOffset - low.base.byteOffset;
        const int64_t span = std::max(low.base.byteOffset + low.span, high.base.byteOffset + high.span) -
                             low.base.byteOffset;
        if (span > 8) return false;
        // The higher value's slots count from ITS address; re-count them from the lower one's
        // (little-endian: a higher address is a higher byte).
        for (ByteSlot& s : high.slots)
            if (s.kind == SlotKind::From) s.index = static_cast<uint8_t>(s.index + gap);
        r = low;
        r.span = static_cast<int>(span);
    }
    for (int i = 0; i < 8; ++i) {
        const ByteSlot x = a.slots[i], y = b.slots[i];
        if (x.kind == SlotKind::Zero) { r.slots[i] = y; continue; }
        if (y.kind == SlotKind::Zero) { r.slots[i] = x; continue; }
        if (op == Op::ADD_RR) return false;                                     // could carry
        if (op == Op::OR_RR && x == y) { r.slots[i] = x; continue; }
        if (op == Op::XOR_RR && x == y && x.kind == SlotKind::From) { r.slots[i] = ByteSlot{}; continue; }
        r.slots[i] = kUnknownSlot;
    }
    r.leaves = a.leaves + b.leaves;
    out = r;
    return true;
}

using DefSiteMap = VRegMap<std::pair<CFGBlock*, size_t>>;

// Describes values by walking their defs. What it reads the function through is built at the
// first question that needs it: most functions hold nothing worth asking about.
struct ProvenanceWalker {
    CFG& cfg;
    AnalysisManager& am;
    const Function& fn;
    std::shared_ptr<const MemorySSAResult> memory;   // null until mssa() is asked
    DefSiteMap defSite;                              // empty until sites() is asked
    std::vector<VReg> passed;       // the defs a successful description walked through

    ProvenanceWalker(CFG& c, AnalysisManager& a) : cfg(c), am(a), fn(*c.function) {}

    const MemorySSAResult& mssa();
    const DefSiteMap& sites();
    // The caller edited the function: everything read from it so far is stale.
    void edited();

    const Instruction* def(VReg v);
    VReg copyOrigin(VReg v) {
        return InstrAccess::traceSsaCopyOrigin(fn, v, [&](VReg r) { return def(r); });
    }
    InstrAccess::AddrOrigin addressOf(const Instruction& in) {
        return InstrAccess::traceAddrOrigin(in, [&](VReg r) { return def(r); });
    }

    bool describe(VReg v, ByteProvenance& p, int budget);
    bool describeLoad(VReg v, const Instruction& d, ByteProvenance& p);
};

const MemorySSAResult& ProvenanceWalker::mssa() {
    if (!memory) memory = am.getResult<MemorySSAAnalysis>(cfg);
    return *memory;
}

const DefSiteMap& ProvenanceWalker::sites() {
    if (!defSite.empty()) return defSite;
    for (auto& b : cfg.blocks) {
        if (!b->reachable || !b->irBlock) continue;
        auto& ins = b->irBlock->instructions;
        for (size_t i = 0; i < ins.size(); ++i) {
            const VReg d = InstrAccess::getDef(ins[i]);
            if (d != NO_REG) defSite[d] = {b.get(), i};
        }
    }
    return defSite;
}

void ProvenanceWalker::edited() {
    am.invalidate(ChangeKind::Instrs);
    memory.reset();
    defSite.clear();
}

const Instruction* ProvenanceWalker::def(VReg v) {
    const DefSiteMap& all = sites();
    auto it = all.find(v);
    return it == all.end() ? nullptr : &it->second.first->irBlock->instructions[it->second.second];
}

static bool isLeafLoad(const Instruction& d) {
    const int s = d.operandBytes();
    return (d.op == Op::MOVX_RM && (s == 1 || s == 2 || s == 4)) || (d.op == Op::MOV_RM && (s == 4 || s == 8));
}

static bool isOneOperandStep(const Instruction& d) {
    switch (d.op) {
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI: case Op::ROL_RI: case Op::ROR_RI:
        case Op::AND_RI: case Op::MOVX_RR: case Op::BSWAP_R:
            return true;
        case Op::MOV_RR:
            return d.operandBytes() == 4;
        default:
            return false;
    }
}

// A leaf load through a register address, a MemorySSA use, not of a frame slot.
bool ProvenanceWalker::describeLoad(VReg v, const Instruction& d, ByteProvenance& p) {
    const MemOperand mo = memOperand(d);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    if (!ra || ra->seg != 0) return false;
    const InstrAccess::AddrOrigin at = addressOf(d);
    if (at.frameSlot != -1) return false;
    const auto& site = sites().at(v);
    const MemoryAccess* acc = mssa().accessFor(site.first, static_cast<int>(site.second));
    if (!acc || acc->kind != MemoryAccessKind::Use || !acc->definingAccess) return false;
    const int s = d.operandBytes();
    const bool signFill = d.op == Op::MOVX_RM && d.hasFlag(FLAG_SIGNED);
    p = ByteProvenance();
    for (int i = 0; i < 8; ++i) p.slots[i] = i < s ? fromByte(i) : signFill ? kUnknownSlot : ByteSlot{};
    p.inMemory = true;
    p.base = at;
    p.span = s;
    p.leafLoad = d;
    p.state = acc->definingAccess;
    p.leaves = 1;
    return true;
}

// One-operand step on `p`, the description of the step's operand.
static bool applyStep(const Instruction& d, ByteProvenance& p) {
    const int width = d.operandBytes();
    switch (d.op) {
        case Op::SHL_RI: case Op::SHR_RI: case Op::SAR_RI: case Op::ROL_RI: case Op::ROR_RI:
            return shiftSlots(p, d.op, width, d.imm);
        case Op::AND_RI:
            for (int i = 0; i < width; ++i) {
                const uint64_t byte = (static_cast<uint64_t>(d.imm) >> (8 * i)) & 0xFF;
                if (byte != 0 && byte != 0xFF) return false;            // not whole bytes
                if (byte == 0) p.slots[i] = ByteSlot{};
            }
            zeroFrom(p, width);
            return true;
        case Op::MOVX_RR: {
            const int from = d.extendSourceBytes();
            const bool unknownAbove = d.hasFlag(FLAG_SIGNED) && p.slots[from - 1].kind != SlotKind::Zero;
            zeroFrom(p, from);
            if (unknownAbove)
                for (int i = from; i < 8; ++i) p.slots[i] = kUnknownSlot;
            return true;
        }
        case Op::MOV_RR:                                                // 32-bit: zero-extends
            zeroFrom(p, 4);
            return true;
        case Op::BSWAP_R:
            if (width != 4 && width != 8) return false;
            std::reverse(p.slots.begin(), p.slots.begin() + width);
            zeroFrom(p, width);
            return true;
        default:
            throw std::logic_error("byte_combine applyStep: not a one-operand step");
    }
}

// The description of `v`, or false when its def is not something this follows (a one-operand
// step then takes its operand as a register provider; two operands must both be described).
bool ProvenanceWalker::describe(VReg v, ByteProvenance& p, int budget) {
    if (budget <= 0) return false;
    const Instruction* d = def(v);
    if (!d) return false;

    if (isLeafLoad(*d)) {
        if (!describeLoad(v, *d, p)) return false;
        passed.push_back(v);
        return true;
    }

    // A full-width value copy is transparent, including the byte widen after a zero-extending
    // load that ElimRedundantExt turns into a COPY (sha1's bswap needs it). A GPR COPY is one
    // 64-bit value whatever the classes of its two names; valueCopySource refuses a class
    // change for the colourer, which cannot give the two one register, but the bytes agree.
    const VReg src = d->op == Op::COPY && !d->isRdFP() && d->rs2 == NO_REG
                         ? d->rs1 : InstrAccess::valueCopySource(fn, *d);
    if (src != NO_REG) {
        if (!describe(src, p, budget - 1)) return false;
        passed.push_back(v);
        return true;
    }

    if (isOneOperandStep(*d)) {
        if (d->rs1 == NO_REG) return false;
        if (!describe(d->rs1, p, budget - 1)) p = registerIdentity(copyOrigin(d->rs1));
        if (!applyStep(*d, p)) return false;
        passed.push_back(v);
        return true;
    }

    if (d->op == Op::OR_RR || d->op == Op::XOR_RR || d->op == Op::ADD_RR) {
        if (d->rs1 == NO_REG || d->rs2 == NO_REG) return false;
        ByteProvenance a, b;
        if (!describe(d->rs1, a, budget - 1) || !describe(d->rs2, b, budget - 1)) return false;
        if (!combineSlots(d->op, a, b, p)) return false;
        zeroFrom(p, d->operandBytes());
        passed.push_back(v);
        return true;
    }
    return false;
}

enum class PermShape { Identity, Reversal, MaskedReversal };

struct BytePermutation {
    PermShape shape = PermShape::Identity;
    int width = 0;
    uint64_t keep = 0;      // MaskedReversal: the bytes the AND keeps
};

// The width a description is compared at: a register's is the root's, memory's ends at its
// highest slot that is not zero.
static int comparedWidth(const ByteProvenance& p, int rootWidth) {
    if (!p.inMemory) return rootWidth;
    int w = 0;
    for (int i = 0; i < 8; ++i)
        if (p.slots[i].kind != SlotKind::Zero) w = i + 1;
    return w;
}

// Is `p` at `width` the provider's bytes in order, reversed, or reversed with some bytes zero
// (at least two in place)?
static bool classify(const ByteProvenance& p, int width, BytePermutation& out) {
    if (width <= 0) return false;
    for (int i = width; i < 8; ++i)
        if (p.slots[i].kind != SlotKind::Zero) return false;
    bool inOrder = true, reversed = true, maskable = true;
    int placed = 0;
    uint64_t keep = 0;
    for (int i = 0; i < width; ++i) {
        const ByteSlot s = p.slots[i];
        if (!(s == fromByte(i))) inOrder = false;
        if (s == fromByte(width - 1 - i)) {
            ++placed;
            keep |= uint64_t(0xFF) << (8 * i);
        } else {
            reversed = false;
            if (s.kind != SlotKind::Zero) maskable = false;
        }
    }
    if (inOrder) out = {PermShape::Identity, width, lowBytesMask(width)};
    else if (reversed) out = {PermShape::Reversal, width, lowBytesMask(width)};
    else if (maskable && placed >= 2) out = {PermShape::MaskedReversal, width, keep};
    else return false;
    return true;
}

// The one wide load the leaves become: the lowest-addressed leaf, widened, keeping its address
// operand. A plain load: a leaf may be a sign-extending MOVX_RM, and a widened movsxd would be
// wrong (sha1's load loop lost 14% to it once).
static Instruction wideLoadOf(const ByteProvenance& p, int width, VReg rd) {
    Instruction L = p.leafLoad;
    L.op = width == 2 ? Op::MOVX_RM : Op::MOV_RM;     // a word load zero-extends
    L.size = static_cast<uint8_t>(width);
    L.clearFlag(FLAG_SIGNED);
    L.rd = rd;
    return L;
}

size_t combineBytePermutations(CFG& cfg, AnalysisManager& am) {
    static const bool on = kCombineBytePermutations.asBool();
    if (!on || !cfg.function) return 0;
    const char* fnName = cfg.function->name.c_str();
    ProvenanceWalker w(cfg, am);
    VRegMinter minter(cfg);
    VRegSet consumed;
    size_t rewritten = 0;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        // Backwards, so a wide expression is matched before the narrower ones inside it.
        for (size_t i = ins.size(); i-- > 0;) {
            const Instruction& root = ins[i];   // read until ins[i] is replaced below
            const bool rotate = root.op == Op::ROL_RI || root.op == Op::ROR_RI;
            if (root.op != Op::OR_RR && root.op != Op::XOR_RR && root.op != Op::ADD_RR && !rotate)
                continue;
            if (root.rd == NO_REG || consumed.count(root.rd)) continue;
            const int rootWidth = root.operandBytes();
            if (rootWidth != 2 && rootWidth != 4 && rootWidth != 8) continue;
            if (rotate && root.imm % 8 != 0) continue;

            w.passed.clear();
            ByteProvenance p;
            if (!w.describe(root.rd, p, walkBudget(rootWidth))) continue;
            const int width = comparedWidth(p, rootWidth);
            BytePermutation perm;
            if (!classify(p, width, perm)) {
                CFG_DEBUG_PRINT("ByteCombine", "%s: %s -- %s %d: no permutation\n", fnName,
                                renderInstr(root).c_str(), p.inMemory ? "mem" : "reg", width);
                continue;
            }
            const bool swap = perm.shape != PermShape::Identity;
            if (!p.inMemory && !swap && p.leaves == 1) continue;       // nothing combined
            // No 16-bit bswap and no 16-bit register result is emitted.
            if (width != 2 && width != 4 && width != 8) continue;
            if (width == 2 && (swap || !p.inMemory || rotate)) continue;
            const bool needMask = perm.keep != lowBytesMask(width);
            if (needMask && width == 8 &&
                static_cast<int64_t>(perm.keep) != static_cast<int64_t>(static_cast<int32_t>(perm.keep)))
                continue;                                               // no imm32 for the mask
            // The wide load moves to the root, so memory must be as every leaf load read it.
            if (p.inMemory && w.mssa().stateBefore(blk.get(), static_cast<int>(i)) != p.state) {
                CFG_DEBUG_PRINT("ByteCombine", "%s: %s -- memory changes between the loads and the root\n",
                                fnName, renderInstr(root).c_str());
                continue;
            }

            std::vector<Instruction> out;
            VReg cur = p.reg;
            if (p.inMemory) {
                out.push_back(wideLoadOf(p, width, minter.mint(8, /*isSigned=*/false)));
                cur = out.back().rd;
            }
            if (swap) {
                out.push_back(Instr::bswap_r(minter.mint(8, /*isSigned=*/false), cur, static_cast<uint8_t>(width)));
                cur = out.back().rd;
            }
            if (needMask) {
                Instruction a = Instr::and_ri(minter.mint(8, /*isSigned=*/false), cur,
                                              static_cast<int64_t>(static_cast<int32_t>(perm.keep)));
                a.size = static_cast<uint8_t>(width);
                out.push_back(a);
            } else if (!p.inMemory && !swap) {
                // A register identity: the provider's low `width` bytes.
                Instruction mv = width == 8 ? Instr::copy(NO_REG, cur) : Instr::mov_rr(NO_REG, cur);
                if (width != 8) mv.size = static_cast<uint8_t>(width);
                out.push_back(mv);
            }
            out.back().rd = root.rd;

            CFG_DEBUG_PRINT("ByteCombine", "%s: %s -- %s %d -> %s%s%s\n", fnName, renderInstr(root).c_str(),
                            p.inMemory ? "mem" : "reg", width, p.inMemory ? "load " : "", swap ? "bswap " : "",
                            needMask ? "and" : "");
            ins[i] = out.back();
            ins.insert(ins.begin() + static_cast<long>(i), out.begin(), out.end() - 1);
            for (VReg v : w.passed) consumed.insert(v);
            w.edited();
            ++rewritten;
        }
    }
    return rewritten;
}

// A narrow store this merges: a plain 1, 2 or 4-byte store through a register address.
static bool isNarrowStore(const Instruction& in) {
    if (in.op != Op::MOV_MR) return false;
    const int width = in.operandBytes();
    if (width != 1 && width != 2 && width != 4) return false;
    const MemOperand mo = memOperand(in);
    const RegAddr* ra = std::get_if<RegAddr>(&mo);
    return ra && ra->seg == 0;
}

// Within `run` (instruction indices of consecutive narrow stores in `ins`), merges the first
// window whose stores together write one register's bytes in order or reversed into one
// wide store. True if it merged one.
static bool mergeOneWindow(std::vector<Instruction>& ins, const std::vector<size_t>& run, ProvenanceWalker& w,
                           VRegMinter& minter, const char* fnName) {
    for (size_t first = 0; first < run.size(); ++first) {
        const int each = ins[run[first]].operandBytes();
        const InstrAccess::AddrOrigin firstAt = w.addressOf(ins[run[first]]);
        for (int total : {8, 4, 2}) {
            if (total <= each) continue;
            const size_t count = static_cast<size_t>(total / each);
            if (first + count > run.size()) continue;
            int64_t lowest = firstAt.byteOffset;
            bool ok = true;
            for (size_t k = first; k < first + count && ok; ++k) {
                const Instruction& st = ins[run[k]];
                const InstrAccess::AddrOrigin at = w.addressOf(st);
                ok = st.operandBytes() == each && sameAddressBase(at, firstAt) && at.frameSlot == -1;
                lowest = std::min<int64_t>(lowest, at.byteOffset);
            }
            if (!ok) continue;
            // Each stored value's low `each` bytes, placed at its offset in the wide value.
            std::vector<bool> taken(count, false);
            size_t lowestK = first;
            ByteProvenance whole;
            for (size_t k = first; k < first + count && ok; ++k) {
                const Instruction& st = ins[run[k]];
                const int64_t off = w.addressOf(st).byteOffset - lowest;
                const size_t place = static_cast<size_t>(off / each);
                if (off % each != 0 || place >= count || taken[place]) { ok = false; break; }
                taken[place] = true;
                if (off == 0) lowestK = k;
                ByteProvenance piece;
                w.passed.clear();
                if (!w.describe(st.rs1, piece, walkBudget(each) + 1) || piece.inMemory) { ok = false; break; }
                zeroFrom(piece, each);
                if (!shiftSlots(piece, Op::SHL_RI, total, off * 8)) { ok = false; break; }
                if (k == first) whole = piece;
                else if (!combineSlots(Op::OR_RR, whole, piece, whole)) ok = false;
            }
            if (!ok) continue;
            BytePermutation perm;
            const bool exact = classify(whole, total, perm) && perm.shape != PermShape::MaskedReversal;
            if (!exact) {
                CFG_DEBUG_PRINT("ByteCombine", "%s: %zu stores from %s: no permutation\n", fnName, count,
                                renderInstr(ins[run[first]]).c_str());
                continue;
            }
            const bool swap = perm.shape == PermShape::Reversal;
            if (swap && total == 2) continue;                       // no 16-bit bswap is emitted
            // The wide store goes where the LAST store was, where every value and address is
            // defined, through the lowest-offset store's address operand.
            const size_t lastIdx = run[first + count - 1];
            Instruction wide = ins[run[lowestK]];
            wide.size = static_cast<uint8_t>(total);
            wide.rs1 = whole.reg;
            std::vector<Instruction> out;
            if (swap) {
                out.push_back(Instr::bswap_r(minter.mint(8, /*isSigned=*/false), whole.reg, static_cast<uint8_t>(total)));
                wide.rs1 = out.back().rd;
            }
            out.push_back(wide);
            CFG_DEBUG_PRINT("ByteCombine", "%s: %zu stores -> %s%s\n", fnName, count, swap ? "bswap + " : "",
                            renderInstr(wide).c_str());
            for (size_t k = first; k < first + count; ++k)
                if (run[k] != lastIdx) ins[run[k]] = Instr::nop();
            ins[lastIdx] = out.back();
            ins.insert(ins.begin() + static_cast<long>(lastIdx), out.begin(), out.end() - 1);
            return true;
        }
    }
    return false;
}

size_t mergeByteStores(CFG& cfg, AnalysisManager& am) {
    static const bool on = kMergeByteStores.asBool();
    if (!on || !cfg.function) return 0;
    const char* fnName = cfg.function->name.c_str();
    ProvenanceWalker w(cfg, am);
    VRegMinter minter(cfg);
    size_t merged = 0;

    for (auto& blk : cfg.blocks) {
        if (!blk->reachable || !blk->irBlock) continue;
        auto& ins = blk->irBlock->instructions;
        if (std::count_if(ins.begin(), ins.end(), isNarrowStore) < 2) continue;
        // A RUN is LLVM's store chain: consecutive memory accesses that are all narrow stores,
        // so nothing between them reads or writes memory. Any other access ends it.
        for (bool again = true; again;) {
            again = false;
            std::vector<size_t> run;
            for (size_t i = 0; i <= ins.size() && !again; ++i) {
                const bool end = i == ins.size();
                const MemoryAccess* a = end ? nullptr : w.mssa().accessFor(blk.get(), static_cast<int>(i));
                if (!end && !a) continue;
                if (!end && a->kind == MemoryAccessKind::Def && isNarrowStore(ins[i])) {
                    run.push_back(i);
                    continue;
                }
                if (run.size() >= 2 && mergeOneWindow(ins, run, w, minter, fnName)) again = true;
                run.clear();
            }
            if (again) {
                w.edited();
                ++merged;
            }
        }
    }
    return merged;
}
