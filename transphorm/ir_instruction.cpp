#include <transphorm/ir_instruction.h>

#include <inphorm/avx_predicate.h>
#include <inphorm/mem_access.h>    // readsConstantPool
#include <inphorm/x64_regs.h>

#include <transphorm/callable_registry.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_operand_shape.h>   // isRdFP / isRsFP: the class an op fixes
#include <transphorm/op_registry.h>
#include <transphorm/type_info.h>
#include <transphorm/type_registry.h>

#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

bool Instruction::isRdFP() const { return opshape::rdIsXmm(*this); }
bool Instruction::isRsFP() const { return opshape::rs1IsXmm(*this); }

// ============================================================================
// Copy, move and the owned record
// ============================================================================

Instruction::Instruction(const Instruction& other)
    : InstrCore(other), slot_(other.slot_), callArgs(other.callArgs) {
    std::memcpy(operandStorage_, other.operandStorage_, kOperandBytes);
    if (detail() == InstrDetail::Call) slot_.call = new InstrCallData(*other.slot_.call);
    if (detail() == InstrDetail::Switch) slot_.switchData = new InstrSwitchData(*other.slot_.switchData);
}

Instruction& Instruction::operator=(const Instruction& other) {
    if (this != &other) *this = Instruction(other);
    return *this;
}

Instruction& Instruction::operator=(Instruction&& other) noexcept {
    if (this == &other) return *this;
    if (ownsRecord()) deleteRecord();
    InstrCore::operator=(other);
    std::memcpy(operandStorage_, other.operandStorage_, kOperandBytes);
    slot_ = other.slot_;
    callArgs = std::move(other.callArgs);
    if (other.ownsRecord()) other.forgetRecord();
    return *this;
}

void Instruction::deleteRecord() {
    if (detail() == InstrDetail::Call) delete slot_.call;
    if (detail() == InstrDetail::Switch) delete slot_.switchData;
    forgetRecord();
}

size_t Instruction::heapBytes() const {
    size_t bytes = callArgs.capacity() * sizeof(VReg);
    if (const InstrCallData* call = callData())
        bytes += sizeof(InstrCallData) + call->argTypes.capacity() * sizeof(const TypeInfo*);
    if (detail() == InstrDetail::Switch)
        bytes += sizeof(InstrSwitchData) + slot_.switchData->cases.capacity() * sizeof(SwitchCaseEntry);
    return bytes;
}

// ============================================================================
// The detail slot
// ============================================================================

static const char* detailName(InstrDetail d) {
    switch (d) {
        case InstrDetail::None:       return "nothing";
        case InstrDetail::Block:      return "a jump target";
        case InstrDetail::RetValue:   return "a return value";
        case InstrDetail::FieldTag:   return "a field tag";
        case InstrDetail::AsmPayload: return "an asm payload";
        case InstrDetail::DropType:   return "a dropped type";
        case InstrDetail::Call:       return "call data";
        case InstrDetail::Switch:     return "switch targets";
        default: throw std::logic_error("detailName: no such detail kind");
    }
}

// Gives the slot `kind`, whose field the caller then writes. False when there is nothing to
// write: the value is the field's default (`setsDefault`), which an empty slot already reads as.
static bool claimDetail(Instruction& in, InstrDetail kind, bool setsDefault) {
    const InstrDetail held = in.detail();
    if (setsDefault) {
        if (held == kind) in.forgetRecord();
        return false;
    }
    if (held != InstrDetail::None && held != kind)
        throw std::logic_error(std::string("Instruction: given ") + detailName(kind) + " while it holds " +
                               detailName(held) + ": " + renderInstr(in));
    in.core().detailKind = static_cast<uint8_t>(kind);
    return true;
}

void Instruction::setTargetBlock(BasicBlock* target) {
    if (detail() == InstrDetail::Switch) slot_.switchData->defaultTarget = target;
    else if (claimDetail(*this, InstrDetail::Block, target == nullptr)) slot_.block = target;
}

void Instruction::setSwitchCases(SwitchCaseVec cases) {
    if (detail() != InstrDetail::Switch) {
        // The default block may have been set first, as a jump's target.
        BasicBlock* const defaultTarget = targetBlock();
        setTargetBlock(nullptr);
        auto record = std::make_unique<InstrSwitchData>();
        record->defaultTarget = defaultTarget;
        claimDetail(*this, InstrDetail::Switch, false);
        slot_.switchData = record.release();
    }
    slot_.switchData->cases = std::move(cases);
}

void Instruction::setRetValue(VReg value) {
    if (claimDetail(*this, InstrDetail::RetValue, value == NO_REG)) slot_.retValue = value;
}

void Instruction::setFieldTag(uint32_t tag) {
    if (claimDetail(*this, InstrDetail::FieldTag, tag == 0)) slot_.fieldTag = tag;
}

void Instruction::setAsmBlockPayloadIdx(int index) {
    if (claimDetail(*this, InstrDetail::AsmPayload, index == -1)) slot_.asmPayload = index;
}

InstrCallData& Instruction::needCallData() {
    if (detail() != InstrDetail::Call) {
        auto record = std::make_unique<InstrCallData>();
        claimDetail(*this, InstrDetail::Call, false);
        slot_.call = record.release();
    }
    return *slot_.call;
}

const CallArgTypes& Instruction::callArgTypes() const {
    static const CallArgTypes none;
    return callData() ? slot_.call->argTypes : none;
}

void Instruction::setCallTarget(const CallableInfo* target) {
    if (target || callData()) needCallData().target = target;
}
void Instruction::setFuncName(ISymbol name) {
    if (!name.empty() || callData()) needCallData().name = name;
}
void Instruction::setCallArgTypes(CallArgTypes types) {
    if (!types.empty() || callData()) needCallData().argTypes = std::move(types);
}
void Instruction::setCallResult(VReg result) {
    if (result != NO_REG || callData()) needCallData().result = result;
}
void Instruction::setNumStackArgs(uint32_t count) {
    if (count != 0 || callData()) needCallData().numStackArgs = count;
}
void Instruction::setAllocScopeId(int64_t scopeId) {
    if (scopeId != -1 || callData()) needCallData().allocScopeId = scopeId;
}
void Instruction::setReturnPoint(ReturnPoint* point) {
    if (point || callData()) needCallData().returnPoint = point;
}
void Instruction::setCallReturnType(const TypeInfo* type) {
    if (type || callData()) needCallData().returnType = type;
}

// ============================================================================
// The stored operand
// ============================================================================

// The held alternative as a variant: tries each index in turn.
template <size_t... I>
static InstrOperand heldOperand(const Instruction& in, std::index_sequence<I...>) {
    InstrOperand out;
    auto take = [&]<size_t K>() {
        using T = std::variant_alternative_t<K, InstrOperand>;
        const T* held = in.operandIf<T>();
        if (held) out.emplace<K>(*held);
        return held != nullptr;
    };
    (take.template operator()<I>() || ...);
    return out;
}

InstrOperand Instruction::operand() const {
    return heldOperand(*this, std::make_index_sequence<std::variant_size_v<InstrOperand>>{});
}

void Instruction::setOperand(const InstrOperand& o) {
    std::visit([this](const auto& v) { setOperand(v); }, o);
}


// ============================================================================
// The non-address operands
// ============================================================================

// Throws unless `in` is an op that carries the operand `meaning`.
static void requireOperandOp(const Instruction& in, bool opCarriesIt, const char* meaning) {
    if (opCarriesIt) return;
    throw std::runtime_error(std::string("Instruction: no ") + meaning +
                             " on this op: " + renderInstr(in));
}

void eraseMarked(InstrVec& ins, const std::vector<char>& dead) {
    if (dead.size() != ins.size())
        throw std::logic_error("eraseMarked: " + std::to_string(dead.size()) + " marks for " +
                               std::to_string(ins.size()) + " instructions");
    size_t w = 0;
    for (size_t r = 0; r < ins.size(); ++r) {
        if (dead[r]) continue;
        if (w != r) ins[w] = std::move(ins[r]);
        ++w;
    }
    ins.resize(w);
}

void insertAtPositions(InstrVec& ins, InstrInsertions& items) {
    if (items.empty()) return;
    for (size_t k = 0; k < items.size(); ++k) {
        if (items[k].first > ins.size())
            throw std::logic_error("insertAtPositions: position " + std::to_string(items[k].first) +
                                   " past the end of " + std::to_string(ins.size()) + " instructions");
        if (k > 0 && items[k].first < items[k - 1].first)
            throw std::logic_error("insertAtPositions: positions out of order");
    }
    InstrVec out;
    out.reserve(ins.size() + items.size());
    size_t k = 0;
    for (size_t r = 0; r <= ins.size(); ++r) {
        for (; k < items.size() && items[k].first == r; ++k) out.push_back(std::move(items[k].second));
        if (r < ins.size()) out.push_back(std::move(ins[r]));
    }
    ins.swap(out);
}

uint64_t operandDigest(const InstrOperand& o) {
    // The alternative in the top byte, its fields below: no two alternatives' digests
    // share a value just because their numbers do.
    const uint64_t kind = static_cast<uint64_t>(o.index()) << 56;
    return kind | std::visit([](const auto& v) -> uint64_t {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, OpndAddr>)
            return (static_cast<uint64_t>(static_cast<uint8_t>(v.scale)) << 40) |
                   (static_cast<uint64_t>(v.seg) << 32) | static_cast<uint32_t>(v.disp);
        else if constexpr (std::is_same_v<T, OpndSlot>)
            return (static_cast<uint64_t>(v.slot.raw) << 24) ^ static_cast<uint32_t>(v.offset);
        else if constexpr (std::is_same_v<T, OpndGlobal> || std::is_same_v<T, OpndTls>)
            return (static_cast<uint64_t>(v.module.index()) << 24) ^ static_cast<uint32_t>(v.offset);
        else if constexpr (std::is_same_v<T, OpndDropType>)  return v.typeId;
        else if constexpr (std::is_same_v<T, OpndTableEntry>)
            return (static_cast<uint64_t>(v.callSite) << 32) | v.funcId;
        else if constexpr (std::is_same_v<T, OpndTableBase> || std::is_same_v<T, OpndTlsDisp> ||
                           std::is_same_v<T, OpndActorIds> || std::is_same_v<T, OpndTlsBlockFn>)
            return 0;
        else if constexpr (std::is_same_v<T, OpndTlsSlot>)   return v.seg;
        else if constexpr (std::is_same_v<T, OpndFuncId>)    return v.funcId;
        else if constexpr (std::is_same_v<T, OpndSpillSlot>) return static_cast<uint32_t>(v.slot);
        else if constexpr (std::is_same_v<T, OpndFusedCmp>)  return static_cast<uint32_t>(v.imm);
        else if constexpr (std::is_same_v<T, OpndRodata> || std::is_same_v<T, OpndMarker>)
            return static_cast<uint32_t>(v.offset);
        else static_assert(kUnhandledAlternative<T>, "operandDigest: an InstrOperand alternative with no arm");
    }, o);
}

std::string operandText(const Instruction& in) {
    return std::visit([](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, OpndAddr>) {
            std::string s = "disp=" + std::to_string(v.disp);
            if (v.scale) s += " scale=" + std::to_string(v.scale);
            if (v.seg)   s += " seg=" + std::to_string(v.seg);
            return s;
        }
        else if constexpr (std::is_same_v<T, OpndSlot>)
            return std::string("slot=") + frameSlotKindName(frameSlotKind(v.slot)) + "#" +
                   std::to_string(frameSlotIndex(v.slot)) +
                   (v.offset ? (v.offset < 0 ? " -" : " +") +
                                   std::to_string(v.offset < 0 ? -int64_t(v.offset) : int64_t(v.offset))
                             : std::string());
        else if constexpr (std::is_same_v<T, OpndGlobal>)
            return std::string("global ") + (v.module.empty() ? "(no-module)" : v.module.c_str()) +
                   "+" + std::to_string(v.offset);
        else if constexpr (std::is_same_v<T, OpndTls>)
            return std::string("tls ") + (v.module.empty() ? "(none)" : v.module.c_str()) +
                   "+" + std::to_string(v.offset);
        else if constexpr (std::is_same_v<T, OpndRodata>)    return "rodata+" + std::to_string(v.offset);
        else if constexpr (std::is_same_v<T, OpndSpillSlot>) return "spill=" + std::to_string(v.slot);
        else if constexpr (std::is_same_v<T, OpndDropType>)  return "droptype=" + std::to_string(v.typeId);
        else if constexpr (std::is_same_v<T, OpndMarker>)    return "marker=" + std::to_string(v.offset);
        else if constexpr (std::is_same_v<T, OpndFusedCmp>)  return "cmpimm=" + std::to_string(v.imm);
        else if constexpr (std::is_same_v<T, OpndTableEntry>)
            return "table[" + std::to_string(v.funcId) + "]" + (v.callSite ? " callsite" : "");
        else if constexpr (std::is_same_v<T, OpndTableBase>) return std::string("table");
        else if constexpr (std::is_same_v<T, OpndTlsSlot>)   return "tcbslot seg=" + std::to_string(v.seg);
        else if constexpr (std::is_same_v<T, OpndTlsDisp>)
            return v.preempt < 0 ? std::string("&tcbslot-disp") : "&preemptslot-disp" + std::to_string(v.preempt);
        else if constexpr (std::is_same_v<T, OpndFuncId>)    return "funcid " + std::to_string(v.funcId);
        else if constexpr (std::is_same_v<T, OpndActorIds>)  return std::string("actor-ids");
        else if constexpr (std::is_same_v<T, OpndTlsBlockFn>) return std::string("tls-block-fn");
        else static_assert(kUnhandledAlternative<T>, "operandText: an InstrOperand alternative with no arm");
    }, in.operand());
}

void throwOperandMismatch(const Instruction& in, const char* want) {
    throw std::runtime_error(std::string("Instruction: the operand is not ") + want + ": " +
                             renderInstr(in));
}

// The operand as alternative T, for an op that carries it. An op of the right kind whose
// operand was never set holds the default OpndAddr and throws here too: every builder of
// these ops sets the operand.
template <class T>
static const T& namedOperand(const Instruction& in, bool opCarriesIt, const char* meaning) {
    requireOperandOp(in, opCarriesIt, meaning);
    return operandAs<T>(in, meaning);
}

static bool isSpillOp(const Instruction& in) {
    return in.op == OpRegistry::SPILL || in.op == OpRegistry::RELOAD;
}
static bool isSlotMarker(const Instruction& in) {
    return in.op == OpRegistry::STACK_ALLOC || in.op == OpRegistry::CONSUME_SLOT;
}

InstrCore& Instruction::core() { return *this; }

EncoderInstruction opAndWidthOf(const InstrCore& core) {
    EncoderInstruction e;
    static_cast<InstrCore&>(e) = core;
    return e;
}

EncoderInstruction toEncoder(const Instruction& in) {
    EncoderInstruction e = opAndWidthOf(in.core());
    auto noEncoderForm = [&]() {
        throw std::runtime_error(
            "toEncoder: an operand with no encoder form (a frame slot, a segment offset or a "
            "pseudo-op's payload) reached the encoder: " + renderInstr(in));
    };
    std::visit([&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, OpndAddr>) {
            e.disp        = v.disp;
            e.scale       = v.scale;
            e.segOverride = v.seg;
            // An FP-constant op (`addsd xd, [const]`) addresses its function's constant
            // pool, `[rip + rel32]`: marked here so its encoding AND its predicted size are
            // the RIP form's, not the absolute form a missing base means otherwise.
            e.ripRelative = readsConstantPool(in.op);
        }
        // An address fixup: a JIT MOV_RI's immediate, or an image's `lea rd, [rip + disp32]`
        // (makeAddr) -- the field the zero placeholder; the operand says what it addresses
        // (fixup.h).
        else if constexpr (std::is_same_v<T, OpndTableEntry> || std::is_same_v<T, OpndTableBase> ||
                           std::is_same_v<T, OpndGlobal> || std::is_same_v<T, OpndRodata> ||
                           std::is_same_v<T, OpndTlsDisp> || std::is_same_v<T, OpndActorIds> ||
                           std::is_same_v<T, OpndTlsBlockFn>) {
            if (in.op == Op::LEA_R && in.rs1 == NO_REG && in.rs2 == NO_REG) {
                e.ripRelative = true;
                e.disp = 0;
            } else if (in.op != Op::MOV_RI) {
                noEncoderForm();
            }
        }
        // A funcId: a MOV_RI's imm32, or library code's ELF GOT load `mov r32, [rip + disp32]`
        // (lower_func_id_imm32) -- the placeholder zero either way.
        else if constexpr (std::is_same_v<T, OpndFuncId>) {
            if (in.op == Op::MOV_RM && in.size == 4 && in.rs1 == NO_REG && in.rs2 == NO_REG) {
                e.ripRelative = true;
                e.disp = 0;
            } else if (in.op != Op::MOV_RI || in.size != 4) {
                noEncoderForm();
            }
        }
        // The TCB-slot load: an absolute seg:[disp32] whose displacement is the fixup.
        else if constexpr (std::is_same_v<T, OpndTlsSlot>) {
            e.segOverride = v.seg;
        }
        // A static library's TLS base (lower_tls_addr): `add r, imm32`, or ELF's GOT load
        // `add r, [rip + disp32]` -- the placeholder zero either way.
        else if constexpr (std::is_same_v<T, OpndTls>) {
            if (in.op == Op::ADD_RM && in.rs2 == NO_REG && in.rs3 == NO_REG) {
                e.ripRelative = true;
                e.disp = 0;
            } else if (in.op != Op::ADD_RI) {
                noEncoderForm();
            }
        }
        else if constexpr (std::is_same_v<T, OpndSlot> ||
                           std::is_same_v<T, OpndSpillSlot> || std::is_same_v<T, OpndDropType> ||
                           std::is_same_v<T, OpndMarker> || std::is_same_v<T, OpndFusedCmp>) {
            noEncoderForm();
        }
        else static_assert(kUnhandledAlternative<T>, "toEncoder: an InstrOperand alternative with no arm");
    }, in.operand());
    return e;
}

Instruction fromEncoder(const EncoderInstruction& e) {
    // A compiler instruction says "frame slot" with OpndSlot; the flag is the #asm
    // payload's own marker, which rebaseAsmFrameLocal resolves and clears first.
    if (e.hasFlag(FLAG_FRAME_SLOT))
        throw std::runtime_error("fromEncoder: an #asm frame-local operand that was not "
                                 "rebased (rebaseAsmFrameLocal) first");
    if (e.ripRelative)
        throw std::runtime_error("fromEncoder: a RIP-relative operand has no compiler form");
    Instruction in(static_cast<const InstrCore&>(e));
    in.setOperand(OpndAddr{e.disp, e.scale, e.segOverride});
    return in;
}

int32_t Instruction::spillSlot() const {
    return namedOperand<OpndSpillSlot>(*this, isSpillOp(*this), "a spill slot").slot;
}
void Instruction::setSpillSlot(int32_t slot) {
    requireOperandOp(*this, isSpillOp(*this), "a spill slot");
    setOperand(OpndSpillSlot{slot});
}
uint32_t Instruction::dropTypeId() const {
    return namedOperand<OpndDropType>(*this, op == OpRegistry::DROP, "a type id").typeId;
}
void Instruction::setDropTypeId(uint32_t typeId) {
    requireOperandOp(*this, op == OpRegistry::DROP, "a type id");
    setOperand(OpndDropType{typeId});
}
const TypeInfo* Instruction::dropType() const {
    requireOperandOp(*this, op == OpRegistry::DROP, "a dropped type");
    if (!callReturnType())
        throw std::runtime_error("Instruction::dropType: a DROP without its type: " + renderInstr(*this));
    return callReturnType();
}
void Instruction::setDropType(const TypeInfo* type) {
    requireOperandOp(*this, op == OpRegistry::DROP, "a dropped type");
    if (claimDetail(*this, InstrDetail::DropType, type == nullptr)) slot_.dropType = type;
}
int32_t Instruction::markerSlotOffset() const {
    return namedOperand<OpndMarker>(*this, isSlotMarker(*this), "a slot marker's frame offset").offset;
}
void Instruction::setMarkerSlotOffset(int32_t offset) {
    requireOperandOp(*this, isSlotMarker(*this), "a slot marker's frame offset");
    setOperand(OpndMarker{offset});
}
int32_t Instruction::fusedCmpImm() const {
    return namedOperand<OpndFusedCmp>(*this, isFusedCmpRiJcc(op), "a fused compare's immediate").imm;
}
void Instruction::setFusedCmpImm(int32_t value) {
    requireOperandOp(*this, isFusedCmpRiJcc(op), "a fused compare's immediate");
    setOperand(OpndFusedCmp{value});
}

// ============================================================================
// Instruction factories
// ============================================================================
//
// EVERY factory is defined HERE; ir_instruction.h declares them and carries the
// interface notes only, so the header holds no implementation and the
// op_registry.h include the super-instructions need stays local to this TU.

// === GPR Data Movement ===

Instruction Instr::mov_rr(VReg rd, VReg rs) {
    Instruction i{Op::MOV_RR};
    i.rd = rd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::move_ownership(VReg rd, VReg rs) {
    Instruction i{OpRegistry::MOVE_OWNERSHIP};
    i.rd = rd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::mov_ri(VReg rd, int64_t imm) {
    Instruction i{Op::MOV_RI};
    i.rd = rd;
    i.imm = imm;
    return i;
}

Instruction Instr::mov_rm(VReg rd, VReg base, int32_t disp) {
    Instruction i{Op::MOV_RM};
    i.rd = rd;
    i.rs1 = base;
    i.setOperand(OpndAddr{disp});
    i.size = 8;
    return i;
}

Instruction Instr::mov_rm(VReg rd, VReg base, VReg index,
                          uint8_t scale, int32_t disp) {
    Instruction i{Op::MOV_RM};
    i.rd    = rd;
    i.rs1   = base;
    i.rs2   = index;
    i.setOperand(OpndAddr{disp, static_cast<int8_t>(scale)});
    i.size  = 8;
    return i;
}

// The smart constructor for a typed sized load: it builds the CORRECT x86
// instruction for (size, isSigned), which is a pure function of those.
//   size 1/2, or SIGNED size 4  -> MOVX_RM   (movzx / movsx / movsxd)
//   UNSIGNED size 4, or size 8  -> MOV_RM    (mov r32 zero-extends ; mov r64 is
//                                             the natural full load)
// See the header for why this is named `load_rm` and not `mov_rm`.
Instruction Instr::load_rm(VReg rd, VReg base, int32_t disp,
                           uint8_t size, bool isSigned) {
    bool needExtend = (size == 1) || (size == 2) || (size == 4 && isSigned);
    Instruction i{needExtend ? Op::MOVX_RM : Op::MOV_RM};
    i.rd = rd;
    i.rs1 = base;
    i.setOperand(OpndAddr{disp});
    i.size = size;
    if (isSigned) i.setFlag(FLAG_SIGNED);
    return i;
}

Instruction Instr::mov_mr(VReg base, int32_t disp, VReg src) {
    Instruction i{Op::MOV_MR};
    i.rd = base;
    i.rs1 = src;
    i.setOperand(OpndAddr{disp});
    i.size = 8;
    return i;
}

Instruction Instr::mov_mr(VReg base, int32_t disp, VReg src, uint8_t size) {
    Instruction i{Op::MOV_MR};
    i.rd = base;
    i.rs1 = src;
    i.setOperand(OpndAddr{disp});
    i.size = size;
    return i;
}

// === GPR Arithmetic ===
//
// 3-address SSA shape; see the header for what rd / rs1 / rs2 mean and why IRGen
// sets rs1 = rd at emission time.

Instruction Instr::add_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::ADD_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::add_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::ADD_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::sub_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::SUB_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::sub_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::SUB_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::imul_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::IMUL_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::imul_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::IMUL_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::idiv_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::IDIV_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::imod_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::IMOD_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::udiv_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::UDIV_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::umod_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::UMOD_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::smulh_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::SMULH_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    i.size = 8;
    return i;
}

Instruction Instr::umulh_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::UMULH_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    i.size = 8;
    return i;
}

Instruction Instr::neg_r(VReg rd, VReg rs1) {
    Instruction i{Op::NEG_R};
    i.rd = rd;
    i.rs1 = rs1;
    return i;
}

Instruction Instr::inc_r(VReg rd, VReg rs1) {
    Instruction i{Op::INC_R};
    i.rd = rd;
    i.rs1 = rs1;
    return i;
}

Instruction Instr::dec_r(VReg rd, VReg rs1) {
    Instruction i{Op::DEC_R};
    i.rd = rd;
    i.rs1 = rs1;
    return i;
}

// === Bitwise and shifts ===

Instruction Instr::and_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::AND_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::or_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::OR_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::and_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::AND_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::or_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::OR_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::xor_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::XOR_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::xor_ri(VReg rd, VReg rs1, int64_t imm) {
    Instruction i{Op::XOR_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::not_r(VReg rd, VReg rs1) {
    Instruction i{Op::NOT_R};
    i.rd = rd;
    i.rs1 = rs1;
    return i;
}

Instruction Instr::shl_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::SHL_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::bzhi_rr(VReg rd, VReg src, VReg index) {
    Instruction i{Op::BZHI_RR};
    i.rd = rd;
    i.rs1 = src;
    i.rs2 = index;
    i.size = 8;
    return i;
}

Instruction Instr::shl_ri(VReg rd, VReg rs1, uint8_t imm) {
    Instruction i{Op::SHL_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::shr_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::SHR_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::shr_ri(VReg rd, VReg rs1, uint8_t imm) {
    Instruction i{Op::SHR_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::sar_rr(VReg rd, VReg rs1, VReg rs2) {
    Instruction i{Op::SAR_RR};
    i.rd = rd;
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::sar_ri(VReg rd, VReg rs1, uint8_t imm) {
    Instruction i{Op::SAR_RI};
    i.rd = rd;
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

// === Comparison ===

Instruction Instr::cmp_rr(VReg rs1, VReg rs2) {
    Instruction i{Op::CMP_RR};
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::cmp_ri(VReg rs1, int64_t imm) {
    Instruction i{Op::CMP_RI};
    i.rs1 = rs1;
    i.imm = imm;
    return i;
}

Instruction Instr::test_rr(VReg rs1, VReg rs2) {
    Instruction i{Op::TEST_RR};
    i.rs1 = rs1;
    i.rs2 = rs2;
    return i;
}

Instruction Instr::bt_rr(VReg base, VReg bit) {
    Instruction i{Op::BT_RR};
    i.rs1 = base;
    i.rs2 = bit;
    i.size = 8;
    return i;
}

Instruction Instr::bswap_r(VReg rd, VReg rs, uint8_t size) {
    if (size != 4 && size != 8) throw std::runtime_error("Instr::bswap_r: size must be 4 or 8");
    Instruction i{Op::BSWAP_R};
    i.rd = rd;
    i.rs1 = rs;
    i.size = size;
    return i;
}

// === Set on Condition (SETcc) ===
//
// `size = 1` on every one of these is LOAD-BEARING, not decoration: it is what gates
// the encoder's force-REX path, and without it a destination whose low3 lands in [4,7]
// mis-encodes as the legacy AH/CH/DH/BH high-byte form. The header carries the full
// account.

Instruction Instr::sete_r(VReg rd) {
    Instruction i{Op::SETE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setne_r(VReg rd) {
    Instruction i{Op::SETNE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setl_r(VReg rd) {
    Instruction i{Op::SETL_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setle_r(VReg rd) {
    Instruction i{Op::SETLE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setg_r(VReg rd) {
    Instruction i{Op::SETG_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setge_r(VReg rd) {
    Instruction i{Op::SETGE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setb_r(VReg rd) {
    Instruction i{Op::SETB_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setbe_r(VReg rd) {
    Instruction i{Op::SETBE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::seta_r(VReg rd) {
    Instruction i{Op::SETA_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

Instruction Instr::setae_r(VReg rd) {
    Instruction i{Op::SETAE_R};
    i.rd = rd;
    i.size = 1;
    return i;
}

// === Address Computation ===

Instruction Instr::lea_r(VReg rd, VReg base, int32_t disp) {
    Instruction i{Op::LEA_R};
    i.rd = rd;
    i.rs1 = base;
    i.setOperand(OpndAddr{disp});
    return i;
}

Instruction Instr::lea_r_indexed(VReg rd, VReg base, VReg index,
                                 int8_t scale, int32_t disp) {
    Instruction i{Op::LEA_R};
    i.rd = rd;
    i.rs1 = base;
    i.rs2 = index;
    i.setOperand(OpndAddr{disp, scale});
    return i;
}

Instruction Instr::global_addr(VReg rd, int32_t offset, ISymbol globalModule) {
    Instruction i{OpRegistry::GLOBAL_ADDR};
    i.rd = rd;
    i.setOperand(OpndGlobal{globalModule, offset});   // owner resolved by the caller (sym::NO_MODULE for a no-module own)
    return i;
}

Instruction Instr::tls_addr(VReg rd, int32_t offset, ISymbol tlsModule) {
    Instruction i{OpRegistry::TLS_ADDR};
    i.rd = rd;
    i.setOperand(OpndTls{tlsModule, offset});
    return i;
}

Instruction Instr::rodata_addr(VReg rd, int32_t offset) {
    Instruction i{OpRegistry::RODATA_ADDR};
    i.rd = rd;
    i.setOperand(OpndRodata{offset});
    return i;
}

// === XMM/FP Data Movement ===
//
// The op fixes which operand is XMM (a memory form's BASE is a GPR, its value an XMM): the
// operand shape says so, and isRdFP / isRsFP read it there (conphorm "an FP factory's op
// fixes its register classes").

Instruction Instr::movsd_rr(VReg xd, VReg xs) {
    Instruction i{Op::MOVSD_RR};
    i.rd = xd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::movsd_rm(VReg xd, VReg base, int32_t disp) {
    Instruction i{Op::MOVSD_RM};
    i.rd = xd;
    i.rs1 = base;  // GPR base address
    i.setOperand(OpndAddr{disp});
    return i;
}

Instruction Instr::movsd_mr(VReg base, int32_t disp, VReg xs) {
    Instruction i{Op::MOVSD_MR};
    i.rd = base;   // GPR base address
    i.rs1 = xs;    // XMM source
    i.setOperand(OpndAddr{disp});
    return i;
}

Instruction Instr::movaps_rm(VReg xd, VReg base, int32_t disp) {
    Instruction i{Op::MOVAPS_RM};
    i.rd = xd;
    i.rs1 = base;  // GPR base address
    i.setOperand(OpndAddr{disp});
    return i;
}

Instruction Instr::movaps_mr(VReg base, int32_t disp, VReg xs) {
    Instruction i{Op::MOVAPS_MR};
    i.rd = base;   // GPR base address
    i.rs1 = xs;    // XMM source
    i.setOperand(OpndAddr{disp});
    return i;
}

// VEX.128 writes the low 128 bits -- all Win64 obliges a callee to preserve of
// xmm6-15 -- and zeroes the upper half, so the restore is also a clean point.
Instruction Instr::xmm_csr_move(Instruction move, bool vex) {
    if (!vex) return move;
    if (move.op != Op::MOVAPS_RM)
        throw std::runtime_error("xmm_csr_move: not a MOVAPS restore: " + renderInstr(move));
    move.op = Op::VMOVAPS_RM;
    move.size = 16;
    return move;
}

Instruction Instr::movss_rr(VReg xd, VReg xs) {
    Instruction i{Op::MOVSS_RR};
    i.rd = xd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::fp_zero(VReg xd, bool vex) {
    Instruction i{vex ? Op::VXORPS_ZERO_RR : Op::XORPS_RR};
    i.rd = xd;
    if (vex) i.size = 16;   // VEX.128 clears the upper half too
    return i;
}

Instruction Instr::lift_xr(VReg xd, VReg gpr, uint8_t bytes) {
    if (bytes == 8) return movq_xr(xd, gpr);
    if (bytes == 4) return movd_xr(xd, gpr);
    throw std::runtime_error("Instr::lift_xr: a lift of " + std::to_string(bytes) + " bytes");
}

Instruction Instr::xorps_rr(VReg xd, VReg xs) {
    Instruction i{Op::XORPS_RR};
    i.rd = xd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::vxorps_zero(VReg xd) {
    Instruction i{Op::VXORPS_ZERO_RR};
    i.rd = i.rs1 = i.rs2 = xd;
    i.size = 16;
    return i;
}

Instruction Instr::movss_rm(VReg xd, VReg base, int32_t disp) {
    Instruction i{Op::MOVSS_RM};
    i.rd = xd;
    i.rs1 = base;
    i.setOperand(OpndAddr{disp});
    i.size = 4;   // the bytes it touches: alias analysis and the TBAA tag read this, not the op
    return i;
}

Instruction Instr::movss_mr(VReg base, int32_t disp, VReg xs) {
    Instruction i{Op::MOVSS_MR};
    i.rd = base;
    i.rs1 = xs;
    i.setOperand(OpndAddr{disp});
    i.size = 4;
    return i;
}

// === XMM/FP Arithmetic ===

// The factories below take the op from the caller, so they ask it for one whose shape fixes rd
// and rs1 as XMM (opshape::requireXmmRdRs1): the instruction carries no flag to say so.
Instruction Instr::sse_rr(Op op, VReg xd, VReg xs1, VReg xs2) {
    opshape::requireXmmRdRs1(op, "Instr::sse_rr");
    Instruction i{op};
    i.rd = xd;
    i.rs1 = xs1;
    i.rs2 = xs2;
    return i;
}

// SSE scalar against an immediate FP constant, lowered to a RIP-relative
// memory operand. The constant rides in `imm` with NO source and NO base register, so
// it costs zero registers in either file; the header carries the full account.
Instruction Instr::sse_fp_const_rm(Op op, VReg xd, VReg xs1, int64_t constBits) {
    opshape::requireXmmRdRs1(op, "Instr::sse_fp_const_rm");
    Instruction i{op};
    i.rd = xd;
    i.rs1 = xs1;           // XMM first source (rd = rs1 OP const)
    i.rs2 = NO_REG;        // no base register
    i.imm = constBits;     // bit-pattern of the folded constant
    return i;
}

Instruction Instr::vbroadcast_rc(bool isDouble, VReg xd, int64_t constBits, uint8_t size) {
    Instruction i{isDouble ? Op::VBROADCASTSD_RC : Op::VBROADCASTSS_RC};
    i.rd = xd;
    i.imm = constBits;
    i.size = size;
    return i;
}

Instruction Instr::fp_const_load(bool isDouble, VReg xd, int64_t constBits) {
    Instruction i{isDouble ? Op::VMOVSD_RC : Op::VMOVSS_RC};
    i.rd = xd;
    i.imm = constBits;
    i.size = isDouble ? 8 : 4;
    return i;
}

// === XMM/FP Comparison ===

Instruction Instr::vcmp_rrri(bool isDouble, VReg xd, VReg xs1, VReg xs2, AvxPred pred) {
    Instruction i{isDouble ? Op::VCMPSD_RRRI : Op::VCMPSS_RRRI};
    i.rd = xd;
    i.rs1 = xs1;
    i.rs2 = xs2;
    i.imm = static_cast<uint8_t>(pred);
    return i;
}

Instruction Instr::vblendv_rr(Op op, VReg xd, VReg xs1, VReg xs2, VReg mask, uint8_t size) {
    opshape::requireXmmRdRs1(op, "Instr::vblendv_rr");
    Instruction i{op};
    i.rd = xd;
    i.rs1 = xs1;
    i.rs2 = xs2;
    i.rs3 = mask;
    i.size = size;
    return i;
}

// Flag-only: no destination.
Instruction Instr::ucomisd_rr(VReg xs1, VReg xs2) {
    Instruction i{Op::UCOMISD_RR};
    i.rs1 = xs1;
    i.rs2 = xs2;
    return i;
}

Instruction Instr::ucomiss_rr(VReg xs1, VReg xs2) {
    Instruction i{Op::UCOMISS_RR};
    i.rs1 = xs1;
    i.rs2 = xs2;
    return i;
}

// === Conversion ===
//
// A convert CROSSES register files: an int-to-FP one's rd is XMM and its rs1 GPR, an FP-to-int
// one the other way round, as their shapes say.

Instruction Instr::cvtsi2sd(VReg xd, VReg rs) {
    Instruction i{Op::CVTSI2SD_RR};
    i.rd = xd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::cvtsi2ss(VReg xd, VReg rs) {
    Instruction i{Op::CVTSI2SS_RR};
    i.rd = xd;
    i.rs1 = rs;
    return i;
}

// 32-bit source variants: no REX.W, so the source is read as a 32-bit SIGNED
// integer. See the header for which source types are safe and which are not.
Instruction Instr::cvtsi2ss_r32(VReg xd, VReg rs) {
    Instruction i{Op::CVTSI2SS_R32_RR};
    i.rd = xd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::cvtsi2sd_r32(VReg xd, VReg rs) {
    Instruction i{Op::CVTSI2SD_R32_RR};
    i.rd = xd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::cvttsd2si(VReg rd, VReg xs) {
    Instruction i{Op::CVTTSD2SI_RR};
    i.rd = rd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::cvttss2si(VReg rd, VReg xs) {
    Instruction i{Op::CVTTSS2SI_RR};
    i.rd = rd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::cvtss2sd(VReg xd, VReg xs) {
    Instruction i{Op::CVTSS2SD_RR};
    i.rd = xd;
    i.rs1 = xs;
    return i;
}

Instruction Instr::cvtsd2ss(VReg xd, VReg xs) {
    Instruction i{Op::CVTSD2SS_RR};
    i.rd = xd;
    i.rs1 = xs;
    return i;
}

// === GPR <-> XMM Bitcast ===
//
// File-crossing like the converts: the _XR form's rd is the XMM, the _RX form's rs1.

Instruction Instr::movd_xr(VReg xd, VReg rs) {
    Instruction i{Op::MOVD_XR};
    i.rd = xd;      // XMM dest
    i.rs1 = rs;     // GPR source
    return i;
}

Instruction Instr::movd_rx(VReg rd, VReg xs) {
    Instruction i{Op::MOVD_RX};
    i.rd = rd;      // GPR dest
    i.rs1 = xs;     // XMM source
    return i;
}

Instruction Instr::movq_xr(VReg xd, VReg rs) {
    Instruction i{Op::MOVQ_XR};
    i.rd = xd;      // XMM dest
    i.rs1 = rs;     // GPR source
    return i;
}

Instruction Instr::movq_rx(VReg rd, VReg xs) {
    Instruction i{Op::MOVQ_RX};
    i.rd = rd;      // GPR dest
    i.rs1 = xs;     // XMM source
    return i;
}

Instruction Instr::kshiftq(bool right, VReg kd, VReg ks, int count) {
    if (count < 0 || count > 63) throw std::logic_error("Instr::kshiftq: a count of " + std::to_string(count));
    Instruction i{right ? Op::KSHIFTRQ_KKI : Op::KSHIFTLQ_KKI};
    i.rd = kd;
    i.rs1 = ks;
    i.imm = count;
    return i;
}

Instruction Instr::k_rrr(Op op, VReg kd, VReg ks1, VReg ks2) {
    if (op != Op::KANDQ_KKK && op != Op::KANDNQ_KKK && op != Op::KORQ_KKK && op != Op::KXORQ_KKK && op != Op::KNOTQ_KK)
        throw std::logic_error(std::string("Instr::k_rrr: ") + opToString(op) + " is no mask logic op");
    if ((op == Op::KNOTQ_KK) != (ks2 == NO_REG))
        throw std::logic_error("Instr::k_rrr: KNOTQ takes one source, the others two");
    Instruction i{op};
    i.rd = kd;
    i.rs1 = ks1;
    i.rs2 = ks2;
    return i;
}

Instruction Instr::kortest(int lanes, VReg ks1, VReg ks2) {
    if (lanes != 8 && lanes != 16) throw std::logic_error("Instr::kortest: " + std::to_string(lanes) + " lanes");
    Instruction i{lanes == 8 ? Op::KORTESTB_KK : Op::KORTESTW_KK};
    i.rs1 = ks1;
    i.rs2 = ks2;
    return i;
}

Instruction Instr::kmovq_kr(VReg kd, VReg rs) {
    Instruction i{Op::KMOVQ_KR};
    i.rd = kd;      // mask dest
    i.rs1 = rs;     // GPR source
    return i;
}

Instruction Instr::kmovq_rk(VReg rd, VReg ks) {
    Instruction i{Op::KMOVQ_RK};
    i.rd = rd;      // GPR dest
    i.rs1 = ks;     // mask source
    return i;
}

Instruction Instr::kmovq_kk(VReg kd, VReg ks) {
    Instruction i{Op::KMOVQ_KK};
    i.rd = kd;
    i.rs1 = ks;
    return i;
}

// === Conditional Jumps and Control Flow ===

Instruction Instr::je(BasicBlock* target) {
    Instruction i{Op::X86_JE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jne(BasicBlock* target) {
    Instruction i{Op::X86_JNE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jl(BasicBlock* target) {
    Instruction i{Op::X86_JL};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jle(BasicBlock* target) {
    Instruction i{Op::X86_JLE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jg(BasicBlock* target) {
    Instruction i{Op::X86_JG};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jge(BasicBlock* target) {
    Instruction i{Op::X86_JGE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jb(BasicBlock* target) {
    Instruction i{Op::X86_JB};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jbe(BasicBlock* target) {
    Instruction i{Op::X86_JBE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::ja(BasicBlock* target) {
    Instruction i{Op::X86_JA};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jae(BasicBlock* target) {
    Instruction i{Op::X86_JAE};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::jmp(BasicBlock* target) {
    Instruction i{Op::X86_JMP};
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::call_indirect(VReg funcPtrReg, VRegArgs args,
                                 std::vector<const TypeInfo*> argTypes,
                                 VReg result, bool resultIsFP, const TypeInfo* returnType) {
    Instruction i{OpRegistry::CALL_INDIRECT};
    i.rs1 = funcPtrReg;  // Function pointer in rs1
    i.callArgs = std::move(args);
    i.setCallArgTypes(std::move(argTypes));
    i.setCallResult(result);
    i.setCallReturnType(returnType);
    if (resultIsFP) i.setFlag(FLAG_RESULT_FP);
    return i;
}

Instruction Instr::call_r(VReg target) {
    Instruction i{Op::CALL_R};
    i.rd = target;
    return i;
}

Instruction Instr::jmp_r(VReg target) {
    Instruction i{Op::JMP_R};
    i.rd = target;
    return i;
}

Instruction Instr::func_addr(const CallableInfo* callable, VReg rd) {
    Instruction i{OpRegistry::FUNC_ADDR};
    requireLiveCallable(callable, "Instr::func_addr");
    i.setFuncName(qualifiedCallName(callable));
    i.setCallTarget(callable);
    i.rd = rd;
    return i;
}

bool namesCallable(const Instruction& instr) {
    return instr.op == OpRegistry::CALL || instr.op == OpRegistry::TAIL_JMP ||
           instr.op == OpRegistry::FUNC_ADDR;
}

const CallableInfo* callTargetOf(const Instruction& instr, const CallableRegistry& callables) {
    return instr.callTarget() ? instr.callTarget() : callables.resolveCallName(instr.funcName());
}

Instruction Instr::ret() {
    return Instruction{Op::X86_RET};
}

Instruction Instr::ret(VReg value, bool isFP) {
    Instruction i{OpRegistry::RETURN};
    i.setRetValue(value);
    if (isFP) i.setFlag(FLAG_RESULT_FP);
    return i;
}

// === SSA phi (transient) ===
//
// `inputs[i]` flows in from `block->predecessors[i]`; the caller keeps the two in
// step. See the header for the serialization constraint.
Instruction Instr::phi(VReg rd, VRegArgs inputs) {
    Instruction i{OpRegistry::PHI};
    i.rd = rd;
    i.callArgs = std::move(inputs);
    return i;
}

// === SSA spill / reload (transient, in-process only) ===
//
// `size` is deliberately left 0; the header explains why narrowing it is blocked by slot
// coloring.
Instruction Instr::spill(VReg rs, int32_t slot) {
    Instruction i{OpRegistry::SPILL};
    i.rs1 = rs;
    i.size = 0;   // no recorded width (an Instruction's default is 8, which SpillLower reads as one)
    i.setSpillSlot(slot);
    return i;
}

Instruction Instr::reload(VReg rd, int32_t slot) {
    Instruction i{OpRegistry::RELOAD};
    i.rd = rd;
    i.size = 0;
    i.setSpillSlot(slot);
    return i;
}

// === Special ===

Instruction Instr::alloc_locals(size_t stackSize) {
    Instruction i{OpRegistry::ALLOC_LOCALS};
    i.imm = static_cast<int64_t>(stackSize);
    return i;
}

Instruction Instr::copy(VReg rd, VReg rs) {
    Instruction i{Op::COPY};
    i.rd = rd;
    i.rs1 = rs;
    return i;
}

Instruction Instr::reg_move(VReg rd, VReg rs, bool isXmm) {
    return isXmm ? copy(rd, rs) : mov_rr(rd, rs);
}

Instruction Instr::mem_copy(VReg scratch, VReg dst, VReg src, size_t bytes) {
    Instruction mc;
    mc.op  = OpRegistry::MEM_COPY;
    mc.rd  = scratch;                          // scratch temp (DEF) -- GPR / XMM / none
    mc.rs1 = dst;                              // dest address (USE)
    mc.rs2 = src;                              // src address (USE)
    mc.imm = static_cast<int64_t>(bytes);      // byte count
    return mc;
}

Instruction Instr::mem_zero(VReg scratch, VReg dst, size_t bytes) {
    Instruction mz;
    mz.op  = OpRegistry::MEM_ZERO;
    mz.rd  = scratch;                          // scratch temp (DEF) -- GPR / XMM / none
    mz.rs1 = dst;                              // dest address (USE) ; rs2 = none
    mz.imm = static_cast<int64_t>(bytes);      // byte count
    return mz;
}

Instruction Instr::nop() {
    return Instruction{OpRegistry::NOP};
}

Instruction Instr::cmp_ri_jcc(Op fusedOp, VReg rs1, int32_t imm, BasicBlock* target) {
    Instruction i{fusedOp};
    i.rs1 = rs1;
    i.setFusedCmpImm(imm);
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::test_rr_jcc(Op fusedOp, VReg rs1, VReg rs2, BasicBlock* target) {
    Instruction i{fusedOp};
    i.rs1 = rs1;
    i.rs2 = rs2;
    i.setTargetBlock(target);
    return i;
}

Instruction Instr::drop(VReg reg, const TypeInfo* type, int64_t traceSlot) {
    Instruction i{OpRegistry::DROP};
    i.rd = reg;
    i.setDropTypeId(type->typeId);
    i.imm = traceSlot;
    i.setDropType(type);
    return i;
}

Instruction Instr::stack_alloc(int32_t stackOffset, int64_t scopeId, const TypeInfo* type) {
    Instruction i{OpRegistry::STACK_ALLOC};
    i.setMarkerSlotOffset(stackOffset);
    i.setAllocScopeId(scopeId);
    i.setCallArgTypes({ type });  // Carry the type for DE
    return i;
}

Instruction Instr::consume_slot(int32_t stackOffset) {
    Instruction i{OpRegistry::CONSUME_SLOT};
    i.setMarkerSlotOffset(stackOffset);
    return i;
}

Instruction Instr::scope_begin(int64_t scopeId) {
    Instruction i{OpRegistry::SCOPE_BEGIN};
    i.imm = scopeId;
    return i;
}

Instruction Instr::scope_end(int64_t scopeId) {
    Instruction i{OpRegistry::SCOPE_END};
    i.imm = scopeId;
    return i;
}

// === Coroutine Instructions ===

Instruction Instr::coro_yield(VReg rs) {
    Instruction i{OpRegistry::CORO_YIELD};
    i.rs1 = rs;  // Register containing value to yield
    return i;
}

// === Stack Operations ===

Instruction Instr::push_r(VReg rs) {
    Instruction i{Op::PUSH_R};
    i.rs1 = rs;  // Register to push onto stack
    return i;
}

Instruction Instr::pop_r(VReg rd) {
    Instruction i{Op::POP_R};
    i.rd = rd;  // Register to pop into
    return i;
}

// === Debug: Bounds Check ===

Instruction Instr::debug_bounds_check(VReg indexReg, int64_t count) {
    Instruction i{OpRegistry::DEBUG_BOUNDS_CHECK};
    i.rs1 = indexReg;
    i.imm = count;
    return i;
}

// === Super-instruction factories. The Op IDs
// === are runtime-registered, so each call reads the cached OpRegistry
// === static. Not constexpr-eligible.
Instruction Instr::enter_frame() {
    return Instruction{OpRegistry::ENTER_FRAME};
}

Instruction Instr::leave_frame() {
    return Instruction{OpRegistry::LEAVE_FRAME};
}

Instruction Instr::call(const CallableInfo* callable, VRegArgs args,
                        std::vector<TypeInfo::ConstPointer> argTypes,
                        VReg result, bool resultIsFP, int64_t scopeId,
                        TypeInfo::ConstPointer returnTypeOverride) {
    Instruction i{OpRegistry::CALL};
    requireLiveCallable(callable, "Instr::call");
    // funcName: qualified mangled name for debug/profiling
    i.setFuncName(qualifiedCallName(callable));
    i.setCallTarget(callable);
    i.callArgs = std::move(args);
    i.setCallArgTypes(std::move(argTypes));
    i.setCallResult(result);
    i.setAllocScopeId(scopeId);
    i.setCallReturnType(returnTypeOverride ? returnTypeOverride : callable->returnType());
    if (resultIsFP) i.setFlag(FLAG_RESULT_FP);
    return i;
}

