#include <transphorm/ir_serialization.h>

#include <inphorm/phys_reg_set.h>

#include <transphorm/callable_registry.h>
#include <transphorm/field_tag.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_operand_shape.h>
#include <transphorm/module_debug.h>
#include <transphorm/op_registry.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

// ============================================================================
// Opcode -> Encoding Mapping
// ============================================================================

// Production .pmod wire-format category, derived from the unified operand-shape
// authority (opshape::operandShape). The serializer is validated by the .pmod
// write/read round-trip exercised across the suite.
InstrEncoding getInstrEncoding(Op op) {
    opshape::OperandShape sh = opshape::operandShape(op);
    if (!sh.serializable)
        throw std::runtime_error(
            std::string("getInstrEncoding: no serialization encoding for op '")
            + opToString(op)
            + "' — transient op reached the .pmod writer (eliminate it before "
              "serialization)");
    return opshape::deriveEncoding(sh);
}

// The prefix record of a masked op: this value where an opcode is
// read, then the mask register and the EVEX operand bits, then the instruction as usual. An
// unmasked instruction has no record, so its wire form is what it always was. No opcode, IR
// pseudo-ops included, reaches it (serializeInstruction checks).
constexpr SerializedOp kSerializedEvexOperands = UINT16_MAX;

// ============================================================================
// Serialization Helpers
// ============================================================================

namespace {

template<typename T>
void writeVal(std::vector<uint8_t>& buf, T val) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template<typename T>
T readVal(const uint8_t* data, size_t& offset, size_t dataSize) {
    if (offset + sizeof(T) > dataSize) {
        throw std::runtime_error("IR deserialize: unexpected end of data");
    }
    T val;
    std::memcpy(&val, data + offset, sizeof(T));
    offset += sizeof(T);
    return val;
}

// A VReg is never copied byte for byte: its bit-field layout is the compiler's.
// It crosses into the wire form only through vregPack / vregUnpack (vreg.h).
template<> void writeVal<VReg>(std::vector<uint8_t>& buf, VReg val) = delete;
template<> VReg readVal<VReg>(const uint8_t* data, size_t& offset, size_t dataSize) = delete;

void writeVReg(std::vector<uint8_t>& buf, VReg v) {
    writeVal<uint32_t>(buf, vregPack(v));
}

VReg readVReg(const uint8_t* data, size_t& offset, size_t dataSize) {
    return vregUnpack(readVal<uint32_t>(data, offset, dataSize));
}

// A register set as its two 64-bit words, low first.
void writeRegSet(std::vector<uint8_t>& buf, PhysRegSet s) {
    writeVal<uint64_t>(buf, s.lo);
    writeVal<uint64_t>(buf, s.hi);
}

PhysRegSet readRegSet(const uint8_t* data, size_t& offset, size_t dataSize) {
    PhysRegSet s;
    s.lo = readVal<uint64_t>(data, offset, dataSize);
    s.hi = readVal<uint64_t>(data, offset, dataSize);
    return s;
}

} // anonymous namespace

// Whether an encoding writes `Instruction::size`. One that does not reads it back as the default
// 8, so an instruction narrower than that would come back WIDER from a pmod (`mov eax, -1` as
// `mov rax, -1`) -- different upper bits, in every warm build.
static bool encodingCarriesSize(InstrEncoding enc) {
    switch (enc) {
        case InstrEncoding::ENC_RD_SIZED: case InstrEncoding::ENC_RD_RS1_SIZED:
        case InstrEncoding::ENC_RD_RS1_RS2_SIZED: case InstrEncoding::ENC_RD_IMM_SIZED:
        case InstrEncoding::ENC_RS1_IMM_SIZED: case InstrEncoding::ENC_RD_RS1_IMM_SIZED:
        case InstrEncoding::ENC_CALL: case InstrEncoding::ENC_CALL_INDIRECT:
        case InstrEncoding::ENC_MEM: case InstrEncoding::ENC_ARITH_RM:
        case InstrEncoding::ENC_ARITH_RM_IMM:
        case InstrEncoding::ENC_RS1_DISP_BLOCK: case InstrEncoding::ENC_RS1_RS2_BLOCK:
        case InstrEncoding::ENC_SWITCH_BR: case InstrEncoding::ENC_ASM_BLOCK:
        case InstrEncoding::ENC_RS1_RS2_RS3_SIZED: case InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED:
            return true;
        case InstrEncoding::ENC_NONE: case InstrEncoding::ENC_RD: case InstrEncoding::ENC_RS1:
        case InstrEncoding::ENC_RD_RS1: case InstrEncoding::ENC_RD_RS1_RS2:
        case InstrEncoding::ENC_RD_RS1_RS2_IMM: case InstrEncoding::ENC_RD_IMM:
        case InstrEncoding::ENC_RS1_IMM: case InstrEncoding::ENC_RD_RS1_DISP:
        case InstrEncoding::ENC_RD_DISP: case InstrEncoding::ENC_BLOCK: case InstrEncoding::ENC_IMM:
        case InstrEncoding::ENC_RD_RS1_FLAGS: case InstrEncoding::ENC_RD_RS1_IMM_FLAGS:
        case InstrEncoding::ENC_RD_RS1_RS2_FLAGS: case InstrEncoding::ENC_RD_RS1_RS2_IMM_FLAGS:
        case InstrEncoding::ENC_RETURN: case InstrEncoding::ENC_FUNC_NAME_RD:
        case InstrEncoding::ENC_RD_IMM_DISP:
            return false;
        default:
            throw std::runtime_error("encodingCarriesSize: unlisted InstrEncoding "
                                     + std::to_string(static_cast<int>(enc)));
    }
}

// ============================================================================
// The operand's wire form
// ============================================================================
// The wire keeps one 32-bit word (and, for a SIB form, a scale byte) where the encoder's
// `disp` sits. No tag goes with it: the op says which alternative the word
// is, so the reader rebuilds exactly the one the writer had.

[[noreturn]] static void throwOperandWire(const Instruction& in, const char* why) {
    throw std::runtime_error(std::string("ir_serialization: ") + why + ": " + renderInstr(in));
}

static int32_t operandWord(const Instruction& in) {
    if (const OpndAddr* a = in.operandIf<OpndAddr>()) {
        if (a->seg != 0) throwOperandWire(in, "a segment override has no wire form");
        return a->disp;
    }
    if (const OpndGlobal* g = in.operandIf<OpndGlobal>()) return g->offset;
    if (const OpndTls* t = in.operandIf<OpndTls>())       return t->offset;
    if (const OpndRodata* r = in.operandIf<OpndRodata>()) return r->offset;
    if (const OpndMarker* m = in.operandIf<OpndMarker>()) return m->offset;
    if (const OpndFusedCmp* f = in.operandIf<OpndFusedCmp>()) return f->imm;
    // A slot is resolved by FrameFinalize, a spill slot by spill-slot lowering, a reloc id by the
    // emit lowering -- all before a module is written. A DROP never reaches a module.
    throwOperandWire(in, "an operand with no wire form reached the serializer");
}

static int8_t operandScale(const Instruction& in) {
    return operandAs<OpndAddr>(in, "a register address (the SIB wire form)").scale;
}

// The segment ops' owning module, written right after their word: the one other half
// of an operand the wire carries.
static ISymbol segmentModule(const Instruction& in) {
    if (const OpndGlobal* g = in.operandIf<OpndGlobal>()) return g->module;
    return operandAs<OpndTls>(in, "a TLS address").module;
}

// A CALL's argument types carry their own count: after CC lowering `callArgs` holds only the
// register arguments, so a stack argument's type lies past its end.
//
// Every type, null included, goes through the id callbacks: the module format owns the
// null sentinel (TYPE_NULLPTR), and id 0 is `void`, which is a real type here -- a CALL's
// void return and a nullary call's void argument sentinel.
static void writeCallArgTypes(const Instruction& in, std::vector<uint8_t>& buffer,
    const std::function<uint32_t(TypeInfo::ConstPointer)>& getTypeId)
{
    writeVal(buffer, static_cast<uint16_t>(in.callArgTypes().size()));
    for (TypeInfo::ConstPointer t : in.callArgTypes())
        writeVal(buffer, getTypeId(t));
}

static void readCallArgTypes(Instruction& in, const uint8_t* data, size_t& offset, size_t dataSize,
    const std::function<TypeInfo::ConstPointer(uint32_t)>& resolveTypeId)
{
    CallArgTypes& types = in.needCallData().argTypes;
    types.resize(readVal<uint16_t>(data, offset, dataSize));
    for (TypeInfo::ConstPointer& t : types)
        t = resolveTypeId(readVal<uint32_t>(data, offset, dataSize));
}

// `scale` is the SIB byte for the encodings that carry one, 0 otherwise; `module` is the
// owner a GLOBAL_ADDR / TLS_ADDR read from the wire, empty for every other op.
InstrOperand operandFromWire(const Instruction& in, int32_t word, int8_t scale, ISymbol module) {
    const Op op = in.op;
    if (op == OpRegistry::GLOBAL_ADDR) return OpndGlobal{module, word};
    if (op == OpRegistry::TLS_ADDR)    return OpndTls{module, word};
    if (op == OpRegistry::RODATA_ADDR) return OpndRodata{word};
    if (op == OpRegistry::STACK_ALLOC || op == OpRegistry::CONSUME_SLOT) return OpndMarker{word};
    if (isFusedCmpRiJcc(op)) return OpndFusedCmp{word};
    return OpndAddr{word, scale};   // a slot never reaches the wire: operandWord refuses it
}

// ============================================================================
// serializeInstruction
// ============================================================================

size_t serializeInstruction(const Instruction& instr, std::vector<uint8_t>& buffer,
    const std::function<uint32_t(ISymbol)>& getStringId,
    const std::function<uint32_t(TypeInfo::ConstPointer)>& getTypeId,
    const std::function<uint32_t(BasicBlock*)>& getBlockIndex)
{
    size_t startSize = buffer.size();

    // OpRegistry::PHI is in-process only — by the time a function reaches the
    // serializer, SSA destruction must have lowered every phi into edge-placed parallel copies. A phi
    // here means the SSA pipeline didn't run to completion before the
    // module write — that's a bug, not a partial-IR shape we should
    // tolerate.
    if (instr.op == OpRegistry::PHI) {
        throw std::runtime_error(
            "ir_serialization: OpRegistry::PHI reached serializer — SSA destruction "
            "did not run before module write.");
    }

    // OpRegistry::SPILL / OpRegistry::RELOAD are in-process only -- spill-slot
    // lowering turns them into MOV_MR / MOV_RM with concrete frame offsets
    // once the final stack layout is known. Reaching the serializer means
    // that lowering didn't run.
    if (instr.op == OpRegistry::SPILL || instr.op == OpRegistry::RELOAD) {
        throw std::runtime_error(
            "ir_serialization: OpRegistry::SPILL/RELOAD reached serializer — "
            "spill-slot lowering did not run before module "
            "write.");
    }

    SerializedOp opByte = static_cast<SerializedOp>(instr.op);
    if (opByte == kSerializedEvexOperands)
        throw std::runtime_error("ir_serialization: op " + std::string(opToString(instr.op)) +
                                 " has the masked-op prefix record's value");
    if (instr.mask != NO_REG || instr.evexBits != 0) {
        writeVal(buffer, kSerializedEvexOperands);
        writeVReg(buffer, instr.mask);
        writeVal(buffer, instr.evexBits);
    }
    writeVal(buffer, opByte);

    InstrEncoding enc = getInstrEncoding(instr.op);
    // Serialization must not change what an instruction does. A width the encoding cannot carry
    // is a shape that should declare `size` (ir_operand_shape.cpp), not something to drop.
    if (instr.size != 8 && !encodingCarriesSize(enc)) {
        throw std::runtime_error("ir_serialization: `" + renderInstr(instr) + "` has size "
            + std::to_string(static_cast<unsigned>(instr.size)) + " but its encoding (op "
            + opToString(instr.op) + ") does not carry a size; it would read back as 8. "
              "Declare `size` in its operand shape.");
    }

    switch (enc) {
        case InstrEncoding::ENC_NONE:
            // Just the opcode
            break;

        case InstrEncoding::ENC_RD:
            writeVReg(buffer, instr.rd);
            break;

        case InstrEncoding::ENC_RS1:
            writeVReg(buffer, instr.rs1);
            break;

        case InstrEncoding::ENC_RD_RS1:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_RD_IMM:
            writeVReg(buffer, instr.rd);
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_RS1_IMM:
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, instr.imm);
            break;

        // Sized variants: arith / bitwise / shift / cmp / test / unary ops
        // carry sized-int info in `size` (1/2/4/8) and `flags` (FLAG_SIGNED).
        // Both fields round-trip so the JIT and interpreter pick the
        // matching x86 width on the load side. Only the ops that need it
        // route through these encodings — MOV_RR / SETcc / POP_R / etc.
        // stay on the unsized variants.
        case InstrEncoding::ENC_RD_SIZED:
            writeVReg(buffer, instr.rd);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_RS1_SIZED:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_SIZED:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_IMM_SIZED:
            writeVReg(buffer, instr.rd);
            writeVal(buffer, instr.imm);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RS1_IMM_SIZED:
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, instr.imm);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_RS1_IMM_SIZED:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, instr.imm);
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_RS1_DISP:
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, operandWord(instr));
            break;

        case InstrEncoding::ENC_RD_DISP:
            writeVReg(buffer, instr.rd);
            writeVal(buffer, operandWord(instr));
            // GLOBAL_ADDR's disp is MODULE-LOCAL, portable only
            // when paired with its owning-module identity -- the resolver adds
            // base[globalModule]+disp. Persist globalModule so a warm-loaded / on-demand-served
            // body resolves against the right module block instead of base[NO_MODULE]=0 (which
            // reads a neighbouring block's bytes). RODATA_ADDR shares this encoding but has no
            // owning module.
            // TLS_ADDR shares the encoding and the reasoning exactly, against
            // tlsBase[] instead of base[]: its disp is module-local too, so
            // dropping the owner here would resolve an imported module's
            // threadlocal against the consumer's own slice of the block.
            if (instr.op == OpRegistry::GLOBAL_ADDR || instr.op == OpRegistry::TLS_ADDR)
                writeVal(buffer, getStringId(segmentModule(instr)));
            break;

        case InstrEncoding::ENC_BLOCK:
            writeVal(buffer, getBlockIndex(instr.targetBlock()));
            break;

        case InstrEncoding::ENC_IMM:
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_CALL:
        case InstrEncoding::ENC_CALL_INDIRECT: {
            const bool direct = enc == InstrEncoding::ENC_CALL;
            writeVal(buffer, instr.flags);
            // `size` carries the narrow-int return width IRGen stamped
            // (stampCallReturnCanon); with FLAG_SIGNED it is the whole
            // record of how a sub-8-byte result must be extended, since
            // there is no MOVX instruction after the call to
            // carry it. Dropping it here silently degrades an imported
            // module's calls to size 0 (= no extension) while a
            // script-compiled call keeps working -- see the io_select
            // Message/Timeout sentinels.
            writeVal(buffer, instr.size);
            if (direct) writeVal(buffer, getStringId(instr.funcName()));
            else writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.callResult());
            uint16_t argCount = static_cast<uint16_t>(instr.callArgs.size());
            writeVal(buffer, argCount);
            for (uint16_t i = 0; i < argCount; i++) {
                writeVReg(buffer, instr.callArgs[i]);
            }
            writeCallArgTypes(instr, buffer, getTypeId);
            writeVal(buffer, instr.xmmArgMask);
            writeVal(buffer, instr.allocScopeId());
            writeVal(buffer, getTypeId(instr.callReturnType()));   // null too: see writeCallArgTypes
            writeVal(buffer, instr.numStackArgs());
            break;
        }

        case InstrEncoding::ENC_MEM:
            writeVal(buffer, instr.flags);
            writeVal(buffer, instr.size);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, operandWord(instr));
            // rs2 (index reg) + scale: the SIB half of [base + index*scale +
            // disp] memory operands produced by the address-mode folding pass.
            // NO_REG / 0 for the common base+disp form.
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, operandScale(instr));
            writeFieldTag(buffer, instr.fieldTag());
            break;

        case InstrEncoding::ENC_ARITH_RM:
        case InstrEncoding::ENC_ARITH_RM_IMM:
            // rd = rs1 OP [rs2(base) + rs3(index)*scale + disp]; the _IMM form adds the
            // immediate that memory-destination ops carry as their only source.
            writeVal(buffer, instr.flags);
            writeVal(buffer, instr.size);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVReg(buffer, instr.rs3);
            writeVal(buffer, operandScale(instr));
            writeVal(buffer, operandWord(instr));
            if (enc == InstrEncoding::ENC_ARITH_RM_IMM) writeVal(buffer, instr.imm);
            writeFieldTag(buffer, instr.fieldTag());
            break;

        case InstrEncoding::ENC_RS1_RS2_RS3_SIZED:
            writeVal(buffer, instr.flags);
            writeVal(buffer, instr.size);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVReg(buffer, instr.rs3);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED:
            writeVal(buffer, instr.flags);
            writeVal(buffer, instr.size);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_RD_RS1_FLAGS:
            writeVal(buffer, instr.flags);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_FLAGS:
            writeVal(buffer, instr.flags);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM_FLAGS:
            writeVal(buffer, instr.flags);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_RD_RS1_IMM_FLAGS:
            writeVal(buffer, instr.flags);
            writeVReg(buffer, instr.rd);
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, instr.imm);
            break;

        case InstrEncoding::ENC_RETURN:
            writeVal(buffer, instr.flags);
            writeVReg(buffer, instr.retValue());
            break;

        case InstrEncoding::ENC_FUNC_NAME_RD:
            writeVal(buffer, getStringId(instr.funcName()));
            writeVReg(buffer, instr.rd);
            break;

        // Both block-targeted encodings serve the peephole-fused JCC ops
        // (CMP_RI_J* / TEST_RR_J*), and the JIT picks an x86 cmp / test
        // width from instr.size (gprOpName). Round-trip size + flags so
        // an imported pmod doesn't lose the operand width established by
        // the source CMP_RI / TEST_RR before the fusion.
        case InstrEncoding::ENC_RS1_DISP_BLOCK:
            writeVReg(buffer, instr.rs1);
            writeVal(buffer, operandWord(instr));
            writeVal(buffer, getBlockIndex(instr.targetBlock()));
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RS1_RS2_BLOCK:
            writeVReg(buffer, instr.rs1);
            writeVReg(buffer, instr.rs2);
            writeVal(buffer, getBlockIndex(instr.targetBlock()));
            writeVal(buffer, instr.size);
            writeVal(buffer, instr.flags);
            break;

        case InstrEncoding::ENC_RD_IMM_DISP:
            // DROP, this encoding's only op, never reaches a module: expandDropsToCalls
            // replaces every one before the backend.
            throw std::runtime_error("serializeInstruction: a DROP reached the serializer: " +
                                     renderInstr(instr));

        case InstrEncoding::ENC_SWITCH_BR:
            writeVReg(buffer, instr.rs1);
            // The scrutinee width: lower_switch_br compares at it, so a switch on an int with
            // a negative case read back at 8 would compare a sign-extended imm against a
            // zero-extended scrutinee and miss the case.
            writeVal(buffer, instr.size);
            writeVal(buffer, getBlockIndex(instr.targetBlock()));
            writeVal(buffer, static_cast<uint32_t>(instr.switchCases().size()));
            for (const auto& c : instr.switchCases()) {
                writeVal(buffer, c.caseValue);
                writeVal(buffer, getBlockIndex(c.target));
            }
            break;

        case InstrEncoding::ENC_ASM_BLOCK:
            // Inline-asm block : only the payload index is per-instr.
            // Payload itself is a function-level section (see
            // serializeAsmBlockPayload / deserializeAsmBlockPayload
            // called from module_writer::writeIR / module_reader).
            writeVal(buffer, static_cast<uint32_t>(instr.asmBlockPayloadIdx()));
            writeVal(buffer, instr.size);
            break;
    }

    return buffer.size() - startSize;
}

// ============================================================================
// deserializeInstruction
// ============================================================================

Instruction deserializeInstruction(const uint8_t* data, size_t& offset, size_t dataSize,
    const std::function<ISymbol(uint32_t)>& getString,
    const std::function<TypeInfo::ConstPointer(uint32_t)>& resolveTypeId,
    const std::vector<BasicBlock*>& blockPtrs,
    const std::function<const CallableInfo*(ISymbol)>& /*resolveCallable*/)
{
    Instruction instr;

    SerializedOp opByte = readVal<SerializedOp>(data, offset, dataSize);
    if (opByte == kSerializedEvexOperands) {   // a masked op's prefix record
        instr.mask = readVReg(data, offset, dataSize);
        instr.evexBits = readVal<uint8_t>(data, offset, dataSize);
        opByte = readVal<SerializedOp>(data, offset, dataSize);
    }
    instr.op = static_cast<Op>(opByte);

    InstrEncoding enc = getInstrEncoding(instr.op);

    // A block operand: UINT32_MAX is the writer's "no target"; any other index must name one
    // of this function's blocks, or the module is corrupt.
    auto blockAt = [&](uint32_t idx) -> BasicBlock* {
        if (idx == UINT32_MAX) return nullptr;
        if (idx >= blockPtrs.size()) {
            throw std::runtime_error("deserializeInstruction: " + std::string(opToString(instr.op))
                + " targets block " + std::to_string(idx) + " of " + std::to_string(blockPtrs.size()));
        }
        return blockPtrs[idx];
    };
    // A call's arguments onward, after its target: result, args, arg types, XMM mask, alloc
    // scope; then the return type; then the stack-arg count.
    auto readCallTail = [&]() {
        instr.setCallResult(readVReg(data, offset, dataSize));
        uint16_t argCount = readVal<uint16_t>(data, offset, dataSize);
        instr.callArgs.resize(argCount);
        for (uint16_t i = 0; i < argCount; i++) {
            instr.callArgs[i] = readVReg(data, offset, dataSize);
        }
        readCallArgTypes(instr, data, offset, dataSize, resolveTypeId);
        instr.xmmArgMask = readVal<uint16_t>(data, offset, dataSize);
        instr.setAllocScopeId(readVal<int64_t>(data, offset, dataSize));
        instr.setCallReturnType(resolveTypeId(readVal<uint32_t>(data, offset, dataSize)));
        instr.setNumStackArgs(readVal<uint32_t>(data, offset, dataSize));
    };

    switch (enc) {
        case InstrEncoding::ENC_NONE:
            break;

        case InstrEncoding::ENC_RD:
            instr.rd = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RS1:
            instr.rs1 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_IMM:
            instr.rd = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RS1_IMM:
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_SIZED:
            instr.rd = readVReg(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_SIZED:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_SIZED:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_IMM_SIZED:
            instr.rd = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RS1_IMM_SIZED:
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_IMM_SIZED:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_DISP:
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.setOperand(operandFromWire(instr, readVal<int32_t>(data, offset, dataSize), 0, ISymbol()));
            break;

        case InstrEncoding::ENC_RD_DISP:
            instr.rd = readVReg(data, offset, dataSize);
            {
                const int32_t word = readVal<int32_t>(data, offset, dataSize);
                // Recover the owning-module identity (see the
                // serializer note) so base[module]+disp resolves the module-local disp.
                ISymbol module;
                if (instr.op == OpRegistry::GLOBAL_ADDR || instr.op == OpRegistry::TLS_ADDR)
                    module = getString(readVal<uint32_t>(data, offset, dataSize));
                instr.setOperand(operandFromWire(instr, word, 0, module));
            }
            break;

        case InstrEncoding::ENC_BLOCK:
            instr.setTargetBlock(blockAt(readVal<uint32_t>(data, offset, dataSize)));
            break;

        case InstrEncoding::ENC_IMM:
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_CALL: {
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            uint32_t nameId = readVal<uint32_t>(data, offset, dataSize);
            instr.setFuncName(getString(nameId));
            // callTarget is resolved later, by the consumer that links the body
            // (not here, because cached module IR must not hold pointers into
            // one Runtime's registry)
            readCallTail();
            break;
        }

        case InstrEncoding::ENC_CALL_INDIRECT:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            readCallTail();
            break;

        case InstrEncoding::ENC_MEM:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            {
                const int32_t word = readVal<int32_t>(data, offset, dataSize);
                instr.rs2 = readVReg(data, offset, dataSize);
                instr.setOperand(operandFromWire(instr, word, readVal<int8_t>(data, offset, dataSize), ISymbol()));
            }
            instr.setFieldTag(readFieldTag(data, offset, dataSize));
            break;

        case InstrEncoding::ENC_ARITH_RM:
        case InstrEncoding::ENC_ARITH_RM_IMM:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.rs3 = readVReg(data, offset, dataSize);
            {
                const int8_t scale = readVal<int8_t>(data, offset, dataSize);
                instr.setOperand(operandFromWire(instr, readVal<int32_t>(data, offset, dataSize), scale, ISymbol()));
            }
            if (enc == InstrEncoding::ENC_ARITH_RM_IMM) instr.imm = readVal<int64_t>(data, offset, dataSize);
            instr.setFieldTag(readFieldTag(data, offset, dataSize));
            break;

        case InstrEncoding::ENC_RS1_RS2_RS3_SIZED:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.rs3 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM_SIZED:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_FLAGS:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_FLAGS:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_RS2_IMM_FLAGS:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RD_RS1_IMM_FLAGS:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.rd = readVReg(data, offset, dataSize);
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.imm = readVal<int64_t>(data, offset, dataSize);
            break;

        case InstrEncoding::ENC_RETURN:
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            instr.setRetValue(readVReg(data, offset, dataSize));
            break;

        case InstrEncoding::ENC_FUNC_NAME_RD: {
            uint32_t nameId = readVal<uint32_t>(data, offset, dataSize);
            instr.setFuncName(getString(nameId));
            instr.rd = readVReg(data, offset, dataSize);
            break;
        }

        case InstrEncoding::ENC_RS1_DISP_BLOCK: {
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.setOperand(operandFromWire(instr, readVal<int32_t>(data, offset, dataSize), 0, ISymbol()));
            instr.setTargetBlock(blockAt(readVal<uint32_t>(data, offset, dataSize)));
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;
        }

        case InstrEncoding::ENC_RS1_RS2_BLOCK: {
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.rs2 = readVReg(data, offset, dataSize);
            instr.setTargetBlock(blockAt(readVal<uint32_t>(data, offset, dataSize)));
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.flags = readVal<InstrFlagBits>(data, offset, dataSize);
            break;
        }

        case InstrEncoding::ENC_RD_IMM_DISP:
            // DROP, this encoding's only op: never written, so a module holding one is corrupt.
            throw std::runtime_error("deserializeInstruction: a DROP in a module's IR");

        case InstrEncoding::ENC_SWITCH_BR: {
            instr.rs1 = readVReg(data, offset, dataSize);
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            instr.setTargetBlock(blockAt(readVal<uint32_t>(data, offset, dataSize)));
            uint32_t caseCount = readVal<uint32_t>(data, offset, dataSize);
            SwitchCaseVec cases;
            cases.reserve(caseCount);
            for (uint32_t i = 0; i < caseCount; ++i) {
                int64_t caseValue = readVal<int64_t>(data, offset, dataSize);
                cases.push_back({caseValue, blockAt(readVal<uint32_t>(data, offset, dataSize))});
            }
            instr.setSwitchCases(std::move(cases));
            break;
        }

        case InstrEncoding::ENC_ASM_BLOCK: {
            uint32_t idx = readVal<uint32_t>(data, offset, dataSize);
            instr.setAsmBlockPayloadIdx(static_cast<int>(idx));
            instr.size = readVal<uint8_t>(data, offset, dataSize);
            break;
        }
    }

    return instr;
}

// ============================================================================
// ASM_BLOCK payload serialization
// ============================================================================
//
// Wire form (per payload) : the 6 mask u32s + clobberFlags u8, then 8
// length-prefixed vectors (input/output vreg + phys pairs for GPR and
// XMM), then a length-prefixed EncoderInstruction list. The inner
// EncoderInstruction list is the encoder's flat view -- no
// BasicBlock*, no callTarget, no switchCases. Compiler-side fields on
// the outer Instruction (allocScopeId etc.) never appear inside an
// ASM block. Written per-function inline right after the block table
// (see module_writer / module_reader), not as a top-level pmod
// section : #asm blocks don't share payloads across functions.

namespace {
    template<typename T>
    void writeVec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
        writeVal(buf, static_cast<uint32_t>(v.size()));
        for (const auto& x : v) writeVal(buf, x);
    }

    template<typename T>
    std::vector<T> readVec(const uint8_t* data, size_t& offset, size_t dataSize) {
        uint32_t n = readVal<uint32_t>(data, offset, dataSize);
        std::vector<T> v;
        v.reserve(n);
        for (uint32_t i = 0; i < n; ++i) v.push_back(readVal<T>(data, offset, dataSize));
        return v;
    }

    void writeEncoderInstr(std::vector<uint8_t>& buf, const EncoderInstruction& e) {
        writeVal(buf, static_cast<SerializedOp>(e.op));
        writeVReg(buf, e.rd);
        writeVReg(buf, e.rs1);
        writeVReg(buf, e.rs2);
        writeVReg(buf, e.rs3);
        writeVal(buf, e.flags);
        writeVal(buf, e.size);
        writeVal(buf, e.scale);
        writeVal(buf, e.disp);
        writeVal(buf, e.segOverride);   // `gs:[...]` -- without it a module's #asm reads linear [x]
        writeVal(buf, e.imm);
        writeVal(buf, e.xmmArgMask);
    }

    EncoderInstruction readEncoderInstr(const uint8_t* data, size_t& offset, size_t dataSize) {
        EncoderInstruction e{};
        e.op         = static_cast<Op>(readVal<SerializedOp>(data, offset, dataSize));
        e.rd         = readVReg(data, offset, dataSize);
        e.rs1        = readVReg(data, offset, dataSize);
        e.rs2        = readVReg(data, offset, dataSize);
        e.rs3        = readVReg(data, offset, dataSize);
        e.flags      = readVal<uint32_t>(data, offset, dataSize);
        e.size       = readVal<uint8_t>(data, offset, dataSize);
        e.scale      = readVal<int8_t>(data, offset, dataSize);
        e.disp       = readVal<int32_t>(data, offset, dataSize);
        e.segOverride = readVal<uint8_t>(data, offset, dataSize);
        e.imm        = readVal<int64_t>(data, offset, dataSize);
        e.xmmArgMask = readVal<uint16_t>(data, offset, dataSize);
        return e;
    }
} // namespace

size_t serializeAsmBlockPayload(const AsmBlockPayload& p,
                                std::vector<uint8_t>& buffer) {
    size_t startSize = buffer.size();

    writeRegSet(buffer, p.inputs);
    writeRegSet(buffer, p.outputs);
    writeRegSet(buffer, p.clobbers);
    writeVal(buffer, static_cast<uint8_t>(p.clobberFlags ? 1 : 0));
    writeVal(buffer, static_cast<uint8_t>(p.isPinMode ? 1 : 0));
    // An atomic module's ordering lives here: dropped, a pmod's ordered loads would order
    // nothing again (paired with the read below).
    writeVal(buffer, static_cast<uint8_t>(p.clobbersMemory ? 1 : 0));

    writeVec(buffer, p.inputVregsGPR);
    writeVec(buffer, p.inputPhysGPR);
    writeVec(buffer, p.inputVregsXMM);
    writeVec(buffer, p.inputPhysXMM);
    writeVec(buffer, p.outputVregsGPR);
    writeVec(buffer, p.outputPhysGPR);
    // Paired with the read below. Written even though the marshal is emitted at IRGen time, so a
    // round-tripped payload is never silently missing a field its owner treats as load-bearing.
    writeVec(buffer, p.outputWidthGPR);
    writeVec(buffer, p.outputVregsXMM);
    writeVec(buffer, p.outputPhysXMM);
    // PHORM_VERIFY's exemption, so a .pmod function's final-IR check agrees with a fresh compile's.
    writeVec(buffer, p.equalInputPinPairs);

    // Declared memory-access ranges. Vector length + per-range
    // (baseVreg : i32, byteCount : i64). Empty vectors preserve the
    // wildcard-clobber fallback in MemorySSA on the read side.
    writeVal(buffer, static_cast<uint32_t>(p.memReadRanges.size()));
    for (const auto& r : p.memReadRanges) {
        writeVal(buffer, static_cast<int32_t>(r.baseVreg));
        writeVal(buffer, r.byteCount);
    }
    writeVal(buffer, static_cast<uint32_t>(p.memWriteRanges.size()));
    for (const auto& r : p.memWriteRanges) {
        writeVal(buffer, static_cast<int32_t>(r.baseVreg));
        writeVal(buffer, r.byteCount);
    }

    writeVal(buffer, static_cast<uint32_t>(p.instructions.size()));
    for (const auto& e : p.instructions) writeEncoderInstr(buffer, e);

    // The named callees: (inner index, name bytes) -- the name, not the id, is what crosses a
    // registry. Length-prefixed bytes: the payload has no string table of its own.
    writeVal(buffer, static_cast<uint32_t>(p.callees.size()));
    for (const auto& [idx, name] : p.callees) {
        writeVal(buffer, idx);
        const char* s = name.c_str();
        const uint32_t n = static_cast<uint32_t>(std::strlen(s));
        writeVal(buffer, n);
        buffer.insert(buffer.end(), s, s + n);
    }

    return buffer.size() - startSize;
}

AsmBlockPayload deserializeAsmBlockPayload(const uint8_t* data,
                                           size_t& offset,
                                           size_t dataSize) {
    AsmBlockPayload p;

    p.inputs         = readRegSet(data, offset, dataSize);
    p.outputs        = readRegSet(data, offset, dataSize);
    p.clobbers       = readRegSet(data, offset, dataSize);
    p.clobberFlags   = readVal<uint8_t>(data, offset, dataSize) != 0;
    p.isPinMode      = readVal<uint8_t>(data, offset, dataSize) != 0;
    p.clobbersMemory = readVal<uint8_t>(data, offset, dataSize) != 0;   // paired with the write above

    p.inputVregsGPR  = readVec<int>(data, offset, dataSize);
    p.inputPhysGPR   = readVec<uint8_t>(data, offset, dataSize);
    p.inputVregsXMM  = readVec<int>(data, offset, dataSize);
    p.inputPhysXMM   = readVec<uint8_t>(data, offset, dataSize);
    p.outputVregsGPR = readVec<int>(data, offset, dataSize);
    p.outputPhysGPR  = readVec<uint8_t>(data, offset, dataSize);
    p.outputWidthGPR = readVec<uint8_t>(data, offset, dataSize);   // paired with the write above
    p.outputVregsXMM = readVec<int>(data, offset, dataSize);
    p.outputPhysXMM  = readVec<uint8_t>(data, offset, dataSize);
    p.equalInputPinPairs = readVec<uint32_t>(data, offset, dataSize);   // paired with the write above

    // Declared memory-access ranges (matches the serialize order).
    uint32_t nRead = readVal<uint32_t>(data, offset, dataSize);
    p.memReadRanges.reserve(nRead);
    for (uint32_t i = 0; i < nRead; ++i) {
        AsmMemRange r;
        r.baseVreg  = static_cast<int>(readVal<int32_t>(data, offset, dataSize));
        r.byteCount = readVal<int64_t>(data, offset, dataSize);
        p.memReadRanges.push_back(r);
    }
    uint32_t nWrite = readVal<uint32_t>(data, offset, dataSize);
    p.memWriteRanges.reserve(nWrite);
    for (uint32_t i = 0; i < nWrite; ++i) {
        AsmMemRange r;
        r.baseVreg  = static_cast<int>(readVal<int32_t>(data, offset, dataSize));
        r.byteCount = readVal<int64_t>(data, offset, dataSize);
        p.memWriteRanges.push_back(r);
    }

    uint32_t nInstr = readVal<uint32_t>(data, offset, dataSize);
    p.instructions.reserve(nInstr);
    for (uint32_t i = 0; i < nInstr; ++i) {
        p.instructions.push_back(readEncoderInstr(data, offset, dataSize));
    }

    const uint32_t nCallees = readVal<uint32_t>(data, offset, dataSize);
    p.callees.reserve(nCallees);
    for (uint32_t i = 0; i < nCallees; ++i) {
        const uint32_t idx = readVal<uint32_t>(data, offset, dataSize);
        const uint32_t n = readVal<uint32_t>(data, offset, dataSize);
        if (offset + n > dataSize)
            throw std::runtime_error("deserializeAsmBlockPayload: a callee name runs past the payload");
        p.callees.push_back({idx, ISymbol::intern(std::string(reinterpret_cast<const char*>(data + offset), n))});
        offset += n;
    }

    return p;
}
