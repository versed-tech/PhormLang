#pragma once

#include <transphorm/instr_encoding.h>
#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/ISymbol.h>
#include <transphorm/type_info.h>

#include <vector>
#include <cstdint>
#include <functional>

// The encoding classes themselves (InstrEncoding) are instr_encoding.h.

// Get the encoding class for an opcode. Derived from opshape::operandShape
// (transphorm/ir_operand_shape.h); validated by the .pmod round-trip.
InstrEncoding getInstrEncoding(Op op);

// ============================================================================
// Serialization API
// ============================================================================

// Serialize a single instruction into the buffer.
// Returns the number of bytes written.
// Callbacks resolve ISymbol -> stringId, TypeInfo* -> typeId, BasicBlock* -> blockIndex.
size_t serializeInstruction(const Instruction& instr, std::vector<uint8_t>& buffer,
    const std::function<uint32_t(ISymbol)>& getStringId,
    const std::function<uint32_t(TypeInfo::ConstPointer)>& getTypeId,
    const std::function<uint32_t(BasicBlock*)>& getBlockIndex);

// Deserialize a single instruction from data at the given offset.
// Advances offset past the consumed bytes.
// Callbacks resolve stringId -> ISymbol, typeId -> TypeInfo*, blockIndex -> BasicBlock*.
Instruction deserializeInstruction(const uint8_t* data, size_t& offset, size_t dataSize,
    const std::function<ISymbol(uint32_t)>& getString,
    const std::function<TypeInfo::ConstPointer(uint32_t)>& resolveTypeId,
    const std::vector<BasicBlock*>& blockPtrs,
    const std::function<const CallableInfo*(ISymbol)>& resolveCallable);

// The operand alternative `in`'s op gives a wire word:
// the wire stores one 32-bit word and, for a SIB form, a scale byte, but no tag. A
// GLOBAL_ADDR / TLS_ADDR also carries its owning `module`; every other op passes ISymbol().
InstrOperand operandFromWire(const Instruction& in, int32_t word, int8_t scale, ISymbol module);

// ---- ASM_BLOCK payload serialization ------------------------------------
// The ASM_BLOCK instruction only carries a payload index ; the payload
// itself (input/output/clobber masks + vreg/phys pairs + inner
// EncoderInstruction list) is emitted as a function-level section so
// that #asm can live inside library modules. module_writer::writeIR
// calls serializeAsmBlockPayload for each entry in fn->asmBlockPayloads
// after the block table ; module_reader mirrors on the read side.
struct AsmBlockPayload;
size_t serializeAsmBlockPayload(const AsmBlockPayload& payload,
                                std::vector<uint8_t>& buffer);
AsmBlockPayload deserializeAsmBlockPayload(const uint8_t* data,
                                           size_t& offset,
                                           size_t dataSize);
