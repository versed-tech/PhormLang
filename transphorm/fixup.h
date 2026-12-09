#pragma once

// ============================================================================
// Address fixups -- the bytes whose value is where something landed.
// ============================================================================
//
// LLVM's MC model (llvm/include/llvm/MC/MCFixup.h): the encoder writes an operand it
// cannot know yet as zero and records a fixup -- where the field is, how wide, and what it
// addresses. Two consumers read the same list: the JIT resolves each at placement
// (applyJitFixups, and Pass 4 for a callee), and an object writer turns each into a
// relocation against a symbol. Nothing bakes an address into an instruction before that.
//
// What a field addresses is RelocTarget, a discriminated union whose alternatives are the
// instruction operands that carry the same meaning (ir_instruction.h), plus the direct
// callee, which rides on a CALL_R / JMP_R's imm. Every std::visit over it names every
// alternative.

#include <transphorm/ir_instruction.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

struct JitEmitContext;
class CallableRegistry;

// The rel32 of a direct `call` / `jmp` (FLAG_CALL_DIRECT_REL32): the function itself.
struct RelocCallee {
    uint32_t funcId = 0;
    bool operator==(const RelocCallee&) const = default;
};

// OpndTls is one only on a static library's ADD_RI / ADD_RM: the module's base in the per-thread
// block, which the final image places (lower_tls_addr).
using RelocTarget = std::variant<RelocCallee, OpndTableEntry, OpndTableBase, OpndGlobal,
                                 OpndRodata, OpndTlsSlot, OpndTlsDisp, OpndFuncId, OpndTls,
                                 OpndActorIds, OpndTlsBlockFn>;

struct Fixup {
    uint32_t    site;    // byte offset of the instruction that holds the field
    uint32_t    field;   // byte offset of the field itself
    uint8_t     width;   // 4 or 8
    bool        pcRel;   // the value is target - (field + width)
    RelocTarget target;
};

// The fixup an instruction's operand names, or nullopt when the operand is not an address
// fixup. A MOV_RI or LEA_R with OpndGlobal / OpndRodata is a fixup; a GLOBAL_ADDR /
// RODATA_ADDR with the same operand is the unlowered address op and is not.
std::optional<RelocTarget> fixupTargetOf(const Instruction& in);

// The field `in`'s encoded form gives its fixup `t`, by the INSTRUCTION'S form: a MOV_RI's
// imm64 (absolute; JIT code), an image's `lea rd, [rip + disp32]` (pc-relative), the TCB-slot
// load's disp32 (absolute). Throws for an instruction that carries an address no such way.
struct FixupField {
    uint8_t width;   // 4 or 8
    bool    pcRel;   // the value is target - (field + width)
};
FixupField fixupFieldOf(const Instruction& in, const RelocTarget& t);

// The name a listing or code dump prints for a target. `callables` names a funcId; null
// prints the id alone.
std::string fixupTargetText(const RelocTarget& t, const CallableRegistry* callables);

// The note a listing puts on a call whose callee is known, however the call is encoded (direct
// rel32, through its dispatch table slot, or rewritten by Pass 4): `funcId=N  name=X sig=Y
// ovl=K`, the name, the mangled overload, and how many overloads share the name (a reader that
// turns the line back into `#asm CALL name;` resolves the bare name). The id alone when
// `callables` cannot name it.
std::string callNoteText(uint32_t funcId, const CallableRegistry* callables);

// Where `module`'s globals start in the global block: a
// dependency's base from `depBlockBase`, else the program's own block at `ownBase`.
size_t globalBlockBase(const std::unordered_map<ISymbol, size_t>* depBlockBase, size_t ownBase,
                       ISymbol module);

// What the JIT writes into a non-pc-relative fixup's field: the address the emit context
// places the target at (the TCB slot's displacement for OpndTlsSlot). Throws for a
// RelocCallee, which the JIT binds only once every callee is placed (Pass 4).
uint64_t jitFixupValue(const RelocTarget& t, const JitEmitContext& ctx);

// Write every fixup but the callees into `code`, the placed copy of the bytes the
// fixups were recorded against.
void applyJitFixups(uint8_t* code, const std::vector<Fixup>& fixups, const JitEmitContext& ctx);
