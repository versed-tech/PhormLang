#pragma once
#include <transphorm/ir_instruction.h>   // Instruction, InstrVec

// ============================================================================
// Calling Convention Lowering for IRGen
// ============================================================================
//
// This pass inserts explicit COPY instructions to bridge virtual registers
// and physical registers required by the platform ABI.
//
// Windows x64 ABI:
// - Parameters: RCX, RDX, R8, R9 (first 4 integer), then stack
// - Float params: XMM0-XMM3 (first 4 float/double)
// - Return value: RAX (integer), XMM0 (float/double)
// - Caller allocates 32-byte homespace for callee
//
// Transformations:
// 1. Function entry: vN = COPY param_reg for each parameter
// 2. Before CALL: param_reg = COPY vN for each argument
// 3. After CALL: vN = COPY RAX for return value
// 4. Before RETURN: RAX = COPY vN for return value
//
// After this pass, the IR contains a mix of virtual and physical registers.
// The register allocator will assign physical registers to remaining virtuals.

#include <inphorm/abi_arg.h>    // AbiArgClass / AbiArgPlacement

#include <transphorm/execution_context.h>
#include <transphorm/symbols.h>

#include <transphorm/cfg/analysis.h>
#include <transphorm/cfg/cfg.h>
#include <transphorm/cfg/cfg_debug.h>

#include <vector>

class TypeRegistry;   // type_registry.h -- by reference
struct TypeInfo;      // type_info.h -- by pointer
struct FrameSlotId;   // frame_slot.h -- by reference
struct ParamMarshal;  // cc_lowering.cpp -- by reference

// Where each argument of a CALL / CALL_INDIRECT is passed, exactly as lowerCall places
// it: positional on Win64, classified on SysV. Fills `argCls` / `argLoc` (64 entries)
// and returns how many were classified -- the register args and every typed one.
// Shared with the SSA colourer, which hints an argument's value into the register it
// will be passed in.
size_t classifyCallArgs(const Instruction& call, TypeRegistry& types,
                        x64::AbiArgClass* argCls, x64::AbiArgPlacement* argLoc);

// Does classifyCallArgs place any argument of `call` in the outgoing area? An ordinary
// overflow argument, or an object passed by value on the stack (SysV MEMORY class, or a
// register pair whose registers ran out). Every placed position counts, not only those
// with an operand: the frame reserves their slots either way.
bool callHasStackArg(const Instruction& call, TypeRegistry& types);

// Width in bytes at which a narrow integral -- or a payload-free enum, as its tag -- is
// canonical (1, 2 or 4), or 0 for anything else: a wider integral, a non-integral, or an
// unknown type. BOTH sides of the call boundary have to agree about which types are narrow:
// lowerFunctionEntry canonicalizes a parameter on arrival by it, lowerCall marshals an
// outgoing argument by it, and the SSA pipeline relies on the first (narrowParamExtensions).
uint8_t narrowIntCanonWidth(TypeRegistry& types, const TypeInfo* pt);
// Whether that canonical form is sign-extended: the integral's, or the enum tag's, signedness.
bool narrowIntCanonSigned(TypeRegistry& types, const TypeInfo* pt);

// A narrow integral parameter and the extension it ARRIVES with: lowerFunctionEntry
// widens a register-passed one in its arrival register before the parameter COPY and
// loads a stack-passed one with an extending load, both by the parameter's type. So
// the parameter's vreg holds that extension on every path, which a pass running
// before CC lowering cannot see from the IR (the vreg has no def there yet).
struct NarrowParam { VReg v; uint8_t width; bool isSigned; };
std::vector<NarrowParam> narrowParamExtensions(const Function& fn, TypeRegistry& types);

class CCLowering : public TransformBase {
public:
    const char* name() const override { return "CCLowering"; }
    uint32_t changeKind() const override { return ChangeKind::Instrs; }

    static std::vector<DependencyRunner> dependencies() { return {}; }

    bool run(CFG& cfg, AnalysisManager& am) override;

private:
    bool modified_ = false;
    // Current function being lowered (set at the top of run()). lowerCall
    // needs it to claim OutgoingArg slots on frameBuilder; CFG isn't
    // threaded that deep.
    Function* func_ = nullptr;

    // Lower function entry: copy params from physical regs to virtual regs
    void lowerFunctionEntry(CFG& cfg, TypeRegistry& types);
    // lowerFunctionEntry's phases: home the hidden return pointer, then each parameter by
    // where it arrives (an ABI register, or the caller's stack area).
    void homeHiddenRetPtr(Function* func, ParamMarshal& pm);
    void lowerRegisterParam(size_t i, VReg virtReg, int8_t physReg, bool isXmm,
                            const FrameSlotId& spillSlot, ParamMarshal& pm);
    void lowerStackParam(TypeRegistry& types, Function* func, size_t i, VReg virtReg,
                         const TypeInfo* paramType, bool isXmm,
                         const x64::AbiArgPlacement& loc, const FrameSlotId& spillSlot,
                         ParamMarshal& pm);

    // Lower a single block: handle CALLs and RETURNs
    void lowerBlock(CFGBlock* block, TypeRegistry& types);

    // Lower a CALL instruction
    void lowerCall(Instruction& call, InstrVec& output, TypeRegistry& types);
    // lowerCall's argument marshaling, per ABI: stores the stack args, COPYs the register
    // args into their ABI registers, and rewrites callArgs / numStackArgs / xmmArgMask.
    void lowerCallArgsWin64(Instruction& call, InstrVec& output, TypeRegistry& types,
                            const x64::AbiArgPlacement* argLoc);
    void storeCallOverflowArgsWin64(Instruction& call, InstrVec& output, TypeRegistry& types,
                                    size_t numRegArgs);
    void lowerCallArgsSysVPretrimmed(Instruction& call, InstrVec& output,
                                     const x64::AbiArgPlacement* argLoc, size_t nClassify);
    void lowerCallArgsSysVClassified(Instruction& call, InstrVec& output,
                                     const x64::AbiArgPlacement* argLoc, size_t nClassify);

    // Lower a RETURN instruction.
    void lowerReturn(Instruction& ret, InstrVec& output);
};

