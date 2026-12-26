#pragma once

#include <cstddef>

struct Function;
class TypeRegistry;

// When the fold runs. A MEM_COPY / MEM_ZERO stays one op through the pipeline (the
// interpreter's #run freeze capture needs it whole), so a lea feeding one can only be
// folded once emitLowerRuntimeOps has expanded it into moves.
enum class LeaFoldStage {
    Pipeline,        // after FrameFinalize: fold, or mark FLAG_FOLD_AFTER_LOWERING
    AfterLowering,   // the emitter, after emitLowerRuntimeOps: fold the marked leas
};

// Fold each `lea P,[rsp+C]` of a frameless function into every mem op that uses P as
// its base, and drop the lea. Post-allocation (physical registers, frame resolved).
// Returns the number of leas dropped. `retInGprs`: whether fn's return value comes back in
// general registers (returnsInGprs); only the Pipeline stage asks, since the AfterLowering
// stage folds only the leas that stage proved dead.
size_t foldLeaBaseIntoMem(Function& fn, LeaFoldStage stage, bool retInGprs);

// Does `fn` return a value in RAX / RDX? Not when it returns nothing or a floating-point
// scalar (XMM0): its `ret` then reads neither, though X86_RET's implicit uses name both.
bool returnsInGprs(const Function& fn, const TypeRegistry& types);
