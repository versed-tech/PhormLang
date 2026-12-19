#pragma once

#include <cstddef>

struct Function;

// When the fold runs. A MEM_COPY / MEM_ZERO stays one op through the pipeline (the
// interpreter's #run freeze capture needs it whole), so a lea feeding one can only be
// folded once emitLowerRuntimeOps has expanded it into moves.
enum class LeaFoldStage {
    Pipeline,        // after FrameFinalize: fold, or mark FLAG_FOLD_AFTER_LOWERING
    AfterLowering,   // the emitter, after emitLowerRuntimeOps: fold the marked leas
};

// Fold each `lea P,[rsp+C]` of a frameless function into every mem op that uses P as
// its base, and drop the lea. Post-allocation (physical registers, frame resolved).
// Returns the number of leas dropped.
size_t foldLeaBaseIntoMem(Function& fn, LeaFoldStage stage);
