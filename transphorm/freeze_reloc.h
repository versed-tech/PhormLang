#pragma once

#include <cstddef>

// A single relocation within a frozen #run image.
// One shared struct so the freeze machinery names fields instead of tuple
// positions across ir_core.h (FreezeImage), irgen.h (PendingFreeze / RunBlockResult),
// callable_registry.h (RunBlockCacheEntry), and the barrier in irgen_runtime.cpp.
//   kind      -- 1 = image-internal (target is an image offset)
//                2 = parent-rodata  (target is a rodata offset)
//   slotOff   -- image offset of the pointer slot to rewrite
//   targetOff -- image (kind 1) or rodata (kind 2) offset the slot should point at
struct FreezeReloc {
    int    kind;
    size_t slotOff;
    size_t targetOff;
};
