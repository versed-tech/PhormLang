#pragma once

// The ABI classifier's argument types on their own, apart from x64_regs.h: a holder of a
// placement (Function::paramArrivals) needs the type, not the register tables or the
// classifier. The classifier and the rule it implements are documented in x64_regs.h
// ("ABI argument classification").

#include <cstdint>

namespace x64 {

struct AbiArgPlacement {
    int8_t  reg;       // GPR/XMM physreg index, or -1 if passed on the stack
    bool    isFP;      // classified floating-point (XMM) vs integer (GPR)
    uint8_t stackOrd;  // if reg<0: 0-based stack ordinal (source order)

    // SysV aggregates only. An aggregate of 16 bytes or less occupies TWO
    // eightbytes, each independently INTEGER or SSE, so one argument can hold
    // one register from each file -- `{double, void*}` is XMM0 + RDI. `reg` /
    // `isFP` describe eightbyte 0 and these describe eightbyte 1.
    //
    // Zero-initialised to "absent" so a consumer that only reads reg/isFP is
    // unaffected on scalars and on Win64.
    int8_t  reg2 = -1;      // second eightbyte's register, or -1 if it has none
    bool    isFP2 = false;  // second eightbyte's class
    uint8_t stackSlots = 0; // MEMORY-class aggregate: 8-byte stack slots it fills
};

// Per-argument input to the classifier.
//
// A scalar sets only `isFP` and every ABI treats it exactly as before. An
// aggregate sets `eightbytes` (1 or 2) with a class per eightbyte, or
// `memSlots` when it is too big for registers and SysV passes it by value on
// the stack. Windows ignores all of it: Win64 passes any aggregate larger than
// 8 bytes BY ADDRESS, which is a single integer slot, which is what Phorm
// already materialises.
struct AbiArgClass {
    bool    isFP = false;      // scalar: is it float/double
    uint8_t eightbytes = 0;    // 0 = scalar; 1 or 2 = SysV aggregate in registers
    bool    ebIsFP[2] = { false, false };  // per-eightbyte class when eightbytes>0
    uint8_t memSlots = 0;      // >0 = SysV MEMORY class, N 8-byte stack slots
};

} // namespace x64
