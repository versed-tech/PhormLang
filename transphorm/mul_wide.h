#pragma once

// The 128-bit product of two 64-bit values, as x86's one-operand (i)mul computes it
// (RDX:RAX = RAX * r). Shared by the interpreter (SMULH_RR / UMULH_RR) and constant
// propagation's fold of them, so the two cannot disagree.

#include <cstdint>
#ifdef _MSC_VER
#include <intrin.h>   // __mulh / __umulh
#endif

inline void mulWide64(uint64_t a, uint64_t b, bool isSigned, uint64_t* hi, uint64_t* lo) {
#if defined(_MSC_VER)
    *lo = a * b;
    *hi = isSigned ? static_cast<uint64_t>(__mulh(static_cast<int64_t>(a), static_cast<int64_t>(b)))
                   : __umulh(a, b);
#else
    if (isSigned) {
        const __int128 p = static_cast<__int128>(static_cast<int64_t>(a)) * static_cast<int64_t>(b);
        *lo = static_cast<uint64_t>(p);
        *hi = static_cast<uint64_t>(p >> 64);
    } else {
        const unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
        *lo = static_cast<uint64_t>(p);
        *hi = static_cast<uint64_t>(p >> 64);
    }
#endif
}
