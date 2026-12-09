#pragma once

#include <transphorm/phorm_flags.h>   // kPmodDebug

#include <iostream>
#include <sstream>
#include <thread>

// PMOD_DEBUG -> PHORM_PMOD_DEBUG (--flag pmod-debug). Module-serialization trace.
// The gate reads the flag directly.

// Composed into a string and emitted with ONE stream write. The parallel backend runs
// module writes on several worker threads at once; a chained `cerr << a << b << ...`
// interleaves at every <<, shredding each line into fragments of several threads'
// output. The thread id prefix separates the still-interleaved LINES back into
// per-thread streams.
#define PMOD_LOG(x)                                                        \
    do {                                                                   \
        if (kPmodDebug) {                                                  \
            std::ostringstream _pmod_os;                                   \
            _pmod_os << "[PMOD][t" << std::this_thread::get_id() << "] "   \
                     << x << '\n';                                         \
            std::cerr << _pmod_os.str() << std::flush;                     \
        }                                                                  \
    } while (0)
