// timer.hpp -- the twins' one microsecond timer, as every Phorm runner shares timer_start /
// timer_elapsed_us. Each runner is one translation unit, so no `inline` (the fidelity rule).
// NOT a claim of identical programs.
#pragma once

#include <chrono>

namespace pbench {

// Microseconds since `t`.
double us_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace pbench
