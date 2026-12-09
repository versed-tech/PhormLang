// tu_iters.hpp -- per-row iteration counts for the twin runners (run_*_tu.cpp).
//
// argv[1] is the default count; every later argument `row=N` overrides it for that row. One
// shared count was the cost problem: the walks need thousands of iterations to rise above
// timer noise, and the same multiplier made each `lookup` cell run for seconds.
//
// The Phorm twin is tu_iters.phorm; the driver is bench/cpp_std_compile.phorm (--row-iters),
// which also rejects an override naming no row that exists.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace pbench {

struct TuIters {
    size_t fallback;
    std::vector<std::pair<std::string, size_t>> rows;
};

// Checked: a silently-zero or silently-ignored count would make a row read as instant.
TuIters parse_tu_iters(int argc, char** argv, size_t fallback) {
    TuIters it{fallback, {}};
    if (argc > 1) {
        long parsed = std::strtol(argv[1], nullptr, 10);
        if (parsed <= 0) {
            std::fprintf(stderr, "bad iteration count '%s'\n", argv[1]);
            std::exit(2);
        }
        it.fallback = static_cast<size_t>(parsed);
    }
    for (int i = 2; i < argc; ++i) {
        const char* eq = std::strchr(argv[i], '=');
        long parsed = eq ? std::strtol(eq + 1, nullptr, 10) : 0;
        if (!eq || eq == argv[i] || parsed <= 0) {
            std::fprintf(stderr, "bad row iteration argument '%s' (want row=N)\n", argv[i]);
            std::exit(2);
        }
        it.rows.emplace_back(std::string(argv[i], static_cast<size_t>(eq - argv[i])),
                             static_cast<size_t>(parsed));
    }
    return it;
}

// A free function, as iters_for is in Phorm (the fidelity rule), with its index loop.
size_t iters_for(const TuIters& t, const char* row) {
    for (size_t i = 0; i < t.rows.size(); ++i)
        if (t.rows[i].first == row) return t.rows[i].second;
    return t.fallback;
}

}  // namespace pbench
