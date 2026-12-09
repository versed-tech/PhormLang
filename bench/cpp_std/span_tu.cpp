// span_tu.cpp -- the C++ translation unit whose COMPILE TIME is measured for span. The
// exerciser body lives in `exercise_span.hpp`; this file contributes only the RUNGS.
//
// THE RUNGS ARE ELEMENT TYPES: a scalar, a trivial aggregate, and an OWNING type. A span never
// touches an element's lifetime -- it views, it does not own -- so the owning rung is here to
// show that: it must instantiate no cleanup at all, which is the opposite of what the same
// rung does in every other module.
//
// Includes exercise_span.hpp (hence span.hpp, array.hpp) and NOTHING ELSE, matching
// span_tu.phorm's `import span;`.
//
// Kept in lockstep with span_tu.phorm: same rungs, same order.
#include "exercise_span.hpp"

namespace {

struct Point {          // trivial aggregate
    int x;
    int y;
};

struct Owning {         // needs_cleanup -- but a span must generate none of it
    pstd::Array<int> tags;
};

}  // namespace

int main() {
    pstd::Array<int> ai;
    pstd::Array<Point> ap;
    pstd::Array<Owning> ao;
    for (size_t i = 0; i < pbench::SPAN_N; ++i) {
        pstd::push(ai, static_cast<int>(i));
        pstd::push(ap, Point{static_cast<int>(i), static_cast<int>(i) + 1});
        Owning o;
        pstd::push(o.tags, static_cast<int>(i));
        pstd::push(ao, o);
    }

    size_t acc = 0;
    acc += pbench::exercise_span<int>(ai);      // scalar
    acc += pbench::exercise_span<Point>(ap);    // trivial aggregate
    acc += pbench::exercise_span<Owning>(ao);   // OWNING, viewed but never owned
    // RETURN THE DIFFERENCE, NOT THE VALUE, so 0 means "matched the closed form".
    // `exercise_span` returns 338 for every element type, so three rungs give 1014.
    return static_cast<int>(acc) - 1014;
}
