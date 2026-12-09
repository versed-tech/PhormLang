// closure.hpp -- the C++ stand-in for Phorm's `closure(A, B) -> R` type, for COMPILE-TIME and
// EXECUTION comparison.
//
// NOT std::function, and that is the same call the rest of this corpus has made everywhere
// else: Array<T> rather than std::vector, umap rather than std::unordered_map, and memory.hpp
// refusing std::swap because a bit swap and three move-assignments are different programs. A
// corpus that hand-ports every container and then reaches into <functional> for the one type
// that happens to have a standard spelling would be measuring a different thing in exactly one
// row, and <functional> is a heavy header that would land on the compile axis rather than the
// execution one.
//
// THE SHAPE MIRRORS PHORM'S CLOSURE: a CODE POINTER plus an ENVIRONMENT POINTER. Calling one
// is an indirect call through the code pointer with the environment as the hidden first
// argument, which is what a Phorm closure lowers to. Deliberately not a vtable, which would
// add a second indirection (load vptr, load slot) that the Phorm side does not pay.
//
// THE ENVIRONMENT IS ALLOCATED EVEN WHEN NOTHING IS CAPTURED. That is fidelity, not an
// oversight: priority_queue.phorm's own comment calls out this exact cost for the default `<`
// comparator, which captures nothing. A small-buffer optimization here would make the C++
// column skip an allocation the Phorm column performs, on the hot path of every queue
// construction.
//
// A REAL COPY CONSTRUCTOR, deep-copying the environment, because Phorm's closure has one and
// priority_queue's comment depends on it ("copying it deep-copies both halves"). Copy
// assignment and destruction follow from that.
//
// NOT a claim of identical programs: see bench/cpp_std/README.md.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <type_traits>
#include <utility>

namespace pstd {

template <class Sig>
struct closure;

template <class R, class... A>
struct closure<R(A...)> {
    using invoke_fn = R (*)(void*, A...);
    using clone_fn = void* (*)(const void*);
    using destroy_fn = void (*)(void*);

    void* env;
    invoke_fn invoker;
    clone_fn cloner;
    destroy_fn destroyer;

    closure() : env(nullptr), invoker(nullptr), cloner(nullptr), destroyer(nullptr) {}

    // Built from any callable. THE CAPTURES ARE THE LAMBDA'S, NOT THIS TYPE'S: a lambda stores
    // whatever it captured in its own compiler-generated object of type F, and all this
    // constructor does is move that object onto the heap and remember three function pointers
    // for calling, copying and destroying it. `env` is that block; `invoker` is the code
    // pointer. The three helpers below are CAPTURELESS lambdas, which is the only reason they
    // convert to plain function pointers.
    //
    // CONSTRAINED, and not merely for a better error message. Unconstrained, this template
    // also matches `closure(closure&)` for a non-const lvalue and competes with the copy
    // constructor. The copy constructor does win -- equal conversion sequences, and a
    // non-template beats a template specialization -- but that is a subtle tiebreaker to rest
    // correctness on, and losing it would silently wrap a closure inside a closure rather than
    // copying it. Excluding this type makes the copy unambiguous instead of merely favoured.
    template <class F,
              class = std::enable_if_t<
                  !std::is_same_v<std::decay_t<F>, closure> &&
                  std::is_invocable_r_v<R, std::decay_t<F>&, A...>>>
    closure(F f)
        : env(nullptr), invoker(nullptr), cloner(nullptr), destroyer(nullptr) {
        F* held = static_cast<F*>(std::malloc(sizeof(F)));
        if (held == nullptr) std::abort();
        new (held) F(std::move(f));
        env = held;
        invoker = [](void* e, A... a) -> R { return (*static_cast<F*>(e))(a...); };
        cloner = [](const void* e) -> void* {
            F* copy = static_cast<F*>(std::malloc(sizeof(F)));
            if (copy == nullptr) std::abort();
            new (copy) F(*static_cast<const F*>(e));
            return copy;
        };
        destroyer = [](void* e) {
            static_cast<F*>(e)->~F();
            std::free(e);
        };
    }

    closure(const closure& src)
        : env(nullptr),
          invoker(src.invoker),
          cloner(src.cloner),
          destroyer(src.destroyer) {
        if (src.env != nullptr) env = src.cloner(src.env);
    }

    closure& operator=(const closure& src) {
        if (this == &src) return *this;
        if (env != nullptr) destroyer(env);
        invoker = src.invoker;
        cloner = src.cloner;
        destroyer = src.destroyer;
        env = (src.env != nullptr) ? src.cloner(src.env) : nullptr;
        return *this;
    }

    ~closure() {
        if (env != nullptr) {
            destroyer(env);
            // A REPEAT DROP MUST BE A NULL-DROP, the same contract every container here
            // follows for a vacated slot.
            env = nullptr;
        }
    }

    R operator()(A... a) const { return invoker(env, a...); }
};

}  // namespace pstd
