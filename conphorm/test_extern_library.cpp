// test_extern_library.cpp - the registry's cache of the libraries `#from` names.
//
// Externs bind eagerly, one symbol at a time, each asking for its block's library. A library
// that is missing must be tried ONCE: an uncached failure is retried, and reported, for every
// extern of its block (27 times for the cuda module on a machine without nvcuda.dll).

#include <transphorm/callable_registry.h>
#include <transphorm/phorm_runtime.h>
#include <transphorm/Strng.h>

#include <conphorm/catch.hpp>

TEST_CASE("Extern library: a library that fails to load is cached as missing", "[ffi][extern]") {
    Runtime rt;
    const Strng path("phorm_no_such_library_e7f1");
    REQUIRE(rt.callables.loadLibrary(path) == nullptr);
    auto it = rt.callables.libraryCache_.find(path);
    REQUIRE(it != rt.callables.libraryCache_.end());
    CHECK(it->second == nullptr);
    CHECK(rt.callables.loadLibrary(path) == nullptr);
}
