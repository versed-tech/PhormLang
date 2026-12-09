#pragma once

#include <transphorm/source_location.h>   // SourceLocation (held by value)

#include <cstddef>
#include <string>
#include <vector>

// Infers each function's BorrowFacts from its checked body:
// what its result may point into, and which parameter's values it stores through which other
// parameter, both in terms of its own parameters. Run once per compilation unit after the type
// check, to a fixpoint over the unit's bodies (forward and recursive calls); a callee outside the
// unit brings its facts with it (imported, or assumed for an extern).

struct CallableInfo;
struct Node;
class TypeRegistry;
class CallableRegistry;

// A body to infer: the callable and its FUNCTION_DECL (parameter names, type, body).
struct BorrowBody {
    CallableInfo* callable;
    const Node* decl;
};

// `--flag borrow-check` (default on). Off, nothing is inferred or checked and a module records no
// facts; the flag is part of the pmod key, so such a module never meets a compile that checks.
bool borrowCheckEnabled();

void inferBorrowFacts(const std::vector<BorrowBody>& bodies, const TypeRegistry& types,
                      const CallableRegistry& callables);

// A value read after something it points into died -- a temporary of a finished
// statement, a local gone out of scope, or a local's storage that a call or
// assignment may have freed or moved -- or returned pointing into a temporary or
// a local of the function. An error, or a warning when the link to the dead object
// rests on an assumption (an extern, an indirect call) or the freeing/moving
// change may not have named that local.
struct BorrowFinding {
    bool warning = false;
    SourceLocation loc;        // the read, or the `return`
    std::string message;
    std::string help;
    SourceLocation noteLoc;    // where the dead object was made, or the call/assignment that changed it
    std::string note;
};

// The checks over `bodies`, whose facts (and their callees') are inferred: one finding per
// read and dead object, in body order.
std::vector<BorrowFinding> checkBorrows(const std::vector<BorrowBody>& bodies,
                                        const TypeRegistry& types,
                                        const CallableRegistry& callables);

struct BorrowFacts;

// The facts of a callable whose result holds all `count` of its arguments (a coroutine
// function: the coroutine keeps them in its environment).
BorrowFacts borrowFactsHoldingParams(size_t count);
