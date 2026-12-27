#pragma once

#include <transphorm/ISymbol.h>

#include <functional>
#include <memory>
#include <vector>

// How control leaves a statement, read from the AST alone. Each question errs to its own safe
// side for a shape it does not recognize, stated with it.

struct Node;

// Does this statement always reach a call that cannot return? Infers
// CallableInfo::noReturn for an ordinary function. Conservative and syntactic -- a wrong
// yes deletes live code.
bool alwaysDiverges(const Node& stmt);

// Can this statement leave the function by RETURNING? The guard `alwaysDiverges` needs
// to stop at a `return` instead of reading a later `panic` as the whole body diverging.
// Conservative the OTHER way: an unrecognised shape is assumed to be able to return.
bool mayReturn(const Node& stmt);

// Does a `break` in this loop body leave THIS loop (labeled `label`, empty for none) to the
// code after it? A `break label;` in a loop nested inside does too.
bool breaksOutOf(const Node& body, ISymbol label);

// Does a `break` or `continue` in this statement leave it for a loop around it?
bool jumpsOutOf(const Node& stmt);

// Does every path through this statement leave the FUNCTION -- a `return` or a call that
// cannot return -- with no `break` or `continue` on the way? A move made inside such a
// statement never reaches the code after it. Unrecognised shapes answer no, which keeps
// their moves: a wrong yes would accept a use of a moved value.
bool leavesFunction(const Node& stmt);
// The same for a statement list, a block's or a switch case's: it leaves at the first
// statement that does, provided nothing before it could `break` or `continue`.
bool leavesFunction(const std::vector<std::unique_ptr<Node>>& stmts);

// Where a jump lands, as a count of the loops around the code there.
struct JumpDepths {
    int atReturn = 0;                       // a `return`: the call site's, in a body being inlined
    // A `break` with this label (empty: none); -1 when it names no loop, in a refused program.
    std::function<int(ISymbol)> atBreak;
};

// The loop depth the code of `stmt` runs at when every path through it ends in a `return`, a
// `break` or a call that cannot return: the deepest of those. Such a statement runs at most
// once each time its loop is entered, so its code is not per-iteration code, and the CFG's
// loop does not contain it either. -1 when it may instead complete or `continue`, and for a
// shape not recognized. IRGen asks it at a call site, the checker pricing a body.
int loopDepthLeftFor(const Node& stmt, const JumpDepths& to);
