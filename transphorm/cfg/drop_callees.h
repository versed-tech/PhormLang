#pragma once
// The destructors a body's drops call. A DROP becomes a call (or a spliced drop template) only in
// the pipeline, so whatever orders or walks calls before that -- the flood, actor reachability,
// may-suspend -- reads them here. Defined in pipeline.cpp, beside expandDropsToCalls's caller.

#include <functional>
#include <vector>

struct CallableInfo;
struct Function;
class TypeRegistry;

// The destructors `fn`'s pipeline can come to call that its body does not call yet: drop
// elaboration's DROPs become calls (or spliced drop templates, with the templates' own
// callees) mid-pipeline, after the flood ordered and drove the callgraph. The flood adds
// these edges so those calls' masks are driven too (see InstrAccess::setMaskCallees).
std::vector<Function*> dropImpliedCallees(const Function& fn, TypeRegistry& types);
// The same edges as callables, linked or not: the destructor of each type `fn` can come to
// DROP, and each call a spliced drop template brings -- each as expandDropsToCalls resolves it,
// through fn.dropCallees (actor code's charging versions). None for a pipelined body, whose
// drops are calls already.
void forEachDropImpliedCallee(const Function& fn, TypeRegistry& types,
                              const std::function<void(const CallableInfo*)>& visit);
