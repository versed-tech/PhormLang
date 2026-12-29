#pragma once

#include <platphorm/thin_vector.h>

#include <memory>

struct Node;   // ast.h

// An owned list of AST nodes: a node's children (statements, arguments, ...) and every list built
// to become one. One pointer wide, so that a node holding one stays small.
using NodeList = ThinVector<std::unique_ptr<Node>>;
