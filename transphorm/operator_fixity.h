#pragma once

// An operator's associativity and the position it is written in. Apart from
// callable_registry.h so the AST, which records a parsed operator's fixity by value,
// need not pull in the registry.
enum class Assoc { LEFT, RIGHT };
enum class Fixity { PREFIX, INFIX, POSTFIX, INDEX };
