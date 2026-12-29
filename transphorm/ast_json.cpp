// ============================================================================
// AST → JSON serialization
// ============================================================================
//
// Emits each Node as a JSON object with the shape:
//
//   { "kind": "BINARY",
//     "start": { "line": L, "col": C },
//     "end":   { "line": L, "col": C },
//     ...kind-specific metadata fields...,
//     "children": { "left": {...}, "right": {...} }   // optional
//   }
//
// The `children` sub-object groups every nested Node (single or vector) under
// a named role so a generic tree-walker can discover children without knowing
// per-kind field names. Leaf nodes omit `children` entirely.
//
// Mirrors Node::print() in ast.cpp — any field changes there must be
// reflected here as well.
//
// Consumer: lsp_intrinsics.cpp wraps phorm_compile's output; the Phorm-side
// LSP server parses this JSON with the json module.

#include <transphorm/ast.h>
#include <transphorm/json_escape.h>

#include <cstdio>
#include <ostream>
#include <sstream>
#include <vector>

// JSON string escaping (json_escape.h): handles control chars, quotes, backslashes. Everything
// else passes through as UTF-8. No surrogate-pair normalization.
void writeJsonString(std::ostream& os, const char* s) {
    if (!s) { os << "\"\""; return; }
    os << '"';
    for (const char* p = s; *p; ++p) {
        unsigned char c = static_cast<unsigned char>(*p);
        switch (c) {
            case '"':  os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\b': os << "\\b";  break;
            case '\f': os << "\\f";  break;
            case '\n': os << "\\n";  break;
            case '\r': os << "\\r";  break;
            case '\t': os << "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    os << buf;
                } else {
                    os << static_cast<char>(c);
                }
        }
    }
    os << '"';
}

void writeJsonString(std::ostream& os, ISymbol s) {
    ::writeJsonString(os, s.c_str());
}

// `,"key":["a","b"]` for a non-empty list of names; nothing for an empty one.
void writeNameList(std::ostream& os, const char* key, const std::vector<ISymbol>& names) {
    if (names.empty()) return;
    os << ",\"" << key << "\":[";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) os << ',';
        writeJsonString(os, names[i]);
    }
    os << ']';
}

// Positions are 1-based line/column as carried on every Node.
void writePos(std::ostream& os, int line, int col) {
    os << "{\"line\":" << line << ",\"col\":" << col << "}";
}

// Forward decl — this is the workhorse invoked recursively.
void writeNodeJson(std::ostream& os, const Node& n);

// The `"role":` key of the next child entry, opening the children object at the first.
void beginChildRole(std::ostream& os, const char* role, bool& openedChildrenObj, bool& firstRole) {
    if (!openedChildrenObj) {
        os << ",\"children\":{";
        openedChildrenObj = true;
        firstRole = true;
    }
    if (!firstRole) os << ',';
    firstRole = false;
    os << '"' << role << "\":";
}

// Overload: children where a role maps to a vector of nodes (e.g. block statements).
// The entry is emitted as a JSON array. Empty vectors are omitted.
template <typename Vec>
void writeChildArray(std::ostream& os, const char* role, const Vec& vec,
                     bool& openedChildrenObj, bool& firstRole) {
    if (vec.empty()) return;
    beginChildRole(os, role, openedChildrenObj, firstRole);
    os << '[';
    bool first = true;
    for (const auto& up : vec) {
        if (!up) continue;
        if (!first) os << ',';
        first = false;
        writeNodeJson(os, *up);
    }
    os << ']';
}

// Same, for a single (non-vector) named child inside a manually-opened
// children object. Skips null.
void writeChildSingle(std::ostream& os, const char* role, const Node* n,
                      bool& openedChildrenObj, bool& firstRole) {
    if (!n) return;
    beginChildRole(os, role, openedChildrenObj, firstRole);
    writeNodeJson(os, *n);
}

void closeChildrenObj(std::ostream& os, bool openedChildrenObj) {
    if (openedChildrenObj) os << '}';
}

const char* nodeKindName(NodeKind k) {
    switch (k) {
        case NodeKind::LITERAL:                    return "LITERAL";
        case NodeKind::CHAR_LITERAL:               return "CHAR_LITERAL";
        case NodeKind::STRING_LITERAL:             return "STRING_LITERAL";
        case NodeKind::NULL_LITERAL:               return "NULL_LITERAL";
        case NodeKind::BUFFER_LITERAL:             return "BUFFER_LITERAL";
        case NodeKind::STRUCT_LITERAL:             return "STRUCT_LITERAL";
        case NodeKind::IDENTIFIER:                 return "IDENTIFIER";
        case NodeKind::UNARY:                      return "UNARY";
        case NodeKind::BINARY:                     return "BINARY";
        case NodeKind::PREFIX_INC_DEC:             return "PREFIX_INC_DEC";
        case NodeKind::SUFFIX_INC_DEC:             return "SUFFIX_INC_DEC";
        case NodeKind::CALL:                       return "CALL";
        case NodeKind::INDEX:                      return "INDEX";
        case NodeKind::MEMBER_ACCESS:              return "MEMBER_ACCESS";
        case NodeKind::LAMBDA:                     return "LAMBDA";
        case NodeKind::CLOSURE:                    return "CLOSURE";
        case NodeKind::COROUTINE_LITERAL:          return "COROUTINE_LITERAL";
        case NodeKind::BLOCK_EXPR:                 return "BLOCK_EXPR";
        case NodeKind::ENUM_VARIANT_EXPR:          return "ENUM_VARIANT_EXPR";
        case NodeKind::CAST_EXPR:                  return "CAST_EXPR";
        case NodeKind::IF_EXPR:                    return "IF_EXPR";
        case NodeKind::EXPR_STMT:                  return "EXPR_STMT";
        case NodeKind::VAR_DECL:                   return "VAR_DECL";
        case NodeKind::BLOCK:                      return "BLOCK";
        case NodeKind::FUNCTION_DECL:              return "FUNCTION_DECL";
        case NodeKind::ENUM_DECL:                  return "ENUM_DECL";
        case NodeKind::STRUCT_DECL:                return "STRUCT_DECL";
        case NodeKind::RETURN_STMT:                return "RETURN_STMT";
        case NodeKind::IF_STMT:                    return "IF_STMT";
        case NodeKind::WHILE_STMT:                 return "WHILE_STMT";
        case NodeKind::DO_STMT:                    return "DO_STMT";
        case NodeKind::FOR_STMT:                   return "FOR_STMT";
        case NodeKind::RANGE_FOR_STMT:             return "RANGE_FOR_STMT";
        case NodeKind::BREAK_STMT:                 return "BREAK_STMT";
        case NodeKind::CONTINUE_STMT:              return "CONTINUE_STMT";
        case NodeKind::WITH_STMT:                  return "WITH_STMT";
        case NodeKind::FOREACH_STMT:               return "FOREACH_STMT";
        case NodeKind::EXTERN_DECL:                return "EXTERN_DECL";
        case NodeKind::SWITCH_STMT:                return "SWITCH_STMT";
        case NodeKind::FALLTHROUGH_STMT:           return "FALLTHROUGH_STMT";
        case NodeKind::COROUTINE_FUNCTION_DECL:    return "COROUTINE_FUNCTION_DECL";
        case NodeKind::YIELD_STMT:                 return "YIELD_STMT";
        case NodeKind::GLOBAL_VAR_DECL:            return "GLOBAL_VAR_DECL";
        case NodeKind::ACTOR_FUNCTION_DECL:        return "ACTOR_FUNCTION_DECL";
        case NodeKind::SPAWN_EXPR:                 return "SPAWN_EXPR";
        case NodeKind::SELF_EXPR:                  return "SELF_EXPR";
        case NodeKind::MOVE_EXPR:                  return "MOVE_EXPR";
        case NodeKind::IMPORT_DECL:                return "IMPORT_DECL";
        case NodeKind::EXPORT_DECL:                return "EXPORT_DECL";
        case NodeKind::RUN_EXPR:                   return "RUN_EXPR";
        case NodeKind::ASSERT_DIRECTIVE:           return "ASSERT_DIRECTIVE";
        case NodeKind::CALLER_RETURN_STMT:         return "CALLER_RETURN_STMT";
        case NodeKind::COMPTIME_IF:                return "COMPTIME_IF";
        case NodeKind::COMPTIME_SWITCH:            return "COMPTIME_SWITCH";
        case NodeKind::ASM_BLOCK:                  return "ASM_BLOCK";
        case NodeKind::DECORATOR_DECL:             return "DECORATOR_DECL";
        case NodeKind::FIELD_DECL:                 return "FIELD_DECL";
        case NodeKind::GRAFT_DIRECTIVE:            return "GRAFT_DIRECTIVE";
        case NodeKind::QUOTE_EXPR:                 return "QUOTE_EXPR";
        case NodeKind::SPLICE_EXPR:                return "SPLICE_EXPR";
        case NodeKind::SPLICE_LIST_EXPR:           return "SPLICE_LIST_EXPR";
        case NodeKind::TYPESUFFIX_DECL:            return "TYPESUFFIX_DECL";
        case NodeKind::TYPE_APPLY:                 return "TYPE_APPLY";
        case NodeKind::TYPE_REF:                   return "TYPE_REF";
        case NodeKind::ERROR_NODE:                 return "ERROR";
        default: throw std::runtime_error("nodeKindName: unhandled NodeKind");
    }
}

// Emit opening header common to every node. Caller continues with
// kind-specific metadata (prefixed with ',') and optional children.
void writeHeader(std::ostream& os, const Node& n) {
    os << "{\"kind\":\"" << nodeKindName(n.kind) << "\",\"start\":";
    writePos(os, n.line, n.column);
    os << ",\"end\":";
    writePos(os, n.endLine, n.endColumn);
}

// Render a TypeInfo reference for metadata — name only (consumers that need
// more detail can re-run with more verbose settings later).
void writeTypeRef(std::ostream& os, TypeInfo::ConstPointer t) {
    if (t) writeJsonString(os, t->name);
    else   os << "null";
}

// writeNodeJson's payloads past the expressions: statements, then declarations and the
// directive kinds. Each writes into the node's children object, which the caller closes.
void writeStmtJson(std::ostream& os, const Node& n, bool& childrenOpen, bool& firstRole);
void writeDeclOrDirectiveJson(std::ostream& os, const Node& n, bool& childrenOpen,
                              bool& firstRole);

void writeNodeJson(std::ostream& os, const Node& n) {
    writeHeader(os, n);

    bool childrenOpen = false;
    bool firstRole = false;

    switch (n.kind) {
        case NodeKind::LITERAL:
            os << ",\"value\":";
            writeJsonString(os, n.literal.value);
            os << ",\"type\":";
            writeTypeRef(os, n.literal.type);
            break;

        case NodeKind::CHAR_LITERAL:
            os << ",\"value\":";
            writeJsonString(os, n.charLiteral.value);
            break;

        case NodeKind::STRING_LITERAL:
            os << ",\"value\":";
            writeJsonString(os, n.stringLiteral.value);
            break;

        case NodeKind::NULL_LITERAL:
            os << ",\"type\":";
            writeTypeRef(os, n.nullLiteral.type);
            break;

        case NodeKind::BUFFER_LITERAL:
            if (n.bufferLiteral.inferredType) {
                os << ",\"inferredType\":";
                writeTypeRef(os, n.bufferLiteral.inferredType);
            }
            writeChildArray(os, "elements", n.bufferLiteral.elements,
                            childrenOpen, firstRole);
            break;

        case NodeKind::STRUCT_LITERAL:
            os << ",\"typeName\":";
            writeJsonString(os, n.structLiteral.typeName);
            if (!n.structLiteral.module.empty()) {
                os << ",\"module\":";
                writeJsonString(os, n.structLiteral.module);
            }
            writeChildArray(os, "fieldValues", n.structLiteral.fieldValues,
                            childrenOpen, firstRole);
            break;

        case NodeKind::IDENTIFIER:
            os << ",\"name\":";
            writeJsonString(os, n.identifier.name);
            if (!n.identifier.module.empty()) {
                os << ",\"module\":";
                writeJsonString(os, n.identifier.module);
            }
            if (!n.identifier.explicitTypeArgs.empty()) {
                os << ",\"typeArgs\":[";
                bool first = true;
                for (auto t : n.identifier.explicitTypeArgs) {
                    if (!first) os << ',';
                    first = false;
                    writeTypeRef(os, t);
                }
                os << ']';
            }
            break;

        case NodeKind::UNARY:
            os << ",\"op\":";
            writeJsonString(os, n.unary.lexeme);
            writeChildSingle(os, "operand", n.unary.operand.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::BINARY:
            os << ",\"op\":";
            writeJsonString(os, n.binary.lexeme);
            writeChildSingle(os, "left",  n.binary.left.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "right", n.binary.right.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            os << ",\"op\":";
            writeJsonString(os, n.incDec.op);
            writeChildSingle(os, "operand", n.incDec.operand.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::CALL:
            if (n.call.isConstructorCall) {
                os << ",\"isConstructorCall\":true";
                if (n.call.constructedType) {
                    os << ",\"constructedType\":";
                    writeTypeRef(os, n.call.constructedType);
                }
            }
            writeChildSingle(os, "callee", n.call.callee.get(),
                             childrenOpen, firstRole);
            writeChildArray(os, "args", n.call.args, childrenOpen, firstRole);
            break;

        case NodeKind::INDEX:
            writeChildSingle(os, "array", n.index.array.get(),
                             childrenOpen, firstRole);
            writeChildArray(os, "indices", n.index.indices,
                            childrenOpen, firstRole);
            break;

        case NodeKind::MEMBER_ACCESS:
            os << ",\"member\":";
            writeJsonString(os, n.memberAccess.member);
            writeChildSingle(os, "object", n.memberAccess.object.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::LAMBDA:
            if (n.lambda.type) {
                os << ",\"type\":";
                writeTypeRef(os, n.lambda.type);
            }
            writeNameList(os, "params", n.lambda.names);
            writeChildSingle(os, "body", n.lambda.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::CLOSURE:
            if (n.closure->type) {
                os << ",\"type\":";
                writeTypeRef(os, n.closure->type);
            }
            writeNameList(os, "params", n.closure->paramNames);
            writeNameList(os, "captures", n.closure->capturedNames);
            writeChildSingle(os, "body", n.closure->body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::COROUTINE_LITERAL:
            if (n.coroutineLiteral->type) {
                os << ",\"type\":";
                writeTypeRef(os, n.coroutineLiteral->type);
            }
            if (n.coroutineLiteral->yieldType) {
                os << ",\"yieldType\":";
                writeTypeRef(os, n.coroutineLiteral->yieldType);
            }
            writeNameList(os, "params", n.coroutineLiteral->paramNames);
            writeChildSingle(os, "body", n.coroutineLiteral->body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::BLOCK_EXPR:
            writeChildArray(os, "statements", n.blockExpr.statements,
                            childrenOpen, firstRole);
            break;

        case NodeKind::ENUM_VARIANT_EXPR:
            os << ",\"enumName\":";
            writeJsonString(os, n.enumVariantExpr.enumName);
            os << ",\"variantName\":";
            writeJsonString(os, n.enumVariantExpr.variantName);
            if (!n.enumVariantExpr.module.empty()) {
                os << ",\"module\":";
                writeJsonString(os, n.enumVariantExpr.module);
            }
            if (n.enumVariantExpr.emptyConstruct)
                os << ",\"emptyConstruct\":true";
            writeChildSingle(os, "payload", n.enumVariantExpr.payload.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::CAST_EXPR:
            os << ",\"targetType\":";
            writeTypeRef(os, n.castExpr.targetType);
            writeChildSingle(os, "operand", n.castExpr.operand.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::IF_EXPR:
            writeChildSingle(os, "condition",  n.ifExpr.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "thenBranch", n.ifExpr.thenBranch.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "elseBranch", n.ifExpr.elseBranch.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::SPAWN_EXPR:
            writeChildSingle(os, "actorExpr", n.spawnExpr.actorExpr.get(),
                             childrenOpen, firstRole);
            writeChildArray(os, "args", n.spawnExpr.args,
                            childrenOpen, firstRole);
            break;

        case NodeKind::SELF_EXPR:
            break;

        case NodeKind::MOVE_EXPR:
            writeChildSingle(os, "value", n.moveExpr.value.get(),
                             childrenOpen, firstRole);
            break;

        default:
            writeStmtJson(os, n, childrenOpen, firstRole);
    }

    closeChildrenObj(os, childrenOpen);
    os << '}';
}

void writeStmtJson(std::ostream& os, const Node& n, bool& childrenOpen, bool& firstRole) {
    switch (n.kind) {
        case NodeKind::EXPR_STMT:
            writeChildSingle(os, "expr", n.exprStmt.expr.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::VAR_DECL:
            os << ",\"name\":";
            writeJsonString(os, n.varDecl.name);
            os << ",\"isConst\":" << (n.varDecl.isConst ? "true" : "false");
            if (n.varDecl.typeInfo) {
                os << ",\"declType\":";
                writeTypeRef(os, n.varDecl.typeInfo);
            }
            writeChildSingle(os, "init", n.varDecl.init.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::BLOCK:
            writeChildArray(os, "statements", n.block.statements,
                            childrenOpen, firstRole);
            break;

        case NodeKind::RETURN_STMT:
        case NodeKind::CALLER_RETURN_STMT:
            writeChildSingle(os, "value", n.returnStmt.value.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::IF_STMT:
            writeChildSingle(os, "condition",  n.ifStmt.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "thenBranch", n.ifStmt.thenBranch.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "elseBranch", n.ifStmt.elseBranch.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::WHILE_STMT:
            writeChildSingle(os, "condition", n.whileStmt.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body", n.whileStmt.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::DO_STMT:
            writeChildSingle(os, "condition", n.doStmt.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body", n.doStmt.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::FOR_STMT:
            writeChildSingle(os, "init",      n.forStmt.init.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "condition", n.forStmt.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "increment", n.forStmt.increment.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body",      n.forStmt.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::RANGE_FOR_STMT:
            os << ",\"varName\":";
            writeJsonString(os, n.rangeForStmt.varName);
            os << ",\"inclusive\":" << (n.rangeForStmt.inclusive ? "true" : "false");
            writeChildSingle(os, "start", n.rangeForStmt.start.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "end",   n.rangeForStmt.end.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body",  n.rangeForStmt.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::BREAK_STMT:
            if (!n.breakStmt.label.empty()) {
                os << ",\"label\":";
                writeJsonString(os, n.breakStmt.label);
            }
            writeChildSingle(os, "value", n.breakStmt.value.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::CONTINUE_STMT:
            if (!n.continueStmt.label.empty()) {
                os << ",\"label\":";
                writeJsonString(os, n.continueStmt.label);
            }
            break;

        case NodeKind::WITH_STMT:
            writeChildSingle(os, "object", n.withStmt.object.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body",   n.withStmt.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::FOREACH_STMT:
            os << ",\"elementName\":";
            writeJsonString(os, n.forEachStmt->elementName);
            if (n.forEachStmt->hasIndex) {
                os << ",\"indexName\":";
                writeJsonString(os, n.forEachStmt->indexName);
            }
            os << ",\"isConst\":" << (n.forEachStmt->isConst ? "true" : "false");
            writeChildSingle(os, "source", n.forEachStmt->source.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "body",   n.forEachStmt->body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::SWITCH_STMT:
        case NodeKind::COMPTIME_SWITCH: {
            const auto& cases = (n.kind == NodeKind::SWITCH_STMT)
                ? n.switchStmt.cases
                : n.comptimeSwitch.cases;
            const Node* scrutinee = (n.kind == NodeKind::SWITCH_STMT)
                ? n.switchStmt.expr.get()
                : n.comptimeSwitch.expr.get();
            writeChildSingle(os, "expr", scrutinee, childrenOpen, firstRole);
            // Emit clauses as an array in children, each clause with its
            // own values/body sub-arrays.
            if (!cases.empty()) {
                beginChildRole(os, "cases", childrenOpen, firstRole);
                os << '[';
                bool first = true;
                for (const auto& c : cases) {
                    if (!first) os << ',';
                    first = false;
                    os << "{\"isDefault\":" << (c.isDefault ? "true" : "false");
                    os << ",\"hasFallthrough\":" << (c.hasFallthrough ? "true" : "false");
                    if (!c.values.empty()) {
                        os << ",\"values\":[";
                        bool vf = true;
                        for (const auto& v : c.values) {
                            if (!vf) os << ',';
                            vf = false;
                            if (v) writeNodeJson(os, *v);
                            else   os << "null";
                        }
                        os << ']';
                    }
                    if (!c.bindings.empty()) {
                        os << ",\"bindings\":[";
                        bool bf = true;
                        for (const auto& b : c.bindings) {
                            if (!bf) os << ',';
                            bf = false;
                            os << "{\"name\":";
                            writeJsonString(os, b.varName);
                            if (b.payloadType) {
                                os << ",\"payloadType\":";
                                writeTypeRef(os, b.payloadType);
                            }
                            os << '}';
                        }
                        os << ']';
                    }
                    if (!c.body.empty()) {
                        os << ",\"body\":[";
                        bool sf = true;
                        for (const auto& s : c.body) {
                            if (!sf) os << ',';
                            sf = false;
                            if (s) writeNodeJson(os, *s);
                            else   os << "null";
                        }
                        os << ']';
                    }
                    os << '}';
                }
                os << ']';
            }
            break;
        }

        case NodeKind::FALLTHROUGH_STMT:
        case NodeKind::ERROR_NODE:
            // No metadata, no children.
            break;

        case NodeKind::YIELD_STMT:
            writeChildSingle(os, "value", n.yieldStmt.value.get(),
                             childrenOpen, firstRole);
            break;

        default:
            writeDeclOrDirectiveJson(os, n, childrenOpen, firstRole);
    }
}

void writeDeclOrDirectiveJson(std::ostream& os, const Node& n, bool& childrenOpen,
                              bool& firstRole) {
    switch (n.kind) {
        case NodeKind::FUNCTION_DECL: {
            const auto& fd = *n.functionDecl;
            os << ",\"name\":";
            writeJsonString(os, fd.name);
            os << ",\"isOperator\":" << (fd.isOperator ? "true" : "false");
            os << ",\"isInline\":"   << (fd.isInline   ? "true" : "false");
            if (fd.isOperator) {
                const char* fixStr = fd.fixity == Fixity::PREFIX  ? "prefix" :
                                     fd.fixity == Fixity::INFIX   ? "infix"  : "postfix";
                os << ",\"fixity\":\"" << fixStr << "\"";
            }
            if (fd.type) {
                os << ",\"type\":";
                writeTypeRef(os, fd.type);
            }
            writeNameList(os, "typeParams", fd.typeParams);
            writeNameList(os, "params", fd.paramNames);
            if (!fd.mangledName.empty()) {
                os << ",\"mangledName\":";
                writeJsonString(os, fd.mangledName);
            }
            writeChildSingle(os, "body", fd.body.get(),
                             childrenOpen, firstRole);
            break;
        }

        case NodeKind::ENUM_DECL: {
            const auto& ed = *n.enumDecl;
            os << ",\"name\":";
            writeJsonString(os, ed.name);
            if (ed.tagType) {
                os << ",\"tagType\":";
                writeTypeRef(os, ed.tagType);
            }
            writeNameList(os, "typeParams", ed.typeParams);
            os << ",\"variants\":[";
            bool first = true;
            for (const auto& v : ed.variants) {
                if (!first) os << ',';
                first = false;
                os << "{\"name\":";
                writeJsonString(os, v.name);
                if (v.payloadType) {
                    os << ",\"payloadType\":";
                    writeTypeRef(os, v.payloadType);
                }
                os << '}';
            }
            os << ']';
            break;
        }

        case NodeKind::STRUCT_DECL: {
            const auto& sd = *n.structDecl;
            os << ",\"name\":";
            writeJsonString(os, sd.name);
            writeNameList(os, "typeParams", sd.typeParams);
            os << ",\"fields\":[";
            bool first = true;
            for (const auto& fd : sd.fieldDecls) {
                if (!fd) continue;
                if (!first) os << ',';
                first = false;
                os << "{\"name\":";
                writeJsonString(os, fd->fieldDecl.name);
                os << ",\"type\":";
                writeTypeRef(os, fd->fieldDecl.typeInfo);
                os << '}';
            }
            os << ']';
            if (!sd.typeAliases.empty()) {
                os << ",\"typeAliases\":[";
                first = true;
                for (const auto& a : sd.typeAliases) {
                    if (!first) os << ',';
                    first = false;
                    os << "{\"name\":";
                    writeJsonString(os, a.first);
                    os << ",\"type\":";
                    writeTypeRef(os, a.second);
                    os << '}';
                }
                os << ']';
            }
            break;
        }

        case NodeKind::EXTERN_DECL: {
            const auto& ed = n.externDecl;
            os << ",\"name\":";
            writeJsonString(os, ed.name);
            if (!ed.alias.empty()) {
                os << ",\"alias\":";
                writeJsonString(os, ed.alias);
            }
            if (!ed.libraryPath.empty()) {
                os << ",\"libraryPath\":";
                writeJsonString(os, ed.libraryPath);
            }
            if (ed.type) {
                os << ",\"type\":";
                writeTypeRef(os, ed.type);
            }
            os << ",\"isVariadic\":" << (ed.isVariadic ? "true" : "false");
            break;
        }

        case NodeKind::COROUTINE_FUNCTION_DECL: {
            const auto& fd = *n.coroutineFunctionDecl;
            os << ",\"name\":";
            writeJsonString(os, fd.name);
            if (fd.type) {
                os << ",\"type\":";
                writeTypeRef(os, fd.type);
            }
            if (fd.yieldType) {
                os << ",\"yieldType\":";
                writeTypeRef(os, fd.yieldType);
            }
            if (fd.messageType) {
                os << ",\"messageType\":";
                writeTypeRef(os, fd.messageType);
            }
            writeNameList(os, "params", fd.paramNames);
            writeChildSingle(os, "body", fd.body.get(),
                             childrenOpen, firstRole);
            break;
        }

        case NodeKind::GLOBAL_VAR_DECL:
            os << ",\"name\":";
            writeJsonString(os, n.globalVarDecl.name);
            os << ",\"isConst\":" << (n.globalVarDecl.isConst ? "true" : "false");
            if (n.globalVarDecl.typeInfo) {
                os << ",\"declType\":";
                writeTypeRef(os, n.globalVarDecl.typeInfo);
            }
            writeChildSingle(os, "init", n.globalVarDecl.init.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::ACTOR_FUNCTION_DECL: {
            const auto& ad = *n.actorFunctionDecl;
            os << ",\"name\":";
            writeJsonString(os, ad.name);
            if (ad.type) {
                os << ",\"type\":";
                writeTypeRef(os, ad.type);
            }
            if (ad.messageType) {
                os << ",\"messageType\":";
                writeTypeRef(os, ad.messageType);
            }
            writeNameList(os, "params", ad.paramNames);
            writeChildSingle(os, "body", ad.body.get(),
                             childrenOpen, firstRole);
            break;
        }

        case NodeKind::IMPORT_DECL:
            os << ",\"modulePath\":";
            writeJsonString(os, n.importDecl.modulePath);
            if (!n.importDecl.alias.empty()) {
                os << ",\"alias\":";
                writeJsonString(os, n.importDecl.alias);
            }
            break;

        case NodeKind::EXPORT_DECL:
            writeChildSingle(os, "declaration", n.exportDecl.declaration.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::RUN_EXPR:
            if (n.runExpr.inferredType) {
                os << ",\"inferredType\":";
                writeTypeRef(os, n.runExpr.inferredType);
            }
            writeChildSingle(os, "body", n.runExpr.body.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::ASSERT_DIRECTIVE:
            if (!n.assertDirective.message.empty()) {
                os << ",\"message\":";
                writeJsonString(os, n.assertDirective.message);
            }
            writeChildSingle(os, "condition", n.assertDirective.condition.get(),
                             childrenOpen, firstRole);
            break;

        case NodeKind::COMPTIME_IF:
            writeChildSingle(os, "condition",  n.comptimeIf.condition.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "thenBranch", n.comptimeIf.thenBranch.get(),
                             childrenOpen, firstRole);
            writeChildSingle(os, "elseBranch", n.comptimeIf.elseBranch.get(),
                             childrenOpen, firstRole);
            break;
        case NodeKind::ASM_BLOCK: {
            os << ",\"mode\":\""
               << (n.asmBlock->mode == AsmMode::PIN ? "pin" : "shim") << '"';
            os << ",\"instrCount\":" << n.asmBlock->instructions.size();
            os << ",\"localCount\":" << n.asmBlock->locals.size();
            os << ",\"constraintCount\":" << n.asmBlock->constraints.size();
            // Constraint operands are ordinary expressions, and they are the ONLY
            // place an `#asm` block references Phorm variables -- so they must
            // appear under `children` or a consumer walking the tree for
            // identifier uses cannot see `p` in `in(rcx, p)`. The asm body's own
            // operands name machine registers and block-local `local` slots,
            // neither of which is a Node.
            std::vector<const Node*> operands;
            for (const auto& c : n.asmBlock->constraints)
                if (c.valueExpr) operands.push_back(c.valueExpr.get());
            writeChildArray(os, "constraintOperands", operands,
                            childrenOpen, firstRole);
            break;
        }
        default:
            throw std::runtime_error("writeNodeJson: unhandled NodeKind");
    }
}

// Public entry point — writes `this` node as a JSON object into `os`.
void Node::toJson(std::ostream& os) const {
    writeNodeJson(os, *this);
}

// Convenience: the whole Program as a single JSON object.
//   { "kind":"PROGRAM", "statements":[ ...node objects... ] }
// Program does not carry line/column, so no start/end fields are emitted
// at the top level.
void Program::toJson(std::ostream& os) const {
    os << "{\"kind\":\"PROGRAM\",\"statements\":[";
    bool first = true;
    for (const auto& s : statements) {
        if (!s) continue;
        if (!first) os << ',';
        first = false;
        writeNodeJson(os, *s);
    }
    os << "]}";
}
