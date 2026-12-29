#include <transphorm/ast.h>

#include <inphorm/vreg.h>   // asmPhysReg: physGpr / physVec

#include <transphorm/callable_registry.h>   // writesParam: a callee's parameter types
#include <transphorm/inline_debug.h>        // writesParam's [writes-param] trace
#include <transphorm/phorm_flags.h>         // countLiveNode: the reports that read the count
#include <transphorm/type_registry.h>   // exprInferredType: builtins for char/string literals
#include <transphorm/use_tally.h>       // ~Node forgets a freed imported-AST root

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>

VReg asmPhysReg(const AsmPhysReg& r) {
    switch (r.regClass) {
        case AsmRegClass::GPR: return physGpr(r.index);
        case AsmRegClass::XMM:
        case AsmRegClass::YMM: return physVec(r.index);
        case AsmRegClass::MASK: return physMask(r.index);
    }
    throw std::logic_error("asmPhysReg: unknown register class");
}

bool isStatementKind(NodeKind k) {
    switch (k) {
        case NodeKind::EXPR_STMT:
        case NodeKind::VAR_DECL:
        case NodeKind::BLOCK:
        case NodeKind::FUNCTION_DECL:
        case NodeKind::ENUM_DECL:
        case NodeKind::STRUCT_DECL:
        case NodeKind::RETURN_STMT:
        case NodeKind::IF_STMT:
        case NodeKind::WHILE_STMT:
        case NodeKind::DO_STMT:
        case NodeKind::FOR_STMT:
        case NodeKind::RANGE_FOR_STMT:
        case NodeKind::BREAK_STMT:
        case NodeKind::CONTINUE_STMT:
        case NodeKind::WITH_STMT:
        case NodeKind::FOREACH_STMT:
        case NodeKind::EXTERN_DECL:
        case NodeKind::SWITCH_STMT:
        case NodeKind::FALLTHROUGH_STMT:
        case NodeKind::COROUTINE_FUNCTION_DECL:
        case NodeKind::YIELD_STMT:
        case NodeKind::GLOBAL_VAR_DECL:
        case NodeKind::ACTOR_FUNCTION_DECL:
        case NodeKind::IMPORT_DECL:
        case NodeKind::EXPORT_DECL:
        case NodeKind::ASSERT_DIRECTIVE:
        case NodeKind::CALLER_RETURN_STMT:
        case NodeKind::COMPTIME_IF:
        case NodeKind::COMPTIME_SWITCH:
        case NodeKind::TYPESUFFIX_DECL:
        case NodeKind::DECORATOR_DECL:
        case NodeKind::ASM_BLOCK:
        // Stands where the production that failed stood; every pass takes it as reported.
        case NodeKind::ERROR_NODE:
            return true;
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::NULL_LITERAL:
        case NodeKind::BUFFER_LITERAL:
        case NodeKind::STRUCT_LITERAL:
        case NodeKind::IDENTIFIER:
        case NodeKind::UNARY:
        case NodeKind::BINARY:
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
        case NodeKind::CALL:
        case NodeKind::INDEX:
        case NodeKind::MEMBER_ACCESS:
        case NodeKind::LAMBDA:
        case NodeKind::CLOSURE:
        case NodeKind::COROUTINE_LITERAL:
        case NodeKind::BLOCK_EXPR:
        case NodeKind::ENUM_VARIANT_EXPR:
        case NodeKind::CAST_EXPR:
        case NodeKind::IF_EXPR:
        case NodeKind::SPAWN_EXPR:
        case NodeKind::SELF_EXPR:
        case NodeKind::MOVE_EXPR:
        case NodeKind::RUN_EXPR:
        case NodeKind::QUOTE_EXPR:
        case NodeKind::SPLICE_EXPR:
        case NodeKind::SPLICE_LIST_EXPR:
        case NodeKind::GRAFT_DIRECTIVE:
        case NodeKind::TYPE_REF:
        case NodeKind::FIELD_DECL:
        case NodeKind::TYPE_APPLY:
            return false;
    }
    throw std::logic_error("isStatementKind: unhandled NodeKind");
}

// Move every directly-owned child out of this node and into `out`.
//
// EXISTS FOR THE DESTRUCTOR, which without it recurses once per level of tree
// depth: each `~Node` destroys a `unique_ptr<Node>` member, which destroys the
// child, and a 30,000-term expression is an AST 30,000 deep. That overflows the
// stack during teardown, and NO GUARD CAN HELP -- a destructor cannot decline to
// run or report a source location, so the only fix is to stop recursing.
//
// The member list is forEachChildSlot's, the one statement of which members own nodes;
// a NodeKind it does not know throws there rather than silently leaking its children,
// which is a failure no test would catch. Moving out leaves null slots behind, which the
// node's own destruction then skips.
void Node::takeChildren(NodeList& out) {
    forEachChildSlot([&out](std::unique_ptr<Node>& p) {
        if (p) out.push_back(std::move(p));
    });
}

static std::atomic<int64_t> s_liveNodes{0};

void Node::countLiveNode(int64_t delta) {
    // Counted only for the reports that print it: every parsing thread would write this one
    // cache line twice a node.
    static const bool reported = kMemReport.asBool() || kMemReportAfter.asInt() > 0 || kImportUse.asBool();
    if (reported) s_liveNodes.fetch_add(delta, std::memory_order_relaxed);
}

int64_t Node::liveNodeCount() {
    return s_liveNodes.load(std::memory_order_relaxed);
}

Node::~Node() {
    countLiveNode(-1);
    // A root freed before the report (a reloaded template replaces its AST) must not count as
    // imported-and-unused, and its address must not alias a later AST.
    if (useTallyOn()) useTallyForget(UseTally::IMPORTED_AST, this);
    // FLATTEN BEFORE DESTROYING. Taking the subtree into a worklist and freeing
    // it a node at a time turns teardown from one C++ frame per tree LEVEL into
    // one heap vector, so depth costs no stack at all.
    //
    // Each node popped here is destroyed at the end of its iteration, which
    // re-enters this destructor -- but its children were already moved out, so
    // that call's `takeChildren` finds nothing and the recursion stops at depth
    // one. An empty list allocates nothing, so the leaf case is free.
    {
        NodeList work;
        takeChildren(work);
        while (!work.empty()) {
            std::unique_ptr<Node> n = std::move(work.back());
            work.pop_back();
            n->takeChildren(work);   // steal grandchildren BEFORE n dies
        }
    }

    switch (kind) {
    case NodeKind::LITERAL:
        literal.~LiteralData();
        break;
    case NodeKind::CHAR_LITERAL:
        charLiteral.~CharLiteralData();
        break;
    case NodeKind::STRING_LITERAL:
        stringLiteral.~StringLiteralData();
        break;
    case NodeKind::NULL_LITERAL:
        nullLiteral.~NullLiteralData();
        break;
    case NodeKind::BUFFER_LITERAL:
        bufferLiteral.~BufferLiteralData();
        break;
    case NodeKind::STRUCT_LITERAL:
        structLiteral.~StructLiteralData();
        break;
    case NodeKind::IDENTIFIER:
        identifier.~IdentifierData();
        break;
    case NodeKind::UNARY:
        unary.~UnaryData();
        break;
    case NodeKind::BINARY:
        binary.~BinaryData();
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        incDec.~IncDecData();
        break;
    case NodeKind::CALL:
        call.~CallData();
        break;
    case NodeKind::INDEX:
        index.~IndexData();
        break;
    case NodeKind::MEMBER_ACCESS:
        memberAccess.~MemberAccessData();
        break;
    case NodeKind::LAMBDA:
        lambda.~LambdaData();
        break;
    case NodeKind::CLOSURE:
        closure.~OwningPtr();
        break;
    case NodeKind::COROUTINE_LITERAL:
        coroutineLiteral.~OwningPtr();
        break;
    case NodeKind::BLOCK_EXPR:
        blockExpr.~BlockExprData();
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        enumVariantExpr.~EnumVariantExprData();
        break;
    case NodeKind::EXPR_STMT:
        exprStmt.~ExprStmtData();
        break;
    case NodeKind::VAR_DECL:
        varDecl.~VarDeclData();
        break;
    case NodeKind::BLOCK:
        block.~BlockData();
        break;
    case NodeKind::FUNCTION_DECL:
        functionDecl.~OwningPtr();
        break;
    case NodeKind::EXTERN_DECL:
        externDecl.~ExternDeclData();
        break;
    case NodeKind::ENUM_DECL:
        enumDecl.~OwningPtr();
        break;
    case NodeKind::STRUCT_DECL:
        structDecl.~OwningPtr();
        break;
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        returnStmt.~ReturnStmtData();
        break;
    case NodeKind::IF_STMT:
        ifStmt.~IfStmtData();
        break;
    case NodeKind::IF_EXPR:
        ifExpr.~IfExprData();
        break;
    case NodeKind::WHILE_STMT:
        whileStmt.~WhileStmtData();
        break;
    case NodeKind::DO_STMT:
        doStmt.~DoStmtData();
        break;
    case NodeKind::FOR_STMT:
        forStmt.~ForStmtData();
        break;
    case NodeKind::RANGE_FOR_STMT:
        rangeForStmt.~RangeForStmtData();
        break;
    case NodeKind::BREAK_STMT:
        breakStmt.~BreakStmtData();
        break;
    case NodeKind::CONTINUE_STMT:
        continueStmt.~ContinueStmtData();
        break;
    case NodeKind::WITH_STMT:
        withStmt.~WithStmtData();
        break;
    case NodeKind::FOREACH_STMT:
        forEachStmt.~OwningPtr();
        break;
    case NodeKind::SWITCH_STMT:
        switchStmt.~SwitchStmtData();
        break;
    case NodeKind::FALLTHROUGH_STMT:
        fallthroughStmt.~FallthroughStmtData();
        break;
    case NodeKind::CAST_EXPR:
        castExpr.~CastExprData();
        break;
    case NodeKind::COROUTINE_FUNCTION_DECL:
        coroutineFunctionDecl.~OwningPtr();
        break;
    case NodeKind::YIELD_STMT:
        yieldStmt.~YieldStmtData();
        break;
    case NodeKind::GLOBAL_VAR_DECL:
        globalVarDecl.~GlobalVarDeclData();
        break;
    case NodeKind::ACTOR_FUNCTION_DECL:
        actorFunctionDecl.~OwningPtr();
        break;
    case NodeKind::SPAWN_EXPR:
        spawnExpr.~SpawnExprData();
        break;
    case NodeKind::SELF_EXPR:
        selfExpr.~SelfExprData();
        break;
    case NodeKind::MOVE_EXPR:
        moveExpr.~MoveExprData();
        break;
    case NodeKind::IMPORT_DECL:
        importDecl.~ImportDeclData();
        break;
    case NodeKind::EXPORT_DECL:
        exportDecl.~ExportDeclData();
        break;
    case NodeKind::RUN_EXPR:
        runExpr.~RunExprData();
        break;
    case NodeKind::ASSERT_DIRECTIVE:
        assertDirective.~AssertDirectiveData();
        break;
    case NodeKind::COMPTIME_IF:
        comptimeIf.~ComptimeIfData();
        break;
    case NodeKind::COMPTIME_SWITCH:
        comptimeSwitch.~ComptimeSwitchData();
        break;
    case NodeKind::TYPESUFFIX_DECL:
        typeSuffixDecl.~OwningPtr();
        break;
    case NodeKind::QUOTE_EXPR:
        quoteExpr.~OwningPtr();
        break;
    case NodeKind::SPLICE_EXPR:
        spliceExpr.~SpliceExprData();
        break;
    case NodeKind::SPLICE_LIST_EXPR:
        spliceListExpr.~SpliceListExprData();
        break;
    case NodeKind::GRAFT_DIRECTIVE:
        graftDirective.~GraftDirectiveData();
        break;
    case NodeKind::TYPE_REF:
        typeRef.~TypeRefData();
        break;
    case NodeKind::FIELD_DECL:
        fieldDecl.~FieldDeclData();
        break;
    case NodeKind::TYPE_APPLY:
        typeApply.~TypeApplyData();
        break;
    case NodeKind::DECORATOR_DECL:
        decoratorDecl.~DecoratorDeclData();
        break;
    case NodeKind::ASM_BLOCK:
        asmBlock.~OwningPtr();
        break;
    case NodeKind::ERROR_NODE:
        // No payload — the Node(NodeKind) ctor only sets `kind` and no union
        // member was placement-new'd. Nothing to destroy.
        break;
    }
}

void Node::setEnd(int eLine, int eCol) {
    endLine = eLine;
    endColumn = static_cast<uint16_t>(std::clamp(eCol, 0, int(UINT16_MAX)));
}

SourceLocation Node::getLocation() const {
    // An end held as 65535 can fall short of a start that is not: then the span is its start.
    const int end = endLine == line ? std::max<int>(endColumn, column) : endColumn;
    return SourceLocation(line, column, endLine, end, sourceId);
}

TypeInfo::ConstPointer Node::constructedType() const {
    return isConstructorCall ? call.constructed : nullptr;
}

const VisibleSet* Node::askedFrom() const {
    return isConstructorCall ? nullptr : call.asked;
}

void Node::setConstructorCall(TypeInfo::ConstPointer type) {
    isConstructorCall = true;
    call.constructed = type;
}

void Node::setAskedFrom(const VisibleSet* from) {
    isConstructorCall = false;
    call.asked = from;
}

std::unique_ptr<Node> Node::clone() const {
    auto result = cloneImpl();
    if (result) {
        // Preserve source location across clones. Without this, every clone
        // reports as line/col 0 and origin sourceId 0, which (a) makes
        // diagnostics useless when the cloned AST is the one the type
        // checker / IRGen errors on, and (b) breaks node-identity-by-
        // location lookups (e.g. genRunExpr's evaluation cache, which keys
        // on the source-level location of the RUN_EXPR so multiple IRGen
        // passes evaluating the same #run share one captured value).
        result->line = line;
        result->column = column;
        result->endLine = endLine;
        result->endColumn = endColumn;
        result->sourceId = sourceId;
        // Carried, or a CLONE of an already-checked qualified call loses which module it
        // named, and a grafted `mod.fn()` becomes an ambiguous `fn()`.
        result->moduleQualifier = moduleQualifier;
        result->endsComptimeBranch = endsComptimeBranch;
        if (ISymbol* label = result->loopLabel()) *label = loopLabelOf();   // a loop's `name:`
    }
    return result;
}

// Macro kernel — clear what type CHECKING wrote into a `quote { ... }` body before the
// TemplateStore hashes and stores it: inferred types and resolved callees, which the use
// site's checker works out again in its own compile. What the PARSER wrote stays -- a
// declaration's type, a cast's target, a literal's type -- since nothing recomputes it; the
// store encodes those by (name, module) (encodeQuoteImage) and each compile decodes them into
// its own registry, so no stored body holds a pointer into another compile's.
static void stripTypeInfoRec(Node& n) {
    switch (n.kind) {
    case NodeKind::CALL:
        n.call.inferredType = nullptr;
        n.call.resolvedCallable = nullptr;
        n.setAskedFrom(nullptr);   // nor a constructor call
        if (n.call.callee) stripTypeInfoRec(*n.call.callee);
        for (auto& a : n.call.args) if (a) stripTypeInfoRec(*a);
        break;
    case NodeKind::IDENTIFIER:
        n.identifier.inferredType = nullptr;
        n.identifier.resolvedFunction = nullptr;
        break;
    case NodeKind::BINARY:
        n.binary.inferredType = nullptr;
        if (n.binary.left)  stripTypeInfoRec(*n.binary.left);
        if (n.binary.right) stripTypeInfoRec(*n.binary.right);
        break;
    case NodeKind::UNARY:
        n.unary.inferredType = nullptr;
        if (n.unary.operand) stripTypeInfoRec(*n.unary.operand);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        n.incDec.inferredType = nullptr;
        if (n.incDec.operand) stripTypeInfoRec(*n.incDec.operand);
        break;
    case NodeKind::INDEX:
        n.index.inferredType = nullptr;
        if (n.index.array) stripTypeInfoRec(*n.index.array);
        for (auto& i : n.index.indices) if (i) stripTypeInfoRec(*i);
        break;
    case NodeKind::MEMBER_ACCESS:
        n.memberAccess.inferredType = nullptr;
        if (n.memberAccess.object) stripTypeInfoRec(*n.memberAccess.object);
        if (n.memberAccess.memberExpr) stripTypeInfoRec(*n.memberAccess.memberExpr);
        break;
    case NodeKind::IF_EXPR:
        n.ifExpr.resultType = nullptr;
        if (n.ifExpr.condition)  stripTypeInfoRec(*n.ifExpr.condition);
        if (n.ifExpr.thenBranch) stripTypeInfoRec(*n.ifExpr.thenBranch);
        if (n.ifExpr.elseBranch) stripTypeInfoRec(*n.ifExpr.elseBranch);
        break;
    case NodeKind::BLOCK_EXPR:
        n.blockExpr.resultType = nullptr;
        for (auto& s : n.blockExpr.statements) if (s) stripTypeInfoRec(*s);
        break;
    case NodeKind::BLOCK:
        for (auto& s : n.block.statements) if (s) stripTypeInfoRec(*s);
        break;
    case NodeKind::EXPR_STMT:
        if (n.exprStmt.expr) stripTypeInfoRec(*n.exprStmt.expr);
        break;
    case NodeKind::VAR_DECL:
        // Keep typeInfo: the declared type is the parser's (see above).
        if (n.varDecl.init) stripTypeInfoRec(*n.varDecl.init);
        if (Node* splice = n.varDecl.splices.name()) stripTypeInfoRec(*splice);
        break;
    case NodeKind::RETURN_STMT:
        if (n.returnStmt.value) stripTypeInfoRec(*n.returnStmt.value);
        break;
    case NodeKind::IF_STMT:
        if (n.ifStmt.condition)  stripTypeInfoRec(*n.ifStmt.condition);
        if (n.ifStmt.thenBranch) stripTypeInfoRec(*n.ifStmt.thenBranch);
        if (n.ifStmt.elseBranch) stripTypeInfoRec(*n.ifStmt.elseBranch);
        break;
    case NodeKind::WHILE_STMT:
        if (n.whileStmt.condition) stripTypeInfoRec(*n.whileStmt.condition);
        if (n.whileStmt.body)      stripTypeInfoRec(*n.whileStmt.body);
        break;
    case NodeKind::SPLICE_EXPR:
        if (n.spliceExpr.expr) stripTypeInfoRec(*n.spliceExpr.expr);
        break;
    case NodeKind::SPLICE_LIST_EXPR:
        if (n.spliceListExpr.expr) stripTypeInfoRec(*n.spliceListExpr.expr);
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        n.enumVariantExpr.inferredType = nullptr;
        n.enumVariantExpr.enumType = nullptr;
        if (n.enumVariantExpr.payload) stripTypeInfoRec(*n.enumVariantExpr.payload);
        break;
    case NodeKind::CAST_EXPR:
        n.castExpr.inferredType = nullptr;
        if (n.castExpr.operand) stripTypeInfoRec(*n.castExpr.operand);
        break;
    case NodeKind::STRUCT_LITERAL:
        n.structLiteral.inferredType = nullptr;
        for (auto& f : n.structLiteral.fieldValues) if (f) stripTypeInfoRec(*f);
        break;
    case NodeKind::BUFFER_LITERAL:
        n.bufferLiteral.inferredType = nullptr;
        for (auto& e : n.bufferLiteral.elements) if (e) stripTypeInfoRec(*e);
        break;
    default:
        // Leaves (LITERAL, STRING_LITERAL, CHAR_LITERAL, NULL_LITERAL) and
        // kinds without splice-bearing children — nothing to strip here.
        break;
    }
}

void Node::stripTypeInfo() {
    stripTypeInfoRec(*this);
}

void Node::retagSource(int from, int to) {
    if (sourceId == from) sourceId = to;
    forEachChildSlot([&](std::unique_ptr<Node>& child) {
        if (child) child->retagSource(from, to);
    });
}

// A `switch` / `#switch` body's clauses, deep-copied.
static std::vector<CaseClause> cloneCaseClauses(const std::vector<CaseClause>& cases) {
    std::vector<CaseClause> out;
    out.reserve(cases.size());
    for (const auto& clause : cases) {
        CaseClause c;
        c.isDefault = clause.isDefault;
        c.hasFallthrough = clause.hasFallthrough;
        for (const auto& val : clause.values) c.values.push_back(val->clone());
        for (const auto& stmt : clause.body) c.body.push_back(stmt->clone());
        out.push_back(std::move(c));
    }
    return out;
}

// A `switch` / `#switch` body's clauses for Node::print, one level below the switch.
static void printCaseClauses(const std::vector<CaseClause>& cases, int indent, std::ostream& os) {
    for (const auto& clause : cases) {
        ast_indent(indent + 1, os);
        if (clause.isDefault) {
            os << "default:\n";
        } else {
            os << "case ";
            for (size_t i = 0; i < clause.values.size(); ++i) {
                if (i > 0) os << ", ";
                os << "...";  // Just indicate values exist
            }
            os << ":\n";
        }
        for (const auto& stmt : clause.body) stmt->print(indent + 2, os);
        if (clause.hasFallthrough) {
            ast_indent(indent + 2, os);
            os << "fallthrough;\n";
        }
    }
}

std::unique_ptr<Node> Node::cloneImpl() const {
    switch (kind) {
    case NodeKind::LITERAL:
        return makeLiteral(literal.value, literal.type);
    case NodeKind::CHAR_LITERAL:
        return makeCharLiteral(charLiteral.value);
    case NodeKind::STRING_LITERAL:
        return makeStringLiteral(stringLiteral.value);
    case NodeKind::NULL_LITERAL:
        return makeNullLiteral(nullLiteral.type);
    case NodeKind::BUFFER_LITERAL:
        return makeBufferLiteral(clone_node_vec(bufferLiteral.elements),
            bufferLiteral.inferredType);
    case NodeKind::STRUCT_LITERAL:
        return makeStructLiteral(structLiteral.typeName,
            clone_node_vec(structLiteral.fieldValues),
            structLiteral.inferredType,
            moduleQualifier);
    case NodeKind::IDENTIFIER: {
        auto cloned = makeIdentifier(identifier.name);
        cloned->identifier.localScoped = identifier.localScoped;
        cloned->identifier.inferredType = identifier.inferredType;
        cloned->identifier.isFunctionRef = identifier.isFunctionRef;
        cloned->identifier.resolvedFunction = identifier.resolvedFunction;   // borrowed
        cloned->identifier.explicitTypeArgs = identifier.explicitTypeArgs;
        cloned->identifier.scopeSet = identifier.scopeSet;
        return cloned;
    }
    case NodeKind::UNARY: {
        auto cloned = makeUnary(unary.lexeme, unary.operand->clone());
        cloned->unary.inferredType = unary.inferredType;
        cloned->unary.resolvedOp = unary.resolvedOp;
        // The POSITION travels with the clone: a macro expansion or a generic
        // instantiation that dropped it would re-resolve the operator as prefix.
        cloned->unary.postfix = unary.postfix;
        cloned->unary.qualified = unary.qualified;
        return cloned;
    }
    case NodeKind::BINARY: {
        auto cloned = makeBinary(binary.lexeme, binary.left->clone(), binary.right->clone());
        cloned->binary.inferredType = binary.inferredType;
        cloned->binary.resolvedOp = binary.resolvedOp;
        cloned->binary.qualified = binary.qualified;
        return cloned;
    }
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC: {
        auto cloned = kind == NodeKind::PREFIX_INC_DEC
            ? makePrefixIncDec(incDec.op, incDec.operand->clone())
            : makeSuffixIncDec(incDec.op, incDec.operand->clone());
        cloned->incDec.inferredType = incDec.inferredType;
        cloned->incDec.resolvedOp = incDec.resolvedOp;
        return cloned;
    }
    case NodeKind::CALL: {
        auto cloned = makeCall(call.callee->clone(), clone_node_vec(call.args));
        cloned->call.inferredType = call.inferredType;
        if (isConstructorCall) cloned->setConstructorCall(constructedType());
        else                   cloned->setAskedFrom(askedFrom());
        // resolvedCallable is borrowed (CallableRegistry owns it); copy the
        // pointer so IRGen on the clone takes the constructor / direct-call
        // fast path. Without this, a cloned CALL with isConstructorCall=true
        // falls through to the indirect-call path and dereferences a null
        // calleeType — most visibly when a global initializer like
        // `string G = string("hi");` reaches generateInitFunction.
        cloned->call.resolvedCallable = call.resolvedCallable;
        return cloned;
    }
    case NodeKind::INDEX: {
        auto cloned = makeIndex(index.array->clone(), clone_node_vec(index.indices));
        cloned->index.inferredType = index.inferredType;
        cloned->index.resolvedOp = index.resolvedOp;
        cloned->index.resultIsValue = index.resultIsValue;
        return cloned;
    }
    case NodeKind::MEMBER_ACCESS: {
        auto cloned = makeMemberAccess(
            memberAccess.object ? memberAccess.object->clone() : nullptr,
            memberAccess.member);
        cloned->memberAccess.inferredType = memberAccess.inferredType;
        if (memberAccess.memberExpr) {
            cloned->memberAccess.memberExpr = memberAccess.memberExpr->clone();
        }
        return cloned;
    }
    case NodeKind::LAMBDA:
        return makeLambda(lambda.names, lambda.type, lambda.body->clone());
    case NodeKind::CLOSURE: {
        auto cloned = makeClosure(closure->paramNames, closure->type, closure->body->clone());
        cloned->closure->capturedNames = closure->capturedNames;
        cloned->closure->capturedTypes = closure->capturedTypes;
        return cloned;
    }
    case NodeKind::COROUTINE_LITERAL: {
        auto cloned = makeCoroutineLiteral(
            coroutineLiteral->paramNames, coroutineLiteral->type,
            coroutineLiteral->yieldType, coroutineLiteral->messageType,
            coroutineLiteral->body->clone());
        cloned->coroutineLiteral->capturedNames = coroutineLiteral->capturedNames;
        cloned->coroutineLiteral->capturedTypes = coroutineLiteral->capturedTypes;
        return cloned;
    }
    case NodeKind::BLOCK_EXPR: {
        auto cloned = makeBlockExpr(clone_node_vec(blockExpr.statements));
        cloned->blockExpr.resultType = blockExpr.resultType;
        return cloned;
    }
    case NodeKind::ENUM_VARIANT_EXPR: {
        auto cloned = makeEnumVariantExpr(enumVariantExpr.enumName, enumVariantExpr.variantName,
            enumVariantExpr.payload ? enumVariantExpr.payload->clone() : nullptr,
            moduleQualifier);
        cloned->enumVariantExpr.inferredType = enumVariantExpr.inferredType;
        cloned->enumVariantExpr.enumType = enumVariantExpr.enumType;
        cloned->enumVariantExpr.emptyConstruct = enumVariantExpr.emptyConstruct;
        return cloned;
    }
    case NodeKind::IF_EXPR: {
        auto cloned = makeIfExpr(ifExpr.condition->clone(), ifExpr.thenBranch->clone(),
            ifExpr.elseBranch->clone());
        cloned->ifExpr.resultType = ifExpr.resultType;
        return cloned;
    }
    case NodeKind::CAST_EXPR:
        return makeCastExpr(castExpr.targetType, castExpr.operand->clone());
    case NodeKind::SPAWN_EXPR: {
        auto cloned = makeSpawnExpr(
            spawnExpr.actorExpr->clone(),
            clone_node_vec(spawnExpr.args),
            spawnExpr.stackSizeKB);
        cloned->spawnExpr.inferredType = spawnExpr.inferredType;
        return cloned;
    }
    case NodeKind::SELF_EXPR: {
        auto cloned = makeSelfExpr();
        cloned->selfExpr.inferredType = selfExpr.inferredType;
        return cloned;
    }
    case NodeKind::MOVE_EXPR: {
        auto cloned = makeMoveExpr(moveExpr.value->clone());
        cloned->moveExpr.inferredType = moveExpr.inferredType;
        return cloned;
    }
    default:
        return cloneStmtKinds();
    }
}

std::unique_ptr<Node> Node::cloneStmtKinds() const {
    switch (kind) {
    case NodeKind::EXPR_STMT:
        return makeExprStmt(exprStmt.expr->clone());
    case NodeKind::VAR_DECL: {
        auto cloned = makeVarDecl(varDecl.typeInfo, varDecl.name, varDecl.isConst,
            varDecl.init ? varDecl.init->clone() : nullptr);
        cloned->varDecl.noInit = varDecl.noInit;   // `= noinit` opt-out survives clone/specialization
        cloned->varDecl.extendTemporaries = varDecl.extendTemporaries;
        cloned->varDecl.typeDeduced = varDecl.typeDeduced;
        // Macro kernel -- preserve the name and type splice expressions
        // through clone so collectSplices / __syn_instantiate find the same
        // SPLICE_EXPR nodes in the arena's cloned template.
        cloned->varDecl.splices = varDecl.splices.clone();
        cloned->varDecl.scopeSet = varDecl.scopeSet;
        return cloned;
    }
    case NodeKind::BLOCK: {
        auto cloned = makeBlock(clone_node_vec(block.statements));
        cloned->block.typeAliases = block.typeAliases;
        return cloned;
    }
    case NodeKind::RETURN_STMT:
        return makeReturnStmt(returnStmt.value ? returnStmt.value->clone() : nullptr);
    case NodeKind::CALLER_RETURN_STMT:
        return makeCallerReturnStmt(returnStmt.value ? returnStmt.value->clone() : nullptr);
    case NodeKind::IF_STMT:
        return makeIfStmt(ifStmt.condition->clone(), ifStmt.thenBranch->clone(),
            ifStmt.elseBranch ? ifStmt.elseBranch->clone() : nullptr);
    case NodeKind::WHILE_STMT:
        return makeWhileStmt(whileStmt.condition->clone(), whileStmt.body->clone());
    case NodeKind::DO_STMT:
        return makeDoStmt(doStmt.condition->clone(), doStmt.body->clone());
    case NodeKind::FOR_STMT:
        return makeForStmt(forStmt.init ? forStmt.init->clone() : nullptr,
            forStmt.condition ? forStmt.condition->clone() : nullptr,
            forStmt.increment ? forStmt.increment->clone() : nullptr,
            forStmt.body->clone());
    case NodeKind::RANGE_FOR_STMT:
        return makeRangeForStmt(rangeForStmt.start->clone(),
            rangeForStmt.end->clone(),
            rangeInclusive,
            rangeForStmt.varName,
            rangeForStmt.body->clone());
    case NodeKind::BREAK_STMT:
        return makeBreakStmt(breakStmt.label,
            breakStmt.value ? breakStmt.value->clone() : nullptr);
    case NodeKind::CONTINUE_STMT:
        return makeContinueStmt(continueStmt.label);
    case NodeKind::WITH_STMT:
        return makeWithStmt(withStmt.object->clone(), withStmt.body->clone());
    case NodeKind::FOREACH_STMT:
        return makeForEachStmt(forEachStmt->source->clone(), forEachStmt->elementName,
            forEachStmt->indexName, forEachStmt->hasIndex, forEachStmt->isConst,
            forEachStmt->body->clone());
    case NodeKind::SWITCH_STMT: {
        auto cloned = makeSwitchStmt(switchStmt.expr->clone());
        cloned->switchStmt.cases = cloneCaseClauses(switchStmt.cases);
        return cloned;
    }
    case NodeKind::FALLTHROUGH_STMT:
        return makeFallthroughStmt();
    case NodeKind::YIELD_STMT:
        return makeYieldStmt(yieldStmt.value ? yieldStmt.value->clone() : nullptr);
    default:
        return cloneDeclKinds();
    }
}

std::unique_ptr<Node> Node::cloneDeclKinds() const {
    switch (kind) {
    case NodeKind::FUNCTION_DECL: {
        // body is null for a `= delete` declaration.
        auto body = functionDecl->body ? functionDecl->body->clone() : nullptr;
        auto cloned = functionDecl->isOperator
            ? makeOperatorDecl(functionDecl->name, functionDecl->type, functionDecl->paramNames,
                               std::move(body), functionDecl->fixity)
            : makeFunctionDecl(functionDecl->name, functionDecl->type, functionDecl->paramNames,
                               std::move(body));
        cloned->functionDecl->typeParams = functionDecl->typeParams;
        cloned->functionDecl->valueParams = functionDecl->valueParams;
        cloned->functionDecl->isInline = functionDecl->isInline;
        cloned->functionDecl->noInline = functionDecl->noInline;
        cloned->functionDecl->noDiscard = functionDecl->noDiscard;
        // A hook cloned through a macro expansion must still be one.
        cloned->functionDecl->onEntry = functionDecl->onEntry;
        cloned->functionDecl->onExit = functionDecl->onExit;
        cloned->functionDecl->deleted = functionDecl->deleted;
        cloned->functionDecl->mangledName = functionDecl->mangledName;
        cloned->functionDecl->paramScopeSet = functionDecl->paramScopeSet;
        // paramNameExprs: parallel splice-list. Clone the
        // contained SPLICE_EXPRs so __syn_instantiate finds the
        // SAME nodes (slot stamping) in the cloned template.
        cloned->functionDecl->paramNameExprs.reserve(functionDecl->paramNameExprs.size());
        for (auto& pe : functionDecl->paramNameExprs) {
            cloned->functionDecl->paramNameExprs.push_back(pe ? pe->clone() : nullptr);
        }
        cloned->functionDecl->paramTypeExprs.reserve(functionDecl->paramTypeExprs.size());
        for (auto& te : functionDecl->paramTypeExprs) {
            cloned->functionDecl->paramTypeExprs.push_back(te ? te->clone() : nullptr);
        }
        if (functionDecl->returnTypeExpr) cloned->functionDecl->returnTypeExpr = functionDecl->returnTypeExpr->clone();
        if (functionDecl->nameExpr) cloned->functionDecl->nameExpr = functionDecl->nameExpr->clone();
        return cloned;
    }
    case NodeKind::EXTERN_DECL: {
        auto cloned = makeExternDecl(externDecl.name, externDecl.type, externDecl.libraryPath,
                                     externDecl.alias, externDecl.isVariadic);
        cloned->externDecl.exported = externDecl.exported;
        return cloned;
    }
    case NodeKind::ENUM_DECL: {
        auto cloned = makeEnumDecl(enumDecl->name, enumDecl->tagType, enumDecl->variants);
        cloned->enumDecl->typeParams = enumDecl->typeParams;
        return cloned;
    }
    case NodeKind::STRUCT_DECL: {
        auto cloned = makeStructDecl(structDecl->name);
        cloned->structDecl->typeParams = structDecl->typeParams;
        cloned->structDecl->typeAliases = structDecl->typeAliases;
        cloned->structDecl->fieldDecls.reserve(structDecl->fieldDecls.size());
        for (const auto& fd : structDecl->fieldDecls) {
            cloned->structDecl->fieldDecls.push_back(fd ? fd->clone() : nullptr);
        }
        if (structDecl->nameExpr) cloned->structDecl->nameExpr = structDecl->nameExpr->clone();
        return cloned;
    }
    case NodeKind::COROUTINE_FUNCTION_DECL:
        return makeCoroutineFunctionDecl(
            coroutineFunctionDecl->name, coroutineFunctionDecl->type,
            coroutineFunctionDecl->yieldType, coroutineFunctionDecl->messageType,
            coroutineFunctionDecl->paramNames, coroutineFunctionDecl->body->clone());
    case NodeKind::GLOBAL_VAR_DECL:
        return makeGlobalVarDecl(globalVarDecl.typeInfo, globalVarDecl.name,
            globalVarDecl.isConst, globalVarDecl.isThreadlocal,
            globalVarDecl.init ? globalVarDecl.init->clone() : nullptr);
    case NodeKind::ACTOR_FUNCTION_DECL:
        return makeActorFunctionDecl(
            actorFunctionDecl->name, actorFunctionDecl->type,
            actorFunctionDecl->messageType, actorFunctionDecl->paramNames,
            actorFunctionDecl->body->clone());
    case NodeKind::IMPORT_DECL:
        return makeImportDecl(importDecl.modulePath, importDecl.alias);
    case NodeKind::EXPORT_DECL:
        return makeExportDecl(exportDecl.declaration ? exportDecl.declaration->clone() : nullptr);
    case NodeKind::RUN_EXPR: {
        auto cloned = makeRunExpr(runExpr.body ? runExpr.body->clone() : nullptr);
        cloned->runExpr.inferredType = runExpr.inferredType;
        return cloned;
    }
    case NodeKind::ASSERT_DIRECTIVE:
        return makeAssertDirective(
            assertDirective.condition ? assertDirective.condition->clone() : nullptr,
            assertDirective.message);
    case NodeKind::COMPTIME_IF:
        return makeComptimeIf(comptimeIf.condition->clone(), comptimeIf.thenBranch->clone(),
            comptimeIf.elseBranch ? comptimeIf.elseBranch->clone() : nullptr);
    case NodeKind::COMPTIME_SWITCH: {
        auto cloned = makeComptimeSwitch(comptimeSwitch.expr->clone());
        cloned->comptimeSwitch.cases = cloneCaseClauses(comptimeSwitch.cases);
        return cloned;
    }
    case NodeKind::TYPESUFFIX_DECL: {
        return makeTypeSuffixDecl(typeSuffixDecl->binderName,
                                  typeSuffixDecl->suffixTokens,
                                  typeSuffixDecl->rhsType,
                                  typeSuffixDecl->module);
    }
    case NodeKind::QUOTE_EXPR: {
        auto cloned = makeQuoteExpr(quoteExpr->body ? quoteExpr->body->clone() : nullptr);
        cloned->quoteExpr->inferredType = quoteExpr->inferredType;
        for (const auto& fe : quoteExpr->fillExprs) {
            cloned->quoteExpr->fillExprs.push_back(fe ? fe->clone() : nullptr);
        }
        cloned->quoteExpr->isListSplice = quoteExpr->isListSplice;
        // `modes` is parallel to fillExprs and says which fills came from the
        // `#x` family rather than `$x`, so dropping it silently demotes every `#` fill in a cloned quote to Identity -- the
        // lift picks the wrong __syn_*_lit and the splice stops being parsed as
        // source. `splicesCollected` likewise has to survive, or the clone
        // re-harvests a body whose operands have already been moved out.
        cloned->quoteExpr->modes = quoteExpr->modes;
        cloned->quoteExpr->splicesCollected = quoteExpr->splicesCollected;
        return cloned;
    }
    case NodeKind::SPLICE_EXPR: {
        // Preserve the slot index — collectSplices stamps this on the
        // templateClone's SPLICE_EXPRs during QUOTE_EXPR type-check;
        // __syn_instantiate's fillHolesInPlace walks the clone of the
        // arena entry and replaces hole-marked splices (slot >= 0)
        // with their fills. If clone() reset slot to -1, the holes
        // would never be filled and the cloned template would surface
        // unresolved SPLICE_EXPRs at the use site.
        auto cloned = makeSpliceExpr(spliceExpr.expr ? spliceExpr.expr->clone() : nullptr);
        cloned->spliceExpr.slot = spliceExpr.slot;
        cloned->spliceExpr.mode = spliceExpr.mode;
        return cloned;
    }
    case NodeKind::SPLICE_LIST_EXPR: {
        auto cloned = makeSpliceListExpr(spliceListExpr.expr ? spliceListExpr.expr->clone() : nullptr);
        cloned->spliceListExpr.slot = spliceListExpr.slot;
        cloned->spliceListExpr.mode = spliceListExpr.mode;
        return cloned;
    }
    case NodeKind::GRAFT_DIRECTIVE: {
        auto cloned = makeGraftDirective(
            graftDirective.sourceExpr ? graftDirective.sourceExpr->clone() : nullptr);
        if (graftDirective.resolvedExpr) {
            cloned->graftDirective.resolvedExpr = graftDirective.resolvedExpr->clone();
        }
        cloned->graftDirective.aliasName = graftDirective.aliasName;
        cloned->graftDirective.boundTypePlaceholder = graftDirective.boundTypePlaceholder;
        return cloned;
    }
    case NodeKind::TYPE_REF:
        return makeTypeRef(typeRef.type);
    case NodeKind::FIELD_DECL: {
        auto cloned = makeFieldDecl(fieldDecl.name, fieldDecl.typeInfo);
        cloned->fieldDecl.splices = fieldDecl.splices.clone();
        cloned->fieldDecl.scopeSet = fieldDecl.scopeSet;
        return cloned;
    }
    case NodeKind::TYPE_APPLY: {
        auto cloned = makeTypeApply(typeApply.templateName, typeApply.templateModule);
        cloned->typeApply.typeArgs.reserve(typeApply.typeArgs.size());
        for (const auto& a : typeApply.typeArgs) {
            cloned->typeApply.typeArgs.push_back(a ? a->clone() : nullptr);
        }
        return cloned;
    }
    case NodeKind::DECORATOR_DECL: {
        return makeDecoratorDecl(
            decoratorDecl.decoratorExpr ? decoratorDecl.decoratorExpr->clone() : nullptr,
            decoratorDecl.decoratedDecl ? decoratorDecl.decoratedDecl->clone() : nullptr);
    }
    case NodeKind::ASM_BLOCK: {
        // COPY THE WHOLE STRUCT, then fix up only the members that need a deep
        // copy. Enumerating fields by hand here silently drops every field
        // added afterwards -- a dropped AsmInstr::hasLockPrefix, say, leaves a
        // `lock xadd` that still assembles and runs but is not atomic.
        // Whole-struct copy makes the whole class unrepresentable.
        std::vector<AsmConstraint> clonedConstraints;
        clonedConstraints.reserve(asmBlock->constraints.size());
        for (const auto& c : asmBlock->constraints) {
            AsmConstraint cc;
            cc.kind      = c.kind;
            cc.physReg   = c.physReg;
            cc.byteCount = c.byteCount;
            // The only member that cannot be copied: a unique_ptr subtree.
            cc.valueExpr = c.valueExpr ? c.valueExpr->clone() : nullptr;
            clonedConstraints.push_back(std::move(cc));
        }
        // AsmInstr holds no owning pointers (operands and locals are values),
        // so a plain copy is complete by construction.
        std::vector<AsmInstr> clonedInstrs = asmBlock->instructions;
        std::vector<AsmLocal> clonedLocals = asmBlock->locals;   // trivial copy
        return makeAsmBlock(asmBlock->mode, std::move(clonedConstraints),
                            std::move(clonedInstrs), std::move(clonedLocals));
    }
    case NodeKind::ERROR_NODE:
        return makeError();
    default:
        throw std::runtime_error("Node::clone: unhandled NodeKind " + std::to_string((int)kind));
    }
}

bool Node::writesParam(ISymbol param, bool pointerValueOnly, const TypeRegistry& types) const {
    auto sub = [&](const std::unique_ptr<Node>& c) {
        return c && c->writesParam(param, pointerValueOnly, types);
    };
    // Is `target` the parameter as this mode means it: rooted at it, or, for the pointer
    // alone, the bare name (`param.f` names the pointee, not the pointer).
    auto names = [&](const std::unique_ptr<Node>& target) {
        if (!target) return false;
        if (pointerValueOnly)
            return target->kind == NodeKind::IDENTIFIER && target->identifier.name == param;
        return target->lvalueRootIdent() == param;
    };
    switch (kind) {
        // The write forms. An assignment (plain or compound) whose left side
        // roots at the parameter, and ++/-- on it. On a pointer, only the rebinding
        // operators change the pointer; `=` and the compound forms write through it.
        case NodeKind::BINARY:
            if (sym::isAssignmentOp(binary.lexeme) && names(binary.left)) {
                if (!pointerValueOnly) return true;
                if (sym::isPointerAssignmentOp(binary.lexeme)) return true;
            }
            return sub(binary.left) || sub(binary.right);

        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            if (names(incDec.operand) && (!pointerValueOnly || sym::isPointerIncDecOp(incDec.op)))
                return true;
            return sub(incDec.operand);

        // Address-of is a write in disguise: whoever receives the pointer may
        // store through it, and this analysis does not follow pointers.
        case NodeKind::UNARY:
            if (unary.lexeme == sym::OP_AMPERSAND && names(unary.operand)) return true;
            return sub(unary.operand);

        // Pass-through shapes.
        case NodeKind::BLOCK:
            for (const auto& s : block.statements) if (sub(s)) return true;
            return false;
        case NodeKind::EXPR_STMT:   return sub(exprStmt.expr);
        case NodeKind::VAR_DECL:    return sub(varDecl.init);
        case NodeKind::RETURN_STMT: return sub(returnStmt.value);
        case NodeKind::IF_STMT:
            return sub(ifStmt.condition) || sub(ifStmt.thenBranch) || sub(ifStmt.elseBranch);
        case NodeKind::WHILE_STMT: return sub(whileStmt.condition) || sub(whileStmt.body);
        case NodeKind::DO_STMT:    return sub(doStmt.body) || sub(doStmt.condition);
        case NodeKind::FOR_STMT:
            return sub(forStmt.init) || sub(forStmt.condition) || sub(forStmt.increment) ||
                   sub(forStmt.body);
        case NodeKind::RANGE_FOR_STMT:
            return sub(rangeForStmt.start) || sub(rangeForStmt.end) || sub(rangeForStmt.body);
        case NodeKind::FOREACH_STMT: return sub(forEachStmt->source) || sub(forEachStmt->body);
        case NodeKind::SWITCH_STMT:
            if (sub(switchStmt.expr)) return true;
            for (const auto& c : switchStmt.cases) for (const auto& s : c.body) if (sub(s)) return true;
            return false;
        case NodeKind::BREAK_STMT: return sub(breakStmt.value);
        case NodeKind::CONTINUE_STMT:
        case NodeKind::FALLTHROUGH_STMT:
            return false;
        case NodeKind::MEMBER_ACCESS: return sub(memberAccess.object);
        case NodeKind::INDEX:
            if (sub(index.array)) return true;
            for (const auto& ix : index.indices) if (sub(ix)) return true;
            return false;
        case NodeKind::CAST_EXPR: return sub(castExpr.operand);
        case NodeKind::CALL: {
            // AUTO-REF IS A WRITE IN DISGUISE, exactly as `&param` is above, and it has no
            // `&` in the source to notice. `_grow(arr, n)` takes `Array<T>` by value, which
            // for a cleanup type is passed BY REFERENCE, so the callee reallocates and
            // writes the new pointer back through it. The argument node is a bare
            // IDENTIFIER, so the recursion below sees nothing. Missing it is a miscompile:
            // `push`'s `arr` gets a private spill home, `_grow`'s write-back lands there,
            // and the caller keeps a freed buffer.
            //
            // Keyed on the CALLEE's parameter type rather than on the argument, because
            // that is what decides whether the callee can write back: a pointer parameter
            // (auto-ref) or a by-value parameter needing cleanup (borrowed) both can; a
            // plain small value cannot. For the pointer alone only a `T**` parameter can.
            if (sub(call.callee)) return true;
            const CallableInfo* callee = call.resolvedCallable;
            for (size_t ai = 0; ai < call.args.size(); ++ai) {
                const Node* a = call.args[ai].get();
                if (!a) continue;
                // The BAIL is what needs to be visible here: this predicate answering
                // "no" silently is a miscompile, not a missed optimisation, so every
                // argument it declines reports which of the three facts it lacked --
                // the root identifier, the resolved callee, or the parameter type.
                if (inlineDebugEnabled()) {
                    auto root = a->lvalueRootIdent();
                    const auto* sigp = callee ? &callee->paramTypes() : nullptr;
                    auto pt = (sigp && ai + 1 < sigp->size()) ? (*sigp)[ai + 1] : nullptr;
                    fprintf(stderr,
                        "[writes-param] seek='%s' arg%zu kind=%d root='%s' callee='%s' "
                        "paramType='%s' ptr=%d cleanup=%d\n",
                        param.c_str(), ai, (int)a->kind,
                        root.empty() ? "<none>" : root.c_str(),
                        callee ? callee->name.c_str() : "<unresolved>",
                        pt ? pt->name.c_str() : "<none>",
                        pt ? (int)pt->isPointer() : -1,
                        pt ? (int)types.needsCleanup(pt) : -1);
                    fflush(stderr);
                }
                if (names(call.args[ai])) {
                    if (!callee) return true;            // unknown callee: assume it writes
                    const auto& sig = callee->paramTypes();
                    const size_t pi = ai + 1;            // [0] is the return type
                    if (pi >= sig.size()) return true;   // variadic / mismatch: assume
                    auto pt = sig[pi];
                    if (!pt) return true;
                    // CONST is the whole discrimination: a `const` parameter cannot write
                    // back. Without this the predicate answers "writes" at `len(arr)` --
                    // `const Array<T>` -- and is wrong about any body whose only such call
                    // is a const reader. Not a const
                    // POINTER (`T* const`): const is shallow, so an auto-ref into one writes.
                    if (pt->isConst() && !pt->isPointer()) { /* read-only: cannot write back */ }
                    else if (pointerValueOnly) {
                        const TypeInfo* pp = pt->unwrap();
                        if (pp->isPointer() && pp->base && pp->base->isPointer()) return true;
                    }
                    else if (pt->isPointer() || types.needsCleanup(pt)) return true;
                }
                if (a->writesParam(param, pointerValueOnly, types)) return true;
            }
            return false;
        }

        // Value-building expressions: they READ their operands. Enumerated
        // rather than left to the conservative default because that default is
        // not free -- a false "writes" makes the caller copy a parameter it did
        // not need to, and a copied out-parameter (as `return
        // WidgetCmd::SplitChild(...)`, an ENUM_VARIANT_EXPR, would copy) breaks
        // the code that relies on it.
        case NodeKind::ENUM_VARIANT_EXPR: return sub(enumVariantExpr.payload);
        case NodeKind::STRUCT_LITERAL:
            for (const auto& f : structLiteral.fieldValues) if (sub(f)) return true;
            return false;
        case NodeKind::BUFFER_LITERAL:
            for (const auto& e : bufferLiteral.elements) if (sub(e)) return true;
            return false;
        case NodeKind::IF_EXPR:
            return sub(ifExpr.condition) || sub(ifExpr.thenBranch) || sub(ifExpr.elseBranch);
        case NodeKind::BLOCK_EXPR:
            for (const auto& s : blockExpr.statements) if (sub(s)) return true;
            return false;

        // Leaves: nothing to write through.
        case NodeKind::IDENTIFIER:
        case NodeKind::LITERAL:
        case NodeKind::CHAR_LITERAL:
        case NodeKind::STRING_LITERAL:
        case NodeKind::NULL_LITERAL:
            return false;

        // Anything not enumerated is treated as WRITING. For the inliner's parameter
        // isolation that costs at most a copy the alias would have saved, and for the
        // eliminated-by-inlining discount a statement not credited; the opposite default
        // would be a silent miscompile.
        default:
            return true;
    }
}

void Node::forEachStoredCallable(const std::function<void(CallableInfo*)>& fn) const {
    auto one = [&](CallableInfo* c) { if (c) fn(c); };
    if (kind == NodeKind::UNARY) one(unary.resolvedOp);
    else if (kind == NodeKind::BINARY) one(binary.resolvedOp);
    else if (kind == NodeKind::PREFIX_INC_DEC || kind == NodeKind::SUFFIX_INC_DEC) one(incDec.resolvedOp);
    else if (kind == NodeKind::CALL) one(call.resolvedCallable);
    else if (kind == NodeKind::IDENTIFIER) one(identifier.resolvedFunction);
    else if (kind == NodeKind::INDEX) one(index.resolvedOp);
    else if (kind == NodeKind::FOREACH_STMT) {
        one(forEachStmt->iterBegin);
        one(forEachStmt->iterEnd);
        one(forEachStmt->iterAdvance);
        one(forEachStmt->iterNeq);
        one(forEachStmt->iterAccess);
        one(forEachStmt->iterValue);
    }
}

void Node::forEachChild(const std::function<void(const Node&)>& fn) const {
    // The walk only reads through the slots it is handed.
    const_cast<Node*>(this)->forEachChildSlot([&](std::unique_ptr<Node>& c) { if (c) fn(*c); });
}

void Node::locateUnlocated(const SourceLocation& at) {
    if (line == 0) {
        setLocation(at.startLine, at.startColumn, at.endLine, at.endColumn);
        sourceId = at.sourceId;
    }
    forEachChildSlot([&](std::unique_ptr<Node>& c) { if (c) c->locateUnlocated(at); });
}

void Node::forEachChildSlot(const std::function<void(std::unique_ptr<Node>&)>& fn) {
    auto one  = [&](std::unique_ptr<Node>& c) { fn(c); };
    auto many = [&](NodeList& v) { for (auto& c : v) fn(c); };
    auto cases = [&](std::vector<CaseClause>& cs) {
        for (auto& cl : cs) { many(cl.values); many(cl.body); }
    };
    auto splices = [&](DeclSplices& s) {
        if (s.carriers) { one(s.carriers->name); one(s.carriers->type); }
    };
    switch (kind) {
    case NodeKind::LITERAL: case NodeKind::CHAR_LITERAL: case NodeKind::STRING_LITERAL:
    case NodeKind::NULL_LITERAL: case NodeKind::IDENTIFIER: case NodeKind::EXTERN_DECL:
    case NodeKind::ENUM_DECL: case NodeKind::CONTINUE_STMT: case NodeKind::FALLTHROUGH_STMT:
    case NodeKind::SELF_EXPR: case NodeKind::IMPORT_DECL: case NodeKind::TYPESUFFIX_DECL:
    case NodeKind::TYPE_REF: case NodeKind::ERROR_NODE:
        return;
    case NodeKind::BUFFER_LITERAL: many(bufferLiteral.elements); return;
    case NodeKind::STRUCT_LITERAL: many(structLiteral.fieldValues); return;
    case NodeKind::UNARY: one(unary.operand); return;
    case NodeKind::BINARY: one(binary.left); one(binary.right); return;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC: one(incDec.operand); return;
    case NodeKind::CALL: one(call.callee); many(call.args); return;
    case NodeKind::INDEX: one(index.array); many(index.indices); return;
    case NodeKind::MEMBER_ACCESS: one(memberAccess.object); one(memberAccess.memberExpr); return;
    case NodeKind::LAMBDA: one(lambda.body); return;
    case NodeKind::CLOSURE: one(closure->body); return;
    case NodeKind::COROUTINE_LITERAL: one(coroutineLiteral->body); return;
    case NodeKind::BLOCK_EXPR: many(blockExpr.statements); return;
    case NodeKind::ENUM_VARIANT_EXPR: one(enumVariantExpr.payload); return;
    case NodeKind::CAST_EXPR: one(castExpr.operand); return;
    case NodeKind::IF_EXPR:
        one(ifExpr.condition); one(ifExpr.thenBranch); one(ifExpr.elseBranch); return;
    case NodeKind::EXPR_STMT: one(exprStmt.expr); return;
    case NodeKind::VAR_DECL: one(varDecl.init); splices(varDecl.splices); return;
    case NodeKind::BLOCK: many(block.statements); return;
    case NodeKind::FUNCTION_DECL:
        one(functionDecl->body); many(functionDecl->paramNameExprs); one(functionDecl->nameExpr);
        many(functionDecl->paramTypeExprs); one(functionDecl->returnTypeExpr);
        return;
    case NodeKind::STRUCT_DECL: many(structDecl->fieldDecls); one(structDecl->nameExpr); return;
    case NodeKind::RETURN_STMT: case NodeKind::CALLER_RETURN_STMT: one(returnStmt.value); return;
    case NodeKind::IF_STMT:
        one(ifStmt.condition); one(ifStmt.thenBranch); one(ifStmt.elseBranch); return;
    case NodeKind::WHILE_STMT: one(whileStmt.condition); one(whileStmt.body); return;
    case NodeKind::DO_STMT: one(doStmt.condition); one(doStmt.body); return;
    case NodeKind::FOR_STMT:
        one(forStmt.init); one(forStmt.condition); one(forStmt.increment); one(forStmt.body);
        return;
    case NodeKind::RANGE_FOR_STMT:
        one(rangeForStmt.start); one(rangeForStmt.end); one(rangeForStmt.body); return;
    case NodeKind::BREAK_STMT: one(breakStmt.value); return;
    case NodeKind::WITH_STMT: one(withStmt.object); one(withStmt.body); return;
    case NodeKind::FOREACH_STMT: one(forEachStmt->source); one(forEachStmt->body); return;
    case NodeKind::SWITCH_STMT: one(switchStmt.expr); cases(switchStmt.cases); return;
    case NodeKind::COROUTINE_FUNCTION_DECL: one(coroutineFunctionDecl->body); return;
    case NodeKind::YIELD_STMT: one(yieldStmt.value); return;
    case NodeKind::GLOBAL_VAR_DECL: one(globalVarDecl.init); return;
    case NodeKind::ACTOR_FUNCTION_DECL: one(actorFunctionDecl->body); return;
    case NodeKind::SPAWN_EXPR: one(spawnExpr.actorExpr); many(spawnExpr.args); return;
    case NodeKind::MOVE_EXPR: one(moveExpr.value); return;
    case NodeKind::EXPORT_DECL: one(exportDecl.declaration); return;
    case NodeKind::RUN_EXPR: one(runExpr.body); return;
    case NodeKind::ASSERT_DIRECTIVE: one(assertDirective.condition); return;
    case NodeKind::COMPTIME_IF:
        one(comptimeIf.condition); one(comptimeIf.thenBranch); one(comptimeIf.elseBranch);
        return;
    case NodeKind::COMPTIME_SWITCH: one(comptimeSwitch.expr); cases(comptimeSwitch.cases); return;
    case NodeKind::QUOTE_EXPR: one(quoteExpr->body); many(quoteExpr->fillExprs); return;
    case NodeKind::SPLICE_EXPR: one(spliceExpr.expr); return;
    case NodeKind::SPLICE_LIST_EXPR: one(spliceListExpr.expr); return;
    case NodeKind::GRAFT_DIRECTIVE:
        one(graftDirective.sourceExpr); one(graftDirective.resolvedExpr); return;
    case NodeKind::FIELD_DECL: splices(fieldDecl.splices); return;
    case NodeKind::TYPE_APPLY: many(typeApply.typeArgs); return;
    case NodeKind::DECORATOR_DECL:
        one(decoratorDecl.decoratorExpr); one(decoratorDecl.decoratedDecl); return;
    case NodeKind::ASM_BLOCK:
        for (auto& c : asmBlock->constraints) one(c.valueExpr);
        return;
    }
    throw std::runtime_error("Node::forEachChildSlot: unhandled NodeKind " +
                             std::to_string(static_cast<int>(kind)));
}

void Node::print(int indent, std::ostream& os) const {
    switch (kind) {
    case NodeKind::LITERAL:
        ast_indent(indent, os);
        os << "Literal(" << literal.value << " : ";
        if (literal.type)
            os << literal.type->name;
        else
            os << "unknown";
        os << ")\n";
        break;
    case NodeKind::CHAR_LITERAL:
        ast_indent(indent, os);
        os << "CharLiteral('" << charLiteral.value << "')\n";
        break;
    case NodeKind::STRING_LITERAL:
        ast_indent(indent, os);
        os << "StringLiteral(\"" << stringLiteral.value << "\")\n";
        break;
    case NodeKind::NULL_LITERAL:
        ast_indent(indent, os);
        os << "NullLiteral";
        if (nullLiteral.type) {
            os << " : " << nullLiteral.type->name;
        }
        os << "\n";
        break;
    case NodeKind::BUFFER_LITERAL:
        ast_indent(indent, os);
        os << "BufferLiteral <\n";
        for (const auto& elem : bufferLiteral.elements) {
            elem->print(indent + 1, os);
        }
        ast_indent(indent, os);
        os << ">\n";
        break;
    case NodeKind::STRUCT_LITERAL:
        ast_indent(indent, os);
        os << "StructLiteral " << structLiteral.typeName << " {\n";
        for (const auto& val : structLiteral.fieldValues) {
            val->print(indent + 1, os);
        }
        ast_indent(indent, os);
        os << "}\n";
        break;
    case NodeKind::IDENTIFIER:
        ast_indent(indent, os);
        os << "Identifier(";
        if (!moduleQualifier.empty()) {
            os << moduleQualifier << ".";
        }
        os << identifier.name;
        if (!identifier.explicitTypeArgs.empty()) {
            os << "<";
            for (size_t i = 0; i < identifier.explicitTypeArgs.size(); ++i) {
                if (i > 0) os << ",";
                os << identifier.explicitTypeArgs[i]->name;
            }
            os << ">";
        }
        os << ")\n";
        break;
    case NodeKind::UNARY:
        ast_indent(indent, os);
        os << "Unary(" << unary.lexeme << ")\n";
        unary.operand->print(indent + 1, os);
        break;
    case NodeKind::BINARY:
        ast_indent(indent, os);
        os << "Binary(" << binary.lexeme << ")\n";
        binary.left->print(indent + 1, os);
        binary.right->print(indent + 1, os);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        ast_indent(indent, os);
        os << (kind == NodeKind::PREFIX_INC_DEC ? "Prefix(" : "Suffix(") << incDec.op << ")\n";
        incDec.operand->print(indent + 1, os);
        break;
    case NodeKind::CALL:
        ast_indent(indent, os);
        if (isConstructorCall) {
            os << "ConstructorCall(" << constructedType()->name.c_str() << ")\n";
        } else {
            os << "Call\n";
        }
        call.callee->print(indent + 1, os);
        for (const auto& arg : call.args) {
            arg->print(indent + 2, os);
        }
        break;
    case NodeKind::INDEX:
        ast_indent(indent, os);
        os << "Index\n";
        index.array->print(indent + 1, os);
        for (const auto& idx : index.indices)
            idx->print(indent + 1, os);
        break;
    case NodeKind::MEMBER_ACCESS:
        ast_indent(indent, os);
        os << "MemberAccess ." << memberAccess.member << "\n";
        if (memberAccess.object) {
            memberAccess.object->print(indent + 1, os);
        }
        else {
            ast_indent(indent + 1, os);
            os << "[with object]\n";
        }
        break;
    case NodeKind::LAMBDA:
        ast_indent(indent, os);
        os << "Lambda " << lambda.type->name << "\n";
        lambda.body->print(indent + 1, os);
        break;
    case NodeKind::CLOSURE:
        ast_indent(indent, os);
        os << "Closure " << (closure->type ? closure->type->name.c_str() : "(untyped)");
        if (!closure->capturedNames.empty()) {
            os << " captures: [";
            for (size_t i = 0; i < closure->capturedNames.size(); ++i) {
                if (i > 0) os << ", ";
                os << closure->capturedNames[i];
            }
            os << "]";
        }
        os << "\n";
        closure->body->print(indent + 1, os);
        break;
    case NodeKind::COROUTINE_LITERAL:
        ast_indent(indent, os);
        os << "CoroutineLiteral " << (coroutineLiteral->type ? coroutineLiteral->type->name.c_str() : "(untyped)");
        if (!coroutineLiteral->capturedNames.empty()) {
            os << " captures: [";
            for (size_t i = 0; i < coroutineLiteral->capturedNames.size(); ++i) {
                if (i > 0) os << ", ";
                os << coroutineLiteral->capturedNames[i];
            }
            os << "]";
        }
        os << "\n";
        coroutineLiteral->body->print(indent + 1, os);
        break;
    case NodeKind::BLOCK_EXPR:
        ast_indent(indent, os);
        os << "BlockExpr {\n";
        for (const auto& stmt : blockExpr.statements) {
            stmt->print(indent + 1, os);
        }
        ast_indent(indent, os);
        os << "}\n";
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        ast_indent(indent, os);
        os << "EnumVariant " << enumVariantExpr.enumName << "::" << enumVariantExpr.variantName;
        if (enumVariantExpr.payload) {
            os << "(\n";
            enumVariantExpr.payload->print(indent + 1, os);
            ast_indent(indent, os);
            os << ")\n";
        }
        else if (enumVariantExpr.emptyConstruct) {
            os << "()\n";
        }
        else {
            os << "\n";
        }
        break;
    case NodeKind::IF_EXPR:
        ast_indent(indent, os);
        os << "IfExpr\n";
        ifExpr.condition->print(indent + 1, os);
        ast_indent(indent + 1, os);
        os << "Then\n";
        ifExpr.thenBranch->print(indent + 2, os);
        ast_indent(indent + 1, os);
        os << "Else\n";
        ifExpr.elseBranch->print(indent + 2, os);
        break;
    case NodeKind::CAST_EXPR:
        ast_indent(indent, os);
        os << "CastExpr(" << castExpr.targetType->name << ")\n";
        castExpr.operand->print(indent + 1, os);
        break;
    case NodeKind::SPAWN_EXPR:
        ast_indent(indent, os);
        os << "SpawnExpr\n";
        ast_indent(indent + 1, os);
        os << "Actor:\n";
        spawnExpr.actorExpr->print(indent + 2, os);
        if (!spawnExpr.args.empty()) {
            ast_indent(indent + 1, os);
            os << "Args:\n";
            for (const auto& arg : spawnExpr.args) {
                arg->print(indent + 2, os);
            }
        }
        break;
    case NodeKind::SELF_EXPR:
        ast_indent(indent, os);
        os << "SelfExpr\n";
        break;
    case NodeKind::MOVE_EXPR:
        ast_indent(indent, os);
        os << "MoveExpr\n";
        if (moveExpr.value) moveExpr.value->print(indent + 1, os);
        break;
    default:
        printStmtKinds(indent, os);
    }
}

void Node::printStmtKinds(int indent, std::ostream& os) const {
    switch (kind) {
    case NodeKind::EXPR_STMT:
        ast_indent(indent, os);
        os << "ExprStmt\n";
        exprStmt.expr->print(indent + 1, os);
        break;
    case NodeKind::VAR_DECL:
        ast_indent(indent, os);
        os << "VarDecl " << (varDecl.isConst ? "const " : "")
            << (varDecl.typeInfo ? varDecl.typeInfo->name : sym::KW_AUTO) << " "
            << varDecl.name;
        if (varDecl.init) {
            os << " =\n";
            varDecl.init->print(indent + 1, os);
        }
        else {
            os << " (no initializer)\n";
        }
        break;
    case NodeKind::BLOCK:
        ast_indent(indent, os);
        os << "Block {\n";
        for (const auto& stmt : block.statements) {
            stmt->print(indent + 1, os);
        }
        ast_indent(indent, os);
        os << "}\n";
        break;
    case NodeKind::RETURN_STMT:
        ast_indent(indent, os);
        os << "Return\n";
        if (returnStmt.value) {
            returnStmt.value->print(indent + 1, os);
        }
        else {
            ast_indent(indent + 1, os);
            os << "(void)\n";
        }
        break;
    case NodeKind::CALLER_RETURN_STMT:
        ast_indent(indent, os);
        os << "CallerReturn\n";
        if (returnStmt.value) {
            returnStmt.value->print(indent + 1, os);
        }
        else {
            ast_indent(indent + 1, os);
            os << "(void)\n";
        }
        break;
    case NodeKind::IF_STMT:
        ast_indent(indent, os);
        os << "If\n";
        ifStmt.condition->print(indent + 1, os);
        ifStmt.thenBranch->print(indent + 1, os);
        if (ifStmt.elseBranch) {
            ast_indent(indent + 1, os);
            os << "Else\n";
            ifStmt.elseBranch->print(indent + 2, os);
        }
        break;
    case NodeKind::WHILE_STMT:
        ast_indent(indent, os);
        os << "While\n";
        whileStmt.condition->print(indent + 1, os);
        whileStmt.body->print(indent + 1, os);
        break;
    case NodeKind::DO_STMT:
        ast_indent(indent, os);
        os << "Do\n";
        doStmt.condition->print(indent + 1, os);
        doStmt.body->print(indent + 1, os);
        break;
    case NodeKind::FOR_STMT:
        ast_indent(indent, os);
        os << "For\n";
        if (forStmt.init) forStmt.init->print(indent + 1, os);
        if (forStmt.condition) forStmt.condition->print(indent + 1, os);
        if (forStmt.increment) forStmt.increment->print(indent + 1, os);
        forStmt.body->print(indent + 1, os);
        break;
    case NodeKind::RANGE_FOR_STMT:
        ast_indent(indent, os);
        os << "RangeFor " << rangeForStmt.varName
            << (rangeInclusive ? " ..= " : " .. ") << "\n";
        rangeForStmt.start->print(indent + 1, os);
        rangeForStmt.end->print(indent + 1, os);
        rangeForStmt.body->print(indent + 1, os);
        break;
    case NodeKind::BREAK_STMT:
        ast_indent(indent, os);
        os << "break;\n";
        break;
    case NodeKind::CONTINUE_STMT:
        ast_indent(indent, os);
        os << "continue;\n";
        break;
    case NodeKind::WITH_STMT:
        ast_indent(indent, os);
        os << "With\n";
        withStmt.object->print(indent + 1, os);
        withStmt.body->print(indent + 1, os);
        break;
    case NodeKind::FOREACH_STMT:
        ast_indent(indent, os);
        os << "ForEach: " << forEachStmt->elementName.c_str();
        if (forEachStmt->hasIndex) os << ", " << forEachStmt->indexName.c_str();
        if (forEachStmt->isConst) os << " (const)";
        os << "\n";
        forEachStmt->source->print(indent + 1, os);
        forEachStmt->body->print(indent + 1, os);
        break;
    case NodeKind::SWITCH_STMT:
        ast_indent(indent, os);
        os << "Switch\n";
        switchStmt.expr->print(indent + 1, os);
        printCaseClauses(switchStmt.cases, indent, os);
        break;
    case NodeKind::FALLTHROUGH_STMT:
        ast_indent(indent, os);
        os << "fallthrough;\n";
        break;
    case NodeKind::YIELD_STMT:
        ast_indent(indent, os);
        os << "Yield\n";
        if (yieldStmt.value) {
            yieldStmt.value->print(indent + 1, os);
        }
        break;
    default:
        printDeclKinds(indent, os);
    }
}

static void printAsmBlock(const AsmBlockData& asmBlock, int indent, std::ostream& os) {
        ast_indent(indent, os);
        os << "AsmBlock mode=" << (asmBlock.mode == AsmMode::SHIM ? "shim" : "pin")
           << " constraints=" << asmBlock.constraints.size()
           << " instructions=" << asmBlock.instructions.size() << "\n";
        for (const auto& c : asmBlock.constraints) {
            ast_indent(indent + 1, os);
            const char* kindStr =
                (c.kind == AsmConstraintKind::In        ? "in"       :
                 c.kind == AsmConstraintKind::Out       ? "out"      :
                 c.kind == AsmConstraintKind::MemRead   ? "memread"  :
                 c.kind == AsmConstraintKind::MemWrite  ? "memwrite" :
                                                          "clobber");
            if (c.kind == AsmConstraintKind::MemRead ||
                c.kind == AsmConstraintKind::MemWrite) {
                os << kindStr << "(base, bytes=" << (long long)c.byteCount << ")\n";
            } else if (c.kind == AsmConstraintKind::ClobberMemory) {
                os << "clobber(memory)\n";
            } else {
                os << kindStr << "(" << c.physReg.name.c_str()
                   << " /class=" << (int)c.physReg.regClass
                   << " /idx=" << (int)c.physReg.index
                   << " /w=" << (int)c.physReg.width << ")\n";
            }
            if (c.valueExpr) c.valueExpr->print(indent + 2, os);
        }
        for (const auto& i : asmBlock.instructions) {
            ast_indent(indent + 1, os);
            os << i.opMnemonic.c_str();
            for (size_t k = 0; k < i.operands.size(); ++k) {
                const auto& opk = i.operands[k];
                os << (k == 0 ? " " : ", ");
                switch (opk.kind) {
                    case AsmOperandKind::REG:
                        os << opk.reg.name.c_str();
                        break;
                    case AsmOperandKind::IMM:
                        os << opk.imm;
                        break;
                    case AsmOperandKind::MEM:
                        os << "[" << opk.mem.base.name.c_str();
                        if (opk.mem.hasIndex) {
                            os << "+" << opk.mem.index.name.c_str();
                            if (opk.mem.scale != 1) os << "*" << (int)opk.mem.scale;
                        }
                        if (opk.mem.disp) os << (opk.mem.disp < 0 ? "" : "+") << opk.mem.disp;
                        os << "]";
                        break;
                    case AsmOperandKind::LABEL:
                        os << opk.label.c_str();
                        break;
                }
            }
            os << "\n";
        }
}

void Node::printDeclKinds(int indent, std::ostream& os) const {
    switch (kind) {
    case NodeKind::TYPESUFFIX_DECL:
        ast_indent(indent, os);
        os << "TypeSuffixDecl\n";
        break;
    case NodeKind::FUNCTION_DECL:
        ast_indent(indent, os);
        if (functionDecl->isOperator) {
            os << "OperatorDecl " << functionDecl->name << " ("
                << (functionDecl->fixity == Fixity::PREFIX ? "prefix" :
                    functionDecl->fixity == Fixity::INFIX ? "infix" : "postfix")
                << "), type: " << functionDecl->type->name;
            if (!functionDecl->mangledName.empty())
                os << ", mangled: " << functionDecl->mangledName;
            os << "\n";
        }
        else {
            os << "FunctionDecl";
            if (!functionDecl->typeParams.empty()) {
                os << "<";
                for (size_t i = 0; i < functionDecl->typeParams.size(); i++) {
                    if (i > 0) os << ", ";
                    os << functionDecl->typeParams[i];
                }
                os << ">";
            }
            os << " " << functionDecl->name << ", type: "
                << functionDecl->type->name;
            if (!functionDecl->mangledName.empty())
                os << ", mangled: " << functionDecl->mangledName;
            os << "\n";
        }
        if (functionDecl->body) functionDecl->body->print(indent + 1, os);  // null when `= delete`
        break;
    case NodeKind::EXTERN_DECL:
        ast_indent(indent, os);
        os << "ExternDecl " << externDecl.name << ", type: "
            << externDecl.type->name << "\n";
        break;
    case NodeKind::ENUM_DECL:
        ast_indent(indent, os);
        os << "Enum";
        if (!enumDecl->typeParams.empty()) {
            os << "<";
            for (size_t i = 0; i < enumDecl->typeParams.size(); ++i) {
                if (i > 0) os << ", ";
                os << enumDecl->typeParams[i];
            }
            os << ">";
        }
        os << " " << enumDecl->name << " : "
            << (enumDecl->tagType ? enumDecl->tagType->name : sym::TYPE_U8) << " {\n";
        for (const auto& v : enumDecl->variants) {
            ast_indent(indent + 1, os);
            os << v.name;
            if (v.payloadType) {
                os << "(" << v.payloadType->name << ")";
            }
            os << "\n";
        }
        ast_indent(indent, os);
        os << "}\n";
        break;
    case NodeKind::STRUCT_DECL:
        ast_indent(indent, os);
        os << "StructDecl";
        if (!structDecl->typeParams.empty()) {
            os << "<";
            for (size_t i = 0; i < structDecl->typeParams.size(); ++i) {
                if (i > 0) os << ", ";
                os << structDecl->typeParams[i];
            }
            os << ">";
        }
        os << " " << structDecl->name << "\n";
        for (const auto& fd : structDecl->fieldDecls) {
            if (fd) fd->print(indent + 1, os);
        }
        break;
    case NodeKind::COROUTINE_FUNCTION_DECL:
        ast_indent(indent, os);
        os << "CoroutineFunctionDecl " << coroutineFunctionDecl->name << " -> "
            << (coroutineFunctionDecl->yieldType ? coroutineFunctionDecl->yieldType->name : sym::TYPE_VOID) << "\n";
        coroutineFunctionDecl->body->print(indent + 1, os);
        break;
    case NodeKind::GLOBAL_VAR_DECL:
        ast_indent(indent, os);
        os << "GlobalVarDecl " << (globalVarDecl.isConst ? "const " : "")
            << (globalVarDecl.typeInfo ? globalVarDecl.typeInfo->name : sym::KW_AUTO) << " "
            << globalVarDecl.name;
        if (globalVarDecl.init) {
            os << " =\n";
            globalVarDecl.init->print(indent + 1, os);
        }
        else {
            os << " (zero-init)\n";
        }
        break;
    case NodeKind::ACTOR_FUNCTION_DECL:
        ast_indent(indent, os);
        os << "ActorFunctionDecl " << actorFunctionDecl->name << "(";
        for (size_t i = 0; i < actorFunctionDecl->paramNames.size(); ++i) {
            if (i > 0) os << ", ";
            os << actorFunctionDecl->paramNames[i];
        }
        os << ")\n";
        if (actorFunctionDecl->body) {
            actorFunctionDecl->body->print(indent + 1, os);
        }
        break;
    case NodeKind::IMPORT_DECL:
        ast_indent(indent, os);
        os << "ImportDecl \"" << importDecl.modulePath << "\"";
        if (!importDecl.alias.empty()) {
            os << " as " << importDecl.alias;
        }
        os << "\n";
        break;
    case NodeKind::EXPORT_DECL:
        ast_indent(indent, os);
        os << "ExportDecl\n";
        if (exportDecl.declaration) {
            exportDecl.declaration->print(indent + 1, os);
        }
        break;
    case NodeKind::RUN_EXPR:
        ast_indent(indent, os);
        os << "RunExpr";
        if (runExpr.inferredType) {
            os << " : " << runExpr.inferredType->name;
        }
        os << "\n";
        if (runExpr.body) {
            runExpr.body->print(indent + 1, os);
        }
        break;
    case NodeKind::ASSERT_DIRECTIVE:
        ast_indent(indent, os);
        os << "AssertDirective";
        if (!assertDirective.message.empty()) {
            os << " \"" << assertDirective.message << "\"";
        }
        os << "\n";
        if (assertDirective.condition) {
            assertDirective.condition->print(indent + 1, os);
        }
        break;
    case NodeKind::COMPTIME_IF:
        ast_indent(indent, os);
        os << "ComptimeIf\n";
        comptimeIf.condition->print(indent + 1, os);
        comptimeIf.thenBranch->print(indent + 1, os);
        if (comptimeIf.elseBranch) {
            ast_indent(indent + 1, os);
            os << "Else\n";
            comptimeIf.elseBranch->print(indent + 2, os);
        }
        break;
    case NodeKind::COMPTIME_SWITCH:
        ast_indent(indent, os);
        os << "ComptimeSwitch\n";
        comptimeSwitch.expr->print(indent + 1, os);
        printCaseClauses(comptimeSwitch.cases, indent, os);
        break;
    case NodeKind::QUOTE_EXPR:
        ast_indent(indent, os);
        os << "QuoteExpr\n";
        if (quoteExpr->body) quoteExpr->body->print(indent + 1, os);
        break;
    case NodeKind::SPLICE_EXPR:
        ast_indent(indent, os);
        os << "SpliceExpr ($)\n";
        if (spliceExpr.expr) spliceExpr.expr->print(indent + 1, os);
        break;
    case NodeKind::SPLICE_LIST_EXPR:
        ast_indent(indent, os);
        os << "SpliceListExpr ($@)\n";
        if (spliceListExpr.expr) spliceListExpr.expr->print(indent + 1, os);
        break;
    case NodeKind::GRAFT_DIRECTIVE:
        ast_indent(indent, os);
        os << "GraftDirective\n";
        if (graftDirective.sourceExpr) graftDirective.sourceExpr->print(indent + 1, os);
        if (graftDirective.resolvedExpr) {
            ast_indent(indent + 1, os);
            os << "[resolved]\n";
            graftDirective.resolvedExpr->print(indent + 2, os);
        }
        break;
    case NodeKind::TYPE_REF:
        ast_indent(indent, os);
        os << "TypeRef " << (typeRef.type ? typeRef.type->name.c_str() : "<null>") << "\n";
        break;
    case NodeKind::FIELD_DECL:
        ast_indent(indent, os);
        os << "FieldDecl " << fieldDecl.name << ": "
           << (fieldDecl.typeInfo ? fieldDecl.typeInfo->name.c_str() : "<null>");
        if (fieldDecl.splices.name()) os << " (nameExpr present)";
        if (fieldDecl.splices.type()) os << " (typeExpr present)";
        os << "\n";
        break;
    case NodeKind::TYPE_APPLY:
        ast_indent(indent, os);
        os << "TypeApply " << typeApply.templateName << "<...> (" << typeApply.typeArgs.size() << " args)\n";
        for (const auto& a : typeApply.typeArgs) {
            if (a) a->print(indent + 1, os);
        }
        break;
    case NodeKind::DECORATOR_DECL:
        ast_indent(indent, os);
        os << "DecoratorDecl @\n";
        if (decoratorDecl.decoratorExpr) decoratorDecl.decoratorExpr->print(indent + 1, os);
        if (decoratorDecl.decoratedDecl) decoratorDecl.decoratedDecl->print(indent + 1, os);
        break;
    case NodeKind::ASM_BLOCK:
        printAsmBlock(*asmBlock, indent, os);
        break;
    case NodeKind::ERROR_NODE:
        ast_indent(indent, os);
        os << "<error>\n";
        break;
    default:
        throw std::runtime_error("Node::print: unhandled NodeKind " + std::to_string((int)kind));
    }
}

// =============================================================================
// prettyPrint — emit this node as Phorm source (best-effort).
//
// Used by `phorm --expand-macros`. Covers the common top-level decls
// (function, struct, enum, var, import, extern) and the common body
// forms (return, if, while, expr-stmt, block) plus most expression
// kinds. Rare or specialized kinds (coroutine literals, generators,
// SOB types, comptime-if, etc.) fall through to a `/* AST:<kind> */`
// placeholder rather than emitting incorrect syntax. The intent is
// "good enough that handler authors can read the post-expansion of
// their typical macro," not "round-trip every node faithfully."
// =============================================================================
namespace {

// Forward declarations so the helpers can recurse.
void ppNode(const Node& n, int indent, std::ostream& os);
void ppExpr(const Node& n, std::ostream& os);

void ppIndent(int level, std::ostream& os) {
    for (int i = 0; i < level; ++i) os << "    ";
}

void ppType(TypeInfo::ConstPointer t, std::ostream& os) {
    if (t) os << t->name.c_str();
    else   os << "auto";
}

void ppGenericParams(const std::vector<ISymbol>& tps, std::ostream& os) {
    if (tps.empty()) return;
    os << "<";
    for (size_t i = 0; i < tps.size(); ++i) {
        if (i) os << ", ";
        os << tps[i].c_str();
    }
    os << ">";
}

void ppKindFallback(const Node& n, int indent, std::ostream& os) {
    ppIndent(indent, os);
    os << "/* " << nodeKindName(n.kind) << " */\n";
}

void ppBlock(const NodeList& stmts, int indent, std::ostream& os);
bool isBlockStmt(const Node& n);

// A loop's body after its header: a block on the header's line, else the statement indented below.
void ppLoopBody(const Node* body, int indent, std::ostream& os) {
    if (!body) return;
    if (isBlockStmt(*body)) {
        ppBlock(body->kind == NodeKind::BLOCK ? body->block.statements : body->blockExpr.statements, indent, os);
    } else {
        os << "\n";
        ppNode(*body, indent + 1, os);
    }
}

void ppFunctionSignature(const Node& n, std::ostream& os) {
    auto& fd = *n.functionDecl;
    if (fd.isOperator) {
        os << "operator";
    } else {
        os << "function";
    }
    ppGenericParams(fd.typeParams, os);
    os << " " << fd.name.c_str() << "(";
    // Reconstruct the parameter list from paramNames + fd.type's signature.
    if (fd.type && !fd.type->fields.types.empty()) {
        for (size_t i = 0; i < fd.paramNames.size(); ++i) {
            if (i) os << ", ";
            // fields.types[0] is return type; [i+1] is i-th param
            if (i + 1 < fd.type->fields.types.size()) {
                ppType(fd.type->fields.types[i + 1], os);
                os << " ";
            }
            os << fd.paramNames[i].c_str();
        }
    }
    os << ") -> ";
    if (fd.type && !fd.type->fields.types.empty()) {
        ppType(fd.type->fields.types[0], os);
    } else {
        os << "auto";
    }
}

bool isBlockStmt(const Node& n) {
    return n.kind == NodeKind::BLOCK || n.kind == NodeKind::BLOCK_EXPR;
}

void ppFunctionDecl(const Node& n, int indent, std::ostream& os) {
    ppIndent(indent, os);
    ppFunctionSignature(n, os);
    if (n.functionDecl->body) {
        os << " ";
        ppNode(*n.functionDecl->body, indent, os);
    } else {
        os << ";\n";
    }
}

void ppStructDecl(const Node& n, int indent, std::ostream& os) {
    auto& sd = *n.structDecl;
    ppIndent(indent, os);
    os << "struct";
    ppGenericParams(sd.typeParams, os);
    os << " " << sd.name.c_str() << " {";
    if (sd.fieldDecls.empty()) {
        os << " }\n";
        return;
    }
    os << "\n";
    for (auto& fd : sd.fieldDecls) {
        if (!fd || fd->kind != NodeKind::FIELD_DECL) continue;
        ppIndent(indent + 1, os);
        ppType(fd->fieldDecl.typeInfo, os);
        os << " " << fd->fieldDecl.name.c_str() << ";\n";
    }
    ppIndent(indent, os);
    os << "}\n";
}

void ppEnumDecl(const Node& n, int indent, std::ostream& os) {
    auto& ed = *n.enumDecl;
    ppIndent(indent, os);
    os << "enum";
    ppGenericParams(ed.typeParams, os);
    os << " " << ed.name.c_str();
    if (ed.tagType) {
        os << " : ";
        ppType(ed.tagType, os);
    }
    os << " {";
    if (ed.variants.empty()) {
        os << " }\n";
        return;
    }
    os << "\n";
    for (size_t i = 0; i < ed.variants.size(); ++i) {
        ppIndent(indent + 1, os);
        os << ed.variants[i].name.c_str();
        if (ed.variants[i].payloadType) {
            os << "(";
            ppType(ed.variants[i].payloadType, os);
            os << ")";
        }
        if (i + 1 < ed.variants.size()) os << ",";
        os << "\n";
    }
    ppIndent(indent, os);
    os << "}\n";
}

void ppVarDecl(const Node& n, int indent, std::ostream& os, bool isGlobal) {
    auto& vd = n.varDecl;
    ppIndent(indent, os);
    if (vd.isConst) os << "const ";
    ppType(vd.typeInfo, os);
    os << " " << vd.name.c_str();
    if (vd.init) {
        os << " = ";
        ppExpr(*vd.init, os);
    }
    os << ";\n";
    (void)isGlobal;
}

void ppBlock(const NodeList& stmts, int indent, std::ostream& os) {
    os << "{\n";
    for (auto& s : stmts) {
        if (!s) continue;
        ppNode(*s, indent + 1, os);
    }
    ppIndent(indent, os);
    os << "}\n";
}

void ppCallArgs(const NodeList& args, std::ostream& os) {
    os << "(";
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) os << ", ";
        if (args[i]) ppExpr(*args[i], os);
    }
    os << ")";
}

void ppExpr(const Node& n, std::ostream& os) {
    switch (n.kind) {
    case NodeKind::LITERAL:
        os << n.literal.value.c_str();
        break;
    case NodeKind::CHAR_LITERAL:
        os << "'" << n.charLiteral.value.c_str() << "'";
        break;
    case NodeKind::STRING_LITERAL:
        os << "\"" << n.stringLiteral.value.c_str() << "\"";
        break;
    case NodeKind::NULL_LITERAL:
        os << "null";
        break;
    case NodeKind::IDENTIFIER:
        if (n.moduleQualifier != ISymbol() && n.moduleQualifier != sym::NO_MODULE) {
            os << n.moduleQualifier.c_str() << ".";
        }
        os << n.identifier.name.c_str();
        break;
    case NodeKind::BINARY:
        if (n.binary.left) ppExpr(*n.binary.left, os);
        os << " " << n.binary.lexeme.c_str() << " ";
        if (n.binary.right) ppExpr(*n.binary.right, os);
        break;
    case NodeKind::UNARY:
        os << n.unary.lexeme.c_str();
        if (n.unary.operand) ppExpr(*n.unary.operand, os);
        break;
    case NodeKind::PREFIX_INC_DEC:
        os << n.incDec.op.c_str();
        if (n.incDec.operand) ppExpr(*n.incDec.operand, os);
        break;
    case NodeKind::SUFFIX_INC_DEC:
        if (n.incDec.operand) ppExpr(*n.incDec.operand, os);
        os << n.incDec.op.c_str();
        break;
    case NodeKind::CALL:
        if (n.call.callee) ppExpr(*n.call.callee, os);
        ppCallArgs(n.call.args, os);
        break;
    case NodeKind::INDEX:
        if (n.index.array) ppExpr(*n.index.array, os);
        os << "[";
        for (size_t i = 0; i < n.index.indices.size(); ++i) {
            if (i) os << ", ";
            if (n.index.indices[i]) ppExpr(*n.index.indices[i], os);
        }
        os << "]";
        break;
    case NodeKind::MEMBER_ACCESS:
        if (n.memberAccess.object) ppExpr(*n.memberAccess.object, os);
        os << "." << n.memberAccess.member.c_str();
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        os << n.enumVariantExpr.enumName.c_str() << "::"
           << n.enumVariantExpr.variantName.c_str();
        if (n.enumVariantExpr.payload) {
            os << "(";
            ppExpr(*n.enumVariantExpr.payload, os);
            os << ")";
        }
        break;
    case NodeKind::CAST_EXPR:
        if (n.castExpr.targetType) os << n.castExpr.targetType->name.c_str();
        else os << "auto";
        os << "(";
        if (n.castExpr.operand) ppExpr(*n.castExpr.operand, os);
        os << ")";
        break;
    case NodeKind::STRUCT_LITERAL:
        os << n.structLiteral.typeName.c_str() << "{";
        for (size_t i = 0; i < n.structLiteral.fieldValues.size(); ++i) {
            if (i) os << ", ";
            if (n.structLiteral.fieldValues[i]) ppExpr(*n.structLiteral.fieldValues[i], os);
        }
        os << "}";
        break;
    case NodeKind::IF_EXPR:
        os << "if (";
        if (n.ifExpr.condition) ppExpr(*n.ifExpr.condition, os);
        os << ") ";
        if (n.ifExpr.thenBranch) ppExpr(*n.ifExpr.thenBranch, os);
        os << " else ";
        if (n.ifExpr.elseBranch) ppExpr(*n.ifExpr.elseBranch, os);
        break;
    case NodeKind::BLOCK_EXPR: {
        // On one line: an expression has no indentation of its own. The last statement is the
        // block's value, so it takes no `;` (what a backtick string expands to reads back as
        // source).
        std::ostringstream body;
        const auto& stmts = n.blockExpr.statements;
        for (size_t i = 0; i < stmts.size(); ++i) {
            if (!stmts[i]) continue;
            if (i + 1 == stmts.size() && stmts[i]->kind == NodeKind::EXPR_STMT && stmts[i]->exprStmt.expr)
                ppExpr(*stmts[i]->exprStmt.expr, body);
            else
                ppNode(*stmts[i], 0, body);
        }
        std::string text = body.str();
        for (char& c : text) if (c == '\n') c = ' ';
        while (!text.empty() && text.back() == ' ') text.pop_back();
        os << "{ " << text << " }";
        break;
    }
    case NodeKind::GRAFT_DIRECTIVE:
        // A literal handler's or `#graft`'s use: what it expanded to once checked, else the
        // directive as written.
        if (n.graftDirective.resolvedExpr) {
            ppExpr(*n.graftDirective.resolvedExpr, os);
        } else {
            os << "#graft ";
            if (n.graftDirective.sourceExpr) ppExpr(*n.graftDirective.sourceExpr, os);
        }
        break;
    case NodeKind::MOVE_EXPR:
        os << "move(";
        if (n.moveExpr.value) ppExpr(*n.moveExpr.value, os);
        os << ")";
        break;
    case NodeKind::BUFFER_LITERAL:
        os << "[";
        for (size_t i = 0; i < n.bufferLiteral.elements.size(); ++i) {
            if (i) os << ", ";
            if (n.bufferLiteral.elements[i]) ppExpr(*n.bufferLiteral.elements[i], os);
        }
        os << "]";
        break;
    default:
        os << "/* " << nodeKindName(n.kind) << " */";
        break;
    }
}

void ppNode(const Node& n, int indent, std::ostream& os) {
    switch (n.kind) {
    case NodeKind::IMPORT_DECL:
        ppIndent(indent, os);
        os << "import " << n.importDecl.modulePath.c_str();
        if (n.importDecl.alias != ISymbol() &&
            n.importDecl.alias != n.importDecl.modulePath) {
            os << " as " << n.importDecl.alias.c_str();
        }
        os << ";\n";
        break;
    case NodeKind::FUNCTION_DECL:
        ppFunctionDecl(n, indent, os);
        break;
    case NodeKind::STRUCT_DECL:
        ppStructDecl(n, indent, os);
        break;
    case NodeKind::ENUM_DECL:
        ppEnumDecl(n, indent, os);
        break;
    case NodeKind::VAR_DECL:
        ppVarDecl(n, indent, os, /*global=*/false);
        break;
    case NodeKind::GLOBAL_VAR_DECL: {
        auto& gv = n.globalVarDecl;
        ppIndent(indent, os);
        if (gv.isConst) os << "const ";
        ppType(gv.typeInfo, os);
        os << " " << gv.name.c_str();
        if (gv.init) {
            os << " = ";
            ppExpr(*gv.init, os);
        }
        os << ";\n";
        break;
    }
    case NodeKind::BLOCK:
        ppIndent(indent, os);
        ppBlock(n.block.statements, indent, os);
        break;
    case NodeKind::BLOCK_EXPR:
        ppIndent(indent, os);
        ppBlock(n.blockExpr.statements, indent, os);
        break;
    case NodeKind::EXPR_STMT:
        ppIndent(indent, os);
        if (n.exprStmt.expr) ppExpr(*n.exprStmt.expr, os);
        os << ";\n";
        break;
    case NodeKind::RETURN_STMT:
        ppIndent(indent, os);
        os << "return";
        if (n.returnStmt.value) {
            os << " ";
            ppExpr(*n.returnStmt.value, os);
        }
        os << ";\n";
        break;
    case NodeKind::IF_STMT:
        ppIndent(indent, os);
        os << "if (";
        if (n.ifStmt.condition) ppExpr(*n.ifStmt.condition, os);
        os << ") ";
        if (n.ifStmt.thenBranch) {
            if (isBlockStmt(*n.ifStmt.thenBranch)) {
                ppBlock(n.ifStmt.thenBranch->block.statements, indent, os);
            } else {
                os << "\n";
                ppNode(*n.ifStmt.thenBranch, indent + 1, os);
            }
        }
        if (n.ifStmt.elseBranch) {
            ppIndent(indent, os);
            os << "else ";
            if (isBlockStmt(*n.ifStmt.elseBranch)) {
                ppBlock(n.ifStmt.elseBranch->block.statements, indent, os);
            } else {
                os << "\n";
                ppNode(*n.ifStmt.elseBranch, indent + 1, os);
            }
        }
        break;
    case NodeKind::WHILE_STMT:
        ppIndent(indent, os);
        os << "while (";
        if (n.whileStmt.condition) ppExpr(*n.whileStmt.condition, os);
        os << ") ";
        ppLoopBody(n.whileStmt.body.get(), indent, os);
        break;
    case NodeKind::EXPORT_DECL: {
        // `export ` and the declaration, on the declaration's first line.
        std::ostringstream decl;
        if (n.exportDecl.declaration) ppNode(*n.exportDecl.declaration, indent, decl);
        const std::string text = decl.str();
        const size_t at = text.find_first_not_of(' ');
        ppIndent(indent, os);
        os << "export " << (at == std::string::npos ? text : text.substr(at));
        break;
    }
    case NodeKind::RANGE_FOR_STMT:
        ppIndent(indent, os);
        os << "for ";
        if (n.rangeForStmt.start) ppExpr(*n.rangeForStmt.start, os);
        os << (n.rangeInclusive ? "..=" : "..");
        if (n.rangeForStmt.end) ppExpr(*n.rangeForStmt.end, os);
        os << " : " << n.rangeForStmt.varName.c_str() << " ";
        ppLoopBody(n.rangeForStmt.body.get(), indent, os);
        break;
    case NodeKind::FOREACH_STMT:
        ppIndent(indent, os);
        os << "for ";
        if (n.forEachStmt->source) ppExpr(*n.forEachStmt->source, os);
        os << " : " << n.forEachStmt->elementName.c_str();
        if (n.forEachStmt->hasIndex) os << ", " << n.forEachStmt->indexName.c_str();
        os << " ";
        ppLoopBody(n.forEachStmt->body.get(), indent, os);
        break;
    case NodeKind::BREAK_STMT:
        ppIndent(indent, os);
        os << "break;\n";
        break;
    case NodeKind::CONTINUE_STMT:
        ppIndent(indent, os);
        os << "continue;\n";
        break;
    case NodeKind::EXTERN_DECL: {
        ppIndent(indent, os);
        os << "extern function " << n.externDecl.name.c_str() << "(";
        if (n.externDecl.type && n.externDecl.type->fields.types.size() > 1) {
            for (size_t i = 1; i < n.externDecl.type->fields.types.size(); ++i) {
                if (i > 1) os << ", ";
                ppType(n.externDecl.type->fields.types[i], os);
            }
        }
        os << ") -> ";
        if (n.externDecl.type && !n.externDecl.type->fields.types.empty()) {
            ppType(n.externDecl.type->fields.types[0], os);
        } else {
            os << "void";
        }
        os << ";\n";
        break;
    }
    default:
        // For expression-shaped node-kinds reached at statement
        // position, emit as `expr;` if the expr printer can render it;
        // otherwise emit the kind-tag fallback.
        if (n.kind == NodeKind::LITERAL || n.kind == NodeKind::IDENTIFIER ||
            n.kind == NodeKind::BINARY || n.kind == NodeKind::UNARY ||
            n.kind == NodeKind::CALL || n.kind == NodeKind::MEMBER_ACCESS ||
            n.kind == NodeKind::INDEX || n.kind == NodeKind::STRUCT_LITERAL ||
            n.kind == NodeKind::ENUM_VARIANT_EXPR) {
            ppIndent(indent, os);
            ppExpr(n, os);
            os << ";\n";
        } else {
            ppKindFallback(n, indent, os);
        }
        break;
    }
}

}  // namespace

void Node::prettyPrint(int indent, std::ostream& os) const {
    ppNode(*this, indent, os);
}

// ============================================================================
// exprInferredType -- read back what the type checker stamped on a node
// ============================================================================
//
// TypeChecker WRITES an inferred type onto ~26 expression node kinds (via the
// static setInferredType, plus direct field stores); this reads one back, so
// nothing needing a node's type duplicates the switch or re-runs checkExpr --
// the first drifts, the second re-runs overload resolution and can
// re-instantiate a generic.
//
// It lives here, beside the node definitions it reads, and IRGen::getExprType
// delegates. `types` is needed for exactly two cases: CHAR_LITERAL and
// STRING_LITERAL carry no stored type and are derived from the builtins.
TypeInfo::ConstPointer exprInferredType(const Node& expr, const TypeRegistry& types) {
    switch (expr.kind) {
        case NodeKind::IDENTIFIER: return expr.identifier.inferredType;
        case NodeKind::BINARY: return expr.binary.inferredType;
        case NodeKind::UNARY: return expr.unary.inferredType;
        case NodeKind::CALL: return expr.call.inferredType;
        case NodeKind::INDEX: return expr.index.inferredType;
        case NodeKind::MEMBER_ACCESS: return expr.memberAccess.inferredType;
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC: return expr.incDec.inferredType;
        case NodeKind::BUFFER_LITERAL: return expr.bufferLiteral.inferredType;
        case NodeKind::STRUCT_LITERAL: return expr.structLiteral.inferredType;
        case NodeKind::ENUM_VARIANT_EXPR: return expr.enumVariantExpr.inferredType;
        case NodeKind::LITERAL: return expr.literal.type;
        case NodeKind::CHAR_LITERAL: return types.builtins().t_char;
        case NodeKind::STRING_LITERAL: return types.builtins().t_char_ptr;
        case NodeKind::NULL_LITERAL: return expr.nullLiteral.type;
        case NodeKind::LAMBDA: return expr.lambda.type;
        case NodeKind::CLOSURE: return expr.closure->type;
        case NodeKind::COROUTINE_LITERAL: return expr.coroutineLiteral->type;
        case NodeKind::BLOCK_EXPR: return expr.blockExpr.resultType;
        case NodeKind::IF_EXPR: return expr.ifExpr.resultType;
        case NodeKind::CAST_EXPR: return expr.castExpr.targetType;
        case NodeKind::SPAWN_EXPR: return expr.spawnExpr.inferredType;
        case NodeKind::SELF_EXPR: return expr.selfExpr.inferredType;
        case NodeKind::MOVE_EXPR: return expr.moveExpr.inferredType;
        case NodeKind::RUN_EXPR: return expr.runExpr.inferredType;
        case NodeKind::GRAFT_DIRECTIVE:
            // Expression-context wrapper for `#graft` and `#literal` sigil
            // expansions -- forward to the resolved expression's type. The
            // forwarding is load-bearing: when a sigil's resolved AST is a
            // BUFFER_LITERAL feeding a struct-with-converting-ctor, IRGen's
            // genVarDecl needs the BUFFER_LITERAL's type to find the ctor.
            // Without it, the converting-ctor lookup short-circuits and the
            // buffer's bytes get stored directly into the struct's slot
            // (silent miscompile).
            return expr.graftDirective.resolvedExpr
                ? exprInferredType(*expr.graftDirective.resolvedExpr, types)
                : nullptr;
        default: return nullptr;
    }
}

void prependValueParamConsts(Node& body, const std::vector<ISymbol>& names,
                             const std::vector<int64_t>& values, TypeInfo::ConstPointer sizeType) {
    if (body.kind != NodeKind::BLOCK)
        throw std::runtime_error("prependValueParamConsts: the body is not a block");
    if (names.size() != values.size())
        throw std::runtime_error("prependValueParamConsts: " + std::to_string(names.size())
            + " value parameters but " + std::to_string(values.size()) + " values");
    auto& stmts = body.block.statements;
    // Reverse order, so repeated front-insertion leaves them in declaration order.
    for (size_t vi = names.size(); vi-- > 0; ) {
        std::string vs = std::to_string(values[vi]);
        auto lit = Node::makeLiteral(ISymbol::intern(vs.c_str(), vs.size()), sizeType);
        stmts.insert(stmts.begin(), Node::makeVarDecl(sizeType, names[vi], /*isConst=*/true,
                                                       std::move(lit)));
    }
}
