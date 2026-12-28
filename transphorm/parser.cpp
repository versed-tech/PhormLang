#include <transphorm/parser.h>

#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_stack_headroom (parseExpression's recursion guard)

#include <transphorm/asm_name.h>
#include <transphorm/compile_context.h>
#include <transphorm/compile_timing.h>    // ParseScope -- job-based per-decl-kind parse attribution
#include <transphorm/compile_trace.h>     // compileTrace: the parse-time #if decisions
#include <transphorm/comptime_cond.h>       // ComptimeCondEval — shared #if condition evaluator
#include <transphorm/comptime_defines.h>    // ComptimeDefineRegistry — body-level #if define/type disambiguation
#include <transphorm/keyword_registry.h>
#include <transphorm/macro_debug.h>         // MACRO_LOG — qualifier-path tracing under PHORM_MACRO_DEBUG
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/punctuation_registry.h>
#include <transphorm/registry_debug.h>      // OVERLOAD_LOG: a rejected template argument list
#include <transphorm/registry_hooks.h>      // RegistryHook (#on_register)
#include <transphorm/symbols.h>
#include <transphorm/trait_requirements.h>  // TraitRequirements (#trait ... requires)
#include <transphorm/type_registry.h>

#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <cctype>    // isalnum: #literal handler-name encoding
#include <cstdlib>   // strtoll for #asm integer-literal operands
#include <cerrno>

static int getPrecedence(const CallableRegistry& callables, const Token& token, bool isPrefix) {
    Fixity fixity = isPrefix ? Fixity::PREFIX : Fixity::INFIX;
    return callables.getPrecedence(token.lexeme, fixity);
}

// Applies one `#addTrait Type "NAME"`. Returns an empty string on success, or the
// diagnostic to report. Shared by the two directive sites (top-level declarations
// and block statements), which parse the same directive and must not disagree
// about which traits may be set by hand.
// Resolve `#addTrait`'s trait name to the bit(s) it sets, or return the
// diagnostic. Split out from application so the concrete form (mark one type)
// and the generic form (mark a template, `#addTrait<T> Array<T> "NAME"`) cannot
// drift on WHICH traits may be set by hand.
static std::string addTraitBits(const TypeRegistry& types, ISymbol traitName, uint64_t& bits) {
    const std::string refused = types.settableTraitBits(traitName, bits);
    return refused.empty() ? refused : "#addTrait: " + refused;
}

static std::string applyAddTrait(TypeRegistry& types, TypeInfo::ConstPointer type,
                                 ISymbol traitName) {
    uint64_t bits = 0;
    std::string err = addTraitBits(types, traitName, bits);
    if (!err.empty()) return err;
    types.addTypeFlags(type, bits);
    return {};
}

// Apply `#addTrait<T, ...> Name<T, ...> "TRAIT";` -- mark the generic TEMPLATE so
// every specialization inherits the trait, including the ones minted on demand
// that no source line could name.
//
// The leading parameter list is what separates this from the concrete form. A
// bare name is NOT available as a spelling for "the template": a concrete type
// and a generic template of the same name can coexist, keyed separately in the
// registry, and `#addTrait Box "X"` already means the concrete one. So the type
// arguments carry the distinction -- `Box<int>` marks one specialization,
// `Box<T>` with T declared marks the template.
//
// Declaring the parameters up front (rather than treating any unresolvable
// identifier in the argument list as a placeholder) is what makes a typo an
// error instead of a silent widening: `#addTrait<T> Box<Strng> "X"` is rejected,
// where the infer-a-placeholder rule would quietly mark the whole template.
static std::string applyAddTraitGeneric(TypeRegistry& types, TypeInfo::ConstPointer type,
                                        const std::vector<ISymbol>& declaredParams,
                                        ISymbol traitName) {
    size_t declaredParamCount = declaredParams.size();
    // `type` came back from parseType with the declared parameters bound in
    // typeParamScope_, so `Array<T>` resolved to the specialization over
    // TYPE_PARAM[0], which records its template as `genericBase`.
    if (type->genericBase.empty())
        return "#addTrait: '" + std::string(type->name.c_str())
               + "' is not a generic type; drop the `<...>` to mark it";
    ISymbol baseName = type->genericBase;

    auto* tmpl = types.findGenericTemplate(baseName, type->module);
    if (!tmpl)
        return "#addTrait: no generic type '" + std::string(baseName.c_str()) + "'";
    if (tmpl->typeParams.size() != declaredParamCount)
        return "#addTrait: '" + std::string(baseName.c_str()) + "' takes "
               + std::to_string(tmpl->typeParams.size()) + " type parameter(s) but "
               + std::to_string(declaredParamCount) + " declared in `<...>`";

    // Require the arguments to be EXACTLY the declared parameters, in order. This
    // is the typo guard: `#addTrait<T> Box<Strng> "X"` where Strng is a real type
    // resolves to a concrete specialization and is rejected here rather than
    // silently marking every Box; where it is not a real type, parseType already
    // rejected it as unknown. It also rejects a partial mark like
    // `#addTrait<T,U> Map<T,int> "X"`, which would read as "some Maps".
    bool exactlyTheParams = type->genericTypeArgs.size() == declaredParamCount;
    for (size_t i = 0; exactlyTheParams && i < declaredParamCount; ++i)
        exactlyTheParams = type->genericTypeArgs[i] == types.getTypeParam(i);
    if (!exactlyTheParams) {
        // Report the form the USER would write (`Box<T>`), not the internal
        // placeholder spelling the registry uses for it (`Box<$0>`).
        std::string asWritten(baseName.c_str());
        asWritten += '<';
        for (size_t i = 0; i < declaredParamCount; ++i) {
            if (i) asWritten += ',';
            asWritten += declaredParams[i].c_str();
        }
        asWritten += '>';
        return "#addTrait: '" + std::string(type->name.c_str()) + "' names a concrete specialization; "
               "write `" + asWritten + "` to mark the template, or drop the `<...>` "
               "to mark just this one type";
    }

    uint64_t bits = 0;
    std::string err = addTraitBits(types, traitName, bits);
    if (!err.empty()) return err;
    types.addGenericTemplateTraits(baseName, type->module, bits);
    return {};
}

// `#assert(cond)` / `#assert(cond, "message")` -- comptime assertion.
//
// Shared so the two COMPTIME body parsers can reach it as well as the ordinary
// block parser: a `#switch (T)` default arm asserting that a width is
// unsupported is one of the most natural things to write, and a comptime body
// rejects every directive it does not recognise as a control directive.
// Returns nullptr on a parse error.
std::unique_ptr<Node> Parser::parseAssertDirective() {
    Token tok = current;
    advance();  // consume "assert"
    if (!expectPunct("(")) return nullptr;
    auto cond = parseExpression(0);
    ISymbol msg;
    if (matchPunct(",")) {
        if (current.type == Token::Type::STRING_LITERAL) {
            msg = current.lexeme;
            advance();
        } else {
            reportError("#assert: expected string literal for message");
            return nullptr;
        }
    }
    if (!expectPunct(")")) return nullptr;
    matchPunct(";");
    auto node = Node::makeAssertDirective(std::move(cond), msg);
    setLoc(node, tok);
    return node;
}

// Parse everything after the `#trait` directive keyword: `"NAME";` (the `;` optional), or
// `<T> "NAME" requires ...`.
std::string Parser::parseTraitDirective() {
    if (current.lexeme == sym::OP_LT) {
        // An enclosing generic's parameters stay in scope after the directive.
        const auto enclosing = typeParamScope_;
        const auto enclosingValues = valueParamScope_;
        std::string err = parseTraitRequirements();
        typeParamScope_ = enclosing;
        valueParamScope_ = enclosingValues;
        return err;
    }
    if (current.type != Token::Type::STRING_LITERAL) {
        return "#trait: expected string literal for trait name";
    }
    ISymbol traitName = current.lexeme;
    advance();
    matchPunct(";");  // optional semicolon
    if (lexer.callables().types().registerTrait(traitName) == 0) {
        return "#trait: trait '" + std::string(traitName.c_str()) + "' already registered or out of bits";
    }
    return "";
}

// Parse everything after the `#addTrait` directive keyword, in either form:
//
//     #addTrait      Widget    "SERIAL";   -- one concrete type
//     #addTrait<T>   Array<T>  "SERIAL";   -- the TEMPLATE; every specialization
//
// Shared by the two directive sites (top-level declarations and block
// statements), which parse the same directive and must not disagree about the
// syntax they accept. Returns the diagnostic to report, or empty on success.
std::string Parser::parseAddTraitDirective() {
    // An enclosing generic's type parameters stay in scope after the directive.
    const auto enclosing = typeParamScope_;
    std::string err = parseAddTraitTo();
    typeParamScope_ = enclosing;
    return err;
}

// `#addTrait NAME "TRAIT";` in a function's body, for a NAME that holds a type (an
// `#on_register`'s parameter, a Syntax variable): a call, run with the code around it. Null with
// nothing consumed for a NAME that is a type.
std::unique_ptr<Node> Parser::parseAddTraitToValue() {
    const bool holdsType = current.type == Token::Type::IDENTIFIER &&
        (std::find(onRegisterParams_.begin(), onRegisterParams_.end(), current.lexeme) != onRegisterParams_.end() ||
         !currentStartsType());
    if (!holdsType) return nullptr;
    const Token tok = current;
    std::vector<std::unique_ptr<Node>> args;
    args.push_back(Node::makeIdentifier(current.lexeme));
    setLoc(args.back(), tok);
    advance();
    if (current.type != Token::Type::STRING_LITERAL) {
        reportError("#addTrait: expected string literal for trait name");
        return makeErrorAt(tok);
    }
    uint64_t bits = 0;
    const std::string err = addTraitBits(lexer.callables().types(), current.lexeme, bits);
    if (!err.empty()) reportError(err);
    lexer.callables().noteTraitGivenHere(current.lexeme);
    args.push_back(Node::makeStringLiteral(current.lexeme));
    setLoc(args.back(), current);
    advance();
    matchPunct(";");
    auto call = Node::makeCall(Node::makeIdentifier(ISYM("_type_add_trait")), std::move(args));
    setLoc(call->call.callee, tok);
    setLoc(call, tok);
    auto statement = Node::makeExprStmt(std::move(call));
    setLoc(statement, tok);
    return statement;
}

std::string Parser::parseAddTraitTo() {
    auto& types = lexer.callables().types();

    // Optional `<T, ...>`, present iff this marks a template. Mirrors the
    // `destructor<T> Array<T>` preamble: bind each name to TYPE_PARAM[i] so the
    // type that follows resolves against them instead of failing as unknown.
    std::vector<ISymbol> typeParams;
    if (current.lexeme == sym::OP_LT) {
        advance();  // consume '<'
        lexer.enterTypeContext();
        do {
            if (current.type != Token::Type::IDENTIFIER) {
                lexer.leaveTypeContext();
                return "#addTrait: expected a type parameter name in `#addTrait<...>`";
            }
            ISymbol paramName = current.lexeme;
            typeParams.push_back(paramName);
            typeParamScope_[paramName] = types.getTypeParam(typeParams.size() - 1);
            advance();
        } while (matchPunct(","));
        if (!match(Token::Type::TYPE_GT)) {
            lexer.leaveTypeContext();
            return "#addTrait: expected '>' after the type parameters in `#addTrait<...>`";
        }
        lexer.leaveTypeContext();
    }

    auto type = parseType();
    if (!type) return "#addTrait: expected type name";
    if (current.type != Token::Type::STRING_LITERAL) return "#addTrait: expected string literal for trait name";
    ISymbol traitName = current.lexeme;
    advance();
    matchPunct(";");

    bool genericForm = !typeParams.empty();
    return genericForm ? applyAddTraitGeneric(types, type, typeParams, traitName)
                       : applyAddTrait(types, type, traitName);
}

HygieneScopeGuard::HygieneScopeGuard(Parser& p) : parser(p) {
    parser.hygieneEnterScope();
}
HygieneScopeGuard::~HygieneScopeGuard() {
    parser.hygieneExitScope();
}

Parser::Parser(std::string_view source, CompileContext& ctx,
               DiagnosticEngine& diagnostics)
    : Parser(source, ctx, diagnostics,
             diagnostics.setSourceCode(Strng(source.data(), source.size()))) {}

Parser::Parser(std::string_view source, CompileContext& ctx,
               DiagnosticEngine& diagnostics, int sourceId)
    : lexer(source, ctx, sourceId), diag(diagnostics) {
    PROFILE("Parser::ctor");
    // Teach the registry to FOLD a buffer-length expression, here rather than in
    // the type-checker: resolving `fe<65>` as a type specializes that struct during
    // PARSING, so a folder installed only by the checker is still null at the one
    // moment a field's length needs to resolve.
    lexer.callables().types().installComptimeFolder(lexer.context(), diagnostics);
    // Register compile-time type intrinsics as generic function names (from table)
    for (const auto& [name, info] : lexer.callables().getComptimeIntrinsics()) {
        genericFuncNames_.insert(name);
    }
    genericFuncNames_.insert(sym::ID_BIT_CAST);
    advance();  // load first token
}

bool Parser::match(Token::Type type) {
    if (current.type == type) {
        advance();
        return true;
    }
    return false;
}

bool Parser::matchKeyword(std::string_view kw) {
    // Only a word token is a keyword: a directive
    // (`#else`) or a string literal carries the same lexeme, and matched by lexeme alone an
    // `#else` after an `if` with no else became that if's else, its dead arm then parsed.
    const bool word = current.type == Token::Type::KEYWORD || current.type == Token::Type::IDENTIFIER;
    if (word && lexemeIs(kw) && KeywordRegistry::lookup(current.lexeme)) {
        advance();
        return true;
    }
    return false;
}

void Parser::reportExpected(std::string_view what) {
    std::string msg = "Expected '";
    msg += what;
    msg += "', got '";
    msg += current.lexeme.c_str();
    msg += "'";
    reportError(msg);
}

bool Parser::expectKeyword(std::string_view kw) {
    if (!matchKeyword(kw)) {
        reportExpected(kw);
        return false;
    }
    return true;
}

bool Parser::matchPunct(std::string_view p) {
    // Don't match string/char literals whose content happens to equal punctuation
    if (current.type == Token::Type::STRING_LITERAL ||
        current.type == Token::Type::CHAR_LITERAL)
        return false;
    if (lexemeIs(p) && PunctuationRegistry::map().contains(current.lexeme)) {
        advance();
        return true;
    }
    return false;
}

bool Parser::expectPunct(std::string_view p) {
    if (!matchPunct(p)) {
        reportExpected(p);
        return false;
    }
    return true;
}

bool Parser::matchOperator(std::string_view op) {
    if (current.isOperator() && lexemeIs(op)) {
        advance();
        return true;
    }
    return false;
}

bool Parser::peekQualifiedOperator(Token& opTok, OperatorQualifier& qualifier, int& tokenCount) {
    auto isOperatorToken = [](const Token& t) {
        return t.type == Token::Type::OPERATOR || sym::isAssignmentOp(t.lexeme);
    };
    // `mod.OP` is written with the dot against the name, as member access is; checking the
    // next byte first keeps this lookahead off the path of every other identifier.
    if (current.type == Token::Type::IDENTIFIER && lexer.nextSourceChar() != '.') return false;
    auto saved = lexer.save();
    bool found = false;
    if (current.type == Token::Type::IDENTIFIER) {
        if (lexer.nextToken().type == Token::Type::DOT) {
            Token t = lexer.nextToken();
            if (isOperatorToken(t)) {
                opTok = t;
                qualifier = {true, current.lexeme};
                tokenCount = 3;
                found = true;
            }
        }
    } else if (current.type == Token::Type::DOT) {
        Token t = lexer.nextToken();
        if (isOperatorToken(t)) {
            opTok = t;
            // Inside a module the leading dot names that module, as `.name` does.
            qualifier = {true, moduleName_};
            tokenCount = 2;
            found = true;
        }
    }
    lexer.restore(saved);
    return found;
}

ParserCheckpoint Parser::checkpoint() const {
    return ParserCheckpoint{lexer.save(), current, previous};
}

void Parser::rewind(const ParserCheckpoint& at) {
    lexer.restore(at.lexer);
    current = at.current;
    previous = at.previous;
}

bool Parser::isInPrefixPosition() const {
    // After these tokens, the next operator is prefix
    switch (previous.type) {
    case Token::Type::LPAREN:
    case Token::Type::LBRACE:
    case Token::Type::LSQUARE:
    case Token::Type::COMMA:
    case Token::Type::SEMICOLON:
    case Token::Type::ASSIGN:        // after =
    case Token::Type::END_OF_FILE:
        return true;
    case Token::Type::CHAR_LITERAL:
    case Token::Type::INT_LITERAL:
    case Token::Type::FLOAT_LITERAL:
    case Token::Type::STRING_LITERAL:
    case Token::Type::SIGIL_LITERAL:
        return false;  // After a literal, we're NOT in prefix position
    case Token::Type::KEYWORD:
        // Value keywords (true, false, null) are operands, not control keywords
        // After a value keyword, we're NOT in prefix position
        if (previous.lexeme == sym::KW_TRUE ||
            previous.lexeme == sym::KW_FALSE ||
            previous.lexeme == sym::KW_NULL) {
            return false;
        }
        // After control keywords (if, return, while, etc.), we're in prefix position
        return true;
    default:
        return lexer.callables().isValidFixity(previous.lexeme, Fixity::INFIX);
    }
}

// Whether a specialization still carries PARAMETER arguments, so its scoped aliases
// cannot have been decided yet: a conditional `using` lives on an arm of a
// field-position `#if` whose condition needs the parameter's value. `bitset<N>` read
// inside `function<size_t N>` specializes to `bitset<$vp:0>` and answers true; a fully
// concrete `bitset<16>` answers false and a missing alias there is a real error.
static bool hasUndecidedGenericArg(TypeInfo::ConstPointer type) {
    if (!type) return false;
    for (auto a : type->genericTypeArgs) {
        if (a && (a->kind == TypeInfo::Kind::TYPE_PARAM ||
                  a->kind == TypeInfo::Kind::VALUE_PARAM ||
                  a->kind == TypeInfo::Kind::SCOPED_TYPE_ALIAS)) {
            return true;
        }
    }
    return false;
}

TypeInfo::ConstPointer Parser::resolveBaseType() {
    // #return_type — placeholder for caller's return type in #inline bodies
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("return_type")) {
        advance();  // consume "return_type"
        return lexer.callables().types().builtins().t_caller_return_type;
    }

    // Type-position splice `$T` inside a quote body. Build
    // a SPLICE_EXPR for `T` and stash it on `pendingTypeExpr_`; the
    // caller reads it after parseType returns. Returns the sentinel
    // `t_type_splice_placeholder` TypeInfo so the rest of the
    // type-parsing pipeline keeps running without a null deref.
    // (The generic-arg loop below also calls parseType recursively
    // and reads pendingTypeExpr_ to build a TYPE_APPLY for the outer
    // type when any arg is splice-bearing.)
    if (quoteDepth_ > 0 && current.type == Token::Type::DOLLAR) {
        Token spliceTok = current;
        advance();  // consume `$`
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("expected identifier after `$` at type position");
            return nullptr;
        }
        auto innerIdent = Node::makeIdentifier(current.lexeme);
        setLoc(innerIdent, current);
        advance();
        auto splice = Node::makeSpliceExpr(std::move(innerIdent));
        setLoc(splice, spliceTok);
        pendingTypeExpr_ = std::move(splice);
        return lexer.callables().types().builtins().t_type_splice_placeholder;
    }
    // `#T` at type position — string-splice with mode ParseType. Same
    // shape as $T but the fill is char*; resolveSpliceFill re-enters
    // parseType on the string to produce a TYPE_REF Syntax. Excludes
    // the existing expression-position directives (return_type, run,
    // graft) since those don't make sense in type position; the graft
    // type-position handler that follows still catches `#graft`.
    if (quoteDepth_ > 0 && current.type == Token::Type::DIRECTIVE
        && current.lexeme != ISYM("graft")
        && current.lexeme != ISYM("run")
        && current.lexeme != ISYM("return_type")) {
        Token hashTok = current;
        auto innerIdent = Node::makeIdentifier(current.lexeme);
        setLoc(innerIdent, hashTok);
        advance();
        auto splice = Node::makeSpliceExpr(std::move(innerIdent));
        splice->spliceExpr.mode = SpliceMode::ParseType;
        setLoc(splice, hashTok);
        pendingTypeExpr_ = std::move(splice);
        return lexer.callables().types().builtins().t_type_splice_placeholder;
    }

    // `#graft <expr>` at type position — Zig-style "comptime function
    // returns a type". The handler is comptime-eval'd at type-check
    // time; we forward-declare a struct here so type-name resolution
    // for subsequent code parses cleanly. When the parser is in the
    // middle of `using NAME = ...`, `pendingGraftAliasName_` carries
    // the alias name and we register the forward struct under that
    // name (so user code can reference the alias by name). Otherwise
    // we gensym a name — supports inline forms like
    // `function f(#graft handler() x) -> int { ... }`.
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("graft")) {
        Token graftTok = current;
        advance();  // consume `#graft`
        auto operand = parseExpression(0);
        if (!operand) {
            reportError("Expected expression after `#graft` at type position");
            return nullptr;
        }

        ISymbol aliasName;
        GraftAliasKind kind = GraftAliasKind::None;
        if (!pendingGraftAliasName_.empty()) {
            aliasName = pendingGraftAliasName_;
            pendingGraftAliasName_ = ISymbol();
            kind = pendingGraftAliasKind_;
            // REQUIRED here, and it cannot be inferred: the handler runs at
            // type-check time, so at this point nothing knows whether it will
            // return a struct or an enum -- but later code has to be able to
            // parse `Widget w;`, which needs a placeholder of the right kind
            // registered NOW. Defaulting to struct would make the enum case
            // unrepresentable.
            if (kind == GraftAliasKind::None) {
                reportError(std::string("`using ") + aliasName.c_str()
                            + " = #graft ...;` must say which kind of type the "
                              "handler produces: write `using struct "
                            + aliasName.c_str() + " = #graft ...;` or `using enum "
                            + aliasName.c_str() + " = #graft ...;`");
                return nullptr;
            }
        } else {
            // Gensym: `__graft_type_N`. The `$` character keeps the
            // name structurally unreachable from user source if we
            // ever wanted to harden against name collision; for now
            // the underscored form suffices.
            std::string mangled = "__graft_type_";
            mangled += std::to_string(graftTypeGensymCounter_++);
            aliasName = ISymbol::intern(mangled);
        }

        // Forward-declare in the kind the `using` asked for. registerEnum with
        // an empty variant list is the enum counterpart of registerStruct's
        // field-less registration -- both leave an incomplete type that the
        // matching finalize* fills in once the handler has run. The tag type
        // is deliberately null: `enum X : u16` is the handler's to decide, and
        // finalizeEnum takes the real one.
        TypeInfo::ConstPointer placeholder = nullptr;
        if (kind == GraftAliasKind::Enum) {
            placeholder = lexer.callables().types().registerEnum(
                aliasName.c_str(), nullptr, {}, {}, moduleName_, ISymbol());
        } else {
            placeholder = lexer.callables().types().registerStruct(
                aliasName.c_str(), moduleName_, ISymbol());
        }

        auto node = Node::makeGraftDirective(std::move(operand));
        node->graftDirective.aliasName = aliasName;
        node->graftDirective.boundTypePlaceholder = placeholder;
        setLoc(node, graftTok);
        pendingGraftTypeDecls_.push_back(std::move(node));
        return placeholder;
    }

    // #SOB(Struct, N)
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("SOB")) {
        advance();  // consume "SOB"
        if (!expectPunct("(")) return nullptr;
        auto structType = parseType();
        if (!structType || structType->kind != TypeInfo::Kind::STRUCT) {
            reportError("#SOB requires a struct type");
            return nullptr;
        }
        if (!matchPunct(",")) {
            reportError("#SOB requires a size: #SOB(Struct, N)");
            return nullptr;
        }
        if (current.type != Token::Type::INT_LITERAL) {
            reportError("#SOB: expected integer size");
            return nullptr;
        }
        size_t count = std::strtoull(Lexer::intLiteralText(current.lexeme).c_str(), nullptr, 0);
        advance();
        if (!expectPunct(")")) return nullptr;
        return lexer.callables().types().registerSOB(structType, count);
    }
    return resolveKeywordType();
}

TypeInfo::ConstPointer Parser::resolveKeywordType() {
    // Special case: "lambda" keyword - parse lambda type
    if (current.lexeme == sym::KW_LAMBDA) {
        advance(); // consume "lambda"
        return parseLambdaType();
    }

    // Special case: "closure" keyword - parse closure type
    if (current.lexeme == sym::KW_CLOSURE) {
        advance(); // consume "closure"
        return parseClosureType();
    }

    if (current.lexeme == sym::KW_FUNCTION_PTR) {
        advance(); // consume "function_ptr"
        return parseFunctionPointerType();
    }

    // Special case: "coroutine" keyword - requires coroutine<YieldType> syntax
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_COROUTINE) {
        advance(); // consume "coroutine"

        if (!match(Token::Type::TYPE_LT)) {
            reportError("Expected '<' after 'coroutine' - use coroutine<YieldType> or coroutine<YieldType, MessageType> syntax");
            return nullptr;
        }

        auto yieldType = parseType();
        if (!yieldType) {
            reportError("Expected yield type in coroutine<YieldType>");
            return nullptr;
        }

        // Check for optional message type: coroutine<YieldType, MessageType>
        TypeInfo::ConstPointer messageType = nullptr;
        if (matchPunct(",")) {
            messageType = parseType();
            if (!messageType) {
                reportError("Expected message type after ',' in coroutine<YieldType, MessageType>");
                return nullptr;
            }
        }

        if (!match(Token::Type::TYPE_GT)) {
            reportError("Expected '>' after type parameters in coroutine type");
            return nullptr;
        }

        return lexer.callables().types().registerCoroutine(yieldType, messageType);
    }

    // Special case: "ExecutableResult" identifier - requires ExecutableResult<YieldType> syntax
    if (current.type == Token::Type::IDENTIFIER && current.lexeme == ISYM("ExecutableResult")) {
        advance(); // consume "ExecutableResult"

        if (!match(Token::Type::TYPE_LT)) {
            reportError("Expected '<' after 'ExecutableResult' - use ExecutableResult<YieldType> syntax");
            return nullptr;
        }

        auto yieldType = parseType();
        if (!yieldType) {
            reportError("Expected yield type in ExecutableResult<YieldType>");
            return nullptr;
        }

        if (!match(Token::Type::TYPE_GT)) {
            reportError("Expected '>' after yield type in ExecutableResult<YieldType>");
            return nullptr;
        }

        return lexer.callables().types().registerExecutableResult(yieldType);
    }

    // Special case: "actor" keyword - requires actor<ActorFunctionName> syntax
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_ACTOR) {
        advance(); // consume "actor"

        if (!match(Token::Type::TYPE_LT)) {
            reportError("Expected '<' after 'actor' - use actor<ActorFunctionName> syntax");
            return nullptr;
        }

        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected actor function name in actor<ActorFunctionName>");
            return nullptr;
        }

        ISymbol actorFuncName = current.lexeme;
        advance();

        if (!match(Token::Type::TYPE_GT)) {
            reportError("Expected '>' after actor function name in actor<ActorFunctionName>");
            return nullptr;
        }

        // Type-use site (e.g. `actor<X>*` in a parameter type): an actor visible
        // here, or a forward use of this unit's own actor, whose declaration may not
        // be parsed yet -- registered in the unit without a message type; the
        // declaration-site call populates it later.
        std::vector<ISymbol> ambiguous;
        auto known = lexer.callables().types().resolveIn(actorFuncName, visibleHere(), &ambiguous);
        if (known && known->kind == TypeInfo::Kind::ACTOR) return known;
        if (!ambiguous.empty()) {
            reportError("Ambiguous actor '" + std::string(actorFuncName.c_str()) +
                        "': more than one visible module declares it");
            return nullptr;
        }
        return lexer.callables().types().registerActor(actorFuncName, lexer.context().compileUnit, nullptr);
    }

    // `.Name` — script-local qualifier: this compilation unit's own `Name`
    // (module == NO_MODULE), the exact peer of `module.Name` for an import. It is
    // always unambiguous and order-independent, and is the way to name a local
    // type whose name collides with an import — a bare `Name` in that case is a
    // hard "ambiguous" error under the no-silent-fallback rule below.
    if (current.type == Token::Type::DOT) {
        advance();  // consume '.'
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected a type name after '.' (script-local qualifier)");
            return nullptr;
        }
        const Token localTok = current;
        ISymbol localName = current.lexeme;
        advance();
        auto& types = lexer.callables().types();
        // The owner of the unit being parsed: the module name when compiling a
        // module, and NO_MODULE (the empty symbol) for a script -- which is
        // exactly what `moduleName_` already holds in each case.
        //
        // Not NO_MODULE: a module's own types register under its module name,
        // and when an import collides this is a module's ONLY way to name its
        // own type -- a bare `Name` is a hard ambiguity error, and a module
        // cannot qualify with its own name either.
        ISymbol selfModule = moduleName_;
        if (auto localType = types.get(localName, selfModule)) {
            // Scoped alias `.Name::alias`.
            if (matchPunct("::")) {
                if (current.type != Token::Type::IDENTIFIER && current.type != Token::Type::KEYWORD) {
                    reportError("Expected alias name after '::'");
                    return nullptr;
                }
                ISymbol aliasName = current.lexeme;
                auto alias = localType->getTypeAlias(aliasName);
                if (!alias) {
                    reportError(std::string("Type '") + localType->name.c_str()
                        + "' has no type alias '" + aliasName.c_str() + "'");
                    return nullptr;
                }
                advance();
                return alias;
            }
            return localType;
        }
        // Own-unit generic `.Box<int>` — same instantiation as the unqualified
        // generic path, pinned to this unit's owner.
        if (types.findGenericTemplate(localName, selfModule)) {
            if (!match(Token::Type::TYPE_LT)) {
                reportErrorAt(localTok, std::string("Generic type '.") + localName.c_str()
                    + "' requires type arguments");
                return nullptr;
            }
            std::vector<TypeInfo::ConstPointer> typeArgs;
            do {
                auto argType = parseTypeArgument();
                if (!argType) { reportError("Expected type argument"); return nullptr; }
                typeArgs.push_back(argType);
            } while (matchPunct(","));
            if (!match(Token::Type::TYPE_GT)) {
                reportError("Expected '>' after type arguments");
                return nullptr;
            }
            return types.specializeGenericType(localName, selfModule, typeArgs);
        }
        // Name the unit in the message: "script-local" is wrong and misleading
        // when the unit is a module, and the reader's next move differs.
        if (selfModule.empty()) {
            reportError(std::string("No script-local type '.") + localName.c_str() + "' is defined");
        } else {
            reportError(std::string("Module '") + selfModule.c_str() + "' defines no type '"
                        + localName.c_str() + "'");
        }
        return nullptr;
    }
    return resolveNamedType();
}

TypeInfo::ConstPointer Parser::resolveNamedType() {
    if (current.type != Token::Type::IDENTIFIER) {
        auto msg = std::string("Expected type name, got ");
        msg += Lexer::typeToString(current.type);
        msg += " at line ";
        msg += std::to_string(current.line);
        reportError(msg);
        return nullptr;
    }

    const Token firstTok = current;
    ISymbol firstName = current.lexeme;
    advance();  // consume first identifier

    // Check for qualified type: module.Type
    if (match(Token::Type::DOT)) {
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected type name after '.'");
            return nullptr;
        }

        const Token typeTok = current;
        ISymbol typeName = current.lexeme;
        advance();  // consume type name
        firstName = moduleOfQualifier(firstName);

        // Resolve module.Type (struct or enum) from the TYPE REGISTRY -- the fundamental state both
        // the legacy and v2 front-ends already populate (legacy registers a dep's types during parse;
        // v2 loads them from the published store into the module's registry). This decouples the
        // parser from the module-loader's interface object / thread_local ledger; a non-module or an
        // absent type simply falls through to the generic-template check and the paths below.
        if (auto moduleType = lexer.callables().types().get(typeName, firstName)) {
            if (!lexer.callables().types().typeNameableIn(moduleType, visibleHere())) {
                reportError(std::string("Type '") + typeName.c_str() + "' is not exported by module '" +
                            firstName.c_str() + "'");
                return nullptr;
            }
            return moduleType;
        }

        // Check for qualified generic type: module.Generic<args>
        auto* genericTmpl = lexer.callables().types().findGenericTemplate(typeName, firstName);
        if (genericTmpl && genericTmpl->privateToModule && firstName != visibleHere().unit) {
            reportError(std::string("Type '") + typeName.c_str() + "' is not exported by module '" +
                        firstName.c_str() + "'");
            return nullptr;
        }
        if (genericTmpl) {
            if (!match(Token::Type::TYPE_LT)) {
                reportErrorAt(typeTok, "Generic type '" + std::string(typeName.c_str())
                    + "' requires type arguments");
                return nullptr;
            }
            return parseGenericTypeArgs(typeName, firstName, genericTmpl->typeParams.size());
        }

        reportError(std::string("Type '") + typeName.c_str() + "' not found in module '" + firstName.c_str() + "'");
        return nullptr;
    }

    // Check generic type parameter scope first (e.g., "B" inside function<B>)
    if (!typeParamScope_.empty()) {
        auto tpit = typeParamScope_.find(firstName);
        if (tpit != typeParamScope_.end()) {
            // Type parameter — check for T::alias_name
            if (matchPunct("::")) {
                if (current.type != Token::Type::IDENTIFIER) {
                    reportError("Expected alias name after '::'");
                    return nullptr;
                }
                ISymbol aliasName = current.lexeme;
                advance();
                return lexer.callables().types().registerScopedTypeAlias(tpit->second, aliasName);
            }
            return tpit->second;
        }
    }

    // Unqualified type - must resolve to exactly one definition visible from this unit
    // (itself and what it imports). Returns it when unique, else null with the clashing
    // modules in `ambiguousTypeModules` (2+ definitions). We honor that signal below (a
    // hard error, no silent fallback) rather than discarding it.
    std::vector<ISymbol> ambiguousTypeModules;
    auto type = lexer.callables().types().resolveIn(firstName, visibleHere(), &ambiguousTypeModules);

    // A concrete type and a generic template CAN share a name -- both register,
    // keyed separately (`Box` vs the template `Box`, whose specializations are
    // `Box<int>` etc). The type ARGUMENTS say which one is meant: bare `Box` is
    // the concrete type, `Box<int>` a specialization.
    //
    // Without this the concrete match would return before looking at the `<`,
    // silently binding `Box<int> b;` to bare `Box` and making a whole generic
    // type unreachable whenever a same-named concrete type is in scope.
    //
    // TYPE_LT (not a bare '<') so this only fires in type context, where the
    // lexer has already decided the angle bracket opens a type-argument list
    // rather than being a comparison. Same test the generic branch below uses.
    bool hasTypeArgs = current.type == Token::Type::TYPE_LT &&
                       lexer.callables().types().hasGenericTemplateIn(firstName, visibleHere());

    if (type && !hasTypeArgs) {
        // Concrete type — check for StructName::alias_name
        if (matchPunct("::")) {
            if (current.type != Token::Type::IDENTIFIER && current.type != Token::Type::KEYWORD) {
                reportError("Expected alias name after '::'");
                return nullptr;
            }
            ISymbol aliasName = current.lexeme;
            auto alias = type->getTypeAlias(aliasName);
            if (!alias) {
                reportError(std::string("Type '") + type->name.c_str()
                    + "' has no type alias '" + aliasName.c_str() + "'");
                return nullptr;
            }
            advance();
            return alias;
        }
        return type;
    }

    // Check for generic type alias: using<T> OdbcResult = Result<string, T>;
    std::vector<ISymbol> ambiguousAliases;
    auto* genericAlias =
        lexer.callables().types().findGenericTypeAliasIn(firstName, visibleHere(), &ambiguousAliases);
    if (!ambiguousAliases.empty()) {
        reportAmbiguousGeneric(firstName, ambiguousAliases);
        return nullptr;
    }
    if (genericAlias) {
        if (!match(Token::Type::TYPE_LT)) {
            reportErrorAt(firstTok, "Generic type alias '" + std::string(firstName.c_str())
                + "' requires type arguments: " + std::string(firstName.c_str()) + "<...>");
            return nullptr;
        }

        std::vector<TypeInfo::ConstPointer> aliasArgs;
        std::vector<std::unique_ptr<Node>> aliasSplices;
        if (!parseTypeArgList(firstName, genericAlias->typeParams.size(), aliasArgs, aliasSplices)) {
            return nullptr;
        }
        // The expansion below is built from concrete arguments only; a deferred one would be
        // dropped and its TYPE_APPLY left behind for an unrelated decl to pick up.
        for (const auto& s : aliasSplices) {
            if (s) {
                reportError("Generic type alias '" + std::string(firstName.c_str())
                    + "' cannot take a spliced type argument");
                return nullptr;
            }
        }

        auto aliasExpansion = lexer.callables().types().specializeGenericAlias(*genericAlias, aliasArgs);
        if (!aliasExpansion) {
            // An alias with no target type: one an import could not rebuild. Without this the
            // null silently propagates and the caller reports a misleading "Expected return
            // type" / "Expected type" at every use site.
            reportError("Generic type alias '" + std::string(firstName.c_str())
                + "' has no target type here");
            return nullptr;
        }
        return aliasExpansion;
    }

    // Check for generic type template: Box<int>, Option<string>, etc. -- one visible
    // template, or an ambiguity error.
    std::vector<ISymbol> ambiguousTemplates;
    GenericTypeTemplate* genericTmpl =
        lexer.callables().types().findGenericTemplateIn(firstName, visibleHere(), &ambiguousTemplates);
    if (!ambiguousTemplates.empty()) {
        reportAmbiguousGeneric(firstName, ambiguousTemplates);
        return nullptr;
    }
    if (genericTmpl) {
        if (!match(Token::Type::TYPE_LT)) {
            reportErrorAt(firstTok, "Generic type '" + std::string(firstName.c_str())
                + "' requires type arguments: " + std::string(firstName.c_str()) + "<...>");
            return nullptr;
        }

        auto specialized = parseGenericTypeArgs(firstName, genericTmpl->module, genericTmpl->typeParams.size());
        if (specialized == lexer.callables().types().builtins().t_type_splice_placeholder) {
            return specialized;
        }
        // Check for scoped alias: GenericType<Args>::alias_name
        if (specialized && matchPunct("::")) {
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("Expected alias name after '::'");
                return nullptr;
            }
            ISymbol aliasName = current.lexeme;
            auto alias = specialized->getTypeAlias(aliasName);
            if (!alias) {
                // A specialization whose arguments are still PARAMETERS (`P<N>` read
                // inside `function<size_t N>`, which specializes to `P<$vp:0>`) cannot
                // have decided its aliases yet: a conditional `using` lives on an arm
                // of a field-position `#if` whose condition needs N. Defer exactly as
                // `T::alias` does for a type parameter -- substituteType re-specializes
                // the base once N is bound and resolves the alias then. A FULLY
                // CONCRETE specialization has no such excuse, so it still errors.
                if (!hasUndecidedGenericArg(specialized)) {
                    reportError(std::string("Type '") + specialized->name.c_str()
                        + "' has no type alias '" + aliasName.c_str() + "'");
                    return nullptr;
                }
                advance();
                return lexer.callables().types().registerScopedTypeAlias(specialized, aliasName);
            }
            advance();
            return alias;
        }
        return specialized;
    }

    // No silent fallback. The type registry is authoritative — both the legacy and
    // v2 front-ends populate it (see the `module.Type` path above) — so a name that
    // resolveIn could not resolve is either genuinely undefined or genuinely
    // ambiguous. If 2+ definitions clashed, that is a hard error naming the qualified
    // escape hatches, NOT something to silently pick from. (A fallback searching
    // imported modules only would collapse a script-local + import clash onto the
    // import -- masking the local and making resolution order-dependent.)
    if (!ambiguousTypeModules.empty()) {
        bool hasLocal = false;
        std::string mods;
        for (auto mod : ambiguousTypeModules) {
            if (mod.empty()) { hasLocal = true; continue; }
            if (!mods.empty()) mods += ", ";
            mods += mod.c_str();
        }
        std::string errMsg = std::string("Ambiguous type '") + firstName.c_str() + "' — defined ";
        if (hasLocal && !mods.empty())
            errMsg += std::string("in this unit and in module(s) ") + mods
                + ". Qualify: '." + firstName.c_str() + "' for the local type or '<module>."
                + firstName.c_str() + "' for an import.";
        else if (hasLocal)
            errMsg += "more than once in this unit.";
        else
            errMsg += std::string("in modules ") + mods + ". Qualify with '<module>."
                + firstName.c_str() + "'.";
        reportError(errMsg);
        return nullptr;
    }

    reportError(std::string("Unknown type '") + firstName.c_str() + "'");
    return nullptr;
}

TypeInfo::ConstPointer Parser::parseLambdaType() {
    TypeInfo::Signature params = parseTypes(nullptr);
    // parseTypes returns an empty signature when any inner parseType
    // failed (typically: an unresolved identifier in the param/return
    // list). The error has already been reported; bail out so the
    // registry isn't asked to build a function-shaped type with no
    // return slot, which would dereference fields[0].
    if (params.empty()) return nullptr;
    return lexer.callables().types().registerLambda(params);
}

TypeInfo::ConstPointer Parser::parseClosureType() {
    // closure(params) -> returnType
    // Same signature format as lambda, just registered as closure type
    TypeInfo::Signature params = parseTypes(nullptr);
    if (params.empty()) return nullptr;
    return lexer.callables().types().registerClosure(params, moduleName_);
}

TypeInfo::ConstPointer Parser::parseFunctionPointerType() {
    TypeInfo::Signature params = parseTypes(nullptr);
    if (params.empty()) return nullptr;
    return lexer.callables().types().registerFunctionPointer(params);
}

bool Parser::parseTypeArgList(ISymbol name, size_t arity, std::vector<TypeInfo::ConstPointer>& typeArgs,
                              std::vector<std::unique_ptr<Node>>& argSplices) {
    do {
        pendingTypeExpr_.reset();
        auto argType = parseTypeArgument();
        auto argSplice = std::move(pendingTypeExpr_);
        if (!argType) {
            reportError("Expected type argument");
            return false;
        }
        typeArgs.push_back(argType);
        argSplices.push_back(std::move(argSplice));
    } while (matchPunct(","));

    if (!match(Token::Type::TYPE_GT)) {
        reportError("Expected '>' after type arguments");
        return false;
    }
    if (typeArgs.size() != arity) {
        reportError("Wrong number of type arguments for '"
            + std::string(name.c_str()) + "': expected "
            + std::to_string(arity) + ", got "
            + std::to_string(typeArgs.size()));
        return false;
    }
    return true;
}

TypeInfo::ConstPointer Parser::parseGenericTypeArgs(ISymbol name, ISymbol module, size_t arity) {
    std::vector<TypeInfo::ConstPointer> typeArgs;
    std::vector<std::unique_ptr<Node>> argSplices;
    if (!parseTypeArgList(name, arity, typeArgs, argSplices)) return nullptr;

    // A splice-bearing argument (SPLICE_EXPR / nested TYPE_APPLY) defers specialization to
    // `fillHolesInPlace`: the TYPE_APPLY carrier goes on pendingTypeExpr_, where the calling
    // decl picks it up as its `typeExpr`. Otherwise typeArgs is the source of truth.
    bool hasSpliceArg = false;
    for (const auto& s : argSplices) hasSpliceArg = hasSpliceArg || s != nullptr;
    if (hasSpliceArg) {
        auto tapp = Node::makeTypeApply(name, module);
        tapp->typeApply.typeArgs.reserve(typeArgs.size());
        for (size_t i = 0; i < typeArgs.size(); ++i) {
            if (argSplices[i]) {
                tapp->typeApply.typeArgs.push_back(std::move(argSplices[i]));
            } else {
                tapp->typeApply.typeArgs.push_back(Node::makeTypeRef(typeArgs[i]));
            }
        }
        pendingTypeExpr_ = std::move(tapp);
        return lexer.callables().types().builtins().t_type_splice_placeholder;
    }
    return lexer.callables().types().specializeGenericType(name, module, typeArgs);
}

TypeInfo::ConstPointer Parser::parseTypeArgument() {
    if (current.type == Token::Type::INT_LITERAL) {
        // A non-type (value) argument. Negative values are not reachable here:
        // the lexer hands back the digits and a leading '-' would be an operator
        // token, which falls through to parseType and its "expected a type"
        // diagnostic. That is the correct outcome for now -- the only consumer is
        // a buffer length, which cannot be negative.
        // base 0 so 0x / 0 forms work, matching every other integer-literal
        // conversion in this file.
        size_t v = static_cast<size_t>(std::strtoull(Lexer::intLiteralText(current.lexeme).c_str(), nullptr, 0));
        advance();
        return lexer.callables().types().registerValueConst(v);
    }
    // The parameter side: `N` in `function<T, size_t N> cap(Box<T, N>* b)`. A
    // FUNCTION's value param lives only in valueParamScope_, so ordinary type
    // lookup would report "Unknown type 'N'".
    //
    // NOT when the name is also a TYPE param, which is how a STRUCT (or enum)
    // records its value params: they occupy one shared index space, so `N` is in
    // typeParamScope_ as the positional `$i` AND in valueParamScope_. Taking the
    // VALUE_PARAM branch there yields `$vp:i`, and substitution then looks that
    // up in bindings that only carry `$i` -- leaving the argument unresolved, so
    // an NTTP generic nested inside another (`struct<T, size_t N> Outer {
    // Inner<T, N> f; }`) would be a partial `Inner<int, $vp:1>` of size 0, for
    // struct, enum and union fields alike.
    if (current.type == Token::Type::IDENTIFIER
        && typeParamScope_.find(current.lexeme) == typeParamScope_.end()) {
        auto vpIt = valueParamScope_.find(current.lexeme);
        if (vpIt != valueParamScope_.end()) {
            size_t idx = vpIt->second;
            advance();
            return lexer.callables().types().registerValueParam(idx);
        }
        // A named constant, `SIDE` or `blas.SGEMM_MR`: its value, as a literal would be. A
        // name that is also a type stays the type.
        const ParserCheckpoint saved = checkpoint();
        ISymbol module, name = current.lexeme;
        advance();
        if (current.lexeme == sym::DOT && ModuleLoader::hasQualifier(moduleOfQualifier(name))) {
            advance();
            if (current.type == Token::Type::IDENTIFIER) {
                module = moduleOfQualifier(name);
                name = current.lexeme;
                advance();
            }
        }
        int64_t v = 0;
        TypeInfo::ConstPointer t = nullptr;
        const bool isType = module.empty() ? types().resolveIn(name, visibleHere(), nullptr) != nullptr
                                           : types().get(name, module) != nullptr;
        if (!isType && namedConstantHere(module, name, v, t)) {
            if (v < 0) {
                reportError(std::string("Template argument '") + name.c_str() + "' is negative (" +
                            std::to_string(v) + "); a value argument is a count");
                return nullptr;
            }
            return lexer.callables().types().registerValueConst(static_cast<size_t>(v));
        }
        rewind(saved);
    }
    return parseType();
}

Parser::BufferLength Parser::parseBufferLength() {
    // `<N>`, N a compile-time integral expression: `T<256>` is the common form, but the slot
    // also accepts `T<sizeof<U>()>` or `T<8 * 4>`.
    //
    // The slot's TYPE_LT/TYPE_GT bracketing is hand-managed: we
    // step out of type context to parse the expression body (so
    // `*` is multiplication, not POINTER_DECL; parens, etc. work
    // the usual way) and accept either TYPE_GT (when the closer
    // is lexed in type context) or an OP_GT operator token (when
    // lexed in expression context after exiting). minPrecedence
    // is set above RELATIONAL so the closing `>` isn't consumed
    // as a comparison operator inside the expression.
    BufferLength length;
    advance();  // consume opening '<'
    lexer.leaveTypeContext();
    std::unique_ptr<Node> expr = parseExpression(Precedence::RELATIONAL + 1);
    lexer.enterTypeContext();

    if (current.type == Token::Type::TYPE_GT
        || (current.type == Token::Type::OPERATOR && current.lexeme == sym::OP_GT)) {
        advance();
    } else {
        reportError("Expected '>' to close buffer size");
        return length;
    }
    if (!expr) return length;
    // `T<N>` of a value parameter alone is a value-param buffer (bufferOfLength), told before
    // bindNamedConstants renames the parameter.
    if (expr->kind == NodeKind::IDENTIFIER) {
        const auto vp = valueParamScope_.find(expr->identifier.name);
        if (vp != valueParamScope_.end()) {
            length.isValueParam = true;
            length.valueParamIdx = vp->second;
        }
    }
    // A named constant is its value where it is written: `double<SIDE>` is a concrete
    // buffer, and an expression over one crosses a pmod holding no name to resolve.
    bindNamedConstants(expr);
    if (expr && expr->kind == NodeKind::LITERAL && expr->literal.value.c_str()[0] == '-') {
        reportError(std::string("Buffer length is negative (") + expr->literal.value.c_str() + ")");
        return length;
    }
    length.expr = std::move(expr);
    return length;
}

TypeInfo::ConstPointer Parser::bufferOfLength(TypeInfo::ConstPointer elem, BufferLength length) {
    TypeRegistry& types = lexer.callables().types();
    // Eagerly resolve the literal shape so serialization / pmod
    // caching paths see a concrete BUFFER TypeInfo. Anything more
    // complex goes on the TYPE,
    // which keeps a sentinel size of 0 until substitution folds the
    // expression under whatever bindings are in scope.
    if (length.expr->kind == NodeKind::LITERAL)
        return types.registerBuffer(elem, std::stoull(length.expr->literal.value.c_str(), nullptr, 0));
    // `T<N>` where N is a value (non-type) template parameter:
    // a value-param buffer, carrying only the parameter's index --
    // substitution folds it once N binds.
    if (length.isValueParam) return types.registerValueParamBuffer(elem, length.valueParamIdx);
    // ON THE TYPE, and ONLY on the type. The expression is a property of
    // the buffer, so every declaration form that can hold one gets it for
    // free -- a struct FIELD, a parameter, a local -- where a per-
    // declaration carrier reaches only the forms someone remembered to
    // add one to (e.g. a local like `memory.swap<T>`'s `u8<sizeof<T>()>`
    // temp), and a shared slot would leak from one declaration into the
    // next.
    //
    // The type also carries the mark `isIncompleteMemberType` looks for,
    // so an aggregate holding such a field is DEFERRED until the length
    // folds rather than finalized with a zero-length member. The registry
    // owns the expression, which is what lets it cross a `.pmod` (it
    // travels in the TypeEntry trailer; see module_format.h).
    return types.registerBuffer(elem, std::move(length.expr));
}

TypeInfo::ConstPointer Parser::parseType() {
    PROFILE("Parser::parseType");
    if (matchKeyword("auto")) {
        // Mark as "auto" - we'll resolve later
        return nullptr;  // special sentinel
    }

    TypeContextGuard guard(lexer);  // RAII - automatic cleanup on exception
    types().instantiationSite = SourceLocation(current.line, current.column, current.sourceId);

    bool isConst = matchKeyword("const");

    // Optional: allow 'const' to appear after base type (C style)
    // e.g. "int const*" -> we handle both orders
    TypeInfo::ConstPointer base = resolveBaseType();

    // Handle C-style const after type: "int const*"
    if (!isConst && matchKeyword("const")) {
        isConst = true;
    }

    // If base type resolution failed, bail out early.
    //
    // BEFORE the const wrap, not after. `registerConst` dereferences its
    // argument to build the "const <name>" symbol, so wrapping first would turn
    // an unresolved base into a null-deref INSIDE THE COMPILER rather than a
    // diagnostic (a builtin always resolves, so `const int` cannot show it).
    if (!base) return nullptr;

    // Apply const to base type BEFORE postfix modifiers
    // This ensures "const int*" becomes "(const int)*" (pointer to const int)
    // not "const(int*)" (const pointer to int)
    //
    // A TYPE SUFFIX IS SUBSTITUTED FIRST, as if its expansion were what the source said, and
    // the leading const then reads C's way over that: `const int[]` is `const Array<int>` (the
    // read-only array), `const int*[]` is `const Array<int*>`, `const int[]*` a pointer to a
    // `const Array<int>`. Without it a suffix would apply to the already-const base, making
    // `const int[]` `Array<const int>`, a type that can be named and not used. `plain` is
    // the same chain without the leading const, so a suffix can put that const outside it.
    TypeInfo::ConstPointer plain = base;
    const bool leadingConst = isConst;
    if (isConst) {
        base = lexer.callables().types().registerConst(base);
        isConst = false;  // Already applied
    }

    // Postfix operators: *, [], and const
    // Following C semantics: const applies to what's on its LEFT
    // - int* const    -> const pointer to int (const applies to *)
    // - int[] const   -> const array of int (const applies to [])
    // - const int*    -> pointer to const int (const applies to int, handled above)
    while (true) {
        if (match(Token::Type::POINTER_DECL)) {
            base = lexer.callables().types().registerPointer(base);    // TypeRegistry callback handles operators
            plain = lexer.callables().types().registerPointer(plain);
        }
        else if (match(Token::Type::RVALUEREF_DECL)) {
            base = lexer.callables().types().registerRvalueRef(base);  // T&& rvalue reference
            plain = lexer.callables().types().registerRvalueRef(plain);
        }
        // `T[]` is not special here: the array module registers
        // `#typesuffix T [] = Array<T>`, so it flows through the generic
        // suffix path below like `!`/`?`/`$`.
        else if (const auto* tsfx = lexer.callables().types().findTypeSuffix(current.lexeme)) {
            // Registered `#typesuffix T <tok> = <rhs>;`:
            // substitute the binder (TYPE_PARAM[0]) -> the base type just
            // parsed, into the directive's RHS type. E.g. with
            // `#typesuffix T ! = Result<string, T>` in scope, `int!`
            // becomes `Result<string, int>`.
            advance();  // consume the suffix token
            plain = lexer.callables().types().applyTypeSuffix(*tsfx, plain);
            base = leadingConst ? lexer.callables().types().registerConst(plain) : plain;
        }
        else if (matchPunct("[")) {
            // T[N] syntax is not supported -- use T[] and reserve(), or T<N> for fixed-size buffers
            reportError("Sized array T[N] is not supported. Use T[] with reserve(), or T<N> for fixed-size buffers");
            return nullptr;
        }
        else if (current.type == Token::Type::TYPE_LT) {
            // A RUN of lengths is one shape, outermost first, as in C and as it is indexed:
            // `double<3><5> m` is 3 rows of 5, `m[2][4]` its last element. So the lengths are
            // read first and applied from the last. Anything between two of them (`*`, `[]`,
            // `const`) ends the run. A `T<3>` whose T is itself a buffer needs no reversing:
            // it is 3 of T.
            std::vector<BufferLength> lengths;
            while (current.type == Token::Type::TYPE_LT) {
                BufferLength length = parseBufferLength();
                if (!length.expr) return nullptr;
                lengths.push_back(std::move(length));
            }
            if (lengths.size() > 1)
                TYPES_LOG(lengths.size() << " lengths, outermost first, end at " << previous.line << ":" << previous.column
                          << ", element '" << base->name.c_str() << "'");
            for (auto it = lengths.rbegin(); it != lengths.rend(); ++it) {
                base = bufferOfLength(base, std::move(*it));
                // The same buffer around the chain without the leading const.
                plain = lexer.callables().types().rebuffer(base, plain);
            }
        }
        else if (matchKeyword("const")) {
            // Postfix const: applies to the type built so far
            // e.g., "int[] const" -> const(int[])
            base = lexer.callables().types().registerConst(base);
            plain = lexer.callables().types().registerConst(plain);
        }
        else {
            break;
        }
    }

    // TypeContextGuard destructor automatically calls leaveTypeContext()
    return base;
}

// The literal becomes `previous`, as a lexer-emitted one does on advance(): an operator
// after it is then read in infix position. Left as the open delimiter (`/`, `[`, `{`),
// it put the next operator in prefix position, so `s =~ /a/ && b` failed to parse.
std::unique_ptr<Node> Parser::takeNoPrefixSigil(const Token& openTok, char open, char close, bool nestable) {
    Token sig = lexer.scanNoPrefixSigilBody(open, close, nestable, openTok.line, openTok.column);
    auto e = lowerSigilLiteral(sig);
    current = sig;
    advance();  // re-sync: current = the token after the literal
    return e;
}

std::unique_ptr<Node> Parser::lowerSigilLiteral(const Token& tok) {
    // Build `#graft <handler>(body_lit, suffix_lit)`. The type-checker
    // resolves the call at comptime, expects a `Syntax`-typed result, and
    // splices the arena AST it references into `graftDirective.resolvedExpr`.
    // Shared by the lexer-emitted SIGIL_LITERAL path (prefixed sigils, e.g.
    // `re/.../ `) and the parser-driven no-prefix nud-position path (e.g.
    // bare `/.../ ` regex).
    const auto* reg = lexer.callables().findLiteral(
        tok.lexeme, tok.sigilOpen, tok.sigilClose);
    if (!reg) {
        // The lexer emits a bare backtick literal whether or not its handler is
        // registered (it may sit in a skipped #if branch, which is never lowered).
        if (tok.lexeme.empty() && tok.sigilOpen == '`') {
            reportError("backtick interpolation used but no `#literal \\`\\`` handler is "
                        "registered (the string module is not loaded)");
            return makeErrorAt(tok);
        }
        // Every other sigil literal is emitted (lexer) or lowered (the parser's
        // no-prefix path) only after findLiteral found its registration.
        reportError("internal: sigil literal has no registered handler");
        return makeErrorAt(tok);
    }

    auto bodyLit   = Node::makeStringLiteral(tok.sigilBody);
    auto suffixLit = Node::makeStringLiteral(tok.sigilSuffix);
    setLoc(bodyLit,   tok);
    setLoc(suffixLit, tok);

    auto callee = Node::makeIdentifier(reg->handlerName);
    setLoc(callee, tok);

    std::vector<std::unique_ptr<Node>> args;
    args.push_back(std::move(bodyLit));
    args.push_back(std::move(suffixLit));
    auto call = Node::makeCall(std::move(callee), std::move(args));
    setLoc(call, tok);

    auto e = Node::makeGraftDirective(std::move(call));
    setLoc(e, tok);
    return e;
}

std::unique_ptr<Node> Parser::parseBracketLiteral() {
    // Precondition: `current` is '[' (unconsumed) and `lexer.pos` sits at the
    // body start (just after '['). Both are load-bearing — the speculative
    // buffer parse advances from here, and on failure the fallback handler scan
    // reads the bracket body straight from `pos` after we rewind.
    //
    // `[a, b, c]` is the primitive BUFFER literal (`T<N>`), not a direct
    // `Array<T>`; when the context wants an `Array<T>` the converting ctor
    // `Array<T>(T<N>)` lifts it. Anything that isn't a buffer (a separator
    // that's neither ',' nor ']', e.g. a comprehension's `for`) is handed to
    // the no-prefix `[` #literal handler -- the compiler knows nothing about
    // comprehensions.
    Token openTok = current;
    const ParserCheckpoint saved = checkpoint();   // pos == body start
    auto diagMark = diag.mark();      // discard a failed trial's diagnostics

    advance();  // consume '['

    // Empty `[ ]` — an empty buffer is meaningless and a comprehension needs a
    // generator. Keep the targeted advice rather than routing to the handler
    // (whose "no 'for'" message would be less helpful here).
    if (current.type == Token::Type::RSQUARE) {
        advance();  // consume ']'
        reportError("Empty '[]' is not a valid literal. For an empty array, "
                    "declare `Array<T> x;` (zero-initialized); for an empty "
                    "buffer there is no such thing (a buffer has a fixed size).");
        return makeErrorAt(openTok);
    }

    // Speculative buffer parse. `isBuffer` stays true only while every element
    // separator is ',' / ']'; the first foreign separator (a comprehension's
    // `for`, etc.) flips it and we route to the handler. The decision is purely
    // structural -- no `for` peek.
    std::vector<std::unique_ptr<Node>> elements;
    bool isBuffer = true;
    elements.push_back(parseExpression(0));
    while (true) {
        if (current.type == Token::Type::RSQUARE) { advance(); break; }
        if (current.type == Token::Type::COMMA) {
            advance();
            if (current.type == Token::Type::RSQUARE) { advance(); break; }  // trailing comma
            elements.push_back(parseExpression(0));
            continue;
        }
        isBuffer = false;
        break;
    }

    if (isBuffer) {
        // Structured as a buffer. Any errors parsing the elements are real
        // buffer-element errors — surface them rather than masking them behind
        // the handler.
        if (diag.numErrors() != diagMark.errs) return makeErrorAt(openTok);
        auto node = Node::makeBufferLiteral(std::move(elements), nullptr);
        setLoc(node, openTok);
        return node;
    }

    // Not a buffer: rewind everything the trial touched and route the raw
    // bracket body to the no-prefix `[` handler.
    diag.rewind(diagMark);
    rewind(saved);  // pos == body start again

    const auto* master = CallableRegistry::findMasterSigil('[');
    if (master && lexer.callables().findLiteral(ISymbol(), '[', ']')) {
        return takeNoPrefixSigil(openTok, '[', ']', master->nestable);
    }

    // No `[` handler registered (e.g. std not imported): the foreign separator
    // is a genuine buffer-literal syntax error.
    advance();  // consume '[' so error recovery makes progress
    reportError("Expected ',' or ']' in buffer literal");
    return makeErrorAt(openTok);
}

// Desugar try_get(enumVar.VariantName, &target) into:
// {
//     auto __try_get_enum_N = enumObj;  // evaluate once (avoids double side-effects)
//     bool __try_get_result_N = __enum_tag_check(__try_get_enum_N, variantName);
//     if (__try_get_result_N)
//         target = __try_get_enum_N.VariantName;
//     __try_get_result_N
// }
std::unique_ptr<Node> Parser::desugarTryGet(std::unique_ptr<Node> call) {
    auto& args = call->call.args;

    // Validate: exactly 2 arguments
    if (args.size() != 2) {
        reportError("try_get requires exactly 2 arguments: try_get(enumVar.VariantName, &target)");
        return nullptr;
    }

    // First arg must be member access (enumVar.VariantName)
    if (args[0]->kind != NodeKind::MEMBER_ACCESS) {
        reportError("try_get first argument must be enum member access (e.g., enumVar.VariantName)");
        return nullptr;
    }

    // Second arg must be address-of (&target)
    if (args[1]->kind != NodeKind::UNARY || args[1]->unary.lexeme != sym::OP_AMPERSAND) {
        reportError("try_get second argument must be address-of expression (e.g., &target)");
        return nullptr;
    }

    // Extract components
    auto& memberAccess = args[0]->memberAccess;
    auto enumObj = memberAccess.object->clone();  // enumVar (may have side effects like resume())
    ISymbol variantName = memberAccess.member;      // VariantName
    auto target = args[1]->unary.operand->clone(); // target (without &)

    // Generate unique names (must be interned for symbol table lookup)
    static thread_local int tryGetCounter = 0;   // per-thread: concurrent module front-ends
    int id = tryGetCounter++;
    std::string enumTempName = "__try_get_enum_" + std::to_string(id);
    std::string resultTempName = "__try_get_result_" + std::to_string(id);
    ISymbol enumName = ISymbol::intern(enumTempName.c_str(), enumTempName.size());
    ISymbol resultName = ISymbol::intern(resultTempName.c_str(), resultTempName.size());

    // Build block expression
    auto blockExpr = Node::makeBlockExpr({});

    // Build: auto __try_get_enum_N = enumObj;
    // This ensures the enum expression (which may have side effects) is evaluated exactly once.
    {
        auto enumDecl = Node::makeVarDecl(
            nullptr,  // auto type (nullptr sentinel)
            enumName,
            false,
            std::move(enumObj)
        );
        blockExpr->blockExpr.statements.push_back(std::move(enumDecl));
    }

    // Build: bool __try_get_result_N = __enum_tag_check(__try_get_enum_N, variantName);
    {
        std::vector<std::unique_ptr<Node>> checkArgs;
        checkArgs.push_back(Node::makeIdentifier(enumName));
        checkArgs.push_back(Node::makeStringLiteral(variantName));
        auto checkCall = Node::makeCall(
            Node::makeIdentifier(ISYM("__enum_tag_check")),
            std::move(checkArgs)
        );
        auto resultDecl = Node::makeVarDecl(
            lexer.callables().types().builtins().t_bool,
            resultName,
            false,
            std::move(checkCall)
        );
        blockExpr->blockExpr.statements.push_back(std::move(resultDecl));
    }

    // Build: if (__try_get_result_N) target = __try_get_enum_N.VariantName;
    {
        auto condition = Node::makeIdentifier(resultName);
        // Assignment: target = __try_get_enum_N.VariantName
        auto payloadAccess = Node::makeMemberAccess(Node::makeIdentifier(enumName), variantName);
        auto assignment = Node::makeBinary(ISYM("="), target->clone(), std::move(payloadAccess));
        auto assignStmt = Node::makeExprStmt(std::move(assignment));
        auto ifStmt = Node::makeIfStmt(std::move(condition), std::move(assignStmt), nullptr);
        blockExpr->blockExpr.statements.push_back(std::move(ifStmt));
    }

    // Build: __try_get_result_N (final expression)
    {
        blockExpr->blockExpr.statements.push_back(
            Node::makeExprStmt(Node::makeIdentifier(resultName))
        );
    }

    return blockExpr;
}

std::unique_ptr<Node> Parser::parseStructLiteral(ISymbol typeName, ISymbol module,
                                                 TypeInfo::ConstPointer type) {
    Token startTok = current;
    if (!expectPunct("{")) return makeErrorAt(startTok);

    std::vector<std::unique_ptr<Node>> fieldValues;

    // Allow empty struct: TypeName{}
    if (matchPunct("}")) {
        return Node::makeStructLiteral(typeName, std::move(fieldValues), type, module);
    }

    // Parse comma-separated field values
    do {
        auto expr = parseExpression(0);
        fieldValues.push_back(std::move(expr));
    } while (matchPunct(","));

    if (!expectPunct("}")) return makeErrorAt(startTok);

    return Node::makeStructLiteral(typeName, std::move(fieldValues), type, module);
}

std::unique_ptr<Node> Parser::parseBraceExpr() {
    // Entered with current == '{' (UNCONSUMED); lexer.pos at the body start.
    //
    // Block-expr-FIRST dispatch, the exact mirror of parseBracketLiteral's
    // buffer-first scheme. The compiler primitive for `{` is the *block
    // expression*; we parse that, and ONLY if it fails to parse do we rewind
    // and route the raw brace body to the no-prefix `{` #literal handler (the
    // umap/omap map-literal lowering). The parser bakes in NO knowledge of `:` /
    // maps — a body that is not a valid block (e.g. `1: 10`) is the only
    // signal, exactly as `[`'s dispatch knows nothing about `for`. `{x}` is a
    // block returning x; `{}` is an empty block.
    Token openTok = current;
    const ParserCheckpoint saved = checkpoint();   // pos == body start (just after '{')
    auto diagMark = diag.mark();

    advance();  // consume '{'
    // Capture the first body token before parseBlockExprBody mutates the
    // cursor. If the body opens with an unambiguously statement-context
    // keyword (`auto`, `if`, `while`, `for`, …), it cannot possibly be a
    // map / set literal — surface the block-expr errors directly instead
    // of falling through to the `{` handler whose diagnostics ("Expected
    // expression, got: auto") obscure the real failure.
    Token firstBodyTok = current;
    auto isStmtOnlyKeyword = [](const Token& t) {
        if (t.type != Token::Type::KEYWORD) return false;
        ISymbol kw = t.lexeme;
        return kw == sym::KW_AUTO || kw == sym::KW_IF || kw == sym::KW_UNLESS
            || kw == sym::KW_WHILE || kw == sym::KW_UNTIL || kw == sym::KW_DO
            || kw == sym::KW_FOR || kw == sym::KW_SWITCH || kw == sym::KW_WITH
            || kw == sym::KW_RETURN || kw == sym::KW_BREAK || kw == sym::KW_CONTINUE
            || kw == sym::KW_FALLTHROUGH;
    };

    auto block = parseBlockExprBody();
    if (diag.numErrors() == diagMark.errs) {
        return block;  // parsed cleanly as a block expression
    }

    // The body is not a valid block. If it opened with a statement-only
    // keyword, the user clearly meant a block; preserve those diagnostics.
    if (isStmtOnlyKeyword(firstBodyTok)) return block;

    // Otherwise: if a `{` handler is registered, rewind everything the
    // trial touched and route the raw body to it; otherwise the block-expr
    // errors are the real diagnostic — surface the partial block.
    const auto* mapReg = lexer.callables().findLiteral(ISymbol(), '{', '}');
    if (!mapReg) return block;

    diag.rewind(diagMark);
    rewind(saved);  // current == '{', pos == body start
    const auto* master = CallableRegistry::findMasterSigil('{');
    return takeNoPrefixSigil(openTok, '{', '}', master->nestable);
}

std::unique_ptr<Node> Parser::parsePostfix(std::unique_ptr<Node> left) {
    while (true) {
        // Function call: foo(arg1, arg2)
        if (matchPunct("(")) {
            Token callTok = previous;
            int callLine = callTok.line;
            int callCol = callTok.column;
            std::vector<std::unique_ptr<Node>> args;
            if (!parseCallArgs(args)) return makeErrorAt(callTok);
            auto call = Node::makeCall(std::move(left), std::move(args));
            setLoc(call, callLine, callCol);

            // Check for enum try_get pattern and desugar it
            // Enum: try_get(enumVar.VariantName, &target) - 2 args, first is MEMBER_ACCESS
            // HashMap: try_get(map, key, &outValue) - 3 args, passes through
            if (call->call.callee->kind == NodeKind::IDENTIFIER &&
                call->call.callee->identifier.name == ISYM("try_get") &&
                call->call.args.size() == 2 &&
                call->call.args[0]->kind == NodeKind::MEMBER_ACCESS &&
                call->call.args[1]->kind == NodeKind::UNARY &&
                call->call.args[1]->unary.lexeme == sym::OP_AMPERSAND) {
                left = desugarTryGet(std::move(call));
            } else {
                left = std::move(call);
            }
            continue;
        }

        // Array/struct indexing: arr[i] or matrix[row, col]
        if (matchPunct("[")) {
            Token openSqTok = previous;
            int indexLine = openSqTok.line;
            int indexCol = openSqTok.column;
            std::vector<std::unique_ptr<Node>> indices;
            do {
                indices.push_back(parseExpression(0));
            } while (matchPunct(","));
            if (!expectPunct("]")) return makeErrorAt(openSqTok);
            auto indexExpr = Node::makeIndex(std::move(left), std::move(indices));
            setLoc(indexExpr, indexLine, indexCol);
            left = std::move(indexExpr);
            continue;
        }

        // Suffix ++ / -- (including pointer variants @++, @--)
        if (current.type == Token::Type::INCREMENT || current.type == Token::Type::DECREMENT ||
            current.type == Token::Type::POINTER_INC_SUFFIX || current.type == Token::Type::POINTER_DEC_SUFFIX) {
            if (!left->isLValue()) {
                Token badTok = current;
                reportError("Suffix ++/-- requires lvalue");
                return makeErrorAt(badTok);
            }
            Token op = current;
            advance();
            auto suffixExpr = Node::makeSuffixIncDec(op.lexeme, std::move(left));
            setLoc(suffixExpr, op);
            left = std::move(suffixExpr);
            continue;
        }

        // User-defined postfix operators (e.g., #inline operator !)
        if (current.type == Token::Type::OPERATOR &&
            lexer.callables().isValidFixity(current.lexeme, Fixity::POSTFIX)) {
            Token op = current;
            advance();
            auto unaryExpr = Node::makeUnary(op.lexeme, std::move(left));
            // WRITTEN AFTER ITS OPERAND, and the tree has to say so: the node is
            // otherwise identical to the prefix form, and `!` means different
            // things on the two sides.
            unaryExpr->unary.postfix = true;
            setLoc(unaryExpr, op);
            left = std::move(unaryExpr);
            continue;
        }

        // `x .+ y`: a dot followed by an operator is the unit-qualified operator, which
        // the expression loop parses -- not a member access.
        if (current.type == Token::Type::DOT) {
            Token qOp;
            OperatorQualifier qualifier;
            int qTokens = 0;
            if (peekQualifiedOperator(qOp, qualifier, qTokens)) return left;
        }

        // Member access expression
        if (match(Token::Type::DOT)) {
            Token dotTok = previous;
            int dotLine = dotTok.line;
            int dotCol = dotTok.column;

            // `obj.$ident` / `obj.#ident` at member-RHS position inside a
            // quote body — splice carrier parallel to VAR_DECL.nameExpr.
            // The parsed MEMBER_ACCESS holds member=SPLICE_NAME and a
            // memberExpr SPLICE_EXPR that fillHolesInPlace resolves to
            // the real ISymbol at __syn_instantiate time.
            bool badSplice = false;
            if (auto memberSplice = parseNameSplice("member-name position", badSplice)) {
                auto memberExpr = Node::makeMemberAccess(std::move(left), sym::SPLICE_NAME);
                memberExpr->memberAccess.memberExpr = std::move(memberSplice);
                setLoc(memberExpr, dotLine, dotCol);
                left = std::move(memberExpr);
                continue;
            }
            if (badSplice) return makeErrorAt(previous);   // the `$`

            if (current.type != Token::Type::IDENTIFIER) {
                reportError("Expected member name after '.'");
                return makeErrorAt(dotTok);
            }

            ISymbol member = current.lexeme;
            advance();

            auto memberExpr = Node::makeMemberAccess(std::move(left), std::move(member));
            setLoc(memberExpr, dotLine, dotCol);
            left = std::move(memberExpr);
            continue;
        }

        break;
    }
    return left;
}

std::unique_ptr<Node> Parser::parseLambdaLiteral() {
    // Pre-commit: null return signals "not a lambda literal — caller try
    // something else". Once we've matched "lambda" we must return a real
    // node (or ERROR_NODE).
    Token lambdaTok = current;   // the `lambda` keyword's source position
    if (!matchKeyword("lambda")) {
        return nullptr;
    }

    // Hygiene -- lambda introduces a fresh scope spanning its
    // params + body (the body's parseBlock pushes a nested scope inside).
    HygieneScopeGuard lambdaScope(*this);
    std::vector<ISymbol> paramNames;
    TypeInfo::Signature paramFields = parseTypes(&paramNames);
    auto body = parseBlock();  // never null (may be ERROR_NODE)
    auto lambdaType = lexer.callables().types().registerLambda(paramFields);
    auto node = Node::makeLambda(paramNames, lambdaType, std::move(body));
    // Stamp the node with the `lambda` keyword position. Besides diagnostics,
    // IRGen derives the lambda's synthesized function name from its enclosing
    // function + this position (see genLambda), so an unset (0,0) location would
    // collide sibling lambdas in one function to the same name -> miscompile.
    setLoc(node, lambdaTok);
    return node;
}

std::unique_ptr<Node> Parser::parseClosureLiteral() {
    // Pre-commit null: "not a closure literal". Post-commit always non-null.
    Token closureTok = current;   // the `closure` keyword's source position
    if (!matchKeyword("closure")) {
        return nullptr;
    }

    // Hygiene -- closure introduces a fresh scope spanning its
    // params + body. Captures are recorded by the type-checker; the
    // captured names retain their original scope sets (they were
    // introduced in an outer scope before the closure expression).
    HygieneScopeGuard closureScope(*this);
    std::vector<ISymbol> paramNames;
    TypeInfo::Signature paramFields = parseTypes(&paramNames);
    auto body = parseBlock();  // never null (may be ERROR_NODE)
    auto closureType = lexer.callables().types().registerClosure(paramFields, moduleName_);
    // Note: captures will be filled in by the type checker after capture analysis
    auto node = Node::makeClosure(paramNames, closureType, std::move(body));
    // Stamp the node with the `closure` keyword position, for the same reason the lambda
    // literal above does and with the same consequence if it is missing: IRGen derives the
    // closure's synthesized function name from its enclosing function + this position (see
    // genClosure), so an unset (0,0) location collides every sibling closure in one function
    // to a single name, and the second onward silently reuses the first's body.
    setLoc(node, closureTok);
    return node;
}

std::unique_ptr<Node> Parser::parseCoroutineLiteral() {
    // Syntax: coroutine(params) -> YieldType { body }
    // Must start with "coroutine" keyword followed by "("
    // Pre-commit null: "not a coroutine literal". Post-commit always non-null.
    if (current.type != Token::Type::KEYWORD || current.lexeme != sym::KW_COROUTINE) {
        return nullptr;
    }

    // Peek ahead to distinguish between:
    // - coroutine(params) -> T { }  -- inline literal
    // - coroutine name(params) -> T { }  -- function declaration (handled elsewhere)
    // If next token is '(', it's a literal; if identifier, it's a function decl
    const ParserCheckpoint saved = checkpoint();
    Token savedToken = current;
    advance();  // consume "coroutine" to peek at next token
    bool isLiteral = (current.type == Token::Type::LPAREN);
    if (!isLiteral) {
        // Not a literal - restore and let statement parser handle it
        rewind(saved);
        return nullptr;
    }
    // Committed. From here every error path returns makeErrorAt(savedToken).
    // It's a literal - current now points at '(' which parseTypes will consume

    // Hygiene -- coroutine literal introduces a fresh scope.
    HygieneScopeGuard coroScope(*this);
    std::vector<ISymbol> paramNames;
    TypeInfo::Signature params = parseTypes(&paramNames);

    // The return type in params[0] is the yield type
    auto yieldType = params.empty() ? nullptr : params[0];
    if (!yieldType || yieldType == lexer.callables().types().builtins().t_void) {
        reportError("Coroutine literal must declare yield type with '-> Type'");
        return makeErrorAt(savedToken);
    }
    // A literal evaluates straight to a coroutine handle: nothing ever calls it, so a
    // parameter could never receive a value. Its inputs are captures.
    if (!paramNames.empty()) {
        reportError("A coroutine literal takes no parameters; capture the values it needs, "
                    "or declare a named coroutine (`coroutine name(params) -> T { ... }`)");
        return makeErrorAt(savedToken);
    }

    // Check for optional 'receives MessageType' clause
    TypeInfo::ConstPointer messageType = nullptr;
    if (matchKeyword("receives")) {
        messageType = parseType();
        if (!messageType) {
            reportError("Expected message type after 'receives' in coroutine literal");
            return makeErrorAt(savedToken);
        }
    }

    auto body = parseBlock();  // never null (may be ERROR_NODE)

    // Create coroutine<YieldType> or coroutine<YieldType, MessageType> type for the result
    auto coroType = lexer.callables().types().registerCoroutine(yieldType, messageType);

    // Note: captures will be filled in by the type checker after capture analysis
    auto coroNode =
        Node::makeCoroutineLiteral(paramNames, coroType, yieldType, messageType, std::move(body));
    // Stamp the node with the `coroutine` keyword position, for the same reason the lambda and
    // closure literals above do: IRGen derives the coroutine's synthesized function name from
    // its enclosing function + this position (see genCoroutineLiteral), and an unset (0,0)
    // location would collide every sibling coroutine in one function to a single name.
    setLoc(coroNode, savedToken);
    return coroNode;
}

std::unique_ptr<Node> Parser::wrapInBlock(std::unique_ptr<Node> expr) {
    // If already a block expression, return as-is
    if (expr->kind == NodeKind::BLOCK_EXPR) {
        return expr;
    }
    // Otherwise, wrap in a block
    auto block = Node::makeBlockExpr({});
    block->blockExpr.statements.push_back(Node::makeExprStmt(std::move(expr)));
    return block;
}

std::unique_ptr<Node> Parser::parseParenExpr() {
    if (!matchPunct("(")) return nullptr;
    auto expr = parseExpression(0);
    if (!expectPunct(")")) return nullptr;
    return expr;
}

std::unique_ptr<Node> Parser::parseIfExpr() {
    // Syntax: if (condition) { thenBranch } else { elseBranch }
    // or:    if (condition) { thenBranch } else if (...) ...
    // Pre-commit null: "not an if expression". Post-commit always non-null.
    if (!matchKeyword("if")) {
        return nullptr;
    }

    Token tok = previous;

    auto condition = parseParenExpr();
    if (!condition) return makeErrorAt(tok);

    // Then branch must be a block expression
    auto thenBranch = parseBlockExpr();

    // Else branch is required for if-expressions
    if (!matchKeyword("else")) {
        reportError("if expression requires else branch");
        return makeErrorAt(tok);
    }

    std::unique_ptr<Node> elseBranch;
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_IF) {
        // else if - recursively parse and wrap in a block
        auto nested = parseIfExpr();
        elseBranch = wrapInBlock(std::move(nested));
    } else {
        elseBranch = parseBlockExpr();
    }

    auto expr = Node::makeIfExpr(std::move(condition), std::move(thenBranch), std::move(elseBranch));
    setLoc(expr, tok);
    return expr;
}

std::unique_ptr<Node> Parser::parsePrimary() {
    PROFILE("Parser::parsePrimary");
    // Note: `[]` (empty bracket literal) is intentionally NOT a primary — it
    // falls through to a generic "expected expression" error. Zero-init covers
    // the empty case: `int[] a;` is an empty array. The
    // compiler does not special-case `[]`.

    // A module-qualified PREFIX operator: `mod.-x`, `.-x`. Only an operator with a prefix
    // form; `mod.` before anything else is the ordinary member / qualified-name path.
    {
        Token qOp;
        OperatorQualifier qualifier;
        int qTokens = 0;
        if (peekQualifiedOperator(qOp, qualifier, qTokens) &&
            lexer.callables().isValidFixity(qOp.lexeme, Fixity::PREFIX)) {
            for (int i = 0; i < qTokens; ++i) advance();
            auto operand = parseExpression(getPrecedence(lexer.callables(), qOp, true));
            auto expr = Node::makeUnary(qOp.lexeme, std::move(operand));
            expr->unary.qualifier = qualifier;
            setLoc(expr, qOp);
            return expr;
        }
    }

    // Inside `with obj { ... }`, `.field` is `obj.field`. Tried before the script-local
    // qualifier below, which a `with` body therefore cannot use.
    if (current.type == Token::Type::DOT && !withObjects.empty()) {
        Token dotTok = current;
        advance();  // consume '.'
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected field name after '.'");
            return makeErrorAt(dotTok);
        }
        auto expr = Node::makeMemberAccess(withObjects.back()->clone(), current.lexeme);
        setLoc(expr, dotTok);
        advance();
        return parsePostfix(std::move(expr));  // allow chaining: .x.y.z
    }

    // `.name` — script-local qualifier at expression position: the current unit's own
    // function/global `name` (NO_MODULE), the escape hatch when a bare `name` would be
    // ambiguous (local vs import). Peer of `module.name`; distinct from member access
    // `expr.field`, which always has a left operand — this is a LEADING dot. Only `.IDENT`
    // is this form; a leading `.` before anything else falls through to the normal error.
    if (current.type == Token::Type::DOT) {
        const ParserCheckpoint sv = checkpoint();
        Token dotTok = current;
        advance();  // consume '.'
        if (current.type == Token::Type::IDENTIFIER) {
            ISymbol nm = current.lexeme;
            advance();
            auto id = tryParseGenericFnCall(dotTok, nm);   // `.name<T>`
            if (!id) id = Node::makeIdentifier(nm);
            // Inside a MODULE, `.name` is that module's own `name`, so stamp the
            // module and let the ordinary qualified-resolution path handle it --
            // the TypeChecker has no notion of "the unit being compiled" to
            // consult otherwise. `localScoped` stays FALSE here on purpose: it
            // means NO_MODULE, and its filter (`skip any overload with a
            // module`) would reject the module's own functions.
            //
            // For a script `moduleName_` is empty, which is exactly NO_MODULE,
            // so the original localScoped path is kept for that case.
            if (moduleName_.empty()) {
                id->identifier.localScoped = true;
            } else {
                id->identifier.module = moduleName_;
            }
            setLoc(id, dotTok);
            return parsePostfix(std::move(id));  // apply (args) / [idx] / .member
        }
        rewind(sv);  // not `.IDENT` — fall through to the normal error
    }

    if (current.type == Token::Type::LSQUARE) {
        // Buffer-first dispatch: try the primitive buffer literal `[a, b, c]`;
        // on a non-buffer separator (e.g. `for`) route the body to the
        // no-prefix `[` #literal handler. The `[` is NOT consumed yet — both
        // the trial and the handler scan need `lexer.pos` at the body start.
        return parseBracketLiteral();
    }

    // No-prefix sigil in nud (operand) position, OPERATOR camp. These
    // delimiters are also binary operators, so a nud-position occurrence can't
    // be the operator: if a no-prefix #literal is registered for the delimiter
    // it's the sigil (e.g. bare `/.../ ` regex). Camp membership is a fixed
    // compiler fact, so the list is hard-coded; we just verify `current`
    // against it. Led-position operators are handled by the precedence loop and
    // are unaffected. (`[` and `<` are also operator-camp but have their own
    // literal forms above; `(` is excluded from the master sigil table.) The
    // lexer already consumed the delimiter into `current`, leaving `pos` at the
    // body start.
    if (current.isOperator()) {
        static const struct { char open; char close; bool nestable; } kOperatorCampSigils[] = {
            { '/', '/', false },
        };
        const char* lx = current.lexeme.c_str();
        for (const auto& os : kOperatorCampSigils) {
            if (lx && lx[0] == os.open && lx[1] == '\0' &&
                lexer.callables().findLiteral(ISymbol(), os.open, os.close)) {
                return takeNoPrefixSigil(current, os.open, os.close, os.nestable);
            }
        }
    }

    // PREFIX ++ / -- (including pointer variants ++@, --@)
    if (current.type == Token::Type::INCREMENT || current.type == Token::Type::DECREMENT ||
        current.type == Token::Type::POINTER_INC_PREFIX || current.type == Token::Type::POINTER_DEC_PREFIX) {
        Token op = current;
        advance();
        auto operand = parsePrimary();  // high precedence
        auto expr = Node::makePrefixIncDec(op.lexeme, std::move(operand));
        setLoc(expr, op);
        return expr;
    }

    // --- Unary operators ---
    if (current.isOperator()) {
        if (lexer.callables().isValidFixity(current.lexeme, Fixity::PREFIX)) {
            Token op = current;
            advance();
            auto operand = parseExpression(getPrecedence(lexer.callables(), op, true));
            auto expr = Node::makeUnary(op.lexeme, std::move(operand));
            setLoc(expr, op);
            return expr;
        }
    }

    // `quote { ... }` -- macro kernel template literal. Recognised
    // at expression position before generic identifier handling, but ONLY
    // when followed by '{' — otherwise treat as a plain identifier (so
    // existing code that happens to use `quote` as a variable name keeps
    // working). Save/restore the lexer to make the lookahead non-committal.
    if (current.type == Token::Type::IDENTIFIER && current.lexeme == ISYM("quote")) {
        Token quoteTok = current;
        const ParserCheckpoint saved = checkpoint();
        advance();  // tentatively consume "quote"
        if (current.lexeme == ISYM("{")) {
            // Block-expression body so the trailing expression is the
            // template's value (matches the natural reading of
            // `quote { 42 }` — a quote whose value is the expression 42).
            // Bumping quoteDepth_ for the body parse is what makes `$x` /
            // `$@xs` legal inside (parsePrimary checks the depth before
            // accepting either token).
            quoteDepth_++;
            auto body = parseBlockExpr();
            quoteDepth_--;
            auto e = Node::makeQuoteExpr(std::move(body));
            setLoc(e, quoteTok);
            return parsePostfix(std::move(e));
        }
        // Not a quote literal — rewind and fall through to identifier path.
        rewind(saved);
    }

    // `$expr` / `$@expr` splice placeholders — only legal inside a quote body.
    if (current.type == Token::Type::DOLLAR || current.type == Token::Type::DOLLAR_AT) {
        Token spliceTok = current;
        bool isList = (current.type == Token::Type::DOLLAR_AT);
        if (quoteDepth_ == 0) {
            reportError(isList
                ? "`$@` splice prefix only valid inside a `quote { … }` body"
                : "`$` splice prefix only valid inside a `quote { … }` body");
            advance();
            return makeErrorAt(spliceTok);
        }
        advance();  // consume $ or $@
        // The operand is an identifier or a parenthesised expression, and nothing after it:
        // `$x * 10` is `($x) * 10`, and `$f($a)` is a call of the spliced `$f` with the spliced
        // `$a`. Through parsePrimary an identifier took its postfix call too, so `$f($a)` became
        // `$(f($a))`: f called in the handler, with `$a` outside any quote.
        std::unique_ptr<Node> operand;
        if (current.type == Token::Type::IDENTIFIER) {
            operand = Node::makeIdentifier(current.lexeme);
            operand->identifier.scopeSet = currentScopeSet();   // hygiene
            setLoc(operand, current);
            advance();
        } else if (matchPunct("(")) {
            operand = parseExpression(0);
            if (!expectPunct(")")) return makeErrorAt(spliceTok);
        } else {
            operand = parsePrimary();
        }
        if (!operand) {
            reportError(isList
                ? "expected expression after `$@`"
                : "expected expression after `$`");
            return makeErrorAt(spliceTok);
        }
        auto node = isList ? Node::makeSpliceListExpr(std::move(operand))
                           : Node::makeSpliceExpr(std::move(operand));
        setLoc(node, spliceTok);
        return parsePostfix(std::move(node));
    }

    if (current.type == Token::Type::IDENTIFIER) return parsePrimaryIdentifier();
    return parsePrimaryLiteralOrKeyword();
}

std::unique_ptr<Node> Parser::parsePrimaryIdentifier() {
    std::unique_ptr<Node> expr = nullptr;
    {
        Token tok = current;
        ISymbol identName = current.lexeme;
        advance();

        // Check for module-qualified type name: module.TypeName
        // Resolves to the unqualified type name and records the module qualifier
        ISymbol moduleQualifier;  // empty = no module
        MACRO_LOG("qualdbg: primary ident='%s' nextIsDot=%d hasQualifier=%d",
                  identName.c_str(), current.lexeme == sym::DOT ? 1 : 0,
                  ModuleLoader::hasQualifier(identName) ? 1 : 0);
        if (auto generic = tryParseQualifiedGenericFn(tok, identName)) return parsePostfix(std::move(generic));
        const ISymbol qualifiedModule = moduleOfQualifier(identName);
        if (current.lexeme == sym::DOT && ModuleLoader::hasQualifier(qualifiedModule)) {
            const ParserCheckpoint saved = checkpoint();
            advance(); // consume '.'
            if (current.type == Token::Type::IDENTIFIER) {
                ISymbol typeName = current.lexeme;
                // Is `typeName` a type (struct/enum) in that module? Ask the TYPE REGISTRY
                // (the fundamental state both legacy and v2 populate), not the loader interface object.
                bool isModuleType = lexer.callables().types().get(typeName, qualifiedModule) != nullptr;
                if (isModuleType) {
                    moduleQualifier = qualifiedModule;
                    identName = typeName;
                    advance(); // consume type name
                } else {
                    // Check for module global: module.GLOBAL_NAME. Module globals aren't type-registry
                    // queryable, so ask THIS compile's own resolved interface of that module (imported
                    // before the parse), never the owning module's.
                    bool isModuleGlobal = false;
                    if (const auto* iface = lexer.context().importedInterface(qualifiedModule)) {
                        for (const auto& gd : iface->globals) {
                            if (gd.name == typeName) { isModuleGlobal = true; break; }
                        }
                    }
                    if (isModuleGlobal) {
                        // Emit identifier with separate module qualifier
                        advance(); // consume global name
                        auto node = Node::makeIdentifier(typeName);
                        node->identifier.module = qualifiedModule;
                        setLoc(node, tok);
                        return parsePostfix(std::move(node));
                    }
                    rewind(saved);
                }
            } else {
                rewind(saved);
            }
        }

        // Check for cast expression: TypeName(expr) or TypeName*(expr)
        // Supports numeric types and pointer casts
        auto maybeType = lexer.callables().types().resolveIn(identName, visibleHere(), nullptr);
        if (!maybeType) {
            // Check type param scope (e.g., T inside function<T>)
            auto tpit = typeParamScope_.find(identName);
            if (tpit != typeParamScope_.end()) maybeType = tpit->second;
        }
        // A SUFFIXED TYPE NAMING A VARIANT: `int!::ok(v)` is `Result<string, int>::ok(v)`,
        // written as the function's return type is.
        if (maybeType) {
            if (auto suffixed = suffixedBeforeScope(maybeType)) {
                advance();   // consume '::'
                auto variant = parseVariantOfType(suffixed, std::string("'") + suffixed->name.c_str() + "'", tok);
                if (variant->kind == NodeKind::ERROR_NODE) return variant;
                return parsePostfix(std::move(variant));
            }
        }
        if (maybeType) {
            // Consume pointer suffixes: int* -> int**, etc.
            auto castType = maybeType;
            while (current.lexeme == sym::OP_STAR) {
                const ParserCheckpoint saved = checkpoint();
                advance(); // consume '*'
                if (current.lexeme == sym::LPAREN) {
                    // This is type*(expr) - pointer cast
                    castType = lexer.callables().types().registerPointer(castType);
                } else {
                    // Not followed by '(' - not a cast, restore
                    rewind(saved);
                    break;
                }
            }
            // `isFunctionPtr()` is here, but it does NOT mean what the other
            // two entries mean. A `function_ptr` holds a funcId into the
            // callable registry, not a machine address, so reinterpreting a
            // pointer as one would turn an address into a nonsense index and
            // fail at run time with "Invalid funcId". `F(addr)` therefore
            // REGISTERS rather than reinterprets: it binds the address to a
            // dispatch slot the compiler reserved for this very site and
            // evaluates to that slot's funcId. The node is still a CAST_EXPR
            // because the syntax and the type rule are a cast's; only the
            // lowering differs, and it lives in IRGen::genCast.
            //
            // Written in practice through a `using` alias, since that is what
            // makes the target a TYPE_IDENT the type parser can reach:
            //   using PFNGLCLEAR = function_ptr(u32) -> void;
            //   PFNGLCLEAR glClear = PFNGLCLEAR(wglGetProcAddress("glClear"));
            // SCOPED_TYPE_ALIAS joins the list because a cast through an alias whose
            // arm is not chosen yet cannot be classified here: `word(x)` inside
            // `bitset<N>`'s own operations has target `bitset<$vp:0>::word`, which
            // becomes u8/u16/u32/u64 only at specialization. The syntax and the type
            // rule are a cast's either way, and substituteType hands IRGen the concrete
            // target before it lowers one.
            //
            // TYPE_PARAM joins for EXACTLY that reason: `T(i)` inside a generic body has a
            // target that becomes concrete only at specialization. `T` already resolves here
            // -- the typeParamScope_ lookup above finds it -- so without this the expression
            // would fall through to the CALL path and report "Undefined variable 'T'", and
            // only when the body is SPECIALIZED.
            //
            // `T()` with no operand is not a cast but T's default value: a constructor call
            // whose type becomes concrete at specialization (checkExprCallConstructor).
            if (castType->kind == TypeInfo::Kind::TYPE_PARAM && current.lexeme == sym::LPAREN) {
                const ParserCheckpoint save = checkpoint();
                advance();   // look past '('
                const bool empty = current.lexeme == sym::RPAREN;
                rewind(save);
                if (empty) return parseConstructorCall(castType, tok);
            }
            if ((lexer.callables().types().isNumeric(castType) || castType->isPointer()
                 || castType->isFunctionPtr()
                 || castType->kind == TypeInfo::Kind::SCOPED_TYPE_ALIAS
                 || castType->kind == TypeInfo::Kind::TYPE_PARAM)
                && current.lexeme == sym::LPAREN) {
                advance(); // consume '('
                auto operand = parseExpression(0);
                if (!expectPunct(")")) return makeErrorAt(tok);
                auto castNode = Node::makeCastExpr(castType, std::move(operand));
                setLoc(castNode, tok);
                return parsePostfix(std::move(castNode));
            }

            // Struct type followed by '(' → explicit constructor call: Type(args...)
            if (castType->kind == TypeInfo::Kind::STRUCT && current.lexeme == sym::LPAREN) {
                return parseConstructorCall(castType, tok);
            }
        }

        expr = tryParseGenericFnCall(tok, identName);
        if (!parseParametricTypeExpr(tok, identName, expr)) return expr;

        if (!expr) {
            // Check for regular enum variant construction: Enum::Variant or Enum::Variant(payload)
            if (!expr && matchPunct("::")) {
                VariantTail vt;
                if (!parseVariantTail(vt, "Expected variant name after '::'")) return makeErrorAt(tok);

                // A SCOPED TYPE ALIAS IN CAST POSITION -- `Plain::word(9)`, where
                // `word` is a `using` inside the struct rather than an enum variant.
                // Emitted as an ordinary CAST_EXPR, so the checker, IRGen and every
                // narrowing rule treat it exactly like `u32(9)`.
                //
                // Needed because a generic's scoped alias is the only way to NAME a
                // type the struct selected for itself (`#if (N <= 8) u8<1> words;`
                // gives the field a width but no name for it), and every use of such
                // a word needs a cast: a shift promotes to size_t and cannot narrow
                // back without one. (Type position -- `B<N>::word w =` -- parses as a
                // type.)
                //
                // Payload REQUIRED: `Plain::word` with no argument is not a cast, and
                // falling through leaves the existing "unknown variant" diagnostic to
                // say so rather than inventing a worse one here.
                TypeInfo::ConstPointer scopeType = moduleQualifier.empty()
                    ? lexer.callables().types().resolveIn(identName, visibleHere(), nullptr)
                    : lexer.callables().types().get(identName, moduleQualifier);
                expr = tryScopedAliasCast(scopeType, vt.name, vt.payload, tok);

                if (!expr) {
                    expr = Node::makeEnumVariantExpr(identName, vt.name,
                                                     std::move(vt.payload), moduleQualifier);
                    expr->enumVariantExpr.emptyConstruct = vt.emptyConstruct;
                    setLoc(expr, tok);
                }
            }
            // Check for struct literal: TypeName{...}
            else if (current.type == Token::Type::LBRACE && withObjectDepth == 0) {
                expr = parseStructLiteral(identName, moduleQualifier, nullptr);
                setLoc(expr, tok);
            }
            else {
                expr = Node::makeIdentifier(identName);
                // Carry the module through. `qa.State(...)` reaches here as the
                // CONSTRUCTOR-CALL form -- neither an enum variant nor a struct
                // literal -- and dropping the qualifier would make it a plain
                // unqualified call to `State`, ambiguous the moment a second
                // imported module exports a same-named type with a same-signature
                // constructor. The qualifier is the only thing that can answer that.
                expr->identifier.module = moduleQualifier;
                expr->identifier.scopeSet = currentScopeSet();   // hygiene
                setLoc(expr, tok);
            }
        }
        return parsePostfix(std::move(expr));
    }
}

// After `Type::`, for a type the parser has already resolved (a specialization `Option<int>`,
// a suffixed `int!`): the variant `name` or `name(payload)`, or the cast through a scoped alias
// of that name (`B<N>::word(1)`, as at the plain `::` site). The node carries the type itself,
// so instantiation substitutes it and the checker never resolves the spelling. `spelled` names
// the type in the refusal when none could be resolved.
// The registered type suffixes after `base` (`int` then `!`), applied, when `::` follows them:
// the suffixes are consumed and the `::` is next. Otherwise nothing is consumed and the result is
// null: the suffix token is an operator there (`x!`).
TypeInfo::ConstPointer Parser::suffixedBeforeScope(TypeInfo::ConstPointer base) {
    auto& types = lexer.callables().types();
    if (!types.findTypeSuffix(current.lexeme)) return nullptr;
    const ParserCheckpoint saved = checkpoint();
    TypeInfo::ConstPointer suffixed = base;
    while (const auto* tsfx = types.findTypeSuffix(current.lexeme)) {
        advance();
        suffixed = types.applyTypeSuffix(*tsfx, suffixed);
    }
    if (current.lexeme == sym::DOUBLE_COLON) return suffixed;
    rewind(saved);
    return nullptr;
}

std::unique_ptr<Node> Parser::parseVariantOfType(TypeInfo::ConstPointer type, const std::string& spelled, const Token& tok) {
    VariantTail vt;
    if (!parseVariantTail(vt, "Expected variant name after '::'")) return makeErrorAt(tok);
    auto expr = tryScopedAliasCast(type, vt.name, vt.payload, tok);
    if (expr) return expr;
    if (!type) {
        reportError(spelled + " cannot be specialized here");
        return makeErrorAt(tok);
    }
    expr = Node::makeEnumVariantExpr(type->name, vt.name, std::move(vt.payload), ISymbol());
    expr->enumVariantExpr.enumType = type;
    expr->enumVariantExpr.emptyConstruct = vt.emptyConstruct;
    setLoc(expr, tok);
    return expr;
}

ISymbol Parser::moduleOfQualifier(ISymbol qualifier) const {
    auto alias = importAliases_.find(qualifier);
    return alias != importAliases_.end() ? alias->second : qualifier;
}

std::unique_ptr<Node> Parser::tryParseQualifiedGenericFn(const Token& tok, ISymbol qualifier) {
    if (current.lexeme != sym::DOT) return nullptr;
    const ISymbol module = moduleOfQualifier(qualifier);
    if (!ModuleLoader::hasQualifier(module)) return nullptr;
    const ParserCheckpoint saved = checkpoint();
    advance();   // consume '.'
    if (current.type == Token::Type::IDENTIFIER) {
        const ISymbol name = current.lexeme;
        const auto generics = lexer.callables().genericsIn(name, visibleHere());
        advance();
        if (std::any_of(generics.begin(), generics.end(),
                        [&](const CallableInfo* g) { return g->module == module; })) {
            if (auto generic = tryParseGenericFnCall(tok, name)) {
                generic->identifier.module = module;
                return generic;
            }
        }
    }
    rewind(saved);
    return nullptr;
}

std::unique_ptr<Node> Parser::tryParseGenericFnCall(const Token& tok, ISymbol identName) {
        std::unique_ptr<Node> expr;
        // Check for generic function specialization: name<Type> or name<T1, T2>
        //
        // An IMPORTED generic function counts too (script-local ones are in
        // `genericFuncNames_`). An exported NO-ARGUMENT generic has nothing to infer T from,
        // so explicit type arguments are its only spelling (`_deque_block_cap<int>()`).
        //
        // A GENERIC TYPE'S NAME IS EXCLUDED: a constructor is a generic function NAMED AFTER
        // ITS TYPE, so `Array` is both, and `Array<u8>(out, produced)` is a CONSTRUCTOR CALL
        // the parametric-type path below handles. Taking the function path for it would
        // report "Ambiguous generic function 'Array'", once per ctor overload.
        //
        // The hazard: `while (at < len(wire))`, where `at` is a local variable and ALSO
        // array's exported generic `at`. The speculative parse below tries to read
        // `len(wire)` as a type argument and fails, and restoring the lexer does not unsay
        // a diagnostic -- `at`, `len`, `find`, `step` and `push` are all ordinary variable
        // names AND exported generics. So every backtracking path calls `diag.rewind`, the
        // same facility the buffer-literal trial uses.
        bool importedGenericFn = false;
        const auto visibleGenerics = lexer.callables().genericsIn(identName, visibleHere());
        if (std::any_of(visibleGenerics.begin(), visibleGenerics.end(),
                        [](const CallableInfo* g) { return g->genericAst != nullptr; })) {
            if (!lexer.callables().types().hasGenericTemplateIn(identName, visibleHere())) {
                // ADMIT ANY IMPORTED GENERIC: `diag.rewind` below discards a failed
                // speculative parse's diagnostics, so a name that is not a generic call
                // backtracks silently and reads as the comparison it is. That is also what
                // lets the REDUNDANT spelling work -- `tt_both<int, int>(3, 4)` on a fully
                // inferrable generic.
                //
                // The residual risk is AMBIGUITY: `a < T > (c)` where T names a type parses
                // as a generic call. It needs the name to be an exported generic AND the
                // operand to parse as a type AND a closing `>`, so a real comparison reaches
                // it only by naming a type on the right, which is not a meaningful
                // comparison.
                importedGenericFn = true;
            }
        }
        if (current.lexeme == sym::OP_LT &&
            (genericFuncNames_.count(identName) || importedGenericFn)) {
            const ParserCheckpoint saved = checkpoint();
            // This parse is SPECULATIVE: `name < x` may still turn out to be a comparison,
            // and every path below that restores the lexer must also discard whatever the
            // attempt reported. Without this, an abandoned interpretation leaves a
            // diagnostic naming a construct the user never wrote (`while (at < len(wire))`
            // reporting "Unknown type 'len'").
            auto diagMark = diag.mark();

            lexer.enterTypeContext();
            advance(); // consume '<'

            std::vector<TypeInfo::ConstPointer> typeArgs;
            std::string why;
            if (tryParseTypeArgs(typeArgs, why)) {
                lexer.leaveTypeContext();
                // If the next token is `{` and the name *also* names a
                // generic type, this is a struct literal (`Array<T>{…}`),
                // not a function specialization. Back up so the parametric-
                // type path below handles it uniformly. The "is also a
                // generic type" check disambiguates pure generic-function
                // names (which can't appear in struct-literal position).
                bool isStructLiteralPivot =
                    (current.type == Token::Type::LBRACE) &&
                    lexer.callables().types().hasGenericTemplateIn(identName, visibleHere());
                if (isStructLiteralPivot) {
                    diag.rewind(diagMark);
                    rewind(saved);
                } else {
                    expr = Node::makeIdentifier(identName);
                    expr->identifier.explicitTypeArgs = std::move(typeArgs);
                    expr->identifier.scopeSet = currentScopeSet();   // hygiene
                    setLoc(expr, tok);
                }
            } else {
                lexer.leaveTypeContext();
                traceRejectedTypeArgs(identName, tok, why, diagMark);
                diag.rewind(diagMark);
                rewind(saved);
                OVERLOAD_LOG("  rewound to '" << current.lexeme.c_str() << "' after '"
                             << previous.lexeme.c_str() << "' (the next operator is "
                             << (isInPrefixPosition() ? "prefix" : "infix") << ")");
            }
        }
        return expr;
}

bool Parser::parseParametricTypeExpr(const Token& tok, ISymbol identName,
                                     std::unique_ptr<Node>& expr) {
        // Check for parametric type: Name<Args>::Variant or Name<Args>{...}
        // Covers ExecutableResult<T>, coroutine<T>, and user-defined generic types
        std::vector<ISymbol> ambiguousTemplates;
        GenericTypeTemplate* genericTmpl =
            lexer.callables().types().findGenericTemplateIn(identName, visibleHere(), &ambiguousTemplates);
        if (!ambiguousTemplates.empty()) {
            reportAmbiguousGeneric(identName, ambiguousTemplates);
            expr = makeErrorAt(tok);
            return false;
        }
        ISymbol genericModule = genericTmpl ? genericTmpl->module : ISymbol();
        std::vector<ISymbol> ambiguousAliases;
        auto* genericAliasExpr =
            lexer.callables().types().findGenericTypeAliasIn(identName, visibleHere(), &ambiguousAliases);
        if (!ambiguousAliases.empty()) {
            reportAmbiguousGeneric(identName, ambiguousAliases);
            expr = makeErrorAt(tok);
            return false;
        }
        bool isParametricType = (identName == ISYM("ExecutableResult") ||
                                 identName == sym::KW_COROUTINE ||
                                 genericTmpl != nullptr ||
                                 genericAliasExpr != nullptr);
        if (current.lexeme == sym::OP_LT && isParametricType) {
            // Save state for potential backtrack
            const ParserCheckpoint saved = checkpoint();

            // Enter type context so < and > are TYPE_LT/TYPE_GT
            lexer.enterTypeContext();
            advance(); // consume '<'
            bool parsed = false;

            // Parse type arguments (supports multi-arg and nested generics)
            std::vector<TypeInfo::ConstPointer> typeArgs;
            std::string why;
            const auto diagMark = diag.mark();
            if (tryParseTypeArgs(typeArgs, why)) {
                lexer.leaveTypeContext();

                // Resolve the specialized type; every use below carries the type itself.
                TypeInfo::ConstPointer specializedType = nullptr;
                if (genericAliasExpr) {
                    // Resolve through generic alias: substitute alias params, then specialize target
                    if (typeArgs.size() == genericAliasExpr->typeParams.size()) {
                        specializedType = lexer.callables().types().specializeGenericAlias(*genericAliasExpr, typeArgs);
                    }
                } else if (genericTmpl) {
                    specializedType = lexer.callables().types().specializeGenericType(identName, genericModule, typeArgs);
                } else if (identName == sym::ID_EXECUTABLE_RESULT && typeArgs.size() == 1) {
                    // Built as type position builds them (parseType), not spelled here.
                    specializedType = lexer.callables().types().registerExecutableResult(typeArgs[0]);
                } else if (identName == sym::KW_COROUTINE && (typeArgs.size() == 1 || typeArgs.size() == 2)) {
                    specializedType = lexer.callables().types().registerCoroutine(
                        typeArgs[0], typeArgs.size() == 2 ? typeArgs[1] : nullptr);
                }

                // `Box<int>!::ok(v)`: suffixes after the arguments apply as in a type, but only
                // when `::` follows them.
                if (specializedType) {
                    if (auto suffixed = suffixedBeforeScope(specializedType)) specializedType = suffixed;
                }
                if (current.lexeme == sym::DOUBLE_COLON) {
                    // Enum variant: Option<int>::Some(payload)
                    advance(); // consume '::'
                    expr = parseVariantOfType(specializedType, std::string("'") + identName.c_str() + "<...>'", tok);
                    if (expr->kind == NodeKind::ERROR_NODE) return false;
                    parsed = true;
                }
                else if (current.lexeme == sym::OP_STAR && specializedType) {
                    // Pointer cast: GenericType<K,V>*(expr)
                    auto castType = specializedType;
                    while (current.lexeme == sym::OP_STAR) {
                        const ParserCheckpoint saved2 = checkpoint();
                        advance(); // consume '*'
                        if (current.lexeme == sym::LPAREN) {
                            castType = lexer.callables().types().registerPointer(castType);
                        } else {
                            rewind(saved2);
                            break;
                        }
                    }
                    if (castType->isPointer() && current.lexeme == sym::LPAREN) {
                        advance(); // consume '('
                        auto operand = parseExpression(0);
                        if (!expectPunct(")")) {
                            expr = makeErrorAt(tok);
                            return false;
                        }
                        expr = Node::makeCastExpr(castType, std::move(operand));
                        setLoc(expr, tok);
                        expr = parsePostfix(std::move(expr));
                        parsed = true;
                    }
                }
                else if (current.lexeme == sym::LPAREN && specializedType &&
                         specializedType->kind == TypeInfo::Kind::STRUCT) {
                    // Explicit constructor call: Array<int>(ptr, len)
                    expr = parseConstructorCall(specializedType, tok);
                    if (expr->kind == NodeKind::ERROR_NODE) return false;
                    parsed = true;
                }
                else if (current.type == Token::Type::LBRACE && withObjectDepth == 0 && specializedType) {
                    // Struct literal: Box<int>{42}
                    expr = parseStructLiteral(specializedType->name, ISymbol(), specializedType);
                    setLoc(expr, tok);
                    parsed = true;
                }
            } else {
                lexer.leaveTypeContext();
                traceRejectedTypeArgs(identName, tok, why, diagMark);
            }

            if (!parsed && !expr) {
                // Not a parametric expression, backtrack and treat as identifier
                rewind(saved);
            }
        }
        return true;
}

// Every primary that is NOT an identifier: literals, `true`/`false`/`null`,
// spawn/self/this/move, block and paren expressions, the directive forms, and
// the final "expected expression" error.
//
// Kept out of parsePrimary because a function's frame is the UNION of every
// branch's locals, paid on every level of expression nesting while parsePrimary
// is live across parsePostfix's recursion into call arguments. These branches are
// NOT on that path, so here their locals are off it entirely.
//
// This sets `expr` and finishes through parsePostfix; the paths that return
// directly do their own.
std::unique_ptr<Node> Parser::tryParseLiteral() {
    std::unique_ptr<Node> expr = nullptr;
    if (current.type == Token::Type::CHAR_LITERAL) {
        Token tok = current;
        std::string raw = current.lexeme.c_str();
        if (raw.size() >= 2 && raw.front() == '\'' && raw.back() == '\'') {
            raw = raw.substr(1, raw.size() - 2);
        }
        expr = Node::makeCharLiteral(ISymbol::intern(raw));
        setLoc(expr, tok);
        advance();
    }
    else if (current.type == Token::Type::STRING_LITERAL) {
        Token tok = current;
        // Lexer returns string content without quotes
        ISymbol text = current.lexeme;
        advance();

        // Adjacent string literals concatenate, as in C: `"ab" "cd"` is the
        // single literal `"abcd"`. Purely lexical -- it happens before any value
        // exists, so there is no runtime concat, no allocation, and the result is
        // one rodata entry indistinguishable from having written it as one piece.
        //
        // This is what lets a long literal be broken across source lines without
        // either a very long line or a runtime `concat`. Note the inherited C
        // footgun: a missing comma in a list (`["a", "b" "c"]`) silently yields
        // two elements rather than three.
        //
        // Only plain literals join -- a backtick
        // interpolation is a SIGIL_LITERAL that lowers to a block expression
        // producing a `string`, not a `char*`, so it never merges with one.
        if (current.type == Token::Type::STRING_LITERAL) {
            Strng merged(text.c_str(), text.size());
            while (current.type == Token::Type::STRING_LITERAL) {
                merged.append(current.lexeme.c_str(), current.lexeme.size());
                advance();
            }
            text = ISymbol::intern(merged.c_str(), merged.size());
        }

        expr = Node::makeStringLiteral(text);
        setLoc(expr, tok);
    }
    else if (current.type == Token::Type::SIGIL_LITERAL) {
        // A lexer-emitted sigil literal: either prefixed (e.g. `re/.../ `) or
        // an uncontended no-prefix form the lexer drives directly (bare
        // backtick interpolation `` `...` ``). Lower it and advance past the
        // token. The no-prefix nud-position form whose delimiter is also an
        // operator (bare `/.../ ` regex) is handled near the buffer-literal
        // checks above and shares lowerSigilLiteral().
        expr = lowerSigilLiteral(current);
        advance();
    }
    else if (current.type == Token::Type::INT_LITERAL ||
        current.type == Token::Type::FLOAT_LITERAL ||
        current.type == Token::Type::DOUBLE_LITERAL) {
        Token tok = current;
        // C-aligned magnitude typing: a literal gets the first type from
        // {int, i64, u64} that can represent its value (C's {int, long,
        // long long} decimal rule). Typing every literal `int` would truncate
        // >32-bit values wherever the int-canonicalization runs -- e.g.
        // `g == 1099511627776` compared against the low 32 bits. Literals
        // stay size-polymorphic on top of this: the checker still adapts
        // them to any integral expected type they FIT.
        const ISymbol text = Lexer::intLiteralText(current.lexeme);   // 0b... as hex
        TypeInfo::ConstPointer typeInfo =
            lexer.callables().types().numericLiteralType(text.c_str());
        if (!typeInfo) {
            reportError("integer literal is too large for any integer type");
            typeInfo = lexer.callables().types().builtins().t_u64;   // recover; the diagnostic already fired
        }
        expr = Node::makeLiteral(text, typeInfo);
        setLoc(expr, tok);
        advance();
    }
    else if (matchKeyword("true")) {
        expr = Node::makeLiteral(sym::KW_TRUE, lexer.callables().types().builtins().t_bool);
        setLoc(expr, previous);
    }
    else if (matchKeyword("false")) {
        expr = Node::makeLiteral(sym::KW_FALSE, lexer.callables().types().builtins().t_bool);
        setLoc(expr, previous);
    }
    else if (matchKeyword("null")) {
        expr = Node::makeNullLiteral(nullptr);
        setLoc(expr, previous);
    }
    return expr;
}

std::unique_ptr<Node> Parser::parsePrimaryLiteralOrKeyword() {
    std::unique_ptr<Node> expr = tryParseLiteral();
    if (expr) {
        // a literal
    }
    // Actor expressions: spawn, receive, self
    else if (matchKeyword("spawn")) {
        Token tok = previous;
        // Optional `spawn<N>(...)` — N is the actor's fiber stack size in KB.
        // Mirrors the T<N> buffer-type syntax: integer literal between
        // `<` and `>`. Range-checked in the type checker.
        int32_t stackKB = 0;
        bool isLt = (current.type == Token::Type::OPERATOR && current.lexeme == sym::OP_LT) ||
                    current.type == Token::Type::TYPE_LT;
        if (isLt) {
            advance();  // consume '<'
            if (current.type != Token::Type::INT_LITERAL) {
                reportError("Expected integer literal in spawn<N>");
                return makeErrorAt(tok);
            }
            stackKB = static_cast<int32_t>(std::stoi(current.lexeme.c_str()));
            advance();  // consume integer
            bool isGt = (current.type == Token::Type::OPERATOR && current.lexeme == sym::OP_GT) ||
                        current.type == Token::Type::TYPE_GT;
            if (!isGt) {
                reportError("Expected '>' after spawn stack size");
                return makeErrorAt(tok);
            }
            advance();  // consume '>'
        }
        if (!expectPunct("(")) return makeErrorAt(tok);
        auto actorExpr = parseExpression(0);
        std::vector<std::unique_ptr<Node>> args;
        while (matchPunct(",")) {
            args.push_back(parseExpression(0));
        }
        if (!expectPunct(")")) return makeErrorAt(tok);
        expr = Node::makeSpawnExpr(std::move(actorExpr), std::move(args), stackKB);
        setLoc(expr, tok);
    }
    else if (matchKeyword("self")) {
        Token tok = previous;
        if (!expectPunct("(")) return makeErrorAt(tok);
        if (!expectPunct(")")) return makeErrorAt(tok);
        expr = Node::makeSelfExpr();
        setLoc(expr, tok);
    }
    else if (matchKeyword("this")) {
        // Implicit receiver in destructor bodies. The parser synthesizes the
        // first param name as `sym::KW_THIS`, so `this` resolves the same way
        // any other identifier-bound parameter does (field access, auto-deref,
        // etc.). Reserved keyword: cannot be shadowed by a user variable.
        Token tok = previous;
        expr = Node::makeIdentifier(sym::KW_THIS);
        setLoc(expr, tok);
    }
    else if (matchKeyword("move")) {
        Token tok = previous;
        if (!expectPunct("(")) return makeErrorAt(tok);
        auto value = parseExpression(0);
        if (!expectPunct(")")) return makeErrorAt(tok);
        expr = Node::makeMoveExpr(std::move(value));
        setLoc(expr, tok);
    }
    else if (current.type == Token::Type::LBRACE) {
        // Map literal `{k:v, ...}` (no-prefix `{` #literal handler) or block
        // expression `{stmts...}`. parseBraceExpr is entered with `{` UNCONSUMED
        // (current == '{', lexer at the body start) so the handler path can scan
        // the raw body; it consumes the `{` itself.
        Token tok = current;
        expr = parseBraceExpr();
        setLoc(expr, tok);
    }
    else if (matchPunct("(")) {
        Token parenTok = previous;
        expr = parseExpression(0);
        if (!expectPunct(")")) return makeErrorAt(parenTok);
    }
    // Comptime `#if` EXPRESSION (value position). MUST precede parseIfExpr: its
    // matchKeyword("if") also matches the `#if` directive token (same interned
    // lexeme), so it would otherwise mis-parse `#if` as a runtime if-expression.
    // Statement/declaration `#if` is routed to parseComptimeIf upstream, so this
    // only fires in true expression position.
    else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("if")) {
        return parseComptimeIfExpr();
    }
    else if (auto ifExpr = parseIfExpr()) {
        return ifExpr;
    }
    else if (auto lambda = parseLambdaLiteral()) {
        expr = std::move(lambda);
    }
    else if (auto closure = parseClosureLiteral()) {
        expr = std::move(closure);
    }
    else if (auto coroLit = parseCoroutineLiteral()) {
        expr = std::move(coroLit);
    }
    // Directives: #return_type::Variant(args) — enum variant with caller's return type
    else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("return_type")) {
        Token tok = current;
        advance();  // consume "return_type"

        // Must be followed by :: for enum variant construction
        if (!matchPunct("::")) {
            reportError("#return_type must be followed by ::Variant or ::Variant(payload)");
            return makeErrorAt(tok);
        }
        VariantTail vt;
        if (!parseVariantTail(vt, "Expected variant name after #return_type::")) return makeErrorAt(tok);

        // Use __caller_return_type as the enum name — IRGen resolves it at expansion time
        expr = Node::makeEnumVariantExpr(ISYM("__caller_return_type"), vt.name, std::move(vt.payload), ISymbol());
        expr->enumVariantExpr.emptyConstruct = vt.emptyConstruct;
        setLoc(expr, tok);
    }
    // Directives: #run { ... }
    else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("run")) {
        Token tok = current;
        advance();  // consume "run"
        auto body = parseBlock();
        expr = Node::makeRunExpr(std::move(body));
        setLoc(expr, tok);
    }
    // Directives: #defined(NAME) — comptime-define presence check inside an #if
    // condition. Lowers to a CALL whose callee is the distinguished identifier
    // "#defined" (the leading '#' keeps it separate from a user function named
    // `defined`); ComptimeCondEval recognizes that callee as the presence test.
    else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("defined")) {
        Token tok = current;
        advance();  // consume "defined"
        if (!expectPunct("(")) return makeErrorAt(tok);
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("#defined expects a define name: #defined(NAME)");
            return makeErrorAt(tok);
        }
        auto arg = Node::makeIdentifier(current.lexeme);
        setLoc(arg, current);
        advance();  // consume NAME
        if (!expectPunct(")")) return makeErrorAt(tok);
        auto callee = Node::makeIdentifier(ISYM("#defined"));
        setLoc(callee, tok);
        std::vector<std::unique_ptr<Node>> args;
        args.push_back(std::move(arg));
        expr = Node::makeCall(std::move(callee), std::move(args));
        setLoc(expr, tok);
    }
    // `#graft <comptime-Syntax-expr>` -- macro kernel structural splice.
    // The operand must be a comptime expression of type Syntax; the type checker
    // evaluates it, pulls the AST out of the SyntaxArena, and stores the typed
    // result in graftDirective.resolvedExpr.
    else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("graft")) {
        Token tok = current;
        advance();  // consume "graft"
        auto operand = parseExpression(0);
        if (!operand) {
            reportError("#graft: expected expression of type Syntax");
            return makeErrorAt(tok);
        }
        expr = Node::makeGraftDirective(std::move(operand));
        setLoc(expr, tok);
    }
    // `#<ident>` inside a quote body — string-splice sigil. The lexer
    // packs `#ident` as a single DIRECTIVE token; here it falls through
    // past the known expression-position directives (return_type, run,
    // graft) into the string-splice path. The fill type is determined
    // at parse time by grammatical position: at expression position
    // (this path), the splice gets SpliceMode::ParseExpr — apply-time
    // re-enters the parser on the fill string.
    else if (current.type == Token::Type::DIRECTIVE && quoteDepth_ > 0) {
        Token hashTok = current;
        auto innerIdent = Node::makeIdentifier(current.lexeme);
        setLoc(innerIdent, hashTok);
        auto splice = Node::makeSpliceExpr(std::move(innerIdent));
        splice->spliceExpr.mode = SpliceMode::ParseExpr;
        setLoc(splice, hashTok);
        advance();  // consume the directive token
        return parsePostfix(std::move(splice));
    }
    // Type keywords as expressions (for compile-time if: `if (T == int)`)
    // Only when NOT followed by '(' (which would be a cast) or identifier (which would be a var decl)
    else if (current.type == Token::Type::KEYWORD) {
        auto maybeType = lexer.callables().types().resolveIn(current.lexeme, visibleHere(), nullptr);
        if (maybeType && current.lexeme != sym::KW_FUNCTION) {
            // Peek ahead: if followed by '(' it's a cast, if followed by identifier it's a var decl
            // In both cases, this isn't a type-as-expression
            Token tok = current;
            advance();
            if (current.lexeme != sym::LPAREN && current.type != Token::Type::IDENTIFIER) {
                expr = Node::makeIdentifier(tok.lexeme);
                setLoc(expr, tok);
            } else {
                reportError(std::string("Expected expression, got type keyword: ") + tok.lexeme.c_str());
                return makeErrorAt(tok);
            }
        } else {
            Token bad = current;
            reportError(std::string("Expected expression, got: ") + current.lexeme.c_str());
            // MUST advance past the offending token — callers that loop on
            // parsePrimary (parseComptimeBody, block body, etc.) rely on the
            // parser making forward progress even on error, else we spin
            // forever and exhaust memory.
            if (current.type != Token::Type::END_OF_FILE) advance();
            return makeErrorAt(bad);
        }
    }
    else {
        Token bad = current;
        reportError(std::string("Expected expression, got: ") + current.lexeme.c_str());
        // MUST advance to make forward progress (see comment above).
        if (current.type != Token::Type::END_OF_FILE) advance();
        return makeErrorAt(bad);
    }

    // NOW: handle postfix operators � calls, indexing, suffix ++/--
    return parsePostfix(std::move(expr));
}

std::unique_ptr<Node> Parser::makeErrorAt(const Token& tok) {
    auto n = Node::makeError();
    setLoc(n, tok);
    return n;
}

// After the `<` of `function<...>` / `destructor<...>` / `operator<...>`: type params `T`
// (positional TYPE_PARAMs in typeParamScope_) and value params `size_t N` (valueParamScope_, in
// their OWN index space, counted in valueParamCount) through the `>`. Type context is left
// BEFORE the `>` is consumed, so what follows lexes in normal context: an operator lexeme
// (`<<`, `<`, `<=`) would otherwise tokenize as a type bracket and fail the lexeme scan; a
// function's name or a destructor's type name lexes the same either way. False on error, with
// the type context left and both scopes cleared.
bool Parser::parseCallableGenericParams(const char* kind, std::vector<ISymbol>& typeParams,
                                        size_t& valueParamCount) {
    lexer.enterTypeContext();
    auto fail = [&](const std::string& msg) {
        reportError(msg + " in " + kind + "<...>");
        lexer.leaveTypeContext();
        typeParamScope_.clear();
        valueParamScope_.clear();
        return false;
    };
    do {
        if (current.lexeme == sym::TYPE_SIZE_T) {
            advance();  // consume 'size_t'
            if (current.type != Token::Type::IDENTIFIER) return fail("Expected value-parameter name after 'size_t'");
            valueParamScope_[current.lexeme] = valueParamCount++;
            advance();
            continue;
        }
        if (current.type != Token::Type::IDENTIFIER) return fail("Expected type parameter name or 'size_t <name>'");
        ISymbol paramName = current.lexeme;
        typeParams.push_back(paramName);
        typeParamScope_[paramName] = lexer.callables().types().getTypeParam(typeParams.size() - 1);
        advance();
    } while (matchPunct(","));
    if (current.type != Token::Type::TYPE_GT) return fail("Expected '>' after type parameters");
    lexer.leaveTypeContext();
    advance();  // consume '>' (TYPE_GT)
    return true;
}

// A marker a `function` or `operator` may carry: `#inline`, `#noinline`, `#nodiscard`.
bool Parser::isDeclMarker(const Token& t) {
    return t.type == Token::Type::DIRECTIVE &&
           (t.lexeme == ISYM("inline") || t.lexeme == ISYM("noinline") || t.lexeme == ISYM("nodiscard"));
}

// At the first of one or more markers (`#nodiscard #noinline`, in any order): the markers, then
// `function ...` or `operator ...`, parsed into `decl` (null when its own parse failed) and
// marked. False, reported as `<prefix>#marker: ...`, when neither keyword follows or `#inline`
// and `#noinline` are both given.
bool Parser::parseMarkedDecl(const char* prefix, std::unique_ptr<Node>& decl) {
    bool isInline = false;
    bool noInline = false;
    bool noDiscard = false;
    ISymbol last = current.lexeme;
    while (isDeclMarker(current)) {
        last = current.lexeme;
        if (last == ISYM("inline")) isInline = true;
        else if (last == ISYM("noinline")) noInline = true;
        else noDiscard = true;
        advance();  // consume the marker
    }
    if (isInline && noInline) {
        reportError(std::string(prefix) + "#inline and #noinline together: a function is one or the other");
        return false;
    }
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_FUNCTION) {
        advance();  // consume "function"
        decl = parseFunctionDecl();
    } else if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_OPERATOR) {
        advance();  // consume "operator"
        decl = parseOperatorDecl();
    } else {
        reportError(std::string(prefix) + "#" + last.c_str() + ": expected 'function' or 'operator'");
        return false;
    }
    if (decl) {
        decl->functionDecl.isInline = isInline;
        decl->functionDecl.noInline = noInline;
        decl->functionDecl.noDiscard = noDiscard;
    }
    return true;
}

bool Parser::parseVariantTail(VariantTail& out, const char* nameError) {
    if (current.type != Token::Type::IDENTIFIER) {
        reportError(nameError);
        return false;
    }
    out.name = current.lexeme;
    advance();
    if (matchPunct("(")) {
        if (current.lexeme == sym::RPAREN) {
            out.emptyConstruct = true;
        } else {
            out.payload = parseExpression(0);
        }
        if (!expectPunct(")")) return false;
    }
    return true;
}

// SPECULATIVE `A, B, ...>` after an expression-position `<`: true iff every argument parsed as
// a type and a `>` closed the list. False means `<` was a comparison; the caller restores the
// lexer and rewinds the diagnostics, so a throw from a type that does not parse is that answer.
bool Parser::tryParseTypeArgs(std::vector<TypeInfo::ConstPointer>& typeArgs, std::string& why) {
    try {
        do {
            const std::string at = current.lexeme.c_str();
            auto argType = parseTypeArgument();
            if (!argType) {
                why = "argument " + std::to_string(typeArgs.size() + 1) + " ('" + at + "') is not a type or a value";
                return false;
            }
            typeArgs.push_back(argType);
        } while (matchPunct(","));
    } catch (const std::exception& e) {
        why = "argument " + std::to_string(typeArgs.size() + 1) + ": " + e.what();
        return false;
    }
    if (match(Token::Type::TYPE_GT)) return true;
    why = std::string("no closing '>' (got '") + current.lexeme.c_str() + "')";
    return false;
}

// A speculative `name<...>` read as a comparison after all: say why, and what the rewound
// diagnostics said, under --flag overload-debug. Without it `total<SIDE>(10)` failed only
// as "Undefined variable 'total'", naming neither the argument nor the reason.
void Parser::traceRejectedTypeArgs(ISymbol name, const Token& tok, const std::string& why,
                                   const DiagnosticEngine::Mark& mark) {
    if (!kOverloadDebug) return;
    std::string discarded;
    const auto& all = diag.all();
    for (size_t i = mark.diags; i < all.size(); ++i)
        discarded += std::string(" | ") + all[i].message.c_str();
    OVERLOAD_LOG("'" << name.c_str() << "<...>' at " << tok.line << ":" << tok.column
                 << " is not a template argument list (" << why << "), read as a comparison"
                 << discarded);
}

// After a call's `(`: comma-separated arguments through the `)`. False on a missing `)`.
bool Parser::parseCallArgs(std::vector<std::unique_ptr<Node>>& args) {
    if (matchPunct(")")) return true;
    do {
        args.push_back(parseExpression(0));
    } while (matchPunct(","));
    return expectPunct(")");
}

// `Type(args...)` with `current` at the `(`: a CALL targeting the type's base name (the
// constructor is `function T(args...) -> T`, looked up by that name), then its postfix.
// isConstructorCall + constructedType tell downstream to resolve it via findConstructor.
std::unique_ptr<Node> Parser::parseConstructorCall(TypeInfo::ConstPointer type, const Token& tok) {
    advance(); // consume '('
    std::vector<std::unique_ptr<Node>> args;
    if (!parseCallArgs(args)) return makeErrorAt(tok);
    auto callee = Node::makeIdentifier(CallableRegistry::extractBaseTypeName(type));
    setLoc(callee, tok);
    auto callNode = Node::makeCall(std::move(callee), std::move(args));
    callNode->call.isConstructorCall = true;
    callNode->call.constructedType = type;
    setLoc(callNode, tok);
    return parsePostfix(std::move(callNode));
}

// After `return` (toCaller false) or `#return` (true), whose token is `tok`: the optional value
// and the `;`. The statement, located at `tok`, or an ERROR_NODE there.
std::unique_ptr<Node> Parser::parseReturnTail(const Token& tok, bool toCaller) {
    std::unique_ptr<Node> expr;
    if (!matchPunct(";")) {
        expr = parseExpression(0);
        if (!expectPunct(";")) return makeErrorAt(tok);
    }
    auto node = toCaller ? Node::makeCallerReturnStmt(std::move(expr)) : Node::makeReturnStmt(std::move(expr));
    setLoc(node, tok);
    return node;
}

std::unique_ptr<Node> Parser::parseExpression(int minPrecedence) {
    PROFILE("Parser::parseExpression");

    // RECURSION GUARD, twin of the one in TypeChecker::checkExpr. Nested
    // constructs -- `f(f(f(...)))`, deep parenthesisation -- recurse
    // parseExpression -> parsePrimary -> parsePostfix -> parseExpression, one
    // cycle per level, and can exhaust the stack with no diagnostic. The
    // parser needs its OWN limiter, separate from the type checker's, because
    // it runs first.
    //
    // A left-deep chain `a+b+c+...` does NOT recurse here -- precedence
    // climbing consumes it in the loop below.
    //
    // Measured in bytes remaining, not depth: see phorm_stack_headroom.
    // Once tripped it stays tripped: a parse that ran out of stack cannot
    // succeed, and re-descending on every recovery attempt would make this
    // quadratic (see stackExhausted_). Report once, then fail fast.
    constexpr size_t kParseStackReserveBytes = 256u * 1024u;
    if (stackExhausted_ ||
        phorm_stack_headroom() < kParseStackReserveBytes) [[unlikely]] {
        if (!stackExhausted_) {
            stackExhausted_ = true;
            reportError("expression nesting too deep -- the compiler ran out of "
                        "stack parsing this expression; simplify it or split it "
                        "into statements");
            // FATAL for the whole file, so drain to EOF here rather than
            // dribbling out one token per call. Progress is mandatory -- an
            // ERROR_NODE with no token consumed leaves the caller's loop
            // spinning forever -- but consuming ONE token per call is merely
            // quadratic instead: every stacked caller keeps looping over the
            // remaining tokens (30.8 s at 2,000 levels). Draining makes every
            // surviving loop hit EOF immediately.
            while (current.type != Token::Type::END_OF_FILE) advance();
        }
        // parseExpression NEVER returns nullptr (invariant below), so hand back
        // the located ERROR_NODE that every other failure path uses.
        return makeErrorAt(current);
    }

    // Invariant: parseExpression NEVER returns nullptr. Callers store the
    // result directly as an AST child, and downstream passes (typecheck,
    // irgen, serializers) walk it without null-checking. Any internal
    // failure path substitutes an ERROR_NODE carrying the source position
    // — the parse error was already reported by the deepest rule that
    // failed.
    auto left = parsePrimary();

    while (true) {
        // Stop at boundaries
        if (current.type == Token::Type::SEMICOLON ||
            current.type == Token::Type::RPAREN ||
            current.type == Token::Type::RBRACE ||
            current.type == Token::Type::RSQUARE ||
            current.type == Token::Type::COMMA ||
            current.type == Token::Type::END_OF_FILE) {
            break;
        }

        // Special case: assignment operators (=, +=, -=, *=, /=, %=, &=, |=, ^=, <<=, >>=, =@, +=@, -=@)
        if (sym::isAssignmentOp(current.lexeme)) {
            Token opTok = current;
            ISymbol assignOp = current.lexeme;
            int prec = lexer.callables().getPrecedence(assignOp, Fixity::INFIX);
            if (prec < 0 || minPrecedence > prec) break;
            advance();
            auto right = parseExpression(prec);
            auto assignExpr = Node::makeBinary(assignOp, std::move(left), std::move(right));
            setLoc(assignExpr, opTok);
            left = std::move(assignExpr);
            continue;
        }

        // Special case: ternary operator ? :
        // Desugars to if-expression: cond ? a : b  becomes  if (cond) { a } else { b }
        if (current.lexeme == sym::OP_QUESTION) {
            int prec = lexer.callables().getPrecedence(current.lexeme, Fixity::INFIX);
            if (prec < 0 || prec < minPrecedence) break;

            Token opTok = current;
            advance();  // consume ?

            // Parse the "then" expression - full precedence (any expression)
            auto thenExpr = parseExpression(0);

            // Expect colon separator
            if (!expectPunct(":")) return makeErrorAt(opTok);

            // Parse the "else" expression - right-associative (same precedence)
            auto elseExpr = parseExpression(prec);

            // Desugar to if-expression with wrapped blocks
            auto ifExpr = Node::makeIfExpr(
                std::move(left),
                wrapInBlock(std::move(thenExpr)),
                wrapInBlock(std::move(elseExpr))
            );
            setLoc(ifExpr, opTok);
            left = std::move(ifExpr);
            continue;
        }

        // A module-qualified operator after an operand: `x mod.+ y`, `x .+ y`, `r mod.!`.
        // Unambiguous here: an identifier or a `.` followed by an operator cannot
        // otherwise continue a complete operand.
        {
            Token qOp;
            OperatorQualifier qualifier;
            int qTokens = 0;
            if (peekQualifiedOperator(qOp, qualifier, qTokens)) {
                const bool infix = sym::isAssignmentOp(qOp.lexeme) ||
                                   lexer.callables().isValidFixity(qOp.lexeme, Fixity::INFIX);
                if (!infix && !lexer.callables().isValidFixity(qOp.lexeme, Fixity::POSTFIX)) {
                    reportError(std::string("operator '") + qOp.lexeme.c_str() +
                                "' cannot follow an operand");
                    return makeErrorAt(qOp);
                }
                const Fixity fixity = infix ? Fixity::INFIX : Fixity::POSTFIX;
                int prec = lexer.callables().getPrecedence(qOp.lexeme, fixity);
                if (prec < 0 || prec < minPrecedence) break;
                for (int i = 0; i < qTokens; ++i) advance();
                if (!infix) {
                    auto unaryExpr = Node::makeUnary(qOp.lexeme, std::move(left));
                    unaryExpr->unary.postfix = true;
                    unaryExpr->unary.qualifier = qualifier;
                    setLoc(unaryExpr, qOp);
                    left = std::move(unaryExpr);
                    continue;
                }
                Assoc assoc = lexer.callables().getAssociativity(qOp.lexeme);
                auto right = parseExpression((assoc == Assoc::LEFT) ? prec + 1 : prec);
                auto binaryExpr = Node::makeBinary(qOp.lexeme, std::move(left), std::move(right));
                binaryExpr->binary.qualifier = qualifier;
                setLoc(binaryExpr, qOp);
                left = std::move(binaryExpr);
                continue;
            }
        }

        // All other operators � single token type
        if (current.type != Token::Type::OPERATOR) {
            break;
        }

        ISymbol opLexeme = current.lexeme;

        // Decide unary vs binary based on syntactic position
        bool isPrefix = isInPrefixPosition();
        Fixity fixity = isPrefix ? Fixity::PREFIX : Fixity::INFIX;

        int prec = lexer.callables().getPrecedence(opLexeme, fixity);
        if (prec < 0 || prec < minPrecedence) {
            break;
        }

        advance();  // consume operator

        if (isPrefix) {
            // Unary operator
            auto operand = parseExpression(prec);
            auto unaryExpr = Node::makeUnary(opLexeme, std::move(operand));
            setLoc(unaryExpr, previous);
            left = std::move(unaryExpr);
        }
        else {
            // Binary operator
            Assoc assoc = lexer.callables().getAssociativity(opLexeme);
            int nextPrec = (assoc == Assoc::LEFT) ? prec + 1 : prec;

            auto right = parseExpression(nextPrec);
            auto binaryExpr = Node::makeBinary(opLexeme, std::move(left), std::move(right));
            setLoc(binaryExpr, previous);
            left = std::move(binaryExpr);
        }
    }

    return left;
}

std::unique_ptr<Node> Parser::parseVarDecl(TypeInfo::ConstPointer preType, const ISymbol* preName, bool constAuto) {
    // Use pre-parsed type/name if provided, otherwise parse them
    // If preName is provided, the type and name are already parsed (preType can be nullptr for auto)
    // If preName is NOT provided, parse both type and name from scratch
    Token startTok = current;
    TypeInfo::ConstPointer type = preName ? preType : parseType();

    ISymbol name;
    if (preName) {
        name = *preName;
    } else {
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected identifier after type");
            return makeErrorAt(startTok);
        }
        name = current.lexeme;
        advance();
    }

    // One declarator's initializer and node, for the first name and each one after a comma.
    auto declarator = [&](ISymbol declName, const Token& at) -> std::unique_ptr<Node> {
        std::unique_ptr<Node> init = nullptr;
        bool noInit = false;
        if (current.lexeme == sym::OP_ASSIGN) {
            advance();  // consume '='
            // Contextual `= noinit` — opt out of zero-init for a scratch buffer.
            // Recognised only here (initializer position), so `noinit` is not a
            // reserved word elsewhere. `T x = noinit;` leaves init null; the
            // following expectPunct(";") rejects any `noinit <op> ...` misuse.
            if (current.type == Token::Type::IDENTIFIER &&
                current.lexeme == sym::KW_NOINIT) {
                advance();  // consume 'noinit'
                noInit = true;
            } else {
                init = parseExpression(0);
            }
        }
        else if (type && type->isConst()) {
            reportError("const variables must be initialized");
            return nullptr;
        }
        rejectBuiltinTypeName(declName, at, "variable");
        auto vd = Node::makeVarDecl(type, std::move(declName), type ? type->isConst() : constAuto, std::move(init));
        vd->varDecl.noInit = noInit;
        vd->varDecl.scopeSet = currentScopeSet();   // hygiene
        setLoc(vd, at);
        return vd;
    };

    auto vd = declarator(name, startTok);
    if (!vd) return makeErrorAt(startTok);
    // `int a = 1, b = 2;`: the names after the first are their own declarations of the same type,
    // in order. One node comes back; the rest wait in pendingSiblingDecls_ for the statement list
    // that takes this one (appendStatement), so each is declared in the same scope, in sequence.
    std::vector<std::unique_ptr<Node>> siblings;
    Token firstSiblingTok = current;
    while (matchPunct(",")) {
        const Token nameTok = current;
        if (siblings.empty()) firstSiblingTok = nameTok;
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected a variable name after ',' in a declaration");
            return makeErrorAt(startTok);
        }
        const ISymbol siblingName = current.lexeme;
        advance();
        auto sibling = declarator(siblingName, nameTok);
        if (!sibling) return makeErrorAt(startTok);
        siblings.push_back(std::move(sibling));
    }
    if (!expectPunct(";")) return makeErrorAt(startTok);
    if (!siblings.empty()) pendingSiblingDecls_ = {vd.get(), std::move(siblings), firstSiblingTok};
    return vd;
}

void Parser::appendStatement(std::vector<std::unique_ptr<Node>>& list, std::unique_ptr<Node> stmt) {
    const Node* taken = stmt.get();
    list.push_back(std::move(stmt));
    if (pendingSiblingDecls_.decls.empty()) return;
    if (pendingSiblingDecls_.first != taken) {
        // The declaration was the whole body of an if/loop, which has no list to put its
        // siblings in: they would land in the enclosing block, past the body's scope.
        refuseSiblings("a declaration of several names must be a statement of a block, not the "
                       "body of an if or a loop by itself: put it in braces");
        return;
    }
    for (auto& d : pendingSiblingDecls_.decls) list.push_back(std::move(d));
    pendingSiblingDecls_ = {};
}

void Parser::refuseSiblings(const char* message) {
    if (pendingSiblingDecls_.decls.empty()) return;
    reportErrorAt(pendingSiblingDecls_.at, message);
    pendingSiblingDecls_ = {};
}

// Macro kernel name-position splice. Dispatch from
// parseStatementBody after a type has been parsed: handle either an
// IDENT name (normal VAR_DECL) or `$ident` (quote-body splice). Returns
// nullptr when neither shape applies so the caller can fall through to
// expression parsing (e.g. `Point{0,0}` struct literal at statement
// position, parsed as an EXPR_STMT).
std::unique_ptr<Node> Parser::parseVarDeclAfterType(TypeInfo::ConstPointer type) {
    if (current.type == Token::Type::IDENTIFIER) {
        ISymbol name = current.lexeme;
        advance();
        return parseVarDecl(type, &name, false);
    }
    // `$name`, or `#name` -- the IdentName string splice, whose fill must be a `char*`
    // (or string-as-char*) whose value becomes the var's identifier at apply-time.
    bool badSplice = false;
    if (auto nameSplice = parseNameSplice("variable name position", badSplice))
        return parseVarDeclNamedBy(type, std::move(nameSplice));
    if (badSplice) return makeErrorAt(previous);   // the `$`
    return nullptr;
}

// A var decl whose name is a splice: parsed under the SPLICE_NAME placeholder, the splice
// attached as its nameExpr for apply-time to fill.
std::unique_ptr<Node> Parser::parseVarDeclNamedBy(TypeInfo::ConstPointer type, std::unique_ptr<Node> nameSplice) {
    ISymbol placeholder = sym::SPLICE_NAME;
    auto vd = parseVarDecl(type, &placeholder, false);
    if (vd && vd->kind == NodeKind::VAR_DECL) {
        vd->varDecl.nameExpr = std::move(nameSplice);
    }
    return vd;
}

// Is the parser sitting on `module.Type name` -- a module-qualified type
// introducing a declaration? Peeks and restores, reporting nothing: it is asked
// speculatively at top level, where the alternative reading (`module.func(...)`)
// is a perfectly good statement and must not collect a diagnostic on the way
// past. Uses the same test as the type parser's own qualified branch: the type
// must exist IN that module, so `fs.something_else` is not mistaken for one.
bool Parser::isModuleQualifiedTypeAhead() {
    if (current.type != Token::Type::IDENTIFIER) return false;
    const ISymbol moduleName = moduleOfQualifier(current.lexeme);
    if (!ModuleLoader::hasQualifier(moduleName)) return false;

    const ParserCheckpoint saved = checkpoint();
    bool isDecl = false;

    advance();
    if (current.lexeme == sym::DOT) {
        advance();
        if (current.type == Token::Type::IDENTIFIER && moduleHasType(current.lexeme, moduleName)) {
            // The whole type, so `fs.Watcher* w`, `fs.FileEvent[] evs` and
            // `optional.Optional<int> o` are recognised too, not just the bare form.
            rewind(saved);
            auto diagMark = diag.mark();
            isDecl = parseType() != nullptr && current.type == Token::Type::IDENTIFIER;
            diag.rewind(diagMark);
        }
    }

    rewind(saved);
    return isDecl;
}

bool Parser::moduleHasType(ISymbol name, ISymbol module) const {
    const TypeRegistry& types = lexer.callables().types();
    return types.get(name, module) != nullptr || types.findGenericTemplate(name, module) != nullptr;
}

std::unique_ptr<Node> Parser::parseGlobalVarDecl() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Global);
    // Parse global variable declaration: [const | threadlocal] type name [= expr] ;
    // Similar to parseVarDecl but creates GLOBAL_VAR_DECL node
    Token startTok = current;

    // The two storage modifiers are an ALTERNATION, not two optionals: there is
    // no `const threadlocal` spelling to order, because the combination is
    // rejected outright. Accepting both
    // here anyway, so the TypeChecker can produce the real diagnostic instead of
    // a parse error that says nothing about why.
    bool isConst = matchKeyword("const");
    bool isThreadlocal = matchKeyword("threadlocal");
    if (isThreadlocal && !isConst) isConst = matchKeyword("const");

    // Check for auto
    TypeInfo::ConstPointer type = nullptr;
    if (matchKeyword("auto")) {
        // auto type - must have initializer
        type = nullptr;  // Will be inferred
    } else {
        type = parseType();
        if (!type) {
            reportError("Expected type in global variable declaration");
            return makeErrorAt(startTok);
        }
    }

    // If type is already const (e.g., "const int"), it's redundant but allowed
    if (type && type->isConst()) {
        isConst = true;
    }

    // One declarator: a name and its optional initializer, for the first name and each one after
    // a comma (`int a = 1, b = 2;`, as a local declaration takes).
    auto declarator = [&]() -> std::unique_ptr<Node> {
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected identifier in global variable declaration");
            return nullptr;
        }
        const Token nameTok = current;
        ISymbol name = current.lexeme;
        rejectBuiltinTypeName(name, nameTok, "variable");
        advance();

        std::unique_ptr<Node> init = nullptr;
        if (current.lexeme == sym::OP_ASSIGN) {
            advance();  // consume '='
            init = parseExpression(0);
        }

        // Const globals and auto must be initialized
        if (isConst && !init) {
            reportError("const global variables must be initialized");
            return nullptr;
        }
        if (!type && !init) {
            reportError("auto global variables must be initialized");
            return nullptr;
        }
        auto decl = Node::makeGlobalVarDecl(type, std::move(name), isConst, isThreadlocal, std::move(init));
        setLoc(decl, nameTok);
        return decl;
    };

    auto decl = declarator();
    if (!decl) return makeErrorAt(startTok);
    std::vector<std::unique_ptr<Node>> siblings;
    Token firstSiblingTok = current;
    while (matchPunct(",")) {
        if (siblings.empty()) firstSiblingTok = current;
        auto sibling = declarator();
        if (!sibling) return makeErrorAt(startTok);
        siblings.push_back(std::move(sibling));
    }
    if (!expectPunct(";")) return makeErrorAt(startTok);

    setLoc(decl, startTok);
    recordNamedConstant(*decl);
    for (const auto& s : siblings) recordNamedConstant(*s);
    if (!siblings.empty()) pendingSiblingDecls_ = {decl.get(), std::move(siblings), firstSiblingTok};
    return decl;
}

TypeInfo::ConstPointer Parser::parseReturnType() {
    TypeInfo::ConstPointer returnType = lexer.callables().types().builtins().t_void;
    if (matchPunct("->")) {
        returnType = parseType();
        if (!returnType) {
            reportError("Expected return type after '->'");
            return nullptr;
        }
    }
    return returnType;
}

TypeInfo::Signature Parser::parseTypes(std::vector<ISymbol>* names) {
    return parseTypes(names, nullptr);
}

TypeInfo::Signature Parser::parseTypes(std::vector<ISymbol>* names, bool* outVariadic) {
    if (!expectPunct("(")) return {};

    if (outVariadic) *outVariadic = false;

    TypeInfo::Signature params;
    if (names)
        names->clear();
    if (matchPunct(")")) {
        params.push_back(lexer.callables().types().builtins().t_void);
    }
    else {
        do {
            // Check for trailing ... (variadic)
            if (current.type == Token::Type::ELLIPSIS) {
                if (!outVariadic) {
                    reportError("'...' is only allowed in extern function declarations");
                    return {};
                }
                *outVariadic = true;
                advance();
                break;
            }

            pendingTypeExpr_.reset();
            TypeInfo::ConstPointer paramType = parseType();
            // A spliced type (`$T a`) leaves its carrier: kept beside the parameter.
            if (quoteDepth_ > 0) pendingParamTypeSplices_.push_back(std::move(pendingTypeExpr_));

            // 'auto' is not allowed in function signatures
            if (!paramType) {
                reportError("'auto' is not allowed as parameter type in function signatures");
                return {};
            }

            // Param-name splice -- inside a quote body, accept
            // `T $name` and stash the SPLICE_EXPR on
            // pendingParamNameSplices_. parseFunctionDecl moves them
            // onto FunctionDeclData.paramNameExprs after parseTypes
            // returns.
            bool badSplice = false;
            std::unique_ptr<Node> nameSplice = parseNameSplice("param-name position", badSplice);
            if (badSplice) return {};
            if (nameSplice) {
                if (names) names->push_back(sym::SPLICE_NAME);
                pendingParamNameSplices_.push_back(std::move(nameSplice));
            }
            else if (current.type == Token::Type::IDENTIFIER) {
                if (names) {
                    rejectBuiltinTypeName(current.lexeme, current, "parameter");
                    names->push_back(current.lexeme);
                }
                advance();
                // Keep pendingParamNameSplices_ aligned with paramNames
                // inside a quote — push nullptr for the plain case.
                // parseFunctionDecl only attaches the vector to the
                // FunctionDeclData when at least one entry is non-null.
                if (quoteDepth_ > 0) {
                    pendingParamNameSplices_.push_back(nullptr);
                }
            }
            else if (names) {
                reportError("Expected parameter name");
                return {};
            }

            params.push_back(paramType);
        } while (matchPunct(","));

        if (!expectPunct(")")) return {};
    }

    pendingTypeExpr_.reset();
    TypeInfo::ConstPointer returnType = parseReturnType();
    if (quoteDepth_ > 0) pendingReturnTypeSplice_ = std::move(pendingTypeExpr_);

    // 'auto' is not allowed as return type in function signatures
    if (!returnType) {
        reportError("'auto' is not allowed as return type in function signatures");
        return {};
    }

    params.insert(params.begin(), returnType);
    return params;
}

// Helper to parse common function preamble: name and parameters
FunctionPreamble Parser::parseFunctionPreamble(const char* kindName) {
    FunctionPreamble preamble;
    // Name-position splice. Inside a `quote { ... }` body, the
    // function name can be `$name` — parsed as a SPLICE_EXPR(IDENT)
    // and resolved at __syn_instantiate time. The placeholder name is
    // the `sym::SPLICE_NAME` sentinel; fillHolesInPlace stamps the
    // real ISymbol from the fill. Same pattern VAR_DECL uses.
    // `#name` there is the IdentName string splice: the same shape as $name, the fill a char*.
    bool badSplice = false;
    preamble.nameExpr = parseNameSplice(std::string(kindName) + " name position", badSplice);
    if (badSplice) return {};
    if (preamble.nameExpr) {
        preamble.name = sym::SPLICE_NAME;
    } else {
        if (current.type != Token::Type::IDENTIFIER) {
            reportError(std::string("Expected ") + kindName + " name");
            return {};
        }
        preamble.name = current.lexeme;
        rejectBuiltinTypeName(preamble.name, current, std::string(kindName).c_str());
        advance();
    }
    pendingParamNameSplices_.clear();
    pendingParamTypeSplices_.clear();
    pendingReturnTypeSplice_.reset();
    preamble.params = parseTypes(&preamble.paramNames);  // parseTypes fills paramNames
    // The signature's type splices, attached only when there is one.
    bool anyTypeSplice = false;
    for (auto& s : pendingParamTypeSplices_) {
        if (s) { anyTypeSplice = true; break; }
    }
    if (anyTypeSplice) preamble.paramTypeExprs = std::move(pendingParamTypeSplices_);
    pendingParamTypeSplices_.clear();
    preamble.returnTypeExpr = std::move(pendingReturnTypeSplice_);
    // Move any collected per-param name splices onto the preamble.
    // Only attach if at least one entry is non-null (avoids
    // allocating an aligned-but-all-nullptr vector for the common
    // case of plain identifiers everywhere).
    bool anySplice = false;
    for (auto& s : pendingParamNameSplices_) {
        if (s) { anySplice = true; break; }
    }
    if (anySplice) preamble.paramNameExprs = std::move(pendingParamNameSplices_);
    pendingParamNameSplices_.clear();
    return preamble;
}

// Helper to register function type with error checking
TypeInfo::ConstPointer Parser::registerFunctionType(TypeInfo::Signature& params, const char* kindName) {
    if (params.empty()) {
        reportError(std::string("Could not register ") + kindName + " declaration, missing parameter types");
        return nullptr;
    }
    auto function_type = lexer.callables().types().registerFunctionPointer(params);
    if (!function_type) {
        reportError(std::string("Could not register ") + kindName + " declaration, all parameters must have types");
        return nullptr;
    }
    return function_type;
}

std::unique_ptr<Node> Parser::parseFunctionDecl() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Func);
    PROFILE("Parser::parseFunctionDecl");
    Token startTok = previous;  // the 'function' keyword the caller matched
    // Hygiene -- open a fresh scope for the function. Covers
    // parameters AND the body (the body's parseBlock pushes its own
    // nested scope inside this one). Parameter `x` and body-local
    // `int x` end up with distinct scope sets.
    HygieneScopeGuard fnScope(*this);
    // Check for generic type parameters: function<T> or function<K, V>
    // After 'function' is consumed, '<' may be tokenized as OP_LT (not in type context).
    // We detect it by lexeme and manually enter type context for the rest.
    std::vector<ISymbol> typeParams;
    valueParamScope_.clear();   // fresh per function; no stale value-param leak
    size_t valueParamCount = 0;
    if (current.lexeme == sym::OP_LT) {
        advance();  // consume '<'
        if (!parseCallableGenericParams("function", typeParams, valueParamCount)) {
            return makeErrorAt(startTok);
        }
    }

    // Snapshot value-param names in declaration order BEFORE
    // valueParamScope_ is cleared (post-body) — it stays live through
    // preamble/body parse so `T<N>` resolves there.
    std::vector<ISymbol> valueParamsOrdered(valueParamCount);
    for (const auto& [vpName, vpIdx] : valueParamScope_)
        valueParamsOrdered[vpIdx] = vpName;

    auto preamble = parseFunctionPreamble("function");
    if (preamble.params.empty()) {
        // Preamble failed — no valid signature parsed. Emit an ERROR_NODE so
        // the AST still carries a location marker; parse errors were already
        // reported by parseFunctionPreamble.
        typeParamScope_.clear();
        valueParamScope_.clear();
        return makeErrorAt(startTok);
    }
    auto function_type = registerFunctionType(preamble.params, "function");
    // Register generic name BEFORE parsing body so recursive calls can use explicit type args
    if (!typeParams.empty() || !valueParamScope_.empty())
        genericFuncNames_.insert(preamble.name);
    // `= delete;` stands in for the body: the signature is still declared and still
    // resolves, but there is nothing to call. `delete` is contextual (not a keyword),
    // so it arrives as an identifier and stays usable as a name elsewhere.
    // No lookahead is needed: a body must open with '{', so an '=' in this position
    // can only be a deletion (or an error).
    bool isDeleted = false;
    if (current.lexeme == sym::OP_ASSIGN) {
        advance();  // '='
        if (current.type == Token::Type::IDENTIFIER && current.lexeme == sym::KW_DELETE) {
            advance();  // 'delete'
            if (!matchPunct(";")) reportError("Expected ';' after '= delete'");
            isDeleted = true;
            // Derive NONCOPYABLE HERE as well as at registration, because a
            // body-level `#if` in a non-generic function is resolved at PARSE time
            // and only the taken branch's tokens are parsed at all. Deriving the
            // trait solely at registration would leave `hasTrait<T>("NONCOPYABLE")`
            // reading false here, the compiler would skip the true branch's tokens,
            // and the type checker's later re-evaluation -- by then true -- would
            // splice a branch that was never parsed, silently emitting nothing.
            // The signature is already resolved at this point, so the copy-ctor
            // shape can be recognised without waiting.
            const auto& sigTypes = function_type->fields.types;
            if (sigTypes.size() == 2 && sigTypes[0] && sigTypes[1]) {
                auto& reg = lexer.callables().types();
                auto retType = sigTypes[0]->unwrap();
                if (retType && retType->kind == TypeInfo::Kind::STRUCT &&
                    CallableRegistry::extractBaseTypeName(retType) == preamble.name &&
                    sigTypes[1]->isPointer() && sigTypes[1]->base == sigTypes[0]) {
                    reg.addTypeFlags(sigTypes[0], reg.bits().NONCOPYABLE);
                }
            }
        } else {
            reportError("Expected 'delete' after '=' in a function declaration "
                        "(a function body must be a block)");
        }
    }
    auto body = isDeleted ? nullptr
                          : parseBlock();  // never null (may be ERROR_NODE)
    typeParamScope_.clear();
    valueParamScope_.clear();
    auto node = Node::makeFunctionDecl(preamble.name, function_type, preamble.paramNames, std::move(body));
    // At its `function` keyword, before any copy of it is kept: a caller that wraps the
    // declaration (`export`, `#inline`) stamps only the wrapper.
    setLoc(node, startTok);
    node->functionDecl.deleted = isDeleted;
    node->functionDecl.typeParams = std::move(typeParams);
    node->functionDecl.valueParams = std::move(valueParamsOrdered);
    // Hygiene -- parameters are all bound in the function's own
    // scope (the `fnScope` HygieneScopeGuard at function entry). All
    // params share that scope set; reading it once at construction.
    {
        ScopeSet paramSet = currentScopeSet();
        node->functionDecl.paramScopeSets.assign(node->functionDecl.paramNames.size(), paramSet);
    }
    if (preamble.nameExpr) {
        node->functionDecl.nameExpr = std::move(preamble.nameExpr);
    }
    // Transfer the per-param-name splice carrier from the preamble.
    if (!preamble.paramNameExprs.empty()) {
        node->functionDecl.paramNameExprs = std::move(preamble.paramNameExprs);
    }
    node->functionDecl.paramTypeExprs = std::move(preamble.paramTypeExprs);
    node->functionDecl.returnTypeExpr = std::move(preamble.returnTypeExpr);

    // Generic-template constructor registration. If this is a
    // `function<T,…> BaseName(…) -> BaseName<…>` declaration whose return
    // type still contains TYPE_PARAM in its fields, register it as a
    // template ctor on the generic so monomorphization can replay it for
    // each specialization (mirrors parseDestructorDecl's dtor template
    // hook).
    if (!node->functionDecl.typeParams.empty() && function_type
        && !function_type->fields.types.empty()) {
        auto retType = function_type->fields.types[0];
        auto& types = lexer.callables().types();
        if (auto structRet = CallableRegistry::classifyAsCtor(preamble.name, function_type->fields.types)) {
            (void)retType;
            ISymbol baseName = structRet->genericBase;
            if (!baseName.empty()) {
                auto* tmpl = types.findGenericTemplate(baseName, structRet->module);
                if (tmpl) {
                    bool hasTypeParam = false;
                    for (auto ft : structRet->fields.types) {
                        if (ft && ft->containsTypeParam()) { hasTypeParam = true; break; }
                    }
                    if (hasTypeParam) {
                        types.addGenericCtor(baseName, moduleName_, node->clone());
                    }
                }
            }
        }
    }

    return node;
}

std::unique_ptr<Node> Parser::parseDestructorDecl() {
    // `destructor [<T,...>] TypeName { ... }` -- no param list, no `-> void`.
    // The receiver is the implicit `this` (a reserved keyword); irgen /
    // downstream code sees a FUNCTION_DECL named "destructor" with a
    // synthesized `[void return, T* this]` signature.
    Token startTok = previous;  // 'destructor' keyword

    // Optional generic type parameters: destructor<T> [TypeName<T>] { … }
    // Takes value params too, so a destructor can be written for an NTTP struct:
    // `destructor<T, size_t N> pool<T, N>`. Same split as `function<...>` -- value
    // params get their own index space and resolve in type-argument position
    // through parseTypeArgument.
    std::vector<ISymbol> typeParams;
    valueParamScope_.clear();
    size_t dtorValueParamCount = 0;
    if (current.lexeme == sym::OP_LT) {
        advance();  // consume '<'
        if (!parseCallableGenericParams("destructor", typeParams, dtorValueParamCount)) {
            return makeErrorAt(startTok);
        }
    }

    // Parse the destructed type: `MyStruct` or `Array<T>`. Must resolve
    // to a struct type (Phorm has no enum/primitive destructors).
    auto destType = parseType();
    if (!destType) {
        typeParamScope_.clear();
        return makeErrorAt(startTok);
    }
    if (destType->kind != TypeInfo::Kind::STRUCT) {
        reportError("destructor target must be a struct type");
        typeParamScope_.clear();
        return makeErrorAt(startTok);
    }

    // Synthesize the implicit-`this` first parameter and a void return.
    auto& types = lexer.callables().types();
    auto thisPtrType = types.registerPointer(destType);
    TypeInfo::Signature params = { types.builtins().t_void, thisPtrType };
    std::vector<ISymbol> paramNames = { sym::KW_THIS };

    auto function_type = registerFunctionType(params, "destructor");
    auto body = parseBlock();
    typeParamScope_.clear();
    auto node = Node::makeFunctionDecl(ISymbol::intern("destructor"), function_type,
                                       paramNames, std::move(body));
    setLoc(node, startTok);   // as parseFunctionDecl: before the generic copy is kept
    node->functionDecl.typeParams = std::move(typeParams);
    // Carry the value params onto the node the way the `function<...>` path
    // does: specialization realises each as an injected `const size_t N = <v>;`
    // at the top of the body, and without this list the body cannot name N.
    // Snapshot in declaration order before the scope is cleared below.
    {
        std::vector<ISymbol> vpOrdered(dtorValueParamCount);
        for (const auto& [vpName, vpIdx] : valueParamScope_) vpOrdered[vpIdx] = vpName;
        node->functionDecl.valueParams = std::move(vpOrdered);
    }
    valueParamScope_.clear();

    // Generic-template destructor registration: mirrors parseCtorDtorPreamble's
    // detection — if the parsed type is a generic specialization (`Array<T>`)
    // whose any field still contains a TYPE_PARAM, register as a template
    // dtor on the generic, not as an instance dtor on the specialization.
    ISymbol baseName = destType->genericBase;
    if (!baseName.empty()) {
        auto* tmpl = types.findGenericTemplate(baseName, destType->module);
        if (tmpl) {
            bool hasTypeParam = false;
            for (auto ft : destType->fields.types) {
                if (ft && ft->containsTypeParam()) { hasTypeParam = true; break; }
            }
            if (hasTypeParam) {
                types.addGenericDtor(baseName, moduleName_, node->clone());
            }
        }
    }

    return node;
}

// An operator's `[prefix|postfix] LEXEME (params) -> R`, after `operator` and any `<T>`; the
// lexeme is already in `lexeme` when `lexemeParsed`. `names` as parseTypes takes it. False once
// it has reported why not.
bool Parser::parseOperatorSignature(ISymbol& lexeme, bool lexemeParsed, std::vector<ISymbol>* names,
                                    TypeInfo::Signature& params, Fixity& fixity) {
    // AN EXPLICIT SIDE, for the operators that are valid on both.
    //
    // `!` is the one that needs it: prefix is logical NOT and postfix is error
    // propagation, and a declaration taking one operand could mean either. The
    // tiebreak below picks PREFIX because `!` is valid there, which is wrong for
    // every propagation operator.
    //
    // Contextual, not a keyword: an identifier in this position is currently an
    // error ("Expected operator lexeme"), so consuming one here claims the word
    // `postfix` nowhere else in the language.
    bool fixityStated = false;
    Fixity statedFixity = Fixity::PREFIX;
    if (!lexemeParsed && current.type == Token::Type::IDENTIFIER
        && (current.lexeme == ISYM("postfix") || current.lexeme == ISYM("prefix"))) {
        fixityStated = true;
        statedFixity = (current.lexeme == ISYM("postfix")) ? Fixity::POSTFIX : Fixity::PREFIX;
        advance();
    }

    // Parse operator lexeme -- handle special cases for [] and ()
    if (lexemeParsed) {
        // lexeme was already set (e.g., operator < parsed above)
    } else if (match(Token::Type::ARRAY_BRACKETS)) {
        // operator [] -- subscript (lexer tokenizes [] as single ARRAY_BRACKETS token)
        lexeme = sym::OP_SUBSCRIPT;
    } else if (matchPunct("[")) {
        // operator [ ] with space -- subscript
        if (!expectPunct("]")) return false;
        lexeme = sym::OP_SUBSCRIPT;
    } else if (matchPunct("(")) {
        // operator () -- call
        if (!expectPunct(")")) return false;
        lexeme = sym::OP_CALL_OP;
    } else if (current.type == Token::Type::OPERATOR) {
        lexeme = current.lexeme;
        advance();
        // Validate the operator lexeme exists in the registry
        if (!lexer.callables().isOperatorLexeme(lexeme)) {
            reportError("Unknown operator lexeme: " + std::string(lexeme.c_str()));
            return false;
        }
    } else {
        reportError("Expected operator lexeme after 'operator' keyword");
        return false;
    }

    params = parseTypes(names);
    if (params.empty()) return false;

    // Determine fixity from arity and lexeme
    // params[0] = return type, params[1...] = parameters
    int arity = static_cast<int>(params.size()) - 1;
    if (params.size() >= 2 && params[1]->name == sym::TYPE_VOID) {
        arity = 0;  // void sentinel means no params
    }

    if (lexeme == sym::OP_SUBSCRIPT) {
        // operator []: receiver + 1 or more indices (arity >= 2)
        if (arity < 2) {
            reportError("operator [] requires at least 2 parameters (receiver + index)");
            return false;
        }
        fixity = Fixity::INDEX;
    } else if (lexeme == sym::OP_CALL_OP) {
        // operator (): receiver alone is valid (arity >= 1), extra args optional
        if (arity < 1) {
            reportError("operator () requires at least 1 parameter (receiver)");
            return false;
        }
        fixity = Fixity::INDEX;
    } else if (arity == 1) {
        // A stated side wins. Only a unary operator has a side to choose, and only
        // the caller knows which one was meant when the lexeme allows both.
        if (fixityStated) {
            if (!lexer.callables().isValidFixity(lexeme, statedFixity)) {
                reportError("Operator " + std::string(lexeme.c_str()) +
                            " is not valid as " +
                            (statedFixity == Fixity::POSTFIX ? "postfix" : "prefix"));
                return false;
            }
            fixity = statedFixity;
        } else if (lexer.callables().isValidFixity(lexeme, Fixity::PREFIX)) {
            // UNSTATED MEANS PREFIX, which is what every unary declaration but
            // the propagation ones intends.
            fixity = Fixity::PREFIX;
        } else if (lexer.callables().isValidFixity(lexeme, Fixity::POSTFIX)) {
            fixity = Fixity::POSTFIX;
        } else {
            reportError("Operator " + std::string(lexeme.c_str()) +
                                     " is not valid as unary operator");
            return false;
        }
    } else if (arity == 2) {
        // A SIDE ON A BINARY OPERATOR IS A MISUNDERSTANDING, not a harmless extra
        // word: it means the writer expected something the declaration cannot do,
        // and accepting it silently would leave them believing it.
        if (fixityStated) {
            reportError("prefix/postfix applies to a unary operator; " +
                        std::string(lexeme.c_str()) + " here takes two operands");
            return false;
        }
        if (!lexer.callables().isValidFixity(lexeme, Fixity::INFIX)) {
            reportError("Operator " + std::string(lexeme.c_str()) +
                                     " is not valid as infix operator");
            return false;
        }
        fixity = Fixity::INFIX;
    } else if (arity == 0) {
        reportError("Operator declaration must have at least one parameter");
        return false;
    } else {
        reportError("Operator declaration must have 1 (unary) or 2 (binary) parameters");
        return false;
    }
    return true;
}

// There is no clone declaration: clone is handled by byte-copy + constructor call. The
// constructor inspects the copied state (e.g., non-null heap pointer) and re-allocates as
// needed, acting as both fresh-init and copy-fixup.

std::unique_ptr<Node> Parser::parseOperatorDecl() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Func);
    Token startTok = previous;  // the 'operator' keyword
    // Syntax: operator[<T>] <lexeme> (params) -> returnType { body }
    // Examples:
    //   operator + (Vector a, Vector b) -> Vector { ... }          // infix
    //   operator - (Vector v) -> Vector { ... }                    // prefix
    //   operator [] (Matrix* self, int row, int col) -> double     // index (2+ params)
    //   operator () (Functor self, int x) -> int                   // call (1+ params)
    //   operator<T> ?? (Optional<T> lhs, T rhs) -> T              // generic infix

    // Check for generic type parameters: operator<T> or operator<K, V>
    // Disambiguate from operator < (...) by checking if token after '<' is an identifier
    std::vector<ISymbol> typeParams;
    size_t opValueParamCount = 0;   // NTTP: `operator<T, size_t N> [] (pool<T,N>*, size_t)`
    bool lexemeAlreadyParsed = false;
    ISymbol lexeme;
    if (current.lexeme == sym::OP_LT) {
        advance();  // consume '<'
        // `operator<size_t N> ...` is a generic operator whose FIRST parameter is
        // a value param, so `size_t` has to open the list too -- otherwise this
        // reads the '<' as the comparison operator and the declaration falls
        // apart much later with an unrelated message.
        if (current.lexeme == sym::TYPE_SIZE_T ||
            (current.type == Token::Type::IDENTIFIER &&
            [&] {   // not a type visible here, or a type parameter: the '<' opens a param list
                auto t = lexer.callables().types().resolveIn(current.lexeme, visibleHere(), nullptr);
                return !t || t->isTypeParam();
            }())) {
            // Looks like a type parameter (e.g., operator<T> ...), not a known type name
            valueParamScope_.clear();
            if (!parseCallableGenericParams("operator", typeParams, opValueParamCount)) {
                return makeErrorAt(startTok);
            }
        } else {
            // The '<' was the operator lexeme itself (e.g., operator < (Point a, Point b))
            lexeme = sym::OP_LT;
            lexemeAlreadyParsed = true;
        }
    }

    std::vector<ISymbol> paramNames;
    TypeInfo::Signature params;
    Fixity fixity;
    if (!parseOperatorSignature(lexeme, lexemeAlreadyParsed, &paramNames, params, fixity))
        return makeErrorAt(startTok);

    auto function_type = lexer.callables().types().registerFunctionPointer(params);
    if (!function_type) {
        reportError("Could not register operator declaration, all parameters must have types");
        return makeErrorAt(startTok);
    }

    auto body = parseBlock();
    typeParamScope_.clear();

    auto node = Node::makeOperatorDecl(lexeme, function_type, paramNames, std::move(body), fixity);
    setLoc(node, startTok);   // as parseFunctionDecl
    node->functionDecl.typeParams = std::move(typeParams);
    {
        std::vector<ISymbol> vpOrdered(opValueParamCount);
        for (const auto& [vpName, vpIdx] : valueParamScope_) vpOrdered[vpIdx] = vpName;
        node->functionDecl.valueParams = std::move(vpOrdered);
    }
    valueParamScope_.clear();
    // A value-param-only generic (`operator<size_t N>`) is still generic, so the
    // name has to be registered as such or overload resolution never tries to
    // specialize it.
    if (!node->functionDecl.typeParams.empty() || !node->functionDecl.valueParams.empty())
        genericFuncNames_.insert(lexeme);
    return node;
}

std::unique_ptr<Node> Parser::parseCoroutineFunctionDecl() {
    Token startTok = previous;  // 'coroutine' keyword
    auto preamble = parseFunctionPreamble("coroutine");
    if (preamble.params.empty()) return makeErrorAt(startTok);

    // The return type in params[0] is actually the yield type for coroutines
    auto yieldType = preamble.params[0];
    if (!yieldType || yieldType == lexer.callables().types().builtins().t_void) {
        reportError("Coroutine function must declare yield type with '-> Type'");
        return makeErrorAt(startTok);
    }

    // Check for optional 'receives MessageType' clause
    TypeInfo::ConstPointer messageType = nullptr;
    if (matchKeyword("receives")) {
        messageType = parseType();
        if (!messageType) {
            reportError("Expected message type after 'receives' in coroutine function");
            return makeErrorAt(startTok);
        }
    }

    // Create coroutine function type (return type is coroutine<yieldType> or coroutine<yieldType, messageType>)
    auto coroReturnType = lexer.callables().types().registerCoroutine(yieldType, messageType);
    preamble.params[0] = coroReturnType;  // Replace with coroutine<T> or coroutine<T, M>

    auto function_type = registerFunctionType(preamble.params, "coroutine");
    auto body = parseBlock();

    auto node = Node::makeCoroutineFunctionDecl(preamble.name, function_type, yieldType, messageType,
                                                preamble.paramNames, std::move(body));
    setLoc(node, startTok);   // as parseFunctionDecl
    return node;
}

std::unique_ptr<Node> Parser::parseActorFunctionDecl() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Func);
    Token startTok = previous;  // 'actor' keyword
    auto preamble = parseFunctionPreamble("actor");
    if (preamble.params.empty()) return makeErrorAt(startTok);

    // Actor functions return void (they communicate via messages)
    preamble.params[0] = lexer.callables().types().builtins().t_void;

    // Optional 'receives MessageType' clause
    TypeInfo::ConstPointer messageType = nullptr;
    if (matchKeyword("receives")) {
        messageType = parseType();
        if (!messageType) {
            reportError("Expected message type after 'receives' in actor declaration");
            return makeErrorAt(startTok);
        }
    }

    auto function_type = registerFunctionType(preamble.params, "actor");
    auto body = parseBlock();

    auto node = Node::makeActorFunctionDecl(preamble.name, function_type, messageType,
                                            preamble.paramNames, std::move(body));
    setLoc(node, startTok);   // as parseFunctionDecl
    return node;
}

std::unique_ptr<Node> Parser::parseExternDecl(ISymbol libraryPath) {
    Token startTok = current;
    // Syntax: extern function name(params) -> returnType [as alias];
    if (!expectKeyword("function")) return makeErrorAt(startTok);

    if (current.type != Token::Type::IDENTIFIER) {
        reportError("Expected function name after 'extern function'");
        return makeErrorAt(startTok);
    }

    ISymbol name = current.lexeme;
    advance();

    bool isVariadic = false;
    TypeInfo::Signature params = parseTypes(nullptr, &isVariadic);

    auto function_type = lexer.callables().types().registerFunctionPointer(params);
    if (!function_type) {
        reportError("Could not register extern declaration, all parameters must have types");
        return makeErrorAt(startTok);
    }

    // Check for optional alias: "as alias_name"
    ISymbol alias;
    if (current.isKeyword(sym::KW_AS)) {
        advance();  // consume 'as'
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected identifier after 'as'");
            return makeErrorAt(startTok);
        }
        alias = current.lexeme;
        advance();
    }

    if (!expectPunct(";")) return makeErrorAt(startTok);

    return Node::makeExternDecl(name, function_type, libraryPath, alias, isVariadic);
}

// Comptime `#if` EXPRESSION (value-position conditional compilation):
//   #if (cond) exprA [#elseif (cond) exprB]* [#else exprC] #endif
// The condition is resolved at PARSE TIME (ComptimeCondEval) and ONLY the taken
// branch's expression is parsed -- the dead branches' tokens are skipped, so they
// may reference config/type-specific constructs that don't exist in this
// configuration (a platform-only FFI symbol, a wrong-typed literal), unlike the
// runtime `?:` which compiles both arms. This is a RESTRICTED comptime step: it
// selects SOURCE (which tokens to compile), it does not execute code, so it needs
// only ComptimeCondEval -- never the #run interpreter -- and resolves transparently
// to the taken sub-expression (no dedicated AST node, no type-check / irgen change).
// The condition must be concrete at parse time; a generic-dependent condition would
// need a real per-specialization node and is rejected here. `current` is `#if`.
std::unique_ptr<Node> Parser::parseComptimeIfExpr() {
    Token tok = current;
    advance();  // consume "if"
    auto cond = parseComptimeCondition();
    if (!cond) return makeErrorAt(tok);

    int taken = ComptimeCondEval(callables(), diag, visibleFn()).evalCondition(*cond, ComptimeBindings{});
    if (taken < 0) {
        if (taken == ComptimeCondEval::kNotEvaluable)
            reportError("comptime #if expression: the condition must be resolvable at parse time "
                        "(a concrete define / type comparison; generic-dependent conditions are not supported)");
        skipToEndif();
        return makeErrorAt(tok);
    }
    if (taken == 1) {
        auto value = parseExpression(0);
        finishTakenBranch("comptime #if expression: expected #else or #endif");
        return value ? std::move(value) : makeErrorAt(tok);
    }
    // taken == 0: skip the then-expr, take the #elseif/#else branch.
    IfBranch b = skipToElseifElseOrEndif();
    if (b == IfBranch::Elseif) {
        current.lexeme = ISYM("if");   // re-run on the #elseif condition
        return parseComptimeIfExpr();
    }
    if (b == IfBranch::Else) {
        auto value = parseExpression(0);
        expectEndif("comptime #if expression: expected #endif");
        return value ? std::move(value) : makeErrorAt(tok);
    }
    // b == Endif: false condition with no #else -> an expression needs a value.
    reportError("comptime #if expression: missing #else (a value is required on every path)");
    return makeErrorAt(tok);
}

std::unique_ptr<Node> Parser::parseFromBlock() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Import);
    Token startTok = previous;  // the `#from` directive
    // Syntax: #from "library.dll" { extern function ...; ... }   OR
    //         #from #if (cond) "lib-a" #else "lib-b" #endif { ... }  (per-platform)
    ISymbol libraryPath;
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("if")) {
        // Per-platform library name via a comptime #if expression -- each branch a
        // single string literal, resolved at parse time (one extern block, no dup).
        auto libExpr = parseComptimeIfExpr();
        if (libExpr->kind == NodeKind::STRING_LITERAL) {
            libraryPath = libExpr->stringLiteral.value;
        } else {
            // parseComptimeIfExpr already reported condition/structure errors; only
            // add the from-specific message when it produced a real non-string value.
            if (libExpr->kind != NodeKind::ERROR_NODE)
                reportError("#from #if: each branch must be a single library-path string literal");
            return makeErrorAt(startTok);
        }
    } else if (current.type == Token::Type::STRING_LITERAL) {
        libraryPath = current.lexeme;   // interned for efficient comparison
        advance();
    } else {
        reportError("Expected library path string or #if selector after `#from`");
        return makeErrorAt(startTok);
    }

    if (!expectPunct("{")) return makeErrorAt(startTok);

    // Parse all extern declarations inside the block
    std::vector<std::unique_ptr<Node>> statements;
    while (!matchPunct("}")) {
        if (current.type == Token::Type::END_OF_FILE) {
            reportError("Unclosed `#from` block at end of file");
            return makeErrorAt(startTok);
        }
        if (matchKeyword("extern")) {
            auto externDecl = parseExternDecl(libraryPath);
            if (externDecl) statements.push_back(std::move(externDecl));
        } else {
            reportError("Only 'extern' declarations are allowed inside `#from` blocks");
            return makeErrorAt(startTok);
        }
    }

    // Return a block containing all the extern declarations
    return Node::makeBlock(std::move(statements));
}

const VisibleSet& Parser::visibleHere() {
    CompileContext& ctx = lexer.context();
    return ctx.visibleModules(ctx.compileUnit);
}

void Parser::reportAmbiguousGeneric(ISymbol name, const std::vector<ISymbol>& modules) {
    reportError("Ambiguous generic type '" + std::string(name.c_str()) + "' defined in multiple modules:"
                + quotedModuleList(modules) + ". Use qualified name to disambiguate.");
}

VisibleModulesFn Parser::visibleFn() {
    return [this]() -> const VisibleSet& { return visibleHere(); };
}

std::unique_ptr<Node> Parser::parseImportDecl() {
    // Syntax: import module;
    //         import module as alias;
    //         import "./path/to/module";
    Token importTok = current;
    advance();  // consume 'import'

    // Parse module name/path
    ISymbol moduleName;
    if (current.type == Token::Type::STRING_LITERAL) {
        // import "./local/utils";
        moduleName = current.lexeme;
        advance();
    } else if (current.type == Token::Type::IDENTIFIER) {
        // import math; or import math as m;
        moduleName = current.lexeme;
        advance();
    } else {
        reportError("Expected module name or path after 'import'");
        return makeErrorAt(importTok);
    }

    ISymbol alias;

    // Check for 'as alias'
    if (current.isKeyword(sym::KW_AS)) {
        advance();  // consume 'as'
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected alias name after 'as'");
            return makeErrorAt(importTok);
        }
        alias = current.lexeme;
        advance();
    }

    if (!expectPunct(";")) return makeErrorAt(importTok);
    if (!alias.empty()) importAliases_[alias] = moduleName;

    auto node = Node::makeImportDecl(moduleName, alias);
    setLoc(node, importTok);
    return node;
}

std::unique_ptr<Node> Parser::parseUsingDecl() {
    // Called after 'using' has been consumed. Three shapes:
    //   1. `using [<T, U>] Name = Type;` — plain alias; registers in
    //      the type registry, returns nullptr.
    //   2. `using<T> Name = GenericType<..., T, ...>;` — generic alias;
    //      registers in the type registry, returns nullptr.
    //   3. `using Name = #graft <expr>;` — comptime-produced type alias.
    //      Registers a forward-declared struct under `Name` and returns
    //      a GRAFT_DIRECTIVE node carrying the source expression + the
    //      placeholder TypeInfo. The type-checker finalizes the
    //      placeholder at #graft expansion time.
    // Returns ERROR_NODE on parse error (never a bare nullptr-on-error).
    Token usingStartTok = previous;  // 'using' keyword

    // Optional `struct` / `enum` kind, which the `#graft` form REQUIRES (see
    // the graft branch in resolveBaseType). `using` is otherwise followed by
    // `<` or an identifier, and both of these are keywords, so the lookahead
    // is unambiguous.
    GraftAliasKind declaredKind = GraftAliasKind::None;
    if (current.type == Token::Type::KEYWORD &&
        (current.lexeme == sym::KW_STRUCT || current.lexeme == sym::KW_ENUM)) {
        declaredKind = (current.lexeme == sym::KW_ENUM) ? GraftAliasKind::Enum
                                                        : GraftAliasKind::Struct;
        advance();
    }

    std::vector<ISymbol> typeParams;
    if (current.lexeme == sym::OP_LT) {
        advance();  // consume '<'
        do {
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("Expected type parameter name");
                return makeErrorAt(usingStartTok);
            }
            typeParams.push_back(current.lexeme);
            advance();
        } while (matchPunct(","));
        if (current.lexeme != sym::OP_GT) {
            reportError("Expected '>' after type parameters");
            return makeErrorAt(usingStartTok);
        }
        advance();  // consume '>'
    }

    if (current.type != Token::Type::IDENTIFIER) {
        reportError("Expected type name after 'using'");
        return makeErrorAt(usingStartTok);
    }
    ISymbol aliasName = current.lexeme;
    rejectBuiltinTypeName(aliasName, current, "type alias");
    advance();

    // A generic alias's parameters are its own positional placeholders while its pattern and
    // type parse, so both may be built from them (`using<K, V> Index = omap<K, V[]>;`,
    // `using<T> remove_const<const T> = T;`): types holding placeholders, substituted when the
    // alias is applied. The scope is the alias's alone and is emptied again on every exit, an
    // error return included. (Declarations are top level, so there is no enclosing scope to
    // see through.)
    struct AliasParamScope {
        FlatMap<ISymbol, TypeInfo::ConstPointer>& scope;
        FlatMap<ISymbol, TypeInfo::ConstPointer> outer;
        explicit AliasParamScope(FlatMap<ISymbol, TypeInfo::ConstPointer>& s)
            : scope(s), outer(std::move(s)) { scope.clear(); }
        ~AliasParamScope() { scope = std::move(outer); }
    } aliasParamScope(typeParamScope_);
    for (size_t i = 0; i < typeParams.size(); ++i)
        typeParamScope_[typeParams[i]] = lexer.callables().types().getTypeParam(i);

    // `Name<pattern>`: a specialization of the generic alias `Name`, applied to arguments of
    // the pattern's shape (C++'s partial specialization of an alias template).
    std::vector<TypeInfo::ConstPointer> pattern;
    if (current.lexeme == sym::OP_LT) {
        if (typeParams.empty()) {
            reportError("A specialization of '" + std::string(aliasName.c_str())
                + "' declares its own parameters: `using<T> " + aliasName.c_str() + "<pattern> = Type;`");
            return makeErrorAt(usingStartTok);
        }
        lexer.enterTypeContext();
        advance();  // consume '<'
        do {
            auto argType = parseTypeArgument();
            if (!argType) {
                lexer.leaveTypeContext();
                reportError("Expected type in the pattern of a specialization of '"
                    + std::string(aliasName.c_str()) + "'");
                return makeErrorAt(usingStartTok);
            }
            pattern.push_back(argType);
        } while (matchPunct(","));
        if (!match(Token::Type::TYPE_GT)) {
            lexer.leaveTypeContext();
            reportError("Expected '>' after the pattern of a specialization of '"
                + std::string(aliasName.c_str()) + "'");
            return makeErrorAt(usingStartTok);
        }
        lexer.leaveTypeContext();
    }

    if (current.lexeme != sym::OP_ASSIGN) {
        reportError("Expected '=' in using declaration");
        return makeErrorAt(usingStartTok);
    }
    advance();  // consume '='

    // The aliased type failed to parse: its own error ("Unknown type 'X'") names the cause,
    // so this one is added only when it reported none, and the rest of the declaration is
    // skipped rather than read as the next one (`<T>;` as an expression).
    const size_t errorsBeforeTarget = diag.numErrors();
    auto targetFailed = [&]() {
        if (diag.numErrors() == errorsBeforeTarget) reportError("Expected type in using declaration");
        synchronize();
        return makeErrorAt(usingStartTok);
    };

    if (typeParams.empty()) {
        // Type-position `#graft` is recognized inside parseType (in
        // resolveBaseType). We stash the alias name in a parser-
        // context field so the graft branch can name its forward-
        // declared struct after the alias; clear after parseType
        // returns regardless of which path it took. The aliased
        // type IS the forward struct, so we skip the usual
        // registerTypeAlias call when parseType took the graft
        // path (detected by `aliasName` matching the forward
        // struct's name).
        pendingGraftAliasName_ = aliasName;
        pendingGraftAliasKind_ = declaredKind;
        auto targetType = parseType();
        bool tookGraftPath = (pendingGraftAliasName_.empty()
                              && targetType
                              && targetType->name == aliasName);
        pendingGraftAliasName_ = ISymbol();
        pendingGraftAliasKind_ = GraftAliasKind::None;
        if (!targetType) return targetFailed();
        // On a PLAIN alias the keyword is redundant -- the target's kind is
        // already known -- so it is allowed but treated as an assertion and
        // checked. Redundant-and-verified beats redundant-and-ignored: the
        // only way to write it wrong is to be wrong about the target.
        //
        // On the graft path there is nothing to check yet: the placeholder was
        // just created in the kind the keyword asked for, and the handler's
        // output is checked against it at finalize time.
        if (!tookGraftPath && declaredKind != GraftAliasKind::None && targetType) {
            const bool wantEnum = (declaredKind == GraftAliasKind::Enum);
            const bool ok = wantEnum ? targetType->isEnum() : targetType->isStruct();
            if (!ok) {
                reportError(std::string("`using ") + (wantEnum ? "enum " : "struct ")
                            + aliasName.c_str() + " = ...;` says "
                            + (wantEnum ? "enum" : "struct") + ", but '"
                            + targetType->name.c_str() + "' is not one");
                return makeErrorAt(usingStartTok);
            }
        }
        if (!expectPunct(";")) return makeErrorAt(usingStartTok);
        if (tookGraftPath) {
            // Graft path already registered the placeholder under
            // `aliasName`; the using directive is effectively a
            // no-op apart from `#graft expr;`'s own emission of a
            // GRAFT_DIRECTIVE statement (flushed at end of parse()).
            return nullptr;
        }
        lexer.callables().types().registerTypeAlias(aliasName, lexer.context().compileUnit, targetType);

        // Also register as GenericTypeAlias (empty typeParams) for module export.
        // On import, the loader routes empty-param aliases to registerTypeAlias.
        GenericTypeAlias ga;
        ga.name = aliasName;
        ga.target = targetType;
        lexer.callables().types().registerGenericTypeAlias(ga, lexer.context().compileUnit);
        return nullptr;
    }

    // Generic alias `using<T> Name = Type;`, or a specialization of one.
    const bool isSpecialization = !pattern.empty();
    TypeInfo::ConstPointer target = parseType();
    if (!target) return targetFailed();
    if (!expectPunct(";")) return makeErrorAt(usingStartTok);

    if (isSpecialization) {
        GenericTypeAliasSpecialization spec;
        spec.paramCount = typeParams.size();
        spec.pattern = std::move(pattern);
        spec.target = target;
        if (!lexer.callables().types().addGenericAliasSpecialization(aliasName, lexer.context().compileUnit,
                                                                    std::move(spec))) {
            reportErrorAt(usingStartTok, "Specialization of '" + std::string(aliasName.c_str())
                + "' needs its generic alias declared before it in this file, with one type argument per parameter");
            return makeErrorAt(usingStartTok);
        }
        return nullptr;
    }

    GenericTypeAlias alias;
    alias.name = aliasName;
    alias.typeParams = std::move(typeParams);
    alias.target = target;
    lexer.callables().types().registerGenericTypeAlias(std::move(alias), lexer.context().compileUnit);
    return nullptr;
}

std::unique_ptr<Node> Parser::parseExportDecl() {
    // Syntax: export <declaration>
    // where <declaration> can be: function, struct, enum, actor, operator, const, or global var
    //
    // Only called from the top-level parse() loop, which null-checks the
    // result before pushing into program->statements. The "never-null"
    // invariant does NOT apply here because an `export using` has no AST
    // representation — the type system records the alias and there's
    // nothing to put in the AST. A malformed `export X` also returns null
    // (reported as an error) so the statement is simply dropped.
    Token exportTok = current;
    advance();  // consume 'export'

    std::unique_ptr<Node> decl;

    if (matchKeyword("function")) {
        // matchKeyword consumed "function", parseFunctionDecl expects name at current
        decl = parseFunctionDecl();
    } else if (atForwardDecl()) {
        // A forward declaration declares a name and nothing to export.
        diag.error(Strng("`export` goes on the type's definition, not on its forward declaration"),
                   SourceLocation(exportTok.line, exportTok.column, exportTok.sourceId), "");
        parseForwardDecl();
        return makeErrorAt(exportTok);
    } else if (current.isKeyword(sym::KW_STRUCT) || current.isKeyword(sym::KW_ENUM) ||
               current.isKeyword(sym::KW_UNION)) {
        // parseStatement consumes the keyword internally
        decl = parseStatement();
    } else if (matchKeyword("coroutine")) {
        decl = parseCoroutineFunctionDecl();
    } else if (matchKeyword("actor")) {
        decl = parseActorFunctionDecl();
    } else if (matchKeyword("operator")) {
        decl = parseOperatorDecl();
    } else if (current.isKeyword(sym::KW_CONST) ||
               current.isKeyword(sym::KW_THREADLOCAL)) {
        // export const f64 PI = 3.14;      / export threadlocal int scratch;
        // parseGlobalVarDecl handles both modifier keywords internally
        decl = parseGlobalVarDecl();
    } else if (current.isKeyword(sym::KW_FUNCTION_PTR)) {
        // export function_ptr(double) -> double sin = _c_sin;
        // parseGlobalVarDecl uses parseType which handles function_ptr
        decl = parseGlobalVarDecl();
    } else if (current.type == Token::Type::IDENTIFIER &&
               (lexer.callables().types().isTypeNameIn(current.lexeme, visibleHere()) ||
                isModuleQualifiedTypeAhead())) {
        // export int globalCounter = 0;   /   export fs.Watcher shared;
        decl = parseGlobalVarDecl();
    } else if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("from")) {
        // export #from "lib" { extern function ...; }: the block's externs are part of the
        // module's interface. Returned unwrapped, like any `#from` block: each extern
        // carries the mark itself.
        advance();  // consume "from"; parseFromBlock reads `previous`
        auto block = parseFromBlock();
        if (block->kind == NodeKind::BLOCK)
            for (auto& stmt : block->block.statements)
                if (stmt && stmt->kind == NodeKind::EXTERN_DECL) stmt->externDecl.exported = true;
        return block;
    } else if (isDeclMarker(current)) {
        // export #inline / #noinline / #nodiscard function/operator
        if (!parseMarkedDecl("export ", decl)) return makeErrorAt(exportTok);
    } else if (current.isKeyword(sym::KW_USING)) {
        advance();  // consume 'using'
        auto usingNode = parseUsingDecl();
        // Plain alias path registers in the type registry and returns
        // nullptr. `using = #graft <expr>;` returns a GRAFT_DIRECTIVE
        // that the caller (parseExportDecl) wraps in an EXPORT_DECL —
        // the export side-effect for graft-bound aliases is to mark
        // the alias name as part of the module's public surface; we
        // wrap and return so the existing EXPORT_DECL handling drives
        // type-checker expansion.
        if (!usingNode) return nullptr;  // `using` is side-effect-only; caller drops null
        decl = std::move(usingNode);
    } else {
        reportError("Expected declaration after 'export'");
        return makeErrorAt(exportTok);
    }

    // `export const int A = 1, B = 2;` exports every name: each is an EXPORT_DECL of its own.
    const bool several = !pendingSiblingDecls_.decls.empty() && pendingSiblingDecls_.first == decl.get();
    auto node = Node::makeExportDecl(std::move(decl));
    setLoc(node, exportTok);
    if (several) {
        pendingSiblingDecls_.first = node.get();
        for (auto& sibling : pendingSiblingDecls_.decls) {
            sibling = Node::makeExportDecl(std::move(sibling));
            setLoc(sibling, exportTok);
        }
    }
    return node;
}

// Check for registered type names (int, float, etc.) or parametric types (hmap, ExecutableResult)
// Also check for 'const' keyword which can start a type (e.g., const int, const int[])
// Note: 'hmap' is a keyword but also a type name for hash map
// ExecutableResult requires <T> type parameter
// Note: 'coroutine' is NOT included here - it's handled separately for 'coroutine function' declarations
// Note: 'actor' is NOT included here - it's handled separately for actor declarations vs actor<T> types
bool Parser::currentStartsType() {
    PROFILE("Parser::isTypeNameCheck");
    auto& types = lexer.callables().types();
    // `.Name x;` — an own-unit-qualified type starts a var decl. Peek past the
    // `.` and confirm `Name` is a registered type/template of THIS unit; if it
    // is not (e.g. `.foo()` — a local-qualified call), fall through to the
    // expression path. This keeps the leading-dot form usable in both positions.
    //
    // `moduleName_`, not NO_MODULE: inside a module the unit's own types are
    // registered under the module name, so pinning this to NO_MODULE would
    // make `.Name x;` unrecognisable as a declaration there. Matches parseType.
    if (current.type == Token::Type::DOT) {
        const ParserCheckpoint sv = checkpoint();
        advance();  // past '.'
        bool localType = current.type == Token::Type::IDENTIFIER
            && (types.get(current.lexeme, moduleName_) != nullptr
                || types.findGenericTemplate(current.lexeme, moduleName_) != nullptr);
        rewind(sv);
        if (localType) return true;
    }
    // isTypeNameIn covers types, aliases, templates and template aliases.
    return (current.type == Token::Type::IDENTIFIER && types.isTypeNameIn(current.lexeme, visibleHere()))
        || (current.type == Token::Type::IDENTIFIER && typeParamScope_.count(current.lexeme))
        || (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_CONST)
        || (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_CLOSURE)
        || (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_LAMBDA)
        || (current.type == Token::Type::IDENTIFIER && current.lexeme == ISYM("ExecutableResult"))
        || (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("SOB"));
}

// After `for`, on its `(`: whether the parentheses hold a C-style header, i.e. a `;`
// directly inside them. A range or container loop's first operand may be parenthesized too
// -- `for (2 * h)..n : j` -- so the two are told apart only past the `(`, and a C header
// always has its `;`s.
bool Parser::parenthesizedForIsCStyle() {
    const ParserCheckpoint sv = checkpoint();
    int depth = 0;
    bool cStyle = false;
    for (; current.type != Token::Type::END_OF_FILE; advance()) {
        if (current.type == Token::Type::LPAREN || current.type == Token::Type::LSQUARE ||
            current.type == Token::Type::LBRACE) {
            ++depth;
        } else if (current.type == Token::Type::RPAREN || current.type == Token::Type::RSQUARE ||
                   current.type == Token::Type::RBRACE) {
            if (--depth == 0) break;
        } else if (current.type == Token::Type::SEMICOLON && depth == 1) {
            cStyle = true;
            break;
        }
    }
    rewind(sv);
    return cStyle;
}

std::unique_ptr<Node> Parser::parseCStyleFor() {
    Token startTok = previous;  // the 'for' keyword
    if (!expectPunct("(")) return makeErrorAt(startTok);

    std::unique_ptr<Node> init;
    // `for (int i = 0, n = len(a); ...)`: a declaration of several names goes in a block around
    // the loop, which is their scope; the loop then has no init of its own.
    std::vector<std::unique_ptr<Node>> declared;
    const Token initTok = current;
    if (matchPunct(";")) {
        // no init
    }
    else if (auto decl = tryParseDeclaration()) {   // through its `;`
        if (decl->kind == NodeKind::ERROR_NODE) return decl;
        appendStatement(declared, std::move(decl));
        if (declared.size() == 1) {
            init = std::move(declared.front());
            declared.clear();
        }
    }
    else {
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected identifier in for loop init");
            return makeErrorAt(startTok);
        }
        auto var = current.lexeme;
        advance();
        if (current.lexeme != sym::OP_ASSIGN) {
            reportError("Expected '=' in for loop init");
            return makeErrorAt(startTok);
        }
        advance();
        auto val = parseExpression(0);  // never null
        auto assign = Node::makeBinary(ISYM("="), Node::makeIdentifier(var), std::move(val));
        setLoc(assign, initTok);
        init = Node::makeExprStmt(std::move(assign));
        setLoc(init, initTok);
        if (!expectPunct(";")) return makeErrorAt(startTok);
    }

    // Condition
    std::unique_ptr<Node> cond;
    if (!matchPunct(";")) {
        cond = parseExpression(0);
        if (!expectPunct(";")) return makeErrorAt(startTok);
    }
    else {
        cond = Node::makeLiteral(sym::KW_TRUE, lexer.callables().types().builtins().t_bool); // true
    }

    // Increment
    std::unique_ptr<Node> incr;
    if (!matchPunct(")")) {
        const Token incrTok = current;
        incr = Node::makeExprStmt(parseExpression(0));
        setLoc(incr, incrTok);
        if (!expectPunct(")")) return makeErrorAt(startTok);
    }

    auto body = (current.type == Token::Type::LBRACE) ? parseBlock() : parseStatement();
    if (!body) body = makeErrorAt(current);

    auto loop = Node::makeForStmt(std::move(init), std::move(cond), std::move(incr), std::move(body));
    if (declared.empty()) return loop;
    setLoc(loop, startTok);
    declared.push_back(std::move(loop));
    return Node::makeBlock(std::move(declared));
}

std::unique_ptr<Node> Parser::parseContainerFor() {
    Token startTok = previous;  // the 'for' keyword
    // Expect: for <expr> : <pattern> <block>
    // Where pattern is: ident | (pat) | ident, i | _ | _, i

    auto container = parseExpression(0);  // never null

    if (current.lexeme == sym::RANGE || current.lexeme == sym::RANGE_INCL) {
        bool inclusive = false;
        if (matchPunct("..")) {
            inclusive = false;
        }
        else if (matchPunct("..=")) {
            inclusive = true;
        }
        auto end = parseExpression(0);
        if (!expectPunct(":")) return makeErrorAt(startTok);

        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected loop variable after ':'");
            return makeErrorAt(startTok);
        }
        ISymbol indexName = current.lexeme;
        rejectBuiltinTypeName(indexName, current, "loop variable");
        advance();
        auto body = parseBlock();  // never null (may be ERROR_NODE)

        return Node::makeRangeForStmt(std::move(container), std::move(end), inclusive, indexName, std::move(body));
    }

    if (!expectPunct(":")) return makeErrorAt(startTok);  // consume ':'

    bool isConst = false;
    bool hasIndex = false;
    ISymbol indexName = ISYM("i");
    // Kept for a "_" binder, which names nothing the body can use.
    ISymbol elementName = ISYM("__elem");

    // Parse pattern: elem | const elem | elem, i | const elem, i | _ | _, i
    if (matchKeyword("const")) {
        isConst = true;
    }

    // A DESTRUCTURING BINDER IS REFUSED, not parsed. The grammar has none, and accepting one
    // here would keep only its FIRST name: `for ps : (x, y)` would bind `x` and drop `y`.
    if (matchPunct("(")) {
        reportError("A for-loop binder cannot destructure. Bind the element and read its fields "
                    "(`for ps : p { p.x }`), or use `elem, index` / `key, value`.");
        // Past the pattern and through the body, so the one mistake is one error rather than
        // a cascade from parsing the body as whatever follows.
        while (current.type != Token::Type::END_OF_FILE && !matchPunct(")")) { advance(); }
        parseBlock();
        return makeErrorAt(startTok);
    }
    if (current.type == Token::Type::IDENTIFIER) {
        if (current.lexeme != ISYM("_")) { elementName = current.lexeme; }
        rejectBuiltinTypeName(current.lexeme, current, "loop variable");
        advance();
    }
    else if (!matchPunct("_")) {
        // The token here should be a loop-variable name. A non-identifier
        // (number / operator / string) almost always means the user wrote
        // `for BINDER : SOURCE` instead of `for SOURCE : BINDER` — a
        // common mistake from Python/JS habits, and the form a list
        // comprehension's reversed `[expr for binder : source]` desugars
        // into. When the parsed `container` is a bare identifier, the
        // reversal is overwhelmingly likely; surface it specifically.
        std::string msg = "Expected loop variable name after ':' in for-loop. ";
        if (container && container->kind == NodeKind::IDENTIFIER) {
            msg += "Syntax is `for SOURCE : BINDER` (source before ':', binder after). ";
            msg += "Did you mean `for ";
            // Show the user's current token as a stand-in for the source they
            // probably intended — keeps the suggestion concrete without
            // re-serialising the whole token stream.
            msg += current.lexeme.c_str();
            msg += " : ";
            msg += container->identifier.name.c_str();
            msg += "`?";
        } else {
            msg += "Syntax is `for SOURCE : BINDER` -- the binder after ':' must be an identifier "
                   "(optionally `const ident`, `ident, index`, or `key, value`).";
        }
        reportError(msg);
        // Skip ahead to a safe boundary so the parser doesn't cascade
        // a second wave of misleading errors trying to parse the rest
        // of the broken for-pattern as expressions.
        synchronize();
        return makeErrorAt(startTok);
    }

    // Optional index: , i
    if (matchPunct(",")) {
        hasIndex = true;
        if (current.type == Token::Type::IDENTIFIER) {
            indexName = current.lexeme;
            rejectBuiltinTypeName(current.lexeme, current, "loop variable");
            advance();
        }
        else {
            reportError("Expected identifier for loop index after ',' in for-loop pattern");
            return makeErrorAt(startTok);
        }
    }

    auto bodyBlock = parseBlock();  // never null (may be ERROR_NODE)

    // Create FOREACH_STMT node - desugaring is deferred to IR generator
    // which can determine if source is array or map based on type info
    return Node::makeForEachStmt(std::move(container), std::move(elementName),
                                  std::move(indexName), hasIndex, isConst, std::move(bodyBlock));
}

// Parse statements for a #if/#else/#elseif branch body, handling nested #if/#switch.
// Stops when it sees a matching #else, #elseif, or #endif (does NOT consume them).
// On any parse error, stops immediately — no recovery inside comptime blocks.
void Parser::parseComptimeBody(std::unique_ptr<Node>& block) {
    while (current.type != Token::Type::END_OF_FILE) {
        // Progress guard: if a full iteration of this loop fails to advance
        // the token cursor, we'd spin forever and exhaust memory pushing
        // error placeholders. Record position; force an advance if we don't
        // make progress by loop's end.
        auto loopStartLine = current.line;
        auto loopStartCol  = current.column;
        auto loopStartType = current.type;

        if (current.type == Token::Type::DIRECTIVE &&
            (current.lexeme == ISYM("else") || current.lexeme == ISYM("elseif") ||
             current.lexeme == ISYM("endif")))
            break;

        // A SCOPED `using` inside a STRUCT-BODY `#if`. Recorded on THIS ARM BLOCK
        // rather than parsed into a node, because `using` has no node anywhere in
        // this compiler -- a struct-body one appends to a data list that
        // specialization already walks. Hanging it off the block whoever prunes the
        // `#if` already selects means an `#elseif` chain and a nested `#if` need no
        // handling of their own.
        //
        // It exists because selecting a field's width is useless without a NAME for
        // it: `#if (N <= 8) u8<1> words; #endif` gives the field a width, and every
        // operation on such a word needs a cast, which needs a name.
        //
        // GATED on being in a struct body. `using` is not a statement in this
        // language, and accepting one in any comptime block would quietly admit a
        // local type alias everywhere -- a real language change, and one nothing
        // downstream would consume.
        if (structBodyComptimeDepth_ > 0 &&
            current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_USING) {
            advance();  // consume "using"
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("Expected alias name after 'using' in struct-body #if");
                return;
            }
            ISymbol aliasName = current.lexeme;
            advance();
            if (current.lexeme != sym::OP_ASSIGN) {
                reportError("Expected '=' in using declaration");
                return;
            }
            advance();  // consume "="
            auto target = parseType();
            if (!target) {
                reportError("Expected type in using declaration");
                return;
            }
            if (!expectPunct(";")) return;
            block->block.typeAliases.emplace_back(aliasName, target);
            continue;
        }

        // Handle nested #if recursively
        if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("if")) {
            auto nested = parseComptimeIf();
            if (!nested) return;  // Parse error — bail out
            block->block.statements.push_back(std::move(nested));
            continue;
        }

        // Handle nested #switch recursively
        if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("switch")) {
            auto nested = parseComptimeSwitch();
            if (!nested) return;
            block->block.statements.push_back(std::move(nested));
            continue;
        }

        // `#asm` is a STATEMENT (grammar: `statement = ... | asm_stmt`), not a
        // comptime control directive, so a comptime body must accept it exactly
        // as an ordinary block does. It only looks like a control directive
        // because it is spelled with a leading `#`, and the blanket
        // "any other directive is an error" below would catch it.
        //
        // Load-bearing for per-width dispatch: choosing an `#asm` body by type
        // is the whole reason to write `#if` / `#switch` around one.
        if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("asm")) {
            auto asmNode = parseAsmBlock();
            if (!asmNode) return;
            block->block.statements.push_back(std::move(asmNode));
            continue;
        }
        // `#assert` likewise -- a comptime assertion is if anything MORE at home
        // inside a comptime body than outside one.
        if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("assert")) {
            auto node = parseAssertDirective();
            if (!node) return;
            block->block.statements.push_back(std::move(node));
            continue;
        }

        // Any other directive is an error (e.g., typo #nedif). `#from` is
        // exempt and falls through to parseStatement, which owns the one
        // from-block arm -- gating a from-block on the platform is the most
        // common `#if` there is.
        if (current.type == Token::Type::DIRECTIVE && current.lexeme != ISYM("from")) {
            reportError("Unexpected directive '#" + std::string(current.lexeme.c_str()) +
                        "' (expected #else, #elseif, or #endif)");
            return;
        }

        if (matchKeyword("return")) {
            Token returnTok = previous;
            if (matchPunct(";")) {
                auto node = Node::makeReturnStmt(nullptr);
                setLoc(node, returnTok);
                block->block.statements.push_back(std::move(node));
            } else {
                auto expr = parseExpression(0);
                if (!expr || !expectPunct(";")) return;
                auto node = Node::makeReturnStmt(std::move(expr));
                setLoc(node, returnTok);
                block->block.statements.push_back(std::move(node));
            }
        } else {
            auto stmt = parseStatement();
            if (!stmt) return;
            appendStatement(block->block.statements, std::move(stmt));
        }

        // Progress guard tail: if nobody advanced the cursor this iteration
        // (e.g. parseStatement returned an ERROR_NODE without consuming its
        // trigger), force an advance so we can't loop forever on the same
        // token. Without this, a malformed #if body drowns us in ERROR_NODEs
        // until the allocator OOMs.
        if (current.line == loopStartLine && current.column == loopStartCol &&
            current.type == loopStartType) {
            if (current.type == Token::Type::END_OF_FILE) break;
            advance();
        }
    }
}

// A SCOPED TYPE ALIAS IN CAST POSITION -- `Plain::word(9)`, `B<N>::word(1)`.
//
// Emitted as an ordinary CAST_EXPR so the checker, IRGen and every narrowing rule
// treat it exactly like `u32(9)`.
//
// This is what makes a struct-selected type USABLE. `#if (N <= 8) u8<1> words;`
// gives a generic's field a width but no name for it, and a scoped
// `using word = u8;` supplies the name -- but every operation on such a word needs a
// cast, because a shift promotes to size_t and cannot narrow back without one.
//
// An ENUM is excluded rather than probed: there `X::y` is a variant and must stay
// one. A missing alias returns null and leaves `payload` untouched, so the caller's
// existing "unknown variant" diagnostic still gets to speak.
std::unique_ptr<Node> Parser::tryScopedAliasCast(TypeInfo::ConstPointer scopeType,
                                                ISymbol aliasName,
                                                std::unique_ptr<Node>& payload,
                                                const Token& tok) {
    if (!payload || !scopeType || scopeType->kind == TypeInfo::Kind::ENUM) return nullptr;
    auto aliased = scopeType->getTypeAlias(aliasName);
    if (!aliased && hasUndecidedGenericArg(scopeType)) {
        // Same deferral as the type-position lookup: `bitset<N>::word(1)` inside a
        // generic body names an alias whose arm the condition has not chosen yet, so
        // the cast target is a SCOPED_TYPE_ALIAS that substituteType resolves once N
        // is bound. Without this the `::` would fall through to the enum-variant branch
        // and report "Unknown enum type: bitset<$vp:0>".
        aliased = lexer.callables().types().registerScopedTypeAlias(scopeType, aliasName);
    }
    if (!aliased) return nullptr;
    auto cast = Node::makeCastExpr(aliased, std::move(payload));
    setLoc(cast, tok);
    return cast;
}

// Parse the parens-wrapped condition of a comptime `#if`. Shared by
// parseComptimeIf and parseComptimeIfExpr so the disambiguation lives in one
// place. The condition is always parens-wrapped -- matches runtime `if (cond)`
// syntax and bounds the expression so a body's first statement can start with any
// token (e.g. `*p =@ val;`) without being eaten as a binary continuation.
//
// Inside the parens, disambiguate the type-comparison form (T == int,
// B == Array<char>) from the expression form (comptime defines, #defined(NAME),
// intrinsic call, logical operators). The type form needs parseType so '<' inside
// generic args (Array<char>) is lexed as TYPE_LT rather than less-than;
// parseExpression won't do that. A comptime define reference (bare NAME, e.g.
// PLATFORM) or a #defined(NAME) directive is an expression: route it to
// parseExpression + ComptimeCondEval, which also handles type-name comparisons
// (T == int) that carry no generic args. Returns the condition node, or nullptr on
// a parse error (after synchronize()); the caller turns nullptr into its own error.
std::unique_ptr<Node> Parser::parseComptimeCondition() {
    if (!expectPunct("(")) { synchronize(); return nullptr; }
    bool isExprCondition =
        current.lexeme == sym::OP_NOT ||
        current.lexeme == sym::KW_TRUE ||
        current.lexeme == sym::KW_FALSE ||
        current.type == Token::Type::LPAREN ||
        current.type == Token::Type::INT_LITERAL ||
        (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("defined")) ||
        (current.type == Token::Type::IDENTIFIER &&
            (genericFuncNames_.count(current.lexeme) ||
             // A NON-TYPE PARAMETER IS A VALUE, so a condition naming one is an
             // expression condition, never the `TYPE == TYPE` form. Without this
             // `#if (N <= 8)` would take the type path, `parseType` would read `N`
             // and then `<=` as the start of a type-argument list, and fail as
             // "Unknown type 'N'". `ComptimeCondEval`'s IDENTIFIER case reads a
             // VALUE_CONST out of the bindings, as a deferred buffer length over
             // the same parameter folds.
             valueParamScope_.count(current.lexeme) ||
             ComptimeDefineRegistry::instance().contains(std::string(current.lexeme.c_str())) ||
             lexer.context().resolveNamedConstant(current.lexeme, visibleHere(), nullptr)));

    std::unique_ptr<Node> cond;
    if (isExprCondition) {
        cond = parseExpression(0);
        bindNamedConstants(cond);
    } else {
        auto lhsType = parseType();
        if (!lhsType) { synchronize(); return nullptr; }
        ISymbol op;
        if (current.lexeme == sym::OP_EQ) { op = sym::OP_EQ; advance(); }
        else if (current.lexeme == sym::OP_NE) { op = sym::OP_NE; advance(); }
        else { reportError("#if: expected '==' or '!='"); synchronize(); return nullptr; }
        auto rhsType = parseType();
        if (!rhsType) { synchronize(); return nullptr; }
        auto lhsIdent = Node::makeIdentifier(lhsType->name);
        auto rhsIdent = Node::makeIdentifier(rhsType->name);
        cond = Node::makeBinary(op, std::move(lhsIdent), std::move(rhsIdent));
    }

    if (!expectPunct(")")) { synchronize(); return nullptr; }
    return cond;
}

std::unique_ptr<Node> Parser::parseComptimeIf() {
    Token tok = current;
    advance();  // consume "if"

    const Lexer::LexerState condFrom = lexer.save();
    const Token condFirst = current;
    auto cond = parseComptimeCondition();
    if (!cond) return makeErrorAt(tok);

    // Resolve the condition at PARSE TIME when it is concrete (comptime defines,
    // #defined(NAME), PLATFORM / string compares, concrete-type comparisons). A
    // concrete result (0/1) lets us parse ONLY the taken branch and skip the dead
    // branch's tokens -- so a dead branch may reference names from a gated-out
    // import (e.g. a ProfileZone behind `#if (#defined(PROFILE_WEB))` when the
    // profile import is itself gated out) WITHOUT a spurious parse-time
    // "unknown type" error, exactly like the declaration/import-preamble path
    // (evalDirectiveCondition + skipToEndif) one grammar level up. A
    // generic-dependent condition (sizeof<T>(), a value-param intrinsic) is not
    // resolvable until specialization: evalCondition returns -1, and we fall back
    // to parsing BOTH branches and deferring the choice to the type checker
    // (checkBlock prunes per-specialization). Short-circuited && / || make a
    // mixed concrete/generic define condition resolve whenever the concrete half
    // decides it, so only genuinely generic conditions hit the parse-both fallback.
    //
    // Resolve at parse time ONLY when the condition names no generic parameter in
    // scope. A condition that does -- directly (`T == int`), via a scoped alias
    // (`is_pointer<T::element_type>()`), or via a value param (`N > 4`) -- would
    // have evalCondition resolve the unbound placeholder to a definite 0/1,
    // skipping the wrong branch, which per-specialization type-check then finds
    // empty (`#if (T==int) int n=1; #else int n=2; #endif` -> "undefined variable
    // n"). Such a condition parses BOTH branches and defers the choice to the
    // per-specialization checkBlock splice. One naming none (`#defined(NAME)`, a
    // define's value) is as concrete in a generic body as outside one, and parsing
    // both branches there would type-name the dead one (e.g. a type from a
    // gated-out import).
    bool concreteCtx = !conditionNamesGenericParam(condFrom, condFirst);
    int pre = concreteCtx
        ? ComptimeCondEval(callables(), diag, visibleFn()).evalCondition(*cond, ComptimeBindings{})
        : ComptimeCondEval::kNotEvaluable;
    // Which arm(s) this #if parses: 1 the then arm, 0 the else chain, -1 both (deferred).
    compileTrace("[comptime-if] line=%d concrete=%d pre=%d", tok.line, int(concreteCtx), pre);

    auto thenBlock = Node::makeBlock({});
    std::unique_ptr<Node> elseBlock;

    if (pre == 1) {
        // Then taken: parse it, skip the whole dead #elseif/#else chain to #endif.
        parseComptimeBody(thenBlock);
        finishTakenBranch("#if: expected #endif");
        return makeComptimeIfAt(std::move(cond), std::move(thenBlock), nullptr, tok);
    }

    if (pre == 0) {
        // Then NOT taken: skip its tokens, then parse the else/elseif branch.
        IfBranch b = skipToElseifElseOrEndif();
        if (b == IfBranch::Elseif) {
            // the chained #if consumes its own #endif
            elseBlock = parseChainedElseif();
        } else if (b == IfBranch::Else) {
            elseBlock = Node::makeBlock({});
            parseComptimeBody(elseBlock);
            expectEndif("#if: expected #endif");
        }
        // b == Endif: no else branch; skipToElseifElseOrEndif already consumed #endif.
        return makeComptimeIfAt(std::move(cond), std::move(thenBlock), std::move(elseBlock), tok);
    }

    // The condition is an error the evaluator already reported. Deferring it would have the
    // type checker evaluate it again and report it a second time.
    if (pre == ComptimeCondEval::kReported) {
        skipToEndif();
        return makeErrorAt(tok);
    }

    // pre == -1: condition not resolvable at parse time (generic-dependent).
    // Parse BOTH branches; the type checker prunes the dead one per-specialization.
    parseComptimeBody(thenBlock);
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("elseif")) {
        // #elseif => chained else-if (shares the same #endif, which it consumes)
        elseBlock = parseChainedElseif();
        return makeComptimeIfAt(std::move(cond), std::move(thenBlock), std::move(elseBlock), tok);
    }
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("else")) {
        advance();  // consume "else"
        elseBlock = Node::makeBlock({});
        parseComptimeBody(elseBlock);
    }

    expectEndif("#if: expected #endif");
    return makeComptimeIfAt(std::move(cond), std::move(thenBlock), std::move(elseBlock), tok);
}

bool Parser::conditionNamesGenericParam(const Lexer::LexerState& from, const Token& first) {
    if (typeParamScope_.empty() && valueParamScope_.empty()) return false;
    const Lexer::LexerState end = lexer.save();
    const Token endTok = current;
    lexer.restore(from);
    Token t = first;
    bool named = false;
    // t is the condition's token while the lexer has not reached `end`; at `end` it is the
    // token after the condition, the parser's current one.
    while (!named && lexer.save().pos < end.pos) {
        named = t.type == Token::Type::IDENTIFIER &&
                (typeParamScope_.count(t.lexeme) > 0 || valueParamScope_.count(t.lexeme) > 0);
        t = lexer.nextToken();
    }
    lexer.restore(end);
    current = endTok;
    return named;
}

std::unique_ptr<Node> Parser::parseChainedElseif() {
    auto elseBlock = Node::makeBlock({});
    // Rewrite #elseif as #if for recursive parsing
    current.lexeme = ISYM("if");
    auto chained = parseComptimeIf();
    if (chained) elseBlock->block.statements.push_back(std::move(chained));
    return elseBlock;
}

void Parser::expectEndif(const char* error) {
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("endif")) {
        advance();
    } else {
        reportError(error);
    }
}

void Parser::finishTakenBranch(const char* error) {
    if (current.type == Token::Type::DIRECTIVE &&
        (current.lexeme == ISYM("elseif") || current.lexeme == ISYM("else"))) {
        advance();
        skipToEndif();   // skips the dead chain, consuming the matching #endif
    } else {
        expectEndif(error);
    }
}

std::unique_ptr<Node> Parser::makeComptimeIfAt(std::unique_ptr<Node> cond,
                                               std::unique_ptr<Node> thenBlock,
                                               std::unique_ptr<Node> elseBlock, const Token& tok) {
    auto ifNode = Node::makeComptimeIf(std::move(cond), std::move(thenBlock), std::move(elseBlock));
    setLoc(ifNode, tok);
    return ifNode;
}

std::unique_ptr<Node> Parser::parseComptimeSwitch() {
    Token tok = current;
    advance();  // consume "switch"

    // Parse ( TYPE )
    if (!expectPunct("(")) { synchronize(); return makeErrorAt(tok); }
    auto switchType = parseType();
    if (!switchType) { synchronize(); return makeErrorAt(tok); }
    if (!expectPunct(")")) { synchronize(); return makeErrorAt(tok); }

    auto switchExpr = Node::makeIdentifier(switchType->name);

    if (!expectPunct("{")) { synchronize(); return makeErrorAt(tok); }

    auto switchNode = Node::makeComptimeSwitch(std::move(switchExpr));

    while (current.type != Token::Type::END_OF_FILE && !matchPunct("}")) {
        CaseClause clause;
        if (matchKeyword("default")) {
            clause.isDefault = true;
            if (!expectPunct(":")) { synchronize(); continue; }
        } else if (matchKeyword("case")) {
            do {
                auto caseType = parseType();
                if (!caseType) { synchronize(); break; }
                clause.values.push_back(Node::makeIdentifier(caseType->name));
            } while (matchPunct(","));
            if (!expectPunct(":")) { synchronize(); continue; }
        } else {
            reportError("#switch: expected 'case' or 'default'");
            synchronize();
            continue;
        }

        // Parse body statements until next case/default or }
        while (current.type != Token::Type::END_OF_FILE) {
            if (current.lexeme == ISYM("case") || current.lexeme == ISYM("default"))
                break;
            if (current.type == Token::Type::RBRACE)
                break;

            // Handle nested #if/#switch
            if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("if")) {
                auto nested = parseComptimeIf();
                if (nested) clause.body.push_back(std::move(nested));
                continue;
            }
            if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("switch")) {
                auto nested = parseComptimeSwitch();
                if (nested) clause.body.push_back(std::move(nested));
                continue;
            }
            // `#asm` is a STATEMENT, not a comptime control directive -- see the
            // matching case in parseComptimeBody. Selecting an `#asm` body by
            // type is the main reason to write `#switch (T)` around one, so a
            // case body that cannot hold it makes the construct much less
            // useful than the grammar promises.
            if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("asm")) {
                auto asmNode = parseAsmBlock();
                if (!asmNode) break;
                clause.body.push_back(std::move(asmNode));
                continue;
            }
            // A `default:` arm that `#assert`s an unsupported case is one of
            // the most natural things to write in a type switch.
            if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("assert")) {
                auto node = parseAssertDirective();
                if (!node) break;
                clause.body.push_back(std::move(node));
                continue;
            }

            if (matchKeyword("return")) {
                Token returnTok = previous;
                if (matchPunct(";")) {
                    auto node = Node::makeReturnStmt(nullptr);
                    setLoc(node, returnTok);
                    clause.body.push_back(std::move(node));
                } else {
                    auto expr = parseExpression(0);
                    if (!expectPunct(";")) break;
                    auto node = Node::makeReturnStmt(std::move(expr));
                    setLoc(node, returnTok);
                    clause.body.push_back(std::move(node));
                }
            } else {
                auto stmt = parseStatement();
                if (!stmt) { synchronize(); continue; }
                appendStatement(clause.body, std::move(stmt));
            }
        }

        switchNode->comptimeSwitch.cases.push_back(std::move(clause));
    }

    setLoc(switchNode, tok);
    return switchNode;
}

// ----------------------------------------------------------------------------
// parseAsmBlock
//
// Grammar (core):
//   "#asm" [mode]? constraint_list "{" instr_list "}"
//   mode             := "shim" | "pin"
//   constraint_list  := constraint ("," constraint)*
//   constraint       := ("in"  "(" reg_name ")" expr)
//                     | ("out" "(" reg_name ")" expr)
//                     | ("clobber" "(" reg_name ("," reg_name)* ")")
//   instr_list       := (instr ";")*
//   instr            := mnemonic (operand ("," operand)*)?
//   operand          := reg_name
//   reg_name         := identifier  (xmm0..xmm15, rax..r15, eax..r15d, ...)
//
// Uses the lexer's token stream (`;` separates instructions ; no FASM-style
// `;` comment or newline-significance). The type checker resolves opcode
// mnemonics against `kInstrTable` and validates operand classes / widths.
// ----------------------------------------------------------------------------

namespace {

// Map a register-name ISymbol to (regClass, index, width). Returns false if
// the symbol doesn't name an x86-64 register the #asm surface understands.
// An #asm integer literal's value with `sign` applied (the lexer emits `-` / `+` as separate
// OPERATOR tokens). Parsed as the full 64-bit pattern, so a u64 spelling is accepted, as
// `MOV r64, imm64` needs; negated, it must fit int64. Returns the diagnostic, empty on
// success; each caller applies its own range (disp32, scale, the instruction's imm size).
static std::string parseAsmInt(const char* text, int sign, int64_t& out) {
    char* endp = nullptr;
    errno = 0;
    const unsigned long long bits = std::strtoull(text, &endp, 0);
    if (errno != 0 || endp == text || *endp != '\0' || *text == '-' || *text == '+')
        return std::string("#asm: malformed integer literal '") + text + "'";
    if (sign >= 0) {
        out = static_cast<int64_t>(bits);
        return "";
    }
    if (bits > (1ull << 63))
        return std::string("#asm: '-") + text + "' is below the 64-bit range";
    out = static_cast<int64_t>(0ull - bits);
    return "";
}

bool resolveAsmReg(ISymbol nameSym, AsmPhysReg& out) {
    const char* s = nameSym.c_str();
    if (!s || !*s) return false;
    auto fill = [&](AsmRegClass cls, uint8_t idx, uint8_t w) {
        out.regClass = cls;
        out.index    = idx;
        out.width    = w;
        out.name     = nameSym;
        return true;
    };

    // XMM (16 bytes) / YMM (32 bytes) / ZMM (64 bytes), 0..31 (16..31 and every zmm need
    // x86-64-v4: the type checker says so). They alias in the physical register file, so the
    // AsmRegClass stays XMM and the width carries the difference: the type check validates the
    // in/out value size against it, and the encoder's vector length comes from it.
    if ((s[0] == 'x' || s[0] == 'y' || s[0] == 'z') && s[1] == 'm' && s[2] == 'm') {
        const char* p = s + 3;
        if (!*p) return false;
        int v = 0;
        for (; *p; ++p) {
            if (*p < '0' || *p > '9') return false;
            v = v * 10 + (*p - '0');
            if (v > 31) return false;
        }
        return fill(AsmRegClass::XMM, (uint8_t)v, s[0] == 'z' ? 64 : s[0] == 'y' ? 32 : 16);
    }
    // k0..k7: the AVX-512 opmask registers (64 bits).
    if (s[0] == 'k' && s[1] >= '0' && s[1] <= '7' && s[2] == 0)
        return fill(AsmRegClass::MASK, (uint8_t)(s[1] - '0'), 8);

    // GPR 64-bit: rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15
    static const struct { const char* n; uint8_t idx; } gpr64[] = {
        {"rax",0},{"rcx",1},{"rdx",2},{"rbx",3},
        {"rsp",4},{"rbp",5},{"rsi",6},{"rdi",7},
    };
    for (auto& e : gpr64) {
        if (nameSym == ISymbol::intern(e.n)) return fill(AsmRegClass::GPR, e.idx, 8);
    }
    if (s[0] == 'r' && s[1] >= '8' && s[1] <= '9' && s[2] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(s[1] - '0'), 8);
    if (s[0] == 'r' && s[1] == '1' && s[2] >= '0' && s[2] <= '5' && s[3] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(10 + s[2] - '0'), 8);

    // GPR 32-bit: eax, ecx, edx, ebx, esp, ebp, esi, edi, r8d..r15d
    static const struct { const char* n; uint8_t idx; } gpr32[] = {
        {"eax",0},{"ecx",1},{"edx",2},{"ebx",3},
        {"esp",4},{"ebp",5},{"esi",6},{"edi",7},
    };
    for (auto& e : gpr32) {
        if (nameSym == ISymbol::intern(e.n)) return fill(AsmRegClass::GPR, e.idx, 4);
    }
    if (s[0] == 'r' && s[1] >= '8' && s[1] <= '9' && s[2] == 'd' && s[3] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(s[1] - '0'), 4);
    if (s[0] == 'r' && s[1] == '1' && s[2] >= '0' && s[2] <= '5' && s[3] == 'd' && s[4] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(10 + s[2] - '0'), 4);

    // GPR 16-bit: ax, cx, dx, bx, sp, bp, si, di, r8w..r15w
    static const struct { const char* n; uint8_t idx; } gpr16[] = {
        {"ax",0},{"cx",1},{"dx",2},{"bx",3},
        {"sp",4},{"bp",5},{"si",6},{"di",7},
    };
    for (auto& e : gpr16) {
        if (nameSym == ISymbol::intern(e.n)) return fill(AsmRegClass::GPR, e.idx, 2);
    }
    if (s[0] == 'r' && s[1] >= '8' && s[1] <= '9' && s[2] == 'w' && s[3] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(s[1] - '0'), 2);
    if (s[0] == 'r' && s[1] == '1' && s[2] >= '0' && s[2] <= '5' && s[3] == 'w' && s[4] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(10 + s[2] - '0'), 2);

    // GPR 8-bit low-byte (REX-visible : al/cl/dl/bl match the low-4 GPRs,
    // spl/bpl/sil/dil are the REX-prefixed variants of ah/ch/dh/bh which
    // we intentionally omit -- they encode as a different GPR register
    // index without REX and are the wrong mental model. r8b..r15b
    // for the extended GPRs). Enables SETcc + MOVZX-to-32/64-bit patterns.
    static const struct { const char* n; uint8_t idx; } gpr8[] = {
        {"al",0},{"cl",1},{"dl",2},{"bl",3},
        {"spl",4},{"bpl",5},{"sil",6},{"dil",7},
    };
    for (auto& e : gpr8) {
        if (nameSym == ISymbol::intern(e.n)) return fill(AsmRegClass::GPR, e.idx, 1);
    }
    if (s[0] == 'r' && s[1] >= '8' && s[1] <= '9' && s[2] == 'b' && s[3] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(s[1] - '0'), 1);
    if (s[0] == 'r' && s[1] == '1' && s[2] >= '0' && s[2] <= '5' && s[3] == 'b' && s[4] == 0)
        return fill(AsmRegClass::GPR, (uint8_t)(10 + s[2] - '0'), 1);

    // ah/ch/dh/bh omitted deliberately -- see the 8-bit block above.
    return false;
}

} // anonymous

std::unique_ptr<Node> Parser::parseAsmBlock() {
    Token directiveTok = current;
    advance();  // consume "#asm" directive token

    // Optional mode marker (`shim` or `pin`).
    AsmMode mode = AsmMode::SHIM;
    if (current.type == Token::Type::IDENTIFIER) {
        if (current.lexeme == ISYM("shim")) {
            mode = AsmMode::SHIM;
            advance();
        } else if (current.lexeme == ISYM("pin")) {
            mode = AsmMode::PIN;
            advance();
        }
        // Otherwise the identifier is the first constraint kind ; fall through.
    }

    // Constraint list (comma-separated). Each constraint is
    // in/out/clobber/memread/memwrite.
    std::vector<AsmConstraint> constraints;
    while (current.type == Token::Type::IDENTIFIER &&
           (current.lexeme == ISYM("in") ||
            current.lexeme == ISYM("out") ||
            current.lexeme == ISYM("clobber") ||
            current.lexeme == ISYM("memread") ||
            current.lexeme == ISYM("memwrite"))) {
        AsmConstraintKind kind =
            current.lexeme == ISYM("in")       ? AsmConstraintKind::In       :
            current.lexeme == ISYM("out")      ? AsmConstraintKind::Out      :
            current.lexeme == ISYM("clobber")  ? AsmConstraintKind::Clobber  :
            current.lexeme == ISYM("memread")  ? AsmConstraintKind::MemRead  :
                                                  AsmConstraintKind::MemWrite;
        advance();
        if (!expectPunct("(")) return Node::makeError();

        if (kind == AsmConstraintKind::MemRead || kind == AsmConstraintKind::MemWrite) {
            // `memread(base_ptr, byte_count)` /
            // `memwrite(base_ptr, byte_count)`. Base is any expression that
            // resolves to a pointer at type-check time ; byte-count is a
            // non-negative integer literal (per-block bookkeeping only --
            // there's no reg allocation surface for it). Both are threaded
            // into the AsmBlockPayload so MemorySSA can degrade from the
            // opaque wildcard-clobber fallback to a precise access record.
            auto base = parseExpression(0);
            if (!base) return Node::makeError();
            if (!expectPunct(",")) return Node::makeError();
            if (current.type != Token::Type::INT_LITERAL) {
                reportError("#asm: memread/memwrite byte-count must be an integer literal");
                return Node::makeError();
            }
            const char* s = current.lexeme.c_str();
            char* endp = nullptr;
            errno = 0;
            long long v = std::strtoll(s, &endp, 0);
            if (errno != 0 || endp == s || (endp && *endp != '\0') || v < 0) {
                reportError(std::string("#asm: malformed / negative byte-count '") + s + "'");
                return Node::makeError();
            }
            advance();
            if (!expectPunct(")")) return Node::makeError();
            AsmConstraint c;
            c.kind = kind;
            c.physReg = AsmPhysReg{};  // unused for memread / memwrite.
            c.valueExpr = std::move(base);
            c.byteCount = static_cast<int64_t>(v);
            constraints.push_back(std::move(c));
        } else if (kind == AsmConstraintKind::Clobber) {
            // `clobber(reg, reg, ...)`, and `memory` among them
            while (true) {
                if (current.type != Token::Type::IDENTIFIER) {
                    reportError("#asm: expected register name in clobber()");
                    return Node::makeError();
                }
                if (current.lexeme == ISYM("memory")) {
                    advance();
                    AsmConstraint c;
                    c.kind = AsmConstraintKind::ClobberMemory;
                    c.physReg = AsmPhysReg{};
                    c.valueExpr = nullptr;
                    constraints.push_back(std::move(c));
                    if (!matchPunct(",")) break;
                    continue;
                }
                AsmPhysReg reg;
                if (!resolveAsmReg(current.lexeme, reg)) {
                    reportError(std::string("#asm: unknown register '") +
                                current.lexeme.c_str() + "' in clobber()");
                    return Node::makeError();
                }
                advance();
                AsmConstraint c;
                c.kind = AsmConstraintKind::Clobber;
                c.physReg = reg;
                c.valueExpr = nullptr;
                constraints.push_back(std::move(c));
                if (!matchPunct(",")) break;
            }
            if (!expectPunct(")")) return Node::makeError();
        } else {
            // `in(reg, expr)` or `out(reg, lvalue)` -- GCC-style single-paren
            // grouping. We don't use the Phorm-ish `in(reg) expr` shape
            // because `expr` parses via parseExpression(0), which would
            // greedily consume the following `{ ... }` as a struct literal
            // (Phorm: `Ident { ... }` = struct init), breaking the asm
            // block boundary.
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("#asm: expected register name");
                return Node::makeError();
            }
            AsmPhysReg reg;
            if (!resolveAsmReg(current.lexeme, reg)) {
                reportError(std::string("#asm: unknown register '") +
                            current.lexeme.c_str() + "'");
                return Node::makeError();
            }
            advance();
            if (!expectPunct(",")) return Node::makeError();
            auto expr = parseExpression(0);
            if (!expr) return Node::makeError();
            if (!expectPunct(")")) return Node::makeError();
            AsmConstraint c;
            c.kind = kind;
            c.physReg = reg;
            c.valueExpr = std::move(expr);
            constraints.push_back(std::move(c));
        }

        if (!matchPunct(",")) break;
    }

    // Inner instruction list inside `{ ... }`. `;` terminates each
    // instruction.
    if (!expectPunct("{")) return Node::makeError();

    // Stack-local declarations. Zero or more `local <type> <name>;` lines
    // preceding the first instruction. Reserve slots in the host frame
    // via a per-block name -> slot mapping the type-checker builds.
    std::vector<AsmLocal> locals;
    while (current.type == Token::Type::IDENTIFIER &&
           current.lexeme == ISYM("local")) {
        advance();
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("#asm: expected type name after 'local'");
            return Node::makeError();
        }
        ISymbol typeName = current.lexeme;
        advance();
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("#asm: expected identifier after local type");
            return Node::makeError();
        }
        AsmLocal loc;
        loc.name = current.lexeme;
        loc.typeName = typeName;
        locals.push_back(loc);
        advance();
        if (!expectPunct(";")) return Node::makeError();
    }

    std::vector<AsmInstr> instructions;
    while (current.type != Token::Type::RBRACE) {
        if (current.type == Token::Type::END_OF_FILE) {
            reportError("#asm: unclosed '{' at end of file");
            return Node::makeError();
        }
        if (current.type != Token::Type::IDENTIFIER) {
            reportError(std::string("#asm: expected opcode mnemonic, got '") +
                        current.lexeme.c_str() + "'");
            return Node::makeError();
        }
        AsmInstr instr;
        // `lock` prefixes the mnemonic that follows. Not a standalone
        // instruction and not a separate Op: locking is one bit on the
        // encoding of the instruction it precedes, which is why the encoder
        // models it as FLAG_LOCK rather than as LOCK_* opcode rows.
        // Case-insensitive: `#asm` mnemonics are written either way
        // (`MOV` / `mov`), and `lock` is part of that same surface.
        if (asmNameIs(current.lexeme.c_str(), "lock")) {
            const int lockLine = current.line;
            const int lockCol  = current.column;
            advance();
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("#asm: 'lock' must be followed by an instruction "
                            "mnemonic");
                return Node::makeError();
            }
            instr.hasLockPrefix = true;
            instr.line   = lockLine;
            instr.column = lockCol;
        }
        instr.opMnemonic = current.lexeme;
        if (!instr.hasLockPrefix) {
            instr.line   = current.line;
            instr.column = current.column;
        }
        advance();
        // Label definition `<name>:`. Recognised whenever an
        // identifier is followed by ':' at the start of an asm-block
        // statement. Empty operand list, no trailing ';' required
        // (the colon terminates the label). The type checker validates
        // uniqueness ; emit / interpreter turn it into a MachBuffer
        // bind / instruction-index sentinel.
        if (current.type == Token::Type::COLON) {
            advance();
            instr.isLabelDef = true;
            instructions.push_back(std::move(instr));
            continue;
        }
        // Operand list -- zero or more comma-separated registers, terminated by ';'.
        if (current.type != Token::Type::SEMICOLON && !parseAsmOperandList(instr))
            return Node::makeError();
        if (!expectPunct(";")) return Node::makeError();
        instructions.push_back(std::move(instr));
    }
    if (!expectPunct("}")) return Node::makeError();

    auto node = Node::makeAsmBlock(mode, std::move(constraints),
                                   std::move(instructions), std::move(locals));
    setLoc(node, directiveTok);
    return node;
}

bool Parser::parseAsmOperandList(AsmInstr& instr) {
            // An AVX-512 write mask on the destination, `zmm1{k2}` or `[mem]{k2}` (a masked
            // store), and a register destination's zeroing, `{z}` (the type checker refuses it
            // on a store, whose mask merges).
            auto parseWriteMask = [&]() -> bool {
                if (instr.operands.size() != 1 || !matchPunct("{")) return true;
                AsmPhysReg k;
                if (current.type != Token::Type::IDENTIFIER || !resolveAsmReg(current.lexeme, k) ||
                    k.regClass != AsmRegClass::MASK || k.index == 0) {
                    reportError("#asm: a write mask is one of {k1} .. {k7} (k0 means no mask)");
                    return false;
                }
                instr.writeMask = static_cast<int8_t>(k.index);
                advance();
                if (!expectPunct("}")) return false;
                if (matchPunct("{")) {
                    if (current.type != Token::Type::IDENTIFIER || !asmNameIs(current.lexeme.c_str(), "z")) {
                        reportError("#asm: after a write mask, only {z} (zeroing) may follow");
                        return false;
                    }
                    instr.zeroMasking = true;
                    advance();
                    if (!expectPunct("}")) return false;
                }
                return true;
            };
            while (true) {
                AsmOperand op;
                // Optional source-width prefix : `byte [mem]` / `word [mem]`
                // / `dword [mem]` / `qword [mem]`. Required for operands
                // whose native width can't be inferred from the paired
                // register operand -- e.g. MOVZX/MOVSX from a memory
                // source, where the destination register width (r32/r64)
                // doesn't pin down whether the source is 1 or 2 bytes.
                // Consumed lazily : if the next token isn't LSQUARE, the
                // keyword was mis-used ; there's no valid non-mem operand
                // that starts with `byte`/`word`/`dword`/`qword`, so we
                // reject cleanly.
                uint8_t memWidthPrefix = 0;
                if (current.type == Token::Type::IDENTIFIER) {
                    const char* s = current.lexeme.c_str();
                    uint8_t w = 0;
                    if      (std::strcmp(s, "byte")  == 0) w = 1;
                    else if (std::strcmp(s, "word")  == 0) w = 2;
                    else if (std::strcmp(s, "dword") == 0) w = 4;
                    else if (std::strcmp(s, "qword") == 0) w = 8;
                    if (w != 0) {
                        advance();
                        if (current.type != Token::Type::LSQUARE) {
                            reportError(std::string("#asm: '") + s +
                                        "' size prefix must be followed by a "
                                        "memory operand '[...]'");
                            return false;
                        }
                        memWidthPrefix = w;
                    }
                }
                // Segment override : `fs:[...]` / `gs:[...]`. A property of
                // THIS operand's addressing, so it is parsed here rather than
                // as an instruction-level prefix like `lock`. Thread-local
                // storage reads the TCB through gs (Win64) / fs (SysV), which
                // is what makes this reachable from source at all.
                // Consume-then-require rather than peek: the parser has only
                // single-token lookahead, and a bare `fs` / `gs` is not a
                // legal operand in any case (segment registers are not
                // operands here), so committing on the name loses nothing.
                uint8_t memSegOverride = 0;
                if (current.type == Token::Type::IDENTIFIER) {
                    const char* s = current.lexeme.c_str();
                    uint8_t seg = 0;
                    if      (asmNameIs(s, "fs")) seg = 0x64;
                    else if (asmNameIs(s, "gs")) seg = 0x65;
                    if (seg != 0) {
                        std::string segName = s;
                        advance();   // segment name
                        if (!matchPunct(":")) {
                            reportError("#asm: '" + segName +
                                        "' is a segment register and is only "
                                        "valid as a '" + segName +
                                        ":[...]' address prefix");
                            return false;
                        }
                        if (current.type != Token::Type::LSQUARE) {
                            reportError("#asm: '" + segName +
                                        ":' must be followed by a memory "
                                        "operand '[...]'");
                            return false;
                        }
                        memSegOverride = seg;
                    }
                }
                // Memory operand form `[base + index*scale + disp]`. `base` is a required
                // GPR (must be a declared `in()` input) ; `index` is
                // optional (also declared input GPR) ; `scale` is
                // 1/2/4/8 ; `disp` is a signed int32 (default 0). All
                // parts are order-agnostic between `+` separators except
                // `base` must appear first. Routes at IRGen time to
                // existing memory-form IR opcodes (MULSS_RM etc.).
                if (current.type == Token::Type::LSQUARE) {
                    if (!parseAsmMemOperand(op, memWidthPrefix, memSegOverride)) return false;
                    instr.operands.push_back(op);
                    if (!parseWriteMask()) return false;
                    if (!matchPunct(",")) break;
                    continue;
                }
                // The asm-body operand list accepts integer literals
                // alongside register identifiers
                // (PSHUFD's imm8, PALIGNR's shift count, etc.). Support
                // the same forms as the regular Phorm INT_LITERAL :
                //   - optional leading sign (`+` / `-`)
                //   - decimal (`5`, `123`)
                //   - hex (`0x1F`, `0XFF`)
                //   - any 64-bit pattern (parseAsmInt)
                // Range-check against the op's expected imm-size happens
                // in the type check ; the parser accepts any 64-bit value.
                // The sign is an OPERATOR token, as in a memory operand.
                int sign = 1;
                if (matchOperator("-")) {
                    sign = -1;
                } else {
                    matchOperator("+");
                }
                if (current.type == Token::Type::INT_LITERAL) {
                    int64_t v = 0;
                    const std::string bad = parseAsmInt(current.lexeme.c_str(), sign, v);
                    if (!bad.empty()) { reportError(bad); return false; }
                    op.kind = AsmOperandKind::IMM;
                    op.imm  = v;
                } else if (sign == -1) {
                    // Saw `-` but no INT_LITERAL follows.
                    reportError("#asm: '-' must be followed by an integer literal");
                    return false;
                } else if (current.type == Token::Type::IDENTIFIER) {
                    AsmPhysReg reg;
                    if (resolveAsmReg(current.lexeme, reg)) {
                        op.kind = AsmOperandKind::REG;
                        op.reg = reg;
                    } else {
                        // An unresolved identifier in operand
                        // position is a LABEL reference (jump target).
                        // The type checker validates (a) the enclosing
                        // instruction is a jump, and (b) the referenced
                        // label is defined in this block. Deferring the
                        // register-vs-label decision to type-check keeps
                        // the parser free of an ISA-specific jump list.
                        op.kind = AsmOperandKind::LABEL;
                        op.label = current.lexeme;
                    }
                } else {
                    reportError("#asm: expected register or integer literal in operand list");
                    return false;
                }
                instr.operands.push_back(op);
                advance();
                if (op.kind == AsmOperandKind::REG && !parseWriteMask()) return false;
                if (!matchPunct(",")) break;
            }
            return true;
}

// Memory operand form `[base + index*scale + disp]` (see the caller).
bool Parser::parseAsmMemOperand(AsmOperand& op, uint8_t memWidthPrefix, uint8_t memSegOverride) {
                {
                    // Optional `* scale` after an index register: 1/2/4/8. `*`
                    // is lexed as OPERATOR -- matchOperator, not POINTER_DECL
                    // (the type-decl `*`). False = an error was reported.
                    auto parseMemScale = [&]() -> bool {
                        if (!matchOperator("*")) return true;
                        if (current.type != Token::Type::INT_LITERAL) {
                            reportError("#asm: '*' must be followed by 1/2/4/8 scale");
                            return false;
                        }
                        int64_t sv = 0;
                        const std::string bad = parseAsmInt(current.lexeme.c_str(), 1, sv);
                        if (!bad.empty()) { reportError(bad); return false; }
                        if (sv != 1 && sv != 2 && sv != 4 && sv != 8) {
                            reportError("#asm: memory-operand scale must be 1, 2, 4, or 8");
                            return false;
                        }
                        op.mem.scale = static_cast<uint8_t>(sv);
                        advance();
                        return true;
                    };
                    advance();
                    // First term is EITHER a base register (GPR) OR a
                    // stack-local name declared with `local <type> name`
                    // at the top of the block. If resolveAsmReg fails,
                    // stash the identifier as a localName reference and
                    // defer resolution to the type-checker + IRGen ; a
                    // dangling name that doesn't match any declared
                    // local surfaces as a type-check error there.
                    op.kind = AsmOperandKind::MEM;
                    op.mem = {};
                    op.mem.width = memWidthPrefix;
                    op.mem.segOverride = memSegOverride;
                    // Absolute form: the operand opens with a NUMBER, so there
                    // is no base register (`gs:[0x1480 + 8*rcx]`, the shape a
                    // TCB slot read needs). The encoder spends SIB.base=101 on
                    // this, which is a different encoding from base=rax -- not
                    // the same one with a zero in it.
                    if (current.type == Token::Type::INT_LITERAL) {
                        op.mem.hasBase = false;
                        // Fall through to the term loop below, which reads this
                        // number as the displacement and any `+ idx*scale`
                        // after it.
                    } else {
                    if (current.type != Token::Type::IDENTIFIER) {
                        reportError("#asm: memory operand must start with a base "
                                    "register, a local name, or an absolute "
                                    "displacement");
                        return false;
                    }
                    AsmPhysReg baseReg;
                    const bool isReg = resolveAsmReg(current.lexeme, baseReg);
                    if (isReg && baseReg.regClass != AsmRegClass::GPR) {
                        reportError(std::string("#asm: memory-operand base '") +
                                    current.lexeme.c_str() + "' must be a GPR");
                        return false;
                    }
                    if (isReg) {
                        op.mem.base = baseReg;
                    } else {
                        op.mem.localName = current.lexeme;
                    }
                    advance();
                    // `[r14*8]`: a scaled register first is the INDEX of a
                    // base-less operand -- the absolute form with a zero
                    // displacement (clang's `leal (,%r14,8)`), not a base.
                    if (isReg && current.type == Token::Type::OPERATOR &&
                        std::strcmp(current.lexeme.c_str(), "*") == 0) {
                        op.mem.hasBase = false;
                        op.mem.base = {};
                        op.mem.index = baseReg;
                        op.mem.hasIndex = true;
                        if (!parseMemScale()) return false;
                    }
                    }  // end of the has-a-base branch
                    // Optional additional terms : `+ index*scale`, `+ disp`,
                    // `- disp`. Loop until we see `]`. For the absolute form
                    // the FIRST term is the displacement, read by this same
                    // loop, so nothing above needed to consume it.
                    while (current.type != Token::Type::RSQUARE) {
                        int termSign = 1;
                        // The absolute form's FIRST term carries no sign
                        // (`[0x1480 + 8*rcx]`), so accept a bare leading
                        // literal once; every later term still needs its
                        // `+` / `-`.
                        if (!op.mem.hasBase && op.mem.disp == 0 &&
                            current.type == Token::Type::INT_LITERAL) {
                            int64_t v = 0;
                            const std::string bad = parseAsmInt(current.lexeme.c_str(), 1, v);
                            if (!bad.empty()) { reportError(bad); return false; }
                            if (v < INT32_MIN || v > INT32_MAX) {
                                reportError("#asm: memory-operand disp out of int32 range");
                                return false;
                            }
                            op.mem.disp = static_cast<int32_t>(v);
                            advance();
                            continue;
                        }
                        // `+` / `-` are lexed as Type::OPERATOR (see
                        // getSymbolicDispatch : all CallableRegistry
                        // operator lexemes route to OPERATOR ; the
                        // built-in PLUS/MINUS types aren't emitted by
                        // the lexer at all). Use `matchOperator` -- the
                        // parser's canonical operator match+advance
                        // helper -- instead of hand-rolling the token
                        // + lexeme comparison.
                        if (matchOperator("-")) {
                            termSign = -1;
                        } else if (!matchOperator("+")) {
                            reportError("#asm: expected '+' / '-' / ']' inside memory operand");
                            return false;
                        }
                        // Term is either an integer (disp) or a register
                        // (possibly * scale).
                        if (current.type == Token::Type::INT_LITERAL) {
                            int64_t signed_v = 0;
                            const std::string bad = parseAsmInt(current.lexeme.c_str(), termSign, signed_v);
                            if (!bad.empty()) { reportError(bad); return false; }
                            if (signed_v < INT32_MIN || signed_v > INT32_MAX) {
                                reportError("#asm: memory-operand disp out of int32 range");
                                return false;
                            }
                            op.mem.disp = static_cast<int32_t>(signed_v);
                            advance();
                        } else if (current.type == Token::Type::IDENTIFIER) {
                            if (termSign == -1) {
                                reportError("#asm: index register cannot be negated");
                                return false;
                            }
                            AsmPhysReg idxReg;
                            if (!resolveAsmReg(current.lexeme, idxReg) ||
                                (idxReg.regClass != AsmRegClass::GPR &&
                                 idxReg.regClass != AsmRegClass::XMM)) {
                                // GPR indices are the common case (SIB
                                // addressing) ; XMM indices are VSIB, used
                                // by the VPGATHER family. The op-
                                // level validation (which mnemonic accepts
                                // VSIB) happens at type-check when the
                                // instruction dispatches ; the parser is
                                // permissive here so we don't need a
                                // context-sensitive whitelist.
                                reportError(std::string("#asm: memory-operand index '") +
                                            current.lexeme.c_str() + "' must be a GPR or XMM/YMM");
                                return false;
                            }
                            if (op.mem.hasIndex) {
                                reportError("#asm: memory operand accepts at most one index register");
                                return false;
                            }
                            op.mem.index = idxReg;
                            op.mem.hasIndex = true;
                            advance();
                            if (!parseMemScale()) return false;
                        } else {
                            reportError("#asm: expected register or integer literal in memory operand");
                            return false;
                        }
                    }
                    // Consume the `]`.
                    advance();
                }
                return true;
}

// `#assert(expr)` / `#assert(expr, "msg")` (a compile-time assertion, into `out`), `#trait "NAME"`
// (a user-defined trait) or `#addTrait Type "NAME"` / `#addTrait<T> Type<T> "NAME"` (a type
// marked): the directives a statement list and the top level take alike. False, with nothing
// consumed, for any other token.
bool Parser::parseAssertOrTraitDirective(std::vector<std::unique_ptr<Node>>& out, bool inBody) {
    if (current.type != Token::Type::DIRECTIVE) return false;
    if (current.lexeme == ISYM("assert")) {
        auto node = parseAssertDirective();
        if (node) out.push_back(std::move(node));
        return true;
    }
    if (current.lexeme == ISYM("trait")) {
        advance();  // consume "trait"
        std::string traitErr = parseTraitDirective();
        if (!traitErr.empty()) reportError(traitErr);
        return true;
    }
    if (current.lexeme == ISYM("addTrait")) {
        advance();  // consume "addTrait"
        if (auto call = inBody ? parseAddTraitToValue() : nullptr) {
            out.push_back(std::move(call));
            return true;
        }
        std::string addTraitErr = parseAddTraitDirective();
        if (!addTraitErr.empty()) reportError(addTraitErr);
        return true;
    }
    return false;
}

// A directive in a statement list, parsed into `out`: `#asm`, `#if`, `#switch`, `#assert`,
// `#trait`, `#addTrait`, or an unknown one reported (and skipped, so no loop spins on it). False,
// with nothing consumed, when the current token is none of these. Every statement list takes
// them -- a block's, a switch case's, a block expression's: a case body that went straight to
// parseStatement parsed an `#if`'s untaken branch as code.
bool Parser::parseStatementDirective(std::vector<std::unique_ptr<Node>>& out) {
    if (current.type != Token::Type::DIRECTIVE) return false;
    // #asm out(reg) lv, in(reg) e, clobber(...) { instrs } — post-allocation
    // inline assembly directive.
    if (current.lexeme == ISYM("asm")) {
        auto asmNode = parseAsmBlock();
        if (asmNode) out.push_back(std::move(asmNode));
        return true;
    }
    // #if / #else / #endif inside function bodies — compile-time type branching
    if (current.lexeme == ISYM("if")) {
        auto ifNode = parseComptimeIf();
        if (ifNode) out.push_back(std::move(ifNode));
        return true;
    }
    // #switch (TYPE) { case TYPE: ... default: ... } — compile-time type switch
    if (current.lexeme == ISYM("switch")) {
        auto switchNode = parseComptimeSwitch();
        if (switchNode) out.push_back(std::move(switchNode));
        return true;
    }
    if (parseAssertOrTraitDirective(out, true)) return true;
    // Catch unknown directives in block context to avoid infinite loops. Not in a quote's
    // body, where `#name` is a splice and the statement parser takes it, as it does at the
    // quote's own level.
    if (quoteDepth_ == 0 &&
        current.lexeme != ISYM("return") && current.lexeme != ISYM("run") &&
        current.lexeme != ISYM("inline") && current.lexeme != ISYM("SOB") &&
        current.lexeme != ISYM("return_type")) {
        reportError("Unexpected directive '#" + std::string(current.lexeme.c_str()) + "' in block");
        advance();
        return true;
    }
    return false;
}

std::unique_ptr<Node> Parser::parseBlock() {
    PROFILE("Parser::parseBlock");
    Token openBraceTok = current;  // the '{' token — used to stamp the BLOCK node below
    if (!expectPunct("{")) {
        // Error-recovery: `{` is missing entirely — there's no block to
        // parse. Return an ERROR_NODE so the AST keeps an explicit marker
        // at the expected location for tooling / diagnostics, while still
        // giving the parent a non-null child. Downstream passes ignore
        // ERROR_NODE; the parse error was already reported by expectPunct.
        auto err = Node::makeError();
        setLoc(err, openBraceTok);
        return err;
    }

    auto block = Node::makeBlock({});
    setLoc(block, openBraceTok);

    // Hygiene -- every BLOCK opens a fresh lexical scope. Push a
    // scope ID; identifiers and bindings parsed in the body get tagged
    // with this scope (plus any enclosing). Guard pops on exit.
    HygieneScopeGuard scope(*this);

    while (!matchPunct("}")) {
        if (current.type == Token::Type::END_OF_FILE) {
            reportError("Unexpected EOF in block");
            // The `{` was found and some statements may have been parsed —
            // return the partial BLOCK so tools see what we got before EOF.
            return block;
        }

        if (parseStatementDirective(block->block.statements)) continue;
        if (current.lexeme == ISYM("return")) {
            Token tok = current;
            bool toCaller = current.type == Token::Type::DIRECTIVE;
            advance();  // consume "return" / "#return"
            auto node = parseReturnTail(tok, toCaller);
            bool broken = node->kind == NodeKind::ERROR_NODE;
            block->block.statements.push_back(std::move(node));
            // The ERROR_NODE marker keeps the location in the tree; we can't confidently
            // continue parsing statements after a broken return, so the block ends here.
            if (broken) return block;
        }
        else {
            auto stmt = parseStatement();
            if (!stmt) {
                // Error recovery: skip to next statement boundary or closing brace
                synchronize();
                continue;
            }
            appendStatement(block->block.statements, std::move(stmt));
        }
    }

    return block;
}

std::unique_ptr<Node> Parser::parseBlockExprBody() {
    // '{' already consumed - parse statements until '}'
    auto blockExpr = Node::makeBlockExpr({});

    while (!matchPunct("}")) {
        if (current.type == Token::Type::END_OF_FILE) {
            reportError("Unexpected EOF in block expression");
            // Return the partial block rather than null — its start/end
            // positions are still useful for tooling and the invariant
            // that callers never see null children stays intact.
            return blockExpr;
        }

        if (parseStatementDirective(blockExpr->blockExpr.statements)) continue;
        auto stmt = parseStatement();
        if (!stmt) {
            // Error recovery: skip to next statement boundary or closing brace
            synchronize();
            continue;
        }
        appendStatement(blockExpr->blockExpr.statements, std::move(stmt));
    }

    return blockExpr;
}

// Harvest a CONCRETELY-pruned struct-body `#if` into the struct's flat field table.
//
// Callable only on the concrete path, where parseComptimeIf resolved the condition at
// parse time and parsed only the taken arm: every declaration and every alias still
// present in the tree is therefore live, and no condition is re-evaluated here. The
// recursion is for `#elseif`, which parseComptimeIf expresses as a chained COMPTIME_IF
// inside the previous arm's else block rather than as a flat arm list.
//
// Distinct from `TypeRegistry::flattenFieldDecls`, which serves the GENERIC path: that
// one has to fold each condition under a specialization's bindings and hands back
// borrowed pointers, where this one consumes an already-decided tree and MOVES the
// declarations into the struct's own field list.
static void drainConcreteComptimeFields(
        Node& cif,
        TypeInfo::Fields& fields,
        std::vector<std::unique_ptr<Node>>& fieldDecls,
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& typeAliases) {
    Node* arms[2] = { cif.comptimeIf.thenBranch.get(), cif.comptimeIf.elseBranch.get() };
    for (Node* arm : arms) {
        if (!arm) continue;
        for (const auto& a : arm->block.typeAliases) typeAliases.push_back(a);
        for (auto& st : arm->block.statements) {
            if (!st) continue;
            if (st->kind == NodeKind::COMPTIME_IF) {
                drainConcreteComptimeFields(*st, fields, fieldDecls, typeAliases);
                continue;
            }
            if (!Node::isDeclaring(*st)) continue;
            fields.push_back(Node::declName(*st), Node::declType(*st), 0);
            fieldDecls.push_back(st->kind == NodeKind::FIELD_DECL
                                     ? std::move(st)
                                     : Node::makeFieldDeclFromVarDecl(*st));
        }
    }
}

std::unique_ptr<Node> Parser::parseBlockExpr() {
    Token startTok = current;
    if (!expectPunct("{")) return makeErrorAt(startTok);
    return parseBlockExprBody();
}

std::unique_ptr<Node> Parser::parseStatement() {
    compile_timing::ParseScope _ps(compile_timing::ParsePhase::Stmt);  // top-level only (nested=no-op)
    // Thin wrapper: capture the first token before dispatching so every
    // statement ends up with a source location even when the inner parser
    // didn't stamp one itself. Individual sites that already set a specific
    // keyword location win because we only fill in the gap (line == 0).
    // parseStatementBody upholds the non-null invariant — result is always
    // a real Node (possibly an ERROR_NODE placeholder on malformed input).
    Token startTok = current;
    auto result = parseStatementBody();
    if (result->line == 0) setLoc(result, startTok);
    return result;
}

// `unless` / `until`: the condition, negated, at the condition's own position.
static std::unique_ptr<Node> negatedCondition(std::unique_ptr<Node> condition) {
    const SourceLocation at = condition->getLocation();
    auto negated = Node::makeUnary(ISYM("!"), std::move(condition));
    negated->setLocation(at.startLine, at.startColumn, at.endLine, at.endColumn);
    negated->sourceId = at.sourceId;
    return negated;
}

std::unique_ptr<Node> Parser::parseStatementBody() {
    PROFILE("Parser::parseStatement");
    // Standalone block (statement context) - check FIRST before any lookahead
    // This must be before type lookahead to avoid conflicts with struct literals
    if (current.type == Token::Type::LBRACE) {
        return parseBlock();  // No semicolon required after blocks
    }

    // `name: for ...` / `while` / `do` / `until`: a labeled loop, which `break name;` and
    // `continue name;` inside it name. An identifier, a colon and a loop keyword, else nothing
    // here is consumed.
    if (current.type == Token::Type::IDENTIFIER) {
        const ParserCheckpoint sv = checkpoint();
        const Token labelTok = current;
        advance();
        bool labeled = false;
        if (current.lexeme == ISYM(":")) {
            advance();
            labeled = current.type == Token::Type::KEYWORD &&
                      (current.lexeme == sym::KW_FOR || current.lexeme == sym::KW_WHILE ||
                       current.lexeme == sym::KW_DO || current.lexeme == sym::KW_UNTIL);
        }
        if (labeled) {
            rejectBuiltinTypeName(labelTok.lexeme, labelTok, "loop label");
            auto loop = parseStatementBody();
            // A `for` whose first part declares several names is the last statement of their block.
            Node* labelled = loop.get();
            if (labelled && labelled->kind == NodeKind::BLOCK && !labelled->block.statements.empty())
                labelled = labelled->block.statements.back().get();
            ISymbol* label = labelled ? labelled->loopLabel() : nullptr;
            if (!label) {
                reportErrorAt(labelTok, "a label names a loop: `name: for ...`, `while`, `do` or `until`");
                return loop ? std::move(loop) : makeErrorAt(labelTok);
            }
            *label = labelTok.lexeme;
            return loop;
        }
        rewind(sv);
    }

    // `#from` sits at the very top because every other directive-shaped branch
    // below (the quote splice, the `#SOB` type lookahead) would claim the token
    // first. This is the arm a `#from` nested in a `#if` body reaches, via
    // parseComptimeBody -> parseStatement; the top-level one is in parse().
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("from")) {
        advance();  // consume "from"; parseFromBlock reads `previous`
        return parseFromBlock();
    }

    // `threadlocal` is a GLOBAL storage modifier. A local is already
    // per-invocation, so a threadlocal local has no meaning to give it. Caught
    // here rather than left to the type lookahead, which would otherwise fail
    // with an unrelated "expected expression" naming nothing useful.
    if (current.isKeyword(sym::KW_THREADLOCAL)) {
        Token tlTok = current;
        reportError("'threadlocal' is a modifier on a global variable; a local "
                    "is already per-invocation. Move the declaration to file "
                    "scope, or drop the modifier.");
        synchronize();
        return makeErrorAt(tlTok);
    }

    if (auto splice = tryParseQuoteSpliceStatement()) return splice;
    if (auto decl = tryParseDeclaration()) return decl;
    if (auto decl = tryParseCoroutineOrActor()) return decl;

    if (matchKeyword("function")) {
        return parseFunctionDecl();
    }

    // `constructor` is not a keyword: a constructor is just a function
    // whose name resolves to a type and whose return is that type, declared
    // via the ordinary `function T(...) -> T { ... }` path.

    if (matchKeyword("destructor")) {
        return parseDestructorDecl();
    }

    // No clone declaration: clone = byte-copy + constructor.

    if (matchKeyword("operator")) {
        return parseOperatorDecl();
    }

    if (matchKeyword("yield")) {
        Token yieldTok = previous;
        std::unique_ptr<Node> value = nullptr;
        if (current.type != Token::Type::SEMICOLON) {
            value = parseExpression(0);
        }
        if (!expectPunct(";")) return makeErrorAt(yieldTok);
        return Node::makeYieldStmt(std::move(value));
    }

    if (matchKeyword("if") || matchKeyword("unless")) {
        Token ifTok = previous;
        bool isUnless = (ifTok.lexeme == sym::KW_UNLESS);
        if (!expectPunct("(")) return makeErrorAt(ifTok);
        auto condition = parseExpression(0);  // invariant: never null
        if (!expectPunct(")")) return makeErrorAt(ifTok);
        std::unique_ptr<Node> thenBranch = (current.type == Token::Type::LBRACE)
            ? parseBlock() : parseStatement();
        // parseStatement can still return null on a malformed stmt context
        // (e.g. `if (c);` with just a ';'). IfStmt requires a then-branch;
        // substitute ERROR_NODE so the AST stays walkable.
        if (!thenBranch) thenBranch = makeErrorAt(current);
        std::unique_ptr<Node> elseBranch = nullptr;
        if (matchKeyword("else")) {
            elseBranch = (current.type == Token::Type::LBRACE)
                ? parseBlock() : parseStatement();
            if (!elseBranch) elseBranch = makeErrorAt(current);
        }
        if (isUnless) condition = negatedCondition(std::move(condition));
        return Node::makeIfStmt(std::move(condition), std::move(thenBranch), std::move(elseBranch));
    }

    if (matchKeyword("while") || matchKeyword("until")) {
        Token whileTok = previous;
        bool isUntil = (whileTok.lexeme == sym::KW_UNTIL);
        if (!expectPunct("(")) return makeErrorAt(whileTok);
        auto condition = parseExpression(0);
        if (!expectPunct(")")) return makeErrorAt(whileTok);
        auto body = (current.type == Token::Type::LBRACE) ? parseBlock() : parseStatement();
        if (!body) body = makeErrorAt(current);
        if (isUntil) condition = negatedCondition(std::move(condition));
        return Node::makeWhileStmt(std::move(condition), std::move(body));
    }

    if (matchKeyword("do")) {
        Token doTok = previous;
        auto body = (current.type == Token::Type::LBRACE) ? parseBlock() : parseStatement();
        if (!body) body = makeErrorAt(current);
        if (matchKeyword("while") || matchKeyword("until")) {
            bool isUntil = (previous.lexeme == sym::KW_UNTIL);
            if (!expectPunct("(")) return makeErrorAt(doTok);
            auto condition = parseExpression(0);
            if (!expectPunct(")")) return makeErrorAt(doTok);
            if (!expectPunct(";")) return makeErrorAt(doTok);
            if (isUntil) condition = negatedCondition(std::move(condition));
            return Node::makeDoStmt(std::move(condition), std::move(body));
        }
        else {
            reportError("Expected while or until after do body");
            return makeErrorAt(doTok);
        }
    }

    if (matchKeyword("for")) {
        if (current.type == Token::Type::LPAREN && parenthesizedForIsCStyle()) {
            return parseCStyleFor();
        }
        else {
            return parseContainerFor();
        }
    }

    if (matchKeyword("enum") || matchKeyword("union")) return parseEnumDecl();
    if (matchKeyword("struct")) return parseStructDecl();

    // `break;` / `continue;` act on the innermost loop, `break name;` / `continue name;` on the
    // enclosing loop labeled `name:`.
    if (matchKeyword("break")) {
        Token kwTok = previous;
        ISymbol label;
        if (current.type == Token::Type::IDENTIFIER) { label = current.lexeme; advance(); }
        if (!expectPunct(";")) return makeErrorAt(kwTok);
        auto node = Node::makeBreakStmt(label, nullptr);
        setLoc(node, kwTok);
        return node;
    }

    if (matchKeyword("continue")) {
        Token kwTok = previous;
        ISymbol label;
        if (current.type == Token::Type::IDENTIFIER) { label = current.lexeme; advance(); }
        if (!expectPunct(";")) return makeErrorAt(kwTok);
        auto node = Node::makeContinueStmt(label);
        setLoc(node, kwTok);
        return node;
    }

    if (matchKeyword("fallthrough")) {
        Token kwTok = previous;
        if (!expectPunct(";")) return makeErrorAt(kwTok);
        return Node::makeFallthroughStmt();
    }

    if (current.lexeme == ISYM("return")) {
        Token tok = current;
        bool toCaller = current.type == Token::Type::DIRECTIVE;
        advance();  // consume "return" / "#return"
        return parseReturnTail(tok, toCaller);
    }

    if (matchKeyword("switch")) return parseSwitchStmt();

    if (matchKeyword("with")) {
        ++withObjectDepth;
        auto expr = parseExpression(0);                // the object (never null)
        --withObjectDepth;

        withObjects.push_back(expr.get());
        auto block = parseBlock();                     // never null (may be ERROR_NODE)
        withObjects.pop_back();

        return Node::makeWithStmt(std::move(expr), std::move(block));
    }

    // Not a declaration -> expression statement
    Token exprTok = current;
    auto expr = parseExpression(0);
    // Semicolon is optional if followed by '}' (e.g., last expression in block)
    if (current.type != Token::Type::RBRACE) {
        if (!expectPunct(";")) return makeErrorAt(exprTok);
    } else {
        // Consume optional semicolon before '}'
        matchPunct(";");
    }
    return Node::makeExprStmt(std::move(expr));
}

std::unique_ptr<Node> Parser::parseNameSplice(const std::string& position, bool& bad) {
    bad = false;
    if (quoteDepth_ == 0) return nullptr;
    if (current.type == Token::Type::DOLLAR) {
        Token spliceTok = current;
        advance();  // consume `$`
        if (current.type != Token::Type::IDENTIFIER) {
            reportError("expected identifier after `$` at " + position);
            bad = true;
            return nullptr;
        }
        auto innerIdent = Node::makeIdentifier(current.lexeme);
        setLoc(innerIdent, current);
        advance();  // consume IDENT
        auto splice = Node::makeSpliceExpr(std::move(innerIdent));
        setLoc(splice, spliceTok);
        return splice;
    }
    if (current.type == Token::Type::DIRECTIVE) {
        Token hashTok = current;
        auto innerIdent = Node::makeIdentifier(current.lexeme);
        setLoc(innerIdent, hashTok);
        advance();  // consume the DIRECTIVE
        auto splice = Node::makeSpliceExpr(std::move(innerIdent));
        splice->spliceExpr.mode = SpliceMode::IdentName;
        setLoc(splice, hashTok);
        return splice;
    }
    return nullptr;
}

bool Parser::parseDeclTypeParams(const char* what, std::vector<ISymbol>& typeParams) {
    auto& types = lexer.callables().types();
    advance(); // consume '<'
    lexer.enterTypeContext();
    // A declaration's parameter list takes type params `T` and non-type (value)
    // params `size_t N`, exactly as `function<...>` does.
    //
    // UNLIKE the function form, the two share ONE index space here. A
    // function infers its N from an argument and replays it through a
    // separate value-param channel; a struct is given N explicitly as the
    // Nth thing in `pool<int, 4>`, and specializeGenericType binds
    // arguments positionally as `$0`, `$1`, ... -- an enum's just the same. So a
    // value param must occupy its real position in that list or the bindings will
    // not line up with the arguments.
    valueParamScope_.clear();   // fresh per declaration; no stale leak
    do {
        if (current.lexeme == sym::TYPE_SIZE_T) {
            advance();  // consume 'size_t'
            if (current.type != Token::Type::IDENTIFIER) {
                reportError(std::string("Expected value-parameter name after 'size_t' in ") +
                            what + "<...>");
                lexer.leaveTypeContext();
                return false;
            }
            // Occupies a slot in the SHARED list: registered as a type
            // param so arity and positional binding work uniformly, and
            // in valueParamScope_ so a `T<N>` body resolves N to
            // this position.
            typeParams.push_back(current.lexeme);
            valueParamScope_[current.lexeme] = typeParams.size() - 1;
            typeParamScope_[current.lexeme] = types.getTypeParam(typeParams.size() - 1);
            advance();
        } else if (current.type == Token::Type::IDENTIFIER) {
            typeParams.push_back(current.lexeme);
            typeParamScope_[current.lexeme] = types.getTypeParam(typeParams.size() - 1);
            advance();
        } else {
            reportError(std::string("Expected type parameter name or 'size_t <name>' in ") +
                        what + "<...>");
            lexer.leaveTypeContext();
            return false;
        }
    } while (matchPunct(","));
    if (!match(Token::Type::TYPE_GT)) {
        reportError(std::string("Expected '>' after type parameters in ") + what + "<...>");
        lexer.leaveTypeContext();
        return false;
    }
    lexer.leaveTypeContext();
    return true;
}

// `$T name;`, `#T name;` or `#T #name;` inside a quote body: a var decl whose type
// position is a splice, its carrier attached as the VAR_DECL's typeExpr.
std::unique_ptr<Node> Parser::parseSpliceTypedVarDecl() {
    Token spliceTok = current;
    pendingTypeExpr_.reset();
    TypeInfo::ConstPointer sentinelType = parseType();
    auto typeSplice = std::move(pendingTypeExpr_);
    if (!sentinelType) return makeErrorAt(spliceTok);
    auto vd = parseVarDeclAfterType(sentinelType);
    if (vd) attachTypeSplice(*vd, std::move(typeSplice));
    return vd ? std::move(vd) : makeErrorAt(spliceTok);
}

void Parser::attachTypeSplice(Node& decl, std::unique_ptr<Node> typeSplice) {
    if (!typeSplice || decl.kind != NodeKind::VAR_DECL) return;
    for (auto& sibling : pendingSiblingDecls_.decls) sibling->varDecl.typeExpr = typeSplice->clone();
    decl.varDecl.typeExpr = std::move(typeSplice);
}

// Bare `#x;` / `#@xs;` at statement position: ParseStmt mode, the fill (each element of a
// list's `char*[]`) `parse_stmt`'d at apply time.
std::unique_ptr<Node> Parser::parseStmtSplice(bool isList) {
    Token hashTok = current;
    auto innerIdent = Node::makeIdentifier(current.lexeme);
    setLoc(innerIdent, hashTok);
    advance();  // consume the DIRECTIVE / HASH_AT_IDENT
    advance();  // consume `;`
    std::unique_ptr<Node> splice;
    if (isList) {
        splice = Node::makeSpliceListExpr(std::move(innerIdent));
        splice->spliceListExpr.mode = SpliceMode::ParseStmt;
    } else {
        splice = Node::makeSpliceExpr(std::move(innerIdent));
        splice->spliceExpr.mode = SpliceMode::ParseStmt;
    }
    setLoc(splice, hashTok);
    auto stmt = Node::makeExprStmt(std::move(splice));
    setLoc(stmt, hashTok);
    return stmt;
}

std::unique_ptr<Node> Parser::tryParseQuoteSpliceStatement() {
    // `$T name;` or `Array<$T> name;` statement form
    // inside a quote body. Lookahead distinguishes a splice-bearing
    // var-decl from a plain expression statement `$x;` whose `$x` is
    // a value splice -- only `$IDENT (IDENT|$)` routes through the
    // var-decl path. The actual type-expression building is done by
    // parseType (which stashes the SPLICE_EXPR / TYPE_APPLY carrier on
    // pendingTypeExpr_). The `Array<$T> name;` case enters via the
    // isTypeName path below -- both ultimately read pendingTypeExpr_.
    if (quoteDepth_ > 0 && current.type == Token::Type::DOLLAR) {
        const ParserCheckpoint saved = checkpoint();
        advance();  // consume `$`
        bool isVarDecl = false;
        if (current.type == Token::Type::IDENTIFIER) {
            advance();  // consume the splice IDENT
            isVarDecl = (current.type == Token::Type::IDENTIFIER
                         || current.type == Token::Type::DOLLAR);
        }
        rewind(saved);
        if (isVarDecl) return parseSpliceTypedVarDecl();
    }
    // Parallel `#T name;` disambiguation at statement position. The
    // DIRECTIVE token packs `#T` as a single lexeme -- one-token lookahead
    // distinguishes three shapes:
    //   `#IDENT IDENT`    -> `#T name;` var-decl with type-position splice
    //   `#IDENT #IDENT`   -> `#T #name;` var-decl with type + name splices
    //   `#IDENT ;`        -> bare statement splice; parse_stmt the fill
    //                       at apply time
    //   anything else     -> falls through to expression parsing, which
    //                       reaches parsePrimary's `#IDENT -> SPLICE_EXPR
    //                       (mode=ParseExpr)` arm.
    // Excludes the known expression-position directives (#run, #graft,
    // #return_type, #assert).
    if (quoteDepth_ > 0 && current.type == Token::Type::DIRECTIVE
        && current.lexeme != ISYM("run")
        && current.lexeme != ISYM("graft")
        && current.lexeme != ISYM("return_type")
        && current.lexeme != ISYM("assert")) {
        const ParserCheckpoint saved = checkpoint();
        advance();  // consume DIRECTIVE
        bool isVarDecl = (current.type == Token::Type::IDENTIFIER
                          || current.type == Token::Type::DIRECTIVE);
        bool isStmtSplice = (current.type == Token::Type::SEMICOLON);
        rewind(saved);
        if (isVarDecl) return parseSpliceTypedVarDecl();
        if (isStmtSplice) return parseStmtSplice(/*isList=*/false);
    }
    // `#@xs;` at statement position -- list-splice with ParseStmt mode.
    // Each element of the `char*[]` fill gets `parse_stmt`'d and the
    // results splice in sequence into the enclosing block.
    if (quoteDepth_ > 0 && current.type == Token::Type::HASH_AT_IDENT) {
        const ParserCheckpoint saved = checkpoint();
        advance();  // consume HASH_AT_IDENT
        bool isStmtListSplice = (current.type == Token::Type::SEMICOLON);
        rewind(saved);
        if (isStmtListSplice) return parseStmtSplice(/*isList=*/true);
    }
    return nullptr;
}

std::unique_ptr<Node> Parser::tryParseDeclaration() {
    // Try to disambiguate variable declaration with lookahead
    // VarDecl: type identifier [= expr];
    // We use lookahead: if we see type-name or "auto" followed by identifier, it's a declaration

    // `const auto`: the const goes on the declaration, since no type is written to carry it
    // (parseType reads `const` as part of a type and then wants a type name, not `auto`).
    bool constAuto = false;
    if (current.isKeyword(sym::KW_CONST)) {
        const ParserCheckpoint sv = checkpoint();
        advance();
        if (current.isKeyword(sym::KW_AUTO)) constAuto = true;
        else rewind(sv);
    }

    // Check for "auto" keyword specifically (it's a keyword, not an identifier)
    if (current.lexeme == sym::KW_AUTO && current.isKeyword(sym::KW_AUTO)) {
        // Definitely a VarDecl with auto type
        advance(); // consume "auto"

        if (current.type != Token::Type::IDENTIFIER) {
            reportError("Expected identifier after 'auto'");
            return makeErrorAt(current);
        }

        ISymbol name = current.lexeme;
        advance();

        // Delegate to parseVarDecl with nullptr type (auto).
        // A bare `auto x;` (no initializer) is NOT rejected here: inside a block
        // expression the result var's type can flow from the block's expected
        // type (the comprehension desugar's `auto __comp_result;`). The type
        // checker enforces "auto needs an initializer or a type-providing
        // context" (checkVarDecl / checkBlockExpr), where that context is known.
        return parseVarDecl(nullptr, &name, constAuto);
    }

    bool isTypeName = currentStartsType();
    // A bare `IDENTIFIER IDENTIFIER (= | ; | ,)` in statement position is
    // unambiguously a variable declaration (`Foo x = ...` / `Foo x;` / `Foo a, b`),
    // and `isTypeName` being false means the leading name is NOT a known type
    // (isRegistered is false -- every other type shape, incl. type params and
    // forward-registered locals, is covered above). Falling through to expression
    // parsing would produce the unhelpful "Expected ';', got '<name>'", so report
    // the real problem: "unknown type 'Point'", also for an `import`ed type that
    // failed to register.
    if (!isTypeName && current.type == Token::Type::IDENTIFIER) {
        const ISymbol declTypeName = current.lexeme;
        const ParserCheckpoint sv = checkpoint();
        const Token svt = current;
        advance();                                        // past the would-be type
        bool declShape = current.type == Token::Type::IDENTIFIER;
        if (declShape) {
            advance();                                    // past the would-be name
            declShape = current.lexeme == sym::OP_ASSIGN
                     || current.lexeme == sym::SEMICOLON
                     || current.lexeme == sym::COMMA;
        }
        rewind(sv);
        if (declShape) {
            reportError(std::string("unknown type '") + declTypeName.c_str()
                        + "': no such type is defined or imported");
            // We are positioned back at the leading name (restore above). Consume
            // through the statement boundary so the caller's statement loop makes
            // forward progress; returning at the same token would spin forever.
            // parseStatementBody upholds a non-null invariant (parseStatement
            // dereferences the result), so hand back the ERROR_NODE placeholder.
            synchronize();
            return makeErrorAt(svt);
        }
    }
    if (isTypeName) {
        // Might be a VarDecl - use lookahead to check if followed by identifier
        const ParserCheckpoint saved = checkpoint();
        // A statement opening with `lambda` is a declaration of a lambda-typed variable or a
        // lambda literal: trying the type on a literal's `(int x)` reports, so that trial's
        // diagnostics go when it turns out to be the literal.
        const bool lambdaTrial = current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_LAMBDA;
        auto lambdaDiagMark = diag.mark();

        // Parse the type (won't throw - we already validated it's registered).
        // parseType may stash a splice-bearing TYPE_APPLY on
        // pendingTypeExpr_ when the type is e.g. `Array<$T>`. Capture
        // it before parseVarDeclAfterType (which may run more parses
        // that would clobber the carrier) and attach to the resulting
        // VAR_DECL.
        pendingTypeExpr_.reset();
        auto type = parseType();
        auto typeExpr = std::move(pendingTypeExpr_);

        // Followed by identifier (or `$ident` in a quote body) → VarDecl
        if (auto vd = parseVarDeclAfterType(type)) {
            attachTypeSplice(*vd, std::move(typeExpr));
            return vd;
        }

        // Not followed by identifier - could be struct literal or other expression
        rewind(saved);
        if (lambdaTrial) diag.rewind(lambdaDiagMark);
    }

    // Check for module-qualified type: module.Type varName
    if (current.type == Token::Type::IDENTIFIER &&
        ModuleLoader::hasQualifier(moduleOfQualifier(current.lexeme))) {
        // Peek ahead to verify module.TypeName pattern before committing
        const ParserCheckpoint saved = checkpoint();
        const ISymbol moduleName = moduleOfQualifier(current.lexeme);
        advance();  // consume module name

        if (current.type == Token::Type::DOT) {
            advance();  // consume '.'
            if (current.type == Token::Type::IDENTIFIER) {
                ISymbol typeName = current.lexeme;
                // Is `typeName` a type (struct/enum, generic or not) in module `moduleName`? Ask the
                // TYPE REGISTRY (the fundamental state both legacy and v2 populate), not the loader
                // interface object.
                if (moduleHasType(typeName, moduleName)) {
                    // Restore and parse properly through parseType()
                    rewind(saved);
                    auto type = parseType();
                    if (type && current.type == Token::Type::IDENTIFIER) {
                        ISymbol name = current.lexeme;
                        advance();
                        return parseVarDecl(type, &name, false);
                    }
                    // An expression that starts with the type: a literal, a cast, a variant.
                    rewind(saved);
                }
            }
        }

        // Not a qualified type — restore and fall through to expression parsing
        rewind(saved);
    }

    if (current.isKeyword(sym::KW_FUNCTION_PTR)) {
        // Type-first syntax: function_ptr(args) -> ret_type name = init;
        auto type = parseType();  // Parse the function_ptr type
        if (current.type == Token::Type::IDENTIFIER) {
            ISymbol name = current.lexeme;
            advance();
            return parseVarDecl(type, &name, false);
        }
        reportError("Expected variable name after function_ptr type");
        return makeErrorAt(current);
    }

    if (matchKeyword("extern")) {
        Token externTok = previous;
        reportError("'extern' declarations must be inside a `#from` block");
        return makeErrorAt(externTok);
    }
    return nullptr;
}

std::unique_ptr<Node> Parser::tryParseCoroutineOrActor() {
    // Check for coroutine declaration or coroutine<T> / coroutine<T, M> variable
    // coroutine name(...) -> T { body } -> coroutine declaration
    // coroutine<T> name = ...          -> variable declaration of that type
    //
    // A coroutine literal (`coroutine() -> T { ... }`) opens with '(' and is
    // reached through the expression path, not here.
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_COROUTINE) {
        const ParserCheckpoint saved = checkpoint();
        Token savedToken = current;

        // Enter type context so '<' is lexed as TYPE_LT
        lexer.enterTypeContext();
        advance();  // consume 'coroutine'
        const bool isTypeSpelling = current.type == Token::Type::TYPE_LT;
        lexer.leaveTypeContext();
        rewind(saved);

        if (isTypeSpelling) {
            auto type = parseType();  // parses coroutine<T> / coroutine<T, M>
            if (current.type == Token::Type::IDENTIFIER) {
                ISymbol name = current.lexeme;
                advance();
                return parseVarDecl(type, &name, false);
            }
            reportError("Expected variable name after coroutine<T> type");
            return makeErrorAt(savedToken);
        }

        advance();  // consume 'coroutine'
        return parseCoroutineFunctionDecl();
    }

    // Check for actor declaration or actor<T> variable
    // actor name(...) { body } -> actor declaration
    // actor<T> name = ... -> variable declaration with actor<T> type
    if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_ACTOR) {
        // Save state before consuming
        const ParserCheckpoint saved = checkpoint();
        Token savedToken = current;

        // Enter type context so '<' is lexed as TYPE_LT
        lexer.enterTypeContext();
        advance();  // consume 'actor'

        // Check if this is actor<T> (type) or actor name(...) (declaration)
        if (current.type == Token::Type::TYPE_LT) {
            // It's actor<T> - this is a type for variable declaration
            // Restore and parse as type + varDecl
            lexer.leaveTypeContext();
            rewind(saved);

            auto type = parseType();  // parses actor<T>
            if (current.type == Token::Type::IDENTIFIER) {
                ISymbol name = current.lexeme;
                advance();
                return parseVarDecl(type, &name, false);
            }
            // Not a valid variable declaration
            reportError("Expected variable name after actor<T> type");
            return makeErrorAt(savedToken);
        }
        else if (current.type == Token::Type::IDENTIFIER) {
            advance();  // consume identifier
            if (current.type == Token::Type::LPAREN) {
                // It's an actor declaration: actor name(...) { body }
                // Restore to just after 'actor' so parseActorFunctionDecl can parse the name
                lexer.leaveTypeContext();
                rewind(saved);
                // Re-advance past 'actor' to get to identifier
                advance();
                return parseActorFunctionDecl();
            }
        }
        // Not recognized - restore and let other handlers try
        lexer.leaveTypeContext();
        rewind(saved);
    }
    return nullptr;
}

// After `enum` / `union` (the keyword is `previous`).
std::unique_ptr<Node> Parser::parseEnumDecl() {
        auto& types = lexer.callables().types();
        // enum Name : tagType { Variant1, Variant2(Type), ... }
        // enum<T> Name { None, Some(T) }
        // union Name { Variant1(Type1), Variant2(Type2), ... }
        Token enumTok = previous;
        bool isUnion = (enumTok.lexeme == sym::KW_UNION);

        // Check for generic type parameters: enum<T> Name or enum<T, E> Name
        std::vector<ISymbol> typeParams;
        // Unions take generic parameters on exactly the same terms as enums,
        // because a union IS an enum with no tag -- `isUnion` only sets
        // `tagType` to null a few lines down, and everything after that point is
        // shared.
        //
        // Covered by `scripts/selftests/generic_union_selftest.phorm` (overlay
        // semantics, a hand-managed arm, cross-module round trip) and by the
        // `[union]` cases in conphorm, which check the union-specific compile
        // errors still apply to generic ones.
        //
        // Value (non-type) params too, on the same terms as `struct<...>`: the same
        // parameter list (parseDeclTypeParams).
        if (current.lexeme == sym::OP_LT && !parseDeclTypeParams("enum", typeParams))
            return makeErrorAt(enumTok);

        if (current.type != Token::Type::IDENTIFIER) {
            reportError(isUnion ? "Expected union name after 'union'"
                                             : "Expected enum name after 'enum'");
            return makeErrorAt(enumTok);
        }

        ISymbol enumName = current.lexeme;
        rejectBuiltinTypeName(enumName, current, isUnion ? "union" : "enum");
        advance(); // consume name

        // `union X;` / `enum X;` here is a forward declaration the module's top level
        // did not take (parseForwardDecl): a generic one, or one inside a body.
        const ISymbol keyword = isUnion ? sym::KW_UNION : sym::KW_ENUM;
        if (current.type == Token::Type::SEMICOLON) {
            advance();
            typeParamScope_.clear();
            valueParamScope_.clear();
            refuseForwardDecl(keyword, enumName, !typeParams.empty(), enumTok);
            return makeErrorAt(enumTok);
        }
        if (!defineForwarded(keyword, enumName, !typeParams.empty(), enumTok))
            return makeErrorAt(enumTok);

        // Parse optional tag type (default to u8) — unions have no tag
        TypeInfo::ConstPointer tagType = nullptr;
        if (!isUnion) {
            tagType = types.builtins().t_u8;
            if (matchPunct(":")) {
                tagType = parseType();
                if (!tagType) {
                    reportError("Expected tag type after ':'");
                    return makeErrorAt(enumTok);
                }
                // Validate tag type (must be u8, u16, u32, or u64)
                if (tagType->name != sym::TYPE_U8 && tagType->name != sym::TYPE_U16 &&
                    tagType->name != sym::TYPE_U32 && tagType->name != sym::TYPE_U64) {
                    reportError("Invalid enum tag type (must be u8, u16, u32, or u64)");
                    return makeErrorAt(enumTok);
                }
            }
        }

        if (!expectPunct("{")) return makeErrorAt(enumTok);

        // Forward-declare enum name before parsing variants so self-referential
        // payload types (e.g., Tree[] inside enum Tree) can resolve.
        if (typeParams.empty()) {
            types.registerEnum(enumName.c_str(), tagType, {}, {}, moduleName_, ISymbol());
        }

        std::vector<Variant> variants;

        while (!matchPunct("}")) {
            if (current.type == Token::Type::END_OF_FILE) {
                // Unclosed enum body — bail with an error marker.
                reportError(isUnion ? "Unclosed 'union' at end of file"
                                    : "Unclosed 'enum' at end of file");
                return makeErrorAt(enumTok);
            }
            if (current.type != Token::Type::IDENTIFIER) {
                reportError("Expected variant name");
                return makeErrorAt(enumTok);
            }

            ISymbol variantName = current.lexeme;
            advance(); // consume variant name

            TypeInfo::ConstPointer payloadType = types.builtins().t_void;

            if (matchPunct("(")) {
                payloadType = parseType();  // e.g. int, Strng, *Node, etc.

                if (!payloadType) {
                    reportError("Invalid or incomplete payload type in enum variant");
                    return makeErrorAt(enumTok);
                }

                if (!expectPunct(")")) return makeErrorAt(enumTok);
            }

            if (isUnion && payloadType->name == sym::TYPE_VOID) {
                reportError("Union variant '" + std::string(variantName.c_str()) + "' must have a payload type");
                return makeErrorAt(enumTok);
            }

            variants.push_back(Variant{
                .name = std::move(variantName),
                .payloadType = payloadType
                });

            // Allow trailing comma
            if (!matchPunct(",") && current.type != Token::Type::RBRACE) {
                reportError(isUnion ? "Expected ',' or '}' in union definition"
                                                 : "Expected ',' or '}' in enum definition");
                return makeErrorAt(enumTok);
            }
        }

        // NOTE: Do NOT sort variants by payload size - that changes tag values and
        // breaks user expectations. Users expect the first declared variant to be tag 0.

        if (typeParams.empty()) {
            // Non-generic: register immediately
            std::vector<ISymbol> variantNames;
            std::vector<TypeInfo::ConstPointer> payloadTypes;
            for (const auto& v : variants) {
                variantNames.push_back(v.name);
                payloadTypes.push_back(v.payloadType);
            }
            types.registerEnum(enumName, tagType, variantNames, payloadTypes, moduleName_, ISymbol());
        } else {
            // Generic: store as template, do NOT register concrete type
            auto tmpl = Node::makeEnumDecl(enumName, tagType, variants);
            tmpl->enumDecl.typeParams = typeParams;
            types.registerGenericType(
                enumName, typeParams, std::move(tmpl), TypeInfo::Kind::ENUM, moduleName_);
        }

        typeParamScope_.clear();
        // Paired with the clear in the parameter list: the scope stays live
        // through the VARIANT payloads so a `T<N>` payload resolves N, and is
        // gone before the next declaration.
        valueParamScope_.clear();

        // Create AST node (reuse ENUM_DECL — tagType==nullptr signals union)
        auto enumDecl = Node::makeEnumDecl(enumName, tagType, std::move(variants));
        enumDecl->enumDecl.typeParams = std::move(typeParams);

        return enumDecl;
}

// After `struct` (the keyword is `previous`).
std::unique_ptr<Node> Parser::parseStructDecl() {
        PROFILE("Parser::parseStructDecl");
        auto& types = lexer.callables().types();
        Token structTok = previous;
        // Hygiene -- struct body opens a fresh scope. Field names
        // are bound here; method `with` blocks unwrap members via this
        // scope's set in resolution.
        HygieneScopeGuard structScope(*this);
        // Check for generic type parameters: struct<T> Name or struct<T, U> Name
        std::vector<ISymbol> typeParams;
        if (current.lexeme == sym::OP_LT && !parseDeclTypeParams("struct", typeParams))
            return makeErrorAt(structTok);

        // Struct-name splice -- `quote { struct $name { ... } }`.
        // The parser builds a SPLICE_EXPR for nameExpr, sets structName
        // to the `sym::SPLICE_NAME` sentinel, and skips eager
        // registerStruct / finalizeStruct (the sentinel would otherwise
        // register a real struct named `$splice_name`). At
        // `__syn_instantiate` time `fillHolesInPlace` resolves the slot
        // to the real name and stamps it; at `using = #graft` expansion
        // time `finalizeUsingGraft` populates the
        // `boundTypePlaceholder` from the cloned struct's fieldDecls.
        ISymbol structName;
        bool badSplice = false;
        std::unique_ptr<Node> structNameSplice = parseNameSplice("struct-name position", badSplice);
        if (badSplice) return makeErrorAt(structTok);
        if (structNameSplice) {
            structName = sym::SPLICE_NAME;
        } else if (current.type == Token::Type::IDENTIFIER) {
            structName = current.lexeme;
            rejectBuiltinTypeName(structName, current, "struct");
            advance();
        } else {
            reportError("Expected struct name after 'struct'");
            return makeErrorAt(structTok);
        }

        const bool isNameSplice = (structName == sym::SPLICE_NAME);
        // `struct X;` here is a forward declaration the module's top level did not
        // take (parseForwardDecl): a generic one, or one inside a body.
        if (!isNameSplice && current.type == Token::Type::SEMICOLON) {
            advance();
            typeParamScope_.clear();
            valueParamScope_.clear();
            refuseForwardDecl(sym::KW_STRUCT, structName, !typeParams.empty(), structTok);
            return makeErrorAt(structTok);
        }
        if (!isNameSplice &&
            !defineForwarded(sym::KW_STRUCT, structName, !typeParams.empty(), structTok))
            return makeErrorAt(structTok);

        // Register struct name before parsing fields so self-referential pointer types resolve.
        // Splice-name path skips registration entirely — the sentinel
        // would register a `$splice_name` struct, and the real type is
        // bound by the enclosing `using = #graft <expr>;` directive's
        // `boundTypePlaceholder` once `finalizeUsingGraft` reads the
        // (now-resolved) cloned fieldDecls.
        TypeInfo::ConstPointer structType = nullptr;
        if (isNameSplice) {
            // Skip registration.
        } else if (typeParams.empty()) {
            structType = types.registerStruct(structName.c_str(), moduleName_, ISymbol());
        } else {
            // Forward-declare generic template (null AST, replaced after field parsing)
            types.registerGenericType(
                structName, typeParams, nullptr, TypeInfo::Kind::STRUCT, moduleName_);

            // Register a forward-declared struct "Node<T>" and pre-populate the
            // specialization cache. This mirrors the non-generic pattern: create the
            // type entry before field parsing so self-referential fields resolve.
            // Spelled by the specializer's own rule, so a later lookup of the same
            // specialization by name finds this entry.
            std::vector<TypeInfo::ConstPointer> typeParamTypes;
            for (size_t i = 0; i < typeParams.size(); i++) {
                typeParamTypes.push_back(types.getTypeParam(i));
            }
            structType = types.registerStruct(specializationSpelling(structName, typeParamTypes),
                                              moduleName_, structName);

            // Cache so specializeGenericType("Node", {T}) hits the cache during field parsing
            auto* tmpl = types.findGenericTemplate(structName, moduleName_);
            if (tmpl) {
                tmpl->specializations[typeParamTypes] = structType;
            }
            // This instance is built by hand rather than through
            // specializeGenericType, so it must carry its own arguments or it
            // breaks the invariant every specialization otherwise holds: a
            // generic type knows what it was specialized WITH. Substitution
            // reads exactly this list, so without it `Array<$0>` would substitute
            // to itself.
            const_cast<TypeInfo*>(structType)->genericTypeArgs = typeParamTypes;
        }

        if (!expectPunct("{")) return makeErrorAt(structTok);

        TypeInfo::Fields fields;
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> typeAliases;
        std::vector<std::unique_ptr<Node>> fieldDecls;
        if (auto err = parseStructBody(structTok, fields, typeAliases, fieldDecls)) return err;

        // Trailing `;` after struct body is optional -- historical C holdover,
        // no grammar ambiguity in Phorm requires it. `matchPunct` accepts both
        // `struct Foo { ... };` and `struct Foo { ... }`.
        matchPunct(";");

        if (!isNameSplice) {
            // Finalize forward-declared struct with real fields (both generic and non-generic)
            types.finalizeStruct(structType, fields);

            // Apply scoped type aliases to the struct's TypeInfo
            if (!typeAliases.empty()) {
                const_cast<TypeInfo*>(structType)->typeAliases = typeAliases;
            }
        }

        if (!isNameSplice && !typeParams.empty()) {
            // Generic: register real template (replaces forward declaration).
            // Templates need their own fieldDecls so specialization paths
            // that clone the template AST see the per-field nodes; clone
            // each FIELD_DECL so the returned node can still own its set.
            auto tmpl = Node::makeStructDecl(structName);
            tmpl->structDecl.typeParams = typeParams;
            tmpl->structDecl.typeAliases = typeAliases;
            tmpl->structDecl.fieldDecls.reserve(fieldDecls.size());
            for (const auto& fd : fieldDecls) {
                tmpl->structDecl.fieldDecls.push_back(fd ? fd->clone() : nullptr);
            }
            types.registerGenericType(
                structName, typeParams, std::move(tmpl), TypeInfo::Kind::STRUCT, moduleName_);
        }

        typeParamScope_.clear();
        // Paired with the clear in the parameter list above: the scope has to
        // stay live through the BODY so a `T<N>` field resolves N, and has to be
        // gone before the next declaration so a later struct cannot see it.
        valueParamScope_.clear();

        auto node = Node::makeStructDecl(structName);
        node->structDecl.typeParams = std::move(typeParams);
        node->structDecl.typeAliases = std::move(typeAliases);
        node->structDecl.fieldDecls = std::move(fieldDecls);
        if (structNameSplice) node->structDecl.nameExpr = std::move(structNameSplice);
        return node;
}

std::unique_ptr<Node> Parser::parseStructBody(
    const Token& structTok, TypeInfo::Fields& fields,
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& typeAliases,
    std::vector<std::unique_ptr<Node>>& fieldDecls) {
        while (!matchPunct("}")) {
            if (current.type == Token::Type::END_OF_FILE) {
                reportError("Unclosed 'struct' body at end of file");
                return makeErrorAt(structTok);
            }
            // `#if` at FIELD position -- a struct whose LAYOUT depends on a
            // condition, e.g. a generic's own non-type parameter choosing a word
            // width (`bitset<N>` picking u8/u16/u32/u64 by N instead of always u64,
            // which rounds a `bitset<8>` up to 8 bytes).
            //
            // SAME SPLIT AS parseComptimeIf FOR STATEMENTS, because the reasons are
            // identical. A CONCRETE condition (no generic params in
            // scope) resolves here and only the taken branch's fields are parsed, so
            // nothing downstream ever sees the construct and a dead branch may name
            // a gated-out type. A condition that can depend on a type or value
            // parameter cannot be resolved until specialization, so BOTH branches
            // are kept and the choice is deferred -- `TypeRegistry::
            // specializeGenericType` flattens it under that specialization's
            // bindings, which is where the per-field buffer-length fold already
            // happens for the same reason.
            // REUSES parseComptimeIf VERBATIM rather than a struct-body twin of its
            // concrete/generic split, #elseif chaining and skipToEndif handling. Its
            // branch bodies are parsed by one call (`parseComptimeBody`, statements),
            // and a field declaration IS a statement -- `u8<1> words;` parses as a
            // VAR_DECL. `fieldDecls` tolerates VAR_DECL: macro expansion puts them
            // there and converts them to FIELD_DECL (macro_intrinsics.cpp, the `$@`
            // field-list splice). So the conditional arrives as a COMPTIME_IF holding
            // VAR_DECLs, and the harvest normalises both -- picking the branch and
            // converting the kind -- in one place (`drainConcreteComptimeFields`
            // here, `flattenFieldDecls` there).
            if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("if")) {
                // Raised across the PARSE, not after it: `parseComptimeBody` consults
                // it to decide whether a `using` is admissible, and by the time
                // parseComptimeIf returns every branch has already been parsed.
                ++structBodyComptimeDepth_;
                auto cif = parseComptimeIf();
                --structBodyComptimeDepth_;
                if (!cif) return makeErrorAt(structTok);
                // A CONCRETE struct is flattened HERE, so nothing downstream ever
                // meets the construct: this function registers the struct's flat
                // field table as it parses, and `checkStructDecl`'s validation and
                // re-finalize walk `fieldDecls` expecting declarations, which hold
                // because a non-generic `#if` leaves no trace.
                //
                // A GENERIC template keeps the node instead -- it cannot be resolved
                // until `N` has a value -- and that is safe for the same walks
                // because they return early on a template
                // (`if (!structDecl.typeParams.empty()) return;`). The only reader of
                // a template's field list is specialization, which flattens it.
                const bool concreteCtx = typeParamScope_.empty() && valueParamScope_.empty();
                if (concreteCtx) {
                    // parseComptimeIf already pruned: in a concrete context it parses
                    // ONLY the taken arm, so everything still present under `cif` is
                    // live and needs no second condition evaluation. It has to RECUR,
                    // though -- an `#elseif` chain nests each further arm one level
                    // deeper inside the previous arm's else block.
                    drainConcreteComptimeFields(*cif, fields, fieldDecls, typeAliases);
                } else {
                    fieldDecls.push_back(std::move(cif));
                }
                continue;
            }

            // Parse scoped type alias: using alias_name = type;
            if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_USING) {
                advance(); // consume "using"
                if (current.type != Token::Type::IDENTIFIER) {
                    reportError("Expected alias name after 'using' in struct body");
                    return makeErrorAt(structTok);
                }
                ISymbol aliasName = current.lexeme;
                advance();
                if (current.lexeme != sym::OP_ASSIGN) {
                    reportError("Expected '=' in using declaration");
                    return makeErrorAt(structTok);
                }
                advance(); // consume "="
                auto targetType = parseType();
                if (!targetType) {
                    reportError("Expected type in using declaration");
                    return makeErrorAt(structTok);
                }
                if (!expectPunct(";")) return makeErrorAt(structTok);
                typeAliases.emplace_back(aliasName, targetType);
                continue;
            }

            // Field-list splice -- `$@ident;` at the struct-body
            // position inside a quote body. The parser builds a
            // SPLICE_LIST_EXPR and pushes it directly into fieldDecls;
            // at `__syn_instantiate` time `fillHolesInPlace` expands the
            // list into multiple FIELD_DECL nodes (converting VAR_DECL
            // fills to FIELD_DECLs as needed). Outside a quote body,
            // `$@` at struct-body position is a parse error.
            if (quoteDepth_ > 0 && current.type == Token::Type::DOLLAR_AT) {
                Token spliceTok = current;
                advance();  // consume `$@`
                if (current.type != Token::Type::IDENTIFIER) {
                    reportError("expected identifier after `$@` at struct-body position");
                    return makeErrorAt(structTok);
                }
                auto innerIdent = Node::makeIdentifier(current.lexeme);
                setLoc(innerIdent, current);
                advance();
                auto listSplice = Node::makeSpliceListExpr(std::move(innerIdent));
                setLoc(listSplice, spliceTok);
                // Trailing `;` is optional — `$@fs` and `$@fs;` both
                // splice the list cleanly.
                matchPunct(";");
                fieldDecls.push_back(std::move(listSplice));
                continue;
            }

            // Type-position splice -- `$T` directly or
            // `Array<$T>` etc. at the field-type position inside a
            // quote body. `parseType` handles both: it returns the
            // sentinel `t_type_splice_placeholder` and stashes the
            // SPLICE_EXPR / TYPE_APPLY carrier on `pendingTypeExpr_`.
            // Outside a quote body, `$` at type position is a parse
            // error (the resolveBaseType branch reports it).
            pendingTypeExpr_.reset();
            TypeInfo::ConstPointer fieldType = parseType();
            std::unique_ptr<Node> typeSplice = std::move(pendingTypeExpr_);
            if (!fieldType) {
                reportError("Expected type in struct field");
                return makeErrorAt(structTok);
            }

            // Struct-field-name splice -- `$ident` at the field-name
            // position. Same pattern as VAR_DECL.nameExpr: the parser
            // emits a FIELD_DECL whose `name` is `sym::SPLICE_NAME` and
            // whose `nameExpr` owns the SPLICE_EXPR(IDENT-fill). At
            // `__syn_instantiate` time `fillHolesInPlace` reads the
            // fill, looks up the resolved IDENTIFIER, and stamps the
            // real ISymbol into `name`. Only legal inside a quote body;
            // ordinary user-written structs take the IDENTIFIER branch
            // below and produce a plain `name`-stamped FIELD_DECL.
            //
            // `double x, y;`: each name is a field of its own, of the one type, in order.
            do {
                ISymbol fieldName;
                Token fieldNameTok = current;
                bool badSplice = false;
                std::unique_ptr<Node> nameSplice =
                    parseNameSplice("struct-field-name position", badSplice);
                if (badSplice) return makeErrorAt(structTok);
                if (nameSplice) {
                    fieldName = sym::SPLICE_NAME;
                } else if (current.type == Token::Type::IDENTIFIER) {
                    fieldName = current.lexeme;
                    rejectBuiltinTypeName(fieldName, current, "field");
                    advance();
                } else {
                    reportError("Expected field name");
                    return makeErrorAt(structTok);
                }

                fields.push_back(fieldName, fieldType, 0);

                auto fieldDecl = Node::makeFieldDecl(fieldName, fieldType);
                setLoc(fieldDecl, fieldNameTok);
                if (nameSplice) fieldDecl->fieldDecl.nameExpr = std::move(nameSplice);
                if (typeSplice) fieldDecl->fieldDecl.typeExpr = typeSplice->clone();
                fieldDecl->fieldDecl.scopeSet = currentScopeSet();   // hygiene
                fieldDecls.push_back(std::move(fieldDecl));
            } while (matchPunct(","));
            if (!expectPunct(";")) return makeErrorAt(structTok);
        }
        return nullptr;
}

// After `switch` (the keyword is `previous`).
std::unique_ptr<Node> Parser::parseSwitchStmt() {
        Token switchTok = previous;
        if (!expectPunct("(")) return makeErrorAt(switchTok);
        auto switchExpr = parseExpression(0);
        if (!expectPunct(")")) return makeErrorAt(switchTok);
        if (!expectPunct("{")) return makeErrorAt(switchTok);

        auto node = Node::makeSwitchStmt(std::move(switchExpr));

        while (!matchPunct("}")) {
            if (current.type == Token::Type::END_OF_FILE) {
                reportError("Unexpected EOF in switch statement");
                return makeErrorAt(switchTok);
            }

            CaseClause clause;

            if (matchKeyword("case")) {
                // Parse one or more case values: case 1, 2, 3:
                do {
                    clause.values.push_back(parseExpression(0));
                } while (matchPunct(","));
                if (!expectPunct(":")) return makeErrorAt(switchTok);
            } else if (matchKeyword("default")) {
                clause.isDefault = true;
                if (!expectPunct(":")) return makeErrorAt(switchTok);
            } else {
                reportError("Expected 'case' or 'default' in switch statement");
                return makeErrorAt(switchTok);
            }

            // Parse body until next case/default/} or fallthrough
            while (current.type != Token::Type::END_OF_FILE) {
                // Check for case/default/} to end this clause
                if ((current.type == Token::Type::KEYWORD &&
                     (current.lexeme == sym::KW_CASE || current.lexeme == sym::KW_DEFAULT)) ||
                    current.type == Token::Type::RBRACE) {
                    break;
                }

                // Check for fallthrough
                if (matchKeyword("fallthrough")) {
                    clause.hasFallthrough = true;
                    if (!expectPunct(";")) return makeErrorAt(switchTok);
                    break;  // fallthrough must be last statement in case
                }

                if (parseStatementDirective(clause.body)) continue;
                auto caseStmt = parseStatement();
                if (!caseStmt) caseStmt = makeErrorAt(current);
                appendStatement(clause.body, std::move(caseStmt));
            }

            node->switchStmt.cases.push_back(std::move(clause));
        }

        return node;
}

// ============================================================================
// Compile-time #if directive support
// ============================================================================

// Evaluate the condition after #if.
// Supports: IDENT == EnumType::Variant, IDENT != EnumType::Variant,
//           EnumType::Variant == IDENT, EnumType::Variant != IDENT,
//           true, false
// Returns: 1 (true), 0 (false), -1 (error)
int Parser::evalDirectiveCondition() {
    // The condition is a parens-wrapped expression -- parse it into an AST and
    // evaluate through the shared comptime evaluator (ComptimeCondEval), the same
    // path the type checker uses for body-level `#if` and the module loader uses
    // for import-preamble gates. This gives top-level `#if` the full expression
    // grammar: comptime defines (bare NAME value / #defined(NAME) presence /
    // PLATFORM == "Windows" string compare), type comparisons (T == int), the
    // boolean connectives (&& || !), and every comptime intrinsic (sizeof<T>,
    // hasTrait<T>, is_pointer<T>, ...). Matches runtime `if (cond)` syntax --
    // parseExpression consumes the `(cond)` group and leaves `current` past `)`.
    auto cond = parseExpression(0);
    if (!cond) return -1;
    bindNamedConstants(cond);
    int taken = ComptimeCondEval(callables(), diag, visibleFn()).evalCondition(*cond, ComptimeBindings{});
    // NOT EVALUABLE IS AN ERROR, never a quiet #else: both callers skip the branch on
    // anything but 1, so a condition the evaluator could not compute -- a module's
    // qualified operator, a runtime call, a float -- would silently compile the other side.
    if (taken == ComptimeCondEval::kNotEvaluable)
        reportError("#if: the condition is not a compile-time integer (a define, a type "
                    "comparison, a comptime intrinsic, or integer arithmetic over those)");
    return taken;
}

bool Parser::handleConditionalDirective() {
    if (current.lexeme == ISYM("if")) {
        const int line = current.line;
        advance();  // consume "if"
        int result = evalDirectiveCondition();
        compileTrace("[comptime-if] top-level line=%d result=%d depth=%d", line, result, ifDirectiveDepth_);
        if (result == 1) {
            // Condition true: parse the true branch normally
            ifDirectiveDepth_++;
            return true;
        }
        // Condition false or error: skip to #elseif / #else / #endif
        IfBranch b = skipToElseifElseOrEndif();
        if (b == IfBranch::Elseif) {
            // Re-run this #if handler on the elseif's condition.
            current.lexeme = ISYM("if");
            return true;
        }
        if (b == IfBranch::Else) {
            // Found #else: parse the else branch normally
            ifDirectiveDepth_++;
        }
        // #endif was already consumed -- nothing more to do
        return true;
    }
    // A prior branch of this chain was taken -> the rest (#elseif / #else) is dead.
    if (current.lexeme == ISYM("else") || current.lexeme == ISYM("elseif")) {
        compileTrace("[comptime-if] top-level dead arm from line=%d depth=%d", current.line, ifDirectiveDepth_);
        advance();  // consume "else" / "elseif"
        skipToEndif();
        ifDirectiveDepth_--;
        return true;
    }
    if (current.lexeme == ISYM("endif")) {
        advance();  // consume "endif"
        ifDirectiveDepth_--;
        return true;
    }
    return false;
}

// Skip tokens until matching #else or #endif, handling nested #if.
// Returns true if stopped at #else, false if at #endif.
Parser::IfBranch Parser::skipToElseifElseOrEndif() {
    int depth = 1;
    while (current.type != Token::Type::END_OF_FILE) {
        if (current.type == Token::Type::DIRECTIVE) {
            if (current.lexeme == ISYM("if")) {
                depth++;
            } else if (current.lexeme == ISYM("elseif") && depth == 1) {
                // Leave current ON the #elseif so the caller can re-run the #if
                // handler on its condition (rewrites the lexeme to "if").
                return IfBranch::Elseif;
            } else if (current.lexeme == ISYM("else") && depth == 1) {
                advance();  // consume "else"
                return IfBranch::Else;
            } else if (current.lexeme == ISYM("endif")) {
                depth--;
                if (depth == 0) {
                    advance();  // consume "endif"
                    return IfBranch::Endif;
                }
            }
        }
        advance();
    }
    reportError("#if: missing #endif");
    return IfBranch::Endif;
}

// Skip tokens until matching #endif, handling nested #if.
void Parser::skipToEndif() {
    int depth = 1;
    while (current.type != Token::Type::END_OF_FILE) {
        if (current.type == Token::Type::DIRECTIVE) {
            if (current.lexeme == ISYM("if")) {
                depth++;
            } else if (current.lexeme == ISYM("endif")) {
                depth--;
                if (depth == 0) {
                    advance();  // consume "endif"
                    return;
                }
            }
        }
        advance();
    }
    reportError("#if: missing #endif");
}

// =========================================================================
// Import preamble: collect all imports (top-level and those inside
// #if directives), build dependency DAG, compile stale modules, and load.
// After this phase, import statements are disallowed.
// =========================================================================
bool Parser::parseImportPreamble(Program* program) {
    {
        PROFILE("Parser::importPreamble");
        // Preamble self-time excludes the nested module-compile jobs it triggers (ParseScope
        // subtracts child-job wall via childInclNs) -- so this bucket is the inline import
        // resolution/DAG/parseImportDecl cost, not the imported modules' own compilation.
        compile_timing::ParseScope _psPre(compile_timing::ParsePhase::Preamble);
        // Just the import AST nodes: the parallel-first driver (not the parser) owns dependency
        // resolution/compilation/loading, so the parser records nothing but the nodes themselves
        // (no per-import path resolution or filesystem stat here).
        std::vector<std::unique_ptr<Node>> pendingImports;

        // No implicit import: a top-level script needs an explicit `import std;` -- or a la
        // carte imports -- like every other Phorm program. `phorm -e` synthesizes
        // `import std;` into the program it constructs.

        // Collect user imports and handle #if directives until we hit
        // something that isn't an import or #if/#else/#endif
        while (current.type != Token::Type::END_OF_FILE) {
            if (current.type == Token::Type::SEMICOLON) {
                advance();
                continue;
            }
            if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_IMPORT) {
                auto stmt = parseImportDecl();
                // parseImportDecl upholds the non-null invariant — returns
                // ERROR_NODE on malformed input (e.g. `import ;`). Only the
                // IMPORT_DECL kind has valid importDecl fields; for
                // ERROR_NODE we skip the module-resolution side effect.
                if (stmt->kind == NodeKind::IMPORT_DECL) {
                    pendingImports.push_back(std::move(stmt));
                }
                continue;
            }
            if (current.type == Token::Type::DIRECTIVE) {
                if (current.lexeme == ISYM("module_dir")) {
                    // `#module_dir "path";` -- import every .phorm in a
                    // directory. Expands to ordinary IMPORT_DECLs here, so
                    // everything downstream (registration, qualification,
                    // pmod loading) sees exactly what a hand-written import
                    // list would have produced.
                    //
                    // ModuleLoader::listModuleDir is the SAME call the DAG
                    // scanner makes, which is what guarantees the modules
                    // imported here are the modules that were scheduled.
                    Token dirTok = current;
                    advance();  // consume `module_dir`
                    if (current.type != Token::Type::STRING_LITERAL) {
                        reportError("Expected a quoted directory path after `#module_dir`");
                        continue;
                    }
                    std::string spec(current.lexeme.c_str());
                    advance();  // consume the path
                    expectPunct(";");
                    auto mods = ModuleLoader::listModuleDir(spec);
                    if (mods.empty()) {
                        // Not fatal on its own -- an empty plugin directory is a
                        // legitimate state -- but a MISSING one is a typo the
                        // user wants to hear about, and the two are
                        // indistinguishable from here. Say what was looked for.
                        //
                        // Reported at the DIRECTIVE's token, not `current`:
                        // reportError uses the current token, which by now has
                        // advanced past the path onto whatever follows, so the
                        // caret would land on an unrelated line.
                        diag.error(Strng((std::string("`#module_dir \"") + spec
                                    + "\"` found no .phorm modules (missing directory, "
                                      "or no modules in it)").c_str()),
                                   SourceLocation(dirTok.line, dirTok.column, dirTok.sourceId), "");
                        continue;
                    }
                    for (ISymbol m : mods) {
                        auto node = Node::makeImportDecl(m, ISymbol());
                        setLoc(node, dirTok);
                        pendingImports.push_back(std::move(node));
                    }
                    continue;
                }
                if (handleConditionalDirective()) continue;
            }
            break;  // Not an import or #if directive -- preamble is over
        }

        // The unit's direct imports, by the same qualifier the driver's DAG scan records (the
        // import's module name or path), so every name this unit writes resolves in its own
        // visible set.
        {
            // An import that names no module is reported HERE, at the import, and the unit stops
            // (a missing #include is fatal in gcc and clang for the same reason): parsing on
            // without its types would turn a missing `import string;` into hundreds of errors at
            // the first use of `string`, none naming the import.
            std::vector<ISymbol> directImports;
            directImports.reserve(pendingImports.size());
            bool missingImport = false;
            for (const auto& node : pendingImports) {
                static compile_timing::Probe probeResolve("parser.importResolves");
                bool resolves;
                { compile_timing::ProbeScope s(probeResolve);
                  resolves = ModuleLoader::importResolves(node->importDecl.modulePath, sourcePath_); }
                if (resolves) {
                    directImports.push_back(node->importDecl.modulePath);
                    continue;
                }
                diag.error(Strng("Cannot find module '") + node->importDecl.modulePath.c_str() +
                               "': not beside this file and not on the module search path",
                           node->getLocation(),
                           "set PHORM_MODULES_PATH to the directory holding the module "
                           "(scripts/modules for the standard library)");
                missingImport = true;
            }
            lexer.context().setCompileUnit(moduleName_, std::move(directImports));
            if (missingImport) return false;
        }

        if (!pendingImports.empty()) {
            // The parallel-first driver (invoked at the top-level compile entry) owns dependency
            // compilation AND loading; the parser drives nothing.

            // Add import nodes to the AST
            for (auto& node : pendingImports) {
                program->statements.push_back(std::move(node));
            }
        }
    }
    return true;
}

void Parser::flushPendingGraftTypeDecls(Program* program) {
    for (auto& g : pendingGraftTypeDecls_) {
        if (g) program->statements.push_back(std::move(g));
    }
    pendingGraftTypeDecls_.clear();
}

// What the parse needs to know of declarations below it: the generic functions' names, and the
// constants' values. Runs after the imports, whose constants an initializer may name, and
// restores the parser, its diagnostics discarded: the real parse reports what it meets. (A
// sigil a later `#literal` in this file registers is not known to it.)
void Parser::prescanDeclarations() {
    PROFILE("Parser::prescanDeclarations");
    static compile_timing::Probe probe("parser.prescanDeclarations");
    compile_timing::ProbeScope probeScope(probe);
    Lexer::DeclarationSites found = lexer.findDeclarations();
    const ParserCheckpoint saved = checkpoint();
    const bool savedPanic = panicMode;
    const auto mark = diag.mark();
    prescanGenericFunctionNames(found.generics);
    prescanNamedConstants(std::move(found.constants));
    diag.rewind(mark);
    panicMode = savedPanic;
    rewind(saved);
}

// Every `function<...> NAME` in the source, into genericFuncNames_, before anything is parsed.
// `name<` is read as template arguments only when `name` is a known generic, so a generic
// used above its definition -- which an ordinary function may be -- would otherwise read
// as a comparison.
void Parser::prescanGenericFunctionNames(const std::vector<Lexer::LexerState>& sites) {
    for (const Lexer::LexerState& site : sites) {
        lexer.restore(site);
        try {
            advance();
            if (current.lexeme != sym::OP_LT) continue;
            int depth = 0;
            do {
                if (current.lexeme == sym::OP_LT) ++depth;
                else if (current.lexeme == sym::OP_GT) --depth;
                else if (current.lexeme == sym::OP_RSHIFT) depth -= 2;
                advance();
            } while (depth > 0 && current.type != Token::Type::END_OF_FILE);
            if (current.type == Token::Type::IDENTIFIER) genericFuncNames_.insert(current.lexeme);
        } catch (const std::exception&) {
            // A lexing error: the real parse reports it where it stands.
        }
    }
}

bool Parser::namedConstantHere(ISymbol module, ISymbol name, int64_t& value, TypeInfo::ConstPointer& type) {
    if (module.empty() && (typeParamScope_.count(name) || valueParamScope_.count(name))) return false;
    CompileContext& ctx = lexer.context();
    std::optional<CompileContext::NamedConstant> c;
    if (!module.empty()) {
        c = ctx.namedConstantIn(module, name);
    } else {
        std::vector<ISymbol> ambiguous;
        c = ctx.resolveNamedConstant(name, visibleHere(), &ambiguous);
        if (!c && !ambiguous.empty())
            reportError(std::string("Ambiguous constant '") + name.c_str() +
                        "', defined in modules:" + quotedModuleList(ambiguous));
    }
    if (!c) return false;
    value = c->value;
    type = c->type;
    return true;
}

TypeInfo::ConstPointer Parser::namedBufferHere(ISymbol module, ISymbol name) {
    if (module.empty() && (typeParamScope_.count(name) || valueParamScope_.count(name))) return nullptr;
    CompileContext& ctx = lexer.context();
    if (!module.empty()) return ctx.namedBufferIn(module, name);
    std::vector<ISymbol> ambiguous;
    TypeInfo::ConstPointer t = ctx.resolveNamedBuffer(name, visibleHere(), &ambiguous);
    if (!t && !ambiguous.empty())
        reportError(std::string("Ambiguous constant '") + name.c_str() +
                    "', defined in modules:" + quotedModuleList(ambiguous));
    return t;
}

void Parser::bindNamedConstants(std::unique_ptr<Node>& expr) {
    if (!expr) return;
    if (expr->kind == NodeKind::IDENTIFIER) {
        if (!expr->identifier.explicitTypeArgs.empty()) return;
        // A value parameter of the generic being parsed is its own, whatever constant shares its
        // name: left to specialization, which binds it.
        if (valueParamScope_.count(expr->identifier.name)) return;
        // A const buffer keeps its name and gains its type: what folds is its `len`.
        if (TypeInfo::ConstPointer buf = namedBufferHere(expr->identifier.module, expr->identifier.name)) {
            expr->identifier.inferredType = buf;
            return;
        }
        int64_t v = 0;
        TypeInfo::ConstPointer t = nullptr;
        if (!namedConstantHere(expr->identifier.module, expr->identifier.name, v, t)) return;
        auto lit = Node::makeLiteral(ISymbol::intern(std::to_string(v)), t ? t->unwrap() : nullptr);
        lit->setLocation(expr->line, expr->column, expr->endLine, expr->endColumn);
        lit->sourceId = expr->sourceId;
        expr = std::move(lit);
        return;
    }
    if (expr->kind == NodeKind::CALL) {
        // A callee is never a constant, and `#defined(NAME)` asks about a define by name.
        const Node* callee = expr->call.callee.get();
        if (callee && callee->kind == NodeKind::IDENTIFIER && callee->identifier.name == ISYM("#defined")) return;
        for (auto& a : expr->call.args) bindNamedConstants(a);
        return;
    }
    expr->forEachChildSlot([this](std::unique_ptr<Node>& c) { bindNamedConstants(c); });
}

void Parser::recordNamedConstant(const Node& decl) {
    const auto& g = decl.globalVarDecl;
    if (!g.isConst || g.isThreadlocal || !g.init) return;
    if (TypeInfo::ConstPointer buf = CompileContext::concreteBuffer(g.typeInfo)) {
        lexer.context().namedBuffers[visibleHere().unit][g.name] = buf;
        return;
    }
    const TypeInfo::ConstPointer t = g.typeInfo ? g.typeInfo->unwrap() : nullptr;
    if (!t || !types().isIntegral(t)) return;
    // Opportunistic: an initializer that does not fold is an ordinary global, and anything the
    // evaluator said about it is the type checker's to say.
    const auto mark = diag.mark();
    auto init = g.init->clone();
    bindNamedConstants(init);
    int64_t v = 0;
    const bool folded = ComptimeCondEval::foldConstant(callables(), diag, visibleFn(), *init, ComptimeBindings{}, v);
    diag.rewind(mark);
    if (folded) lexer.context().namedConstants[visibleHere().unit][g.name] = CompileContext::NamedConstant{v, t};
}

// Every unconditional top-level `const` before the parse, as a global may be used above its
// declaration. Repeated until a pass folds nothing new, so a constant may be defined from one
// declared below it. One inside an `#if` is left to the parse, which reaches only the taken
// arm.
void Parser::prescanNamedConstants(std::vector<Lexer::ConstantSite> sites) {
    // A buffer's length may itself be a constant declared below it, so buffers count as progress.
    auto& own = lexer.context().namedConstants[visibleHere().unit];
    auto& ownBuffers = lexer.context().namedBuffers[visibleHere().unit];
    for (size_t before = SIZE_MAX; own.size() + ownBuffers.size() != before && !sites.empty();) {
        before = own.size() + ownBuffers.size();
        std::vector<Lexer::ConstantSite> unsettled;
        for (const Lexer::ConstantSite& site : sites) {
            const size_t known = own.size() + ownBuffers.size();
            bool settled = false;
            try {
                settled = prescanNamedConstant(site);
            } catch (const std::exception&) {
                // Not foldable before the parse; the parse records it if it folds there.
            }
            pendingSiblingDecls_ = {};   // a pre-pass: the real parse makes the declarations
            const bool recordedItsOne = !site.topLevelComma && own.size() + ownBuffers.size() != known;
            if (!settled && !recordedItsOne) unsettled.push_back(site);
        }
        sites = std::move(unsettled);
    }
}

bool Parser::prescanNamedConstant(const Lexer::ConstantSite& site) {
    lexer.restore(site.at);
    advance();   // `const`
    const ParserCheckpoint start = checkpoint();
    advance();
    // The type decides most of them without the initializer, which may be a table of thousands
    // of elements: a buffer's type is all that is recorded of it, and only an integer folds.
    if (!site.topLevelComma && !current.isKeyword(sym::KW_AUTO) && !current.isKeyword(sym::KW_THREADLOCAL)) {
        const TypeInfo::ConstPointer type = parseType();
        if (!type) return false;
        if (TypeInfo::ConstPointer buf = CompileContext::concreteBuffer(type)) {
            if (current.type != Token::Type::IDENTIFIER) return false;
            const ISymbol name = current.lexeme;
            advance();
            if (current.lexeme != sym::OP_ASSIGN) return false;
            lexer.context().namedBuffers[visibleHere().unit][name] = buf;
            return true;
        }
        if (!type->isBuffer() && !types().isIntegral(type->unwrap())) return true;
    }
    rewind(start);
    parseGlobalVarDecl();   // records the constant when it folds
    return false;
}

std::unique_ptr<Program> Parser::parse() {
    PROFILE("Parser::parse");
    auto program = std::make_unique<Program>();
    program->module = moduleName_;
    if (!parseImportPreamble(program.get())) return program;
    prescanDeclarations();

    // Main top-level statement loop.
    PROFILE("Parser::stmtLoop");
    // Infinite loop detection
    size_t iterationCount = 0;
    size_t lastTokenPos = static_cast<size_t>(-1);
    int stuckAtSamePositionCount = 0;
    const size_t MAX_ITERATIONS = 100000;  // Safety limit
    const int MAX_STUCK_COUNT = 3;         // Max times at same position

    while (current.type != Token::Type::END_OF_FILE) {
        // Flush type-position `#graft` directives emitted while parsing
        // the PREVIOUS top-level item — they must appear in
        // program.statements at the source position where they were
        // written, before the next item, so the type-checker's graft
        // expansion pass finalizes their placeholder structs before
        // any downstream code that references the bound names is
        // type-checked.
        flushPendingGraftTypeDecls(program.get());

        // Decorator pattern — `@<expr> <decl>`. The `@` token also
        // appears as a standalone pointer-op operator in expression
        // position; here at top-level decl-start, `@<IDENT|expr>` is
        // unambiguously a decorator (the pointer-op uses always have
        // an operand on the left). Parse the decorator expression,
        // loop while more `@`s are stacked, then parse the decorated
        // decl. Build nested DECORATOR_DECLs innermost-first so
        // composition is `@a @b decl` -> a(b(decl)) at expansion.
        if (current.type == Token::Type::AT) {
            std::vector<std::unique_ptr<Node>> decoratorExprs;
            Token firstAtTok = current;
            while (current.type == Token::Type::AT) {
                advance();  // consume `@`
                auto expr = parseExpression(0);
                if (!expr) {
                    reportError("Expected expression after `@`");
                    synchronize();
                    continue;
                }
                decoratorExprs.push_back(std::move(expr));
            }
            // The decorated declaration: an exported one stays an EXPORT_DECL, which the
            // expansion hands to the decorator unwrapped and wraps again around everything
            // the decorator returns. Anything else goes through the regular statement
            // dispatch (function/struct/enum/global). An `export` that yields no declaration
            // (`export using`, `export #from`) has nothing to decorate.
            const Token declTok = current;
            std::unique_ptr<Node> decl;
            if (current.isKeyword(sym::KW_EXPORT)) {
                decl = parseExportDecl();
                if (decl && decl->kind == NodeKind::ERROR_NODE) continue;   // reported
                if (decl && decl->kind != NodeKind::EXPORT_DECL) {
                    reportErrorAt(declTok, "a decorator decorates a declaration; this export is "
                                           "not one");
                    continue;
                }
            } else {
                decl = parseStatement();
            }
            refuseSiblings("a decorator decorates one declaration: declare each name by itself");
            if (!decl) {
                reportError("Expected declaration after decorator(s)");
                continue;
            }
            // Build innermost-first: rightmost decorator wraps the
            // bare decl, prior decorators wrap that, etc. With
            // `@a @b decl`, decoratorExprs = [a, b]; result is
            // DECORATOR_DECL(a, DECORATOR_DECL(b, decl)) — `b` runs
            // first, `a` sees `b`'s output.
            std::unique_ptr<Node> wrapped = std::move(decl);
            for (auto it = decoratorExprs.rbegin(); it != decoratorExprs.rend(); ++it) {
                auto node = Node::makeDecoratorDecl(std::move(*it), std::move(wrapped));
                setLoc(node, firstAtTok);
                wrapped = std::move(node);
            }
            program->statements.push_back(std::move(wrapped));
            continue;
        }

        // Track current position for infinite loop detection
        size_t currentPos = lexer.currentPosition();

        // Check if we're stuck at the same position
        if (currentPos == lastTokenPos) {
            stuckAtSamePositionCount++;
            if (stuckAtSamePositionCount >= MAX_STUCK_COUNT) {
                reportError("Parser infinite loop detected: stuck at same position after error recovery");
                reportError(std::string("  Last token: '") + current.lexeme.c_str() + "' at line " + std::to_string(current.line));
                break;  // Exit parse loop
            }
        } else {
            stuckAtSamePositionCount = 0;  // Reset counter when we make progress
            lastTokenPos = currentPos;
        }

        // Check iteration count (should be roughly proportional to token count)
        iterationCount++;
        if (iterationCount > MAX_ITERATIONS) {
            reportError(std::string("Parser infinite loop detected: too many iterations (") +
                       std::to_string(iterationCount) + ")");
            break;
        }

        if (current.type == Token::Type::SEMICOLON) {
            advance();
            continue;
        }

        // Snapshot the first token of this top-level construct so every
        // pushed decl ends up with a real source location. Individual parsers
        // that already stamp (e.g. #run, #assert, #inline, parseImportDecl)
        // win by writing a non-zero line; we only fill in the gap for the
        // parsers that don't — parseFunctionDecl, parseStructDecl, etc.
        Token topStartTok = current;

        try {
            panicMode = false;  // Reset panic mode for each statement

            // Import after preamble is an error
            if (current.type == Token::Type::KEYWORD) {
                if (current.lexeme == sym::KW_IMPORT) {
                    reportError("import statements must appear before all other declarations");
                    parseImportDecl();  // consume tokens to recover
                    continue;
                }
                if (current.lexeme == sym::KW_EXPORT) {
                    auto stmt = parseExportDecl();
                    if (stmt) {
                        if (stmt->line == 0) setLoc(stmt, topStartTok);
                        appendStatement(program->statements, std::move(stmt));
                    }
                    continue;
                }
            }

            // Handle directives: #if, #else, #endif, #assert, #run (at statement level)
            if (current.type == Token::Type::DIRECTIVE && parseTopLevelDirective(program.get()))
                continue;

            // using Name = Type;  OR  using<T> Name = GenericType<..., T, ...>;
            // OR  using Name = #graft <expr>;
            if (current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_USING) {
                advance();  // consume "using"
                auto usingNode = parseUsingDecl();
                if (usingNode) {
                    // `using = #graft ...;` returned a GRAFT_DIRECTIVE
                    // node; emit it as a top-level statement so the
                    // type-checker drives its expansion in the normal
                    // graft loop. Plain aliases register directly and
                    // return nullptr (nothing to emit).
                    program->statements.push_back(std::move(usingNode));
                }
                continue;
            }

            // struct|union|enum Name;  -- a forward declaration, which registers Name
            // and leaves nothing to emit.
            if (atForwardDecl()) {
                parseForwardDecl();
                continue;
            }

            std::unique_ptr<Node> stmt;
            if (atGlobalVarDecl()) {
                stmt = parseGlobalVarDecl();
            } else {
                stmt = parseStatement();
            }

            if (stmt) {
                if (stmt->line == 0) setLoc(stmt, topStartTok);
                appendStatement(program->statements, std::move(stmt));
            }
        } catch (const std::runtime_error& e) {
            // Report error if not already in panic mode
            if (!panicMode) {
                reportError(e.what());
                panicMode = true;
            }

            // Synchronize to next statement boundary
            synchronize();
        }
    }

    // Final flush of any type-position `#graft <expr>` directives the
    // last-parsed item produced (intra-loop flushes handle the
    // common in-order case -- see below).
    flushPendingGraftTypeDecls(program.get());

    reportUndefinedForwards();
    return program;
}

bool Parser::parseTopLevelDirective(Program* program) {
                // #if conditional compilation
                if (handleConditionalDirective()) return true;
                if (parseAssertOrTraitDirective(program->statements, false)) return true;
                if (current.lexeme == ISYM("run")) {
                    // Top-level #run statement (side effects only)
                    Token tok = current;
                    advance();  // consume "run"
                    auto body = parseBlock();
                    matchPunct(";");  // optional semicolon
                    auto runExpr = Node::makeRunExpr(std::move(body));
                    setLoc(runExpr, tok);
                    auto stmt = Node::makeExprStmt(std::move(runExpr));
                    setLoc(stmt, tok);
                    program->statements.push_back(std::move(stmt));
                    return true;
                }
                if (current.lexeme == ISYM("operator")) {
                    parseOperatorDirective();
                    return true;
                }
                if (current.lexeme == ISYM("literal")) {
                    parseLiteralDirective(program);
                    return true;
                }
                if (current.lexeme == ISYM("on_register")) {
                    parseOnRegisterDirective(program);
                    return true;
                }
                if (isDeclMarker(current)) {
                    // #inline / #noinline / #nodiscard function or operator
                    if (auto decl = parseMarkedDirectiveDecl()) program->statements.push_back(std::move(decl));
                    return true;
                }
                if (current.lexeme == ISYM("on_entry") || current.lexeme == ISYM("on_exit")) {
                    if (auto decl = parseHookDecl()) program->statements.push_back(std::move(decl));
                    return true;
                }
                if (current.lexeme == ISYM("typesuffix")) {
                    parseTypeSuffixDirective(program);
                    return true;
                }
                if (current.lexeme == ISYM("graft")) {
                    // Top-level `#graft <comptime-Syntax-expr>;` --
                    // comptime-evaluate the operand to a SyntaxArena
                    // handle, then splice the referenced AST into
                    // program.statements at this position. Same shape
                    // as the expression-context `#graft` parser branch
                    // (parsePrimary), differing only in that the result
                    // sits in statement position. checkWithExpansion's
                    // pass 2 drives the splice.
                    Token graftTok = current;
                    advance();  // consume "graft"
                    auto operand = parseExpression(0);
                    if (!operand) {
                        reportError("#graft: expected expression of type Syntax");
                        return true;
                    }
                    matchPunct(";");  // optional trailing terminator
                    auto graft = Node::makeGraftDirective(std::move(operand));
                    setLoc(graft, graftTok);
                    program->statements.push_back(std::move(graft));
                    return true;
                }
                if (current.lexeme == ISYM("from")) {
                    // `#from "lib" { extern ... }` at top level. It has to be
                    // handled in this loop, not left to parseStatementBody's
                    // arm, because this branch claims every DIRECTIVE token
                    // before the statement path is ever reached.
                    advance();  // consume "from"; parseFromBlock reads `previous`
                    auto blk = parseFromBlock();
                    if (blk) program->statements.push_back(std::move(blk));
                    return true;
                }
                if (current.lexeme != ISYM("SOB")) {
                    reportError(std::string("Unknown directive: #") + current.lexeme.c_str());
                    return true;
                }
                // SOB falls through to global var decl -- resolveBaseType handles it
                return false;
}

// #operator "lexeme", fixity, precedence, assoc
void Parser::parseOperatorDirective() {
                    advance();  // consume "operator"

                    // Parse string literal for lexeme
                    if (current.type != Token::Type::STRING_LITERAL) {
                        reportError("#operator: expected string literal for operator lexeme");
                        return;
                    }
                    ISymbol opLexeme = ISymbol::intern(current.lexeme.c_str());
                    advance();

                    if (!matchPunct(",")) { reportError("#operator: expected ',' after lexeme"); return; }

                    // Parse fixity identifier
                    if (current.type != Token::Type::IDENTIFIER) {
                        reportError("#operator: expected fixity (prefix, infix, postfix)");
                        return;
                    }
                    Fixity opFixity;
                    if (current.lexeme == ISYM("prefix")) opFixity = Fixity::PREFIX;
                    else if (current.lexeme == ISYM("infix")) opFixity = Fixity::INFIX;
                    else if (current.lexeme == ISYM("postfix")) opFixity = Fixity::POSTFIX;
                    else {
                        reportError("#operator: fixity must be prefix, infix, or postfix");
                        return;
                    }
                    advance();

                    if (!matchPunct(",")) { reportError("#operator: expected ',' after fixity"); return; }

                    // Parse precedence integer
                    if (current.type != Token::Type::INT_LITERAL) {
                        reportError("#operator: expected integer precedence");
                        return;
                    }
                    int opPrec = std::stoi(std::string(current.lexeme.c_str()));
                    advance();

                    if (!matchPunct(",")) { reportError("#operator: expected ',' after precedence"); return; }

                    // Parse associativity
                    if (current.type != Token::Type::IDENTIFIER) {
                        reportError("#operator: expected associativity (left, right)");
                        return;
                    }
                    Assoc opAssoc;
                    if (current.lexeme == ISYM("left")) opAssoc = Assoc::LEFT;
                    else if (current.lexeme == ISYM("right")) opAssoc = Assoc::RIGHT;
                    else {
                        reportError("#operator: associativity must be left or right");
                        return;
                    }
                    advance();
                    matchPunct(";");  // optional semicolon

                    // Identity = (currentModuleName, per-module sequence index).
                    // Same identity reappearing via transitive re-import is
                    // idempotent; same lexeme with a different identity is a
                    // conflict (caller error, naming both source modules).
                    uint32_t opSeqIdx = operatorDirectiveCounter_++;
                    auto regStatus = lexer.callables().registerDynamicOperator(
                        opLexeme, opFixity, opPrec, opAssoc, moduleName_, opSeqIdx);
                    using RR = CallableRegistry::RegisterOpResult;
                    switch (regStatus.result) {
                    case RR::Registered:
                    case RR::IdempotentRedup:
                        break;
                    case RR::InvalidFixity:
                        reportError("#operator: invalid fixity for '" + std::string(opLexeme.c_str()) + "'");
                        break;
                    case RR::InvalidPrecedence:
                        reportError("#operator: precedence out of range for '" + std::string(opLexeme.c_str()) +
                                    "' (must be 1..50)");
                        break;
                    case RR::Conflict: {
                        std::string here = moduleName_.empty() ? "(script)" : moduleName_.c_str();
                        std::string prior;
                        if (regStatus.existingIsBuiltin) {
                            prior = "(language built-in)";
                        } else if (regStatus.existingSourceModule.empty()) {
                            prior = "(script)";
                        } else {
                            prior = regStatus.existingSourceModule.c_str();
                        }
                        reportError("#operator '" + std::string(opLexeme.c_str()) +
                                    "' conflicts with an existing registration: here=" + here +
                                    " (decl #" + std::to_string(opSeqIdx) +
                                    "), conflicts with " + prior +
                                    " (decl #" + std::to_string(regStatus.existingDeclSequenceIndex) + ")");
                        break;
                    }
                    }
}

// #literal [prefix] OPEN+CLOSE lambda (string body, string suffix) -> string { ... }
void Parser::parseLiteralDirective(Program* program) {
                    Token tok = current;

                    // Parse the directive head (prefix + delim pair) via the
                    // lexer's raw-byte scanner — keeps `//` from being lexed
                    // as a line comment and `""` from being lexed as a
                    // string literal. After this returns, the parser's
                    // `current` is stale; advance() resyncs to the next
                    // real token (expected to be `lambda`).
                    ISymbol prefix;
                    char openCh = 0, closeCh = 0;
                    if (!lexer.parseLiteralDeclHead(prefix, openCh, closeCh)) {
                        reportError("#literal: expected [prefix] OPEN+CLOSE sigil pair from the v1 master table "
                                    "([] {} '' \"\" `` // — () and <> are excluded)");
                        return;
                    }
                    advance();  // resync; expect `lambda` keyword

                    if (!matchKeyword("lambda")) {
                        reportError("#literal: handler must be a `lambda` (capture-less anonymous function). "
                                    "`closure` is rejected because comptime evaluation can't bind captures.");
                        return;
                    }

                    // Handler signature: (string body, string suffix) -> string.
                    // Param names are user-chosen — only count + types/return
                    // type checked.
                    //
                    // The #literal handler contract is
                    // `(char* body, char* suffix) -> Syntax`. The params
                    // are char* — a builtin primitive (always wired, even
                    // while string.phorm parses its own #literal), so
                    // there is NO `string`-type dependency and NO bootstrap
                    // chicken-and-egg at the macro boundary. The handler
                    // returns Syntax — a `quote { … }` AST, the result of a
                    // `parse_expr(...)` call, or a `compile_error(msg)`
                    // sentinel. The sigil-literal lowering wraps each
                    // handler call in a GRAFT_DIRECTIVE; the type-checker
                    // comptime-evaluates it, clones the resulting AST out
                    // of the SyntaxArena, and splices it in place.
                    std::vector<ISymbol> paramNames;
                    TypeInfo::Signature paramSig = parseTypes(&paramNames);
                    if (paramSig.size() != 3) {
                        reportError("#literal: handler must take exactly two parameters: (char* body, char* suffix)");
                        return;
                    }
                    auto& tr = lexer.callables().types();
                    auto t_char_ptr = tr.builtins().t_char_ptr;
                    auto t_syntax = tr.builtins().t_syntax;
                    if (paramSig[0] != t_syntax || paramSig[1] != t_char_ptr || paramSig[2] != t_char_ptr) {
                        reportError("#literal: handler signature must be (char* body, char* suffix) -> Syntax");
                        return;
                    }

                    auto body = parseBlock();

                    // Synthesize a unique handler function name keyed on the
                    // (prefix, open, close, sequence index) identity. The
                    // user never types this name; it surfaces only in
                    // stack traces and the literalTable_ -> handler mangle
                    // mapping.
                    uint32_t seqIdx = literalDirectiveCounter_++;
                    // A prefix character that is not an identifier character is spelled by its
                    // code, as open/close are: a `.` in a function name would read back as a
                    // module qualifier (qualifiedCallName).
                    std::string handlerName = "__sigil__";
                    if (prefix.empty()) handlerName += "noprefix";
                    for (const char* p = prefix.c_str(); *p; ++p) {
                        const unsigned char c = static_cast<unsigned char>(*p);
                        if (std::isalnum(c) || c == '_') handlerName += static_cast<char>(c);
                        else handlerName += "_" + std::to_string(static_cast<int>(c));
                    }
                    handlerName += "_";
                    handlerName += std::to_string(static_cast<int>(static_cast<unsigned char>(openCh)));
                    handlerName += "_";
                    handlerName += std::to_string(static_cast<int>(static_cast<unsigned char>(closeCh)));
                    handlerName += "_";
                    handlerName += std::to_string(seqIdx);
                    ISymbol handlerNameSym = ISymbol::intern(handlerName.c_str(), handlerName.size());

                    auto funcType = lexer.callables().types().registerFunctionPointer(paramSig);
                    auto fnDecl = Node::makeFunctionDecl(handlerNameSym, funcType,
                                                         std::move(paramNames), std::move(body));
                    setLoc(fnDecl, tok);
                    // Wrap in EXPORT_DECL so the synthesized handler is
                    // visible to modules that import this one — without it
                    // the .pmod's interface section omits the function, and
                    // the consumer's use-site lowering can't resolve the
                    // handler call. Module-level only; script-level
                    // `#literal` decls don't need this but the wrap is a
                    // no-op when `moduleName_` is empty.
                    auto wrapped = Node::makeExportDecl(std::move(fnDecl));
                    setLoc(wrapped, tok);
                    program->statements.push_back(std::move(wrapped));

                    // Register in literalTable_ under the handler's short
                    // (unmangled) name. The use-site lowering builds an
                    // IDENTIFIER call expression, which resolves through
                    // normal overload lookup — the same path any
                    // user-written function call uses.
                    auto regStatus = lexer.callables().registerLiteral(
                        prefix, openCh, closeCh, handlerNameSym, moduleName_, seqIdx);
                    using RL = CallableRegistry::RegisterLiteralResult;
                    switch (regStatus.result) {
                    case RL::Registered:
                    case RL::IdempotentRedup:
                        break;
                    case RL::Conflict: {
                        std::string here = moduleName_.empty() ? "(script)" : moduleName_.c_str();
                        std::string prior = regStatus.existingSourceModule.empty()
                            ? "(language built-in)"
                            : regStatus.existingSourceModule.c_str();
                        std::string sigil = "'";
                        if (!prefix.empty()) sigil += prefix.c_str();
                        sigil += openCh; sigil += closeCh; sigil += "'";
                        reportError("#literal " + sigil + " conflicts with an existing registration: here=" + here +
                                    " (decl #" + std::to_string(seqIdx) +
                                    "), conflicts with " + prior +
                                    " (decl #" + std::to_string(regStatus.existingDeclSequenceIndex) + ")");
                        break;
                    }
                    case RL::ReservedNoPrefixSlot:
                        reportError("#literal: the no-prefix slot of this delim pair is reserved by the language "
                                    "(`[] {} '' \"\"`); only prefixed forms can register on these pairs");
                        break;
                    case RL::OperatorDelimNeedsPrefix:
                        reportError("#literal: an operator-delimited sigil (`/`) requires a non-empty prefix — "
                                    "a bare `//` form is ambiguous with division and would mislex `a / b`. "
                                    "Use a prefix, e.g. `#literal re // ...` for `re/pattern/`.");
                        break;
                    case RL::NotInMasterTable:
                        // Already reported by parseLiteralDeclHead -- defensive fallthrough.
                        break;
                    }
}

static bool mentionsType(TypeInfo::ConstPointer type, TypeInfo::ConstPointer sought) {
    if (!type) return false;
    if (type == sought || mentionsType(type->base, sought)) return true;
    const auto among = [&](const auto& types) {
        return std::any_of(types.begin(), types.end(),
                           [&](TypeInfo::ConstPointer t) { return mentionsType(t, sought); });
    };
    return among(type->genericTypeArgs) || (!type->isStruct() && among(type->fields.types));
}

bool Parser::parseSignaturePattern(const std::string& directive, const std::vector<ISymbol>& typeParams,
                                   SignaturePattern& pattern) {
    if (matchKeyword("operator")) {
        pattern.isOperator = true;
        if (!parseOperatorSignature(pattern.name, false, nullptr, pattern.signature, pattern.fixity)) return false;
    } else if (current.type == Token::Type::IDENTIFIER) {
        pattern.name = current.lexeme;
        advance();
        pattern.signature = parseTypes(nullptr);
        if (pattern.signature.empty()) return false;
    } else {
        reportError(directive + ": expected a function's name or `operator`");
        return false;
    }
    for (size_t i = 0; i < typeParams.size(); ++i) {
        const TypeInfo::ConstPointer param = lexer.callables().types().getTypeParam(i);
        pattern.typeParams.push_back(param);
        if (std::none_of(pattern.signature.begin(), pattern.signature.end(),
                         [&](TypeInfo::ConstPointer t) { return mentionsType(t, param); })) {
            reportError(directive + ": the signature does not use type parameter '" + typeParams[i].c_str() +
                        "', so nothing would bind it");
            return false;
        }
    }
    return true;
}

// `<T> "NAME" requires operator ==(T, T) -> bool, hash(T) -> size_t;` (trait_requirements.h)
std::string Parser::parseTraitRequirements() {
    advance();  // consume '<'
    std::vector<ISymbol> typeParams;
    size_t valueParamCount = 0;
    if (!parseCallableGenericParams("#trait", typeParams, valueParamCount)) return "";   // reported
    if (typeParams.size() != 1 || valueParamCount != 0)
        return "#trait: a trait is about one type, `#trait<T> \"NAME\" requires ...`";
    if (current.type != Token::Type::STRING_LITERAL) return "#trait: expected string literal for trait name";

    TraitRequirements declared;
    declared.trait = current.lexeme;
    advance();
    if (current.lexeme != ISYM("requires"))
        return "#trait: expected `requires` and the functions the trait needs after `#trait<T> \"NAME\"`";
    advance();
    do {
        SignaturePattern pattern;
        if (!parseSignaturePattern("#trait", typeParams, pattern)) return "";   // reported
        declared.functions.push_back(std::move(pattern));
    } while (matchPunct(","));
    matchPunct(";");  // optional semicolon

    const auto& types = lexer.callables().types();
    const uint64_t known = types.traitBit(declared.trait);
    if (known != 0 && !types.isTraitDerived(known))
        return "#trait: trait '" + std::string(declared.trait.c_str()) + "' exists and is not one declared "
               "with `requires`";
    declared.sourceModule = moduleName_;
    declared.declSequenceIndex = traitRequirementsCounter_++;
    declared.ownUnit = true;
    try {
        lexer.callables().registerTraitRequirements(std::move(declared));
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

// #on_register<T, ...> operator ==(T, T) -> bool { ... }
// #on_register<T, ...> hash(T) -> size_t { ... }
//
// The body becomes an exported function `__on_register__N() -> Syntax` holding each type
// parameter as a Syntax local of its name; registry_hooks.h says when it runs.
void Parser::parseOnRegisterDirective(Program* program) {
    const Token tok = current;
    auto& types = lexer.callables().types();
    advance();  // consume "on_register"
    if (current.lexeme != sym::OP_LT) {
        reportError("#on_register: expected the type parameters it binds, e.g. "
                    "`#on_register<T> operator ==(T, T) -> bool { ... }`");
        return;
    }
    advance();  // consume '<'
    std::vector<ISymbol> typeParams;
    size_t valueParamCount = 0;
    if (!parseCallableGenericParams("#on_register", typeParams, valueParamCount)) return;

    RegistryHook hook;
    bool parsed = false;
    if (valueParamCount != 0) reportError("#on_register binds types, not values");
    else parsed = parseSignaturePattern("#on_register", typeParams, hook.pattern);
    typeParamScope_.clear();
    valueParamScope_.clear();
    if (!parsed) return;

    onRegisterParams_ = typeParams;
    auto body = parseBlock();
    onRegisterParams_.clear();
    if (!body || body->kind != NodeKind::BLOCK) return;

    // `{ Syntax T = _on_register_type(0); ... return T; }`; a bare `return;` leaves early.
    const std::function<void(std::unique_ptr<Node>&)> fillReturns = [&](std::unique_ptr<Node>& n) {
        if (!n || n->kind == NodeKind::LAMBDA) return;
        if (n->kind == NodeKind::RETURN_STMT && !n->returnStmt.value) {
            n->returnStmt.value = Node::makeIdentifier(typeParams[0]);
            setLoc(n->returnStmt.value, tok);
            return;
        }
        n->forEachChildSlot(fillReturns);
    };
    fillReturns(body);
    std::vector<std::unique_ptr<Node>> statements;
    for (size_t i = 0; i < typeParams.size(); ++i) {
        std::vector<std::unique_ptr<Node>> index;
        index.push_back(Node::makeLiteral(ISymbol::intern(std::to_string(i).c_str()), types.builtins().t_i64));
        setLoc(index.back(), tok);
        auto bound = Node::makeCall(Node::makeIdentifier(ISYM("_on_register_type")), std::move(index));
        setLoc(bound->call.callee, tok);
        setLoc(bound, tok);
        statements.push_back(Node::makeVarDecl(types.builtins().t_syntax, typeParams[i], false, std::move(bound)));
        setLoc(statements.back(), tok);
    }
    statements.push_back(std::move(body));
    auto result = Node::makeIdentifier(typeParams[0]);
    setLoc(result, tok);
    statements.push_back(Node::makeReturnStmt(std::move(result)));
    setLoc(statements.back(), tok);
    auto whole = Node::makeBlock(std::move(statements));
    setLoc(whole, tok);

    hook.sourceModule = moduleName_;
    hook.declSequenceIndex = registryHookCounter_++;
    hook.ownUnit = true;
    hook.handlerName = ISymbol::intern(("__on_register__" + std::to_string(hook.declSequenceIndex)).c_str());
    TypeInfo::Signature handlerSignature{types.builtins().t_syntax, types.builtins().t_void};
    auto handler = Node::makeFunctionDecl(hook.handlerName, types.registerFunctionPointer(handlerSignature),
                                          {}, std::move(whole));
    setLoc(handler, tok);
    // Exported, as a #literal's handler is: an importer runs it.
    auto exported = Node::makeExportDecl(std::move(handler));
    setLoc(exported, tok);
    program->statements.push_back(std::move(exported));
    lexer.callables().registerHook(std::move(hook));
}

// #typesuffix T <suffix-token> = <rhs-type>;
void Parser::parseTypeSuffixDirective(Program* program) {
                    Token tok = current;
                    advance();  // consume "typesuffix"
                    if (current.type != Token::Type::IDENTIFIER) {
                        reportError("#typesuffix: expected a binder name, e.g. "
                                    "`#typesuffix T ! = Result<string, T>;`");
                        return;
                    }
                    ISymbol binder = current.lexeme;
                    advance();  // consume binder
                    // Single punctuation/operator suffix token (e.g. `!`, `?`,
                    // `$`). NOT `=` (separator) or `*`/`&&`/`<` (load-bearing
                    // type-grammar tokens) — those keep their built-in meaning.
                    if (current.lexeme == sym::OP_ASSIGN || current.lexeme == sym::OP_STAR
                        || current.lexeme == sym::OP_LT
                        || current.type == Token::Type::END_OF_FILE) {
                        reportError("#typesuffix: expected a suffix token (e.g. `!`, `?`, `$`) "
                                    "before '='; `*`, `&&`, `<` are reserved");
                        return;
                    }
                    std::vector<ISymbol> suffixTokens{ current.lexeme };
                    advance();  // consume the suffix token
                    if (current.lexeme != sym::OP_ASSIGN) {
                        reportError("#typesuffix: expected '=' after the suffix token");
                        return;
                    }
                    advance();  // consume '='
                    // Parse the RHS type with the binder bound to TYPE_PARAM[0].
                    typeParamScope_[binder] = lexer.callables().types().getTypeParam(0);
                    lexer.enterTypeContext();
                    auto rhsType = parseType();
                    lexer.leaveTypeContext();
                    typeParamScope_.clear();
                    matchPunct(";");  // optional trailing terminator
                    if (!rhsType) {
                        reportError("#typesuffix: invalid right-hand-side type");
                        return;
                    }
                    // A conflict is reported at this directive: registering throws it, and the
                    // throw would be reported wherever it is caught, at a later token.
                    const std::string conflict =
                        lexer.callables().types().typeSuffixConflict(suffixTokens, rhsType, moduleName_);
                    if (!conflict.empty()) {
                        reportErrorAt(tok, conflict);
                        return;
                    }
                    lexer.callables().types().registerTypeSuffix(
                        binder, suffixTokens, rhsType, moduleName_);
                    auto decl = Node::makeTypeSuffixDecl(binder, suffixTokens, rhsType, moduleName_);
                    setLoc(decl, tok);
                    program->statements.push_back(std::move(decl));
}

// Is this a global variable declaration at top level?
// Global vars: [const] type name [= expr]; or auto name = expr;
// NOT: function, coroutine, generator, struct, enum
bool Parser::atGlobalVarDecl() {
            bool isGlobalVarDecl = false;

            if (current.type == Token::Type::KEYWORD) {
                ISymbol kw = current.lexeme;
                // Check for keywords that are NOT global var declarations
                if (kw != sym::KW_FUNCTION &&
                    kw != sym::KW_STRUCT && kw != sym::KW_ENUM && kw != sym::KW_UNION &&
                    kw != sym::KW_IF && kw != sym::KW_WHILE && kw != sym::KW_FOR && kw != sym::KW_DO &&
                    kw != sym::KW_SWITCH && kw != sym::KW_WITH && kw != sym::KW_RETURN &&
                    kw != sym::KW_BREAK && kw != sym::KW_CONTINUE && kw != sym::KW_YIELD &&
                    kw != sym::KW_FALLTHROUGH && kw != sym::KW_EXTERN) {
                    // Could be: const, auto, a primitive type, or a type-prefix
                    // keyword that opens a parameterised type (closure<>,
                    // actor<X>, coroutine<T>, generator<T>, function_ptr(...)).
                    // For type-prefix keywords we additionally peek for the
                    // opening '<' / '(' so a bare `actor name() { ... }`
                    // declaration doesn't get misrouted as a global var.
                    bool isTypePrefix = false;
                    if (kw == sym::KW_CONST || kw == sym::KW_THREADLOCAL ||
                        kw == sym::KW_AUTO ||
                        kw == sym::KW_CLOSURE || kw == sym::KW_LAMBDA ||
                        kw == sym::TYPE_INT || kw == sym::TYPE_FLOAT || kw == sym::TYPE_DOUBLE ||
                        kw == sym::TYPE_BOOL || kw == sym::TYPE_CHAR ||
                        kw == sym::TYPE_VOID || kw == sym::TYPE_SIZE_T ||
                        kw == sym::KW_FUNCTION_PTR) {
                        isTypePrefix = true;
                    } else if (kw == sym::KW_ACTOR || kw == sym::KW_COROUTINE) {
                        // These are both function-decl keywords AND type
                        // keywords (actor<T>, coroutine<T>).
                        // Distinguish by the next non-whitespace token: a
                        // type form opens with '<', a declaration starts
                        // with the function name (IDENT) or '('. The
                        // lexer only tokenises '<' as TYPE_LT inside a
                        // type context, so we briefly enter one for the
                        // peek and leave it before restoring state.
                        const ParserCheckpoint saved = checkpoint();
                        lexer.enterTypeContext();
                        advance();  // consume the keyword; next char retokenised in type ctx
                        if (current.type == Token::Type::TYPE_LT) {
                            isTypePrefix = true;
                        }
                        lexer.leaveTypeContext();
                        rewind(saved);
                    }
                    if (isTypePrefix) {
                        isGlobalVarDecl = true;
                    }
                }
            }
            else if (current.type == Token::Type::DIRECTIVE) {
                // #SOB in type position for global var decl
                isGlobalVarDecl = true;
            }
            else if (current.type == Token::Type::IDENTIFIER) {
                // Could be a type name - check if it's registered and followed by identifier
                if (lexer.callables().types().isTypeNameIn(current.lexeme, visibleHere())) {
                    // Use lookahead to check if this is a var decl (type followed by identifier)
                    const ParserCheckpoint saved = checkpoint();

                    // Parse the type
                    parseType();

                    // If followed by identifier, it's a global var decl
                    if (current.type == Token::Type::IDENTIFIER) {
                        isGlobalVarDecl = true;
                    }

                    rewind(saved);
                } else if (isModuleQualifiedTypeAhead()) {
                    // `module.Type name;` -- a MODULE QUALIFIER introducing a type.
                    // Needs its own test because `current.lexeme` here is the
                    // MODULE, which is not a registered type, so the check above
                    // rejects it. Falling through to parseStatement would parse
                    // `fs.Watcher` as a member-access expression and produce NO
                    // GLOBAL AT ALL, with no diagnostic until the first USE.
                    isGlobalVarDecl = true;
                }
            }
            return isGlobalVarDecl;
}

//=============================================================================
// Error Recovery Methods
//=============================================================================

void Parser::reportError(std::string_view message) {
    reportErrorAt(current, message);
}

void Parser::reportErrorAt(const Token& tok, std::string_view message) {
    SourceLocation loc(tok.line, tok.column, tok.sourceId);
    diag.error(Strng(message.data(), message.size()), loc, "");
}

void Parser::rejectBuiltinTypeName(ISymbol name, const Token& at, const char* what) {
    if (!TypeRegistry::isPrimitiveTypeName(name)) return;
    reportErrorAt(at, std::string("'") + name.c_str() + "' is a built-in type name, so a " + what +
                          " cannot take it");
}

void Parser::checkOctalLiteral(const Token& tok) {
    const char* spelling = tok.lexeme.c_str();
    if (spelling[0] != '0' || !std::isdigit(static_cast<unsigned char>(spelling[1]))) return;
    const std::string text = spelling;
    const SourceLocation loc(tok.line, tok.column, tok.sourceId);
    const size_t bad = text.find_first_of("89");
    if (bad != std::string::npos) {
        const Strng msg(("invalid digit '" + std::string(1, text[bad]) + "' in octal literal '" +
                         text + "' (a leading 0 makes an integer literal octal)").c_str());
        diag.error(msg, loc, "remove the leading zeros for a decimal literal");
        return;
    }
    // `00`..`07` read the same in both bases; there is nothing to confirm.
    const size_t first = text.find_first_not_of('0');
    if (first == std::string::npos || text.size() - first == 1) return;
    unsigned long long value;
    try {
        value = std::stoull(text, nullptr, 8);
    } catch (const std::out_of_range&) {
        return;  // the type checker's "too large for any integer type" reports it
    }
    const Strng msg(("'" + text + "' is an octal literal with value " + std::to_string(value) +
                     " (a leading 0 makes an integer literal octal)").c_str());
    diag.warning(msg, loc, Strng(("write " + text.substr(first) + " for the decimal value, or " +
                                  std::to_string(value) + " to keep this one").c_str()));
}

bool Parser::isAtStatementBoundary() const {
    // Check if we're at a point where we can safely resume parsing
    if (current.type == Token::Type::SEMICOLON) return true;
    if (current.type == Token::Type::RBRACE) return true;
    if (current.type == Token::Type::END_OF_FILE) return true;

    // Check for statement keywords
    if (current.type == Token::Type::KEYWORD) {
        ISymbol kw = current.lexeme;
        return kw == sym::KW_FUNCTION || kw == sym::KW_STRUCT || kw == sym::KW_ENUM || kw == sym::KW_UNION ||
               kw == sym::KW_IF || kw == sym::KW_WHILE || kw == sym::KW_FOR || kw == sym::KW_DO ||
               kw == sym::KW_RETURN || kw == sym::KW_BREAK || kw == sym::KW_CONTINUE ||
               kw == sym::KW_CONST || kw == sym::KW_AUTO ||
               kw == sym::KW_IMPORT || kw == sym::KW_EXPORT;
    }

    return false;
}

std::unique_ptr<Node> Parser::parseSplicedStatement() {
    auto stmt = parseSplicedStatementBody();
    refuseSiblings("a spliced text is one statement, and this declares several names: splice each "
                   "separately, or a list with #@");
    return stmt;
}

std::unique_ptr<Node> Parser::parseSplicedStatementBody() {
    if (current.isKeyword(sym::KW_EXPORT)) return parseExportDecl();
    if (current.type == Token::Type::DIRECTIVE &&
        (current.lexeme == ISYM("on_entry") || current.lexeme == ISYM("on_exit")))
        return parseHookDecl();
    if (isDeclMarker(current)) return parseMarkedDirectiveDecl();
    // The same form at a top level and in a block, each of which parses it in its own loop.
    if (current.type == Token::Type::DIRECTIVE && current.lexeme == ISYM("assert"))
        return parseAssertDirective();
    return parseStatement();
}

std::unique_ptr<Node> Parser::parseMarkedDirectiveDecl() {
    Token tok = current;
    std::unique_ptr<Node> decl;
    if (!parseMarkedDecl("", decl)) return nullptr;
    if (decl) setLoc(decl, tok);
    return decl;
}

std::unique_ptr<Node> Parser::parseHookDecl() {
    // #on_entry / #on_exit function foo() -> void { ... }
    // Static registration hook: the annotated function is called from the module's
    // __phorm_init (on_entry) / __phorm_fini (on_exit). Only prefixes a `function` (not an
    // operator).
    const bool isEntry = current.lexeme == ISYM("on_entry");
    const char* directive = isEntry ? "#on_entry" : "#on_exit";
    Token tok = current;
    advance();  // consume "on_entry" / "on_exit"
    if (!(current.type == Token::Type::KEYWORD && current.lexeme == sym::KW_FUNCTION)) {
        reportError(std::string(directive) + ": expected 'function'");
        return nullptr;
    }
    advance();  // consume "function"
    auto decl = parseFunctionDecl();
    if (!decl) return nullptr;
    if (!decl->functionDecl.typeParams.empty() || !decl->functionDecl.valueParams.empty()) {
        reportError(std::string(directive) + ": cannot annotate a generic function");
        return nullptr;
    }
    if (isEntry) decl->functionDecl.onEntry = true;
    else         decl->functionDecl.onExit = true;
    setLoc(decl, tok);
    return decl;
}

// The kind a forward declaration's keyword names, as the registry records it: a
// struct, or an enum whose tag is null (a union) or not.
static bool registeredAs(TypeInfo::ConstPointer t, ISymbol keyword) {
    if (keyword == sym::KW_STRUCT) return t->kind == TypeInfo::Kind::STRUCT;
    if (keyword == sym::KW_UNION) return t->kind == TypeInfo::Kind::ENUM && !t->base;
    if (keyword == sym::KW_ENUM) return t->kind == TypeInfo::Kind::ENUM && t->base;
    throw std::logic_error("registeredAs: not a type keyword");
}

bool Parser::atForwardDecl() {
    if (current.type != Token::Type::KEYWORD ||
        (current.lexeme != sym::KW_STRUCT && current.lexeme != sym::KW_UNION &&
         current.lexeme != sym::KW_ENUM))
        return false;
    const ParserCheckpoint saved = checkpoint();
    advance();
    bool forward = current.type == Token::Type::IDENTIFIER;
    if (forward) {
        advance();
        forward = current.type == Token::Type::SEMICOLON;
    }
    rewind(saved);
    return forward;
}

void Parser::parseForwardDecl() {
    const Token at = current;
    const ISymbol keyword = current.lexeme;
    advance();
    const ISymbol name = current.lexeme;
    advance();
    expectPunct(";");
    declareForward(keyword, name, at);
}

void Parser::refuseForwardDecl(ISymbol keyword, ISymbol name, bool generic, const Token& at) {
    const std::string what = std::string(keyword.c_str()) + " '" + name.c_str() + "'";
    const std::string msg = generic
        ? "a generic " + std::string(keyword.c_str()) + " cannot be forward-declared"
        : "the forward declaration of " + what + " is not at the top level of a module, "
          "where forward declarations go";
    diag.error(Strng(msg.c_str()), SourceLocation(at.line, at.column, at.sourceId), "");
}

void Parser::declareForward(ISymbol keyword, ISymbol name, const Token& at) {
    const std::string what = std::string(keyword.c_str()) + " '" + name.c_str() + "'";
    auto report = [&](const std::string& msg) {
        diag.error(Strng(msg.c_str()), SourceLocation(at.line, at.column, at.sourceId), "");
    };
    if (types().findGenericTemplate(name, moduleName_)) {
        report(what + " is generic; a forward declaration names a type without parameters");
        return;
    }
    for (const ForwardDecl& f : forwardDecls_)
        if (f.name == name) {
            if (f.keyword != keyword)
                report(what + " was forward-declared as a " + f.keyword.c_str() + " already");
            return;   // a repeat
        }
    if (TypeInfo::ConstPointer existing = types().get(name, moduleName_)) {
        // Already defined: as in C, a later forward declaration says nothing new.
        if (!registeredAs(existing, keyword))
            report(what + " names a type already defined as something else");
        return;
    }
    if (keyword == sym::KW_STRUCT)
        types().registerStruct(name.c_str(), moduleName_, ISymbol());
    else
        types().registerEnum(name.c_str(), nullptr, {}, {}, moduleName_, ISymbol());
    forwardDecls_.push_back({name, keyword, at});
}

bool Parser::defineForwarded(ISymbol keyword, ISymbol name, bool generic, const Token& at) {
    for (auto it = forwardDecls_.begin(); it != forwardDecls_.end(); ++it) {
        if (it->name != name) continue;
        std::string mismatch;
        if (it->keyword != keyword)
            mismatch = std::string("'") + name.c_str() + "' was forward-declared as a " +
                       it->keyword.c_str() + ", and is defined here as a " + keyword.c_str();
        else if (generic)
            mismatch = std::string("'") + name.c_str() + "' was forward-declared without type "
                       "parameters, and is defined here with them";
        forwardDecls_.erase(it);
        if (mismatch.empty()) return true;
        diag.error(Strng(mismatch.c_str()), SourceLocation(at.line, at.column, at.sourceId), "");
        return false;
    }
    return true;
}

void Parser::reportUndefinedForwards() {
    for (const ForwardDecl& f : forwardDecls_) {
        const std::string msg = std::string(f.keyword.c_str()) + " '" + f.name.c_str() +
                                "' is declared here but never defined";
        diag.error(Strng(msg.c_str()), SourceLocation(f.at.line, f.at.column, f.at.sourceId), "");
    }
    forwardDecls_.clear();
}

void Parser::synchronize() {
    panicMode = true;

    // CRITICAL: Always consume at least one token to guarantee forward progress
    // Otherwise, if we're already at a statement boundary, we'll loop infinitely
    if (current.type != Token::Type::END_OF_FILE) {
        advance();
    }

    // Skip tokens until we find a statement boundary
    while (!isAtStatementBoundary() && current.type != Token::Type::END_OF_FILE) {
        advance();
    }

    // If we stopped at a semicolon, consume it
    if (current.type == Token::Type::SEMICOLON) {
        advance();
    }
}
