// ============================================================================
// IRGen - GPR-First IR Generator Implementation
// ============================================================================

#include <inphorm/instr_table.h>  // kInstrTable : AsmInstr -> EncoderInstruction
#include <inphorm/phys_reg_set.h>
#include <inphorm/vreg.h>

#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>
#include <platphorm/runtime_helpers.h>   // phorm_freeze_begin/end (comptime materialization)
#include <platphorm/symbol_resolve.h>

#include <transphorm/asm_name.h>
#include <transphorm/borrow_frame_audit.h>   // auditBorrowTempFrames: the check's frames vs IRGen's scopes
#include <transphorm/borrow_infer.h>   // borrowFactsHoldingParams: a body no check saw
#include <transphorm/callable_registry.h>
#include <transphorm/environment_builder.h>
#include <transphorm/execution_context.h>
#include <transphorm/interpreter.h>
#include <transphorm/ir_access.h>   // InstrAccess::isNoDef (#asm operand routing)
#include <transphorm/ir_operand_shape.h>   // opshape::operandShape (#asm operand -> slot routing)
#include <transphorm/irgen.h>
#include <transphorm/macro_debug.h>   // MACRO_LOG (frame-mode disagreement probe)
#include <transphorm/mem_operand.h>    // isMaskedStore: its #asm operand order
#include <transphorm/memory_layout.h>
#include <transphorm/module_debug.h>
#include <transphorm/module_loader.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_flags.h>   // kOmitFp (frameless mode) + kAsmDebug (#asm lowering trace)
#include <transphorm/phorm_runtime.h>
#include <transphorm/registry_debug.h>
#include <transphorm/stmt_exit.h>   // the loop depth of a statement that leaves its loop
#include <transphorm/Strng.h>
#include <transphorm/sysv_abi.h>   // SysV aggregate classification (no-op on Windows)
#include <transphorm/type_registry.h>

#include <transphorm/cfg/cfg_debug.h>    // CFG_DEBUG_PRINT / kCfgDebug (loop-rotation decisions)
#include <transphorm/cfg/frame_layout.h> // FrameLayout::patchPrologue
#include <transphorm/cfg/pipeline.h>
#include <transphorm/cfg/transforms/loop_rotate_ssa.h> // maxCarriedForRotate
//#include "cfg/transforms/reg_alloc.h"
#include <algorithm>
#include <stdexcept>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <functional>


// ============================================================================
// irgen_stmts.cpp -- statements + frame prologue/epilogue
// ============================================================================


// ============================================================================
// Loop Context (for break/continue)
// ============================================================================

void IRGen::pushLoop(BasicBlock* breakTarget, BasicBlock* continueTarget, size_t scopeDepth, ISymbol name) {
    loopStack_.push_back({breakTarget, continueTarget, scopeDepth, false, name, loopDepth() + 1});
}

size_t IRGen::loopDepth() const {
    return loopStack_.empty() ? 0 : loopStack_.back().depth;
}

void IRGen::popLoop() {
    assert(!loopStack_.empty());
    loopStack_.pop_back();
}

// A loop's CONDITION or INCREMENT clause. Both run per iteration, but `emitLoop` pushes
// the loop context around the BODY only, so `plan.emitExitTest` runs before the push and
// `plan.emitAdvance` after the pop. Without this entry a call there is generated with
// `loopStack_` empty, and `canExpandInline`'s hot-only arm declines it: a `while` that
// steps in its body would inline `advance` where the equivalent `for` would not.
//
// Pushed as a NON-target entry: `currentLoop()` skips it, so break and continue still
// resolve to the innermost real loop, which for a clause is the ENCLOSING loop.
void IRGen::pushPerIterationClause() {
    loopStack_.push_back({nullptr, nullptr, 0, true, ISymbol(), loopDepth() + 1});
}

void IRGen::popPerIterationClause() {
    popNonTarget("per-iteration clause");
}

void IRGen::popNonTarget(const char* what) {
    if (loopStack_.empty() || !loopStack_.back().notATarget)
        throw std::runtime_error(std::string("IRGen: ") + what + " push/pop mismatch");
    loopStack_.pop_back();
}

bool IRGen::pushIfLeavesLoop(const Node& stmt) {
    JumpDepths to;
    to.atReturn = static_cast<int>(inlineStack_.empty() ? 0 : inlineStack_.back().callerLoopDepth);
    const int here = static_cast<int>(loopDepth());
    if (here == to.atReturn) return false;   // in no loop of this body
    to.atBreak = [this](ISymbol label) {
        const LoopContext* loop = targetLoop(label);
        if (!loop) throw std::logic_error("IRGen: a `break` in no enclosing loop");
        return static_cast<int>(loop->depth) - 1;
    };
    const int left = loopDepthLeftFor(stmt, to);
    if (left < 0 || left == here) return false;
    loopStack_.push_back({nullptr, nullptr, 0, true, ISymbol(), static_cast<size_t>(left)});
    return true;
}

IRGen::LoopContext* IRGen::currentLoop() {
    // The innermost entry that is a real loop. A clause entry carries no targets, so
    // returning one would silently turn a `break` reached from inside a loop
    // condition into a no-op.
    for (size_t i = loopStack_.size(); i > 0; --i) {
        if (!loopStack_[i - 1].notATarget) return &loopStack_[i - 1];
    }
    return nullptr;
}

IRGen::LoopContext* IRGen::targetLoop(ISymbol label) {
    if (label.empty()) return currentLoop();
    for (size_t i = loopStack_.size(); i > 0; --i) {
        if (!loopStack_[i - 1].notATarget && loopStack_[i - 1].name == label) return &loopStack_[i - 1];
    }
    // The checker refuses a label no loop around the statement has (checkLoopLabelRef).
    throw std::logic_error(std::string("IRGen: no enclosing loop labeled '") + label.c_str() + "'");
}

// ============================================================================
// Statement Code Generation
// ============================================================================

void IRGen::genStmt(const Node& stmt) {
    PROFILE("IRGen::genStmt");
    GenNodeFrame frame(this, stmt);
    fieldAddrs_.clear();
    // Watermark: whatever is already pending belongs to an ENCLOSING expression
    // and is not this statement's to destroy. Statements NEST inside
    // expressions -- a backtick interpolation is a block expression -- so
    // without this an inner statement would free an outer call's live argument.
    const size_t tempWatermark = pendingTemporaries_.size();
    // A full statement's owned temporaries die at its end, as clang's ExprWithCleanups and
    // gcc's CLEANUP_POINT_EXPR make them: open a temporary scope (see StmtTempScope). Taken
    // back out if the statement owned nothing, which is the common case. A declaration whose
    // temporaries outlive it (extendTemporaries, a range-for's source) opens none: its slot
    // temporaries take the enclosing scope, and its pending ones move there at the end.
    const bool extendsTemps = stmt.kind == NodeKind::VAR_DECL && stmt.varDecl.extendTemporaries;
    const bool fullStmt = (stmt.kind == NodeKind::VAR_DECL && !extendsTemps) ||
                          stmt.kind == NodeKind::EXPR_STMT;
    BasicBlock* tempBeginBlock = nullptr;
    size_t tempBeginIdx = 0;
    if (fullStmt && currentBlock_) {
        tempBeginBlock = currentBlock_;
        tempBeginIdx = currentBlock_->instructions.size();
        const int64_t id = nextScopeId_++;
        emit(Instr::scope_begin(id));
        stmtTempScopes_.push_back({id, scopeIdStack_.size(), currentBlock_});
        if (borrowFrameAuditEnabled()) frameAudit_.openers[id] = &stmt;
    }
    const bool leavesLoop = pushIfLeavesLoop(stmt);
    switch (stmt.kind) {
        case NodeKind::BLOCK:
            genBlock(stmt);
            break;
        case NodeKind::VAR_DECL:
            genVarDecl(stmt);
            break;
        case NodeKind::IF_STMT:
            genIf(stmt);
            break;
        case NodeKind::WHILE_STMT:
            genWhile(stmt);
            break;
        case NodeKind::DO_STMT:
            genDoWhile(stmt);
            break;
        case NodeKind::FOR_STMT:
            genCStyleFor(stmt);
            break;
        case NodeKind::RANGE_FOR_STMT:
            genRangeFor(stmt);
            break;
        case NodeKind::FOREACH_STMT:
            genFor(stmt);
            break;
        case NodeKind::RETURN_STMT:
            genReturn(stmt);
            break;
        case NodeKind::CALLER_RETURN_STMT:
            genCallerReturn(stmt);
            break;
        case NodeKind::EXPR_STMT:
            genExprStmt(stmt);
            break;
        case NodeKind::BREAK_STMT: {
            auto* loop = targetLoop(stmt.breakStmt.label);
            if (loop && loop->breakTarget) {
                // Emit SCOPE_END for all scopes being exited
                emitScopeExits(loop->scopeDepth);
                emit(Instr::jmp(loop->breakTarget));
                addSuccessor(currentBlock_, loop->breakTarget);
            }
            break;
        }
        case NodeKind::CONTINUE_STMT: {
            auto* loop = targetLoop(stmt.continueStmt.label);
            if (loop && loop->continueTarget) {
                // Emit SCOPE_END for all scopes being exited
                emitScopeExits(loop->scopeDepth);
                emit(Instr::jmp(loop->continueTarget));
                addSuccessor(currentBlock_, loop->continueTarget);
            }
            break;
        }
        case NodeKind::SWITCH_STMT:
            genSwitchStmt(stmt);
            break;
        case NodeKind::FALLTHROUGH_STMT:
            // Fallthrough is handled within genSwitchStmt() via hasFallthrough flag.
            // Standalone fallthrough statements should not reach here during normal
            // code generation since we iterate over case bodies directly.
            throw std::runtime_error("FALLTHROUGH_STMT outside switch");
        case NodeKind::YIELD_STMT:
            genYieldStmt(stmt);
            break;
        case NodeKind::ASM_BLOCK:
            genAsmBlock(stmt);
            break;
        case NodeKind::WITH_STMT:
            // The parser wrote each `.field` as `obj.field`: the body is ordinary code.
            if (stmt.withStmt.body) genStmt(*stmt.withStmt.body);
            break;
        // Declarations and compile-time directives: registered or evaluated before IRGen,
        // nothing to emit where they stand.
        case NodeKind::STRUCT_DECL:
        case NodeKind::ENUM_DECL:
        case NodeKind::FUNCTION_DECL:
        case NodeKind::COROUTINE_FUNCTION_DECL:
        case NodeKind::ACTOR_FUNCTION_DECL:
        case NodeKind::EXTERN_DECL:
        case NodeKind::TYPESUFFIX_DECL:
        case NodeKind::ASSERT_DIRECTIVE:
            break;
        default:
            throw std::logic_error(std::string("IRGen::genStmt: no lowering for node kind ") +
                                   std::to_string(static_cast<int>(stmt.kind)));
    }

    // Drop any temporaries created during this statement
    // (temporaries consumed by variable storage are already removed)
    if (extendsTemps) scopeTemporaries(tempWatermark);
    else dropTemporaries(tempWatermark, stmt);
    fieldAddrs_.clear();
    if (leavesLoop) popNonTarget("statement leaving its loop");

    if (tempBeginBlock) {
        const int64_t id = stmtTempScopes_.back().id;
        stmtTempScopes_.pop_back();
        if (!scopesWithOwnedSlots_.count(id)) {
            auto& ins = tempBeginBlock->instructions;
            if (tempBeginIdx < ins.size() && ins[tempBeginIdx].op == OpRegistry::SCOPE_BEGIN &&
                ins[tempBeginIdx].imm == id)
                ins.erase(ins.begin() + static_cast<long>(tempBeginIdx));
        } else {
            // As popScope: a statement that ended in a jump or return already left the
            // scope through emitScopeExits.
            const bool terminated = currentBlock_ && !currentBlock_->instructions.empty() &&
                (currentBlock_->instructions.back().isReturn() ||
                 currentBlock_->instructions.back().op == Op::X86_JMP ||
                 currentBlock_->instructions.back().op == Op::X86_RET);
            if (currentBlock_ && !terminated) emit(Instr::scope_end(id));
        }
    }
}

void IRGen::genBlock(const Node& block) {
    assert(block.kind == NodeKind::BLOCK);
    GenNodeFrame frame(this, block);   // the block opens its scope, whoever generates it
    pushScope();
    for (size_t i = 0; i < block.block.statements.size(); ++i) {
        genStmtInList(block.block.statements, i);
    }
    popScope();
}

void IRGen::genStmtInList(const std::vector<std::unique_ptr<Node>>& stmts, size_t i) {
    if (fieldwiseInitialized(stmts, i)) fieldwiseInitDecls_.insert(stmts[i].get());
    genStmt(*stmts[i]);
}

// Does `n` name `var` anywhere -- read, write, address, or a closure's capture?
static bool mentionsVar(const Node& n, ISymbol var) {
    if (n.kind == NodeKind::IDENTIFIER && n.identifier.name == var) return true;
    bool found = false;
    n.forEachChild([&](const Node& c) { if (!found) found = mentionsVar(c, var); });
    return found;
}

// A struct declared without an initializer whose every field the statements right after
// it assign needs no zero fill: padding has no defined value, so the fill writes only bytes
// those assignments overwrite before anything can read them. This is `= noinit` inferred,
// under noinit's own rule that nothing reads the variable first -- the constructor idiom
// `T r; r.x = x; r.y = y; return r;` and regex's DfaStep return zero-filled on every call.
// Each statement is a plain `v.f = rhs`: the builtin assignment, which reads nothing of v,
// with an rhs that does not name v (v's address cannot have left yet, so nothing else
// reaches it). The type needs no cleanup, so no assignment destroys an old field value
// and no destructor sees an unwritten byte.
bool IRGen::fieldwiseInitialized(const std::vector<std::unique_ptr<Node>>& stmts, size_t i) const {
    const Node& decl = *stmts[i];
    if (decl.kind != NodeKind::VAR_DECL || decl.varDecl.init || decl.varDecl.noInit) return false;
    TypeInfo::ConstPointer type = decl.varDecl.typeInfo;
    if (type && type->isConst() && type->base) type = type->base;
    if (!type || type->kind != TypeInfo::Kind::STRUCT || types_.needsCleanup(type)) return false;
    const size_t nFields = type->fields.size();
    if (nFields == 0) return false;
    const ISymbol var = decl.varDecl.name;
    std::vector<bool> assigned(nFields, false);
    size_t left = nFields;
    for (size_t k = i + 1; k < stmts.size() && left > 0; ++k) {
        const Node& s = *stmts[k];
        if (s.kind != NodeKind::EXPR_STMT || !s.exprStmt.expr) return false;
        const Node& e = *s.exprStmt.expr;
        if (e.kind != NodeKind::BINARY || e.binary.lexeme != sym::OP_ASSIGN || e.binary.resolvedOp)
            return false;
        const Node& lhs = *e.binary.left;
        if (lhs.kind != NodeKind::MEMBER_ACCESS || !lhs.memberAccess.object ||
            lhs.memberAccess.object->kind != NodeKind::IDENTIFIER ||
            lhs.memberAccess.object->identifier.name != var)
            return false;
        if (mentionsVar(*e.binary.right, var)) return false;
        size_t f = 0;
        while (f < nFields && type->fields.names[f] != lhs.memberAccess.member) ++f;
        if (f == nFields) return false;
        if (!assigned[f]) { assigned[f] = true; --left; }
    }
    return left == 0;
}

void IRGen::genVarDecl(const Node& decl) {
    PROFILE("IRGen::genVarDecl");
    assert(decl.kind == NodeKind::VAR_DECL);

    const auto& varDecl = decl.varDecl;
    ISymbol name = varDecl.name;  // Already interned by parser
    TypeInfo::ConstPointer type = varDecl.typeInfo;

    // `const` HAS NO RUNTIME REPRESENTATION, so lower a `const T` declaration exactly as a
    // `T` one: the layouts are identical, and whether writes are legal was already settled in
    // the type checker. Only CONST_ is stripped, not RVALUEREF, which does change lowering.
    //
    // NOT cosmetic. `const T` is a DISTINCT interned TypeInfo, and the construction decisions
    // below compare types by POINTER IDENTITY (`initType != type`, then `initType == type`).
    // Holding the wrapper, `const Array<T> ca = a;` would take the converting-ctor branch,
    // find no constructor, fail the `initType == type` guard that gates the copy/move-ctor
    // lookup, and fall through to a SHALLOW copy of the array's handle. Drop elaboration
    // asks `needsCleanup`, which DOES unwrap, so the alias is still dropped: two owners of
    // one heap block, freed twice.
    if (type && type->isConst() && type->base) type = type->base;

    // Determine storage based on type. Past the struct, buffer and enum kinds nothing
    // is address-carried (every other kind is at most a pointer wide), and no local is
    // a `T&&`: the checker declares one as T.
    const Home home = [&]() -> Home {
        if (type && types_.isFloatingPoint(type))      return genFloatVarDecl(varDecl, type);
        if (type->kind == TypeInfo::Kind::STRUCT)      return genStructVarDecl(decl, type);
        if (type->isBuffer())                          return genBufferVarDecl(varDecl, type);
        if (type->kind == TypeInfo::Kind::ENUM)        return genEnumVarDecl(varDecl, type);
        if (!type->isRvalueRef() && !type->isAddressCarried())
            return genScalarVarDecl(varDecl, type);
        throw std::logic_error(std::string("genVarDecl: no lowering for local '") +
                               name.c_str() + "' of type '" + type->name.c_str() + "'");
    }();

    declareVar(name, VarInfo(home, Drop::AtScopeEnd, Own::Owned, type));
}

void IRGen::settleOwnedSlot(int32_t slot, bool moved) {
    if (slot != INT32_MIN && moved) emit(Instr::consume_slot(slot));
}

IRGen::Home IRGen::genFloatVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type) {
    std::optional<Home> home;
    {
        // Float/double goes in XMM
        // float 4 / double 8. (SpillLower's FP path still stores movsd
        // regardless, so this is bookkeeping today, not a narrowing.)
        home = Home::ofRegister(allocXmmFor(type), type, false);

        if (varDecl.init) {
            VReg initReg = genExpr(*varDecl.init, type, NO_REG);
            if (initReg != home->reg) {
                // Move to allocated register
                if (isDoubleType(type)) {
                    emit(Instr::movsd_rr(home->reg,
                                         initReg));
                } else {
                    emit(Instr::movss_rr(home->reg,
                                         initReg));
                }
                freeXmm(initReg);
            }
        } else if (!varDecl.noInit) {
            // No initializer: universal initialization still applies, so the
            // XMM home must be DEFINED here -- every other type path zero-fills.
            // Without this a bare `double d;` read before any assignment (e.g. the
            // generic `V default_val;` that umap's get() passes straight to set())
            // is an undefined vreg that RegRewrite rejects as uncolored.
            // Materialize +0.0 the way an FP literal does -- integer bits in a
            // GPR, bitcast across with MOVQ -- since there is no immediate form
            // for an XMM load.
            VReg zeroBits = allocGprWord();
            emit(Instr::mov_ri(zeroBits, 0));
            emit(Instr::movq_xr(home->reg, zeroBits));
            freeGpr(zeroBits);
        }
    }
    // An address-taken float (`&x`, scanForByRefVars) is slot-resident from its DEFINITION,
    // as an integer local is (genScalarVarDecl): an XMM home would be spilled to a slot only
    // at the &-site, and a read on a path bypassing that site would read the slot
    // uninitialised (`double a = 7.0; if (go) bump(&a); return a;` with go false).
    if (varsNeedingStack_.count(varDecl.name)) {
        const Home slot = Home::ofSlot(allocSlotFor(type),
                                       type, false);
        if (varDecl.init || !varDecl.noInit) {
            writeValue(VarInfo(slot, Drop::AtScopeEnd, Own::Owned, type), home->reg);
        } else {
            freeXmm(home->reg);
        }
        return slot;
    }
    return *home;
}

// A struct local (Array<T> is one).
IRGen::Home IRGen::genStructVarDecl(const Node& decl, TypeInfo::ConstPointer type) {
    const auto& varDecl = decl.varDecl;
    const ISymbol name = varDecl.name;
    std::optional<Home> home;
    {
        // NRVO: alias the variable to the hidden return pointer instead of
        // allocating local stack storage. The variable is constructed directly
        // in the caller's memory — no copy at return time.
        home = aliasNrvoOrAllocStack(name, type);
        const bool isNrvoVar = home->inRegister();
        if (kActorDebug) {
            fprintf(stderr, "[IRGen] genVarDecl STRUCT '%s': nrvo=%d slot=%d reg=%d func=%s\n",
                    name.c_str(), isNrvoVar, home->slot, static_cast<int>(home->reg.num()),
                    currentFunc_ ? currentFunc_->name.c_str() : "?");
        }

        // Helper: get the struct's address register (NRVO uses hiddenRetPtrVReg directly)
        auto getStructAddr = [&]() -> VReg { return slotAddrReg(*home); };

        // Track whether the CALL wrote directly to our stack slot (directReturn).
        // When true, DE tracks the CALL result at our offset — skip STACK_ALLOC to
        // avoid double-tracking the same memory.
        if (varDecl.init) {
            auto initType = getExprType(*varDecl.init);
            CallableInfo* convertCtor = structInitCtor(varDecl, initType, type);
            if (convertCtor) genStructCtorInit(varDecl, *home, convertCtor, initType, type);
            else             genStructValueInit(varDecl, *home, initType, type);
        } else if (!varDecl.noInit && !fieldwiseInitDecls_.count(&decl)) {
            // No initializer: pure zero-init. No default constructor is
            // invoked, no field constructors are recursed into -- `T x;` is
            // exactly "zero the bytes". The user opts in explicitly via
            // `T x = T(args);` when they want a constructor to run.
            // NEEDS_INIT types reach this path only via a checker bug
            // (checkVarDecl rejects them earlier). `T x = noinit;` skips this
            // entirely -- the slot is left uninitialized (checker barred
            // cleanup types, so no destructor runs on garbage at scope exit).
            VReg structAddrReg = getStructAddr();
            emitInlineZero(structAddrReg, type->size);
            if (!isNrvoVar) freeGpr(structAddrReg);
        }

        // Mark struct for DROP at scope exit if it needs cleanup
        // (user destructor or fields with destructors). DE will create a
        // TrackedAllocation. Skip for NRVO variables -- caller owns the
        // memory, no DROP needed. (directReturn needs no special handling:
        // drop_elab doesn't auto-track large CALL returns, so there's no
        // double-tracking risk.)
        if (types_.needsCleanup(type) && !isNrvoVar) {
            emit(Instr::stack_alloc(home->slot, currentScopeId(), type));
        }
        // The layout marker for this slot was emitted by aliasNrvoOrAllocStack,
        // which is where the slot is claimed and which already excludes NRVO.
    }
    return *home;
}

bool IRGen::constructsType(const Node& init, TypeInfo::ConstPointer type) const {
    if (init.kind != NodeKind::CALL || !init.call.isConstructorCall || !init.call.resolvedCallable) return false;
    const auto& sig = init.call.resolvedCallable->signature;
    return !sig.empty() && sig[0] && type && sig[0]->unwrap() == type->unwrap();
}

// The constructor a struct local's initializer runs, if any: an explicit `Foo(args...)`,
// a converting one from a different type, or the copy / move constructor a same-type
// lvalue needs.
CallableInfo* IRGen::structInitCtor(const VarDeclData& varDecl, TypeInfo::ConstPointer initType,
                                    TypeInfo::ConstPointer type) {
            CallableInfo* convertCtor = nullptr;
            // Check for explicit constructor call: Foo f = Foo(args...)
            if (constructsType(*varDecl.init, type)) {
                convertCtor = varDecl.init->call.resolvedCallable;
            }
            // Check for converting constructor: init type differs from var type.
            // A move-init `T x = move(y)` lands here too: initType is T&& (!= T), and
            // findConstructor resolves the move ctor -- synthesized or hand-written,
            // both registered under the regular type name with signature (T, T&&).
            else {
                convertCtor = callables_.findConvertingConstructor(type, initType);
            }

            // Also check for copy/move constructor: same type init needs deep copy or move
            // Skip for owned expressions (CALL, literals) — ownership transfers directly.
            // Also skip when init is a BLOCK_EXPR or IF_EXPR whose trailing
            // value is itself owning: the value is produced by a fresh
            // local (block-NRVO) or by branch values that each construct
            // afresh, so the var-decl can NRVO directly into its slot
            // instead of invoking copy semantics. Recursive check so a
            // ternary-of-block-exprs (the canonical backtick interp shape)
            // is recognised end-to-end.
            // effectivelyOwnedExpr (ast.h) is the shared owned-rvalue predicate
            // so genContainerFor and the for-loop desugar classify a temporary
            // source identically.
            // The same type up to const is a copy: a `const string` initializer of a `string`
            // copies through `string(const string* src)`, found from the initializer's own
            // pointer type.
            if (!convertCtor && initType && TypeRegistry::withoutConst(initType) == type &&
                types_.needsCleanup(type)
                && !effectivelyOwnedExpr(*varDecl.init)) {
                auto* ptrType = types_.registerPointer(initType);
                convertCtor = callables_.findConstructor(type, {ptrType});
                // If no copy constructor, try move constructor (T&&).
                // Move zeros the source, preventing double-free when extracting
                // from enum payloads or other borrowed contexts. Never from a const one.
                if (!convertCtor && !initType->isConst()) {
                    auto* rvalueRefType = types_.registerRvalueRef(type);
                    convertCtor = callables_.findConstructor(type, {rvalueRefType});
                }
            }
            return convertCtor;
}

void IRGen::genStructCtorInit(const VarDeclData& varDecl, const Home& home,
                              CallableInfo* convertCtor, TypeInfo::ConstPointer initType,
                              TypeInfo::ConstPointer type) {
            const bool isNrvoVar = home.inRegister();
            {
                // Constructor path: zero-init the var's slot, then call the
                // new-form ctor `function T(args...) -> T` with the slot as
                // the hidden return pointer. User args follow.
                VReg structAddrReg = slotAddrReg(home);
                emitInlineZero(structAddrReg, type->size);

                std::vector<VReg> userArgs;
                std::vector<TypeInfo::ConstPointer> userArgTypes;

                if (constructsType(*varDecl.init, type)) {
                    // Explicit constructor call: Foo f = Foo(a, b, c)
                    const auto& callArgs = varDecl.init->call.args;
                    for (size_t i = 0; i < callArgs.size(); ++i) {
                        auto paramType = convertCtor->signature[i + 1]; // skip return T
                        userArgs.push_back(genParamArgument(*callArgs[i], paramType,
                                                            convertCtor, i, false));
                        userArgTypes.push_back(paramType);
                    }
                } else {
                    // Converting / copy / move constructor: Foo f = expr.
                    // Copy ctor expects T* (address), move ctor expects T&&.
                    auto paramType = convertCtor->signature[1]; // first user param
                    bool paramPassByPtr = paramType &&
                        ((paramType->isPointer() && types_.needsCleanup(initType)) || paramType->isRvalueRef());
                    // A by-pointer source is moved from (consumed); a converted one is the
                    // constructor's argument, which a call borrows and its temporary drops.
                    TypeInfo::ConstPointer argType = paramType;
                    VReg initReg = NO_REG;
                    if (paramPassByPtr) {
                        initReg = genArgumentAddress(*varDecl.init, initType);
                        consumeTemporary(initReg);
                    } else {
                        bool fromData = false;
                        initReg = genConvertSource(*varDecl.init, initType, convertCtor, &argType, &fromData);
                    }
                    userArgs.push_back(initReg);
                    userArgTypes.push_back(argType);
                }

                emitCtorToAddr(structAddrReg, convertCtor, userArgs, userArgTypes, type);
                if (!isNrvoVar) freeGpr(structAddrReg);
                for (VReg arg : userArgs) freeGpr(arg);
            }
}

// Whether `init` is a call whose result is `type` itself, returned through the hidden return
// pointer -- so the callee can build it in a caller-chosen slot. Not an intrinsic (its result
// is a pointer in RAX, not prepareCallResult's slot: genCall's dispatch check), and not a
// function returning `T*` (the value-return ABI: the caller derefs and copies).
bool IRGen::callReturnsTypeByAddress(const Node& init, TypeInfo::ConstPointer type) {
    if (init.kind != NodeKind::CALL || !type->returnByAddress()) return false;
    const CallableInfo* callable = init.call.resolvedCallable;
    if (callable && callable->kind == CallableInfo::ImplKind::INTRINSIC) return false;
    const TypeInfo::ConstPointer retType = callable && !callable->signature.empty() ? callable->signature[0] : nullptr;
    return retType == type;
}

// A local's home as the destination its initializer builds in, through `dest`. Only the
// initializer's own value can build there (a destination is an argument, genExprInto), never
// an argument of it. `ownedDestSlot` gets the address register a non-NRVO home needs; the
// caller frees it when the initializer did not build there.
void IRGen::homeDestForInit(const VarDeclData& varDecl, const Home& home, Dest& dest, VReg& ownedDestSlot) {
    if (home.inRegister()) {
        // aliasNrvoOrAllocStack already stored the destination in home.reg:
        // hiddenRetPtrVReg for function-level NRVO, the block's for block-level NRVO.
        dest = Dest{home.reg, varDecl.typeInfo};
        return;
    }
    // Stack-offset destination: its address in a VReg (as hiddenRetPtrVReg is above).
    const VReg destReg = allocGprWord();   // frame address
    emitFrameAddr(destReg, home.slot);
    dest = Dest{destReg, varDecl.typeInfo};
    ownedDestSlot = destReg;
}

// A struct local initialized from a value of its own type with no constructor to run:
// built in place by the initializer where it can be, else moved or deep-copied in.
void IRGen::genStructValueInit(const VarDeclData& varDecl, const Home& home,
                               TypeInfo::ConstPointer initType, TypeInfo::ConstPointer type) {
            const bool isNrvoVar = home.inRegister();
            auto getStructAddr = [&]() -> VReg { return slotAddrReg(home); };
            {
                // A struct comes from a pointer to something ELSE only through a converting
                // constructor. The checker accepted one, so finding none here means the two
                // disagree about which conversions exist -- and the copy below would read the
                // pointer's target as the struct (a `char**` copied as a `string`).
                if (initType && initType != type && type->kind == TypeInfo::Kind::STRUCT &&
                    initType->isPointer() && !initType->pointsTo(type))
                    throw std::runtime_error(std::string("IRGen: no constructor makes '") +
                                             type->name.c_str() + "' from '" +
                                             initType->name.c_str() + "' for '" +
                                             varDecl.name.c_str() +
                                             "', though the type checker accepted one");
                // Shallow copy from init expression
                // For init expressions that can build in a destination (CALL
                // returning T, BLOCK_EXPR or IF_EXPR whose value-producing path
                // builds in the one it is given), write directly to the var's
                // stack slot -- no copy.
                bool directReturn = false;
                bool callReturnsPtrToType = false;
                if (varDecl.init->kind == NodeKind::CALL && type->returnByAddress()) {
                    // Same predicate the enum branch needs; shared so the two
                    // cannot drift apart.
                    callReturnsPtrToType = initIsBorrowOfType(*varDecl.init, type);
                    directReturn = callReturnsTypeByAddress(*varDecl.init, type);
                } else if (type->returnByAddress() &&
                           (varDecl.init->kind == NodeKind::BLOCK_EXPR ||
                            varDecl.init->kind == NodeKind::IF_EXPR)) {
                    // Block-expr NRVO: trailing identifier aliases to the
                    // destination (see genBlockExpr). IF_EXPR (ternary):
                    // genIfExpr passes the destination through to each
                    // branch. Whether it was built there is checked below.
                    directReturn = true;
                }
                // Track if we LEA'd a fresh register for the home's destination:
                // if the init did not build there, we have to free that virtual to
                // avoid leaking the register. (The NRVO case re-uses
                // hiddenRetPtrVReg which is function-permanent — never free
                // that one.)
                VReg ownedDestSlot = NO_REG;
                Dest homeDest = noDest();
                if (directReturn) homeDestForInit(varDecl, home, homeDest, ownedDestSlot);

                const Value init = genValue(*varDecl.init, type, NO_REG, homeDest);
                VReg initReg = init.reg;
                // Built in place only when the initializer's value IS the home: a block whose
                // value is a field of a call (`{ ...; f().inner }`) builds elsewhere, and is
                // then copied in below.
                const bool builtInHome = directReturn && initReg == homeDest.addr;
                if (directReturn && !builtInHome) directReturn = false;
                // Did evaluating the init hand us a register-form owned
                // temporary (a pending temporary we now consume)? CALL results
                // and a ternary's merged result are; a block-expr that returns
                // a STACK_ALLOC block-local (e.g. a comprehension's
                // __comp_result) is NOT — that local is dropped by drop
                // elaboration, so moving its handle into the var without a
                // separate copy would double-free it. Used below to keep the
                // owned-init move narrow.
                size_t pendBeforeConsume = pendingTemporaries_.size();
                consumeTemporary(initReg);
                bool initWasOwnedTemp = pendingTemporaries_.size() != pendBeforeConsume;
                if (ownedDestSlot != NO_REG && !builtInHome) {
                    // The home's address register was not the value -- free it.
                    freeGpr(ownedDestSlot);
                }

                // Determine whether we need deep-copy (emitFieldCopy) after the
                // shallow memcpy, or whether the value is already fully constructed.
                bool needsDeepCopy = true;
                if (directReturn) {
                    needsDeepCopy = false;  // callee already constructed
                }
                if (varDecl.init->kind == NodeKind::CALL) {
                    auto* callable = varDecl.init->call.resolvedCallable;
                    bool isIntrinsic = callable && callable->kind == CallableInfo::ImplKind::INTRINSIC;
                    // User functions normally construct their result directly
                    // (directReturn path). But for calls returning T* with T
                    // being the variable's type, the result is a borrow — we
                    // must deep-copy from *RAX, not treat RAX's target as
                    // already-constructed.
                    if (!isIntrinsic && !callReturnsPtrToType) needsDeepCopy = false;
                }
                // A ternary whose value-producing path is itself owned (e.g.
                // `u8[] out = e ? bf() : bf()`) must be MOVED, not deep-copied:
                // genIfExpr merges the branch temps into one register temporary
                // (which we just consumed — initWasOwnedTemp), so deep-copying
                // would clone it and orphan/leak the consumed original. But we
                // gate on initWasOwnedTemp so this does NOT capture a block-expr
                // that returns a STACK_ALLOC block-local (a comprehension's
                // __comp_result): there's no register temp to consume, the
                // local is drop-elaborated, and a move would double-free it —
                // those stay on the deep-copy path.
                // A user-defined unary operator returning a by-value result (e.g.
                // the std `!` unwrap) is a fresh owned rvalue, exactly like a
                // CALL: its inline return slot must be MOVED into the var, not
                // deep-copied (a copy orphans the moved-out source). Belongs in
                // the first, UNGATED disjunct (the initWasOwnedTemp gate guards
                // block-locals, which a user-op result is not).
                //
                // effectivelyOwnedExpr, NOT an open-coded `resolvedOp != nullptr &&
                // !inferredType->isPointer()`: a deref is ALWAYS a borrow, and
                // `resolvedOp != nullptr` does NOT exclude `*ptr` -- a pointer to a
                // MANAGED struct resolves an operator. Read as owned, `T tmp = *p;`
                // would get a bitwise image ALIASING the pointee's heap buffer
                // (algorithm::swap then frees it and copies from freed memory). It
                // shows only where no copy ctor is registered yet (a MODULE generic
                // specialized before registerAllLifecycle synthesizes one); where
                // one exists the ctor branch above wins.
                bool unaryOwnedResult =
                    varDecl.init->kind == NodeKind::UNARY &&
                    effectivelyOwnedExpr(*varDecl.init);
                if ((isOwnedExpression(varDecl.init->kind) || unaryOwnedResult ||
                     (effectivelyOwnedExpr(*varDecl.init) && initWasOwnedTemp))
                    && !callReturnsPtrToType) {
                    needsDeepCopy = false;
                }
                if (varDecl.init->kind == NodeKind::RUN_EXPR) {
                    needsDeepCopy = false;
                }
                // Per-actor `receive() -> M` is an isOwnedExpression (CALL above):
                // its result is an owned temporary (IRGen::takeReceivedWord), which
                // the variable takes by move.

                if (directReturn) {
                    // Call wrote directly to our stack slot — no memcpy needed.
                    // DE tracks the CALL result at this offset, so skip STACK_ALLOC.
                    freeGpr(initReg);
                } else if (needsDeepCopy) {
                    // Deep copy path.  Three sub-cases:
                    //  (a) Type has copyCtor → emitCopyConstruct handles everything
                    //  (b) Type has defaultCtor → emitCopyConstruct: memcpy + fieldCopy + defaultCtor
                    //  (c) Type has neither (user struct) → memcpy + emitFieldCopy on fields
                    VReg destReg = getStructAddr();
                    CALLABLES_LOG("genVarDecl: deep copy on type '" << type->name.c_str() << "' for var '" << varDecl.name.c_str() << "'");
                    if (!emitCopyConstruct(destReg, initReg, type)) {
                        // Case (c): no copyCtor/defaultCtor on the type itself.
                        // Do memcpy first, then emitFieldCopy to deep-copy fields.
                        if (!type->isAddressCarried()) {
                            // Small type: initReg is a value.  Store to dest,
                            // then spill to temp slot to get a source address.
                            emitStore(destReg, 0, initReg, static_cast<uint8_t>(type->size));
                            const int32_t tmpOff = spillToSlot(initReg, type, 8);
                            freeGpr(initReg);
                            VReg srcReg = allocGprWord();   // frame address of the temp
                            emitFrameAddr(srcReg, tmpOff);
                            emitFieldCopy(destReg, srcReg, 0, type);
                            freeGpr(srcReg);
                        } else {
                            // Large type: initReg is a source address.
                            emitInlineCopy(destReg, initReg, type);
                            emitFieldCopy(destReg, initReg, 0, type);
                            freeGpr(initReg);
                        }
                    }
                    if (!isNrvoVar) freeGpr(destReg);
                } else if (!type->isAddressCarried()) {
                    if (isNrvoVar) {
                        // NRVO: store via hidden return pointer
                        emitStore(currentFunc_->hiddenRetPtrVReg, 0, initReg, static_cast<uint8_t>(type->size));
                    } else {
                        emitStore(physGpr(x64::RBP), home.slot, initReg, static_cast<uint8_t>(type->size));
                    }
                    freeGpr(initReg);
                    // Shallow copy of a small struct/enum -- if the source
                    // was an owned temp (e.g. a struct literal), its slot
                    // now aliases the dest. Consume so drop elab doesn't
                    // double-drop at scope exit.
                    settleOwnedSlot(init.slot, /*moved=*/true);
                } else {
                    VReg destReg = getStructAddr();
                    emitInlineCopy(destReg, initReg, type);
                    if (!isNrvoVar) freeGpr(destReg);
                    freeGpr(initReg);
                    // Same reasoning as the small-type branch: shallow
                    // memcpy aliases the source and dest slots.
                    settleOwnedSlot(init.slot, /*moved=*/true);
                }
            }
}

IRGen::Home IRGen::genBufferVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type) {
    const ISymbol name = varDecl.name;
    std::optional<Home> home;
    {
        // Buffer: fixed-size array (inline data, value type). Its slot is claimed the
        // way every other aggregate's is, so a single returned buffer local is built
        // directly in the caller's destination (NRVO) -- a function's hidden return
        // slot, or an inline expansion's result slot.
        home = aliasNrvoOrAllocStack(name, type);
        const bool isNrvoVar = home->inRegister();
        VReg bufAddrReg = slotAddrReg(*home);

        // Zero the entire buffer (handles no-init and partial init). Skipped
        // for `= noinit`: the program opts out of the zero fill and takes
        // responsibility for assigning before reading (a dead LEA above is
        // DCE'd). The checker has already barred noinit for cleanup types.
        if (!varDecl.noInit)
            emitInlineZero(bufAddrReg, type->size);

        if (varDecl.init && varDecl.init->kind == NodeKind::BUFFER_LITERAL) {
            storeBufferLiteralElements(*varDecl.init, type, bufAddrReg);
        } else if (varDecl.init) {
            // General expression init (e.g., c.items, function call, etc.)
            // genExpr returns a buffer address — memcpy from it
            const Value init = genValue(*varDecl.init, type, NO_REG, noDest());
            VReg srcAddrReg = init.reg;
            consumeTemporary(srcAddrReg);
            // An LVALUE source keeps its elements, so owning elements are deep-copied;
            // a temporary is moved in by the memcpy alone. Without this `int[]<1> b = a`
            // would share a's array and both drop it. The enum branch's rule, verbatim.
            TypeInfo::ConstPointer initType = getExprType(*varDecl.init);
            const bool needDeepCopy = types_.needsCleanup(type) &&
                ((initType && types_.needsCleanup(initType) &&
                  !isOwnedExpression(varDecl.init->kind)) ||
                 initIsBorrowOfType(*varDecl.init, type));
            emitInlineCopy(bufAddrReg, srcAddrReg, type);
            if (needDeepCopy) emitFieldCopy(bufAddrReg, srcAddrReg, 0, type);
            // CONSUME IMPLIES MOVE, as in the enum branch: a call's result arrives in an
            // owned temp slot, and the memcpy just MOVED its elements here -- so that
            // slot must not be dropped too (else `int[]<N> x = f()` double-frees); a deep
            // copy leaves the temp its own drop.
            settleOwnedSlot(init.slot, /*moved=*/!needDeepCopy);
            freeGpr(srcAddrReg);
        }

        // No initializer: pure zero-init — emitInlineZero above zeroed every
        // element. No per-element constructor invocation (the user opts in via explicit element initializers in
        // the buffer literal).

        // Mark buffer for DROP at scope exit if its elements need cleanup -- unless it
        // IS the caller's destination (NRVO), which the caller owns. Its layout marker
        // came from aliasNrvoOrAllocStack with the slot.
        if (types_.needsCleanup(type) && !isNrvoVar) {
            emit(Instr::stack_alloc(home->slot, currentScopeId(), type));
        }

        if (!isNrvoVar) freeGpr(bufAddrReg);
    }
    return *home;
}

IRGen::Home IRGen::genEnumVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type) {
    const ISymbol name = varDecl.name;
    std::optional<Home> home;
    {
        // Enum allocation depends on whether it has payloads
        bool hasPayload = type->hasPayload();

        if (!hasPayload && !type->isAddressCarried()) {
            // Simple enum (no payloads) - can go in register. Width is the
            // enum's tag type: u8 -> 1, u32 -> 4, not the register.
            home = Home::ofRegister(allocGprFor(type), type, false);

            if (varDecl.init) {
                VReg initReg = genExpr(*varDecl.init, type, NO_REG);
                // Ownership transfers to variable - consume any temporary tracking
                consumeTemporary(initReg);
                if (initReg != home->reg) {
                    emit(Instr::mov_rr(home->reg,
                                       initReg));
                    freeGpr(initReg);
                }
            } else if (!varDecl.noInit) {
                // Zero-initialize (tag = 0, first variant). Skipped for
                // `= noinit` : the user takes responsibility for
                // assigning before reading. Payload-less enums can't
                // carry destructors, so noinit is always safe here.
                emit(Instr::mov_ri(home->reg, 0));
            }
        } else {
            // Enum with payloads - goes on stack (like struct).
            // NRVO: alias to hidden return pointer instead of a local slot.
            // scanForNRVO only fires when retType > 8 + needsCleanup, which
            // includes large payload-bearing enums returned by value (e.g.
            // generic clone<T>(T) specialized for JsonValue). Without this
            // aliasing, genVarDecl writes into a fresh local and genReturn's
            // skip-on-NRVO path leaves the caller's hidden ret slot
            // uninitialized — the caller then reads back stack poison.
            home = aliasNrvoOrAllocStack(name, type);
            const bool isNrvoVar = home->inRegister();
            auto getEnumAddr = [&]() -> VReg { return slotAddrReg(*home); };

            if (varDecl.init) {
                // A call returning this enum builds it in the variable's home, as the struct
                // branch's does (genStructValueInit): its destination, no temporary
                // copied in: copying through a temporary costs a store-forwarding stall per
                // call (~9% of sgetrf through blas's `gemm_dims_check`). Skipped only when the
                // call claimed the slot; otherwise the copy below runs. A ternary passes
                // the home on to its branches (genIfExpr), as for a struct.
                static const bool inPlace = kEnumBuildInPlace.asBool();
                const bool initBuildsHome =
                    (callReturnsTypeByAddress(*varDecl.init, type) && !initIsBorrowOfType(*varDecl.init, type)) ||
                    (varDecl.init->kind == NodeKind::IF_EXPR && type->returnByAddress());
                VReg ownedDestSlot = NO_REG;
                Dest homeDest = noDest();
                if (inPlace && !isNrvoVar && initBuildsHome) homeDestForInit(varDecl, *home, homeDest, ownedDestSlot);
                const Value init = genValue(*varDecl.init, type, NO_REG, homeDest);
                VReg initReg = init.reg;
                // Built in place when the initializer's value IS the home it was given.
                const bool builtInPlace = homeDest.addr != NO_REG && initReg == homeDest.addr;
                if (ownedDestSlot != NO_REG && !builtInPlace) freeGpr(ownedDestSlot);
                // Ownership transfers to variable - consume any temporary tracking
                const size_t pendBeforeConsume = pendingTemporaries_.size();
                consumeTemporary(initReg);
                // owned: a register temporary consumed here, or a slot the init built (a call's
                // result, a ternary's) left to settle
                const bool initWasOwnedTemp =
                    pendingTemporaries_.size() != pendBeforeConsume || init.slot != INT32_MIN;
                if (builtInPlace) {
                    // The callee wrote the variable's home; nothing to copy or settle.
                    freeGpr(initReg);
                    if (!isNrvoVar && types_.needsCleanup(type))
                        emit(Instr::stack_alloc(home->slot, currentScopeId(), type));
                    return *home;
                }

                // An owned rvalue is MOVED, a ternary of them included when it handed back a
                // register temporary (genStructValueInit's rule): deep-copying it and dropping
                // the temporary as well would copy a move-only payload bitwise and destroy it
                // twice.
                TypeInfo::ConstPointer initType = getExprType(*varDecl.init);
                bool needDeepCopy = initType && types_.needsCleanup(initType) &&
                                    !isOwnedExpression(varDecl.init->kind) &&
                                    !(effectivelyOwnedExpr(*varDecl.init) && initWasOwnedTemp);

                // A call returning `T*` for a `T` variable is a BORROW, and
                // every test above answers "no copy" for it: the call is an
                // isOwnedExpression, and its static type is a POINTER, which
                // never needsCleanup. Without this `JsonValue v = get(&m, k)` --
                // umap's get returns &bucket.value -- would shallow-copy a value
                // the map still owns, and both would free it. The struct branch
                // carries the same check.
                if (!needDeepCopy && types_.needsCleanup(type)
                    && initIsBorrowOfType(*varDecl.init, type)) {
                    needDeepCopy = true;
                }

                if (!type->isAddressCarried()) {
                    // Small enum - initReg contains value (NRVO doesn't apply
                    // here — scanForNRVO requires hiddenRetPtrVReg which is
                    // only set for size > 8).
                    if (needDeepCopy) {
                        initReg = emitCloneValue(initReg, initType);
                    }
                    emitStore(physGpr(x64::RBP), home->slot, initReg, static_cast<uint8_t>(type->size));
                    freeGpr(initReg);
                } else {
                    // Large enum - initReg contains address of source.
                    // Deep-copy directly into the destination (no intermediate
                    // emitCloneValue temp) so the NRVO destination is the
                    // hiddenRetPtrVReg itself rather than a stale local that
                    // genReturn won't propagate.
                    VReg destReg = getEnumAddr();
                    emitInlineCopy(destReg, initReg, type);
                    if (needDeepCopy) {
                        emitFieldCopy(destReg, initReg, 0, type);
                    }
                    if (!isNrvoVar) freeGpr(destReg);
                    freeGpr(initReg);
                }
                // CONSUME IMPLIES MOVE. Only the shallow path takes the source's
                // bytes: the destination then aliases the source's buffers, so
                // the source must NOT also be dropped. When needDeepCopy ran,
                // emitFieldCopy gave the destination its OWN buffers while the
                // source still owns its originals -- consuming it there
                // suppresses a DROP that is still owed and orphans them -- one
                // leaked allocation per `T x = f()!` for any Result whose payload
                // owns memory, since the inlined `!` populates and reports a
                // return slot that this site deep-copies out of.
                settleOwnedSlot(init.slot, /*moved=*/!needDeepCopy);
            } else if (!varDecl.noInit) {
                // Pure zero-init: tag = 0 (variant 0), payload bytes = 0.
                // No implicit constructor invocation on the variant-0
                // payload — the user opts in by explicit initialization.
                // `= noinit` skips this (checker barred noinit on
                // payload-cleanup enums, so no destructor risk). Load-
                // bearing for tagless-union bit-cast helpers : the user
                // immediately writes the union's first variant and
                // reads a different variant back, so the zero fill is
                // pure overhead. Mirrors the struct/buffer noInit gate.
                VReg enumAddrReg = getEnumAddr();
                emitInlineZero(enumAddrReg, type->size);
                if (!isNrvoVar) freeGpr(enumAddrReg);
            }

            // Mark enum for DROP at scope exit if it needs cleanup
            // (payload types with destructors). Analogous to struct STACK_ALLOC.
            // Skip for NRVO — caller owns the result; cleanup happens at the
            // caller's scope exit, not here.
            if (!isNrvoVar && types_.needsCleanup(type)) {
                emit(Instr::stack_alloc(home->slot, currentScopeId(), type));
            }
        }
    }
    return *home;
}

// A local at most a pointer wide (see genVarDecl): a register, or a slot when it must
// be addressable or dropped from memory.
IRGen::Home IRGen::genScalarVarDecl(const VarDeclData& varDecl, TypeInfo::ConstPointer type) {
    const ISymbol name = varDecl.name;
    std::optional<Home> home;
    {
        // Small owning types with a copy ctor (closures are the main
        // case — 8-byte pointers to heap closure structs that own
        // their env) live on the stack instead of in a register. The
        // stack slot gets a STACK_ALLOC marker so drop elab drops it
        // via STACK_VALUE at scope exit; any in-loop reassignment
        // writes straight to the slot, so the value stays correct
        // across iterations. Keeping such a variable in a register
        // would force genLValueAddr to emit an in-loop spill whose
        // source is the stale register, clobbering any updates the
        // body made via storeToLValue's stack path.
        // Handle types in actor / coroutine bodies also
        // get a stack home so the per-suspend-point frame destructor
        // can find and destroy them. Without a slot, a coroutine /
        // closure / actor handle lives only in a register; if the
        // body crashes before reaching a real suspend point (or the
        // coroutine is destroyed mid-yield), the cleanup path has no
        // way to walk live handles and they leak.
        // In any other body the slot is what drops a handle an inlined
        // call returned: no call result is left there to own it.
        const bool needsHandleStackHome = types_.isHandle(type) && types_.needsCleanup(type);
        // An address-taken local (`&x`, detected by scanForByRefVars) must be
        // slot-resident from its DEFINITION: otherwise it lives in a register
        // and genLValueAddr spills it to a slot only at the &-site, so a read of
        // the variable on a control-flow path that bypasses the &-site reads an
        // uninitialised slot (conditional `&x` + sibling by-value read). Homing it to a slot here
        // makes the initializer store dominate every read.
        bool stackHome = (type->copyCtor && types_.needsCleanup(type))
                      || needsHandleStackHome
                      || varsNeedingStack_.count(name);
        if (stackHome) {
            home = Home::ofSlot(allocSlotFor(type),
                                type, false);
        } else {
            // Register home for a declared variable: its own type's width.
            home = Home::ofRegister(allocGprFor(type), type, false);
        }

        if (varDecl.init) {
            TypeInfo::ConstPointer initType = getExprType(*varDecl.init);
            // cloneFromLvalue requires a copy ctor. Handle types in
            // actor bodies hit stackHome without one — they fall through
            // to the direct slot-store path below.
            bool cloneFromLvalue = stackHome && type->copyCtor &&
                                   initType && initType == type &&
                                   !isOwnedExpression(varDecl.init->kind);
            if (cloneFromLvalue) {
                // lvalue init (e.g. `closure prev = current`): deep-
                // clone the source into our slot via the type's copy
                // ctor. Without this, both variables would share the
                // same heap struct and double-free at scope exit.
                VReg destAddr = allocGprWord();
                emitFrameAddr(destAddr, home->slot);
                emitInlineZero(destAddr, type->size);
                VReg srcAddr = genArgumentAddress(*varDecl.init, type);
                auto* ptrType = types_.registerPointer(type);
                emitCtorToAddr(destAddr, type->copyCtor, {srcAddr}, {ptrType}, type);
                freeGpr(srcAddr);
                freeGpr(destAddr);
            } else if (stackHome) {
                // Owned rvalue init (closure literal, call result, …):
                // the value transfers directly into the stack slot.
                const Value init = genValue(*varDecl.init, type, NO_REG, noDest());
                const VReg initReg = init.reg;
                if (types_.isHandle(type) && takeOwnership(init) && init.slot != INT32_MIN) {
                    // An inlined call's value is its return slot's, which hands it over here.
                    emit(Instr::consume_slot(init.slot));
                }
                emitStore(physGpr(x64::RBP), home->slot, initReg, static_cast<uint8_t>(type->size));
                freeGpr(initReg);
            } else {
                VReg initReg = genExpr(*varDecl.init, type, NO_REG);

                // Handle types (generators, coroutines) need to consume the temporary
                // to prevent DROP from destroying the handle before we use it
                if (types_.isHandle(type)) {
                    consumeTemporary(initReg);
                }

                if (initReg != home->reg) {
                    emit(Instr::mov_rr(home->reg,
                                       initReg));
                    freeGpr(initReg);
                }
            }
        } else if (stackHome) {
            // No initializer — zero the stack slot
            VReg addr = allocGprWord();
            emitFrameAddr(addr, home->slot);
            emitInlineZero(addr, type->size);
            freeGpr(addr);
        } else {
            // Zero-initialize register
            emit(Instr::mov_ri(home->reg, 0));
        }

        if (stackHome && types_.needsCleanup(type)) {
            // STACK_ALLOC marker drives drop elab's scope-exit DROP. Gated on
            // needsCleanup like every other emission site: an address-taken
            // scalar (`int local; f(&local);`) has nothing to clean up, and the
            // marker would make drop elab synthesize a DROP per return path,
            // each lowering to nothing but keeping a dead load of the slot alive.
            emit(Instr::stack_alloc(home->slot, currentScopeId(), type));
        }
    }
    return *home;
}

void IRGen::genIf(const Node& stmt) {
    assert(stmt.kind == NodeKind::IF_STMT);

    const auto& ifStmt = stmt.ifStmt;

    // Create blocks
    auto thenBlock = createBlock(ISYM("if.then"));
    auto elseBlock = ifStmt.elseBranch ?
        createBlock(ISYM("if.else")) : nullptr;
    auto endBlock = createBlock(ISYM("if.end"));

    // The condition is a full expression of its own, as a loop's is (as in C++ and Rust):
    // what it builds dies once it is evaluated, before either branch runs, on each of its
    // exits.
    BasicBlock* condBlock = currentBlock_;
    const size_t condScopeBeginIdx = condBlock->instructions.size();
    const int64_t condScope = openCondScope(ifStmt.condition.get());

    // Generate condition with optimized branch (CMP + inverted Jcc)
    BasicBlock* falseTarget = elseBlock ? elseBlock : endBlock;
    const bool scopeOwned = emitConditionExits(
        [&](BasicBlock* target) { genCondBranch(*ifStmt.condition, target, false); },
        falseTarget, ifStmt.condition.get(), condScope);
    if (scopeOwned) popScopeWithoutEnd();
    else discardEmptyScope(condBlock, condScopeBeginIdx);   // the common case: it built nothing

    // Explicit jump to then block (interpreter doesn't auto-fallthrough)
    emit(Instr::jmp(thenBlock));
    addSuccessor(currentBlock_, thenBlock);
    setCurrentBlock(thenBlock);

    // Generate then branch
    genStmt(*ifStmt.thenBranch);

    // Jump to end (unless block ends with return)
    if (currentBlock_->instructions.empty() ||
        !currentBlock_->instructions.back().isReturn()) {
        emit(Instr::jmp(endBlock));
    }
    addSuccessor(currentBlock_, endBlock);

    // Generate else branch if present
    if (elseBlock) {
        setCurrentBlock(elseBlock);
        genStmt(*ifStmt.elseBranch);
        if (currentBlock_->instructions.empty() ||
            !currentBlock_->instructions.back().isReturn()) {
            emit(Instr::jmp(endBlock));
        }
        addSuccessor(currentBlock_, endBlock);
    }

    // Continue at end block
    setCurrentBlock(endBlock);
}

// Loop rotation gate (PHORM_LOOP_ROTATE). When on, loops are lowered in
// rotated form -- a one-time guard test up front, then a conditional back-edge
// at the latch -- so the per-iteration cost is a single conditional Jcc instead
// of the condition-at-top shape's unconditional `jmp` back to the test.
// PHORM_LOOP_ROTATE override: -1 = unset (defer to opt level), 0 = force off,
// 1 = force on. Lets the bench A/B (and disable-for-debugging) override the
// default-at-O2 policy at any level.
static int loopRotateEnvOverride() {
    static const int v = kLoopRotate.asInt();   // -1 = opt default, 0 = off, 1 = on
    return v;
}

// Tally the distinct identifiers assigned in `node` that are ALREADY declared
// in the current scope — i.e. loop-carried values (the loop's own variables
// aren't declared yet at the gate point, so they don't count). Assignments are
// BINARY nodes with an assign lexeme; statement-level ones arrive via EXPR_STMT.
//
// Broader than the name suggests -- the metric feeds `shouldRotateLoop` where
// it approximates register pressure at body entry, not "loop-carried" in the
// SSA sense. Rotation forces every local read OR written in the body to be
// live at the back-edge (the latch re-tests the condition and jumps back, so
// nothing dies before then). Under-counting leads to rotation of loops the
// allocator can't colour (e.g. a 10-input #asm block whose pinned
// physregs each need a distinct source at body entry, and the phi-destruction
// shuffle at the preheader coalesces two of them onto the same physreg,
// producing e.g. `mov r10, rdx AND mov r13, rdx` -- a silent miscompile the
// post-pipeline asm-input-marshal verifier surfaces). So we count :
//   1. BINARY-with-assign-lexeme -> LHS identifier          (`i = i + 13`)
//   2. UNARY prefix/postfix ++/-- on identifier             (`++iter_count`)
//   3. `#asm out(reg, ident)`                               (mask via asm)
//   4. Bare IDENTIFIER reads of locals declared above       (`hi0`, `lo0`, ...)
// Reads land in the set because loop-invariant reads compete for the same
// physregs as writes at body entry -- the register allocator sees them equivalently.
void IRGen::collectLoopCarriedAssigns(const Node& node,
                                      FlatSet<ISymbol>& out) {
    switch (node.kind) {
        case NodeKind::IDENTIFIER:
            if (lookupVar(node.identifier.name)) {
                out.insert(node.identifier.name);
            }
            break;
        case NodeKind::PREFIX_INC_DEC:
        case NodeKind::SUFFIX_INC_DEC:
            if (node.incDec.operand)
                collectLoopCarriedAssigns(*node.incDec.operand, out);
            break;
        case NodeKind::UNARY:
            if (node.unary.operand)
                collectLoopCarriedAssigns(*node.unary.operand, out);
            break;
        case NodeKind::BINARY: {
            ISymbol lx = node.binary.lexeme;
            bool isAssign = sym::isAssignmentOp(lx);
            if (isAssign && node.binary.left &&
                node.binary.left->kind == NodeKind::IDENTIFIER &&
                lookupVar(node.binary.left->identifier.name)) {
                out.insert(node.binary.left->identifier.name);
            }
            if (node.binary.left) collectLoopCarriedAssigns(*node.binary.left, out);
            if (node.binary.right) collectLoopCarriedAssigns(*node.binary.right, out);
            break;
        }
        case NodeKind::ASM_BLOCK: {
            // Each `out(reg, ident)` mutates the identifier's slot AND each
            // `in(reg, ident)` reads it. Both are simultaneous live-ins at
            // body entry alongside the loop-carried updates.
            for (const auto& c : node.asmBlock.constraints) {
                if (!c.valueExpr || c.valueExpr->kind != NodeKind::IDENTIFIER) continue;
                if (!lookupVar(c.valueExpr->identifier.name)) continue;
                out.insert(c.valueExpr->identifier.name);
            }
            break;
        }
        case NodeKind::VAR_DECL:
            // Declaration in the loop body doesn't carry across iterations
            // (each iteration re-runs the decl), but the initializer may read
            // outer locals that must be live.
            if (node.varDecl.init) collectLoopCarriedAssigns(*node.varDecl.init, out);
            break;
        case NodeKind::CALL:
            if (node.call.callee) collectLoopCarriedAssigns(*node.call.callee, out);
            for (const auto& a : node.call.args) collectLoopCarriedAssigns(*a, out);
            break;
        case NodeKind::MEMBER_ACCESS:
            if (node.memberAccess.object) collectLoopCarriedAssigns(*node.memberAccess.object, out);
            break;
        case NodeKind::INDEX:
            if (node.index.array) collectLoopCarriedAssigns(*node.index.array, out);
            for (const auto& idx : node.index.indices)
                collectLoopCarriedAssigns(*idx, out);
            break;
        case NodeKind::BLOCK:
            for (const auto& s : node.block.statements) collectLoopCarriedAssigns(*s, out);
            break;
        case NodeKind::EXPR_STMT:
            collectLoopCarriedAssigns(*node.exprStmt.expr, out);
            break;
        case NodeKind::IF_STMT:
            if (node.ifStmt.condition) collectLoopCarriedAssigns(*node.ifStmt.condition, out);
            collectLoopCarriedAssigns(*node.ifStmt.thenBranch, out);
            if (node.ifStmt.elseBranch) collectLoopCarriedAssigns(*node.ifStmt.elseBranch, out);
            break;
        case NodeKind::WHILE_STMT:
            if (node.whileStmt.condition) collectLoopCarriedAssigns(*node.whileStmt.condition, out);
            collectLoopCarriedAssigns(*node.whileStmt.body, out);
            break;
        case NodeKind::DO_STMT:
            if (node.doStmt.condition) collectLoopCarriedAssigns(*node.doStmt.condition, out);
            collectLoopCarriedAssigns(*node.doStmt.body, out);
            break;
        case NodeKind::FOR_STMT:
            collectLoopCarriedAssigns(*node.forStmt.body, out);
            break;
        case NodeKind::RANGE_FOR_STMT:
            collectLoopCarriedAssigns(*node.rangeForStmt.body, out);
            break;
        case NodeKind::FOREACH_STMT:
            collectLoopCarriedAssigns(*node.forEachStmt.body, out);
            break;
        case NodeKind::SWITCH_STMT:
            for (const auto& cc : node.switchStmt.cases)
                for (const auto& s : cc.body) collectLoopCarriedAssigns(*s, out);
            break;
        default:
            break;
    }
}

// A loop the loop vectorizer can take: no loop inside it, memory read or written at its own
// index (`x[i]`), and no call left in it once it is generated -- every call one to an
// `#inline` function, which always expands. ok goes false at the first thing that is not.
static void scanColumnLoop(const Node& n, ISymbol var, bool& ok, bool& indexed) {
    if (!ok) return;
    switch (n.kind) {
        case NodeKind::WHILE_STMT:
        case NodeKind::DO_STMT:
        case NodeKind::FOR_STMT:
        case NodeKind::RANGE_FOR_STMT:
        case NodeKind::FOREACH_STMT:
            ok = false;
            return;
        case NodeKind::CALL: {
            const CallableInfo* c = n.call.resolvedCallable;
            if (!c || !c->declAst || !c->declAst->functionDecl.isInline) {
                ok = false;
                return;
            }
            break;
        }
        case NodeKind::INDEX:
            if (n.index.indices.size() == 1 && n.index.indices[0]->kind == NodeKind::IDENTIFIER &&
                n.index.indices[0]->identifier.name == var)
                indexed = true;
            break;
        default:
            break;
    }
    n.forEachChild([&](const Node& c) { scanColumnLoop(c, var, ok, indexed); });
}

bool IRGen::isColumnLoop(const Node& body, ISymbol var) {
    bool ok = true;
    bool indexed = false;
    scanColumnLoop(body, var, ok, indexed);
    return ok && indexed;
}

bool IRGen::shouldRotateLoop(const Node& body, bool columnLoop) {
    // Rotation is a loop canonicalization at -O2 -- runtime flat-to-faster and
    // code-size-neutral on real code, and it puts loops in the do-while form
    // vectorization/unrolling consume. PHORM_LOOP_ROTATE overrides: force on/off at any level (A/B).
    int ov = loopRotateEnvOverride();
    // ov: -1 opt-default (rotate at >=O2), 0 off, otherwise on. Rotation itself
    // is done by the pre-SSA loop_rotation CFG pass; this heuristic only decides
    // WHICH loops emitLoop marks for it.
    bool enabled = (ov < 0) ? (optLevel_ >= static_cast<int>(OptLevel::O2)) : (ov != 0);
    if (!enabled) {
        CFG_DEBUG_PRINT("LoopRotate", "fn=%s : DISABLED (override=%d optLevel=%d)\n",
                        currentFunc_ ? currentFunc_->name.c_str() : "?", ov, (int)optLevel_);
        return false;
    }
    // A column loop (isColumnLoop) rotates whatever it carries: its carried values are
    // mostly the columns' pointers, live through the loop rotated or not, and the
    // vectorizer takes only a rotated loop -- under the cap below, a loop over seven input
    // columns and seven output ones would stay scalar. The cap is a guess at a
    // SCALAR loop's pressure; a vector loop is the vectorizer's to price.
    static const bool rotateColumnLoops = kRotateColumnLoops.asBool();
    if (columnLoop && rotateColumnLoops) {
        CFG_DEBUG_PRINT("LoopRotate", "fn=%s : ROTATE (a column loop, the carried cap not applied)\n",
                        currentFunc_ ? currentFunc_->name.c_str() : "?");
        return true;
    }
    // Carried-value cap, measured on the test_pressure_bench [simd] kernels:
    //   N=4/8/12 colour at 0 spill under rotation,
    //   N=16    colours with 24B spill,
    //   N=24/32 coloringFails under rotation (saturating pressure).
    // Gate at 14 -- the pre-spill boundary: rotating loops carrying <=14 values
    // colour at 0 rotation-induced spill. Configurable via
    // PHORM_MAX_CARRIED_ROTATE for tuning / repro without a rebuild. (LLVM gates
    // rotation on header SIZE, not carried count, and trusts the allocator.)
    const size_t kMaxCarriedForRotate = maxCarriedForRotate();
    FlatSet<ISymbol> carried;
    collectLoopCarriedAssigns(body, carried);

    // #asm pin pressure adjustment. If the ENCLOSING function has an ASM_BLOCK
    // with many pinned input/output/clobber physregs, its constraints saturate
    // the register file (10 GPR inputs + rax output + 7 XMM clobbers uses 15/16
    // GPRs and 7 XMMs simultaneously). Under that pressure, rotation-induced
    // phi-destruction shuffles at ANY nested loop's preheader compete with the
    // ASM_BLOCK's pins, and the SSA coloring coalesces distinct source vregs
    // onto the same physreg (surfaced by the asm-input-marshal verifier in
    // cfg/pipeline.cpp). The deep fix is in the coloring pass ; until then,
    // treat the outer #asm pin count as additional carrier load so any loop
    // in the same function stays in its safer condition-at-top form.
    size_t asmPinPressure = 0, asmPinsGpr = 0, asmPinsXmm = 0;
    if (currentFunc_) {
        for (const auto& pl : currentFunc_->asmBlockPayloads) {
            const size_t gpr = pl.inputVregsGPR.size() + pl.outputVregsGPR.size();
            const size_t xmm = pl.inputVregsXMM.size() + pl.outputVregsXMM.size();
            if (gpr + xmm > asmPinPressure) asmPinPressure = gpr + xmm;
            asmPinsGpr = std::max(asmPinsGpr, gpr);
            asmPinsXmm = std::max(asmPinsXmm, xmm);
        }
    }
    // By register file, for carriedFitsRotate: a floating-point local is an XMM value.
    size_t carriedXmm = 0;
    for (ISymbol s : carried)
        if (const VarInfo* v = lookupVar(s); v && v->type && types_.isFloatingPoint(v->type)) ++carriedXmm;
    const size_t effectiveLoad = carried.size() + asmPinPressure;
    const bool decision = kRotateCapPerClass.asBool()
                              ? carriedFitsRotate(carried.size() - carriedXmm + asmPinsGpr, carriedXmm + asmPinsXmm)
                              : carriedFitsRotate(effectiveLoad, 0);
    // Runs during IRGen (before the CFG passes register the current function);
    // seed the per-function filter from currentFunc_ so PHORM_CFG_DEBUG_FN
    // matches, then emit one whole line to stderr (stream/atomicity discipline).
    if (kCfgDebug) {
        setCfgDebugFn(currentFunc_ ? currentFunc_->name.c_str() : "");
        if (cfgDebugActive()) {
            std::string line = "[LoopRotate] fn=";
            line += currentFunc_ ? currentFunc_->name.c_str() : "?";
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                " carried=%zu (xmm %zu) asmPin=%zu load=%zu cap=%zu decision=%s carrier-set={",
                carried.size(), carriedXmm, asmPinPressure, effectiveLoad, kMaxCarriedForRotate,
                decision ? "ROTATE" : "no-rotate");
            line += buf;
            bool first = true;
            for (ISymbol s : carried) {
                if (!first) line += ",";
                line += s.c_str();
                first = false;
            }
            line += "}\n";
            fputs(line.c_str(), stderr);
        }
    }
    return decision;
}

// Shared block skeleton for while / C-style for / range-for / do-while.
// See the declaration comment. The condition/advance differences are the callbacks.
// A condition's scope (a loop's, per iteration; an if's): opened by the condition, as the
// borrow check frames it (the statement opens its own scope).
int64_t IRGen::openCondScope(const Node* condition) {
    pushScope();
    const int64_t id = currentScopeId();
    if (condition && borrowFrameAuditEnabled()) frameAudit_.openers[id] = condition;
    return id;
}

bool IRGen::emitConditionExits(const std::function<void(BasicBlock*)>& test, BasicBlock* jumpTo,
                               const Node* condition, int64_t condScope) {
    const size_t watermark = pendingTemporaries_.size();
    BasicBlock* searchFrom = currentBlock_;
    const size_t firstNew = currentFunc_->blocks.size();
    BasicBlock* pad = createBlock(ISYM("cond.exit"));
    test(pad);
    addSuccessor(currentBlock_, pad);
    const bool scopeOwned = condScope >= 0 && condScopeOwnsAnything(condScope);
    if (!scopeOwned && pendingTemporaries_.size() == watermark) {
        retargetEmptyBlock(pad, jumpTo, searchFrom, firstNew);
        return false;
    }
    // Both exits, each once, each in a block of its own: the jump's in the pad, the
    // fall-through's in a block it falls into. Code between the condition's Jcc and the
    // trailing jmp would run on the fall-through edge alone while block-granularity dominance
    // says it runs on both, the single-exit invariant tryGenLogicalCondBranch states: a drop's
    // LEA there would be read on the Jcc's edge.
    auto exitHere = [&]() {
        if (scopeOwned) emit(Instr::scope_end(condScope));
        emitTemporaryDrops(watermark, condition);
    };
    BasicBlock* fallThrough = createBlock(ISYM("cond.cont"));
    emit(Instr::jmp(fallThrough));
    addSuccessor(currentBlock_, fallThrough);
    setCurrentBlock(pad);
    exitHere();
    emit(Instr::jmp(jumpTo));
    addSuccessor(pad, jumpTo);
    setCurrentBlock(fallThrough);
    exitHere();
    pendingTemporaries_.resize(watermark);
    return scopeOwned;
}

void IRGen::retargetEmptyBlock(BasicBlock* from, BasicBlock* to, BasicBlock* searchFrom,
                               size_t firstNew) {
    if (!from->instructions.empty())
        throw std::logic_error("retargetEmptyBlock: '" + std::string(from->label.c_str()) + "' is not empty");
    auto retarget = [&](BasicBlock* b) {
        for (Instruction& in : b->instructions)
            if (in.targetBlock == from) in.targetBlock = to;
        for (BasicBlock*& s : b->successors)
            if (s == from) { s = to; to->predecessors.push_back(b); }
    };
    retarget(searchFrom);
    auto& blocks = currentFunc_->blocks;
    for (size_t i = firstNew; i < blocks.size(); ++i)
        if (blocks[i].get() != from) retarget(blocks[i].get());
    for (size_t i = firstNew; i < blocks.size(); ++i) {
        if (blocks[i].get() != from) continue;
        blocks.erase(blocks.begin() + static_cast<long>(i));
        return;
    }
    throw std::logic_error("retargetEmptyBlock: '" + std::string(from->label.c_str()) +
                           "' is not among the blocks created since the search began");
}

// Whether the innermost scope `id`, a condition's, holds anything to destroy: an owned
// temporary, or a variable -- a macro expansion's block expression declares its locals in the
// drop scope it sits in, since it opens none (`try_get`'s copy of its subject). Discarding a
// scope that held a variable would leave it with no end, and the variable would never be
// dropped.
bool IRGen::condScopeOwnsAnything(int64_t id) const {
    return scopesWithOwnedSlots_.count(id) != 0 || scopesWithLocals_.count(id) != 0;
}

void IRGen::popScopeWithoutEnd() {
    if (scopeIdStack_.empty()) throw std::logic_error("popScopeWithoutEnd: no scope is open");
    scopeIdStack_.pop_back();
    if (!scopeBeginBlock_.empty()) scopeBeginBlock_.pop_back();
    if (!scopes_.empty()) scopes_.pop_back();
}

void IRGen::emitLoop(const LoopEmitPlan& plan) {
    auto label = [&](const char* suffix) {
        return ISymbol::intern((Strng(plan.labelPrefix) + suffix).c_str());
    };
    auto bodyBlock = createBlock(label(".body"));
    const bool hasAdvance = static_cast<bool>(plan.emitAdvance);
    BasicBlock* advanceBlock = hasAdvance ? createBlock(label(".advance")) : nullptr;
    auto endBlock  = createBlock(label(".end"));

    // Structural rotation of a top-test loop (while / for / range) is done by the
    // pre-SSA loop_rotation CFG pass: emit the flat condition-at-top form and mark
    // the header `.rotcond` (plus any &&/|| short-circuit sub-blocks `.rotmemb`)
    // for the pass to find and rotate. `plan.rotate` already folds in the opt
    // level + kLoopRotate gate (shouldRotateLoop). do-while (bodyFirst) is already
    // bottom-test; its trivial rotation (Jcc polarity) stays inline below.
    const bool deferRotate = plan.rotate && !plan.bodyFirst;

    // do-while (body-first): the body runs once before the bottom test. No top
    // guard and no separate advance block -- the single cond block is the latch.
    if (plan.bodyFirst) {
        auto condBlock = createBlock(label(".cond"));
        // Same per-iteration expression scope as the top-test form below, opened in
        // the preheader for the same reason: allocOwnedSlot anchors an owned temp's
        // zero-init at the scope's BEGIN block, and here the BODY runs before the
        // condition ever does, so an anchor inside the condition would not dominate
        // the marker that drops the slot.
        const bool wantCondScope =
            static_cast<bool>(plan.emitContinueTest) || static_cast<bool>(plan.emitExitTest);
        int64_t condScope = -1;
        if (wantCondScope) condScope = openCondScope(plan.condition);
        emit(Instr::jmp(bodyBlock));
        addSuccessor(currentBlock_, bodyBlock);

        setCurrentBlock(bodyBlock);
        emitPreemptionCheck();
        pushLoop(endBlock, condBlock, scopeIdStack_.size(), plan.loopName);  // break->end, continue->cond
        genStmt(*plan.body);
        popLoop();
        emit(Instr::jmp(condBlock));
        addSuccessor(currentBlock_, condBlock);

        setCurrentBlock(condBlock);
        // Top of the condition: the previous trip's temp is dead, and on the first
        // arrival the slot still holds the preheader's zeros.
        if (condScope >= 0) emit(Instr::scope_end(condScope));
        if (plan.rotate) {
            // Bottom test as a conditional back-edge (one fewer taken branch/iter).
            if (plan.emitContinueTest) {
                pushPerIterationClause();
                // The loop's condition scope keeps its own ends (top of the test, the exit).
                emitConditionExits(plan.emitContinueTest, bodyBlock, plan.condition, -1);
                popPerIterationClause();
                emit(Instr::jmp(endBlock));
                addSuccessor(condBlock, endBlock);
            } else {
                emit(Instr::jmp(bodyBlock));  // do {...} while (true)
                addSuccessor(condBlock, bodyBlock);
            }
        } else if (plan.emitExitTest) {
            pushPerIterationClause();
            emitConditionExits(plan.emitExitTest, endBlock, plan.condition, -1);
            popPerIterationClause();
            emit(Instr::jmp(bodyBlock));
            addSuccessor(condBlock, bodyBlock);
        } else {
            emit(Instr::jmp(bodyBlock));
            addSuccessor(condBlock, bodyBlock);
        }
        setCurrentBlock(endBlock);
        // The final trip's temp, dropped once on the way out. endBlock is empty
        // here, so popScope's SCOPE_END lands first in it.
        if (condScope >= 0) popScope();
        return;
    }

    // Condition-at-top loop. A rotatable top-test loop (deferRotate) is emitted
    // flat with a `.rotcond` header for the loop_rotation pass; a non-rotatable
    // one gets a plain `.cond`. (The guard-hoist + bottom-test latch are the pass's
    // job.)
    auto condBlock = createBlock(label(deferRotate ? ".rotcond" : ".cond"));
    BasicBlock* continueTarget = hasAdvance ? advanceBlock : condBlock;

    // THE PER-ITERATION EXPRESSION SCOPE for the condition and the advance.
    //
    // Phorm's rule is that a temporary dies at the end of the FULL EXPRESSION that
    // built it. The compiler records only lexical scopes, and the enclosing one
    // ends ONCE for the whole loop -- so a condition temp hung on it is rebuilt
    // every iteration and freed once, leaking the rest
    // (scripts/selftests/drop_temps_selftest.phorm). This scope is what makes "end
    // of scope" mean "end of full expression", so DropElaboration needs no new
    // placement rule.
    //
    // OPENED IN THE CONDITION BLOCK, which is what makes allocOwnedSlot anchor the
    // slot's ZERO-INIT there -- re-zeroed on every trip rather than once in the
    // preheader. That is load-bearing: a condition can finish WITHOUT writing the
    // slot it wrote on previous trips, and then the exit drop reads a stale value.
    // `while (try_get(resume(g).Value, &v))` is that shape -- on the last trip the
    // coroutine is Done, so resume writes only the tag and leaves the payload as it
    // was. Zeroed per trip the exit drop is a null-drop; zeroed once it frees a
    // stale pointer.
    //
    // condBlock dominates both markers below -- it dominates endBlock because
    // every way out of a top-test loop goes through the condition -- so the
    // zero-init still precedes every SCOPE_END that can drop the slot.
    //
    // The ADVANCE gets its OWN scope below rather than sharing this one: the
    // advance runs BEFORE the condition, so the condition's per-trip zero-init
    // would wipe the advance's slot before anything dropped it (a leak).
    //
    // IT ADDS NO BLOCK AND NO EDGE, which is why the markers are placed as below:
    // a landing block carrying the SCOPE_END would sit in the region loop rotation
    // reads (`.rotcond` + connected `.rotmemb`) and break rotation and nested loop
    // detection. SCOPE_END markers are stripped after drop elaboration anyway.
    const bool wantCondScope = static_cast<bool>(plan.emitExitTest);
    int64_t condScope = -1;

    emit(Instr::jmp(condBlock));
    addSuccessor(currentBlock_, condBlock);

    setCurrentBlock(condBlock);
    // Where the SCOPE_BEGIN lands, so it can be erased again if the condition
    // turns out to own nothing -- which is the common case, and leaving a marker
    // in the loop HEADER costs LICM its preheader.
    const size_t condScopeBeginIdx = condBlock->instructions.size();
    if (wantCondScope) condScope = openCondScope(plan.condition);
    // Defer-rotate mode: snapshot the block list, then tag every block the
    // condition emission (emitExitTest) creates `.rotmemb` -- these are the
    // short-circuit sub-blocks of a &&/|| condition. The pass reads the exact
    // region off (`.rotcond` header + connected `.rotmemb`), so a top-of-body
    // `break` (emitted later, untagged) can't be mistaken for a condition test.
    size_t condMark = deferRotate ? currentFunc_->blocks.size() : 0;
    if (plan.emitExitTest) {
        pushPerIterationClause();
        // A pad it needs is part of the condition's region (`.rotmemb` below): its exit code.
        emitConditionExits(plan.emitExitTest, endBlock, plan.condition, -1);
        popPerIterationClause();
    }
    if (deferRotate) {
        for (size_t i = condMark; i < currentFunc_->blocks.size(); ++i) {
            BasicBlock* cb = currentFunc_->blocks[i].get();
            cb->label = ISymbol::intern((Strng(cb->label.c_str()) + ".rotmemb").c_str());
        }
    }
    // The condition is generated by now, so whether it built an owning temporary (or
    // declared a variable) is finally knowable. If it did not, take the scope back out.
    if (condScope >= 0 && !condScopeOwnsAnything(condScope)) {
        discardEmptyScope(condBlock, condScopeBeginIdx);
        condScope = -1;
    }
    // The condition ran to completion and control falls through to the body: one
    // end-of-expression per trip. In a block of its own, which the block the condition
    // FINISHED in (a short-circuit `&&` makes it another than the one it started in) falls
    // into: emitted after the condition's Jcc, the drops it becomes would run on the
    // fall-through edge alone while dominance says both, the single-exit invariant
    // (emitConditionExits).
    BasicBlock* toBody = condBlock;
    if (condScope >= 0) {
        BasicBlock* cont = createBlock(label(".condend"));
        emit(Instr::jmp(cont));
        addSuccessor(currentBlock_, cont);
        setCurrentBlock(cont);
        emit(Instr::scope_end(condScope));
        toBody = cont;
    }
    emit(Instr::jmp(bodyBlock));
    addSuccessor(toBody, bodyBlock);
    if (!plan.emitExitTest) addSuccessor(condBlock, endBlock);   // else recorded with the test

    setCurrentBlock(bodyBlock);
    emitPreemptionCheck();
    pushLoop(endBlock, continueTarget, scopeIdStack_.size(), plan.loopName);
    genStmt(*plan.body);
    popLoop();
    emit(Instr::jmp(continueTarget));
    addSuccessor(currentBlock_, continueTarget);

    if (hasAdvance) {
        setCurrentBlock(advanceBlock);
        // The advance is a full expression that re-runs per trip, like the
        // condition -- but with a SINGLE exit, so popScope's own SCOPE_END is
        // already in the right place and it needs no second marker.
        pushScope();
        pushPerIterationClause();
        plan.emitAdvance();
        popPerIterationClause();
        popScope();
        emit(Instr::jmp(condBlock));
        addSuccessor(advanceBlock, condBlock);
    }

    setCurrentBlock(endBlock);
    // The other way out of the condition. The branch edge has no block of its own
    // to carry a marker, so the marker goes at the TOP of its target instead --
    // endBlock is empty here, so popScope's SCOPE_END lands first in it.
    //
    // `break` also arrives at endBlock, and drops this slot a second time on that
    // path. That is a NULL-DROP, which Phorm's RAII contract requires a destructor
    // to make safe, and the slot was already dropped by the fall-through marker
    // when control entered the body.
    if (condScope >= 0) popScope();
}

void IRGen::genWhile(const Node& stmt) {
    assert(stmt.kind == NodeKind::WHILE_STMT);

    const auto& whileStmt = stmt.whileStmt;

    // Condition at the top; no init, no advance block (continue -> cond/latch).
    // dedicatedExit=true appends `while.after` in the rotated path so a nested
    // loop's exit stays phi-free for the unroller.
    emitLoop({
        .labelPrefix = "while",
        .loopName = whileStmt.label,
        .body = whileStmt.body.get(),
        .condition = whileStmt.condition.get(),
        .rotate = shouldRotateLoop(*whileStmt.body, false),
        .dedicatedExit = true,
        .emitExitTest = [&](BasicBlock* exit) { genCondBranch(*whileStmt.condition, exit, false); },
        .emitContinueTest = [&](BasicBlock* body) { genCondBranch(*whileStmt.condition, body, true); },
        .emitAdvance = {},
    });
}

void IRGen::genFor(const Node& stmt) {
    assert(stmt.kind == NodeKind::FOREACH_STMT);

    const auto& forEach = stmt.forEachStmt;

    // (Container-for over heap pointer iterators is desugared to a plain BLOCK in the type checker,
    // so this emitter runs only for buffers, struct iterators, and generators.)

    // Get the source container type
    TypeInfo::ConstPointer sourceType = getExprType(*forEach.source);
    if (!sourceType) {
        throw std::runtime_error("For-each source has no type");
    }

    if (sourceType->isCoroutine()) {
        genCoroutineForEach(stmt);
    } else if (forEach.iteratorType) {
        // Unified path: uses iterator protocol (arrays, buffers, std containers)
        genContainerFor(stmt);
    } else if (sourceType->isBuffer()) {
        genBufferForEach(stmt);
    } else {
        throw std::runtime_error("IRGen: For-each requires array, buffer, or coroutine source, or container with iterator protocol");
    }
}

// Shared pointer-foreach loop CFG -- see the declaration comment. The
// condition is a cheap pointer compare, so rotation pays off: the
// rotated form is guard + single-successor preheader (for LICM) +
// conditional-back-edge latch; the non-rotated form is the classic cond loop.
// Struct-iterator foreach stays separate -- its neq/advance are CALLs,
// a different protocol.
void IRGen::declareLoopIndex(ISymbol name) {
    TypeInfo::ConstPointer sizeT = types_.builtins().t_size_t;
    VReg zeroReg = allocGprFor(sizeT);
    emit(Instr::mov_ri(zeroReg, 0));
    if (!varsNeedingStack_.count(name)) {
        declareVar(name, VarInfo(Home::ofRegister(zeroReg, sizeT, false), Drop::AtScopeEnd,
                                 Own::Owned, sizeT));
        return;
    }
    int32_t slot = allocSlotFor(sizeT);
    declareVar(name, VarInfo(Home::ofSlot(slot, sizeT, false), Drop::AtScopeEnd, Own::Owned,
                             sizeT));
    writeValue(*lookupVar(name), zeroReg);
    freeGpr(zeroReg);
}

void IRGen::emitLoopIndexIncrement(ISymbol name) {
    VarInfo* info = lookupVar(name);
    if (!info) {
        throw std::logic_error(std::string("emitLoopIndexIncrement: loop index '") +
                               name.c_str() + "' is not in scope");
    }
    // Read, add, write: a register home is bumped in place (writeValue skips storing
    // a variable's register into itself), a slot home is loaded and stored.
    VReg v = readValue(*info);
    VReg oneReg = allocGprFor(info->type);
    emit(Instr::mov_ri(oneReg, 1));
    emit(Instr::add_rr(v, v, oneReg));
    freeGpr(oneReg);
    writeValue(*info, v);
}

void IRGen::emitPointerForeachLoop(VReg elemReg, VReg endReg, ISymbol indexName,
                                   size_t elemSize, const Node& body, ISymbol loopName) {
    auto bodyBlock = createBlock(ISYM("foreach.body"));
    auto advanceBlock = createBlock(ISYM("foreach.advance"));
    auto endBlock = createBlock(ISYM("foreach.end"));

    auto emitAdvance = [&]() {
        VReg sizeReg = allocGprWord();
        emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(elemSize)));
        emit(Instr::add_rr(elemReg, elemReg, sizeReg));
        freeGpr(sizeReg);
        if (indexName.index()) emitLoopIndexIncrement(indexName);
    };
    // The body, then the advance block, which falls to `next` (the latch or the condition).
    auto emitBodyAndAdvance = [&](decltype(bodyBlock) next) {
        setCurrentBlock(bodyBlock);
        emitPreemptionCheck();
        pushLoop(endBlock, advanceBlock, scopeIdStack_.size(), loopName);
        genStmt(body);
        popLoop();
        emit(Instr::jmp(advanceBlock));
        addSuccessor(currentBlock_, advanceBlock);

        setCurrentBlock(advanceBlock);
        emitAdvance();
        emit(Instr::jmp(next));
        addSuccessor(currentBlock_, next);
    };

    if (shouldRotateLoop(body, false)) {
        auto preBlock = createBlock(ISYM("foreach.preheader"));
        auto latchBlock = createBlock(ISYM("foreach.latch"));

        emit(Instr::cmp_rr(elemReg, endReg));
        emit(Instr::je(endBlock));
        addSuccessor(currentBlock_, endBlock);
        emit(Instr::jmp(preBlock));
        addSuccessor(currentBlock_, preBlock);
        setCurrentBlock(preBlock);
        emit(Instr::jmp(bodyBlock));
        addSuccessor(preBlock, bodyBlock);

        emitBodyAndAdvance(latchBlock);

        setCurrentBlock(latchBlock);
        emit(Instr::cmp_rr(elemReg, endReg));
        emit(Instr::jne(bodyBlock));
        addSuccessor(latchBlock, bodyBlock);
        emit(Instr::jmp(endBlock));
        addSuccessor(latchBlock, endBlock);

        setCurrentBlock(endBlock);
        return;
    }

    auto condBlock = createBlock(ISYM("foreach.cond"));

    emit(Instr::jmp(condBlock));
    addSuccessor(currentBlock_, condBlock);

    // Condition: compare elem and end
    setCurrentBlock(condBlock);
    emit(Instr::cmp_rr(elemReg, endReg));
    emit(Instr::je(endBlock));
    emit(Instr::jmp(bodyBlock));
    addSuccessor(condBlock, bodyBlock);
    addSuccessor(condBlock, endBlock);

    // Body, then advance: elem +=@ elemSize, idx++
    emitBodyAndAdvance(condBlock);

    // End
    setCurrentBlock(endBlock);
}

// A pointer-walking foreach's cursor: `const T*` for `for const x : ...`, else `T*`.
TypeInfo::ConstPointer IRGen::foreachCursorType(TypeInfo::ConstPointer elemType, bool isConst) {
    return types_.registerPointer(isConst ? types_.registerConst(elemType) : elemType);
}

void IRGen::genBufferForEach(const Node& stmt) {
    // Desugar: { elem=&buf[0]; end=&buf[N]; while(elem!=@end){body; elem+=@elemSize;} }
    const auto& forEach = stmt.forEachStmt;

    // Get types
    TypeInfo::ConstPointer sourceType = getExprType(*forEach.source);
    TypeInfo::ConstPointer elemType = sourceType->base;
    size_t elemSize = elemType ? elemType->size : 8;

    TypeInfo::ConstPointer elemPtrType = foreachCursorType(elemType, forEach.isConst);

    // Wrapper block scope for the loop, its variables -- and its source, generated inside it:
    // a temporary source lives as long as the loop (a for-each's rule, as the desugared
    // container-for and genContainerFor give it), not to the end of the enclosing block.
    pushScope();

    // genExpr for buffer returns its stack address via LEA.
    VReg bufReg = genExpr(*forEach.source, nullptr, NO_REG);
    consumeTemporary(bufReg);

    // begin = buffer address (already in bufReg)
    VReg elemReg = allocGprFor(elemPtrType);
    emit(Instr::mov_rr(elemReg, bufReg));
    const ISymbol indexName = declarePointerForeachVars(forEach, elemReg, elemPtrType);

    // end = buffer address + total size (compile-time known)
    VReg endReg = allocGprWord();
    emitBufferEnd(endReg, bufReg, sourceType->size);
    freeGpr(bufReg);

    // while (elem !=@ end) — the shared pointer-foreach CFG.
    emitPointerForeachLoop(elemReg, endReg, indexName, elemSize, *forEach.body, forEach.label);
    popScope();
}

// Runs inside the loop scope, which the caller pushes FIRST, so an owned-temporary
// source's slot belongs to the loop scope and drop elaboration destroys it at the loop's
// end (not the enclosing scope's). The user never names this temp, so it can't be
// wrapped -- it must die when the loop does.
VReg IRGen::genForSource(const Node& source, TypeInfo::ConstPointer sourceType,
                         bool trimBorrowTemps) {
    // Types with needsCleanup() are passed by reference (memory model),
    // so begin/end expect an address, not the value.
    const bool passSourceByPtr = types_.needsCleanup(sourceType);
    if (passSourceByPtr && effectivelyOwnedExpr(source)) {
        // Owned temporary source (e.g. `for makeArray(): v`): materialise
        // it into a loop-owned slot -- exactly as `T tmp = source;` does
        // (genVarDecl's owned-move path) -- so drop elaboration drops it
        // once after the loop. Routing an owned temp through
        // genArgumentAddress instead leaves its value in a borrow slot
        // that is NOT DE-tracked (and that the NRVO/consume machinery may
        // mark CONSUME_SLOT), so the live container ends up in an
        // undropped slot while DE drops an empty one -- a leak.
        return emitOwnedSourceSlot(source, sourceType);
    }
    if (passSourceByPtr) {
        // Lvalue source (named variable, etc.): borrow its address; the
        // owner (the variable) drops it, not the loop.
        const size_t tempMark = pendingTemporaries_.size();
        VReg srcReg = genArgumentAddress(source, sourceType);
        if (trimBorrowTemps && pendingTemporaries_.size() > tempMark) {
            pendingTemporaries_.resize(tempMark);
        }
        return srcReg;
    }
    VReg srcReg = genExpr(source, nullptr, NO_REG);
    consumeTemporary(srcReg);
    return srcReg;
}

ISymbol IRGen::declarePointerForeachVars(const ForEachStmtData& forEach, VReg elemReg,
                                         TypeInfo::ConstPointer elemPtrType) {
    declareVar(forEach.elementName,
               VarInfo(Home::ofRegister(elemReg, elemPtrType, false), Drop::AtScopeEnd,
                       Own::Owned, elemPtrType));
    const ISymbol indexName = forEach.hasIndex ? forEach.indexName : ISymbol();
    if (forEach.hasIndex) declareLoopIndex(indexName);
    return indexName;
}

void IRGen::emitBufferEnd(VReg endReg, VReg baseReg, size_t totalSize) {
    emit(Instr::mov_rr(endReg, baseReg));
    VReg totalSizeReg = allocGprWord();
    emit(Instr::mov_ri(totalSizeReg, static_cast<int64_t>(totalSize)));
    emit(Instr::add_rr(endReg, endReg, totalSizeReg));
    freeGpr(totalSizeReg);
}

VReg IRGen::emitIterAccessor(const CallableInfo* accessor, int32_t iterOffset,
                             TypeInfo::ConstPointer iterType,
                             TypeInfo::ConstPointer retType) {
    VReg iterAddrReg = allocGprWord();
    emitFrameAddr(iterAddrReg, iterOffset);
    // Pass the receiver in the form the accessor DECLARES. Both forms put the same
    // address in the register -- a by-value (size>8) param travels by borrowed
    // address, and a pointer param IS that address -- but the TYPE and the borrowed
    // flag are what emitCallOrInline binds the parameter from, and an inline
    // expansion materialises the parameter out of them. Tagging a POINTER parameter
    // as a borrowed value is a silent miscompile: it compiles clean and faults.
    const bool wantsPtr = iterAccessorTakesPointer(accessor);
    std::vector<InlineRegArg> args = {
        {iterAddrReg, wantsPtr ? types_.registerPointer(iterType) : iterType, !wantsPtr, true}};
    VReg resultReg;
    VReg structSlot = NO_REG;
    bool resultIsFP = false;
    if (retType && retType->returnByAddress()) {
        // Return via hidden pointer -- allocate the slot and pass it.
        int32_t retOff = allocOwnedSlot(retType);
        structSlot = allocGprWord();   // slot address
        emitFrameAddr(structSlot, retOff);
        resultReg = structSlot;
    } else if (retType && types_.isFloatingPoint(retType)) {
        resultIsFP = true;
        resultReg = allocXmmFor(retType);
    } else {
        resultReg = allocGprFor(retType);
    }
    emitCallOrInline(accessor, args, resultReg, structSlot, resultIsFP, 0);
    freeGpr(iterAddrReg);
    return resultReg;
}

void IRGen::genContainerFor(const Node& stmt) {
    const auto& forEach = stmt.forEachStmt;
    TypeInfo::ConstPointer sourceType = getExprType(*forEach.source);
    auto iterType = forEach.iteratorType;

    if (iterType && iterType->isPointer()) genPointerIteratorFor(forEach, sourceType, iterType);
    else if (iterType)                     genStructIteratorFor(forEach, sourceType, iterType);
    else throw std::runtime_error("genContainerFor: iteratorType is null for iterable type");
}

void IRGen::genPointerIteratorFor(const ForEachStmtData& forEach, TypeInfo::ConstPointer sourceType,
                                  TypeInfo::ConstPointer iterType) {
    {
        // ===== Pointer-based iteration (arrays, buffers) =====
        // Same pattern as genArrayForEach/genBufferForEach but using stored CallableInfo

        TypeInfo::ConstPointer elemType = iterType->base;
        size_t elemSize = elemType ? elemType->size : 8;

        TypeInfo::ConstPointer elemPtrType = foreachCursorType(elemType, forEach.isConst);

        pushScope();   // before the source: see genForSource
        VReg srcReg = genForSource(*forEach.source, sourceType, /*trimBorrowTemps=*/false);

        VReg elemReg = allocGprFor(elemPtrType);

        if (sourceType->isBuffer()) {
            // Buffer: begin = buffer base address (already in srcReg via LEA)
            emit(Instr::mov_rr(elemReg, srcReg));
        } else {
            // srcReg is the borrowed container address; inline begin when it is
            // an inlinable accessor (the common case), else emit a plain CALL.
            std::vector<InlineRegArg> beginArgs = {
                {srcReg, sourceType, true, argIsAddrOfLocal(*forEach.source, sourceType)}};
            emitCallOrInline(forEach.iterBegin, beginArgs, elemReg, NO_REG, false, 0);
        }

        const ISymbol indexName = declarePointerForeachVars(forEach, elemReg, elemPtrType);

        // end iterator
        VReg endReg = allocGprWord();
        if (sourceType->isBuffer()) {
            emitBufferEnd(endReg, srcReg, sourceType->size);
        } else {
            // end = past-the-end pointer; inline the accessor when possible
            // (the loop stride uses the elemSize param, so inlining is safe).
            std::vector<InlineRegArg> endArgs = {
                {srcReg, sourceType, true, argIsAddrOfLocal(*forEach.source, sourceType)}};
            emitCallOrInline(forEach.iterEnd, endArgs, endReg, NO_REG, false, 0);
        }
        freeGpr(srcReg);

        // The shared pointer-foreach CFG (rotation decision inside;
        // unlike the struct-iterator branch below, whose condition is
        // an operator!= CALL and stays separate).
        emitPointerForeachLoop(elemReg, endReg, indexName, elemSize, *forEach.body, forEach.label);
        popScope();
    }
}

void IRGen::genStructIteratorFor(const ForEachStmtData& forEach, TypeInfo::ConstPointer sourceType,
                                 TypeInfo::ConstPointer iterType) {
    {
        // ===== Struct-based iteration (HMap, HSet, BMap, BSet) =====
        // Uses begin/end/advance/neq and key+value or elem access functions

        bool isKeyValue = (forEach.iterValue != nullptr);  // has value() accessor = key-value container
        size_t iterSize = iterType->size;

        pushScope();   // before the source: see genForSource
        VReg srcReg = genForSource(*forEach.source, sourceType, /*trimBorrowTemps=*/true);

        // Allocate stack slots for iter and endIter
        int32_t iterOffset = allocStack(static_cast<int32_t>(iterSize),
                                         static_cast<int32_t>(iterType->alignment));
        int32_t endIterOffset = allocStack(static_cast<int32_t>(iterSize),
                                            static_cast<int32_t>(iterType->alignment));

        // Call begin(container) -> Iter (struct return via hidden pointer).
        // srcReg is the borrowed container address. iterPtrReg is the
        // hidden return slot; emitCallOrInline inlines begin when it is
        // inlinable (NRVO into the iter slot) or emits a plain CALL otherwise.
        auto callIntoIterSlot = [&](const CallableInfo* fn, int32_t slotOffset) {
            VReg slotPtrReg = allocGprWord();
            emitFrameAddr(slotPtrReg, slotOffset);
            std::vector<InlineRegArg> args = {
                {srcReg, sourceType, true, argIsAddrOfLocal(*forEach.source, sourceType)}};
            emitCallOrInline(fn, args, slotPtrReg, slotPtrReg, false, 0);
            freeGpr(slotPtrReg);
        };
        callIntoIterSlot(forEach.iterBegin, iterOffset);
        // Call end(container) -> Iter (struct return via hidden pointer)
        callIntoIterSlot(forEach.iterEnd, endIterOffset);
        freeGpr(srcReg);

        // The elem-based `, i` counter counts across iterations, so it is set once,
        // here (declared inside the body, it would reset to 0 every iteration).
        const bool elemIndex = !isKeyValue && forEach.iterAccess && forEach.hasIndex;
        if (elemIndex) declareLoopIndex(forEach.indexName);

        // Loop blocks
        auto condBlock = createBlock(ISYM("foreach.cond"));
        auto bodyBlock = createBlock(ISYM("foreach.body"));
        auto advanceBlock = createBlock(ISYM("foreach.advance"));
        auto endBlock = createBlock(ISYM("foreach.end"));

        emit(Instr::jmp(condBlock));
        addSuccessor(currentBlock_, condBlock);

        // Condition: operator !=(iter, endIter) -> bool
        setCurrentBlock(condBlock);
        VReg validReg = allocGprFor(types_.builtins().t_bool);
        {
            // Both operands in the form `operator !=` declares -- see emitIterAccessor
            // for why the tag, not just the register, has to match.
            VReg iterAddrReg = allocGprWord();
            emitFrameAddr(iterAddrReg, iterOffset);
            VReg endAddrReg = allocGprWord();
            emitFrameAddr(endAddrReg, endIterOffset);
            const bool neqWantsPtr = iterAccessorTakesPointer(forEach.iterNeq);
            auto neqArgType = neqWantsPtr ? types_.registerPointer(iterType) : iterType;
            std::vector<InlineRegArg> args = {{iterAddrReg, neqArgType, !neqWantsPtr, true},
                                              {endAddrReg, neqArgType, !neqWantsPtr, true}};
            emitCallOrInline(forEach.iterNeq, args, validReg, NO_REG, false, 0);
            freeGpr(iterAddrReg);
            freeGpr(endAddrReg);
        }
        emit(Instr::cmp_ri(validReg, 0));
        freeGpr(validReg);
        emit(Instr::je(endBlock));
        emit(Instr::jmp(bodyBlock));
        addSuccessor(condBlock, bodyBlock);
        addSuccessor(condBlock, endBlock);

        // Body
        setCurrentBlock(bodyBlock);
        emitPreemptionCheck();

        // ONE SCOPE PER ITERATION for the bindings. key(it) and elem(it) return the key or
        // element by VALUE, into an owned slot allocated in the current scope; declared in
        // the loop's scope, each iteration's copy would be dropped once, after the loop, so
        // all but the last would leak. break and
        // continue resolve to the loop's depth, below this scope, so they close it too.
        const size_t loopDepth = scopeIdStack_.size();
        pushScope();

        // The element as a pointer to the stack-allocated iterator itself, so the body
        // reaches `key(e)` / `value(e)` by UFCS.
        auto bindCursor = [&] {
            VReg iterAddrReg = allocGprWord();
            emitFrameAddr(iterAddrReg, iterOffset);
            auto iterPtrType = types_.registerPointer(iterType);
            declareVar(forEach.elementName,
                       VarInfo(Home::ofRegister(iterAddrReg, iterPtrType, false),
                               Drop::AtScopeEnd, Own::Owned, iterPtrType));
        };
        // `name` bound to accessor(iter) -- iter passed by borrowed address (>8 bytes).
        auto bindAccessor = [&](ISymbol name, auto* accessor) {
            auto retType = accessor->returnType();
            VReg reg = emitIterAccessor(accessor, iterOffset, iterType, retType);
            declareVar(name,
                       VarInfo(Home::ofRegister(reg, retType,
                                                retType && retType->returnByAddress()),
                               Drop::AtScopeEnd, Own::Owned, retType));
        };

        if (isKeyValue && !forEach.hasIndex) {
            // SINGLE binding over a kv container: bind the CURSOR itself, mirroring the
            // type-checker's desugaring path. Without this the two lowerings of one
            // protocol disagreed.
            bindCursor();
        } else if (isKeyValue) {
            // key-value: key(iter), then value(iter) -- which returns V*
            bindAccessor(forEach.elementName, forEach.iterAccess);
            bindAccessor(forEach.indexName, forEach.iterValue);
        } else if (forEach.iterAccess) {
            // elem-based: call elem(iter)
            bindAccessor(forEach.elementName, forEach.iterAccess);
        } else {
            // Raw iterator binding, for single-binding for-loops over key-value
            // containers.
            bindCursor();
        }

        pushLoop(endBlock, advanceBlock, loopDepth, forEach.label);
        genStmt(*forEach.body);
        popLoop();
        popScope();
        emit(Instr::jmp(advanceBlock));
        addSuccessor(currentBlock_, advanceBlock);

        // Advance: call advance(&iter)
        setCurrentBlock(advanceBlock);
        {
            VReg iterAddrReg = allocGprWord();
            emitFrameAddr(iterAddrReg, iterOffset);
            auto iterPtrType = types_.registerPointer(iterType);
            // advance(Iter* it): explicit pointer param — the reg holds the
            // pointer value (not a by-value container passed by borrowed
            // address), so borrowedAddr is false. void return -> NO_REG dest.
            std::vector<InlineRegArg> args = {{iterAddrReg, iterPtrType, false, true}};
            emitCallOrInline(forEach.iterAdvance, args, NO_REG, NO_REG, false, 0);
            freeGpr(iterAddrReg);
        }

        if (elemIndex) emitLoopIndexIncrement(forEach.indexName);

        emit(Instr::jmp(condBlock));
        addSuccessor(advanceBlock, condBlock);

        setCurrentBlock(endBlock);
        popScope();
    }
}

void IRGen::genCoroutineForEach(const Node& stmt) {
    // Coroutine for-each iteration using ExecutableResult<T>:
    //   loop {
    //       auto result = resume(coro);  // returns ExecutableResult<T>
    //       if (result.tag == Done) break;
    //       elem = result.Value;
    //       <body>
    //   }
    //
    // Translates to:
    //   loop:
    //     __coro_resume(coro, resultSlot, payloadOffset, payloadSize)
    //     if resultSlot[0] != 0 goto end
    //     elem = resultSlot[payloadOffset]
    //     <body>
    //     goto loop

    const auto& forEach = stmt.forEachStmt;

    // Get generator type and yield type
    TypeInfo::ConstPointer genType = getExprType(*forEach.source);
    TypeInfo::ConstPointer yieldType = genType->yieldType();
    if (!yieldType) {
        throw std::runtime_error("Generator for-each has no yield type - type checker error");
    }

    // Compute ExecutableResult<T> layout
    auto resultType = types_.registerExecutableResult(yieldType);
    size_t payloadOffset = resultType->payloadOffset();
    size_t payloadSize = yieldType->size;

    // The loop's scope, entered first: the generator is made inside it, so the creating call's
    // allocation is dropped when the loop ends -- a for-each source lives as long as the loop,
    // as the other for-each forms give it -- not at the end of the enclosing block.
    pushScope();

    // An owned generator (`for gen(n) : v`) lives in a loop-owned frame slot, as a named
    // `coroutine<T> c = gen(n);` does, so the frame destructor finds it: an actor killed while
    // the loop runs (inside the generator, or between resumes) destroys it with its frame.
    VReg genReg = NO_REG;
    if (effectivelyOwnedExpr(*forEach.source)) {
        // The slot is the temporary the borrow frame audit knows the source call by, dying with
        // the loop: its record -- the last one, after any the source's own evaluation made --
        // names that call, as the handle's did.
        const size_t audited = frameAudit_.temps.size();
        VReg slotAddr = emitOwnedSourceSlot(*forEach.source, genType);
        if (borrowFrameAuditEnabled() && frameAudit_.temps.size() > audited)
            frameAudit_.temps.back().first = forEach.source.get();
        genReg = allocGprWord();
        emitLoad(genReg, slotAddr, 0, 8, false);
        freeGpr(slotAddr);
    } else {
        genReg = genExpr(*forEach.source, nullptr, NO_REG);
        consumeTemporary(genReg);
    }

    // Allocate result slot for ExecutableResult<T> (reused each iteration)
    VReg resultSlot = allocStackSlot(static_cast<int32_t>(resultType->size),
                                      static_cast<int32_t>(resultType->alignment));

    // Create loop blocks
    auto condBlock = createBlock(ISYM("genforeach.cond"));
    auto bodyBlock = createBlock(ISYM("genforeach.body"));
    auto endBlock = createBlock(ISYM("genforeach.end"));

    // The index, if requested, counts across iterations: set once, before the loop.
    if (forEach.hasIndex) declareLoopIndex(forEach.indexName);

    // Jump to condition
    emit(Instr::jmp(condBlock));
    addSuccessor(currentBlock_, condBlock);

    // Condition block: call __coro_resume and check tag
    setCurrentBlock(condBlock);
    {
        VReg offsetReg = allocGprWord();
        VReg sizeReg = allocGprWord();
        emit(Instr::mov_ri(offsetReg, static_cast<int64_t>(payloadOffset)));
        emit(Instr::mov_ri(sizeReg, static_cast<int64_t>(payloadSize)));

        std::vector<VReg> resumeArgs = {genReg, resultSlot, offsetReg, sizeReg};
        std::vector<TypeInfo::ConstPointer> resumeArgTypes = {
            types_.builtins().t_i64, types_.builtins().t_byte_ptr,
            types_.builtins().t_i64, types_.builtins().t_i64
        };
        emit(Instr::call(callables_.builtins().coro_resume, resumeArgs, std::move(resumeArgTypes), NO_REG, false, -1, nullptr));
        freeGpr(offsetReg);
        freeGpr(sizeReg);
    }

    // Check tag: load byte from resultSlot[0]
    VReg tagReg = allocGprFor(resultType->tagType());
    emitLoad(tagReg, resultSlot, 0, static_cast<uint8_t>(resultType->tagBytes()), false);
    emit(Instr::test_rr(tagReg, tagReg));
    freeGpr(tagReg);
    emit(Instr::jne(endBlock));  // If tag != 0 (Done), exit loop
    emit(Instr::jmp(bodyBlock));
    addSuccessor(condBlock, bodyBlock);
    addSuccessor(condBlock, endBlock);

    // Body block
    setCurrentBlock(bodyBlock);
    emitPreemptionCheck();  // Actor preemption at loop header

    // One scope per ITERATION, which owns the element: each resume hands over a new
    // value, so its end is where the element is dropped, and break/continue unwind it
    // (the loop's recorded depth is outside it).
    const size_t loopScopeDepth = scopeIdStack_.size();
    pushScope();

    // Extract payload from resultSlot[payloadOffset]
    if (types_.isFloatingPoint(yieldType)) {
        // Load float/double directly from memory to XMM
        VReg fprReg = allocXmmFor(yieldType);
        // Structural, not pointer identity: an `f64` yield would otherwise take
        // the MOVSS arm and load 4 of the 8 payload bytes. Same defect as the
        // FP comparison below.
        if (isDoubleType(yieldType)) {
            emit(Instr::movsd_rm(fprReg, resultSlot, static_cast<int32_t>(payloadOffset)));
        } else {
            emit(Instr::movss_rm(fprReg, resultSlot, static_cast<int32_t>(payloadOffset)));
        }
        declareVar(forEach.elementName,
                   VarInfo(Home::ofRegister(fprReg, yieldType, false), Drop::AtScopeEnd,
                           Own::Owned, yieldType));
    } else if (yieldType->isAddressCarried() || types_.needsCleanup(yieldType)) {
        // The element is a LOCAL of the iteration: the payload is MOVED into a slot of
        // its own, bound by its frame offset like any stack local. Moved, not copied --
        // the yield handed ownership to the payload, and the result slot is overwritten
        // by the next resume without a drop. An owning element's slot is owned, so the
        // iteration scope's end drops it.
        int32_t elemOffset;
        if (types_.needsCleanup(yieldType)) {
            elemOffset = allocOwnedSlot(yieldType);   // the element variable's home
        } else {
            elemOffset = allocSlotFor(yieldType);
            emitSlotLayoutMarker(elemOffset, yieldType);
        }
        VReg payloadAddr = allocGprWord();
        emit(Instr::lea_r(payloadAddr, resultSlot, static_cast<int32_t>(payloadOffset)));
        VReg elemAddr = allocGprWord();
        emitFrameAddr(elemAddr, elemOffset);
        emitMemcpy(elemAddr, payloadAddr, yieldType->size);
        freeGpr(elemAddr);
        freeGpr(payloadAddr);

        declareVar(forEach.elementName,
                   VarInfo(Home::ofSlot(elemOffset, yieldType, false), Drop::AtScopeEnd,
                           Own::Owned, yieldType));
    } else {
        // Small value types: load directly from payload area
        VReg valueReg = allocGprFor(yieldType);
        emitLoad(valueReg, resultSlot, static_cast<int32_t>(payloadOffset), static_cast<uint8_t>(yieldType->size), types_.isSigned(yieldType));
        declareVar(forEach.elementName,
                   VarInfo(Home::ofRegister(valueReg, yieldType, false), Drop::AtScopeEnd,
                           Own::Owned, yieldType));
    }

    // With an index, `continue` goes through the increment like the end of the body
    // does; jumping straight to the condition would leave an iteration it ended
    // uncounted.
    BasicBlock* nextBlock = forEach.hasIndex ? createBlock(ISYM("genforeach.next")) : condBlock;

    // Generate loop body
    pushLoop(endBlock, nextBlock, loopScopeDepth, stmt.forEachStmt.label);
    genStmt(*forEach.body);
    popLoop();
    popScope();   // the iteration's

    // Increment index if requested
    if (forEach.hasIndex) {
        emit(Instr::jmp(nextBlock));
        addSuccessor(currentBlock_, nextBlock);
        setCurrentBlock(nextBlock);
        emitLoopIndexIncrement(forEach.indexName);
    }

    // Jump back to condition
    emit(Instr::jmp(condBlock));
    addSuccessor(currentBlock_, condBlock);

    // Exit block
    setCurrentBlock(endBlock);

    // Free generator register
    freeGpr(genReg);

    popScope();
}

void IRGen::genCStyleFor(const Node& stmt) {
    assert(stmt.kind == NodeKind::FOR_STMT);

    const auto& forStmt = stmt.forStmt;

    // Scope spans the init + the loop. The advance block always exists (empty
    // for a bare `for(;;)`); a null condition means no exit/continue test (the
    // guard is skipped and the latch takes an unconditional back-edge).
    pushScope();
    if (forStmt.init) genStmt(*forStmt.init);

    LoopEmitPlan plan;
    plan.labelPrefix = "for";
    plan.loopName = forStmt.label;
    plan.body = forStmt.body.get();
    plan.condition = forStmt.condition.get();
    plan.rotate = shouldRotateLoop(*forStmt.body, false);
    if (forStmt.condition) {
        plan.emitExitTest = [&](BasicBlock* exit) { genCondBranch(*forStmt.condition, exit, false); };
        plan.emitContinueTest = [&](BasicBlock* body) { genCondBranch(*forStmt.condition, body, true); };
    }
    plan.emitAdvance = [&]() { if (forStmt.increment) genStmt(*forStmt.increment); };
    emitLoop(plan);

    popScope();
}

void IRGen::genRangeFor(const Node& stmt) {
    assert(stmt.kind == NodeKind::RANGE_FOR_STMT);

    const auto& rangeFor = stmt.rangeForStmt;
    // Loop variable type comes from the type checker (RangeForStmtData::loopVarType).
    auto intType = types_.builtins().t_int;
    auto loopType = rangeFor.loopVarType ? rangeFor.loopVarType : intType;

    // Evaluate start and end (before creating scope so they don't escape). A pointer bound
    // is read as the loop type, which the checker took from its pointee: auto-deref.
    auto boundExpected = [&](const Node& bound) -> TypeInfo::ConstPointer {
        TypeInfo::ConstPointer t = getExprType(bound);
        return t && t->readAs() != t ? loopType : nullptr;
    };
    // Each bound at the loop's width: the index takes start's value and is compared with end at
    // loopType's size, so a narrower bound is extended to it first, as its own signedness says.
    // An `int` start kept its 32 bits otherwise: `for -1..n` with an i64 n started the index at
    // 4294967295 (`neg edx`, the upper half zero) and ran no iteration under the JIT.
    VReg startReg = widenToCompare(genExpr(*rangeFor.start, boundExpected(*rangeFor.start), NO_REG),
                                   getExprType(*rangeFor.start), loopType);
    VReg endReg = widenToCompare(genExpr(*rangeFor.end, boundExpected(*rangeFor.end), NO_REG),
                                 getExprType(*rangeFor.end), loopType);

    // Detect direction: if both bounds reduce to integer literals at compile
    // time, we can pick the right increment/comparison. A bare literal and
    // an `int(N)`-style cast of a literal both qualify — peek through one
    // CAST_EXPR layer so `for int(5)..0 : i` still emits a decreasing loop.
    // Otherwise, assume incrementing (user can switch to a C-style for loop
    // for variable-direction ranges).
    auto peekLiteralInt = [](const Node& n, int64_t& out) -> bool {
        const Node* p = &n;
        if (p->kind == NodeKind::CAST_EXPR && p->castExpr.operand) {
            p = p->castExpr.operand.get();
        }
        if (p->kind != NodeKind::LITERAL) return false;
        try {
            out = std::stoll(p->literal.value.c_str(), nullptr, 0);
            return true;
        } catch (...) { return false; }
    };
    bool isDecreasing = false;
    int64_t startVal = 0, endVal = 0;
    if (peekLiteralInt(*rangeFor.start, startVal)
        && peekLiteralInt(*rangeFor.end, endVal)) {
        isDecreasing = startVal > endVal;
    }

    // Create scope for loop variable
    pushScope();

    // Initialize loop variable: int i = start
    VReg iReg = allocGprFor(loopType);
    emit(Instr::mov_rr(iReg, startReg));
    freeGpr(startReg);
    declareVar(rangeFor.varName,
               VarInfo(Home::ofRegister(iReg, loopType, false), Drop::AtScopeEnd, Own::Owned,
                       loopType));

    // The loop test carries the INDUCTION VARIABLE'S WIDTH, exactly as the
    // typed comparison path does (irgen_exprs.cpp): CMP_RR defaults to size 0
    // and the encoder promotes that to 8, which would emit `cmp rN, rM` for two
    // 32-bit values. Read from `loopType` rather than assumed, because a literal
    // bound binds size_t and must stay 64-bit.
    //
    // It is not just the REX byte. A 64-bit test forces its operands to be
    // canonical 64-bit values, so a 32-bit spill slot feeding one must be
    // SIGN-EXTENDED on reload (`movsxd rN, dword [rsp+K]`) and can never be a
    // memory operand, where gcc's equivalent test is `cmpl %r8d, 216(%rsp)` --
    // one instruction reading the slot directly.
    const uint8_t loopCmpSize = loopType
        ? static_cast<uint8_t>(std::min<size_t>(loopType->size, 8)) : uint8_t(0);

    // The compares take the loop variable's signedness: a `u8` range compared signed at one
    // byte never ended once it crossed 127 (the index went 127 -> -128, still <= the bound).
    const bool signedLoop = loopType && types_.isSigned(loopType);
    auto cmpIndexWith = [&](VReg lhs) {
        Instruction c = Instr::cmp_rr(lhs, endReg);
        c.size = loopCmpSize;
        emit(c);
    };
    auto advance = [&]() {
        if (isDecreasing) emit(Instr::sub_ri(iReg, iReg, 1));
        else              emit(Instr::add_ri(iReg, iReg, 1));
    };

    LoopEmitPlan plan;
    plan.labelPrefix = "rangefor";
    plan.loopName = rangeFor.label;
    plan.body = rangeFor.body.get();
    plan.rotate = shouldRotateLoop(*rangeFor.body, isColumnLoop(*rangeFor.body, rangeFor.varName));
    if (!rangeFor.inclusive) {
        // a..b: a top test, `i < end` (`i > end` decreasing), and i++ (i--). The index never
        // passes `end`, so it cannot overflow.
        plan.emitExitTest = [&](BasicBlock* exit) {
            cmpIndexWith(iReg);
            if (isDecreasing) emit(signedLoop ? Instr::jle(exit) : Instr::jbe(exit));
            else              emit(signedLoop ? Instr::jge(exit) : Instr::jae(exit));
        };
        plan.emitContinueTest = [&](BasicBlock* body) {
            cmpIndexWith(iReg);
            if (isDecreasing) emit(signedLoop ? Instr::jg(body) : Instr::ja(body));
            else              emit(signedLoop ? Instr::jl(body) : Instr::jb(body));
        };
        plan.emitAdvance = advance;
        emitLoop(plan);
    } else {
        // a..=b: `end` is in the range, and may be the type's largest value, where a top test
        // `i <= end` is always true (i++ wraps to 0). So an empty range is skipped once on
        // entry, and the latch compares the index it is leaving with `end` before stepping:
        // body-first, `t = i; i++; cmp t, end; jne body`.
        BasicBlock* skipBlock = createBlock(ISymbol::intern("rangefor.skip"));
        BasicBlock* entryBlock = createBlock(ISymbol::intern("rangefor.entry"));
        cmpIndexWith(iReg);
        if (isDecreasing) emit(signedLoop ? Instr::jl(skipBlock) : Instr::jb(skipBlock));
        else              emit(signedLoop ? Instr::jg(skipBlock) : Instr::ja(skipBlock));
        addSuccessor(currentBlock_, skipBlock);
        emit(Instr::jmp(entryBlock));
        addSuccessor(currentBlock_, entryBlock);
        setCurrentBlock(entryBlock);

        auto stepAndCompare = [&]() {
            VReg leaving = allocGprFor(loopType);
            emit(Instr::mov_rr(leaving, iReg));
            advance();
            cmpIndexWith(leaving);
            freeGpr(leaving);
        };
        plan.bodyFirst = true;
        plan.emitExitTest = [&](BasicBlock* exit) {
            stepAndCompare();
            emit(Instr::je(exit));
        };
        plan.emitContinueTest = [&](BasicBlock* body) {
            stepAndCompare();
            emit(Instr::jne(body));
        };
        emitLoop(plan);
        emit(Instr::jmp(skipBlock));
        addSuccessor(currentBlock_, skipBlock);
        setCurrentBlock(skipBlock);
    }

    freeGpr(endReg);
    popScope();
}

void IRGen::genDoWhile(const Node& stmt) {
    assert(stmt.kind == NodeKind::DO_STMT);

    const auto& doStmt = stmt.doStmt;

    // Body-first: the body runs once before the bottom test, so there is no top
    // guard and the single cond block is the latch. Rotation here just picks the
    // conditional-back-edge polarity (one fewer taken branch per iteration).
    emitLoop({
        .labelPrefix = "do",
        .loopName = doStmt.label,
        .body = doStmt.body.get(),
        .condition = doStmt.condition.get(),
        .rotate = shouldRotateLoop(*doStmt.body, false),
        .bodyFirst = true,
        .emitExitTest = [&](BasicBlock* exit) { genCondBranch(*doStmt.condition, exit, false); },
        .emitContinueTest = [&](BasicBlock* body) { genCondBranch(*doStmt.condition, body, true); },
        .emitAdvance = {},
    });
}

void IRGen::genSwitchStmt(const Node& stmt) {
    assert(stmt.kind == NodeKind::SWITCH_STMT);

    const auto& switchStmt = stmt.switchStmt;

    // A pointer subject is read as its pointee (auto-deref).
    TypeInfo::ConstPointer subjectType = getExprType(*switchStmt.expr);
    TypeInfo::ConstPointer switchType = subjectType->readAs();

    // Check if any case has destructuring bindings
    bool hasDestructuring = false;
    for (const auto& clause : switchStmt.cases) {
        for (const auto& b : clause.bindings) {
            if (b.varName.index()) { hasDestructuring = true; break; }
        }
        if (hasDestructuring) break;
    }

    // A BINDING IS THE PAYLOAD IN THE SUBJECT, so a switch that binds works on the subject's
    // own storage when it has one: a write through `n` in `case E::v(n):` reaches the
    // subject, as a write through a for-each binding reaches the element. A pointer subject
    // is that address already; a place (a variable, an element, a field, `*p`) gives it; a
    // temporary has none, and its bindings are into the copy below, which no one else sees.
    const bool payloadEnum = switchType->kind == TypeInfo::Kind::ENUM && switchType->hasPayload();
    const NodeKind subjectKind = switchStmt.expr->kind;
    const bool subjectIsPointer = subjectType->unwrap()->kind == TypeInfo::Kind::POINTER;
    const bool subjectIsPlace = subjectKind == NodeKind::IDENTIFIER || subjectKind == NodeKind::INDEX ||
                                subjectKind == NodeKind::MEMBER_ACCESS ||
                                (subjectKind == NodeKind::UNARY &&
                                 switchStmt.expr->unary.lexeme == sym::OP_STAR);
    const bool bindInSubject = payloadEnum && hasDestructuring && (subjectIsPointer || subjectIsPlace);

    // Evaluate the switch expression once: as the subject's address, or as its value.
    VReg switchVal = bindInSubject
        ? (subjectIsPointer ? genExpr(*switchStmt.expr, nullptr, NO_REG) : genLValueAddr(*switchStmt.expr))
        : genExpr(*switchStmt.expr, switchType != subjectType ? switchType : nullptr, NO_REG);

    // Create merge block (exit point for switch)
    auto mergeBlock = createBlock(ISYM("switch.merge"));

    // Create case body blocks for each clause
    std::vector<BasicBlock*> caseBlocks;
    BasicBlock* defaultBlock = mergeBlock;  // No default = skip to merge

    for (size_t i = 0; i < switchStmt.cases.size(); ++i) {
        const auto& clause = switchStmt.cases[i];
        if (clause.isDefault) {
            auto block = createBlock(ISYM("switch.default"));
            caseBlocks.push_back(block);
            defaultBlock = block;
        } else {
            ISymbol label = ISymbol::intern((Strng("switch.case.") + std::to_string(i).c_str()).c_str());
            caseBlocks.push_back(createBlock(label));
        }
    }

    // A payload enum compares its TAG, whether or not a case binds the payload:
    // the value of one carried by address is its address. Other switches use
    // switchVal directly.
    VReg tagVal = switchVal;
    VReg enumAddr = NO_REG;  // Address of enum value (for payload extraction)
    if (bindInSubject) {
        // switchVal is the subject's address, whichever way the enum is carried.
        enumAddr = switchVal;
        tagVal = allocGprFor(switchType->tagType());
        emitLoad(tagVal, switchVal, 0, static_cast<uint8_t>(switchType->tagBytes()), false);
    } else if (payloadEnum) {
        // switchVal is either a register (small enum ≤8) or an address (large enum >8)
        if (!switchType->isAddressCarried()) {
            // Small enum: value packed in register, tag in low bits
            // Starts as the whole packed enum, then is masked down to the tag.
            tagVal = allocGprFor(switchType);
            emit(Instr::mov_rr(tagVal, switchVal));
            // Mask to tag size
            if (switchType->tagBytes() < 8) {
                int64_t mask = (1LL << (switchType->tagBytes() * 8)) - 1;
                emit(Instr::and_ri(tagVal, tagVal, mask));
            }
            if (hasDestructuring) {
                // Spill enum value to stack for payload extraction
                const int32_t spillOffset = spillToSlot(switchVal, switchType, static_cast<int32_t>(switchType->alignment));
                enumAddr = allocGprWord();   // frame address of the spilled enum
                emitFrameAddr(enumAddr, spillOffset);
            }
        } else {
            // Large enum: switchVal is already an address
            enumAddr = switchVal;
            tagVal = allocGprFor(switchType->tagType());
            emitLoad(tagVal, switchVal, 0, static_cast<uint8_t>(switchType->tagBytes()), false);
        }
    }

    // Build the SWITCH_BR case table. Switch case values must be
    // compile-time integers : either an `EnumName::Variant` (tag looked
    // up from the variant's parent enum, regardless of whether
    // switchType is the enum itself or its tag's integer type -- e.g.
    // `switch (op.tag)` has switchType=u8 but `case Op::Add`'s value is
    // still a static enum-variant tag) or a constant-foldable integer
    // expression. Any other shape is a compile error here -- there is
    // no compare-chain fallback. Same constraint every production
    // language (C, C++, Rust, Java, Go, ...) places on switch labels,
    // and the precondition for jump-table / bit-test lowering.
    std::vector<SwitchCaseEntry> switchTable;
    switchTable.reserve(switchStmt.cases.size());
    TypeInfo::ConstPointer caseEnum = nullptr;   // the enum every variant label names
    for (size_t i = 0; i < switchStmt.cases.size(); ++i) {
        const auto& clause = switchStmt.cases[i];
        if (clause.isDefault) continue;
        for (size_t v = 0; v < clause.values.size(); ++v) {
            int64_t caseConst = 0;
            const Node* caseVal = clause.values[v].get();
            if (caseVal->kind == NodeKind::ENUM_VARIANT_EXPR) {
                const auto& ev = caseVal->enumVariantExpr;
                // The enum the checker resolved -- set by checkExprEnumVariant, or by the switch
                // arm for a destructuring pattern it does not check as a value. Read the tag from
                // there so we don't depend on switchType matching the enum.
                TypeInfo::ConstPointer enumType = ev.enumType;
                if (!enumType) {
                    throw std::runtime_error(
                        std::string("IRGen: enum variant '") +
                        ev.variantName.c_str() +
                        "' in switch case has no inferred enum type");
                }
                int tag = enumType->getVariantTag(ev.variantName);
                if (tag < 0) {
                    throw std::runtime_error(
                        std::string("IRGen: unknown enum variant '") +
                        ev.variantName.c_str() + "' in switch case");
                }
                caseConst = static_cast<int64_t>(tag);
                caseEnum = enumType;
            } else if (caseVal->kind == NodeKind::CHAR_LITERAL) {
                // `case 'a':` etc. -- CHAR_LITERAL stores the char as the
                // first byte of its ISymbol text. tryFoldConstantInt is
                // LITERAL-only, so we fold this shape inline.
                const char* s = caseVal->charLiteral.value.c_str();
                caseConst = static_cast<int64_t>(
                    static_cast<uint8_t>(s[0] ? s[0] : '\0'));
            } else if (!tryFoldConstantInt(caseVal, &caseConst)) {
                throw std::runtime_error(
                    "IRGen: switch case value is not a compile-time integer "
                    "constant (type checker should enforce this)");
            }
            switchTable.push_back({caseConst, caseBlocks[i]});
        }
    }

    // An exhaustive enum switch with no default: every tag the language can produce has a
    // case, so the default edge is unreachable. Point it at a case rather than at the merge,
    // which after a switch whose every case returns has no exit to run.
    if (defaultBlock == mergeBlock && caseEnum && !switchTable.empty()) {
        FlatSet<int64_t> tags;
        for (const auto& c : switchTable) tags.insert(c.caseValue);
        if (tags.size() == caseEnum->unwrap()->fields.names.size())
            defaultBlock = switchTable.back().target;
    }

    // Unified multi-target terminator. The CFG sees ONE block with
    // (1 + cases) successors instead of ~2N glue blocks per switch.
    Instruction br{};
    br.op = OpRegistry::SWITCH_BR;
    br.rs1 = tagVal;
    // Compare at the scrutinee's natural width. A 64-bit compare would
    // sign-extend a negative case immediate (e.g. ODBC's SQL_LONGVARCHAR
    // == -1) while the int scrutinee sits zero-extended, so the JIT's
    // `cmp` would never match. CMP honors instr.size, so setting it here
    // makes both the interp handler and the lowered JIT `cmp` compare at
    // the right width. Enum tags compare at the tag width.
    {
        uint8_t cmpWidth = (switchType->kind == TypeInfo::Kind::ENUM)
                         ? static_cast<uint8_t>(switchType->tagBytes())
                         : static_cast<uint8_t>(switchType->size);
        if (cmpWidth == 0 || cmpWidth > 8) cmpWidth = 8;
        br.size = cmpWidth;
    }
    br.targetBlock = defaultBlock;
    br.switchCases = std::move(switchTable);
    // Register CFG successors before emit() ; the addSuccessor calls
    // dedupe internally, so a default-also-as-case doesn't double-list.
    addSuccessor(currentBlock_, defaultBlock);
    for (const auto& c : br.switchCases) addSuccessor(currentBlock_, c.target);
    emit(std::move(br));

    // Free comparison registers
    if (tagVal != switchVal) freeGpr(tagVal);
    freeGpr(switchVal);

    // Generate case bodies
    for (size_t i = 0; i < switchStmt.cases.size(); ++i) {
        const auto& clause = switchStmt.cases[i];

        setCurrentBlock(caseBlocks[i]);

        // Emit destructuring bindings: extract payload and declare variable
        pushScope();
        for (size_t v = 0; v < clause.bindings.size(); ++v) {
            auto& binding = clause.bindings[v];
            if (!binding.varName.index()) continue;

            size_t payloadOff = switchType->payloadOffset();

            // A part of the SUBJECT, not a value of its own, whatever its size: the binding is
            // the payload's ADDRESS in the subject, so a write through it reaches the subject
            // and a read sees the subject as it is now. Whoever owns the subject owns the
            // payload, so the binding is a borrow -- which is also why `move(h)` of a payload
            // that needs cleanup empties the subject's, and the subject's drop and the
            // destination's do not both release it.
            VReg payloadReg = allocGprWord();
            emit(Instr::lea_r(payloadReg, enumAddr, static_cast<int32_t>(payloadOff)));
            declareVar(binding.varName,
                       VarInfo(Home::ofRegister(payloadReg, binding.payloadType, true),
                               Drop::AtScopeEnd, Own::Borrowed, binding.payloadType));
        }

        // Lower body statements
        for (const auto& bodyStmt : clause.body) {
            if (bodyStmt->kind == NodeKind::FALLTHROUGH_STMT) continue;
            genStmt(*bodyStmt);
        }
        popScope();

        // Handle fallthrough or implicit break
        bool hasTerminator = !currentBlock_->instructions.empty() &&
            isBlockTerminator(currentBlock_->instructions.back().op);

        if (!hasTerminator) {
            if (clause.hasFallthrough && i + 1 < caseBlocks.size()) {
                emit(Instr::jmp(caseBlocks[i + 1]));
                addSuccessor(currentBlock_, caseBlocks[i + 1]);
            } else {
                emit(Instr::jmp(mergeBlock));
                addSuccessor(currentBlock_, mergeBlock);
            }
        }
    }

    if (enumAddr != NO_REG && enumAddr != switchVal) freeGpr(enumAddr);

    // Continue at merge block
    setCurrentBlock(mergeBlock);
}

// Shared primitive fast path for both branch senses. Returns true if it
// emitted a direct CMP + Jcc (caller is done); false if the condition isn't a
// primitive comparison and the caller must fall back to the general
// genExpr + test path.
bool IRGen::tryGenPrimitiveCondBranch(const Node& cond, BasicBlock* target,
                                      bool branchWhenTrue) {
    // Optimization: for primitive comparisons, emit CMP + Jcc directly
    // instead of materializing bool with SETcc then testing with CMP_RI + JE.
    //
    // For primitives: CMP + Jcc (2 instructions instead of 4)
    // For non-primitives: caller's general path (calls comparison function).
    if (cond.kind != NodeKind::BINARY) return false;

    ISymbol lexeme = cond.binary.lexeme;

    // Check if this is a comparison operator
    // BOTH halves here, unlike the four sites in irgen_exprs: this runs before
    // genBinary has routed the `@` operators to genPointerOp, so a pointer
    // comparison still has to be recognised.
    bool isComparison = sym::isValueComparisonOp(lexeme) ||
                        sym::isPointerComparisonOp(lexeme);
    if (!isComparison) return false;

    // Skip the primitive-CMP fast path when the type checker has
    // already resolved a user-defined operator (kind != IR_OP). The
    // shape that hits this is e.g.
    //
    //     `if (get(m, 1) == string("x")) { ... }`
    //
    // where `get` returns `string*` — `lhsType->isPointer()` below
    // would otherwise be true and the fast path would emit a raw
    // CMP between the pointer value and the address of the RHS
    // string temp, completely bypassing `operator ==(string, string)`
    // (which auto-derefs both sides). The non-if-condition forms
    // (`bool r = a == b;`, `print(... a == b ...)`) take the
    // general genBinary → genUserDefinedBinaryOp path that emits
    // the operator call; the fast-path skip restores parity.
    bool hasUserOp = isCallOperator(cond.binary.resolvedOp);
    if (hasUserOp) return false;

    TypeInfo::ConstPointer lhsType = getExprType(*cond.binary.left);

    // Only apply direct CMP optimization for primitive types
    // Non-primitives (strings, etc.) use overloaded operators that call functions
    bool isBool = lhsType == types_.builtins().t_bool;
    if (lhsType && (types_.isIntegral(lhsType) || types_.isFloatingPoint(lhsType) || lhsType->isPointer() || isBool)) {
        genPrimitiveCondBranch(cond, lhsType, lexeme, target, branchWhenTrue);
        return true;
    }
    return false;
}

// Short-circuit && / || / ! decomposition in branch-context. Without
// this, `if (a && b)` materializes a boolean phi-of-constants {0, 1}
// from a value-context && lowering, then tests it -- spending several
// extra movs + phi-destruction copies + a redundant `test/jcc` per
// short-circuit. Branch-context lowering emits direct Jccs and short-
// circuits, exactly as clang/gcc do.
//
// Returns true if it handled the node; false to fall through to the
// primitive / general path.
bool IRGen::tryGenLogicalCondBranch(const Node& cond, BasicBlock* target,
                                    bool branchWhenTrue) {
    // Compile-time-constant conditions collapse to either nothing or an
    // unconditional jmp. Covers `while (true)`, `while (false)`, `if (1)`,
    // `if (false)` etc. Without this, the general path materialises the
    // literal as `mov rN, 0/1 ; cmp rN, 0 ; jcc` -- 3 dead instructions
    // per check site, plus the rotated-loop GUARD's stale `test + je` --
    // exactly the artifact in the hmap kernel's `while (true) { ... }`
    // inner loop where the rotated guard emits a `test r11, r11 ; je`
    // that never branches (r11 is the materialised literal 1).
    if (cond.kind == NodeKind::LITERAL && cond.literal.type) {
        TypeInfo::ConstPointer t = cond.literal.type;
        ISymbol v = cond.literal.value;
        int truthy = -1;  // -1 = unknown, 0 = false, 1 = true
        if (t == types_.builtins().t_bool) {
            truthy = (v == sym::KW_TRUE) ? 1 : 0;
        } else if (types_.isIntegral(t)) {
            // Reuse the same auto-base parse the literal codegen uses. Throws
            // for malformed literals -- those would have failed type-check
            // anyway, so let the exception propagate as a programming-error.
            int64_t iv;
            if (types_.isSigned(t)) {
                iv = std::stoll(v.c_str(), nullptr, 0);
            } else {
                iv = static_cast<int64_t>(std::stoull(v.c_str(), nullptr, 0));
            }
            truthy = (iv != 0) ? 1 : 0;
        }
        if (truthy >= 0) {
            if ((truthy != 0) == branchWhenTrue) {
                emit(Instr::jmp(target));
                addSuccessor(currentBlock_, target);
            }
            return true;
        }
    }
    // !X : invert branch sense, recurse on the operand.
    //
    // THE BUILT-IN LOGICAL NOT ONLY. Postfix `x!` builds the same UNARY node with the same
    // lexeme and means error propagation, and a prefix `!` may resolve to a user-defined
    // operator; inverting the branch on the operand is right for neither.
    if (cond.kind == NodeKind::UNARY && cond.unary.lexeme == sym::OP_NOT &&
        cond.unary.operand && !cond.unary.postfix && cond.unary.resolvedOp == nullptr) {
        genCondBranch(*cond.unary.operand, target, !branchWhenTrue);
        return true;
    }
    if (cond.kind != NodeKind::BINARY) return false;
    const ISymbol lex = cond.binary.lexeme;
    if (lex != sym::OP_AND && lex != sym::OP_OR) return false;
    if (!cond.binary.left || !cond.binary.right) return false;

    const bool isAnd = (lex == sym::OP_AND);

    // Four (op, sense) cases collapse to two symmetric patterns :
    //   isAnd == branchWhenTrue  -> need a short-circuit join block
    //   isAnd != branchWhenTrue  -> two independent Jccs to the same target
    if (isAnd != branchWhenTrue) {
        // (&&, false) "branch if !(a && b)" :  branch on !a OR !b
        // (||,  true) "branch if  (a || b)" :  branch on  a OR  b
        // Two cond-branches to the same target ; fall through means
        // neither fired (i.e. the test failed, caller continues).
        //
        // A fresh basic block is inserted between the two cond-branches
        // so each Jcc-to-`target` sits in its own single-exit block.
        // Without this, both Jccs share one pred block, and a vreg
        // defined between them (e.g. by the RHS's own operand eval)
        // would be picked as the "last def in pred" phi source for
        // `target`, even for the earlier Jcc's edge -- on which the
        // def hasn't executed. Classical SSA def-dominates-use is
        // block-granularity only when every block has a single exit
        // to each successor ; the split enforces that invariant.
        // Both operands branch to `target` in the caller's sense.
        genCondBranch(*cond.binary.left, target, branchWhenTrue);
        addSuccessor(currentBlock_, target);
        BasicBlock* rhs = createBlock(isAnd ? ISYM("and.rhs") : ISYM("or.rhs"));
        emit(Instr::jmp(rhs));
        addSuccessor(currentBlock_, rhs);
        setCurrentBlock(rhs);
        // The right side runs on one path only, so what it leaves pending dies on ITS two
        // exits, where it is defined; a drop past the join read it on the path that skipped it.
        emitConditionExits([&](BasicBlock* t) { genCondBranch(*cond.binary.right, t, branchWhenTrue); },
                           target, cond.binary.right.get(), -1);
        return true;
    }

    // (&&,  true) "branch if  (a && b)" : a false short-circuits to a join
    //                                     (fall-through), b decides target.
    // (||, false) "branch if !(a || b)" : a true short-circuits to a join,
    //                                     b decides target.
    BasicBlock* join = createBlock(isAnd ? ISYM("and.scjoin") : ISYM("or.scjoin"));
    // The RHS gets its OWN block, for exactly the reason the sibling arm above
    // documents: each conditional exit must be the sole exit of its block.
    //
    // Without the split one block would hold `Jcc -> join`, the RHS's operand
    // evaluation, `Jcc -> target` and `jmp -> join`, with vregs defined BETWEEN
    // the exits. Block-granularity dominance then lies: the block "dominates"
    // join while the defs after the first Jcc never execute on that edge, so
    // CSE / SimplifyCfg can hand the join a register the skipping edge never
    // set. Every dominance-based pass relies on the single-exit invariant that
    // reference/appendix-cfg.tex states.
    // Here isAnd == branchWhenTrue.
    //   &&: a false -> join (the caller's fall-through); a true -> b; b true -> target
    //   ||: a true  -> join (the caller's fall-through); a false -> b; b false -> target
    // So `a` short-circuits to the join in the opposite sense, and `b` decides in the
    // caller's.
    genCondBranch(*cond.binary.left, join, !branchWhenTrue);
    addSuccessor(currentBlock_, join);
    BasicBlock* rhs = createBlock(isAnd ? ISYM("and.scrhs") : ISYM("or.scrhs"));
    emit(Instr::jmp(rhs));
    addSuccessor(currentBlock_, rhs);
    setCurrentBlock(rhs);
    // As in the arm above: the right side's pending temporaries die on its own two exits.
    emitConditionExits([&](BasicBlock* t) { genCondBranch(*cond.binary.right, t, branchWhenTrue); },
                       target, cond.binary.right.get(), -1);
    emit(Instr::jmp(join));
    addSuccessor(currentBlock_, join);
    setCurrentBlock(join);
    return true;
}

void IRGen::genCondBranch(const Node& cond, BasicBlock* target, bool branchWhenTrue) {
    if (tryGenLogicalCondBranch(cond, target, branchWhenTrue)) {
        return;
    }
    if (tryGenPrimitiveCondBranch(cond, target, branchWhenTrue)) {
        return;
    }

    // General case: generate condition as expression, test result with flags
    VReg condReg = genExpr(cond, nullptr, NO_REG);

    // Auto-deref: if condition is bool*, load the bool value from the pointer
    TypeInfo::ConstPointer condType = getExprType(cond);
    if (condType && condType->isPointer() && condType->base == types_.builtins().t_bool) {
        // The load is the pointee's width, so the vreg is too.
        VReg derefReg = allocGprFor(condType->base);
        emitLoad(derefReg, condReg, 0, 1, false);
        freeGpr(condReg);
        condReg = derefReg;
    }

    emit(Instr::cmp_ri(condReg, 0));
    freeGpr(condReg);
    // jump if TRUE (nonzero) / FALSE (zero)
    emit(branchWhenTrue ? Instr::jne(target) : Instr::je(target));
}

void IRGen::genPrimitiveCondBranch(const Node& cond, TypeInfo::ConstPointer lhsType,
                                     ISymbol lexeme, BasicBlock* target,
                                     bool branchWhenTrue) {
    // Determine the comparison type with auto-dereference
    // If one operand is a pointer and the other is a value, use the value type
    TypeInfo::ConstPointer rhsType = getExprType(*cond.binary.right);

    // Auto-dereference so a pointer operand (including a `const T*` container
    // binder) is compared as its value type, signed-correct, not as a raw
    // unsigned pointer address. The three-way decision lives in
    // TypeRegistry::reconcileDeref; @-suffix operators (==@ etc.) compare
    // addresses, so they must NOT deref two pointers.
    bool isPointerOp = (lexeme == sym::OP_EQ_AT || lexeme == sym::OP_NE_AT ||
                        lexeme == sym::OP_LT_AT || lexeme == sym::OP_LE_AT ||
                        lexeme == sym::OP_GT_AT || lexeme == sym::OP_GE_AT);
    TypeRegistry::DerefPair dp = types_.reconcileDeref(lhsType, rhsType, isPointerOp);
    TypeInfo::ConstPointer comparisonType = dp.derefRight ? dp.right : dp.left;

    // Mixed integer/floating-point operands : route through the FP path
    // (matches the typechecker's promoteArithmeticTypes rule -- FP wins
    // over integer). Without this, `int < double` would pick `int` as
    // comparisonType and emit an integer CMP, silently miscompiling.
    // genBinary has its own either-FP check, but tryGenLogicalCondBranch
    // routes `!(int < double)` and && / || decomposition shapes directly
    // here. The pointer auto-deref block above already strips one level off
    // comparisonType ; rhsType may still be a pointer but only when
    // BOTH sides are pointers (handled there), so promoteFp gets the
    // value types here.
    if (auto fp = types_.promoteFp(comparisonType, rhsType)) {
        comparisonType = fp;
    }
    // Two integers compare at their promoted type (intCompareType), each side widened to it.
    int64_t rhsImm = 0;
    const bool rhsIsImm = tryGetImmediate(*cond.binary.right, rhsImm);
    const bool intCompare = !isPointerOp && types_.isIntegral(dp.left) && types_.isIntegral(dp.right);
    if (intCompare)
        comparisonType = rhsIsImm ? intCompareTypeImm(dp.left, dp.right, rhsImm) : intCompareType(dp.left, dp.right);

    if (types_.isFloatingPoint(comparisonType)) {
        // Floating-point comparison - generate both operands. `f < 1.5`, f a float, in
        // single precision (floatCompareLiteral).
        const TypeInfo::ConstPointer tFloat = types_.builtins().t_float;
        int64_t fbits;
        VReg lhs = NO_REG, rhs = NO_REG;
        if (isFloatType(dp.left) && floatCompareLiteral(*cond.binary.right, lexeme, false, fbits)) {
            comparisonType = tFloat;
            lhs = genExpr(*cond.binary.left, tFloat, NO_REG);
            rhs = emitFpConstBits(tFloat, fbits);
        } else if (isFloatType(dp.right) && floatCompareLiteral(*cond.binary.left, lexeme, true, fbits)) {
            comparisonType = tFloat;
            lhs = emitFpConstBits(tFloat, fbits);
            rhs = genExpr(*cond.binary.right, tFloat, NO_REG);
        } else {
            lhs = genExpr(*cond.binary.left, comparisonType, NO_REG);
            rhs = genExpr(*cond.binary.right, comparisonType, NO_REG);
        }

        // STRUCTURAL, not pointer identity. `double` and `f64` are separately
        // created interned types (type_registry.cpp), so `== t_double` is false
        // for an f64 value -- and every intrinsic returning floating point is
        // registered as t_f64 (timer_elapsed_us, etc). An identity test would
        // emit UCOMISS for a 64-bit compare, reading the low 32 bits of each
        // operand as a float.
        bool isDouble = isDoubleType(comparisonType);
        const Op holds = emitFpCompare(lhs, rhs, isDouble, lexeme);
        freeXmm(lhs);
        freeXmm(rhs);

        // branchWhenTrue=false -> jump to target when the condition is FALSE (the
        // inverse Jcc); branchWhenTrue=true -> jump when TRUE (the rotated-loop back
        // edge). emitFpCompare's conditions are a / ae / ne, so their inverses (be / b
        // / e) are exactly "does not hold", NaN included.
        switch (holds) {
            case Op::X86_JA:  emit(branchWhenTrue ? Instr::ja(target)  : Instr::jbe(target)); break;
            case Op::X86_JAE: emit(branchWhenTrue ? Instr::jae(target) : Instr::jb(target));  break;
            case Op::X86_JNE: emit(branchWhenTrue ? Instr::jne(target) : Instr::je(target));  break;
            default: throw std::logic_error("genCondBranch: emitFpCompare returned an unexpected condition");
        }
    } else {
        // Integer/pointer comparison: an immediate right-hand side (rhsIsImm, above) folds in.
        // Two integers: each side at its own type, then widened once to the compare's.
        VReg lhs = genExpr(*cond.binary.left, intCompare ? dp.left : comparisonType, NO_REG);
        if (intCompare) lhs = widenToCompare(lhs, dp.left, comparisonType);

        Instruction cmp;
        if (rhsIsImm && types_.isIntegral(comparisonType)) {
            cmp = Instr::cmp_ri(lhs, rhsImm);
        } else {
            VReg rhs = genExpr(*cond.binary.right, intCompare ? dp.right : comparisonType, NO_REG);
            if (intCompare) rhs = widenToCompare(rhs, dp.right, comparisonType);
            cmp = Instr::cmp_rr(lhs, rhs);
            freeGpr(rhs);
        }
        // Tag the cmp with operand width so the JIT emits the matching
        // sized form (cmp eax, ebx vs cmp rax, rbx). Without this, narrow
        // signed values in zero-extended slots compare incorrectly at 64
        // bits — e.g. i32(-5) reads as 4294967291 > 0.
        applySizedTrunc(cmp, comparisonType);
        emit(cmp);
        freeGpr(lhs);

        bool isSigned = isSignedType(comparisonType);
        const char* op = lexeme.c_str();
        bool isUnsigned = lexeme.size() > 1 && op[lexeme.size() - 1] == '@';
        bool sgn = isSigned && !isUnsigned;

        // branchWhenTrue=false → inverted Jcc (jump to target if condition is
        // FALSE); branchWhenTrue=true → direct Jcc (jump if TRUE), used by the
        // rotated-loop back-edge. The two are exact opposites.
        if (branchWhenTrue) {
            if (lexeme == sym::OP_EQ || lexeme == sym::OP_EQ_AT) {
                emit(Instr::je(target));
            } else if (lexeme == sym::OP_NE || lexeme == sym::OP_NE_AT) {
                emit(Instr::jne(target));
            } else if (lexeme == sym::OP_LT || lexeme == sym::OP_LT_AT) {
                emit(sgn ? Instr::jl(target) : Instr::jb(target));
            } else if (lexeme == sym::OP_LE || lexeme == sym::OP_LE_AT) {
                emit(sgn ? Instr::jle(target) : Instr::jbe(target));
            } else if (lexeme == sym::OP_GT || lexeme == sym::OP_GT_AT) {
                emit(sgn ? Instr::jg(target) : Instr::ja(target));
            } else if (lexeme == sym::OP_GE || lexeme == sym::OP_GE_AT) {
                emit(sgn ? Instr::jge(target) : Instr::jae(target));
            }
        } else {
            if (lexeme == sym::OP_EQ || lexeme == sym::OP_EQ_AT) {
                emit(Instr::jne(target));
            } else if (lexeme == sym::OP_NE || lexeme == sym::OP_NE_AT) {
                emit(Instr::je(target));
            } else if (lexeme == sym::OP_LT || lexeme == sym::OP_LT_AT) {
                emit(sgn ? Instr::jge(target) : Instr::jae(target));
            } else if (lexeme == sym::OP_LE || lexeme == sym::OP_LE_AT) {
                emit(sgn ? Instr::jg(target) : Instr::ja(target));
            } else if (lexeme == sym::OP_GT || lexeme == sym::OP_GT_AT) {
                emit(sgn ? Instr::jle(target) : Instr::jbe(target));
            } else if (lexeme == sym::OP_GE || lexeme == sym::OP_GE_AT) {
                emit(sgn ? Instr::jl(target) : Instr::jb(target));
            }
        }
    }
}

// ============================================================================
// Frame Prologue/Epilogue
// ============================================================================

// genFrameEnter/genFrameExit ALWAYS emit the framed (RBP) prologue/epilogue.
// Frame-pointer omission is NOT decided here: the SAME function's prologue is
// emitted exactly once (by whichever IRGen materializes it), but the decision is
// the pipeline RUN's to make, and pinning it here would make a second opt level
// in one process a miscompile rather than a config change. The authoritative,
// per-pipeline-run decision is autoSelectFrameless (pipeline.cpp), which reads
// THIS run's config.omitFp and strips the framed prologue/epilogue to frameless
// when wanted. That strip only ever converts framed->frameless, so a framed
// prologue is always safe; a frameless prologue paired with a framed-addressing
// body (the reverse) is the crash we must never emit -- and can't, since we
// never emit frameless here.

void IRGen::genFrameEnter() {
    // Canonical MSVC frame-pointer prologue:
    //   PUSH RBP                 ; save caller's frame pointer
    //   SUB RSP, stackSize       ; allocate space for locals
    //   LEA RBP, [RSP + stackSize] ; establish frame pointer (post-sub)
    //
    // We emit each of these as explicit low-level IR ops so JIT and
    // interpreter execute them through their normal SUB_RI / LEA_R
    // handlers — no special-cased ALLOC_LOCALS logic in either backend.
    // ALLOC_LOCALS itself stays as a runtime no-op marker: existing
    // passes (peephole, reg-alloc, cc-lowering) anchor on it to find
    // the prologue/body boundary.
    //
    // imm/disp are placeholders patched by patchAllocLocals() once the
    // final stackSize is known. When stackSize ends up 0, the SUB is
    // replaced with NOP and the LEA degenerates to `lea rbp, [rsp+0]`
    // (i.e. mov rbp, rsp).
    MACRO_LOG("genFrameEnter fn='%s' optLevel=%d gen=%p (always framed)",
              currentFunc_ ? currentFunc_->name.c_str() : "?",
              (int)optLevel_, (void*)this);
    // Always framed here -- autoSelectFrameless strips to frameless per pipeline
    // run (see the header comment on this function group).
    emit(Instr::push_r(physGpr(x64::RBP)));
    emit(Instr::sub_ri(physGpr(x64::RSP), physGpr(x64::RSP), 0));
    emit(Instr::lea_r(physGpr(x64::RBP), physGpr(x64::RSP), 0));
    emit(Instr::alloc_locals(0));
}

void IRGen::finishFunctionBody(Function* func) {
    func->outgoingArgsCount = maxOutgoingArgs_;
    patchAllocLocals(func);
}

void IRGen::patchAllocLocals(Function* func) {
    // Patch the prologue's SUB_RI RSP imm and LEA_R RBP, [RSP+disp] disp
    // with a PLACEHOLDER size — just the locals area, aligned to 8.
    //
    // Shadow space + outgoing-args + alignment are NOT added here. They
    // get added AFTER reg-alloc, by reg-alloc's end-of-run finalization.
    // The reason: reg-alloc places callee-saved/spill slots in the frame
    // starting at offset `func->stackSize` (interpreted as the "end of
    // locals"). If we already added shadow here, those slots would land
    // INSIDE the shadow region and get clobbered when callees write to
    // their caller-provided shadow space.
    //
    // The correct layout (highest addr / closest to RBP first) is:
    //   locals → callee-save/spill slots → outgoing-args → shadow
    // and reg-alloc only knows where to put the slots if `stackSize`
    // points to the end of locals when it starts.
    if (!func || !func->entryBlock) return;

    size_t totalStackSize = alignToN(func->stackSize, 8);
    func->stackSize = totalStackSize;

    // Always patch SUB_RI imm — never replace with NOP here even when
    // totalStackSize == 0. Reg-alloc may bump stackSize for spill slots after
    // we run, and its re-patch needs to find the SUB_RI op still in place. (A
    // `sub rsp, 0` is harmless at runtime and costs 4 bytes of JIT output for
    // genuinely-empty frames; we can optimize that later in the emitter.)
    FrameLayout::patchPrologue(*func, static_cast<int64_t>(totalStackSize),
                               static_cast<int32_t>(totalStackSize), true);
}

CallableInfo* IRGen::callableForFunction(ISymbol name, TypeInfo::Signature sig, ISymbol module) {
    // Already registered (e.g. by trySpecializeGeneric), or registered now.
    if (CallableInfo* existing = callables_.get(name, module)) return existing;
    return callables_.registerMangledFunction(name, std::move(sig), module);
}

void IRGen::bindFunctionCallable(Function* func, TypeInfo::Signature sig, ISymbol module) {
    types_.closeNullarySignature(sig);
    CallableInfo* callable = callableForFunction(func->name, std::move(sig), module);
    if (needsBody(callable)) {
        linkCiFunction(callable, func);
        func->funcId = callable->funcId;
        func->module = callable->module;
    }
    func->bindCallable(callable);
}

Function* IRGen::finalizeFunction(std::unique_ptr<Function> func, ISymbol module) {
    PROFILE("IRGen::finalizeFunction");

    // Reap the dead landing pads left after inlined returns. An inline.dead block
    // is a return landing pad; it is reachable ONLY if something jumps into it
    // (which populates predecessors), and it is never a fall-through target (its
    // predecessor always ends in `jmp <inline-exit>`). So empty predecessors ==>
    // unreachable, whatever its content (SCOPE_END + a spurious jmp). Removing it
    // here keeps the dead block out of the whole SSA pipeline + regalloc, instead
    // of riding all the way to the machine-level removeUnreachable (which would
    // reap it anyway -- so codegen is identical). Scrub the pad from its
    // successors' predecessor lists, then erase. Gated by kReapInlineDead
    // (default ON).
    {
        auto& blks = func->blocks;
        if (cfgDebugActive()) {
            for (auto& b : blks) {
                if (b->label == ISYM("inline.dead")) {
                    CFG_DEBUG_PRINT("INLDEAD", "finalize '%s': inline.dead instrs=%zu preds=%zu succs=%zu isCurrent=%d\n",
                        func->name.c_str(), b->instructions.size(),
                        b->predecessors.size(), b->successors.size(),
                        (int)(b.get() == currentBlock_));
                }
            }
        }
        static const bool reapInlineDead = kReapInlineDead.asBool();
        auto isDeadPad = [&](BasicBlock* b) {
            return reapInlineDead &&
                   b->label == ISYM("inline.dead") &&
                   b->predecessors.empty() && b != currentBlock_;
        };
        if (cfgDebugActive())
            for (auto& b : blks)
                if (isDeadPad(b.get()))
                    for (const Instruction& in : b->instructions)
                        CFG_DEBUG_PRINT("INLDEAD", "  reap-candidate '%s' instr: %s\n",
                            func->name.c_str(), renderInstr(in).c_str());
        for (auto& b : blks)
            if (isDeadPad(b.get()))
                for (BasicBlock* s : b->successors) {
                    auto& sp = s->predecessors;
                    sp.erase(std::remove(sp.begin(), sp.end(), b.get()), sp.end());
                }
        blks.erase(std::remove_if(blks.begin(), blks.end(),
            [&](const std::unique_ptr<BasicBlock>& b) { return isDeadPad(b.get()); }),
            blks.end());
    }

    checkNoFallOffEnd(*func);

    func->homeSource = homeSource_;
    finishFunctionBody(func.get());
    Function* rawPtr = func.get();
    if (kDropDebug) {
        fprintf(stderr, "  finalizeFunc addFunc[%zu]: '%s' func=%p\n",
                ir_->functions.size(), rawPtr->name.c_str(), (void*)rawPtr);
    }
    ir_->functions.push_back(std::move(func));

    // Ensure every Function has a callable and funcId.
    // Functions that weren't pre-registered (lambdas, closures, generators)
    // get a callable registered here so they have a funcId for FUNC_ADDR.
    CALLABLES_LOG("finalizeFunction '" << rawPtr->name.c_str() << "' module='"
                  << (module.empty() ? "(none)" : module.c_str())
                  << "' preCallable=" << (const void*)rawPtr->callable
                  << " existingCi=" << (const void*)callables_.get(rawPtr->name, module));
    if (!rawPtr->callable && !rawPtr->name.empty()) {
        TypeInfo::Signature sig;
        sig.push_back(rawPtr->returnType);
        for (const auto& [pname, ptype] : rawPtr->params) sig.push_back(ptype);
        bindFunctionCallable(rawPtr, std::move(sig), module);
    }
    // A body no check saw -- a lambda, closure or coroutine literal lifted here, a thunk, glue,
    // an init function -- has no inferred borrow facts: its result may point into any of its
    // arguments, and it stores none. Such a function is called by generated code or through a
    // function value, never by name from a checked body, so no check reads these. A body that
    // was checked after its pass is recorded with the registry and keeps its own.
    if (CallableInfo* ci = rawPtr->callable;
        ci && !ci->borrowFacts.known && !callables_.hasRecordedBorrowBody(ci))
        ci->borrowFacts = borrowFactsHoldingParams(rawPtr->params.size());
    // PHORM_VERIFY: the borrow check's frame for each temporary against the scope that drops it.
    if (borrowFrameAuditEnabled() && rawPtr->callable) {
        std::vector<BorrowTempFrame> emitted;
        size_t unopened = 0;   // a scope opened with no node being generated (glue)
        for (const auto& [maker, scopeId] : frameAudit_.temps) {
            if (!maker) continue;   // made outside any expression: nothing the check names
            auto opener = frameAudit_.openers.find(scopeId);
            if (opener == frameAudit_.openers.end()) { ++unopened; continue; }
            emitted.push_back({maker->getLocation(), opener->second->getLocation(), nodeKindName(maker->kind),
                               nodeKindName(opener->second->kind), false});
        }
        for (const auto& [maker, frame] : frameAudit_.dropped)
            emitted.push_back({maker->getLocation(), frame->getLocation(), nodeKindName(maker->kind),
                               nodeKindName(frame->kind), false});
        for (const Node* maker : frameAudit_.earlyUnaddressed)
            emitted.push_back({maker->getLocation(), SourceLocation{}, nodeKindName(maker->kind),
                               "inline expansion", false, true});
        auditBorrowTempFrames(rawPtr->callable, rawPtr->name.c_str(), emitted, unopened);
    }
    frameAudit_ = {};
    if (const CallableInfo* ci = rawPtr->callable; ci && ci->instantiation)
        rawPtr->inlineVerdict = ci->isInline      ? Function::InlineVerdict::Inline
                              : ci->inlineHotOnly ? Function::InlineVerdict::HotOnly
                                                  : Function::InlineVerdict::None;

    return rawPtr;
}

// See the declaration. The walk follows the jumps a block actually executes, not its
// successor list, which over-approximates twice: a `return` inside an `if` is followed in
// the same block by the if's own `jmp if.end`, and a loop records an exit edge even when
// its condition is a literal `true` that emitted no exit jump.
void IRGen::checkNoFallOffEnd(const Function& func) {
    if (func.blocks.empty()) return;
    const BasicBlock* entry = func.entryOrFirst();
    FlatMap<const BasicBlock*, const BasicBlock*> reachedFrom{{entry, nullptr}};
    std::vector<const BasicBlock*> work{entry};
    auto reach = [&](const BasicBlock* from, const BasicBlock* to) {
        if (to && reachedFrom.emplace(to, from).second) work.push_back(to);
    };
    while (!work.empty()) {
        const BasicBlock* b = work.back();
        work.pop_back();
        bool ended = false;         // an exit or an unconditional jump: nothing falls through
        for (const Instruction& in : b->instructions) {
            if (in.op == OpRegistry::CALL && in.callTarget && in.callTarget->noReturn) {
                ended = true;
                break;
            }
            if (isCondJumpOp(in.op)) { reach(b, in.targetBlock); continue; }
            if (endsBlockUnconditionally(in.op)) {
                if (in.op == Op::X86_JMP || in.op == OpRegistry::SWITCH_BR) {
                    reach(b, in.targetBlock);
                    for (const auto& c : in.switchCases) reach(b, c.target);
                }
                ended = true;
                break;
            }
        }
        if (ended) continue;
        if (b->successors.empty()) {
            std::string path;
            for (const BasicBlock* p = b; p; p = reachedFrom[p])
                path = std::string(p->label.c_str()) + (path.empty() ? "" : " -> ") + path;
            // The function as the walk saw it. Labels repeat across inline expansions, so
            // each block is named by address too, with the successors it recorded.
            std::string ir;
            for (const auto& blk : func.blocks) {
                char head[96];
                std::snprintf(head, sizeof(head), "  %s @%p%s ->", blk->label.c_str(),
                              static_cast<const void*>(blk.get()), blk.get() == b ? " (FALLS OFF)" : "");
                ir += head;
                for (const BasicBlock* s : blk->successors) {
                    char succ[48];
                    std::snprintf(succ, sizeof(succ), " @%p", static_cast<const void*>(s));
                    ir += succ;
                }
                ir += "\n";
                for (const Instruction& in : blk->instructions) ir += "      " + renderInstr(in) + "\n";
            }
            throw std::runtime_error("IRGen: function '" + std::string(func.name.c_str()) +
                                     "' runs off the end of block '" +
                                     std::string(b->label.c_str()) + "', reached by " + path +
                                     "\n" + ir);
        }
        for (const BasicBlock* s : b->successors) reach(b, s);
    }
}

void IRGen::genFrameExit(VReg retValue, bool isXmm) {
    // Emit x86-64 standard epilogue + return:
    //   COPY RAX, retValue   ; move return value to RAX (before callee-saved pops!)
    //   <callee-saved pops>  ; inserted by RegAlloc before MOV RSP, RBP
    //   MOV RSP, RBP         ; deallocate locals
    //   POP RBP              ; restore caller's frame pointer
    //   X86_RET              ; return
    //
    // The COPY must happen before callee-saved pops because retValue might be
    // in a callee-saved register that would be clobbered by the pop.

    // SysV aggregate of 9..16 bytes: the value lives in a local slot and
    // `retValue` is its ADDRESS, so load each eightbyte into its return
    // register instead of returning the pointer.
    //
    // Here rather than in CCLowering::lowerReturn because IRGen emits a
    // function's return sequence itself -- the COPY below and the epilogue that
    // follows. lowerReturn never sees these at all.
    //
    // The eightbyte's class picks the register FILE, and its index within that
    // file is how many eightbytes of the same class preceded it, NOT its own
    // index: a {SSE,INTEGER} pair is XMM0 + RAX, not XMM1 + RAX. A trailing
    // partial one (a 12-byte Vector3) occupies its entire register, with the bytes
    // past the object undefined; the load reads only the object's (loadEightbyte).
    if (retValue != NO_REG && currentFunc_ &&
        currentFunc_->aggRetSlotVReg != NO_REG &&
        sysv::returnsInRegisterPair(types_, currentFunc_->returnType)) {
        sysv::RetSlot slots[2];
        const int n = sysv::returnRegisters(types_, currentFunc_->returnType, slots);

        // Load into VIRTUAL registers first, then copy those into the return
        // registers -- never load straight into RAX/RDX here.
        //
        // `retValue` is the base address of the slot, and it is still needed by
        // the SECOND load. Writing physical registers mid-function does not
        // tell the allocator that the base interferes with them, so it may put
        // the base in RAX, and `mov rax, [rax+0]` destroys the address before
        // `mov rdx, [rax+8]`. Staging through vregs makes the interference
        // ordinary, as the scalar return below does.
        VReg staged[2];
        for (int i = 0; i < n; ++i) {
            // FP LOAD OPCODE for an SSE eightbyte, not load_rm plus a flag --
            // the twin of the store in emitAggregateReturnStoreTo. Register
            // class comes from the opshape, so an integer load carrying an XMM
            // virtual in rd has that virtual allocated as a GPR.
            staged[i] = loadEightbyte(currentFunc_->returnType, retValue, slots[i].offset, slots[i].isSse);
        }
        for (int i = 0; i < n; ++i)
            emit(Instr::copy(slots[i].isSse ? physVec(slots[i].reg) : physGpr(slots[i].reg),
                             staged[i]));
        emit(Instr::mov_rr(physGpr(x64::RSP), physGpr(x64::RBP)));
        emit(Instr::pop_r(physGpr(x64::RBP)));
        emit(Instr::ret());
        return;
    }

    // Vector2-shaped return: the value is a GPR here, but SysV returns it in
    // XMM0. One bitcast, then the ordinary FP return path.
    if (nativeCallAbi_ && retValue != NO_REG && !isXmm && currentFunc_ &&
        sysv::inXmmAsWholeValue(types_, currentFunc_->returnType)) {
        VReg x = allocXmmChunk(8);   // the aggregate's 8 bytes as a bit pattern
        emit(Instr::movq_xr(x, retValue));
        retValue = x;
        isXmm = true;
    }

    // Copy return value to RAX/XMM0 (if any) - must be before callee-saved pops
    if (retValue != NO_REG) {
        emit(Instr::copy(isXmm ? physVec(x64::XMM_RET_REG) : physGpr(x64::RAX), retValue));

        // Narrow integer slots hold only their low N bits (high bits zero —
        // the natural form produced by sized x86 arith). The caller reads
        // RAX as a 64-bit value, so sign-extend signed narrow returns and
        // zero-extend unsigned narrow returns. Mirror of the caller-side
        // emitCallReturnExtension after every CALL.
        //
        // `narrow-ret-canon`, DEFAULT OFF. The interpreter canonicalizes at its
        // call boundaries instead, all five of them -- callJitCode, the INTRINSIC
        // arm, the actor I/O intercept, the interpreted-callee RET in doReturn,
        // and the host return in callFunctionRegisterArgs. A native caller does
        // not need it: it reads the return narrowly per the ABI.
        //
        // It costs more than the one instruction it looks like: an IN-PLACE
        // `MOVX rd, rd` blocks the allocator from coalescing the return value
        // into RAX (`add ecx, eax ; movx rax, ecx` where gcc ends
        // `addl %ecx, %eax`). On a loop carrying its recurrence through a call
        // that measured ~5%.
        static const bool retCanon = kNarrowRetCanon.asBool();
        if (retCanon && !isXmm && currentFunc_ && currentFunc_->returnType) {
            emitCallReturnExtension(physGpr(x64::RAX), currentFunc_->returnType);
        }
    }

    // Always framed here -- autoSelectFrameless rewrites this MOV RSP,RBP / POP
    // RBP teardown to the frameless ADD RSP,N_f form per pipeline run (see the
    // header comment on genFrameEnter).
    // MOV RSP, RBP (deallocate locals - skips to frame pointer)
    // Note: RegAlloc inserts callee-saved pops BEFORE this instruction
    emit(Instr::mov_rr(physGpr(x64::RSP), physGpr(x64::RBP)));

    // POP RBP (restore caller's frame pointer)
    emit(Instr::pop_r(physGpr(x64::RBP)));

    // X86_RET (return value already in RAX/XMM0)
    emit(Instr::ret());
}

// ============================================================================
// genAsmBlock -- IRGen for the `#asm` directive.
// ============================================================================
//
// Lowers the parsed ASM_BLOCK AST to a single virtual `Op::ASM_BLOCK` IR
// instruction whose `asmBlockPayloadIdx` points into the host Function's
// `asmBlockPayloads` side table. The payload carries (a) per-constraint
// {vreg, named-phys, class} tuples the marshal MOVs are built from,
// (b) the input / output / clobber bit-masks regalloc + verifier use to
// model the block as an opaque clobber site, and (c) the inner-instruction
// list the emitter walks through `emit_instr`.
//
//   - For each `in(reg, expr)` : eval expr -> input vreg ; record
//     (vreg, named-phys, class) for the `MOV named-phys, coloured(vreg)`
//     before the block.
//   - For each `out(reg, lvalue)` : record the named-phys + the lvalue's
//     storage-vreg for the `MOV coloured(vreg), named-phys` after the block.
//   - For each `clobber(reg)` : just set the bit in the clobber mask.
//
// An out lvalue in memory (e.g. `out(eax, arr[i])`) needs a post-block
// store from the marshal-out scratch vreg into its slot. Collected during
// the constraint scan ; emitted right after the marshal-out COPYs.
struct AsmPendingOutStore {
    VReg scratchVreg;         // the marshal-out destination
    const Node* lvalueExpr;   // INDEX, or an IDENTIFIER with no home vreg
    uint8_t width;            // store width in bytes (per phys reg)
};

void IRGen::genAsmBlock(const Node& stmt) {
    assert(stmt.kind == NodeKind::ASM_BLOCK);
    const auto& data = stmt.asmBlock;

    // The type-checker (`checkAsmBlock`) already rejected `pin` mode +
    // any block whose first operand writes RBP/RSP. We trust that here
    // and lower without re-validating.

    AsmBlockPayload payload;
    payload.isPinMode = (data.mode == AsmMode::PIN);
    const FlatMap<uint32_t, int32_t> localOffsets = allocAsmLocals(data);
    std::vector<AsmPendingOutStore> pendingOutIndexStores;
    lowerAsmConstraints(data, payload, pendingOutIndexStores);

    // Stash the payload on the host Function and emit the single ASM_BLOCK
    // IR instruction referencing it by index.
    int payloadIdx = (int)currentFunc_->asmBlockPayloads.size();
    currentFunc_->asmBlockPayloads.push_back(std::move(payload));

    lowerAsmInstructions(data, localOffsets, payloadIdx);
    // A non-native backend must still see the assembly boundary so it can
    // reject reachable x86 code, even for a single register instruction.
    if (nativeCallAbi_ && tryLiftSingleAsmInstruction(payloadIdx, pendingOutIndexStores)) {
        currentFunc_->asmBlockPayloads.pop_back();   // the payload was this block's alone
        return;
    }
    emitAsmBlockMarshal(payloadIdx, pendingOutIndexStores);
}

// AN `#asm` BLOCK OF ONE PURE REGISTER INSTRUCTION IS THAT INSTRUCTION. `bits.ctz` is
// `TZCNT rax, rcx` with in(rcx, x), out(rax, y): emitted as `TZCNT_RR y, x`, every pass sees an
// ordinary instruction it can copy, fold, hoist and schedule, where an ASM_BLOCK is opaque to all
// of them (no block copier clones one, WideScan reads it as an effect). That is what made the
// SIMD intrinsics' removal cost WideScan its candidate walk: IRGen used to lower `simd_bsf` to
// TZCNT_RR itself; `bits.ctz` reached the passes as an ASM_BLOCK.
//
// The lowering above already writes an instruction's fields in IR's three-address form
// (`ADD rax, rcx` is rd=rax, rs1=rax, rs2=rcx), so each register slot maps by its operand-shape
// role: a Def through the output pins, a Use through the input pins -- `rax` in rd and in rs1
// become the output and the input variable, the three-address meaning. Declined, keeping the
// ASM_BLOCK, unless that substitution is exact: one instruction, pure (asmBlockIsPure: no memory,
// no pin mode), GPR pins only, every output full-width and register-resident and the one the
// instruction defines, every slot a plain Def or Use, and no physical register left among its
// uses or defs afterwards (an implicit operand, MUL's RDX, has no slot to rename).
bool IRGen::tryLiftSingleAsmInstruction(int payloadIdx,
                                        const std::vector<AsmPendingOutStore>& pendingOutIndexStores) {
    const AsmBlockPayload& pl = currentFunc_->asmBlockPayloads[payloadIdx];
    if (payloadIdx + 1 != static_cast<int>(currentFunc_->asmBlockPayloads.size())) return false;
    if (pl.instructions.size() != 1 || !pendingOutIndexStores.empty() || !pl.callees.empty())
        return false;
    if (!pl.inputVregsXMM.empty() || !pl.outputVregsXMM.empty()) return false;
    if (pl.outputVregsGPR.size() != 1) return false;
    if (!InstrAccess::asmBlockIsPure(pl, nullptr)) return false;
    for (uint8_t w : pl.outputWidthGPR)
        if (w != 0 && w < 8) return false;
    const EncoderInstruction& e = pl.instructions[0];
    if (e.mask != NO_REG) return false;

    auto inputOf = [&](VReg r) -> VReg {
        for (size_t k = 0; k < pl.inputPhysGPR.size(); ++k)
            if (r == physGpr(pl.inputPhysGPR[k]))
                return currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.inputVregsGPR[k])});
        return NO_REG;
    };
    const VReg output = currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.outputVregsGPR[0])});
    const VReg outputPin = physGpr(pl.outputPhysGPR[0]);

    Instruction ins(static_cast<const InstrCore&>(e));   // the core: a register op has no memory operand
    const opshape::OperandShape sh = opshape::operandShape(e.op);
    bool defined = false;
    auto lift = [&](const opshape::Slot& sl, VReg& field) -> bool {
        if (sl.role == opshape::Role::None) return field == NO_REG;
        if (sl.cls != opshape::Cls::Gpr || field == NO_REG) return false;
        if (sl.role == opshape::Role::Def) {
            if (field != outputPin) return false;
            field = output;
            defined = true;
            return true;
        }
        if (sl.role != opshape::Role::Use) return false;
        field = inputOf(field);
        return field != NO_REG;
    };
    if (!lift(sh.rd, ins.rd) || !lift(sh.rs1, ins.rs1) || !lift(sh.rs2, ins.rs2) ||
        !lift(sh.rs3, ins.rs3) || !defined)
        return false;
    VRegList uses;
    InstrAccess::getUses(ins, uses);
    for (VReg u : uses)
        if (!x64::isVirtualReg(u)) return false;
    if (InstrAccess::getDef(ins) != output) return false;

    if (kAsmDebug)
        printf("[asm-debug] genAsmBlock fn=%s payloadIdx=%d lifted: %s\n",
               currentFunc_->name.c_str(), payloadIdx, renderInstr(ins).c_str());
    emit(std::move(ins));
    return true;
}

// Stack-local slots (`local <type> name;` at top of block). Reserve
// one frame slot per declared local, sized/aligned per its type. The
// per-block `localOffsets` map is consulted while lowering each MEM
// operand : a `[name]` reference is rewritten to `[rbp + offset]`
// before the encoder ever sees it.
FlatMap<uint32_t, int32_t> IRGen::allocAsmLocals(const AsmBlockData& data) {
    FlatMap<uint32_t, int32_t> localOffsets;
    for (const auto& L : data.locals) {
        int32_t bytes = 0;
        int32_t align = 0;
        const char* ts = L.typeName.c_str();
        if      (std::strcmp(ts, "i64") == 0) { bytes = 8;  align = 8;  }
        else if (std::strcmp(ts, "i32") == 0) { bytes = 4;  align = 4;  }
        else if (std::strcmp(ts, "i16") == 0) { bytes = 2;  align = 2;  }
        else if (std::strcmp(ts, "i8")  == 0) { bytes = 1;  align = 1;  }
        else if (std::strcmp(ts, "m128") == 0){ bytes = 16; align = 16; }
        else if (std::strcmp(ts, "m256") == 0){ bytes = 32; align = 32; }
        else {
            throw std::runtime_error(
                std::string("#asm: unknown local type '") + ts +
                "' -- supported : i8 / i16 / i32 / i64 / m128 / m256");
        }
        int32_t offset = allocStack(bytes, align);
        localOffsets[L.name.index()] = offset;
    }
    return localOffsets;
}

// Build the payload from the constraint list.
void IRGen::lowerAsmConstraints(const AsmBlockData& data, AsmBlockPayload& payload,
                                std::vector<AsmPendingOutStore>& pendingOutIndexStores) {
    for (const auto& c : data.constraints) {
        const VReg reg = asmPhysReg(c.physReg);
        switch (c.kind) {
        case AsmConstraintKind::In: {
            assert(c.valueExpr);
            VReg v = genExpr(*c.valueExpr, /*expectedType=*/nullptr, NO_REG);
            payload.inputs.add(reg);
            if (c.physReg.regClass == AsmRegClass::XMM) {
                payload.inputVregsXMM.push_back(static_cast<int>(v.num()));
                payload.inputPhysXMM.push_back(c.physReg.index);
            } else {
                payload.inputVregsGPR.push_back(static_cast<int>(v.num()));
                payload.inputPhysGPR.push_back(c.physReg.index);
            }
            break;
        }
        case AsmConstraintKind::Out: {
            // Two lvalue shapes are supported :
            //   1. IDENTIFIER : the variable's home vreg is the marshal-
            //      MOV destination. A variable with NO home vreg -- one
            //      living only in a frame slot -- takes the indexed path's
            //      scratch-plus-store shape instead.
            //   2. INDEX (arr[i]) : allocate a scratch vreg for the
            //      marshal-out, then emit a post-block store to arr[i].
            assert(c.valueExpr);
            VReg v;
            if (c.valueExpr->kind == NodeKind::IDENTIFIER) {
                VarInfo* info = lookupVar(c.valueExpr->identifier.name);
                if (!info) {
                    throw std::runtime_error(
                        std::string("#asm: out target '") +
                        c.valueExpr->identifier.name.c_str() +
                        "' is not a local variable");
                }
                // Only a register holding the VALUE is written directly; one holding
                // the value's address (a by-reference parameter) is written through.
                v = (info->home.inRegister() && !info->home.holdsAddress()) ? info->home.reg
                                                                            : NO_REG;
                if (v == NO_REG) {
                    // MEMORY-RESIDENT LOCAL. IRGen is free to give a local a frame
                    // slot and no vreg, and whether it does depends on the
                    // surrounding function -- AUTO-INLINING can drop an `#asm` body
                    // into a caller where the target ends up in memory, and marshalling
                    // into vreg NO_REG would write nowhere, silently.
                    //
                    // This is the INDEX case's shape: the destination is memory, not a
                    // register, and `genLValueAddr` handles an IDENTIFIER as readily
                    // as an INDEX.
                    if (c.physReg.regClass == AsmRegClass::XMM) {
                        throw std::runtime_error(
                            std::string("#asm: out(xmm, ") +
                            c.valueExpr->identifier.name.c_str() +
                            ") where the target has no register is not yet "
                            "supported ; needs the MOVSS/MOVSD_MR store path");
                    }
                    v = allocGprWidth(c.physReg.width, /*isSigned=*/false);
                    pendingOutIndexStores.push_back({
                        v, c.valueExpr.get(), c.physReg.width});
                }
            } else if (c.valueExpr->kind == NodeKind::INDEX) {
                // GPR only ; XMM indexed-lvalue outputs need the
                // MOVSS/MOVSD_MR store path.
                if (c.physReg.regClass == AsmRegClass::XMM) {
                    throw std::runtime_error(
                        "#asm: out(xmm, arr[i]) not yet supported ; use a "
                        "temporary identifier out and store yourself");
                }
                // No Phorm type here: the scratch receives the marshal-out MOV
                // from a PHYSICAL register named in the constraint, and the
                // post-block store to arr[i] uses the same byte count. The
                // constraint's width IS the natural width.
                v = allocGprWidth(c.physReg.width, /*isSigned=*/false);
                pendingOutIndexStores.push_back({
                    v, c.valueExpr.get(), c.physReg.width});
            } else {
                throw std::runtime_error(
                    "#asm: out(reg, ...) currently supports plain "
                    "identifier or indexed-array lvalues only");
            }
            payload.outputs.add(reg);
            if (c.physReg.regClass == AsmRegClass::XMM) {
                payload.outputVregsXMM.push_back(static_cast<int>(v.num()));
                payload.outputPhysXMM.push_back(c.physReg.index);
            } else {
                payload.outputVregsGPR.push_back(static_cast<int>(v.num()));
                payload.outputPhysGPR.push_back(c.physReg.index);
                // Keep the constraint's declared width. The marshal-out move must read exactly the
                // named subregister, never its 64-bit parent -- see outputWidthGPR in ir_core.h.
                payload.outputWidthGPR.push_back(c.physReg.width);
            }
            break;
        }
        case AsmConstraintKind::Clobber: {
            // RFLAGS is encoded as a sentinel constraint : kind=Clobber,
            // regClass=GPR, width=0 (real GPR/XMM constraints have
            // width >= 1). The type-checker synthesizes this when an
            // inner instruction's row has opcode_flag_defs != 0.
            if (c.physReg.width == 0) {
                payload.clobberFlags = true;
                break;
            }
            payload.clobbers.add(reg);
            break;
        }
        case AsmConstraintKind::MemRead:
        case AsmConstraintKind::MemWrite: {
            // Materialize the base pointer into a vreg and stash
            // (base_vreg, byte_count) on the payload. MemorySSA reads
            // this to build a precise MemoryUse (memread) or MemoryDef
            // (memwrite) instead of the wildcard-clobber fallback.
            assert(c.valueExpr);
            VReg base = genExpr(*c.valueExpr, /*expectedType=*/nullptr, NO_REG);
            AsmMemRange r{ static_cast<int>(base.num()),
                           static_cast<int64_t>(c.byteCount) };
            if (c.kind == AsmConstraintKind::MemRead) {
                payload.memReadRanges.push_back(r);
            } else {
                payload.memWriteRanges.push_back(r);
            }
            break;
        }
        case AsmConstraintKind::ClobberMemory:
            payload.clobbersMemory = true;
            break;
        }
    }
}

    // Convert each AST AsmInstr into an EncoderInstruction and stash on
    // `payload.instructions`. The JIT's ASM_BLOCK case (jit_emitter_self.cpp)
    // walks this list and routes each through `emit_instr` ; the interpreter
    // iterates the same list and dispatches via executeInstr. opTableIdx was
    // resolved by the type checker ; we look up the static Op from
    // kInstrTable.
    //
    // Intel 2-operand syntax -> Phorm 3-address IR (the per-op convention
    // is captured by `isReadModifyWrite`) :
    //
    //   - RMW ops (MULSD, ADDSD, ADD_RR, etc.) : user writes `OP dst, src`
    //     meaning `dst = dst OP src`. Phorm's mulsd_rr(rd, rs1, rs2) means
    //     `rd = rs1 * rs2`. So the mapping is :
    //       rd  = operand[0]   (dst)
    //       rs1 = operand[0]   (dst, repeated -- the existing first source)
    //       rs2 = operand[1]   (src)
    //
    //   - Non-RMW ops (MOV_RR, MOVSD_RR, etc.) : user writes `MOV dst, src`
    //     meaning `dst = src`. Phorm's mov_rr(rd, rs1) is 2-address :
    //       rd  = operand[0]   (dst)
    //       rs1 = operand[1]   (src)
    //       rs2 = NO_REG
    //
    // For ops with >2 operands the rs2 / rs3 slots map by position. The
    // RMW/non-RMW gate is the single key knob.
    //
    // Each register is built in its operand's regClass (asmPhys) ; `size` comes
    // from the operand widths (see routeAsmOperands).
    //
    // Op-class detection :
    //   - CMP / TEST class (Op::CMP_RR / TEST_RR) : no rd ; rs1 + rs2
    //     both source operands ; writes RFLAGS only.
    //   - DIV / IDIV single-operand x86 form (IDIV_R / DIV_R) : rd = the
    //     divisor, read only ; RDX:RAX ride in the row's implicit masks.
    //   - RMW (handled by isReadModifyWrite, covers both binary
    //     MULSD/ADD_RR/etc AND unary NEG/NOT/INC/DEC) :
    //       binary : rd=op[0], rs1=op[0], rs2=op[1]
    //       unary  : rd=op[0], rs1=op[0], rs2 stays NO_REG
    //   - Pure-write / mov-style (everything else, incl SETcc) :
    //       2-operand : rd=op[0], rs1=op[1]
    //       1-operand : rd=op[0], rs1 stays NO_REG  (SETcc form)
// A register op that defines no register -- CMP / TEST / BT, the (V)UCOMISS / (V)UCOMISD
// compares, PUSH: every register operand is a source, in rs1 / rs2, the IR's convention, which
// emit_prepare then shifts into the encoder's slots. Without this the "op[0] is dest" fallback
// puts op[0] into rd, which a no-def op does not read, and op[1] into rs1, leaving rs2 empty.
// Read from InstrAccess::isNoDef, not a list, so no no-def op can be missed. A memory form (CMP_RM, the stores) has its own routing below.
static bool isAsmSourceOnlyOp(Op op, bool hasMemOperand) {
    return InstrAccess::isNoDef(op) && !hasMemOperand;
}

// A label name's block-local index (0-based, contiguous, in first-seen order).
static uint32_t asmLabelIdx(std::vector<ISymbol>& labelNames, ISymbol name) {
    for (size_t i = 0; i < labelNames.size(); ++i) {
        if (labelNames[i] == name) return static_cast<uint32_t>(i);
    }
    labelNames.push_back(name);
    return static_cast<uint32_t>(labelNames.size() - 1);
}

static void routeAsmOperands(EncoderInstruction& e, const AsmInstr& ai,
                             const std::vector<const AsmOperand*>& regOps,
                             const AsmOperand* memOp, bool memOpIsFrameLocal);

void IRGen::lowerAsmInstructions(const AsmBlockData& data,
                                 const FlatMap<uint32_t, int32_t>& localOffsets,
                                 int payloadIdx) {
    {
        auto& dst = currentFunc_->asmBlockPayloads[payloadIdx];
        dst.instructions.reserve(data.instructions.size());

        // First pass -- assign each unique label name a
        // block-local index (0-based, contiguous). The emitter
        // allocates one MachBuffer LabelId per index at ASM_BLOCK
        // entry ; label-name -> LabelId lookup lives only during
        // emit. IRGen bakes the block-local index into
        // EncoderInstruction::imm on both the label-def pseudo-op
        // and the referring jump, matching the LLVM MC / AsmJit
        // label-as-operand shape. Names never leave transphorm.
        std::vector<ISymbol> labelNames;
        for (const auto& ai : data.instructions) {
            if (ai.isLabelDef) (void)asmLabelIdx(labelNames, ai.opMnemonic);
        }

        for (const auto& ai : data.instructions) lowerAsmInstr(ai, localOffsets, labelNames, dst);
    }
}

// One `#asm` instruction into the payload's list.
void IRGen::lowerAsmInstr(const AsmInstr& ai,
                          const FlatMap<uint32_t, int32_t>& localOffsets,
                          std::vector<ISymbol>& labelNames, AsmBlockPayload& dst) {
            // Label definitions lower to the ASM_LABEL_DEF
            // pseudo-op. `imm` carries the block-local label index ;
            // the emit loop sees this op and calls
            // `mb.bind(labelIds[imm])` with zero bytes emitted.
            if (ai.isLabelDef) {
                EncoderInstruction e{};
                e.op  = Op::ASM_LABEL_DEF;
                e.imm = static_cast<int64_t>(asmLabelIdx(labelNames, ai.opMnemonic));
                dst.instructions.push_back(std::move(e));
                return;
            }
            if (ai.opTableIdx < 0) return;
            const auto& row = kInstrTable[ai.opTableIdx];
            // `ALIGN n[, budget]`: the payload marker, `imm` = n, `disp` = the
            // budget (n-1 unless given). The type checker validated both.
            if (row.op == Op::ASM_ALIGN) {
                EncoderInstruction e{};
                e.op   = Op::ASM_ALIGN;
                e.imm  = ai.operands[0].imm;
                e.disp = static_cast<int32_t>(ai.operands.size() == 2 ? ai.operands[1].imm
                                                                      : ai.operands[0].imm - 1);
                dst.instructions.push_back(std::move(e));
                return;
            }

            EncoderInstruction e{};
            e.op = row.op;
            // `lock <mn>` -- one bit on this instruction's encoding, emitted
            // as the 0xF0 prefix ahead of everything else. The type checker
            // has already rejected `lock` on an instruction that cannot take
            // it (no memory destination).
            if (ai.hasLockPrefix) e.setFlag(FLAG_LOCK);
            // `dest{kN}` / `dest{kN}{z}`: the write mask and its zeroing (the type checker
            // accepted them only on an op with a masked EVEX form, at x86-64-v4).
            if (ai.writeMask > 0) {
                e.mask = physMask(ai.writeMask);
                if (ai.zeroMasking) e.evexBits |= kEvexZeroing;
            }

            // The asm-body operand list can include IMM operands
            // (PSHUFD imm8 etc.). Split into REG operands + an optional
            // trailing IMM ; the type checker already validated that any IMM appears as the LAST
            // operand. Reg-slot assignment below indexes ONLY the
            // REG list, so PSHUFD's reg/reg/imm shape collapses to the
            // same two-reg shape as e.g. PXOR.
            const AsmOperand* immOp = nullptr;
            const AsmOperand* memOp = nullptr;
            const AsmOperand* labelOp = nullptr;
            std::vector<const AsmOperand*> regOps;
            regOps.reserve(ai.operands.size());
            // Shadow that carries a MEM operand rewritten from `[localname]`
            // into `[rbp + slot_offset]`. Downstream mem-form routing reads
            // `memOp->mem.base` and `memOp->mem.disp` unmodified.
            AsmOperand resolvedMemOp;
            // True when memOp points at resolvedMemOp (a `local` slot). Drives
            // FLAG_FRAME_SLOT on the emitted inner instruction so the JIT
            // emitter can rebase the RBP-relative slot to RSP-relative for
            // frameless (O1+) functions -- see the ASM_BLOCK case in
            // jit_emitter_self.cpp. The interpreter + framed JIT keep the
            // baked `[rbp + offset]` and ignore the flag.
            bool memOpIsFrameLocal = false;
            for (const auto& opi : ai.operands) {
                if (opi.kind == AsmOperandKind::IMM) { immOp = &opi; break; }
                if (opi.kind == AsmOperandKind::MEM) {
                    if (opi.mem.localName.index() != 0) {
                        auto it = localOffsets.find(opi.mem.localName.index());
                        if (it == localOffsets.end()) {
                            throw std::runtime_error(
                                std::string("#asm: undefined local '") +
                                opi.mem.localName.c_str() +
                                "' -- declare with `local <type> " +
                                opi.mem.localName.c_str() + ";` at top of block");
                        }
                        resolvedMemOp = opi;
                        resolvedMemOp.mem.localName = ISymbol{};
                        resolvedMemOp.mem.base.regClass = AsmRegClass::GPR;
                        resolvedMemOp.mem.base.index    = 5;   // RBP
                        resolvedMemOp.mem.base.width    = 8;
                        resolvedMemOp.mem.disp         += it->second;
                        memOp = &resolvedMemOp;
                        memOpIsFrameLocal = true;
                    } else {
                        memOp = &opi;
                    }
                    continue;
                }
                if (opi.kind == AsmOperandKind::LABEL) { labelOp = &opi; continue; }
                regOps.push_back(&opi);
            }
            if (immOp) {
                e.imm = immOp->imm;
            }
            // LABEL operand on a jump (already gated by the
            // type-checker to JCC_REL32 / JMP_REL32 rows) rides in
            // `imm` as the block-local index. `mb.use(labelIds[imm],
            // Rel32)` in the ASM_BLOCK emit loop pairs it with the
            // instruction's opcode bytes.
            if (labelOp) {
                // A NAME on CALL / JMP-through-register is a FUNCTION, not a
                // block-local label. Build precisely what lower_call_direct
                // builds for an ordinary direct call -- CALL_R carrying
                // FLAG_CALL_DIRECT_REL32 with the callee funcId in `imm` -- so
                // the direct-call path in jit_emitter_self emits
                // `E8 <rel32>` and records the relocation Pass 4 stamps.
                // Nothing new is encoded: a direct call IS `call rd` with a
                // link-time-known target.
                if (e.op == Op::CALL_R || e.op == Op::JMP_R) {
                    const auto& ovl = callables_.getOverloads(labelOp->label);
                    // The type checker rejects an unknown name, so arriving
                    // here with none is an internal inconsistency, not input.
                    if (ovl.empty())
                        throw std::runtime_error(
                            std::string("IRGen: #asm names function '") +
                            labelOp->label.c_str() +
                            "' which the type checker accepted but the callable "
                            "registry does not hold");
                    e.imm = static_cast<int64_t>(ovl.front()->funcId);
                    e.setFlag(FLAG_CALL_DIRECT_REL32);
                    // And by name: the id means something only in this registry (see
                    // AsmBlockPayload::callees). `e` is this iteration's one push.
                    dst.callees.push_back({static_cast<uint32_t>(dst.instructions.size()),
                                           qualifiedCallName(ovl.front())});
                } else {
                    e.imm = static_cast<int64_t>(asmLabelIdx(labelNames, labelOp->label));
                }
            }

            routeAsmOperands(e, ai, regOps, memOp, memOpIsFrameLocal);
            dst.instructions.push_back(std::move(e));
}

// The register and memory operands into the instruction's slots, and the widths the
// encoder reads: everything after the operands are classified.
static void routeAsmOperands(EncoderInstruction& e, const AsmInstr& ai,
                             const std::vector<const AsmOperand*>& regOps,
                             const AsmOperand* memOp, bool memOpIsFrameLocal) {
            const auto& row = kInstrTable[ai.opTableIdx];
            const bool sourceOnly = isAsmSourceOnlyOp(row.op, memOp != nullptr);
            const bool rmw = isReadModifyWrite(row.op);
            // Width propagation for the encoder : e.size is what
            // the encoder consults to derive VEX.L (16 -> L=0, 32 -> L=1)
            // and REX.W (for GPR ops). We take the MAX operand width so
            // asymmetric ops like `VCVTPD2PS xmm, ymm` (dst=16, src=32)
            // pick the correct 256-bit L=1 encoding rather than the
            // dest's 128-bit view. For pure-GPR ops the max is the same
            // as any single operand width in practice.
            auto computeSize = [&](const std::vector<const AsmOperand*>& ops) -> uint8_t {
                uint8_t mx = 0;
                bool anyXmm = false;
                for (const AsmOperand* o : ops) {
                    if (o->reg.regClass == AsmRegClass::XMM) {
                        anyXmm = true;
                        if (o->reg.width > mx) mx = o->reg.width;
                    } else if (!anyXmm && o->reg.width > mx) {
                        mx = o->reg.width;
                    }
                }
                return mx;
            };

            if (sourceOnly) {
                // No-def register op : rd stays NO_REG. Every operand is a source.
                if (regOps.size() >= 1) {
                    const auto& op0 = regOps[0]->reg;
                    e.size = computeSize(regOps);
                    e.rs1 = asmPhysReg(op0);
                }
                if (regOps.size() >= 2) {
                    e.rs2 = asmPhysReg(regOps[1]->reg);
                }
                return;
            }

            // All other ops : rd = operand[0]'s phys reg.
            if (!regOps.empty()) {
                const auto& op0 = regOps[0]->reg;
                e.size = computeSize(regOps);
                e.rd = asmPhysReg(op0);
            }
            // An op with no rs2 slot (`IMUL r14, rbx, imm` = rd, rs1, imm) can
            // only take a second register as rs1: the mirror below would make
            // it `rd = rd * imm` and park the real source in a slot the op
            // does not read.
            const bool secondRegIsRs1 = regOps.size() == 2 &&
                opshape::operandShape(row.op).rs2.role == opshape::Role::None;
            if (rmw && !memOp && regOps.size() <= 2 && !secondRegIsRs1) {
                // 1- / 2-operand RMW (INC / NEG / NOT ; ADD_RR / SUB_RR
                // / IMUL_RR2 / ...) : the destination reg IS the first
                // source too, so rs1 mirrors operand[0]. Only regOps[1]
                // (if present) becomes rs2.
                //
                // `!memOp` gates this out for 3-op RMW-with-MEM
                // (VFMADD213SS xmm0, xmm1, [rcx]). The 2-op form's
                // "rd IS first source" invariant doesn't hold when op[1]
                // is a distinct XMM src ; the 3-op branch below routes
                // op[1] to rs1 correctly, then the memOp branch fills
                // rs2 = base. A 1-op RMW with MEM (MULSS xmm, [mem])
                // also falls through here : regOps.size() == 1
                // fails the 3-op branch guard too, so rs1 stays NO_REG
                // and the memOp branch's mirror line fills it from op[0].
                e.rs1 = asmPhysReg(regOps[0]->reg);
                if (regOps.size() > 1) {
                    e.rs2 = asmPhysReg(regOps[1]->reg);
                }
            } else if (regOps.size() > 1) {
                // 3-operand ops -- both non-RMW (VSQRTSS, MOVSXD, ...)
                // and RMW (VFMADD213/231 SS/SD/PS/PD -- rd IS a source
                // AND the dest, but a DISTINCT source register occupies
                // operand[1] / operand[2]). Same operand routing in both
                // cases : rs1 = operand[1], rs2 = operand[2],
                // rs3 = operand[3] where present. RMW-ness stays
                // tracked via isReadModifyWrite ; only the reg-slot
                // mirror differs.
                e.rs1 = asmPhysReg(regOps[1]->reg);
                if (regOps.size() > 2) {
                    e.rs2 = asmPhysReg(regOps[2]->reg);
                }
            }
            // (Non-RMW 1-operand : SETcc form -- rs1 stays NO_REG.)
            if (regOps.size() > 3) {
                e.rs3 = asmPhysReg(regOps[3]->reg);
            }

            // Memory operand slot fill depends on the ROW's declared
            // MemBasePos. Two distinct shapes surface :
            //
            //   MemBasePos::Rs2 (_RM_MEM family : MULSS_RM_MEM,
            //   ADDSS_RM_MEM, VFMADD213SS_RM_MEM, ...) :
            //     Semantic (rd, rs1=accumulator, rs2=base, rs3=index).
            //     The 2-address x86 mem form (`MULSS xmm, [rax]`) has
            //     `xmm = xmm OP mem`, so rs1 (accumulator) mirrors op[0]
            //     when the caller didn't populate it. rs2 gets the base,
            //     rs3 the index.
            //
            //   MemBasePos::Rs1 (loads / LEA : MOVSS_RM, MOV_RM,
            //   MOVSD_RM, ...) :
            //     Semantic (rd, rs1=base, rs2=index). NO accumulator
            //     slot -- op[0] is the load destination (already in rd),
            //     rs1 directly holds the base GPR. Mirroring an XMM into
            //     rs1 here would put an XMM index in the encoder's GPR
            //     base slot -> reads memory at the wrong address (crash
            //     the moment the load fires).
            //
            // Route by looking up the resolved op's mem_base_pos.
            if (memOp) {
                const auto pos = kInstrTable[static_cast<size_t>(e.op)].mem_base_pos;
                if (pos == MemBasePos::Rs1) {
                    // Loads / LEA : base directly into rs1, index into rs2.
                    e.rs1 = physGpr(memOp->mem.base.index);
                    if (memOp->mem.hasIndex) {
                        e.rs2 = physGpr(memOp->mem.index.index);
                    }
                } else if (pos == MemBasePos::Rd) {
                    // Stores (MOVSD_MR, MOVSS_MR, MOV_MR, MOVAPD_MR ...) :
                    // rd = memory base, rs1 = value register (XMM or GPR).
                    // The default REG-operand routing above put the value
                    // register into rd ; swap it to rs1 and reassign rd to the
                    // memory base (a GPR). A masked store (`[mem], mask, value`)
                    // takes the mask into rs3 and the value, already routed to
                    // rs1, stays.
                    if (isMaskedStore(e.op)) {
                        e.rs3 = e.rd;
                    } else if (!regOps.empty()) {
                        e.rs1 = e.rd;
                    }
                    e.rd = physGpr(memOp->mem.base.index);
                    if (memOp->mem.hasIndex) {
                        e.rs2 = physGpr(memOp->mem.index.index);
                    }
                } else {
                    // MemBasePos::Rs2 (default for _RM_MEM ops) : mirror
                    // op[0] into rs1 when the caller didn't fill it, then
                    // base -> rs2, index -> rs3.
                    if (e.rs1 == NO_REG && !regOps.empty()) {
                        e.rs1 = asmPhysReg(regOps[0]->reg);
                    }
                    e.rs2 = physGpr(memOp->mem.base.index);
                    if (memOp->mem.hasIndex) {
                        e.rs3 = physGpr(memOp->mem.index.index);
                    }
                }
                e.disp  = memOp->mem.disp;
                e.scale = memOp->mem.scale;
                // Segment override (`gs:[...]`) is a property of THIS
                // operand's addressing, so it rides the instruction rather
                // than the encoder table's per-row prefix slot.
                e.segOverride = memOp->mem.segOverride;
                // Absolute form (`[0x1480 + 8*rcx]`) : clear whichever slot
                // the base was just routed into, so build_sib emits the
                // no-base encoding (SIB.base=101 + disp32) rather than
                // addressing through rax. Which slot that is depends on the
                // op's mem_base_pos, so mirror the routing above rather than
                // clearing a fixed one -- and clear ONLY the base, since the
                // index (`8*rcx`) is still live in this form.
                if (!memOp->mem.hasBase) {
                    if      (pos == MemBasePos::Rs1) e.rs1 = NO_REG;
                    else if (pos == MemBasePos::Rd)  e.rd  = NO_REG;
                    else                             e.rs2 = NO_REG;
                }
                // Tag a `local` slot so the JIT emitter can rebase its
                // baked `[rbp + offset]` to `[rsp + stackSize + offset]`
                // when this function omits the frame pointer (O1+). Without
                // it, a frameless function repurposes RBP as a general
                // register and the slot resolves against garbage.
                if (memOpIsFrameLocal) e.setFlag(FLAG_FRAME_SLOT);
            }

            // MOVX_RR : the compiler-
            // internal parent op for movsx / movsxd / movzx. The default
            // path above set e.size from operand[0] (dest) which is
            // WRONG for MOVX_RR : the encoder reads e.size as the SOURCE
            // width and FLAG_SIGNED as the extension direction. Override
            // both from the user-typed mnemonic + operand[1] width :
            //   movsxd rax, ecx  -> size=4, FLAG_SIGNED
            //   movsx  rax, cl   -> size=1, FLAG_SIGNED
            //   movsx  rax, cx   -> size=2, FLAG_SIGNED
            //   movzx  rax, cl   -> size=1, no flag
            //   movzx  rax, cx   -> size=2, no flag
            // Everything else (mnemonic resolver still lets "movx" itself
            // through) leaves e.size at the default which the calling
            // convention handles.
            //
            // MOVX_RM is the memory-source form: the type-checker routed
            // "movsx"/"movzx"/"movsxd" WITH a MEM operand straight to it, and
            // the SOURCE width is the memory operand's explicit width prefix
            // (already validated non-zero by the checker). MOVX_RM's (size,
            // FLAG_SIGNED) cell then encodes MOVZX/MOVSX/MOVSXD. A plain
            // `#asm MOV reg,[mem]` stays MOV_RM and does NOT enter here (its
            // size is the dest width, the default).
            const bool movxRR = row.op == Op::MOVX_RR && regOps.size() >= 2;
            const bool movxRM = row.op == Op::MOVX_RM && memOp;
            if (movxRR || movxRM) {
                const char* mn = ai.opMnemonic.c_str();
                if (asmNameIs(mn, "movsxd")) {
                    e.size = 4;
                    e.setFlag(FLAG_SIGNED);
                } else if (asmNameIs(mn, "movsx") || asmNameIs(mn, "movzx")) {
                    e.size = movxRR ? regOps[1]->reg.width : memOp->mem.width;
                    if (asmNameIs(mn, "movsx")) e.setFlag(FLAG_SIGNED);
                }
            }
            // Memory-destination immediate (MOV_MI / CMP_MI). There is no
            // register operand at all here, so `computeSize` above saw an
            // empty regOps and left e.size at the default -- the ONLY
            // statement of the access width is the memory operand's size
            // prefix, which the type-checker made mandatory for these rows
            // precisely because nothing else supplies it.
            if ((row.op == Op::MOV_MI || row.op == Op::CMP_MI ||
                 row.op == Op::ADD_MI || row.op == Op::SUB_MI) && memOp) {
                e.size = memOp->mem.width;
            }
}

    // COMPLETE THE PARENT REGISTER OF EVERY NARROW GPR OUTPUT, INSIDE THE PAYLOAD.
    //
    // `out(dl, r)` promises the body wrote DL. The compiler models the block as defining all of
    // RDX (the payload's `outputs` is per-register, there is no sub-register model), and the marshal-out
    // reads RDX at full width -- so the upper 56 bits, still holding whatever lived in RDX before
    // the block, reach the consumer (e.g. a `setc dl` inlined where RDX held a pointer reads
    // back permanently true).
    //
    // Appending `MOVZX rdx, dl` to the block's own instruction list makes the model TRUE, and it
    // has to go here rather than in the marshal: an IR-level widening is an ordinary expression
    // over a physreg, and the optimizer legitimately reasons about those -- CSE can reuse one
    // call's widened byte for a second call to the same wrapper, and ElimRedundantExt treats the
    // extension as removable. Inside the payload nothing can do either -- the block is opaque to
    // every pass -- and the full-width marshal is then correct by construction.
    //
    // Appended LAST so it post-dominates the body: a block exits by falling off its end, and every
    // internal label/jump path converges there.
    //
    // Zero-extend, never sign-extend: an out() names a register the body wrote, and a flag byte, a
    // masked field or a count are all unsigned. `MOV dl, 0xFF` must read back 255, not -1.
    //
    // emit_setcc_with_zext (jit_emitter_self.cpp) appends exactly this -- `MOVX_RR rd, rd`,
    // size=1, unsigned -- after every COMPILER-emitted SETcc, which is why a compiler-emitted
    // comparison defines its whole register on hardware and agrees with the interpreter's
    // full-width SETcc write. An `#asm` body is emitted verbatim, so it needs the completion here.
    // HERE rather than in the emitter: the payload is executed by the interpreter too, so both
    // arms get the same completion from one place.
//
// Then the ASM_BLOCK itself, with its input and output marshalling around it.
void IRGen::emitAsmBlockMarshal(int payloadIdx,
                                const std::vector<AsmPendingOutStore>& pendingOutIndexStores) {
    {
        AsmBlockPayload& plw = currentFunc_->asmBlockPayloads[payloadIdx];
        for (size_t k = 0; k < plw.outputPhysGPR.size(); ++k) {
            const uint8_t w = k < plw.outputWidthGPR.size() ? plw.outputWidthGPR[k] : uint8_t(8);
            if (w == 0 || w >= 8) continue;   // already the full register: nothing to complete
            EncoderInstruction e;
            e.op = Op::MOVX_RR;
            e.rd = physGpr(plw.outputPhysGPR[k]);
            e.rs1 = physGpr(plw.outputPhysGPR[k]);
            e.size = w;
            plw.instructions.push_back(std::move(e));
        }
    }

    const auto& pl = currentFunc_->asmBlockPayloads[payloadIdx];

    // Emit pre-block input marshalling COPYs : COPY named_phys, input_vreg.
    // Pattern : LLVM's INLINEASM ISel, which inserts a COPY of each fixed-
    // physreg-constrained input BEFORE the asm instruction. After regalloc
    // + RegRewrite, input_vreg is substituted with its colour ; the COPY
    // becomes `COPY named_phys, coloured_phys`. Self-moves (lucky case :
    // vreg coloured to its named reg via the preferred-colour hint) are
    // deleted by CopyEliminationSsa. The COPY is the use-site
    // liveness/DCE see, so input_vreg stays live until immediately before
    // the block.
    //
    // PARALLEL-MOVE GROUPING. When the input set forms a cycle
    // (e.g. `in(xmm0, a), in(xmm1, b)` where after coloring `a` lives in
    // xmm1 and `b` lives in xmm0), the marshal COPYs are
    //   COPY xmm0, xmm1   ; xmm0 <- a
    //   COPY xmm1, xmm0   ; xmm1 <- b
    // -- a destructive swap that needs scratch-via-3-ops cycle-break. The
    // CopyEliminationSsa parallel-copy resolver handles this CORRECTLY but
    // ONLY when the group is bracketed via `FLAG_PM_LAST` on the final
    // COPY of the run -- the same convention cc_lowering uses for arg
    // marshalling (`output.back().setFlag(FLAG_PM_LAST)`). Without it,
    // the resolver treats each COPY as an independent rename and drops
    // one leg of the cycle.
    auto emitInputCopy = [&](int physReg, VReg srcVreg, bool isXmm) {
        Instruction c = Instr::copy(isXmm ? physVec(physReg) : physGpr(physReg), srcVreg);
        c.size = 8;
        emit(std::move(c));
    };
    size_t firstInputIdx = currentBlock_->instructions.size();
    for (size_t k = 0; k < pl.inputVregsGPR.size(); ++k) {
        emitInputCopy(pl.inputPhysGPR[k], currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.inputVregsGPR[k])}), /*isXmm=*/false);
    }
    for (size_t k = 0; k < pl.inputVregsXMM.size(); ++k) {
        emitInputCopy(pl.inputPhysXMM[k], currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.inputVregsXMM[k])}), /*isXmm=*/true);
    }
    if (currentBlock_->instructions.size() > firstInputIdx) {
        // Bracket the group at BOTH ends. FLAG_PM_LAST says where it stops;
        // FLAG_PARALLEL_COPY on each member says which copies are in it, so the
        // resolver never has to infer the start and rope in whatever ordinary
        // copies happen to precede it.
        for (size_t k = firstInputIdx; k < currentBlock_->instructions.size(); ++k)
            currentBlock_->instructions[k].setFlag(FLAG_PM_MEMBER);
        currentBlock_->instructions.back().setFlag(FLAG_PM_LAST);
    }

    Instruction asmInstr;
    asmInstr.op = Op::ASM_BLOCK;
    asmInstr.asmBlockPayloadIdx = payloadIdx;
    // Surface named INPUT physregs as uses of the ASM_BLOCK. The input
    // marshal-COPY ("COPY rcx, x_color" above) writes rcx ; the asm
    // body's actual read of rcx lives in payload.instructions[*].rs1/rs2,
    // INVISIBLE to copy_elim_ssa and other optimization passes. Without
    // this hint, copy_elim sees "COPY rcx, ... ; ASM_BLOCK" and concludes
    // rcx is written but never read -> eliminates the marshal -> asm
    // reads stale rcx.
    // Physregs (indices 0..15) survive RegRewrite unchanged, so listing
    // them in callArgs marks them as live across the ASM_BLOCK. Mirrors
    // how LLVM lists physreg-constrained operands explicitly in
    // INLINEASM.
    //
    // `xmmArgMask` MUST be set per-position so consumers (the verifier,
    // CC-lowering, etc.) know which file each callArgs entry belongs to.
    // GPR and XMM share the 0..15 index space ; without the bit, a
    // surfaced XMM0 (index 0) reads as GPR0 (= RAX) and the verifier
    // false-positives "RAX read while invalid".
    auto pushPhys = [&](int phys, bool isXmm) {
        size_t pos = asmInstr.callArgs.size();
        asmInstr.callArgs.push_back(isXmm ? physVec(phys) : physGpr(phys));
        if (isXmm && pos < 16) {
            asmInstr.xmmArgMask = static_cast<uint16_t>(
                asmInstr.xmmArgMask | (uint16_t(1) << pos));
        }
    };
    // ONLY inputs go into callArgs : callArgs is uniformly treated as a
    // use-set by every consumer (the post-cc_lowering verifier flags any
    // callArgs entry as a "read at block entry" check, copy_elim_ssa /
    // peephole iterate it as uses, etc.). OUTPUTs are DEFs by the asm
    // body -- the verifier already validates them via the payload's `outputs`
    // (see pipeline.cpp's ASM_BLOCK effects branch), and downstream
    // passes see them via the output marshal COPY's `rs1=output_phys`.
    // Surfacing outputs in callArgs would make the post-cc_lowering
    // verifier false-positive `RAX read while invalid`.
    for (int p : pl.inputPhysGPR) pushPhys(p, /*isXmm=*/false);
    for (int p : pl.inputPhysXMM) pushPhys(p, /*isXmm=*/true);
    emit(std::move(asmInstr));

    // Emit post-block output marshalling COPYs : COPY output_vreg, named_phys.
    // The COPY's `rd` is the def-site that gives the regalloc a reason to
    // colour output_vreg ; without this the output vreg looks dead from
    // liveness's perspective and the block's contribution is silently
    // dropped. After RegRewrite : output_vreg -> coloured_phys, leaving
    // `COPY coloured_phys, named_phys`. Self-moves delete via copy-elim.
    // A full-width read of the named register, which is correct because a NARROW output's parent
    // register was completed INSIDE the payload (see the widening appended to pl.instructions
    // above). Doing it here instead does not work: a marshal that reads the byte is an ordinary IR
    // expression over a physreg, and CSE can then reuse one block's result for another block's.
    auto emitOutputCopy = [&](VReg dstVreg, int physReg, bool isXmm) {
        Instruction c = Instr::copy(dstVreg, isXmm ? physVec(physReg) : physGpr(physReg));
        c.size = 8;
        emit(std::move(c));
    };
    size_t firstOutputIdx = currentBlock_->instructions.size();
    for (size_t k = 0; k < pl.outputVregsGPR.size(); ++k) {
        emitOutputCopy(currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.outputVregsGPR[k])}), pl.outputPhysGPR[k], /*isXmm=*/false);
    }
    for (size_t k = 0; k < pl.outputVregsXMM.size(); ++k) {
        emitOutputCopy(currentFunc_->regOf(VRegId{static_cast<uint32_t>(pl.outputVregsXMM[k])}), pl.outputPhysXMM[k], /*isXmm=*/true);
    }
    // FLAG_PM_LAST on the last output marshal so the parallel-copy
    // resolver treats them as one group (same cycle-break correctness as
    // the input set above).
    if (currentBlock_->instructions.size() > firstOutputIdx) {
        currentBlock_->instructions.back().setFlag(FLAG_PM_LAST);
    }

    // Emit the post-block stores for indexed-array out lvalues.
    // Runs AFTER the marshal-out COPYs so the scratch vreg is live at
    // the store point. genLValueAddr canonicalises INDEX to an address
    // (calls the user-defined operator[], adjusts for element size).
    for (const auto& s : pendingOutIndexStores) {
        VReg addrReg = genLValueAddr(*s.lvalueExpr);
        emitStore(addrReg, 0, s.scratchVreg, s.width);
        freeGpr(addrReg);
    }

    if (kAsmDebug) {
        printf("[asm-debug] genAsmBlock fn=%s payloadIdx=%d :\n",
               currentFunc_->name.c_str(), payloadIdx);
        printf("[asm-debug]   inputs GPR : ");
        for (size_t k = 0; k < pl.inputVregsGPR.size(); ++k) {
            printf("(v%d -> phys%u) ", pl.inputVregsGPR[k], pl.inputPhysGPR[k]);
        }
        printf("\n[asm-debug]   inputs XMM : ");
        for (size_t k = 0; k < pl.inputVregsXMM.size(); ++k) {
            printf("(v%d -> xmm%u) ", pl.inputVregsXMM[k], pl.inputPhysXMM[k]);
        }
        printf("\n[asm-debug]   outputs GPR : ");
        for (size_t k = 0; k < pl.outputVregsGPR.size(); ++k) {
            printf("(phys%u -> v%d) ", pl.outputPhysGPR[k], pl.outputVregsGPR[k]);
        }
        printf("\n[asm-debug]   outputs XMM : ");
        for (size_t k = 0; k < pl.outputVregsXMM.size(); ++k) {
            printf("(xmm%u -> v%d) ", pl.outputPhysXMM[k], pl.outputVregsXMM[k]);
        }
        printf("\n[asm-debug]   GPR inputs=0x%x outputs=0x%x clobbers=0x%x\n",
               pl.inputs.fileMask(RegCls::Gpr), pl.outputs.fileMask(RegCls::Gpr),
               pl.clobbers.fileMask(RegCls::Gpr));
        printf("[asm-debug]   XMM inputs=0x%x outputs=0x%x clobbers=0x%x clobberFlags=%d\n",
               pl.inputs.fileMask(RegCls::Vec), pl.outputs.fileMask(RegCls::Vec),
               pl.clobbers.fileMask(RegCls::Vec), pl.clobberFlags ? 1 : 0);
        printf("[asm-debug]   instructions(%zu) :", pl.instructions.size());
        for (const auto& inner : pl.instructions) {
            printf(" op#%d", static_cast<int>(inner.op));
        }
        printf("\n");
        fflush(stdout);
    }
}
