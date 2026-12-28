// ============================================================================
// irgen_const_rows.cpp -- a literal of constant rows as read-only data
// ============================================================================
//
// `[Rect(1, 2), Rect(3, 4), ...]`: each distinct constructor is compiled once and run at
// compile time for each row, and the rows' bytes go to rodata. Built as code instead, a table
// is a function as long as the table, which every pass then reads.

#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <platphorm/flag_registry.h>
#include <platphorm/flat_map.h>
#include <platphorm/profile_scope.h>

#include <transphorm/callable_registry.h>
#include <transphorm/const_fold.h>
#include <transphorm/const_row_builder.h>
#include <transphorm/interpreter.h>
#include <transphorm/ir_core.h>
#include <transphorm/irgen.h>
#include <transphorm/op_registry.h>
#include <transphorm/program_image.h>
#include <transphorm/purity_analysis.h>
#include <transphorm/sysv_abi.h>
#include <transphorm/type_registry.h>

#include <cstring>
#include <string>
#include <utility>

// Two: compiling a constructor to run it costs what building two rows does.
Flag kConstRowsMin{"const-rows-min", FlagTier::Tuning, CacheImpact::ModuleOutput, 2,
    "fewest rows for which a literal of constant plain-data constructor calls is computed at compile time and stored as read-only data; 0 builds every one at run time"};

ConstRowBuilder::ConstRowBuilder() = default;
ConstRowBuilder::~ConstRowBuilder() = default;

bool IRGen::constRowsImage(const Node& literal, std::vector<char>* image, std::string* why) {
    PROFILE("IRGen::constRowsImage");
    if (literal.kind != NodeKind::BUFFER_LITERAL || !literal.bufferLiteral.inferredType) {
        *why = "not a buffer literal with a type";
        return false;
    }
    const TypeInfo::ConstPointer buf = literal.bufferLiteral.inferredType->unwrap();
    if (!buf->isBuffer() || !buf->base) { *why = "its inferred type is not a buffer"; return false; }
    const TypeInfo::ConstPointer elem = buf->base->unwrap();
    const auto& rows = literal.bufferLiteral.elements;
    if (!elem->isStruct() || !types_.isPlainData(elem)) {
        *why = "its element type is not a plain-data struct";
        return false;
    }
    if (rows.empty() || rows.size() > buf->elementCount()) {
        *why = "it has no elements, or more than its buffer type";
        return false;
    }
    static const int minRows = kConstRowsMin.asInt();
    if (minRows <= 0 || rows.size() < static_cast<size_t>(minRows)) {
        *why = "it has fewer rows than const-rows-min";
        return false;
    }
    image->assign(buf->size, 0);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (constRowValue(*rows[i], elem, reinterpret_cast<uint8_t*>(image->data()) + i * elem->size, why)) continue;
        *why = "row " + std::to_string(i) + ": " + *why;
        return false;
    }
    return true;
}

bool IRGen::constRowValue(const Node& value, TypeInfo::ConstPointer type, uint8_t* out, std::string* why) {
    type = type->unwrap();
    if (!type->isStruct()) {
        if (constRowScalar(value, type, out)) return true;
        *why = std::string("an argument is not a constant ") + type->name.c_str();
        return false;
    }
    // Any function returning the type, a generic struct's constructor among them (an ordinary
    // call to the checker): what makes the row constant is the body, not the name.
    CallableInfo* ctor = value.kind == NodeKind::CALL ? value.call.resolvedCallable : nullptr;
    if (!ctor || ctor->signature.empty() || !ctor->signature[0] || ctor->signature[0]->isRvalueRef() ||
        ctor->signature[0]->unwrap() != type) {
        *why = std::string("not a call returning ") + type->name.c_str();
        return false;
    }
    if (ctor->signature.size() != value.call.args.size() + 1) {
        *why = "its arguments are not its parameters one for one";
        return false;
    }
    // The arguments first: a row that is not constant compiles nothing.
    ConstRowBuilder* known = nullptr;
    if (auto it = ir_->constRowBuilders.find(ctor); it != ir_->constRowBuilders.end()) known = it->second.get();
    if (known && !known->refused.empty()) { *why = known->refused; return false; }
    size_t bytes = 0;
    std::vector<size_t> offsets;
    for (size_t i = 1; i < ctor->signature.size(); ++i) {
        const TypeInfo::ConstPointer param = ctor->signature[i];
        if (!types_.isPlainData(param) || param->isBuffer()) {
            *why = std::string("a parameter's type is ") + param->name.c_str();
            return false;
        }
        bytes = (bytes + 7) & ~size_t(7);
        offsets.push_back(bytes);
        bytes += param->size;
    }
    std::vector<uint64_t> args(bytes / 8 + 1, 0);
    uint8_t* const argBase = reinterpret_cast<uint8_t*>(args.data());
    for (size_t i = 0; i < offsets.size(); ++i)
        if (!constRowValue(*value.call.args[i], ctor->signature[i + 1], argBase + offsets[i], why)) return false;

    ConstRowBuilder& b = constRowBuilder(ctor, type);
    if (!b.refused.empty()) { *why = b.refused; return false; }
    b.interp->callFunctionSync(b.wrapper, {reinterpret_cast<int64_t>(out), reinterpret_cast<int64_t>(argBase)});
    return true;
}

bool IRGen::constRowScalar(const Node& value, TypeInfo::ConstPointer type, uint8_t* out) {
    if (type->isEnum()) {
        if (value.kind != NodeKind::ENUM_VARIANT_EXPR || value.enumVariantExpr.payload || type->hasPayload() ||
            !value.enumVariantExpr.enumType || value.enumVariantExpr.enumType->unwrap() != type) return false;
        const int64_t tag = type->getVariantTag(value.enumVariantExpr.variantName);
        if (tag < 0) return false;
        std::memcpy(out, &tag, type->tagBytes());
        return true;
    }
    const auto& b = types_.builtins();
    const auto whole = [&](TypeInfo::ConstPointer t) {
        return t && (types_.isIntegral(t) || t == b.t_bool || t == b.t_char);
    };
    // A named constant whose bytes are fixed at compile time, this unit's or an import's.
    const auto constant = [&](const Node& n) -> const GlobalInfo* {
        const GlobalInfo* g = globalBoundBy(n);
        return g && g->hasConstValue ? g : nullptr;
    };
    TypeInfo::ConstPointer from = getExprType(value);
    if (!from) return false;
    from = from->unwrap();
    if (whole(from)) {
        const auto v = foldConstInt(value, types_, [&](const Node& n) -> ConstLeaf {
            if (n.kind == NodeKind::IDENTIFIER) {
                const GlobalInfo* g = constant(n);
                if (!g || !whole(g->type->unwrap())) return {true, std::nullopt};
                return {true, g->constValue};
            }
            if (n.kind != NodeKind::CALL) return {false, std::nullopt};
            int64_t folded = 0;   // a compile-time intrinsic (sizeof<T>())
            if (!tryFoldConstantInt(&n, &folded)) return {true, std::nullopt};
            return {true, folded};
        });
        if (!v) return false;
        if (whole(type)) {
            const int64_t n = normalizeToType(*v, type, types_);
            std::memcpy(out, &n, type->size);
            return true;
        }
        if (!types_.isFloatingPoint(type)) return false;
        // Converted straight to the parameter's width, as the program does: by way of a double, a
        // 64-bit integer would round twice.
        const bool negative = types_.isSigned(from) && *v < 0;
        if (type->size == 4) {
            const float f = negative ? static_cast<float>(*v) : static_cast<float>(static_cast<uint64_t>(*v));
            std::memcpy(out, &f, 4);
        } else {
            const double d = negative ? static_cast<double>(*v) : static_cast<double>(static_cast<uint64_t>(*v));
            std::memcpy(out, &d, 8);
        }
        return true;
    }
    if (!types_.isFloatingPoint(from) || !types_.isFloatingPoint(type)) return false;
    const auto v = foldConstFp(value, types_, [&](const Node& n) -> ConstFpLeaf {
        if (n.kind != NodeKind::IDENTIFIER) return {false, std::nullopt};
        const GlobalInfo* g = constant(n);
        const TypeInfo::ConstPointer t = g ? g->type->unwrap() : nullptr;
        if (!t || !types_.isFloatingPoint(t)) return {!t || !whole(t), std::nullopt};
        if (t->size == 4) {
            float f = 0.0f;
            std::memcpy(&f, &g->constValue, 4);
            return {true, static_cast<double>(f)};
        }
        double d = 0.0;
        std::memcpy(&d, &g->constValue, 8);
        return {true, d};
    });
    if (!v) return false;
    if (type->size == 4) {
        const float f = static_cast<float>(*v);
        std::memcpy(out, &f, 4);
    } else {
        std::memcpy(out, &*v, 8);
    }
    return true;
}

ConstRowBuilder& IRGen::constRowBuilder(CallableInfo* ctor, TypeInfo::ConstPointer type) {
    std::unique_ptr<ConstRowBuilder>& slot = ir_->constRowBuilders[ctor];
    if (slot) return *slot;
    PROFILE("IRGen::constRowBuilder");
    slot = std::make_unique<ConstRowBuilder>();
    ConstRowBuilder& b = *slot;
    if (ctor->kind != CallableInfo::ImplKind::FUNCTION) { b.refused = "its constructor is not a function"; return b; }
    if (ctor->signature.size() > 65) { b.refused = "its constructor has more than 64 parameters"; return b; }

    BodyNeededNow needNow(*this);   // the wrapper runs now: what it calls needs a body
    auto ctx = saveContext();
    auto func = std::make_unique<Function>(
        ISymbol::intern(("__const_row_" + std::to_string(runBlockCounter_++)).c_str()), types_.builtins().t_void);
    func->comptimeWrapper = true;
    // Declared, so both arrive in one parallel copy: two moves out of the argument registers
    // could give the first the register the second still reads.
    func->params.push_back({ISYM("result"), types_.builtins().t_byte_ptr});
    func->params.push_back({ISYM("arguments"), types_.builtins().t_byte_ptr});
    beginFunctionBody(func.get());
    pushScope();
    setupParams(func->params);
    const VReg result = func->paramVirtRegs[0];
    const VReg args = func->paramVirtRegs[1];
    std::vector<VReg> regs;
    std::vector<TypeInfo::ConstPointer> argTypes;
    size_t at = 0;
    for (size_t i = 1; i < ctor->signature.size(); ++i) {
        const TypeInfo::ConstPointer param = ctor->signature[i];
        const TypeInfo::ConstPointer t = param->unwrap();
        at = (at + 7) & ~size_t(7);
        const int32_t off = static_cast<int32_t>(at);
        VReg r = NO_REG;
        if (types_.isFloatingPoint(t)) {
            r = allocXmmFor(t);
            emit(t->size == 4 ? Instr::movss_rm(r, args, off) : Instr::movsd_rm(r, args, off));
        } else if (t->isAddressCarried()) {
            r = allocGprWord();
            emit(Instr::lea_r(r, args, off));
        } else {
            r = allocGprFor(t);
            emitLoad(r, args, off, static_cast<uint8_t>(t->size), types_.isSigned(t));
        }
        regs.push_back(r);
        argTypes.push_back(param);
        at += param->size;
    }
    emitCtorToAddr(result, ctor, regs, argTypes, type);
    popScope();
    genFrameExit(NO_REG, false);
    b.wrapper = finalizeFunction(std::move(func), moduleName_);

    // The constructor's own body, unless the wrapper expanded it.
    FlatSet<Function*> reached = {b.wrapper};
    bool calls = false;
    for (const auto& blk : b.wrapper->blocks)
        for (const Instruction& in : blk->instructions) calls |= in.callTarget == ctor;
    if (calls) {
        Function* body = demandBody(ctor);
        if (!body) body = materializeImportedFunction(ctor);
        if (!body) { b.refused = "its constructor has no body here"; }
        else reached.insert(body);
    }
    restoreContext(std::move(ctx));
    if (!b.refused.empty()) return b;
    pipelineAllFunctions(*ir_, optLevel_, &reached);

    b.refused = whyNotConfined(*b.wrapper, PhysRegSet{physGpr(x64::PARAM_REG[0]), physGpr(x64::PARAM_REG[1])}, ctor);
    if (b.refused.empty() && calls) {
        PhysRegSet handedOver;
#ifdef _WIN32
        const bool hiddenPointer = type->returnByAddress();
#else
        const bool hiddenPointer = type->returnByAddress() && !type->isPairSizedAggregate();
#endif
        if (hiddenPointer) handedOver.add(physGpr(x64::PARAM_REG[0]));
        // A struct argument passed by address points into the argument block.
        x64::AbiArgClass cls[64];
        x64::AbiArgPlacement loc[64];
        sysv::classifyArgList(types_, ctor->signature.data() + 1, argTypes.size(), ctor, hiddenPointer, cls, loc);
        for (size_t i = 0; i < argTypes.size(); ++i)
            if (argTypes[i]->isAddressCarried() && !cls[i].isFP && cls[i].eightbytes == 0 && loc[i].reg >= 0)
                handedOver.add(physGpr(loc[i].reg));
        b.refused = whyNotConfined(*linkedFunction(ctor), handedOver, nullptr);
    }
    if (!b.refused.empty()) return b;

    if (!ctor->module.empty() && ctor->module != moduleName_) ir_->comptimeRanModules.insert(ctor->module);
    // No initializer runs: the code reads no global.
    b.image = std::make_unique<ProgramImage>();
    b.interp = std::make_unique<Interpreter>(*ir_, *b.image);
    b.interp->buildReturnPoints(b.interp->getMainContext());
    return b;
}
