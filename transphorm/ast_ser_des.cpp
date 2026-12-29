#include <transphorm/ast.h>

#include <stdexcept>
#include <cstring>

// ============================================================================
// Binary Serialization / Deserialization Helpers
// ============================================================================

static void writeU8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

static void writeU32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v));
    buf.push_back(static_cast<uint8_t>(v >> 8));
    buf.push_back(static_cast<uint8_t>(v >> 16));
    buf.push_back(static_cast<uint8_t>(v >> 24));
}

static void writeI32(std::vector<uint8_t>& buf, int32_t v) {
    writeU32(buf, static_cast<uint32_t>(v));
}

static void writeSym(std::vector<uint8_t>& buf, ISymbol s, AstSerializeContext& ctx) {
    writeU32(buf, ctx.getStringId(s));
}

static void writeType(std::vector<uint8_t>& buf, TypeInfo::ConstPointer t, AstSerializeContext& ctx) {
    writeU32(buf, ctx.getTypeId(t));
}

static void writeNode(std::vector<uint8_t>& buf, const Node* n, AstSerializeContext& ctx) {
    if (n) {
        writeU8(buf, 1);
        n->serialize(buf, ctx);
    } else {
        writeU8(buf, 0);
    }
}

static void writeNodeVec(std::vector<uint8_t>& buf, const std::vector<std::unique_ptr<Node>>& v, AstSerializeContext& ctx) {
    writeU32(buf, static_cast<uint32_t>(v.size()));
    for (const auto& n : v) {
        n->serialize(buf, ctx);
    }
}

// A `switch` / `#switch` body: count, then per clause isDefault, hasFallthrough, values, body.
static void writeCaseClauses(std::vector<uint8_t>& buf, const std::vector<CaseClause>& cases,
                             AstSerializeContext& ctx) {
    writeU32(buf, static_cast<uint32_t>(cases.size()));
    for (const auto& clause : cases) {
        writeU8(buf, clause.isDefault ? 1 : 0);
        writeU8(buf, clause.hasFallthrough ? 1 : 0);
        writeNodeVec(buf, clause.values, ctx);
        writeNodeVec(buf, clause.body, ctx);
    }
}

static void writeOperatorQualifier(std::vector<uint8_t>& buf, const OperatorQualifier& q,
                                   AstSerializeContext& ctx) {
    writeU8(buf, q.qualified ? 1 : 0);
    writeSym(buf, q.module, ctx);
}

static void writeSymVec(std::vector<uint8_t>& buf, const std::vector<ISymbol>& v, AstSerializeContext& ctx) {
    writeU32(buf, static_cast<uint32_t>(v.size()));
    for (auto s : v) {
        writeSym(buf, s, ctx);
    }
}

// Scoped type aliases -- `(name, target)` pairs. Two node kinds carry a list of
// these now (STRUCT_DECL's own, and a BLOCK's when it is the arm of a struct-body
// `#if`), so the wire shape lives in one place and cannot drift between them.
static void writeAliasVec(std::vector<uint8_t>& buf,
                          const std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>>& v,
                          AstSerializeContext& ctx) {
    writeU32(buf, static_cast<uint32_t>(v.size()));
    for (const auto& a : v) {
        writeSym(buf, a.first, ctx);
        writeType(buf, a.second, ctx);
    }
}

static void writeTypeVec(std::vector<uint8_t>& buf, const std::vector<TypeInfo::ConstPointer>& v, AstSerializeContext& ctx) {
    writeU32(buf, static_cast<uint32_t>(v.size()));
    for (auto t : v) {
        writeType(buf, t, ctx);
    }
}

// --- Read helpers ---

static uint8_t readU8(const uint8_t* d, size_t& o, size_t sz) {
    if (o >= sz) throw std::runtime_error("AST deserialize: unexpected end of data");
    return d[o++];
}

static uint32_t readU32(const uint8_t* d, size_t& o, size_t sz) {
    if (o + 4 > sz) throw std::runtime_error("AST deserialize: unexpected end of data");
    uint32_t v = d[o] | (d[o+1] << 8) | (d[o+2] << 16) | (d[o+3] << 24);
    o += 4;
    return v;
}

static int32_t readI32(const uint8_t* d, size_t& o, size_t sz) {
    return static_cast<int32_t>(readU32(d, o, sz));
}

static ISymbol readSym(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    return ctx.getString(readU32(d, o, sz));
}

static TypeInfo::ConstPointer readType(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    return ctx.resolveTypeId(readU32(d, o, sz));
}

static OperatorQualifier readOperatorQualifier(const uint8_t* d, size_t& o, size_t sz,
                                               AstDeserializeContext& ctx) {
    OperatorQualifier q;
    q.qualified = readU8(d, o, sz) != 0;
    q.module = readSym(d, o, sz, ctx);
    return q;
}

static std::unique_ptr<Node> readNode(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    uint8_t present = readU8(d, o, sz);
    if (present) {
        return Node::deserialize(d, o, sz, ctx);
    }
    return nullptr;
}

static std::vector<std::unique_ptr<Node>> readNodeVec(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    uint32_t count = readU32(d, o, sz);
    std::vector<std::unique_ptr<Node>> result;
    result.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        result.push_back(Node::deserialize(d, o, sz, ctx));
    }
    return result;
}

// writeCaseClauses' inverse.
static std::vector<CaseClause> readCaseClauses(const uint8_t* d, size_t& o, size_t sz,
                                               AstDeserializeContext& ctx) {
    uint32_t caseCount = readU32(d, o, sz);
    std::vector<CaseClause> cases;
    cases.reserve(caseCount);
    for (uint32_t i = 0; i < caseCount; i++) {
        CaseClause clause;
        clause.isDefault = readU8(d, o, sz) != 0;
        clause.hasFallthrough = readU8(d, o, sz) != 0;
        clause.values = readNodeVec(d, o, sz, ctx);
        clause.body = readNodeVec(d, o, sz, ctx);
        cases.push_back(std::move(clause));
    }
    return cases;
}

static std::vector<ISymbol> readSymVec(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    uint32_t count = readU32(d, o, sz);
    std::vector<ISymbol> result;
    result.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        result.push_back(readSym(d, o, sz, ctx));
    }
    return result;
}

static std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> readAliasVec(
        const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    uint32_t count = readU32(d, o, sz);
    std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> result;
    result.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        auto name = readSym(d, o, sz, ctx);
        auto target = readType(d, o, sz, ctx);
        result.emplace_back(name, target);
    }
    return result;
}

static std::vector<TypeInfo::ConstPointer> readTypeVec(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    uint32_t count = readU32(d, o, sz);
    std::vector<TypeInfo::ConstPointer> result;
    result.reserve(count);
    for (uint32_t i = 0; i < count; i++) {
        result.push_back(readType(d, o, sz, ctx));
    }
    return result;
}

// 64 bits as u32 lo then u32 hi: there is no 64-bit primitive in this format.
static void writeU64(std::vector<uint8_t>& buf, uint64_t v) {
    writeU32(buf, static_cast<uint32_t>(v & 0xFFFFFFFFu));
    writeU32(buf, static_cast<uint32_t>(v >> 32));
}

static uint64_t readU64(const uint8_t* d, size_t& o, size_t sz) {
    const uint32_t lo = readU32(d, o, sz);
    const uint32_t hi = readU32(d, o, sz);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// An `#asm` physical register: u8 regClass, u8 index, u8 width, ISymbol name.
static void writeAsmPhysReg(std::vector<uint8_t>& buf, const AsmPhysReg& r,
                            AstSerializeContext& ctx) {
    writeU8(buf, static_cast<uint8_t>(r.regClass));
    writeU8(buf, r.index);
    writeU8(buf, r.width);
    writeSym(buf, r.name, ctx);
}

static AsmPhysReg readAsmPhysReg(const uint8_t* d, size_t& o, size_t sz,
                                 AstDeserializeContext& ctx) {
    AsmPhysReg r;
    r.regClass = static_cast<AsmRegClass>(readU8(d, o, sz));
    r.index    = readU8(d, o, sz);
    r.width    = readU8(d, o, sz);
    r.name     = readSym(d, o, sz, ctx);
    return r;
}

// One `#asm` operand. Kind tag first so the discriminated union deserializes
// correctly: the union-based layout requires the kind byte up front.
static void writeAsmOperand(std::vector<uint8_t>& buf, const AsmOperand& op,
                            AstSerializeContext& ctx) {
    writeU8(buf, static_cast<uint8_t>(op.kind));
    switch (op.kind) {
        case AsmOperandKind::REG:
            writeAsmPhysReg(buf, op.reg, ctx);
            break;
        case AsmOperandKind::IMM:
            writeU64(buf, static_cast<uint64_t>(op.imm));
            break;
        case AsmOperandKind::LABEL:
            writeSym(buf, op.label, ctx);
            break;
        case AsmOperandKind::MEM:
            writeAsmPhysReg(buf, op.mem.base, ctx);
            writeU8(buf, op.mem.hasIndex ? 1 : 0);
            if (op.mem.hasIndex) writeAsmPhysReg(buf, op.mem.index, ctx);
            writeU8(buf, op.mem.scale);
            writeI32(buf, op.mem.disp);
            writeSym(buf, op.mem.localName, ctx);
            writeU8(buf, op.mem.width);
            // Both change the encoding: a lost segment turns `gs:[0x30]` into a
            // read of linear 0x30, a lost no-base turns `[0 + rcx*8]` into
            // `[rax + rcx*8]`. Every field of AsmMemOperand travels.
            writeU8(buf, op.mem.segOverride);
            writeU8(buf, op.mem.hasBase ? 1 : 0);
            break;
    }
}

static AsmOperand readAsmOperand(const uint8_t* d, size_t& o, size_t sz,
                                 AstDeserializeContext& ctx) {
    AsmOperand op;
    op.kind = static_cast<AsmOperandKind>(readU8(d, o, sz));
    switch (op.kind) {
        case AsmOperandKind::REG:
            op.reg = readAsmPhysReg(d, o, sz, ctx);
            break;
        case AsmOperandKind::IMM:
            op.imm = static_cast<int64_t>(readU64(d, o, sz));
            break;
        case AsmOperandKind::LABEL:
            op.label = readSym(d, o, sz, ctx);   // mirrors the writer
            break;
        case AsmOperandKind::MEM:
            op.mem = {};
            op.mem.base = readAsmPhysReg(d, o, sz, ctx);
            op.mem.hasIndex = (readU8(d, o, sz) != 0);
            if (op.mem.hasIndex) op.mem.index = readAsmPhysReg(d, o, sz, ctx);
            op.mem.scale = readU8(d, o, sz);
            op.mem.disp  = readI32(d, o, sz);
            op.mem.localName = readSym(d, o, sz, ctx);
            op.mem.width = readU8(d, o, sz);
            op.mem.segOverride = readU8(d, o, sz);
            op.mem.hasBase = (readU8(d, o, sz) != 0);
            break;
    }
    return op;
}

// ASM_BLOCK. Layout : u32 payloadBytes ; u8 mode ; u32 localCount ; per local :
//   ISymbol name, ISymbol typeName.
// Then : u32 constraintCount ; per constraint :
//   u8 kind, u8 regClass, u8 index, u8 width, ISymbol regName,
//   Node* valueExpr (null for Clobber), u32 byteCount lo, u32 hi.
// Then : u32 instructionCount ; per instruction :
//   ISymbol opMnemonic, i32 line, i32 column, u8 isLabelDef,
//   u8 hasLockPrefix, i8 writeMask, u8 zeroMasking, u32 operandCount, per operand : u8 kind then
//   a kind-specific body (writeAsmOperand).
//
// The leading `payloadBytes` is a FRAMING CHECK, not a data checksum.
// A checksum over the bytes would not help: the reader and the writer
// would hash the same bytes and agree while still disagreeing about
// what those bytes MEAN. What actually goes wrong is a field added
// here and not added to the reader, and the only thing that catches
// that is a length the reader can compare against what it consumed.
//
// The Phorm-side reader (`_rn_case_63` in scripts/modules/ast.phorm)
// has no AsmBlock node variant, so it reads purely to keep the cursor
// aligned -- a field it fails to consume is invisible in the asm node
// itself and instead corrupts every node AFTER it, arbitrarily far from
// the real defect. With this, a mismatch names the node and the exact
// byte delta.
//
// ASM_BLOCK only, deliberately: 4 bytes on every node of every kind to
// guard a format that is otherwise stable is not worth it. The same
// trick applies to any node kind that grows a habit of drifting.
static void writeAsmBlock(std::vector<uint8_t>& buf, const AsmBlockData& asmBlock,
                          AstSerializeContext& ctx) {
    const size_t lenPos = buf.size();
    writeU32(buf, 0);                 // placeholder, backpatched below
    writeU8(buf, static_cast<uint8_t>(asmBlock.mode));
    // Stack-local declarations (`local <type> name;`). Written before
    // constraints so a future extension can key constraint-side vreg
    // materialization off local-slot resolution during a single walk.
    writeU32(buf, static_cast<uint32_t>(asmBlock.locals.size()));
    for (const auto& l : asmBlock.locals) {
        writeSym(buf, l.name, ctx);
        writeSym(buf, l.typeName, ctx);
    }
    writeU32(buf, static_cast<uint32_t>(asmBlock.constraints.size()));
    for (const auto& c : asmBlock.constraints) {
        writeU8(buf, static_cast<uint8_t>(c.kind));
        writeAsmPhysReg(buf, c.physReg, ctx);
        writeNode(buf, c.valueExpr.get(), ctx);
        // byteCount rides only on MemRead / MemWrite. Written
        // unconditionally so the on-disk shape stays fixed-schema
        // (0 for the register-oriented kinds).
        writeU64(buf, static_cast<uint64_t>(c.byteCount));
    }
    writeU32(buf, static_cast<uint32_t>(asmBlock.instructions.size()));
    for (const auto& i : asmBlock.instructions) {
        writeSym(buf, i.opMnemonic, ctx);
        writeI32(buf, i.line);
        writeI32(buf, i.column);
        writeU8(buf, i.isLabelDef ? 1 : 0);  // `label:` marker.
        // The LOCK prefix. Dropping it here does NOT break the module --
        // the instruction still assembles and still runs, it is just not
        // ATOMIC any more, which surfaces only as lost updates under
        // contention. The interpreter's atomic handlers are atomic
        // regardless of the flag, so such a loss is JIT-only AND
        // module-only.
        writeU8(buf, i.hasLockPrefix ? 1 : 0);
        // The AVX-512 write mask and its zeroing: dropped, a masked op would write every lane.
        writeU8(buf, static_cast<uint8_t>(i.writeMask));
        writeU8(buf, i.zeroMasking ? 1 : 0);
        writeU32(buf, static_cast<uint32_t>(i.operands.size()));
        for (const auto& op : i.operands) writeAsmOperand(buf, op, ctx);
    }
    // Backpatch the framing length: everything after the length field
    // itself. Little-endian, matching writeU32.
    const size_t payload = buf.size() - lenPos - 4;
    if (payload > 0xFFFFFFFFull) {
        throw std::runtime_error(
            "ASM_BLOCK serialization: payload exceeds 4GB");
    }
    const uint32_t v = static_cast<uint32_t>(payload);
    buf[lenPos + 0] = static_cast<uint8_t>(v);
    buf[lenPos + 1] = static_cast<uint8_t>(v >> 8);
    buf[lenPos + 2] = static_cast<uint8_t>(v >> 16);
    buf[lenPos + 3] = static_cast<uint8_t>(v >> 24);
}

static std::unique_ptr<Node> readAsmBlock(const uint8_t* d, size_t& o, size_t sz,
                                          AstDeserializeContext& ctx) {
    // Framing check -- see the writer for why this is a length and not a
    // checksum. Verified against the actual cursor advance at the end, so a
    // field added to one side and not the other is caught HERE, naming the
    // byte delta, instead of corrupting later nodes.
    const uint32_t expectBytes = readU32(d, o, sz);
    const size_t payloadStart = o;
    AsmMode mode = static_cast<AsmMode>(readU8(d, o, sz));
    // Stack-local declarations, written before constraints.
    uint32_t ln_local = readU32(d, o, sz);
    std::vector<AsmLocal> locals;
    locals.reserve(ln_local);
    for (uint32_t i = 0; i < ln_local; ++i) {
        AsmLocal l;
        l.name     = readSym(d, o, sz, ctx);
        l.typeName = readSym(d, o, sz, ctx);
        locals.push_back(l);
    }
    uint32_t cn = readU32(d, o, sz);
    std::vector<AsmConstraint> cs;
    cs.reserve(cn);
    for (uint32_t i = 0; i < cn; ++i) {
        AsmConstraint c;
        c.kind      = static_cast<AsmConstraintKind>(readU8(d, o, sz));
        c.physReg   = readAsmPhysReg(d, o, sz, ctx);
        c.valueExpr = readNode(d, o, sz, ctx);
        // byteCount rides on every constraint slot (0 for
        // In / Out / Clobber).
        c.byteCount = static_cast<int64_t>(readU64(d, o, sz));
        cs.push_back(std::move(c));
    }
    uint32_t in = readU32(d, o, sz);
    std::vector<AsmInstr> is;
    is.reserve(in);
    for (uint32_t i = 0; i < in; ++i) {
        AsmInstr instr;
        instr.opMnemonic = readSym(d, o, sz, ctx);
        instr.line       = readI32(d, o, sz);
        instr.column     = readI32(d, o, sz);
        instr.isLabelDef = (readU8(d, o, sz) != 0);
        instr.hasLockPrefix = (readU8(d, o, sz) != 0);
        instr.writeMask = static_cast<int8_t>(readU8(d, o, sz));
        instr.zeroMasking = (readU8(d, o, sz) != 0);
        uint32_t opc     = readU32(d, o, sz);
        instr.operands.reserve(opc);
        for (uint32_t k = 0; k < opc; ++k) instr.operands.push_back(readAsmOperand(d, o, sz, ctx));
        is.push_back(std::move(instr));
    }
    if (o - payloadStart != expectBytes) {
        throw std::runtime_error(
            "ASM_BLOCK deserialization consumed " +
            std::to_string(o - payloadStart) + " bytes but the writer wrote " +
            std::to_string(expectBytes) +
            " -- the ASM_BLOCK reader and writer in ast_ser_des.cpp have "
            "drifted apart. Whatever field was added to one must be added "
            "to the other, in the same position, AND to _rn_case_63 in "
            "scripts/modules/ast.phorm.");
    }
    return Node::makeAsmBlock(mode, std::move(cs), std::move(is), std::move(locals));
}

// ============================================================================
// Node::serialize
// ============================================================================

void Node::serialize(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const {
    // A resolved expression-context GRAFT_DIRECTIVE (a `#literal` sigil
    // used as a value, e.g. a module-global `= {1: "a"}` map literal)
    // serializes as its EXPANSION, not the directive. Writing the
    // directive's sourceExpr (the comptime handler call) would make a
    // loaded .pmod re-reference a comptime-only handler at runtime —
    // "function body not linked" cross-module, or run it (leaking)
    // in-process. Serializing resolvedExpr keeps "serialized AST =
    // expanded AST" uniform and routes the value through the normal
    // init path. Unresolved directives (expansion failed) fall through
    // to the case below.
    if (kind == NodeKind::GRAFT_DIRECTIVE && graftDirective.resolvedExpr) {
        graftDirective.resolvedExpr->serialize(buf, ctx);
        return;
    }
    // Pre-order ordinal hook — the LSP writer uses this to stamp resolution
    // records into a parallel array. Default ctx impl is a no-op.
    ctx.noteSerializedNode(this);
    writeU8(buf, static_cast<uint8_t>(kind));
    writeI32(buf, line);
    writeI32(buf, column);
    if (ctx.includeEndPosition) {
        writeI32(buf, endLine);
        writeI32(buf, endColumn);
    }

    switch (kind) {
    case NodeKind::LITERAL:
        writeSym(buf, literal.value, ctx);
        writeType(buf, literal.type, ctx);
        break;
    case NodeKind::CHAR_LITERAL:
        writeSym(buf, charLiteral.value, ctx);
        break;
    case NodeKind::STRING_LITERAL:
        writeSym(buf, stringLiteral.value, ctx);
        break;
    case NodeKind::NULL_LITERAL:
        writeType(buf, nullLiteral.type, ctx);
        break;
    case NodeKind::BUFFER_LITERAL:
        writeNodeVec(buf, bufferLiteral.elements, ctx);
        writeType(buf, bufferLiteral.inferredType, ctx);
        break;
    case NodeKind::STRUCT_LITERAL:
        writeSym(buf, structLiteral.typeName, ctx);
        writeSym(buf, structLiteral.module, ctx);
        writeNodeVec(buf, structLiteral.fieldValues, ctx);
        writeType(buf, structLiteral.inferredType, ctx);
        break;
    case NodeKind::IDENTIFIER:
        writeSym(buf, identifier.name, ctx);
        writeSym(buf, identifier.module, ctx);
        writeType(buf, identifier.inferredType, ctx);
        writeU8(buf, identifier.isFunctionRef ? 1 : 0);
        writeU8(buf, static_cast<uint8_t>(identifier.explicitTypeArgs.size()));
        for (auto t : identifier.explicitTypeArgs) writeType(buf, t, ctx);
        break;
    case NodeKind::UNARY:
        writeSym(buf, unary.lexeme, ctx);
        writeNode(buf, unary.operand.get(), ctx);
        writeType(buf, unary.inferredType, ctx);
        // The POSITION, which decides which overload this resolves to. An imported
        // body that lost it would re-resolve `x!` as a prefix `!`.
        writeU8(buf, unary.postfix ? 1 : 0);
        writeOperatorQualifier(buf, unary.qualifier, ctx);
        break;
    case NodeKind::BINARY:
        writeSym(buf, binary.lexeme, ctx);
        writeNode(buf, binary.left.get(), ctx);
        writeNode(buf, binary.right.get(), ctx);
        writeType(buf, binary.inferredType, ctx);
        writeOperatorQualifier(buf, binary.qualifier, ctx);
        break;
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC:
        writeSym(buf, incDec.op, ctx);
        writeNode(buf, incDec.operand.get(), ctx);
        writeType(buf, incDec.inferredType, ctx);
        break;
    case NodeKind::CALL:
        writeNode(buf, call.callee.get(), ctx);
        writeNodeVec(buf, call.args, ctx);
        writeType(buf, call.inferredType, ctx);
        writeU8(buf, call.isConstructorCall ? 1 : 0);
        writeType(buf, call.constructedType, ctx);
        writeSym(buf, call.moduleQualifier, ctx);
        break;
    case NodeKind::INDEX:
        writeNode(buf, index.array.get(), ctx);
        writeNodeVec(buf, index.indices, ctx);
        writeType(buf, index.inferredType, ctx);
        break;
    case NodeKind::MEMBER_ACCESS:
        writeNode(buf, memberAccess.object.get(), ctx);
        writeSym(buf, memberAccess.member, ctx);
        writeType(buf, memberAccess.inferredType, ctx);
        // Member-name splice carrier — round-trips through .pmod
        // so a quote body containing `obj.$f` / `obj.#f` survives
        // module load. Null in the common case (no splice).
        writeNode(buf, memberAccess.memberExpr.get(), ctx);
        break;
    case NodeKind::LAMBDA:
        writeSymVec(buf, lambda.names, ctx);
        writeType(buf, lambda.type, ctx);
        writeNode(buf, lambda.body.get(), ctx);
        break;
    case NodeKind::CLOSURE:
        writeSymVec(buf, closure->paramNames, ctx);
        writeType(buf, closure->type, ctx);
        writeNode(buf, closure->body.get(), ctx);
        writeSymVec(buf, closure->capturedNames, ctx);
        writeTypeVec(buf, closure->capturedTypes, ctx);
        break;
    case NodeKind::COROUTINE_LITERAL:
        writeSymVec(buf, coroutineLiteral->paramNames, ctx);
        writeType(buf, coroutineLiteral->type, ctx);
        writeType(buf, coroutineLiteral->yieldType, ctx);
        writeType(buf, coroutineLiteral->messageType, ctx);
        writeNode(buf, coroutineLiteral->body.get(), ctx);
        writeSymVec(buf, coroutineLiteral->capturedNames, ctx);
        writeTypeVec(buf, coroutineLiteral->capturedTypes, ctx);
        break;
    case NodeKind::BLOCK_EXPR:
        writeNodeVec(buf, blockExpr.statements, ctx);
        writeType(buf, blockExpr.resultType, ctx);
        break;
    case NodeKind::ENUM_VARIANT_EXPR:
        writeSym(buf, enumVariantExpr.enumName, ctx);
        writeSym(buf, enumVariantExpr.variantName, ctx);
        writeSym(buf, enumVariantExpr.module, ctx);
        writeNode(buf, enumVariantExpr.payload.get(), ctx);
        writeType(buf, enumVariantExpr.inferredType, ctx);
        writeType(buf, enumVariantExpr.enumType, ctx);
        buf.push_back(enumVariantExpr.emptyConstruct ? 1 : 0);
        break;
    case NodeKind::CAST_EXPR:
        writeType(buf, castExpr.targetType, ctx);
        writeNode(buf, castExpr.operand.get(), ctx);
        writeType(buf, castExpr.inferredType, ctx);
        break;
    case NodeKind::IF_EXPR:
        writeNode(buf, ifExpr.condition.get(), ctx);
        writeNode(buf, ifExpr.thenBranch.get(), ctx);
        writeNode(buf, ifExpr.elseBranch.get(), ctx);
        writeType(buf, ifExpr.resultType, ctx);
        break;
    case NodeKind::SPAWN_EXPR:
        writeNode(buf, spawnExpr.actorExpr.get(), ctx);
        writeNodeVec(buf, spawnExpr.args, ctx);
        writeType(buf, spawnExpr.inferredType, ctx);
        writeI32(buf, spawnExpr.stackSizeKB);
        break;
    case NodeKind::SELF_EXPR:
        writeType(buf, selfExpr.inferredType, ctx);
        break;
    case NodeKind::MOVE_EXPR:
        writeNode(buf, moveExpr.value.get(), ctx);
        writeType(buf, moveExpr.inferredType, ctx);
        break;
    default:
        serializeStmtKinds(buf, ctx);
    }
}

void Node::serializeStmtKinds(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const {
    switch (kind) {
    case NodeKind::EXPR_STMT:
        writeNode(buf, exprStmt.expr.get(), ctx);
        break;
    case NodeKind::VAR_DECL:
        writeType(buf, varDecl.typeInfo, ctx);
        writeSym(buf, varDecl.name, ctx);
        writeU8(buf, varDecl.isConst ? 1 : 0);
        writeU8(buf, varDecl.noInit ? 1 : 0);   // `= noinit` opt-out (WIRE PARITY: ast.phorm)
        writeU8(buf, varDecl.extendTemporaries ? 1 : 0);   // (WIRE PARITY: ast.phorm)
        writeNode(buf, varDecl.init.get(), ctx);
        // Splice carriers — round-trip so a `quote { $T $name; }` body
        // survives pmod load. Without these, the deserialized template
        // body diverges from the IR-baked content hash and
        // __syn_instantiate misses on lookup.
        writeNode(buf, varDecl.nameExpr.get(), ctx);
        writeNode(buf, varDecl.typeExpr.get(), ctx);
        break;
    case NodeKind::BLOCK:
        writeNodeVec(buf, block.statements, ctx);
        // Non-empty only on the arm block of a struct-body `#if`, but written
        // unconditionally: the reader cannot tell which shape a BLOCK is, and a
        // length-prefixed empty list costs 4 bytes.
        writeAliasVec(buf, block.typeAliases, ctx);
        break;
    case NodeKind::FUNCTION_DECL:
        writeSym(buf, functionDecl->name, ctx);
        writeType(buf, functionDecl->type, ctx);
        writeSymVec(buf, functionDecl->paramNames, ctx);
        writeNode(buf, this == ctx.omitBodyOf ? nullptr : functionDecl->body.get(), ctx);
        writeU8(buf, functionDecl->isOperator ? 1 : 0);
        writeU8(buf, static_cast<uint8_t>(functionDecl->fixity));
        writeSymVec(buf, functionDecl->typeParams, ctx);
        writeSymVec(buf, functionDecl->valueParams, ctx);
        writeU8(buf, functionDecl->isInline ? 1 : 0);
        // Both halves of the pair, or the missing one is silently dropped across a pmod
        // and the directive does nothing on any IMPORTED module, with no diagnostic.
        writeU8(buf, functionDecl->noInline ? 1 : 0);
        // Likewise: lost here, an imported function's #nodiscard would warn nowhere.
        writeU8(buf, functionDecl->noDiscard ? 1 : 0);
        writeU8(buf, functionDecl->deleted ? 1 : 0);
        // Splice carriers — round-trip so a quote-body
        // `function $name(T $p) -> R { ... }` template survives pmod
        // load. nameExpr contributes to astHash (template-hash
        // mismatch on miss); paramNameExprs doesn't affect the hash
        // but its absence breaks the apply-time fill stamping for
        // param-name positions. Both written / read as optional.
        writeNode(buf, functionDecl->nameExpr.get(), ctx);
        writeU32(buf, static_cast<uint32_t>(functionDecl->paramNameExprs.size()));
        for (const auto& pe : functionDecl->paramNameExprs) {
            writeNode(buf, pe.get(), ctx);
        }
        // Type splices in the signature, likewise.
        writeNode(buf, functionDecl->returnTypeExpr.get(), ctx);
        writeU32(buf, static_cast<uint32_t>(functionDecl->paramTypeExprs.size()));
        for (const auto& te : functionDecl->paramTypeExprs) {
            writeNode(buf, te.get(), ctx);
        }
        break;
    case NodeKind::EXTERN_DECL:
        writeSym(buf, externDecl.name, ctx);
        writeSym(buf, externDecl.alias, ctx);
        writeType(buf, externDecl.type, ctx);
        writeSym(buf, externDecl.libraryPath, ctx);
        writeU8(buf, externDecl.isVariadic ? 1 : 0);
        break;
    case NodeKind::ENUM_DECL: {
        writeSym(buf, enumDecl->name, ctx);
        writeType(buf, enumDecl->tagType, ctx);
        writeU32(buf, static_cast<uint32_t>(enumDecl->variants.size()));
        for (const auto& v : enumDecl->variants) {
            writeSym(buf, v.name, ctx);
            writeType(buf, v.payloadType, ctx);
        }
        writeSymVec(buf, enumDecl->typeParams, ctx);
        break;
    }
    case NodeKind::STRUCT_DECL: {
        writeSym(buf, structDecl->name, ctx);
        // Per-field AST nodes — the AST-side carrier (FIELD_DECL has
        // its own serialization that writes name + type + optional
        // nameExpr). The runtime-side flat field table lives on the
        // registered TypeInfo and gets rebuilt on the reader side from
        // these FIELD_DECL nodes; it doesn't go through pmod itself.
        // Use writeNodeVec (no per-element present-byte) so the wire
        // format mirrors `_read_node_vec` on the Phorm-side reader.
        writeNodeVec(buf, structDecl->fieldDecls, ctx);
        writeSymVec(buf, structDecl->typeParams, ctx);
        // Scoped type aliases
        writeAliasVec(buf, structDecl->typeAliases, ctx);
        // Optional struct-name splice carrier.
        writeNode(buf, structDecl->nameExpr.get(), ctx);
        break;
    }
    case NodeKind::RETURN_STMT:
    case NodeKind::CALLER_RETURN_STMT:
        writeNode(buf, returnStmt.value.get(), ctx);
        break;
    case NodeKind::IF_STMT:
        writeNode(buf, ifStmt.condition.get(), ctx);
        writeNode(buf, ifStmt.thenBranch.get(), ctx);
        writeNode(buf, ifStmt.elseBranch.get(), ctx);
        break;
    case NodeKind::WHILE_STMT:
        writeNode(buf, whileStmt.condition.get(), ctx);
        writeNode(buf, whileStmt.body.get(), ctx);
        break;
    case NodeKind::DO_STMT:
        writeNode(buf, doStmt.condition.get(), ctx);
        writeNode(buf, doStmt.body.get(), ctx);
        break;
    case NodeKind::FOR_STMT:
        writeNode(buf, forStmt.init.get(), ctx);
        writeNode(buf, forStmt.condition.get(), ctx);
        writeNode(buf, forStmt.increment.get(), ctx);
        writeNode(buf, forStmt.body.get(), ctx);
        break;
    case NodeKind::RANGE_FOR_STMT:
        writeNode(buf, rangeForStmt.start.get(), ctx);
        writeNode(buf, rangeForStmt.end.get(), ctx);
        writeU8(buf, rangeForStmt.inclusive ? 1 : 0);
        writeSym(buf, rangeForStmt.varName, ctx);
        writeType(buf, rangeForStmt.loopVarType, ctx);
        writeNode(buf, rangeForStmt.body.get(), ctx);
        break;
    case NodeKind::BREAK_STMT:
        writeSym(buf, breakStmt.label, ctx);
        writeNode(buf, breakStmt.value.get(), ctx);
        break;
    case NodeKind::CONTINUE_STMT:
        writeSym(buf, continueStmt.label, ctx);
        break;
    case NodeKind::WITH_STMT:
        writeNode(buf, withStmt.object.get(), ctx);
        writeNode(buf, withStmt.body.get(), ctx);
        break;
    case NodeKind::FOREACH_STMT:
        writeNode(buf, forEachStmt->source.get(), ctx);
        writeSym(buf, forEachStmt->elementName, ctx);
        writeSym(buf, forEachStmt->indexName, ctx);
        writeU8(buf, forEachStmt->hasIndex ? 1 : 0);
        writeU8(buf, forEachStmt->isConst ? 1 : 0);
        writeNode(buf, forEachStmt->body.get(), ctx);
        writeType(buf, forEachStmt->inferredEntryType, ctx);
        break;
    case NodeKind::SWITCH_STMT: {
        writeNode(buf, switchStmt.expr.get(), ctx);
        writeCaseClauses(buf, switchStmt.cases, ctx);
        break;
    }
    case NodeKind::FALLTHROUGH_STMT:
        // No fields
        break;
    case NodeKind::COROUTINE_FUNCTION_DECL:
        writeSym(buf, coroutineFunctionDecl->name, ctx);
        writeType(buf, coroutineFunctionDecl->type, ctx);
        writeType(buf, coroutineFunctionDecl->yieldType, ctx);
        writeType(buf, coroutineFunctionDecl->messageType, ctx);
        writeSymVec(buf, coroutineFunctionDecl->paramNames, ctx);
        writeNode(buf, coroutineFunctionDecl->body.get(), ctx);
        break;
    case NodeKind::YIELD_STMT:
        writeNode(buf, yieldStmt.value.get(), ctx);
        break;
    case NodeKind::GLOBAL_VAR_DECL:
        writeType(buf, globalVarDecl.typeInfo, ctx);
        writeSym(buf, globalVarDecl.name, ctx);
        writeU8(buf, globalVarDecl.isConst ? 1 : 0);
        writeU8(buf, globalVarDecl.isThreadlocal ? 1 : 0);
        writeNode(buf, globalVarDecl.init.get(), ctx);
        break;
    case NodeKind::ACTOR_FUNCTION_DECL:
        writeSym(buf, actorFunctionDecl->name, ctx);
        writeType(buf, actorFunctionDecl->type, ctx);
        writeType(buf, actorFunctionDecl->messageType, ctx);
        writeSymVec(buf, actorFunctionDecl->paramNames, ctx);
        writeNode(buf, actorFunctionDecl->body.get(), ctx);
        break;
    default:
        serializeMetaKinds(buf, ctx);
    }
    // A loop's `name:`, last in its record (ast.phorm's decoder reads it there too).
    if (const_cast<Node*>(this)->loopLabel()) writeSym(buf, loopLabelOf(), ctx);
}

void Node::serializeMetaKinds(std::vector<uint8_t>& buf, AstSerializeContext& ctx) const {
    switch (kind) {
    case NodeKind::IMPORT_DECL:
        writeSym(buf, importDecl.modulePath, ctx);
        writeSym(buf, importDecl.alias, ctx);
        break;
    case NodeKind::EXPORT_DECL:
        writeNode(buf, exportDecl.declaration.get(), ctx);
        break;
    case NodeKind::RUN_EXPR:
        writeNode(buf, runExpr.body.get(), ctx);
        writeType(buf, runExpr.inferredType, ctx);
        break;
    case NodeKind::ASSERT_DIRECTIVE:
        writeNode(buf, assertDirective.condition.get(), ctx);
        writeSym(buf, assertDirective.message, ctx);
        break;
    case NodeKind::COMPTIME_IF:
        writeNode(buf, comptimeIf.condition.get(), ctx);
        writeNode(buf, comptimeIf.thenBranch.get(), ctx);
        writeNode(buf, comptimeIf.elseBranch.get(), ctx);
        break;
    case NodeKind::COMPTIME_SWITCH: {
        writeNode(buf, comptimeSwitch.expr.get(), ctx);
        writeCaseClauses(buf, comptimeSwitch.cases, ctx);
        break;
    }
    case NodeKind::TYPESUFFIX_DECL:
        writeSym(buf, typeSuffixDecl->binderName, ctx);
        writeSymVec(buf, typeSuffixDecl->suffixTokens, ctx);
        writeType(buf, typeSuffixDecl->rhsType, ctx);
        writeSym(buf, typeSuffixDecl->module, ctx);
        break;
    // Macro kernel. Lazy-expansion shape — the type-checker normally
    // replaces QUOTE/GRAFT nodes with their expansions before
    // serialization, but emit the payload to keep .pmod / LSP-blob
    // layout consistent if a stage hits the writer.
    case NodeKind::QUOTE_EXPR: {
        writeNode(buf, quoteExpr->body.get(), ctx);
        // The fills travel WITH the body, and they have to: the body written
        // above is the POST-collection one -- collectSplices has already moved
        // each placeholder's operand out into fillExprs and left the
        // SPLICE_EXPR's own `expr` null (see the SPLICE_EXPR case below, which
        // says so). Writing the body alone would be lossy in a way no reader
        // could repair: re-running collection on load harvests nulls rather
        // than re-deriving anything.
        //
        // Reached whenever a function holding a `quote` is exported for
        // inlining, which is ordinary for a macro handler.
        uint32_t fc = static_cast<uint32_t>(quoteExpr->fillExprs.size());
        writeU32(buf, fc);
        for (uint32_t i = 0; i < fc; i++) {
            writeNode(buf, quoteExpr->fillExprs[i].get(), ctx);
        }
        // Separate counts rather than one: IRGen reads these defensively
        // (`fi < modes.size() ? ... : Identity`), so they are not required to
        // be the same length as fillExprs and the format should not assume it.
        uint32_t lc = static_cast<uint32_t>(quoteExpr->isListSplice.size());
        writeU32(buf, lc);
        for (uint32_t i = 0; i < lc; i++) {
            writeU8(buf, quoteExpr->isListSplice[i] ? 1 : 0);
        }
        uint32_t mc = static_cast<uint32_t>(quoteExpr->modes.size());
        writeU32(buf, mc);
        for (uint32_t i = 0; i < mc; i++) {
            writeU8(buf, static_cast<uint8_t>(quoteExpr->modes[i]));
        }
        writeU8(buf, quoteExpr->splicesCollected ? 1 : 0);
        break;
    }
    case NodeKind::SPLICE_EXPR:
        // `slot` is stamped by TypeChecker::collectSplices and must
        // round-trip; without it the content hash (which includes slot)
        // shifts after pmod load and `__syn_instantiate` can't find the
        // body. The inner expr is null in template-position (moved out
        // into fillExprs) but we serialize it for non-template positions.
        // `mode` distinguishes Identity ($x) from the conversion modes
        // used by the # sigil family — applyFills routes on it.
        writeI32(buf, spliceExpr.slot);
        writeU8(buf, static_cast<uint8_t>(spliceExpr.mode));
        writeNode(buf, spliceExpr.expr.get(), ctx);
        break;
    case NodeKind::SPLICE_LIST_EXPR:
        writeI32(buf, spliceListExpr.slot);
        writeU8(buf, static_cast<uint8_t>(spliceListExpr.mode));
        writeNode(buf, spliceListExpr.expr.get(), ctx);
        break;
    case NodeKind::GRAFT_DIRECTIVE:
        writeNode(buf, graftDirective.sourceExpr.get(), ctx);
        break;
    case NodeKind::TYPE_REF:
        // Just the carried type. Cross-process: writeType translates the
        // per-process TypeInfo* through ctx so the reader can resolve it
        // in its own type registry. astHash hashes by type->name so the
        // strip-and-hash invariant holds without extra work here.
        writeType(buf, typeRef.type, ctx);
        break;
    case NodeKind::FIELD_DECL:
        writeSym(buf, fieldDecl.name, ctx);
        writeType(buf, fieldDecl.typeInfo, ctx);
        writeNode(buf, fieldDecl.nameExpr.get(), ctx);
        writeNode(buf, fieldDecl.typeExpr.get(), ctx);
        break;
    case NodeKind::TYPE_APPLY:
        writeSym(buf, typeApply.templateName, ctx);
        writeSym(buf, typeApply.templateModule, ctx);
        writeNodeVec(buf, typeApply.typeArgs, ctx);
        break;
    case NodeKind::DECORATOR_DECL:
        writeNode(buf, decoratorDecl.decoratorExpr.get(), ctx);
        writeNode(buf, decoratorDecl.decoratedDecl.get(), ctx);
        break;
    case NodeKind::ASM_BLOCK:
        writeAsmBlock(buf, *asmBlock, ctx);
        break;
    case NodeKind::ERROR_NODE:
        // Error-recovery placeholder — no payload beyond kind + position.
        break;
    default:
        throw std::runtime_error("Node::serialize: unhandled NodeKind " + std::to_string((int)kind));
    }
}

// ============================================================================
// Node::deserialize
// ============================================================================

std::unique_ptr<Node> Node::deserialize(const uint8_t* d, size_t& o, size_t sz, AstDeserializeContext& ctx) {
    auto nk = static_cast<NodeKind>(readU8(d, o, sz));
    int ln = readI32(d, o, sz);
    int col = readI32(d, o, sz);
    int endLn = 0;
    int endCol = 0;
    if (ctx.includeEndPosition) {
        endLn = readI32(d, o, sz);
        endCol = readI32(d, o, sz);
    }

    std::unique_ptr<Node> result;

    switch (nk) {
    case NodeKind::LITERAL: {
        auto val = readSym(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        result = makeLiteral(val, type);
        break;
    }
    case NodeKind::CHAR_LITERAL: {
        auto val = readSym(d, o, sz, ctx);
        result = makeCharLiteral(val);
        break;
    }
    case NodeKind::STRING_LITERAL: {
        auto val = readSym(d, o, sz, ctx);
        result = makeStringLiteral(val);
        break;
    }
    case NodeKind::NULL_LITERAL: {
        auto type = readType(d, o, sz, ctx);
        result = makeNullLiteral(type);
        break;
    }
    case NodeKind::BUFFER_LITERAL: {
        auto elems = readNodeVec(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeBufferLiteral(std::move(elems), infType);
        break;
    }
    case NodeKind::STRUCT_LITERAL: {
        auto typeName = readSym(d, o, sz, ctx);
        auto module = readSym(d, o, sz, ctx);
        auto fieldVals = readNodeVec(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeStructLiteral(typeName, std::move(fieldVals), infType, module);
        break;
    }
    case NodeKind::IDENTIFIER: {
        auto name = readSym(d, o, sz, ctx);
        auto mod = readSym(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        bool isFuncRef = readU8(d, o, sz) != 0;
        uint8_t numTypeArgs = readU8(d, o, sz);
        result = makeIdentifier(name);
        result->identifier.module = mod;
        result->identifier.inferredType = infType;
        result->identifier.isFunctionRef = isFuncRef;
        for (uint8_t i = 0; i < numTypeArgs; ++i)
            result->identifier.explicitTypeArgs.push_back(readType(d, o, sz, ctx));
        break;
    }
    case NodeKind::UNARY: {
        auto lexeme = readSym(d, o, sz, ctx);
        auto operand = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        bool postfix = readU8(d, o, sz) != 0;
        auto qualifier = readOperatorQualifier(d, o, sz, ctx);
        result = makeUnary(lexeme, std::move(operand));
        result->unary.inferredType = infType;
        result->unary.postfix = postfix;
        result->unary.qualifier = qualifier;
        break;
    }
    case NodeKind::BINARY: {
        auto lexeme = readSym(d, o, sz, ctx);
        auto left = readNode(d, o, sz, ctx);
        auto right = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        auto qualifier = readOperatorQualifier(d, o, sz, ctx);
        result = makeBinary(lexeme, std::move(left), std::move(right));
        result->binary.inferredType = infType;
        result->binary.qualifier = qualifier;
        break;
    }
    case NodeKind::PREFIX_INC_DEC:
    case NodeKind::SUFFIX_INC_DEC: {
        auto op = readSym(d, o, sz, ctx);
        auto operand = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = nk == NodeKind::PREFIX_INC_DEC ? makePrefixIncDec(op, std::move(operand))
                                                : makeSuffixIncDec(op, std::move(operand));
        result->incDec.inferredType = infType;
        break;
    }
    case NodeKind::CALL: {
        auto callee = readNode(d, o, sz, ctx);
        auto args = readNodeVec(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        bool isCtor = readU8(d, o, sz) != 0;
        auto ctorType = readType(d, o, sz, ctx);
        ISymbol qual = readSym(d, o, sz, ctx);
        result = makeCall(std::move(callee), std::move(args));
        result->call.inferredType = infType;
        result->call.isConstructorCall = isCtor;
        result->call.constructedType = ctorType;
        result->call.moduleQualifier = qual;
        break;
    }
    case NodeKind::INDEX: {
        auto arr = readNode(d, o, sz, ctx);
        auto indices = readNodeVec(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeIndex(std::move(arr), std::move(indices));
        result->index.inferredType = infType;
        break;
    }
    case NodeKind::MEMBER_ACCESS: {
        auto obj = readNode(d, o, sz, ctx);
        auto member = readSym(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        auto memberExpr = readNode(d, o, sz, ctx);
        result = makeMemberAccess(std::move(obj), member);
        result->memberAccess.inferredType = infType;
        if (memberExpr) result->memberAccess.memberExpr = std::move(memberExpr);
        break;
    }
    case NodeKind::LAMBDA: {
        auto names = readSymVec(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeLambda(std::move(names), type, std::move(body));
        break;
    }
    case NodeKind::CLOSURE: {
        auto paramNames = readSymVec(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        auto captNames = readSymVec(d, o, sz, ctx);
        auto captTypes = readTypeVec(d, o, sz, ctx);
        result = makeClosure(std::move(paramNames), type, std::move(body));
        result->closure->capturedNames = std::move(captNames);
        result->closure->capturedTypes = std::move(captTypes);
        break;
    }
    case NodeKind::COROUTINE_LITERAL: {
        auto paramNames = readSymVec(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto yieldType = readType(d, o, sz, ctx);
        auto msgType = readType(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        auto captNames = readSymVec(d, o, sz, ctx);
        auto captTypes = readTypeVec(d, o, sz, ctx);
        result = makeCoroutineLiteral(std::move(paramNames), type, yieldType, msgType, std::move(body));
        result->coroutineLiteral->capturedNames = std::move(captNames);
        result->coroutineLiteral->capturedTypes = std::move(captTypes);
        break;
    }
    case NodeKind::BLOCK_EXPR: {
        auto stmts = readNodeVec(d, o, sz, ctx);
        auto resType = readType(d, o, sz, ctx);
        result = makeBlockExpr(std::move(stmts));
        result->blockExpr.resultType = resType;
        break;
    }
    case NodeKind::ENUM_VARIANT_EXPR: {
        auto enumName = readSym(d, o, sz, ctx);
        auto varName = readSym(d, o, sz, ctx);
        auto module = readSym(d, o, sz, ctx);
        auto payload = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        auto enumType = readType(d, o, sz, ctx);
        auto emptyConstruct = readU8(d, o, sz);
        result = makeEnumVariantExpr(enumName, varName, std::move(payload), module);
        result->enumVariantExpr.inferredType = infType;
        result->enumVariantExpr.enumType = enumType;
        result->enumVariantExpr.emptyConstruct = (emptyConstruct != 0);
        break;
    }
    case NodeKind::CAST_EXPR: {
        auto targetType = readType(d, o, sz, ctx);
        auto operand = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeCastExpr(targetType, std::move(operand));
        result->castExpr.inferredType = infType;
        break;
    }
    case NodeKind::IF_EXPR: {
        auto cond = readNode(d, o, sz, ctx);
        auto thenBr = readNode(d, o, sz, ctx);
        auto elseBr = readNode(d, o, sz, ctx);
        auto resType = readType(d, o, sz, ctx);
        result = makeIfExpr(std::move(cond), std::move(thenBr), std::move(elseBr));
        result->ifExpr.resultType = resType;
        break;
    }
    case NodeKind::SPAWN_EXPR: {
        auto actorExpr = readNode(d, o, sz, ctx);
        auto args = readNodeVec(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        int32_t stackKB = readI32(d, o, sz);
        result = makeSpawnExpr(std::move(actorExpr), std::move(args), stackKB);
        result->spawnExpr.inferredType = infType;
        break;
    }
    case NodeKind::SELF_EXPR: {
        auto infType = readType(d, o, sz, ctx);
        result = makeSelfExpr();
        result->selfExpr.inferredType = infType;
        break;
    }
    case NodeKind::MOVE_EXPR: {
        auto value = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeMoveExpr(std::move(value));
        result->moveExpr.inferredType = infType;
        break;
    }
    default:
        result = deserializeStmtKinds(nk, d, o, sz, ctx);
        break;
    }

    result->line = ln;
    result->column = col;
    result->sourceId = ctx.sourceId;
    if (ctx.includeEndPosition) {
        result->endLine = endLn;
        result->endColumn = endCol;
    } else {
        // No end was written: a point at the start, not a span ending on line 0.
        result->endLine = ln;
        result->endColumn = col;
    }
    return result;
}

std::unique_ptr<Node> Node::deserializeStmtKinds(NodeKind nk, const uint8_t* d, size_t& o,
                                                 size_t sz, AstDeserializeContext& ctx) {
    std::unique_ptr<Node> result;
    switch (nk) {
    case NodeKind::EXPR_STMT: {
        auto expr = readNode(d, o, sz, ctx);
        result = makeExprStmt(std::move(expr));
        break;
    }
    case NodeKind::VAR_DECL: {
        auto typeInfo = readType(d, o, sz, ctx);
        auto name = readSym(d, o, sz, ctx);
        bool isConst = readU8(d, o, sz) != 0;
        bool noInit = readU8(d, o, sz) != 0;   // `= noinit` opt-out (WIRE PARITY: ast.phorm)
        bool extendTemporaries = readU8(d, o, sz) != 0;   // (WIRE PARITY: ast.phorm)
        auto init = readNode(d, o, sz, ctx);
        auto nameExpr = readNode(d, o, sz, ctx);
        auto typeExpr = readNode(d, o, sz, ctx);
        result = makeVarDecl(typeInfo, name, isConst, std::move(init));
        result->varDecl.noInit = noInit;
        result->varDecl.extendTemporaries = extendTemporaries;
        if (nameExpr) result->varDecl.nameExpr = std::move(nameExpr);
        if (typeExpr) result->varDecl.typeExpr = std::move(typeExpr);
        break;
    }
    case NodeKind::BLOCK: {
        auto stmts = readNodeVec(d, o, sz, ctx);
        result = makeBlock(std::move(stmts));
        result->block.typeAliases = readAliasVec(d, o, sz, ctx);
        break;
    }
    case NodeKind::FUNCTION_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto paramNames = readSymVec(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        bool isOperator = readU8(d, o, sz) != 0;
        auto fixity = static_cast<Fixity>(readU8(d, o, sz));
        auto typeParams = readSymVec(d, o, sz, ctx);
        auto valueParams = readSymVec(d, o, sz, ctx);
        bool isInline = readU8(d, o, sz) != 0;
        bool noInline = readU8(d, o, sz) != 0;
        bool noDiscard = readU8(d, o, sz) != 0;
        bool deleted = readU8(d, o, sz) != 0;
        auto nameExpr = readNode(d, o, sz, ctx);
        uint32_t pec = readU32(d, o, sz);
        std::vector<std::unique_ptr<Node>> paramNameExprs;
        paramNameExprs.reserve(pec);
        for (uint32_t i = 0; i < pec; ++i) {
            paramNameExprs.push_back(readNode(d, o, sz, ctx));
        }
        auto returnTypeExpr = readNode(d, o, sz, ctx);
        uint32_t ptc = readU32(d, o, sz);
        std::vector<std::unique_ptr<Node>> paramTypeExprs;
        paramTypeExprs.reserve(ptc);
        for (uint32_t i = 0; i < ptc; ++i) {
            paramTypeExprs.push_back(readNode(d, o, sz, ctx));
        }
        if (isOperator) {
            result = makeOperatorDecl(name, type, std::move(paramNames), std::move(body), fixity);
        } else {
            result = makeFunctionDecl(name, type, std::move(paramNames), std::move(body));
        }
        result->functionDecl->typeParams = std::move(typeParams);
        result->functionDecl->valueParams = std::move(valueParams);
        result->functionDecl->isInline = isInline;
        result->functionDecl->noInline = noInline;
        result->functionDecl->noDiscard = noDiscard;
        result->functionDecl->deleted = deleted;
        if (nameExpr) result->functionDecl->nameExpr = std::move(nameExpr);
        // Only attach the parallel vector if any entry is non-null
        // (mirrors parseFunctionPreamble's "skip empty" rule).
        bool anyPe = false;
        for (const auto& pe : paramNameExprs) { if (pe) { anyPe = true; break; } }
        if (anyPe) result->functionDecl->paramNameExprs = std::move(paramNameExprs);
        if (returnTypeExpr) result->functionDecl->returnTypeExpr = std::move(returnTypeExpr);
        bool anyTe = false;
        for (const auto& te : paramTypeExprs) { if (te) { anyTe = true; break; } }
        if (anyTe) result->functionDecl->paramTypeExprs = std::move(paramTypeExprs);
        break;
    }
    case NodeKind::EXTERN_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto alias = readSym(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto libPath = readSym(d, o, sz, ctx);
        bool isVariadic = false;
        if (o < sz) isVariadic = readU8(d, o, sz) != 0;
        result = makeExternDecl(name, type, libPath, alias, isVariadic);
        break;
    }
    case NodeKind::ENUM_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto tagType = readType(d, o, sz, ctx);
        uint32_t varCount = readU32(d, o, sz);
        std::vector<Variant> variants;
        variants.reserve(varCount);
        for (uint32_t i = 0; i < varCount; i++) {
            Variant v;
            v.name = readSym(d, o, sz, ctx);
            v.payloadType = readType(d, o, sz, ctx);
            variants.push_back(v);
        }
        auto typeParams = readSymVec(d, o, sz, ctx);
        result = makeEnumDecl(name, tagType, std::move(variants));
        result->enumDecl->typeParams = std::move(typeParams);
        break;
    }
    case NodeKind::STRUCT_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto fieldDecls = readNodeVec(d, o, sz, ctx);
        auto typeParams = readSymVec(d, o, sz, ctx);
        std::vector<std::pair<ISymbol, TypeInfo::ConstPointer>> typeAliases;
        if (o < sz) typeAliases = readAliasVec(d, o, sz, ctx);
        // Optional struct-name splice carrier. A pmod without this entry
        // exhausts the byte stream before this point (the compiler hash
        // changes with each compiler build, so a mismatched pmod
        // auto-recompiles rather than wire-failing).
        auto nameExpr = (o < sz) ? readNode(d, o, sz, ctx) : nullptr;
        result = makeStructDecl(name);
        result->structDecl->typeParams = std::move(typeParams);
        result->structDecl->typeAliases = std::move(typeAliases);
        result->structDecl->fieldDecls = std::move(fieldDecls);
        result->structDecl->nameExpr = std::move(nameExpr);
        break;
    }
    case NodeKind::RETURN_STMT: {
        auto value = readNode(d, o, sz, ctx);
        result = makeReturnStmt(std::move(value));
        break;
    }
    case NodeKind::CALLER_RETURN_STMT: {
        auto value = readNode(d, o, sz, ctx);
        result = makeCallerReturnStmt(std::move(value));
        break;
    }
    case NodeKind::IF_STMT: {
        auto cond = readNode(d, o, sz, ctx);
        auto thenBr = readNode(d, o, sz, ctx);
        auto elseBr = readNode(d, o, sz, ctx);
        result = makeIfStmt(std::move(cond), std::move(thenBr), std::move(elseBr));
        break;
    }
    case NodeKind::WHILE_STMT: {
        auto cond = readNode(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeWhileStmt(std::move(cond), std::move(body));
        break;
    }
    case NodeKind::DO_STMT: {
        auto cond = readNode(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeDoStmt(std::move(cond), std::move(body));
        break;
    }
    case NodeKind::FOR_STMT: {
        auto init = readNode(d, o, sz, ctx);
        auto cond = readNode(d, o, sz, ctx);
        auto incr = readNode(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeForStmt(std::move(init), std::move(cond), std::move(incr), std::move(body));
        break;
    }
    case NodeKind::RANGE_FOR_STMT: {
        auto start = readNode(d, o, sz, ctx);
        auto end = readNode(d, o, sz, ctx);
        bool inclusive = readU8(d, o, sz) != 0;
        auto varName = readSym(d, o, sz, ctx);
        auto loopType = readType(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeRangeForStmt(std::move(start), std::move(end), inclusive, varName, std::move(body));
        result->rangeForStmt.loopVarType = loopType;
        break;
    }
    case NodeKind::BREAK_STMT: {
        auto label = readSym(d, o, sz, ctx);
        auto value = readNode(d, o, sz, ctx);
        result = makeBreakStmt(label, std::move(value));
        break;
    }
    case NodeKind::CONTINUE_STMT: {
        auto label = readSym(d, o, sz, ctx);
        result = makeContinueStmt(label);
        break;
    }
    case NodeKind::WITH_STMT: {
        auto obj = readNode(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeWithStmt(std::move(obj), std::move(body));
        break;
    }
    case NodeKind::FOREACH_STMT: {
        auto source = readNode(d, o, sz, ctx);
        auto elemName = readSym(d, o, sz, ctx);
        auto idxName = readSym(d, o, sz, ctx);
        bool hasIndex = readU8(d, o, sz) != 0;
        bool isConst = readU8(d, o, sz) != 0;
        auto body = readNode(d, o, sz, ctx);
        auto infEntryType = readType(d, o, sz, ctx);
        result = makeForEachStmt(std::move(source), elemName, idxName, hasIndex, isConst, std::move(body));
        result->forEachStmt->inferredEntryType = infEntryType;
        break;
    }
    case NodeKind::SWITCH_STMT: {
        auto expr = readNode(d, o, sz, ctx);
        result = makeSwitchStmt(std::move(expr));
        result->switchStmt.cases = readCaseClauses(d, o, sz, ctx);
        break;
    }
    case NodeKind::FALLTHROUGH_STMT:
        result = makeFallthroughStmt();
        break;
    case NodeKind::COROUTINE_FUNCTION_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto yieldType = readType(d, o, sz, ctx);
        auto msgType = readType(d, o, sz, ctx);
        auto paramNames = readSymVec(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeCoroutineFunctionDecl(name, type, yieldType, msgType, std::move(paramNames), std::move(body));
        break;
    }
    case NodeKind::YIELD_STMT: {
        auto value = readNode(d, o, sz, ctx);
        result = makeYieldStmt(std::move(value));
        break;
    }
    case NodeKind::GLOBAL_VAR_DECL: {
        auto typeInfo = readType(d, o, sz, ctx);
        auto name = readSym(d, o, sz, ctx);
        bool isConst = readU8(d, o, sz) != 0;
        bool isThreadlocal = readU8(d, o, sz) != 0;
        auto init = readNode(d, o, sz, ctx);
        result = makeGlobalVarDecl(typeInfo, name, isConst, isThreadlocal,
                                   std::move(init));
        break;
    }
    case NodeKind::ACTOR_FUNCTION_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto type = readType(d, o, sz, ctx);
        auto messageType = readType(d, o, sz, ctx);
        auto paramNames = readSymVec(d, o, sz, ctx);
        auto body = readNode(d, o, sz, ctx);
        result = makeActorFunctionDecl(name, type, messageType, std::move(paramNames), std::move(body));
        break;
    }
    default:
        result = deserializeMetaKinds(nk, d, o, sz, ctx);
        break;
    }
    // A loop's `name:`, last in its record (serializeStmtKinds).
    if (result) {
        if (ISymbol* label = result->loopLabel()) *label = readSym(d, o, sz, ctx);
    }
    return result;
}

std::unique_ptr<Node> Node::deserializeMetaKinds(NodeKind nk, const uint8_t* d, size_t& o,
                                                 size_t sz, AstDeserializeContext& ctx) {
    std::unique_ptr<Node> result;
    switch (nk) {
    case NodeKind::IMPORT_DECL: {
        auto modPath = readSym(d, o, sz, ctx);
        auto alias = readSym(d, o, sz, ctx);
        result = makeImportDecl(modPath, alias);
        break;
    }
    case NodeKind::EXPORT_DECL: {
        auto decl = readNode(d, o, sz, ctx);
        result = makeExportDecl(std::move(decl));
        break;
    }
    case NodeKind::RUN_EXPR: {
        auto body = readNode(d, o, sz, ctx);
        auto infType = readType(d, o, sz, ctx);
        result = makeRunExpr(std::move(body));
        result->runExpr.inferredType = infType;
        break;
    }
    case NodeKind::ASSERT_DIRECTIVE: {
        auto cond = readNode(d, o, sz, ctx);
        auto msg = readSym(d, o, sz, ctx);
        result = makeAssertDirective(std::move(cond), msg);
        break;
    }
    case NodeKind::COMPTIME_IF: {
        auto cond = readNode(d, o, sz, ctx);
        auto thenBr = readNode(d, o, sz, ctx);
        auto elseBr = readNode(d, o, sz, ctx);
        result = makeComptimeIf(std::move(cond), std::move(thenBr), std::move(elseBr));
        break;
    }
    case NodeKind::COMPTIME_SWITCH: {
        auto expr = readNode(d, o, sz, ctx);
        result = makeComptimeSwitch(std::move(expr));
        result->comptimeSwitch.cases = readCaseClauses(d, o, sz, ctx);
        break;
    }
    case NodeKind::TYPESUFFIX_DECL: {
        auto binder = readSym(d, o, sz, ctx);
        auto suffixTokens = readSymVec(d, o, sz, ctx);
        auto rhsType = readType(d, o, sz, ctx);
        auto module = readSym(d, o, sz, ctx);
        result = makeTypeSuffixDecl(binder, std::move(suffixTokens), rhsType, module);
        break;
    }
    // Macro kernel deserializers.
    case NodeKind::QUOTE_EXPR: {
        auto body = readNode(d, o, sz, ctx);
        result = makeQuoteExpr(std::move(body));
        uint32_t fc = readU32(d, o, sz);
        for (uint32_t i = 0; i < fc; i++) {
            result->quoteExpr->fillExprs.push_back(readNode(d, o, sz, ctx));
        }
        uint32_t lc = readU32(d, o, sz);
        for (uint32_t i = 0; i < lc; i++) {
            result->quoteExpr->isListSplice.push_back(readU8(d, o, sz) != 0);
        }
        uint32_t mc = readU32(d, o, sz);
        for (uint32_t i = 0; i < mc; i++) {
            result->quoteExpr->modes.push_back(static_cast<SpliceMode>(readU8(d, o, sz)));
        }
        result->quoteExpr->splicesCollected = readU8(d, o, sz) != 0;
        break;
    }
    case NodeKind::SPLICE_EXPR: {
        int32_t slot = readI32(d, o, sz);
        uint8_t mode = readU8(d, o, sz);
        auto e = readNode(d, o, sz, ctx);
        result = makeSpliceExpr(std::move(e));
        result->spliceExpr.slot = slot;
        result->spliceExpr.mode = static_cast<SpliceMode>(mode);
        break;
    }
    case NodeKind::SPLICE_LIST_EXPR: {
        int32_t slot = readI32(d, o, sz);
        uint8_t mode = readU8(d, o, sz);
        auto e = readNode(d, o, sz, ctx);
        result = makeSpliceListExpr(std::move(e));
        result->spliceListExpr.slot = slot;
        result->spliceListExpr.mode = static_cast<SpliceMode>(mode);
        break;
    }
    case NodeKind::GRAFT_DIRECTIVE: {
        auto src = readNode(d, o, sz, ctx);
        result = makeGraftDirective(std::move(src));
        break;
    }
    case NodeKind::TYPE_REF: {
        auto t = readType(d, o, sz, ctx);
        result = makeTypeRef(t);
        break;
    }
    case NodeKind::FIELD_DECL: {
        auto name = readSym(d, o, sz, ctx);
        auto t = readType(d, o, sz, ctx);
        auto ne = readNode(d, o, sz, ctx);
        auto te = readNode(d, o, sz, ctx);
        result = makeFieldDecl(name, t);
        result->fieldDecl.nameExpr = std::move(ne);
        result->fieldDecl.typeExpr = std::move(te);
        break;
    }
    case NodeKind::TYPE_APPLY: {
        auto tname = readSym(d, o, sz, ctx);
        auto tmod = readSym(d, o, sz, ctx);
        auto args = readNodeVec(d, o, sz, ctx);
        result = makeTypeApply(tname, tmod);
        result->typeApply.typeArgs = std::move(args);
        break;
    }
    case NodeKind::DECORATOR_DECL: {
        auto de = readNode(d, o, sz, ctx);
        auto dd = readNode(d, o, sz, ctx);
        result = makeDecoratorDecl(std::move(de), std::move(dd));
        break;
    }
    case NodeKind::ASM_BLOCK:
        result = readAsmBlock(d, o, sz, ctx);
        break;
    case NodeKind::ERROR_NODE:
        result = makeError();
        break;
    default:
        throw std::runtime_error("Node::deserialize: unhandled NodeKind " + std::to_string((int)nk));
    }
    return result;
}
