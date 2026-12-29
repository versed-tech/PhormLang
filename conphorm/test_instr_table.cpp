// Instruction-table invariant tests.
//
// Structural invariants on the table itself: row count, row->index
// agreement, mnemonic uniqueness, and the `is_pure => !has_side_effects`
// sanity check.

#include <inphorm/enc_table.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>
#include <inphorm/x64_regs.h>              // the factory test's registers

#include <transphorm/field_tag.h>          // makeFieldTag
#include <transphorm/frame_slot.h>         // makeFrameSlot
#include <transphorm/ir_core.h>             // Function::mintGpr / mintXmm
#include <transphorm/ir_instruction.h>     // Instr:: factories
#include <transphorm/ir_operand_shape.h>
#include <transphorm/ir_serialization.h>
#include <transphorm/ISymbol.h>
#include <transphorm/op_registry.h>
#include <transphorm/phorm_runtime.h>       // Runtime (intFunction)

#include <conphorm/catch.hpp>
#include <conphorm/tools.h>                 // intFunction

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

template <typename Fn>
void for_each_op(Fn&& fn) {
    for (size_t i = 0; i < static_cast<size_t>(Op::NUM_OPS); ++i) {
        fn(static_cast<Op>(i));
    }
}

} // namespace

TEST_CASE("instr_table: row count matches NUM_OPS", "[instr_table]") {
    REQUIRE(kInstrTableSize == static_cast<size_t>(Op::NUM_OPS));
}

TEST_CASE("enc_table: row count matches NUM_OPS", "[instr_table]") {
    // Parallel array: kEncTable[i] is the encoding descriptor for the
    // Op whose enum value is i. prephorm regenerates this file but
    // must always emit exactly NUM_OPS rows -- a missing row would
    // shift every subsequent entry's Op binding.
    REQUIRE(kEncTableSize == static_cast<size_t>(Op::NUM_OPS));
}

TEST_CASE("enc_table: kind agrees with fasm_kind",
          "[instr_table]") {
    // Once prephorm has filled the table, kInstrTable[op].fasm_kind
    // and kEncTable[op].kind must agree per Op:
    //   fasm_kind == UNSUPPORTED  <=>  EncDesc::kind == NONE
    // (RR_SINGLE -> SINGLE, RR_BY_SIZE -> BY_SIZE when that path lands).
    // Catches a stale enc_table.gen.cpp -- prephorm should be
    // regenerated whenever fasm_kind columns change.
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        INFO("Op index " << i << " (mnemonic '"
             << kInstrTable[i].mnemonic << "')");
        bool fasm_skipped = (kInstrTable[i].fasm_kind ==
                             InstrDesc::FasmKind::UNSUPPORTED);
        bool enc_none     = (kEncTable[i].kind == EncDesc::EncKind::NONE);
        REQUIRE(fasm_skipped == enc_none);
    }
}

TEST_CASE("instr_table: each row's op field matches its index", "[instr_table]") {
    // Catches a reordering / missing row that shifts everything below it.
    for_each_op([](Op op) {
        const auto& d = desc(op);
        INFO("Op index " << static_cast<int>(op)
             << " (mnemonic '" << d.mnemonic << "')");
        REQUIRE(d.op == op);
    });
}

TEST_CASE("instr_table: invariant -- is_pure implies !has_side_effects",
          "[instr_table]") {
    for_each_op([](Op op) {
        const auto& d = desc(op);
        INFO("Op '" << d.mnemonic << "' (index "
             << static_cast<int>(op) << ")");
        if (d.is_pure) {
            REQUIRE_FALSE(d.has_side_effects);
        }
    });
}

// The operand shape and the instruction table both say whether rd is written, and the
// encoder's write rule (inphorm::registerWrites) and getDef read the table. `div r` / `mul r`
// (rd the divisor or factor), `call r` / `jmp r` (the target) and the memory-only `push [rd]`
// family (the base) had a shape saying rd is only read and a row saying it is written, so the
// clobber audit reported `div rcx` as writing RCX (2026-12-09). One direction only: a store's
// shape keeps the shared memory form's def role for its base and defers its dataflow to the
// table (ir_operand_shape.cpp).
TEST_CASE("instr_table: an rd the operand shape only reads is a use in the table",
          "[instr_table][operand_shape]") {
    for_each_op([](Op op) {
        const auto& d = desc(op);
        if (opshape::operandShape(op).rd.role != opshape::Role::Use || d.is_no_def) return;
        INFO("Op '" << d.mnemonic << "' (index " << static_cast<int>(op) << ")");
        CHECK(d.is_rd_use);
    });
}

TEST_CASE("instr_table: all mnemonics are unique", "[instr_table]") {
    for (size_t i = 0; i < kInstrTableSize; ++i) {
        for (size_t j = i + 1; j < kInstrTableSize; ++j) {
            INFO("Rows " << i << " and " << j
                 << " share mnemonic '" << kInstrTable[i].mnemonic << "'");
            REQUIRE(std::strcmp(kInstrTable[i].mnemonic,
                                kInstrTable[j].mnemonic) != 0);
        }
    }
}

// Round-trip coverage for the operands a shape DECLARES. The totality test
// below proves every serializable Op yields *a* wire category; it does not
// prove that category actually carries the operands the shape claims. That
// gap is a wrong-answer miscompile: a LEA_R shape omitting rs2 and scale
// derives ENC_RD_RS1_DISP, and the .pmod round-trip silently drops the SIB
// half of every `lea rd,[base+index*s]` -- an imported function's `x*5`
// coming back as `lea rd,[base]`, and the loop-carried `m_acc *= 5` as an
// identity a later pass deletes outright.
//
// The .pmod round-trip run whenever the suite recompiles the std library does
// not cover the per-op wire format: it only exercises operand combinations std
// happens to contain, and std need not hold a SIB-carrying LEA. This drives the
// REAL serializer in both directions over every Op instead, so there is no
// frozen oracle to maintain and a new Op or changed encoding is covered on arrival.
// One instruction to the .pmod wire alone (no strings, types or blocks to resolve), and back.
// Serializing throws when the instruction cannot be written as it is.
static std::vector<uint8_t> serializeAlone(const Instruction& in) {
    std::vector<uint8_t> buf;
    serializeInstruction(
        in, buf,
        [](ISymbol) { return uint32_t(0); },
        [](TypeInfo::ConstPointer) { return uint32_t(0); },
        [](BasicBlock*) { return uint32_t(0); });
    return buf;
}
static Instruction deserializeAlone(const std::vector<uint8_t>& buf) {
    size_t off = 0;
    const std::vector<BasicBlock*> noBlocks;
    return deserializeInstruction(
        buf.data(), off, buf.size(),
        [](uint32_t) { return sym::NO_MODULE; },
        [](uint32_t) { return TypeInfo::ConstPointer(nullptr); },
        noBlocks,
        [](ISymbol) { return static_cast<const CallableInfo*>(nullptr); });
}

// `f(op, shape)` for every serializable op whose operands are registers and scalars only.
// The aux wire forms need real blocks / callables / types / payload sections to serialize;
// the register + scalar operands are where the shape is the sole authority.
template <typename F>
static void forEachPlainOperandOp(F f) {
    for_each_op([&](Op op) {
        const opshape::OperandShape sh = opshape::operandShape(op);
        if (!sh.serializable) return;
        if (sh.callArgs || sh.blockTarget || sh.nameId || sh.retValue) return;
        f(op, sh);
    });
}

TEST_CASE("operand_shape: declared operands survive the .pmod round-trip",
          "[operand_shape][instr_table][serialization]") {
    // Virtual registers, as module IR carries them: numbers above the physical files, so a
    // reader that narrowed a register field would fail here.
    Runtime rt;
    auto fn = intFunction(rt, "operand_roundtrip", {});
    forEachPlainOperandOp([&](Op op, const opshape::OperandShape& sh) {
        // A distinct value per field, so a cross-wired read (rs2 deserialized
        // into rs3) fails as loudly as a dropped one.
        Instruction in;
        in.op = op;
        auto regOf = [&](const opshape::Slot& s) {
            return s.cls == opshape::Cls::Xmm ? fn->mintXmm(8) : fn->mintGpr(8, false);
        };
        if (sh.rd.present())  in.rd  = regOf(sh.rd);
        if (sh.rs1.present()) in.rs1 = regOf(sh.rs1);
        if (sh.rs2.present()) in.rs2 = regOf(sh.rs2);
        if (sh.rs3.present()) in.rs3 = regOf(sh.rs3);
        if (sh.imm)   in.imm   = 0x123456;
        // The operand is the alternative this op gives its wire word (a scale only where
        // the shape has one: 4 is a valid SIB scale). The module is what the stub string
        // table below reads back for a segment op; other ops ignore it.
        if (sh.disp)  in.setOperand(operandFromWire(in, 0x2345, sh.scale ? 4 : 0, sym::NO_MODULE));
        if (sh.size)  in.size  = 4;

        INFO("op = " << opToString(op));

        std::vector<uint8_t> buf;
        REQUIRE_NOTHROW(buf = serializeAlone(in));
        const Instruction out = deserializeAlone(buf);

        // CHECK, not REQUIRE: a dropped operand is a per-op defect, and one
        // op aborting the case would hide every op after it. This is a sweep.
        CHECK(out.op == in.op);
        if (sh.rd.present())  CHECK(out.rd  == in.rd);
        if (sh.rs1.present()) CHECK(out.rs1 == in.rs1);
        if (sh.rs2.present()) CHECK(out.rs2 == in.rs2);
        if (sh.rs3.present()) CHECK(out.rs3 == in.rs3);
        if (sh.imm)   CHECK(out.imm   == in.imm);
        if (sh.disp)  CHECK(out.operand() == in.operand());
        if (sh.size)  CHECK(out.size  == in.size);
    });
}

// The sweep above checks `size` only where the shape DECLARES it, so an under-declared shape
// passes it: `mov eax, -1`, `setne al` and a switch's scrutinee width can come back from a pmod at
// the default 8 with it green. This one asks every op the question that matters: a non-default
// width either round-trips or the serializer refuses the instruction -- never a silent 8.
TEST_CASE("operand_shape: a width is never dropped silently by the .pmod round-trip",
          "[operand_shape][instr_table][serialization]") {
    forEachPlainOperandOp([](Op op, const opshape::OperandShape&) {
        Instruction in;
        in.op = op;
        in.size = 4;
        INFO("op = " << opToString(op));

        std::vector<uint8_t> buf;
        try {
            buf = serializeAlone(in);
        } catch (const std::runtime_error&) {
            return;   // refused: the other outcome this allows
        }
        CHECK(deserializeAlone(buf).size == in.size);
    });
}

// The ops the vectorizers emit with a width must CARRY it, not merely be refused: SLP's widened
// float load stamps VCVTPS2PD_RR 32, and the loop vectorizer's float reduction combine stamps the
// VEX scalar adds 4. A shape lacking `size` makes the first module holding either (numerics'
// blas) fail to write.
TEST_CASE("operand_shape: the widths the vectorizers stamp survive the .pmod round-trip",
          "[operand_shape][instr_table][serialization]") {
    struct Stamp { Op op; uint8_t size; };
    const Stamp stamped[] = {
        {Op::VCVTPS2PD_RR, 32}, {Op::VADDSS_RRR, 4}, {Op::VSUBSS_RRR, 4}, {Op::VMULSS_RRR, 4},
        {Op::VDIVSS_RRR, 4},    {Op::VADDSD_RRR, 8}, {Op::VSUBSD_RRR, 8},
    };
    for (const auto& [op, size] : stamped) {
        Instruction in;
        in.op = op;
        in.size = size;
        INFO("op = " << opToString(op));
        std::vector<uint8_t> buf;
        REQUIRE_NOTHROW(buf = serializeAlone(in));
        CHECK(deserializeAlone(buf).size == size);
    }
}

// A number in this process's table, so the module holds the path: the tag read back is the same
// one, and the vectorizers' and alias analysis' question is answered as before.
TEST_CASE("serialization: an access keeps the path of struct fields it lies in",
          "[instr_table][serialization]") {
    const uint32_t kin = makeFieldTag(0, "m", "Batch", 2);
    const uint32_t own = makeFieldTag(0, "m", "Batch", 5);
    const uint32_t mass = makeFieldTag(kin, "m", "Kin", 0);
    const uint32_t twist = makeFieldTag(0, "m", "Kin", 1);     // through a pointer to a Kin
    CHECK(differentFieldsOfOneStruct(mass, own, false));
    CHECK(!differentFieldsOfOneStruct(mass, own, true));
    CHECK(differentFieldsOfOneStruct(mass, twist, false));
    CHECK(differentFieldsOfOneStruct(mass, twist, true));
    CHECK(!differentFieldsOfOneStruct(mass, kin, false));      // one inside the other
    CHECK(!differentFieldsOfOneStruct(twist, own, false));     // no struct in common
    CHECK(!differentFieldsOfOneStruct(mass, mass, false));
    // Nothing contains itself: a second step of one type drops the path up to the first.
    CHECK(makeFieldTag(mass, "m", "Batch", 5) == makeFieldTag(makeFieldTag(0, "m", "Kin", 0), "m", "Batch", 5));

    uint32_t deep = 0;
    for (const char* name : {"A", "B", "C", "D", "E", "F", "G", "H"}) deep = makeFieldTag(deep, "m", name, 3);
    for (uint32_t tag : {uint32_t(0), kin, mass, deep}) {
        for (size_t bytes : {1, 8, 64}) {
            Instruction in = Instr::mov_rm(physGpr(1), physGpr(2), 16);
            in.setFieldTag(fieldTagOfWidth(tag, bytes));
            const Instruction out = deserializeAlone(serializeAlone(in));
            CHECK(out.fieldTag() == in.fieldTag());
        }
    }
}

// After CC lowering a CALL's `callArgs` hold only the register arguments, while
// `callArgTypes` still types every argument; the stack arguments' types must survive.
TEST_CASE("serialization: a call keeps the types of its stack arguments",
          "[instr_table][serialization]") {
    // Stand-in type pointers, never dereferenced: id i+1 <-> fake[i], id 0 <-> null. The
    // callbacks own the null encoding, as the module format's TYPE_NULLPTR does.
    auto fake = [](uint32_t i) {
        return reinterpret_cast<TypeInfo::ConstPointer>(uintptr_t(0x1000) + 16 * i); };
    auto idOf = [](TypeInfo::ConstPointer t) {
        return t ? uint32_t((reinterpret_cast<uintptr_t>(t) - 0x1000) / 16 + 1) : uint32_t(0); };
    for (Op op : {OpRegistry::CALL, OpRegistry::CALL_INDIRECT}) {
        INFO("op = " << opToString(op));
        Instruction in;
        in.op = op;
        in.callArgs = {physGpr(1), physGpr(2), physGpr(3), physGpr(4)};
        CallArgTypes types;
        for (uint32_t i = 0; i < 8; i++) types.push_back(fake(i));
        types[5] = nullptr;
        in.setCallArgTypes(types);

        std::vector<uint8_t> buf;
        serializeInstruction(in, buf, [](ISymbol) { return uint32_t(0); }, idOf,
            [](BasicBlock*) { return uint32_t(0); });
        size_t off = 0;
        const std::vector<BasicBlock*> noBlocks;
        Instruction out = deserializeInstruction(buf.data(), off, buf.size(),
            [](uint32_t) { return sym::NO_MODULE; },
            [&](uint32_t id) { return id ? fake(id - 1) : TypeInfo::ConstPointer(nullptr); },
            noBlocks,
            [](ISymbol) { return static_cast<const CallableInfo*>(nullptr); });
        CHECK(off == buf.size());
        CHECK(out.callArgs.size() == 4);
        CHECK(out.callArgTypes() == in.callArgTypes());
    }
}

// operandShape totality: every Op that getInstrEncoding accepts (i.e. that the
// operand-shape deriver marks serializable) must yield a category -- and the
// transient/pseudo ops must throw. No frozen oracle: getInstrEncoding IS the
// deriver, and the per-op wire format is the round-trip sweeps' (above). This
// test just guards that operandShape stays total / non-crashing over all Ops
// and that serializable <=> a derivable category.
TEST_CASE("operand_shape: getInstrEncoding total over serializable Ops",
          "[operand_shape][instr_table]") {
    for_each_op([](Op op) {
        const bool serializable = opshape::operandShape(op).serializable;
        INFO("op = " << opToString(op));
        if (serializable) {
            REQUIRE_NOTHROW(getInstrEncoding(op));   // derivable category
        } else {
            REQUIRE_THROWS(getInstrEncoding(op));    // transient — never serialized
        }
    });
}

// Every FP instruction factory builds an op whose operand shape fixes its register classes: the
// operand holding the XMM is XMM-class and the GPRs GPR-class. A COPY / SPILL / RELOAD leaves the
// class to its registers and is not here. (The XMM is one no GPR operand here shares a hardware
// index with: xmm7.)
TEST_CASE("operand_shape: an FP factory's op fixes its register classes", "[operand_shape]") {
    const VReg x = physVec(x64::XMM7), g = physGpr(x64::RDX), b = physGpr(x64::RCX);
    const FrameSlotId slot = makeFrameSlot(FrameSlotKind::Local, 16);
    const Instruction built[] = {
        Instr::movsd_rr(x, x), Instr::movss_rr(x, x), Instr::movsd_rm(x, b, 8), Instr::movsd_mr(b, 8, x),
        Instr::movss_rm(x, b, 8), Instr::movss_mr(b, 8, x), Instr::movaps_rm(x, b, 16), Instr::movaps_mr(b, 16, x),
        Instr::movsd_rm_slot(x, slot), Instr::movss_rm_slot(x, slot), Instr::movsd_mr_slot(slot, x),
        Instr::movss_mr_slot(slot, x), Instr::fp_rm_slot_at(x, slot, 8, 0), Instr::fp_mr_slot_at(slot, x, 4, 0),
        Instr::movaps_rm_slot(x, slot), Instr::movaps_mr_slot(slot, x),
        Instr::vec_rm_slot(x, slot, 16), Instr::vec_mr_slot(slot, x, 32),
        Instr::xorps_rr(x, x), Instr::vxorps_zero(x), Instr::fp_zero(x, false), Instr::fp_zero(x, true),
        Instr::vbroadcast_rc(true, x, 0, 32), Instr::vbroadcast_rc(false, x, 0, 16),   // vbroadcastsd is ymm-only
        Instr::ucomisd_rr(x, x), Instr::ucomiss_rr(x, x),
        Instr::cvtsi2sd(x, g), Instr::cvtsi2ss(x, g), Instr::cvtsi2ss_r32(x, g), Instr::cvtsi2sd_r32(x, g),
        Instr::cvttsd2si(g, x), Instr::cvttss2si(g, x), Instr::cvtss2sd(x, x), Instr::cvtsd2ss(x, x),
        Instr::movd_xr(x, g), Instr::movd_rx(g, x), Instr::movq_xr(x, g), Instr::movq_rx(g, x),
    };
    for (const Instruction& in : built) {
        INFO(renderInstr(in));
        if (in.rd != NO_REG) CHECK(in.isRdFP() == (in.rd == x));
        if (in.rs1 != NO_REG) CHECK(in.isRsFP() == (in.rs1 == x));
    }
}

// Between the allocator and the passes that rewrite them (vexHighRegisterOps,
// evexRegisterCopies), the IR holds legacy SSE ops naming xmm16..31, which have no legacy
// encoding. A listing of one (the PHORM_CFG_DEBUG dumps print every pass) threw "has no EVEX
// form" and stopped the compile; it lists the form the rewrite will emit.
TEST_CASE("renderInstr: a legacy SSE op on xmm16..31 lists as the form it will be emitted as",
          "[instr_table][evex][regression]") {
    const Instruction zero = Instr::xorps_rr(physVec(16), physVec(16));
    const Instruction copy = Instr::movsd_rr(physVec(25), physVec(25));
    std::string zeroText, copyText;
    REQUIRE_NOTHROW(zeroText = renderInstr(zero));
    REQUIRE_NOTHROW(copyText = renderInstr(copy));
    INFO(zeroText);
    INFO(copyText);
    CHECK(zeroText.find("vxorps") != std::string::npos);
    CHECK(zeroText.find("xmm16") != std::string::npos);
    CHECK(copyText.find("vmovaps") != std::string::npos);
    CHECK(copyText.find("xmm25") != std::string::npos);
}

TEST_CASE("Instruction: a copy has its own call record, a move takes it", "[instr_table]") {
    Instruction call;
    call.op = OpRegistry::CALL;
    call.setFuncName(ISymbol::intern("callee"));
    call.setNumStackArgs(3);
    call.callArgs = {physGpr(x64::RAX), physGpr(x64::RCX)};

    Instruction copy = call;
    copy.setNumStackArgs(5);
    copy.callArgs.push_back(physGpr(x64::RDX));
    REQUIRE(call.numStackArgs() == 3);
    REQUIRE(call.callArgs.size() == 2);
    REQUIRE(copy.funcName() == ISymbol::intern("callee"));

    const Instruction moved = std::move(copy);
    REQUIRE(moved.numStackArgs() == 5);
    REQUIRE(moved.callArgs.size() == 3);
    REQUIRE(copy.callData() == nullptr);
    REQUIRE(copy.callArgs.empty());

    // Assigning over a record drops it, whatever the other side holds.
    Instruction ret;
    ret.op = OpRegistry::RETURN;
    ret.setRetValue(physGpr(x64::RAX));
    call = ret;
    REQUIRE(call.callData() == nullptr);
    REQUIRE(call.retValue() == physGpr(x64::RAX));
    call = moved;
    REQUIRE(call.numStackArgs() == 5);
    REQUIRE(call.retValue() == NO_REG);
}

TEST_CASE("Instruction: a second kind of detail is refused, a field's default is not one", "[instr_table]") {
    Instruction ret;
    ret.op = OpRegistry::RETURN;
    ret.setRetValue(physGpr(x64::RAX));
    REQUIRE_THROWS_AS(ret.setNumStackArgs(1), std::logic_error);
    REQUIRE_THROWS_AS(ret.setFieldTag(7), std::logic_error);
    ret.setFieldTag(0);
    ret.setTargetBlock(nullptr);
    REQUIRE(ret.retValue() == physGpr(x64::RAX));
    ret.setRetValue(NO_REG);
    ret.setFieldTag(7);
    REQUIRE(ret.fieldTag() == 7);
}

TEST_CASE("countUnknownOps: finds an op that is neither builtin nor registered", "[instr_table]") {
    initOpRegistry();
    REQUIRE(isKnownOp(Op::MOV_RR));
    REQUIRE(isKnownOp(OpRegistry::CALL));
    const Op past = static_cast<Op>(static_cast<size_t>(RUNTIME_OPS_BEGIN) + numRuntimeInstrs());
    REQUIRE_FALSE(isKnownOp(past));
    REQUIRE_FALSE(isKnownOp(static_cast<Op>(0xCCCC)));   // poisoned memory

    Function fn(ISymbol::intern("probe"), nullptr);
    fn.blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern("entry")));
    InstrVec& ins = fn.blocks.back()->instructions;
    ins.resize(3);
    ins[0].op = Op::MOV_RR;
    ins[1].op = static_cast<Op>(0xCCCC);
    ins[2].op = OpRegistry::CALL;
    REQUIRE(countUnknownOps(&fn) == 1);
    REQUIRE(countUnknownOps(nullptr) == 0);
}
