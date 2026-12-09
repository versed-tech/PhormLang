// emit_prepare's in-place unary ops on hand-built blocks.
//
// NEG/NOT/INC/DEC/BSWAP are 3-address in the IR (`rd = OP rs1`) and in-place on x86
// (`op rd`), so when the allocator gives rd and rs1 different registers emit2AddrConvert
// must copy rs1 into rd first. BSWAP_R belongs on that list: without the copy `bswap rd`
// swaps whatever rd holds. The interpreter runs the 3-address form and is right either way;
// the JIT is wrong wherever the two registers differ (png_decode's Adler-32 trailer under a
// depth-0 inline). NEG_R is the control: same shape, always handled.

#include <inphorm/x64_regs.h>

#include <transphorm/ir_core.h>
#include <transphorm/ir_instruction.h>
#include <transphorm/op_registry.h>

#include <transphorm/cfg/transforms/emit_passes.h>

#include <conphorm/catch.hpp>

#include <memory>

namespace {

struct OneBlock {
    Function fn{ISymbol::intern("emit_prepare_unary_test"), nullptr};
    explicit OneBlock(InstrVec ins) {
        fn.blocks.push_back(std::make_unique<BasicBlock>(ISymbol::intern("entry")));
        fn.blocks[0]->instructions = std::move(ins);
        fn.entryBlock = fn.blocks[0].get();
    }
    const InstrVec& ins() const { return fn.blocks[0]->instructions; }
};

Instruction unary(Op op, VReg rd, VReg rs1, uint8_t size) {
    Instruction in{op};
    in.rd = rd;
    in.rs1 = rs1;
    in.size = size;
    return in;
}

// After the conversion: a copy of rs1 into rd, then the op on rd alone.
void checkCopiedThenInPlace(const InstrVec& ins, Op op, VReg rd, VReg rs1) {
    REQUIRE(ins.size() == 2);
    CHECK(ins[0].op == Op::MOV_RR);
    CHECK(ins[0].rd == rd);
    CHECK(ins[0].rs1 == rs1);
    CHECK(ins[1].op == op);
    CHECK(ins[1].rd == rd);
    CHECK(ins[1].rs1 == NO_REG);
}

} // namespace

TEST_CASE("emit_prepare: an in-place unary op with rd != rs1 copies rs1 first",
          "[emit_prepare]") {
    for (uint8_t size : {uint8_t(4), uint8_t(8)}) {
        {   // control
            OneBlock b({ unary(Op::NEG_R, physGpr(x64::RBX), physGpr(x64::RAX), size) });
            emit2AddrConvert(b.fn);
            checkCopiedThenInPlace(b.ins(), Op::NEG_R, physGpr(x64::RBX), physGpr(x64::RAX));
        }
        {
            OneBlock b({ unary(Op::BSWAP_R, physGpr(x64::RBX), physGpr(x64::RAX), size) });
            emit2AddrConvert(b.fn);
            checkCopiedThenInPlace(b.ins(), Op::BSWAP_R, physGpr(x64::RBX), physGpr(x64::RAX));
        }
    }
}

TEST_CASE("emit_prepare: an in-place unary op with rd == rs1 needs no copy",
          "[emit_prepare]") {
    OneBlock b({ unary(Op::BSWAP_R, physGpr(x64::RAX), physGpr(x64::RAX), 4) });
    emit2AddrConvert(b.fn);
    REQUIRE(b.ins().size() == 1);
    CHECK(b.ins()[0].op == Op::BSWAP_R);
    CHECK(b.ins()[0].rd == physGpr(x64::RAX));
}

// The copy into rd is FULL width whatever the op's size: rd must become all of rs1, as when
// the op runs in place. A byte copy merges (`mov r13b, al ; and r13b, 15`), and a later read
// of the u8 at 32 or 64 bits (`cmp r13d, 10`, `bt rcx, r13`) would see r13's old upper bits
// (websocket.ws_try_parse_frame under JIT -O2).
TEST_CASE("emit_prepare: the copy before a narrow 2-address op is full width", "[emit_prepare]") {
    for (uint8_t size : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        Instruction a{Op::AND_RI};
        a.rd = physGpr(x64::R13);
        a.rs1 = physGpr(x64::RAX);
        a.imm = 15;
        a.size = size;
        OneBlock b({ a });
        emit2AddrConvert(b.fn);
        REQUIRE(b.ins().size() == 2);
        CHECK(b.ins()[0].op == Op::MOV_RR);
        CHECK(b.ins()[0].rd == physGpr(x64::R13));
        CHECK(b.ins()[0].rs1 == physGpr(x64::RAX));
        CHECK(b.ins()[0].size == 8);
        CHECK(b.ins()[1].op == Op::AND_RI);
        CHECK(b.ins()[1].size == size);
    }
    // The unary family the same: NEG at a byte.
    OneBlock n({ unary(Op::NEG_R, physGpr(x64::RBX), physGpr(x64::RAX), 1) });
    emit2AddrConvert(n.fn);
    REQUIRE(n.ins().size() == 2);
    CHECK(n.ins()[0].size == 8);
}
