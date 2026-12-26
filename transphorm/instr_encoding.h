#pragma once

// ============================================================================
// Instruction Encoding Classes
// ============================================================================
//
// Each opcode maps to exactly one encoding class, determining the byte layout
// after the opcode byte. This enables compact variable-length serialization.
//
// Its own header, apart from ir_serialization.h, so that the operand-shape table
// (ir_operand_shape.h, which every IR-touching file reaches) can name a class
// without pulling in the serializer.

#include <cstdint>

enum class InstrEncoding : uint8_t {
    ENC_NONE,             // [op]
    ENC_RD,               // [op, rd:u16]
    ENC_RS1,              // [op, rs1:u16]
    ENC_RD_RS1,           // [op, rd:u16, rs1:u16]
    ENC_RD_RS1_RS2,       // [op, rd:u16, rs1:u16, rs2:u16]
    ENC_RD_RS1_RS2_IMM,   // [op, rd:u16, rs1:u16, rs2:u16, imm:i64]
    ENC_RD_IMM,           // [op, rd:u16, imm:i64]
    ENC_RS1_IMM,          // [op, rs1:u16, imm:i64]
    ENC_RD_RS1_DISP,      // [op, rd:u16, rs1:u16, disp:i32]
    ENC_RD_DISP,          // [op, rd:u16, disp:i32]
    ENC_BLOCK,            // [op, blockIdx:u32]
    ENC_IMM,              // [op, imm:i64]
    ENC_CALL,             // [op, flags:u8, nameId:u32, callResult:u16, argCount:u16,
                          //  args[], typeCount:u16, argTypes[], allocScopeId:i64]
    ENC_CALL_INDIRECT,    // [op, flags:u8, rs1:u16, callResult:u16, argCount:u16,
                          //  args[], typeCount:u16, argTypes[], allocScopeId:i64]
    ENC_MEM,              // [op, flags:u8, size:u8, rd:u16, rs1:u16, disp:i32,
                          //  rs2:u16, scale:i8]
                          // base+index*scale+disp with the index in rs2 (LEA_R).
                          // Distinct from ENC_ARITH_RM, which puts the base in
                          // rs2 and the index in rs3 to free rs1 for the ALU
                          // source operand.
    ENC_RD_RS1_FLAGS,     // [op, flags:u8, rd:u16, rs1:u16]
    ENC_RD_RS1_IMM_FLAGS, // [op, flags:u8, rd:u16, rs1:u16, imm:i64]
                          // 2-operand RMW SIMD carrying an imm8 (the SSE2
                          // PSLLDQ/PSRLW/... shift family's count). As with
                          // the RS2 form below, the plain _FLAGS encoding has
                          // no imm slot and would drop the count.
    ENC_RD_RS1_RS2_FLAGS, // [op, flags:u8, rd:u16, rs1:u16, rs2:u16]
    ENC_RD_RS1_RS2_IMM_FLAGS,
                          // [op, flags:u8, rd:u16, rs1:u16, rs2:u16, imm:i64]
                          // 3-operand SIMD carrying an imm8 selector
                          // (PALIGNR_RI's byte-shift count). The plain
                          // _FLAGS form above has no imm slot, so an op that
                          // declares one and lands there loses it silently.
    ENC_RETURN,           // [op, flags:u8, retValue:u16]
    ENC_FUNC_NAME_RD,     // [op, nameId:u32, rd:u16]
    ENC_RS1_DISP_BLOCK,   // [op, rs1:u16, disp:i32, blockIdx:u32]
    ENC_RS1_RS2_BLOCK,    // [op, rs1:u16, rs2:u16, blockIdx:u32]
    ENC_RD_IMM_DISP,      // [op, rd:u16, imm:i64, disp:i32]

    // Sized variants -- same operand layout as the unsized form, plus
    // size:u8 + flags:u8 trailers for arith / cmp / test / unary ops
    // that carry sized-int info (1/2/4/8 byte operand width, FLAG_SIGNED).
    ENC_RD_SIZED,            // ENC_RD            + size + flags
    ENC_RD_RS1_SIZED,        // ENC_RD_RS1        + size + flags
    ENC_RD_RS1_RS2_SIZED,    // ENC_RD_RS1_RS2    + size + flags
    ENC_RD_IMM_SIZED,        // ENC_RD_IMM        + size + flags
    ENC_RS1_IMM_SIZED,       // ENC_RS1_IMM       + size + flags
    ENC_RD_RS1_IMM_SIZED,    // [op, flags:u8, size:u8, rd:u16, rs1:u16, imm:i64]

    // Indexed memory-source ALU ops (ADD_RM..XOR_RM): the 3-address form
    // rd = rs1 OP [rs2(base) + rs3(index)*scale + disp]. Distinct from ENC_MEM
    // because it carries a 4th register (rs3, the index) on top of base+scale.
    ENC_ARITH_RM,            // [op, flags:u8, size:u8, rd:u16, rs1:u16,
                             //  rs2:u16, rs3:u16, scale:i8, disp:i32]

    // The same full SIB wire form PLUS a trailing immediate, for the
    // memory-destination-immediate ops (MOV_MI / CMP_MI). The value being
    // stored or compared IS the immediate, so dropping it -- which routing
    // these through ENC_ARITH_RM would do -- silently turns an imported
    // `mov qword [slot], 4242` into `mov qword [slot], 0`. Script-compiled
    // code keeps working, so the damage surfaces only through a .pmod,
    // which reads as a module-loading bug rather than a lost operand.
    ENC_ARITH_RM_IMM,        // [op, flags:u8, size:u8, rd:u16, rs1:u16,
                             //  rs2:u16, rs3:u16, scale:i8, disp:i32, imm:i64]

    // Multi-target dispatch terminator (SWITCH_BR). One block-index for the
    // default + a length-prefixed list of (caseValue:i64, blockIdx:u32) pairs.
    // [op, rs1:u16, size:u8, defaultBlockIdx:u32, caseCount:u32,
    //   { caseValue:i64, blockIdx:u32 } x caseCount]
    ENC_SWITCH_BR,

    // Inline-asm block. The instruction carries the payload
    // index into the host Function's `asmBlockPayloads` side table ; the
    // payload itself (input/output/clobber masks + vreg / phys pairs +
    // inner EncoderInstruction list) is emitted as a separate function-
    // level section right after the block table -- see module_writer's
    // writeIR + module_reader's readIR.
    //   [op, asmBlockPayloadIdx:u32, size:u8]
    ENC_ASM_BLOCK,

    // Three register sources and a width, no def (MEM_FILL: dest, count, value,
    // element size; MEM_COPY_N: dest, source, byte count).
    //   [op, flags:u8, size:u8, rs1:u16, rs2:u16, rs3:u16]
    ENC_RS1_RS2_RS3_SIZED,

    // A sized 3-operand op with an imm8 selector (VSHUFPS_RRRI: the size picks
    // VEX.L). ENC_RD_RS1_RS2_SIZED has no imm slot and ENC_RD_RS1_IMM_SIZED no
    // rs2, so either would drop an operand on the .pmod round-trip -- the same
    // trap ENC_RD_RS1_RS2_IMM_FLAGS closed for PALIGNR.
    //   [op, flags:u8, size:u8, rd:u16, rs1:u16, rs2:u16, imm:i64]
    ENC_RD_RS1_RS2_IMM_SIZED,
};
