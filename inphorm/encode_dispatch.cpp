#include <inphorm/encode_dispatch.h>

#include <inphorm/enc_table.h>
#include <inphorm/encode_primitives.h> // shared emit/predict encoding rules
#include <inphorm/encoder_instruction.h>
#include <inphorm/instr_table.h>
#include <inphorm/ir_ops.h>          // opToString
#include <inphorm/mach_buffer.h>
#include <inphorm/operand_constraints.h>   // registerWrites (g_encodeWriteSink)
#include <inphorm/phys_reg_set.h>
#include <inphorm/x64_regs.h>

#include <climits>
#include <stdexcept>
#include <string>

thread_local PhysRegSet* g_encodeWriteSink = nullptr;

void encode_emit(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb,
                 MemBasePos mem_base_pos) {
    // A call's table clobbers are the ABI's worst case; what its target writes is its own mask.
    if (g_encodeWriteSink && instr.op != Op::CALL_R && instr.op != Op::CALL_REL32)
        *g_encodeWriteSink |= inphorm::registerWrites(instr);
    encode_row(row, instr, mb, mem_base_pos);
}

// encode_emit with the instruction's own memory-base slot.
static void encode_recorded(const EncRow& row, const EncoderInstruction& instr, MachBuffer& mb) {
    encode_emit(row, instr, mb, desc(instr.op).mem_base_pos);
}

// ============================================================================
// encode_dispatch.cpp -- table lookup + variant walk for the encoder
// ============================================================================
//
// Lives alongside `kEncodingPool` and `kEncTable` (the prephorm-
// generated tables) in inphorm.lib. prephorm itself only needs the
// per-row emit logic in `encode_row.cpp`, which has no table
// dependencies -- so prephorm links inphorm.lib without pulling
// in the generated kEncodingPool symbol (`kEncodingPool` is declared
// extern in the encoder headers but only defined in
// `enc_table.gen.cpp`, which prephorm doesn't compile against
// when it runs as the byte oracle).
//
// What lives here :
//   - predicate_matches()  -- one predicate eval, called per variant
//   - enc_row() 3-arg      -- walks the variant list, picks the row
//   - encode()             -- top-level dispatcher : table lookup +
//                             variant walk + delegate to encode_row()
//
// What lives in `encode_row.cpp` (same project) :
//   - encode_row(row, instr, mb) -- given an EncRow, emits the bytes
//   - No table dependencies (prephorm uses this as its byte oracle)

// ----------------------------------------------------------------------------
// predicate_matches -- variant-selection at emit time
// ----------------------------------------------------------------------------
//
// Each EncRow variant carries a Predicate. The dispatcher walks
// variants in their stored order (most-specific first, ALWAYS last)
// and calls this on each ; the FIRST variant whose predicate matches
// is the one the encoder emits.

// Variant selection (predicate_matches via enc_row) and
// byte-count prediction (predict_row_size) must see the encoder's
// canonical (rs1=base, rs2=index) layout — they call the SAME
// canonicalize_mem_slots as encode_row (encode_primitives.cpp), so the
// shift cannot drift between emit and predict.

// One condition bit. `pred` is a mask; this answers a single bit of it.
static bool predicate_bit_matches(Predicate bit, const EncRow& row,
                                  const EncoderInstruction& instr) {
    switch (bit) {
        case Predicate::ALWAYS:
            return true;
        case Predicate::IMM_FITS_I8:
            return instr.imm >= -128 && instr.imm <= 127;
        case Predicate::IMM_FITS_I32:
            return instr.imm >= INT32_MIN && instr.imm <= INT32_MAX;
        case Predicate::DISP_ZERO_BASE_OK: {
            if (instr.disp != 0) return false;
            bool swap = (row.modrm_rule & ModRm::kRegFromRs1) != 0;
            VReg base = swap ? instr.rd : instr.rs1;
            // No base register at all is the ABSOLUTE form
            // (`gs:[0x1480 + rcx*8]`) or the RIP form. The constraint the predicate exists to
            // enforce is vacuous in that case: it rejects a base whose low 3
            // bits are 101 (rbp/r13) because mod=00 spends those encodings on
            // RIP-relative / no-base, and there is no base register to
            // collide. mod=00 is moreover exactly what the absolute form
            // needs, and plan_auto_sib overrides mod, SIB.base and the
            // displacement width for it regardless of the row -- so this row
            // is usable AND the closest match to the bytes actually emitted
            // (disp_size 0, with encode_row supplying the mandatory disp32).
            if (base == NO_REG) return true;
            uint8_t b3 = encIndex(base) & 0x07;
            return b3 != 0b101;
        }
        case Predicate::DISP_FITS_I8: {
            int8_t disp8;
            return disp8Of(row, instr, disp8);
        }
        case Predicate::REL8:
            return instr.rel8;
        case Predicate::RD_IS_ACC:
            return instr.rd == physGpr(x64::RAX);
    }
    throw std::runtime_error(
        "predicate_matches : unknown Predicate bit "
        + std::to_string(static_cast<unsigned>(bit)));
}

// Conjunction: the row matches only when EVERY bit in its mask holds.
// ALWAYS is the empty mask, so it falls out of the loop as `true`.
bool predicate_matches(Predicate pred, const EncRow& row,
                       const EncoderInstruction& instr) {
    uint8_t remaining = static_cast<uint8_t>(pred);
    for (Predicate bit : kPredicateBits) {
        if (!predicate_has(pred, bit)) continue;
        remaining &= static_cast<uint8_t>(~static_cast<uint8_t>(bit));
        if (!predicate_bit_matches(bit, row, instr)) return false;
    }
    if (remaining != 0) {
        throw std::runtime_error(
            "predicate_matches : unknown Predicate bits 0x"
            + std::to_string(remaining) + " in mask "
            + std::to_string(static_cast<unsigned>(pred)));
    }
    return true;
}

// ----------------------------------------------------------------------------
// enc_row -- per-instr variant walk
// ----------------------------------------------------------------------------
//
// Walks the (size, signedness) cell's variants in order, returns the
// first whose predicate matches the instr. The LAST variant per cell
// MUST be Predicate::ALWAYS -- prephorm enforces this when it
// writes the table.

bool needsEvex(const EncoderInstruction& instr) {
    if (instr.size == 64 || instr.mask != NO_REG) return true;
    for (VReg r : {instr.rd, instr.rs1, instr.rs2, instr.rs3})
        if (r != NO_REG && r.num() < kFirstVirtualNum && hwIndex(r) >= 16) return true;
    return false;
}

bool evexEncodable(const InstrCore& instr) {
    const EncDesc& d = enc(instr.op);
    if (d.kind == EncDesc::EncKind::NONE) return !pseudoLowersToVexOnly(instr.op);
    if (d.evex_variants_per_cell == 0 || d.kind != EncDesc::EncKind::SINGLE) return false;
    // Every row of a cell has the same lengths: they differ only by operand form.
    const uint16_t lengths = kEncodingPool[d.evex_pool_index].evex_info;
    if (lengths & Evex::kFixed128) return instr.size <= 16;   // a scalar, or the 128-bit form
    if (!isVecWidth(instr.size)) return false;
    if (instr.size == 16) return !(lengths & Evex::kNo128);
    if (instr.size == 32) return !(lengths & Evex::kNo256);
    return true;
}

bool reachesHighVecRegs(const InstrCore& instr) {
    // A register copy naming 16..31 becomes a VMOVAPS / VMOVAPD at its width (YmmFinalize).
    if (isFpRegMove(instr.op) || evexEncodable(instr)) return true;
    const Op twin = vexTwinOf(instr.op);
    if (twin == instr.op) return false;
    InstrCore t = instr;
    t.op = twin;
    if (evexEncodable(t)) return true;
    t.size = 16;   // the sign masks' and the zero idiom's packed twins run at 16
    return evexEncodable(t);
}

// The (VEX or legacy, or EVEX) cell `instr` encodes from: its first row and its row count.
// An instruction needing EVEX on an op without an EVEX form is refused here, not encoded
// as its VEX form with the register's or the width's high bits dropped.
struct EncCell {
    uint16_t start;
    uint8_t  variants;
};
EncCell enc_cell(const EncDesc& d, uint8_t size, bool is_signed, const EncoderInstruction& instr) {
    const uint16_t cell = enc_cell_index(d.kind, size, is_signed);
    // An EVEX-only op (no VEX cell: VEXTRACTI64X4) takes its EVEX cell whatever it names.
    if (!needsEvex(instr) && d.variants_per_cell != 0)
        return {static_cast<uint16_t>(d.pool_index + cell * d.variants_per_cell), d.variants_per_cell};
    if (d.evex_variants_per_cell == 0) {
        // The operands by number (vreg.h: GPRs 0.., vector 32.., virtual 128..), so the refusal
        // names the register that needs EVEX.
        std::string regs;
        for (VReg r : {instr.rd, instr.rs1, instr.rs2, instr.rs3})
            regs += " " + (r == NO_REG ? std::string("-") : std::to_string(r.num()));
        throw std::runtime_error(std::string("encode : ") + desc(instr.op).mnemonic +
                                 " has no EVEX form, and this instruction needs one (width " +
                                 std::to_string(static_cast<unsigned>(instr.size)) +
                                 " or a register above 15; register numbers rd rs1 rs2 rs3:" + regs + ")");
    }
    return {static_cast<uint16_t>(d.evex_pool_index + cell * d.evex_variants_per_cell),
            d.evex_variants_per_cell};
}

const EncRow& enc_row(const EncDesc& d, uint8_t size, bool is_signed,
                      const EncoderInstruction& instr) {
    if (!immWithinDefinedBits(instr.op, instr.imm))
        throw std::runtime_error(std::string("encode : ") + desc(instr.op).mnemonic + "'s immediate " +
                                 std::to_string(instr.imm) + " sets a reserved bit (it defines the low " +
                                 std::to_string(desc(instr.op).imm_defined_bits) + ")");
    // predicate_matches reads instr.rs1 as the memory base
    // (DISP_ZERO_BASE_OK) so we must canonicalise mem-form slots the
    // same way encode_row does before variant selection. Use the
    // InstrDesc's declared MemBasePos to shift.
    EncoderInstruction pred_instr = instr;
    canonicalize_mem_slots(pred_instr, desc(instr.op).mem_base_pos);
    const EncCell c = enc_cell(d, size, is_signed, instr);
    const uint16_t cell  = enc_cell_index(d.kind, size, is_signed);
    const uint16_t start = c.start;
    for (uint8_t v = 0; v < c.variants; ++v) {
        const EncRow& row = kEncodingPool[start + v];
        if (predicate_matches(row.predicate, row, pred_instr)) {
            return row;
        }
    }
    throw std::runtime_error(
        "enc_row : no variant matched (op=" + std::string(opToString(instr.op))
        + ", EncKind="
        + std::to_string(static_cast<unsigned>(d.kind))
        + ", size=" + std::to_string(static_cast<unsigned>(size))
        + ", signed=" + std::to_string(is_signed ? 1 : 0)
        + ", cell=" + std::to_string(static_cast<unsigned>(cell))
        + ", variants_per_cell="
        + std::to_string(static_cast<unsigned>(c.variants))
        + ", first row="
        + std::to_string(static_cast<unsigned>(c.start))
        + "). Table is malformed -- last variant must be "
        "Predicate::ALWAYS.");
}

// ----------------------------------------------------------------------------
// encode -- table-driven entry point
// ----------------------------------------------------------------------------
//
// Reads `kEncTable[op]` (the prephorm-generated per-Op encoding
// descriptor), picks the right sub-row variant via the 3-arg enc_row,
// and delegates to encode_row() for byte emission.

void encode(const EncoderInstruction& instr, MachBuffer& mb) {
    const EncDesc& d = enc(instr.op);
    if (d.kind == EncDesc::EncKind::NONE) return;   // pseudo-op, emits nothing

    const EncRow& row = enc_row(d, instr.size,
                                 instr.hasFlag(FLAG_SIGNED), instr);
    // Canonicalise mem-form slots per the row's declared
    // MemBasePos ; encode_row handles the shift internally.
    encode_recorded(row, instr, mb);
}

// ----------------------------------------------------------------------------
// row_for / emit_synth / emit_instr -- thin synth helpers for hand-built
// stubs (trampoline, context_switch, ...) and the per-function self-emitter.
// Routed through enc_row + encode_row, so they pick up the SAME variant
// dispatch logic the IR-walking encoder uses.
// ----------------------------------------------------------------------------

// Look up the right EncRow sub-row from the table for a given instr.
// External linkage : per-function emitters that want to short-circuit
// on a missing row (BAIL diagnostics) call this and then encode_row
// directly, rather than going through emit_instr.
const EncRow* row_for(const EncoderInstruction& instr) {
    const EncDesc& desc = enc(instr.op);
    if (desc.kind == EncDesc::EncKind::NONE) return nullptr;
    uint8_t size = instr.size ? instr.size : 8;
    bool is_signed = instr.hasFlag(FLAG_SIGNED);
    // 3-arg variant-walking enc_row : evaluates each variant's predicate
    // and returns the first match. Taking a cell's first row unconditionally
    // would silently mis-emit multi-variant Ops (e.g. MOV_RI size=8 with imm > i32
    // range would pick the C7-imm32 row and truncate to garbage).
    return &enc_row(desc, size, is_signed, instr);
}

const EncRow* row_for_fixup(const EncoderInstruction& instr) {
    const EncDesc& d = enc(instr.op);
    if (d.kind == EncDesc::EncKind::NONE) return nullptr;
    const uint8_t size = instr.size ? instr.size : 8;
    const EncCell c = enc_cell(d, size, instr.hasFlag(FLAG_SIGNED), instr);
    const EncRow& row = kEncodingPool[c.start + c.variants - 1];
    if (row.predicate != Predicate::ALWAYS)
        throw std::runtime_error(
            "row_for_fixup : the last variant of " + std::string(desc(instr.op).mnemonic) +
            " size=" + std::to_string(static_cast<unsigned>(size)) +
            " is not Predicate::ALWAYS -- the table is malformed");
    return &row;
}

bool emit_synth(Op op, VReg rd, VReg rs1, VReg rs2, int64_t imm,
                int64_t disp, uint8_t size, MachBuffer& mb) {
    EncoderInstruction t{};
    t.op   = op;
    t.rd   = rd;
    t.rs1  = rs1;
    t.rs2  = rs2;
    t.imm  = imm;
    t.disp = static_cast<int32_t>(disp);
    t.size = size;
    const EncRow* row = row_for(t);
    if (!row) return false;
    encode_recorded(*row, t, mb);
    return true;
}

bool emit_instr(const EncoderInstruction& instr, MachBuffer& mb) {
    // SETcc writes a BYTE register, but the instruction's `size` carries the
    // zero-extended RESULT width (not 1) -- the SETCC_ZEXT emitter widens the
    // byte result with a trailing MOVZX. Force size=1 here so build_rex emits
    // the mandatory REX for a spl/bpl/sil/dil destination (without it, r/m 4-7
    // decodes as the legacy high byte ah/ch/dh/bh -> `sete dil` silently
    // becomes `sete bh`). Centralising the force here keeps EVERY SETcc caller
    // correct : the JIT self-emitter, #asm blocks, and hand-built stubs.
    if (desc(instr.op).self_emit_kind == SelfEmitKind::SETCC_ZEXT) {
        EncoderInstruction setcc = instr;
        setcc.size = 1;
        const EncRow* row = row_for(setcc);
        if (!row) return false;
        encode_recorded(*row, setcc, mb);
        return true;
    }
    const EncRow* row = row_for(instr);
    if (!row) return false;
    encode_recorded(*row, instr, mb);
    return true;
}

bool emit_rip_label(const EncoderInstruction& instr, LabelId lbl, MachBuffer& mb) {
    if (!instr.ripRelative) {
        throw std::runtime_error("emit_rip_label: the instruction's memory operand is not "
                                 "RIP-relative");
    }
    const EncRow* row = row_for(instr);
    if (!row) return false;
    encode_recorded(*row, instr, mb);
    // The disp32 is the last field before the immediate; RIP counts from the end.
    const size_t end = mb.cursor();
    mb.use_at(lbl, end - row->imm_size - 4, end);
    return true;
}

bool emit_jcc_label(Op jccOp, LabelId lbl, MachBuffer& mb) {
    EncoderInstruction t{};
    t.op   = jccOp;
    t.size = 8;
    const EncRow* row = row_for(t);
    if (!row) return false;
    encode_recorded(*row, t, mb);
    mb.use(lbl, RelKind::Rel32);
    return true;
}

// ----------------------------------------------------------------------------
// predict_instr_size -- byte-count estimate without emission
// ----------------------------------------------------------------------------
// Table-DEPENDENT (reads enc()/enc_row()/kEncTable), so it lives here in the
// dispatcher rather than in the table-free encode_row.cpp (cophorm). Mirrors
// encode_row's prefix-by-prefix structure ; for each section the emitter would
// emit, we add its byte count.

// The predictor's REX-byte decision IS the encoder's: it asks
// `build_rex(...) != 0` (encode_primitives.cpp), so the Force /
// size=1 / auto-SIB.X rules cannot drift between emit and predict.

static size_t predict_row_size(const EncRow& row,
                               const EncoderInstruction& instr_in,
                               MemBasePos mem_base_pos) {
    // Match encode_row's rule -- skip the mem-slot shift for VEX and EVEX
    // rows so predict sees the same layout the byte encoder does.
    EncoderInstruction instr = instr_in;
    const bool is_vex = rowIsVexOrEvex(row);
    if (!is_vex) {
        canonicalize_mem_slots(instr, mem_base_pos);
    }
    if (is_vex) {
        // EVEX is always four bytes (62 P0 P1 P2); VEX is 2-byte (0xC5+1) or 3-byte
        // (0xC4+2) by the shared form rule.
        const size_t prefix = (row.evex_info & Evex::kIsEvex) ? 4 : vex_prefix_len(row, instr, mem_base_pos);
        size_t bytes = prefix + 1;   // prefix bytes + opcode
        // Hoisted for the displacement accounting below, mirroring the emit
        // path's vex_sib.
        AutoSibDecision vex_sib{};
        if (row.has_modrm) {
            bytes += 1;
            if (row.modrm_rule & ModRm::kHasSib) {
                bytes += 1;
            } else {
                // Auto-SIB accounting via the shared decision: the VEX
                // emit path emits an auto-SIB byte (scaled index, or
                // rsp/r12-class base), and leaving it out under 3-byte
                // VEX (any r8+ operand, e.g.
                // `VFMADD213SS xmm, xmm, [r10+rdx*4]`) UNDERESTIMATES
                // by 1, a Rel8 hazard. Operand pick mirrors the VEX
                // emit path (semantic slots, no canonicalize shift).
                ModRm::Mod vm = static_cast<ModRm::Mod>(
                    row.modrm_rule & ModRm::kModMask);
                vex_sib = plan_auto_sib(
                    vm, 0,
                    memBaseReg(mem_base_pos, instr),
                    memIndexReg(mem_base_pos, instr),
                    instr.scale, false, instr.ripRelative);
                if (vex_sib.needed) bytes += 1;
            }
        }
        // Lockstep with the emit path: the absolute and RIP forms' mandatory
        // disp32 overrides the row's declared width.
        bytes += (vex_sib.disp32_forced ? 4u : row.disp_size) + row.imm_size;
        return bytes;
    }

    size_t bytes = 0;
    if (row.prefix) bytes += 1;

    // may_auto_sib_index hint (mem-form + no explicit SIB) comes from
    // the same helper the encoder uses. is_mem_form / explicit_sib are
    // still needed below for the SIB byte accounting.
    ModRm::Mod m =
        static_cast<ModRm::Mod>(row.modrm_rule & ModRm::kModMask);
    bool is_mem_form = row.has_modrm && (m != ModRm::Mod::RegReg);
    bool explicit_sib = row.has_modrm
                        && (row.modrm_rule & ModRm::kHasSib) != 0;
    bool may_auto_sib_index =
        may_use_auto_sib_index(row.has_modrm, row.modrm_rule);

    if (build_rex(row.rex_rule, instr, may_auto_sib_index,
                  mem_base_pos) != 0) bytes += 1;

    bytes += row.opcode_len;

    // Set when the auto-SIB decision resolves to the absolute (no-base) or RIP
    // form, which force a disp32 regardless of the width this row was selected for.
    bool disp32_forced = false;
    if (row.has_modrm) {
        bytes += 1;
        if (explicit_sib) {
            bytes += 1;
        } else if (is_mem_form) {
            // Auto-SIB byte accounting through the SAME decision the
            // encoder packs bytes from (reg_bits is irrelevant to the
            // count -- only `needed` is consulted).
            bool swap = (row.modrm_rule & ModRm::kRegFromRs1) != 0;
            VReg base_reg = swap ? instr.rd : instr.rs1;
            AutoSibDecision sib = plan_auto_sib(m, 0, base_reg,
                                                instr.rs2, instr.scale,
                                                explicit_sib, instr.ripRelative);
            if (sib.needed) bytes += 1;
            disp32_forced = sib.disp32_forced;
        }
    }

    // The absolute and RIP forms' disp32 is mandatory, so it overrides the row's
    // width -- the row may have been picked for a disp8 because its predicate
    // only inspected the displacement's magnitude (`fs:[0x28]`). Mirrors the
    // same override in encode_row; the two must agree or the predictor drifts.
    bytes += disp32_forced ? 4u : row.disp_size;
    bytes += row.imm_size;
    return bytes;
}

// Calculate the byte size emitted by a SelfEmitKind handler, given the
// operand shape. Deterministic ; throws on table-registration
// inconsistencies (kinds that should route through encode_row but were
// declared NONE-kind) and on unlowered runtime ops (INVARIANT_VIOLATION).
//
// Sizes are derived from each kind's byte emit handler in
// jit_emitter_self.cpp. Drift between this function and a handler is a
// hard failure -- the emitter's per-instruction loop cross-checks via
// `assert mb_size_diff == self_emit_kind_size(...)`.
// Byte size of a MOV_COALESCE op (COPY / MOV_RR / MOVSD_RR / MOVSS_RR).
// Self-move (rd==rs1) is elided -> 0. A GPR MOV_RR (COPY forces size 8) is
// REX.W + 89 + ModRM = 3. An FP reg-reg move (COPY lowers to MOVAPD_RR;
// MOVSD/MOVSS_RR) is <mandatory prefix> + 0F + opcode + ModRM = 4, +1 REX for
// xmm8-15. Predicting a flat 3 under-predicts every FP move by 1 -> the Jcc
// shortener drifts and throws Rel8-out-of-range in FP-heavy code. MOVSD_RR / MOVSS_RR are
// FP by their op; a COPY by its rd's register file, the one op of these whose file the op
// leaves open.
static inline size_t mov_coalesce_size(const EncoderInstruction& instr) {
    if (instr.rd != NO_REG && instr.rd == instr.rs1) return 0;
    if (instr.op == Op::COPY && instr.rd.cls == RegCls::Mask) return 5;   // kmovq k, k: VEX3 90 /r
    const bool fp = instr.op == Op::MOVSD_RR || instr.op == Op::MOVSS_RR ||
                    (instr.op == Op::COPY && instr.rd.cls == RegCls::Vec);
    if (fp) {
        size_t sz = 4;
        if (((instr.rd  != NO_REG) && (encIndex(instr.rd)  & 0x08)) ||
            ((instr.rs1 != NO_REG) && (encIndex(instr.rs1) & 0x08)))
            sz += 1;  // REX for extended XMM (xmm8-15)
        return sz;
    }
    return 3;
}

// Degenerate `lea rd, [rd]` (no index, disp 0) is elided to zero bytes
// by the LEA_COALESCE handler. One predicate for both size switches.
static bool lea_elided(const EncoderInstruction& i) {
    return i.rd != NO_REG && i.rd == i.rs1
           && i.rs2 == NO_REG && i.disp == 0;
}

size_t self_emit_kind_size(SelfEmitKind kind, const EncoderInstruction& instr) {
    switch (kind) {
        case SelfEmitKind::SKIP:
            // NOP / PHI / SPILL / RELOAD / RETURN / ALLOC_LOCALS /
            // STACK_ALLOC / SCOPE_* / CONSUME_SLOT / DEBUG_BOUNDS_CHECK.
            // Emits zero bytes.
            //
            // MOVE_OWNERSHIP is MOV_COALESCE, not SKIP: it defines a register
            // and the interpreter moves the value, so emitting nothing would
            // drop the move whenever the allocator does not coalesce rd and
            // rs1 into one register.
            return 0;

        case SelfEmitKind::MOV_COALESCE:
            // COPY / MOV_RR / MOVSD_RR / MOVSS_RR : self-move elided (0),
            // GPR MOV_RR = 3, FP reg-reg move = 4 (+REX for xmm8-15).
            return mov_coalesce_size(instr);

        case SelfEmitKind::LEA_COALESCE:
            // LEA_R : skipped for degenerate `lea rd, [rd]` ; else a
            // standard LEA encoding (REX.W + 8D + ModRM + optional SIB
            // + optional disp). 5 covers the common [base+disp8] shape
            // -- kind-only callers have no EncRow ; instr_emit_size
            // routes the non-elided case through predict_row_size for
            // the exact length.
            if (lea_elided(instr)) return 0;
            return 5;

        case SelfEmitKind::SETCC_ZEXT: {
            // setcc r8 (0F 9x ModRM = 3 bytes) + movzx r64, r8 (REX 0F B6
            // ModRM = 4 bytes). The setcc gains a REX byte (-> 4) whenever its
            // byte destination needs one : r8-r15 (REX.B) OR spl/bpl/sil/dil
            // (the mandatory REX so r/m 4-7 is the new low byte, not ah/ch/dh/
            // bh). Both cases are exactly `rd index >= 4`. Must match the REX
            // build_rex forces for the size=1 setcc in emit_setcc_with_zext,
            // or the cursor drifts and emit_jcc_shorten mis-sizes a Rel8.
            // FLAG_SETCC_BYTE: the register is zero already, the MOVZX is not emitted.
            uint8_t rd_idx =
                (instr.rd != NO_REG) ? encIndex(instr.rd) : 0;
            const size_t setcc = (rd_idx >= 4) ? 4 : 3;
            return instr.hasFlag(FLAG_SETCC_BYTE) ? setcc : setcc + 4;
        }

        case SelfEmitKind::DIVMOD:
            // mov rax, rs1 (3) + (cqo | xor rdx,rdx) (2-3) +
            // (i)div rs2 (3) + mov rd, (rax|rdx) (3) = ~12-13 bytes.
            return 13;

        case SelfEmitKind::SSE_NONCOMM_RR: {
            // After emit_prepare's 2-addr conversion (rs2 == NO_REG) the op is
            // a DISPATCH of its own row. The 3-addr case (rd == rs2 != rs1) is
            // its VEX three-operand twin (emitSseNonCommRR), sized as that op:
            // 4 bytes with a two-byte VEX prefix, more with xmm8-15 or EVEX.
            EncoderInstruction twin = instr;
            if (instr.rs2 != NO_REG) {
                switch (instr.op) {
                    case Op::SUBSS_RR: twin.op = Op::VSUBSS_RRR; break;
                    case Op::SUBSD_RR: twin.op = Op::VSUBSD_RRR; break;
                    case Op::DIVSS_RR: twin.op = Op::VDIVSS_RRR; break;
                    case Op::DIVSD_RR: twin.op = Op::VDIVSD_RRR; break;
                    default:
                        throw std::runtime_error(std::string("self_emit_kind_size: SSE_NONCOMM_RR on ") +
                                                 opToString(instr.op));
                }
            }
            const EncRow& row = enc_row(enc(twin.op), twin.size, false, twin);
            return predict_row_size(row, twin, desc(twin.op).mem_base_pos);
        }

        // The kinds below DO have non-NONE EncDesc rows ; the encoder
        // takes the encode_row path for them. Reaching here means an
        // instr_table.cpp row declared self_emit_kind=<this> but
        // EncDesc::EncKind=NONE -- a table inconsistency. Throw.
        case SelfEmitKind::DISPATCH:
        case SelfEmitKind::JCC:
        case SelfEmitKind::JMP:
        case SelfEmitKind::SSE_RM_FP_CONST:
        case SelfEmitKind::SSE_RM_MEM:
            throw std::runtime_error(
                std::string("self_emit_kind_size : op ")
                + (desc(instr.op).mnemonic ? desc(instr.op).mnemonic : "<?>")
                + " has SelfEmitKind="
                + std::to_string(static_cast<int>(kind))
                + " but EncDesc::EncKind==NONE (instr_table inconsistency)");

        case SelfEmitKind::INVARIANT_VIOLATION:
            // Runtime op (DROP / CORO_YIELD / CALL / etc.) that
            // should have been replaced by primitive IR via
            // emitLowerRuntimeOps before byte emit. Surface loudly.
            throw std::runtime_error(
                std::string("self_emit_kind_size : runtime op ")
                + (desc(instr.op).mnemonic ? desc(instr.op).mnemonic : "<?>")
                + " with SelfEmitKind::INVARIANT_VIOLATION reached the "
                  "size predictor ; emitLowerRuntimeOps should have lowered it");

        case SelfEmitKind::ASM_BLOCK:
            // ASM_BLOCK's byte output = sum of payload.instructions' sizes.
            // The payload list lives on the transphorm-side `Function::
            // asmBlockPayloads` table -- inphorm has no access. Consumers
            // (kTraceInstrSize cross-check ; emit_jcc_shorten cursor walks ;
            // block_layout's loop-size gate) must detect Op::ASM_BLOCK first
            // and route through `transphorm::asmBlockEmitSize(fn, instr)`
            // before reaching this predictor. A throw here means a new
            // consumer forgot to special-case -- fail loud so the missing
            // branch surfaces at the first run instead of silently
            // miscomputing cursor offsets (-> Rel8 overflow in
            // emit_jcc_shorten -> bad code at finalize).
            throw std::runtime_error(
                "self_emit_kind_size : ASM_BLOCK queried -- size lives on "
                "transphorm's Function::asmBlockPayloads side table ; the "
                "caller must detect Op::ASM_BLOCK first and route through "
                "asmBlockEmitSize(fn, instr)");
    }
    throw std::runtime_error(
        "self_emit_kind_size : unknown SelfEmitKind="
        + std::to_string(static_cast<int>(kind)));
}

// Calculate the exact byte count `instr` will emit. Deterministic ;
// throws on table-registration inconsistencies and unlowered runtime ops
// (the JIT-time emitter has lowered every runtime op by then, so seeing
// one here is a bug). Used by post-lowering consumers : emit_jcc_shorten
// computing displacements, byte-emit cross-check assertions.
//
// Legacy prefixes the encoding row does not know about, because they are
// properties of THIS instruction rather than of the opcode: the LOCK bit and
// the memory operand's segment override. encode_row emits both ahead of
// everything else, so the size predictor has to count them -- an
// under-prediction drifts emit_jcc_shorten's cursor and can overflow a rel8.
static size_t instr_emit_size_row(const EncoderInstruction& instr);

size_t instr_emit_size(const EncoderInstruction& instr) {
    size_t n = instr_emit_size_row(instr);
    if (instr.hasFlag(FLAG_LOCK)) ++n;
    if (instr.segOverride)        ++n;
    return n;
}

// Size of everything the ROW accounts for.
static size_t instr_emit_size_row(const EncoderInstruction& instr) {
    // Jccs predict at their REL32 table size here, i.e. the CONSERVATIVE
    // size: rel8 selection is the emitter's relaxation fixpoint's job and
    // happens after.
    //
    // NB this makes the function unsuitable for measuring a loop body: it
    // over-states every Jcc by 4 and counts fall-through jmps the emitter
    // elides, and an over-stated loop buys a smaller alignment budget and
    // silently refuses the pad. Loop sizing uses real emitted lengths from
    // the previous relaxation round (jit_emitter_self.cpp).

    // FLAG_CALL_DIRECT_REL32 (compiler-side bit 17 ; see transphorm/
    // ir_instruction.h) marks a direct CALL_R that the JIT byte emitter
    // rewrites to a 5-byte `E8 <rel32>` direct call -- not the table-driven
    // `call rd` encoding. Predict 5 here so emit_jcc_shorten's cursor math
    // matches the bytes actually written. inphorm hard-codes the bit (it
    // lives in the compiler-only flag region). Only on the two ops the emitter
    // rewrites, as the emitter itself checks: the bit on any other op is not a
    // direct call, and reading it there would mispredict a load as 5 bytes.
    constexpr InstrFlagBits kFlagCallDirectRel32 = 1u << 17;
    if ((instr.op == Op::CALL_R || instr.op == Op::JMP_R) &&
        (instr.flags & kFlagCallDirectRel32) != 0) return 5;

    // Route by SelfEmitKind, NOT by EncKind -- the byte emitter does
    // the same. Some ops have an EncRow registered (EncKind != NONE)
    // BUT a custom SelfEmitKind handler that wraps the row's bytes
    // with extra prefixes / suffixes / elision logic. Routing by
    // EncKind alone would call predict_row_size for those ops and
    // miss the wrapper bytes -- cursor drift -> Rel8 overflow in
    // emit_jcc_shorten.
    SelfEmitKind kind = desc(instr.op).self_emit_kind;
    const EncDesc& encDesc = enc(instr.op);
    switch (kind) {
        case SelfEmitKind::SKIP:
        case SelfEmitKind::MOV_COALESCE:
        case SelfEmitKind::SETCC_ZEXT:
        case SelfEmitKind::DIVMOD:
        case SelfEmitKind::SSE_NONCOMM_RR:
            // Pure kind-determined sizes : ONE switch body owns them
            // (self_emit_kind_size). Duplicated arms here would drift --
            // a flat MOV_COALESCE=3 vs mov_coalesce_size's FP/REX-aware
            // answer overflows Rel8 in FP-heavy code.
            return self_emit_kind_size(kind, instr);

        case SelfEmitKind::LEA_COALESCE:
            // Elision decision is shared ; the non-elided length is
            // NOT delegated -- the EncRow path below gives the exact
            // LEA byte count where the kind-only switch approximates 5.
            if (lea_elided(instr)) return 0;
            break;   // fall through to encode_row for the LEA EncRow

        case SelfEmitKind::SSE_RM_FP_CONST:
        case SelfEmitKind::SSE_RM_MEM: {
            // These layer additional bytes around encode_row ; predicted as
            // the row for now, drift surfacing via the emitter's
            // PHORM_TRACE_INSTR_SIZE cross-check.
            bool is_signed = (instr.flags & FLAG_SIGNED) != 0;
            const EncRow& row = enc_row(encDesc, instr.size, is_signed, instr);
            return predict_row_size(row, instr, desc(instr.op).mem_base_pos);
        }

        case SelfEmitKind::JCC:
        case SelfEmitKind::JMP:
            // Context-dependent (cursor mod 32 -> erratum pad ; JMP
            // fall-through elision -> 0 bytes). The cursor walks in
            // emit_jcc_shorten and the JIT block_layout consumer each
            // own their own cursor-aware accounting. Return the base
            // rel32 size (5 for JMP, 6 for Jcc) here ; the caller is
            // responsible for adding pads / elision.
            return (kind == SelfEmitKind::JMP) ? 5 : 6;

        case SelfEmitKind::DISPATCH:
            break;   // pure encode_row path

        case SelfEmitKind::INVARIANT_VIOLATION:
        case SelfEmitKind::ASM_BLOCK:
            // Both throw with the full diagnostic (unlowered runtime
            // op / ASM_BLOCK-needs-side-table) -- delegated so the
            // message lives in ONE switch.
            return self_emit_kind_size(kind, instr);
    }

    // Fall-through cases (DISPATCH / un-elided MOV_COALESCE / LEA_COALESCE) :
    // delegate to predict_row_size on the EncRow.
    if (encDesc.kind == EncDesc::EncKind::NONE) {
        throw std::runtime_error(
            std::string("instr_emit_size : op ")
            + (desc(instr.op).mnemonic ? desc(instr.op).mnemonic : "<?>")
            + " has SelfEmitKind="
            + std::to_string(static_cast<int>(kind))
            + " but EncDesc::EncKind == NONE (instr_table inconsistency)");
    }
    bool is_signed = (instr.flags & FLAG_SIGNED) != 0;
    const EncRow& row = enc_row(encDesc, instr.size, is_signed, instr);
    return predict_row_size(row, instr, desc(instr.op).mem_base_pos);
}

// Conservative wrapper. Same as `instr_emit_size` except runtime ops
// (SelfEmitKind::INVARIANT_VIOLATION) return a 5-byte heuristic instead
// of throwing -- matches `call rel32`, the most common runtime-op
// shape, tight enough that the consumer (block_layout's
// loop-size gate, a 96-byte threshold check) tolerates the imprecision.
// Used by SHARED-pipeline consumers that see runtime ops still in the
// IR (lowering hasn't happened yet) ; JIT-time consumers should use
// `instr_emit_size` directly so a missed lowering surfaces loudly.
size_t predict_instr_size(const EncoderInstruction& instr) {
    const EncDesc& encDesc = enc(instr.op);
    if (encDesc.kind == EncDesc::EncKind::NONE
        && desc(instr.op).self_emit_kind == SelfEmitKind::INVARIANT_VIOLATION) {
        return 5;
    }
    return instr_emit_size(instr);
}
