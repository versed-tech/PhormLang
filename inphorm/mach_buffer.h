#pragma once

// ============================================================================
// MachBuffer — append-only byte buffer with labels, alignment, relocations
// ============================================================================
//
// Foundation of the self-emitter. Owns the bytes-being-emitted plus
// the bookkeeping an assembler would otherwise hide: forward label
// references, branch displacement fixups, cursor-aware alignment
// padding, and native relocation records.
//
// A branch use is reserved as 4 bytes (Rel32) and patched at
// `finalize()` time with the signed 32-bit displacement, unless the
// caller asks for `Rel8` explicitly and gets a 1-byte fixup. The
// buffer itself does no branch relaxation (see reset()).
//
// Reference: Cranelift `cranelift/codegen/src/machinst/buffer.rs`
// for a single-pass relaxation design.

#include <inphorm/encoder_instruction.h>

#include <cstdint>
#include <vector>

// Opaque label handle, indexes into MachBuffer's internal label table.
using LabelId = uint32_t;
constexpr LabelId kInvalidLabel = 0xFFFFFFFFu;

// Branch displacement size + interpretation.
enum class RelKind : uint8_t {
    // 1-byte signed displacement. Use only when the target is bound
    // earlier in the same buffer (backward jump) AND known to be in
    // range. Caller's responsibility -- finalize() asserts the fit.
    Rel8,

    // 4-byte signed displacement. Suitable for any near jump within
    // a single function. The conservative default.
    Rel32,

    // Caller hint: "this branch is likely short". Treated identically
    // to Rel32 -- emits 4 bytes, patched as int32 at finalize.
    Rel8Preferred,
};


// One entry of the emit log: the bytes [offset, offset +
// length) are an instruction, alignment padding, or data. A listing renders these records
// and nothing else, so it shows exactly the bytes that were written.
struct EmitRecord {
    enum class Kind : uint8_t { Instr, Pad, Data };
    Kind               kind;
    uint32_t           offset;
    uint32_t           length;
    EncoderInstruction instr;        // Kind::Instr
    uint8_t            alignTo;      // Kind::Pad: the boundary asked for
    uint8_t            alignBudget;  // Kind::Pad: the most padding allowed
};

class MachBuffer {
public:
    MachBuffer();
    explicit MachBuffer(size_t initial_capacity);

    // ---- Direct byte emission --------------------------------------
    void emit_u8(uint8_t b);
    void emit_u16(uint16_t v);
    void emit_u32(uint32_t v);
    void emit_u64(uint64_t v);
    void emit(const uint8_t* bytes, size_t n);

    // Emit `value` as `byte_count`-byte little-endian. byte_count
    // must be 1/2/4/8. For 1/2/4 the value is truncated.
    void emit_int(int64_t value, uint8_t byte_count);

    // ---- Labels ----------------------------------------------------
    // Create a new label, initially unbound. Returns its handle.
    LabelId label();

    // Bind a label to the current cursor. The label must not already
    // be bound.
    void bind(LabelId);

    // Emit a placeholder for a branch displacement to `label` and
    // record a fixup so finalize() can patch the right value once
    // every bind() has landed. Width depends on RelKind:
    //   Rel8           -> 1 byte placeholder
    //   Rel32          -> 4 byte placeholder
    //   Rel8Preferred  -> 4 byte placeholder (treated as Rel32)
    void use(LabelId label, RelKind kind);

    // A rel32 to `label` in bytes ALREADY written at `patch_offset` -- a RIP-relative
    // operand's disp32, which its table row encodes like any displacement. It counts
    // from `next_ip`, the end of the instruction, which is past the disp32 whenever an
    // immediate follows it.
    void use_at(LabelId label, size_t patch_offset, size_t next_ip);

    // Four zero bytes: the rel32 of the instruction just encoded, patched OUTSIDE the
    // buffer (a direct call's reloc, stamped by the code cache). Part of that
    // instruction's record, as a label use's placeholder is.
    void emit_rel32_placeholder();

    // ---- Alignment -------------------------------------------------
    // Emit NOPs to align cursor to the next `n`-byte boundary, but
    // only if the required pad is <= `max_pad`. Otherwise no padding
    // emitted (alignment skipped -- the caller decides whether to
    // accept the unalignment or take other action).
    //
    // Uses x86-64's multi-byte NOP encodings (Intel SDM Vol 2 §4.3
    // Table 4-12). Important: do NOT emit dozens of 1-byte 0x90s --
    // the front end hates that, and a single 9-byte NOP retires in
    // one µop on modern cores.
    //
    // `n` must be a power of two in [1, 64].
    void align(uint8_t n, uint8_t max_pad);

    // Emit exactly `len` bytes of NOPs, unconditionally (an offset probe: it shifts
    // everything after it and nothing else). Logged as a Pad with alignTo 0.
    void pad(size_t len);

    // ---- Emit log (listing capture) --------------------------------
    // Off unless a listing is captured. Every encoder records the instruction it wrote,
    // once, after writing it: the bytes [start, cursor()) are `instr`. A label use that
    // immediately follows a record is that instruction's displacement and extends it;
    // `align` records its padding. reset() clears the log with the bytes.
    void set_logging(bool on) { logging_ = on; }
    bool logging() const { return logging_; }
    void record(const EncoderInstruction& instr, size_t start);
    // The bytes [start, cursor()) are data (a constant pool entry), not an instruction.
    void record_data(size_t start);
    const std::vector<EmitRecord>& records() const { return records_; }
    // Whether the log TILES the bytes: every byte in exactly one record. `found` is false
    // when it does; otherwise [start, end) is the first range no record covers, or, with
    // `twice`, the first range two records claim.
    struct Gap { bool found; bool twice; size_t start; size_t end; };
    Gap first_gap() const;

    // ---- Cursor + finalization -------------------------------------
    // Current byte offset (also: byte count emitted so far).
    size_t cursor() const { return bytes_.size(); }

    // Whether a label has been bound. Useful for diagnostics.
    bool is_bound(LabelId) const;
    uint32_t bound_offset(LabelId) const;

    // Walk the fixup list and patch label-use displacements. Must be
    // called after every bind() but before reading data() / relocs().
    // Asserts that every used label has been bound.
    void finalize();

    // Reset to the just-constructed state (empty bytes, no labels /
    // fixups / relocs, not finalized) while KEEPING the reserved byte
    // capacity. Used by the JIT emitter's iterated branch-relaxation
    // loop, which re-emits the whole function each round with grown
    // branch sizes until the rel8/rel32 decision set reaches a fixpoint.
    // Every round lays out with the REAL encoder + REAL padding, so the
    // converged layout equals the emitted bytes by construction -- no
    // separate size-mirror to drift. Labels are cleared (not just
    // unbound): the emitter re-allocates its block labels each round.
    void reset();

    // After finalize(): the contiguous bytes ready to copy into the
    // executable slot.
    const uint8_t* data() const { return bytes_.data(); }
    size_t         size() const { return bytes_.size(); }

private:
    void extend_record_over(size_t at);
    // The NOP run align() and pad() share, logged as one Pad record.
    void emit_nop_run(size_t len, uint8_t align_to, uint8_t align_budget);

    struct Fixup {
        uint32_t patch_offset;   // offset in `bytes_` to overwrite
        LabelId  label;
        RelKind  kind;
        uint32_t next_ip;        // where the displacement counts from
    };

    struct LabelEntry {
        uint32_t offset;         // bound offset, or `kUnbound`
    };

    static constexpr uint32_t kUnbound = 0xFFFFFFFFu;

    std::vector<uint8_t>     bytes_;
    std::vector<LabelEntry>  labels_;
    std::vector<Fixup>       fixups_;
    std::vector<EmitRecord>  records_;
    bool                     logging_ = false;
    bool                     finalized_ = false;
};
