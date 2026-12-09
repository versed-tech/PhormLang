#include <inphorm/mach_buffer.h>

#include <cassert>
#include <cstdio>     // snprintf for Rel8-range diagnostic
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

MachBuffer::MachBuffer() {
    bytes_.reserve(4096);   // matches Cranelift's per-function initial size
}

MachBuffer::MachBuffer(size_t initial_capacity) {
    bytes_.reserve(initial_capacity);
}

// ============================================================================
// Direct byte emission
// ============================================================================

void MachBuffer::emit_u8(uint8_t b) {
    bytes_.push_back(b);
}

void MachBuffer::emit_u16(uint16_t v) {
    bytes_.push_back(static_cast<uint8_t>(v & 0xFF));
    bytes_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void MachBuffer::emit_u32(uint32_t v) {
    bytes_.push_back(static_cast<uint8_t>(v & 0xFF));
    bytes_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    bytes_.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    bytes_.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

void MachBuffer::emit_u64(uint64_t v) {
    emit_u32(static_cast<uint32_t>(v & 0xFFFFFFFFu));
    emit_u32(static_cast<uint32_t>(v >> 32));
}

void MachBuffer::emit(const uint8_t* bytes, size_t n) {
    bytes_.insert(bytes_.end(), bytes, bytes + n);
}

void MachBuffer::emit_int(int64_t value, uint8_t byte_count) {
    switch (byte_count) {
        case 1: emit_u8(static_cast<uint8_t>(value & 0xFF)); break;
        case 2: emit_u16(static_cast<uint16_t>(value & 0xFFFF)); break;
        case 4: emit_u32(static_cast<uint32_t>(value & 0xFFFFFFFFu)); break;
        case 8: emit_u64(static_cast<uint64_t>(value)); break;
        default: assert(false && "emit_int: byte_count must be 1/2/4/8");
    }
}

// ============================================================================
// Labels
// ============================================================================

LabelId MachBuffer::label() {
    LabelId id = static_cast<LabelId>(labels_.size());
    labels_.push_back({ kUnbound });
    return id;
}

void MachBuffer::bind(LabelId id) {
    assert(id < labels_.size() && "bind: invalid label");
    assert(labels_[id].offset == kUnbound && "bind: label already bound");
    labels_[id].offset = static_cast<uint32_t>(bytes_.size());
}

void MachBuffer::reset() {
    bytes_.clear();
    labels_.clear();
    fixups_.clear();
    records_.clear();   // each relaxation round re-emits the whole function
    finalized_ = false;
}

void MachBuffer::record(const EncoderInstruction& instr, size_t start) {
    if (!logging_) return;
    EmitRecord r{};
    r.kind   = EmitRecord::Kind::Instr;
    r.offset = static_cast<uint32_t>(start);
    r.length = static_cast<uint32_t>(bytes_.size() - start);
    r.instr  = instr;
    records_.push_back(r);
}

MachBuffer::Gap MachBuffer::first_gap() const {
    size_t expect = 0;
    for (const EmitRecord& r : records_) {
        if (r.offset > expect) return { true, false, expect, r.offset };
        if (r.offset < expect) return { true, true, r.offset, expect };
        expect = r.offset + r.length;
    }
    if (expect != bytes_.size()) return { true, false, expect, bytes_.size() };
    return { false, false, 0, 0 };
}

void MachBuffer::record_data(size_t start) {
    if (!logging_) return;
    EmitRecord r{};
    r.kind   = EmitRecord::Kind::Data;
    r.offset = static_cast<uint32_t>(start);
    r.length = static_cast<uint32_t>(bytes_.size() - start);
    records_.push_back(r);
}

void MachBuffer::use(LabelId id, RelKind kind) {
    assert(id < labels_.size() && "use: invalid label");

    // Reserve placeholder bytes; finalize() will overwrite.
    uint32_t patch_offset = static_cast<uint32_t>(bytes_.size());
    switch (kind) {
        case RelKind::Rel8:
            bytes_.push_back(0);
            break;
        case RelKind::Rel32:
        case RelKind::Rel8Preferred:   // treated as Rel32 (no relax)
            emit_u32(0);
            break;
    }
    fixups_.push_back({ patch_offset, id, kind, static_cast<uint32_t>(bytes_.size()) });
    extend_record_over(patch_offset);
}

void MachBuffer::emit_rel32_placeholder() {
    const size_t at = bytes_.size();
    emit_u32(0);
    extend_record_over(at);
}

// The bytes from `at` to the cursor are the displacement of the instruction just
// encoded (a Jcc/JMP, a direct call): that record grows to cover them. Only when the
// record ends exactly at `at` -- a placeholder after anything else stays unrecorded and
// fails the tiling check.
void MachBuffer::extend_record_over(size_t at) {
    if (!logging_ || records_.empty()) return;
    EmitRecord& last = records_.back();
    if (last.kind == EmitRecord::Kind::Instr && last.offset + last.length == at)
        last.length = static_cast<uint32_t>(bytes_.size() - last.offset);
}

void MachBuffer::use_at(LabelId id, size_t patch_offset, size_t next_ip) {
    assert(id < labels_.size() && "use_at: invalid label");
    if (patch_offset + 4 > next_ip || next_ip > bytes_.size()) {
        throw std::runtime_error("MachBuffer::use_at: rel32 at " + std::to_string(patch_offset) +
                                 " does not end at or before next_ip " + std::to_string(next_ip) +
                                 " within the " + std::to_string(bytes_.size()) + " bytes written");
    }
    fixups_.push_back({ static_cast<uint32_t>(patch_offset), id, RelKind::Rel32,
                        static_cast<uint32_t>(next_ip) });
}

bool MachBuffer::is_bound(LabelId id) const {
    assert(id < labels_.size());
    return labels_[id].offset != kUnbound;
}

uint32_t MachBuffer::bound_offset(LabelId id) const {
    assert(id < labels_.size());
    assert(labels_[id].offset != kUnbound);
    return labels_[id].offset;
}

// ============================================================================
// Alignment -- Intel SDM Vol 2 §4.3 Table 4-12 (multi-byte NOP encodings).
// Up to 9 bytes per NOP; larger pads use multiple 9-byte NOPs.
// ============================================================================

// One NOP of length `len` (1..9). Returns the byte sequence.
static const uint8_t* nop_bytes(uint8_t len) {
    static const uint8_t k1[] = { 0x90 };
    static const uint8_t k2[] = { 0x66, 0x90 };
    static const uint8_t k3[] = { 0x0F, 0x1F, 0x00 };
    static const uint8_t k4[] = { 0x0F, 0x1F, 0x40, 0x00 };
    static const uint8_t k5[] = { 0x0F, 0x1F, 0x44, 0x00, 0x00 };
    static const uint8_t k6[] = { 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00 };
    static const uint8_t k7[] = { 0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00 };
    static const uint8_t k8[] = { 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 };
    static const uint8_t k9[] = { 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 };
    switch (len) {
        case 1: return k1; case 2: return k2; case 3: return k3;
        case 4: return k4; case 5: return k5; case 6: return k6;
        case 7: return k7; case 8: return k8; case 9: return k9;
        default: return nullptr;
    }
}

void MachBuffer::align(uint8_t n, uint8_t max_pad) {
    assert(n != 0 && (n & (n - 1)) == 0 && "align: n must be a power of two");
    assert(n <= 64 && "align: n must be <= 64");

    uint8_t cur_mod = static_cast<uint8_t>(bytes_.size() % n);
    if (cur_mod == 0) return;        // already aligned

    uint8_t pad_needed = n - cur_mod;
    if (pad_needed > max_pad) return; // budget exceeded; skip
    emit_nop_run(pad_needed, n, max_pad);
}

void MachBuffer::pad(size_t len) {
    if (len > 0) emit_nop_run(len, 0, 0);
}

void MachBuffer::emit_nop_run(size_t len, uint8_t align_to, uint8_t align_budget) {
    const size_t start = bytes_.size();
    // Emit 9-byte NOPs while we can; finish with a smaller one.
    while (len >= 9) {
        emit(nop_bytes(9), 9);
        len -= 9;
    }
    if (len > 0) {
        emit(nop_bytes(static_cast<uint8_t>(len)), len);
    }
    if (logging_) {
        EmitRecord r{};
        r.kind        = EmitRecord::Kind::Pad;
        r.offset      = static_cast<uint32_t>(start);
        r.length      = static_cast<uint32_t>(bytes_.size() - start);
        r.alignTo     = align_to;
        r.alignBudget = align_budget;
        records_.push_back(r);
    }
}

// ============================================================================
// Finalization -- walk fixup list, patch every label-use displacement
// ============================================================================

// Patch `byte_count` bytes at `dst` with the signed `value` (little-endian).
static void patch_int(uint8_t* dst, int64_t value, uint8_t byte_count) {
    switch (byte_count) {
        case 1: dst[0] = static_cast<uint8_t>(value & 0xFF); break;
        case 4:
            dst[0] = static_cast<uint8_t>(value & 0xFF);
            dst[1] = static_cast<uint8_t>((value >> 8) & 0xFF);
            dst[2] = static_cast<uint8_t>((value >> 16) & 0xFF);
            dst[3] = static_cast<uint8_t>((value >> 24) & 0xFF);
            break;
        default: assert(false && "patch_int: byte_count must be 1 or 4");
    }
}

void MachBuffer::finalize() {
    assert(!finalized_ && "finalize: already finalized");

    for (const Fixup& f : fixups_) {
        assert(f.label < labels_.size());
        assert(labels_[f.label].offset != kUnbound &&
               "finalize: a referenced label was never bound");

        uint32_t target = labels_[f.label].offset;
        uint8_t  width  = (f.kind == RelKind::Rel8) ? 1 : 4;

        // Displacement is from the address of the next instruction to the
        // target: the end of the patched bytes for a branch, the end of the
        // instruction for a RIP operand.
        int64_t disp = static_cast<int64_t>(target) - static_cast<int64_t>(f.next_ip);

        if (f.kind == RelKind::Rel8) {
            if (disp < std::numeric_limits<int8_t>::min() ||
                disp > std::numeric_limits<int8_t>::max()) {
                // Fail loud rather than silently truncating to a wrong
                // target. emit_jcc_shorten marks forward Jccs short
                // based on its own cursor walk ; if that walk drifts from
                // the emitter's cursor (instr_emit_size mismatch on any
                // instruction between the Jcc and its target), we land
                // here. JitSelfEmitter::emit wraps finalize() to label
                // the throw with the function name.
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "Rel8 displacement OUT OF RANGE: disp=%lld patch_off=%u target=%u",
                    (long long)disp, (unsigned)f.patch_offset, (unsigned)target);
                throw std::runtime_error(buf);
            }
        } else {
            assert(disp >= std::numeric_limits<int32_t>::min() &&
                   disp <= std::numeric_limits<int32_t>::max() &&
                   "Rel32 displacement out of range");
        }

        patch_int(bytes_.data() + f.patch_offset, disp, width);
    }

    finalized_ = true;
}
