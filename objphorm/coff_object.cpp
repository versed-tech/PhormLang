#include <objphorm/coff_object.h>

#include <algorithm>   // std::stable_sort: relocation records in offset order
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint16_t kMachineAmd64      = 0x8664;   // IMAGE_FILE_MACHINE_AMD64
constexpr size_t   kFileHeaderSize    = 20;
constexpr size_t   kSectionHeaderSize = 40;
constexpr size_t   kRelocSize         = 10;
constexpr size_t   kSymbolSize        = 18;
constexpr uint8_t  kStorageExternal   = 2;        // IMAGE_SYM_CLASS_EXTERNAL
constexpr uint8_t  kStorageStatic     = 3;        // IMAGE_SYM_CLASS_STATIC
constexpr uint16_t kTypeFunction      = 0x20;     // IMAGE_SYM_DTYPE_FUNCTION << 4

// IMAGE_SCN_* flags.
constexpr uint32_t kCntCode        = 0x00000020;
constexpr uint32_t kCntInitData    = 0x00000040;
constexpr uint32_t kAlign1         = 0x00100000;
constexpr uint32_t kAlign4         = 0x00300000;
constexpr uint32_t kAlign8         = 0x00400000;
constexpr uint32_t kAlign64        = 0x00700000;
static_assert(kCodeSectionAlign == 64, ".text below spells IMAGE_SCN_ALIGN_64BYTES");
constexpr uint32_t kMemDiscardable = 0x02000000;
constexpr uint32_t kMemExecute     = 0x20000000;
constexpr uint32_t kMemRead        = 0x40000000;
constexpr uint32_t kMemWrite       = 0x80000000;

struct CoffSection {
    const char* name;   // at most 8 bytes
    uint32_t    characteristics;
};

CoffSection coffSection(SectionKind kind) {
    switch (kind) {
        case SectionKind::Code:         return {".text",  kCntCode | kAlign64 | kMemExecute | kMemRead};
        case SectionKind::ReadOnlyData: return {".rdata", kCntInitData | kAlign8 | kMemRead};
        case SectionKind::Data:         return {".data",  kCntInitData | kAlign64 | kMemRead | kMemWrite};
        // The exception directory's RUNTIME_FUNCTION entries: three 4-byte RVAs each.
        case SectionKind::UnwindTable:  return {".pdata", kCntInitData | kAlign4 | kMemRead};
        case SectionKind::UnwindInfo:   return {".xdata", kCntInitData | kAlign8 | kMemRead};
        // As MSVC flags it: the linker reads it into the PDB and leaves it out of the image.
        case SectionKind::DebugSymbols: return {".debug$S", kCntInitData | kAlign1 | kMemDiscardable | kMemRead};
        case SectionKind::Resources:    return {".rsrc",  kCntInitData | kAlign4 | kMemRead};
        default: throw std::runtime_error("serializeCoff: unknown section kind");
    }
}

// IMAGE_REL_AMD64_*.
uint16_t coffRelocType(RelocKind kind) {
    switch (kind) {
        case RelocKind::Abs64:      return 0x0001;   // ADDR64
        case RelocKind::Abs32:      return 0x0002;   // ADDR32
        case RelocKind::ImageRel32: return 0x0003;   // ADDR32NB
        case RelocKind::PcRel32:    return 0x0004;   // REL32
        case RelocKind::SectionIndex16: return 0x000A;   // SECTION
        case RelocKind::SectionRel32:   return 0x000B;   // SECREL
        case RelocKind::GotLoad32:
            throw std::runtime_error("serializeCoff: a GOT load has no COFF form (a COFF image "
                                     "takes a constant as an Abs32 immediate)");
        case RelocKind::TlsDescLea:
        case RelocKind::TlsDescCall:
            throw std::runtime_error("serializeCoff: a TLS descriptor has no COFF form (a Win64 "
                                     "image reaches its per-thread block through a TEB slot)");
        default: throw std::runtime_error("serializeCoff: unknown relocation kind");
    }
}

void put16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v));
    out.push_back(static_cast<uint8_t>(v >> 8));
}
void put32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
uint32_t narrow32(size_t v, const char* what) {
    if (v > 0xFFFFFFFFu) throw std::runtime_error(std::string("serializeCoff: ") + what + " exceeds 4 GB");
    return static_cast<uint32_t>(v);
}

// IMAGE_SCN_LNK_NRELOC_OVFL: the section's relocations outnumber the header's 16-bit count, which
// then reads 0xFFFF; the first relocation entry holds the real count (itself included) where an
// entry's address goes. As LLVM's writer, from 0xFFFF on: a count of exactly 0xFFFF would read as
// the overflow marker.
constexpr uint32_t kScnLnkNrelocOvfl = 0x01000000;

bool relocsOverflow(const ObjectFile::Section& sec) { return sec.relocs.size() >= 0xFFFF; }

}  // namespace

std::vector<uint8_t> serializeCoff(const ObjectFile& object) {
    const std::vector<ObjectFile::Section>& sections = object.sections;
    const std::vector<ObjectFile::Symbol>& symbols = object.symbols;
    if (sections.size() > 0x7FFE) throw std::runtime_error("serializeCoff: too many sections");

    // Layout: file header, section headers, each section's data then its relocations,
    // the symbol table, the string table.
    std::vector<uint32_t> dataAt(sections.size()), relocsAt(sections.size());
    size_t at = kFileHeaderSize + kSectionHeaderSize * sections.size();
    for (size_t s = 0; s < sections.size(); ++s) {
        const ObjectFile::Section& sec = sections[s];
        dataAt[s] = sec.bytes.empty() ? 0 : narrow32(at, "the object");
        at += sec.bytes.size();
        relocsAt[s] = sec.relocs.empty() ? 0 : narrow32(at, "the object");
        at += kRelocSize * (sec.relocs.size() + (relocsOverflow(sec) ? 1 : 0));
    }
    const uint32_t symbolTableAt = narrow32(at, "the object");

    // Names longer than 8 bytes live in the string table, which starts with its own size.
    std::vector<uint8_t> strings(4, 0);
    std::vector<uint32_t> nameAt(symbols.size(), 0);
    for (size_t i = 0; i < symbols.size(); ++i) {
        const std::string& n = symbols[i].name;
        if (n.size() <= 8) continue;
        nameAt[i] = narrow32(strings.size(), "the string table");
        strings.insert(strings.end(), n.begin(), n.end());
        strings.push_back(0);
    }
    const uint32_t stringsSize = narrow32(strings.size(), "the string table");
    for (int i = 0; i < 4; ++i) strings[i] = static_cast<uint8_t>(stringsSize >> (8 * i));

    std::vector<uint8_t> out;
    out.reserve(at + kSymbolSize * symbols.size() + strings.size());
    put16(out, kMachineAmd64);
    put16(out, static_cast<uint16_t>(sections.size()));
    put32(out, 0);                                    // TimeDateStamp: reproducible output
    put32(out, symbolTableAt);
    put32(out, narrow32(symbols.size(), "the symbol count"));
    put16(out, 0);                                    // SizeOfOptionalHeader: an object has none
    put16(out, 0);                                    // Characteristics

    for (size_t s = 0; s < sections.size(); ++s) {
        const ObjectFile::Section& sec = sections[s];
        const CoffSection coff = coffSection(sec.kind);
        const std::string name = coff.name;
        for (size_t i = 0; i < 8; ++i)
            out.push_back(i < name.size() ? static_cast<uint8_t>(name[i]) : 0);
        put32(out, 0);                                // VirtualSize: 0 in an object
        put32(out, 0);                                // VirtualAddress: 0 in an object
        put32(out, narrow32(sec.bytes.size(), "a section"));
        put32(out, dataAt[s]);
        put32(out, relocsAt[s]);
        put32(out, 0);                                // PointerToLinenumbers
        const bool overflow = relocsOverflow(sec);
        put16(out, overflow ? 0xFFFF : static_cast<uint16_t>(sec.relocs.size()));
        put16(out, 0);                                // NumberOfLinenumbers
        put32(out, coff.characteristics | (overflow ? kScnLnkNrelocOvfl : 0));
    }
    for (const ObjectFile::Section& sec : sections) {
        out.insert(out.end(), sec.bytes.begin(), sec.bytes.end());
        // The overflow entry: the count, itself included, where a relocation's address goes.
        if (relocsOverflow(sec)) {
            put32(out, narrow32(sec.relocs.size() + 1, "a section's relocation count"));
            put32(out, 0);
            put16(out, 0);                            // IMAGE_REL_AMD64_ABSOLUTE
        }
        // In offset order, as link.exe and every C compiler write them: lld (22.1) takes the first
        // base-relocation block's page from the first relocation it collects before sorting, so
        // a section whose first record sits on a later page than a lower one gets that one's entry
        // written against the wrong page -- an invalid base relocation (type 15), and a DLL the
        // loader cannot relocate (STATUS_INVALID_IMAGE_FORMAT). COFF itself requires no order.
        std::vector<const ObjectFile::Reloc*> ordered;
        ordered.reserve(sec.relocs.size());
        for (const ObjectFile::Reloc& r : sec.relocs) ordered.push_back(&r);
        std::stable_sort(ordered.begin(), ordered.end(),
                         [](const ObjectFile::Reloc* a, const ObjectFile::Reloc* b) { return a->offset < b->offset; });
        for (const ObjectFile::Reloc* r : ordered) {
            put32(out, r->offset);
            put32(out, r->symbol);
            put16(out, coffRelocType(r->kind));
        }
    }
    for (size_t i = 0; i < symbols.size(); ++i) {
        const ObjectFile::Symbol& sym = symbols[i];
        if (sym.threadLocal)
            throw std::runtime_error("serializeCoff: '" + sym.name + "' is a thread-local, which "
                                     "only a TLS descriptor names (ELF)");
        if (sym.name.size() <= 8) {
            for (size_t k = 0; k < 8; ++k)
                out.push_back(k < sym.name.size() ? static_cast<uint8_t>(sym.name[k]) : 0);
        } else {
            put32(out, 0);
            put32(out, nameAt[i]);
        }
        const bool undefined = sym.section == kUndefinedSection;
        put32(out, sym.value);
        // 1-based; 0 = undefined, 0xFFFF = IMAGE_SYM_ABSOLUTE.
        put16(out, undefined ? 0
                   : sym.section == kAbsoluteSection ? 0xFFFF
                   : static_cast<uint16_t>(sym.section + 1));
        // An undefined symbol is typed a function: link.exe reads the type as a hint only.
        put16(out, (undefined || sym.function) ? kTypeFunction : 0);
        out.push_back((undefined || sym.external) ? kStorageExternal : kStorageStatic);
        out.push_back(0);                             // NumberOfAuxSymbols
    }
    out.insert(out.end(), strings.begin(), strings.end());
    return out;
}
