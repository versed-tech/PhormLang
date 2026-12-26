#include <objphorm/elf_object.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t   kElfHeaderSize     = 64;
constexpr size_t   kSectionHeaderSize = 64;
constexpr size_t   kSymbolSize        = 24;
constexpr size_t   kRelaSize          = 24;

constexpr uint32_t kShtProgbits = 1;
constexpr uint32_t kShtSymtab   = 2;
constexpr uint32_t kShtStrtab   = 3;
constexpr uint32_t kShtRela     = 4;

constexpr uint64_t kShfWrite     = 0x1;
constexpr uint64_t kShfAlloc     = 0x2;
constexpr uint64_t kShfExecinstr = 0x4;
constexpr uint64_t kShfInfoLink  = 0x40;

constexpr uint8_t kStbLocal  = 0;
constexpr uint8_t kStbGlobal = 1;
constexpr uint8_t kSttNotype = 0;
constexpr uint8_t kSttObject = 1;
constexpr uint8_t kSttFunc   = 2;
constexpr uint8_t kSttFile   = 4;
constexpr uint8_t kSttTls    = 6;

constexpr uint32_t kRX86_64_64              = 1;
constexpr uint32_t kRX86_64_PC32            = 2;
constexpr uint32_t kRX86_64_32              = 10;
constexpr uint32_t kRX86_64_GOTPC32_TLSDESC = 34;
constexpr uint32_t kRX86_64_TLSDESC_CALL    = 35;
constexpr uint32_t kRX86_64_GOTPCRELX       = 41;
constexpr uint32_t kRX86_64_REX_GOTPCRELX   = 42;

constexpr uint16_t kShnAbs = 0xFFF1;

struct ElfSection {
    const char* name;
    uint64_t    flags;
    uint64_t    align;
};

ElfSection elfSection(SectionKind kind) {
    switch (kind) {
        case SectionKind::Code:         return {".text",   kShfAlloc | kShfExecinstr, kCodeSectionAlign};
        case SectionKind::ReadOnlyData: return {".rodata", kShfAlloc, 8};
        case SectionKind::Data:         return {".data",   kShfAlloc | kShfWrite, 64};
        case SectionKind::UnwindTable:
        case SectionKind::UnwindInfo:
            throw std::runtime_error("serializeElf: a Win64 unwind section has no ELF form "
                                     "(SysV unwind is .eh_frame data)");
        case SectionKind::Resources:
            throw std::runtime_error("serializeElf: a Windows resource section has no ELF form");
        case SectionKind::DebugSymbols:
            throw std::runtime_error("serializeElf: CodeView symbols have no ELF form (an ELF "
                                     "image's .symtab already names its functions)");
        default: throw std::runtime_error("serializeElf: unknown section kind");
    }
}

void put8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }
void put16(std::vector<uint8_t>& out, uint16_t v) {
    for (int i = 0; i < 2; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void put64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void alignTo(std::vector<uint8_t>& out, uint64_t align) {
    while (out.size() % align != 0) out.push_back(0);
}

// A string table: offset 0 is the empty name.
struct StringTable {
    std::vector<uint8_t> bytes{0};
    uint32_t add(const std::string& s) {
        const uint32_t at = static_cast<uint32_t>(bytes.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
        bytes.push_back(0);
        return at;
    }
};

struct Header {
    uint32_t name;
    uint32_t type;
    uint64_t flags;
    uint64_t offset;
    uint64_t size;
    uint32_t link;
    uint32_t info;
    uint64_t align;
    uint64_t entsize;
};

}  // namespace

std::vector<uint8_t> serializeElf(const ObjectFile& object) {
    const std::vector<ObjectFile::Section>& sections = object.sections;
    const std::vector<ObjectFile::Symbol>& symbols = object.symbols;

    // Section indices: 0 is the null section, then the model's sections, then one .rela per
    // section with relocations, then .note.GNU-stack, .symtab, .strtab, .shstrtab.
    const uint32_t firstUser = 1;
    std::vector<uint32_t> relaIndex(sections.size(), 0);
    uint32_t next = firstUser + static_cast<uint32_t>(sections.size());
    for (size_t s = 0; s < sections.size(); ++s)
        if (!sections[s].relocs.empty()) relaIndex[s] = next++;
    const uint32_t noteIndex     = next++;
    const uint32_t symtabIndex   = next++;
    const uint32_t strtabIndex   = next++;
    const uint32_t shstrtabIndex = next++;
    const uint32_t sectionCount  = next;
    if (sectionCount >= 0xFF00) throw std::runtime_error("serializeElf: too many sections");

    // Symbols: the null symbol, the locals, then the globals (ELF requires that order, and
    // .symtab's sh_info names the first global).
    StringTable strtab;
    std::vector<uint32_t> elfSymbol(symbols.size(), 0);
    std::vector<uint8_t> symtab(kSymbolSize, 0);
    uint32_t count = 1;
    auto emitSymbol = [&](size_t i) {
        const ObjectFile::Symbol& sym = symbols[i];
        const bool undefined = sym.section == kUndefinedSection;
        const bool absolute = sym.section == kAbsoluteSection;
        const uint8_t bind = (undefined || sym.external) ? kStbGlobal : kStbLocal;
        const uint8_t type = sym.threadLocal ? kSttTls
                           : (undefined || absolute) ? kSttNotype
                           : (sym.function ? kSttFunc : kSttObject);
        put32(symtab, strtab.add(sym.name));
        put8(symtab, static_cast<uint8_t>((bind << 4) | type));
        put8(symtab, 0);                                       // st_other: default visibility
        put16(symtab, undefined ? 0
                      : absolute ? kShnAbs
                      : static_cast<uint16_t>(firstUser + sym.section));
        put64(symtab, sym.value);
        put64(symtab, 0);                                      // st_size
        elfSymbol[i] = count++;
    };
    // The file symbol leads the locals.
    if (object.fileName.empty()) throw std::logic_error("serializeElf: the object names no source file");
    put32(symtab, strtab.add(object.fileName));
    put8(symtab, static_cast<uint8_t>((kStbLocal << 4) | kSttFile));
    put8(symtab, 0);
    put16(symtab, kShnAbs);
    put64(symtab, 0);
    put64(symtab, 0);
    ++count;
    for (size_t i = 0; i < symbols.size(); ++i)
        if (symbols[i].section != kUndefinedSection && !symbols[i].external) emitSymbol(i);
    const uint32_t firstGlobal = count;
    for (size_t i = 0; i < symbols.size(); ++i)
        if (symbols[i].section == kUndefinedSection || symbols[i].external) emitSymbol(i);

    StringTable shstrtab;
    std::vector<Header> headers(sectionCount, Header{});
    std::vector<uint8_t> out(kElfHeaderSize, 0);

    // Each model section's bytes, the relocated fields zeroed: the addend moves to the RELA entry.
    for (size_t s = 0; s < sections.size(); ++s) {
        const ObjectFile::Section& sec = sections[s];
        ElfSection elf = elfSection(sec.kind);
        // Read-only data holding addresses (the entries table, the unwind frames' PC begins):
        // in a position-independent image the loader writes those at startup, so the section
        // is .data.rel.ro -- writable until then, read-only after (the linker's RELRO).
        if (sec.kind == SectionKind::ReadOnlyData && !sec.relocs.empty())
            elf = {".data.rel.ro", kShfAlloc | kShfWrite, 8};
        std::vector<uint8_t> bytes = sec.bytes;
        std::vector<uint8_t> rela;
        for (const ObjectFile::Reloc& r : sec.relocs) {
            int64_t addend = 0;
            uint32_t type = 0;
            switch (r.kind) {
                case RelocKind::Abs64: {
                    if (size_t(r.offset) + 8 > bytes.size())
                        throw std::runtime_error("serializeElf: a 64-bit relocation past its section");
                    std::memcpy(&addend, bytes.data() + r.offset, 8);
                    std::memset(bytes.data() + r.offset, 0, 8);
                    type = kRX86_64_64;
                    break;
                }
                case RelocKind::PcRel32: {
                    if (size_t(r.offset) + 4 > bytes.size())
                        throw std::runtime_error("serializeElf: a 32-bit relocation past its section");
                    int32_t field = 0;
                    std::memcpy(&field, bytes.data() + r.offset, 4);
                    std::memset(bytes.data() + r.offset, 0, 4);
                    // The model measures from the byte after the field; PC32 from the field.
                    addend = static_cast<int64_t>(field) - 4;
                    type = kRX86_64_PC32;
                    break;
                }
                case RelocKind::Abs32: {
                    if (size_t(r.offset) + 4 > bytes.size())
                        throw std::runtime_error("serializeElf: a 32-bit relocation past its section");
                    uint32_t field = 0;
                    std::memcpy(&field, bytes.data() + r.offset, 4);
                    std::memset(bytes.data() + r.offset, 0, 4);
                    addend = field;
                    type = kRX86_64_32;
                    break;
                }
                case RelocKind::GotLoad32: {
                    // The disp32 of `mov r, [rip + disp32]`: opcode, ModRM, then the field, so a
                    // REX prefix sits 3 bytes before it. The linker's relaxation rewrites that
                    // prefix along with the opcode, so the reloc must say whether it is there.
                    if (r.offset < 3 || size_t(r.offset) + 4 > bytes.size())
                        throw std::runtime_error("serializeElf: a GOT load past its section");
                    int32_t field = 0;
                    std::memcpy(&field, bytes.data() + r.offset, 4);
                    if (field != 0)
                        throw std::runtime_error("serializeElf: a GOT load carries an addend; the "
                                                 "linker relaxes it only at exactly -4");
                    // `mov r, [rip + disp32]` (8B), which bfd relaxes to an immediate, or
                    // `add r, [rip + disp32]` (03), which in a PIE stays a load of the GOT.
                    if ((bytes[r.offset - 2] != 0x8B && bytes[r.offset - 2] != 0x03) ||
                        (bytes[r.offset - 1] & 0xC7) != 0x05)
                        throw std::runtime_error("serializeElf: a GOT load that is not "
                                                 "`mov` / `add r, [rip + disp32]`");
                    addend = -4;
                    const uint8_t rex = bytes[r.offset - 3];
                    type = (rex & 0xF0) == 0x40 ? kRX86_64_REX_GOTPCRELX : kRX86_64_GOTPCRELX;
                    break;
                }
                case RelocKind::TlsDescLea: {
                    // The linker may rewrite the instruction (to an initial-exec load in an
                    // executable), so it must be exactly `lea rax, [rip + disp32]`.
                    if (r.offset < 3 || size_t(r.offset) + 4 > bytes.size() ||
                        bytes[r.offset - 3] != 0x48 || bytes[r.offset - 2] != 0x8D ||
                        bytes[r.offset - 1] != 0x05)
                        throw std::runtime_error("serializeElf: a TLS descriptor that is not "
                                                 "`lea rax, [rip + disp32]`");
                    if (!symbols[r.symbol].threadLocal)
                        throw std::runtime_error("serializeElf: a TLS descriptor against '" +
                                                 symbols[r.symbol].name + "', not a thread-local");
                    addend = -4;
                    type = kRX86_64_GOTPC32_TLSDESC;
                    break;
                }
                case RelocKind::TlsDescCall:
                    // No field: it marks `call [rax]` for the linker's rewrite.
                    if (size_t(r.offset) + 2 > bytes.size() || bytes[r.offset] != 0xFF ||
                        bytes[r.offset + 1] != 0x10)
                        throw std::runtime_error("serializeElf: a TLS descriptor call that is not "
                                                 "`call [rax]`");
                    type = kRX86_64_TLSDESC_CALL;
                    break;
                case RelocKind::ImageRel32:
                    throw std::runtime_error("serializeElf: an image-relative relocation has no "
                                             "ELF form (it describes Win64 unwind data)");
                case RelocKind::SectionRel32:
                case RelocKind::SectionIndex16:
                    throw std::runtime_error("serializeElf: a CodeView relocation has no ELF form");
                default: throw std::runtime_error("serializeElf: unknown relocation kind");
            }
            put64(rela, r.offset);
            put64(rela, (static_cast<uint64_t>(elfSymbol[r.symbol]) << 32) | type);
            put64(rela, static_cast<uint64_t>(addend));
        }

        alignTo(out, elf.align);
        Header& h = headers[firstUser + s];
        h = {shstrtab.add(elf.name), kShtProgbits, elf.flags, out.size(), bytes.size(), 0, 0,
             elf.align, 0};
        out.insert(out.end(), bytes.begin(), bytes.end());

        if (!rela.empty()) {
            alignTo(out, 8);
            headers[relaIndex[s]] = {shstrtab.add(std::string(".rela") + elf.name), kShtRela,
                                     kShfInfoLink, out.size(), rela.size(), symtabIndex,
                                     firstUser + static_cast<uint32_t>(s), 8, kRelaSize};
            out.insert(out.end(), rela.begin(), rela.end());
        }
    }

    // An empty .note.GNU-stack: the image's stack is not executable.
    headers[noteIndex] = {shstrtab.add(".note.GNU-stack"), kShtProgbits, 0, out.size(), 0, 0, 0, 1, 0};

    alignTo(out, 8);
    headers[symtabIndex] = {shstrtab.add(".symtab"), kShtSymtab, 0, out.size(), symtab.size(),
                            strtabIndex, firstGlobal, 8, kSymbolSize};
    out.insert(out.end(), symtab.begin(), symtab.end());

    headers[strtabIndex] = {shstrtab.add(".strtab"), kShtStrtab, 0, out.size(),
                            strtab.bytes.size(), 0, 0, 1, 0};
    out.insert(out.end(), strtab.bytes.begin(), strtab.bytes.end());

    const uint32_t shstrtabName = shstrtab.add(".shstrtab");
    headers[shstrtabIndex] = {shstrtabName, kShtStrtab, 0, out.size(), shstrtab.bytes.size(),
                              0, 0, 1, 0};
    out.insert(out.end(), shstrtab.bytes.begin(), shstrtab.bytes.end());

    alignTo(out, 8);
    const uint64_t sectionHeadersAt = out.size();
    for (const Header& h : headers) {
        put32(out, h.name);
        put32(out, h.type);
        put64(out, h.flags);
        put64(out, 0);                                         // sh_addr: 0 in an object
        put64(out, h.offset);
        put64(out, h.size);
        put32(out, h.link);
        put32(out, h.info);
        put64(out, h.align);
        put64(out, h.entsize);
    }

    // The ELF header, now that the section headers' position is known.
    std::vector<uint8_t> header;
    const uint8_t ident[16] = {0x7F, 'E', 'L', 'F',
                               2,     // ELFCLASS64
                               1,     // ELFDATA2LSB
                               1,     // EV_CURRENT
                               0,     // ELFOSABI_SYSV
                               0, 0, 0, 0, 0, 0, 0, 0};
    header.insert(header.end(), ident, ident + 16);
    put16(header, 1);                                          // e_type: ET_REL
    put16(header, 62);                                         // e_machine: EM_X86_64
    put32(header, 1);                                          // e_version
    put64(header, 0);                                          // e_entry
    put64(header, 0);                                          // e_phoff: an object has none
    put64(header, sectionHeadersAt);                           // e_shoff
    put32(header, 0);                                          // e_flags
    put16(header, static_cast<uint16_t>(kElfHeaderSize));      // e_ehsize
    put16(header, 0);                                          // e_phentsize
    put16(header, 0);                                          // e_phnum
    put16(header, static_cast<uint16_t>(kSectionHeaderSize)); // e_shentsize
    put16(header, static_cast<uint16_t>(sectionCount));        // e_shnum
    put16(header, static_cast<uint16_t>(shstrtabIndex));       // e_shstrndx
    std::memcpy(out.data(), header.data(), kElfHeaderSize);
    return out;
}
