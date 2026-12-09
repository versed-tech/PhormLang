// serializeCoff unit tests: the relocatable x86-64 COFF object AOT hands to link.exe.
//
// Checks the serialized bytes at the offsets the PE/COFF specification fixes, so a
// layout mistake surfaces here rather than as a linker's "invalid or corrupt file".
// See `objphorm/coff_object.h`.

#include <objphorm/codeview.h>
#include <objphorm/coff_object.h>
#include <objphorm/elf_object.h>

#include <conphorm/catch.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

uint16_t read16(const std::vector<uint8_t>& b, size_t at) {
    return static_cast<uint16_t>(b.at(at) | (b.at(at + 1) << 8));
}
uint32_t read32(const std::vector<uint8_t>& b, size_t at) {
    return static_cast<uint32_t>(read16(b, at)) | (static_cast<uint32_t>(read16(b, at + 2)) << 16);
}
std::string readName8(const std::vector<uint8_t>& b, size_t at) {
    std::string s;
    for (size_t i = 0; i < 8 && b.at(at + i) != 0; ++i) s.push_back(static_cast<char>(b[at + i]));
    return s;
}

}  // namespace

TEST_CASE("coff_object: one .text section, a short and a long symbol, one REL32", "[coff_object]") {
    ObjectFile obj;
    size_t text = obj.addSection(SectionKind::Code);
    REQUIRE(text == 0);
    // call rel32 ; ret -- the rel32 field is at byte 1 and holds the addend 0.
    obj.sectionBytes(text) = {0xE8, 0x00, 0x00, 0x00, 0x00, 0xC3};
    uint32_t mainSym = obj.defineSymbol("main", text, 0, true, true);
    uint32_t callee  = obj.undefinedSymbol("phorm_alloc");
    REQUIRE(mainSym == 0);
    REQUIRE(callee == 1);
    REQUIRE(obj.undefinedSymbol("phorm_alloc") == callee);
    obj.addReloc(text, 1, callee, RelocKind::PcRel32);

    std::vector<uint8_t> b = serializeCoff(obj);

    // File header.
    REQUIRE(read16(b, 0) == 0x8664);
    REQUIRE(read16(b, 2) == 1);           // NumberOfSections
    REQUIRE(read32(b, 4) == 0);           // TimeDateStamp
    const uint32_t symtab = read32(b, 8);
    REQUIRE(read32(b, 12) == 2);          // NumberOfSymbols
    REQUIRE(read16(b, 16) == 0);          // SizeOfOptionalHeader
    REQUIRE(read16(b, 18) == 0);          // Characteristics

    // Section header: data right after the headers, relocations right after the data.
    REQUIRE(readName8(b, 20) == ".text");
    REQUIRE(read32(b, 20 + 16) == 6);     // SizeOfRawData
    REQUIRE(read32(b, 20 + 20) == 60);    // PointerToRawData
    REQUIRE(read32(b, 20 + 24) == 66);    // PointerToRelocations
    REQUIRE(read16(b, 20 + 32) == 1);     // NumberOfRelocations
    REQUIRE(read32(b, 20 + 36) == 0x60700020);   // CNT_CODE | ALIGN_64BYTES (kCodeSectionAlign) | MEM_EXECUTE | MEM_READ

    REQUIRE(b[60] == 0xE8);
    REQUIRE(b[65] == 0xC3);
    REQUIRE(read32(b, 66) == 1);          // VirtualAddress of the field
    REQUIRE(read32(b, 70) == callee);     // SymbolTableIndex
    REQUIRE(read16(b, 74) == 4);          // IMAGE_REL_AMD64_REL32

    // Symbol table.
    REQUIRE(symtab == 76);
    REQUIRE(readName8(b, symtab) == "main");
    REQUIRE(read32(b, symtab + 8) == 0);           // Value
    REQUIRE(read16(b, symtab + 12) == 1);          // SectionNumber (1-based)
    REQUIRE(read16(b, symtab + 14) == 0x20);       // function
    REQUIRE(b[symtab + 16] == 2);                  // EXTERNAL
    REQUIRE(b[symtab + 17] == 0);                  // no aux records

    const size_t s1 = symtab + 18;
    REQUIRE(read32(b, s1) == 0);                   // long name: zeroes, then string offset
    const uint32_t nameOff = read32(b, s1 + 4);
    REQUIRE(read16(b, s1 + 12) == 0);              // undefined
    REQUIRE(b[s1 + 16] == 2);

    // String table: its size first (including the size field), then the names.
    const size_t strings = symtab + 2 * 18;
    REQUIRE(read32(b, strings) == 4 + 12);
    REQUIRE(nameOff == 4);
    REQUIRE(std::string(reinterpret_cast<const char*>(&b[strings + nameOff])) == "phorm_alloc");
    REQUIRE(b.size() == strings + 16);
}

// A section with more relocations than the header's 16-bit count holds: NumberOfRelocations is
// 0xFFFF, IMAGE_SCN_LNK_NRELOC_OVFL is set, and the first entry's VirtualAddress holds the real
// count, itself included, as LLVM and MSVC write it. uge's poker service's .text has more than
// 65535, and its AOT build was refused.
TEST_CASE("coff_object: more than 65535 relocations take the overflow entry", "[coff_object]") {
    ObjectFile obj;
    const size_t text = obj.addSection(SectionKind::Code);
    constexpr uint32_t kRelocs = 70000;
    obj.sectionBytes(text).assign(4 * kRelocs, 0);
    const uint32_t callee = obj.undefinedSymbol("phorm_alloc");
    for (uint32_t i = 0; i < kRelocs; ++i) obj.addReloc(text, 4 * i, callee, RelocKind::PcRel32);

    std::vector<uint8_t> b = serializeCoff(obj);
    REQUIRE(read16(b, 20 + 32) == 0xFFFF);                  // NumberOfRelocations: see the first entry
    REQUIRE((read32(b, 20 + 36) & 0x01000000u) != 0);       // IMAGE_SCN_LNK_NRELOC_OVFL
    const uint32_t relocs = read32(b, 20 + 24);
    REQUIRE(read32(b, relocs) == kRelocs + 1);              // the count, the overflow entry included
    REQUIRE(read32(b, relocs + 10) == 0);                   // then the real ones, the first at 0
    REQUIRE(read32(b, relocs + 10 + 4) == callee);
    REQUIRE(read16(b, relocs + 10 + 8) == 4);               // IMAGE_REL_AMD64_REL32
    REQUIRE(read32(b, relocs + 10 * kRelocs) == 4 * (kRelocs - 1));   // the last real one
    REQUIRE(read32(b, 8) == relocs + 10 * (kRelocs + 1));   // the symbol table after them all
}

TEST_CASE("coff_object: an empty section has no data or relocation pointer", "[coff_object]") {
    ObjectFile obj;
    obj.addSection(SectionKind::Code);
    std::vector<uint8_t> b = serializeCoff(obj);
    REQUIRE(read32(b, 20 + 20) == 0);
    REQUIRE(read32(b, 20 + 24) == 0);
    REQUIRE(read32(b, 8) == 60);          // symbol table follows the one header
    REQUIRE(read32(b, 60) == 4);          // empty string table is its size field alone
}

TEST_CASE("coff_object: malformed input throws", "[coff_object]") {
    ObjectFile obj;
    size_t text = obj.addSection(SectionKind::Code);
    REQUIRE_THROWS_AS(obj.defineSymbol("f", text + 1, 0, true, true), std::runtime_error);
    REQUIRE_THROWS_AS(obj.defineSymbol("", text, 0, true, true), std::runtime_error);
    REQUIRE_THROWS_AS(obj.addReloc(text, 0, 0, RelocKind::PcRel32), std::runtime_error);
    REQUIRE_THROWS_AS(obj.addReloc(text + 1, 0, obj.undefinedSymbol("g"), RelocKind::PcRel32),
                      std::runtime_error);
}

// --- serializeElf: the same model as a relocatable ELF64 object (System V ABI) ---

namespace {

uint64_t read64(const std::vector<uint8_t>& b, size_t at) {
    return static_cast<uint64_t>(read32(b, at)) | (static_cast<uint64_t>(read32(b, at + 4)) << 32);
}

struct ElfSectionHeader {
    std::string name;
    uint32_t type;
    uint64_t flags, offset, size;
    uint32_t link, info;
    uint64_t align, entsize;
};

std::vector<ElfSectionHeader> elfSections(const std::vector<uint8_t>& b) {
    const uint64_t shoff = read64(b, 0x28);
    const uint16_t count = read16(b, 0x3C);
    const uint16_t shstrndx = read16(b, 0x3E);
    const uint64_t namesAt = read64(b, shoff + 64 * shstrndx + 0x18);
    std::vector<ElfSectionHeader> out;
    for (uint16_t i = 0; i < count; ++i) {
        const size_t h = shoff + 64 * size_t(i);
        ElfSectionHeader s;
        s.name = reinterpret_cast<const char*>(&b.at(namesAt + read32(b, h)));
        s.type = read32(b, h + 4);
        s.flags = read64(b, h + 8);
        s.offset = read64(b, h + 0x18);
        s.size = read64(b, h + 0x20);
        s.link = read32(b, h + 0x28);
        s.info = read32(b, h + 0x2C);
        s.align = read64(b, h + 0x30);
        s.entsize = read64(b, h + 0x38);
        out.push_back(s);
    }
    return out;
}

}  // namespace

TEST_CASE("elf_object: code with a call and an absolute address, a local and two globals",
          "[coff_object]") {
    ObjectFile obj;
    const size_t text = obj.addSection(SectionKind::Code);
    // call rel32 ; movabs rax, imm64 ; ret. The model's fields hold their addends: 0 for the
    // call, 0x10 for the address.
    obj.sectionBytes(text) = {0xE8, 0, 0, 0, 0,
                              0x48, 0xB8, 0x10, 0, 0, 0, 0, 0, 0, 0,
                              0xC3};
    const size_t data = obj.addSection(SectionKind::Data);
    obj.sectionBytes(data).assign(32, 0);
    obj.defineSymbol("phorm_main", text, 0, false, true);          // local
    const uint32_t entries = obj.defineSymbol("phorm_image_entries", data, 0, true, false);
    const uint32_t callee = obj.undefinedSymbol("phorm_alloc");
    obj.addReloc(text, 1, callee, RelocKind::PcRel32);
    obj.addReloc(text, 7, entries, RelocKind::Abs64);
    obj.fileName = "prog.phorm";

    const std::vector<uint8_t> b = serializeElf(obj);

    // ELF header: 64-bit little-endian relocatable x86-64.
    REQUIRE(b.at(0) == 0x7F);
    REQUIRE(b.at(1) == 'E');
    REQUIRE(b.at(4) == 2);
    REQUIRE(b.at(5) == 1);
    REQUIRE(read16(b, 0x10) == 1);      // ET_REL
    REQUIRE(read16(b, 0x12) == 62);     // EM_X86_64

    const std::vector<ElfSectionHeader> secs = elfSections(b);
    // null, .text, .data, .rela.text, .note.GNU-stack, .symtab, .strtab, .shstrtab
    REQUIRE(secs.size() == 8);
    REQUIRE(secs[1].name == ".text");
    REQUIRE(secs[1].flags == (0x2 | 0x4));       // ALLOC | EXECINSTR
    REQUIRE(secs[2].name == ".data");
    REQUIRE(secs[2].flags == (0x1 | 0x2));       // WRITE | ALLOC
    REQUIRE(secs[3].name == ".rela.text");
    REQUIRE(secs[3].type == 4);                  // SHT_RELA
    REQUIRE(secs[3].info == 1);                  // applies to .text
    REQUIRE(secs[3].link == 5);                  // against .symtab
    REQUIRE(secs[4].name == ".note.GNU-stack");
    REQUIRE(secs[4].size == 0);
    REQUIRE(secs[5].name == ".symtab");
    REQUIRE(secs[5].info == 3);                  // null, the file, one local, then the globals

    // RELA entries move the addends out of the fields, which are written as zeros. PC32 measures
    // from the field, the model from the byte after it, hence the -4.
    const uint64_t rela = secs[3].offset;
    REQUIRE(read64(b, rela) == 1);
    REQUIRE((read64(b, rela + 8) & 0xFFFFFFFF) == 2);                       // R_X86_64_PC32
    REQUIRE(static_cast<int64_t>(read64(b, rela + 16)) == -4);
    REQUIRE(read64(b, rela + 24) == 7);
    REQUIRE((read64(b, rela + 32) & 0xFFFFFFFF) == 1);                      // R_X86_64_64
    REQUIRE(static_cast<int64_t>(read64(b, rela + 40)) == 0x10);
    REQUIRE(read32(b, secs[1].offset + 1) == 0);
    REQUIRE(read64(b, secs[1].offset + 7) == 0);

    // Symbols: [1] the file, [2] the local, then the globals; the undefined one is NOTYPE with
    // no section. The file symbol names the source, so the linker does not name the object by
    // its path (an image built twice into two paths would differ in that name alone).
    const uint64_t symtab = secs[5].offset;
    auto symName = [&](size_t i) {
        return std::string(reinterpret_cast<const char*>(&b.at(secs[6].offset + read32(b, symtab + 24 * i))));
    };
    REQUIRE(symName(1) == "prog.phorm");
    REQUIRE(b.at(symtab + 24 + 4) == ((0 << 4) | 4));        // LOCAL FILE
    REQUIRE(read16(b, symtab + 24 + 6) == 0xFFF1);           // SHN_ABS
    REQUIRE(symName(2) == "phorm_main");
    REQUIRE(b.at(symtab + 48 + 4) == ((0 << 4) | 2));        // LOCAL FUNC
    REQUIRE(read16(b, symtab + 48 + 6) == 1);                // in .text
    REQUIRE(symName(3) == "phorm_image_entries");
    REQUIRE(b.at(symtab + 72 + 4) == ((1 << 4) | 1));        // GLOBAL OBJECT
    REQUIRE(symName(4) == "phorm_alloc");
    REQUIRE(b.at(symtab + 96 + 4) == ((1 << 4) | 0));        // GLOBAL NOTYPE
    REQUIRE(read16(b, symtab + 96 + 6) == 0);                // SHN_UNDEF
    REQUIRE(read64(b, rela + 8) >> 32 == 4);                 // the call is against the new index
    REQUIRE(read64(b, rela + 32) >> 32 == 3);
}

TEST_CASE("elf_object: an object that names no source file is refused", "[coff_object]") {
    ObjectFile obj;
    obj.sectionBytes(obj.addSection(SectionKind::Code)) = {0xC3};
    REQUIRE_THROWS_AS(serializeElf(obj), std::logic_error);
}

TEST_CASE("elf_object: read-only data holding addresses is .data.rel.ro", "[coff_object]") {
    // In a position-independent image the loader writes those addresses, so the section is
    // writable until startup and read-only after (RELRO); one with no addresses stays .rodata.
    ObjectFile obj;
    const size_t plain = obj.addSection(SectionKind::ReadOnlyData);
    obj.sectionBytes(plain).assign(8, 0x11);
    const size_t table = obj.addSection(SectionKind::ReadOnlyData);
    obj.sectionBytes(table).assign(8, 0);
    obj.defineSymbol("phorm_rodata", plain, 0, false, false);
    obj.addReloc(table, 0, obj.undefinedSymbol("phorm_main"), RelocKind::Abs64);
    obj.fileName = "prog.phorm";

    const std::vector<ElfSectionHeader> secs = elfSections(serializeElf(obj));
    REQUIRE(secs[1].name == ".rodata");
    REQUIRE(secs[1].flags == 0x2);               // ALLOC
    REQUIRE(secs[2].name == ".data.rel.ro");
    REQUIRE(secs[2].flags == (0x1 | 0x2));       // WRITE | ALLOC
}

TEST_CASE("elf_object: Win64 unwind data has no ELF form", "[coff_object]") {
    ObjectFile obj;
    obj.addSection(SectionKind::UnwindTable);
    obj.fileName = "prog.phorm";
    REQUIRE_THROWS_AS(serializeElf(obj), std::runtime_error);
}

// --- addCodeViewSymbols: --flag aot-debug's procedure records (codeview.h) ---

TEST_CASE("codeview: a procedure record per function, relocated to it, in a .debug$S section",
          "[coff_object]") {
    ObjectFile obj;
    const size_t text = obj.addSection(SectionKind::Code);
    obj.sectionBytes(text).assign(96, 0xCC);
    const uint32_t f = obj.defineSymbol("mod.f@int", text, 0, false, true);
    const uint32_t g = obj.defineSymbol("phorm_main", text, 64, false, true);
    addCodeViewSymbols(obj, "phorm", {{f, 40}, {g, 32}});

    REQUIRE(obj.sections.size() == 2);
    const ObjectFile::Section& dbg = obj.sections[1];
    REQUIRE(dbg.kind == SectionKind::DebugSymbols);
    const std::vector<uint8_t>& s = dbg.bytes;
    REQUIRE(read32(s, 0) == 4);                     // CV_SIGNATURE_C13
    REQUIRE(read32(s, 4) == 0xF1);                  // DEBUG_S_SYMBOLS
    REQUIRE(read32(s, 8) == s.size() - 12);         // the subsection's length: the rest
    // Walk the records: each a 2-byte length (excluding itself), a kind, and a 4-byte boundary.
    std::vector<uint16_t> kinds;
    std::vector<size_t> starts;
    for (size_t at = 12; at < s.size();) {
        REQUIRE(at % 4 == 0);
        starts.push_back(at);
        kinds.push_back(read16(s, at + 2));
        at += 2 + read16(s, at);
    }
    REQUIRE(kinds == std::vector<uint16_t>{0x1101, 0x113C, 0x110F, 0x0006, 0x110F, 0x0006});
    REQUIRE(read16(s, starts[1] + 8) == 0xD0);     // S_COMPILE3: CPUType X64
    // The first S_LPROC32: parent, end, next, code size, debug start and end, type, then the
    // relocated offset (SECREL) and section (SECTION), flags, the name.
    const size_t p = starts[2] + 4;
    REQUIRE(read32(s, p + 12) == 40);
    REQUIRE(read32(s, p + 16) == 0);
    REQUIRE(read32(s, p + 20) == 40);
    REQUIRE(read32(s, p + 24) == 0);
    REQUIRE(std::string(reinterpret_cast<const char*>(&s[p + 35])) == "mod.f@int");
    REQUIRE(std::string(reinterpret_cast<const char*>(&s[starts[4] + 4 + 35])) == "phorm_main");
    REQUIRE(dbg.relocs.size() == 4);
    REQUIRE(dbg.relocs[0].offset == p + 28);
    REQUIRE(dbg.relocs[0].symbol == f);
    REQUIRE(dbg.relocs[0].kind == RelocKind::SectionRel32);
    REQUIRE(dbg.relocs[1].offset == p + 32);
    REQUIRE(dbg.relocs[1].kind == RelocKind::SectionIndex16);
    REQUIRE(dbg.relocs[2].symbol == g);

    // As COFF: the section's name and flags, and the two relocation types.
    const std::vector<uint8_t> b = serializeCoff(obj);
    const size_t hdr = 20 + 40;                     // the second section header
    REQUIRE(readName8(b, hdr) == ".debug$S");
    REQUIRE(read32(b, hdr + 36) == 0x42100040);     // CNT_INITIALIZED_DATA | ALIGN_1BYTES | MEM_DISCARDABLE | MEM_READ
    const uint32_t relocs = read32(b, hdr + 24);
    REQUIRE(read16(b, hdr + 32) == 4);
    REQUIRE(read16(b, relocs + 8) == 0x000B);       // IMAGE_REL_AMD64_SECREL
    REQUIRE(read16(b, relocs + 10 + 8) == 0x000A);  // IMAGE_REL_AMD64_SECTION

    obj.fileName = "prog.phorm";
    REQUIRE_THROWS_AS(serializeElf(obj), std::runtime_error);   // CodeView is COFF only
}
