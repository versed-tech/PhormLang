#pragma once

// ============================================================================
// objphorm -- a relocatable x86-64 object, built in memory, written as COFF or ELF.
// ============================================================================
//
// The object writer AOT emits through: the compiler
// builds this, the host linker produces the image. It knows nothing about Phorm -- sections
// with their bytes, symbols, and relocations by symbol -- so transphorm decides what each fixup
// becomes, and a serializer (coff_object.h, elf_object.h) only spells the file. One model for
// both formats, so the image is described once.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// What a section holds; each format names and flags it its own way.
enum class SectionKind : uint8_t {
    Code,           // .text
    ReadOnlyData,   // .rdata (COFF) / .rodata (ELF)
    Data,           // .data: writable
    UnwindTable,    // .pdata: Win64 RUNTIME_FUNCTION entries (COFF only)
    UnwindInfo,     // .xdata: Win64 UNWIND_INFO (COFF only)
    DebugSymbols,   // .debug$S: CodeView symbol records, which link /DEBUG puts in the PDB (COFF only)
    Resources,      // .rsrc: the resource directory, its data RVAs ImageRel32 (COFF only)
};

// The alignment both writers declare for a Code section. The compiler aligns loops
// relative to a function's start on the assumption that the start sits on its
// function-base boundary, so a function placed at that boundary inside the section is
// only at it in the image if the section is aligned at least as strictly.
constexpr size_t kCodeSectionAlign = 64;

enum class RelocKind : uint8_t {
    Abs64,        // the target's 64-bit address
    PcRel32,      // 32-bit displacement from the byte after the field
    ImageRel32,   // 32-bit address relative to the image base (COFF only: .pdata / .xdata / .rsrc)
    // The target's value in 32 bits, for an absolute symbol (a link-time constant). COFF
    // ADDR32, which link.exe accepts in a relocatable image against an absolute symbol. GNU ld
    // refuses its ELF form (R_X86_64_32) in any PIE link, whatever the symbol: an ELF image
    // reaches a constant through GotLoad32 instead.
    Abs32,
    // The disp32 of a `mov` / `add r, [rip + disp32]` that reads the target's value through the
    // GOT (ELF only: R_X86_64_GOTPCRELX, or REX_GOTPCRELX when the instruction has a REX prefix).
    // For an absolute symbol the linker rewrites the `mov` to `mov r, imm32` holding its value;
    // in a PIE the `add` stays a load of the GOT entry.
    GotLoad32,
    // A TLS descriptor (ELF only), against a thread-local symbol: TlsDescLea is the disp32 of
    // `lea rax, [rip + disp32]` (R_X86_64_GOTPC32_TLSDESC), which addresses the descriptor;
    // TlsDescCall marks the `call [rax]` after it (R_X86_64_TLSDESC_CALL, at its first byte),
    // which returns the variable's offset from the thread pointer for the calling thread.
    TlsDescLea,
    TlsDescCall,
    // A CodeView record's address of its target (COFF only): SectionRel32 the 32-bit offset in
    // the target's section (SECREL), SectionIndex16 that section's 16-bit index (SECTION).
    SectionRel32,
    SectionIndex16,
};

constexpr size_t kUndefinedSection = SIZE_MAX;
constexpr size_t kAbsoluteSection  = SIZE_MAX - 1;   // a link-time constant: `value` is it

struct ObjectFile {
    struct Reloc {
        uint32_t  offset;
        uint32_t  symbol;
        RelocKind kind;
    };
    struct Section {
        SectionKind          kind;
        std::vector<uint8_t> bytes;
        std::vector<Reloc>   relocs;
    };
    struct Symbol {
        std::string name;
        size_t      section;    // kUndefinedSection: resolved by the linker; kAbsoluteSection: a constant
        uint32_t    value;      // byte offset in `section`, or the constant
        bool        external;   // visible to the linker (undefined symbols always are)
        bool        function;
        bool        threadLocal;   // an undefined thread-local variable (ELF STT_TLS)
    };

    // A section of `kind`. Returns its index.
    size_t addSection(SectionKind kind);
    std::vector<uint8_t>& sectionBytes(size_t section);

    // A symbol defined at byte `value` of `section`. `external` makes it visible to the
    // linker. Returns its index.
    uint32_t defineSymbol(const std::string& name, size_t section, uint32_t value,
                          bool external, bool function);
    // An undefined external symbol the linker resolves. One index per name.
    uint32_t undefinedSymbol(const std::string& name);
    // An undefined thread-local variable, which a TLS descriptor relocation names. One index per
    // name; a name already used for an ordinary symbol is refused.
    uint32_t undefinedThreadLocal(const std::string& name);
    // An external symbol whose value is `value` itself, not an address (COFF
    // IMAGE_SYM_ABSOLUTE, ELF SHN_ABS). Returns its index.
    uint32_t defineAbsoluteSymbol(const std::string& name, uint32_t value);

    // A relocation of `kind` at byte `offset` of `section`, against symbol `symbol`. The
    // field's current bytes are the addend.
    void addReloc(size_t section, uint32_t offset, uint32_t symbol, RelocKind kind);

    std::vector<Section> sections;
    std::vector<Symbol>  symbols;
    // What the object was compiled from, which ELF's STT_FILE symbol names. Without one, GNU
    // ld names the object by its own path, so an image depended on where its object was written.
    std::string fileName;
};

// The host's object format: COFF on Windows, ELF elsewhere.
std::vector<uint8_t> serializeHostObject(const ObjectFile& object);
