#include <objphorm/codeview.h>

#include <objphorm/object_file.h>

#include <stdexcept>

// The CodeView constants used here, as LLVM's CodeView.h / CodeViewSymbols.def name them.
constexpr uint32_t kCvSignatureC13 = 4;        // COFF::DEBUG_SECTION_MAGIC
constexpr uint32_t kCvDebugSymbols = 0xF1;     // DEBUG_S_SYMBOLS
constexpr uint16_t kCvObjName      = 0x1101;   // S_OBJNAME
constexpr uint16_t kCvCompile3     = 0x113C;   // S_COMPILE3
constexpr uint16_t kCvLocalProc    = 0x110F;   // S_LPROC32: the object's symbols are file-local
constexpr uint16_t kCvScopeEnd     = 0x0006;   // S_END
constexpr uint16_t kCvCpuX64       = 0xD0;     // CPUType::X64
constexpr uint32_t kCvLanguageC    = 0x00;     // SourceLanguage::C: no CodeView code is Phorm's

void addCodeViewSymbols(ObjectFile& obj, const std::string& objectName, const std::vector<CodeViewProc>& procs) {
    const size_t section = obj.addSection(SectionKind::DebugSymbols);
    std::vector<uint8_t>& out = obj.sectionBytes(section);
    auto put8 = [&](uint8_t v) { out.push_back(v); };
    auto put16 = [&](uint16_t v) {
        out.push_back(static_cast<uint8_t>(v));
        out.push_back(static_cast<uint8_t>(v >> 8));
    };
    auto put32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    auto putName = [&](const std::string& s) {
        out.insert(out.end(), s.begin(), s.end());
        out.push_back(0);
    };
    auto patch16 = [&](size_t at, size_t v) {
        out[at] = static_cast<uint8_t>(v);
        out[at + 1] = static_cast<uint8_t>(v >> 8);
    };
    // A record: its length (which excludes itself), its kind, its fields, zeros to a 4-byte
    // boundary as LLVM pads them.
    auto beginRecord = [&](uint16_t kind) {
        const size_t at = out.size();
        put16(0);
        put16(kind);
        return at;
    };
    auto endRecord = [&](size_t at) {
        while (out.size() % 4 != 0) out.push_back(0);
        const size_t len = out.size() - at - 2;
        if (len > 0xFFFF) throw std::runtime_error("addCodeViewSymbols: a symbol record exceeds 64 KB");
        patch16(at, len);
    };

    put32(kCvSignatureC13);
    put32(kCvDebugSymbols);
    const size_t lengthAt = out.size();
    put32(0);
    const size_t subsectionAt = out.size();

    size_t at = beginRecord(kCvObjName);
    put32(0);   // signature: none
    putName(objectName);
    endRecord(at);

    at = beginRecord(kCvCompile3);
    put32(kCvLanguageC);
    put16(kCvCpuX64);
    for (int i = 0; i < 8; ++i) put16(0);   // front end and back end versions
    putName("phorm");
    endRecord(at);

    for (const CodeViewProc& p : procs) {
        at = beginRecord(kCvLocalProc);
        put32(0);        // parent, end, next: the linker fills them
        put32(0);
        put32(0);
        put32(p.size);   // code size
        put32(0);        // debug start and end: the whole function
        put32(p.size);
        put32(0);        // type: none
        obj.addReloc(section, static_cast<uint32_t>(out.size()), p.symbol, RelocKind::SectionRel32);
        put32(0);
        obj.addReloc(section, static_cast<uint32_t>(out.size()), p.symbol, RelocKind::SectionIndex16);
        put16(0);
        put8(0);         // flags
        putName(obj.symbols.at(p.symbol).name);
        endRecord(at);
        endRecord(beginRecord(kCvScopeEnd));
    }

    const size_t length = out.size() - subsectionAt;
    for (int i = 0; i < 4; ++i) out[lengthAt + i] = static_cast<uint8_t>(length >> (8 * i));
}
