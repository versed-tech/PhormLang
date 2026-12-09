#include <objphorm/object_file.h>

#include <objphorm/coff_object.h>
#include <objphorm/elf_object.h>

#include <stdexcept>

size_t ObjectFile::addSection(SectionKind kind) {
    sections.push_back({kind, {}, {}});
    return sections.size() - 1;
}

std::vector<uint8_t>& ObjectFile::sectionBytes(size_t section) {
    if (section >= sections.size())
        throw std::runtime_error("ObjectFile: no section " + std::to_string(section));
    return sections[section].bytes;
}

uint32_t ObjectFile::defineSymbol(const std::string& name, size_t section, uint32_t value,
                                  bool external, bool function) {
    if (section >= sections.size())
        throw std::runtime_error("ObjectFile: symbol '" + name + "' in no section " +
                                 std::to_string(section));
    if (name.empty()) throw std::runtime_error("ObjectFile: a symbol with no name");
    symbols.push_back({name, section, value, external, function, false});
    return static_cast<uint32_t>(symbols.size() - 1);
}

namespace {

// The undefined symbol `name` of `object`, added when it has none; a use of one name both as
// a thread-local and as an ordinary symbol is refused.
uint32_t undefinedOfKind(ObjectFile& object, const std::string& name, bool threadLocal) {
    for (size_t i = 0; i < object.symbols.size(); ++i) {
        const ObjectFile::Symbol& s = object.symbols[i];
        if (s.section != kUndefinedSection || s.name != name) continue;
        if (s.threadLocal != threadLocal)
            throw std::runtime_error("ObjectFile: '" + name + "' is used both as a thread-local "
                                     "and as an ordinary symbol");
        return static_cast<uint32_t>(i);
    }
    if (name.empty()) throw std::runtime_error("ObjectFile: a symbol with no name");
    object.symbols.push_back({name, kUndefinedSection, 0, true, false, threadLocal});
    return static_cast<uint32_t>(object.symbols.size() - 1);
}

}  // namespace

uint32_t ObjectFile::undefinedSymbol(const std::string& name) {
    return undefinedOfKind(*this, name, false);
}

uint32_t ObjectFile::undefinedThreadLocal(const std::string& name) {
    return undefinedOfKind(*this, name, true);
}

uint32_t ObjectFile::defineAbsoluteSymbol(const std::string& name, uint32_t value) {
    if (name.empty()) throw std::runtime_error("ObjectFile: a symbol with no name");
    symbols.push_back({name, kAbsoluteSection, value, true, false, false});
    return static_cast<uint32_t>(symbols.size() - 1);
}

void ObjectFile::addReloc(size_t section, uint32_t offset, uint32_t symbol, RelocKind kind) {
    if (section >= sections.size())
        throw std::runtime_error("ObjectFile: relocation in no section " + std::to_string(section));
    if (symbol >= symbols.size())
        throw std::runtime_error("ObjectFile: relocation against no symbol " + std::to_string(symbol));
    sections[section].relocs.push_back({offset, symbol, kind});
}

std::vector<uint8_t> serializeHostObject(const ObjectFile& object) {
#ifdef _WIN32
    return serializeCoff(object);
#else
    return serializeElf(object);
#endif
}
